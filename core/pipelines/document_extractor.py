"""
Document extraction: document text first, Gemini only for what is missing.

Order per document:
    1. Deterministic text parsing (core.text_extract). Values printed in the
       document are exact, so they always win.
    2. If every field the analysis needs was found, stop: no AI call, no tokens.
    3. Otherwise ask Gemini (core.ai_extract) for the missing fields only.

Why: on the System 1 SLD the text parser read 7/7 values in under a second,
while the old Gemini path took 488 s and 9,115 tokens to read 2/7 correctly.

Fields neither method finds stay None and are completed by the user on the
confirmation step. Results are cached per file content, so re-reading the
same document never spends tokens twice.
"""
from __future__ import annotations

import copy
import hashlib
import logging
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from core.ai_extract import extract_fields
from core.gemini_client import GeminiError, get_api_key
from core.text_extract import extract_from_text

logger = logging.getLogger(__name__)

SOURCE_AI = "Gemini Vision"
SOURCE_TEXT = "document text"
SOURCE_BOTH = "document text + Gemini Vision"

# Fields the analysis needs. If the text has all of them, Gemini is not called.
REQUIRED = {
    "sld": ("modules_per_string", "pv_module_power_w", "total_modules", "system_capacity_kw", "inverter_count"),
    "pv": ("voc_v", "vmp_v", "isc_a", "pmax_w", "temp_coeff_voc"),
    "inverter": ("dc_max_voltage_v", "mppt_voltage_min_v", "mppt_voltage_max_v", "ac_rated_power_kw"),
}
_CACHE_SIZE = 64
_cache: "OrderedDict[tuple, Tuple[Any, str]]" = OrderedDict()


@dataclass
class ExtractionSession:
    """Remembers within one run that Gemini is unavailable, so it is not retried per file."""
    ai_available: bool = True
    ai_error: Optional[str] = None

    def __post_init__(self) -> None:
        if not get_api_key():
            self.ai_available = False
            self.ai_error = "GOOGLE_API_KEY is not configured"


def missing_fields(result: Any, doc_type: str) -> list:
    return [f for f in REQUIRED[doc_type] if getattr(result, f, None) in (None, "")]


def _apply(result: Any, values: dict) -> int:
    filled = 0
    for name, value in values.items():
        if getattr(result, name, None) in (None, ""):
            setattr(result, name, value)
            filled += 1
    return filled


def extract_document(
    session: ExtractionSession,
    file_bytes: bytes,
    doc_type: str,
    file_name: Optional[str] = None,
    use_ocr: bool = False,  # kept for call-site compatibility; Gemini reads PDFs natively
    target_wp: Optional[float] = None,
):
    """Return (extraction, source_label) for one uploaded document."""
    key = (hashlib.sha256(file_bytes).hexdigest(), doc_type, target_wp, session.ai_available)
    if key in _cache:
        _cache.move_to_end(key)
        result, source = _cache[key]
        return copy.deepcopy(result), source

    result = extract_from_text(file_bytes, doc_type, file_name, target_wp=target_wp)
    source = SOURCE_TEXT
    missing = missing_fields(result, doc_type)
    cacheable = True

    if missing and session.ai_available:
        try:
            values = extract_fields(file_bytes, doc_type, missing, file_name=file_name, target_wp=target_wp)
            filled = _apply(result, values)
            if filled:
                source = SOURCE_BOTH if result.confidence > 0 else SOURCE_AI
                result.notes = " | ".join(n for n in (result.notes, f"{filled} field(s) read by Gemini Vision") if n)
        except GeminiError as exc:
            cacheable = False  # retry Gemini for this file next time
            session.ai_available = False
            session.ai_error = str(exc)
            logger.warning("Gemini unavailable, keeping document text values: %s", exc)
        except Exception as exc:  # noqa: BLE001 - a bad file must not stop the run
            cacheable = False
            logger.warning("Gemini extraction failed for %s: %s", file_name, exc)

    if not cacheable:
        return result, source
    _cache[key] = (copy.deepcopy(result), source)
    if len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return result, source
