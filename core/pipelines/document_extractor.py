"""
Document extraction with fallback.

Order per document:
    1. Gemini Vision (when a key is configured and the API is reachable)
    2. Deterministic text parsing (core.text_extract) — always run; it fills
       any field Gemini left empty, and stands alone when Gemini is unavailable.

All values come from the uploaded document. Fields neither method finds stay
None and are completed by the user on the confirmation step.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, fields
from typing import Any, Optional

from core.gemini_client import GeminiError, get_api_key
from core.pipelines.extraction_pipeline import run_full_extraction
from core.text_extract import extract_from_text

logger = logging.getLogger(__name__)

SOURCE_AI = "Gemini Vision"
SOURCE_TEXT = "document text"
_META = {"confidence", "source", "notes", "raw_text", "inverters"}


@dataclass
class ExtractionSession:
    """Remembers within one run that Gemini is unavailable, so it is not retried per file."""
    ai_available: bool = True
    ai_error: Optional[str] = None

    def __post_init__(self) -> None:
        if not get_api_key():
            self.ai_available = False
            self.ai_error = "GOOGLE_API_KEY is not configured"


def _fill_gaps(primary: Any, secondary: Any) -> int:
    """Copy fields that are None on `primary` from `secondary`; returns how many were filled."""
    filled = 0
    for f in fields(primary):
        if f.name in _META:
            continue
        if getattr(primary, f.name) in (None, "") and getattr(secondary, f.name, None) not in (None, ""):
            setattr(primary, f.name, getattr(secondary, f.name))
            filled += 1
    return filled


def extract_document(
    session: ExtractionSession,
    file_bytes: bytes,
    doc_type: str,
    file_name: Optional[str] = None,
    use_ocr: bool = False,
    target_wp: Optional[float] = None,
):
    """Return (extraction, source_label) for one uploaded document."""
    text_result = extract_from_text(file_bytes, doc_type, file_name, target_wp=target_wp)

    if session.ai_available:
        try:
            ai_result = run_full_extraction(file_bytes, doc_type=doc_type, file_name=file_name,
                                            use_ocr=use_ocr, ocr_timeout=75)
            filled = _fill_gaps(ai_result, text_result)
            if filled:
                ai_result.notes = f"{ai_result.notes} | {filled} field(s) completed from document text".strip(" |")
            return ai_result, SOURCE_AI
        except GeminiError as exc:
            session.ai_available = False
            session.ai_error = str(exc)
            logger.warning("Gemini unavailable, using document text: %s", exc)

    return text_result, SOURCE_TEXT
