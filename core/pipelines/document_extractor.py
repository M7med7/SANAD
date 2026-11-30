"""
Document extraction with fallback.

Order per document:
    1. Deterministic text parsing (core.text_extract): values printed in the
       document are exact, so they win whenever the text contains them.
    2. Gemini Vision fills the fields text could not provide (scanned drawings,
       values only shown graphically). Disagreements are listed in the notes.

Live testing on the System 1 SLD showed why text must win: Gemini read
610 Wp / 2,622 modules / 1,599 kWp where the drawing prints 615 Wp /
3,132 modules / 1,926 kWp.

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
SOURCE_BOTH = "document text + Gemini Vision"
_REL_TOLERANCE = 0.01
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


def _conflicts(primary: Any, secondary: Any) -> list:
    """Fields both sources filled with materially different values."""
    out = []
    for f in fields(primary):
        if f.name in _META:
            continue
        a, b = getattr(primary, f.name), getattr(secondary, f.name, None)
        if a in (None, "") or b in (None, ""):
            continue
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if abs(a - b) > _REL_TOLERANCE * max(abs(a), abs(b), 1e-9):
                out.append(f"{f.name} {b} vs {a}")
        elif str(a).strip().upper() != str(b).strip().upper():
            out.append(f"{f.name} {b} vs {a}")
    return out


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
            if text_result.confidence == 0:
                return ai_result, SOURCE_AI  # no usable text (e.g. scanned): Gemini only
            conflicts = _conflicts(text_result, ai_result)
            filled = _fill_gaps(text_result, ai_result)
            notes = [text_result.notes]
            if filled:
                notes.append(f"{filled} field(s) added by Gemini Vision")
            if conflicts:
                notes.append("Gemini read differently (kept document value): " + "; ".join(conflicts))
            text_result.notes = " | ".join(n for n in notes if n)
            return text_result, SOURCE_BOTH if filled else SOURCE_TEXT
        except GeminiError as exc:
            session.ai_available = False
            session.ai_error = str(exc)
            logger.warning("Gemini unavailable, using document text: %s", exc)

    return text_result, SOURCE_TEXT
