"""Fallback behaviour of extract_document: Gemini first, document text otherwise."""
from pathlib import Path

import pytest

from core.gemini_client import GeminiError
from core.pipelines import document_extractor as dx
from core.pipelines.extraction_pipeline import SLDExtraction

SLD = Path(__file__).parent.parent / "data" / "pdfs" / "System 1 AC&DC SLD-Model-Model.pdf"


@pytest.fixture
def with_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_no_key_uses_document_text_without_calling_ai(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(dx, "run_full_extraction", lambda *a, **k: pytest.fail("AI must not be called"))
    session = dx.ExtractionSession()
    result, source = dx.extract_document(session, SLD.read_bytes(), "sld", SLD.name)
    assert source == dx.SOURCE_TEXT
    assert result.modules_per_string == 18


def test_ai_failure_falls_back_and_is_not_retried(with_key, monkeypatch):
    calls = []

    def failing(*args, **kwargs):
        calls.append(1)
        raise GeminiError("The Gemini API key was rejected.")

    monkeypatch.setattr(dx, "run_full_extraction", failing)
    session = dx.ExtractionSession()
    first, source = dx.extract_document(session, SLD.read_bytes(), "sld", SLD.name)
    second, _ = dx.extract_document(session, SLD.read_bytes(), "sld", SLD.name)
    assert source == dx.SOURCE_TEXT and first.total_modules == 3132
    assert len(calls) == 1  # session remembers the failure
    assert session.ai_available is False and "rejected" in session.ai_error


def test_ai_result_wins_and_text_fills_gaps(with_key, monkeypatch):
    ai = SLDExtraction(modules_per_string=20, source="gemini_vision", notes="vision")
    monkeypatch.setattr(dx, "run_full_extraction", lambda *a, **k: ai)
    result, source = dx.extract_document(dx.ExtractionSession(), SLD.read_bytes(), "sld", SLD.name)
    assert source == dx.SOURCE_AI
    assert result.modules_per_string == 20          # AI value kept
    assert result.total_modules == 3132             # gap filled from text
    assert "completed from document text" in result.notes
