"""Text-first extraction: Gemini is called only for fields the document text lacks."""
from pathlib import Path

import pytest

from core.gemini_client import GeminiError
from core.pipelines import document_extractor as dx
from core.pipelines.extraction_pipeline import SLDExtraction

SLD = Path(__file__).parent.parent / "data" / "pdfs" / "System 1 AC&DC SLD-Model-Model.pdf"


@pytest.fixture(autouse=True)
def clear_cache():
    dx._cache.clear()
    yield
    dx._cache.clear()


@pytest.fixture
def with_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def _no_ai(*args, **kwargs):
    pytest.fail("Gemini must not be called")


def test_complete_document_text_skips_gemini(with_key, monkeypatch):
    monkeypatch.setattr(dx, "extract_fields", _no_ai)
    result, source = dx.extract_document(dx.ExtractionSession(), SLD.read_bytes(), "sld", SLD.name)
    assert source == dx.SOURCE_TEXT
    assert (result.modules_per_string, result.total_modules, result.pv_module_power_w) == (18, 3132, 615)


def test_no_key_uses_document_text(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(dx, "extract_fields", _no_ai)
    monkeypatch.setattr(dx, "extract_from_text", lambda *a, **k: SLDExtraction(confidence=0.0))
    result, source = dx.extract_document(dx.ExtractionSession(), b"%PDF", "sld", "x.pdf")
    assert source == dx.SOURCE_TEXT and result.modules_per_string is None


def test_gemini_asked_only_for_missing_fields(with_key, monkeypatch):
    partial = SLDExtraction(total_modules=3132, pv_module_power_w=615, system_capacity_kw=1926,
                            inverter_count=11, confidence=0.8)  # modules_per_string missing
    asked = {}

    def fake(file_bytes, doc_type, names, **kwargs):
        asked["names"] = list(names)
        return {"modules_per_string": 18, "total_modules": 9999}  # extra field must be ignored

    monkeypatch.setattr(dx, "extract_from_text", lambda *a, **k: partial)
    monkeypatch.setattr(dx, "extract_fields", fake)
    result, source = dx.extract_document(dx.ExtractionSession(), b"%PDF a", "sld", "a.pdf")
    assert asked["names"] == ["modules_per_string"]
    assert result.modules_per_string == 18 and result.total_modules == 3132
    assert source == dx.SOURCE_BOTH


def test_gemini_failure_keeps_text_and_is_not_retried_or_cached(with_key, monkeypatch):
    calls = []

    def failing(*args, **kwargs):
        calls.append(1)
        raise GeminiError("Gemini did not answer within 60s")

    monkeypatch.setattr(dx, "extract_from_text", lambda *a, **k: SLDExtraction(total_modules=10, confidence=0.2))
    monkeypatch.setattr(dx, "extract_fields", failing)
    session = dx.ExtractionSession()
    first, source = dx.extract_document(session, b"%PDF b", "sld", "b.pdf")
    dx.extract_document(session, b"%PDF c", "sld", "c.pdf")
    assert first.total_modules == 10 and source == dx.SOURCE_TEXT
    assert len(calls) == 1 and session.ai_available is False
    # a failed attempt is never cached under the 'AI available' key, so Gemini is retried later
    assert not [k for k in dx._cache if k[3] is True]


def test_same_file_is_served_from_cache(with_key, monkeypatch):
    calls = []
    monkeypatch.setattr(dx, "extract_from_text", lambda *a, **k: SLDExtraction(confidence=0.5))
    monkeypatch.setattr(dx, "extract_fields", lambda *a, **k: calls.append(1) or {"modules_per_string": 18})
    for _ in range(3):
        result, _src = dx.extract_document(dx.ExtractionSession(), b"%PDF d", "sld", "d.pdf")
        assert result.modules_per_string == 18
    assert len(calls) == 1
