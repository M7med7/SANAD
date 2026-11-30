"""
Single entry point for Google Gemini calls.

Model choice is resolved at runtime against the models the API key can
actually use, because hard-coded model IDs (gemini-1.5-*, gemini-2.5-*) are
retired on Google's schedule and were the main reason the original
extraction silently returned nothing. Set GEMINI_MODEL to force a model.
"""
from __future__ import annotations

import logging
import os
import time
from functools import lru_cache
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)

# Most preferred first. Only IDs the key can see are tried.
PREFERRED_MODELS: Sequence[str] = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-flash-latest",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
)
RATE_LIMIT_BACKOFF_S: Sequence[int] = (5, 15)
REQUEST_TIMEOUT_S = 60  # an overloaded model once took 488 s; fall back instead of hanging
_AUTH_MARKERS = ("API_KEY_INVALID", "PERMISSION_DENIED", "UNAUTHENTICATED", "API key not valid")
_NOT_FOUND_MARKERS = ("404", "NOT_FOUND", "no longer available")
_RATE_MARKERS = ("429", "RESOURCE_EXHAUSTED")
_TIMEOUT_MARKERS = ("timed out", "Timeout", "DEADLINE_EXCEEDED")
_THINKING_MARKER = "Thinking level"
_THINKING_FALLBACK = ("MINIMAL", "LOW", "MEDIUM")


class GeminiError(RuntimeError):
    """Raised when Gemini cannot be used; the message is safe to show in the UI."""


def get_api_key() -> Optional[str]:
    """API key from the environment (.env locally, Streamlit secrets in the cloud)."""
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")


@lru_cache(maxsize=1)
def _client():
    api_key = get_api_key()
    if not api_key:
        raise GeminiError("GOOGLE_API_KEY is not set. Add it to .env or the app's secrets.")
    from google import genai
    from google.genai import types

    return genai.Client(api_key=api_key,
                        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_S * 1000))


def _is(error: Exception, markers: Sequence[str]) -> bool:
    text = str(error)
    return any(m in text for m in markers)


@lru_cache(maxsize=1)
def model_candidates() -> List[str]:
    """Ordered list of usable model IDs (GEMINI_MODEL override first)."""
    override = os.getenv("GEMINI_MODEL")
    try:
        available = {
            m.name.removeprefix("models/")
            for m in _client().models.list()
            if "generateContent" in (m.supported_actions or [])
        }
    except Exception as exc:  # noqa: BLE001 - surfaced as a clear GeminiError
        if _is(exc, _AUTH_MARKERS):
            raise GeminiError("The Gemini API key was rejected. Create a new key in Google AI Studio.") from exc
        logger.warning("Could not list Gemini models (%s); using preference list as-is", exc)
        return [m for m in (override, *PREFERRED_MODELS) if m]

    ordered = [m for m in (override, *PREFERRED_MODELS) if m and m in available]
    if not ordered:
        # Nothing from the list is served any more: fall back to the newest Flash model.
        flash = sorted((m for m in available if "flash" in m and "image" not in m), reverse=True)
        ordered = flash[:2]
    if not ordered:
        raise GeminiError("No Gemini model that supports content generation is available for this key.")
    logger.info("Gemini model candidates: %s", ordered)
    return ordered


def _raise_thinking_level(config):
    """Next supported thinking level up, or None when there is nothing left to try."""
    thinking = getattr(config, "thinking_config", None)
    level = getattr(getattr(thinking, "thinking_level", None), "value", None)
    if level not in _THINKING_FALLBACK or level == _THINKING_FALLBACK[-1]:
        return None
    from google.genai import types

    nxt = _THINKING_FALLBACK[_THINKING_FALLBACK.index(level) + 1]
    return config.model_copy(update={"thinking_config": types.ThinkingConfig(thinking_level=nxt)})


def generate(contents: list, config=None) -> str:
    """
    Generate text, trying each candidate model in order.

    Rate limits are retried with backoff; a retired or overloaded model moves
    to the next candidate; an invalid key or a timeout raises GeminiError
    immediately so callers keep the values they already have.
    """
    last_error: Optional[Exception] = None
    for model in model_candidates():
        model_config = config
        for attempt, wait_s in enumerate((*RATE_LIMIT_BACKOFF_S, None)):
            try:
                started = time.monotonic()
                response = _client().models.generate_content(model=model, contents=contents, config=model_config)
                usage = response.usage_metadata
                if usage is not None:
                    logger.info("Gemini %s: %.1fs, %s tokens (in %s, thinking %s, out %s)", model,
                                time.monotonic() - started, usage.total_token_count, usage.prompt_token_count,
                                usage.thoughts_token_count, usage.candidates_token_count)
                return response.text or ""
            except Exception as exc:  # noqa: BLE001 - classified below
                last_error = exc
                if _is(exc, _AUTH_MARKERS):
                    raise GeminiError("The Gemini API key was rejected. Create a new key in Google AI Studio.") from exc
                if _THINKING_MARKER in str(exc):
                    raised = _raise_thinking_level(model_config)
                    if raised is not None:
                        model_config = raised  # this model needs more thinking; retry it once more
                        continue
                if _is(exc, _TIMEOUT_MARKERS):
                    raise GeminiError(f"Gemini did not answer within {REQUEST_TIMEOUT_S}s") from exc
                if _is(exc, _RATE_MARKERS) and wait_s is not None:
                    logger.warning("Gemini rate limit on %s, retrying in %ss", model, wait_s)
                    time.sleep(wait_s)
                    continue
                logger.warning("Gemini call failed on %s (attempt %d): %s", model, attempt + 1, exc)
                break  # not retryable on this model: try the next one
    raise GeminiError(f"All Gemini models failed. Last error: {str(last_error)[:200]}")
