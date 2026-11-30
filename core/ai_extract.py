"""
Lean Gemini extraction: ask only for the fields the document text did not give.

Token and latency choices (measured on the System 1 SLD, Nov 2026):
  - The old path (4096 px PNG, open-ended prompt, default thinking) used
    9,115 tokens (6,882 of them thinking), took 488 s and got 2/7 values right.
  - Here: the PDF is sent natively (vector text stays readable), at most
    MAX_PAGES pages; thinking is MINIMAL; output is schema-constrained JSON;
    the prompt asks for the best reading and null only when the value is absent.
"""
from __future__ import annotations

import json
import logging
from typing import Dict, Iterable, Optional

from core.gemini_client import generate

logger = logging.getLogger(__name__)

MAX_PAGES = 3
DXF_RENDER_DPI = 150

# field -> (JSON type, short description shown to the model)
FIELDS: Dict[str, Dict[str, tuple]] = {
    "sld": {
        "system_capacity_kw": ("number", "total DC capacity in kWp"),
        "pv_module_power_w": ("number", "rated power of one PV module in W"),
        "total_modules": ("integer", "total number of PV modules"),
        "modules_per_string": ("integer", "modules connected in series in one string"),
        "total_strings": ("integer", "total number of strings"),
        "strings_per_mppt": ("integer", "strings per MPPT input"),
        "inverter_count": ("integer", "total number of inverters"),
        "inverter_total_ac_kw": ("number", "sum of all inverter AC ratings in kW"),
        "inverter_model": ("string", "most common inverter model code"),
        "pv_module_model": ("string", "PV module model code"),
        "inverter_dc_max_voltage_v": ("number", "inverter maximum DC input voltage in V"),
    },
    "pv": {
        "pmax_w": ("number", "STC maximum power in W"),
        "voc_v": ("number", "STC open-circuit voltage in V"),
        "isc_a": ("number", "STC short-circuit current in A"),
        "vmp_v": ("number", "STC maximum-power voltage in V"),
        "imp_a": ("number", "STC maximum-power current in A"),
        "temp_coeff_voc": ("number", "temperature coefficient of Voc in %/°C, as printed (e.g. -0.25)"),
        "temp_coeff_pmax": ("number", "temperature coefficient of Pmax in %/°C, as printed"),
        "max_system_voltage_v": ("number", "maximum system voltage in V"),
        "model": ("string", "module model code"),
    },
    "inverter": {
        "dc_max_voltage_v": ("number", "maximum DC input voltage in V"),
        "mppt_voltage_min_v": ("number", "MPPT operating voltage range minimum in V"),
        "mppt_voltage_max_v": ("number", "MPPT operating voltage range maximum in V"),
        "mppt_count": ("integer", "number of MPP trackers"),
        "strings_per_mppt": ("integer", "inputs/strings per MPPT"),
        "ac_rated_power_kw": ("number", "rated AC output power in kW"),
        "model": ("string", "inverter model code"),
    },
}
_DOC_NAMES = {"sld": "PV single-line diagram", "pv": "PV module datasheet", "inverter": "inverter datasheet"}


def _document_part(file_bytes: bytes, file_name: Optional[str]):
    from google.genai import types

    if (file_name or "").lower().endswith(".dxf"):
        from core.pipelines.extraction_pipeline import _dxf_to_images

        images = _dxf_to_images(file_bytes, dpi=DXF_RENDER_DPI, max_pages=1)
        if not images:
            raise ValueError("DXF could not be rendered")
        return types.Part.from_bytes(data=images[0], mime_type="image/png")

    import fitz

    with fitz.open(stream=file_bytes, filetype="pdf") as src:
        if src.page_count > MAX_PAGES:
            trimmed = fitz.open()
            trimmed.insert_pdf(src, from_page=0, to_page=MAX_PAGES - 1)
            file_bytes = trimmed.tobytes()
            trimmed.close()
    return types.Part.from_bytes(data=file_bytes, mime_type="application/pdf")


def _schema(field_names: Iterable[str], doc_type: str) -> dict:
    spec = FIELDS[doc_type]
    return {"type": "object",
            "properties": {f: {"type": spec[f][0], "nullable": True} for f in field_names}}


def _prompt(field_names: Iterable[str], doc_type: str, target_wp: Optional[float]) -> str:
    spec = FIELDS[doc_type]
    lines = [f"- {f}: {spec[f][1]}" for f in field_names]
    column = (f"\nIf several module power classes are listed, use the {target_wp:g} W column."
              if doc_type == "pv" and target_wp else "")
    return (f"Read this {_DOC_NAMES[doc_type]}. Return the value printed in the document for each field. "
            f"If it is hard to read, give your best reading. Use null only if the document does not "
            f"contain the value at all.{column}\n"
            + "\n".join(lines))


def extract_fields(file_bytes: bytes, doc_type: str, field_names: Iterable[str],
                   file_name: Optional[str] = None, target_wp: Optional[float] = None) -> dict:
    """Ask Gemini for `field_names` only. Raises GeminiError on API problems."""
    from google.genai import types

    names = [f for f in field_names if f in FIELDS[doc_type]]
    if not names:
        return {}
    config = types.GenerateContentConfig(
        temperature=0,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
        response_mime_type="application/json",
        response_schema=_schema(names, doc_type),
    )
    text = generate([_document_part(file_bytes, file_name), _prompt(names, doc_type, target_wp)], config=config)
    try:
        data = json.loads(text) if text else {}
    except json.JSONDecodeError:
        logger.warning("Gemini returned non-JSON despite schema: %s", text[:200])
        return {}
    return {k: v for k, v in data.items() if k in names and v not in (None, "")}
