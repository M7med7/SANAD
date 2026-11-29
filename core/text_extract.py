"""
Deterministic (no-AI) extraction from document text.

Used when Gemini is unavailable, and to fill fields Gemini leaves empty.
Every value returned here was read from the document; anything that cannot
be found or is ambiguous is left as None for the user to confirm.
"""
from __future__ import annotations

import io
import logging
import re
from collections import Counter
from typing import List, Optional, Sequence

from core.pipelines.extraction_pipeline import (
    InverterExtraction,
    PVModuleExtraction,
    SLDExtraction,
)

logger = logging.getLogger(__name__)

SOURCE = "document_text"
_MINUS = "−–—"  # unicode minus / dashes used in datasheets
_UNITS = {"v", "a", "w", "wp", "kw", "kwp", "%", "%/°c", "%/℃", "%/k", "°c", "℃", "mv", "ma",
          "vdc", "vac", "kva", "va", "(v)", "[v]", "(a)", "[a]", "(w)", "[w]", "(wp)", "stc", "~", "-", "/"}
_INVERTER_MODEL_RE = re.compile(
    r"\b(SUN2000-[A-Z0-9]+(?:-[A-Z0-9]+)*|SG\d{2,4}[A-Z0-9]*(?:-[A-Z0-9]+)*|STP\s?\d+[A-Z0-9-]*"
    r"|MAX\s?\d+KTL[A-Z0-9-]*|MOD\s?\d+KTL[A-Z0-9-]*|Solis-[A-Z0-9-]+|GW\d+[A-Z0-9-]*)\b"
)
_MODULE_MODEL_RE = re.compile(
    r"\b(JAM\d{2}[A-Z0-9]+[-/][A-Z0-9/-]+|JKM\d{3}[A-Z0-9-]*|LR\d-[A-Z0-9/-]+|TSM-[A-Z0-9/.-]+"
    r"|CS\d[A-Z0-9]+-\d{3}[A-Z0-9]*|RSM\d+-[A-Z0-9/-]+|HiKu\d?\s?[A-Z0-9-]+)\b"
)


# -------------------------------------------------------------------
# Text sources
# -------------------------------------------------------------------
def pdf_text(file_bytes: bytes) -> str:
    """All selectable text from a PDF ('' for scanned PDFs or read errors)."""
    try:
        import fitz

        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            return "\n".join(page.get_text() or "" for page in doc)
    except Exception as exc:  # noqa: BLE001 - unreadable file means no text
        logger.warning("PDF text extraction failed: %s", exc)
        return ""


def dxf_text(file_bytes: bytes) -> str:
    """Text and MText content from a DXF drawing ('' on read errors)."""
    try:
        import ezdxf

        doc = ezdxf.read(io.StringIO(file_bytes.decode("utf-8", errors="ignore")))
        parts: List[str] = []
        for entity in doc.modelspace().query("TEXT MTEXT"):
            parts.append(entity.plain_text() if entity.dxftype() == "MTEXT" else entity.dxf.text)
        return "\n".join(p for p in parts if p)
    except Exception as exc:  # noqa: BLE001 - unreadable file means no text
        logger.warning("DXF text extraction failed: %s", exc)
        return ""


def document_text(file_bytes: bytes, file_name: Optional[str]) -> str:
    if (file_name or "").lower().endswith(".dxf"):
        return dxf_text(file_bytes)
    return pdf_text(file_bytes)


# -------------------------------------------------------------------
# Number helpers
# -------------------------------------------------------------------
def to_number(token: str) -> Optional[float]:
    """
    Parse datasheet numbers: '1,100' → 1100, '49,75' → 49.75, '1.926.990' → 1926.99,
    '−0.25' → -0.25.
    """
    t = token.strip()
    for ch in _MINUS:
        t = t.replace(ch, "-")
    t = t.replace(" ", "")
    if not re.fullmatch(r"[-+]?\d[\d.,]*", t):
        return None
    if t.count(".") > 1:  # 1.926.990 → keep the last dot as decimal point
        head, _, tail = t.rpartition(".")
        t = head.replace(".", "") + "." + tail
    if "," in t and "." in t:
        t = t.replace(",", "")
    elif "," in t:
        t = t.replace(",", "") if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+", t) else t.replace(",", ".")
    try:
        return float(t)
    except ValueError:
        return None


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def _values_after(text: str, label: str, max_values: int = 8, window: int = 220) -> List[float]:
    """
    Numbers that follow the first match of `label`, stopping at the next word
    that is not a unit (so a table row's values are returned in column order).
    """
    match = re.search(label, text, re.IGNORECASE)
    if not match:
        return []
    segment = text[match.end(): match.end() + window]
    values: List[float] = []
    for token in re.findall(r"[-+−–]?\d[\d.,]*|[^\s\d]+", segment):
        number = to_number(token)
        if number is not None:
            values.append(abs(number))
            if len(values) >= max_values:
                break
            continue
        word = token.lower().strip(":;")
        if not word or word in _UNITS or re.fullmatch(r"[()\[\]~/:\-±−–—]+", word):
            continue
        if values:
            break  # a real word after the numbers ends the row
        if len(word) > 2:
            break  # a word before any number: label did not lead a value row
    return values


def _first(text: str, labels: Sequence[str], lo: float, hi: float) -> Optional[float]:
    """First value after any of `labels` that lies in [lo, hi]."""
    for label in labels:
        for value in _values_after(text, label, max_values=1):
            if lo <= abs(value) <= hi:
                return value
    return None


def _column(values: List[float], index: Optional[int]) -> Optional[float]:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    if index is not None and index < len(values):
        return values[index]
    return None  # several power classes and no way to choose: leave for the user


def _most_common(regex: re.Pattern, text: str) -> Optional[str]:
    found = [m.replace(" ", "") for m in regex.findall(text)]
    return Counter(found).most_common(1)[0][0] if found else None


# -------------------------------------------------------------------
# Single-line diagram
# -------------------------------------------------------------------
def parse_sld_text(text: str) -> SLDExtraction:
    result = SLDExtraction(source=SOURCE)
    if not text.strip():
        result.notes = "No readable text in drawing"
        return result
    flat = _flat(text)

    result.pv_module_power_w = _first(flat, [r"modules?\s+size\s*:?", r"module\s+power\s*:?"], 100, 900)
    if result.pv_module_power_w is None:
        wp = re.search(r"\b(\d{3})\s*wp\b", flat, re.IGNORECASE)
        result.pv_module_power_w = float(wp.group(1)) if wp else None

    result.system_capacity_kw = _first(flat, [r"total\s+system\s+capacity\s*:?", r"system\s+(?:dc\s+)?capacity\s*:?"],
                                       1, 1_000_000)
    total_modules = _first(flat, [r"number\s+of\s+(?:pv\s+)?modules[^:\d]{0,25}:?"], 1, 1_000_000)
    if total_modules is None:
        # Schematics list one "Number of Total modules N" per array: sum them.
        per_array = re.findall(r"(?:number\s+of\s+)?total\s+(?:number\s+of\s+)?modules\s*:?\s*([\d,]+)", flat, re.IGNORECASE)
        counts = [to_number(c) for c in per_array]
        total_modules = sum(c for c in counts if c) or None
    result.total_modules = int(total_modules) if total_modules else None
    inverter_count = _first(flat, [r"total\s+inverters\s*:?", r"number\s+of\s+inverters\s*:?"], 1, 10_000)
    result.inverter_count = int(inverter_count) if inverter_count else None

    _parse_inverter_sizes(flat, result)
    result.inverter_model = _most_common(_INVERTER_MODEL_RE, flat)
    result.pv_module_model = _most_common(_MODULE_MODEL_RE, flat)
    result.inverter_dc_max_voltage_v = _first(
        flat, [r"max(?:imum)?\.?\s+(?:dc\s+)?input\s+voltage\s*:?"], 300, 1600)

    result.modules_per_string = _modules_per_string(flat)
    if result.total_modules and result.modules_per_string and result.total_modules % result.modules_per_string == 0:
        result.total_strings = result.total_modules // result.modules_per_string

    dc = re.search(r"(\d+(?:\.\d+)?)\s*mm2?\s*(?:red|black|solar|dc|pv)", flat, re.IGNORECASE) or \
        re.search(r"dc\s+strings?\s+cables?\s+(\d+(?:\.\d+)?)\s*mm", flat, re.IGNORECASE)
    result.dc_cable_size_mm2 = float(dc.group(1)) if dc else None

    found = [f for f in ("system_capacity_kw", "total_modules", "modules_per_string", "inverter_model",
                         "pv_module_power_w", "inverter_count") if getattr(result, f) is not None]
    result.confidence = round(len(found) / 6, 2)
    result.notes = f"Read {len(found)} of 6 key fields from drawing text"
    return result


def _parse_inverter_sizes(flat: str, result: SLDExtraction) -> None:
    """'10*(150) KW 1*(100) KW' → 11 inverters, 1600 kW total."""
    groups = re.findall(r"(\d+)\s*[*x×]\s*\(\s*(\d+(?:\.\d+)?)\s*(?:kw)?\s*\)", flat, re.IGNORECASE)
    if groups:
        count = sum(int(n) for n, _ in groups)
        total = sum(int(n) * float(kw) for n, kw in groups)
        result.inverter_total_ac_kw = total
        result.inverter_count = result.inverter_count or count
        sizes = {float(kw) for _, kw in groups}
        result.inverter_capacity_kw = sizes.pop() if len(sizes) == 1 else None
        return
    size = _first(flat, [r"inverter\s+size\s*:?"], 1, 10_000)
    if size:
        result.inverter_capacity_kw = size
        if result.inverter_count:
            result.inverter_total_ac_kw = size * result.inverter_count


def _modules_per_string(flat: str) -> Optional[int]:
    explicit = re.search(r"(\d{1,3})\s+(?:pv\s+)?(?:modules?|panels?)\s+(?:per|/)\s*string", flat, re.IGNORECASE) or \
        re.search(r"(?:modules?|panels?)\s+per\s+string\s*:?\s*(\d{1,3})", flat, re.IGNORECASE)
    if explicit:
        return int(explicit.group(1))
    # Per-inverter blocks: "Total Number of Cells : 306 … Number of Strings : 17" (cells = modules)
    pairs = re.findall(
        r"total\s+number\s+of\s+(?:cells|modules|panels)\s*:?\s*(\d+).{0,80}?number\s+of\s+strings\s*:?\s*(\d+)",
        flat, re.IGNORECASE)
    ratios = {int(m) / int(s) for m, s in pairs if int(s) > 0}
    if len(ratios) == 1:
        ratio = ratios.pop()
        if ratio.is_integer() and 4 <= ratio <= 40:
            return int(ratio)
    return None


# -------------------------------------------------------------------
# PV module datasheet
# -------------------------------------------------------------------
_PMAX = [r"(?:maximum|max\.?|rated|nominal|peak)\s+power(?!\s+(?:voltage|current|tolerance))\s*(?:\(\s*p\s*max\s*\)|\(pmpp\)|pmax)?",
         r"\bp\s*max\b"]
_VOC = [r"open[\s-]*circuit\s+voltage\s*(?:\(\s*voc\s*\))?", r"\bvoc\b(?!\s*\))"]
_ISC = [r"short[\s-]*circuit\s+current\s*(?:\(\s*isc\s*\))?", r"\bisc\b(?!\s*\))"]
_VMP = [r"(?:maximum|max\.?|optimum)\s+power\s+voltage\s*(?:\(\s*v\s*mpp?\s*\))?", r"\bv\s*mpp?\b"]
_IMP = [r"(?:maximum|max\.?|optimum)\s+power\s+current\s*(?:\(\s*i\s*mpp?\s*\))?", r"\bi\s*mpp?\b"]


def _row(flat: str, labels: Sequence[str], lo: float, hi: float) -> List[float]:
    for label in labels:
        values = [v for v in _values_after(flat, label) if lo <= v <= hi]
        if values:
            return values
    return []


def parse_pv_datasheet_text(text: str, target_wp: Optional[float] = None) -> PVModuleExtraction:
    result = PVModuleExtraction(source=SOURCE)
    if not text.strip():
        result.notes = "No readable text in datasheet"
        return result
    flat = _flat(text)

    pmax = _row(flat, _PMAX, 100, 900)
    index = None
    if target_wp and pmax:
        matches = [i for i, p in enumerate(pmax) if abs(p - target_wp) < 0.5]
        index = matches[0] if matches else None
    result.pmax_w = target_wp if index is not None else _column(pmax, None)
    result.voc_v = _column(_row(flat, _VOC, 10, 120), index)
    result.isc_a = _column(_row(flat, _ISC, 1, 30), index)
    result.vmp_v = _column(_row(flat, _VMP, 10, 120), index)
    result.imp_a = _column(_row(flat, _IMP, 1, 30), index)
    if result.vmp_v and result.voc_v and result.vmp_v >= result.voc_v:
        result.vmp_v = None  # labels collided; never keep an impossible pair

    result.temp_coeff_voc = _temp_coeff(flat, "voc")
    result.temp_coeff_pmax = _temp_coeff(flat, "pmax")
    result.max_system_voltage_v = _first(flat, [r"max(?:imum)?\.?\s+system\s+voltage\s*:?"], 600, 1600)
    result.model = _most_common(_MODULE_MODEL_RE, flat)

    found = [f for f in ("pmax_w", "voc_v", "isc_a", "vmp_v", "temp_coeff_voc") if getattr(result, f) is not None]
    result.confidence = round(len(found) / 5, 2)
    note = f"Read {len(found)} of 5 key fields from datasheet text"
    if len(pmax) > 1 and index is None:
        note += f"; {len(pmax)} power classes listed, select the installed one"
    result.notes = note
    return result


def _temp_coeff(flat: str, quantity: str) -> Optional[float]:
    """Temperature coefficient in %/°C as printed (e.g. -0.25)."""
    q = {"voc": r"(?:voc|open[\s-]*circuit\s+voltage)", "pmax": r"(?:pmax|p\s*max|maximum\s+power)"}[quantity]
    patterns = [
        rf"(?:temperature\s+)?coeff(?:icient)?s?\.?\s+(?:of\s+)?{q}\s*(?:\([^)]{{0,12}}\))?\s*:?\s*([-+{_MINUS}]?\s*\d+[.,]\d+)\s*%",
        rf"{q}\s+temp(?:erature)?\.?\s+coeff(?:icient)?\.?\s*:?\s*([-+{_MINUS}]?\s*\d+[.,]\d+)\s*%",
        rf"temperature\s+coefficients?.{{0,160}}?{q}\s*\)?\s*:?\s*([-+{_MINUS}]?\s*\d+[.,]\d+)\s*%",
    ]
    for pattern in patterns:
        match = re.search(pattern, flat, re.IGNORECASE)
        if match:
            value = to_number(match.group(1).replace(" ", ""))
            if value is not None and 0.05 <= abs(value) <= 1.0:
                return -abs(value)
    return None


# -------------------------------------------------------------------
# Inverter datasheet
# -------------------------------------------------------------------
def parse_inverter_datasheet_text(text: str) -> InverterExtraction:
    result = InverterExtraction(source=SOURCE)
    if not text.strip():
        result.notes = "No readable text in datasheet"
        return result
    flat = _flat(text)

    result.dc_max_voltage_v = _first(flat, [
        r"max(?:imum)?\.?\s+(?:dc\s+|pv\s+)?input\s+voltage\s*(?:\(\s*v\s*\))?",
        r"max(?:imum)?\.?\s+(?:pv\s+|dc\s+)voltage\s*:?",
    ], 300, 1600)

    for label in (r"mpp(?:t)?\s+operating\s+voltage\s+range", r"operating\s+voltage\s+range",
                  r"mpp(?:t)?\s+voltage\s+range", r"mppt\s+range"):
        values = [v for v in _values_after(flat, label, max_values=2) if 50 <= v <= 1600]
        if len(values) == 2 and values[0] < values[1]:
            result.mppt_voltage_min_v, result.mppt_voltage_max_v = values
            break

    mppt = _first(flat, [r"number\s+of\s+(?:independent\s+)?mpp(?:t)?(?:\s+trackers?|s)?\s*:?",
                         r"no\.?\s+of\s+mppts?\s*:?", r"mppt\s+number\s*:?"], 1, 30)
    result.mppt_count = int(mppt) if mppt else None
    per_mppt = _first(flat, [r"(?:number\s+of\s+)?(?:pv\s+)?inputs?\s+per\s+mppt\s*:?",
                             r"strings?\s+per\s+mppt\s*:?"], 1, 10)
    result.strings_per_mppt = int(per_mppt) if per_mppt else None

    result.ac_rated_power_kw = _ac_power_kw(flat)
    result.model = _most_common(_INVERTER_MODEL_RE, flat)

    found = [f for f in ("dc_max_voltage_v", "mppt_voltage_min_v", "mppt_count", "ac_rated_power_kw")
             if getattr(result, f) is not None]
    result.confidence = round(len(found) / 4, 2)
    result.notes = f"Read {len(found)} of 4 key fields from datasheet text"
    return result


def _ac_power_kw(flat: str) -> Optional[float]:
    label = (r"(?:rated|nominal)\s+(?:ac\s+)?(?:active\s+)?(?:output\s+)?power(?:\s+@?\s*\d+\s*°?c)?"
             r"|rated\s+output\s+power|ac\s+nominal\s+power")
    match = re.search(rf"(?:{label})\s*:?\s*([\d.,]+)\s*(kw|w|kva|va)?", flat, re.IGNORECASE)
    if not match:
        return None
    value = to_number(match.group(1))
    if value is None:
        return None
    unit = (match.group(2) or "").lower()
    kw = value / 1000 if unit in ("w", "va") or (not unit and value > 2000) else value
    return kw if 1 <= kw <= 10_000 else None


# -------------------------------------------------------------------
# Entry point
# -------------------------------------------------------------------
def extract_from_text(file_bytes: bytes, doc_type: str, file_name: Optional[str] = None,
                      target_wp: Optional[float] = None):
    text = document_text(file_bytes, file_name)
    if doc_type == "sld":
        result = parse_sld_text(text)
    elif doc_type == "pv":
        result = parse_pv_datasheet_text(text, target_wp=target_wp)
    elif doc_type == "inverter":
        result = parse_inverter_datasheet_text(text)
    else:
        raise ValueError(f"Unknown doc_type: {doc_type}")
    if isinstance(result, SLDExtraction):
        result.raw_text = text[:20000]
    return result
