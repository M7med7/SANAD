"""
Extraction data model, merge logic and the cable workbook extractor.

Document reading lives in core.text_extract (text) and core.ai_extract (Gemini),
orchestrated by core.pipelines.document_extractor.
"""
from __future__ import annotations

import io
import os
import re
import logging
import warnings
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from core.models import CableRun
from core.pv_calcs import normalize_voc_temp_coeff

# Suppress noisy logs
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "1"
warnings.filterwarnings("ignore")
logging.getLogger("ppocr").setLevel(logging.ERROR)
logging.getLogger("paddle").setLevel(logging.ERROR)

logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------
def _normalize_model(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _dxf_to_images(dxf_bytes: bytes, dpi: int = 300, max_pages: int = 3) -> List[bytes]:
    """
    Render DXF to PNG images for vision/OCR.
    Soft-dependency on ezdxf + matplotlib; returns [] on any failure.
    """
    try:
        import ezdxf
        from ezdxf.addons.drawing import matplotlib as ezdxf_matplotlib
        import matplotlib.pyplot as plt
    except Exception:
        return []

    images: List[bytes] = []
    try:
        doc = ezdxf.readzip(io.BytesIO(dxf_bytes)) if dxf_bytes[:2] == b"PK" else ezdxf.read(io.BytesIO(dxf_bytes))
        msp = doc.modelspace()
        fig = plt.figure()
        ax = fig.add_axes([0, 0, 1, 1])
        ctx = ezdxf_matplotlib.MatplotlibBackend(ax)
        ezdxf.addons.drawing.RenderContext(doc).set_current_layout(msp)
        ezdxf.addons.drawing.Drawing.render_layout(msp, ctx)
        # adjust size for DPI
        fig.set_dpi(dpi)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, transparent=True)
        buf.seek(0)
        images.append(buf.getvalue())
        plt.close(fig)
    except Exception:
        return []

    return images[:max_pages]


# -------------------------------------------------------------------
# Extraction Result Models
# -------------------------------------------------------------------
@dataclass
class InverterInfo:
    """Individual inverter information."""
    model: Optional[str] = None
    manufacturer: Optional[str] = None
    capacity_kw: Optional[float] = None
    count: int = 1


@dataclass
class SLDExtraction:
    """Data extracted from Single Line Diagram."""
    system_capacity_kw: Optional[float] = None
    inverter_model: Optional[str] = None
    inverter_manufacturer: Optional[str] = None
    inverter_dc_max_voltage_v: Optional[float] = None
    inverter_count: Optional[int] = None
    inverter_capacity_kw: Optional[float] = None
    inverter_total_ac_kw: Optional[float] = None  # sum over mixed inverter sizes
    inverters: List[InverterInfo] = field(default_factory=list)
    modules_per_string: Optional[int] = None
    strings_per_mppt: Optional[int] = None
    total_strings: Optional[int] = None
    total_modules: Optional[int] = None
    dc_cable_size_mm2: Optional[float] = None
    ac_cable_size_mm2: Optional[float] = None
    dc_fuse_rating_a: Optional[float] = None
    ac_breaker_rating_a: Optional[float] = None
    pv_module_model: Optional[str] = None
    pv_module_power_w: Optional[float] = None
    confidence: float = 0.0
    source: str = "unknown"
    raw_text: str = ""
    notes: str = ""


@dataclass
class PVModuleExtraction:
    """Data extracted from PV module datasheet."""
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    pmax_w: Optional[float] = None
    voc_v: Optional[float] = None
    isc_a: Optional[float] = None
    vmp_v: Optional[float] = None
    imp_a: Optional[float] = None
    temp_coeff_voc: Optional[float] = None
    temp_coeff_pmax: Optional[float] = None
    max_system_voltage_v: Optional[float] = None
    confidence: float = 0.0
    source: str = "unknown"
    notes: str = ""


@dataclass
class InverterExtraction:
    """Data extracted from inverter datasheet."""
    manufacturer: Optional[str] = None
    model: Optional[str] = None
    dc_max_voltage_v: Optional[float] = None
    mppt_voltage_min_v: Optional[float] = None
    mppt_voltage_max_v: Optional[float] = None
    mppt_count: Optional[int] = None
    count: Optional[int] = None  # number of inverters of this model, if stated
    strings_per_mppt: Optional[int] = None
    ac_rated_power_kw: Optional[float] = None
    max_efficiency: Optional[float] = None
    confidence: float = 0.0
    source: str = "unknown"
    notes: str = ""


@dataclass
class CableExtraction:
    """Data extracted from cable sizing calculations."""
    dc_cable_size_mm2: Optional[float] = None
    ac_cable_size_mm2: Optional[float] = None
    dc_voltage_drop_percent: Optional[float] = None
    ac_voltage_drop_percent: Optional[float] = None
    total_voltage_drop_percent: Optional[float] = None
    ac_runs: List[CableRun] = field(default_factory=list)
    ac_operating_voltage_v: Optional[float] = None
    confidence: float = 0.0
    notes: str = ""


@dataclass
class MergedExtraction:
    """Combined extraction from all documents."""
    # System
    system_capacity_kw: Optional[float] = None
    location: Optional[str] = None
    tmin_c: Optional[float] = None
    tmax_c: Optional[float] = None
    
    # PV Module
    module_model: Optional[str] = None
    module_pmax_w: Optional[float] = None
    module_voc_v: Optional[float] = None
    module_isc_a: Optional[float] = None
    module_vmp_v: Optional[float] = None
    module_imp_a: Optional[float] = None
    temp_coeff_voc: Optional[float] = None
    
    # Inverter
    inverter_model: Optional[str] = None
    inverter_dc_max_voltage_v: Optional[float] = None
    inverter_mppt_min_v: Optional[float] = None
    inverter_mppt_max_v: Optional[float] = None
    inverter_ac_power_kw: Optional[float] = None  # one unit
    inverter_count: Optional[int] = None
    inverter_total_ac_kw: Optional[float] = None  # whole plant, handles mixed sizes
    mppt_count: Optional[int] = None
    
    # String Configuration
    modules_per_string: Optional[int] = None
    strings_per_mppt: Optional[int] = None
    total_strings: Optional[int] = None
    total_modules: Optional[int] = None
    # Environment
    current_wind_speed: Optional[float] = None  # km/h
    max_wind_speed: Optional[float] = None      # km/h
    
    # Cables
    dc_cable_size_mm2: Optional[float] = None
    ac_cable_size_mm2: Optional[float] = None
    dc_voltage_drop_percent: Optional[float] = None
    ac_voltage_drop_percent: Optional[float] = None
    ac_cable_runs: List[CableRun] = field(default_factory=list)
    ac_operating_voltage_v: Optional[float] = None

    # Raw coefficient as extracted, kept so the UI can flag a rejected value
    temp_coeff_voc_raw: Optional[float] = None
    # Inputs filled with typical engineering values (see core.fill_gaps)
    assumed_fields: List[str] = field(default_factory=list)

    # Metadata
    confidence: float = 0.0
    notes: str = ""


# -------------------------------------------------------------------
# Cable Extractor (Excel)
# -------------------------------------------------------------------
class CableExtractor:
    """Extracts voltage-drop data from cable sizing Excel files."""

    def extract(self, df=None, file_bytes: Optional[bytes] = None) -> CableExtraction:
        """
        Prefer the structured AC workbook parser (per-run, recomputed VD);
        fall back to scanning generic "voltage drop" columns of `df`.
        """
        result = CableExtraction()
        if file_bytes:
            try:
                from core.parsers.ac_cable_sizing import parse_ac_cable_workbook

                runs, voltage = parse_ac_cable_workbook(file_bytes)
                result.ac_runs = runs
                result.ac_operating_voltage_v = voltage
                result.ac_voltage_drop_percent = _worst_ac_path_vd(runs)
                result.total_voltage_drop_percent = result.ac_voltage_drop_percent
                result.confidence = 0.9
                result.notes = f"Parsed {len(runs)} AC runs at {voltage:.0f} V"
                return result
            except ValueError as exc:
                logger.info("Structured cable parse not applicable: %s", exc)
            except Exception as exc:  # noqa: BLE001 - fall back to the generic scan
                logger.warning("Structured cable parse failed: %s", exc)

        if df is None or (hasattr(df, "empty") and df.empty):
            result.notes = result.notes or "No cable sizing data provided"
            return result

        try:
            df = df.copy()
            df.columns = [str(c) for c in df.columns]
            for col in df.columns:
                col_lower = col.lower()
                is_vd = "voltage drop" in col_lower or "vd%" in col_lower or "vd (%)" in col_lower
                if not is_vd:
                    continue
                vals = pd.to_numeric(df[col], errors="coerce").dropna()
                if vals.empty:
                    continue
                worst = float(vals.max())
                if re.search(r"\bdc\b", col_lower):
                    result.dc_voltage_drop_percent = max(worst, result.dc_voltage_drop_percent or 0.0)
                else:
                    result.ac_voltage_drop_percent = max(worst, result.ac_voltage_drop_percent or 0.0)

            parts = [v for v in (result.dc_voltage_drop_percent, result.ac_voltage_drop_percent) if v is not None]
            result.total_voltage_drop_percent = sum(parts) if parts else None
            result.confidence = 0.6 if parts else 0.2
            result.notes = "Generic voltage-drop columns" if parts else "No voltage-drop columns found"
        except Exception as exc:  # noqa: BLE001 - reported in notes and logs
            result.notes = f"Extraction error: {exc}"
            logger.error("Cable extraction failed: %s", exc)
        return result


def _worst_ac_path_vd(runs: List[CableRun]) -> Optional[float]:
    """Largest cumulative inverter → combiner → MDB voltage drop (workbook values)."""
    feeder = {r.source: r.stated_vd_pct for r in runs if r.segment == "combiner_to_mdb"}
    paths = [r.stated_vd_pct + feeder.get(r.target, 0.0) for r in runs if r.segment == "inverter_to_combiner"]
    if paths:
        return max(paths)
    return max((r.stated_vd_pct for r in runs), default=None)


# -------------------------------------------------------------------
# Validation Function
# -------------------------------------------------------------------
def validate_extraction(merged: MergedExtraction) -> MergedExtraction:
    """Normalise the Voc temperature coefficient to negative 1/°C (or None if implausible)."""
    raw = merged.temp_coeff_voc_raw if merged.temp_coeff_voc_raw is not None else merged.temp_coeff_voc
    merged.temp_coeff_voc_raw = raw
    merged.temp_coeff_voc = normalize_voc_temp_coeff(raw, merged.module_voc_v)
    return merged


# -------------------------------------------------------------------
# Final Merge Function
# -------------------------------------------------------------------
def merge_extractions(
    sld: SLDExtraction,
    pv_module: PVModuleExtraction,
    inverter: InverterExtraction,
    cables: CableExtraction,
    location: str,
    tmin: float,
    tmax: float,
    current_wind: float = None,
    max_wind: float = None,
) -> MergedExtraction:
    """Merge all extractions into a single unified structure.

    Notes:
    - Be defensive: different extractors use slightly different field names.
    - Prefer SLD values, then vision/OCR module/inverter, then cable/BoM fallbacks.
    """
    merged = MergedExtraction()

    # Basic metadata
    merged.location = location or getattr(sld, "location", None)
    merged.tmin_c = tmin if tmin is not None else getattr(sld, "tmin_c", None)
    merged.tmax_c = tmax if tmax is not None else getattr(sld, "tmax_c", None)
    merged.current_wind_speed = current_wind
    merged.max_wind_speed = max_wind

    # --- PV module ---
    # model / electricals
    merged.module_model = getattr(pv_module, "model", None) or getattr(sld, "pv_module_model", None)
    merged.module_pmax_w = getattr(pv_module, "pmax_w", None) or getattr(pv_module, "module_pmax_w", None) or getattr(sld, "pv_module_power_w", None)
    merged.module_voc_v = getattr(pv_module, "voc_v", None) or getattr(pv_module, "module_voc_v", None)
    merged.module_isc_a = getattr(pv_module, "isc_a", None) or getattr(pv_module, "module_isc_a", None)
    merged.module_vmp_v = getattr(pv_module, "vmp_v", None) or getattr(pv_module, "module_vmp_v", None)
    merged.module_imp_a = getattr(pv_module, "imp_a", None) or getattr(pv_module, "module_imp_a", None)

    # temperature coefficient: keep the raw value; validate_extraction normalises it once
    temp_coeff = None
    for name in ("temp_coeff_voc", "temp_coeff_voc_percent_c", "temp_coeff"):
        temp_coeff = getattr(pv_module, name, None)
        if temp_coeff is not None:
            break
    if temp_coeff is None:
        temp_coeff = getattr(sld, "temp_coeff_voc", None)
    try:
        merged.temp_coeff_voc_raw = float(temp_coeff) if temp_coeff is not None else None
    except (TypeError, ValueError):
        merged.temp_coeff_voc_raw = None

    # --- Inverter ---
    merged.inverter_model = getattr(inverter, "model", None) or getattr(sld, "inverter_model", None)
    # DC max voltage (support various names)
    merged.inverter_dc_max_voltage_v = (
        getattr(inverter, "dc_max_voltage_v", None)
        or getattr(inverter, "inverter_dc_max_v", None)
        or getattr(sld, "inverter_vmax", None)
    )
    # MPPT min/max (support variants)
    merged.inverter_mppt_min_v = (
        getattr(inverter, "mppt_voltage_min_v", None)
        or getattr(inverter, "dc_mppt_voltage_min_v", None)
        or getattr(inverter, "mppt_min_v", None)
    )
    merged.inverter_mppt_max_v = (
        getattr(inverter, "mppt_voltage_max_v", None)
        or getattr(inverter, "dc_mppt_voltage_max_v", None)
        or getattr(inverter, "mppt_max_v", None)
    )
    merged.inverter_ac_power_kw = getattr(inverter, "ac_rated_power_kw", None) or getattr(inverter, "ac_power_kw", None) or getattr(sld, "inverter_capacity_kw", None)
    # The SLD describes the whole plant; a datasheet describes one unit.
    merged.inverter_count = getattr(sld, "inverter_count", None) or getattr(inverter, "count", None)
    merged.inverter_total_ac_kw = getattr(sld, "inverter_total_ac_kw", None)
    merged.mppt_count = getattr(inverter, "mppt_count", None) or getattr(sld, "mppt_count", None)

    # --- String configuration (prefer SLD) ---
    merged.modules_per_string = getattr(sld, "modules_per_string", None) or getattr(pv_module, "modules_per_string", None) or getattr(pv_module, "mps", None)
    merged.strings_per_mppt = getattr(sld, "strings_per_mppt", None) or getattr(inverter, "strings_per_mppt", None)
    merged.total_strings = getattr(sld, "total_strings", None)
    merged.total_modules = getattr(sld, "total_modules", None)

    # --- Cables / voltage drop ---
    merged.dc_cable_size_mm2 = getattr(cables, "dc_cable_size_mm2", None) or getattr(sld, "dc_cable_size_mm2", None)
    merged.ac_cable_size_mm2 = getattr(cables, "ac_cable_size_mm2", None) or getattr(sld, "ac_cable_size_mm2", None)
    merged.dc_voltage_drop_percent = getattr(cables, "dc_voltage_drop_percent", None) or getattr(cables, "dc_voltage_drop_pct", None)
    merged.ac_voltage_drop_percent = getattr(cables, "ac_voltage_drop_percent", None) or getattr(cables, "ac_voltage_drop_pct", None)
    merged.ac_cable_runs = list(getattr(cables, "ac_runs", None) or [])
    merged.ac_operating_voltage_v = getattr(cables, "ac_operating_voltage_v", None)

    # --- DC system capacity ---
    # SLD value first, else module Pmax × module count. Never fall back to the
    # inverter AC rating: that makes the DC/AC ratio meaningless.
    merged.system_capacity_kw = getattr(sld, "system_capacity_kw", None)
    if merged.system_capacity_kw is None and merged.module_pmax_w:
        total_modules = getattr(sld, "total_modules", None)
        if not total_modules and merged.total_strings and merged.modules_per_string:
            total_modules = merged.total_strings * merged.modules_per_string
        if total_modules:
            merged.system_capacity_kw = merged.module_pmax_w * total_modules / 1000.0

    # confidence: average of source confidences where available
    confs = []
    for src in (getattr(sld, "confidence", None), getattr(pv_module, "confidence", None), getattr(inverter, "confidence", None), getattr(cables, "confidence", None)):
        if src is not None:
            try:
                confs.append(float(src))
            except Exception:
                pass
    merged.confidence = sum(confs) / len(confs) if confs else 0.0

    # notes: combine short summaries if present
    notes = []
    for obj in (sld, pv_module, inverter, cables):
        if not obj:
            continue
        n = getattr(obj, "notes", None) or getattr(obj, "notes", "")
        if n:
            notes.append(n)
    merged.notes = " | ".join(notes) if notes else ""

    return validate_extraction(merged)
