"""
Stage 2: AI Extraction + Compliance Review.
"""
from __future__ import annotations

import os
import logging
import warnings
import traceback
from dataclasses import replace
from typing import List, Optional

from dotenv import load_dotenv
load_dotenv()

os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "1"
warnings.filterwarnings("ignore")
logging.getLogger("ppocr").setLevel(logging.ERROR)
logging.getLogger("paddle").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

import streamlit as st
import pandas as pd

from core.state import (
    get_multiple_uploads,
    set_extraction,
    get_extraction,
    set_analysis_results,
    get_analysis,
)
from core.pipelines.extraction_pipeline import (
    MergedExtraction,
    CableExtraction,
    CableExtractor,
    merge_extractions,
    validate_extraction,
    SLDExtraction,
    PVModuleExtraction,
    InverterExtraction,
)
from core.pipelines.analysis_pipeline import (
    run_analysis_pipeline,
    Severity,
)
from core.fill_gaps import assumed_labels, complete_design
from core.pipelines.document_extractor import ExtractionSession, extract_document
from core.pipelines.bom_builder import build_bom_from_extraction
from core.pipelines.bom_generator import generate_bom_file


def render_stage2():
    """Render Stage 2: Extraction → Confirm values → Review."""
    st.markdown('<div class="sg-h2">Design Review</div>', unsafe_allow_html=True)

    if st.session_state.get("extraction_complete"):
        _render_review_results()
    elif st.session_state.get("pending_merged") is not None:
        _render_confirm_step()
    else:
        _render_extraction_step()


def _render_extraction_step():
    """Show which documents were provided and start the analysis."""
    st.markdown("### Document Analysis")

    upload_info = [
        ("sld", "SLD", True),
        ("pv_datasheet", "PV Datasheet", False),
        ("inverter_datasheet", "Inverter Datasheet", False),
        ("cable_sizing", "Cable Sizing", False),
    ]
    cols = st.columns(4)
    for i, (key, name, required) in enumerate(upload_info):
        with cols[i]:
            files = get_multiple_uploads(key)
            if files:
                st.success(f"✓ {name}")
                st.caption(f"{len(files)} file(s)")
            elif required:
                st.error(f"✗ {name}")
            else:
                st.info(f"{name}")
                st.caption("Not provided: typical values will be used")

    st.markdown("---")
    if st.button("🔬 Analyze Documents", type="primary", use_container_width=True):
        _run_extraction_with_progress()


def _pick_file(files: list, preferred_exts=("dxf", "pdf")) -> dict:
    """Prefer DXF over PDF for the SLD; otherwise the first file with content."""
    if not files:
        return {}
    for ext in preferred_exts:
        for f in files:
            if f.get("name", "").lower().endswith(f".{ext}"):
                return f
    return next((f for f in files if f.get("bytes")), files[0])


def _extract_many(session: ExtractionSession, files: list, doc_type: str, label: str,
                  log, target_wp: Optional[float] = None) -> list:
    results = []
    for i, f in enumerate(files):
        if not f.get("bytes"):
            continue
        try:
            result, source = extract_document(session, f["bytes"], doc_type, f.get("name"),
                                              target_wp=target_wp)
            results.append(result)
            st.session_state["extraction_sources"][f"{label} {i + 1}"] = source
            log.append(f"✅ {label} {i + 1}: {result.notes or 'read'}")
        except Exception as e:  # noqa: BLE001 - one bad file must not stop the run
            logger.exception("%s extraction failed", label)
            log.append(f"⚠️ {label} {i + 1}: could not be read ({str(e)[:80]})")
    return results


def _run_extraction_with_progress():
    """Extract every document, merge, and hand over to the confirmation step."""
    progress = st.progress(0, text="Starting extraction...")
    session = ExtractionSession()
    st.session_state["extraction_sources"] = {}
    log: list = []

    try:
        # ===== STEP 1: SLD =====
        progress.progress(10, text="[1/4] Processing SLD...")
        sld = _pick_file(get_multiple_uploads("sld"))
        sld_data = SLDExtraction()
        if sld.get("bytes"):
            found = _extract_many(session, [sld], "sld", "SLD", log)
            sld_data = found[0] if found else sld_data

        # ===== STEP 2: PV datasheets (pick the power class shown on the SLD) =====
        progress.progress(30, text="[2/4] Processing PV Datasheets...")
        pv_list = _extract_many(session, get_multiple_uploads("pv_datasheet") or [], "pv",
                                "PV datasheet", log, target_wp=sld_data.pv_module_power_w)
        pv_data = _merge_pv_extractions(pv_list)

        # ===== STEP 3: Inverter datasheets =====
        progress.progress(55, text="[3/4] Processing Inverter Datasheets...")
        inv_list = _extract_many(session, get_multiple_uploads("inverter_datasheet") or [], "inverter",
                                 "Inverter datasheet", log)
        inverter_data = _merge_inverter_extractions(inv_list)

        # ===== STEP 4: Cable sizing =====
        progress.progress(75, text="[4/4] Processing Cable Sizing...")
        cable_data = CableExtraction()
        extractor = CableExtractor()
        for cable_file in get_multiple_uploads("cable_sizing") or []:
            parsed = extractor.extract(df=cable_file.get("df"), file_bytes=cable_file.get("bytes"))
            if parsed.ac_runs or parsed.ac_voltage_drop_percent is not None or parsed.dc_voltage_drop_percent is not None:
                cable_data = parsed
                if parsed.ac_runs:
                    break  # a fully parsed AC workbook wins over generic columns
        log.append(f"✅ Cable sizing: {cable_data.notes}")

        # ===== MERGE =====
        progress.progress(90, text="Merging extractions...")
        merged = merge_extractions(
            sld=sld_data,
            pv_module=pv_data,
            inverter=inverter_data,
            cables=cable_data,
            location=st.session_state.get("place", ""),
            tmin=st.session_state.get("tmin"),
            tmax=st.session_state.get("tmax"),
            current_wind=st.session_state.get("current_wind_speed"),
            max_wind=st.session_state.get("max_wind_speed"),
        )
        if merged.inverter_total_ac_kw is None and merged.inverter_ac_power_kw and merged.inverter_count:
            merged.inverter_total_ac_kw = merged.inverter_ac_power_kw * merged.inverter_count

        progress.progress(100, text="✅ Documents read")
        st.session_state["extraction_log"] = log
        st.session_state["pending_merged"] = complete_design(merged)
        st.rerun()

    except Exception as e:  # noqa: BLE001 - surfaced to the user with a trace
        progress.empty()
        logger.exception("Extraction failed")
        st.error(f"❌ Extraction failed: {str(e)}")
        st.code(traceback.format_exc())


# -------------------------------------------------------------------
# Confirmation step: every value is shown, editable, before the review runs
# -------------------------------------------------------------------
_TYPICAL_HELP = "Typical value: not found in the uploaded documents. Edit it if you know the actual value."


def _num(label: str, value, key: str, step: float = 0.1, fmt: str = "%.2f", required: bool = False,
         typical: bool = False):
    shown = f"{label} *" if required else label
    return st.number_input(shown, value=value, step=step, format=fmt, key=key,
                           help=_TYPICAL_HELP if typical else None)


def _int(label: str, value, key: str, required: bool = False, typical: bool = False):
    shown = f"{label} *" if required else label
    return st.number_input(shown, value=int(value) if value is not None else None, step=1, format="%d",
                           key=key, min_value=0, help=_TYPICAL_HELP if typical else None)


def _render_confirm_step():
    merged: MergedExtraction = st.session_state["pending_merged"]
    st.markdown("### Confirm design values")
    st.caption("Values read from your documents. Check them, adjust anything you know better, then run the "
               "review. Fields marked * drive the voltage checks.")

    typical = set(merged.assumed_fields or [])
    if typical:
        st.caption("Typical values used for: " + ", ".join(assumed_labels(merged)))

    tc_pct = merged.temp_coeff_voc * 100 if merged.temp_coeff_voc is not None else merged.temp_coeff_voc_raw

    with st.form("confirm_values"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**PV module**")
            module_model = st.text_input("Model", value=merged.module_model or "", key="cf_module_model")
            pmax = _num("Pmax (W)", merged.module_pmax_w, "cf_pmax", step=5.0, fmt="%.0f", typical="module_pmax_w" in typical)
            voc = _num("Voc (V)", merged.module_voc_v, "cf_voc", required=True, typical="module_voc_v" in typical)
            vmp = _num("Vmp (V)", merged.module_vmp_v, "cf_vmp", typical="module_vmp_v" in typical)
            isc = _num("Isc (A)", merged.module_isc_a, "cf_isc", typical="module_isc_a" in typical)
            tc = _num("Voc temp. coefficient (%/°C)", tc_pct, "cf_tc", step=0.01, fmt="%.3f", typical="temp_coeff_voc" in typical)
        with c2:
            st.markdown("**Inverter**")
            inverter_model = st.text_input("Model", value=merged.inverter_model or "", key="cf_inv_model")
            vmax = _num("DC max voltage (V)", merged.inverter_dc_max_voltage_v, "cf_vmax", step=50.0,
                        fmt="%.0f", required=True, typical="inverter_dc_max_voltage_v" in typical)
            mppt_min = _num("MPPT min (V)", merged.inverter_mppt_min_v, "cf_mppt_min", step=10.0, fmt="%.0f", typical="inverter_mppt_min_v" in typical)
            mppt_max = _num("MPPT max (V)", merged.inverter_mppt_max_v, "cf_mppt_max", step=10.0, fmt="%.0f", typical="inverter_mppt_max_v" in typical)
            inv_count = _int("Number of inverters", merged.inverter_count, "cf_inv_count", typical="inverter_count" in typical)
            total_ac = _num("Total inverter AC power (kW)", merged.inverter_total_ac_kw, "cf_total_ac",
                            step=10.0, fmt="%.1f", typical="inverter_total_ac_kw" in typical)
        with c3:
            st.markdown("**Array and site**")
            mps = _int("Modules per string", merged.modules_per_string, "cf_mps", required=True, typical="modules_per_string" in typical)
            strings = _int("Total strings", merged.total_strings, "cf_strings", typical="total_strings" in typical)
            capacity = _num("DC capacity (kWp)", merged.system_capacity_kw, "cf_capacity", step=10.0, fmt="%.1f", typical="system_capacity_kw" in typical)
            tmin = _num("Design Tmin (°C)", merged.tmin_c, "cf_tmin", step=0.5, fmt="%.1f", required=True, typical="tmin_c" in typical)
            tmax = _num("Design Tmax (°C)", merged.tmax_c, "cf_tmax", step=0.5, fmt="%.1f", typical="tmax_c" in typical)

        submitted = st.form_submit_button("Run design review →", type="primary", use_container_width=True)

    with st.expander("Extraction details", expanded=False):
        for line in st.session_state.get("extraction_log", []):
            st.write(line)
        sources = st.session_state.get("extraction_sources", {})
        if sources:
            st.caption("Read with: " + ", ".join(f"{doc}: {src}" for doc, src in sources.items()))
        if merged.ac_cable_runs:
            st.caption(f"AC cable workbook: {len(merged.ac_cable_runs)} runs at {merged.ac_operating_voltage_v:.0f} V")

    if st.button("↺ Read documents again", use_container_width=True):
        st.session_state["pending_merged"] = None
        st.rerun()

    if submitted:
        edited = {
            "module_model": module_model.strip() or None, "module_pmax_w": pmax, "module_voc_v": voc,
            "module_vmp_v": vmp, "module_isc_a": isc, "inverter_model": inverter_model.strip() or None,
            "inverter_dc_max_voltage_v": vmax, "inverter_mppt_min_v": mppt_min, "inverter_mppt_max_v": mppt_max,
            "inverter_count": inv_count, "inverter_total_ac_kw": total_ac, "modules_per_string": mps,
            "total_strings": strings, "system_capacity_kw": capacity, "tmin_c": tmin, "tmax_c": tmax,
        }
        # A value the user changed is theirs, not a typical value any more.
        still_typical = [f for f in merged.assumed_fields
                         if f not in edited or edited[f] == getattr(merged, f)]
        if "temp_coeff_voc" in merged.assumed_fields and tc != tc_pct:
            still_typical = [f for f in still_typical if f != "temp_coeff_voc"]
        confirmed = replace(
            merged,
            module_model=module_model.strip() or None,
            module_pmax_w=pmax, module_voc_v=voc, module_vmp_v=vmp, module_isc_a=isc,
            temp_coeff_voc=None, temp_coeff_voc_raw=tc,
            inverter_model=inverter_model.strip() or None,
            inverter_dc_max_voltage_v=vmax, inverter_mppt_min_v=mppt_min, inverter_mppt_max_v=mppt_max,
            inverter_count=int(inv_count) if inv_count is not None else None,
            inverter_total_ac_kw=total_ac,
            modules_per_string=int(mps) if mps is not None else None,
            total_strings=int(strings) if strings is not None else None,
            system_capacity_kw=capacity, tmin_c=tmin, tmax_c=tmax,
            assumed_fields=still_typical,
        )
        _run_analysis(complete_design(validate_extraction(confirmed)))
        st.rerun()


def _run_analysis(merged: MergedExtraction) -> None:
    """Run the compliance analysis on confirmed values and store the results."""
    set_extraction("merged", merged)
    analysis = run_analysis_pipeline(merged)
    set_analysis_results(
        checks=[i.to_dict() for i in analysis.issues],
        critical=[i.to_dict() for i in analysis.issues if i.severity == Severity.CRITICAL],
        warnings=[i.to_dict() for i in analysis.issues if i.severity == Severity.WARNING],
        info=[i.to_dict() for i in analysis.issues if i.severity == Severity.INFO],
        status=analysis.overall_status,
    )
    st.session_state["calculated_values"] = analysis.calculated
    st.session_state["top_issues"] = [i.to_dict() for i in analysis.top_issues]
    st.session_state["standards_compliance"] = analysis.standards_compliance
    st.session_state["overall_compliance_pct"] = analysis.overall_compliance_percent
    st.session_state["extraction_complete"] = True
    st.session_state["pending_merged"] = None


def _merge_pv_extractions(extractions: list) -> PVModuleExtraction:
    """Merge multiple PV module extractions."""
    if not extractions:
        return PVModuleExtraction()
    if len(extractions) == 1:
        return extractions[0]
    
    best = max(extractions, key=lambda x: x.confidence)
    
    for ext in extractions:
        if best.voc_v is None and ext.voc_v:
            best.voc_v = ext.voc_v
        if best.isc_a is None and ext.isc_a:
            best.isc_a = ext.isc_a
        if best.vmp_v is None and ext.vmp_v:
            best.vmp_v = ext.vmp_v
        if best.imp_a is None and ext.imp_a:
            best.imp_a = ext.imp_a
        if best.pmax_w is None and ext.pmax_w:
            best.pmax_w = ext.pmax_w
        if best.temp_coeff_voc is None and ext.temp_coeff_voc:
            best.temp_coeff_voc = ext.temp_coeff_voc
        if best.model is None and ext.model:
            best.model = ext.model
        if best.manufacturer is None and ext.manufacturer:
            best.manufacturer = ext.manufacturer
    
    return best


def _merge_inverter_extractions(extractions: list) -> InverterExtraction:
    """Merge multiple inverter extractions."""
    if not extractions:
        return InverterExtraction()
    if len(extractions) == 1:
        return extractions[0]
    
    best = max(extractions, key=lambda x: x.confidence)
    
    for ext in extractions:
        if best.dc_max_voltage_v is None and ext.dc_max_voltage_v:
            best.dc_max_voltage_v = ext.dc_max_voltage_v
        if best.mppt_voltage_min_v is None and ext.mppt_voltage_min_v:
            best.mppt_voltage_min_v = ext.mppt_voltage_min_v
        if best.mppt_voltage_max_v is None and ext.mppt_voltage_max_v:
            best.mppt_voltage_max_v = ext.mppt_voltage_max_v
        if best.mppt_count is None and ext.mppt_count:
            best.mppt_count = ext.mppt_count
        if best.ac_rated_power_kw is None and ext.ac_rated_power_kw:
            best.ac_rated_power_kw = ext.ac_rated_power_kw
        if best.model is None and ext.model:
            best.model = ext.model
        if best.strings_per_mppt is None and ext.strings_per_mppt:
            best.strings_per_mppt = ext.strings_per_mppt
    
    return best


def _render_standards_compliance(standards: List):
    """Render standards compliance section with details."""
    st.markdown("---")
    st.markdown("### 📋 Standards Compliance")
    
    # Calculate overall
    total_checks = sum(s.checks_total for s in standards)
    passed_checks = sum(s.checks_passed for s in standards)
    overall_pct = (passed_checks / total_checks * 100) if total_checks > 0 else 0
    
    # Overall status bar
    if overall_pct >= 80:
        color = "#28a745"
        status = "✅ COMPLIANT"
    elif overall_pct >= 50:
        color = "#ffc107"
        status = "⚠️ PARTIAL"
    else:
        color = "#dc3545"
        status = "❌ NON-COMPLIANT"
    
    st.markdown(f"""
    <div style="background: linear-gradient(90deg, {color}40 {overall_pct}%, rgba(255,255,255,0.04) {overall_pct}%); 
                padding: 20px; border-radius: 12px; margin-bottom: 25px; border: 2px solid {color};">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <h3 style="margin:0; color: #fff;">{status}</h3>
            <span style="font-size: 28px; font-weight: bold; color: #fff;">{overall_pct:.0f}%</span>
        </div>
        <div style="color: rgba(255,255,255,0.8); margin-top: 8px;">
            {passed_checks} of {total_checks} checks passed
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Individual standards
    for std in standards:
        if std.checks_total == 0:
            continue
        
        # Determine status color
        if std.status == "COMPLIANT":
            badge_color = "#28a745"
        elif std.status == "PARTIAL":
            badge_color = "#ffc107"
        elif std.status == "NON_COMPLIANT":
            badge_color = "#dc3545"
        else:
            badge_color = "#6c757d"
        
        with st.expander(f"**{std.standard_code}** - {std.standard_name} ({std.compliance_percent:.0f}%)"):
            st.markdown(f"*{std.description}*")
            
            # Progress bar
            st.progress(std.compliance_percent / 100)
            
            # Summary
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total", std.checks_total)
            with col2:
                st.metric("Passed", std.checks_passed)
            with col3:
                st.metric("Warnings", std.checks_warning)
            with col4:
                st.metric("Failed", std.checks_failed)
            
            # Individual checks
            if std.checks:
                st.markdown("**Checks:**")
                for check in std.checks:
                    if check.status == "PASS":
                        icon = "✅"
                        border = "#28a745"
                    elif check.status == "WARNING":
                        icon = "⚠️"
                        border = "#ffc107"
                    elif check.status == "FAIL":
                        icon = "❌"
                        border = "#dc3545"
                    else:
                        icon = "⏸️"
                        border = "#6c757d"
                    
                    req_html = f'<div style="font-size: 0.85em; color: #888;">Required: {check.required_value}</div>' if check.required_value else ''
                    
                    st.markdown(f"""
                    <div style="padding: 8px 12px; margin: 4px 0; background: rgba(255,255,255,0.05); 
                                border-radius: 6px; border-left: 3px solid {border};">
                        <div style="display: flex; justify-content: space-between;">
                            <span>{icon} <strong>{check.name}</strong></span>
                            <span style="color: #888;">{check.actual_value}</span>
                        </div>
                        <div style="font-size: 0.85em; color: #aaa;">{check.description}</div>
                        {req_html}
                    </div>
                    """, unsafe_allow_html=True)


def _render_extracted_data(merged: MergedExtraction):
    """Design inputs used by the review, with units; typical values are marked."""
    typical = set(merged.assumed_fields or [])

    def row(label: str, field: str, fmt: str, value=None):
        value = getattr(merged, field) if value is None else value
        shown = "N/A" if value in (None, "") else (fmt.format(value) if fmt else str(value))
        return {"Input": label, "Value": shown, "Source": "typical value" if field in typical else "documents"}

    tc = merged.temp_coeff_voc * 100 if merged.temp_coeff_voc is not None else None
    rows = [
        row("Module model", "module_model", ""),
        row("Module Pmax", "module_pmax_w", "{:.0f} W"),
        row("Module Voc", "module_voc_v", "{:.2f} V"),
        row("Module Vmp", "module_vmp_v", "{:.2f} V"),
        row("Module Isc", "module_isc_a", "{:.2f} A"),
        row("Voc temp. coefficient", "temp_coeff_voc", "{:.3f} %/°C", value=tc),
        row("Inverter model", "inverter_model", ""),
        row("Inverter DC max", "inverter_dc_max_voltage_v", "{:.0f} V"),
        row("MPPT range min", "inverter_mppt_min_v", "{:.0f} V"),
        row("MPPT range max", "inverter_mppt_max_v", "{:.0f} V"),
        row("Inverters", "inverter_count", "{:d}"),
        row("Total AC power", "inverter_total_ac_kw", "{:.0f} kW"),
        row("DC capacity", "system_capacity_kw", "{:.0f} kWp"),
        row("Modules per string", "modules_per_string", "{:d}"),
        row("Total strings", "total_strings", "{:d}"),
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"Site: {merged.location or 'N/A'}")

    standards = st.session_state.get("standards_compliance", [])
    checked = [f"**{s.standard_code}**: {s.standard_name}" for s in standards if s.checks_total]
    if checked:
        st.markdown("**Standards checked:** " + " · ".join(checked))


def _render_review_results():
    """Render the review results."""
    analysis = get_analysis()
    merged = get_extraction("merged")
    calculated = st.session_state.get("calculated_values", {})
    top_issues = st.session_state.get("top_issues", [])
    standards = st.session_state.get("standards_compliance", [])
    
    # Status Banner
    status = analysis.get("overall_status", "unknown")
    
    if status == "pass":
        st.success("✅ **DESIGN APPROVED** - All critical checks passed")
    elif status == "review":
        st.warning("⚠️ **REVIEW REQUIRED** - Issues need attention")
    else:
        st.error("❌ **DESIGN REJECTED** - Critical issues must be fixed")

    if merged and merged.assumed_fields:
        st.caption("Typical values used for: " + ", ".join(assumed_labels(merged))
                   + ". Upload the datasheets or edit the values to review the actual design.")
    
    # Key Metrics
    st.markdown("### Key Calculations")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        voc_cold = calculated.get("string_voc_at_tmin")
        inv_max = merged.inverter_dc_max_voltage_v if merged else None
        headroom = f"{inv_max - voc_cold:+.0f} V to {inv_max:.0f} V limit" if voc_cold and inv_max else None
        st.metric("String Voc at Tmin", f"{voc_cold:.0f} V" if voc_cold else "N/A", delta=headroom)
    
    with col2:
        margin = calculated.get("voltage_margin_pct")
        st.metric("Voltage Margin", f"{margin:.1f}%" if margin is not None else "N/A")
    
    with col3:
        ratio = calculated.get("dc_ac_ratio")
        st.metric("DC/AC Ratio", f"{ratio:.2f}" if ratio else "N/A")
    
    with col4:
        total_vd = calculated.get("total_voltage_drop_pct")
        st.metric("Total Voltage Drop", f"{total_vd:.2f}%" if total_vd is not None else "N/A")

    # Site conditions, aligned with the grid above
    site_cols = st.columns(4)
    site = [
        ("Design Tmin", merged.tmin_c if merged else None, "{:.1f} °C"),
        ("Design Tmax", merged.tmax_c if merged else None, "{:.1f} °C"),
        ("Max Wind Gust (10y)", calculated.get("max_wind_speed_kmh"), "{:.0f} km/h"),
        ("Cell Temp. (hot)", calculated.get("cell_temp_at_tmax"), "{:.0f} °C"),
    ]
    for col, (label, value, fmt) in zip(site_cols, site):
        with col:
            st.metric(label, fmt.format(value) if value is not None else "N/A")

    # BoM inline summary (keeps same visual language)
    st.markdown("### Bill of Materials (auto-generated)")
    bom_components = st.session_state.get("bom_components")
    if bom_components is None and merged:
        try:
            bom_components, bom_debug = build_bom_from_extraction(merged)
            st.session_state["bom_components"] = bom_components
            st.session_state["bom_debug"] = bom_debug
        except Exception as e:
            st.warning(f"BoM not available yet: {e}")
            bom_components = []

    if bom_components:
        # Compact summary chips
        q = st.session_state.get("bom_debug", {}).get("quantities", {})
        chips = [
            ("Modules", q.get("modules")),
            ("Strings", q.get("strings")),
            ("Modules/String", q.get("modules_per_string")),
            ("Inverters", q.get("inverters")),
        ]
        chip_cols = st.columns(len(chips))
        for col, (label, value) in zip(chip_cols, chips):
            with col:
                st.metric(label, value if value is not None else "N/A")

        with st.expander("BoM Components", expanded=False):
            st.dataframe(pd.DataFrame(bom_components))
    else:
        st.info("BoM will appear here after generation.")
    
    # Standards Compliance
    if standards:
        _render_standards_compliance(standards)
    
    st.markdown("---")
    
    # Priority Issues
    st.markdown("### 🚨 Priority Issues")
    
    if not top_issues:
        st.success("🎉 No significant issues found!")
    else:
        for i, issue in enumerate(top_issues, 1):
            severity = issue.get("severity", "info")
            
            if severity == "critical":
                icon = "🔴"
            elif severity == "warning":
                icon = "🟡"
            else:
                icon = "🟢"
            
            with st.expander(f"{icon} #{i}: {issue['title']}", expanded=(severity == "critical")):
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**Actual:** `{issue['actual_value']}`")
                    st.markdown(f"**Required:** `{issue['required_value']}`")
                with col2:
                    st.markdown(f"**Impact:** {issue['impact']}")
                    st.markdown(f"**Reference:** {issue.get('reference', 'N/A')}")
                
                st.markdown(f"**Description:** {issue['description']}")
                st.info(f"💡 **Recommendation:** {issue['recommendation']}")
    
    # Extracted Data
    with st.expander("📊 Design Inputs", expanded=False):
        if merged:
            _render_extracted_data(merged)
    
    # Issue Summary
    st.markdown("### Issue Summary")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Critical", analysis.get("critical_count", 0))
    with col2:
        st.metric("Warnings", analysis.get("warning_count", 0))
    with col3:
        st.metric("Info", analysis.get("info_count", 0))
    
    # Buttons
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📄 Generate PDF Report", type="primary", use_container_width=True):
            _generate_report()
    
    with col2:
        if st.button("📦 Generate BoM (Excel)", use_container_width=True):
            try:
                if not merged:
                    raise ValueError("Extraction data is missing. Run analysis first.")
                components, bom_debug = build_bom_from_extraction(merged)
                bom_bytes = generate_bom_file(components)
                st.session_state["bom_bytes"] = bom_bytes
                st.session_state["bom_components"] = components
                st.session_state["bom_debug"] = bom_debug
                st.success("✅ BoM generated from extracted data.")
            except Exception as e:
                st.error(f"❌ BoM generation failed: {str(e)}")
    
    with col3:
        if st.button("🔄 Re-analyze", use_container_width=True):
            st.session_state["extraction_complete"] = False
            st.rerun()

    if st.session_state.get("bom_bytes"):
        filename = f"SANAD_BoM_{pd.Timestamp.now().strftime('%Y-%m-%d_%H%M')}.xlsx"
        st.download_button(
            label="📥 Download BoM",
            data=st.session_state["bom_bytes"],
            file_name=filename,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
        with st.expander("📋 BoM Preview", expanded=False):
            st.dataframe(pd.DataFrame(st.session_state.get("bom_components", [])))


def _generate_report():
    """Generate PDF report with ALL data."""
    try:
        from core.pipelines.report_generator import generate_report
        from core.pipelines.analysis_pipeline import AnalysisResult, Issue, Severity
        
        merged = get_extraction("merged")
        analysis_data = get_analysis()
        calculated = st.session_state.get("calculated_values", {})
        standards_compliance = st.session_state.get("standards_compliance", [])
        bom_components = st.session_state.get("bom_components")

        # If BoM not generated yet, build it on-the-fly for the report
        if bom_components is None and merged:
            try:
                bom_components, _ = build_bom_from_extraction(merged)
            except Exception:
                bom_components = []
        
        # Reconstruct Issue objects
        issues = [Issue(
            severity=Severity(i["severity"]),
            title=i["title"],
            description=i["description"],
            actual_value=i["actual_value"],
            required_value=i["required_value"],
            impact=i["impact"],
            recommendation=i["recommendation"],
            reference=i.get("reference", ""),
            priority_score=i.get("priority_score", 50),
        ) for i in analysis_data.get("checks", [])]
        
        top_issues = [Issue(
            severity=Severity(i["severity"]),
            title=i["title"],
            description=i["description"],
            actual_value=i["actual_value"],
            required_value=i["required_value"],
            impact=i["impact"],
            recommendation=i["recommendation"],
            reference=i.get("reference", ""),
            priority_score=i.get("priority_score", 50),
        ) for i in st.session_state.get("top_issues", [])]
        
        analysis = AnalysisResult(
            issues=issues,
            critical_count=analysis_data.get("critical_count", 0),
            warning_count=analysis_data.get("warning_count", 0),
            info_count=analysis_data.get("info_count", 0),
            overall_status=analysis_data.get("overall_status", "unknown"),
            top_issues=top_issues,
            calculated=calculated,
            standards_compliance=standards_compliance,
            overall_compliance_percent=st.session_state.get("overall_compliance_pct", 0),
        )
        
        with st.spinner("Generating comprehensive PDF report..."):
            pdf_bytes = generate_report(
                merged=merged,
                analysis=analysis,
                calculated=calculated,
                project_name=st.session_state.get("place", "PV System"),
                standards_compliance=standards_compliance,
                bom_components=bom_components,
            )
            
            from datetime import datetime
            filename = f"SANAD_Report_{datetime.now().strftime('%Y-%m-%d_%H%M')}.pdf"
            
            st.download_button(
                label="📥 Download Complete Report",
                data=pdf_bytes,
                file_name=filename,
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
            st.success(f"✅ Report generated: {filename}")
            
    except Exception as e:
        st.error(f"❌ Report generation failed: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
