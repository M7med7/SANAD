"""No design input is left empty; typical values are recorded, document values never overwritten."""
from pathlib import Path

import pytest

from core.fill_gaps import complete_design
from core.pipelines.analysis_pipeline import run_analysis_pipeline
from core.pipelines.extraction_pipeline import (
    CableExtraction, InverterExtraction, MergedExtraction, PVModuleExtraction, merge_extractions,
)
from core.text_extract import extract_from_text

SLD = Path(__file__).parent.parent / "data" / "pdfs" / "System 1 AC&DC SLD-Model-Model.pdf"
FORM_FIELDS = ("module_model", "module_pmax_w", "module_voc_v", "module_vmp_v", "module_isc_a", "temp_coeff_voc",
               "inverter_model", "inverter_dc_max_voltage_v", "inverter_mppt_min_v", "inverter_mppt_max_v",
               "inverter_count", "inverter_total_ac_kw", "modules_per_string", "total_strings",
               "system_capacity_kw", "tmin_c", "tmax_c", "dc_voltage_drop_percent", "ac_voltage_drop_percent")


def _sld_only() -> MergedExtraction:
    sld = extract_from_text(SLD.read_bytes(), "sld", SLD.name)
    return merge_extractions(sld=sld, pv_module=PVModuleExtraction(), inverter=InverterExtraction(),
                             cables=CableExtraction(), location="Riyadh", tmin=-0.7, tmax=47.6)


@pytest.mark.parametrize("design", [MergedExtraction(), MergedExtraction(location="Riyadh")])
def test_nothing_known_still_fills_every_input(design):
    done = complete_design(design)
    assert [f for f in FORM_FIELDS if getattr(done, f) in (None, "")] == []
    assert "module_voc_v" in done.assumed_fields


def test_document_and_derived_values_are_not_marked_typical():
    done = complete_design(_sld_only())
    # Read from the drawing: kept exactly, not marked
    assert (done.modules_per_string, done.total_strings, done.system_capacity_kw) == (18, 174, 1926)
    assert done.inverter_total_ac_kw == 1600 and done.inverter_count == 11
    for f in ("modules_per_string", "total_strings", "system_capacity_kw", "inverter_total_ac_kw"):
        assert f not in done.assumed_fields
    # Derived exactly from drawing values (1600 kW / 11), not a typical value
    assert done.inverter_ac_power_kw == pytest.approx(145.45, abs=0.01)
    assert "inverter_ac_power_kw" not in done.assumed_fields
    # Only datasheet values were missing
    assert {"module_voc_v", "inverter_dc_max_voltage_v", "temp_coeff_voc"} <= set(done.assumed_fields)


def test_typical_module_voc_follows_power_class():
    done = complete_design(_sld_only())  # 615 W modules
    assert done.module_voc_v == 53.5
    assert done.module_vmp_v == pytest.approx(53.5 * 0.83, abs=0.01)


def test_existing_values_are_never_overwritten():
    design = MergedExtraction(module_voc_v=49.9, inverter_dc_max_voltage_v=1500.0, modules_per_string=26)
    done = complete_design(design)
    assert (done.module_voc_v, done.inverter_dc_max_voltage_v, done.modules_per_string) == (49.9, 1500.0, 26)
    assert design.assumed_fields == []  # original untouched


def test_analysis_runs_every_check_and_reports_typical_values():
    result = run_analysis_pipeline(complete_design(_sld_only()))
    statuses = {c.name: c.status for s in result.standards_compliance for c in s.checks}
    assert statuses["String Voltage at Tmin"] != "NOT_CHECKED"
    assert statuses["DC/AC Ratio"] != "NOT_CHECKED"
    assert "Typical Values Used" in [i.title for i in result.issues]
