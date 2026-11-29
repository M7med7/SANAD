"""
Regression tests for the analysis engine and cable parser.

Each test pins one bug fixed in the cleanup so it cannot silently return.
"""
from pathlib import Path

import pytest

from core.parsers.ac_cable_sizing import parse_ac_cable_workbook
from core.pipelines.analysis_pipeline import run_analysis_pipeline
from core.pipelines.extraction_pipeline import (
    CableExtraction,
    CableExtractor,
    InverterExtraction,
    MergedExtraction,
    PVModuleExtraction,
    SLDExtraction,
    merge_extractions,
)

WORKBOOK = Path(__file__).parent / "AC Cable_Sizing_Equations.xlsx"


def _design(**overrides) -> MergedExtraction:
    """Sample BoM design: JA Solar 545 W modules on a 1100 V inverter."""
    base = dict(
        module_voc_v=49.5, module_vmp_v=41.8, module_pmax_w=545.0, temp_coeff_voc=-0.0029,
        modules_per_string=22, inverter_dc_max_voltage_v=1100.0,
        inverter_mppt_min_v=200.0, inverter_mppt_max_v=1000.0,
        tmin_c=-5.0, tmax_c=48.0, location="Riyadh",
    )
    base.update(overrides)
    return MergedExtraction(**base)


def _checks(result, name):
    return [c for std in result.standards_compliance for c in std.checks if c.name == name]


def _titles(result):
    return [i.title for i in result.issues]


def test_cold_overvoltage_is_critical_with_correct_max_mps():
    # 22 × 49.5 × 1.087 = 1183.7 V > 1100 V; max = floor(1100 / 53.8065) = 20
    result = run_analysis_pipeline(_design())
    assert result.calculated["string_voc_at_tmin"] == pytest.approx(1183.7, abs=0.1)
    assert result.calculated["max_modules_per_string"] == 20
    assert result.overall_status == "fail"


def test_mppt_hot_check_uses_cell_temperature_not_ambient():
    # Ambient-based (old): 17 × 41.8 × (1 - 0.0029 × 23) = 663 V → would PASS 600 V.
    # Cell-based (new): cell 79.25 °C, 17 × 41.8 × (1 - 0.0037 × 54.25) = 568 V → WARNING.
    result = run_analysis_pipeline(_design(modules_per_string=17, inverter_mppt_min_v=600.0))
    assert result.calculated["cell_temp_at_tmax"] == pytest.approx(79.25, abs=0.06)
    assert result.calculated["string_vmp_at_tmax"] == pytest.approx(568.0, abs=1.0)
    assert _checks(result, "MPPT Range at High Temp")[0].status == "WARNING"


def test_missing_dc_capacity_is_not_checked_rather_than_fake_low_ratio():
    result = run_analysis_pipeline(_design(system_capacity_kw=None, inverter_ac_power_kw=100.0,
                                           inverter_count=10))
    assert _checks(result, "DC/AC Ratio")[0].status == "NOT_CHECKED"
    assert "DC/AC Ratio Low" not in _titles(result)


def test_clipping_impact_uses_share_above_ac_rating():
    result = run_analysis_pipeline(_design(system_capacity_kw=1600.0, inverter_ac_power_kw=100.0,
                                           inverter_count=10))
    assert result.calculated["stc_power_above_ac_pct"] == pytest.approx(37.5)


def test_unverified_items_are_not_auto_passed():
    result = run_analysis_pipeline(_design())
    assert _checks(result, "Anti-Islanding")[0].status == "NOT_CHECKED"
    assert not _checks(result, "MPPT Current")


def test_missing_inputs_do_not_use_hidden_defaults():
    result = run_analysis_pipeline(MergedExtraction(tmin_c=5.0))
    check = _checks(result, "String Voltage at Tmin")[0]
    assert check.status == "NOT_CHECKED"
    assert "string_voc_at_tmin" not in result.calculated


def test_rejected_temp_coeff_is_flagged():
    result = run_analysis_pipeline(_design(temp_coeff_voc=None, temp_coeff_voc_raw=-136.0))
    assert "Implausible Voc Temperature Coefficient" in _titles(result)


def test_wind_check_uses_design_load_not_test_load():
    # 200 km/h → 1891.8 Pa: under the 2400 Pa test load, over the 1600 Pa design load
    result = run_analysis_pipeline(_design(max_wind_speed=200.0))
    assert result.calculated["rear_static_rating_pa"] == pytest.approx(1600)
    assert "Wind Pressure Exceeds Module Design Load" in _titles(result)


def test_merge_normalises_temp_coeff_once():
    merged = merge_extractions(
        sld=SLDExtraction(), pv_module=PVModuleExtraction(voc_v=49.5, temp_coeff_voc=-0.29),
        inverter=InverterExtraction(), cables=CableExtraction(),
        location="Riyadh", tmin=0.0, tmax=45.0,
    )
    assert merged.temp_coeff_voc == pytest.approx(-0.0029)


def test_merge_never_uses_ac_power_as_dc_capacity():
    merged = merge_extractions(
        sld=SLDExtraction(), pv_module=PVModuleExtraction(),
        inverter=InverterExtraction(ac_rated_power_kw=100.0, count=10), cables=CableExtraction(),
        location="Riyadh", tmin=0.0, tmax=45.0,
    )
    assert merged.system_capacity_kw is None


class TestCableWorkbook:
    @pytest.fixture(scope="class")
    def runs(self):
        runs, voltage = parse_ac_cable_workbook(WORKBOOK.read_bytes())
        assert voltage == 400
        return runs

    def test_reads_every_run_from_second_sheet(self, runs):
        inv = [r for r in runs if r.segment == "inverter_to_combiner"]
        feeders = [r for r in runs if r.segment == "combiner_to_mdb"]
        assert (len(inv), len(feeders)) == (17, 3)

    def test_feeder_recalculation_matches_workbook(self, runs):
        for run in (r for r in runs if r.segment == "combiner_to_mdb"):
            assert run.calc_vd_pct == pytest.approx(run.stated_vd_pct, abs=0.01)

    def test_inverter_rows_flagged_when_only_passing_at_reduced_current(self, runs):
        result = run_analysis_pipeline(_design(ac_cable_runs=runs, ac_operating_voltage_v=400.0))
        assert any("Passes Only at Reduced Current" in t for t in _titles(result))
        assert _checks(result, "AC Voltage Drop (Combiner → MDB)")[0].status == "PASS"

    def test_cable_extractor_uses_workbook_bytes(self):
        data = CableExtractor().extract(file_bytes=WORKBOOK.read_bytes())
        assert len(data.ac_runs) == 20
        # Worst path: Inverter17 2.74 % + Combiner Panel 3 feeder 1.09 % = 3.83 %
        assert data.ac_voltage_drop_percent == pytest.approx(3.83)


def test_report_and_bom_generate_from_sample_design():
    """End-to-end: analysis → BoM → PDF report, with the real cable workbook."""
    from core.pipelines.bom_builder import build_bom_from_extraction
    from core.pipelines.report_generator import generate_report

    cables = CableExtractor().extract(file_bytes=WORKBOOK.read_bytes())
    merged = merge_extractions(
        sld=SLDExtraction(modules_per_string=22, total_strings=100),
        pv_module=PVModuleExtraction(model="JAM72S30-545/MR", voc_v=49.5, vmp_v=41.8,
                                     isc_a=13.94, pmax_w=545, temp_coeff_voc=-0.29),
        inverter=InverterExtraction(model="SUN2000-100KTL-M2", dc_max_voltage_v=1100,
                                    mppt_voltage_min_v=200, mppt_voltage_max_v=1000,
                                    ac_rated_power_kw=100, count=10),
        cables=cables, location="Riyadh", tmin=1.2, tmax=48.6, max_wind=72.0,
    )
    analysis = run_analysis_pipeline(merged)
    assert analysis.calculated["dc_ac_ratio"] == pytest.approx(1.2, abs=0.01)  # 1199 kW / 1000 kW

    bom, _ = build_bom_from_extraction(merged)
    pdf = generate_report(merged, analysis, analysis.calculated, "Sample", analysis.standards_compliance, bom)
    assert pdf.startswith(b"%PDF") and len(pdf) > 5000
