"""Unit tests for core.pv_calcs. Expected values are hand-calculated."""
import pytest

from core import pv_calcs as pv


class TestNormalizeVocTempCoeff:
    @pytest.mark.parametrize("raw", [-0.29, -0.0029, 0.29, 0.0029])
    def test_percent_and_decimal_forms_agree(self, raw):
        assert pv.normalize_voc_temp_coeff(raw) == pytest.approx(-0.0029)

    def test_absolute_mv_per_c_uses_voc(self):
        # -136 mV/°C on a 49.5 V module = -0.2747 %/°C
        assert pv.normalize_voc_temp_coeff(-136, voc_v=49.5) == pytest.approx(-0.136 / 49.5)

    def test_absolute_mv_without_voc_is_rejected(self):
        assert pv.normalize_voc_temp_coeff(-136) is None

    @pytest.mark.parametrize("raw", [None, 0, 5.0, "n/a"])
    def test_implausible_values_are_rejected(self, raw):
        assert pv.normalize_voc_temp_coeff(raw) is None


def test_voltage_at_cold_temperature():
    # 49.5 × (1 + (-0.0029)(-5 - 25)) = 49.5 × 1.087 = 53.8065 V
    assert pv.voltage_at_temp(49.5, -0.0029, -5.0) == pytest.approx(53.8065)


def test_cell_temperature_noct_model():
    # 50 + (45 - 20) / 800 × 1000 = 81.25 °C
    assert pv.cell_temperature(50.0) == pytest.approx(81.25)


def test_max_modules_per_string_floors():
    # 1100 / 53.8065 = 20.44 → 20
    assert pv.max_modules_per_string(1100, 53.8065) == 20
    assert pv.max_modules_per_string(1100, 0) == 0


@pytest.mark.parametrize("ratio, expected", [(1.6, 0.375), (1.25, 0.2), (1.0, 0.0), (0.8, 0.0)])
def test_clipping_share(ratio, expected):
    assert pv.clipping_share(ratio) == pytest.approx(expected)


def test_wind_pressure_and_design_load():
    # 100 km/h = 27.78 m/s → 0.613 × 27.78² = 473.0 Pa
    assert pv.wind_dynamic_pressure_pa(100) == pytest.approx(472.99, abs=0.05)
    assert pv.module_design_load_pa(2400) == pytest.approx(1600)


def test_ac_voltage_drop_matches_workbook_equation():
    # Combiner Panel 1: 0.39 mV/A/m × (1300 A / 4) × 30 m / (10 × 400 V) = 0.95 %
    assert pv.ac_voltage_drop_pct(0.39, 1300, 30, 400, 4) == pytest.approx(0.950625)


def test_ac_voltage_drop_rejects_bad_inputs():
    with pytest.raises(ValueError):
        pv.ac_voltage_drop_pct(0.39, 1300, 30, 0)
