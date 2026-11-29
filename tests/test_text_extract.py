"""
Tests for deterministic text extraction.

The SLD tests use the project's real drawing. Datasheet layouts mirror common
manufacturer formats (multi-column STC table; Huawei-style spec list) and are
rendered to PDF at test time so the full PDF → text → parse path is exercised.
"""
import io
from pathlib import Path

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from core.text_extract import (
    extract_from_text,
    parse_inverter_datasheet_text,
    parse_pv_datasheet_text,
    to_number,
)

DATA = Path(__file__).parent.parent / "data" / "pdfs"
SLD = DATA / "System 1 AC&DC SLD-Model-Model.pdf"


def _pdf(lines):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    y = 800
    for line in lines:
        c.drawString(40, y, line)
        y -= 16
    c.save()
    return buf.getvalue()


PV_LINES = [
    "JA SOLAR JAM72S30 525-550/MR",
    "ELECTRICAL PARAMETERS AT STC",
    "TYPE JAM72S30-525/MR JAM72S30-530/MR JAM72S30-535/MR JAM72S30-540/MR JAM72S30-545/MR JAM72S30-550/MR",
    "Rated Maximum Power(Pmax) [W] 525 530 535 540 545 550",
    "Open Circuit Voltage(Voc) [V] 49.30 49.45 49.60 49.75 49.90 50.05",
    "Maximum Power Voltage(Vmp) [V] 41.15 41.31 41.47 41.64 41.80 41.96",
    "Short Circuit Current(Isc) [A] 13.65 13.72 13.79 13.86 13.93 14.00",
    "Maximum Power Current(Imp) [A] 12.76 12.83 12.90 12.97 13.04 13.11",
    "Module Efficiency [%] 20.3 20.5 20.7 20.9 21.1 21.3",
    "ELECTRICAL PARAMETERS AT NOCT",
    "Maximum Power(Pmax) [W] 397 401 405 408 412 416",
    "Open Circuit Voltage(Voc) [V] 46.40 46.54 46.68 46.83 46.97 47.11",
    "OPERATING CONDITIONS",
    "Maximum System Voltage 1500V DC",
    "TEMPERATURE CHARACTERISTICS",
    "Temperature Coefficient of Isc(a_Isc) +0.045%/C",
    "Temperature Coefficient of Voc(b_Voc) -0.275%/C",
    "Temperature Coefficient of Pmax(g_Pmp) -0.350%/C",
]

INVERTER_LINES = [
    "SUN2000-150K-MG0 Technical Specification",
    "Efficiency",
    "Max. Efficiency 98.80%",
    "Input",
    "Max. Input Voltage 1,100 V",
    "Max. Current per MPPT 40 A",
    "Start Voltage 200 V",
    "MPPT Operating Voltage Range 180 V ~ 1,000 V",
    "Rated Input Voltage 600 V",
    "Number of MPP Trackers 6",
    "Max. Number of Inputs per MPPT 3",
    "Output",
    "Rated AC Active Power 150,000 W",
    "Max. AC Apparent Power 165,000 VA",
]


@pytest.mark.parametrize("token, expected", [
    ("1,100", 1100.0), ("49,75", 49.75), ("1.926.990", 1926.99), ("150,000", 150000.0),
    ("−0.275", -0.275), ("3,001", 3001.0), ("abc", None),
])
def test_to_number(token, expected):
    assert to_number(token) == expected


class TestRealSld:
    @pytest.fixture(scope="class")
    def sld(self):
        return extract_from_text(SLD.read_bytes(), "sld", SLD.name)

    def test_reads_system_totals(self, sld):
        assert sld.pv_module_power_w == 615
        assert sld.system_capacity_kw == 1926
        assert sld.total_modules == 3132

    def test_derives_string_layout(self, sld):
        # "Total Number of Cells : 306 … Number of Strings : 17" → 18 per string; 3132 / 18 = 174
        assert sld.modules_per_string == 18
        assert sld.total_strings == 174

    def test_mixed_inverter_sizes(self, sld):
        # "Inverter Size: 10*(150) KW 1*(100) KW"
        assert sld.inverter_count == 11
        assert sld.inverter_total_ac_kw == 1600
        assert sld.inverter_model == "SUN2000-150K-MG0"

    def test_does_not_mistake_cable_rating_for_inverter_limit(self, sld):
        # The drawing says "1500V double insulation solar cables"; that is not the inverter DC max.
        assert sld.inverter_dc_max_voltage_v is None

    def test_schematic_sums_arrays(self):
        sch = extract_from_text((DATA / "Schematic system1-Model.pdf").read_bytes(), "sld")
        assert sch.total_modules == 1638 + 1494


class TestPvDatasheet:
    def test_selects_installed_power_class(self):
        pv = extract_from_text(_pdf(PV_LINES), "pv", target_wp=545)
        assert (pv.pmax_w, pv.voc_v, pv.vmp_v, pv.isc_a, pv.imp_a) == (545, 49.90, 41.80, 13.93, 13.04)
        assert pv.temp_coeff_voc == pytest.approx(-0.275)
        assert pv.temp_coeff_pmax == pytest.approx(-0.350)
        assert pv.max_system_voltage_v == 1500
        assert pv.model == "JAM72S30-525/MR"

    def test_ambiguous_power_class_is_left_for_the_user(self):
        pv = extract_from_text(_pdf(PV_LINES), "pv")
        assert pv.voc_v is None and pv.pmax_w is None
        assert "power classes" in pv.notes
        assert pv.temp_coeff_voc == pytest.approx(-0.275)  # single-valued fields still read

    def test_single_column_datasheet(self):
        text = ("Maximum Power (Pmax) 615 W Open-Circuit Voltage (Voc) 53.20 V "
                "Short-Circuit Current (Isc) 14.62 A Maximum Power Voltage (Vmpp) 44.90 V "
                "Temperature coefficient of Voc -0.25 %/°C")
        pv = parse_pv_datasheet_text(text)
        assert (pv.pmax_w, pv.voc_v, pv.isc_a, pv.vmp_v) == (615, 53.20, 14.62, 44.90)
        assert pv.temp_coeff_voc == pytest.approx(-0.25)

    def test_scanned_pdf_yields_nothing_not_guesses(self):
        pv = parse_pv_datasheet_text("")
        assert pv.voc_v is None and pv.confidence == 0


class TestInverterDatasheet:
    def test_huawei_style_spec_sheet(self):
        inv = extract_from_text(_pdf(INVERTER_LINES), "inverter")
        assert inv.dc_max_voltage_v == 1100
        assert (inv.mppt_voltage_min_v, inv.mppt_voltage_max_v) == (180, 1000)
        assert inv.mppt_count == 6
        assert inv.strings_per_mppt == 3
        assert inv.ac_rated_power_kw == 150
        assert inv.model == "SUN2000-150K-MG0"

    def test_dash_range_and_kw_units(self):
        text = ("Max. PV input voltage 1100 V MPP voltage range 200–1000 V "
                "Number of MPPTs 9 Nominal AC output power 110 kW")
        inv = parse_inverter_datasheet_text(text)
        assert inv.dc_max_voltage_v == 1100
        assert (inv.mppt_voltage_min_v, inv.mppt_voltage_max_v) == (200, 1000)
        assert inv.mppt_count == 9
        assert inv.ac_rated_power_kw == 110
