"""
Pure PV engineering calculations used by the analysis engine.

Every function here is side-effect free and unit-tested in tests/test_pv_calcs.py.
Keeping the physics in one place means the analysis checks, the UI and the
report all use the same formulas and the same unit conventions.

Unit conventions:
    - Temperature coefficients are relative, in 1/°C (e.g. -0.0029 == -0.29 %/°C).
    - Temperatures are in °C, voltages in V, currents in A, lengths in m.
"""
from __future__ import annotations

from typing import Optional

STC_TEMP_C = 25.0

# Crystalline-silicon Voc coefficients sit roughly between -0.20 and -0.40 %/°C.
# Anything outside this window is treated as a unit/extraction error.
VOC_COEFF_MIN_ABS = 0.0010  # 0.10 %/°C
VOC_COEFF_MAX_ABS = 0.0060  # 0.60 %/°C
DEFAULT_VOC_COEFF = -0.0029  # -0.29 %/°C, typical mono-PERC / TOPCon

# Vmp falls faster with temperature than Voc. When the datasheet Pmax/Vmp
# coefficient is unknown, use a conservative typical value for the hot check.
DEFAULT_VMP_COEFF = -0.0037  # -0.37 %/°C

# NOCT cell-temperature model (IEC 61215 NOCT conditions: 800 W/m², 20 °C, 1 m/s).
DEFAULT_NOCT_C = 45.0
NOCT_IRRADIANCE_W_M2 = 800.0
NOCT_AMBIENT_C = 20.0
DESIGN_IRRADIANCE_W_M2 = 1000.0

# IEC 61215-2 MQT 16: test load = design load × safety factor (γm ≥ 1.5).
MECHANICAL_LOAD_SAFETY_FACTOR = 1.5
AIR_DENSITY_HALF_RHO = 0.613  # ½·ρ for air at ~15 °C, kg/m³ → q = 0.613·v² Pa


def normalize_voc_temp_coeff(value: Optional[float], voc_v: Optional[float] = None) -> Optional[float]:
    """
    Convert a datasheet Voc temperature coefficient to relative 1/°C (negative).

    Accepts the three forms datasheets and extractors produce:
        -0.29        (%/°C)
        -0.0029      (1/°C)
        -136         (mV/°C, absolute; needs voc_v to convert)

    Returns None when the value cannot be interpreted as a plausible coefficient,
    so callers can flag it instead of silently computing with a wrong number.
    """
    if value is None:
        return None
    try:
        raw = abs(float(value))
    except (TypeError, ValueError):
        return None
    if raw == 0:
        return None

    candidates = [raw, raw / 100.0]  # already relative, or %/°C
    if voc_v:
        candidates.append(raw / 1000.0 / float(voc_v))  # mV/°C absolute
        candidates.append(raw / float(voc_v))  # V/°C absolute
    for candidate in candidates:
        if VOC_COEFF_MIN_ABS <= candidate <= VOC_COEFF_MAX_ABS:
            return -candidate
    return None


def voltage_at_temp(v_stc: float, coeff_per_c: float, cell_temp_c: float) -> float:
    """V(T) = V_STC × (1 + β × (T − 25 °C)). Linear model per IEC 60891."""
    return v_stc * (1.0 + coeff_per_c * (cell_temp_c - STC_TEMP_C))


def cell_temperature(
    ambient_c: float,
    noct_c: float = DEFAULT_NOCT_C,
    irradiance_w_m2: float = DESIGN_IRRADIANCE_W_M2,
) -> float:
    """
    Steady-state cell temperature from the NOCT model:
        T_cell = T_amb + (NOCT − 20) / 800 × G

    With NOCT 45 °C and 1000 W/m² the cell runs ~31 °C above ambient, which is
    why ambient Tmax must not be used directly for the hot-day MPPT check.
    """
    rise = (noct_c - NOCT_AMBIENT_C) / NOCT_IRRADIANCE_W_M2 * irradiance_w_m2
    return ambient_c + rise


def max_modules_per_string(inverter_vmax_v: float, voc_cold_v: float) -> int:
    """Largest whole number of modules whose cold Voc stays ≤ inverter DC max."""
    if voc_cold_v <= 0:
        return 0
    return int(inverter_vmax_v // voc_cold_v)


def clipping_share(dc_ac_ratio: float) -> float:
    """
    Fraction of STC DC power above the inverter AC rating: 1 − 1/ratio.

    This is the share of peak DC power that would be clipped at STC, not the
    annual energy loss (which is far smaller and needs a yield simulation).
    """
    if dc_ac_ratio <= 1.0:
        return 0.0
    return 1.0 - 1.0 / dc_ac_ratio


def wind_dynamic_pressure_pa(wind_speed_kmh: float) -> float:
    """Dynamic pressure q = ½ρv² (Pa) for a wind speed in km/h."""
    v_ms = wind_speed_kmh / 3.6
    return AIR_DENSITY_HALF_RHO * v_ms ** 2


def module_design_load_pa(test_load_pa: float) -> float:
    """Allowable design load from a datasheet test load (IEC 61215 γm = 1.5)."""
    return test_load_pa / MECHANICAL_LOAD_SAFETY_FACTOR


def ac_voltage_drop_pct(
    impedance_mv_a_m: float,
    current_a: float,
    length_m: float,
    voltage_v: float,
    parallel_runs: int = 1,
) -> float:
    """
    Percentage voltage drop from a tabulated cable impedance (mV/A/m):
        VD% = Z × I × L / (10 × V × n)

    Z is the three-phase mV/A/m value from the cable tables, so no √3 factor
    is applied. Current is shared equally across n parallel runs.
    """
    if voltage_v <= 0 or parallel_runs <= 0:
        raise ValueError("voltage_v and parallel_runs must be positive")
    return impedance_mv_a_m * (current_a / parallel_runs) * length_m / (10.0 * voltage_v)
