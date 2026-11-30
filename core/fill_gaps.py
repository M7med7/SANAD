"""
Complete a design so no input is left empty.

Tier 1 - derived: exact relationships between values already known
         (strings = modules / modules-per-string, capacity = modules × Wp, ...).
Tier 2 - typical: standard engineering assumptions for anything still empty.
Tier 1 runs again afterwards so typical values propagate consistently.

Typical values are recorded in `merged.assumed_fields` so the confirmation form
and the report can mark them "typical value"; derived values are not marked
because they follow exactly from document values.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable, List, Optional

from core.pipelines.extraction_pipeline import MergedExtraction

# Typical crystalline-silicon module Voc by power class (W upper bound -> Voc V)
_VOC_BY_POWER = ((450.0, 41.5), (560.0, 49.6), (float("inf"), 53.5))
VMP_TO_VOC = 0.83            # typical Vmp / Voc for c-Si modules
IMP_TO_ISC = 0.94            # typical Imp / Isc
TYPICAL = {
    "module_pmax_w": 550.0,
    "temp_coeff_pct": -0.29,          # %/°C, mono PERC / TOPCon
    "inverter_dc_max_voltage_v": 1100.0,
    "inverter_mppt_min_v": 200.0,
    "inverter_unit_kw": 100.0,
    "mppt_count": 6,
    "dc_ac_ratio": 1.2,
    "string_voltage_fraction": 0.85,  # design string Voc(STC) ≈ 85 % of inverter DC max
    "system_capacity_kw": 100.0,
    "dc_voltage_drop_percent": 1.5,
    "ac_voltage_drop_percent": 2.0,
    "dc_cable_size_mm2": 6.0,
    "tmin_c": 0.0,
    "tmax_c": 50.0,
}

LABELS = {
    "module_pmax_w": "Module Pmax", "module_voc_v": "Module Voc", "module_vmp_v": "Module Vmp",
    "module_isc_a": "Module Isc", "module_imp_a": "Module Imp", "temp_coeff_voc": "Voc temp. coefficient",
    "module_model": "Module model", "inverter_model": "Inverter model",
    "inverter_dc_max_voltage_v": "Inverter DC max voltage", "inverter_mppt_min_v": "MPPT min",
    "inverter_mppt_max_v": "MPPT max", "inverter_ac_power_kw": "Inverter unit AC power",
    "inverter_count": "Number of inverters", "inverter_total_ac_kw": "Total inverter AC power",
    "mppt_count": "MPPT count", "modules_per_string": "Modules per string", "strings_per_mppt": "Strings per MPPT",
    "total_strings": "Total strings", "total_modules": "Total modules", "system_capacity_kw": "DC capacity",
    "dc_voltage_drop_percent": "DC voltage drop", "ac_voltage_drop_percent": "AC voltage drop",
    "dc_cable_size_mm2": "DC cable size", "tmin_c": "Design Tmin", "tmax_c": "Design Tmax",
}


def _empty(value) -> bool:
    return value is None or value == ""


class _Filler:
    def __init__(self, merged: MergedExtraction):
        self.m = merged
        self.assumed: List[str] = list(getattr(merged, "assumed_fields", None) or [])

    def set_if_empty(self, field: str, compute: Callable[[], Optional[float]], assumed: bool) -> None:
        if not _empty(getattr(self.m, field, None)):
            return
        try:
            value = compute()
        except (TypeError, ValueError, ZeroDivisionError):
            return
        if value is None:
            return
        setattr(self.m, field, value)
        if assumed and field not in self.assumed:
            self.assumed.append(field)

    # ---- tier 1: exact relationships -------------------------------------------------
    def derive(self) -> None:
        m = self.m
        if m.total_modules is None and m.total_strings and m.modules_per_string:
            m.total_modules = m.total_strings * m.modules_per_string
        self.set_if_empty("total_strings", lambda: math.ceil(m.total_modules / m.modules_per_string)
                          if m.total_modules and m.modules_per_string else None, False)
        self.set_if_empty("modules_per_string", lambda: round(m.total_modules / m.total_strings)
                          if m.total_modules and m.total_strings else None, False)
        self.set_if_empty("system_capacity_kw", lambda: m.total_modules * m.module_pmax_w / 1000
                          if m.total_modules and m.module_pmax_w else None, False)
        self.set_if_empty("module_pmax_w", lambda: m.system_capacity_kw * 1000 / m.total_modules
                          if m.system_capacity_kw and m.total_modules else None, False)
        if m.total_modules is None and m.system_capacity_kw and m.module_pmax_w:
            m.total_modules = round(m.system_capacity_kw * 1000 / m.module_pmax_w)
        self.set_if_empty("inverter_total_ac_kw", lambda: m.inverter_ac_power_kw * m.inverter_count
                          if m.inverter_ac_power_kw and m.inverter_count else None, False)
        self.set_if_empty("inverter_ac_power_kw", lambda: m.inverter_total_ac_kw / m.inverter_count
                          if m.inverter_total_ac_kw and m.inverter_count else None, False)
        self.set_if_empty("inverter_count", lambda: max(1, round(m.inverter_total_ac_kw / m.inverter_ac_power_kw))
                          if m.inverter_total_ac_kw and m.inverter_ac_power_kw else None, False)
        self.set_if_empty("module_imp_a", lambda: m.module_pmax_w / m.module_vmp_v
                          if m.module_pmax_w and m.module_vmp_v else None, False)
        self.set_if_empty("strings_per_mppt", lambda: math.ceil(m.total_strings / (m.inverter_count * m.mppt_count))
                          if m.total_strings and m.inverter_count and m.mppt_count else None, False)

    # ---- tier 2: typical engineering values ------------------------------------------
    def assume(self) -> None:
        m = self.m
        t = TYPICAL
        self.set_if_empty("module_pmax_w", lambda: t["module_pmax_w"], True)
        self.set_if_empty("module_voc_v", lambda: next(v for limit, v in _VOC_BY_POWER if m.module_pmax_w <= limit), True)
        self.set_if_empty("module_vmp_v", lambda: round(m.module_voc_v * VMP_TO_VOC, 2), True)
        self.set_if_empty("module_imp_a", lambda: round(m.module_pmax_w / m.module_vmp_v, 2), True)
        self.set_if_empty("module_isc_a", lambda: round(m.module_imp_a / IMP_TO_ISC, 2), True)
        if m.temp_coeff_voc is None:
            m.temp_coeff_voc_raw = t["temp_coeff_pct"]
            m.temp_coeff_voc = t["temp_coeff_pct"] / 100
            self.assumed.append("temp_coeff_voc")
        self.set_if_empty("inverter_dc_max_voltage_v", lambda: t["inverter_dc_max_voltage_v"], True)
        self.set_if_empty("inverter_mppt_min_v", lambda: t["inverter_mppt_min_v"], True)
        self.set_if_empty("inverter_mppt_max_v", lambda: m.inverter_dc_max_voltage_v - 100, True)
        self.set_if_empty("modules_per_string", lambda: max(1, math.floor(
            t["string_voltage_fraction"] * m.inverter_dc_max_voltage_v / m.module_voc_v)), True)
        self.set_if_empty("system_capacity_kw", lambda: t["system_capacity_kw"], True)
        self.derive()
        self.set_if_empty("inverter_ac_power_kw", lambda: t["inverter_unit_kw"], True)
        self.set_if_empty("inverter_count", lambda: max(1, math.ceil(
            m.system_capacity_kw / t["dc_ac_ratio"] / m.inverter_ac_power_kw)), True)
        self.set_if_empty("mppt_count", lambda: t["mppt_count"], True)
        self.set_if_empty("dc_voltage_drop_percent", lambda: t["dc_voltage_drop_percent"], True)
        self.set_if_empty("ac_voltage_drop_percent", lambda: t["ac_voltage_drop_percent"], True)
        self.set_if_empty("dc_cable_size_mm2", lambda: t["dc_cable_size_mm2"], True)
        self.set_if_empty("tmin_c", lambda: t["tmin_c"], True)
        self.set_if_empty("tmax_c", lambda: t["tmax_c"], True)
        if _empty(m.module_model):
            m.module_model = f"{m.module_pmax_w:.0f} W crystalline module"
            self.assumed.append("module_model")
        if _empty(m.inverter_model):
            m.inverter_model = f"{m.inverter_ac_power_kw:.0f} kW string inverter"
            self.assumed.append("inverter_model")


def complete_design(merged: MergedExtraction) -> MergedExtraction:
    """Return a copy with every design input filled; typical values listed in assumed_fields."""
    filler = _Filler(replace(merged, assumed_fields=list(getattr(merged, "assumed_fields", None) or [])))
    filler.derive()
    filler.assume()
    filler.derive()
    filler.m.assumed_fields = filler.assumed
    return filler.m


def assumed_labels(merged: MergedExtraction) -> List[str]:
    return [LABELS.get(f, f) for f in (getattr(merged, "assumed_fields", None) or [])]


__all__ = ["complete_design", "assumed_labels", "TYPICAL", "LABELS"]
