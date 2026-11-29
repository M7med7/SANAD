"""Data models for AC cable runs parsed from the cable sizing workbook."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CableRun:
    """
    One AC cable run (inverter → combiner, or combiner → MDB).

    stated_vd_pct is the value typed in the workbook. calc_vd_pct is recomputed
    from the row's own impedance, current and length, so the two can be compared.
    """
    segment: str  # "inverter_to_combiner" | "combiner_to_mdb"
    source: str
    target: str
    length_m: float
    cable_desc: str
    parallel_runs: int
    current_a: float
    impedance_mv_a_m: float
    stated_vd_pct: float
    calc_vd_pct: float

    @property
    def governing_vd_pct(self) -> float:
        """Voltage drop used for the limit check: the workbook's own value."""
        return self.stated_vd_pct
