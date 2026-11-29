"""
Parser for the AC cable sizing workbook (e.g. "AC Cable_Sizing_Equations.xlsx").

Expected layout of the voltage-drop sheet: one row per inverter with its
inverter → combiner run, and on the first inverter row of each group the
combiner → MDB run in the right-hand columns. Header rows may repeat between
combiner groups; they are skipped because their first cell is not "InverterN".
"""
from __future__ import annotations

import io
import logging
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd

from core.models import CableRun
from core.pv_calcs import ac_voltage_drop_pct

logger = logging.getLogger(__name__)

DEFAULT_LV_VOLTAGE_V = 400.0  # SEC low-voltage network, 400/230 V
_INVERTER_RE = re.compile(r"^inverter\s*\d+$", re.IGNORECASE)
_PARALLEL_RE = re.compile(r"^\s*(\d+)\s*[x×]\s*(\d+(?:\.\d+)?)\s*$", re.IGNORECASE)


def _norm(col: object) -> str:
    return re.sub(r"\s+", " ", str(col)).strip().lower()


def _find_vd_sheet(sheets: Dict[str, pd.DataFrame]) -> Optional[str]:
    for name, df in sheets.items():
        cols = [_norm(c) for c in df.columns]
        if any(c.startswith("inverter") for c in cols) and any("voltage drop" in c for c in cols):
            return name
    return None


def _operating_voltage(sheets: Dict[str, pd.DataFrame]) -> float:
    """Read 'Operating Voltage' from an inputs sheet, falling back to 400 V."""
    for df in sheets.values():
        first = df.columns[0] if len(df.columns) else None
        if first is None or len(df.columns) < 2:
            continue
        labels = [_norm(first)] + [_norm(v) for v in df.iloc[:, 0].tolist()]
        values = [df.columns[1]] + df.iloc[:, 1].tolist()
        for label, value in zip(labels, values):
            if "operating voltage" in label:
                try:
                    voltage = float(value)
                except (TypeError, ValueError):
                    continue
                if voltage > 0:
                    return voltage
    return DEFAULT_LV_VOLTAGE_V


def _parse_cable_desc(desc: object) -> Tuple[int, str]:
    """'4 x 185' → (4, '4 x 185'); '240' → (1, '240')."""
    text = str(desc).strip()
    if text.endswith(".0"):
        text = text[:-2]
    match = _PARALLEL_RE.match(text)
    return (int(match.group(1)), text) if match else (1, text)


def _columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Group the raw column names by meaning; index 0 = inverter side, 1 = combiner side."""
    groups: Dict[str, List[str]] = {"length": [], "size": [], "current": [], "impedance": [], "vd": []}
    for col in df.columns:
        c = _norm(col)
        if c.startswith("length"):
            groups["length"].append(col)
        elif c.startswith("cable size"):
            groups["size"].append(col)
        elif c.startswith("i max"):
            groups["current"].append(col)
        elif c.startswith("impedance"):
            groups["impedance"].append(col)
        elif c.startswith("voltage drop"):
            groups["vd"].append(col)
    missing = [k for k, v in groups.items() if len(v) < 2]
    if missing:
        raise ValueError(f"Voltage-drop sheet is missing paired columns: {', '.join(missing)}")
    return groups


def _run_from_row(row: pd.Series, cols: Dict[str, List[str]], side: int, segment: str,
                  source: str, target: str, voltage_v: float) -> CableRun:
    parallel, desc = _parse_cable_desc(row[cols["size"][side]])
    length = float(row[cols["length"][side]])
    current = float(row[cols["current"][side]])
    impedance = float(row[cols["impedance"][side]])
    return CableRun(
        segment=segment,
        source=source,
        target=target,
        length_m=length,
        cable_desc=desc,
        parallel_runs=parallel,
        current_a=current,
        impedance_mv_a_m=impedance,
        stated_vd_pct=float(row[cols["vd"][side]]),
        calc_vd_pct=ac_voltage_drop_pct(impedance, current, length, voltage_v, parallel),
    )


def parse_ac_cable_workbook(file_bytes: bytes) -> Tuple[List[CableRun], float]:
    """
    Parse every AC run from the workbook.

    Returns (runs, operating_voltage_v). Raises ValueError when no sheet in the
    workbook has the expected inverter / voltage-drop layout.
    """
    sheets = pd.read_excel(io.BytesIO(file_bytes), sheet_name=None)
    sheet = _find_vd_sheet(sheets)
    if sheet is None:
        raise ValueError("No sheet with inverter rows and 'Voltage Drop' columns found")
    voltage_v = _operating_voltage(sheets)

    df = sheets[sheet]
    inverter_col = df.columns[0]
    combiner_col = next((c for c in df.columns if _norm(c) == "combiner"), None)
    cols = _columns(df)

    runs: List[CableRun] = []
    current_combiner = "Combiner"
    for _, row in df.iterrows():
        name = str(row[inverter_col]).strip()
        if not _INVERTER_RE.match(name):
            continue  # repeated header rows and blanks
        if combiner_col is not None and pd.notna(row[combiner_col]):
            current_combiner = str(row[combiner_col]).strip()
            try:
                runs.append(_run_from_row(row, cols, 1, "combiner_to_mdb",
                                          current_combiner, "MDB", voltage_v))
            except (TypeError, ValueError) as exc:
                logger.warning("Skipping combiner run for %s: %s", current_combiner, exc)
        try:
            runs.append(_run_from_row(row, cols, 0, "inverter_to_combiner",
                                      name, current_combiner, voltage_v))
        except (TypeError, ValueError) as exc:
            logger.warning("Skipping inverter run %s: %s", name, exc)

    if not runs:
        raise ValueError(f"Sheet '{sheet}' contains no readable cable runs")
    return runs, voltage_v
