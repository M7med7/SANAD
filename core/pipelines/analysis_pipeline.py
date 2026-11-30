"""
Pipeline 4: Analysis Engine with Standards Compliance.

Performs technical checks and tracks compliance with SEC/IEC standards.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from core.models import CableRun
from core.pipelines.extraction_pipeline import MergedExtraction
from core.pv_calcs import (
    DEFAULT_VMP_COEFF,
    DEFAULT_VOC_COEFF,
    STC_TEMP_C,
    cell_temperature,
    clipping_share,
    max_modules_per_string,
    module_design_load_pa,
    voltage_at_temp,
    wind_dynamic_pressure_pa,
)

logger = logging.getLogger(__name__)

# Voltage-drop limits (percent of nominal voltage)
DC_VD_LIMIT_PCT = 3.0
AC_VD_LIMIT_INV_PCT = 3.0      # inverter → combiner
AC_VD_LIMIT_FEEDER_PCT = 1.5   # combiner → MDB
TOTAL_VD_LIMIT_PCT = 5.0
MODULE_REAR_TEST_LOAD_PA = 2400.0  # typical datasheet rear (suction) test load


class Severity(str, Enum):
    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"
    PASS = "pass"


@dataclass
class Issue:
    """Single issue found during analysis."""
    severity: Severity
    title: str
    description: str
    actual_value: str = ""
    required_value: str = ""
    impact: str = ""
    recommendation: str = ""
    reference: str = ""
    priority_score: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity.value,
            "title": self.title,
            "description": self.description,
            "actual_value": self.actual_value,
            "required_value": self.required_value,
            "impact": self.impact,
            "recommendation": self.recommendation,
            "reference": self.reference,
            "priority_score": self.priority_score,
        }


@dataclass
class StandardCheck:
    """Individual check within a standard."""
    name: str
    description: str
    status: str  # "PASS", "FAIL", "WARNING", "NOT_CHECKED"
    actual_value: str = ""
    required_value: str = ""
    details: str = ""


@dataclass
class StandardCompliance:
    """Compliance status for a single standard."""
    standard_code: str
    standard_name: str
    description: str
    checks: List[StandardCheck] = field(default_factory=list)
    checks_total: int = 0
    checks_passed: int = 0
    checks_failed: int = 0
    checks_warning: int = 0
    compliance_percent: float = 0.0
    status: str = "NOT_CHECKED"


@dataclass
class CableInfo:
    """Information about cables used."""
    cable_type: str
    size_mm2: Optional[float] = None
    voltage_drop_percent: Optional[float] = None
    max_allowed_vd: float = 0.0
    status: str = "NOT_CHECKED"


@dataclass
class AnalysisResult:
    """Complete analysis result with standards compliance."""
    issues: List[Issue] = field(default_factory=list)
    standards_compliance: List[StandardCompliance] = field(default_factory=list)
    cables_info: List[CableInfo] = field(default_factory=list)
    overall_compliance_percent: float = 0.0
    critical_count: int = 0
    warning_count: int = 0
    pass_count: int = 0
    info_count: int = 0
    summary: str = ""
    overall_status: str = "unknown"
    calculated: Dict[str, Any] = field(default_factory=dict)
    top_issues: List[Issue] = field(default_factory=list)


# -------------------------------------------------------------------
# Standards Definitions
# -------------------------------------------------------------------
STANDARDS = {
    "IEC_62548": {
        "code": "IEC 62548:2016",
        "name": "PV Array Design Requirements",
        "description": "Design requirements for photovoltaic (PV) arrays",
    },
    "IEC_62109": {
        "code": "IEC 62109-1/2",
        "name": "Inverter Safety",
        "description": "Safety of power converters for PV systems",
    },
    "IEC_60364": {
        "code": "IEC 60364-7-712",
        "name": "PV Electrical Installations",
        "description": "Low-voltage electrical installations for PV",
    },
    "SEC_CONN": {
        "code": "SEC Connection v3",
        "name": "Saudi Grid Connection",
        "description": "SEC requirements for grid-connected PV systems",
    },
    "SEC_BEST": {
        "code": "SEC Best Practice v2",
        "name": "PV Design Guidelines",
        "description": "SEC best practices for PV system design in Saudi Arabia",
    },
}


class AnalysisEngine:
    """Performs technical analysis and standards compliance checking."""
    
    def __init__(self):
        self.issues: List[Issue] = []
        self.standards: Dict[str, StandardCompliance] = {}
        self.cables: List[CableInfo] = []
        self.calculated: Dict[str, Any] = {}
        self._init_standards()
    
    def _init_standards(self):
        """Initialize standards tracking."""
        for key, std in STANDARDS.items():
            self.standards[key] = StandardCompliance(
                standard_code=std["code"],
                standard_name=std["name"],
                description=std["description"],
                checks=[],
            )
    
    def _add_check(self, standard_key: str, check: StandardCheck):
        """Add a check to a standard."""
        if standard_key in self.standards:
            std = self.standards[standard_key]
            std.checks.append(check)
    
    def _finalize_standards(self):
        """Calculate compliance percentages for all standards."""
        for std in self.standards.values():
            std.checks_total = len(std.checks)
            std.checks_passed = sum(1 for c in std.checks if c.status == "PASS")
            std.checks_failed = sum(1 for c in std.checks if c.status == "FAIL")
            std.checks_warning = sum(1 for c in std.checks if c.status == "WARNING")
            
            if std.checks_total > 0:
                # Passed = 100%, Warning = 50%, Failed = 0%
                score = std.checks_passed + (std.checks_warning * 0.5)
                std.compliance_percent = (score / std.checks_total) * 100
            else:
                std.compliance_percent = 0.0
            
            # Determine status
            if std.checks_total == 0:
                std.status = "NOT_CHECKED"
            elif std.checks_failed > 0:
                std.status = "NON_COMPLIANT"
            elif std.checks_warning > 0:
                std.status = "PARTIAL"
            else:
                std.status = "COMPLIANT"
    
    def _calculate_overall_compliance(self) -> float:
        """Calculate overall compliance percentage."""
        total_checks = 0
        total_passed = 0
        total_warnings = 0
        
        for std in self.standards.values():
            total_checks += std.checks_total
            total_passed += std.checks_passed
            total_warnings += std.checks_warning
        
        if total_checks == 0:
            return 0.0
        
        score = total_passed + (total_warnings * 0.5)
        return (score / total_checks) * 100
    
    def analyze(self, data: MergedExtraction) -> AnalysisResult:
        """Run all analysis checks."""
        self.issues = []
        self._init_standards()
        self.cables = []
        self.calculated = {}
        
        # Run all checks
        self._check_string_voltage(data)
        self._check_mppt_voltage(data)
        self._check_dc_ac_ratio(data)
        self._check_voltage_drop(data)
        self._check_environmental(data)
        self._check_module_compatibility(data)
        self._check_protection(data)
        self._extract_cable_info(data)
        self._note_typical_values(data)
        
        # Finalize standards
        self._finalize_standards()
        
        # Calculate overall compliance
        overall_compliance = self._calculate_overall_compliance()
        
        # Count issues by severity
        critical = sum(1 for i in self.issues if i.severity == Severity.CRITICAL)
        warning = sum(1 for i in self.issues if i.severity == Severity.WARNING)
        passed = sum(1 for i in self.issues if i.severity == Severity.PASS)
        info = sum(1 for i in self.issues if i.severity == Severity.INFO)
        
        # Determine overall status
        if critical > 0:
            overall_status = "fail"
        elif warning > 0:
            overall_status = "review"
        else:
            overall_status = "pass"
        
        # Get top issues (sorted by priority)
        sorted_issues = sorted(self.issues, key=lambda x: x.priority_score, reverse=True)
        top_issues = [i for i in sorted_issues if i.severity in [Severity.CRITICAL, Severity.WARNING]][:5]
        
        return AnalysisResult(
            issues=self.issues,
            standards_compliance=list(self.standards.values()),
            cables_info=self.cables,
            overall_compliance_percent=overall_compliance,
            critical_count=critical,
            warning_count=warning,
            pass_count=passed,
            info_count=info,
            overall_status=overall_status,
            calculated=self.calculated,
            top_issues=top_issues,
        )
    
    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _issue(self, severity: Severity, title: str, description: str, **kw: Any) -> None:
        self.issues.append(Issue(severity=severity, title=title, description=description, **kw))

    def _voc_coeff(self, data: MergedExtraction) -> Tuple[float, bool]:
        """Return (coefficient in 1/°C, used_default)."""
        coeff = data.temp_coeff_voc
        if coeff is not None:
            return coeff, False
        raw = getattr(data, "temp_coeff_voc_raw", None)
        if raw is not None:
            self._issue(
                Severity.WARNING,
                "Implausible Voc Temperature Coefficient",
                f"Extracted value {raw} is outside -0.10…-0.60 %/°C and was not used",
                actual_value=str(raw),
                required_value="-0.10 to -0.60 %/°C",
                impact="Cold-weather voltage computed with a typical default instead",
                recommendation="Check the module datasheet and confirm the Voc coefficient",
                reference="IEC 61215 / module datasheet",
                priority_score=65,
            )
        else:
            self._issue(
                Severity.INFO,
                "Voc Temperature Coefficient Not Found",
                f"Using typical value {DEFAULT_VOC_COEFF * 100:.2f} %/°C",
                recommendation="Upload the module datasheet to use its actual coefficient",
                reference="Module datasheet",
                priority_score=20,
            )
        return DEFAULT_VOC_COEFF, True

    # ------------------------------------------------------------------
    # IEC 62548: maximum string voltage at the coldest expected temperature
    # ------------------------------------------------------------------
    def _check_string_voltage(self, data: MergedExtraction) -> None:
        """String Voc at Tmin vs inverter DC max (IEC 62548 §7.3 / NEC 690.7)."""
        voc = data.module_voc_v
        mps = data.modules_per_string
        inv_vmax = data.inverter_dc_max_voltage_v
        tmin = data.tmin_c

        missing = [n for n, v in (("module Voc", voc), ("modules per string", mps),
                                   ("inverter DC max", inv_vmax), ("Tmin", tmin)) if v is None]
        if missing:
            self._add_check("IEC_62548", StandardCheck(
                name="String Voltage at Tmin",
                description="Insufficient data for voltage check",
                status="NOT_CHECKED",
                details="Missing: " + ", ".join(missing),
            ))
            return

        coeff, _ = self._voc_coeff(data)
        # At sunrise the cell is at ambient temperature, so ambient Tmin is the
        # correct (conservative) cell temperature for the maximum-voltage check.
        voc_cold = voltage_at_temp(voc, coeff, tmin)
        string_voc_cold = voc_cold * mps
        margin = inv_vmax - string_voc_cold
        margin_pct = (margin / inv_vmax) * 100 if inv_vmax > 0 else 0.0
        max_mps = max_modules_per_string(inv_vmax, voc_cold)

        self.calculated.update({
            "module_voc_v": voc,
            "temp_coeff_used": coeff,
            "temp_coeff_percent": round(coeff * 100, 3),
            "delta_t": tmin - STC_TEMP_C,
            "voc_cold_per_module": round(voc_cold, 2),
            "string_voc_at_tmin": round(string_voc_cold, 1),
            "modules_per_string": mps,
            "inverter_dc_max": inv_vmax,
            "voltage_margin_v": round(margin, 1),
            "voltage_margin_pct": round(margin_pct, 1),
            "max_modules_per_string": max_mps,
        })

        if string_voc_cold > inv_vmax:
            self._add_check("IEC_62548", StandardCheck(
                name="String Voltage at Tmin",
                description="String Voc must not exceed inverter DC max",
                status="FAIL",
                actual_value=f"{string_voc_cold:.0f}V",
                required_value=f"≤ {inv_vmax:.0f}V",
            ))
            self._issue(
                Severity.CRITICAL,
                "⚡ String Voltage Exceeds Inverter Maximum",
                f"At {tmin:.1f}°C, string Voc ({string_voc_cold:.0f}V) exceeds inverter max ({inv_vmax:.0f}V)",
                actual_value=f"{string_voc_cold:.0f}V ({mps} modules × {voc_cold:.1f}V)",
                required_value=f"≤ {inv_vmax:.0f}V",
                impact="Inverter DC input over-voltage: equipment damage and warranty loss",
                recommendation=f"Reduce modules per string from {mps} to {max_mps}",
                reference="IEC 62548 §7.3",
                priority_score=100,
            )
        elif margin_pct < 5.0:
            self._add_check("IEC_62548", StandardCheck(
                name="String Voltage at Tmin",
                description="String Voc within limits but margin tight",
                status="WARNING",
                actual_value=f"{string_voc_cold:.0f}V ({margin_pct:.1f}% margin)",
                required_value=f"≤ {inv_vmax:.0f}V (>5% margin recommended)",
            ))
            self._issue(
                Severity.WARNING,
                "String Voltage Margin Tight",
                f"Voltage margin ({margin_pct:.1f}%) below 5% recommended",
                actual_value=f"{string_voc_cold:.0f}V",
                required_value=f"≤ {inv_vmax:.0f}V with >5% margin",
                impact="Little headroom for record cold or datasheet tolerance",
                recommendation=f"Maximum is {max_mps} modules per string; consider one fewer for margin",
                reference="IEC 62548 §7.3",
                priority_score=70,
            )
        else:
            self._add_check("IEC_62548", StandardCheck(
                name="String Voltage at Tmin",
                description="String Voc within safe limits",
                status="PASS",
                actual_value=f"{string_voc_cold:.0f}V ({margin_pct:.1f}% margin)",
                required_value=f"≤ {inv_vmax:.0f}V",
            ))
            self._issue(
                Severity.PASS,
                "String Voltage OK",
                f"String Voc ({string_voc_cold:.0f}V) within limits with {margin_pct:.1f}% margin",
                actual_value=f"{string_voc_cold:.0f}V",
                required_value=f"≤ {inv_vmax:.0f}V",
                impact="Safe operation",
                recommendation="No action required",
                reference="IEC 62548 §7.3",
            )

    # ------------------------------------------------------------------
    # IEC 62548: string operating voltage inside the MPPT window
    # ------------------------------------------------------------------
    def _check_mppt_voltage(self, data: MergedExtraction) -> None:
        """String Vmp at hot cell temperature ≥ MPPT min, and at Tmin ≤ MPPT max."""
        vmp = data.module_vmp_v
        mps = data.modules_per_string
        mppt_min = data.inverter_mppt_min_v
        mppt_max = data.inverter_mppt_max_v
        tmin = data.tmin_c
        tmax = data.tmax_c

        if not all([vmp, mps, mppt_min, mppt_max]):
            self._add_check("IEC_62548", StandardCheck(
                name="MPPT Voltage Range",
                description="Insufficient data for MPPT check",
                status="NOT_CHECKED",
                details="Needs module Vmp, modules per string and inverter MPPT range",
            ))
            return

        if tmax is not None:
            # Panels run far hotter than the air: use the NOCT cell-temperature
            # model and the (steeper) Vmp coefficient, not ambient Tmax.
            cell_hot = cell_temperature(tmax)
            string_vmp_hot = voltage_at_temp(vmp, DEFAULT_VMP_COEFF, cell_hot) * mps
            self.calculated["cell_temp_at_tmax"] = round(cell_hot, 1)
            self.calculated["string_vmp_at_tmax"] = round(string_vmp_hot, 1)
            ok = string_vmp_hot >= mppt_min
            self._add_check("IEC_62548", StandardCheck(
                name="MPPT Range at High Temp",
                description="String Vmp must stay above MPPT minimum on the hottest day",
                status="PASS" if ok else "WARNING",
                actual_value=f"{string_vmp_hot:.0f}V at cell {cell_hot:.0f}°C (air {tmax:.0f}°C)",
                required_value=f"≥ {mppt_min:.0f}V",
            ))
            if not ok:
                self._issue(
                    Severity.WARNING,
                    "String Voltage Below MPPT at High Temp",
                    f"At {cell_hot:.0f}°C cell temperature, string Vmp falls below MPPT minimum",
                    actual_value=f"{string_vmp_hot:.0f}V",
                    required_value=f"≥ {mppt_min:.0f}V",
                    impact="Inverter leaves the MPPT window on hot afternoons: energy loss",
                    recommendation="Add modules per string or use an inverter with a lower MPPT minimum",
                    reference="IEC 62548",
                    priority_score=60,
                )

        if tmin is not None:
            coeff, _ = (data.temp_coeff_voc, False) if data.temp_coeff_voc is not None else (DEFAULT_VOC_COEFF, True)
            string_vmp_cold = voltage_at_temp(vmp, coeff, tmin) * mps
            self.calculated["string_vmp_at_tmin"] = round(string_vmp_cold, 1)
            ok = string_vmp_cold <= mppt_max
            self._add_check("IEC_62548", StandardCheck(
                name="MPPT Range at Low Temp",
                description="String Vmp must stay below MPPT maximum on the coldest morning",
                status="PASS" if ok else "WARNING",
                actual_value=f"{string_vmp_cold:.0f}V at {tmin:.1f}°C",
                required_value=f"≤ {mppt_max:.0f}V",
            ))
            if not ok:
                self._issue(
                    Severity.WARNING,
                    "String Voltage Above MPPT at Low Temp",
                    f"At {tmin:.1f}°C, string Vmp exceeds MPPT maximum",
                    actual_value=f"{string_vmp_cold:.0f}V",
                    required_value=f"≤ {mppt_max:.0f}V",
                    impact="Energy loss during cold mornings",
                    recommendation="Reduce modules per string",
                    reference="IEC 62548",
                    priority_score=60,
                )

        if data.module_isc_a:
            self.calculated["module_isc_a"] = data.module_isc_a

    # ------------------------------------------------------------------
    # Sizing: DC/AC ratio
    # ------------------------------------------------------------------
    def _check_dc_ac_ratio(self, data: MergedExtraction) -> None:
        """DC/AC ratio against the 1.0–1.3 design band."""
        dc_power = data.system_capacity_kw
        inverter_count = data.inverter_count or 1
        ac_power = getattr(data, "inverter_total_ac_kw", None) or (
            data.inverter_ac_power_kw * inverter_count if data.inverter_ac_power_kw else None)

        if not dc_power or not ac_power:
            self._add_check("SEC_BEST", StandardCheck(
                name="DC/AC Ratio",
                description="Insufficient data for DC/AC ratio check",
                status="NOT_CHECKED",
                details="Needs DC capacity (SLD or modules × Pmax) and inverter AC rating",
            ))
            return

        ratio = dc_power / ac_power
        share = clipping_share(ratio)
        self.calculated.update({
            "dc_ac_ratio": round(ratio, 2),
            "dc_power_kw": dc_power,
            "ac_power_kw": ac_power,
            "inverter_count": inverter_count,
            "stc_power_above_ac_pct": round(share * 100, 1),
        })

        band = "1.0 - 1.3"
        if ratio > 1.5:
            status, severity, title = "FAIL", Severity.CRITICAL, "DC/AC Ratio Too High"
            impact = (f"{share * 100:.0f}% of STC DC power is above the inverter rating "
                      "and is clipped at peak; annual loss needs a yield simulation")
            rec, score = "Use a larger inverter or reduce the module count", 90
        elif ratio > 1.3:
            status, severity, title = "WARNING", Severity.WARNING, "DC/AC Ratio High"
            impact = f"Clipping at peak irradiance ({share * 100:.0f}% of STC DC power above AC rating)"
            rec, score = "Confirm clipping losses with a yield simulation or use a larger inverter", 50
        elif ratio < 1.0:
            status, severity, title = "WARNING", Severity.WARNING, "DC/AC Ratio Low"
            impact = "Inverter under-utilised: higher cost per kWh"
            rec, score = "Add modules or use a smaller inverter", 40
        else:
            self._add_check("SEC_BEST", StandardCheck(
                name="DC/AC Ratio", description="DC/AC ratio within optimal range",
                status="PASS", actual_value=f"{ratio:.2f}", required_value=band,
            ))
            return

        self._add_check("SEC_BEST", StandardCheck(
            name="DC/AC Ratio", description=f"DC/AC ratio outside {band}",
            status=status, actual_value=f"{ratio:.2f}", required_value=band,
        ))
        self._issue(severity, title, f"DC/AC ratio ({ratio:.2f}) outside recommended {band}",
                    actual_value=f"{ratio:.2f}", required_value=band, impact=impact,
                    recommendation=rec, reference="SEC Best Practice v2", priority_score=score)

    # ------------------------------------------------------------------
    # Cable voltage drop
    # ------------------------------------------------------------------
    def _check_voltage_drop(self, data: MergedExtraction) -> None:
        """Per-run AC checks when the workbook was parsed; otherwise summary limits."""
        runs = list(getattr(data, "ac_cable_runs", None) or [])
        if runs:
            self._check_ac_runs(runs, data.ac_operating_voltage_v or 400.0)
        self._check_summary_voltage_drop(data, skip_ac=bool(runs))

    def _check_ac_runs(self, runs: List[CableRun], voltage_v: float) -> None:
        limits = {"inverter_to_combiner": AC_VD_LIMIT_INV_PCT, "combiner_to_mdb": AC_VD_LIMIT_FEEDER_PCT}
        labels = {"inverter_to_combiner": "Inverter → Combiner", "combiner_to_mdb": "Combiner → MDB"}
        self.calculated["ac_operating_voltage_v"] = voltage_v
        self.calculated["ac_runs_checked"] = len(runs)

        for segment, limit in limits.items():
            seg_runs = [r for r in runs if r.segment == segment]
            if not seg_runs:
                continue
            worst = max(seg_runs, key=lambda r: r.stated_vd_pct)
            over = [r for r in seg_runs if r.stated_vd_pct > limit]
            only_at_reduced = [r for r in seg_runs
                               if r.stated_vd_pct <= limit < r.calc_vd_pct]
            self.calculated[f"max_vd_{segment}_pct"] = round(worst.stated_vd_pct, 2)
            status = "FAIL" if over else ("WARNING" if only_at_reduced else "PASS")
            self._add_check("IEC_60364", StandardCheck(
                name=f"AC Voltage Drop ({labels[segment]})",
                description=f"{len(seg_runs)} runs, limit {limit:.1f}%",
                status=status,
                actual_value=f"max {worst.stated_vd_pct:.2f}% ({worst.source})",
                required_value=f"≤ {limit:.1f}%",
            ))
            if over:
                names = ", ".join(r.source for r in over[:6]) + ("…" if len(over) > 6 else "")
                self._issue(
                    Severity.WARNING,
                    f"AC Voltage Drop Over Limit ({labels[segment]})",
                    f"{len(over)} run(s) exceed {limit:.1f}%: {names}",
                    actual_value=f"max {worst.stated_vd_pct:.2f}%",
                    required_value=f"≤ {limit:.1f}%",
                    impact="Energy loss and voltage-rise risk at the inverter terminals",
                    recommendation="Increase conductor size or shorten the run",
                    reference="IEC 60364-5-52 Annex G",
                    priority_score=55,
                )
            if only_at_reduced:
                worst_calc = max(only_at_reduced, key=lambda r: r.calc_vd_pct)
                implied = worst_calc.current_a * worst_calc.stated_vd_pct / worst_calc.calc_vd_pct
                self._issue(
                    Severity.WARNING,
                    f"AC Voltage Drop Passes Only at Reduced Current ({labels[segment]})",
                    (f"{len(only_at_reduced)} run(s) pass at the workbook's stated drop but exceed "
                     f"{limit:.1f}% when recomputed at the table's own I max "
                     f"(e.g. {worst_calc.source}: {worst_calc.stated_vd_pct:.2f}% stated vs "
                     f"{worst_calc.calc_vd_pct:.2f}% at {worst_calc.current_a:.1f} A; the sheet value "
                     f"implies ≈{implied:.0f} A)"),
                    actual_value=f"up to {worst_calc.calc_vd_pct:.2f}% at I max",
                    required_value=f"≤ {limit:.1f}%",
                    impact="Compliance depends on which current the drop is evaluated at",
                    recommendation="Confirm the design current used for voltage drop (inverter rated vs. 1.2–1.25× sizing current)",
                    reference="IEC 60364-5-52 Annex G",
                    priority_score=45,
                )

        def flagged_above(r: CableRun) -> bool:
            return r.stated_vd_pct <= limits[r.segment] < r.calc_vd_pct

        mismatched = [r for r in runs
                      if abs(r.calc_vd_pct - r.stated_vd_pct) > 0.05 and not flagged_above(r)]
        if mismatched:
            self._issue(
                Severity.INFO,
                "Workbook Voltage Drop Differs From Its Inputs",
                f"{len(mismatched)} run(s) where the stated VD% does not equal Z·I·L/(10·V·n) at {voltage_v:.0f} V",
                recommendation="Check the voltage-drop formula and current used in the workbook",
                reference="Cable sizing workbook",
                priority_score=15,
            )

    def _check_summary_voltage_drop(self, data: MergedExtraction, skip_ac: bool) -> None:
        dc_vd = data.dc_voltage_drop_percent
        ac_vd = data.ac_voltage_drop_percent

        if dc_vd is not None:
            self.calculated["dc_voltage_drop_pct"] = dc_vd
            if dc_vd > DC_VD_LIMIT_PCT:
                self._issue(Severity.WARNING, "DC Voltage Drop High",
                            f"DC voltage drop ({dc_vd:.2f}%) exceeds {DC_VD_LIMIT_PCT:.0f}% limit",
                            actual_value=f"{dc_vd:.2f}%", required_value=f"≤ {DC_VD_LIMIT_PCT:.0f}%",
                            impact="Energy loss", recommendation="Increase DC cable size",
                            reference="IEC 62548", priority_score=55)

        if ac_vd is not None:
            self.calculated["ac_voltage_drop_pct"] = ac_vd
            if not skip_ac and ac_vd > AC_VD_LIMIT_INV_PCT:
                self._issue(Severity.WARNING, "AC Voltage Drop High",
                            f"AC voltage drop ({ac_vd:.2f}%) exceeds {AC_VD_LIMIT_INV_PCT:.0f}% limit",
                            actual_value=f"{ac_vd:.2f}%", required_value=f"≤ {AC_VD_LIMIT_INV_PCT:.0f}%",
                            impact="Energy loss, voltage regulation issues",
                            recommendation="Increase AC cable size",
                            reference="IEC 60364-5-52 Annex G", priority_score=55)

        if dc_vd is not None and ac_vd is not None:
            total_vd = dc_vd + ac_vd
            self.calculated["total_voltage_drop_pct"] = round(total_vd, 2)
            if total_vd > TOTAL_VD_LIMIT_PCT:
                self._issue(Severity.WARNING, "Total Voltage Drop High",
                            f"Total voltage drop ({total_vd:.2f}%) exceeds {TOTAL_VD_LIMIT_PCT:.0f}% limit",
                            actual_value=f"{total_vd:.2f}%", required_value=f"≤ {TOTAL_VD_LIMIT_PCT:.0f}%",
                            impact="Significant energy loss",
                            recommendation="Review cable sizing for both DC and AC",
                            reference="IEC 60364-5-52 Annex G", priority_score=60)
        elif dc_vd is not None or ac_vd is not None:
            available = dc_vd if dc_vd is not None else ac_vd
            missing_side = "AC" if dc_vd is not None else "DC"
            self.calculated["total_voltage_drop_pct"] = available
            self._issue(Severity.INFO, f"{missing_side} Voltage Drop Missing",
                        f"{missing_side} voltage drop not provided; total uses the available side only",
                        actual_value=f"{available:.2f}%",
                        required_value="Provide both AC and DC drops for a full check",
                        impact="Total voltage drop may be understated",
                        recommendation=f"Add {missing_side} voltage drop to the cable sizing workbook",
                        reference="IEC 60364-5-52 Annex G", priority_score=20)

    # ------------------------------------------------------------------
    # Site environment
    # ------------------------------------------------------------------
    def _check_environmental(self, data: MergedExtraction) -> None:
        location = data.location or ""
        tmax = data.tmax_c
        current_wind = getattr(data, "current_wind_speed", None)
        max_wind = getattr(data, "max_wind_speed", None)
        if current_wind is not None:
            self.calculated["current_wind_speed_kmh"] = current_wind
        if max_wind is not None:
            self._check_wind_load(max_wind)

        coastal_keywords = ("jeddah", "dammam", "yanbu", "jubail", "khobar", "jizan", "jazan",
                            "rabigh", "qatif", "neom", "duba", "umluj")
        if any(k in location.lower() for k in coastal_keywords):
            self._add_check("SEC_CONN", StandardCheck(
                name="Coastal Environment",
                description="Salt-mist and corrosion protection required",
                status="WARNING",
                actual_value=f"Location: {location}",
                required_value="IEC 61701 salt-mist rated modules, C5 corrosion protection",
            ))
            self._issue(Severity.INFO, "Coastal Location",
                        f"Site ({location}) is in a coastal area",
                        actual_value=location,
                        required_value="IEC 61701 modules; ISO 12944 C5 structures",
                        impact="Corrosion of frames, racking and enclosures",
                        recommendation="Specify salt-mist tested modules and C5-rated coatings/enclosures",
                        reference="IEC 61701 / ISO 12944", priority_score=30)
        else:
            self._add_check("SEC_CONN", StandardCheck(
                name="Environment", description="Non-coastal location",
                status="PASS", actual_value=f"Location: {location}",
            ))

        if tmax is not None and tmax > 45:
            self._add_check("SEC_BEST", StandardCheck(
                name="High Temperature", description="Equipment derating required above 45°C",
                status="WARNING", actual_value=f"{tmax}°C",
                required_value="Equipment rated for site temperature",
            ))
            self._issue(Severity.INFO, "High Ambient Temperature",
                        f"Design temperature ({tmax}°C) exceeds 45°C",
                        actual_value=f"{tmax}°C", required_value="Equipment rated for >45°C",
                        impact="Inverter output derating and cable ampacity derating",
                        recommendation="Verify inverter derating curve and cable correction factors",
                        reference="SEC Best Practice", priority_score=25)
        elif tmax is not None:
            self._add_check("SEC_BEST", StandardCheck(
                name="Temperature", description="Operating temperature within normal range",
                status="PASS", actual_value=f"{tmax}°C max",
            ))

    def _check_wind_load(self, max_wind_kmh: float) -> None:
        """Screening check: gust dynamic pressure vs module design load (no pressure coefficient)."""
        q = wind_dynamic_pressure_pa(max_wind_kmh)
        design = module_design_load_pa(MODULE_REAR_TEST_LOAD_PA)
        self.calculated.update({
            "max_wind_speed_kmh": max_wind_kmh,
            "rear_static_load_pa": round(q, 1),
            "rear_static_rating_pa": round(design, 0),
        })
        ok = q <= design
        self._add_check("SEC_BEST", StandardCheck(
            name="Rear Static Load (Wind)",
            description="Gust dynamic pressure vs module design load (test load ÷ 1.5)",
            status="PASS" if ok else "WARNING",
            actual_value=f"{q:.0f} Pa",
            required_value=f"≤ {design:.0f} Pa",
            details="Screening only: excludes pressure coefficients and return period",
        ))
        if not ok:
            self._issue(Severity.WARNING, "Wind Pressure Exceeds Module Design Load",
                        f"Gust pressure {q:.0f} Pa exceeds design load {design:.0f} Pa",
                        actual_value=f"{q:.0f} Pa", required_value=f"≤ {design:.0f} Pa",
                        impact="Risk of module/frame damage under extreme wind",
                        recommendation="Verify module load rating and racking design to local wind code",
                        reference="IEC 61215-2 MQT 16", priority_score=55)
        if max_wind_kmh >= 80:
            self._issue(Severity.INFO, "High Wind Gusts",
                        f"Historical max gust = {max_wind_kmh:.1f} km/h",
                        actual_value=f"{max_wind_kmh:.1f} km/h",
                        required_value="Verify structural/wind load rating",
                        impact="Structural and mounting stress",
                        recommendation="Confirm racking anchorage and wind load design per local code",
                        reference="SBC 301 (Saudi Building Code loads)", priority_score=25)

    def _check_module_compatibility(self, data: MergedExtraction) -> None:
        """Record per-MPPT current for display (no inverter input-current limit extracted yet)."""
        if data.module_isc_a and data.strings_per_mppt:
            self.calculated["total_string_current_per_mppt"] = round(data.module_isc_a * data.strings_per_mppt, 1)

    def _check_protection(self, data: MergedExtraction) -> None:
        """Items that need documents SANAD does not parse yet: reported, never auto-passed."""
        self._add_check("IEC_60364", StandardCheck(
            name="Protection Coordination",
            description="Verify protection device coordination",
            status="NOT_CHECKED",
            details="Manual verification required",
        ))
        self._add_check("SEC_CONN", StandardCheck(
            name="Anti-Islanding",
            description="Inverter anti-islanding certification (IEC 62116)",
            status="NOT_CHECKED",
            details="Confirm on the inverter certificate; not extracted from datasheets",
        ))

    def _note_typical_values(self, data: MergedExtraction) -> None:
        """List inputs that used typical engineering values instead of document values."""
        assumed = getattr(data, "assumed_fields", None) or []
        if not assumed:
            return
        from core.fill_gaps import assumed_labels

        labels = assumed_labels(data)
        self.calculated["typical_value_inputs"] = labels
        self._issue(
            Severity.INFO,
            "Typical Values Used",
            "Typical engineering values used for: " + ", ".join(labels),
            recommendation="Upload the module/inverter datasheets or edit these values to review the actual design",
            reference="Design inputs",
            priority_score=35,
        )

    def _extract_cable_info(self, data: MergedExtraction) -> None:
        """Cable summary for the report; status is NOT_CHECKED when no drop is known."""
        def status(vd: Optional[float], limit: float) -> str:
            if vd is None:
                return "NOT_CHECKED"
            return "PASS" if vd <= limit else "FAIL"

        if data.dc_cable_size_mm2:
            self.cables.append(CableInfo(
                cable_type="DC String Cable",
                size_mm2=data.dc_cable_size_mm2,
                voltage_drop_percent=data.dc_voltage_drop_percent,
                max_allowed_vd=DC_VD_LIMIT_PCT,
                status=status(data.dc_voltage_drop_percent, DC_VD_LIMIT_PCT),
            ))
        if data.ac_cable_size_mm2:
            self.cables.append(CableInfo(
                cable_type="AC Main Cable",
                size_mm2=data.ac_cable_size_mm2,
                voltage_drop_percent=data.ac_voltage_drop_percent,
                max_allowed_vd=AC_VD_LIMIT_INV_PCT,
                status=status(data.ac_voltage_drop_percent, AC_VD_LIMIT_INV_PCT),
            ))


def run_analysis_pipeline(data: MergedExtraction) -> AnalysisResult:
    """Run the complete analysis pipeline."""
    engine = AnalysisEngine()
    return engine.analyze(data)
