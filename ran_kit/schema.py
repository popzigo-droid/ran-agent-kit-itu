"""Typed 3GPP / O-RAN KPI, configuration, diagnosis, action, and SLA schemas.

All ranges align with common 3GPP TS 38.331 / TS 28.552 5G NR radio KPIs and
O-RAN E2SM-KPM measurement conventions. Zero external runtime dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

# Valid 3GPP TS 38.331 TimeToTrigger values (milliseconds)
VALID_TTT_MS: tuple[int, ...] = (
    0,
    40,
    64,
    80,
    100,
    128,
    160,
    256,
    320,
    480,
    512,
    640,
    1024,
    1280,
    2560,
    5120,
)

# Practical operational subset permitted for automated optimization
AUTOMATED_TTT_MS: tuple[int, ...] = (40, 64, 80, 100, 128, 160, 256, 320, 480, 512, 640)


class FaultCategory(str, Enum):
    """Canonical RAN fault and optimization categories."""

    NORMAL = "normal"
    PCI_COLLISION = "pci_collision"
    SLEEPING_CELL = "sleeping_cell"
    UL_INTERFERENCE = "ul_interference"
    HANDOVER_PING_PONG = "handover_ping_pong"
    PRB_CONGESTION = "prb_congestion"
    NIGHT_ENERGY_SAVING = "night_energy_saving"


FAULT_CLASSES_NO_NORMAL: tuple[FaultCategory, ...] = (
    FaultCategory.PCI_COLLISION,
    FaultCategory.SLEEPING_CELL,
    FaultCategory.UL_INTERFERENCE,
    FaultCategory.HANDOVER_PING_PONG,
    FaultCategory.PRB_CONGESTION,
    FaultCategory.NIGHT_ENERGY_SAVING,
)


class ActionType(str, Enum):
    """Supported closed-loop RAN control actions."""

    NO_ACTION = "no_action"
    ADJUST_TX_POWER = "adjust_tx_power"
    ADJUST_CIO = "adjust_cio"
    ADJUST_TTT = "adjust_ttt"
    REASSIGN_PCI = "reassign_pci"
    RESTART_CELL = "restart_cell"
    ENABLE_CARRIER_SLEEP = "enable_carrier_sleep"
    DISABLE_CARRIER_SLEEP = "disable_carrier_sleep"
    ADJUST_UL_SCHEDULER_NOTCH = "adjust_ul_scheduler_notch"


@dataclass(frozen=True)
class CellConfig:
    """Mutable radio parameter configuration for a single NR cell."""

    cell_id: str
    gnb_id: str
    pci: int
    nrarfcn: int = 632628  # n78 C-band typical downlink ARFCN
    tx_power_dbm: float = 40.0
    cio_db: float = 0.0
    ttt_ms: int = 160
    carrier_sleep: bool = False
    sleep_eligible: bool = True
    min_tx_power_dbm: float = 24.0
    max_tx_power_dbm: float = 46.0
    nominal_power_w: float = 650.0
    sleep_power_w: float = 110.0
    ul_interference_mitigation_db: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.pci <= 1007:
            raise ValueError(f"NR PCI must be within [0, 1007], got {self.pci}")
        if not self.min_tx_power_dbm <= self.max_tx_power_dbm:
            raise ValueError("min_tx_power_dbm cannot exceed max_tx_power_dbm")
        if self.ttt_ms not in VALID_TTT_MS:
            raise ValueError(f"Invalid 3GPP TTT value: {self.ttt_ms} ms")
        if self.nominal_power_w <= 0 or self.sleep_power_w < 0:
            raise ValueError("Cell power ratings must be non-negative (nominal > 0)")

    def with_updates(self, **kwargs: Any) -> CellConfig:
        """Return a new CellConfig with selected fields updated."""
        data = asdict(self)
        data.update(kwargs)
        return CellConfig(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NeighborRelation:
    """Automatic Neighbor Relation (ANR) handover metrics for a cell pair."""

    source_cell_id: str
    target_cell_id: str
    target_pci: int
    ho_attempts: int = 0
    ho_failures: int = 0
    ping_pong_count: int = 0
    cio_db: float = 0.0
    is_anr_verified: bool = True

    @property
    def hofr_pct(self) -> float:
        if self.ho_attempts <= 0:
            return 0.0
        return (self.ho_failures / self.ho_attempts) * 100.0

    @property
    def ping_pong_ratio(self) -> float:
        if self.ho_attempts <= 0:
            return 0.0
        return self.ping_pong_count / self.ho_attempts

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hofr_pct"] = round(self.hofr_pct, 3)
        data["ping_pong_ratio"] = round(self.ping_pong_ratio, 4)
        return data


@dataclass(frozen=True)
class CellKPI:
    """Single-interval O-RAN E2SM-KPM telemetry record for one 5G NR cell."""

    timestamp_step: int
    hour_of_day: int
    cell_id: str
    gnb_id: str
    pci: int
    rsrp_dbm: float
    rsrq_db: float
    sinr_db: float
    prb_dl_util_pct: float
    prb_ul_util_pct: float
    rrc_setup_success_pct: float
    hofr_pct: float
    drop_call_rate_pct: float
    energy_w: float
    active_ues: int
    ul_interference_dbm: float
    neighbors: tuple[NeighborRelation, ...]
    config: CellConfig

    def __post_init__(self) -> None:
        validate_cell_kpi(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_step": self.timestamp_step,
            "hour_of_day": self.hour_of_day,
            "cell_id": self.cell_id,
            "gnb_id": self.gnb_id,
            "pci": self.pci,
            "rsrp_dbm": round(self.rsrp_dbm, 3),
            "rsrq_db": round(self.rsrq_db, 3),
            "sinr_db": round(self.sinr_db, 3),
            "prb_dl_util_pct": round(self.prb_dl_util_pct, 3),
            "prb_ul_util_pct": round(self.prb_ul_util_pct, 3),
            "rrc_setup_success_pct": round(self.rrc_setup_success_pct, 3),
            "hofr_pct": round(self.hofr_pct, 3),
            "drop_call_rate_pct": round(self.drop_call_rate_pct, 3),
            "energy_w": round(self.energy_w, 2),
            "active_ues": self.active_ues,
            "ul_interference_dbm": round(self.ul_interference_dbm, 3),
            "neighbors": [n.to_dict() for n in self.neighbors],
            "config": self.config.to_dict(),
        }


def validate_cell_kpi(kpi: CellKPI) -> None:
    """Validate 3GPP physical bounds on a CellKPI measurement."""
    if not 0 <= kpi.hour_of_day <= 23:
        raise ValueError(f"hour_of_day must be in [0, 23], got {kpi.hour_of_day}")
    if not 0 <= kpi.pci <= 1007:
        raise ValueError(f"pci must be in [0, 1007], got {kpi.pci}")
    if not -140.0 <= kpi.rsrp_dbm <= -44.0:
        raise ValueError(f"rsrp_dbm out of 3GPP range [-140, -44]: {kpi.rsrp_dbm}")
    if not -40.0 <= kpi.rsrq_db <= -3.0:
        raise ValueError(f"rsrq_db out of 3GPP range [-40, -3]: {kpi.rsrq_db}")
    if not -23.0 <= kpi.sinr_db <= 40.0:
        raise ValueError(f"sinr_db out of 3GPP range [-23, 40]: {kpi.sinr_db}")
    if not 0.0 <= kpi.prb_dl_util_pct <= 100.0:
        raise ValueError(f"prb_dl_util_pct must be in [0, 100]: {kpi.prb_dl_util_pct}")
    if not 0.0 <= kpi.prb_ul_util_pct <= 100.0:
        raise ValueError(f"prb_ul_util_pct must be in [0, 100]: {kpi.prb_ul_util_pct}")
    if not 0.0 <= kpi.rrc_setup_success_pct <= 100.0:
        raise ValueError(f"rrc_setup_success_pct must be in [0, 100]: {kpi.rrc_setup_success_pct}")
    if not 0.0 <= kpi.hofr_pct <= 100.0:
        raise ValueError(f"hofr_pct must be in [0, 100]: {kpi.hofr_pct}")
    if not 0.0 <= kpi.drop_call_rate_pct <= 100.0:
        raise ValueError(f"drop_call_rate_pct must be in [0, 100]: {kpi.drop_call_rate_pct}")
    if kpi.energy_w < 0.0:
        raise ValueError(f"energy_w must be non-negative: {kpi.energy_w}")
    if kpi.active_ues < 0:
        raise ValueError(f"active_ues must be non-negative: {kpi.active_ues}")
    if not -130.0 <= kpi.ul_interference_dbm <= -50.0:
        raise ValueError(f"ul_interference_dbm out of range [-130, -50]: {kpi.ul_interference_dbm}")


@dataclass(frozen=True)
class SLAConfig:
    """Service-Level Agreement guardrails enforced by SafeActionPolicyAgent."""

    min_rsrp_dbm: float = -108.0
    min_sinr_db: float = 2.0
    min_rrc_ssr_pct: float = 95.0
    max_hofr_pct: float = 5.0
    max_dcr_pct: float = 2.5
    max_prb_util_for_sleep_pct: float = 20.0
    max_active_ues_for_sleep: int = 12
    max_neighbor_prb_for_sleep_pct: float = 65.0
    min_active_neighbors_for_sleep: int = 2
    sleep_allowed_hours: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 23)
    max_tx_power_step_db: float = 3.0
    min_tx_power_dbm: float = 24.0
    max_tx_power_dbm: float = 46.0
    min_rsrp_to_reduce_power_dbm: float = -102.0
    max_cio_abs_db: float = 6.0
    max_cio_step_db: float = 3.0
    allowed_ttt_ms: tuple[int, ...] = AUTOMATED_TTT_MS


@dataclass(frozen=True)
class SLAViolation:
    """Structured SLA breach detected on a cell KPI snapshot."""

    cell_id: str
    metric: str
    value: float
    threshold: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnomalySignal:
    """Output produced by TelemetryAnomalyAgent for one cell."""

    cell_id: str
    is_anomalous: bool
    is_sleep_candidate: bool
    severity: float
    z_scores: dict[str, float]
    ewma_deltas: dict[str, float]
    neighbor_prb_correlations: dict[str, float]
    neighbor_ue_correlations: dict[str, float]
    pci_conflict_cells: tuple[str, ...]
    max_ping_pong_ratio: float
    max_neighbor_hofr_pct: float
    flagged_metrics: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["pci_conflict_cells"] = list(self.pci_conflict_cells)
        data["flagged_metrics"] = list(self.flagged_metrics)
        return data


@dataclass(frozen=True)
class CellDiagnosis:
    """Root-cause conclusion produced by RootCauseDiagnosticAgent."""

    cell_id: str
    category: FaultCategory
    confidence: float
    evidence: tuple[str, ...]
    affected_neighbors: tuple[str, ...] = ()
    recommended_parameters: tuple[str, ...] = ()
    reasoning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "category": self.category.value,
            "confidence": round(self.confidence, 4),
            "evidence": list(self.evidence),
            "affected_neighbors": list(self.affected_neighbors),
            "recommended_parameters": list(self.recommended_parameters),
            "reasoning": self.reasoning,
        }


@dataclass(frozen=True)
class ProposedAction:
    """Candidate radio parameter change prior to SLA guardrail checking."""

    cell_id: str
    action_type: ActionType
    target_parameters: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    target_neighbor_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "action_type": self.action_type.value,
            "target_parameters": dict(self.target_parameters),
            "rationale": self.rationale,
            "target_neighbor_id": self.target_neighbor_id,
        }


@dataclass(frozen=True)
class ActionDecision:
    """Audited decision returned by SafeActionPolicyAgent."""

    proposed: ProposedAction
    approved: bool
    effective_action: ProposedAction
    blocked_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposed": self.proposed.to_dict(),
            "approved": self.approved,
            "effective_action": self.effective_action.to_dict(),
            "blocked_reasons": list(self.blocked_reasons),
        }


@dataclass(frozen=True)
class TraceEvent:
    """Structured tool-call and reasoning log record for auditability."""

    step: int
    agent: str
    event_type: str
    content: str
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    tool_response: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AgentRunResult:
    """Complete result of running the 3-agent pipeline on one episode."""

    episode_id: str
    primary_cell_id: str
    predicted_category: FaultCategory
    diagnoses: tuple[CellDiagnosis, ...]
    anomalies: tuple[AnomalySignal, ...]
    decisions: tuple[ActionDecision, ...]
    traces: tuple[TraceEvent, ...]
    sim_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "primary_cell_id": self.primary_cell_id,
            "predicted_category": self.predicted_category.value,
            "diagnoses": [d.to_dict() for d in self.diagnoses],
            "anomalies": [a.to_dict() for a in self.anomalies],
            "decisions": [d.to_dict() for d in self.decisions],
            "traces": [t.to_dict() for t in self.traces],
            "sim_calls": self.sim_calls,
            "tool_calls": self.tool_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": round(self.latency_ms, 4),
        }
