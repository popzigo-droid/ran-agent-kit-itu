"""Three-agent deterministic + LLM-pluggable RAN diagnostics & control pipeline.

Agents:
1. TelemetryAnomalyAgent: EWMA, z-score, ANR PCI conflict checks, and neighbor
   Pearson correlation matrix.
2. RootCauseDiagnosticAgent: Causal 3GPP rule graph with optional LLMReasoner
   hook (e.g., OpenAI-compatible Qwen3.6-35B-A3B endpoint).
3. SafeActionPolicyAgent: Parameter optimizer with strict SLA guardrails
   preventing coverage loss, daytime/overloaded sleep, invalid TTT values,
   excessive power steps, or colliding PCI assignments.
"""

from __future__ import annotations

import json
import math
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from ran_kit.schema import (
    ActionDecision,
    ActionType,
    AgentRunResult,
    AnomalySignal,
    CellDiagnosis,
    CellKPI,
    FaultCategory,
    ProposedAction,
    SLAConfig,
    TraceEvent,
)
from ran_kit.simulator import Episode, NetworkSnapshot

ANOMALY_METRICS: tuple[str, ...] = (
    "rsrp_dbm",
    "rsrq_db",
    "sinr_db",
    "prb_dl_util_pct",
    "prb_ul_util_pct",
    "rrc_setup_success_pct",
    "hofr_pct",
    "drop_call_rate_pct",
    "active_ues",
    "ul_interference_dbm",
    "energy_w",
)

# Minimum variance floors prevent tiny natural noise from producing huge z-scores
METRIC_STD_FLOOR: dict[str, float] = {
    "rsrp_dbm": 1.2,
    "rsrq_db": 0.6,
    "sinr_db": 1.0,
    "prb_dl_util_pct": 4.0,
    "prb_ul_util_pct": 3.0,
    "rrc_setup_success_pct": 0.6,
    "hofr_pct": 0.6,
    "drop_call_rate_pct": 0.3,
    "active_ues": 5.0,
    "ul_interference_dbm": 1.8,
    "energy_w": 18.0,
}


@dataclass(frozen=True)
class LLMDiagnosisOverlay:
    """Optional structured reasoning suggestion returned by a pluggable LLM."""

    category: FaultCategory | None
    reasoning: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLMReasoner(Protocol):
    """Protocol allowing any OpenAI-compatible model (e.g. Qwen3.6-35B-A3B) to plug in."""

    model_id: str

    def review_diagnosis(
        self,
        cell_kpi: CellKPI,
        anomaly: AnomalySignal,
        draft_diagnosis: CellDiagnosis,
    ) -> LLMDiagnosisOverlay:
        """Optionally refine reasoning or flag low-confidence root-cause hypotheses."""


class NullLLMReasoner:
    """Offline zero-cost reasoner used for deterministic local evaluation."""

    model_id = "deterministic-offline-v1"

    def review_diagnosis(
        self,
        cell_kpi: CellKPI,
        anomaly: AnomalySignal,
        draft_diagnosis: CellDiagnosis,
    ) -> LLMDiagnosisOverlay:
        return LLMDiagnosisOverlay(
            category=draft_diagnosis.category,
            reasoning=draft_diagnosis.reasoning,
            input_tokens=0,
            output_tokens=0,
        )


class OpenAICompatibleLLMReasoner:
    """Stdlib-only OpenAI-compatible chat client for Qwen3.6-35B-A3B integration.

    No external HTTP packages required. Never called in default offline mode.
    """

    def __init__(
        self,
        base_url: str,
        model_id: str = "Qwen/Qwen3.6-35B-A3B",
        api_key: str = "",
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.api_key = api_key
        self.timeout_s = timeout_s

    def review_diagnosis(
        self,
        cell_kpi: CellKPI,
        anomaly: AnomalySignal,
        draft_diagnosis: CellDiagnosis,
    ) -> LLMDiagnosisOverlay:
        prompt = (
            "You are a 5G NR RAN diagnostics specialist. Verify the root-cause draft "
            "and respond strictly with JSON containing keys 'category' and 'reasoning'. "
            f"Valid categories: {[c.value for c in FaultCategory]}.\n"
            f"Cell KPI: {json.dumps(cell_kpi.to_dict())}\n"
            f"Anomaly Signal: {json.dumps(anomaly.to_dict())}\n"
            f"Draft Diagnosis: {json.dumps(draft_diagnosis.to_dict())}"
        )
        payload = json.dumps(
            {
                "model": self.model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 256,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return LLMDiagnosisOverlay(
                category=draft_diagnosis.category,
                reasoning=f"{draft_diagnosis.reasoning} (LLM fallback due to: {exc})",
                input_tokens=0,
                output_tokens=0,
            )

        content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
        usage = body.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))

        parsed_cat = draft_diagnosis.category
        parsed_reason = content.strip() or draft_diagnosis.reasoning
        try:
            data = json.loads(content)
            raw_cat = data.get("category")
            if raw_cat:
                parsed_cat = FaultCategory(str(raw_cat))
            if data.get("reasoning"):
                parsed_reason = str(data["reasoning"])
        except (ValueError, TypeError, json.JSONDecodeError):
            pass

        return LLMDiagnosisOverlay(
            category=parsed_cat,
            reasoning=parsed_reason,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )


def _ewma(values: list[float], alpha: float = 0.35) -> float:
    if not values:
        return 0.0
    acc = values[0]
    for v in values[1:]:
        acc = alpha * v + (1.0 - alpha) * acc
    return acc


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3 or len(xs) != len(ys):
        return 0.0
    mx = statistics.fmean(xs)
    my = statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


class TelemetryAnomalyAgent:
    """Computes EWMA/z-score deviations, neighbor correlation, and ANR PCI conflicts."""

    def __init__(
        self,
        ewma_alpha: float = 0.35,
        z_threshold: float = 2.5,
        sla_config: SLAConfig | None = None,
    ) -> None:
        self.ewma_alpha = ewma_alpha
        self.z_threshold = z_threshold
        self.sla = sla_config or SLAConfig()

    def analyze(self, history: tuple[NetworkSnapshot, ...], current: NetworkSnapshot) -> list[AnomalySignal]:
        signals: list[AnomalySignal] = []
        cell_ids = sorted(current.cells)

        for cid in cell_ids:
            cur = current.cells[cid]
            series_by_metric: dict[str, list[float]] = {
                m: [float(getattr(snap.cells[cid], m)) for snap in history if cid in snap.cells]
                for m in ANOMALY_METRICS
            }
            z_scores: dict[str, float] = {}
            ewma_deltas: dict[str, float] = {}
            flagged: list[str] = []

            for metric in ANOMALY_METRICS:
                hist_vals = series_by_metric[metric]
                cur_val = float(getattr(cur, metric))
                if len(hist_vals) >= 2:
                    mean = statistics.fmean(hist_vals)
                    std = max(statistics.pstdev(hist_vals), METRIC_STD_FLOOR[metric])
                    ewma_val = _ewma(hist_vals, alpha=self.ewma_alpha)
                else:
                    mean = cur_val
                    std = METRIC_STD_FLOOR[metric]
                    ewma_val = cur_val

                z = (cur_val - mean) / std
                z_scores[metric] = round(z, 3)
                ewma_deltas[metric] = round(cur_val - ewma_val, 3)
                if abs(z) >= self.z_threshold:
                    flagged.append(metric)

            # Neighbor Pearson correlation across PRB DL and active UEs
            cur_prb_series = series_by_metric["prb_dl_util_pct"] + [float(cur.prb_dl_util_pct)]
            cur_ue_series = series_by_metric["active_ues"] + [float(cur.active_ues)]
            nb_prb_corr: dict[str, float] = {}
            nb_ue_corr: dict[str, float] = {}
            pci_conflicts: list[str] = []
            max_pp = 0.0
            max_nb_hofr = 0.0

            for nb in cur.neighbors:
                nb_id = nb.target_cell_id
                if nb_id in current.cells:
                    nb_prb_series = [
                        float(snap.cells[nb_id].prb_dl_util_pct) for snap in history if nb_id in snap.cells
                    ] + [float(current.cells[nb_id].prb_dl_util_pct)]
                    nb_ue_series = [
                        float(snap.cells[nb_id].active_ues) for snap in history if nb_id in snap.cells
                    ] + [float(current.cells[nb_id].active_ues)]
                    nb_prb_corr[nb_id] = round(_pearson(cur_prb_series, nb_prb_series), 3)
                    nb_ue_corr[nb_id] = round(_pearson(cur_ue_series, nb_ue_series), 3)
                    if current.cells[nb_id].pci == cur.pci:
                        pci_conflicts.append(nb_id)
                elif nb.target_pci == cur.pci:
                    pci_conflicts.append(nb_id)

                max_pp = max(max_pp, nb.ping_pong_ratio)
                max_nb_hofr = max(max_nb_hofr, nb.hofr_pct)

            # Also check 2-hop PCI confusion (two neighbors of cur share identical PCI)
            seen_nb_pci: dict[int, str] = {}
            for nb in cur.neighbors:
                if nb.target_pci in seen_nb_pci and nb.target_cell_id not in pci_conflicts:
                    # Record confusion only when directly impacting HOFR
                    if max_nb_hofr >= self.sla.max_hofr_pct:
                        pci_conflicts.append(nb.target_cell_id)
                seen_nb_pci[nb.target_pci] = nb.target_cell_id

            # Determine if cell is a night-time energy saving candidate
            is_night = cur.hour_of_day in self.sla.sleep_allowed_hours
            active_neighbors = [
                current.cells[nb.target_cell_id]
                for nb in cur.neighbors
                if nb.target_cell_id in current.cells and not current.cells[nb.target_cell_id].config.carrier_sleep
            ]
            neighbors_healthy_for_sleep = (
                len(active_neighbors) >= self.sla.min_active_neighbors_for_sleep
                and all(n.prb_dl_util_pct <= self.sla.max_neighbor_prb_for_sleep_pct for n in active_neighbors)
                and all(n.rsrp_dbm >= self.sla.min_rsrp_dbm + 4.0 for n in active_neighbors)
            )
            is_sleep_candidate = (
                is_night
                and not cur.config.carrier_sleep
                and cur.config.sleep_eligible
                and cur.prb_dl_util_pct <= 15.0
                and cur.active_ues <= 8
                and cur.energy_w >= cur.config.nominal_power_w * 0.75
                and cur.rrc_setup_success_pct >= self.sla.min_rrc_ssr_pct
                and not pci_conflicts
                and neighbors_healthy_for_sleep
            )

            # Severity score aggregates max absolute z-score plus hard fault indicators
            max_z = max((abs(v) for v in z_scores.values()), default=0.0)
            bonus = 0.0
            if pci_conflicts:
                bonus += 4.0
            if max_pp >= 0.20:
                bonus += 3.0
            if cur.rrc_setup_success_pct < 60.0 and cur.active_ues <= 2:
                bonus += 5.0
            if cur.ul_interference_dbm > -98.0:
                bonus += 3.5
            if cur.prb_dl_util_pct >= 84.0:
                bonus += 3.0

            severity = round(max_z + bonus, 3)
            is_anomalous = bool(
                pci_conflicts
                or max_pp >= 0.20
                or cur.ul_interference_dbm > -98.0
                or cur.prb_dl_util_pct >= 84.0
                or (cur.rrc_setup_success_pct < 60.0 and cur.active_ues <= 2)
                or len(flagged) >= 2
                or (len(flagged) == 1 and max_z >= 3.8)
            )

            signals.append(
                AnomalySignal(
                    cell_id=cid,
                    is_anomalous=is_anomalous,
                    is_sleep_candidate=is_sleep_candidate,
                    severity=severity,
                    z_scores=z_scores,
                    ewma_deltas=ewma_deltas,
                    neighbor_prb_correlations=nb_prb_corr,
                    neighbor_ue_correlations=nb_ue_corr,
                    pci_conflict_cells=tuple(sorted(set(pci_conflicts))),
                    max_ping_pong_ratio=round(max_pp, 4),
                    max_neighbor_hofr_pct=round(max_nb_hofr, 3),
                    flagged_metrics=tuple(flagged),
                )
            )
        return signals


class RootCauseDiagnosticAgent:
    """Causal 3GPP rule-graph classifier with optional pluggable LLM refinement."""

    def __init__(self, llm_reasoner: LLMReasoner | None = None, sla_config: SLAConfig | None = None) -> None:
        self.llm = llm_reasoner or NullLLMReasoner()
        self.sla = sla_config or SLAConfig()

    def _rule_diagnose(
        self,
        kpi: CellKPI,
        signal: AnomalySignal,
        snapshot: NetworkSnapshot,
    ) -> CellDiagnosis:
        # 1. PCI collision / confusion (direct ANR PCI duplicate)
        direct_pci_conflicts = tuple(
            nb.target_cell_id
            for nb in kpi.neighbors
            if nb.target_cell_id in snapshot.cells and snapshot.cells[nb.target_cell_id].pci == kpi.pci
        )
        if direct_pci_conflicts:
            evidence = (
                f"Direct PCI collision on PCI={kpi.pci} with {list(direct_pci_conflicts)}",
                f"SINR={kpi.sinr_db:.2f} dB (z={signal.z_scores['sinr_db']})",
                f"HOFR={kpi.hofr_pct:.2f}% (z={signal.z_scores['hofr_pct']})",
            )
            return CellDiagnosis(
                cell_id=kpi.cell_id,
                category=FaultCategory.PCI_COLLISION,
                confidence=0.98,
                evidence=evidence,
                affected_neighbors=direct_pci_conflicts,
                recommended_parameters=("pci",),
                reasoning="Adjacent ANR cells broadcast identical Physical Cell Identity.",
            )

        # 2. Sleeping cell: active power draw + collapsed RRC SSR + near-zero UEs
        if (
            not kpi.config.carrier_sleep
            and kpi.active_ues <= 2
            and kpi.rrc_setup_success_pct < 60.0
            and kpi.energy_w >= kpi.config.nominal_power_w * 0.65
        ):
            spillover_nbs = tuple(
                nb_id for nb_id, corr in signal.neighbor_prb_correlations.items() if corr <= -0.25
            )
            evidence = (
                f"active_ues={kpi.active_ues}, prb_dl={kpi.prb_dl_util_pct:.1f}%",
                f"rrc_setup_success={kpi.rrc_setup_success_pct:.1f}% (severe collapse)",
                f"energy_w={kpi.energy_w:.1f} W (active RF still powered)",
            )
            if spillover_nbs:
                evidence = evidence + (f"negative PRB correlation spillover to {list(spillover_nbs)}",)
            return CellDiagnosis(
                cell_id=kpi.cell_id,
                category=FaultCategory.SLEEPING_CELL,
                confidence=0.97,
                evidence=evidence,
                affected_neighbors=spillover_nbs,
                recommended_parameters=("restart_cell",),
                reasoning="Cell consumes active RF energy yet fails RRC admissions with near-zero traffic.",
            )

        # 3. External uplink interference spike
        if kpi.ul_interference_dbm > -98.0 and (
            kpi.sinr_db < 10.5 or signal.z_scores["ul_interference_dbm"] >= 3.0
        ):
            evidence = (
                f"ul_interference={kpi.ul_interference_dbm:.1f} dBm (z={signal.z_scores['ul_interference_dbm']})",
                f"prb_ul_util={kpi.prb_ul_util_pct:.1f}% (z={signal.z_scores['prb_ul_util_pct']})",
                f"sinr={kpi.sinr_db:.2f} dB",
            )
            return CellDiagnosis(
                cell_id=kpi.cell_id,
                category=FaultCategory.UL_INTERFERENCE,
                confidence=0.95,
                evidence=evidence,
                recommended_parameters=("ul_interference_mitigation_db",),
                reasoning="Elevated uplink noise floor suppresses SINR and inflates UL PRB scheduling.",
            )

        # 4. Handover ping-pong / TTT-CIO misconfiguration
        pp_neighbors = tuple(
            nb.target_cell_id for nb in kpi.neighbors if nb.ping_pong_ratio >= 0.20
        )
        if pp_neighbors and (kpi.config.ttt_ms <= 80 or kpi.hofr_pct >= 4.0):
            evidence = (
                f"max_ping_pong_ratio={signal.max_ping_pong_ratio:.3f} with {list(pp_neighbors)}",
                f"ttt_ms={kpi.config.ttt_ms} ms, cio_db={kpi.config.cio_db:.1f} dB",
                f"hofr={kpi.hofr_pct:.2f}%",
            )
            return CellDiagnosis(
                cell_id=kpi.cell_id,
                category=FaultCategory.HANDOVER_PING_PONG,
                confidence=0.94,
                evidence=evidence,
                affected_neighbors=pp_neighbors,
                recommended_parameters=("ttt_ms", "cio_db"),
                reasoning="Short TimeToTrigger and/or aggressive CIO induce excessive ping-pong handovers.",
            )

        # 5. PRB congestion overload
        if kpi.prb_dl_util_pct >= 84.0 and kpi.active_ues >= 95:
            evidence = (
                f"prb_dl_util={kpi.prb_dl_util_pct:.1f}% (z={signal.z_scores['prb_dl_util_pct']})",
                f"prb_ul_util={kpi.prb_ul_util_pct:.1f}%, active_ues={kpi.active_ues}",
                f"rsrq={kpi.rsrq_db:.2f} dB, rrc_ssr={kpi.rrc_setup_success_pct:.1f}%",
            )
            return CellDiagnosis(
                cell_id=kpi.cell_id,
                category=FaultCategory.PRB_CONGESTION,
                confidence=0.95,
                evidence=evidence,
                recommended_parameters=("cio_db", "tx_power_dbm"),
                reasoning="Sustained UE surge saturates physical resource blocks and degrades RSRQ/RRC KPIs.",
            )

        # 6. Night-time carrier sleep energy saving opportunity
        if signal.is_sleep_candidate:
            evidence = (
                f"hour_of_day={kpi.hour_of_day} (off-peak window)",
                f"prb_dl_util={kpi.prb_dl_util_pct:.1f}%, active_ues={kpi.active_ues}",
                f"energy_w={kpi.energy_w:.1f} W vs sleep={kpi.config.sleep_power_w:.1f} W",
            )
            return CellDiagnosis(
                cell_id=kpi.cell_id,
                category=FaultCategory.NIGHT_ENERGY_SAVING,
                confidence=0.93,
                evidence=evidence,
                recommended_parameters=("carrier_sleep",),
                reasoning="Off-peak cell draws high baseline power while healthy neighbors can absorb minimal load.",
            )

        return CellDiagnosis(
            cell_id=kpi.cell_id,
            category=FaultCategory.NORMAL,
            confidence=0.90,
            evidence=(f"No causal fault rule triggered (severity={signal.severity:.2f})",),
            reasoning="KPIs remain within nominal operational envelope.",
        )

    def diagnose(
        self,
        snapshot: NetworkSnapshot,
        anomalies: list[AnomalySignal],
        use_llm_below_confidence: float = 0.90,
    ) -> tuple[list[CellDiagnosis], int, int]:
        diagnoses: list[CellDiagnosis] = []
        total_in_tok = 0
        total_out_tok = 0
        for signal in anomalies:
            kpi = snapshot.cells[signal.cell_id]
            draft = self._rule_diagnose(kpi, signal, snapshot)
            if (
                not isinstance(self.llm, NullLLMReasoner)
                and (signal.is_anomalous or signal.is_sleep_candidate)
                and draft.confidence < use_llm_below_confidence
            ):
                overlay = self.llm.review_diagnosis(kpi, signal, draft)
                total_in_tok += overlay.input_tokens
                total_out_tok += overlay.output_tokens
                draft = CellDiagnosis(
                    cell_id=draft.cell_id,
                    category=overlay.category or draft.category,
                    confidence=draft.confidence,
                    evidence=draft.evidence,
                    affected_neighbors=draft.affected_neighbors,
                    recommended_parameters=draft.recommended_parameters,
                    reasoning=overlay.reasoning,
                )
            diagnoses.append(draft)
        return diagnoses, total_in_tok, total_out_tok


class SafeActionPolicyAgent:
    """Selects minimal corrective actions and enforces strict SLA guardrails."""

    def __init__(self, sla_config: SLAConfig | None = None) -> None:
        self.sla = sla_config or SLAConfig()

    def _pick_free_pci(self, cell_id: str, snapshot: NetworkSnapshot) -> int:
        kpi = snapshot.cells[cell_id]
        forbidden: set[int] = set()
        for nb in kpi.neighbors:
            forbidden.add(nb.target_pci)
            if nb.target_cell_id in snapshot.cells:
                forbidden.add(snapshot.cells[nb.target_cell_id].pci)
                for hop2 in snapshot.cells[nb.target_cell_id].neighbors:
                    forbidden.add(hop2.target_pci)
        # Prefer well-spaced PCI modulo-3 / modulo-30 separation
        base = (kpi.pci + 3) % 1008
        for offset in range(0, 1008):
            candidate = (base + offset * 3) % 1008
            if candidate not in forbidden:
                return candidate
        raise RuntimeError(f"No collision-free PCI available for {cell_id}")

    def propose(self, diagnosis: CellDiagnosis, snapshot: NetworkSnapshot) -> ProposedAction:
        kpi = snapshot.cells[diagnosis.cell_id]
        cat = diagnosis.category

        if cat == FaultCategory.PCI_COLLISION:
            # Pick deterministic lower-sorted colliding neighbor or target cell
            new_pci = self._pick_free_pci(kpi.cell_id, snapshot)
            return ProposedAction(
                cell_id=kpi.cell_id,
                action_type=ActionType.REASSIGN_PCI,
                target_parameters={"pci": new_pci},
                rationale=f"Resolve PCI collision with {list(diagnosis.affected_neighbors)} by assigning PCI={new_pci}.",
            )

        if cat == FaultCategory.SLEEPING_CELL:
            return ProposedAction(
                cell_id=kpi.cell_id,
                action_type=ActionType.RESTART_CELL,
                target_parameters={"restart_mode": "graceful_rf_reset"},
                rationale="Recover sleeping cell RF/baseband pipeline to restore RRC admissions.",
            )

        if cat == FaultCategory.UL_INTERFERENCE:
            return ProposedAction(
                cell_id=kpi.cell_id,
                action_type=ActionType.ADJUST_UL_SCHEDULER_NOTCH,
                target_parameters={"ul_interference_mitigation_db": 12.0},
                rationale="Enable narrowband uplink interference rejection notch filter (12 dB).",
            )

        if cat == FaultCategory.HANDOVER_PING_PONG:
            target_ttt = 256 if kpi.config.ttt_ms < 160 else 320
            return ProposedAction(
                cell_id=kpi.cell_id,
                action_type=ActionType.ADJUST_TTT,
                target_parameters={"ttt_ms": target_ttt},
                rationale=f"Raise TimeToTrigger from {kpi.config.ttt_ms} ms to {target_ttt} ms to damp ping-pong.",
            )

        if cat == FaultCategory.PRB_CONGESTION:
            new_cio = max(-self.sla.max_cio_abs_db, kpi.config.cio_db - 2.0)
            return ProposedAction(
                cell_id=kpi.cell_id,
                action_type=ActionType.ADJUST_CIO,
                target_parameters={"cio_db": new_cio},
                rationale=f"Lower CIO to {new_cio:.1f} dB to offload edge UEs onto less-loaded neighbors.",
            )

        if cat == FaultCategory.NIGHT_ENERGY_SAVING:
            return ProposedAction(
                cell_id=kpi.cell_id,
                action_type=ActionType.ENABLE_CARRIER_SLEEP,
                target_parameters={"carrier_sleep": True},
                rationale="Place low-load off-peak cell into carrier sleep while neighbors maintain coverage.",
            )

        return ProposedAction(
            cell_id=kpi.cell_id,
            action_type=ActionType.NO_ACTION,
            rationale="Cell operating normally; no configuration change required.",
        )

    def validate_action(self, action: ProposedAction, snapshot: NetworkSnapshot) -> ActionDecision:
        """Strictly validate a candidate action against coverage, capacity, and 3GPP bounds."""
        if action.action_type == ActionType.NO_ACTION:
            return ActionDecision(proposed=action, approved=True, effective_action=action)

        if action.cell_id not in snapshot.cells:
            return ActionDecision(
                proposed=action,
                approved=False,
                effective_action=ProposedAction(cell_id=action.cell_id, action_type=ActionType.NO_ACTION, rationale="Unknown cell_id blocked."),
                blocked_reasons=(f"Unknown cell_id: {action.cell_id}",),
            )

        kpi = snapshot.cells[action.cell_id]
        cfg = kpi.config
        params = action.target_parameters
        reasons: list[str] = []

        if action.action_type == ActionType.ENABLE_CARRIER_SLEEP:
            if not cfg.sleep_eligible:
                reasons.append("Cell is marked sleep_eligible=False.")
            if snapshot.hour_of_day not in self.sla.sleep_allowed_hours:
                reasons.append(f"Carrier sleep blocked outside night window (hour={snapshot.hour_of_day}).")
            if kpi.prb_dl_util_pct > self.sla.max_prb_util_for_sleep_pct:
                reasons.append(
                    f"Cannot sleep loaded cell (prb_dl_util_pct={kpi.prb_dl_util_pct:.1f}% > {self.sla.max_prb_util_for_sleep_pct:.1f}%)."
                )
            if kpi.active_ues > self.sla.max_active_ues_for_sleep:
                reasons.append(
                    f"Cannot sleep active cell (active_ues={kpi.active_ues} > {self.sla.max_active_ues_for_sleep})."
                )
            active_neighbors = [
                snapshot.cells[nb.target_cell_id]
                for nb in kpi.neighbors
                if nb.target_cell_id in snapshot.cells and not snapshot.cells[nb.target_cell_id].config.carrier_sleep
            ]
            if len(active_neighbors) < self.sla.min_active_neighbors_for_sleep:
                reasons.append(
                    f"Insufficient active neighbors ({len(active_neighbors)} < {self.sla.min_active_neighbors_for_sleep}) for coverage handoff."
                )
            if any(nb.prb_dl_util_pct > self.sla.max_neighbor_prb_for_sleep_pct for nb in active_neighbors):
                reasons.append("Neighbor cell PRB utilization too high to safely absorb offloaded traffic.")

        elif action.action_type == ActionType.ADJUST_TX_POWER:
            new_tx = float(params.get("tx_power_dbm", cfg.tx_power_dbm))
            if not (self.sla.min_tx_power_dbm <= new_tx <= self.sla.max_tx_power_dbm):
                reasons.append(
                    f"tx_power_dbm={new_tx} outside [{self.sla.min_tx_power_dbm}, {self.sla.max_tx_power_dbm}] dBm."
                )
            if abs(new_tx - cfg.tx_power_dbm) > self.sla.max_tx_power_step_db:
                reasons.append(
                    f"tx_power step {abs(new_tx - cfg.tx_power_dbm):.2f} dB exceeds max {self.sla.max_tx_power_step_db:.2f} dB."
                )
            if new_tx < cfg.tx_power_dbm and kpi.rsrp_dbm < self.sla.min_rsrp_to_reduce_power_dbm:
                reasons.append(
                    f"Power reduction blocked because RSRP={kpi.rsrp_dbm:.1f} dBm < {self.sla.min_rsrp_to_reduce_power_dbm:.1f} dBm."
                )

        elif action.action_type == ActionType.ADJUST_CIO:
            new_cio = float(params.get("cio_db", cfg.cio_db))
            if abs(new_cio) > self.sla.max_cio_abs_db:
                reasons.append(f"cio_db={new_cio} exceeds ±{self.sla.max_cio_abs_db} dB limit.")
            if abs(new_cio - cfg.cio_db) > self.sla.max_cio_step_db:
                reasons.append(f"CIO step {abs(new_cio - cfg.cio_db):.2f} dB exceeds max {self.sla.max_cio_step_db:.2f} dB.")

        elif action.action_type == ActionType.ADJUST_TTT:
            new_ttt = int(params.get("ttt_ms", cfg.ttt_ms))
            if new_ttt not in self.sla.allowed_ttt_ms:
                reasons.append(f"ttt_ms={new_ttt} is not in allowed 3GPP automated set {list(self.sla.allowed_ttt_ms)}.")

        elif action.action_type == ActionType.REASSIGN_PCI:
            new_pci = int(params.get("pci", -1))
            if not (0 <= new_pci <= 1007):
                reasons.append(f"pci={new_pci} outside valid NR range [0, 1007].")
            for nb in kpi.neighbors:
                if nb.target_cell_id in snapshot.cells and snapshot.cells[nb.target_cell_id].pci == new_pci:
                    reasons.append(f"Target PCI={new_pci} collides with neighbor {nb.target_cell_id}.")

        elif action.action_type == ActionType.RESTART_CELL:
            if kpi.active_ues > 2 or kpi.rrc_setup_success_pct >= 60.0:
                reasons.append(
                    f"RESTART_CELL blocked on active/healthy cell (active_ues={kpi.active_ues}, rrc_ssr={kpi.rrc_setup_success_pct:.1f}%)."
                )

        if reasons:
            fallback = ProposedAction(
                cell_id=action.cell_id,
                action_type=ActionType.NO_ACTION,
                rationale=f"Blocked by SLA guardrails: {'; '.join(reasons)}",
            )
            return ActionDecision(
                proposed=action,
                approved=False,
                effective_action=fallback,
                blocked_reasons=tuple(reasons),
            )

        return ActionDecision(proposed=action, approved=True, effective_action=action)

    def decide(self, diagnoses: list[CellDiagnosis], snapshot: NetworkSnapshot) -> list[ActionDecision]:
        decisions: list[ActionDecision] = []
        # Deduplicate symmetric cluster actions so only one cell in a colliding pair changes PCI
        pci_reassigned_pairs: set[frozenset[str]] = set()
        sleep_cells_selected = 0

        for diag in diagnoses:
            if diag.category == FaultCategory.NORMAL:
                continue

            if diag.category == FaultCategory.PCI_COLLISION:
                pair = frozenset((diag.cell_id, *diag.affected_neighbors))
                if pair in pci_reassigned_pairs:
                    continue
                pci_reassigned_pairs.add(pair)

            if diag.category == FaultCategory.NIGHT_ENERGY_SAVING:
                # Cap simultaneous carrier sleep to 1 cell per step to preserve coverage margin
                if sleep_cells_selected >= 1:
                    continue

            proposed = self.propose(diag, snapshot)
            decision = self.validate_action(proposed, snapshot)
            if decision.approved and decision.effective_action.action_type == ActionType.ENABLE_CARRIER_SLEEP:
                sleep_cells_selected += 1
            decisions.append(decision)
        return decisions


class RANMultiAgentOrchestrator:
    """Coordinates TelemetryAnomalyAgent -> RootCauseDiagnosticAgent -> SafeActionPolicyAgent."""

    def __init__(
        self,
        sla_config: SLAConfig | None = None,
        llm_reasoner: LLMReasoner | None = None,
    ) -> None:
        self.sla = sla_config or SLAConfig()
        self.anomaly_agent = TelemetryAnomalyAgent(sla_config=self.sla)
        self.diagnostic_agent = RootCauseDiagnosticAgent(llm_reasoner=llm_reasoner, sla_config=self.sla)
        self.policy_agent = SafeActionPolicyAgent(sla_config=self.sla)

    def run_episode(self, episode: Episode) -> AgentRunResult:
        start = time.perf_counter()
        traces: list[TraceEvent] = []
        tool_calls = 0

        # Step 1: Telemetry anomaly scan
        anomalies = self.anomaly_agent.analyze(episode.history, episode.current)
        tool_calls += 1
        traces.append(
            TraceEvent(
                step=1,
                agent="TelemetryAnomalyAgent",
                event_type="tool_call",
                content="Scanned cluster KPI history with EWMA/z-score and ANR neighbor correlation.",
                tool_name="inspect_cluster_kpis",
                tool_args={"episode_id": episode.episode_id, "cell_count": len(episode.current.cells)},
                tool_response={
                    "anomalous_cells": [a.cell_id for a in anomalies if a.is_anomalous],
                    "sleep_candidates": [a.cell_id for a in anomalies if a.is_sleep_candidate],
                },
            )
        )

        # Step 2: Causal root-cause diagnosis
        diagnoses, in_tok, out_tok = self.diagnostic_agent.diagnose(episode.current, anomalies)
        tool_calls += 1
        traces.append(
            TraceEvent(
                step=2,
                agent="RootCauseDiagnosticAgent",
                event_type="tool_call",
                content="Applied causal 3GPP diagnostic rule graph.",
                tool_name="diagnose_root_causes",
                tool_args={"cells": len(diagnoses)},
                tool_response={
                    "non_normal": [
                        {"cell_id": d.cell_id, "category": d.category.value, "confidence": d.confidence}
                        for d in diagnoses
                        if d.category != FaultCategory.NORMAL
                    ]
                },
            )
        )

        # Step 3: Safe parameter optimization & SLA guardrails
        decisions = self.policy_agent.decide(diagnoses, episode.current)
        tool_calls += 1
        traces.append(
            TraceEvent(
                step=3,
                agent="SafeActionPolicyAgent",
                event_type="tool_call",
                content="Proposed and SLA-verified closed-loop RAN control actions.",
                tool_name="validate_and_apply_actions",
                tool_args={"proposed_count": len(decisions)},
                tool_response={
                    "approved": [d.effective_action.to_dict() for d in decisions if d.approved],
                    "blocked": [d.to_dict() for d in decisions if not d.approved],
                },
            )
        )

        # Choose primary diagnosis for episode-level classification metric
        severity_by_cell = {a.cell_id: a.severity for a in anomalies}
        non_normal = [d for d in diagnoses if d.category != FaultCategory.NORMAL]
        priority = {
            FaultCategory.SLEEPING_CELL: 6,
            FaultCategory.PCI_COLLISION: 5,
            FaultCategory.UL_INTERFERENCE: 4,
            FaultCategory.PRB_CONGESTION: 3,
            FaultCategory.HANDOVER_PING_PONG: 2,
            FaultCategory.NIGHT_ENERGY_SAVING: 1,
            FaultCategory.NORMAL: 0,
        }
        if non_normal:
            primary = max(
                non_normal,
                key=lambda d: (priority[d.category], d.confidence, severity_by_cell.get(d.cell_id, 0.0)),
            )
            primary_cell_id = primary.cell_id
            predicted_category = primary.category
        else:
            primary_cell_id = max(severity_by_cell, key=lambda cid: severity_by_cell[cid])
            predicted_category = FaultCategory.NORMAL

        latency_ms = (time.perf_counter() - start) * 1000.0
        # Offline deterministic run consumes exactly 1 simulation snapshot evaluation
        sim_calls = 1

        return AgentRunResult(
            episode_id=episode.episode_id,
            primary_cell_id=primary_cell_id,
            predicted_category=predicted_category,
            diagnoses=tuple(diagnoses),
            anomalies=tuple(anomalies),
            decisions=tuple(decisions),
            traces=tuple(traces),
            sim_calls=sim_calls,
            tool_calls=tool_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
        )
