"""Unit tests for the 3-agent diagnostics pipeline, LLM hook, and SLA guardrails."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ran_kit.agents import (
    LLMDiagnosisOverlay,
    RANMultiAgentOrchestrator,
    RootCauseDiagnosticAgent,
    SafeActionPolicyAgent,
    TelemetryAnomalyAgent,
)
from ran_kit.schema import (
    ActionType,
    AnomalySignal,
    CellDiagnosis,
    CellKPI,
    FaultCategory,
    ProposedAction,
)
from ran_kit.simulator import NetworkSnapshot, SyntheticRANSimulator
from ran_kit.trace_adapter import export_traces_jsonl


class _MockLLMReasoner:
    model_id = "mock-qwen3.6-35b-a3b"

    def __init__(self) -> None:
        self.calls = 0

    def review_diagnosis(
        self,
        cell_kpi: CellKPI,
        anomaly: AnomalySignal,
        draft_diagnosis: CellDiagnosis,
    ) -> LLMDiagnosisOverlay:
        self.calls += 1
        return LLMDiagnosisOverlay(
            category=draft_diagnosis.category,
            reasoning=f"LLM verified {cell_kpi.cell_id} as {draft_diagnosis.category.value}",
            input_tokens=120,
            output_tokens=32,
        )


def test_anomaly_agent_detects_pci_conflict_and_sleeping_spillover() -> None:
    sim = SyntheticRANSimulator()
    agent = TelemetryAnomalyAgent(sla_config=sim.sla)

    ep_pci = sim.generate_episode(FaultCategory.PCI_COLLISION, seed=101, fault_cell_id="CELL-001")
    sigs_pci = {s.cell_id: s for s in agent.analyze(ep_pci.history, ep_pci.current)}
    assert sigs_pci["CELL-001"].is_anomalous
    assert len(sigs_pci["CELL-001"].pci_conflict_cells) >= 1

    ep_sleep = sim.generate_episode(FaultCategory.SLEEPING_CELL, seed=102, fault_cell_id="CELL-002")
    sigs_sleep = {s.cell_id: s for s in agent.analyze(ep_sleep.history, ep_sleep.current)}
    assert sigs_sleep["CELL-002"].is_anomalous
    assert any(c < 0.0 for c in sigs_sleep["CELL-002"].neighbor_prb_correlations.values())


@pytest.mark.parametrize("scenario", list(FaultCategory))
def test_orchestrator_diagnoses_every_scenario_accurately(scenario: FaultCategory) -> None:
    sim = SyntheticRANSimulator()
    orch = RANMultiAgentOrchestrator(sla_config=sim.sla)
    ep = sim.generate_episode(scenario=scenario, seed=202)
    result = orch.run_episode(ep)
    assert result.predicted_category == scenario
    assert result.sim_calls == 1
    assert result.tool_calls == 3
    assert len(result.traces) == 3


def test_pluggable_llm_reasoner_hook_invoked_below_confidence() -> None:
    sim = SyntheticRANSimulator()
    mock_llm = _MockLLMReasoner()
    diag_agent = RootCauseDiagnosticAgent(llm_reasoner=mock_llm, sla_config=sim.sla)
    anom_agent = TelemetryAnomalyAgent(sla_config=sim.sla)

    ep = sim.generate_episode(FaultCategory.UL_INTERFERENCE, seed=303, fault_cell_id="CELL-004")
    signals = anom_agent.analyze(ep.history, ep.current)
    diagnoses, in_tok, out_tok = diag_agent.diagnose(
        ep.current,
        signals,
        use_llm_below_confidence=0.99,
    )
    assert mock_llm.calls >= 1
    assert in_tok >= 120
    assert out_tok >= 32
    assert any("LLM verified" in d.reasoning for d in diagnoses)


def test_policy_blocks_carrier_sleep_on_congested_cell() -> None:
    sim = SyntheticRANSimulator()
    policy = SafeActionPolicyAgent(sla_config=sim.sla)
    ep = sim.generate_episode(FaultCategory.PRB_CONGESTION, seed=401, fault_cell_id="CELL-001")
    bad = ProposedAction(
        cell_id="CELL-001",
        action_type=ActionType.ENABLE_CARRIER_SLEEP,
        target_parameters={"carrier_sleep": True},
    )
    decision = policy.validate_action(bad, ep.current)
    assert not decision.approved
    assert decision.effective_action.action_type == ActionType.NO_ACTION
    assert any("loaded cell" in r or "active cell" in r for r in decision.blocked_reasons)


def test_policy_blocks_carrier_sleep_during_daytime() -> None:
    sim = SyntheticRANSimulator()
    policy = SafeActionPolicyAgent(sla_config=sim.sla)
    ep = sim.generate_episode(FaultCategory.NORMAL, seed=402)
    bad = ProposedAction(
        cell_id="CELL-003",
        action_type=ActionType.ENABLE_CARRIER_SLEEP,
        target_parameters={"carrier_sleep": True},
    )
    decision = policy.validate_action(bad, ep.current)
    assert not decision.approved
    assert any("night window" in r for r in decision.blocked_reasons)


def test_policy_blocks_carrier_sleep_when_neighbors_sleeping_or_overloaded() -> None:
    sim = SyntheticRANSimulator()
    policy = SafeActionPolicyAgent(sla_config=sim.sla)
    ep = sim.generate_episode(FaultCategory.NIGHT_ENERGY_SAVING, seed=403, fault_cell_id="CELL-002")
    # Put all neighbors of CELL-002 into carrier sleep -> must block sleeping CELL-002!
    modified = dict(ep.current.cells)
    for nb in modified["CELL-002"].neighbors:
        nb_kpi = modified[nb.target_cell_id]
        modified[nb.target_cell_id] = CellKPI(
            **{
                **{k: getattr(nb_kpi, k) for k in nb_kpi.__dataclass_fields__},
                "config": nb_kpi.config.with_updates(carrier_sleep=True),
            }
        )
    snap = NetworkSnapshot(ep.current.timestamp_step, ep.current.hour_of_day, modified)
    proposal = ProposedAction("CELL-002", ActionType.ENABLE_CARRIER_SLEEP, {"carrier_sleep": True})
    decision = policy.validate_action(proposal, snap)
    assert not decision.approved
    assert any("Insufficient active neighbors" in r for r in decision.blocked_reasons)


def test_policy_blocks_carrier_sleep_when_not_eligible() -> None:
    sim = SyntheticRANSimulator()
    policy = SafeActionPolicyAgent(sla_config=sim.sla)
    ep = sim.generate_episode(FaultCategory.NIGHT_ENERGY_SAVING, seed=404, fault_cell_id="CELL-004")
    modified = dict(ep.current.cells)
    kpi = modified["CELL-004"]
    modified["CELL-004"] = CellKPI(
        **{
            **{k: getattr(kpi, k) for k in kpi.__dataclass_fields__},
            "config": kpi.config.with_updates(sleep_eligible=False),
        }
    )
    snap = NetworkSnapshot(ep.current.timestamp_step, ep.current.hour_of_day, modified)
    decision = policy.validate_action(
        ProposedAction("CELL-004", ActionType.ENABLE_CARRIER_SLEEP, {"carrier_sleep": True}),
        snap,
    )
    assert not decision.approved
    assert any("sleep_eligible=False" in r for r in decision.blocked_reasons)


def test_policy_blocks_tx_power_step_and_low_rsrp_reduction() -> None:
    sim = SyntheticRANSimulator()
    policy = SafeActionPolicyAgent(sla_config=sim.sla)
    ep = sim.generate_episode(FaultCategory.NORMAL, seed=405)
    too_big = ProposedAction("CELL-001", ActionType.ADJUST_TX_POWER, {"tx_power_dbm": 46.0})
    dec_step = policy.validate_action(too_big, ep.current)
    assert not dec_step.approved
    assert any("step" in r for r in dec_step.blocked_reasons)

    modified = dict(ep.current.cells)
    kpi = modified["CELL-001"]
    modified["CELL-001"] = CellKPI(
        **{**{k: getattr(kpi, k) for k in kpi.__dataclass_fields__}, "rsrp_dbm": -106.0}
    )
    snap = NetworkSnapshot(ep.current.timestamp_step, ep.current.hour_of_day, modified)
    dec_low = policy.validate_action(
        ProposedAction("CELL-001", ActionType.ADJUST_TX_POWER, {"tx_power_dbm": 38.0}),
        snap,
    )
    assert not dec_low.approved
    assert any("RSRP" in r for r in dec_low.blocked_reasons)


def test_policy_blocks_invalid_ttt_and_cio_step() -> None:
    sim = SyntheticRANSimulator()
    policy = SafeActionPolicyAgent(sla_config=sim.sla)
    ep = sim.generate_episode(FaultCategory.NORMAL, seed=406)
    dec_ttt = policy.validate_action(ProposedAction("CELL-001", ActionType.ADJUST_TTT, {"ttt_ms": 999}), ep.current)
    assert not dec_ttt.approved
    dec_cio = policy.validate_action(ProposedAction("CELL-001", ActionType.ADJUST_CIO, {"cio_db": 5.5}), ep.current)
    assert not dec_cio.approved


def test_policy_blocks_colliding_pci_and_healthy_cell_restart() -> None:
    sim = SyntheticRANSimulator()
    policy = SafeActionPolicyAgent(sla_config=sim.sla)
    ep = sim.generate_episode(FaultCategory.NORMAL, seed=407)
    neighbor_pci = ep.current.cells["CELL-002"].pci
    dec_pci = policy.validate_action(
        ProposedAction("CELL-001", ActionType.REASSIGN_PCI, {"pci": neighbor_pci}),
        ep.current,
    )
    assert not dec_pci.approved
    assert any("collides" in r for r in dec_pci.blocked_reasons)

    dec_restart = policy.validate_action(
        ProposedAction("CELL-001", ActionType.RESTART_CELL, {"restart_mode": "graceful_rf_reset"}),
        ep.current,
    )
    assert not dec_restart.approved
    assert any("active/healthy" in r for r in dec_restart.blocked_reasons)


def test_policy_picks_collision_free_pci_across_two_hops() -> None:
    sim = SyntheticRANSimulator()
    policy = SafeActionPolicyAgent(sla_config=sim.sla)
    ep = sim.generate_episode(FaultCategory.PCI_COLLISION, seed=408, fault_cell_id="CELL-001")
    diag = CellDiagnosis("CELL-001", FaultCategory.PCI_COLLISION, 0.98, ("collision",), affected_neighbors=("CELL-002",))
    proposed = policy.propose(diag, ep.current)
    new_pci = proposed.target_parameters["pci"]
    all_cluster_pcis = {c.pci for c in ep.current.cells.values()}
    assert new_pci not in all_cluster_pcis
    assert 0 <= new_pci <= 1007


def test_trace_adapter_exports_valid_jsonl(tmp_path: Path) -> None:
    sim = SyntheticRANSimulator()
    orch = RANMultiAgentOrchestrator(sla_config=sim.sla)
    res = orch.run_episode(sim.generate_episode(FaultCategory.NIGHT_ENERGY_SAVING, seed=505))
    out_file = export_traces_jsonl([res], tmp_path / "traces.jsonl")
    lines = out_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["episode_id"] == res.episode_id
    assert record["model_id"] == "deterministic-offline-v1"
    assert len(record["messages"]) == 6
