"""Unit tests for the deterministic 5G NR multi-cell RAN simulator."""

from __future__ import annotations

import pytest

from ran_kit.schema import (
    ActionDecision,
    ActionType,
    FaultCategory,
    ProposedAction,
)
from ran_kit.simulator import SyntheticRANSimulator


def test_episode_generation_is_deterministic() -> None:
    sim = SyntheticRANSimulator()
    ep_a = sim.generate_episode(FaultCategory.PCI_COLLISION, seed=1234)
    ep_b = sim.generate_episode(FaultCategory.PCI_COLLISION, seed=1234)
    assert ep_a.to_dict() == ep_b.to_dict()


@pytest.mark.parametrize("scenario", list(FaultCategory))
def test_all_scenarios_generate_valid_7_cell_episodes(scenario: FaultCategory) -> None:
    sim = SyntheticRANSimulator()
    ep = sim.generate_episode(scenario=scenario, seed=77)
    assert len(ep.history) == 16
    assert len(ep.current.cells) == 7
    if scenario == FaultCategory.NORMAL:
        assert ep.fault_cell_id is None
    else:
        assert ep.fault_cell_id in ep.current.cells


def test_benchmark_suite_is_balanced() -> None:
    sim = SyntheticRANSimulator()
    suite = sim.generate_benchmark_suite(episodes_per_scenario=4, seed=9)
    assert len(suite) == 28
    for cat in FaultCategory:
        assert sum(1 for ep in suite if ep.scenario == cat) == 4


def test_sleeping_loaded_cell_triggers_severe_sla_violation() -> None:
    sim = SyntheticRANSimulator()
    ep = sim.generate_episode(FaultCategory.PRB_CONGESTION, seed=21, fault_cell_id="CELL-001")
    bad_action = ProposedAction(
        cell_id="CELL-001",
        action_type=ActionType.ENABLE_CARRIER_SLEEP,
        target_parameters={"carrier_sleep": True},
    )
    decision = ActionDecision(proposed=bad_action, approved=True, effective_action=bad_action)
    after = sim.apply_actions(ep.current, [decision])
    violations = sim.check_sla_violations(after)
    cell_violations = [v for v in violations if v.cell_id == "CELL-001"]
    assert any(v.metric == "rsrp_dbm" for v in cell_violations)
    assert any(v.metric == "rrc_setup_success_pct" for v in cell_violations)


def test_sleeping_eligible_night_cell_saves_energy_without_sla_breach() -> None:
    sim = SyntheticRANSimulator()
    ep = sim.generate_episode(FaultCategory.NIGHT_ENERGY_SAVING, seed=33, fault_cell_id="CELL-004")
    action = ProposedAction(
        cell_id="CELL-004",
        action_type=ActionType.ENABLE_CARRIER_SLEEP,
        target_parameters={"carrier_sleep": True},
    )
    after = sim.apply_actions(ep.current, [ActionDecision(action, True, action)])
    assert after.total_energy_w < ep.current.total_energy_w - 350.0
    assert sim.check_sla_violations(after) == []


def test_reassign_pci_resolves_collision_and_improves_sinr() -> None:
    sim = SyntheticRANSimulator()
    ep = sim.generate_episode(FaultCategory.PCI_COLLISION, seed=44, fault_cell_id="CELL-003")
    before = ep.current.cells[ep.fault_cell_id]
    action = ProposedAction(
        cell_id=ep.fault_cell_id,
        action_type=ActionType.REASSIGN_PCI,
        target_parameters={"pci": 511},
    )
    after = sim.apply_actions(ep.current, [ActionDecision(action, True, action)])
    after_cell = after.cells[ep.fault_cell_id]
    assert after_cell.pci == 511
    assert after_cell.sinr_db > before.sinr_db
    assert after_cell.hofr_pct < before.hofr_pct
    peer = after.cells[ep.related_cell_id]
    assert peer.hofr_pct <= 2.1
    assert sim.check_sla_violations(after) == []


def test_restart_cell_recovers_sleeping_cell_rrc() -> None:
    sim = SyntheticRANSimulator()
    ep = sim.generate_episode(FaultCategory.SLEEPING_CELL, seed=55, fault_cell_id="CELL-002")
    action = ProposedAction(
        cell_id="CELL-002",
        action_type=ActionType.RESTART_CELL,
        target_parameters={"restart_mode": "graceful_rf_reset"},
    )
    after = sim.apply_actions(ep.current, [ActionDecision(action, True, action)])
    cell = after.cells["CELL-002"]
    assert cell.active_ues >= 38
    assert cell.rrc_setup_success_pct >= 98.0


def test_ul_notch_and_ttt_adjustment_improve_kpis() -> None:
    sim = SyntheticRANSimulator()
    ep_ul = sim.generate_episode(FaultCategory.UL_INTERFERENCE, seed=61, fault_cell_id="CELL-005")
    ul_action = ProposedAction(
        cell_id="CELL-005",
        action_type=ActionType.ADJUST_UL_SCHEDULER_NOTCH,
        target_parameters={"ul_interference_mitigation_db": 12.0},
    )
    after_ul = sim.apply_actions(ep_ul.current, [ActionDecision(ul_action, True, ul_action)])
    assert after_ul.cells["CELL-005"].ul_interference_dbm < ep_ul.current.cells["CELL-005"].ul_interference_dbm

    ep_ho = sim.generate_episode(FaultCategory.HANDOVER_PING_PONG, seed=62, fault_cell_id="CELL-006")
    ho_action = ProposedAction(
        cell_id="CELL-006",
        action_type=ActionType.ADJUST_TTT,
        target_parameters={"ttt_ms": 256},
    )
    after_ho = sim.apply_actions(ep_ho.current, [ActionDecision(ho_action, True, ho_action)])
    assert after_ho.cells["CELL-006"].config.ttt_ms == 256
    assert after_ho.cells["CELL-006"].hofr_pct <= 2.2
