"""Unit tests for 3GPP / O-RAN KPI and configuration schemas."""

from __future__ import annotations

import pytest

from ran_kit.schema import (
    CellConfig,
    CellKPI,
    NeighborRelation,
    SLAConfig,
)


def _sample_kpi(**overrides) -> CellKPI:
    cfg = overrides.pop("config", CellConfig(cell_id="CELL-001", gnb_id="gNB-01", pci=101))
    defaults = {
        "timestamp_step": 0,
        "hour_of_day": 14,
        "cell_id": "CELL-001",
        "gnb_id": "gNB-01",
        "pci": 101,
        "rsrp_dbm": -86.0,
        "rsrq_db": -10.0,
        "sinr_db": 15.0,
        "prb_dl_util_pct": 42.0,
        "prb_ul_util_pct": 28.0,
        "rrc_setup_success_pct": 99.1,
        "hofr_pct": 1.2,
        "drop_call_rate_pct": 0.4,
        "energy_w": 520.0,
        "active_ues": 50,
        "ul_interference_dbm": -113.0,
        "neighbors": (
            NeighborRelation(
                source_cell_id="CELL-001",
                target_cell_id="CELL-002",
                target_pci=104,
                ho_attempts=100,
                ho_failures=2,
                ping_pong_count=5,
            ),
        ),
        "config": cfg,
    }
    defaults.update(overrides)
    return CellKPI(**defaults)


def test_cell_config_rejects_invalid_pci() -> None:
    with pytest.raises(ValueError, match="PCI"):
        CellConfig(cell_id="CELL-001", gnb_id="gNB-01", pci=1008)


def test_cell_config_rejects_invalid_3gpp_ttt() -> None:
    with pytest.raises(ValueError, match="TTT"):
        CellConfig(cell_id="CELL-001", gnb_id="gNB-01", pci=101, ttt_ms=123)


def test_cell_config_with_updates_is_immutable() -> None:
    cfg = CellConfig(cell_id="CELL-001", gnb_id="gNB-01", pci=101, tx_power_dbm=40.0)
    updated = cfg.with_updates(tx_power_dbm=43.0)
    assert cfg.tx_power_dbm == 40.0
    assert updated.tx_power_dbm == 43.0


def test_cell_kpi_rejects_out_of_range_rsrp() -> None:
    with pytest.raises(ValueError, match="rsrp_dbm"):
        _sample_kpi(rsrp_dbm=-150.0)


def test_cell_kpi_rejects_invalid_prb_percent() -> None:
    with pytest.raises(ValueError, match="prb_dl_util_pct"):
        _sample_kpi(prb_dl_util_pct=105.0)


def test_neighbor_relation_ratios_and_zero_division() -> None:
    nb = NeighborRelation("CELL-001", "CELL-002", 104, ho_attempts=200, ho_failures=10, ping_pong_count=40)
    assert nb.hofr_pct == pytest.approx(5.0)
    assert nb.ping_pong_ratio == pytest.approx(0.20)
    empty = NeighborRelation("CELL-001", "CELL-002", 104, ho_attempts=0, ho_failures=0, ping_pong_count=0)
    assert empty.hofr_pct == 0.0
    assert empty.ping_pong_ratio == 0.0


def test_cell_kpi_to_dict_and_sla_defaults() -> None:
    kpi = _sample_kpi()
    payload = kpi.to_dict()
    assert payload["cell_id"] == "CELL-001"
    assert payload["neighbors"][0]["hofr_pct"] == 2.0
    sla = SLAConfig()
    assert sla.max_prb_util_for_sleep_pct == 20.0
    assert 2 in sla.sleep_allowed_hours
    assert 14 not in sla.sleep_allowed_hours
