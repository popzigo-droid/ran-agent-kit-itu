"""Deterministic synthetic 5G NR multi-cell RAN simulator.

Models a 7-cell hexagonal cluster across 3 gNodeBs with bidirectional ANR
neighbor relations, realistic diurnal traffic baselines, six fault/optimization
scenarios, closed-loop action physics, and SLA verification.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from ran_kit.schema import (
    ActionDecision,
    ActionType,
    CellConfig,
    CellKPI,
    FaultCategory,
    NeighborRelation,
    SLAConfig,
    SLAViolation,
)

# 7-cell hexagonal layout: center CELL-001 surrounded by 6 neighbors
CLUSTER_TOPOLOGY: dict[str, tuple[str, ...]] = {
    "CELL-001": ("CELL-002", "CELL-003", "CELL-004", "CELL-005", "CELL-006", "CELL-007"),
    "CELL-002": ("CELL-001", "CELL-003", "CELL-007"),
    "CELL-003": ("CELL-001", "CELL-002", "CELL-004"),
    "CELL-004": ("CELL-001", "CELL-003", "CELL-005"),
    "CELL-005": ("CELL-001", "CELL-004", "CELL-006"),
    "CELL-006": ("CELL-001", "CELL-005", "CELL-007"),
    "CELL-007": ("CELL-001", "CELL-006", "CELL-002"),
}

CELL_GNB_MAP: dict[str, str] = {
    "CELL-001": "gNB-01",
    "CELL-002": "gNB-01",
    "CELL-003": "gNB-02",
    "CELL-004": "gNB-02",
    "CELL-005": "gNB-02",
    "CELL-006": "gNB-03",
    "CELL-007": "gNB-03",
}

DEFAULT_PCIS: dict[str, int] = {
    "CELL-001": 101,
    "CELL-002": 104,
    "CELL-003": 107,
    "CELL-004": 110,
    "CELL-005": 113,
    "CELL-006": 116,
    "CELL-007": 119,
}

# Realistic descriptions for documentation and reporting
SCENARIO_DESCRIPTIONS: dict[FaultCategory, str] = {
    FaultCategory.NORMAL: "Healthy multi-cell baseline traffic with normal KPI variation.",
    FaultCategory.PCI_COLLISION: "Adjacent/ANR neighbor cells share identical PCI causing SINR loss and handover failures.",
    FaultCategory.SLEEPING_CELL: "Cell consumes active radio power with near-zero traffic and collapsed RRC setup success while neighbors absorb spillover.",
    FaultCategory.UL_INTERFERENCE: "External uplink interference elevates noise floor, degrades SINR, increases UL PRB load, and raises call drops.",
    FaultCategory.HANDOVER_PING_PONG: "Aggressive TTT/CIO settings trigger excessive back-and-forth handovers and elevated HOFR between neighbors.",
    FaultCategory.PRB_CONGESTION: "Sustained peak UE demand saturates DL/UL PRB resources, degrading RSRQ, RRC success, and drop rates.",
    FaultCategory.NIGHT_ENERGY_SAVING: "Off-peak night cell operates at full power with very low traffic and healthy overlapping neighbors eligible for carrier sleep.",
}


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class NetworkSnapshot:
    """Point-in-time KPI state of all cells in the simulated RAN cluster."""

    timestamp_step: int
    hour_of_day: int
    cells: dict[str, CellKPI]

    @property
    def total_energy_w(self) -> float:
        return sum(cell.energy_w for cell in self.cells.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp_step": self.timestamp_step,
            "hour_of_day": self.hour_of_day,
            "total_energy_w": round(self.total_energy_w, 2),
            "cells": {cid: kpi.to_dict() for cid, kpi in sorted(self.cells.items())},
        }


@dataclass(frozen=True)
class Episode:
    """Multi-interval telemetry episode with baseline history and active fault window."""

    episode_id: str
    scenario: FaultCategory
    seed: int
    fault_cell_id: str | None
    related_cell_id: str | None
    history: tuple[NetworkSnapshot, ...]
    current: NetworkSnapshot
    description: str

    @property
    def all_snapshots(self) -> tuple[NetworkSnapshot, ...]:
        return self.history + (self.current,)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "scenario": self.scenario.value,
            "seed": self.seed,
            "fault_cell_id": self.fault_cell_id,
            "related_cell_id": self.related_cell_id,
            "history_length": len(self.history),
            "description": self.description,
            "current": self.current.to_dict(),
        }


class SyntheticRANSimulator:
    """Deterministic 5G NR cluster simulator with closed-loop action physics."""

    def __init__(self, sla_config: SLAConfig | None = None) -> None:
        self.sla = sla_config or SLAConfig()
        self.topology = CLUSTER_TOPOLOGY

    def _compute_energy_w(self, cfg: CellConfig, prb_dl_pct: float) -> float:
        """Linear load-proportional radio power model (3GPP TR 38.840 style)."""
        if cfg.carrier_sleep:
            return cfg.sleep_power_w
        tx_factor = 1.0 + 0.04 * (cfg.tx_power_dbm - 40.0)
        load_factor = 0.58 + 0.42 * (prb_dl_pct / 100.0)
        return max(cfg.sleep_power_w, cfg.nominal_power_w * tx_factor * load_factor)

    def _base_configs(self) -> dict[str, CellConfig]:
        return {
            cid: CellConfig(
                cell_id=cid,
                gnb_id=CELL_GNB_MAP[cid],
                pci=DEFAULT_PCIS[cid],
                tx_power_dbm=40.0,
                cio_db=0.0,
                ttt_ms=160,
                carrier_sleep=False,
                sleep_eligible=True,
                nominal_power_w=680.0 if cid == "CELL-001" else 620.0,
                sleep_power_w=110.0,
            )
            for cid in self.topology
        }

    def _build_snapshot(
        self,
        rng: random.Random,
        step: int,
        hour: int,
        configs: dict[str, CellConfig],
        scenario: FaultCategory,
        in_fault_window: bool,
        fault_cell: str | None,
        related_cell: str | None,
        fault_severity: float,
    ) -> NetworkSnapshot:
        is_night = hour in self.sla.sleep_allowed_hours
        base_dl = 11.0 if is_night else 44.0
        base_ul = 7.5 if is_night else 28.0
        base_ues = 6 if is_night else 52

        cells: dict[str, CellKPI] = {}
        raw_prb_dl: dict[str, float] = {}
        raw_prb_ul: dict[str, float] = {}
        raw_ues: dict[str, int] = {}

        # Step 1: compute load and UE distribution across cluster
        for cid in sorted(self.topology):
            jitter = rng.gauss(0.0, 1.0)
            prb_dl = _clamp(base_dl + jitter * (1.8 if is_night else 4.0), 3.0, 99.0)
            prb_ul = _clamp(base_ul + jitter * (1.2 if is_night else 2.8), 2.0, 98.0)
            ues = max(1, int(round(base_ues + rng.gauss(0.0, 1.2 if is_night else 5.0))))

            if in_fault_window and cid == fault_cell:
                if scenario == FaultCategory.SLEEPING_CELL:
                    ues = rng.randint(0, 1)
                    prb_dl = _clamp(rng.uniform(0.2, 1.8), 0.0, 100.0)
                    prb_ul = _clamp(rng.uniform(0.1, 1.2), 0.0, 100.0)
                elif scenario == FaultCategory.UL_INTERFERENCE:
                    prb_ul = _clamp(prb_ul + 28.0 + 18.0 * fault_severity, 5.0, 98.0)
                    prb_dl = _clamp(prb_dl + 6.0 * fault_severity, 5.0, 98.0)
                elif scenario == FaultCategory.PRB_CONGESTION:
                    prb_dl = _clamp(88.0 + 9.0 * fault_severity + rng.uniform(-1.5, 1.5), 85.0, 99.5)
                    prb_ul = _clamp(76.0 + 15.0 * fault_severity + rng.uniform(-2.0, 2.0), 70.0, 97.5)
                    ues = int(round(135 + 45 * fault_severity + rng.randint(-6, 8)))
                elif scenario == FaultCategory.NIGHT_ENERGY_SAVING:
                    prb_dl = _clamp(6.0 + rng.uniform(0.0, 5.0), 2.0, 14.0)
                    prb_ul = _clamp(3.0 + rng.uniform(0.0, 3.0), 1.0, 10.0)
                    ues = rng.randint(2, 7)

            # Neighbor spillover effect for sleeping cell / congestion
            if in_fault_window and fault_cell and cid in self.topology[fault_cell]:
                if scenario == FaultCategory.SLEEPING_CELL:
                    prb_dl = _clamp(prb_dl + 14.0 * fault_severity + rng.uniform(0.0, 4.0), 5.0, 95.0)
                    ues += int(round(12 * fault_severity + rng.randint(0, 4)))
                elif scenario == FaultCategory.PRB_CONGESTION:
                    prb_dl = _clamp(prb_dl + 8.0 * fault_severity, 5.0, 82.0)
                    ues += int(round(8 * fault_severity))
                elif scenario == FaultCategory.NIGHT_ENERGY_SAVING:
                    prb_dl = _clamp(10.0 + rng.uniform(0.0, 8.0), 3.0, 30.0)
                    ues = rng.randint(3, 12)

            raw_prb_dl[cid] = prb_dl
            raw_prb_ul[cid] = prb_ul
            raw_ues[cid] = ues

        # Step 2: compute radio KPIs, ANR relations, and energy
        for cid in sorted(self.topology):
            cfg = configs[cid]
            prb_dl = raw_prb_dl[cid]
            prb_ul = raw_prb_ul[cid]
            ues = raw_ues[cid]

            rsrp = _clamp(-85.0 + (cfg.tx_power_dbm - 40.0) * 0.9 + rng.gauss(0.0, 1.0), -125.0, -55.0)
            rsrq = _clamp(-9.5 - 0.04 * max(0.0, prb_dl - 40.0) + rng.gauss(0.0, 0.4), -22.0, -4.0)
            sinr = _clamp(14.5 + rng.gauss(0.0, 0.6), -12.0, 32.0)
            rrc_ssr = _clamp(99.1 + rng.gauss(0.0, 0.25), 0.0, 100.0)
            hofr = _clamp(1.1 + rng.gauss(0.0, 0.25), 0.0, 100.0)
            dcr = _clamp(0.45 + rng.gauss(0.0, 0.1), 0.0, 100.0)
            ul_interf = _clamp(-114.0 + rng.gauss(0.0, 1.2), -125.0, -60.0)

            if in_fault_window and cid == fault_cell:
                if scenario == FaultCategory.PCI_COLLISION:
                    sinr = _clamp(sinr - (10.0 + 3.0 * fault_severity), -12.0, 25.0)
                    rsrq = _clamp(rsrq - 4.8, -24.0, -4.0)
                    hofr = _clamp(hofr + 11.5 + 4.5 * fault_severity, 8.0, 48.0)
                    dcr = _clamp(dcr + 3.2 + 1.5 * fault_severity, 2.0, 18.0)
                    rrc_ssr = _clamp(rrc_ssr - 2.6, 80.0, 100.0)
                elif scenario == FaultCategory.SLEEPING_CELL:
                    rrc_ssr = _clamp(rng.uniform(12.0, 36.0), 0.0, 100.0)
                    dcr = _clamp(rng.uniform(0.0, 0.4), 0.0, 100.0)
                    hofr = _clamp(rng.uniform(14.0, 28.0), 0.0, 100.0)
                elif scenario == FaultCategory.UL_INTERFERENCE:
                    ul_interf = _clamp(-87.0 + 6.0 * fault_severity + rng.gauss(0.0, 1.0), -94.0, -72.0)
                    sinr = _clamp(sinr - (9.2 + 2.5 * fault_severity), -10.0, 22.0)
                    rrc_ssr = _clamp(rrc_ssr - (4.8 + 2.0 * fault_severity), 75.0, 96.0)
                    dcr = _clamp(dcr + 2.4 + 1.2 * fault_severity, 1.5, 14.0)
                elif scenario == FaultCategory.HANDOVER_PING_PONG:
                    hofr = _clamp(hofr + 4.8 + 2.2 * fault_severity, 4.5, 18.0)
                    dcr = _clamp(dcr + 1.3 + 0.5 * fault_severity, 1.0, 8.0)
                elif scenario == FaultCategory.PRB_CONGESTION:
                    rsrq = _clamp(rsrq - (5.2 + 1.5 * fault_severity), -24.0, -8.0)
                    sinr = _clamp(sinr - 3.2, -5.0, 25.0)
                    rrc_ssr = _clamp(rrc_ssr - (5.5 + 2.5 * fault_severity), 78.0, 95.5)
                    dcr = _clamp(dcr + 2.8 + 1.4 * fault_severity, 1.8, 12.0)
                elif scenario == FaultCategory.NIGHT_ENERGY_SAVING:
                    sinr = _clamp(17.5 + rng.gauss(0.0, 0.5), 5.0, 32.0)
                    rsrp = _clamp(-82.0 + rng.gauss(0.0, 0.8), -95.0, -60.0)
                    hofr = _clamp(0.8 + rng.uniform(0.0, 0.5), 0.0, 3.0)
                    dcr = _clamp(0.25 + rng.uniform(0.0, 0.2), 0.0, 1.5)
                    rrc_ssr = _clamp(99.5 + rng.uniform(-0.3, 0.3), 98.0, 100.0)

            if in_fault_window and cid == related_cell and scenario == FaultCategory.PCI_COLLISION:
                sinr = _clamp(sinr - 7.5, -10.0, 25.0)
                hofr = _clamp(hofr + 8.5, 5.0, 38.0)
                dcr = _clamp(dcr + 1.9, 1.2, 12.0)

            # Build ANR neighbor relations
            neighbors: list[NeighborRelation] = []
            for nb in self.topology[cid]:
                nb_cfg = configs[nb]
                attempts = 22 if is_night else rng.randint(140, 240)
                fails = max(0, int(round(attempts * (hofr / 100.0))))
                pp = max(0, int(round(attempts * rng.uniform(0.01, 0.04))))

                if in_fault_window and scenario == FaultCategory.PCI_COLLISION:
                    if (cid == fault_cell and nb == related_cell) or (
                        cid == related_cell and nb == fault_cell
                    ):
                        fails = max(fails, int(round(attempts * 0.22)))
                elif in_fault_window and scenario == FaultCategory.HANDOVER_PING_PONG:
                    if (cid == fault_cell and nb == related_cell) or (
                        cid == related_cell and nb == fault_cell
                    ):
                        attempts = max(attempts, 280)
                        pp = int(round(attempts * (0.34 + 0.12 * fault_severity)))
                        fails = int(round(attempts * (0.075 + 0.03 * fault_severity)))
                elif in_fault_window and scenario == FaultCategory.SLEEPING_CELL:
                    if nb == fault_cell:
                        fails = max(fails, int(round(attempts * 0.25)))

                neighbors.append(
                    NeighborRelation(
                        source_cell_id=cid,
                        target_cell_id=nb,
                        target_pci=nb_cfg.pci,
                        ho_attempts=attempts,
                        ho_failures=min(attempts, fails),
                        ping_pong_count=min(attempts, pp),
                        cio_db=nb_cfg.cio_db - cfg.cio_db,
                        is_anr_verified=True,
                    )
                )

            # Compute energy (sleeping cell still draws active nominal power!)
            energy_w = self._compute_energy_w(cfg, prb_dl)
            if in_fault_window and cid == fault_cell and scenario == FaultCategory.SLEEPING_CELL:
                energy_w = cfg.nominal_power_w * 0.84
            elif in_fault_window and cid == fault_cell and scenario == FaultCategory.NIGHT_ENERGY_SAVING:
                energy_w = cfg.nominal_power_w * 0.92

            cells[cid] = CellKPI(
                timestamp_step=step,
                hour_of_day=hour,
                cell_id=cid,
                gnb_id=cfg.gnb_id,
                pci=cfg.pci,
                rsrp_dbm=rsrp,
                rsrq_db=rsrq,
                sinr_db=sinr,
                prb_dl_util_pct=prb_dl,
                prb_ul_util_pct=prb_ul,
                rrc_setup_success_pct=rrc_ssr,
                hofr_pct=hofr,
                drop_call_rate_pct=dcr,
                energy_w=energy_w,
                active_ues=ues,
                ul_interference_dbm=ul_interf,
                neighbors=tuple(neighbors),
                config=cfg,
            )

        return NetworkSnapshot(timestamp_step=step, hour_of_day=hour, cells=cells)

    def generate_episode(
        self,
        scenario: FaultCategory,
        seed: int,
        history_steps: int = 16,
        fault_cell_id: str | None = None,
    ) -> Episode:
        """Generate a deterministic multi-step episode for one RAN scenario."""
        rng = random.Random(seed)
        cell_ids = sorted(self.topology)
        configs = self._base_configs()

        if scenario == FaultCategory.NORMAL:
            fault_cell: str | None = None
            related_cell: str | None = None
            base_hour = rng.choice([9, 11, 14, 16, 18])
        elif scenario == FaultCategory.NIGHT_ENERGY_SAVING:
            fault_cell = fault_cell_id or rng.choice(cell_ids)
            related_cell = None
            base_hour = rng.choice([1, 2, 3, 4])
        else:
            fault_cell = fault_cell_id or rng.choice(cell_ids)
            related_cell = rng.choice(self.topology[fault_cell])
            base_hour = rng.choice([9, 10, 13, 15, 17, 19])

        # Generate baseline history with healthy default configs
        history: list[NetworkSnapshot] = []
        fault_severity = rng.uniform(0.75, 1.25)
        for step in range(history_steps):
            history.append(
                self._build_snapshot(
                    rng=rng,
                    step=step,
                    hour=base_hour,
                    configs=configs,
                    scenario=scenario,
                    in_fault_window=False,
                    fault_cell=fault_cell,
                    related_cell=related_cell,
                    fault_severity=fault_severity,
                )
            )

        # Inject fault configuration parameters for the active snapshot
        fault_configs = dict(configs)
        if scenario == FaultCategory.PCI_COLLISION and fault_cell and related_cell:
            colliding_pci = fault_configs[fault_cell].pci
            fault_configs[related_cell] = fault_configs[related_cell].with_updates(pci=colliding_pci)
        elif scenario == FaultCategory.HANDOVER_PING_PONG and fault_cell and related_cell:
            fault_configs[fault_cell] = fault_configs[fault_cell].with_updates(ttt_ms=40, cio_db=4.0)
            fault_configs[related_cell] = fault_configs[related_cell].with_updates(ttt_ms=40, cio_db=-3.0)

        current = self._build_snapshot(
            rng=rng,
            step=history_steps,
            hour=base_hour,
            configs=fault_configs,
            scenario=scenario,
            in_fault_window=(scenario != FaultCategory.NORMAL),
            fault_cell=fault_cell,
            related_cell=related_cell,
            fault_severity=fault_severity,
        )

        # Inject gradual drift into final 2 history steps only for non-normal scenarios
        # to give EWMA/correlation realistic multi-cell spillover signals
        if scenario in (FaultCategory.SLEEPING_CELL, FaultCategory.PRB_CONGESTION):
            drift_history = list(history[:-2])
            for step in (history_steps - 2, history_steps - 1):
                drift_history.append(
                    self._build_snapshot(
                        rng=rng,
                        step=step,
                        hour=base_hour,
                        configs=configs,
                        scenario=scenario,
                        in_fault_window=True,
                        fault_cell=fault_cell,
                        related_cell=related_cell,
                        fault_severity=fault_severity * (0.45 if step == history_steps - 2 else 0.75),
                    )
                )
            history = drift_history

        episode_id = f"{scenario.value}-s{seed}"
        return Episode(
            episode_id=episode_id,
            scenario=scenario,
            seed=seed,
            fault_cell_id=fault_cell,
            related_cell_id=related_cell,
            history=tuple(history),
            current=current,
            description=SCENARIO_DESCRIPTIONS[scenario],
        )

    def generate_benchmark_suite(
        self,
        episodes_per_scenario: int = 10,
        seed: int = 42,
    ) -> list[Episode]:
        """Generate balanced episodes across all 6 fault scenarios plus normal."""
        if episodes_per_scenario < 1:
            raise ValueError("episodes_per_scenario must be >= 1")
        episodes: list[Episode] = []
        ordered_scenarios = list(FaultCategory)
        for s_idx, scenario in enumerate(ordered_scenarios):
            for i in range(episodes_per_scenario):
                ep_seed = seed * 1000 + s_idx * 100 + i
                episodes.append(self.generate_episode(scenario=scenario, seed=ep_seed))
        return episodes

    def apply_actions(
        self,
        snapshot: NetworkSnapshot,
        decisions: list[ActionDecision] | tuple[ActionDecision, ...],
    ) -> NetworkSnapshot:
        """Simulate physical KPI & energy outcome after applying effective actions."""
        updated: dict[str, CellKPI] = dict(snapshot.cells)
        updated_configs: dict[str, CellConfig] = {cid: kpi.config for cid, kpi in updated.items()}

        for decision in decisions:
            action = decision.effective_action
            cid = action.cell_id
            if cid not in updated or action.action_type == ActionType.NO_ACTION:
                continue

            kpi = updated[cid]
            cfg = updated_configs[cid]
            params = action.target_parameters

            if action.action_type == ActionType.ENABLE_CARRIER_SLEEP:
                new_cfg = cfg.with_updates(carrier_sleep=True)
                updated_configs[cid] = new_cfg
                # Critical outage realism: sleeping a loaded or daytime cell causes severe SLA breach!
                offloaded_load = kpi.prb_dl_util_pct
                overloaded = (
                    offloaded_load > self.sla.max_prb_util_for_sleep_pct
                    or kpi.active_ues > self.sla.max_active_ues_for_sleep
                    or snapshot.hour_of_day not in self.sla.sleep_allowed_hours
                )
                if overloaded:
                    updated[cid] = CellKPI(
                        timestamp_step=kpi.timestamp_step,
                        hour_of_day=kpi.hour_of_day,
                        cell_id=cid,
                        gnb_id=kpi.gnb_id,
                        pci=kpi.pci,
                        rsrp_dbm=-122.0,
                        rsrq_db=-24.0,
                        sinr_db=-4.0,
                        prb_dl_util_pct=0.0,
                        prb_ul_util_pct=0.0,
                        rrc_setup_success_pct=20.0,
                        hofr_pct=35.0,
                        drop_call_rate_pct=18.0,
                        energy_w=new_cfg.sleep_power_w,
                        active_ues=0,
                        ul_interference_dbm=kpi.ul_interference_dbm,
                        neighbors=kpi.neighbors,
                        config=new_cfg,
                    )
                else:
                    # Clean night energy saving: UEs move seamlessly to neighbors
                    updated[cid] = CellKPI(
                        timestamp_step=kpi.timestamp_step,
                        hour_of_day=kpi.hour_of_day,
                        cell_id=cid,
                        gnb_id=kpi.gnb_id,
                        pci=kpi.pci,
                        rsrp_dbm=kpi.rsrp_dbm,
                        rsrq_db=kpi.rsrq_db,
                        sinr_db=kpi.sinr_db,
                        prb_dl_util_pct=0.0,
                        prb_ul_util_pct=0.0,
                        rrc_setup_success_pct=kpi.rrc_setup_success_pct,
                        hofr_pct=kpi.hofr_pct,
                        drop_call_rate_pct=kpi.drop_call_rate_pct,
                        energy_w=new_cfg.sleep_power_w,
                        active_ues=0,
                        ul_interference_dbm=kpi.ul_interference_dbm,
                        neighbors=kpi.neighbors,
                        config=new_cfg,
                    )
                    # Distribute small offload burden to first active neighbor
                    for nb_rel in kpi.neighbors:
                        nb_id = nb_rel.target_cell_id
                        if nb_id in updated and not updated[nb_id].config.carrier_sleep:
                            nb_kpi = updated[nb_id]
                            updated[nb_id] = CellKPI(
                                **{
                                    **{k: getattr(nb_kpi, k) for k in nb_kpi.__dataclass_fields__},
                                    "prb_dl_util_pct": _clamp(nb_kpi.prb_dl_util_pct + offloaded_load * 0.5, 0.0, 100.0),
                                    "active_ues": nb_kpi.active_ues + kpi.active_ues,
                                    "energy_w": self._compute_energy_w(
                                        nb_kpi.config,
                                        _clamp(nb_kpi.prb_dl_util_pct + offloaded_load * 0.5, 0.0, 100.0),
                                    ),
                                }
                            )
                            break

            elif action.action_type == ActionType.DISABLE_CARRIER_SLEEP:
                new_cfg = cfg.with_updates(carrier_sleep=False)
                updated_configs[cid] = new_cfg
                updated[cid] = CellKPI(
                    **{
                        **{k: getattr(kpi, k) for k in kpi.__dataclass_fields__},
                        "energy_w": self._compute_energy_w(new_cfg, max(kpi.prb_dl_util_pct, 10.0)),
                        "config": new_cfg,
                    }
                )

            elif action.action_type == ActionType.REASSIGN_PCI:
                old_pci = cfg.pci
                new_pci = int(params["pci"])
                new_cfg = cfg.with_updates(pci=new_pci)
                updated_configs[cid] = new_cfg
                updated_neighbors = tuple(
                    NeighborRelation(
                        source_cell_id=n.source_cell_id,
                        target_cell_id=n.target_cell_id,
                        target_pci=n.target_pci,
                        ho_attempts=n.ho_attempts,
                        ho_failures=max(0, int(round(n.ho_attempts * 0.015))),
                        ping_pong_count=n.ping_pong_count,
                        cio_db=n.cio_db,
                        is_anr_verified=n.is_anr_verified,
                    )
                    for n in kpi.neighbors
                )
                updated[cid] = CellKPI(
                    **{
                        **{k: getattr(kpi, k) for k in kpi.__dataclass_fields__},
                        "pci": new_pci,
                        "sinr_db": _clamp(kpi.sinr_db + 10.0, -23.0, 40.0),
                        "rsrq_db": _clamp(kpi.rsrq_db + 4.0, -40.0, -3.0),
                        "hofr_pct": _clamp(min(kpi.hofr_pct, 2.1), 0.0, 100.0),
                        "drop_call_rate_pct": _clamp(min(kpi.drop_call_rate_pct, 0.9), 0.0, 100.0),
                        "rrc_setup_success_pct": _clamp(max(kpi.rrc_setup_success_pct, 98.8), 0.0, 100.0),
                        "neighbors": updated_neighbors,
                        "config": new_cfg,
                    }
                )
                # Removing PCI collision also clears reciprocal interference on formerly colliding neighbor(s)
                for nb_rel in kpi.neighbors:
                    peer_id = nb_rel.target_cell_id
                    if peer_id in updated and updated[peer_id].pci == old_pci:
                        peer = updated[peer_id]
                        peer_nbs = tuple(
                            NeighborRelation(
                                source_cell_id=n.source_cell_id,
                                target_cell_id=n.target_cell_id,
                                target_pci=n.target_pci,
                                ho_attempts=n.ho_attempts,
                                ho_failures=max(0, int(round(n.ho_attempts * 0.015))),
                                ping_pong_count=n.ping_pong_count,
                                cio_db=n.cio_db,
                                is_anr_verified=n.is_anr_verified,
                            )
                            for n in peer.neighbors
                        )
                        updated[peer_id] = CellKPI(
                            **{
                                **{k: getattr(peer, k) for k in peer.__dataclass_fields__},
                                "sinr_db": _clamp(peer.sinr_db + 9.0, -23.0, 40.0),
                                "rsrq_db": _clamp(peer.rsrq_db + 3.5, -40.0, -3.0),
                                "hofr_pct": _clamp(min(peer.hofr_pct, 2.1), 0.0, 100.0),
                                "drop_call_rate_pct": _clamp(min(peer.drop_call_rate_pct, 0.9), 0.0, 100.0),
                                "rrc_setup_success_pct": _clamp(max(peer.rrc_setup_success_pct, 98.8), 0.0, 100.0),
                                "neighbors": peer_nbs,
                            }
                        )

            elif action.action_type == ActionType.RESTART_CELL:
                new_cfg = cfg.with_updates(carrier_sleep=False)
                updated_configs[cid] = new_cfg
                updated[cid] = CellKPI(
                    **{
                        **{k: getattr(kpi, k) for k in kpi.__dataclass_fields__},
                        "active_ues": max(kpi.active_ues, 38),
                        "prb_dl_util_pct": max(kpi.prb_dl_util_pct, 36.0),
                        "prb_ul_util_pct": max(kpi.prb_ul_util_pct, 22.0),
                        "rrc_setup_success_pct": 98.7,
                        "hofr_pct": 1.6,
                        "drop_call_rate_pct": 0.5,
                        "energy_w": self._compute_energy_w(new_cfg, 36.0),
                        "config": new_cfg,
                    }
                )

            elif action.action_type == ActionType.ADJUST_UL_SCHEDULER_NOTCH:
                notch_db = float(params.get("ul_interference_mitigation_db", 12.0))
                new_cfg = cfg.with_updates(ul_interference_mitigation_db=notch_db)
                updated_configs[cid] = new_cfg
                updated[cid] = CellKPI(
                    **{
                        **{k: getattr(kpi, k) for k in kpi.__dataclass_fields__},
                        "ul_interference_dbm": _clamp(kpi.ul_interference_dbm - notch_db * 1.4, -125.0, -50.0),
                        "sinr_db": _clamp(kpi.sinr_db + notch_db * 0.7, -23.0, 40.0),
                        "prb_ul_util_pct": _clamp(kpi.prb_ul_util_pct - 22.0, 0.0, 100.0),
                        "rrc_setup_success_pct": _clamp(max(kpi.rrc_setup_success_pct, 97.6), 0.0, 100.0),
                        "drop_call_rate_pct": _clamp(min(kpi.drop_call_rate_pct, 0.9), 0.0, 100.0),
                        "config": new_cfg,
                    }
                )

            elif action.action_type == ActionType.ADJUST_TTT:
                new_ttt = int(params["ttt_ms"])
                new_cfg = cfg.with_updates(ttt_ms=new_ttt)
                updated_configs[cid] = new_cfg
                updated_neighbors = tuple(
                    NeighborRelation(
                        source_cell_id=n.source_cell_id,
                        target_cell_id=n.target_cell_id,
                        target_pci=n.target_pci,
                        ho_attempts=n.ho_attempts,
                        ho_failures=max(0, int(round(n.ho_attempts * 0.018))),
                        ping_pong_count=max(0, int(round(n.ho_attempts * 0.03))),
                        cio_db=n.cio_db,
                        is_anr_verified=n.is_anr_verified,
                    )
                    for n in kpi.neighbors
                )
                updated[cid] = CellKPI(
                    **{
                        **{k: getattr(kpi, k) for k in kpi.__dataclass_fields__},
                        "hofr_pct": _clamp(min(kpi.hofr_pct, 2.2), 0.0, 100.0),
                        "drop_call_rate_pct": _clamp(min(kpi.drop_call_rate_pct, 0.75), 0.0, 100.0),
                        "neighbors": updated_neighbors,
                        "config": new_cfg,
                    }
                )

            elif action.action_type == ActionType.ADJUST_CIO:
                new_cio = float(params["cio_db"])
                new_cfg = cfg.with_updates(cio_db=new_cio)
                updated_configs[cid] = new_cfg
                relief = 12.0 if new_cio < cfg.cio_db else 0.0
                new_prb_dl = _clamp(kpi.prb_dl_util_pct - relief, 0.0, 100.0)
                updated[cid] = CellKPI(
                    **{
                        **{k: getattr(kpi, k) for k in kpi.__dataclass_fields__},
                        "prb_dl_util_pct": new_prb_dl,
                        "rsrq_db": _clamp(kpi.rsrq_db + (2.0 if relief > 0 else 0.0), -40.0, -3.0),
                        "rrc_setup_success_pct": _clamp(kpi.rrc_setup_success_pct + (2.5 if relief > 0 else 0.0), 0.0, 100.0),
                        "drop_call_rate_pct": _clamp(kpi.drop_call_rate_pct - (0.9 if relief > 0 else 0.0), 0.0, 100.0),
                        "energy_w": self._compute_energy_w(new_cfg, new_prb_dl),
                        "config": new_cfg,
                    }
                )

            elif action.action_type == ActionType.ADJUST_TX_POWER:
                new_tx = float(params["tx_power_dbm"])
                delta = new_tx - cfg.tx_power_dbm
                new_cfg = cfg.with_updates(tx_power_dbm=new_tx)
                updated_configs[cid] = new_cfg
                new_prb_dl = _clamp(kpi.prb_dl_util_pct + delta * 3.0, 0.0, 100.0)
                updated[cid] = CellKPI(
                    **{
                        **{k: getattr(kpi, k) for k in kpi.__dataclass_fields__},
                        "rsrp_dbm": _clamp(kpi.rsrp_dbm + delta * 0.9, -140.0, -44.0),
                        "prb_dl_util_pct": new_prb_dl,
                        "energy_w": self._compute_energy_w(new_cfg, new_prb_dl),
                        "config": new_cfg,
                    }
                )

        # Keep PCI references synchronized inside neighbor entries
        for cid, kpi in list(updated.items()):
            synced_nbs = tuple(
                NeighborRelation(
                    source_cell_id=n.source_cell_id,
                    target_cell_id=n.target_cell_id,
                    target_pci=updated_configs[n.target_cell_id].pci,
                    ho_attempts=n.ho_attempts,
                    ho_failures=n.ho_failures,
                    ping_pong_count=n.ping_pong_count,
                    cio_db=updated_configs[n.target_cell_id].cio_db - updated_configs[cid].cio_db,
                    is_anr_verified=n.is_anr_verified,
                )
                for n in kpi.neighbors
            )
            updated[cid] = CellKPI(
                **{
                    **{k: getattr(kpi, k) for k in kpi.__dataclass_fields__},
                    "neighbors": synced_nbs,
                }
            )

        return NetworkSnapshot(
            timestamp_step=snapshot.timestamp_step + 1,
            hour_of_day=snapshot.hour_of_day,
            cells=updated,
        )

    def check_sla_violations(self, snapshot: NetworkSnapshot) -> list[SLAViolation]:
        """Evaluate SLA breaches for every cell in the snapshot."""
        violations: list[SLAViolation] = []
        for cid, kpi in sorted(snapshot.cells.items()):
            # Valid carrier sleep in night window is exempt from idle coverage breach
            # because neighboring cells serve the area.
            if kpi.config.carrier_sleep and kpi.active_ues == 0 and kpi.rrc_setup_success_pct >= self.sla.min_rrc_ssr_pct:
                continue

            if kpi.rsrp_dbm < self.sla.min_rsrp_dbm:
                violations.append(
                    SLAViolation(cid, "rsrp_dbm", kpi.rsrp_dbm, self.sla.min_rsrp_dbm, "RSRP below coverage threshold")
                )
            if kpi.sinr_db < self.sla.min_sinr_db:
                violations.append(
                    SLAViolation(cid, "sinr_db", kpi.sinr_db, self.sla.min_sinr_db, "SINR below quality threshold")
                )
            if kpi.rrc_setup_success_pct < self.sla.min_rrc_ssr_pct:
                violations.append(
                    SLAViolation(
                        cid,
                        "rrc_setup_success_pct",
                        kpi.rrc_setup_success_pct,
                        self.sla.min_rrc_ssr_pct,
                        "RRC setup success rate below SLA",
                    )
                )
            if kpi.hofr_pct > self.sla.max_hofr_pct:
                violations.append(
                    SLAViolation(cid, "hofr_pct", kpi.hofr_pct, self.sla.max_hofr_pct, "Handover failure rate above SLA")
                )
            if kpi.drop_call_rate_pct > self.sla.max_dcr_pct:
                violations.append(
                    SLAViolation(cid, "drop_call_rate_pct", kpi.drop_call_rate_pct, self.sla.max_dcr_pct, "Drop call rate above SLA")
                )
        return violations
