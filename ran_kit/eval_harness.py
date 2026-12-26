"""Offline evaluation harness and JSON/Markdown report exporter."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ran_kit.agents import RANMultiAgentOrchestrator
from ran_kit.schema import FAULT_CLASSES_NO_NORMAL, FaultCategory
from ran_kit.simulator import SyntheticRANSimulator
from ran_kit.trace_adapter import export_traces_jsonl


@dataclass(frozen=True)
class EpisodeResult:
    """Per-episode evaluation metrics."""

    episode_id: str
    true_category: str
    predicted_category: str
    correct: bool
    primary_cell_id: str
    fault_cell_id: str | None
    energy_before_w: float
    energy_after_w: float
    energy_saving_pct: float
    sla_violations_before: int
    sla_violations_after: int
    new_sla_violations: int
    actions_approved: int
    actions_blocked: int
    sim_calls: int
    tool_calls: int
    latency_ms: float


@dataclass(frozen=True)
class ClassMetrics:
    """Precision, recall, F1, and support for one root-cause category."""

    category: str
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class BenchmarkReport:
    """Aggregated offline benchmark metrics across the full evaluation suite."""

    total_episodes: int
    episodes_per_scenario: int
    seed: int
    accuracy: float
    macro_f1_6_faults: float
    macro_f1_all_7: float
    night_energy_saving_pct: float
    overall_energy_saving_pct: float
    sla_violation_episodes_before: int
    sla_violation_episodes_after: int
    new_sla_violation_rate_pct: float
    mean_sim_calls: float
    mean_tool_calls: float
    mean_latency_ms: float
    p95_latency_ms: float
    per_class: list[ClassMetrics]
    confusion_matrix: dict[str, dict[str, int]]
    episodes: list[EpisodeResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_episodes": self.total_episodes,
            "episodes_per_scenario": self.episodes_per_scenario,
            "seed": self.seed,
            "accuracy": round(self.accuracy, 4),
            "macro_f1_6_faults": round(self.macro_f1_6_faults, 4),
            "macro_f1_all_7": round(self.macro_f1_all_7, 4),
            "night_energy_saving_pct": round(self.night_energy_saving_pct, 2),
            "overall_energy_saving_pct": round(self.overall_energy_saving_pct, 2),
            "sla_violation_episodes_before": self.sla_violation_episodes_before,
            "sla_violation_episodes_after": self.sla_violation_episodes_after,
            "new_sla_violation_rate_pct": round(self.new_sla_violation_rate_pct, 4),
            "mean_sim_calls": round(self.mean_sim_calls, 3),
            "mean_tool_calls": round(self.mean_tool_calls, 3),
            "mean_latency_ms": round(self.mean_latency_ms, 4),
            "p95_latency_ms": round(self.p95_latency_ms, 4),
            "per_class": [asdict(c) for c in self.per_class],
            "confusion_matrix": self.confusion_matrix,
            "episodes": [asdict(e) for e in self.episodes],
        }


def _compute_class_metrics(
    labels: list[FaultCategory],
    y_true: list[FaultCategory],
    y_pred: list[FaultCategory],
) -> list[ClassMetrics]:
    results: list[ClassMetrics] = []
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = sum(1 for t in y_true if t == label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        results.append(
            ClassMetrics(
                category=label.value,
                precision=round(precision, 4),
                recall=round(recall, 4),
                f1=round(f1, 4),
                support=support,
            )
        )
    return results


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def evaluate_suite(
    episodes_per_scenario: int = 10,
    seed: int = 42,
    output_dir: str | Path | None = None,
) -> BenchmarkReport:
    """Run deterministic offline benchmark across all 6 fault classes + normal."""
    simulator = SyntheticRANSimulator()
    orchestrator = RANMultiAgentOrchestrator(sla_config=simulator.sla)
    suite = simulator.generate_benchmark_suite(
        episodes_per_scenario=episodes_per_scenario,
        seed=seed,
    )

    ep_results: list[EpisodeResult] = []
    run_results = []
    y_true: list[FaultCategory] = []
    y_pred: list[FaultCategory] = []

    for ep in suite:
        run = orchestrator.run_episode(ep)
        run_results.append(run)
        before_violations = simulator.check_sla_violations(ep.current)
        after_snapshot = simulator.apply_actions(ep.current, run.decisions)
        after_violations = simulator.check_sla_violations(after_snapshot)

        before_keys = {(v.cell_id, v.metric) for v in before_violations}
        after_keys = {(v.cell_id, v.metric) for v in after_violations}
        new_violations = len(after_keys - before_keys)

        e_before = ep.current.total_energy_w
        e_after = after_snapshot.total_energy_w
        saving_pct = ((e_before - e_after) / e_before * 100.0) if e_before > 0 else 0.0

        y_true.append(ep.scenario)
        y_pred.append(run.predicted_category)
        ep_results.append(
            EpisodeResult(
                episode_id=ep.episode_id,
                true_category=ep.scenario.value,
                predicted_category=run.predicted_category.value,
                correct=(run.predicted_category == ep.scenario),
                primary_cell_id=run.primary_cell_id,
                fault_cell_id=ep.fault_cell_id,
                energy_before_w=round(e_before, 2),
                energy_after_w=round(e_after, 2),
                energy_saving_pct=round(saving_pct, 2),
                sla_violations_before=len(before_violations),
                sla_violations_after=len(after_violations),
                new_sla_violations=new_violations,
                actions_approved=sum(1 for d in run.decisions if d.approved),
                actions_blocked=sum(1 for d in run.decisions if not d.approved),
                sim_calls=run.sim_calls,
                tool_calls=run.tool_calls,
                latency_ms=round(run.latency_ms, 4),
            )
        )

    all_labels = list(FaultCategory)
    per_class = _compute_class_metrics(all_labels, y_true, y_pred)
    fault_only_metrics = [m for m in per_class if m.category in {c.value for c in FAULT_CLASSES_NO_NORMAL}]

    confusion: dict[str, dict[str, int]] = {
        t.value: {p.value: 0 for p in all_labels} for t in all_labels
    }
    for t, p in zip(y_true, y_pred):
        confusion[t.value][p.value] += 1

    night_eps = [e for e in ep_results if e.true_category == FaultCategory.NIGHT_ENERGY_SAVING.value]
    night_before = sum(e.energy_before_w for e in night_eps)
    night_after = sum(e.energy_after_w for e in night_eps)
    night_saving_pct = ((night_before - night_after) / night_before * 100.0) if night_before > 0 else 0.0

    tot_before = sum(e.energy_before_w for e in ep_results)
    tot_after = sum(e.energy_after_w for e in ep_results)
    overall_saving_pct = ((tot_before - tot_after) / tot_before * 100.0) if tot_before > 0 else 0.0

    new_sla_eps = sum(1 for e in ep_results if e.new_sla_violations > 0)
    latencies = [e.latency_ms for e in ep_results]

    report = BenchmarkReport(
        total_episodes=len(ep_results),
        episodes_per_scenario=episodes_per_scenario,
        seed=seed,
        accuracy=sum(1 for e in ep_results if e.correct) / len(ep_results),
        macro_f1_6_faults=statistics.fmean(m.f1 for m in fault_only_metrics),
        macro_f1_all_7=statistics.fmean(m.f1 for m in per_class),
        night_energy_saving_pct=night_saving_pct,
        overall_energy_saving_pct=overall_saving_pct,
        sla_violation_episodes_before=sum(1 for e in ep_results if e.sla_violations_before > 0),
        sla_violation_episodes_after=sum(1 for e in ep_results if e.sla_violations_after > 0),
        new_sla_violation_rate_pct=(new_sla_eps / len(ep_results)) * 100.0,
        mean_sim_calls=statistics.fmean(e.sim_calls for e in ep_results),
        mean_tool_calls=statistics.fmean(e.tool_calls for e in ep_results),
        mean_latency_ms=statistics.fmean(latencies),
        p95_latency_ms=_percentile(latencies, 95.0),
        per_class=per_class,
        confusion_matrix=confusion,
        episodes=ep_results,
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "benchmark_report.json").write_text(
            json.dumps(report.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        (out_path / "benchmark_report.md").write_text(
            render_markdown_report(report),
            encoding="utf-8",
        )
        export_traces_jsonl(run_results, out_path / "sample_traces.jsonl")

    return report


def render_markdown_report(report: BenchmarkReport) -> str:
    """Format BenchmarkReport into a concise Markdown summary."""
    lines = [
        "# RAN Agent Kit — Offline Benchmark Report",
        "",
        f"- **Episodes:** {report.total_episodes} ({report.episodes_per_scenario} per scenario, seed={report.seed})",
        f"- **Accuracy (7-class):** {report.accuracy * 100:.2f}%",
        f"- **Macro-F1 (6 fault/opt categories):** {report.macro_f1_6_faults:.4f}",
        f"- **Macro-F1 (all 7 classes incl. normal):** {report.macro_f1_all_7:.4f}",
        f"- **Cluster energy saving (night scenario):** {report.night_energy_saving_pct:.2f}%",
        f"- **Cluster energy saving (overall):** {report.overall_energy_saving_pct:.2f}%",
        f"- **New SLA violation rate:** {report.new_sla_violation_rate_pct:.2f}%",
        f"- **SLA-breaching episodes (before -> after):** {report.sla_violation_episodes_before} -> {report.sla_violation_episodes_after}",
        f"- **Efficiency:** mean {report.mean_sim_calls:.2f} sim calls, {report.mean_tool_calls:.2f} tool calls per episode",
        f"- **Decision latency:** mean {report.mean_latency_ms:.3f} ms, p95 {report.p95_latency_ms:.3f} ms",
        "",
        "## Per-Class Diagnostics",
        "",
        "| Category | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in report.per_class:
        lines.append(f"| `{m.category}` | {m.precision:.4f} | {m.recall:.4f} | {m.f1:.4f} | {m.support} |")
    lines.extend(
        [
            "",
            "> **Note:** This benchmark measures the deterministic offline synthetic 5G NR cluster.",
            "> Official Zindi / ITU competition entries require running the mandated `Qwen3.6-35B-A3B`",
            "> model against the live Giulia simulator API and verifying logs with `trace_contract.py`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline RAN multi-agent benchmark.")
    parser.add_argument("--episodes-per-scenario", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="reports")
    args = parser.parse_args()

    report = evaluate_suite(
        episodes_per_scenario=args.episodes_per_scenario,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    print(render_markdown_report(report))


if __name__ == "__main__":
    main()
