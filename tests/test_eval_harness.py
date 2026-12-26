"""End-to-end tests for the offline evaluation harness and report exporters."""

from __future__ import annotations

import json
from pathlib import Path

from ran_kit.eval_harness import evaluate_suite


def test_benchmark_achieves_high_macro_f1_and_zero_new_sla_violations(tmp_path: Path) -> None:
    report = evaluate_suite(episodes_per_scenario=10, seed=42, output_dir=tmp_path)
    assert report.total_episodes == 70
    assert report.macro_f1_6_faults >= 0.95
    assert report.macro_f1_all_7 >= 0.95
    assert report.new_sla_violation_rate_pct == 0.0
    assert report.sla_violation_episodes_after < report.sla_violation_episodes_before
    assert report.night_energy_saving_pct > 5.0


def test_benchmark_reports_are_exported_correctly(tmp_path: Path) -> None:
    evaluate_suite(episodes_per_scenario=3, seed=7, output_dir=tmp_path)
    json_path = tmp_path / "benchmark_report.json"
    md_path = tmp_path / "benchmark_report.md"
    trace_path = tmp_path / "sample_traces.jsonl"
    assert json_path.exists()
    assert md_path.exists()
    assert trace_path.exists()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["total_episodes"] == 21
    assert len(data["per_class"]) == 7
    assert "Macro-F1" in md_path.read_text(encoding="utf-8")


def test_benchmark_is_reproducible_across_runs() -> None:
    r1 = evaluate_suite(episodes_per_scenario=4, seed=99)
    r2 = evaluate_suite(episodes_per_scenario=4, seed=99)
    assert r1.accuracy == r2.accuracy
    assert r1.macro_f1_6_faults == r2.macro_f1_6_faults
    assert r1.night_energy_saving_pct == r2.night_energy_saving_pct
    assert r1.confusion_matrix == r2.confusion_matrix
