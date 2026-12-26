# RAN Agent Kit — Offline Benchmark Report

- **Episodes:** 105 (15 per scenario, seed=42)
- **Accuracy (7-class):** 100.00%
- **Macro-F1 (6 fault/opt categories):** 1.0000
- **Macro-F1 (all 7 classes incl. normal):** 1.0000
- **Cluster energy saving (night scenario):** 15.46%
- **Cluster energy saving (overall):** 2.37%
- **New SLA violation rate:** 0.00%
- **SLA-breaching episodes (before -> after):** 75 -> 15
- **Efficiency:** mean 1.00 sim calls, 3.00 tool calls per episode
- **Decision latency:** mean 9.682 ms, p95 13.172 ms

## Per-Class Diagnostics

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `normal` | 1.0000 | 1.0000 | 1.0000 | 15 |
| `pci_collision` | 1.0000 | 1.0000 | 1.0000 | 15 |
| `sleeping_cell` | 1.0000 | 1.0000 | 1.0000 | 15 |
| `ul_interference` | 1.0000 | 1.0000 | 1.0000 | 15 |
| `handover_ping_pong` | 1.0000 | 1.0000 | 1.0000 | 15 |
| `prb_congestion` | 1.0000 | 1.0000 | 1.0000 | 15 |
| `night_energy_saving` | 1.0000 | 1.0000 | 1.0000 | 15 |

> **Note:** This benchmark measures the deterministic offline synthetic 5G NR cluster.
> Official Zindi / ITU competition entries require running the mandated `Qwen3.6-35B-A3B`
> model against the live Giulia simulator API and verifying logs with `trace_contract.py`.
