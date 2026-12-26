# ran-agent-kit

Deterministic, offline-testable 3GPP / O-RAN multi-agent starter kit for 5G NR radio access network (RAN) root-cause diagnosis, safe parameter optimization, and energy saving.

Built with **zero external runtime dependencies** (Python 3.11+ standard library only) and licensed under **MIT**.

> **Honest Scope Notice (`Zero-Naivety`):** This kit provides a modular offline simulator, 3-agent architecture, SLA safety guardrails, audit-trace formatter, and evaluation harness. It is **not** by itself a ready-to-upload competition submission for the Zindi / ITU **AI Agents for RAN Challenge**. Official submissions require running the mandated **`Qwen3.6-35B-A3B`** base model against the live **Giulia** simulator API and validating complete conversation traces with the organizer's `trace_contract.py`.

## Architecture

```text
Episode Telemetry (16 baseline steps + current snapshot)
   │
   ▼
1. TelemetryAnomalyAgent
   - Per-cell EWMA & z-score anomaly detection across 11 radio KPIs
   - Neighbor Pearson correlation matrix (PRB DL & active UEs spillover)
   - ANR direct & 2-hop PCI conflict detection
   - Off-peak carrier sleep eligibility check
   │
   ▼
2. RootCauseDiagnosticAgent
   - Causal 3GPP rule graph covering 6 fault/optimization categories + normal
   - Optional LLMReasoner protocol hook (OpenAICompatibleLLMReasoner included
     for future Qwen3.6-35B-A3B integration; zero HTTP calls in offline mode)
   │
   ▼
3. SafeActionPolicyAgent
   - Minimal closed-loop parameter changes (pci, restart_cell, ul_notch,
     ttt_ms, cio_db, tx_power_dbm, carrier_sleep)
   - Strict SLA guardrails blocking daytime/overloaded carrier sleep, low-RSRP
     power drops, invalid 3GPP TTT values, excessive CIO/TX steps, colliding
     PCI assignments, and restarting healthy active cells
   │
   ▼
Trace Adapter & Offline Eval Harness
   - Structured JSONL tool/reasoning audit logs
   - JSON + Markdown benchmark report (Macro-F1, energy saving, SLA, latency)
```

## Covered 5G NR Scenarios

| Scenario | Typical KPI Signature | Safe Agent Action |
|---|---|---|
| `pci_collision` | Duplicate neighbor PCI, SINR drop, HOFR & DCR spike | `reassign_pci` (collision-free 2-hop search) |
| `sleeping_cell` | Active RF power draw, 0–1 UEs, collapsed RRC SSR, neighbor spillover | `restart_cell` (graceful RF reset) |
| `ul_interference` | Elevated `ul_interference_dbm`, high UL PRB, SINR drop | `adjust_ul_scheduler_notch` (12 dB) |
| `handover_ping_pong` | Short `ttt_ms` (40 ms), skewed `cio_db`, high ping-pong ratio & HOFR | `adjust_ttt` (valid 3GPP TS 38.331 value) |
| `prb_congestion` | High active UEs, DL/UL PRB saturation, RSRQ & RRC drop | `adjust_cio` (bounded offload step) |
| `night_energy_saving` | Off-peak night hour, low PRB & UEs, healthy active neighbors | `enable_carrier_sleep` (capped to 1 cell/step) |
| `normal` | Nominal KPI variation within SLA bounds | `no_action` |

## Repository Layout

```text
ran-agent-kit/
├── LICENSE                      # MIT License
├── pyproject.toml               # PEP 621 package metadata (0 runtime deps)
├── README.md                    # English documentation
├── SUBMISSION_GUIDE_SK.md       # Slovak submission guide for Zindi / ITU
├── ran_kit/
│   ├── __init__.py
│   ├── __main__.py
│   ├── schema.py                # Typed 3GPP / O-RAN KPI, config & SLA dataclasses
│   ├── simulator.py             # Deterministic 7-cell 5G NR simulator
│   ├── agents.py                # 3-agent pipeline + pluggable LLM client
│   ├── trace_adapter.py         # Audit trace JSONL serializer
│   └── eval_harness.py          # Offline benchmark & report generator
├── tests/
│   ├── test_schema.py           # 7 unit tests
│   ├── test_simulator.py        # 14 unit tests
│   ├── test_agents.py           # 18 unit tests
│   └── test_eval_harness.py     # 3 unit tests (42 total)
└── reports/
    ├── benchmark_report.json
    ├── benchmark_report.md
    └── sample_traces.jsonl
```

## Quick Start

Run the full unit test suite (requires `pytest`):

```bash
PYTHONPATH=. pytest -v
```

Run the deterministic offline benchmark (no external packages needed):

```bash
python -m ran_kit.eval_harness --episodes-per-scenario 15 --seed 42 --output-dir reports
```

Or install in editable mode:

```bash
pip install -e ".[dev]"
ran-agent-eval --episodes-per-scenario 15 --seed 42 --output-dir reports
```

## Latest Offline Benchmark Results (`seed=42`, 105 episodes)

- **7-class Accuracy:** `100.00%` (clean synthetic baseline; evaluate on live unseen scenarios for generalization)
- **Macro-F1 (6 fault/opt categories):** `1.0000`
- **Macro-F1 (all 7 classes):** `1.0000`
- **Cluster energy saving (night scenario):** `15.46%` (1 cell put into carrier sleep across 7-cell cluster)
- **Cluster energy saving (overall):** `2.37%`
- **New SLA violation rate:** `0.00%`
- **SLA-breaching episodes (before -> after):** `75 -> 15` (all `pci_collision`, `sleeping_cell`, `ul_interference`, and `handover_ping_pong` episodes cleared in 1 step; `15` `prb_congestion` episodes intentionally remain partially loaded after one bounded `-2.0 dB` CIO step)
- **Simulation efficiency:** mean `1.00` sim call, `3.00` tool calls per episode
- **Decision latency:** mean `9.682 ms`, p95 `13.172 ms`
- **Unit tests:** `42 passed` (`EXIT=0`)

## Plugging In `Qwen3.6-35B-A3B` (OpenAI-Compatible Endpoint)

```python
from ran_kit.agents import OpenAICompatibleLLMReasoner, RANMultiAgentOrchestrator

llm = OpenAICompatibleLLMReasoner(
    base_url="http://localhost:8000/v1",  # e.g., local vLLM / llama.cpp / Ollama
    model_id="Qwen/Qwen3.6-35B-A3B",
)
orchestrator = RANMultiAgentOrchestrator(llm_reasoner=llm)
```

For live competition runs, wrap your **Giulia** simulator API tool functions around `TelemetryAnomalyAgent`, `RootCauseDiagnosticAgent`, and `SafeActionPolicyAgent`, record full `Qwen3.6-35B-A3B` reasoning + tool calls, and validate output files using the official `trace_contract.py` script.

## License

MIT License — see [LICENSE](LICENSE).
