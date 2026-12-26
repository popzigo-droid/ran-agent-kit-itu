"""Trace serialization helpers for reproducible audit logs.

NOTE: Official competition submissions on Zindi require traces produced by the
mandated Qwen3.6-35B-A3B model against the Giulia API. This helper formats
offline deterministic traces cleanly without spoofing an LLM run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from ran_kit.schema import AgentRunResult


def format_trace_record(result: AgentRunResult, model_id: str = "deterministic-offline-v1") -> dict[str, Any]:
    """Convert an AgentRunResult into a structured audit record."""
    messages: list[dict[str, Any]] = []
    for event in result.traces:
        messages.append(
            {
                "role": "assistant",
                "agent": event.agent,
                "step": event.step,
                "content": event.content,
                "tool_call": {
                    "name": event.tool_name,
                    "arguments": event.tool_args,
                }
                if event.tool_name
                else None,
            }
        )
        if event.tool_name is not None:
            messages.append(
                {
                    "role": "tool",
                    "name": event.tool_name,
                    "content": json.dumps(event.tool_response or {}, sort_keys=True),
                }
            )

    return {
        "episode_id": result.episode_id,
        "model_id": model_id,
        "predicted_category": result.predicted_category.value,
        "primary_cell_id": result.primary_cell_id,
        "sim_calls": result.sim_calls,
        "tool_calls": result.tool_calls,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "latency_ms": round(result.latency_ms, 4),
        "messages": messages,
    }


def export_traces_jsonl(
    results: Iterable[AgentRunResult],
    output_path: str | Path,
    model_id: str = "deterministic-offline-v1",
) -> Path:
    """Write structured conversation/tool traces to a UTF-8 JSONL file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for res in results:
            fh.write(json.dumps(format_trace_record(res, model_id=model_id), sort_keys=True) + "\n")
    return path
