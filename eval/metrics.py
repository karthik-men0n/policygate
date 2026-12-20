"""Compute pass^k, wrong-write, false-block and latency metrics from tau2 outputs."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage
from tau2.data_model.simulation import Results

from policygate.config import PROJECT_ROOT
from policygate.ledger import read_ledger
from policygate.rules import write_tools

DEFAULT_SIM_DIR = PROJECT_ROOT.parent / "tau2-bench" / "data" / "simulations"
DEFAULT_LEDGER = PROJECT_ROOT / "runs" / "ledger.jsonl"
DEFAULT_OUT = PROJECT_ROOT / "results"
ARMS = (
    ("retail", "base", "pg_base_retail"),
    ("airline", "base", "pg_base_airline"),
    ("retail", "gated", "pg_gate_retail"),
    ("airline", "gated", "pg_gate_airline"),
)


def pass_at_k(successes: int, trials: int, k: int) -> float:
    """Unbiased pass^k for one task with c successes out of n trials."""
    if k < 1 or trials < k or successes < k:
        return 0.0
    return math.comb(successes, k) / math.comb(trials, k)


# Readable alias for callers that prefer the metric's name.
pass_k = pass_at_k


def aggregate_pass_k(rewards_by_task: dict[str, list[float]], k: int) -> float:
    if not rewards_by_task:
        return 0.0
    values = [
        pass_at_k(sum(1 for reward in rewards if reward >= 1.0), len(rewards), k)
        for rewards in rewards_by_task.values()
    ]
    return float(sum(values) / len(values))


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(values, q))


def _task_id(value: Any) -> str:
    return str(value)


def _tool_messages(messages: list[Any]) -> list[ToolMessage]:
    result: list[ToolMessage] = []
    for message in messages:
        if isinstance(message, MultiToolMessage):
            result.extend(message.tool_messages)
        elif isinstance(message, ToolMessage):
            result.append(message)
    return result


def executed_writes(simulation: Any, domain: str) -> list[ToolCall]:
    """Return write calls that actually executed successfully in one simulation."""
    writes = write_tools(domain)
    messages = simulation.get_messages()
    tools_by_id = {message.id: message for message in _tool_messages(messages)}
    executed: list[ToolCall] = []
    for message in messages:
        if not isinstance(message, AssistantMessage):
            continue
        for call in message.tool_calls or []:
            if call.name not in writes:
                continue
            response = tools_by_id.get(call.id)
            if (
                response is not None
                and response.error is False
                and response.execution_status == "executed"
            ):
                executed.append(call)
    return executed


def is_wrong_write(call: ToolCall, task: Any) -> bool:
    criteria = getattr(task, "evaluation_criteria", None)
    actions = (getattr(criteria, "actions", None) or []) if criteria is not None else []
    return not any(action.compare_with_tool_call(call) for action in actions)


def _turn_latencies(events: list[dict[str, Any]], domain: str) -> list[float]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if (
            event.get("kind") == "llm_call"
            and event.get("purpose") == "agent"
            and str(event.get("conv_id") or "").startswith(f"{domain}:")
        ):
            grouped[str(event.get("conv_id"))].append(event)
    totals: list[float] = []
    for conv_events in grouped.values():
        current = 0.0
        have_turn = False
        for event in conv_events:
            attempt = int(event.get("attempt") or 0)
            if attempt == 0 and have_turn:
                totals.append(current / 1000.0)
                current = 0.0
            current += float(event.get("latency_ms") or 0.0)
            have_turn = True
        if have_turn:
            totals.append(current / 1000.0)
    return totals


def _matches_expected(task: Any, name: str, arguments: dict[str, Any]) -> bool:
    criteria = getattr(task, "evaluation_criteria", None)
    actions = (getattr(criteria, "actions", None) or []) if criteria is not None else []
    call = ToolCall(id="ledger", name=name, arguments=arguments or {})
    return any(action.compare_with_tool_call(call) for action in actions)


def _domain_ledger(events: list[dict[str, Any]], domain: str) -> list[dict[str, Any]]:
    return [e for e in events if str(e.get("conv_id") or "").startswith(f"{domain}:")]


def _served_models(simulations: list[Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for simulation in simulations:
        for message in simulation.get_messages():
            if not isinstance(message, AssistantMessage):
                continue
            raw = message.raw_data if isinstance(message.raw_data, dict) else {}
            model = raw.get("model") or raw.get("model_name") or "unknown"
            counts[str(model)] += 1
    return counts


def is_closed_model(model: str) -> bool:
    lowered = model.lower()
    return lowered.startswith("claude-") or lowered.startswith("gpt-")


def evaluate_arm(
    domain: str,
    arm: str,
    path: Path,
    ledger_events: list[dict[str, Any]],
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "domain": domain,
        "arm": arm,
        "path": str(path),
        "available": path.exists(),
    }
    if not path.exists():
        return result
    results = Results.load(path)
    tasks = {_task_id(task.id): task for task in results.tasks}
    simulations = list(results.simulations)
    rewards_by_task: dict[str, list[float]] = defaultdict(list)
    wrong_writes = 0
    wrong_details: list[dict[str, Any]] = []
    for simulation in simulations:
        task_id = _task_id(simulation.task_id)
        task = tasks.get(task_id)
        reward = float(simulation.reward_info.reward) if simulation.reward_info else 0.0
        rewards_by_task[task_id].append(reward)
        if task is None:
            continue
        for call in executed_writes(simulation, domain):
            if is_wrong_write(call, task):
                wrong_writes += 1
                wrong_details.append(
                    {
                        "simulation_id": simulation.id,
                        "task_id": task_id,
                        "tool": call.name,
                        "arguments": call.arguments,
                    }
                )

    domain_events = _domain_ledger(ledger_events, domain) if arm == "gated" else []
    gate_events = [e for e in domain_events if e.get("kind") == "gate"]
    blocked_events = [e for e in gate_events if e.get("allowed") is False]
    false_blocks = 0
    blocked_tasks: set[str] = set()
    for event in blocked_events:
        conv_id = str(event.get("conv_id") or "")
        matching_task_ids = [tid for tid in tasks if tid in conv_id]
        if not matching_task_ids:
            continue
        task_id = max(matching_task_ids, key=len)
        blocked_tasks.add(task_id)
        if _matches_expected(tasks[task_id], str(event.get("tool")), event.get("args") or {}):
            false_blocks += 1
    recovered = sum(
        1
        for simulation in simulations
        if _task_id(simulation.task_id) in blocked_tasks
        and simulation.reward_info is not None
        and float(simulation.reward_info.reward) >= 1.0
    )
    gate_latencies = [float(e.get("ms") or 0.0) for e in gate_events]
    claims_latencies = [
        float(e.get("latency_ms") or 0.0)
        for e in domain_events
        if e.get("kind") == "claims"
    ]
    turn_latencies = _turn_latencies(domain_events, domain)
    models = _served_models(simulations)
    known_turns = sum(models.values())
    closed_turns = sum(count for model, count in models.items() if is_closed_model(model))

    result.update(
        {
            "tasks": len(tasks),
            "simulations": len(simulations),
            "trials_per_task": sorted({len(v) for v in rewards_by_task.values()}),
            "pass_1": aggregate_pass_k(rewards_by_task, 1),
            "pass_2": aggregate_pass_k(rewards_by_task, 2),
            "wrong_writes": wrong_writes,
            "wrong_writes_per_100": (100.0 * wrong_writes / len(simulations)) if simulations else 0.0,
            "wrong_write_details": wrong_details,
            "false_blocks": false_blocks,
            "recovered_blocks": recovered,
            "turn_latency_p50_s": percentile(turn_latencies, 50),
            "turn_latency_p95_s": percentile(turn_latencies, 95),
            "gate_p50_ms": percentile(gate_latencies, 50),
            "gate_p95_ms": percentile(gate_latencies, 95),
            "claims_p50_ms": percentile(claims_latencies, 50),
            "claims_p95_ms": percentile(claims_latencies, 95),
            "served_models": dict(sorted(models.items())),
            "closed_model_turns": closed_turns,
            "closed_model_turn_pct": (100.0 * closed_turns / known_turns) if known_turns else 0.0,
        }
    )
    return result


def _fmt(value: Any, digits: int = 3, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"
    return f"{value}{suffix}"


def write_summary(
    rows: list[dict[str, Any]],
    *,
    out_dir: Path,
    ledger_path: Path,
    tau2_commit: str,
    user_model: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "tau2_commit": tau2_commit,
        "user_model": user_model,
        "communicate_scorer": "substring",
        "seed": 300,
        "not_a_leaderboard_submission": True,
        "ledger": str(ledger_path),
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# PolicyGate evaluation summary",
        "",
        "| Domain | Arm | pass^1 | pass^2 | Wrong writes / 100 | False blocks | Turn p95 (s) | Gate p95 (ms) | % closed-model turns |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if not row.get("available"):
            lines.append(
                f"| {row['domain']} | {row['arm']} | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"
            )
            continue
        lines.append(
            "| {domain} | {arm} | {p1} | {p2} | {wrong} | {false_blocks} | {turn} | {gate} | {closed} |".format(
                domain=row["domain"],
                arm=row["arm"],
                p1=_fmt(row["pass_1"], 3),
                p2=_fmt(row["pass_2"], 3),
                wrong=_fmt(row["wrong_writes_per_100"], 2),
                false_blocks=row["false_blocks"],
                turn=_fmt(row["turn_latency_p95_s"], 3),
                gate=_fmt(row["gate_p95_ms"], 3),
                closed=_fmt(row["closed_model_turn_pct"], 1),
            )
            + " |"
        )
    lines.extend(
        [
            "",
            f"- τ²-bench commit: `{tau2_commit}`",
            f"- User-simulator model: `{user_model}`",
            "- Communicate scorer: `substring`; default seed 300.",
            "- This is not a leaderboard submission.",
            "- Missing result files are shown as `n/a`; no value is estimated or hand-entered.",
            "",
        ]
    )
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def tau2_commit() -> str:
    tau2_dir = PROJECT_ROOT.parent / "tau2-bench"
    try:
        return subprocess.check_output(
            ["git", "-C", str(tau2_dir), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_SIM_DIR)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--user-model", default=None)
    args = parser.parse_args(argv)
    events = read_ledger(args.ledger) if args.ledger.exists() else []
    rows = [
        evaluate_arm(domain, arm, args.results_dir / name / "results.json", events)
        for domain, arm, name in ARMS
    ]
    from policygate.config import get_settings

    settings = get_settings()
    write_summary(
        rows,
        out_dir=args.out_dir,
        ledger_path=args.ledger,
        tau2_commit=tau2_commit(),
        user_model=args.user_model or settings.user_model,
    )
    print(f"wrote {args.out_dir / 'summary.md'} and summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
