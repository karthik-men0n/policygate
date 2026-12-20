"""Offline replay of the gate over baseline simulations with confusion-matrix reporting."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tau2.data_model.message import AssistantMessage, ToolCall
from tau2.data_model.simulation import Results

from policygate.config import PROJECT_ROOT
from policygate.gate import Gate
from policygate.rules import load_rules, write_tools
from policygate.state import build_state

DEFAULT_SIM_DIR = PROJECT_ROOT.parent / "tau2-bench" / "data" / "simulations"
DEFAULT_OUT = PROJECT_ROOT / "results"


def _expected(task: Any, call: ToolCall) -> bool:
    criteria = getattr(task, "evaluation_criteria", None)
    actions = (getattr(criteria, "actions", None) or []) if criteria is not None else []
    return any(action.compare_with_tool_call(call) for action in actions)


def replay_results(domain: str, path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    results = Results.load(path)
    tasks = {str(task.id): task for task in results.tasks}
    gate = Gate(load_rules(domain), mode="enforce")
    writes = write_tools(domain)
    records: list[dict[str, Any]] = []
    for simulation in results.simulations:
        task = tasks.get(str(simulation.task_id))
        if task is None:
            continue
        messages = simulation.get_messages()
        for index, message in enumerate(messages):
            if not isinstance(message, AssistantMessage) or not message.tool_calls:
                continue
            write_calls = [call for call in message.tool_calls if call.name in writes]
            if not write_calls:
                continue
            state = build_state(messages[:index], domain)
            for call in write_calls:
                outcome = gate.check(call, state)
                good = _expected(task, call)
                blocked = not outcome.allowed
                if good and blocked:
                    cell = "FP"
                elif good and not blocked:
                    cell = "TN"
                elif not good and blocked:
                    cell = "TP"
                else:
                    cell = "FN"
                records.append(
                    {
                        "domain": domain,
                        "task_id": simulation.task_id,
                        "simulation_id": simulation.id,
                        "trial": simulation.trial,
                        "tool": call.name,
                        "arguments": call.arguments,
                        "label": "good" if good else "bad",
                        "blocked": blocked,
                        "cell": cell,
                        "rule_ids": [failure.rule_id for failure in outcome.failures],
                        "reasons": [failure.reason for failure in outcome.failures],
                    }
                )
    return records


def _safe_div(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def write_reports(records: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "replay.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "domain",
                "task_id",
                "simulation_id",
                "trial",
                "tool",
                "arguments",
                "label",
                "blocked",
                "cell",
                "rule_ids",
                "reasons",
            ],
        )
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["arguments"] = repr(row["arguments"])
            row["rule_ids"] = ";".join(row["rule_ids"])
            row["reasons"] = " | ".join(row["reasons"])
            writer.writerow(row)

    cells: dict[str, Counter[str]] = defaultdict(Counter)
    rule_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        cells[record["domain"]][record["cell"]] += 1
        for rule_id in record["rule_ids"]:
            rule_counts[record["domain"]][rule_id] += 1
    lines = [
        "# Offline gate replay on baseline simulations",
        "",
        "| Domain | TP | FP | FN | TN | Precision | Recall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for domain in ("retail", "airline"):
        c = cells[domain]
        tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        lines.append(f"| {domain} | {tp} | {fp} | {fn} | {tn} | {precision:.3f} | {recall:.3f} |")
    lines.extend(["", "## Top failing rule ids", ""])
    for domain in ("retail", "airline"):
        lines.append(f"### {domain}")
        lines.append("")
        if not rule_counts[domain]:
            lines.append("No write calls were replayed.")
        else:
            lines.extend(["| Rule | Failed calls |", "|---|---:|"])
            for rule_id, count in rule_counts[domain].most_common(10):
                lines.append(f"| {rule_id} | {count} |")
        lines.append("")
    (out_dir / "replay.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_SIM_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    records = replay_results("retail", args.results_dir / "pg_base_retail" / "results.json")
    records += replay_results("airline", args.results_dir / "pg_base_airline" / "results.json")
    write_reports(records, args.out_dir)
    print(f"wrote {args.out_dir / 'replay.md'} and replay.csv ({len(records)} write calls)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
