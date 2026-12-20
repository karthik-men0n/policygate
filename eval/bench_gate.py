"""Microbenchmark the pure Python gate on both domains (no network, no ledger)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from tau2.data_model.message import ToolCall

from policygate.config import PROJECT_ROOT
from policygate.gate import Gate
from policygate.models import ConversationState
from policygate.rules import load_rules, write_tools


def _retail_state() -> ConversationState:
    state = ConversationState(domain="retail", auth_user_id="sara")
    state.users["sara"] = {
        "user_id": "sara",
        "payment_methods": {
            "cc_original": {"source": "credit_card", "id": "cc_original"},
            "cc_other": {"source": "credit_card", "id": "cc_other"},
            "gc_rich": {"source": "gift_card", "id": "gc_rich", "balance": 500.0},
            "gc_poor": {"source": "gift_card", "id": "gc_poor", "balance": 5.0},
        },
    }
    state.orders["#W1"] = {
        "order_id": "#W1",
        "user_id": "sara",
        "status": "pending",
        "items": [{"item_id": "old_a", "product_id": "P1", "price": 50.0}],
        "payment_history": [
            {"transaction_type": "payment", "amount": 50.0, "payment_method_id": "cc_original"}
        ],
    }
    state.products["P1"] = {
        "product_id": "P1",
        "variants": {"new_ok": {"item_id": "new_ok", "available": True, "price": 75.0}},
    }
    state.variant_product.update({"old_a": "P1", "new_ok": "P1"})
    return state


def _airline_state() -> ConversationState:
    state = ConversationState(domain="airline", auth_user_id="U1")
    state.users["U1"] = {
        "user_id": "U1",
        "membership": "regular",
        "payment_methods": {
            "cc1": {"source": "credit_card", "id": "cc1"},
            "gc1": {"source": "gift_card", "id": "gc1", "amount": 500},
            "cert1": {"source": "certificate", "id": "cert1", "amount": 200},
        },
    }
    state.reservations["R1"] = {
        "reservation_id": "R1",
        "user_id": "U1",
        "origin": "SFO",
        "destination": "JFK",
        "flight_type": "one_way",
        "cabin": "economy",
        "flights": [
            {"flight_number": "HAT001", "date": "2024-05-20", "origin": "SFO", "destination": "JFK"}
        ],
        "passengers": [{"first_name": "A"}, {"first_name": "B"}],
        "created_at": "2024-05-15T10:00:00",
        "total_baggages": 2,
        "nonfree_baggages": 0,
        "insurance": "no",
    }
    state.last_reservation_id = "R1"
    state.flight_info["HAT001"] = {"origin": "SFO", "destination": "JFK"}
    return state


def benchmark(calls_per_domain: int = 1000, seed: int = 7) -> dict[str, Any]:
    rng = random.Random(seed)
    rows = []
    for domain, state in (("retail", _retail_state()), ("airline", _airline_state())):
        gate = Gate(load_rules(domain), mode="enforce")
        tools = sorted(write_tools(domain))
        latencies = []
        errors = 0
        for index in range(calls_per_domain):
            tool = rng.choice(tools)
            args = {
                "order_id": rng.choice(["#W1", "#missing"]),
                "user_id": rng.choice(["sara", "U1", "other"]),
                "reason": rng.choice(["no longer needed", "other"]),
                "payment_method_id": rng.choice(["cc_other", "gc_rich", "gc_poor", "missing"]),
                "reservation_id": rng.choice(["R1", "missing"]),
                "amount": rng.choice([100, 200, 150]),
                "cabin": rng.choice(["economy", "business"]),
            }
            result = gate.check(ToolCall(id=str(index), name=tool, arguments=args), state)
            latencies.append(result.ms)
            errors += result.check_errors
        rows.append(
            {
                "domain": domain,
                "calls": calls_per_domain,
                "p50_ms": float(np.percentile(latencies, 50)),
                "p95_ms": float(np.percentile(latencies, 95)),
                "p99_ms": float(np.percentile(latencies, 99)),
                "max_ms": float(max(latencies)),
                "check_errors": errors,
            }
        )
    return {"rows": rows}


def render(payload: dict[str, Any]) -> str:
    lines = [
        "# Offline gate latency",
        "",
        "Pure `Gate.check` timings on representative in-memory states; no network or ledger I/O.",
        "",
        "| Domain | Calls | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Check errors |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["rows"]:
        lines.append(
            f"| {row['domain']} | {row['calls']} | {row['p50_ms']:.4f} | {row['p95_ms']:.4f} | "
            f"{row['p99_ms']:.4f} | {row['max_ms']:.4f} | {row['check_errors']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args(argv)
    payload = benchmark()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "gate_latency.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "gate_latency.md").write_text(render(payload), encoding="utf-8")
    print(f"wrote {args.out_dir / 'gate_latency.md'}")
    return 0 if all(row["p95_ms"] < 5.0 and row["check_errors"] == 0 for row in payload["rows"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
