from __future__ import annotations

import random

import numpy as np
from tau2.data_model.message import ToolCall

from policygate import dsl
from policygate.gate import Gate
from policygate.models import ConversationState, Rule, RuleSet
from policygate.rules import load_rules


def test_all_failures_are_collected():
    gate = Gate(load_rules("retail"), mode="enforce")
    state = ConversationState(domain="retail")
    result = gate.check(
        ToolCall(id="1", name="cancel_pending_order", arguments={"order_id": "#W1", "reason": "because"}),
        state,
    )
    assert not result.allowed
    assert {f.rule_id for f in result.failures} >= {
        "R-AUTH",
        "R-CONFIRM-ORDER",
        "R-CANCEL-STATUS",
        "R-CANCEL-REASON",
    }


def test_shadow_mode_allows_but_keeps_failures():
    gate = Gate(load_rules("retail"), mode="shadow")
    result = gate.check(
        ToolCall(id="1", name="cancel_pending_order", arguments={"order_id": "#W1", "reason": "because"}),
        ConversationState(domain="retail"),
    )
    assert result.allowed is True
    assert result.failures


def test_check_exception_fails_closed_and_counts(monkeypatch):
    def boom(state, args, params, ctx):
        raise RuntimeError("boom")

    monkeypatch.setitem(dsl.CHECKS, "authenticated", boom)
    ruleset = RuleSet(
        domain="retail",
        policy_path="unused",
        rules=[
            Rule(
                id="R-TEST",
                applies_to=["cancel_pending_order"],
                check="authenticated",
                quote="x",
            )
        ],
    )
    gate = Gate(ruleset, mode="enforce", write_tool_names={"cancel_pending_order"})
    result = gate.check(
        ToolCall(id="1", name="cancel_pending_order", arguments={}),
        ConversationState(domain="retail"),
    )
    assert not result.allowed
    assert result.check_errors == 1
    assert result.failures[0].reason == "check error: boom"


def test_gate_p95_under_five_ms_over_1000_random_calls(retail_state):
    gate = Gate(load_rules("retail"), mode="enforce")
    rng = random.Random(7)
    tools = ["cancel_pending_order", "modify_pending_order_payment", "return_delivered_order_items", "unknown"]
    latencies = []
    for i in range(1000):
        tool = rng.choice(tools)
        call = ToolCall(
            id=str(i),
            name=tool,
            arguments={
                "order_id": rng.choice(["#W1", "#missing"]),
                "payment_method_id": rng.choice(["gc_rich", "gc_poor", "cc_original"]),
                "reason": rng.choice(["no longer needed", "other"]),
            },
        )
        latencies.append(gate.check(call, retail_state).ms)
    assert np.percentile(latencies, 95) < 5.0
