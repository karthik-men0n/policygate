from __future__ import annotations

import json
from types import SimpleNamespace

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage

from policygate import tau2_agent
from policygate.rules import load_policy, load_rules
from policygate.tau2_agent import GatedAgent


def make_agent(max_attempts: int = 3) -> GatedAgent:
    return GatedAgent(
        tools=[SimpleNamespace(name="cancel_pending_order")],
        domain_policy=load_policy("retail"),
        llm="openai/auto",
        llm_args={"temperature": 0},
        domain="retail",
        ruleset=load_rules("retail"),
        conv_id="retail:toy:abc123",
        claims_on=False,
        max_attempts=max_attempts,
    )


def assistant_tool(call_id: str, name: str = "cancel_pending_order", args: dict | None = None):
    return AssistantMessage(
        role="assistant",
        content=None,
        tool_calls=[
            ToolCall(
                id=call_id,
                name=name,
                arguments=args or {"order_id": "#W1", "reason": "too expensive"},
            )
        ],
        raw_data={"model": "test-served-model"},
        generation_time_seconds=0.1,
    )


def test_blocked_toolcall_never_returned_and_private_history_is_paired(monkeypatch, tmp_path):
    monkeypatch.setenv("PG_LEDGER", str(tmp_path / "ledger.jsonl"))
    outputs = iter(
        [
            assistant_tool("blocked_1"),
            AssistantMessage(role="assistant", content="I cannot do that under policy."),
        ]
    )
    monkeypatch.setattr(tau2_agent, "generate", lambda **kwargs: next(outputs))
    agent = make_agent()
    state = agent.get_init_state()
    returned, state = agent.generate_next_message(UserMessage(role="user", content="Cancel it"), state)
    assert not returned.tool_calls
    assert returned.content == "I cannot do that under policy."

    call_ids = [
        call.id
        for message in state.messages
        if isinstance(message, AssistantMessage)
        for call in (message.tool_calls or [])
    ]
    tool_ids = [message.id for message in state.messages if isinstance(message, ToolMessage)]
    assert call_ids == ["blocked_1"]
    assert tool_ids.count("blocked_1") == 1
    blocked_message = next(m for m in state.messages if isinstance(m, ToolMessage) and m.id == "blocked_1")
    payload = json.loads(blocked_message.content)
    assert payload["policy_block"] is True
    assert payload["tool"] == "cancel_pending_order"
    assert any(f["rule_id"] == "R-CANCEL-REASON" for f in payload["failures"])
    assert payload["instruction"].startswith("This action was NOT executed.")


def test_sibling_calls_in_blocked_proposal_are_not_executed(monkeypatch, tmp_path):
    monkeypatch.setenv("PG_LEDGER", str(tmp_path / "ledger.jsonl"))
    proposal = AssistantMessage(
        role="assistant",
        content=None,
        tool_calls=[
            ToolCall(
                id="bad",
                name="cancel_pending_order",
                arguments={"order_id": "#W1", "reason": "too expensive"},
            ),
            ToolCall(id="sibling", name="get_order_details", arguments={"order_id": "#W1"}),
        ],
        raw_data={"model": "test-served-model"},
    )
    outputs = iter([proposal, AssistantMessage(role="assistant", content="Please check first.")])
    monkeypatch.setattr(tau2_agent, "generate", lambda **kwargs: next(outputs))
    state = make_agent().get_init_state()
    _, state = make_agent().generate_next_message(UserMessage(role="user", content="Cancel"), state)
    sibling = next(m for m in state.messages if isinstance(m, ToolMessage) and m.id == "sibling")
    assert sibling.error is True
    payload = json.loads(sibling.content)
    assert payload["not_executed"] is True
    assert payload["reason"].startswith("another tool call in the same turn was blocked")


def test_fallback_after_max_attempts(monkeypatch, tmp_path):
    monkeypatch.setenv("PG_LEDGER", str(tmp_path / "ledger.jsonl"))
    counter = {"n": 0}

    def always_blocked(**kwargs):
        counter["n"] += 1
        return assistant_tool(f"blocked_{counter['n']}")

    monkeypatch.setattr(tau2_agent, "generate", always_blocked)
    agent = make_agent(max_attempts=3)
    state = agent.get_init_state()
    returned, state = agent.generate_next_message(UserMessage(role="user", content="Cancel"), state)
    assert counter["n"] == 3
    assert not returned.tool_calls
    assert returned.content.startswith("I can't complete that request.")
    assert 'Our policy says: "' in returned.content
    for i in range(1, 4):
        assert sum(isinstance(m, ToolMessage) and m.id == f"blocked_{i}" for m in state.messages) == 1


def test_shadow_mode_returns_identical_messages_to_plain_llm_agent(monkeypatch, tmp_path):
    monkeypatch.setenv("PG_GATE_MODE", "shadow")
    monkeypatch.setenv("PG_LEDGER", str(tmp_path / "ledger.jsonl"))
    proposal = assistant_tool("bad_shadow")
    monkeypatch.setattr(tau2_agent, "generate", lambda **kwargs: proposal.model_copy(deep=True))
    from tau2.agent import llm_agent as llm_agent_module

    monkeypatch.setattr(llm_agent_module, "generate", lambda **kwargs: proposal.model_copy(deep=True))
    tools = [SimpleNamespace(name="cancel_pending_order")]
    policy = load_policy("retail")
    gated = make_agent()
    plain = LLMAgent(tools=tools, domain_policy=policy, llm="openai/auto", llm_args={"temperature": 0})
    gated_state = gated.get_init_state()
    plain_state = plain.get_init_state()
    incoming = UserMessage(role="user", content="Cancel #W1 because it is too expensive")
    gated_out, gated_state = gated.generate_next_message(incoming.model_copy(deep=True), gated_state)
    plain_out, plain_state = plain.generate_next_message(incoming.model_copy(deep=True), plain_state)
    assert gated_out.model_dump() == plain_out.model_dump()
    assert [m.model_dump() for m in gated_state.messages] == [m.model_dump() for m in plain_state.messages]
