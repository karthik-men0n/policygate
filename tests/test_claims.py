from __future__ import annotations

from policygate.claims import (
    Claim,
    ClaimsAudit,
    ClaimsResponse,
    SYSTEM_PROMPT,
    is_claim_supported,
    tool_text,
)
from policygate.llm import LLMResult


def test_claim_evidence_must_appear_and_include_all_numbers():
    policy = "A refund is $812.02 and takes 5-7 business days."
    supported = Claim(
        text="The refund is $812.02 and takes 5 days.",
        type="amount",
        evidence="A refund is $812.02 and takes 5-7 business days.",
        source="policy",
    )
    assert is_claim_supported(supported, "", policy)
    missing_number = supported.model_copy(update={"text": "The refund is $900.00 and takes 5 days."})
    assert not is_claim_supported(missing_number, "", policy)
    wrong_source = supported.model_copy(update={"source": "tool"})
    assert not is_claim_supported(wrong_source, "unrelated", policy)
    no_evidence = supported.model_copy(update={"evidence": ""})
    assert not is_claim_supported(no_evidence, "", policy)


def test_claim_system_prompt_matches_spec():
    assert SYSTEM_PROMPT == (
        'You audit one message that a customer-service agent is about to send. List every factual claim '
        'in it about money amounts, refunds, timelines, eligibility, policy rules, or promises of future '
        'action. For each claim, copy into "evidence" an exact span from TOOL RESULTS or POLICY that '
        'supports it, and set "source" to "tool" or "policy". If nothing supports the claim, set '
        '"evidence" to "". Do not judge tone or helpfulness. Return only JSON: '
        '{"claims":[{"text":"...","type":"amount|timeline|eligibility|policy|promise",'
        '"evidence":"...","source":"tool|policy"}]}'
    )


def test_rewrite_trigger_types():
    assert ClaimsAudit(supported=0, unsupported=[{"text": "x", "type": "amount"}], latency_ms=1).needs_rewrite
    assert not ClaimsAudit(supported=0, unsupported=[{"text": "x", "type": "timeline"}], latency_ms=1).needs_rewrite


def test_tool_text_skips_errors_and_keeps_newest_last():
    messages = [
        type("M", (), {"role": "tool", "error": False, "content": "old"})(),
        type("M", (), {"role": "tool", "error": True, "content": "bad"})(),
        type("M", (), {"role": "tool", "error": False, "content": "new"})(),
    ]
    assert tool_text(messages) == "old\n\nnew"
    assert tool_text(messages, limit=3) == "new"
