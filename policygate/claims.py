"""Optional model-assisted audit of factual claims in agent drafts (demo stretch goal)."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from policygate.ledger import ledger
from policygate.llm import LLMJSONError, chat_json

SYSTEM_PROMPT = (
    'You audit one message that a customer-service agent is about to send. List every factual claim '
    'in it about money amounts, refunds, timelines, eligibility, policy rules, or promises of future '
    'action. For each claim, copy into "evidence" an exact span from TOOL RESULTS or POLICY that '
    'supports it, and set "source" to "tool" or "policy". If nothing supports the claim, set '
    '"evidence" to "". Do not judge tone or helpfulness. Return only JSON: '
    '{"claims":[{"text":"...","type":"amount|timeline|eligibility|policy|promise",'
    '"evidence":"...","source":"tool|policy"}]}'
)

REWRITE_TYPES = {"amount", "eligibility", "policy", "promise"}


class Claim(BaseModel):
    text: str
    type: Literal["amount", "timeline", "eligibility", "policy", "promise"]
    evidence: str = ""
    source: Literal["tool", "policy"] | None = None


class ClaimsResponse(BaseModel):
    claims: list[Claim] = Field(default_factory=list)


class ClaimsAudit(BaseModel):
    supported: int
    unsupported: list[dict[str, str]]
    latency_ms: float
    claims: list[Claim] = Field(default_factory=list)
    served_model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def needs_rewrite(self) -> bool:
        return any(item.get("type") in REWRITE_TYPES for item in self.unsupported)


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    return {match.replace(",", "").lstrip("0") or "0" for match in _NUMBER_RE.findall(text)}


def tool_text(messages: list[Any], limit: int = 12_000) -> str:
    """Return non-error tool contents, newest last, truncated to the last ``limit`` chars."""
    chunks: list[str] = []
    for message in messages:
        if hasattr(message, "tool_messages"):
            tool_messages = list(message.tool_messages)
        else:
            tool_messages = [message]
        for tool_message in tool_messages:
            if getattr(tool_message, "role", None) != "tool":
                continue
            if getattr(tool_message, "error", False):
                continue
            content = getattr(tool_message, "content", None)
            if content:
                chunks.append(str(content))
    joined = "\n\n".join(chunks)
    return joined[-limit:]


def is_claim_supported(claim: Claim, tool_results: str, policy: str) -> bool:
    if not claim.evidence.strip() or claim.source not in {"tool", "policy"}:
        return False
    source_text = tool_results if claim.source == "tool" else policy
    if _norm(claim.evidence) not in _norm(source_text):
        return False
    claim_numbers = _numbers(claim.text)
    evidence_numbers = _numbers(claim.evidence)
    return claim_numbers.issubset(evidence_numbers)


class ClaimsChecker:
    def __init__(self, policy: str, *, conv_id: str | None = None) -> None:
        self.policy = policy
        self.conv_id = conv_id

    def audit(self, draft: str, messages: list[Any]) -> ClaimsAudit:
        results = tool_text(messages)
        user_message = (
            f"MESSAGE:\n<<<{draft}>>>\n\n"
            f"TOOL RESULTS:\n<<<{results}>>>\n\n"
            f"POLICY:\n<<<{self.policy}>>>"
        )
        response, result = chat_json(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            ClaimsResponse,
            effort="low",
            max_tokens=400,
            purpose="claims",
            conv_id=self.conv_id,
        )
        supported = 0
        unsupported: list[dict[str, str]] = []
        for claim in response.claims:
            if is_claim_supported(claim, results, self.policy):
                supported += 1
            else:
                unsupported.append({"text": claim.text, "type": claim.type})
        audit = ClaimsAudit(
            supported=supported,
            unsupported=unsupported,
            latency_ms=result.latency_ms,
            claims=response.claims,
            served_model=result.served_model,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        )
        ledger(
            "claims",
            conv_id=self.conv_id,
            supported=supported,
            unsupported=unsupported,
            latency_ms=round(result.latency_ms, 3),
            served_model=result.served_model,
        )
        return audit


__all__ = [
    "SYSTEM_PROMPT",
    "Claim",
    "ClaimsResponse",
    "ClaimsAudit",
    "ClaimsChecker",
    "LLMJSONError",
    "is_claim_supported",
    "tool_text",
]
