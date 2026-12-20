"""A tau2 LLMAgent subclass that checks every proposed write before releasing it."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    SystemMessage,
    ToolMessage,
)
from tau2.utils.llm_utils import generate

from policygate import config
from policygate.claims import ClaimsChecker
from policygate.gate import Gate
from policygate.ledger import ledger
from policygate.llm import LLMJSONError
from policygate.models import GateResult, RuleSet
from policygate.rules import load_rules
from policygate.state import build_state

BLOCK_INSTRUCTION = (
    "This action was NOT executed. Resolve the reasons first (do the missing lookup, "
    "or list the details and get an explicit yes), or tell the user it cannot be done "
    "and quote the policy. Do not repeat the identical call unless the reasons are resolved."
)
SIBLING_BLOCK = json.dumps(
    {
        "not_executed": True,
        "reason": "another tool call in the same turn was blocked; make one tool call at a time",
    },
    separators=(",", ":"),
)


def block_json(result: GateResult) -> str:
    """Serialize a blocked gate result as the single-line tool response seen by the agent."""
    payload = {
        "policy_block": True,
        "tool": result.tool,
        "failures": [failure.model_dump(exclude_none=True) for failure in result.failures],
        "instruction": BLOCK_INSTRUCTION,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def fallback_text(result: GateResult) -> str:
    """Final safe response after every proposal is blocked."""
    if result.failures:
        first = result.failures[0]
        return f'I can\'t complete that request. {first.reason}. Our policy says: "{first.quote}".'
    return "I can't complete that request because it could not be verified against policy."


class GatedAgent(LLMAgent):
    def __init__(
        self,
        tools,
        domain_policy,
        llm,
        llm_args=None,
        *,
        domain: str,
        ruleset: RuleSet,
        conv_id: str,
        claims_on: bool = False,
        max_attempts: int = 3,
    ):
        super().__init__(
            tools=tools,
            domain_policy=domain_policy,
            llm=llm,
            llm_args=llm_args,
        )
        self.domain = domain
        self.ruleset = ruleset
        self.conv_id = conv_id
        self.gate = Gate(ruleset)
        self.write_tools = self.gate.write_tools
        self.claims_on = claims_on
        self.max_attempts = max(1, int(max_attempts))
        self.claims_checker = ClaimsChecker(domain_policy, conv_id=conv_id) if claims_on else None
        # Optional UI observers. They are never persisted and do not affect gate decisions.
        self.llm_callback = None
        self.gate_callback = None
        self.claims_callback = None

    def _add_incoming(self, message: Any, state: Any) -> None:
        if isinstance(message, MultiToolMessage):
            state.messages.extend(message.tool_messages)
        else:
            state.messages.append(message)

    def _log_agent_call(self, proposal: AssistantMessage, *, attempt: int, purpose: str = "agent") -> None:
        raw = proposal.raw_data or {}
        usage = proposal.usage if isinstance(proposal.usage, dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        served_model = raw.get("model") if isinstance(raw, dict) else None
        latency_ms = 1000.0 * (proposal.generation_time_seconds or 0.0)
        ledger(
            "llm_call",
            conv_id=self.conv_id,
            purpose=purpose,
            served_model=served_model,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            attempt=attempt,
        )
        if self.llm_callback is not None:
            self.llm_callback(
                {
                    "type": "llm_call",
                    "purpose": purpose,
                    "served_model": served_model,
                    "latency_ms": round(latency_ms, 3),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                }
            )

    def claims_rewrite_if_needed(
        self, proposal: AssistantMessage, state: Any, attempt: int = 0
    ) -> AssistantMessage:
        if self.claims_checker is None or not proposal.content:
            return proposal
        try:
            audit = self.claims_checker.audit(proposal.content, state.messages)
            if self.claims_callback is not None:
                self.claims_callback(
                    {
                        "type": "llm_call",
                        "purpose": "claims",
                        "served_model": audit.served_model,
                        "latency_ms": round(audit.latency_ms, 3),
                        "prompt_tokens": audit.prompt_tokens,
                        "completion_tokens": audit.completion_tokens,
                    }
                )
                self.claims_callback(
                    {
                        "type": "claims",
                        "supported": audit.supported,
                        "unsupported": audit.unsupported,
                        "latency_ms": round(audit.latency_ms, 3),
                    }
                )
        except LLMJSONError as exc:
            ledger("claims_error", conv_id=self.conv_id, message=str(exc))
            return proposal
        except Exception as exc:
            ledger("claims_error", conv_id=self.conv_id, message=str(exc))
            return proposal
        if not audit.needs_rewrite:
            return proposal

        unsupported_text = "; ".join(item["text"] for item in audit.unsupported)
        note = (
            "Your draft made claims not supported by tool results or the policy: "
            f"{unsupported_text}. Rewrite the message stating only supported facts, or say you need to check first."
        )
        # The note exists only for this regeneration and is never persisted to state.messages.
        transient = state.system_messages + state.messages + [proposal, SystemMessage(role="system", content=note)]
        rewritten = generate(
            model=self.llm,
            tools=self.tools,
            messages=transient,
            call_name="agent_response",
            **self.llm_args,
        )
        self._log_agent_call(rewritten, attempt=attempt, purpose="claims_rewrite")
        try:
            second = self.claims_checker.audit(rewritten.content or "", state.messages)
            if self.claims_callback is not None:
                self.claims_callback(
                    {
                        "type": "llm_call",
                        "purpose": "claims",
                        "served_model": second.served_model,
                        "latency_ms": round(second.latency_ms, 3),
                        "prompt_tokens": second.prompt_tokens,
                        "completion_tokens": second.completion_tokens,
                    }
                )
                self.claims_callback(
                    {
                        "type": "claims",
                        "supported": second.supported,
                        "unsupported": second.unsupported,
                        "latency_ms": round(second.latency_ms, 3),
                    }
                )
            if second.unsupported:
                ledger(
                    "claims_unresolved",
                    conv_id=self.conv_id,
                    unsupported=second.unsupported,
                )
        except Exception as exc:
            ledger("claims_error", conv_id=self.conv_id, message=str(exc))
        return rewritten

    def generate_next_message(self, message, state):
        self._add_incoming(message, state)
        last_block: GateResult | None = None
        for attempt in range(self.max_attempts):
            proposal = generate(
                model=self.llm,
                tools=self.tools,
                messages=state.system_messages + state.messages,
                call_name="agent_response",
                **self.llm_args,
            )
            self._log_agent_call(proposal, attempt=attempt)
            if proposal.tool_calls:
                st = build_state(state.messages, self.domain)
                results: dict[str, GateResult] = {}
                for call in proposal.tool_calls:
                    if call.name not in self.write_tools:
                        continue
                    outcomes = None
                    if self.gate_callback is not None:
                        result, outcomes = self.gate.check_detailed(call, st)
                    else:
                        result = self.gate.check(call, st)
                    results[call.id] = result
                    ledger(
                        "gate",
                        conv_id=self.conv_id,
                        args=call.arguments,
                        **result.model_dump(),
                    )
                    if self.gate_callback is not None:
                        self.gate_callback(
                            {
                                "type": "gate",
                                "tool": call.name,
                                "args": call.arguments,
                                "allowed": result.allowed,
                                "ms": round(result.ms, 4),
                                "rules": [
                                    outcome.model_dump(exclude_none=True)
                                    for outcome in (outcomes or [])
                                ],
                            }
                        )
                blocked = [cid for cid, result in results.items() if not result.allowed]
                if blocked:
                    last_block = results[blocked[0]]
                    state.messages.append(proposal)  # private history only
                    for call in proposal.tool_calls:
                        if call.id in blocked:
                            content = block_json(results[call.id])
                        elif call.id in results:
                            content = SIBLING_BLOCK
                        else:
                            content = SIBLING_BLOCK
                        state.messages.append(
                            ToolMessage(
                                id=call.id,
                                role="tool",
                                content=content,
                                requestor="assistant",
                                error=True,
                            )
                        )
                    continue
            elif proposal.content and self.claims_on:
                proposal = self.claims_rewrite_if_needed(proposal, state, attempt=attempt)
            state.messages.append(proposal)
            return proposal, state

        fallback = AssistantMessage(
            role="assistant",
            content=fallback_text(last_block or GateResult(allowed=False, tool="unknown", ms=0.0)),
        )
        state.messages.append(fallback)
        return fallback, state


def create_gated_agent(tools, domain_policy, **kwargs):
    """Registry factory compatible with tau2's ``(tools, domain_policy, **kwargs)`` call."""
    names = {getattr(tool, "name", None) for tool in tools}
    if "cancel_pending_order" in names:
        domain = "retail"
    elif "book_reservation" in names:
        domain = "airline"
    else:
        raise ValueError("cannot infer a gated domain from the supplied tools")
    task = kwargs.get("task")
    if task is not None and getattr(task, "id", None) is not None:
        conv_id = f"{domain}:{task.id}:{uuid4().hex[:6]}"
    else:
        conv_id = str(uuid4())
    settings = config.get_settings()
    ruleset = load_rules(domain)
    return GatedAgent(
        tools=tools,
        domain_policy=domain_policy,
        llm=kwargs["llm"],
        llm_args=kwargs.get("llm_args") or {},
        domain=domain,
        ruleset=ruleset,
        conv_id=conv_id,
        claims_on=settings.claims_on,
        max_attempts=settings.max_attempts,
    )
