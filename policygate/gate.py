"""Rule evaluation with fail-closed error handling and shadow mode."""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Any

from policygate import config, dsl
from policygate.models import Failure, GateResult, Rule, RuleOutcome, RuleSet
from policygate.rules import write_tools


class Gate:
    def __init__(
        self,
        ruleset: RuleSet,
        mode: str | None = None,
        write_tool_names: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.ruleset = ruleset
        selected = mode or os.getenv("PG_GATE_MODE", config.settings.gate_mode)
        if selected not in {"enforce", "shadow"}:
            raise ValueError("gate mode must be 'enforce' or 'shadow'")
        self.mode = selected
        self.write_tools = frozenset(
            write_tool_names if write_tool_names is not None else write_tools(ruleset.domain)
        )
        self.now: datetime | None = (
            datetime.fromisoformat(ruleset.now) if ruleset.now is not None else None
        )

    def applicable(self, tool_name: str) -> list[Rule]:
        rules: list[Rule] = []
        for rule in self.ruleset.rules:
            if rule.applies_to == "*write*":
                if tool_name in self.write_tools:
                    rules.append(rule)
            elif tool_name in rule.applies_to:
                rules.append(rule)
        return rules

    def check_detailed(self, call: Any, state: Any) -> tuple[GateResult, list[RuleOutcome]]:
        started = time.perf_counter()
        args = getattr(call, "arguments", None) or {}
        tool = str(call.name)
        ctx = dsl.Ctx(domain=self.ruleset.domain, now=self.now)  # type: ignore[arg-type]
        failures: list[Failure] = []
        outcomes: list[RuleOutcome] = []
        check_errors = 0

        for rule in self.applicable(tool):
            fn = dsl.CHECKS[rule.check]
            try:
                outcome = fn(state, args, rule.params, ctx)
                if outcome.passed:
                    outcomes.append(
                        RuleOutcome(rule_id=rule.id, passed=True, quote=rule.quote)
                    )
                else:
                    failures.append(
                        Failure(
                            rule_id=rule.id,
                            quote=rule.quote,
                            reason=outcome.reason,
                            missing_lookup=outcome.missing_lookup,
                        )
                    )
                    outcomes.append(
                        RuleOutcome(
                            rule_id=rule.id,
                            passed=False,
                            quote=rule.quote,
                            reason=outcome.reason,
                            missing_lookup=outcome.missing_lookup,
                        )
                    )
            except Exception as exc:  # fail closed
                check_errors += 1
                reason = f"check error: {exc}"
                failures.append(
                    Failure(rule_id=rule.id, quote=rule.quote, reason=reason)
                )
                outcomes.append(
                    RuleOutcome(
                        rule_id=rule.id,
                        passed=False,
                        quote=rule.quote,
                        reason=reason,
                        check_error=True,
                    )
                )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        allowed = not failures
        if self.mode == "shadow":
            allowed = True
        result = GateResult(
            allowed=allowed,
            tool=tool,
            failures=failures,
            check_errors=check_errors,
            ms=elapsed_ms,
        )
        return result, outcomes

    def check(self, call: Any, state: Any) -> GateResult:
        result, _ = self.check_detailed(call, state)
        return result
