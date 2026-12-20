"""Load, verify and cache reference rule sets and domain write-tool sets."""

from __future__ import annotations

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import yaml

from policygate import dsl
from policygate.config import PROJECT_ROOT
from policygate.models import RuleSet
from policygate.state import AIRLINE_WRITES, RETAIL_WRITES

RULES_DIR = PROJECT_ROOT / "rules"


class RuleQuoteError(ValueError):
    """A rule quote is not an exact (whitespace-normalised) policy substring."""


class UnknownCheckError(ValueError):
    """A rule references a check that is not in the DSL registry."""


def _collapse(text: str) -> str:
    return " ".join(str(text).split())


def resolve_policy_path(rule_path: Path, configured: str) -> Path:
    """Resolve the policy path in a rule file against the project, with a TAU2_ROOT override."""
    configured_path = Path(configured)
    if configured_path.is_absolute():
        return configured_path
    tau2_root = os.getenv("TAU2_ROOT")
    if tau2_root and "domains/" in configured.replace("\\", "/"):
        suffix = configured.replace("\\", "/").split("domains/", 1)[1]
        return Path(tau2_root) / "data" / "tau2" / "domains" / suffix
    candidate = (PROJECT_ROOT / configured_path).resolve()
    if candidate.exists():
        return candidate
    return (rule_path.parent.parent / configured_path).resolve()


def load_policy(domain: str) -> str:
    rule_path = RULES_DIR / f"{domain}.yaml"
    raw = yaml.safe_load(rule_path.read_text(encoding="utf-8"))
    path = resolve_policy_path(rule_path, raw["policy_path"])
    return path.read_text(encoding="utf-8")


def _validate_quotes(ruleset: RuleSet, policy: str) -> None:
    normalised_policy = _collapse(policy)
    for rule in ruleset.rules:
        if rule.check not in dsl.CHECKS:
            raise UnknownCheckError(f"unknown check '{rule.check}' in rule {rule.id}")
        if _collapse(rule.quote) not in normalised_policy:
            raise RuleQuoteError(
                f"quote for rule {rule.id} does not occur verbatim in the domain policy"
            )


def load_rules(domain: str, path: str | os.PathLike[str] | None = None) -> RuleSet:
    """Load a rule YAML, validate its checks and quotes, and attach the policy hash."""
    if domain not in {"retail", "airline"}:
        raise ValueError(f"unsupported domain: {domain}")
    rule_path = Path(path) if path is not None else RULES_DIR / f"{domain}.yaml"
    raw = yaml.safe_load(rule_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"rule file is not a mapping: {rule_path}")
    for rule in raw.get("rules") or []:
        if rule.get("check") not in dsl.CHECKS:
            raise UnknownCheckError(
                f"unknown check '{rule.get('check')}' in rule {rule.get('id', '<unknown>')}"
            )
    ruleset = RuleSet.model_validate(raw)
    policy_path = resolve_policy_path(rule_path, ruleset.policy_path)
    policy = policy_path.read_text(encoding="utf-8")
    _validate_quotes(ruleset, policy)
    ruleset.policy_sha256 = hashlib.sha256(policy.encode("utf-8")).hexdigest()
    return ruleset


@lru_cache(maxsize=4)
def write_tools(domain: str) -> frozenset[str]:
    """Return mutating tool names from the live tau2 environment, falling back to the static sets."""
    if domain not in {"retail", "airline"}:
        raise ValueError(f"unsupported domain: {domain}")
    try:
        if domain == "retail":
            from tau2.domains.retail.environment import get_environment
        else:
            from tau2.domains.airline.environment import get_environment
        env = get_environment()
        names = {
            tool.name
            for tool in env.get_tools()
            if env._is_mutating_tool(tool.name)
        }
        if names:
            return frozenset(names)
    except Exception:
        pass
    return frozenset(RETAIL_WRITES if domain == "retail" else AIRLINE_WRITES)


def clear_caches() -> None:
    write_tools.cache_clear()
