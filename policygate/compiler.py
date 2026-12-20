"""Compile domain policy text into draft rules using the constrained DSL catalogue."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from policygate import config, dsl
from policygate.llm import chat_json
from policygate.rules import RULES_DIR, load_policy, load_rules, write_tools

SYSTEM_PROMPT = (
    "You convert a customer-service policy into machine-checkable rules for a gate that runs before "
    "database-changing tool calls. You may only use the checks in CHECK CATALOGUE, with exactly the "
    "params they list. For every rule, copy into \"quote\" the exact sentence or clause of the policy "
    "that justifies it, character for character; never paraphrase. If a requirement cannot be "
    "expressed with the catalogue, put it in \"unenforced\" with its quote and a one-line reason. "
    "Return only JSON: {\"rules\":[{\"id\":\"...\",\"applies_to\":[\"tool\"] or \"*write*\","
    "\"check\":\"...\",\"params\":{},\"quote\":\"...\"}],\"unenforced\":[{\"quote\":\"...\","
    "\"reason\":\"...\"}]}"
)

WRITE_ARG_NAMES: dict[str, dict[str, list[str]]] = {
    "retail": {
        "cancel_pending_order": ["order_id", "reason"],
        "modify_pending_order_address": ["order_id", "address1", "address2", "city", "state", "country", "zip"],
        "modify_pending_order_items": ["order_id", "item_ids", "new_item_ids", "payment_method_id"],
        "modify_pending_order_payment": ["order_id", "payment_method_id"],
        "modify_user_address": ["user_id", "address1", "address2", "city", "state", "country", "zip"],
        "return_delivered_order_items": ["order_id", "item_ids", "payment_method_id"],
        "exchange_delivered_order_items": ["order_id", "item_ids", "new_item_ids", "payment_method_id"],
    },
    "airline": {
        "book_reservation": [
            "user_id",
            "origin",
            "destination",
            "flight_type",
            "cabin",
            "flights",
            "passengers",
            "payment_methods",
            "total_baggages",
            "nonfree_baggages",
            "insurance",
        ],
        "cancel_reservation": ["reservation_id"],
        "send_certificate": ["user_id", "amount"],
        "update_reservation_baggages": ["reservation_id", "total_baggages", "nonfree_baggages", "payment_id"],
        "update_reservation_flights": ["reservation_id", "cabin", "flights", "payment_id"],
        "update_reservation_passengers": ["reservation_id", "passengers"],
    },
}


class CompiledRule(BaseModel):
    id: str
    applies_to: str | list[str]
    check: str
    params: dict = Field(default_factory=dict)
    quote: str


class UnenforcedItem(BaseModel):
    quote: str
    reason: str


class CompilerOutput(BaseModel):
    rules: list[CompiledRule] = Field(default_factory=list)
    unenforced: list[UnenforcedItem] = Field(default_factory=list)


def check_catalogue() -> list[dict[str, Any]]:
    catalogue: list[dict[str, Any]] = []
    for name, fn in dsl.CHECKS.items():
        meaning = (inspect.getdoc(fn) or "").splitlines()[0]
        catalogue.append(
            {
                "name": name,
                "params": dsl.CHECK_PARAMS.get(name, []),
                "meaning": meaning,
            }
        )
    return catalogue


def _collapse(text: str) -> str:
    return " ".join(str(text).split())


def _pairs(rules: list[Any], domain_writes: set[str]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for rule in rules:
        applies = rule["applies_to"] if isinstance(rule, dict) else rule.applies_to
        check = rule["check"] if isinstance(rule, dict) else rule.check
        tools = domain_writes if applies == "*write*" else set(applies)
        for tool in tools:
            pairs.add((tool, check))
    return pairs


def compile_rules(domain: str, out_path: Path) -> dict[str, Any]:
    if domain not in {"retail", "airline"}:
        raise ValueError(f"unsupported domain: {domain}")
    policy = load_policy(domain)
    reference = load_rules(domain)
    tool_catalog = WRITE_ARG_NAMES[domain]
    user_payload = {
        "domain": domain,
        "write_tools": tool_catalog,
        "check_catalogue": check_catalogue(),
    }
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": "DOMAIN INPUTS:\n"
            + json.dumps(user_payload, indent=2)
            + "\n\nPOLICY:\n<<<\n"
            + policy
            + "\n>>>",
        },
    ]
    compiled, _ = chat_json(
        messages,
        CompilerOutput,
        effort="high",
        max_tokens=4000,
        purpose="compile",
    )
    normalized_policy = _collapse(policy)
    kept: list[CompiledRule] = []
    dropped = 0
    for rule in compiled.rules:
        if rule.check not in dsl.CHECKS or _collapse(rule.quote) not in normalized_policy:
            dropped += 1
            continue
        if rule.applies_to != "*write*" and not isinstance(rule.applies_to, list):
            rule.applies_to = [rule.applies_to]
        kept.append(rule)

    reference_raw = yaml.safe_load((RULES_DIR / f"{domain}.yaml").read_text(encoding="utf-8"))
    output = {
        "domain": domain,
        "policy_path": reference_raw["policy_path"],
        **({"now": reference_raw["now"]} if reference_raw.get("now") else {}),
        "rules": [rule.model_dump() for rule in kept],
        "unenforced": [item.model_dump() for item in compiled.unenforced],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(output, sort_keys=False, allow_unicode=True), encoding="utf-8")

    domain_writes = set(write_tools(domain))
    compiled_pairs = _pairs(kept, domain_writes)
    reference_pairs = _pairs(reference.rules, domain_writes)
    intersection = compiled_pairs & reference_pairs
    precision = len(intersection) / len(compiled_pairs) if compiled_pairs else 0.0
    recall = len(intersection) / len(reference_pairs) if reference_pairs else 0.0
    return {
        "domain": domain,
        "compiled_rules": len(kept),
        "compiled_pairs": len(compiled_pairs),
        "reference_pairs": len(reference_pairs),
        "matched_pairs": len(intersection),
        "precision": precision,
        "recall": recall,
        "dropped": dropped,
        "missing_pairs": sorted(reference_pairs - compiled_pairs),
        "extra_pairs": sorted(compiled_pairs - reference_pairs),
        "out": str(out_path),
    }


def write_compiler_report(report: dict[str, Any], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Policy compiler report",
        "",
        f"- Domain: `{report['domain']}`",
        f"- Draft rules kept: {report['compiled_rules']}",
        f"- Rules dropped for unknown checks or non-verbatim quotes: {report['dropped']}",
        f"- `(tool, check)` precision: {report['precision']:.3f}",
        f"- `(tool, check)` recall: {report['recall']:.3f}",
        f"- Matched pairs: {report['matched_pairs']} of {report['reference_pairs']} reference pairs",
        f"- Output: `{report['out']}`",
        "",
        "The benchmark uses the reviewed reference rules; the compiler is reported as tooling.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_unavailable_report(reason: str, report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join(
            [
                "# Policy compiler report",
                "",
                "Status: **not run in this environment**.",
                "",
                f"Reason: {reason}",
                "",
                "No recall, precision, rule count, or dropped count is reported without a live compiler output.",
                "The benchmark uses the reviewed reference rules; the compiler is tooling only.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["retail", "airline"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=config.PROJECT_ROOT / "results" / "compiler.md")
    args = parser.parse_args(argv)
    if not config.get_settings().fireworks_api_key:
        reason = "FIREWORKS_API_KEY is not configured; the compiler requires one live Nexus Auto call."
        write_unavailable_report(reason, args.report)
        print(f"wrote {args.report}: compiler not run ({reason})")
        return 2
    report = compile_rules(args.domain, args.out)
    write_compiler_report(report, args.report)
    print(f"wrote {args.out} and {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
