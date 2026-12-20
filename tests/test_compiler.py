from __future__ import annotations

import yaml

from policygate import compiler, dsl
from policygate.compiler import CompiledRule, CompilerOutput, UnenforcedItem
from policygate.rules import load_policy, load_rules


def test_check_catalogue_covers_every_registered_check():
    assert set(dsl.CHECK_PARAMS) == set(dsl.CHECKS)
    catalogue = compiler.check_catalogue()
    assert len(catalogue) == len(dsl.CHECKS)
    assert all(item["meaning"] for item in catalogue)


def test_compiler_prompt_matches_spec():
    assert compiler.SYSTEM_PROMPT == (
        'You convert a customer-service policy into machine-checkable rules for a gate that runs before '
        'database-changing tool calls. You may only use the checks in CHECK CATALOGUE, with exactly the '
        'params they list. For every rule, copy into "quote" the exact sentence or clause of the policy '
        'that justifies it, character for character; never paraphrase. If a requirement cannot be '
        'expressed with the catalogue, put it in "unenforced" with its quote and a one-line reason. '
        'Return only JSON: {"rules":[{"id":"...","applies_to":["tool"] or "*write*",'
        '"check":"...","params":{},"quote":"..."}],"unenforced":[{"quote":"...",'
        '"reason":"..."}]}'
    )


def test_compile_rules_drops_bad_quotes_and_unknown_checks(monkeypatch, tmp_path):
    reference = load_rules("retail")
    valid = CompiledRule(
        id="X-VALID",
        applies_to=["cancel_pending_order"],
        check="authenticated",
        params={},
        quote=reference.rules[0].quote,
    )
    bad_quote = valid.model_copy(update={"id": "X-QUOTE", "quote": "not in the policy"})
    bad_check = valid.model_copy(update={"id": "X-CHECK", "check": "not_a_check"})
    fake = CompilerOutput(
        rules=[valid, bad_quote, bad_check],
        unenforced=[UnenforcedItem(quote=reference.unenforced[0]["quote"], reason="test")],
    )
    monkeypatch.setattr(compiler, "chat_json", lambda *args, **kwargs: (fake, None))
    out = tmp_path / "retail.compiled.yaml"
    report = compiler.compile_rules("retail", out)
    written = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert report["dropped"] == 2
    assert report["compiled_rules"] == 1
    assert report["precision"] == 1.0
    assert len(written["rules"]) == 1
    assert written["rules"][0]["id"] == "X-VALID"
    assert written["unenforced"][0]["reason"] == "test"
