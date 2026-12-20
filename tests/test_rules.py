from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from policygate.rules import RuleQuoteError, UnknownCheckError, load_rules


@pytest.mark.parametrize("domain", ["retail", "airline"])
def test_reference_rules_load_and_quotes_verify(domain):
    ruleset = load_rules(domain)
    assert len(ruleset.rules) == 18
    assert ruleset.policy_sha256 and len(ruleset.policy_sha256) == 64


def test_tampered_quote_raises(tmp_path: Path):
    raw = yaml.safe_load(Path("rules/retail.yaml").read_text(encoding="utf-8"))
    raw["policy_path"] = str((Path.cwd() / raw["policy_path"]).resolve())
    raw["rules"][0]["quote"] = "this is not a real policy sentence"
    path = tmp_path / "retail.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(RuleQuoteError):
        load_rules("retail", path)


def test_unknown_check_raises(tmp_path: Path):
    raw = yaml.safe_load(Path("rules/retail.yaml").read_text(encoding="utf-8"))
    raw["policy_path"] = str((Path.cwd() / raw["policy_path"]).resolve())
    raw["rules"][0]["check"] = "made_up_check"
    path = tmp_path / "retail.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(UnknownCheckError):
        load_rules("retail", path)
