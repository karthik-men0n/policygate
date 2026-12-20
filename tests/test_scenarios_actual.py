from __future__ import annotations

from eval.verify_scenarios import verify


def test_generated_demo_scenarios_match_expected_gate_outcomes():
    rows = verify()
    assert len(rows) == 6
    assert all(row["passed"] for row in rows), rows
