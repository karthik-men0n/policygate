from __future__ import annotations

from types import SimpleNamespace

from policygate import savings


def test_map_rows_handles_common_response_shapes():
    raw = {
        "rows": [
            {
                "model": "glm-test",
                "actualCost": 1.25,
                "claudeOpusCost": 9.5,
                "estimatedSavings": 8.25,
                "cacheHitRate": 0.4,
                "totalTokens": 1234,
            }
        ]
    }
    mapped = savings.map_rows(raw)
    assert mapped[0]["model"] == "glm-test"
    assert mapped[0]["actual_cost"] == 1.25
    assert mapped[0]["claude_opus_cost"] == 9.5
    assert mapped[0]["estimated_savings"] == 8.25
    assert mapped[0]["cache_hit_rate"] == 0.4


def test_get_savings_caches_and_unavailable_report_is_explicit(monkeypatch):
    calls = {"n": 0}

    def fake_query(start, end):
        calls["n"] += 1
        return {"available": True, "rows": [], "estimated_savings": None}

    monkeypatch.setattr(savings, "_query", fake_query)
    monkeypatch.setattr(savings, "_cache", None)
    first = savings.get_savings(force=True)
    second = savings.get_savings()
    assert first is second
    assert calls["n"] == 1
    unavailable = {"available": False, "error": "not configured", "range": {"start": savings._date(2026, 12, 14), "end": savings._date(2026, 12, 21)}}
    report = savings.render_markdown(unavailable)
    assert "not available" in report
    assert "not configured" in report
