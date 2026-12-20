"""Nexus usage-savings query and Markdown cost report."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import requests

from policygate import config

API_ROOT = "https://api.fireworks.ai/v1"
_cache: tuple[float, dict[str, Any]] | None = None
_raw_printed = False


def _date(year: int, month: int, day: int) -> dict[str, int]:
    return {"year": year, "month": month, "day": day}


def _norm_key(key: str) -> str:
    return "".join(ch for ch in key.lower() if ch.isalnum())


def _pick(row: dict[str, Any], predicates) -> Any:
    for key, value in row.items():
        normalized = _norm_key(key)
        if any(predicate(normalized) for predicate in predicates):
            return value
    return None


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _rows(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [row for row in raw if isinstance(row, dict)]
    if isinstance(raw, dict):
        for key in ("rows", "results", "data", "items", "savings"):
            value = raw.get(key)
            if isinstance(value, list):
                return [row for row in value if isinstance(row, dict)]
            if isinstance(value, dict):
                for nested in value.values():
                    if isinstance(nested, list):
                        return [row for row in nested if isinstance(row, dict)]
    return []


def map_rows(raw: Any) -> list[dict[str, Any]]:
    """Map response rows without guessing undocumented field names as authoritative."""
    mapped: list[dict[str, Any]] = []
    for row in _rows(raw):
        model = _pick(
            row,
            [
                lambda k: k in {"model", "modelname", "modelid"},
                lambda k: "model" in k and not k.endswith("cost"),
            ],
        )
        actual = _pick(
            row,
            [
                lambda k: "actual" in k and "cost" in k,
                lambda k: k in {"cost", "totalcost", "spend"},
            ],
        )
        opus = _pick(
            row,
            [
                lambda k: "opus" in k and ("cost" in k or "price" in k),
                lambda k: "baseline" in k and "cost" in k,
            ],
        )
        saved = _pick(
            row,
            [
                lambda k: "saving" in k,
                lambda k: "saved" in k and "cost" in k,
            ],
        )
        cache = _pick(row, [lambda k: "cache" in k and ("rate" in k or "hit" in k)])
        tokens = _pick(
            row,
            [
                lambda k: "token" in k and "cache" not in k,
                lambda k: k in {"inputtokens", "outputtokens", "prompttokens", "completiontokens"},
            ],
        )
        mapped.append(
            {
                "model": model,
                "actual_cost": _as_float(actual),
                "claude_opus_cost": _as_float(opus),
                "estimated_savings": _as_float(saved),
                "cache_hit_rate": _as_float(cache),
                "tokens": tokens,
                "raw": row,
            }
        )
    return mapped


def _query(start_date: dict[str, int], end_date: dict[str, int]) -> dict[str, Any]:
    global _raw_printed
    settings = config.get_settings()
    if not settings.nexus_account_id:
        return {
            "available": False,
            "error": "NEXUS_ACCOUNT_ID is not configured; usage savings were not queried.",
            "rows": [],
        }
    if not settings.fireworks_api_key:
        return {
            "available": False,
            "error": "FIREWORKS_API_KEY is not configured; usage savings were not queried.",
            "rows": [],
        }
    url = f"{API_ROOT}/accounts/{settings.nexus_account_id}/usageSavings:query"
    payload = {"startDate": start_date, "endDate": end_date, "groupBy": ["MODEL"]}
    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {settings.fireworks_api_key}"},
        json=payload,
        timeout=20,
    )
    if response.status_code == 403:
        return {
            "available": False,
            "error": "403: the account-wide usageSavings query needs an admin key; query only your own usage.",
            "status": 403,
            "rows": [],
        }
    response.raise_for_status()
    raw = response.json()
    if not _raw_printed:
        print(json.dumps(raw, indent=2, ensure_ascii=False))
        _raw_printed = True
    rows = map_rows(raw)
    mapped_savings = [row["estimated_savings"] for row in rows if row["estimated_savings"] is not None]
    mapped_actual = [row["actual_cost"] for row in rows if row["actual_cost"] is not None]
    return {
        "available": True,
        "raw": raw,
        "rows": rows,
        "estimated_savings": sum(mapped_savings) if mapped_savings else None,
        "actual_cost": sum(mapped_actual) if mapped_actual else None,
        "field_mapping_complete": all(
            row["actual_cost"] is not None
            and row["claude_opus_cost"] is not None
            and row["estimated_savings"] is not None
            for row in rows
        ),
    }


def get_savings(
    start_date: dict[str, int] | None = None,
    end_date: dict[str, int] | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Return account savings, cached for 60 seconds."""
    global _cache
    now = time.monotonic()
    if not force and _cache is not None and now - _cache[0] < 60:
        return _cache[1]
    start = start_date or _date(2026, 12, 14)
    end = end_date or _date(2026, 12, 21)
    try:
        result = _query(start, end)
    except Exception as exc:
        result = {"available": False, "error": f"usageSavings query failed: {exc}", "rows": []}
    result["range"] = {"start": start, "end": end}
    _cache = (now, result)
    return result


def render_markdown(result: dict[str, Any]) -> str:
    lines = ["# Nexus cost and savings", ""]
    range_info = result.get("range") or {}
    if range_info:
        start, end = range_info["start"], range_info["end"]
        lines.append(
            f"Query range: {start['year']:04d}-{start['month']:02d}-{start['day']:02d} "
            f"through {end['year']:04d}-{end['month']:02d}-{end['day']:02d}."
        )
        lines.append("")
    if not result.get("available"):
        lines.extend(
            [
                "Status: **not available from this environment**.",
                "",
                f"Reason: {result.get('error', 'unknown error')}",
                "",
                "No savings value was inferred or hand-entered.",
            ]
        )
        return "\n".join(lines) + "\n"
    rows = result.get("rows") or []
    if not rows:
        lines.append("The API returned no rows for this range.")
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            "| Model | Actual cost | Claude Opus 5.5 cost | Estimated savings | Cache hit rate | Tokens |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        def fmt(key):
            value = row.get(key)
            return "n/a" if value is None else (f"{value:.4f}" if isinstance(value, float) else str(value))

        lines.append(
            f"| {row.get('model') or 'n/a'} | {fmt('actual_cost')} | {fmt('claude_opus_cost')} | "
            f"{fmt('estimated_savings')} | {fmt('cache_hit_rate')} | {fmt('tokens')} |"
        )
    lines.extend(
        [
            "",
            "Raw API field names are preserved in `results/savings.raw.json` when available.",
            "The API response field mapping is heuristic until a live response is inspected; missing values are shown as n/a.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "results" / "cost.md")
    args = parser.parse_args(argv)
    result = get_savings(force=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_markdown(result), encoding="utf-8")
    if result.get("raw") is not None:
        (args.out.parent / "savings.raw.json").write_text(
            json.dumps(result["raw"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
