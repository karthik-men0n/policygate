"""Append-only JSONL ledger for model calls and gate decisions."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def _ledger_path() -> Path:
    # Reading the environment on each write makes test isolation and PG_LEDGER overrides easy.
    raw = os.getenv("PG_LEDGER", "runs/ledger.jsonl").strip() or "runs/ledger.jsonl"
    return Path(raw)


def ledger(kind: str, **fields: Any) -> dict[str, Any]:
    """Append one JSON object and return it. Never log request headers or secrets."""
    event: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "kind": kind,
        **fields,
    }
    path = _ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, ensure_ascii=False, default=str, separators=(",", ":"))
    with _lock:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return event


def read_ledger(path: str | os.PathLike[str] | None = None) -> list[dict[str, Any]]:
    target = Path(path) if path is not None else _ledger_path()
    if not target.exists():
        return []
    events: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events
