"""Runtime configuration loaded from the environment and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    fireworks_api_key: str
    user_model: str
    nexus_account_id: str
    claims_on: bool
    max_attempts: int
    ledger_path: str
    gate_mode: Literal["enforce", "shadow"]
    api_base: str = "https://api.fireworks.ai/inference/v1"
    agent_model: str = "auto"

    @property
    def openai_api_key(self) -> str:
        return self.fireworks_api_key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    key = os.getenv("FIREWORKS_API_KEY", "").strip()
    # LiteLLM inside tau2 reads OPENAI_API_KEY. Never overwrite an explicit value.
    if key:
        os.environ.setdefault("OPENAI_API_KEY", key)
    mode = os.getenv("PG_GATE_MODE", "enforce").strip().lower()
    if mode not in {"enforce", "shadow"}:
        raise ValueError("PG_GATE_MODE must be 'enforce' or 'shadow'")
    try:
        max_attempts = max(1, int(os.getenv("PG_MAX_ATTEMPTS", "3")))
    except ValueError as exc:
        raise ValueError("PG_MAX_ATTEMPTS must be an integer") from exc
    return Settings(
        fireworks_api_key=key,
        user_model=os.getenv("USER_MODEL", "glm-latest").strip() or "glm-latest",
        nexus_account_id=os.getenv("NEXUS_ACCOUNT_ID", "").strip(),
        claims_on=_bool("PG_CLAIMS", False),
        max_attempts=max_attempts,
        ledger_path=os.getenv("PG_LEDGER", "runs/ledger.jsonl").strip() or "runs/ledger.jsonl",
        gate_mode=mode,  # type: ignore[arg-type]
    )


# A convenient module-level value; tests that change environment variables can call
# get_settings.cache_clear() (or pass explicit modes to Gate).
settings = get_settings()
