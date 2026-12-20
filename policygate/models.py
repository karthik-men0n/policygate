"""Pydantic data models shared by the gate, agent and evaluation tools."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ConversationState(BaseModel):
    domain: Literal["retail", "airline"]
    auth_user_id: str | None = None
    auth_conflict: bool = False
    users: dict[str, dict] = Field(default_factory=dict)
    orders: dict[str, dict] = Field(default_factory=dict)
    products: dict[str, dict] = Field(default_factory=dict)
    variant_product: dict[str, str] = Field(default_factory=dict)
    reservations: dict[str, dict] = Field(default_factory=dict)
    flight_info: dict[str, dict] = Field(default_factory=dict)
    flight_status: dict[str, str] = Field(default_factory=dict)
    last_user_text: str = ""
    agent_text_before_last_user: str = ""
    writes_done: list[tuple[str, dict]] = Field(default_factory=list)
    last_reservation_id: str | None = None


class Rule(BaseModel):
    id: str
    applies_to: Literal["*write*"] | list[str]
    check: str
    params: dict = Field(default_factory=dict)
    quote: str
    note: str | None = None


class RuleSet(BaseModel):
    domain: str
    policy_path: str
    now: str | None = None
    rules: list[Rule]
    unenforced: list[dict] = Field(default_factory=list)
    policy_sha256: str | None = None


class CheckResult(BaseModel):
    passed: bool
    reason: str = ""
    missing_lookup: str | None = None


class Failure(BaseModel):
    rule_id: str
    quote: str
    reason: str
    missing_lookup: str | None = None


class GateResult(BaseModel):
    allowed: bool
    tool: str
    failures: list[Failure] = Field(default_factory=list)
    check_errors: int = 0
    ms: float


class RuleOutcome(BaseModel):
    """UI-facing outcome for one applicable rule (including passes)."""

    rule_id: str
    passed: bool
    quote: str
    reason: str = ""
    missing_lookup: str | None = None
    check_error: bool = False
