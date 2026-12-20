"""Fireworks/Nexus OpenAI-compatible model client with ledgering and JSON repair."""

from __future__ import annotations

import json
import time
from typing import Any, Literal, TypeVar

from openai import BadRequestError, OpenAI
from pydantic import BaseModel, ValidationError

from policygate import config
from policygate.ledger import ledger

T = TypeVar("T", bound=BaseModel)
_reasoning_effort_supported = True


class LLMJSONError(RuntimeError):
    """The model still returned invalid or schema-invalid JSON after one repair attempt."""


class LLMResult(BaseModel):
    text: str
    data: dict | None = None
    served_model: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int


def _note_reasoning_effort_rejected() -> None:
    notes = config.PROJECT_ROOT / "NOTES.md"
    line = "- Nexus rejected `reasoning_effort`; the client retried without it and disabled it for the process.\n"
    existing = notes.read_text(encoding="utf-8") if notes.exists() else ""
    if line.strip() not in existing:
        notes.parent.mkdir(parents=True, exist_ok=True)
        notes.write_text(
            existing + ("\n" if existing and not existing.endswith("\n") else "") + line,
            encoding="utf-8",
        )


def _extract_json(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start != -1 and end > start:
            return json.loads(stripped[start : end + 1])
        raise


def _response_fields(response: Any) -> tuple[str, str, int, int]:
    served = str(getattr(response, "model", "") or "")
    choices = getattr(response, "choices", None) or []
    text = ""
    if choices:
        message = getattr(choices[0], "message", None)
        text = str(getattr(message, "content", "") or "")
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
    return text, served, prompt_tokens, completion_tokens


def chat(
    messages: list[dict],
    *,
    purpose: str,
    conv_id: str | None = None,
    effort: Literal["low", "high"] | None = "low",
    json_mode: bool = False,
    max_tokens: int = 512,
    temperature: float = 0.0,
    model: str = "auto",
) -> LLMResult:
    """Make one OpenAI-compatible chat completion and append its metadata to the ledger."""
    global _reasoning_effort_supported
    settings = config.get_settings()
    client = OpenAI(
        base_url=settings.api_base,
        api_key=settings.fireworks_api_key or "not-configured",
        timeout=20,
        max_retries=2,
    )
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    sent_effort: str | None = None
    if effort is not None and _reasoning_effort_supported:
        kwargs["reasoning_effort"] = effort
        sent_effort = effort

    started = time.perf_counter()
    try:
        response = client.chat.completions.create(**kwargs)
    except BadRequestError as exc:
        message = str(exc)
        if sent_effort is not None and "reasoning_effort" in message:
            _reasoning_effort_supported = False
            _note_reasoning_effort_rejected()
            kwargs.pop("reasoning_effort", None)
            sent_effort = None
            response = client.chat.completions.create(**kwargs)
        else:
            raise
    latency_ms = (time.perf_counter() - started) * 1000.0
    text, served, prompt_tokens, completion_tokens = _response_fields(response)
    data: dict | None = None
    if json_mode:
        try:
            parsed = _extract_json(text)
            if isinstance(parsed, dict):
                data = parsed
        except (json.JSONDecodeError, ValueError):
            data = None
    result = LLMResult(
        text=text,
        data=data,
        served_model=served or model,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    ledger(
        "llm_call",
        conv_id=conv_id,
        purpose=purpose,
        requested_model=model,
        served_model=result.served_model,
        latency_ms=round(latency_ms, 3),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        effort=sent_effort,
    )
    return result


def chat_json(
    messages: list[dict], schema: type[T], **kw: Any
) -> tuple[T, LLMResult]:
    """Request JSON, validate it, and retry once with the schema on a validation failure."""
    first = chat(messages, json_mode=True, **kw)
    try:
        if first.data is None:
            raise ValueError("response was not valid JSON")
        return schema.model_validate(first.data), first
    except (ValidationError, ValueError) as first_error:
        repair_messages = list(messages)
        repair_messages.append({"role": "assistant", "content": first.text})
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        repair_messages.append(
            {
                "role": "user",
                "content": f"Return only valid JSON matching this schema: {schema_json}",
            }
        )
        second = chat(repair_messages, json_mode=True, **kw)
        try:
            if second.data is None:
                raise ValueError("response was not valid JSON")
            return schema.model_validate(second.data), second
        except (ValidationError, ValueError) as second_error:
            raise LLMJSONError(
                f"invalid JSON for {schema.__name__} after one repair attempt: {second_error}"
            ) from first_error
