from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from openai import BadRequestError
from pydantic import BaseModel

from policygate import llm


class Answer(BaseModel):
    answer: int


def test_chat_json_repairs_once_with_schema_message(monkeypatch):
    calls = []
    replies = iter(
        [
            llm.LLMResult(
                text='{"wrong": true}',
                data={"wrong": True},
                served_model="test",
                latency_ms=1.0,
                prompt_tokens=2,
                completion_tokens=3,
            ),
            llm.LLMResult(
                text='{"answer": 42}',
                data={"answer": 42},
                served_model="test",
                latency_ms=1.0,
                prompt_tokens=2,
                completion_tokens=3,
            ),
        ]
    )

    def fake_chat(messages, **kwargs):
        calls.append((list(messages), kwargs))
        return next(replies)

    monkeypatch.setattr(llm, "chat", fake_chat)
    value, result = llm.chat_json([{"role": "user", "content": "x"}], Answer, purpose="test")
    assert value.answer == 42
    assert result.data == {"answer": 42}
    assert len(calls) == 2
    repair_message = calls[1][0][-1]
    assert repair_message["role"] == "user"
    assert repair_message["content"].startswith("Return only valid JSON matching this schema: ")
    assert "answer" in repair_message["content"]


def test_chat_json_raises_after_failed_repair(monkeypatch):
    bad = llm.LLMResult(
        text="not json",
        data=None,
        served_model="test",
        latency_ms=1.0,
        prompt_tokens=2,
        completion_tokens=3,
    )
    monkeypatch.setattr(llm, "chat", lambda *args, **kwargs: bad)
    with pytest.raises(llm.LLMJSONError):
        llm.chat_json([{"role": "user", "content": "x"}], Answer, purpose="test")


def test_chat_ledgers_served_model_and_retries_without_rejected_effort(monkeypatch, tmp_path):
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            if "reasoning_effort" in kwargs:
                request = httpx.Request("POST", "https://api.fireworks.ai/inference/v1/chat/completions")
                response = httpx.Response(400, request=request)
                raise BadRequestError("reasoning_effort is not supported", response=response, body=None)
            return SimpleNamespace(
                model="served-open-model",
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
                usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
            )

    class FakeClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    settings = SimpleNamespace(
        api_base="https://api.fireworks.ai/inference/v1", fireworks_api_key="test-key"
    )
    monkeypatch.setattr(llm.config, "get_settings", lambda: settings)
    monkeypatch.setattr(llm, "OpenAI", FakeClient)
    monkeypatch.setattr(llm, "_reasoning_effort_supported", True)
    monkeypatch.setattr(llm, "_note_reasoning_effort_rejected", lambda: None)
    monkeypatch.setenv("PG_LEDGER", str(tmp_path / "ledger.jsonl"))

    result = llm.chat(
        [{"role": "user", "content": "hello"}],
        purpose="unit",
        conv_id="retail:t:1",
        effort="high",
        json_mode=True,
    )
    assert result.data == {"ok": True}
    assert result.served_model == "served-open-model"
    assert len(calls) == 2
    assert calls[0]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in calls[1]
    assert llm._reasoning_effort_supported is False
    event = json.loads((tmp_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert event["kind"] == "llm_call"
    assert event["served_model"] == "served-open-model"
    assert event["prompt_tokens"] == 11
    assert event["completion_tokens"] == 7
    assert event["effort"] is None
