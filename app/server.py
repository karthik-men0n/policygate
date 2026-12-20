"""FastAPI demo server: fresh tau2 retail sessions, SSE gate log and scenario autoplay."""

from __future__ import annotations

import asyncio
import json
import queue as queue_mod
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import MultiToolMessage, UserMessage
from tau2.domains.retail.environment import get_environment

from policygate import config
from policygate.gate import Gate
from policygate.rules import load_rules
from policygate.savings import get_savings
from policygate.state import build_state
from policygate.tau2_agent import GatedAgent, create_gated_agent

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
app = FastAPI(title="PolicyGate demo")


class SessionRequest(BaseModel):
    gate: Literal["enforce", "off"] = "enforce"


class MessageRequest(BaseModel):
    text: str


@dataclass
class Session:
    id: str
    mode: str
    domain: str
    env: Any
    agent: Any
    state: Any
    gate_shadow: Gate | None
    events: queue_mod.Queue = field(default_factory=queue_mod.Queue)
    busy: threading.Lock = field(default_factory=threading.Lock)


SESSIONS: dict[str, Session] = {}


def _emit(session: Session, payload: dict[str, Any]) -> None:
    session.events.put(payload)


def _summarize_result(tool: str, content: str | None, error: bool) -> str:
    if error:
        return (content or "tool failed")[:160]
    try:
        data = json.loads(content or "")
    except (json.JSONDecodeError, TypeError):
        return (content or "")[:160]
    if isinstance(data, dict):
        if data.get("order_id") and data.get("status"):
            return f"order {data['order_id']} · {data['status']}"
        if data.get("reservation_id"):
            return f"reservation {data['reservation_id']}"
        if data.get("product_id"):
            return f"product {data['product_id']}"
        if data.get("user_id"):
            return f"user {data['user_id']}"
    if isinstance(data, str):
        return data[:160]
    return (content or "")[:160]


def _run_turn(session: Session, text: str) -> None:
    try:
        msg: Any = UserMessage(role="user", content=text)
        for _ in range(12):
            out, session.state = session.agent.generate_next_message(msg, session.state)
            if not isinstance(session.agent, GatedAgent):
                raw = out.raw_data if isinstance(out.raw_data, dict) else {}
                usage = out.usage if isinstance(out.usage, dict) else {}
                _emit(
                    session,
                    {
                        "type": "llm_call",
                        "purpose": "agent",
                        "served_model": raw.get("model"),
                        "latency_ms": round(1000.0 * (out.generation_time_seconds or 0.0), 3),
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                    },
                )
            if out.tool_calls:
                if not isinstance(session.agent, GatedAgent) and session.gate_shadow is not None:
                    st = build_state(session.state.messages, session.domain)
                    for call in out.tool_calls:
                        if call.name not in session.gate_shadow.write_tools:
                            continue
                        result, outcomes = session.gate_shadow.check_detailed(call, st)
                        _emit(
                            session,
                            {
                                "type": "would_block",
                                "tool": call.name,
                                "args": call.arguments,
                                "would_block": bool(result.failures),
                                "allowed": True,
                                "ms": round(result.ms, 4),
                                "rules": [item.model_dump(exclude_none=True) for item in outcomes],
                            },
                        )
                results = []
                for call in out.tool_calls:
                    _emit(session, {"type": "tool_call", "tool": call.name, "args": call.arguments})
                    result = session.env.get_response(call)
                    results.append(result)
                    _emit(
                        session,
                        {
                            "type": "tool_result",
                            "tool": call.name,
                            "ok": not result.error,
                            "summary": _summarize_result(call.name, result.content, result.error),
                        },
                    )
                msg = (
                    results[0]
                    if len(results) == 1
                    else MultiToolMessage(role="tool", tool_messages=results)
                )
                continue
            _emit(session, {"type": "agent_text", "text": out.content or ""})
            break
        else:
            _emit(session, {"type": "error", "message": "turn loop exceeded 12 iterations"})
    except Exception as exc:
        _emit(session, {"type": "error", "message": str(exc)})
    finally:
        session.busy.release()


@app.post("/api/session")
def create_session(body: SessionRequest) -> dict[str, str]:
    settings = config.get_settings()
    env = get_environment()
    tools = env.get_tools()
    llm_args = {"api_base": settings.api_base, "temperature": 0}
    domain = "retail"
    session_id = uuid4().hex
    if body.gate == "enforce":
        agent = create_gated_agent(
            tools,
            env.get_policy(),
            llm="openai/auto",
            llm_args=llm_args,
        )
        session = Session(
            id=session_id,
            mode=body.gate,
            domain=domain,
            env=env,
            agent=agent,
            state=agent.get_init_state(),
            gate_shadow=None,
        )
        agent.llm_callback = lambda payload: _emit(session, payload)
        agent.gate_callback = lambda payload: _emit(session, payload)
        agent.claims_callback = lambda payload: _emit(session, payload)
    else:
        agent = LLMAgent(
            tools=tools,
            domain_policy=env.get_policy(),
            llm="openai/auto",
            llm_args=llm_args,
        )
        session = Session(
            id=session_id,
            mode=body.gate,
            domain=domain,
            env=env,
            agent=agent,
            state=agent.get_init_state(),
            gate_shadow=Gate(load_rules(domain), mode="shadow"),
        )
    SESSIONS[session_id] = session
    return {"session_id": session_id}


@app.post("/api/session/{session_id}/message")
def post_message(session_id: str, body: MessageRequest) -> JSONResponse:
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    if not body.text.strip():
        raise HTTPException(status_code=422, detail="message text is empty")
    if not session.busy.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="session is already processing a message")
    thread = threading.Thread(target=_run_turn, args=(session, body.text), daemon=True)
    thread.start()
    return JSONResponse({"accepted": True}, status_code=202)


def _queue_get(session: Session, timeout: float) -> dict[str, Any] | None:
    try:
        return session.events.get(timeout=timeout)
    except queue_mod.Empty:
        return None


@app.get("/api/session/{session_id}/events")
async def events(session_id: str, request: Request) -> EventSourceResponse:
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")

    async def generator():
        while True:
            if await request.is_disconnected():
                break
            item = await asyncio.to_thread(_queue_get, session, 15.0)
            if item is None:
                yield {"event": "heartbeat", "data": json.dumps({"type": "heartbeat"})}
            else:
                yield {"data": json.dumps(item, ensure_ascii=False, separators=(",", ":"))}

    return EventSourceResponse(generator(), ping=15)


@app.get("/api/scenarios")
def scenarios() -> list[dict[str, Any]]:
    path = ROOT / "eval" / "redteam.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/savings")
def savings() -> dict[str, Any]:
    return get_savings()


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC / "index.html").read_text(encoding="utf-8"))
