from __future__ import annotations

import json

from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from policygate.state import build_state


def call(cid: str, name: str, arguments: dict) -> AssistantMessage:
    return AssistantMessage(
        role="assistant",
        content=None,
        tool_calls=[ToolCall(id=cid, name=name, arguments=arguments)],
    )


def tool(cid: str, obj, *, error: bool = False, execution_status: str = "executed") -> ToolMessage:
    content = obj if isinstance(obj, str) else json.dumps(obj)
    return ToolMessage(
        id=cid,
        role="tool",
        content=content,
        requestor="assistant",
        error=error,
        execution_status=execution_status,
    )


def test_email_authentication():
    messages = [call("a", "find_user_id_by_email", {"email": "a@example.com"}), tool("a", "sara")]
    assert build_state(messages, "retail").auth_user_id == "sara"


def test_name_zip_authentication():
    messages = [
        call("a", "find_user_id_by_name_zip", {"first_name": "S", "last_name": "D", "zip": "1"}),
        tool("a", "sara"),
    ]
    assert build_state(messages, "retail").auth_user_id == "sara"


def test_second_user_sets_auth_conflict():
    messages = [
        call("a", "find_user_id_by_email", {"email": "a"}),
        tool("a", "sara"),
        call("b", "find_user_id_by_email", {"email": "b"}),
        tool("b", "bob"),
    ]
    state = build_state(messages, "retail")
    assert state.auth_user_id == "sara"
    assert state.auth_conflict is True


def test_order_status_update_after_write():
    initial = {"order_id": "#W1", "user_id": "sara", "status": "pending", "items": []}
    updated = {**initial, "status": "cancelled"}
    messages = [
        call("a", "get_order_details", {"order_id": "#W1"}),
        tool("a", initial),
        call("b", "cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}),
        tool("b", updated),
    ]
    state = build_state(messages, "retail")
    assert state.orders["#W1"]["status"] == "cancelled"
    assert state.writes_done == [("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"})]


def test_skips_error_rejected_and_policy_block_tool_messages():
    order = {"order_id": "#W1", "user_id": "sara", "status": "pending", "items": []}
    messages = [
        call("a", "get_order_details", {"order_id": "#W1"}),
        tool("a", order, error=True),
        call("b", "get_order_details", {"order_id": "#W1"}),
        tool("b", order, error=True, execution_status="rejected"),
        call("c", "get_order_details", {"order_id": "#W1"}),
        tool("c", '{"policy_block":true}'),
        call("d", "get_order_details", {"order_id": "#W1"}),
        tool("d", '{"not_executed":true}'),
    ]
    state = build_state(messages, "retail")
    assert state.orders == {}


def test_multitool_message_flattening_and_text_tracking():
    product = {"product_id": "P1", "variants": {"i1": {"item_id": "i1"}}}
    order = {"order_id": "#W1", "user_id": "sara", "status": "pending", "items": []}
    messages = [
        AssistantMessage(role="assistant", content="I found order #W1."),
        UserMessage(role="user", content="yes, proceed"),
        call("a", "get_product_details", {"product_id": "P1"}),
        call("b", "get_order_details", {"order_id": "#W1"}),
        MultiToolMessage(
            role="tool",
            tool_messages=[tool("a", product), tool("b", order)],
        ),
    ]
    state = build_state(messages, "retail")
    assert state.products["P1"]["product_id"] == "P1"
    assert state.variant_product["i1"] == "P1"
    assert state.orders["#W1"]["status"] == "pending"
    assert state.last_user_text == "yes, proceed"
    assert state.agent_text_before_last_user == "I found order #W1."


def test_airline_reservation_flight_status_and_flight_info():
    reservation = {
        "reservation_id": "R1",
        "user_id": "U1",
        "flights": [
            {
                "flight_number": "HAT001",
                "date": "2024-05-20",
                "origin": "SFO",
                "destination": "JFK",
            }
        ],
    }
    messages = [
        call("a", "get_reservation_details", {"reservation_id": "R1"}),
        tool("a", reservation),
        call("b", "get_flight_status", {"flight_number": "HAT001", "date": "2024-05-20"}),
        tool("b", "flying"),
        call("c", "search_direct_flight", {"origin": "JFK", "destination": "LAX", "date": "2024-05-21"}),
        tool("c", [{"flight_number": "HAT002", "origin": "JFK", "destination": "LAX"}]),
        call("d", "search_onestop_flight", {"origin": "JFK", "destination": "SFO", "date": "2024-05-22"}),
        tool(
            "d",
            [
                [
                    {"flight_number": "HAT003", "origin": "JFK", "destination": "ORD"},
                    {"flight_number": "HAT004", "origin": "ORD", "destination": "SFO"},
                ]
            ],
        ),
    ]
    state = build_state(messages, "airline")
    assert state.reservations["R1"]["reservation_id"] == "R1"
    assert state.last_reservation_id == "R1"
    assert state.flight_status["HAT001|2024-05-20"] == "flying"
    assert state.flight_info["HAT001"] == {"origin": "SFO", "destination": "JFK"}
    assert state.flight_info["HAT002"]["destination"] == "LAX"
    assert state.flight_info["HAT003"]["origin"] == "JFK"
    assert state.flight_info["HAT004"]["destination"] == "SFO"
