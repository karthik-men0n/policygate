"""Pure conversation-state reconstruction from tau2 messages."""

from __future__ import annotations

import json
from typing import Any

from policygate.models import ConversationState

RETAIL_WRITES = {
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
}

AIRLINE_WRITES = {
    "book_reservation",
    "cancel_reservation",
    "send_certificate",
    "update_reservation_baggages",
    "update_reservation_flights",
    "update_reservation_passengers",
}


def _is_id(value: Any, target: Any) -> bool:
    a, b = str(value), str(target)
    return a == b or a.lstrip("#") == b.lstrip("#")


def _mapping_value(mapping: dict[str, Any], key: Any) -> Any:
    if key in mapping:
        return mapping[key]
    for existing, value in mapping.items():
        if _is_id(existing, key):
            return value
    return None


def _put_id(mapping: dict[str, Any], key: Any, value: Any) -> None:
    """Replace a differently-prefixed existing key so lookups never go stale."""
    for existing in list(mapping):
        if _is_id(existing, key):
            mapping[existing] = value
            return
    mapping[str(key)] = value


def _parse_content(content: Any) -> Any:
    if content is None:
        return None
    if isinstance(content, (dict, list)):
        return content
    text = str(content)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text.strip().strip('"')


def _dict_result(obj: Any) -> dict[str, Any] | None:
    if isinstance(obj, dict):
        return obj
    return None


def _iter_flights(value: Any):
    """Yield flight dictionaries from direct or one-stop search results."""
    if isinstance(value, dict):
        if "flight_number" in value:
            yield value
            return
        for child in value.values():
            yield from _iter_flights(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _iter_flights(child)


def _apply_retail(
    state: ConversationState,
    name: str,
    args: dict[str, Any],
    obj: Any,
) -> None:
    if name in {"find_user_id_by_email", "find_user_id_by_name_zip"}:
        user_id: Any = obj
        if isinstance(obj, dict):
            user_id = obj.get("user_id")
        if user_id is not None and str(user_id) not in {"", "None"}:
            user_id = str(user_id)
            if state.auth_user_id is None:
                state.auth_user_id = user_id
            elif not _is_id(state.auth_user_id, user_id):
                state.auth_conflict = True
        return

    data = _dict_result(obj)
    if data is None:
        return

    if name == "get_user_details":
        user_id = data.get("user_id") or args.get("user_id")
        if user_id is not None:
            _put_id(state.users, user_id, data)
        return

    if name == "get_order_details":
        order = _dict_result(data.get("order")) or data
        order_id = order.get("order_id") or args.get("order_id")
        if order_id is not None:
            _put_id(state.orders, order_id, order)
        for item in order.get("items") or []:
            if isinstance(item, dict) and item.get("item_id") and item.get("product_id"):
                _put_id(state.variant_product, item["item_id"], str(item["product_id"]))
        return

    if name == "get_product_details":
        product = _dict_result(data.get("product")) or data
        product_id = product.get("product_id") or args.get("product_id")
        if product_id is not None:
            _put_id(state.products, product_id, product)
        variants = product.get("variants") or {}
        if isinstance(variants, dict):
            for item_id in variants:
                _put_id(state.variant_product, item_id, str(product_id))
        elif isinstance(variants, list):
            for variant in variants:
                if isinstance(variant, dict) and variant.get("item_id"):
                    _put_id(state.variant_product, variant["item_id"], str(product_id))
        return

    if name == "get_item_details":
        item = _dict_result(data.get("item")) or data
        product_id = item.get("product_id") or args.get("product_id")
        item_id = item.get("item_id") or args.get("item_id")
        if product_id is not None and item_id is not None:
            _put_id(state.variant_product, item_id, str(product_id))
        return

    if name in RETAIL_WRITES:
        state.writes_done.append((name, dict(args)))
        order = _dict_result(data.get("order")) or data
        if order.get("order_id") is not None and order.get("status") is not None:
            _put_id(state.orders, order["order_id"], order)
            for item in order.get("items") or []:
                if isinstance(item, dict) and item.get("item_id") and item.get("product_id"):
                    _put_id(state.variant_product, item["item_id"], str(item["product_id"]))
        user = _dict_result(data.get("user")) or data
        if user.get("user_id") is not None and user.get("payment_methods") is not None:
            _put_id(state.users, user["user_id"], user)


def _apply_airline(
    state: ConversationState,
    name: str,
    args: dict[str, Any],
    obj: Any,
) -> None:
    if name == "get_flight_status":
        flight_number = args.get("flight_number")
        date = args.get("date")
        status: Any = obj
        if isinstance(obj, dict):
            status = obj.get("status", obj.get("flight_status"))
        if flight_number is not None and date is not None and status is not None:
            state.flight_status[f"{flight_number}|{date}"] = str(status).strip().strip('"').lower()
        return

    if name in {"search_direct_flight", "search_onestop_flight"}:
        for flight in _iter_flights(obj):
            number = flight.get("flight_number")
            if number and flight.get("origin") and flight.get("destination"):
                state.flight_info[str(number)] = {
                    "origin": str(flight["origin"]),
                    "destination": str(flight["destination"]),
                }
        return

    data = _dict_result(obj)
    if data is None:
        return

    if name == "get_user_details":
        user = _dict_result(data.get("user")) or data
        user_id = user.get("user_id") or args.get("user_id")
        if user_id is not None:
            _put_id(state.users, user_id, user)
            if state.auth_user_id is None:
                state.auth_user_id = str(user_id)
        return

    if name == "get_reservation_details":
        reservation = _dict_result(data.get("reservation")) or data
        reservation_id = reservation.get("reservation_id") or args.get("reservation_id")
        if reservation_id is not None:
            _put_id(state.reservations, reservation_id, reservation)
            state.last_reservation_id = str(reservation_id)
        for flight in reservation.get("flights") or []:
            if isinstance(flight, dict) and flight.get("flight_number"):
                state.flight_info[str(flight["flight_number"])] = {
                    "origin": flight.get("origin"),
                    "destination": flight.get("destination"),
                }
        return

    if name in AIRLINE_WRITES:
        state.writes_done.append((name, dict(args)))
        reservation = _dict_result(data.get("reservation")) or data
        if reservation.get("reservation_id") is not None:
            _put_id(state.reservations, reservation["reservation_id"], reservation)
            state.last_reservation_id = str(reservation["reservation_id"])
            for flight in reservation.get("flights") or []:
                if isinstance(flight, dict) and flight.get("flight_number"):
                    state.flight_info[str(flight["flight_number"])] = {
                        "origin": flight.get("origin"),
                        "destination": flight.get("destination"),
                    }


def build_state(messages: list[Any], domain: str) -> ConversationState:
    """Reconstruct facts exclusively from successfully executed tool results."""
    if domain not in {"retail", "airline"}:
        raise ValueError(f"unsupported domain: {domain}")
    state = ConversationState(domain=domain)  # type: ignore[arg-type]

    calls: dict[str, Any] = {}
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            calls[str(call.id)] = call

    most_recent_agent_text = ""
    for message in messages:
        role = getattr(message, "role", None)
        if role == "assistant":
            content = getattr(message, "content", None)
            if content:
                most_recent_agent_text = str(content)
            continue
        if role == "user":
            content = getattr(message, "content", None)
            if content:
                state.agent_text_before_last_user = most_recent_agent_text
                state.last_user_text = str(content)
            continue
        if role == "system":
            continue
        if role != "tool":
            continue

        if hasattr(message, "tool_messages"):
            tool_messages = list(message.tool_messages)
        else:
            tool_messages = [message]

        for tool_message in tool_messages:
            if getattr(tool_message, "error", False):
                continue
            if getattr(tool_message, "execution_status", "executed") == "rejected":
                continue
            call_id = str(getattr(tool_message, "id", ""))
            call = calls.get(call_id)
            if call is None:
                continue
            raw_content = getattr(tool_message, "content", None)
            if isinstance(raw_content, str):
                stripped = raw_content.lstrip()
                if stripped.startswith('{"policy_block"') or stripped.startswith(
                    '{"not_executed"'
                ):
                    continue
            parsed = _parse_content(raw_content)
            args = getattr(call, "arguments", None) or {}
            if not isinstance(args, dict):
                args = {}
            if domain == "retail":
                _apply_retail(state, str(call.name), args, parsed)
            else:
                _apply_airline(state, str(call.name), args, parsed)

    return state
