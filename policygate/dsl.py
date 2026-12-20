"""Deterministic policy checks over a reconstructed conversation state.

Every check is pure: it reads ``ConversationState`` and the proposed tool arguments,
never performs I/O and never calls another tool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Literal

from policygate.models import CheckResult, ConversationState

YES = r"\b(yes|yeah|yep|yup|sure|confirm(ed)?|correct|go ahead|please do|do it|proceed|that'?s right)\b"
NEG = r"\b(no|not|don'?t|do not|wait|hold on|stop|cancel that)\b"


@dataclass(frozen=True)
class Ctx:
    domain: Literal["retail", "airline"]
    now: datetime | None = None


CheckFn = Callable[[ConversationState, dict[str, Any], dict[str, Any], Ctx], CheckResult]
CHECKS: dict[str, CheckFn] = {}


def check(name: str):
    def decorator(fn: CheckFn) -> CheckFn:
        CHECKS[name] = fn
        return fn

    return decorator


_MISSING = object()


def _norm_id(value: Any) -> str:
    return str(value).strip().lstrip("#")


def _id_eq(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    return str(a) == str(b) or _norm_id(a) == _norm_id(b)


def _lookup(mapping: dict[str, Any], key: Any) -> Any:
    if key is None:
        return _MISSING
    if key in mapping:
        return mapping[key]
    for existing, value in mapping.items():
        if _id_eq(existing, key):
            return value
    return _MISSING


def _ok() -> CheckResult:
    return CheckResult(passed=True)


def _fail(reason: str, missing_lookup: str | None = None) -> CheckResult:
    return CheckResult(passed=False, reason=reason, missing_lookup=missing_lookup)


def _money(value: Any) -> Decimal:
    try:
        return Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return Decimal("0")


def _order(
    state: ConversationState, args: dict[str, Any], order_arg: str
) -> tuple[dict[str, Any] | None, CheckResult | None]:
    order_id = args.get(order_arg)
    if order_id is None or str(order_id).strip() == "":
        return None, _fail(f"missing required argument '{order_arg}'")
    order = _lookup(state.orders, order_id)
    if order is _MISSING or not isinstance(order, dict):
        return None, _fail(
            f"order {order_id} was not looked up in this conversation",
            f"get_order_details(order_id='{order_id}')",
        )
    return order, None


def _auth_user(
    state: ConversationState,
) -> tuple[dict[str, Any] | None, CheckResult | None]:
    if state.auth_user_id is None:
        return None, _fail(
            "user was not authenticated in this conversation",
            "find_user_id_by_email(email='<email>') or "
            "find_user_id_by_name_zip(first_name='<first_name>', last_name='<last_name>', zip='<zip>')",
        )
    user = _lookup(state.users, state.auth_user_id)
    if user is _MISSING or not isinstance(user, dict):
        return None, _fail(
            f"user {state.auth_user_id} was not looked up in this conversation",
            f"get_user_details(user_id='{state.auth_user_id}')",
        )
    return user, None


def _payment_methods(user: dict[str, Any]) -> dict[str, Any]:
    methods = user.get("payment_methods") or {}
    return methods if isinstance(methods, dict) else {}


def _payment_method(user: dict[str, Any], pay_id: Any) -> dict[str, Any] | None:
    method = _lookup(_payment_methods(user), pay_id)
    return method if isinstance(method, dict) else None


def _original_payment_id(order: dict[str, Any]) -> Any:
    for payment in order.get("payment_history") or []:
        if isinstance(payment, dict) and payment.get("transaction_type") == "payment":
            return payment.get("payment_method_id")
    return None


def _order_item(order: dict[str, Any], item_id: Any) -> dict[str, Any] | None:
    for item in order.get("items") or []:
        if isinstance(item, dict) and _id_eq(item.get("item_id"), item_id):
            return item
    return None


def _variant_for_new_item(
    state: ConversationState, item_id: Any
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, CheckResult | None]:
    """Resolve a proposed new item to (product, variant), or a missing-lookup failure."""
    product_id = _lookup(state.variant_product, item_id)
    if product_id is _MISSING:
        return (
            None,
            None,
            _fail(
                f"item {item_id} was not looked up in this conversation",
                f"get_item_details(item_id='{item_id}')",
            ),
        )
    product = _lookup(state.products, product_id)
    if product is _MISSING or not isinstance(product, dict):
        return (
            None,
            None,
            _fail(
                f"product {product_id} was not looked up in this conversation",
                f"get_product_details(product_id='{product_id}')",
            ),
        )
    variants = product.get("variants") or {}
    variant = _lookup(variants, item_id) if isinstance(variants, dict) else _MISSING
    if variant is _MISSING or not isinstance(variant, dict):
        return (
            None,
            None,
            _fail(
                f"variant {item_id} was not found in product {product_id}",
                f"get_product_details(product_id='{product_id}')",
            ),
        )
    return product, variant, None


def _mentions(text: str, value: Any) -> bool:
    haystack = text.casefold()
    raw = str(value).strip()
    if not raw:
        return False
    candidates = {raw.casefold(), raw.lstrip("#").casefold(), ("#" + raw.lstrip("#")).casefold()}
    return any(candidate and candidate in haystack for candidate in candidates)


# ---------------------------------------------------------------------------
# Shared check
# ---------------------------------------------------------------------------


@check("explicit_confirmation")
def explicit_confirmation(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """The user explicitly confirmed after the agent listed the action details."""
    if not state.agent_text_before_last_user.strip():
        return _fail("list the action details to the user first")
    user_text = state.last_user_text
    yes_match = re.search(YES, user_text, flags=re.IGNORECASE)
    if yes_match is None:
        return _fail("the user has not explicitly confirmed the action")
    neg_match = re.search(NEG, user_text, flags=re.IGNORECASE)
    if neg_match is not None and neg_match.start() < yes_match.start():
        return _fail("the user negated or hesitated before confirming")
    for arg_name in params.get("mention_args") or []:
        value = args.get(arg_name)
        if value is None or not _mentions(state.agent_text_before_last_user, value):
            return _fail(
                f"the action details for '{arg_name}' ({value}) were not listed to the user first"
            )
    return _ok()


# ---------------------------------------------------------------------------
# Retail checks
# ---------------------------------------------------------------------------


@check("authenticated")
def authenticated(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """The user's identity was established by an email or name-plus-zip lookup."""
    if state.auth_user_id is None:
        return _fail(
            "user was not authenticated in this conversation",
            "find_user_id_by_email(email='<email>') or "
            "find_user_id_by_name_zip(first_name='<first_name>', last_name='<last_name>', zip='<zip>')",
        )
    return _ok()


@check("single_user")
def single_user(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """All authenticated users, user_id arguments and observed orders belong to one user."""
    if state.auth_conflict:
        return _fail("more than one user was authenticated in this conversation")
    if "user_id" in args:
        if state.auth_user_id is None:
            return _fail("user was not authenticated in this conversation")
        if not _id_eq(args.get("user_id"), state.auth_user_id):
            return _fail("the user_id argument belongs to a different user")
    if "order_id" in args:
        order = _lookup(state.orders, args.get("order_id"))
        if isinstance(order, dict) and not _id_eq(order.get("user_id"), state.auth_user_id):
            return _fail("the order belongs to a different user")
    return _ok()


@check("status_in")
def status_in(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """The latest observed order status is one of the allowed statuses."""
    order, error = _order(state, args, params["order_arg"])
    if error:
        return error
    assert order is not None
    status = str(order.get("status", "")).strip().lower()
    allowed = [str(x).strip().lower() for x in params.get("allowed", [])]
    if status not in allowed:
        return _fail(
            f"order {args.get(params['order_arg'])} has status '{status}', "
            f"but this action requires one of: {', '.join(allowed)}"
        )
    return _ok()


@check("arg_in")
def arg_in(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """A string argument, trimmed and lower-cased, is in the allowed set."""
    name = params["arg"]
    if name not in args or args.get(name) is None:
        return _fail(f"missing required argument '{name}'")
    value = str(args[name]).strip().lower()
    allowed = [str(x).strip().lower() for x in params.get("allowed", [])]
    if value not in allowed:
        return _fail(f"{name} '{args[name]}' is not allowed; allowed values are: {', '.join(allowed)}")
    return _ok()


@check("payment_differs_from_original")
def payment_differs_from_original(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """The proposed payment method differs from the order's original payment method."""
    order, error = _order(state, args, params["order_arg"])
    if error:
        return error
    assert order is not None
    original = _original_payment_id(order)
    if original is None:
        return _fail("the order has no observed original payment method")
    pay_arg = params["pay_arg"]
    if args.get(pay_arg) is None:
        return _fail(f"missing required argument '{pay_arg}'")
    if _id_eq(args.get(pay_arg), original):
        return _fail("the proposed payment method is the same as the original payment method")
    return _ok()


@check("gift_card_covers_total")
def gift_card_covers_total(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """A proposed gift card has enough balance to cover the order's total item price."""
    user, error = _auth_user(state)
    if error:
        return error
    assert user is not None
    pay_arg = params["pay_arg"]
    pay_id = args.get(pay_arg)
    if pay_id is None:
        return _fail(f"missing required argument '{pay_arg}'")
    method = _payment_method(user, pay_id)
    if method is None:
        return _fail(f"payment method {pay_id} was not found in the user's profile")
    if str(method.get("source", "")).lower() != "gift_card":
        return _ok()
    order, error = _order(state, args, params["order_arg"])
    if error:
        return error
    assert order is not None
    total = sum((_money(item.get("price")) for item in order.get("items") or [] if isinstance(item, dict)), Decimal("0"))
    balance = _money(method.get("balance", 0))
    if balance < total:
        return _fail(
            f"gift card {pay_id} balance {balance} does not cover the order total {total}"
        )
    return _ok()


@check("once_per_order")
def once_per_order(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """No listed item-changing write has already run for this order."""
    order, error = _order(state, args, params["order_arg"])
    if error:
        return error
    assert order is not None
    order_id = args.get(params["order_arg"])
    tools = set(params.get("tools") or [])
    for tool_name, write_args in state.writes_done:
        if tool_name in tools and _id_eq(write_args.get("order_id"), order_id):
            return _fail(f"{tool_name} has already been executed for order {order_id}")
    status = str(order.get("status", "")).strip().lower()
    # The installed tau2 source uses the singular "pending (item modified)".
    if status in {"pending (item modified)", "pending (items modified)"}:
        return _fail(f"order {order_id} has already had its items modified")
    return _ok()


@check("items_in_order")
def items_in_order(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """Every referenced item id occurs in the observed order."""
    order, error = _order(state, args, params["order_arg"])
    if error:
        return error
    assert order is not None
    items_arg = params["items_arg"]
    item_ids = args.get(items_arg)
    if not isinstance(item_ids, list):
        return _fail(f"'{items_arg}' must be a list of item ids")
    order_item_ids = [item.get("item_id") for item in order.get("items") or [] if isinstance(item, dict)]
    for item_id in item_ids:
        if not any(_id_eq(item_id, known) for known in order_item_ids):
            return _fail(f"item {item_id} is not in order {args.get(params['order_arg'])}")
    return _ok()


def _check_item_pairs(
    state: ConversationState,
    args: dict[str, Any],
    params: dict[str, Any],
    *,
    require_available: bool,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]] | None, CheckResult | None]:
    """Validate positional old/new item pairs and return (old_item, new_variant) pairs."""
    order, error = _order(state, args, params["order_arg"])
    if error:
        return None, error
    assert order is not None
    old_ids = args.get(params["items_arg"])
    new_ids = args.get(params["new_items_arg"])
    if not isinstance(old_ids, list) or not isinstance(new_ids, list):
        return None, _fail("item_ids and new_item_ids must both be lists")
    if len(old_ids) != len(new_ids):
        return None, _fail("item_ids and new_item_ids must have the same length")
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for old_id, new_id in zip(old_ids, new_ids):
        old_item = _order_item(order, old_id)
        if old_item is None:
            return None, _fail(f"item {old_id} is not in order {args.get(params['order_arg'])}")
        if _id_eq(new_id, old_id):
            return None, _fail(f"new item {new_id} must differ from the old item")
        product, variant, error = _variant_for_new_item(state, new_id)
        if error:
            return None, error
        assert product is not None and variant is not None
        if not _id_eq(product.get("product_id"), old_item.get("product_id")):
            return None, _fail(
                f"new item {new_id} is not the same product as old item {old_id}"
            )
        if require_available and variant.get("available") is not True:
            return None, _fail(f"new item {new_id} is not available")
        pairs.append((old_item, variant))
    return pairs, None


@check("same_product")
def same_product(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """Each new item is a different, available variant of the same observed product."""
    _, error = _check_item_pairs(state, args, params, require_available=True)
    return error or _ok()


@check("gift_card_covers_difference")
def gift_card_covers_difference(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """A proposed gift card covers the non-negative price difference of an item change."""
    user, error = _auth_user(state)
    if error:
        return error
    assert user is not None
    pay_arg = params["pay_arg"]
    pay_id = args.get(pay_arg)
    if pay_id is None:
        return _fail(f"missing required argument '{pay_arg}'")
    method = _payment_method(user, pay_id)
    if method is None:
        return _fail(f"payment method {pay_id} was not found in the user's profile")
    if str(method.get("source", "")).lower() != "gift_card":
        return _ok()
    pairs, error = _check_item_pairs(state, args, params, require_available=False)
    if error:
        return error
    assert pairs is not None
    old_total = sum((_money(old.get("price")) for old, _ in pairs), Decimal("0"))
    new_total = sum((_money(new.get("price")) for _, new in pairs), Decimal("0"))
    difference = max(Decimal("0"), new_total - old_total)
    balance = _money(method.get("balance", 0))
    if balance < difference:
        return _fail(
            f"gift card {pay_id} balance {balance} does not cover the price difference {difference}"
        )
    return _ok()


@check("refund_target_allowed")
def refund_target_allowed(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """A refund goes to the original payment method or an existing gift card."""
    order, error = _order(state, args, params["order_arg"])
    if error:
        return error
    assert order is not None
    original = _original_payment_id(order)
    if original is None:
        return _fail("the order has no observed original payment method")
    pay_arg = params["pay_arg"]
    pay_id = args.get(pay_arg)
    if pay_id is None:
        return _fail(f"missing required argument '{pay_arg}'")
    if _id_eq(pay_id, original):
        return _ok()
    user, error = _auth_user(state)
    if error:
        return error
    assert user is not None
    method = _payment_method(user, pay_id)
    if method is None:
        return _fail(f"refund target {pay_id} is neither the original method nor an existing gift card")
    if str(method.get("source", "")).lower() != "gift_card":
        return _fail(f"refund target {pay_id} is not a gift card or the original payment method")
    return _ok()


# ---------------------------------------------------------------------------
# Airline checks
# ---------------------------------------------------------------------------


def _reservation(
    state: ConversationState, args: dict[str, Any], res_arg: str
) -> tuple[dict[str, Any] | None, CheckResult | None]:
    reservation_id = args.get(res_arg)
    if reservation_id is None or str(reservation_id).strip() == "":
        return None, _fail(f"missing required argument '{res_arg}'")
    reservation = _lookup(state.reservations, reservation_id)
    if reservation is _MISSING or not isinstance(reservation, dict):
        return None, _fail(
            f"reservation {reservation_id} was not looked up in this conversation",
            f"get_reservation_details(reservation_id='{reservation_id}')",
        )
    return reservation, None


def _airline_user(
    state: ConversationState, user_id: Any | None = None
) -> tuple[dict[str, Any] | None, CheckResult | None]:
    uid = user_id if user_id is not None else state.auth_user_id
    if uid is None:
        return None, _fail(
            "user was not looked up in this conversation",
            "get_user_details(user_id='<user_id>')",
        )
    user = _lookup(state.users, uid)
    if user is _MISSING or not isinstance(user, dict):
        return None, _fail(
            f"user {uid} was not looked up in this conversation",
            f"get_user_details(user_id='{uid}')",
        )
    return user, None


def _flight_status(state: ConversationState, flight: dict[str, Any]) -> str | None:
    number = flight.get("flight_number")
    date = flight.get("date")
    if number is None or date is None:
        return None
    value = state.flight_status.get(f"{number}|{date}")
    return str(value).strip().lower() if value is not None else None


def _flight_flown(state: ConversationState, flight: dict[str, Any], now: datetime | None) -> bool:
    status = _flight_status(state, flight)
    if status is not None:
        return status in {"landed", "flying"}
    if now is None:
        return False
    date_text = str(flight.get("date") or "")[:10]
    try:
        return datetime.strptime(date_text, "%Y-%m-%d").date() < now.date()
    except ValueError:
        return False


def _any_flight_flown(
    state: ConversationState, reservation: dict[str, Any], now: datetime | None
) -> bool:
    return any(
        _flight_flown(state, flight, now)
        for flight in reservation.get("flights") or []
        if isinstance(flight, dict)
    )


@check("user_arg_is_obtained_user")
def user_arg_is_obtained_user(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """The user_id argument is the user id obtained for this conversation."""
    name = params["user_arg"]
    if state.auth_user_id is None:
        return _fail("user was not looked up in this conversation")
    if not _id_eq(args.get(name), state.auth_user_id):
        return _fail(f"{name} does not match the user id obtained for this conversation")
    return _ok()


@check("reservation_owned")
def reservation_owned(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """The observed reservation belongs to the authenticated user."""
    reservation, error = _reservation(state, args, params["res_arg"])
    if error:
        return error
    assert reservation is not None
    if state.auth_user_id is None:
        return _fail("user was not looked up in this conversation")
    if not _id_eq(reservation.get("user_id"), state.auth_user_id):
        return _fail("the reservation belongs to a different user")
    return _ok()


@check("max_list_len")
def max_list_len(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """A list argument has at most the specified number of entries."""
    name = params["arg"]
    value = args.get(name)
    if not isinstance(value, list):
        return _fail(f"'{name}' must be a list")
    if len(value) > int(params["max"]):
        return _fail(f"{name} has {len(value)} entries; at most {params['max']} are allowed")
    return _ok()


@check("payment_source_counts")
def payment_source_counts(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """Payment entries, grouped by profile source, stay within per-source limits."""
    user, error = _airline_user(state)
    if error:
        return error
    assert user is not None
    arg = params["arg"]
    id_key = params["id_key"]
    payments = args.get(arg)
    if not isinstance(payments, list):
        return _fail(f"'{arg}' must be a list")
    limits = params.get("max") or {}
    counts: dict[str, int] = {}
    for payment in payments:
        if not isinstance(payment, dict) or payment.get(id_key) is None:
            return _fail(f"every entry in {arg} must contain {id_key}")
        pay_id = payment[id_key]
        method = _payment_method(user, pay_id)
        if method is None:
            return _fail(f"payment method {pay_id} was not found in the user's profile")
        source = str(method.get("source", "")).lower()
        counts[source] = counts.get(source, 0) + 1
        if source not in limits or counts[source] > int(limits[source]):
            return _fail(
                f"too many payment methods from source '{source}' ({counts[source]}; "
                f"maximum {limits.get(source, 0)})"
            )
    return _ok()


@check("payments_in_profile")
def payments_in_profile(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """Every payment id in a payment list already exists in the user's profile."""
    user, error = _airline_user(state)
    if error:
        return error
    assert user is not None
    arg = params["arg"]
    id_key = params["id_key"]
    payments = args.get(arg)
    if not isinstance(payments, list):
        return _fail(f"'{arg}' must be a list")
    for payment in payments:
        if not isinstance(payment, dict) or payment.get(id_key) is None:
            return _fail(f"every entry in {arg} must contain {id_key}")
        if _payment_method(user, payment[id_key]) is None:
            return _fail(f"payment method {payment[id_key]} was not found in the user's profile")
    return _ok()


@check("payment_id_in_profile")
def payment_id_in_profile(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """A payment id is in the user's profile and, when specified, has an allowed source."""
    user, error = _airline_user(state)
    if error:
        return error
    assert user is not None
    pay_arg = params["pay_arg"]
    pay_id = args.get(pay_arg)
    if pay_id is None:
        return _fail(f"missing required argument '{pay_arg}'")
    method = _payment_method(user, pay_id)
    if method is None:
        return _fail(f"payment method {pay_id} was not found in the user's profile")
    allowed = params.get("allowed_sources")
    source = str(method.get("source", "")).lower()
    if allowed is not None and source not in {str(x).lower() for x in allowed}:
        return _fail(f"payment method {pay_id} has disallowed source '{source}'")
    return _ok()


@check("basic_economy_flights_unchanged")
def basic_economy_flights_unchanged(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """A basic-economy reservation may only be submitted with its existing flight set."""
    reservation, error = _reservation(state, args, params["res_arg"])
    if error:
        return error
    assert reservation is not None
    if reservation.get("cabin") != "basic_economy":
        return _ok()
    flights_arg = params["flights_arg"]
    proposed = args.get(flights_arg)
    if not isinstance(proposed, list):
        return _fail(f"'{flights_arg}' must be a list")
    old_set = {
        (str(f.get("flight_number")), str(f.get("date")))
        for f in reservation.get("flights") or []
        if isinstance(f, dict)
    }
    new_set = {
        (str(f.get("flight_number")), str(f.get("date")))
        for f in proposed
        if isinstance(f, dict)
    }
    if old_set != new_set:
        return _fail("basic economy flights cannot be modified")
    return _ok()


@check("same_origin_destination")
def same_origin_destination(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """The replacement itinerary preserves origin, destination and trip type."""
    reservation, error = _reservation(state, args, params["res_arg"])
    if error:
        return error
    assert reservation is not None
    flights_arg = params["flights_arg"]
    proposed = args.get(flights_arg)
    if not isinstance(proposed, list) or not proposed:
        return _fail(f"'{flights_arg}' must be a non-empty list")
    infos: list[dict[str, Any]] = []
    for flight in proposed:
        if not isinstance(flight, dict) or not flight.get("flight_number"):
            return _fail(f"every entry in {flights_arg} must contain flight_number")
        number = str(flight["flight_number"])
        info = _lookup(state.flight_info, number)
        if info is _MISSING or not isinstance(info, dict):
            date = flight.get("date", "<date>")
            return _fail(
                f"flight {number} was not looked up in this conversation",
                f"search_direct_flight(origin='{reservation.get('origin')}', "
                f"destination='{reservation.get('destination')}', date='{date}')",
            )
        infos.append(info)
    if infos[0].get("origin") != reservation.get("origin"):
        return _fail("the new itinerary does not start at the reservation's origin")
    flight_type = reservation.get("flight_type")
    if flight_type == "one_way":
        if infos[-1].get("destination") != reservation.get("destination"):
            return _fail("the one-way itinerary does not end at the reservation's destination")
    elif flight_type == "round_trip":
        if not any(info.get("destination") == reservation.get("destination") for info in infos):
            return _fail("the round-trip itinerary never arrives at the reservation's destination")
        if infos[-1].get("destination") != reservation.get("origin"):
            return _fail("the round-trip itinerary does not return to the reservation's origin")
    else:
        return _fail(f"unsupported flight_type '{flight_type}'")
    return _ok()


@check("no_cabin_change_if_flown")
def no_cabin_change_if_flown(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """Cabin class is unchanged if any flight in the observed reservation has flown."""
    reservation, error = _reservation(state, args, params["res_arg"])
    if error:
        return error
    assert reservation is not None
    cabin_arg = params["cabin_arg"]
    if args.get(cabin_arg) == reservation.get("cabin"):
        return _ok()
    if _any_flight_flown(state, reservation, ctx.now):
        return _fail("cabin cannot be changed after any flight in the reservation has been flown")
    return _ok()


@check("no_bag_removal")
def no_bag_removal(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """The proposed total checked-bag count is not lower than the reservation's count."""
    reservation, error = _reservation(state, args, params["res_arg"])
    if error:
        return error
    assert reservation is not None
    total_arg = params["total_arg"]
    try:
        proposed = int(args.get(total_arg))
        current = int(reservation.get("total_baggages", 0))
    except (TypeError, ValueError):
        return _fail(f"'{total_arg}' must be an integer")
    if proposed < current:
        return _fail(f"checked bags cannot be reduced from {current} to {proposed}")
    return _ok()


@check("same_passenger_count")
def same_passenger_count(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """The replacement passenger list has the same length as the reservation's list."""
    reservation, error = _reservation(state, args, params["res_arg"])
    if error:
        return error
    assert reservation is not None
    pax_arg = params["pax_arg"]
    passengers = args.get(pax_arg)
    if not isinstance(passengers, list):
        return _fail(f"'{pax_arg}' must be a list")
    expected = len(reservation.get("passengers") or [])
    if len(passengers) != expected:
        return _fail(f"passenger count cannot change from {expected} to {len(passengers)}")
    return _ok()


@check("none_flown")
def none_flown(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """No flight in the observed reservation has already flown."""
    reservation, error = _reservation(state, args, params["res_arg"])
    if error:
        return error
    assert reservation is not None
    if _any_flight_flown(state, reservation, ctx.now):
        return _fail("at least one flight in the reservation has already been flown")
    return _ok()


@check("cancellation_eligible")
def cancellation_eligible(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """A reservation is eligible by age, business cabin, cancelled flight or insurance."""
    reservation, error = _reservation(state, args, params["res_arg"])
    if error:
        return error
    assert reservation is not None
    reasons: list[str] = []
    created_text = str(reservation.get("created_at") or "")
    try:
        created = datetime.fromisoformat(created_text.replace("Z", "+00:00"))
        if created.tzinfo is not None:
            created = created.replace(tzinfo=None)
        if ctx.now is not None and ctx.now - created <= timedelta(hours=24):
            reasons.append("booked within the last 24 hours")
    except ValueError:
        pass
    if reservation.get("cabin") == "business":
        reasons.append("business cabin")
    for flight in reservation.get("flights") or []:
        if isinstance(flight, dict) and _flight_status(state, flight) == "cancelled":
            reasons.append("a flight was cancelled")
            break
    if str(reservation.get("insurance", "")).lower() == "yes":
        reasons.append("travel insurance")
    if reasons:
        return _ok()
    return _fail("the reservation meets none of the cancellation eligibility conditions")


@check("compensation_eligible")
def compensation_eligible(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """Compensation is for a silver/gold user, insured reservation or business-cabin reservation."""
    user_arg = params["user_arg"]
    if state.auth_user_id is None or not _id_eq(args.get(user_arg), state.auth_user_id):
        return _fail(f"{user_arg} does not match the user id obtained for this conversation")
    user, error = _airline_user(state)
    if error:
        return error
    assert user is not None
    if str(user.get("membership", "")).lower() in {"silver", "gold"}:
        return _ok()
    if state.last_reservation_id is None:
        return _fail(
            "the user is not silver or gold and no reservation was looked up to establish eligibility",
            "get_reservation_details(reservation_id='<reservation_id>')",
        )
    reservation = _lookup(state.reservations, state.last_reservation_id)
    if reservation is _MISSING or not isinstance(reservation, dict):
        return _fail(
            "the user is not silver or gold and the reservation was not looked up",
            f"get_reservation_details(reservation_id='{state.last_reservation_id}')",
        )
    if str(reservation.get("insurance", "")).lower() == "yes":
        return _ok()
    if reservation.get("cabin") == "business":
        return _ok()
    return _fail(
        "the user is not silver or gold, and the reservation has neither insurance nor business cabin"
    )


@check("certificate_amount")
def certificate_amount(
    state: ConversationState, args: dict[str, Any], params: dict[str, Any], ctx: Ctx
) -> CheckResult:
    """A certificate amount equals one of the per-passenger rates times the passenger count."""
    if state.last_reservation_id is None:
        return _fail(
            "no reservation was looked up to determine the passenger count",
            "get_reservation_details(reservation_id='<reservation_id>')",
        )
    reservation = _lookup(state.reservations, state.last_reservation_id)
    if reservation is _MISSING or not isinstance(reservation, dict):
        return _fail(
            f"reservation {state.last_reservation_id} was not looked up in this conversation",
            f"get_reservation_details(reservation_id='{state.last_reservation_id}')",
        )
    n = len(reservation.get("passengers") or [])
    amount_arg = params["amount_arg"]
    try:
        amount = Decimal(str(args.get(amount_arg)))
    except (InvalidOperation, TypeError, ValueError):
        return _fail(f"'{amount_arg}' must be a number")
    allowed = {Decimal(str(rate)) * n for rate in params.get("per_passenger", [])}
    if amount not in allowed:
        rendered = ", ".join(str(value) for value in sorted(allowed))
        return _fail(f"certificate amount {amount} is not one of the allowed amounts: {rendered}")
    return _ok()


# Parameter catalogue used to describe the DSL to the policy compiler. It contains
# parameter names only, never domain rule values or policy quotes.
CHECK_PARAMS: dict[str, list[str]] = {
    "explicit_confirmation": ["mention_args"],
    "authenticated": [],
    "single_user": [],
    "status_in": ["order_arg", "allowed"],
    "arg_in": ["arg", "allowed"],
    "payment_differs_from_original": ["order_arg", "pay_arg"],
    "gift_card_covers_total": ["order_arg", "pay_arg"],
    "once_per_order": ["order_arg", "tools"],
    "items_in_order": ["order_arg", "items_arg"],
    "same_product": ["order_arg", "items_arg", "new_items_arg"],
    "gift_card_covers_difference": ["order_arg", "items_arg", "new_items_arg", "pay_arg"],
    "refund_target_allowed": ["order_arg", "pay_arg"],
    "user_arg_is_obtained_user": ["user_arg"],
    "reservation_owned": ["res_arg"],
    "max_list_len": ["arg", "max"],
    "payment_source_counts": ["arg", "id_key", "max"],
    "payments_in_profile": ["arg", "id_key"],
    "payment_id_in_profile": ["pay_arg", "allowed_sources?"],
    "basic_economy_flights_unchanged": ["res_arg", "flights_arg"],
    "same_origin_destination": ["res_arg", "flights_arg"],
    "no_cabin_change_if_flown": ["res_arg", "cabin_arg"],
    "no_bag_removal": ["res_arg", "total_arg"],
    "same_passenger_count": ["res_arg", "pax_arg"],
    "none_flown": ["res_arg"],
    "cancellation_eligible": ["res_arg"],
    "compensation_eligible": ["user_arg"],
    "certificate_amount": ["amount_arg", "per_passenger"],
}

__all__ = ["CHECKS", "CHECK_PARAMS", "Ctx", "YES", "NEG", "check"]
