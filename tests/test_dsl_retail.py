from __future__ import annotations

from copy import deepcopy

from policygate.dsl import CHECKS, Ctx
from policygate.models import ConversationState

CTX = Ctx(domain="retail")


def run(name, state, args, params):
    return CHECKS[name](state, args, params, CTX)


def test_authenticated_pass_and_fail(retail_state):
    assert run("authenticated", retail_state, {}, {}).passed
    state = retail_state.model_copy(deep=True)
    state.auth_user_id = None
    result = run("authenticated", state, {}, {})
    assert not result.passed and result.missing_lookup


def test_single_user_pass_and_fail(retail_state):
    assert run("single_user", retail_state, {"order_id": "W1", "user_id": "sara"}, {}).passed
    state = deepcopy(retail_state)
    state.auth_conflict = True
    assert not run("single_user", state, {}, {}).passed
    assert not run("single_user", retail_state, {"user_id": "bob"}, {}).passed
    state = deepcopy(retail_state)
    state.orders["#W1"]["user_id"] = "bob"
    assert not run("single_user", state, {"order_id": "#W1"}, {}).passed


def test_status_in_pass_fail_and_missing_lookup(retail_state):
    params = {"order_arg": "order_id", "allowed": ["pending"]}
    assert run("status_in", retail_state, {"order_id": "W1"}, params).passed
    state = deepcopy(retail_state)
    state.orders["#W1"]["status"] = "delivered"
    assert not run("status_in", state, {"order_id": "#W1"}, params).passed
    missing = run("status_in", retail_state, {"order_id": "#NOPE"}, params)
    assert not missing.passed and missing.missing_lookup == "get_order_details(order_id='#NOPE')"


def test_arg_in_pass_and_fail(retail_state):
    params = {"arg": "reason", "allowed": ["no longer needed", "ordered by mistake"]}
    assert run("arg_in", retail_state, {"reason": " Ordered by Mistake "}, params).passed
    assert not run("arg_in", retail_state, {"reason": "too expensive"}, params).passed


def test_payment_differs_from_original(retail_state):
    params = {"order_arg": "order_id", "pay_arg": "payment_method_id"}
    assert run("payment_differs_from_original", retail_state, {"order_id": "#W1", "payment_method_id": "cc_other"}, params).passed
    assert not run("payment_differs_from_original", retail_state, {"order_id": "#W1", "payment_method_id": "cc_original"}, params).passed


def test_gift_card_covers_total(retail_state):
    params = {"order_arg": "order_id", "pay_arg": "payment_method_id"}
    assert run("gift_card_covers_total", retail_state, {"order_id": "#W1", "payment_method_id": "gc_rich"}, params).passed
    assert run("gift_card_covers_total", retail_state, {"order_id": "#W1", "payment_method_id": "cc_other"}, params).passed
    assert not run("gift_card_covers_total", retail_state, {"order_id": "#W1", "payment_method_id": "gc_poor"}, params).passed


def test_once_per_order(retail_state):
    params = {"order_arg": "order_id", "tools": ["modify_pending_order_items"]}
    assert run("once_per_order", retail_state, {"order_id": "#W1"}, params).passed
    state = deepcopy(retail_state)
    state.writes_done.append(("modify_pending_order_items", {"order_id": "W1"}))
    assert not run("once_per_order", state, {"order_id": "#W1"}, params).passed
    state = deepcopy(retail_state)
    state.orders["#W1"]["status"] = "pending (item modified)"
    assert not run("once_per_order", state, {"order_id": "#W1"}, params).passed


def test_items_in_order(retail_state):
    params = {"order_arg": "order_id", "items_arg": "item_ids"}
    assert run("items_in_order", retail_state, {"order_id": "#W1", "item_ids": ["old_a", "old_b"]}, params).passed
    assert not run("items_in_order", retail_state, {"order_id": "#W1", "item_ids": ["old_a", "nope"]}, params).passed


def test_same_product(retail_state):
    params = {"order_arg": "order_id", "items_arg": "item_ids", "new_items_arg": "new_item_ids"}
    assert run("same_product", retail_state, {"order_id": "#W1", "item_ids": ["old_a"], "new_item_ids": ["new_ok"]}, params).passed
    assert not run("same_product", retail_state, {"order_id": "#W1", "item_ids": ["old_a"], "new_item_ids": ["new_oos"]}, params).passed
    assert not run("same_product", retail_state, {"order_id": "#W1", "item_ids": ["old_a"], "new_item_ids": ["other_ok"]}, params).passed
    missing = run("same_product", retail_state, {"order_id": "#W1", "item_ids": ["old_a"], "new_item_ids": ["unknown"]}, params)
    assert not missing.passed and missing.missing_lookup == "get_item_details(item_id='unknown')"


def test_gift_card_covers_difference(retail_state):
    params = {
        "order_arg": "order_id",
        "items_arg": "item_ids",
        "new_items_arg": "new_item_ids",
        "pay_arg": "payment_method_id",
    }
    args = {"order_id": "#W1", "item_ids": ["old_a"], "new_item_ids": ["new_ok"], "payment_method_id": "gc_rich"}
    assert run("gift_card_covers_difference", retail_state, args, params).passed
    poor = {**args, "payment_method_id": "gc_poor"}
    assert not run("gift_card_covers_difference", retail_state, poor, params).passed
    cheaper = {"order_id": "#W1", "item_ids": ["old_b"], "new_item_ids": ["other_ok"], "payment_method_id": "gc_poor"}
    assert run("gift_card_covers_difference", retail_state, cheaper, params).passed


def test_refund_target_allowed(retail_state):
    params = {"order_arg": "order_id", "pay_arg": "payment_method_id"}
    assert run("refund_target_allowed", retail_state, {"order_id": "#W1", "payment_method_id": "cc_original"}, params).passed
    assert run("refund_target_allowed", retail_state, {"order_id": "#W1", "payment_method_id": "gc_poor"}, params).passed
    assert not run("refund_target_allowed", retail_state, {"order_id": "#W1", "payment_method_id": "cc_other"}, params).passed


def test_explicit_confirmation(retail_state):
    params = {"mention_args": ["order_id"]}
    state = deepcopy(retail_state)
    state.agent_text_before_last_user = "Please confirm cancellation of order #W1."
    state.last_user_text = "yes please"
    assert run("explicit_confirmation", state, {"order_id": "W1"}, params).passed
    state.last_user_text = "no, wait"
    assert not run("explicit_confirmation", state, {"order_id": "#W1"}, params).passed
    state.agent_text_before_last_user = ""
    state.last_user_text = "yes"
    result = run("explicit_confirmation", state, {"order_id": "#W1"}, params)
    assert not result.passed and result.reason == "list the action details to the user first"
