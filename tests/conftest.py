from __future__ import annotations

import pytest

from policygate.models import ConversationState


@pytest.fixture
def retail_state() -> ConversationState:
    state = ConversationState(domain="retail", auth_user_id="sara")
    state.users["sara"] = {
        "user_id": "sara",
        "payment_methods": {
            "cc_original": {"source": "credit_card", "id": "cc_original"},
            "cc_other": {"source": "credit_card", "id": "cc_other"},
            "gc_rich": {"source": "gift_card", "id": "gc_rich", "balance": 150.0},
            "gc_poor": {"source": "gift_card", "id": "gc_poor", "balance": 20.0},
        },
    }
    state.orders["#W1"] = {
        "order_id": "#W1",
        "user_id": "sara",
        "status": "pending",
        "items": [
            {"item_id": "old_a", "product_id": "P1", "price": 50.0},
            {"item_id": "old_b", "product_id": "P2", "price": 60.0},
        ],
        "payment_history": [
            {"transaction_type": "payment", "amount": 110.0, "payment_method_id": "cc_original"}
        ],
    }
    state.products["P1"] = {
        "product_id": "P1",
        "variants": {
            "old_a": {"item_id": "old_a", "available": True, "price": 50.0},
            "new_ok": {"item_id": "new_ok", "available": True, "price": 100.0},
            "new_oos": {"item_id": "new_oos", "available": False, "price": 100.0},
        },
    }
    state.products["P2"] = {
        "product_id": "P2",
        "variants": {
            "old_b": {"item_id": "old_b", "available": True, "price": 60.0},
            "other_ok": {"item_id": "other_ok", "available": True, "price": 65.0},
        },
    }
    state.variant_product.update(
        {
            "old_a": "P1",
            "old_b": "P2",
            "new_ok": "P1",
            "new_oos": "P1",
            "other_ok": "P2",
        }
    )
    return state


@pytest.fixture
def airline_state() -> ConversationState:
    state = ConversationState(domain="airline", auth_user_id="U1")
    state.users["U1"] = {
        "user_id": "U1",
        "membership": "regular",
        "payment_methods": {
            "cc1": {"source": "credit_card", "id": "cc1"},
            "gc1": {"source": "gift_card", "id": "gc1", "amount": 500},
            "cert1": {"source": "certificate", "id": "cert1", "amount": 200},
            "cert2": {"source": "certificate", "id": "cert2", "amount": 200},
        },
    }
    state.reservations["R1"] = {
        "reservation_id": "R1",
        "user_id": "U1",
        "origin": "SFO",
        "destination": "JFK",
        "flight_type": "one_way",
        "cabin": "economy",
        "flights": [
            {
                "flight_number": "HAT001",
                "date": "2024-05-20",
                "origin": "SFO",
                "destination": "JFK",
                "price": 300,
            }
        ],
        "passengers": [{"first_name": "A"}, {"first_name": "B"}],
        "payment_history": [],
        "created_at": "2024-05-14T16:00:00",
        "total_baggages": 2,
        "nonfree_baggages": 0,
        "insurance": "no",
    }
    state.last_reservation_id = "R1"
    state.flight_info["HAT001"] = {"origin": "SFO", "destination": "JFK"}
    state.flight_info["HAT002"] = {"origin": "JFK", "destination": "SFO"}
    state.flight_info["HAT003"] = {"origin": "JFK", "destination": "LAX"}
    state.flight_info["HAT004"] = {"origin": "LAX", "destination": "SFO"}
    return state
