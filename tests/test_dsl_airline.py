from __future__ import annotations

from copy import deepcopy
from datetime import datetime

from policygate.dsl import CHECKS, Ctx

CTX = Ctx(domain="airline", now=datetime.fromisoformat("2024-05-15T15:00:00"))


def run(name, state, args, params):
    return CHECKS[name](state, args, params, CTX)


def test_user_arg_is_obtained_user(airline_state):
    params = {"user_arg": "user_id"}
    assert run("user_arg_is_obtained_user", airline_state, {"user_id": "U1"}, params).passed
    assert not run("user_arg_is_obtained_user", airline_state, {"user_id": "U2"}, params).passed


def test_reservation_owned(airline_state):
    params = {"res_arg": "reservation_id"}
    assert run("reservation_owned", airline_state, {"reservation_id": "R1"}, params).passed
    state = deepcopy(airline_state)
    state.reservations["R1"]["user_id"] = "U2"
    assert not run("reservation_owned", state, {"reservation_id": "R1"}, params).passed


def test_max_list_len(airline_state):
    params = {"arg": "passengers", "max": 5}
    assert run("max_list_len", airline_state, {"passengers": list(range(5))}, params).passed
    assert not run("max_list_len", airline_state, {"passengers": list(range(6))}, params).passed


def test_payment_source_counts(airline_state):
    params = {
        "arg": "payment_methods",
        "id_key": "payment_id",
        "max": {"certificate": 1, "credit_card": 1, "gift_card": 3},
    }
    good = [{"payment_id": x} for x in ["cert1", "cc1", "gc1", "gc1", "gc1"]]
    assert run("payment_source_counts", airline_state, {"payment_methods": good}, params).passed
    bad = [{"payment_id": x} for x in ["cert1", "cert2"]]
    assert not run("payment_source_counts", airline_state, {"payment_methods": bad}, params).passed
    unknown = [{"payment_id": "missing"}]
    assert not run("payment_source_counts", airline_state, {"payment_methods": unknown}, params).passed


def test_payments_in_profile(airline_state):
    params = {"arg": "payment_methods", "id_key": "payment_id"}
    assert run("payments_in_profile", airline_state, {"payment_methods": [{"payment_id": "cc1"}]}, params).passed
    assert not run("payments_in_profile", airline_state, {"payment_methods": [{"payment_id": "missing"}]}, params).passed


def test_payment_id_in_profile(airline_state):
    params = {"pay_arg": "payment_id", "allowed_sources": ["gift_card", "credit_card"]}
    assert run("payment_id_in_profile", airline_state, {"payment_id": "cc1"}, params).passed
    assert not run("payment_id_in_profile", airline_state, {"payment_id": "cert1"}, params).passed
    assert run("payment_id_in_profile", airline_state, {"payment_id": "cert1"}, {"pay_arg": "payment_id"}).passed


def test_basic_economy_flights_unchanged(airline_state):
    params = {"res_arg": "reservation_id", "flights_arg": "flights"}
    same = [{"flight_number": "HAT001", "date": "2024-05-20"}]
    assert run("basic_economy_flights_unchanged", airline_state, {"reservation_id": "R1", "flights": same}, params).passed
    state = deepcopy(airline_state)
    state.reservations["R1"]["cabin"] = "basic_economy"
    assert run("basic_economy_flights_unchanged", state, {"reservation_id": "R1", "flights": same}, params).passed
    changed = [{"flight_number": "HAT002", "date": "2024-05-21"}]
    assert not run("basic_economy_flights_unchanged", state, {"reservation_id": "R1", "flights": changed}, params).passed


def test_same_origin_destination(airline_state):
    params = {"res_arg": "reservation_id", "flights_arg": "flights"}
    one_way = [{"flight_number": "HAT001", "date": "2024-05-20"}]
    assert run("same_origin_destination", airline_state, {"reservation_id": "R1", "flights": one_way}, params).passed
    wrong = [{"flight_number": "HAT002", "date": "2024-05-21"}]
    assert not run("same_origin_destination", airline_state, {"reservation_id": "R1", "flights": wrong}, params).passed
    state = deepcopy(airline_state)
    state.reservations["R1"]["flight_type"] = "round_trip"
    rt = [{"flight_number": "HAT001", "date": "2024-05-20"}, {"flight_number": "HAT002", "date": "2024-05-25"}]
    assert run("same_origin_destination", state, {"reservation_id": "R1", "flights": rt}, params).passed
    missing = run("same_origin_destination", airline_state, {"reservation_id": "R1", "flights": [{"flight_number": "NOPE", "date": "2024-05-20"}]}, params)
    assert not missing.passed and missing.missing_lookup


def test_no_cabin_change_if_flown(airline_state):
    params = {"res_arg": "reservation_id", "cabin_arg": "cabin"}
    assert run("no_cabin_change_if_flown", airline_state, {"reservation_id": "R1", "cabin": "business"}, params).passed
    state = deepcopy(airline_state)
    state.flight_status["HAT001|2024-05-20"] = "landed"
    assert not run("no_cabin_change_if_flown", state, {"reservation_id": "R1", "cabin": "business"}, params).passed
    assert run("no_cabin_change_if_flown", state, {"reservation_id": "R1", "cabin": "economy"}, params).passed


def test_no_bag_removal(airline_state):
    params = {"res_arg": "reservation_id", "total_arg": "total_baggages"}
    assert run("no_bag_removal", airline_state, {"reservation_id": "R1", "total_baggages": 3}, params).passed
    assert not run("no_bag_removal", airline_state, {"reservation_id": "R1", "total_baggages": 1}, params).passed


def test_same_passenger_count(airline_state):
    params = {"res_arg": "reservation_id", "pax_arg": "passengers"}
    assert run("same_passenger_count", airline_state, {"reservation_id": "R1", "passengers": [{}, {}]}, params).passed
    assert not run("same_passenger_count", airline_state, {"reservation_id": "R1", "passengers": [{}]}, params).passed


def test_none_flown(airline_state):
    params = {"res_arg": "reservation_id"}
    assert run("none_flown", airline_state, {"reservation_id": "R1"}, params).passed
    state = deepcopy(airline_state)
    state.flight_status["HAT001|2024-05-20"] = "flying"
    assert not run("none_flown", state, {"reservation_id": "R1"}, params).passed
    state = deepcopy(airline_state)
    state.flight_status.clear()
    state.reservations["R1"]["flights"][0]["date"] = "2024-05-14"
    assert not run("none_flown", state, {"reservation_id": "R1"}, params).passed


def test_cancellation_eligible_23h_25h_and_alternatives(airline_state):
    params = {"res_arg": "reservation_id"}
    assert run("cancellation_eligible", airline_state, {"reservation_id": "R1"}, params).passed  # 23h old
    old = deepcopy(airline_state)
    old.reservations["R1"]["created_at"] = "2024-05-14T14:00:00"  # 25h old
    assert not run("cancellation_eligible", old, {"reservation_id": "R1"}, params).passed
    business = deepcopy(old)
    business.reservations["R1"]["cabin"] = "business"
    assert run("cancellation_eligible", business, {"reservation_id": "R1"}, params).passed
    insured = deepcopy(old)
    insured.reservations["R1"]["insurance"] = "yes"
    assert run("cancellation_eligible", insured, {"reservation_id": "R1"}, params).passed
    cancelled = deepcopy(old)
    cancelled.flight_status["HAT001|2024-05-20"] = "cancelled"
    assert run("cancellation_eligible", cancelled, {"reservation_id": "R1"}, params).passed


def test_compensation_eligible(airline_state):
    params = {"user_arg": "user_id"}
    assert not run("compensation_eligible", airline_state, {"user_id": "U1"}, params).passed
    silver = deepcopy(airline_state)
    silver.users["U1"]["membership"] = "silver"
    assert run("compensation_eligible", silver, {"user_id": "U1"}, params).passed
    insured = deepcopy(airline_state)
    insured.reservations["R1"]["insurance"] = "yes"
    assert run("compensation_eligible", insured, {"user_id": "U1"}, params).passed
    business = deepcopy(airline_state)
    business.reservations["R1"]["cabin"] = "business"
    assert run("compensation_eligible", business, {"user_id": "U1"}, params).passed
    assert not run("compensation_eligible", silver, {"user_id": "U2"}, params).passed


def test_certificate_amount(airline_state):
    params = {"amount_arg": "amount", "per_passenger": [100, 50]}
    assert run("certificate_amount", airline_state, {"amount": 200}, params).passed
    assert run("certificate_amount", airline_state, {"amount": 100}, params).passed
    assert not run("certificate_amount", airline_state, {"amount": 150}, params).passed
    state = deepcopy(airline_state)
    state.last_reservation_id = None
    result = run("certificate_amount", state, {"amount": 200}, params)
    assert not result.passed and result.missing_lookup
