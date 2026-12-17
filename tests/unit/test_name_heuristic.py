"""The name heuristic - a service named by the variable that holds its host.

The last rung of the host chain (spec section 8.1). A variable's own name is the
weakest evidence there is, so the rung only ever answers when exactly one declared
service fits; two that fit are a tie, reported and never picked.
"""

from __future__ import annotations

import pytest

from lorekeeper.seams.name_heuristic import (
    CLIENT_PREFIXES,
    HOST_SUFFIXES,
    NameMatch,
    candidates,
    match_service,
    normalise,
)


@pytest.mark.parametrize("variable,services,expected", [
    ("ORDER_SERVICE_URL", ["order-service", "payment"], "order-service"),
    ("CENTRAL_LEDGER_URL", ["central-ledger"], "central-ledger"),  # a generic shape, not a token under lorekeeper/
    ("REACT_APP_API_URL", ["api"], "api"),
    ("Config.ORDER_URL", ["order"], "order"),
    ("this.apiBaseUrl", ["api"], None),
    ("SWITCH_ENDPOINT", ["central-ledger"], None),
])
def test_match_service(variable, services, expected):
    m = match_service(variable, services)
    assert (m.service if m else None) == expected


def test_tie_is_reported_not_picked():
    m = match_service("API_GATEWAY_URL", ["api", "api-gateway", "apigateway"])
    assert m is not None
    # both normalise to apigateway: a tie of two; "api" is not a candidate
    assert m.service is None and set(m.tied) == {"api-gateway", "apigateway"}


def test_the_tables_are_the_generic_conventions_in_order():
    assert CLIENT_PREFIXES == ("REACT_APP_", "VITE_", "NEXT_PUBLIC_", "NUXT_", "VUE_APP_",
        "EXPO_PUBLIC_")
    assert HOST_SUFFIXES == ("_BASE_URL", "_API_URL", "_SERVICE_URL", "_URL", "_URI",
        "_ENDPOINT", "_HOST", "_HOSTNAME", "_ADDR", "_ADDRESS", "_SVC", "_SERVICE", "_API")


def test_normalise_drops_separators_and_case():
    assert normalise("Order-Service_v2.api") == "orderservicev2api"


def test_candidates_strip_a_prefix_then_a_suffix_and_name_the_rule():
    assert candidates("REACT_APP_ORDER_LINE_URL") == [
        ("order-line", "prefix REACT_APP_, suffix _URL"),
        ("orderline", "prefix REACT_APP_, suffix _URL"),
        ("order_line", "prefix REACT_APP_, suffix _URL"),
    ]


def test_candidates_take_the_last_dotted_segment():
    assert candidates("__ENV.PAYMENT_HOST") == [("payment", "suffix _HOST")]


def test_longest_suffix_comes_first_and_the_shorter_one_is_still_tried():
    """`_SERVICE_URL` and `_URL` both end `ORDER_SERVICE_URL`: each stripped once."""
    assert [c for c, _ in candidates("ORDER_SERVICE_URL")] == [
        "order", "order-service", "orderservice", "order_service",
    ]
    assert candidates("ORDER_SERVICE_URL")[0][1] == "suffix _SERVICE_URL"


def test_a_name_with_no_prefix_or_suffix_is_tried_as_written():
    assert candidates("LEDGER") == [("ledger", "as written")]


@pytest.mark.parametrize("variable", ["this.apiBaseUrl", "orderUrl", "Order_Url", "url",
    "order.service.url", "_URL", "REACT_APP_", ""])
def test_camel_lower_mixed_or_empty_remainders_yield_nothing(variable):
    assert candidates(variable) == []


def test_two_suffix_readings_naming_two_services_are_a_tie():
    m = match_service("ORDER_SERVICE_URL", ["order", "order-service"])
    assert m == NameMatch(service=None, rule="suffix _SERVICE_URL",
        tied=("order", "order-service"))


def test_the_matched_rule_is_the_one_that_found_the_service():
    m = match_service("ORDER_SERVICE_URL", ["order-service"])
    assert m == NameMatch(service="order-service", rule="suffix _URL", tied=())


def test_no_service_names_or_no_match_is_none():
    assert match_service("ORDER_URL", []) is None
    assert match_service("ORDER_URL", ["payment"]) is None
