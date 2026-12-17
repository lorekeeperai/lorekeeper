"""The reference predicates - the ladder's candidate shapes, pinned.

The identifier-shape predicate and the token census are behavior contracts: a
drift changes which names the ladder sees, so both are pinned here exactly.
"""

from lorekeeper.ingestion.documents.base import Block, EndpointRef, SymbolRef
from lorekeeper.ingestion.documents.references import (endpoint_refs_in,
    host_candidate_of,
    is_identifier_shaped,
    jira_key_of,
    symbol_refs_in,
    token_census,
)


def test_identifier_shape_admits_service_tokens_and_rejects_prose() -> None:
    # Single whitespace-free token, 2-64 chars, a lowercase letter AND one of
    # - _ . , not purely numeric (the spec's pinned definition).
    for token in ("pay-svc", "ts-order-service", "billing_core", "svc.internal"):
        assert is_identifier_shaped(token), token
    for token in ("true", "GET", "payments", "OrderClient", "12-34", "a", "-x-",
                  "two words", "x" * 65):
        assert not is_identifier_shaped(token), token


def test_token_census_is_lowercased_deduped_sorted_and_covers_code_blocks() -> None:
    blocks = [
        Block(kind="paragraph", level=None, text="Call Pay-Svc twice, pay-svc."),
        Block(kind="code", level=None, text="```yaml\nname: pay-svc\n```"),
    ]
    census = token_census(blocks)
    assert census == sorted(set(census))
    assert "pay-svc" in census and "call" in census and "name" in census
    assert "Pay-Svc" not in census  # lowercased
    # Punctuation never rides a token.
    assert all(not t.endswith((".", "-", "_")) for t in census)


def test_endpoint_refs_capture_method_and_path() -> None:
    assert endpoint_refs_in("GET /orders and POST /api/v1/refunds/{id}") == [
        EndpointRef(method="GET", path="/orders"),
        EndpointRef(method="POST", path="/api/v1/refunds/{id}"),
    ]
    assert endpoint_refs_in("get /orders") == []          # verbs are uppercase
    assert endpoint_refs_in("GET orders") == []           # a path starts with /


def test_symbol_refs_need_three_segments() -> None:
    # >= 2 dots: filters the source.json / package.json shapes that would spam
    # the pending-symbol population.
    assert symbol_refs_in("billing.core.RefundPolicy") == [
        SymbolRef(qualified_name="billing.core.RefundPolicy")
    ]
    assert symbol_refs_in("source.json and a.b") == []


def test_jira_key_rides_browse_links_only() -> None:
    assert jira_key_of("https://x.atlassian.net/browse/LK-99") == "LK-99"
    assert jira_key_of("https://x.atlassian.net/wiki/pages/1") is None


def test_host_candidate_is_the_first_dns_label() -> None:
    assert host_candidate_of("http://pay-svc.internal:8080/orders") == "pay-svc"
    assert host_candidate_of("http://localhost:8080/x") is None
    assert host_candidate_of("http://10.0.0.1/x") is None
    assert host_candidate_of("/relative/path") is None
