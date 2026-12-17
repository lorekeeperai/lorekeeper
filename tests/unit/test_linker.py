"""Tests for cross-repo linker."""

import pytest
from lorekeeper.models.schema import Component, CrossRepoEdge, HttpMatch
from lorekeeper.cross_repo.route_detector import (Route,
    normalize_path,
    route_qualified_name,
)
from lorekeeper.cross_repo.client_detector import (ClientCall,
    extract_path_from_url,
    extract_service_from_url,
)
from lorekeeper.cross_repo.linker import CrossRepoLinker
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.seams.join import HostResolution


def test_simple_link():
    """Test simple client-to-route linking."""
    routes = [
        Route(space_id="user-service",
            handler_qualified_name="users.api.get_user",
            method="GET",
            path="/api/users/{id}",
            file_path="users/api.py",
            line=10,
            framework="flask"
        )
    ]

    calls = [
        ClientCall(space_id="order-service",
            caller_qualified_name="orders.service.fetch_user",
            method="GET",
            url_pattern="http://user-service/api/users/123",
            file_path="orders/service.py",
            line=25,
            client_type="requests"
        )
    ]

    linker = CrossRepoLinker(routes, calls, {
        "user-service": "user-service",
        "order-service": "order-service"
    })

    result = linker.link_calls_to_routes()

    assert len(result.matched_edges) == 1
    edge = result.matched_edges[0]
    assert edge.from_id == "order-service::orders.service.fetch_user"
    # The edge lands on the ROUTE, not the handler. What the caller
    # addressed is `GET /api/users/{id}`; the handler is one HANDLED_BY hop past
    # it, so renaming `get_user` no longer moves this edge's target.
    assert edge.to_id == "user-service::route:GET:/api/users/{id}"
    assert edge.edge_type == "CALLS_REMOTE"


def test_method_mismatch():
    """Test that method mismatches are not linked."""
    routes = [
        Route(space_id="user-service",
            handler_qualified_name="users.api.get_user",
            method="GET",
            path="/api/users/{id}",
            file_path="users/api.py",
            line=10,
            framework="flask"
        )
    ]

    calls = [
        ClientCall(space_id="order-service",
            caller_qualified_name="orders.service.create_user",
            method="POST",
            url_pattern="http://user-service/api/users/123",
            file_path="orders/service.py",
            line=25,
            client_type="requests"
        )
    ]

    linker = CrossRepoLinker(routes, calls)
    result = linker.link_calls_to_routes()

    # Should not match due to method mismatch
    assert len(result.matched_edges) == 0
    # The identity *did* resolve (`user-service`), only the route did not, so this
    # is a pending edge rather than an unmatched call: it names the contract it is
    # waiting for and can resolve later. It must never fall through
    # to a path-only guess, which is what produced wrong edges previously.
    assert len(result.unmatched_calls) == 0
    assert len(result.pending_edges) == 1
    assert result.pending_edges[0].to_id is None
    assert result.pending_edges[0].from_id == "order-service::orders.service.create_user"


def test_path_normalization():
    """Test that different parameter styles are normalized."""
    routes = [
        Route(space_id="service",
            handler_qualified_name="api.handler",
            method="GET",
            path="/api/items/{item_id}",
            file_path="api.py",
            line=10,
            framework="fastapi"
        )
    ]

    calls = [
        ClientCall(space_id="client",
            caller_qualified_name="client.fetch",
            method="GET",
            url_pattern="http://service/api/items/456",
            file_path="client.py",
            line=20,
            client_type="requests"
        )
    ]

    linker = CrossRepoLinker(routes, calls, {"service": "service"})
    result = linker.link_calls_to_routes()

    # Should match despite different parameter styles
    assert len(result.matched_edges) == 1


def test_multiple_routes_same_path():
    """Test linking when multiple routes exist for same path."""
    routes = [
        Route(space_id="service",
            handler_qualified_name="api.get_item",
            method="GET",
            path="/api/items/{id}",
            file_path="api.py",
            line=10,
            framework="flask"
        ),
        Route(space_id="service",
            handler_qualified_name="api.update_item",
            method="PUT",
            path="/api/items/{id}",
            file_path="api.py",
            line=20,
            framework="flask"
        )
    ]

    calls = [
        ClientCall(space_id="client",
            caller_qualified_name="client.get",
            method="GET",
            url_pattern="http://service/api/items/123",
            file_path="client.py",
            line=15,
            client_type="requests"
        ),
        ClientCall(space_id="client",
            caller_qualified_name="client.update",
            method="PUT",
            url_pattern="http://service/api/items/123",
            file_path="client.py",
            line=25,
            client_type="requests"
        )
    ]

    linker = CrossRepoLinker(routes, calls, {"service": "service"})
    result = linker.link_calls_to_routes()

    assert len(result.matched_edges) == 2

    # Same path, different verbs: the method is part of the route's identity, so
    # the two calls land on two distinct route nodes.
    get_edge = [e for e in result.matched_edges if 'get' in e.from_id.lower()][0]
    assert get_edge.to_id == "service::route:GET:/api/items/{id}"

    put_edge = [e for e in result.matched_edges if 'update' in e.from_id.lower()][0]
    assert put_edge.to_id == "service::route:PUT:/api/items/{id}"


def test_statistics():
    """Test that statistics are computed correctly."""
    routes = [
        Route("s1", "h1", "GET", "/api/a", "f.py", 1, "flask"),
        Route("s1", "h2", "POST", "/api/b", "f.py", 2, "flask")
    ]

    calls = [
        ClientCall("s2", "c1", "GET", "http://s1/api/a", "c.py", 1, "requests"),
        # Identity resolves to s1, which exposes no /api/x: pending, not matched.
        ClientCall("s2", "c2", "GET", "http://s1/api/x", "c.py", 2, "requests"),
        # No identity at all - a relative path names no service, so there is
        # nothing a pending edge could be waiting for.
        ClientCall("s2", "c3", "GET", "/api/a", "c.py", 3, "requests"),
    ]

    linker = CrossRepoLinker(routes, calls, {"s1": "s1", "s2": "s2"})
    result = linker.link_calls_to_routes()

    assert result.statistics['total_calls'] == 3
    assert result.statistics['matched_calls'] == 1
    assert result.statistics['pending_calls'] == 1
    assert result.statistics['unmatched_calls'] == 1
    assert result.statistics['total_routes'] == 2
    assert result.statistics['match_rate'] == pytest.approx(1 / 3)


# --- service identity from a real URL parser -------------------------------


@pytest.mark.parametrize("url, expected",
    [
        # The four shapes the old `https?://([a-zA-Z0-9-]+)/` regex returned None
        # for. Each is a form real service URLs actually take; Train Ticket only
        # avoided them because getServiceUrl(name) emits "http://" + name.
        ("http://ts-order-service:12031/api/v1/orders", "ts-order-service"),
        ("http://payment-service", "payment-service"),
        ("http://payment_service/", "payment_service"),
        ("https://payment.internal.example.com/api", "payment.internal.example.com"),
        # Shapes that must stay identity-less.
        ("http://localhost:8080/api/users", None),
        ("http://127.0.0.1:8080/api/users", None),
        ("http://192.168.10.4/api", None),
        ("http://[::1]:8080/api", None),
        ("/api/users", None),
        ("api/users", None),
        ("{url}/api/v1/contactservice/preserve", None),
        ("http://${SERVICE_HOST}/api", None),
        ("ftp://payment-service/file", None),
        # Hostnames are case-insensitive, so the identity is normalized.
        ("http://Payment-Service/API", "payment-service"),
    ],
)
def test_service_identity_from_url(url, expected):
    assert extract_service_from_url(url) == expected


@pytest.mark.parametrize("url, expected",
    [
        ("http://ts-order-service:12031/api/v1/orders", "/api/v1/orders"),
        # An authority with no path addresses the service root.
        ("http://payment-service", "/"),
        # Query and fragment are not part of what a route declares.
        ("http://svc/api/x?y=1", "/api/x"),
        ("/api/x?y=1#frag", "/api/x"),
        # Nothing recoverable: returned unchanged so it stays visibly unresolved.
        ("{url}/api/preserve", "{url}/api/preserve"),
    ],
)
def test_path_from_url(url, expected):
    assert extract_path_from_url(url) == expected


def test_ported_url_resolves_to_parameterized_route():
    """`http://svc-b:8080/api/users/123` must reach svc-b's `/api/users/{id}`.

    Previously this produced zero edges for two compounding reasons: the port
    stopped the identity resolving at all, and `build_route_index` normalized by
    different rules than the lookup, so the parameterized route was unreachable
    even when the identity did resolve.
    """
    routes = [
        Route("svc-b", "svc.api.get_user", "GET", "/api/users/{id}", "api.py", 3, "flask")
    ]
    calls = [
        ClientCall("svc-a", "svc.client.fetch", "GET",
            "http://svc-b:8080/api/users/123", "client.py", 9, "requests",
        )
    ]
    result = CrossRepoLinker(routes, calls, {"svc-a": "svc-a", "svc-b": "svc-b"}).link_calls_to_routes()

    assert len(result.matched_edges) == 1
    assert result.matched_edges[0].to_id == "svc-b::route:GET:/api/users/{id}"
    assert result.matched_edges[0].confidence == pytest.approx(1.0)


# --- a contradicting identity is never overridden ---------------------------


def test_identity_that_finds_no_route_never_matches_another_service():
    """A call naming service A must not produce an edge into service B.

    This is the actively-wrong-edge case: with a path-only fallback, a call to
    `http://payment-service/api/users` produced an edge into
    `billing-service::billing.handlers.charge` at confidence 0.7, because
    billing-service happened to serve the same path.
    """
    routes = [
        Route("billing-service", "billing.handlers.charge", "GET",
            "/api/users", "handlers.py", 1, "flask",
        )
    ]
    calls = [
        ClientCall("order-service", "orders.svc.load", "GET",
            "http://payment-service/api/users", "svc.py", 5, "requests",
        )
    ]
    result = CrossRepoLinker(routes, calls,
        {"billing-service": "billing-service", "order-service": "order-service",
         "payment-service": "payment-service"},
    ).link_calls_to_routes()

    assert result.matched_edges == []
    # The seam is not discarded: it becomes a pending edge naming what it waits for.
    assert len(result.pending_edges) == 1
    pending = result.pending_edges[0]
    assert pending.to_id is None
    assert "payment-service" in pending.evidence
    assert "billing" not in pending.evidence


# --- same-space guard ------------------------------------------------------


def test_no_edge_into_the_callers_own_space():
    """An intra-space CALLS_REMOTE would contradict the intra-repo CALLS graph.

    Candidates come from the *other* spaces. Both orderings of the
    route list are checked because the old code's behaviour depended on it: one
    order matched an unrelated space, the reverse matched the caller's own.
    """
    own_route = Route("app", "app.api.get_users", "GET", "/api/users", "api.py", 4, "flask"
    )
    other_route = Route("unrelated", "other.api.get_users", "GET", "/api/users", "api.py", 4, "flask"
    )
    calls = [
        ClientCall("app", "app.client.fetch", "GET",
            "http://localhost:8080/api/users", "client.py", 11, "requests",
        )
    ]
    for routes in ([own_route, other_route], [other_route, own_route]):
        result = CrossRepoLinker(routes, calls, {"app": "app", "unrelated": "unrelated"}
        ).link_calls_to_routes()
        # localhost names no service, so there is nothing to match at all.
        assert result.matched_edges == []
        assert len(result.unmatched_calls) == 1

    # And when the URL names the caller's own space explicitly, still no edge.
    self_calls = [
        ClientCall("app", "app.client.fetch", "GET",
            "http://app/api/users", "client.py", 11, "requests",
        )
    ]
    result = CrossRepoLinker([own_route, other_route], self_calls,
        {"app": "app", "unrelated": "unrelated"},
    ).link_calls_to_routes()
    assert result.matched_edges == []
    assert len(result.pending_edges) == 1


# --- one normalizer, correct order -----------------------------------------


def test_index_and_lookup_share_one_normalizer():
    """Index keys must be produced by the same rules as the lookup key.

    They were not: the deleted `build_route_index` applied only `{id}`/`:id`, so a
    `<id>` route or one with a trailing slash was stored under a key the lookup
    never generated. There is now one function, and the index is keyed by it.
    """
    routes = [
        Route("s", "h1", "GET", "/api/users/<int:user_id>", "a.py", 1, "flask"),
        Route("s", "h2", "GET", "/api/items/:itemId/", "a.js", 2, "express"),
    ]
    index = CrossRepoLinker(routes, [], {"s": "s"}).service_route_index["s"]
    assert set(index) == {"/api/users/*", "/api/items/*"}
    assert all(normalize_path(r.path) in index for r in routes)


@pytest.mark.parametrize("path, expected",
    [
        ("/api/users/{id}", "/api/users/*"),
        ("/api/users/:id", "/api/users/*"),
        ("/api/users/<id>", "/api/users/*"),
        # The order bug: `:[^/]+` before `<[^>]+>` produced '/api/users/<int*',
        # consuming the closing '>' and leaving a string the segment comparison
        # does not recognise as a wildcard.
        ("/api/users/<int:user_id>", "/api/users/*"),
        ("/api/x?y=1", "/api/x"),
        ("/api/x#frag", "/api/x"),
        ("/api/users/", "/api/users"),
        ("/", "/"),
    ],
)
def test_normalize_path(path, expected):
    assert normalize_path(path) == expected


def test_typed_converter_and_query_string_match_their_routes():
    """`<int:user_id>` and `/api/x?y=1` must each reach their route."""
    routes = [
        Route("svc", "app.get_user", "GET", "/api/users/<int:user_id>", "app.py", 3, "flask"),
        Route("svc", "app.get_x", "GET", "/api/x", "app.py", 8, "flask"),
    ]
    calls = [
        ClientCall("cli", "c.a", "GET", "http://svc/api/users/42", "c.py", 1, "requests"),
        ClientCall("cli", "c.b", "GET", "http://svc/api/x?y=1", "c.py", 2, "requests"),
    ]
    result = CrossRepoLinker(routes, calls, {"svc": "svc", "cli": "cli"}).link_calls_to_routes()

    assert len(result.matched_edges) == 2
    # The route ID keeps the path **as declared**: normalization is the
    # matching step's job, so `<int:user_id>` survives into the node's identity
    # and the node stays greppable by the string the source actually contains.
    assert {e.to_id for e in result.matched_edges} == {
        "svc::route:GET:/api/users/<int:user_id>",
        "svc::route:GET:/api/x",
    }


# --- determinism -----------------------------------------------------------


def test_reversed_route_order_yields_an_identical_edge_set():
    """Reversing the input must not change any edge, not merely their order.

    `routes[0]` with ordering inherited from `list_spaces()` meant the same corpus
    produced a different edge *target* depending on S3 key order. Both candidate
    routes below are reachable from the call's wildcard, so this is the genuine
    ambiguity the old code resolved arbitrarily.
    """
    routes = [
        Route("svc", "api.tickets", "POST", "/api/order/tickets", "a.py", 1, "spring"),
        Route("svc", "api.admin", "POST", "/api/order/admin", "a.py", 2, "spring"),
    ]
    calls = [
        ClientCall("cli", "c.delete_order", "POST",
            "http://svc/api/order/{orderId}", "c.py", 7, "resttemplate",
        )
    ]
    name_map = {"svc": "svc", "cli": "cli"}

    forward = CrossRepoLinker(routes, calls, name_map).link_calls_to_routes()
    reverse = CrossRepoLinker(list(reversed(routes)), calls, name_map).link_calls_to_routes()

    assert [e.model_dump() for e in forward.matched_edges] == [
        e.model_dump() for e in reverse.matched_edges
    ]
    # The ambiguity is recorded rather than hidden, and scored below a clean match.
    assert len(forward.ambiguous_calls) == 1
    assert len(forward.ambiguous_calls[0][1]) == 2
    assert "ambiguous" in forward.matched_edges[0].evidence
    assert forward.matched_edges[0].confidence < 1.0


# --- endpoints resolve against the component set ---------------------------


def _component(space_id: str, qualified_name: str, comp_id: str) -> Component:
    return Component(id=comp_id,
        type="method",
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        file_path="src/main/java/X.java",
        start_line=1,
        language="java",
        space_id=space_id,
    )


def _route_component(space_id: str, method: str, path: str) -> Component:
    """A route node as the AST walk emits one, named the same way."""
    qualified_name = route_qualified_name(method, path)
    return Component(id=f"{space_id}::{qualified_name}",
        type="route",
        name=f"{method} {path}",
        qualified_name=qualified_name,
        file_path="src/main/java/X.java",
        start_line=1,
        language="java",
        space_id=space_id,
        framework="spring",
    )


def test_endpoints_resolve_against_component_set_under_suffixed_ids():
    """Edge endpoints must be *resolved*, never built by string concatenation.

    Component IDs carry a signature discriminator
    (`...queryForTravel#2:b55aef`), so `f"{space_id}::{qualified_name}"` names
    nothing and every synthesized endpoint dangles - the traversal drops the hop
    silently, which is the failure the detector fix had just closed. The IDs below carry that
    suffix, and the test asserts resolution finds them *without* the linker
    knowing the suffix format: the lookup is on the `space_id`/`qualified_name`
    fields, so it holds under any scheme.
    """
    caller_id = "ts-preserve-service::preserve.service.PreserveServiceImpl.preserve#3:9f10ab"
    handler_id = "ts-basic-service::fdse.microservice.controller.BasicController.queryForTravel#2:b55aef"
    route_path = "/api/v1/basicservice/basic/travel"
    route_id = f"ts-basic-service::{route_qualified_name('POST', route_path)}"
    components = [
        _component("ts-preserve-service", "preserve.service.PreserveServiceImpl.preserve", caller_id),
        _component("ts-basic-service", "fdse.microservice.controller.BasicController.queryForTravel", handler_id),
        _route_component("ts-basic-service", "POST", route_path),
    ]
    routes = [
        Route("ts-basic-service",
            "fdse.microservice.controller.BasicController.queryForTravel",
            "POST", route_path, "BasicController.java", 36, "spring",
        )
    ]
    calls = [
        ClientCall("ts-preserve-service", "preserve.service.PreserveServiceImpl.preserve", "POST",
            "http://ts-basic-service/api/v1/basicservice/basic/travel",
            "PreserveServiceImpl.java", 129, "resttemplate",
        )
    ]
    name_map = {c.space_id: c.space_id for c in components}

    result = CrossRepoLinker(routes, calls, name_map, components=components).link_calls_to_routes()

    assert len(result.matched_edges) == 1
    edge = result.matched_edges[0]
    assert edge.from_id == caller_id
    # Resolved to the *route* node - and resolved, not synthesized: the
    # record carries no ID here, so the lookup went through the component set on
    # the (space_id, qualified_name) fields, which is what makes this hold under
    # any ID scheme.
    assert edge.to_id == route_id
    # The merge-safety property: no endpoint dangles.
    component_ids = {c.id for c in components}
    assert {edge.from_id, edge.to_id} <= component_ids
    assert result.statistics["unresolved_endpoints"] == 0


def test_endpoint_id_carried_on_the_seam_record_wins():
    """The production path carries the ID on the record, bound at ingest.

    That keeps linking a join over seam records with no knowledge-base
    reads, and it must take precedence over any reconstruction. The ID
    that matters on the route side is ``route_component_id`` - stamped by the walk
    that created the node - and it must be used even when the (now irrelevant)
    handler ID is also present.
    """
    handler_id = "svc-b::svc.api.get_user#1:aa11bb"
    route_id = "svc-b::route:GET:/api/users/{id}"
    caller_id = "svc-a::svc.client.fetch#0:cc22dd"
    routes = [
        Route("svc-b", "svc.api.get_user", "GET", "/api/users/{id}", "api.py", 3, "flask",
            handler_component_id=handler_id,
            route_component_id=route_id,
        )
    ]
    calls = [
        ClientCall("svc-a", "svc.client.fetch", "GET", "http://svc-b/api/users/7",
            "client.py", 9, "requests", caller_component_id=caller_id,
        )
    ]
    result = CrossRepoLinker(routes, calls, {"svc-a": "svc-a", "svc-b": "svc-b"}).link_calls_to_routes()

    assert len(result.matched_edges) == 1
    assert result.matched_edges[0].from_id == caller_id
    assert result.matched_edges[0].to_id == route_id
    assert result.statistics["unresolved_endpoints"] == 0


def test_route_id_survives_a_handler_rename():
    """The whole point of retargeting: a handler rename must not move the edge.

    Aiming CALLS_REMOTE at the handler made every rename look like the endpoint had
    been deleted - the old target vanished from the component set and the edge
    dangled, while the *contract* the caller depends on had not changed at all.
    """
    call = ClientCall("svc-a", "svc.client.fetch", "GET", "http://svc-b/api/users/7",
        "client.py", 9, "requests",
    )
    name_map = {"svc-a": "svc-a", "svc-b": "svc-b"}

    def edge_for(handler: str) -> str:
        components = [
            _component("svc-a", "svc.client.fetch", "svc-a::svc.client.fetch#0"),
            _component("svc-b", handler, f"svc-b::{handler}#1"),
            _route_component("svc-b", "GET", "/api/users/{id}"),
        ]
        routes = [Route("svc-b", handler, "GET", "/api/users/{id}", "api.py", 3, "flask")]
        result = CrossRepoLinker(routes, [call], name_map, components=components
        ).link_calls_to_routes()
        assert len(result.matched_edges) == 1
        return result.matched_edges[0].to_id

    assert edge_for("svc.api.get_user") == edge_for("svc.api.fetch_user_by_id")


def test_unresolved_endpoint_is_counted_not_hidden():
    """With no component to bind to, the fallback form is used *and* counted."""
    routes = [Route("svc-b", "svc.api.get_user", "GET", "/api/users", "api.py", 3, "flask")]
    calls = [
        ClientCall("svc-a", "svc.client.fetch", "GET", "http://svc-b/api/users", "c.py", 9, "requests")
    ]
    result = CrossRepoLinker(routes, calls, {"svc-a": "svc-a", "svc-b": "svc-b"}).link_calls_to_routes()

    assert len(result.matched_edges) == 1
    assert result.statistics["unresolved_endpoints"] == 2


def test_feign_client_resolves_to_the_named_services_route():
    """A declared Feign target resolves service-matched, not by path.

    End to end over the extractor: the ``@FeignClient`` name *is* the identity, so the
    edge lands on the route component in that service at full confidence, with both
    endpoints resolved to real component IDs rather than synthesized.
    """
    extractor = get_extractor("java")
    caller = extractor.extract_all("PaymentClient.java",
        "order-service",
        b"""
package com.example.order;
@FeignClient(name = "payment-service")
interface PaymentClient {
    @GetMapping("/api/v1/payment/{id}")
    Payment getPayment(@PathVariable String id);
}
""",
    )
    servant = extractor.extract_all("PaymentController.java",
        "payment-service",
        b"""
package com.example.payment;
@RestController
@RequestMapping("/api/v1/payment")
class PaymentController {
    @GetMapping("/{id}")
    public Payment get(@PathVariable String id) { return null; }
}
""",
    )

    result = CrossRepoLinker(servant.routes,
        caller.client_calls,
        {"order-service": "order-service", "payment-service": "payment-service"},
        components=list(caller.components) + list(servant.components),
    ).link_calls_to_routes()

    assert len(result.matched_edges) == 1
    edge = result.matched_edges[0]
    assert edge.to_id == "payment-service::" + route_qualified_name("GET", "/api/v1/payment/{id}")
    assert edge.confidence == 1.0
    assert result.statistics["unresolved_endpoints"] == 0

    known_ids = {c.id for c in (*caller.components, *servant.components)}
    assert {edge.from_id, edge.to_id} <= known_ids


# --- a placeholder host is its own population ---------------------------------


def _placeholder_calls():
    return [
        ClientCall("order", "orders.client.pay", "POST",
            "http://${PAYMENT_SERVICE_URL}/api/pay", "c.py", 1, "requests",
        ),
        ClientCall("order", "orders.client.list", "GET", "{url}/api/list", "c.py", 2, "requests"),
        ClientCall("order", "orders.client.any", "GET", "{expr}", "c.py", 3, "requests"),
        # The remainder: no identity at all, and no hole standing in for one.
        ClientCall("order", "orders.client.rel", "GET", "/api/local", "c.py", 4, "requests"),
        ClientCall("order", "orders.client.loop", "GET",
            "http://localhost:8080/api/x", "c.py", 5, "requests",
        ),
        ClientCall("order", "orders.client.ip", "GET", "http://10.0.0.4/api/x", "c.py", 6,
            "requests",
        ),
    ]


def test_a_placeholder_host_is_an_unresolved_seam_not_an_unmatched_call():
    """Unmatched used to hold relative paths, local hosts, IPs *and* placeholder
    hosts, undistinguished. A placeholder is a seam naming what it waits for, so it
    is split out; the remainder is genuinely "no identity at all"."""
    result = CrossRepoLinker([], _placeholder_calls(), {"order": "order"}).link_calls_to_routes()

    assert result.matched_edges == [] and result.pending_edges == []
    assert [c.caller_qualified_name for c in result.unmatched_calls] == [
        "orders.client.rel", "orders.client.loop", "orders.client.ip",
    ]
    assert result.statistics["placeholder_calls"] == 3
    assert result.statistics["unmatched_calls"] == 3

    by_caller = {e.from_id: e for e in result.placeholder_edges}
    pay = by_caller["order::orders.client.pay"]
    assert pay.to_id is None and pay.confidence == 0.0
    assert pay.edge_type == "CALLS_REMOTE"
    # Read off the AST, nothing guessed - the topic linker's precedent.
    assert pay.source == "ast"
    assert pay.match.placeholder == "${PAYMENT_SERVICE_URL}"
    assert pay.match.variable == "PAYMENT_SERVICE_URL"
    assert pay.evidence == (
        "unresolved: POST http://${PAYMENT_SERVICE_URL}/api/pay - host is the placeholder "
        "${PAYMENT_SERVICE_URL}, no literal identity"
    )
    assert by_caller["order::orders.client.list"].match.variable == "url"
    assert by_caller["order::orders.client.any"].match.placeholder == "{expr}"
    assert by_caller["order::orders.client.any"].match.variable is None


def test_the_owner_shard_carries_its_placeholder_seams_and_relinks_them_identically():
    """Persisted exactly as pending edges are, and the shard is the re-link input."""
    from lorekeeper.cross_repo.linker import create_cross_repo_edges_file

    foreign = ClientCall("billing", "billing.client.x", "GET", "{base}/api/x", "b.py", 1,
        "requests",
    )
    calls = _placeholder_calls() + [foreign]
    shard = create_cross_repo_edges_file([], calls, {"order": "order"}, owner_space_id="order")

    placeholder_edges = [e for e in shard.edges if e.source == "ast"]
    assert [e.from_id for e in placeholder_edges] == [
        "order::orders.client.pay", "order::orders.client.list", "order::orders.client.any",
    ]
    # The remainder is still carried, as pending edges with no hole.
    remainder = [e for e in shard.edges if e.source == "heuristic"]
    assert len(remainder) == 3 and all(e.match.placeholder is None for e in remainder)

    rebuilt = [ClientCall.from_edge("order", e) for e in shard.edges]
    again = create_cross_repo_edges_file([], rebuilt, {"order": "order"}, owner_space_id="order")
    assert again.edges == shard.edges

    # Unowned in-memory runs keep the population whole, like `pending_edges`.
    unowned = create_cross_repo_edges_file([], calls, {"order": "order"})
    assert sorted(e.from_id for e in unowned.edges) == sorted(
        [e.from_id for e in placeholder_edges] + ["billing::billing.client.x"]
    )


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


# --- resolved_by provenance and the confidence cap ------------------------------------


def _resolving_linker(resolution: HostResolution | None) -> CrossRepoLinker:
    routes = [Route(space_id="order", handler_qualified_name="orders.api.create", method="POST",
        path="/api/orders", file_path="o.py", line=1, framework="flask",
    )]
    calls = [ClientCall("travel", "travel.client.book", "POST", "http://${ORDER_URL}/api/orders",
        "t.py", 1, "requests",
    )]
    return CrossRepoLinker(routes, calls, {"order": "order", "travel": "travel"},
        host_resolver=(lambda call, match: resolution) if resolution is not None else None,
    )


def test_linker_stamps_resolved_by_and_caps_confidence() -> None:
    resolution = HostResolution("ORDER_URL", HttpMatch(service="order", method="POST",
        path="/api/orders"), "inferred: ORDER_URL by name", ("config", "name-heuristic"),
        rung="name-heuristic", confidence_cap=0.5,
    )
    (edge,) = _resolving_linker(resolution).link_calls_to_routes().matched_edges
    assert edge.resolved_by == "name-heuristic"
    assert edge.confidence == 0.5
    assert edge.source == "inferred"


def test_a_resolution_without_a_cap_keeps_the_calculated_confidence() -> None:
    resolution = HostResolution("ORDER_URL", HttpMatch(service="order", method="POST",
        path="/api/orders"), "inferred", ("config",), rung="config",
    )
    (edge,) = _resolving_linker(resolution).link_calls_to_routes().matched_edges
    assert (edge.resolved_by, edge.confidence, edge.source) == ("config", 1.0, "inferred")


def test_edge_without_resolution_has_no_resolved_by() -> None:
    result = CrossRepoLinker(
        [Route(space_id="user-service", handler_qualified_name="u.get", method="GET",
            path="/api/users/{id}", file_path="u.py", line=1, framework="flask")],
        [ClientCall("order-service", "o.fetch", "GET", "http://user-service/api/users/1",
            "o.py", 1, "requests")],
        {"user-service": "user-service", "order-service": "order-service"},
    ).link_calls_to_routes()
    (edge,) = result.matched_edges
    assert edge.resolved_by is None and edge.source == "heuristic"
    # A placeholder edge never resolved carries none either.
    (placeholder,) = _resolving_linker(None).link_calls_to_routes().placeholder_edges
    assert placeholder.resolved_by is None


def test_persisted_edge_without_resolved_by_reads_as_none() -> None:
    old = {"from_id": "a::x", "to_id": "b::route:GET:/x", "edge_type": "CALLS_REMOTE",
        "match": {"mechanism": "http", "service": "b", "method": "GET", "path": "/x"},
        "confidence": 1.0, "source": "heuristic", "evidence": "GET http://b/x -> /x",
    }
    edge = CrossRepoEdge.model_validate(old)
    assert edge.resolved_by is None
