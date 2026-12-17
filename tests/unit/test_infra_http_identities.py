"""The hostnames an infra space owns, beyond API Gateway v2.

TD26 is the rule: an infra space answers an HTTP call only for a hostname it
*owns* - and before U7 that meant an API Gateway v2 name or custom domain. Ingress
hosts, Gateway API hostnames, ALB host conditions, Route 53 records and CloudFront
aliases are hostnames an infra space owns too. Most of them are lists or repeated
blocks, which the one-literal-per-attribute read could not see; the list-aware
reader (`identity_literals`) is what reads them.

Ruling R43 keeps them apart from `gateway`: a `gateway` (an API Gateway's name or
domain, REST or v2) fronts the `route` nodes the space declares (TD25), so a call to
it is offered those routes; a `hostname` forwards to Services the space does not
model as routes, so a call to it knows its identity and is offered NO route - it is
a pending edge, never a confident one onto some API Gateway route that happens to
share the path.

Two things U7 must not do: invent a route (an Ingress path is a prefix forwarded to
a Service, not a contract - a call to an Ingress host is a *pending* edge), and let
a hostname make the infra space the target for a service a code space is.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import tree_sitter_hcl
from tree_sitter import Language, Node, Parser

from lorekeeper.cli import _link_spaces
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.ingestion.languages.terraform import (
    block_body,
    declared_hosts,
    identity_literals,
    iter_top_level_blocks,
    owned_identities,
)
from lorekeeper.models.schema import KnowledgeBase, SpaceDeclarations

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
INFRA = "infra@main"
GATEWAY_TF = FIXTURES / "terraform/envs/prod/gateway.tf"


def _body(source: str) -> Node:
    """The body of the one resource block in ``source``."""
    root = Parser(Language(tree_sitter_hcl.language())).parse(source.encode()).root_node
    body = block_body(next(iter_top_level_blocks(root)))
    assert body is not None
    return body


# --- the list-aware reader ---------------------------------------------------------


def test_a_scalar_path_reads_one_literal_as_before():
    assert identity_literals(_body('resource "t" "n" { name = "a.example" }'), "name") == [
        "a.example"
    ]
    assert identity_literals(_body('resource "t" "n" { name = var.n }'), "name") == []
    assert identity_literals(_body('resource "t" "n" { other = "x" }'), "name") == []


def test_a_list_path_reads_every_literal_member():
    body = _body('resource "t" "n" { aliases = ["a.example", "b.example", "a.example"] }')
    # Deduped, source order.
    assert identity_literals(body, "aliases[]") == ["a.example", "b.example"]
    # Without `[]` a list is not a scalar: nothing.
    assert identity_literals(body, "aliases") == []


def test_a_partial_list_yields_the_literals_it_holds():
    body = _body(
        'resource "t" "n" { aliases = ["a.example", "${var.env}.example", local.host,'
        ' "b.example"] }'
    )
    assert identity_literals(body, "aliases[]") == ["a.example", "b.example"]


def test_a_repeated_block_path_reads_the_attribute_of_every_block():
    body = _body(
        'resource "t" "n" {\n'
        "  spec {\n"
        '    rule { host = "a.example" }\n'
        "    rule { host = var.h }\n"
        '    rule { host = "b.example" }\n'
        "  }\n"
        "  spec {\n"
        '    rule { host = "c.example" }\n'
        "  }\n"
        "}\n"
    )
    assert identity_literals(body, "spec[].rule[].host") == ["a.example", "b.example", "c.example"]
    # A segment without `[]` takes the first block only - the `metadata.name` precedent.
    assert identity_literals(body, "spec.rule.host") == ["a.example"]


def test_a_nested_block_list_path_reads_every_member_of_every_block():
    body = _body(
        'resource "t" "n" {\n'
        "  condition {\n"
        '    host_header { values = ["a.example", "b.example"] }\n'
        "  }\n"
        "  condition {\n"
        '    path_pattern { values = ["/api/*"] }\n'
        "  }\n"
        "  condition {\n"
        '    host_header { values = ["c.example", var.d] }\n'
        "  }\n"
        "}\n"
    )
    assert identity_literals(body, "condition[].host_header[].values[]") == [
        "a.example",
        "b.example",
        "c.example",
    ]


def test_a_path_walks_into_an_object_valued_attribute():
    body = _body(
        'resource "t" "n" {\n'
        "  manifest = {\n"
        '    kind = "Ingress"\n'
        '    spec = { rules = [{ host = "a.example" }, { host = "b.example" }, { path = "/" }] }\n'
        "  }\n"
        "}\n"
    )
    assert identity_literals(body, "manifest.kind") == ["Ingress"]
    assert identity_literals(body, "manifest.spec.rules[].host") == ["a.example", "b.example"]
    assert identity_literals(body, "manifest.spec.missing[].host") == []


def test_a_wildcard_or_empty_member_is_no_identity():
    body = _body('resource "t" "n" { aliases = ["*", "*.example", "", "a.example"] }')
    assert identity_literals(body, "aliases[]") == ["a.example"]


def test_hostnames_are_deduped_case_insensitively():
    """DNS names are case-insensitive: `D.EXAMPLE` is `d.example`, one identity."""
    body = _body('resource "t" "n" { aliases = ["d.example", "D.EXAMPLE", "e.example"] }')
    assert identity_literals(body, "aliases[]") == ["d.example", "e.example"]
    body = _body(
        'resource "aws_lb_listener_rule" "n" {\n'
        '  condition {\n    host_header { values = ["d.example"] }\n  }\n'
        '  condition {\n    host_header { values = ["D.example"] }\n  }\n'
        "}\n"
    )
    assert declared_hosts("aws_lb_listener_rule", lambda p: identity_literals(body, p)) == [
        "d.example"
    ]


# --- the resources, one of each (the fixture) ---------------------------------------


def _gateway_result():
    return get_extractor("terraform").extract_all(
        "envs/prod/gateway.tf", INFRA, GATEWAY_TF.read_bytes()
    )


@pytest.mark.parametrize(
    ("address", "hostnames"),
    [
        (
            "kubernetes_ingress_v1.trainticket",
            [
                "api.trainticket.example",
                "admin.trainticket.example",
                "secure.trainticket.example",
            ],
        ),
        ("kubernetes_ingress.legacy", ["legacy.trainticket.example"]),
        ("kubernetes_manifest.web_ingress", ["web.trainticket.example"]),
        ("kubernetes_manifest.http_route", ["routes.trainticket.example"]),
        ("kubernetes_manifest.edge_gateway", ["gw.trainticket.example"]),
        ("kubernetes_manifest.mesh_virtual_service", ["mesh.trainticket.example"]),
        ("kubernetes_manifest.mesh_destination_rule", None),
        ("aws_lb_listener_rule.orders", ["lb.trainticket.example", "lb2.trainticket.example"]),
        ("aws_route53_record.www", ["www.trainticket.example"]),
        ("aws_route53_record.cdn", ["cdn.trainticket.example"]),
        ("aws_route53_record.relative", None),
        ("aws_route53_record.verify", None),
        ("aws_route53_record.acm_validation", None),
        (
            "aws_cloudfront_distribution.static",
            ["static.trainticket.example", "assets.trainticket.example"],
        ),
        ("aws_api_gateway_rest_api.legacy", ["legacy-rest-api"]),
        ("aws_api_gateway_stage.prod", None),
        ("aws_api_gateway_domain_name.legacy", ["rest.trainticket.example"]),
        (
            "azurerm_application_gateway.portal",
            ["portal.trainticket.example", "portal-admin.trainticket.example"],
        ),
    ],
)
def test_each_hostname_owning_resource_declares_exactly_its_hostnames(address, hostnames):
    by_qn = {c.qualified_name: c for c in _gateway_result().components}
    declares = by_qn[f"envs.prod.{address}"].declares
    if hostnames is None:
        assert declares is None
    else:
        # Only the hostnames: no path, no backend Service, no id, no ARN. An API
        # Gateway's name and domain front its routes (`gateway`); everything else
        # forwards to Services (`hostname`, R43).
        kind = "gateway" if address.startswith("aws_api_gateway_") else "hostname"
        assert declares == {kind: hostnames}


def test_the_json_twin_declares_the_same_hostnames():
    js = get_extractor("terraform-json").extract_all(
        "edge.tf.json",
        INFRA,
        b'{"resource": {'
        b'"kubernetes_ingress_v1": {"i": {"spec": [{"rule": [{"host": "a.example"},'
        b' {"host": "${var.h}"}, {"host": "b.example"}],'
        b' "tls": {"hosts": ["a.example", "c.example"]}}]}},'
        b'"kubernetes_manifest": {"r": {"manifest": {"kind": "HTTPRoute",'
        b' "spec": {"hostnames": ["d.example", "*"]}}},'
        b' "d": {"manifest": {"kind": "DestinationRule", "spec": {"host": "svc"}}}},'
        b'"aws_lb_listener_rule": {"l": {"condition": [{"host_header": {"values": ["e.example"]}},'
        b' {"path_pattern": {"values": ["/x"]}}]}},'
        b'"aws_route53_record": {"w": {"name": "f.example.", "type": "AAAA"},'
        b' "t": {"name": "g.example", "type": "MX"}},'
        b'"aws_cloudfront_distribution": {"c": {"aliases": ["h.example"]}},'
        b'"aws_api_gateway_rest_api": {"a": {"name": "rest-api"}}'
        b"}}",
    )
    by_name = {c.qualified_name.rsplit(".", 1)[-1]: c.declares for c in js.components}
    assert by_name["i"] == {"hostname": ["a.example", "b.example", "c.example"]}
    assert by_name["r"] == {"hostname": ["d.example"]}
    assert by_name["d"] is None
    assert by_name["l"] == {"hostname": ["e.example"]}
    assert by_name["w"] == {"hostname": ["f.example"]}
    assert by_name["t"] is None
    assert by_name["c"] == {"hostname": ["h.example"]}
    assert by_name["a"] == {"gateway": ["rest-api"]}


def _infra() -> KnowledgeBase:
    return KnowledgeBaseBuilder(
        INFRA, "https://github.com/acme/infra.git", "a" * 40
    ).process_repository(FIXTURES / "terraform", exclude_patterns=[])


def test_no_route_is_invented_for_an_ingress_path_or_an_http_route_match():
    routes = {c.qualified_name for c in _gateway_result().components if c.type == "route"}
    # Only the API Gateway v2 route keys (TD25) - the Ingress path and the HTTPRoute
    # match are prefixes forwarded to a Service, not contracts.
    assert routes == {"route:GET:/orders", "route:ALL:/{proxy+}"}


# --- linking: an Ingress host resolves the identity, finds no route ------------------


class _CountingStorage:
    def __init__(self, kbs):
        self._kbs = kbs
        self.kb_reads: list = []
        self.declaration_reads: list = []

    def read_knowledge_base(self, space_id):
        self.kb_reads.append(space_id)
        return self._kbs.get(space_id)

    def read_declarations(self, space_id):
        self.declaration_reads.append(space_id)
        kb = self._kbs.get(space_id)
        return None if kb is None else SpaceDeclarations.of(kb)

    def read_cross_repo_edges(self, space_id):
        return None


def _call(url: str) -> ClientCall:
    return ClientCall(
        space_id="checkout@main",
        caller_qualified_name="app.checkout.place",
        method="GET",
        url_pattern=url,
        file_path="app.py",
        line=3,
        client_type="requests",
        caller_component_id="checkout@main::app.checkout.place",
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://api.trainticket.example/api/v1/orderservice/order",
        # The review's probes (R43): the path matches the `orders-api` API Gateway
        # route `GET /orders` in the same space. Before the kinds were split both
        # resolved onto it - a confident wrong edge through a CloudFront alias and
        # an Ingress host that front no such route.
        "http://api.trainticket.example/orders",
        "http://static.trainticket.example/orders",
    ],
)
def test_a_call_to_a_hostname_is_a_pending_edge_on_the_infra_space(url, caplog):
    """The designed outcome (rulings 3 and R43): the hostname is the infra space's
    identity, but a hostname fronts no route the space declares, so the edge waits -
    resolved to no route, and not dropped as unmatched. The space's KB is not read:
    it would be read only for routes, and none is offered."""
    caplog.set_level("DEBUG", logger="lorekeeper.cli")
    storage = _CountingStorage({INFRA: _infra()})
    edges, _, _ = _link_spaces(
        storage,
        ["checkout@main", INFRA],
        caller_space_id="checkout@main",
        client_calls=[_call(url)],
        symbol_imports=[],
    )
    assert edges is not None
    [edge] = [e for e in edges.edges if e.edge_type == "CALLS_REMOTE"]
    assert edge.pending and edge.to_id is None
    host = url.split("/")[2]
    assert edge.match.service == host and host in (edge.evidence or "")
    assert INFRA not in storage.kb_reads
    # The identity is the infra space's, and the log says so.
    assert any(
        host in r.getMessage() and INFRA in r.getMessage() and "no route" in r.getMessage()
        for r in caplog.records
    )


def test_an_api_gateway_domain_still_resolves_to_its_route():
    storage = _CountingStorage({INFRA: _infra()})
    edges, _, _ = _link_spaces(
        storage,
        ["checkout@main", INFRA],
        caller_space_id="checkout@main",
        client_calls=[_call("http://orders.acme.internal/orders")],
        symbol_imports=[],
    )
    assert [e.to_id for e in edges.edges if e.edge_type == "CALLS_REMOTE"] == [
        f"{INFRA}::route:GET:/orders"
    ]


def test_an_ingress_backend_service_name_is_not_an_identity_of_the_infra_space():
    """The Ingress forwards `api.trainticket.example` to `ts-order-service`; only the
    Ingress host is offered (TD26), so a call to the Service name never opens it."""
    kb = _infra()
    assert "ts-order-service" not in kb.gateways + kb.hostnames
    storage = _CountingStorage({INFRA: kb})
    edges, _, _ = _link_spaces(
        storage,
        ["checkout@main", INFRA],
        caller_space_id="checkout@main",
        client_calls=[_call("http://ts-order-service:12031/api/v1/orderservice/order")],
        symbol_imports=[],
    )
    assert all(e.pending for e in edges.edges) and INFRA not in storage.kb_reads


# --- R41: a hostname equal to a service name is the code space's, not the infra's ----

_INGRESS_TO_ORDER = """
resource "kubernetes_ingress_v1" "order" {
  spec {
    rule {
      host = "api.trainticket.example"
    }
    rule {
      host = "TS-Order-Service"
    }
  }
}
"""

_ORDER_DEPLOYMENT = """
resource "kubernetes_deployment" "ts_order_service" {
  metadata {
    name = "ts-order-service"
  }
}
"""


def _build(root: Path, files: dict[str, str]) -> KnowledgeBase:
    for name, text in files.items():
        (root / name).write_text(text)
    return KnowledgeBaseBuilder(
        INFRA, "https://github.com/acme/infra.git", "a" * 40
    ).process_repository(root, exclude_patterns=[])


def test_a_gateway_equal_to_a_name_the_same_space_provisions_is_dropped(tmp_path, caplog):
    """The half of TD26 the space decides alone: it provisions `ts-order-service`, so
    an Ingress host of that name is the service's name, never the space's identity."""
    caplog.set_level("DEBUG", logger="lorekeeper.ingestion.languages.terraform")
    kb = _build(tmp_path, {"ingress.tf": _INGRESS_TO_ORDER, "order.tf": _ORDER_DEPLOYMENT})
    assert kb.hostnames == ["api.trainticket.example"]
    assert kb.provisions == ["ts-order-service"]
    # The resource still records what it declares; the drop is the space's decision.
    ingress = next(
        c for c in kb.components if c.qualified_name.endswith("kubernetes_ingress_v1.order")
    )
    assert ingress.declares == {"hostname": ["api.trainticket.example", "TS-Order-Service"]}
    assert any(
        "TS-Order-Service" in r.getMessage()
        and "kubernetes_deployment.ts_order_service" in r.getMessage()
        for r in caplog.records
    )
    # Without the provisioning resource, the hostname is the space's.
    (tmp_path / "order.tf").unlink()
    assert _build(tmp_path, {}).hostnames == ["TS-Order-Service", "api.trainticket.example"]


def test_the_space_level_union_is_case_insensitive_and_drops_provisioned_names():
    from lorekeeper.models.schema import Component

    def component(qn: str, declares: dict) -> Component:
        return Component(
            id=f"{INFRA}::{qn}",
            type="module",
            name=qn,
            qualified_name=qn,
            file_path="m.tf",
            start_line=1,
            language="terraform",
            space_id=INFRA,
            declares=declares,
        )

    components = [
        component("a", {"hostname": ["d.example", "Svc"]}),
        component("b", {"hostname": ["D.EXAMPLE"], "gateway": ["api"]}),
        component("c", {"service": ["svc"]}),
    ]
    assert owned_identities(components, "hostname") == ["D.EXAMPLE"]
    assert owned_identities(components, "gateway") == ["api"]


def test_the_plan_overlay_applies_the_same_drop(tmp_path):
    from lorekeeper.ingestion.plan_overlay import apply_plan_overlay

    kb = _build(
        tmp_path,
        {
            "domain.tf": (
                'resource "aws_apigatewayv2_domain_name" "d" {\n' "  domain_name = var.d\n" "}\n"
            ),
            "order.tf": _ORDER_DEPLOYMENT,
        },
    )
    assert kb.gateways == []
    plan = {
        "values": {
            "root_module": {
                "resources": [
                    {
                        "address": "aws_apigatewayv2_domain_name.d",
                        "mode": "managed",
                        "type": "aws_apigatewayv2_domain_name",
                        "name": "d",
                        "values": {"domain_name": "ts-order-service"},
                    }
                ]
            }
        }
    }
    stats = apply_plan_overlay(kb, plan, plan_root="", commit_sha="a" * 40)
    assert stats.declared == 1
    assert kb.gateways == []


def _route_kb(space_id: str, service_name: str, path: str) -> KnowledgeBase:
    from lorekeeper.models.schema import Component

    qn = f"route:GET:{path}"
    return KnowledgeBase(
        space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="d" * 40,
        service_name=service_name,
        components=[
            Component(
                id=f"{space_id}::{qn}",
                type="route",
                name=f"GET {path}",
                qualified_name=qn,
                file_path="api.py",
                start_line=1,
                language="python",
                space_id=space_id,
                framework="spring",
            )
        ],
    )


@pytest.mark.parametrize("kind", ["gateway", "hostname"])
def test_an_identity_equal_to_a_code_siblings_service_name_is_not_offered(tmp_path, caplog, kind):
    """The half of TD26 only the scope decides: the infra space declares
    `TS-Order-Service` (an API Gateway domain, or an Ingress host) and provisions
    nothing of that name, but a code sibling IS ts-order-service - the call is the
    code space's, and the infra space is not even opened. Its `gateways` /
    `hostnames` still count the name: a resolution decision, not a declaration
    change."""
    source = (
        _INGRESS_TO_ORDER
        if kind == "hostname"
        else _INGRESS_TO_ORDER
        + 'resource "aws_apigatewayv2_domain_name" "o" {\n  domain_name = "TS-Order-Service"\n}\n'
        + 'resource "aws_apigatewayv2_route" "r" {\n  route_key = "GET /orders"\n}\n'
    )
    infra = _build(tmp_path, {"ingress.tf": source})
    assert "TS-Order-Service" in (infra.gateways if kind == "gateway" else infra.hostnames)
    order = _route_kb("order@main", "ts-order-service", "/api/v1/orderservice/order")
    storage = _CountingStorage({INFRA: infra, "order@main": order})
    caplog.set_level("DEBUG", logger="lorekeeper.cli")
    edges, _, _ = _link_spaces(
        storage,
        ["checkout@main", "order@main", INFRA],
        caller_space_id="checkout@main",
        client_calls=[_call("http://ts-order-service:12031/api/v1/orderservice/order")],
        symbol_imports=[],
    )
    assert [e.to_id for e in edges.edges if e.edge_type == "CALLS_REMOTE"] == [
        "order@main::route:GET:/api/v1/orderservice/order"
    ]
    assert INFRA not in storage.kb_reads
    assert any(
        "TS-Order-Service" in r.getMessage() and "order@main" in r.getMessage()
        for r in caplog.records
    )
    # The infra space's other identities are still its own.
    caplog.clear()
    storage = _CountingStorage({INFRA: infra, "order@main": order})
    _link_spaces(
        storage,
        ["checkout@main", "order@main", INFRA],
        caller_space_id="checkout@main",
        client_calls=[_call("http://api.trainticket.example/x")],
        symbol_imports=[],
    )
    assert any("api.trainticket.example" in r.getMessage() for r in caplog.records)


def test_the_sibling_check_reads_each_declaration_once(tmp_path):
    """The R41 check reads siblings the candidate loop has not reached yet; the loop
    then takes those reads instead of fetching the same prefix a second time."""
    infra = _build(tmp_path, {"ingress.tf": _INGRESS_TO_ORDER})
    order = _route_kb("order@main", "ts-order-service", "/api/v1/orderservice/order")
    storage = _CountingStorage({INFRA: infra, "order@main": order})
    # The infra space comes first, so the check reads `order@main` ahead of the loop.
    _link_spaces(
        storage,
        [INFRA, "order@main", "checkout@main"],
        caller_space_id="checkout@main",
        client_calls=[_call("http://api.trainticket.example/x")],
        symbol_imports=[],
    )
    reads = storage.declaration_reads
    assert sorted(reads) == sorted(set(reads)) and "order@main" in reads
