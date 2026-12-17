"""Infra <-> code - gateway routes, gateway hostnames, provisioned names.

Three couplings between what Terraform provisions and what code spaces are, each
held to the design record's first hazard: an infra space *provisions* services and
never *is* one, so nothing here may let it capture a code service's calls.

- **Gateway routes (TD25).** An `aws_apigatewayv2_route` with a literal `route_key`
  is a `route` node (`route:GET:/orders`, framework `apigateway`) - the contract a
  code caller addresses - and it `REFERENCES` the resource that declares it, which
  references the integration, which references the Lambda. No cross-space
  `HANDLED_BY` is invented.
- **Gateway hostnames (TD26).** The API's name and its custom domain are the only
  HTTP identities an infra space answers for: `_link_spaces` offers it as a route
  target when a caller references one of them, and never for its `service_name`.
- **Provisioned names (TD27).** An ECS service, a Kubernetes deployment, a Cloud Run
  service or a Helm release with a literal name provisions a service a code space
  *is*. That lands as a `provisioned_by` annotation on the code space's inbound
  fragment - the `documented_by` shape, single-writer by the infra space - and
  leaves the code space's HTTP edges untouched.
"""

from __future__ import annotations

from pathlib import Path

from lorekeeper.cli import (
    LinkOutcome,
    _link_spaces,
    _publish_cross_repo_artifacts,
    provisioned_by_annotations,
)
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.models.schema import (
    Component,
    CrossRepoEdges,
    InboundEdges,
    KnowledgeBase,
    ProvisionedBy,
    SpaceDeclarations,
)
from lorekeeper.storage.local_storage import LocalStorage
from lorekeeper.storage.s3_storage import declarations_from_prefix

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
INFRA = "infra@main"


def _infra() -> KnowledgeBase:
    return KnowledgeBaseBuilder(
        INFRA, "https://github.com/acme/infra.git", "a" * 40
    ).process_repository(FIXTURES / "terraform", exclude_patterns=[])


def _gateway_result():
    return get_extractor("terraform").extract_all(
        "envs/prod/gateway.tf", INFRA, (FIXTURES / "terraform/envs/prod/gateway.tf").read_bytes()
    )


# --- gateway routes (TD25) ---------------------------------------------------------


def test_an_api_gateway_route_with_a_literal_key_is_a_route_node():
    result = _gateway_result()
    routes = {c.qualified_name: c for c in result.components if c.type == "route"}
    assert set(routes) == {"route:GET:/orders", "route:ALL:/{proxy+}"}
    get_orders = routes["route:GET:/orders"]
    assert (get_orders.id, get_orders.name, get_orders.framework) == (
        f"{INFRA}::route:GET:/orders",
        "GET /orders",
        "apigateway",
    )
    assert get_orders.language == "terraform" and get_orders.file_path == "envs/prod/gateway.tf"
    assert 'route_key = "GET /orders"' in (get_orders.signature or "")
    # `$default` is not an addressable contract: a resource, not a route.
    assert f"{INFRA}::envs.prod.aws_apigatewayv2_route.fallback" in {
        c.id for c in result.components
    }


def test_the_route_node_references_its_declaring_resource_not_a_handler():
    result = _gateway_result()
    refs = {(e.from_name, e.to_name) for e in result.edges if e.edge_type == "REFERENCES"}
    assert ("route:GET:/orders", "envs.prod.aws_apigatewayv2_route.get_orders") in refs
    assert (
        "envs.prod.aws_apigatewayv2_route.get_orders",
        "envs.prod.aws_apigatewayv2_integration.orders",
    ) in refs
    assert (
        "envs.prod.aws_apigatewayv2_integration.orders",
        "envs.prod.aws_lambda_function.orders",
    ) in refs
    assert not any(e.edge_type == "HANDLED_BY" for e in result.edges)
    # The route node is a contract, not a declaration: its directory does not contain it.
    assert ("envs.prod", "route:GET:/orders") not in {
        (e.from_name, e.to_name) for e in result.edges if e.edge_type == "CONTAINS"
    }
    assert any(r.route_component_id == f"{INFRA}::route:GET:/orders" for r in result.routes)


def test_the_builder_resolves_the_route_chain_and_keeps_the_route_out_of_contains():
    kb = _infra()
    refs = {k: set(v) for k, v in kb.references.items()}
    route = f"{INFRA}::route:GET:/orders"
    assert refs[route] == {f"{INFRA}::envs.prod.aws_apigatewayv2_route.get_orders"}
    assert route not in kb.contains[f"{INFRA}::envs.prod"]
    assert kb.metadata["route_components"] == 2
    assert kb.kind == "infra"


# --- declared identities (TD26, TD27) --------------------------------------------------


def test_gateway_and_service_resources_declare_their_identities():
    result = _gateway_result()
    by_qn = {c.qualified_name: c for c in result.components}
    assert by_qn["envs.prod.aws_apigatewayv2_api.orders"].declares == {"gateway": ["orders-api"]}
    assert by_qn["envs.prod.aws_apigatewayv2_domain_name.orders"].declares == {
        "gateway": ["orders.acme.internal"]
    }
    # A nested `metadata { name }` block is where Kubernetes keeps the name.
    assert by_qn["envs.prod.kubernetes_deployment.reviews"].declares == {"service": ["reviews-api"]}
    assert by_qn["envs.prod.aws_lambda_function.orders"].declares is None
    vpc = get_extractor("terraform").extract_all(
        "modules/vpc/main.tf", INFRA, (FIXTURES / "terraform/modules/vpc/main.tf").read_bytes()
    )
    ecs = next(
        c for c in vpc.components if c.qualified_name == "modules.vpc.aws_ecs_service.payments"
    )
    assert ecs.declares == {"service": ["payment-service"]}
    js = get_extractor("terraform-json").extract_all(
        "k.tf.json",
        INFRA,
        b'{"resource": {"kubernetes_service": {"s": {"metadata": {"name": "cart"}}},'
        b' "aws_ecs_service": {"e": {"name": "checkout"}}}}',
    )
    assert sorted(c.declares["service"][0] for c in js.components if c.declares) == [
        "cart",
        "checkout",
    ]


def test_the_infra_space_carries_gateways_and_provisions_in_the_prefix():
    kb = _infra()
    # The REST API's name and domain join the v2 API's two; every other
    # hostname-owning resource declares a `hostname` (R43), not a gateway.
    assert kb.gateways == [
        "legacy-rest-api",
        "orders-api",
        "orders.acme.internal",
        "rest.trainticket.example",
    ]
    assert len(kb.hostnames) == 16 and kb.hostnames == sorted(kb.hostnames)
    assert kb.provisions == ["payment-service", "reviews-api"]
    declared = declarations_from_prefix(INFRA, kb.model_dump_json(exclude_none=True)[:4096])
    assert declared is not None
    assert (declared.gateways, declared.provisions) == (kb.gateways, kb.provisions)
    assert SpaceDeclarations.of(kb).gateways == kb.gateways


# --- linking (TD26): gateway hostnames are HTTP identities, service names are not ----


class _CountingStorage:
    def __init__(self, kbs):
        self._kbs = kbs
        self.kb_reads: list = []

    def read_knowledge_base(self, space_id):
        self.kb_reads.append(space_id)
        return self._kbs.get(space_id)

    def read_declarations(self, space_id):
        kb = self._kbs.get(space_id)
        return None if kb is None else SpaceDeclarations.of(kb)

    def read_cross_repo_edges(self, space_id):
        return None


def _call(url: str, method: str = "GET") -> ClientCall:
    return ClientCall(
        space_id="checkout@main",
        caller_qualified_name="app.checkout.place",
        method=method,
        url_pattern=url,
        file_path="app.py",
        line=3,
        client_type="requests",
        caller_component_id="checkout@main::app.checkout.place",
    )


def _route_kb(space_id: str, service_name: str, path: str) -> KnowledgeBase:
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
                framework="flask",
            )
        ],
    )


def test_a_code_caller_reaches_the_gateway_route_through_the_gateway_hostname():
    infra = _infra()
    storage = _CountingStorage({INFRA: infra})
    edges, _, _ = _link_spaces(
        storage,
        ["checkout@main", INFRA],
        caller_space_id="checkout@main",
        client_calls=[_call("http://orders.acme.internal/orders")],
        symbol_imports=[],
    )
    assert edges is not None
    [edge] = [e for e in edges.edges if e.edge_type == "CALLS_REMOTE"]
    assert edge.to_id == f"{INFRA}::route:GET:/orders"
    assert INFRA in storage.kb_reads
    # The API's own name is a gateway identity too.
    edges, _, _ = _link_spaces(
        _CountingStorage({INFRA: infra}),
        ["checkout@main", INFRA],
        caller_space_id="checkout@main",
        client_calls=[_call("http://orders-api/orders")],
        symbol_imports=[],
    )
    assert [e.to_id for e in edges.edges if e.edge_type == "CALLS_REMOTE"] == [
        f"{INFRA}::route:GET:/orders"
    ]


def test_a_provisioned_service_name_never_makes_the_infra_space_an_http_target():
    """The hazard: the infra space provisions `payment-service` (an ECS service) and a
    code space IS payment-service. The call must resolve to the code space, and the
    infra space must not even be opened for it."""
    infra = _infra()
    payment = _route_kb("payment@main", "payment-service", "/api/pay")
    storage = _CountingStorage({INFRA: infra, "payment@main": payment})
    edges, _, _ = _link_spaces(
        storage,
        ["checkout@main", "payment@main", INFRA],
        caller_space_id="checkout@main",
        client_calls=[_call("http://payment-service/api/pay")],
        symbol_imports=[],
    )
    assert [e.to_id for e in edges.edges if e.edge_type == "CALLS_REMOTE"] == [
        "payment@main::route:GET:/api/pay"
    ]
    assert INFRA not in storage.kb_reads
    # With no code space, the call stays pending rather than landing on the infra space.
    alone = _CountingStorage({INFRA: infra})
    edges, _, _ = _link_spaces(
        alone,
        ["checkout@main", INFRA],
        caller_space_id="checkout@main",
        client_calls=[_call("http://payment-service/api/pay")],
        symbol_imports=[],
    )
    assert all(e.pending for e in edges.edges) and INFRA not in alone.kb_reads


# --- annotations (TD27) ------------------------------------------------------------------


def test_provisioned_names_become_annotations_on_the_matching_code_space():
    infra = _infra()
    payment = _route_kb("payment@main", "payment-service", "/api/pay")
    reviews = _route_kb("reviews@main", "Reviews-API", "/reviews")
    other = _route_kb("cart@main", "cart", "/cart")
    notes = provisioned_by_annotations(
        infra, {kb.space_id: SpaceDeclarations.of(kb) for kb in (payment, reviews, other)}
    )
    assert {(n.from_id, n.to_space) for n in notes} == {
        (f"{INFRA}::modules.vpc.aws_ecs_service.payments", "payment@main"),
        (f"{INFRA}::envs.prod.kubernetes_deployment.reviews", "reviews@main"),  # case-insensitive
    }
    assert all(isinstance(n, ProvisionedBy) and n.source == "ast" for n in notes)
    assert any("payment-service" in n.evidence for n in notes)


def test_annotations_ride_the_inbound_fragment_and_justify_it(tmp_path: Path):
    store = LocalStorage(tmp_path)
    note = ProvisionedBy(
        from_id=f"{INFRA}::modules.vpc.aws_ecs_service.payments",
        to_space="payment@main",
        source="ast",
        evidence="aws_ecs_service.payments name = payment-service",
    )
    written, retracted = _publish_cross_repo_artifacts(
        store, CrossRepoEdges(edges=[]), caller_spaces=[INFRA], provisioned_by=[note]
    )
    assert (written, retracted) == (1, 0)
    fragment = store.read_inbound_edges("payment@main", INFRA)
    assert isinstance(fragment, InboundEdges) and fragment.edges == []
    assert fragment.provisioned_by == [note]
    # A later pass with no annotation and no edge retracts it - the documented_by rule.
    written, retracted = _publish_cross_repo_artifacts(
        store, CrossRepoEdges(edges=[]), caller_spaces=[INFRA], provisioned_by=[]
    )
    assert (written, retracted) == (0, 1)
    assert store.read_inbound_edges("payment@main", INFRA) is None


def test_the_link_outcome_counts_annotations_apart():
    note = ProvisionedBy(from_id=f"{INFRA}::x", to_space="payment@main", source="ast", evidence="e")
    outcome = LinkOutcome(hyperspace_id="h", scope=[INFRA], edges=None, provisioned_by=[note])
    assert outcome.as_stats()["provisioned_annotations"] == 1
    assert outcome.resolved_count == 0


def test_an_image_only_infra_space_still_gets_its_image_annotations(tmp_path: Path):
    """The annotation pass is not gated on `provisions` alone -
    an infra space whose only key to a code space is an evaluated image is read too."""
    from lorekeeper.cli import _link_for_space
    from lorekeeper.models.schema import EvaluatedOverlay, Hyperspace, ProseProvenance

    deployment = Component(
        id=f"{INFRA}::kubernetes_deployment.orders",
        type="resource",
        name="orders",
        qualified_name="kubernetes_deployment.orders",
        file_path="k8s.tf",
        start_line=1,
        language="terraform",
        space_id=INFRA,
        evaluated=EvaluatedOverlay(
            values={"image": "acme/payment-service:1.0"},
            provenance=ProseProvenance(source="tool", commit_sha="a" * 40, confidence=1.0),
        ),
    )
    infra = KnowledgeBase(
        space_id=INFRA,
        repo_url="https://github.com/acme/infra.git",
        commit_sha="a" * 40,
        kind="infra",
        components=[deployment],
    )
    payment = _route_kb("payment@main", "payment-service", "/api/pay")
    store = LocalStorage(tmp_path)
    for kb in (infra, payment):
        store.write_knowledge_base(kb)
    store.write_hyperspace(Hyperspace(id="h", name="H", space_ids=[INFRA, "payment@main"]))
    outcome = _link_for_space(store, INFRA)
    assert [(n.to_space, n.kind) for n in outcome.provisioned_by] == [("payment@main", "image")]
