"""Kubernetes identity forms - DNS names a caller may write, images as a key.

A caller inside a cluster may address `ts-order-service` as
`ts-order-service.train-ticket`, `ts-order-service.train-ticket.svc`,
`ts-order-service.train-ticket.svc.cluster.local`, with or without a port. The
linker resolves those through a candidate-identity ladder, and only through it:

1. the host as written;
2. the host with a trailing `.svc.cluster.local` / `.svc` removed;
3. the result of (2) with its last label removed - **only** when that label is a
   namespace a sibling infra space declares, so `payment.internal` never collapses
   to `payment`;
4. nothing else.

`HttpMatch.service` keeps the host exactly as the caller wrote it (the U1
round-trip law); the rung is named in the evidence. A host two rungs resolve to two
different spaces is a tie, recorded and never picked. Beside the ladder: a
container image's basename is a key to the repository that builds it - a
`provisioned_by` annotation of `kind = "image"`, counted apart from the name rule.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lorekeeper.cli import _link_spaces, provisioned_by_annotations
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.linker import CrossRepoLinker, candidate_identities
from lorekeeper.cross_repo.route_detector import Route
from lorekeeper.ingestion.connectors.base import ChangedFile
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.languages.terraform import DECLARED_IDENTITIES
from lorekeeper.ingestion.plan_overlay import apply_plan_overlay
from lorekeeper.models.schema import (
    Component,
    EvaluatedOverlay,
    KnowledgeBase,
    ProseProvenance,
    ProvisionedBy,
    SpaceDeclarations,
)
from lorekeeper.storage.local_storage import LocalStorage
from lorekeeper.storage.s3_storage import declarations_from_prefix

ORDER = "ts-order-service@master"
CALLER = "ts-preserve-service@master"
INFRA = "ts-infra@main"
PATH = "/api/v1/orderservice/order"
ROUTE_ID = f"{ORDER}::route:POST:{PATH}"


def _route(space_id: str = ORDER, path: str = PATH) -> Route:
    return Route(
        space_id=space_id,
        handler_qualified_name="order.controller.OrderController.createNewOrder",
        method="POST",
        path=path,
        file_path="OrderController.java",
        line=10,
        framework="spring",
        route_component_id=f"{space_id}::route:POST:{path}",
    )


def _call(host: str, path: str = PATH, space_id: str = CALLER) -> ClientCall:
    return ClientCall(
        space_id=space_id,
        caller_qualified_name="preserve.service.PreserveServiceImpl.preserve",
        method="POST",
        url_pattern=f"http://{host}{path}",
        file_path="PreserveServiceImpl.java",
        line=129,
        client_type="resttemplate",
        caller_component_id=f"{space_id}::preserve.service.PreserveServiceImpl.preserve",
    )


def _link(hosts, *, namespaces=(), names=None, routes=None, infra_spaces=()):
    return CrossRepoLinker(
        routes if routes is not None else [_route()],
        [_call(h) for h in hosts],
        names if names is not None else {ORDER: "ts-order-service", CALLER: "ts-preserve-service"},
        namespaces=namespaces,
        infra_spaces=infra_spaces,
    ).link_calls_to_routes()


# --- the ladder itself ---------------------------------------------------------------


def test_the_ladder_names_each_rung_in_order():
    assert candidate_identities("ts-order-service", set()) == [("ts-order-service", 1)]
    assert candidate_identities("ts-order-service.svc", set()) == [
        ("ts-order-service.svc", 1),
        ("ts-order-service", 2),
    ]
    assert candidate_identities(
        "ts-order-service.train-ticket.svc.cluster.local", {"train-ticket"}
    ) == [
        ("ts-order-service.train-ticket.svc.cluster.local", 1),
        ("ts-order-service.train-ticket", 2),
        ("ts-order-service", 3),
    ]
    # A bare `<svc>.<ns>` reaches rung 3 straight from the host - but only for a
    # declared namespace; an unknown one, or a non-namespace domain, stays whole.
    assert candidate_identities("ts-order-service.train-ticket", {"train-ticket"}) == [
        ("ts-order-service.train-ticket", 1),
        ("ts-order-service", 3),
    ]
    assert candidate_identities("ts-order-service.other-ns.svc", {"train-ticket"}) == [
        ("ts-order-service.other-ns.svc", 1),
        ("ts-order-service.other-ns", 2),
    ]
    assert candidate_identities("payment.internal", {"train-ticket"}) == [("payment.internal", 1)]
    # `.svc` alone is not a host with a suffix, and a suffix is only ever trailing.
    assert candidate_identities("svc", set()) == [("svc", 1)]
    assert candidate_identities("svc.example.com", set()) == [("svc.example.com", 1)]


# --- the linker ---------------------------------------------------------------------


def test_the_bare_form_is_unchanged_and_counts_as_no_dns_form():
    result = _link(["ts-order-service:12031"])
    [edge] = result.matched_edges
    assert edge.to_id == ROUTE_ID
    assert edge.evidence == f"POST http://ts-order-service{PATH} -> {PATH}"
    assert result.statistics["kubernetes_dns_forms"] == 0


@pytest.mark.parametrize(
    "host, form",
    [
        ("ts-order-service.svc:12031", "ts-order-service.svc"),
        ("ts-order-service.svc.cluster.local", "ts-order-service.svc.cluster.local"),
        ("ts-order-service.train-ticket.svc:12031", "ts-order-service.train-ticket.svc"),
        (
            "ts-order-service.train-ticket.svc.cluster.local:12031",
            "ts-order-service.train-ticket.svc.cluster.local",
        ),
        ("ts-order-service.train-ticket", "ts-order-service.train-ticket"),
    ],
)
def test_a_dns_form_resolves_to_the_bare_forms_route_naming_the_form(host, form):
    bare = _link(["ts-order-service:12031"]).matched_edges[0]
    result = _link([host], namespaces={"train-ticket"})
    [edge] = result.matched_edges
    assert edge.to_id == bare.to_id == ROUTE_ID
    assert edge.confidence == bare.confidence == 1.0
    assert edge.evidence.endswith(f"-> {PATH} via kubernetes dns form: {form}")
    # The persisted contract is what the caller addressed, byte for byte.
    assert edge.match.service == form
    assert result.statistics["kubernetes_dns_forms"] == 1
    assert not result.pending_edges and not result.ambiguous_calls


def test_an_undeclared_namespace_is_never_stripped():
    result = _link(
        ["ts-order-service.other-ns.svc:12031", "ts-order-service.train-ticket.svc"],
        namespaces=set(),
    )
    assert result.matched_edges == []
    # The identity is the host as written - pending, exactly as before U8.
    assert sorted(e.match.service for e in result.pending_edges) == [
        "ts-order-service.other-ns.svc",
        "ts-order-service.train-ticket.svc",
    ]
    assert result.statistics["kubernetes_dns_forms"] == 0


def test_a_domain_label_is_not_a_namespace():
    names = {"payment@main": "payment", CALLER: "ts-preserve-service"}
    result = _link(
        ["payment.internal"],
        names=names,
        routes=[_route("payment@main")],
        namespaces={"train-ticket"},
    )
    assert result.matched_edges == []
    assert [e.match.service for e in result.pending_edges] == ["payment.internal"]


def test_namespaces_match_case_insensitively():
    result = _link(["ts-order-service.train-ticket.svc"], namespaces={"Train-Ticket"})
    assert [e.to_id for e in result.matched_edges] == [ROUTE_ID]


def test_the_host_as_written_wins_when_it_names_a_service():
    """Rung 1 first: a space that declares the dotted name itself is the target."""
    names = {"dotted@main": "orders.svc", CALLER: "ts-preserve-service"}
    result = _link(["orders.svc"], names=names, routes=[_route("dotted@main")])
    [edge] = result.matched_edges
    assert edge.to_id == f"dotted@main::route:POST:{PATH}"
    assert "via kubernetes dns form" not in (edge.evidence or "")
    assert result.statistics["kubernetes_dns_forms"] == 0


def test_two_rungs_naming_two_spaces_is_a_tie_recorded_never_picked():
    names = {
        "dotted@main": "ts-order-service.train-ticket",
        ORDER: "ts-order-service",
        CALLER: "ts-preserve-service",
    }
    result = _link(
        ["ts-order-service.train-ticket.svc"],
        names=names,
        routes=[_route("dotted@main"), _route()],
        namespaces={"train-ticket"},
    )
    assert result.matched_edges == []
    [(call, candidates)] = result.ambiguous_calls
    assert call.url_pattern.startswith("http://ts-order-service.train-ticket.svc/")
    assert candidates == ["dotted@main", ORDER]
    [pending] = result.pending_edges
    assert pending.to_id is None and pending.confidence == 0.0
    assert pending.match.service == "ts-order-service.train-ticket.svc"
    assert "ambiguous identity" in pending.evidence
    assert "dotted@main" in pending.evidence and ORDER in pending.evidence
    assert result.statistics["kubernetes_dns_forms"] == 0


def test_the_infra_space_is_never_the_target_of_a_dns_form():
    """A gateway an infra space fronts answers only for the name as written."""
    names = {INFRA: "orders-api", CALLER: "ts-preserve-service"}
    routes = [_route(INFRA)]
    assert _link(["orders-api"], names=names, routes=routes, infra_spaces={INFRA}).matched_edges
    result = _link(["orders-api.svc"], names=names, routes=routes, infra_spaces={INFRA})
    assert result.matched_edges == []
    assert [e.match.service for e in result.pending_edges] == ["orders-api.svc"]


def test_the_callers_own_space_is_no_candidate_for_a_dns_form():
    names = {CALLER: "ts-preserve-service"}
    result = _link(["ts-preserve-service.svc"], names=names, routes=[_route(CALLER)])
    assert result.matched_edges == [] and not result.ambiguous_calls


# --- namespaces as declarations ---------------------------------------------------------


def _namespace_component(space_id: str = INFRA) -> Component:
    return Component(
        id=f"{space_id}::kubernetes_namespace.train_ticket",
        type="resource",
        name="train_ticket",
        qualified_name="kubernetes_namespace.train_ticket",
        file_path="namespace.tf",
        start_line=1,
        language="terraform",
        space_id=space_id,
        declares={"namespace": ["train-ticket"]},
    )


def _infra_kb(*components: Component, **fields) -> KnowledgeBase:
    return KnowledgeBase(
        space_id=INFRA,
        repo_url="https://github.com/example/ts-infra.git",
        commit_sha="a" * 40,
        kind="infra",
        components=list(components),
        **fields,
    )


def test_namespaces_ride_the_declaration_prefix(tmp_path: Path):
    kb = _infra_kb(_namespace_component(), namespaces=["train-ticket"], provisions=["x"])
    declared = declarations_from_prefix(INFRA, kb.model_dump_json(exclude_none=True)[:4096])
    assert declared is not None and declared.namespaces == ["train-ticket"]
    assert SpaceDeclarations.of(kb).namespaces == ["train-ticket"]
    # A KB written before the field reads as "declares none".
    old = '{"space_id": "s", "provisions": [], "components": []}'
    assert declarations_from_prefix("s", old).namespaces == []
    # LocalStorage parity: the same prefix read, the same answer.
    store = LocalStorage(tmp_path)
    store.write_knowledge_base(kb)
    assert store.read_declarations(INFRA).namespaces == ["train-ticket"]


_NAMESPACE_TF = (
    'resource "kubernetes_namespace" "train_ticket" {\n  metadata {\n    name = "%s"\n  }\n}\n'
)


@pytest.fixture
def namespace_kind(monkeypatch):
    """U5 owns the `kubernetes_namespace` entry of the identity tables; until it lands
    the builder is driven through the same table with the entry U5 adds."""
    monkeypatch.setitem(DECLARED_IDENTITIES, "kubernetes_namespace", ("namespace", "metadata.name"))


def test_the_builder_fills_namespaces_on_both_paths(tmp_path: Path, namespace_kind):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "namespace.tf").write_text(_NAMESPACE_TF % "train-ticket")
    kb = KnowledgeBaseBuilder(INFRA, "https://x/ts-infra", "sha1").process_repository(
        repo, exclude_patterns=[]
    )
    assert kb.kind == "infra" and kb.namespaces == ["train-ticket"]

    (repo / "namespace.tf").write_text(_NAMESPACE_TF % "staging")
    again = KnowledgeBaseBuilder(INFRA, "https://x/ts-infra", "sha2").process_incremental(
        repo, kb, [ChangedFile("namespace.tf", "modified")], exclude_patterns=[]
    )
    assert again.namespaces == ["staging"]


def test_a_space_declaring_no_namespace_carries_the_empty_list(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("def f():\n    return 1\n")
    kb = KnowledgeBaseBuilder("svc@main", "https://x/svc", "sha1").process_repository(
        repo, exclude_patterns=[]
    )
    assert kb.namespaces == []


def test_the_plan_overlay_refreshes_namespaces(tmp_path: Path, namespace_kind):
    """`var.namespace` declares nothing to static extraction; a plan's evaluated
    name does, and the space-level union has to follow it."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "namespace.tf").write_text(
        'resource "kubernetes_namespace" "train_ticket" {\n  metadata {\n'
        "    name = var.namespace\n  }\n}\n"
    )
    kb = KnowledgeBaseBuilder(INFRA, "https://x/ts-infra", "sha1").process_repository(
        repo, exclude_patterns=[]
    )
    assert kb.namespaces == []
    plan = {
        "values": {
            "root_module": {
                "resources": [
                    {
                        "address": "kubernetes_namespace.train_ticket",
                        "mode": "managed",
                        "type": "kubernetes_namespace",
                        "name": "train_ticket",
                        "values": {"metadata": [{"name": "train-ticket"}]},
                    }
                ]
            }
        }
    }
    apply_plan_overlay(kb, plan, plan_root="", commit_sha="sha1")
    assert kb.namespaces == ["train-ticket"]


# --- _link_spaces: the union of sibling infra namespaces -------------------------------


class _Storage:
    def __init__(self, kbs):
        self._kbs = {kb.space_id: kb for kb in kbs}
        self.kb_reads: list = []

    def read_knowledge_base(self, space_id):
        self.kb_reads.append(space_id)
        return self._kbs.get(space_id)

    def read_declarations(self, space_id):
        kb = self._kbs.get(space_id)
        return None if kb is None else SpaceDeclarations.of(kb)

    def read_cross_repo_edges(self, space_id):
        return None


def _order_kb() -> KnowledgeBase:
    qn = f"route:POST:{PATH}"
    return KnowledgeBase(
        space_id=ORDER,
        repo_url="https://github.com/FudanSELab/ts-order-service.git",
        commit_sha="d" * 40,
        service_name="ts-order-service",
        components=[
            Component(
                id=f"{ORDER}::{qn}",
                type="route",
                name=f"POST {PATH}",
                qualified_name=qn,
                file_path="OrderController.java",
                start_line=1,
                language="java",
                space_id=ORDER,
                framework="spring",
            )
        ],
    )


def _calls_through(storage, scope, host):
    edges, _, _ = _link_spaces(
        storage, scope, caller_space_id=CALLER, client_calls=[_call(host)], symbol_imports=[]
    )
    return [e for e in edges.edges if e.edge_type == "CALLS_REMOTE"]


def test_link_spaces_strips_a_namespace_an_infra_sibling_declares():
    infra = _infra_kb(_namespace_component(), namespaces=["train-ticket"])
    storage = _Storage([infra, _order_kb()])
    [edge] = _calls_through(
        storage, [CALLER, ORDER, INFRA], "ts-order-service.train-ticket.svc:12031"
    )
    assert edge.to_id == f"{ORDER}::route:POST:{PATH}"
    assert edge.match.service == "ts-order-service.train-ticket.svc"
    assert "via kubernetes dns form: ts-order-service.train-ticket.svc" in edge.evidence
    # The namespace is read off the declaration prefix: the infra KB is never opened.
    assert INFRA not in storage.kb_reads


def test_link_spaces_without_the_declaring_infra_space_leaves_the_form_pending():
    storage = _Storage([_order_kb()])
    [edge] = _calls_through(storage, [CALLER, ORDER], "ts-order-service.train-ticket.svc:12031")
    assert edge.pending and edge.match.service == "ts-order-service.train-ticket.svc"
    # Nothing named the order space, so it was never opened either.
    assert ORDER not in storage.kb_reads


def test_link_spaces_a_namespace_a_code_space_claims_is_not_one():
    """Only an infra sibling declares namespaces: a code space's list is ignored."""
    code = _order_kb().model_copy(update={"namespaces": ["train-ticket"]})
    storage = _Storage([code])
    [edge] = _calls_through(storage, [CALLER, ORDER], "ts-order-service.train-ticket.svc")
    assert edge.pending


def test_link_spaces_resolves_svc_with_no_namespace_and_no_infra():
    storage = _Storage([_order_kb()])
    [edge] = _calls_through(storage, [CALLER, ORDER], "ts-order-service.svc.cluster.local:12031")
    assert edge.to_id == f"{ORDER}::route:POST:{PATH}"


# --- images as a key to the repository ---------------------------------------------------


def _deployment(image: str, *, name: str = "ts_order_service", source: str = "tool") -> Component:
    return Component(
        id=f"{INFRA}::kubernetes_deployment.{name}",
        type="resource",
        name=name,
        qualified_name=f"kubernetes_deployment.{name}",
        file_path="deployments.tf",
        start_line=1,
        language="terraform",
        space_id=INFRA,
        evaluated=EvaluatedOverlay(
            values={"image": image},
            provenance=ProseProvenance(source=source, commit_sha="a" * 40, confidence=1.0),
        ),
    )


def _code(space_id: str, service_name: str | None) -> SpaceDeclarations:
    return SpaceDeclarations(space_id=space_id, service_name=service_name, kind="code")


def test_an_evaluated_image_annotates_the_code_space_that_builds_it():
    infra = _infra_kb(_deployment("codewisdom/ts-order-service:1.2"))
    siblings = {
        ORDER: _code(ORDER, "ts-order-service"),
        CALLER: _code(CALLER, "ts-preserve-service"),
    }
    [note] = provisioned_by_annotations(infra, siblings)
    assert note == ProvisionedBy(
        from_id=f"{INFRA}::kubernetes_deployment.ts_order_service",
        to_space=ORDER,
        source="tool",
        evidence="image = codewisdom/ts-order-service:1.2 (kubernetes_deployment.ts_order_service)",
        kind="image",
    )


@pytest.mark.parametrize(
    "image",
    [
        "codewisdom/ts-order-service:1.2",
        "registry.local:5000/team/TS-Order-Service:latest",
        "ts-order-service",
        "codewisdom/ts-order-service@sha256:" + "0" * 64,
    ],
)
def test_the_image_basename_is_the_last_path_segment_before_tag_or_digest(image):
    infra = _infra_kb(_deployment(image))
    notes = provisioned_by_annotations(infra, {ORDER: _code(ORDER, "ts-order-service")})
    assert [(n.to_space, n.kind) for n in notes] == [(ORDER, "image")]


def test_the_image_matches_the_repository_name_when_no_service_name_does():
    infra = _infra_kb(_deployment("codewisdom/ts-order-service:1.2"))
    notes = provisioned_by_annotations(infra, {ORDER: _code(ORDER, "order")})
    assert [n.to_space for n in notes] == [ORDER]


def test_an_image_naming_two_spaces_is_a_tie_with_no_annotation():
    """`ts-order-service` is one space's declared name and another's repository."""
    infra = _infra_kb(_deployment("codewisdom/ts-order-service:1.2"))
    siblings = {
        "orders@main": _code("orders@main", "ts-order-service"),
        ORDER: _code(ORDER, "order"),
    }
    assert provisioned_by_annotations(infra, siblings) == []


def test_an_image_naming_nothing_annotates_nothing_and_infra_is_never_a_target():
    infra = _infra_kb(_deployment("bitnami/mysql:8"))
    siblings = {
        ORDER: _code(ORDER, "ts-order-service"),
        "mysql@main": SpaceDeclarations(space_id="mysql@main", service_name="mysql", kind="infra"),
    }
    assert provisioned_by_annotations(infra, siblings) == []


def test_the_name_rule_and_the_image_rule_are_counted_apart():
    deployment = _deployment("codewisdom/ts-order-service:1.2").model_copy(
        update={"declares": {"service": ["ts-order-service"]}}
    )
    notes = provisioned_by_annotations(
        _infra_kb(deployment), {ORDER: _code(ORDER, "ts-order-service")}
    )
    assert sorted((n.kind, n.source) for n in notes) == [("image", "tool"), ("name", "ast")]
    assert next(n for n in notes if n.kind == "name").evidence == (
        "kubernetes_deployment.ts_order_service name = ts-order-service"
    )


def test_a_component_with_no_evaluated_image_annotates_nothing():
    """R40: a template in source is not read here - the evaluated value is the only input."""
    bare = _deployment("x").model_copy(update={"evaluated": None})
    assert (
        provisioned_by_annotations(_infra_kb(bare), {ORDER: _code(ORDER, "ts-order-service")}) == []
    )


def test_provisioned_by_kind_defaults_to_name():
    note = ProvisionedBy(from_id="a::b", to_space="c", evidence="e")
    assert note.kind == "name"


def test_an_infra_gateway_sharing_the_code_services_name_is_never_a_dns_form_target():
    """Fix round 1: excluding the infra space when a rung is *chosen* is not enough -
    the route lookup under the chosen name must not offer the infra space's routes
    either, or a gateway named after the service wins by total order."""
    names = {INFRA: "ts-order-service", ORDER: "ts-order-service", CALLER: "ts-preserve-service"}
    routes = [_route(INFRA), _route()]
    result = _link(
        ["ts-order-service.train-ticket.svc"],
        names=names,
        routes=routes,
        namespaces={"train-ticket"},
        infra_spaces={INFRA},
    )
    [edge] = result.matched_edges
    assert edge.to_id == ROUTE_ID
    assert result.ambiguous_calls == []
    # The host as written still reaches both: the gateway answers for its own name.
    bare = _link(["ts-order-service"], names=names, routes=routes, infra_spaces={INFRA})
    assert {e.to_id for e in bare.matched_edges} <= {ROUTE_ID, f"{INFRA}::route:POST:{PATH}"}
    assert len(bare.ambiguous_calls) == 1
