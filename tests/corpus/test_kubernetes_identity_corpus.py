"""Against the real estate: Kubernetes DNS forms of a real call.

Every train-ticket caller writes the bare `http://ts-x-service:port` form, so no
corpus edge moves and the proof is a constructed call: the real
`PreserveServiceImpl.createOrder` call to `POST /api/v1/orderservice/order`, rewritten
into each DNS form a caller in the cluster could write, linked against the real route
set with the namespaces the real `ts-infra` member declares.

Ruling R39: on this base `ts-infra` declares no namespace - its only one is
`kubernetes_namespace.train_ticket { metadata { name = var.namespace } }`, which
U5's fold evaluates and static extraction does not. So the namespace-qualified forms
(rung 3) must stay unmatched here - the never-invent outcome - and their resolution
is asserted only once `train-ticket` is declared; rung 2 (`.svc`, `.svc.cluster.local`
with the bare service name) is asserted on the real routes now. Rung 3 is proved
hermetically in tests/unit/test_kubernetes_identity.py. Skips without
``LOREKEEPER_CORPUS_DIR`` like the rest of this directory.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.corpus.seams import collect_seams, link_collected
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.linker import CrossRepoLinker, LinkResult
from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.ingestion.inferred_overlay import apply_inferred_overlay
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.models.schema import KnowledgeBase, SpaceDeclarations

from .corpora import Corpus

pytestmark = [pytest.mark.corpus]

CALLER = "ts-preserve-service@master"
CALLER_QN = "preserve.service.PreserveServiceImpl.createOrder"
PATH = "/api/v1/orderservice/order"


@pytest.fixture(scope="module")
def seams(train_ticket: Corpus, train_ticket_root: Path):
    return collect_seams(train_ticket, train_ticket_root)


@pytest.fixture(scope="module")
def infra(train_ticket: Corpus, ts_infra_root: Path) -> KnowledgeBase:
    (member,) = train_ticket.members
    excludes = list(train_ticket.exclude)
    builder = KnowledgeBaseBuilder(member.space_id, member.clone_url, member.pinned_sha)
    kb = builder.process_repository(ts_infra_root, exclude_patterns=excludes)
    # R39: the namespace ts-infra declares is `var.namespace`, folded by U5's
    # inferred overlay - the pass `_run_ingest` runs after the build - so the fixture runs
    # it too and the rung-3 cases below no longer skip.
    configuration = read_configuration(
        ts_infra_root, excludes, space_id=member.space_id, commit_sha=member.pinned_sha
    )
    apply_inferred_overlay(
        kb, configuration, member.pinned_sha, repo_path=ts_infra_root, exclude_patterns=excludes
    )
    return kb


@pytest.fixture(scope="module")
def bare_call(seams) -> ClientCall:
    (call,) = [
        c
        for c in seams.calls
        if c.space_id == CALLER
        and c.caller_qualified_name == CALLER_QN
        and c.url_pattern == f"http://ts-order-service{PATH}"
    ]
    return call


def _link(seams, infra: KnowledgeBase, call: ClientCall, host: str) -> LinkResult:
    """The real routes, components and service names; the namespaces as the
    declaration prefix of the real infra member reports them."""
    namespaces = SpaceDeclarations.of(infra).namespaces
    return CrossRepoLinker(
        routes=seams.routes,
        client_calls=[dataclasses.replace(call, url_pattern=f"http://{host}{PATH}")],
        space_id_to_service_name=seams.service_names,
        components=seams.components,
        namespaces=namespaces,
    ).link_calls_to_routes()


def test_the_real_infra_member_declares_the_namespace_the_fold_resolves(infra):
    """`var.namespace` is not a literal, so static extraction reads no namespace (R39); the
    fold of its default (U5, run by the fixture as the ingest runs it) declares the one."""
    assert infra.kind == "infra"
    assert infra.namespaces == ["train-ticket"]
    assert SpaceDeclarations.of(infra).namespaces == ["train-ticket"]


@pytest.mark.parametrize(
    "host, form",
    [
        ("ts-order-service.svc:12031", "ts-order-service.svc"),
        ("ts-order-service.svc.cluster.local", "ts-order-service.svc.cluster.local"),
        ("ts-order-service.svc.cluster.local:12031", "ts-order-service.svc.cluster.local"),
    ],
)
def test_a_svc_form_resolves_to_the_bare_calls_route(seams, infra, bare_call, host, form):
    [bare] = _link(seams, infra, bare_call, "ts-order-service:12031").matched_edges
    assert bare.to_id == f"ts-order-service@master::route:POST:{PATH}"
    result = _link(seams, infra, bare_call, host)
    [edge] = result.matched_edges
    assert (edge.from_id, edge.to_id) == (bare.from_id, bare.to_id)
    assert edge.evidence == f"POST http://{form}{PATH} -> {PATH} via kubernetes dns form: {form}"
    assert edge.match.service == form
    assert result.statistics["kubernetes_dns_forms"] == 1


@pytest.mark.parametrize(
    "host",
    [
        "ts-order-service.train-ticket.svc:12031",
        "ts-order-service.train-ticket.svc.cluster.local",
    ],
)
def test_a_namespace_qualified_form_resolves_only_once_the_namespace_is_declared(
    seams, infra, bare_call, host
):
    result = _link(seams, infra, bare_call, host)
    if "train-ticket" not in infra.namespaces:
        # The never-invent outcome: `train-ticket` is a label nobody declared.
        assert result.matched_edges == []
        [pending] = result.pending_edges
        assert pending.match.service == host.split(":", 1)[0]
        pytest.skip("needs U5's var.namespace fold")
    [bare] = _link(seams, infra, bare_call, "ts-order-service:12031").matched_edges
    [edge] = result.matched_edges
    assert edge.to_id == bare.to_id
    assert f"via kubernetes dns form: {host.split(':', 1)[0]}" in edge.evidence


def test_an_unknown_namespace_stays_unmatched(seams, infra, bare_call):
    result = _link(seams, infra, bare_call, "ts-order-service.other-ns.svc")
    assert result.matched_edges == []
    assert [e.match.service for e in result.pending_edges] == ["ts-order-service.other-ns.svc"]


def test_the_real_corpus_edge_count_holds(seams):
    result = link_collected(seams)
    # 233 -> 244 on 2026-10-10 with the client-call fix (one call per reaching URL binding).
    assert len(result.matched_edges) == 246
    assert result.statistics["kubernetes_dns_forms"] == 0
