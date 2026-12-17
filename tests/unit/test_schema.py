"""Model invariants: the ID shape, and what survives the persisted form.

The models are the wire format. Every artifact is written with
`model_dump_json` and read back with `model_validate_json`, so anything the
round-trip loses is lost permanently - there is no second copy to recover it from.

Most of the schema's behaviour is pinned where it is used: `to_markdown` /
`from_markdown` in `test_prose.py`, `of_kind`, `overview_vector_key` and
`to_index_metadata`'s `component_type -> type` projection in
`test_semantic_search.py`. What is left, and is here, is the part every one of
those depends on: the two-colon ID shape that makes a space recoverable from an
endpoint, and the discriminated `match` that makes a pending edge self-describing.
"""

import json

import pytest
from pydantic import ValidationError

from lorekeeper.cross_repo.route_detector import route_qualified_name
from lorekeeper.models.schema import (
    Component,
    CrossRepoEdge,
    CrossRepoEdges,
    DOC_EDGE_TYPES,
    HttpMatch,
    KnowledgeBase,
    PageMatch,
    ProseProvenance,
    RawEdge,
    ReverseIndex,
    SymbolMatch,
    TopicMatch,
)
from lorekeeper.query.graph_traversal import space_of

_SPACE = "orders@main"
_SHA = "d" * 40


def _component(qualified_name: str, arity: int = 1) -> Component:
    return Component(
        id=f"{_SPACE}::{qualified_name}#{arity}",
        type="function",
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        file_path="orders/routes.py",
        start_line=10,
        end_line=20,
        language="python",
        space_id=_SPACE,
        arity=arity,
        stable_key=f"{qualified_name.rsplit('.', 1)[-1]}#{arity}",
    )


# --- (a) the component ID -------------------------------------------------


def test_a_component_id_is_its_space_and_its_qualified_name():
    """`<space_id>::<qualified_name>` is the graph's only global address."""
    component = _component("orders.routes.list")

    assert component.id == f"{_SPACE}::orders.routes.list#1"
    assert space_of(component.id) == _SPACE
    assert component.id.split("::", 1)[1].startswith(component.qualified_name)


def test_a_space_id_carries_its_branch_after_an_at_sign():
    """A space is one repo on one branch, so the branch is part of the address.

    The separator is doubled precisely so the single `@` - and a route's single
    colons - cannot be mistaken for it.
    """
    assert space_of(f"{_SPACE}::orders.routes.list#1") == _SPACE
    assert space_of("orders@feature/new-checkout::orders.routes.list#1") == (
        "orders@feature/new-checkout"
    )
    # An unnamespaced name has no space, and is reported as such rather than guessed.
    assert space_of("orders.routes.list") is None


def test_a_route_id_keeps_its_contract_colons_out_of_the_namespace_split():
    """A route's qualified name is `route:<METHOD>:<path>`, which is full of colons."""
    qualified = route_qualified_name("GET", "/orders/{id}")
    route = Component(
        id=f"{_SPACE}::{qualified}",
        type="route",
        name="GET /orders/{id}",
        qualified_name=qualified,
        file_path="orders/api.py",
        start_line=1,
        language="python",
        space_id=_SPACE,
        framework="fastapi",
    )

    assert space_of(route.id) == _SPACE
    assert route.id == f"{_SPACE}::route:GET:/orders/{{id}}"
    # The separator is doubled so a bare contract is not read as a space called
    # "route" - which is what a single-colon split would do to every route.
    assert space_of(qualified) is None


# --- (b) the persisted form ----------------------------------------------


def test_a_knowledge_base_round_trips_through_its_persisted_json():
    """Written with `exclude_none`, so the omitted fields must reload as None."""
    kb = KnowledgeBase(
        space_id=_SPACE,
        repo_url="https://example.com/orders.git",
        commit_sha=_SHA,
        service_name="orders",
        components=[_component("orders.routes.list"), _component("orders.store.fetch")],
        call_graph={f"{_SPACE}::orders.routes.list#1": [f"{_SPACE}::orders.store.fetch#1"]},
        extracted_edges=[
            RawEdge(from_name="orders.routes.list", to_name="fetch",
                    edge_type="CALLS", from_id=f"{_SPACE}::orders.routes.list#1", to_arity=1)
        ],
        handled_by={f"{_SPACE}::route:GET:/orders": [f"{_SPACE}::orders.routes.list#1"]},
        metadata={"total_edges": 1},
    )

    reloaded = KnowledgeBase.model_validate_json(
        kb.model_dump_json(indent=2, exclude_none=True)
    )

    assert reloaded == kb
    assert reloaded.components[0].summary is None
    assert reloaded.components[0].arity == 1
    assert reloaded.components[0].stable_key == "list#1"


def test_a_summary_keeps_the_provenance_of_its_own_field():
    """A parsed component whose prose an LLM wrote is structurally still parsed."""
    component = _component("orders.routes.list")
    component.summary = "Lists orders."
    component.summary_provenance = ProseProvenance(
        source="llm", commit_sha=_SHA, confidence=0.6, model_id="a-model"
    )

    reloaded = Component.model_validate_json(component.model_dump_json())

    assert reloaded.summary_provenance.source == "llm"
    assert reloaded.summary_provenance.commit_sha == _SHA


# --- (c) the edge and its match ------------------------------------------


def test_an_edge_with_no_target_is_pending_and_survives_as_such():
    """An unresolved call is persisted rather than discarded or mis-resolved."""
    edge = CrossRepoEdge(
        from_id=f"{_SPACE}::orders.client.charge#1",
        match=HttpMatch(service="billing", method="POST", path="/charge"),
        confidence=0.0,
        evidence="POST http://billing/charge",
    )
    assert edge.pending

    reloaded = CrossRepoEdge.model_validate_json(edge.model_dump_json())

    assert reloaded.to_id is None and reloaded.pending
    assert reloaded.evidence == "POST http://billing/charge"


def test_a_resolved_edge_is_not_pending():
    edge = CrossRepoEdge(
        from_id=f"{_SPACE}::orders.client.charge#1",
        to_id="billing@main::route:POST:/charge",
        match=HttpMatch(service="billing", method="POST", path="/charge"),
        confidence=0.9,
    )

    assert not edge.pending
    assert not CrossRepoEdge.model_validate_json(edge.model_dump_json()).pending


@pytest.mark.parametrize(
    "match",
    [
        HttpMatch(service="billing", method="POST", path="/charge"),
        HttpMatch(service=None, method="GET", path="/charge"),
        SymbolMatch(package="shared.util", qualified_name="shared.util.parse"),
        TopicMatch(topic="orders.created"),
        PageMatch(site="https://acme.atlassian.net/wiki", page_id="810003"),
    ],
)
def test_a_match_reloads_as_its_own_mechanism(match):
    """The mechanism is what a reconcile retries on, from the edge alone.

    Without the discriminator a symbol match reloads as whichever member of the
    union happens to validate, and the retry then looks for the wrong contract.
    """
    edge = CrossRepoEdge(
        from_id=f"{_SPACE}::orders.client.charge#1", match=match, confidence=0.5
    )

    reloaded = CrossRepoEdge.model_validate_json(edge.model_dump_json())

    assert type(reloaded.match) is type(match)
    assert reloaded.match == match


def test_a_shard_may_be_unowned_in_memory_but_still_reloads():
    """A resolution spanning several spaces is a legitimate value with no key.

    The storage layer is what refuses to persist it; the model must not, or the
    query path could not hold the union it builds.
    """
    shard = CrossRepoEdges(
        edges=[
            CrossRepoEdge(
                from_id=f"{_SPACE}::orders.client.charge#1",
                match=SymbolMatch(package="shared", qualified_name="shared.parse"),
                confidence=0.5,
            )
        ]
    )

    reloaded = CrossRepoEdges.model_validate_json(shard.model_dump_json())

    assert reloaded.space_id is None
    assert reloaded.version == "1.0"
    assert reloaded.edges == shard.edges


# --- (d) the bounds that make a confidence comparable --------------------


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_a_confidence_outside_zero_to_one_is_refused(confidence):
    """Ranking edges by confidence requires one scale, so the range is enforced."""
    with pytest.raises(ValidationError):
        CrossRepoEdge(
            from_id=f"{_SPACE}::orders.client.charge#1",
            match=HttpMatch(service="billing", method="POST", path="/charge"),
            confidence=confidence,
        )

    with pytest.raises(ValidationError):
        ProseProvenance(commit_sha=_SHA, confidence=confidence)


def test_an_unknown_component_type_is_refused():
    """The type drives rendering and the route/callable split; a new one is a decision."""
    with pytest.raises(ValidationError):
        Component(
            id=f"{_SPACE}::orders.thing",
            type="widget",
            name="thing",
            qualified_name="orders.thing",
            file_path="orders/thing.py",
            start_line=1,
            language="python",
            space_id=_SPACE,
        )


# --- (e) PageMatch, REFERENCES_REMOTE, DOC_EDGE_TYPES, KB/RI doc fields ---


def test_a_page_reference_edge_round_trips_pending_and_resolved():
    """REFERENCES_REMOTE: pending is to_id None, the match is self-describing."""
    edge = CrossRepoEdge(
        from_id=f"{_SPACE}::page.810001",
        edge_type="REFERENCES_REMOTE",
        match=PageMatch(site="https://acme.atlassian.net/wiki", page_id="810099"),
        confidence=0.0,
        source="ast",
        evidence="pending: page 810099 (no doc space in the hyperspace resolves it)",
    )
    assert edge.pending

    reloaded = CrossRepoEdge.model_validate_json(edge.model_dump_json())

    assert reloaded.pending and reloaded.edge_type == "REFERENCES_REMOTE"
    assert type(reloaded.match) is PageMatch
    assert reloaded.match.page_id == "810099"


def test_doc_edge_types_is_the_population_predicate():
    """One frozenset, two members - every guard site keys on it, never on a literal."""
    assert DOC_EDGE_TYPES == frozenset({"DOCUMENTS", "REFERENCES_REMOTE"})
    assert "CALLS_REMOTE" not in DOC_EDGE_TYPES


def test_a_knowledge_base_without_the_doc_fields_parses_with_empty_maps():
    """Every KB written before the doc fields reloads unchanged - absent key, empty default."""
    kb = KnowledgeBase(space_id=_SPACE, repo_url="r", commit_sha=_SHA)
    dumped = json.loads(kb.model_dump_json(exclude_none=True))
    for key in ("contains", "references", "described_by"):
        del dumped[key]

    reloaded = KnowledgeBase.model_validate_json(json.dumps(dumped))

    assert reloaded.contains == {} and reloaded.references == {}
    assert reloaded.described_by == {}


def test_a_reverse_index_without_the_doc_maps_parses_with_empty_maps():
    index = ReverseIndex(space_id=_SPACE, callers={"a": ["b"]})
    dumped = json.loads(index.model_dump_json())
    for key in ("contained_by", "referenced_by", "describes"):
        del dumped[key]

    reloaded = ReverseIndex.model_validate_json(json.dumps(dumped))

    assert reloaded.callers == {"a": ["b"]}
    assert reloaded.contained_by == {} and reloaded.referenced_by == {}
    assert reloaded.describes == {}
