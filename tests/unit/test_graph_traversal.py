"""Traversal engine honesty: edge provenance and completeness signals.

The engine used to answer with a bare adjacency walk: every edge was an
indistinguishable `(from, to)` pair, and a walk stopped by `max_nodes`,
`max_depth` or a repo boundary returned exactly the same shape as a walk that
finished. Both properties are asserted here at the engine level; the wire-level
counterparts live in tests/integration/test_mcp_protocol.py.

Sections (c) onward were added later and cover the rest of the engine's
surface: the backward and bidirectional walks, `find_paths` and `get_subgraph`,
none of which had a direct test - which is how three missing methods
survived.
"""

import pytest

from lorekeeper.models.schema import (
    Component,
    CrossRepoEdge,
    CrossRepoEdges,
    HttpMatch,
    KnowledgeBase,
    TopicMatch,
)
from lorekeeper.query.graph_traversal import (
    AST_CALL_EDGE,
    GraphTraversal,
    HANDLED_BY_EDGE,
    UNKNOWN_EDGE,
    space_of,
)


def _component(component_id: str) -> Component:
    space_id, qualified_name = component_id.split("::", 1)
    return Component(
        id=component_id,
        type="function",
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        file_path="mod.py",
        start_line=1,
        language="python",
        space_id=space_id,
    )


def _kb(space_id: str, component_ids, call_graph=None, handled_by=None) -> KnowledgeBase:
    return KnowledgeBase(
        space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="a" * 40,
        components=[_component(cid) for cid in component_ids],
        call_graph=call_graph or {},
        handled_by=handled_by or {},
    )


def _chain(length: int) -> GraphTraversal:
    """A straight chain s::n0 -> s::n1 -> ... of `length` nodes."""
    ids = [f"s::n{i}" for i in range(length)]
    call_graph = {ids[i]: [ids[i + 1]] for i in range(length - 1)}
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb("s", ids, call_graph))
    traverser._build_reverse_index()
    return traverser


# --- (a) provenance ---------------------------------------------------------


def test_space_is_recoverable_from_a_namespaced_id():
    """The namespaced ID format is what lets an unloaded endpoint still be placed."""
    assert space_of("orders::orders.routes.list") == "orders"
    assert space_of("not-namespaced") is None


def test_intra_repo_call_edges_are_labelled_as_ast_facts():
    traverser = _chain(3)

    provenance = traverser.get_edge_provenance("s::n0", "s::n1")
    assert provenance == AST_CALL_EDGE
    assert provenance.source == "ast"
    assert provenance.confidence == 1.0
    assert provenance.edge_type == "CALLS"


def test_cross_repo_edges_keep_their_own_provenance():
    """The linker's edge_type/source/confidence/evidence must survive the merge."""
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb("gw", ["gw::client.call"]))
    traverser.load_knowledge_base(_kb("orders", ["orders::routes.list"]))

    added = traverser.add_cross_repo_edges(CrossRepoEdges(edges=[
        CrossRepoEdge(
            from_id="gw::client.call",
            to_id="orders::routes.list",
            edge_type="CALLS_REMOTE",
            match=HttpMatch(service="orders", method="GET", path="/orders"),
            confidence=0.55,
            source="heuristic",
            evidence="path-only match; service identity unresolved",
        )
    ]))
    traverser._build_reverse_index()

    assert added == 1
    assert traverser.describe_edge("gw::client.call", "orders::routes.list") == {
        "edge_type": "CALLS_REMOTE",
        "source": "heuristic",
        "confidence": 0.55,
        "evidence": "path-only match; service identity unresolved",
    }
    # Traversable in both directions, as before - just no longer anonymous.
    assert traverser.get_callees("gw::client.call") == ["orders::routes.list"]
    assert traverser.get_callers("orders::routes.list") == ["gw::client.call"]


def test_a_non_call_edge_type_is_not_rendered_as_a_call():
    """A SUBSCRIBES edge keeps its type instead of appearing as a call."""
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb("pub", ["pub::emit"]))
    traverser.load_knowledge_base(_kb("sub", ["sub::handle"]))
    traverser.add_cross_repo_edges([
        CrossRepoEdge(
            from_id="pub::emit", to_id="sub::handle", edge_type="SUBSCRIBES",
            match=TopicMatch(topic="orders.created"),
            confidence=0.6, source="heuristic",
        )
    ])

    assert traverser.describe_edge("pub::emit", "sub::handle")["edge_type"] == "SUBSCRIBES"


def test_higher_confidence_wins_when_the_same_edge_arrives_twice():
    """Merge order must not be able to downgrade a known edge."""
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb("a", ["a::x"]))
    traverser.load_knowledge_base(_kb("b", ["b::y"]))

    match = HttpMatch(service="b", method="GET", path="/y")
    weak = CrossRepoEdge(
        from_id="a::x", to_id="b::y", match=match, confidence=0.5, source="heuristic"
    )
    strong = CrossRepoEdge(
        from_id="a::x", to_id="b::y", match=match, confidence=0.95, source="heuristic"
    )
    traverser.add_cross_repo_edges([strong, weak])

    assert traverser.describe_edge("a::x", "b::y")["confidence"] == 0.95
    # Still a single adjacency entry.
    assert traverser.get_callees("a::x") == ["b::y"]


def test_edges_folded_in_without_provenance_are_reported_unknown():
    """A bare caller->[callee] mapping is not silently promoted to an AST fact."""

    class _Store:
        def read_knowledge_base(self, space_id):
            return _kb("s", ["s::a"])

    traverser = GraphTraversal()
    traverser.load_multiple_spaces(_Store(), ["s"], {"s::a": ["other::b"]})

    assert traverser.describe_edge("s::a", "other::b") == UNKNOWN_EDGE.as_dict()
    assert traverser.describe_edge("s::a", "other::b")["source"] == "unknown"


def test_describe_edge_never_invents_provenance_for_an_unknown_pair():
    traverser = _chain(2)
    assert traverser.describe_edge("s::n0", "s::nope")["source"] == "unknown"


# --- (b) completeness signals ----------------------------------------------


def test_complete_traversal_reports_itself_complete():
    """The negative case matters: a finished walk must not claim truncation."""
    result = _chain(3).traverse_forward(["s::n0"], max_depth=10, max_nodes=100)

    assert result.truncated is False
    assert result.limits_hit == []
    assert result.unresolved_targets == []
    assert result.missing_seeds == []
    assert len(result.visited_nodes) == 3


def test_max_nodes_truncation_is_reported():
    result = _chain(10).traverse_forward(["s::n0"], max_depth=100, max_nodes=4)

    assert result.truncated is True
    assert result.limits_hit == ["max_nodes"]
    assert len(result.visited_nodes) == 4


def test_max_depth_truncation_is_reported():
    result = _chain(10).traverse_forward(["s::n0"], max_depth=2, max_nodes=100)

    assert result.truncated is True
    assert result.limits_hit == ["max_depth"]
    assert sorted(result.visited_nodes) == ["s::n0", "s::n1", "s::n2"]


def test_depth_limit_reached_on_a_leaf_is_not_truncation():
    """A limit is only "hit" when it actually cut something off."""
    # Chain of 3 nodes explored to exactly its depth: nothing was abandoned.
    result = _chain(3).traverse_forward(["s::n0"], max_depth=2, max_nodes=100)

    assert result.truncated is False
    assert result.limits_hit == []


def test_node_cap_reached_exactly_as_the_frontier_empties_is_not_truncation():
    result = _chain(3).traverse_forward(["s::n0"], max_depth=100, max_nodes=3)

    assert result.truncated is False
    assert result.limits_hit == []


def test_endpoint_in_an_unloaded_space_is_reported_not_dropped():
    """A cross-space callee used to terminate the walk with no trace of the edge."""
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb("s", ["s::a"]))
    traverser.add_cross_repo_edges([
        CrossRepoEdge(
            from_id="s::a", to_id="ghost::b",
            match=HttpMatch(service="ghost", method="GET", path="/b"),
            confidence=0.7, source="heuristic"
        )
    ])
    traverser._build_reverse_index()

    result = traverser.traverse_forward(["s::a"], max_depth=5, max_nodes=100)

    assert result.unresolved_targets == ["ghost::b"]
    assert "ghost::b" not in result.visited_nodes
    assert ("s::a", "ghost::b") in result.edges
    # Not a limit - the graph simply ends here, and says why.
    assert result.limits_hit == []


def test_every_edge_endpoint_is_accounted_for():
    """The invariant that makes the result readable: no dangling IDs.

    `edges` could previously reference an ID absent from `visited_nodes` with
    nothing explaining it, so a caller could not tell an unexplored node from a
    nonexistent one.
    """
    traverser = GraphTraversal()
    traverser.load_knowledge_base(
        _kb("s", [f"s::n{i}" for i in range(6)],
            {"s::n0": ["s::n1", "s::n2"], "s::n1": ["s::n3"], "s::n2": ["s::n4"]})
    )
    traverser.add_cross_repo_edges([
        CrossRepoEdge(
            from_id="s::n3", to_id="ghost::x",
            match=HttpMatch(service="ghost", method="GET", path="/x"),
            confidence=0.7, source="heuristic"
        )
    ])
    traverser._build_reverse_index()

    for max_nodes in range(1, 8):
        result = traverser.traverse_forward(
            ["s::n0"], max_depth=10, max_nodes=max_nodes
        )
        accounted = set(result.visited_nodes) | set(result.unresolved_targets)
        dangling = {
            node_id
            for edge in result.edges
            for node_id in edge
            if node_id not in accounted
        }
        assert not dangling, f"max_nodes={max_nodes} left {dangling} unexplained"


def test_missing_seed_is_reported():
    """A seed that is not in the graph is not the same as a seed with no callees."""
    result = _chain(2).traverse_forward(["s::nope"], max_depth=5)

    assert result.missing_seeds == ["s::nope"]
    assert result.visited_nodes == []


def test_bidirectional_merges_completeness_from_both_directions():
    traverser = _chain(10)

    # max_nodes splits 2/direction, so both halves truncate.
    result = traverser.traverse_bidirectional(["s::n5"], max_depth=10, max_nodes=4)

    assert result.truncated is True
    assert result.limits_hit == ["max_nodes"]


# --- (c) the backward walk --------------------------------------------------


def test_backward_walk_follows_callers():
    result = _chain(4).traverse_backward(["s::n3"], max_depth=10, max_nodes=100)

    assert sorted(result.visited_nodes) == ["s::n0", "s::n1", "s::n2", "s::n3"]
    assert result.truncated is False
    assert result.depth_map["s::n0"] == 3


def test_backward_edges_stay_oriented_caller_to_callee():
    """`edges` is always (from, to). Walking backwards must not reverse the arrow."""
    result = _chain(3).traverse_backward(["s::n2"], max_depth=10, max_nodes=100)

    assert sorted(result.edges) == [("s::n0", "s::n1"), ("s::n1", "s::n2")]


def test_backward_truncation_is_reported():
    result = _chain(10).traverse_backward(["s::n9"], max_depth=100, max_nodes=4)

    assert result.truncated is True
    assert result.limits_hit == ["max_nodes"]
    assert len(result.visited_nodes) == 4


def test_backward_walk_reports_a_caller_it_cannot_inspect():
    """A cross-space caller is named, not dropped - the reverse of the forward fix."""
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb("s", ["s::handler"]))
    traverser.add_cross_repo_edges([
        CrossRepoEdge(
            from_id="ghost::client", to_id="s::handler",
            match=HttpMatch(service="s", method="GET", path="/h"),
            confidence=0.7, source="heuristic",
        )
    ])
    traverser._build_reverse_index()

    result = traverser.traverse_backward(["s::handler"], max_depth=5, max_nodes=100)

    assert result.unresolved_targets == ["ghost::client"]
    assert ("ghost::client", "s::handler") in result.edges
    assert result.limits_hit == []


def test_no_edge_endpoint_is_left_unexplained_in_either_direction():
    """The readability invariant, held across both walks and every node cap."""
    traverser = GraphTraversal()
    traverser.load_knowledge_base(
        _kb("s", [f"s::n{i}" for i in range(6)],
            {"s::n0": ["s::n1"], "s::n1": ["s::n2"],
             "s::n3": ["s::n0"], "s::n4": ["s::n3"], "s::n5": ["s::n4"]})
    )
    traverser.add_cross_repo_edges([
        CrossRepoEdge(
            from_id="s::n2", to_id="ghost::out",
            match=HttpMatch(service="ghost", method="GET", path="/out"),
            confidence=0.7, source="heuristic",
        ),
        CrossRepoEdge(
            from_id="ghost::in", to_id="s::n5",
            match=HttpMatch(service="s", method="GET", path="/in"),
            confidence=0.7, source="heuristic",
        ),
    ])
    traverser._build_reverse_index()

    walks = {
        "backward": traverser.traverse_backward,
        "bidirectional": traverser.traverse_bidirectional,
    }
    for name, walk in walks.items():
        for max_nodes in range(1, 9):
            result = walk(["s::n0"], max_depth=10, max_nodes=max_nodes)
            accounted = set(result.visited_nodes) | set(result.unresolved_targets)
            dangling = {
                node_id
                for edge in result.edges
                for node_id in edge
                if node_id not in accounted
            }
            assert not dangling, f"{name} max_nodes={max_nodes} left {dangling}"


def test_bidirectional_returns_the_union_of_both_directions():
    """Callers and callees in one answer, and no unresolved noise from either half."""
    traverser = _chain(3)

    result = traverser.traverse_bidirectional(["s::n1"], max_depth=5, max_nodes=100)

    assert sorted(result.visited_nodes) == ["s::n0", "s::n1", "s::n2"]
    assert result.unresolved_targets == []
    assert result.truncated is False


# --- (d) route -> handler is a hop, not a call ------------------------------


def test_a_route_does_not_call_its_handler():
    """The framework invokes the handler; labelling it CALLS invents a caller."""
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb(
        "s", ["s::route:GET:/orders", "s::orders.list"],
        handled_by={"s::route:GET:/orders": ["s::orders.list"]},
    ))
    traverser._build_reverse_index()

    provenance = traverser.get_edge_provenance("s::route:GET:/orders", "s::orders.list")
    assert provenance == HANDLED_BY_EDGE
    assert provenance.edge_type == "HANDLED_BY"
    assert provenance.source == "ast"
    # Still traversable, so a walk arriving at the route continues to the handler.
    assert traverser.get_callees("s::route:GET:/orders") == ["s::orders.list"]


def test_a_pending_cross_repo_edge_is_not_a_hop():
    """A pending edge records that a seam exists, not where it lands."""
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb("s", ["s::client.call"]))

    added = traverser.add_cross_repo_edges([
        CrossRepoEdge(
            from_id="s::client.call", to_id=None,
            match=HttpMatch(service=None, method="GET", path="/unknown"),
            confidence=0.4, source="heuristic",
        )
    ])

    assert added == 0
    assert traverser.get_callees("s::client.call") == []
    result = traverser.traverse_forward(["s::client.call"], max_depth=5)
    assert result.edges == []
    assert result.unresolved_targets == []


def test_a_materialized_reverse_index_is_labelled_like_its_forward_edges():
    """`reverse_index.json` holds pairs inside one space, so they are AST facts."""
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb("s", ["s::caller", "s::callee"]))

    added = traverser.add_reverse_index({"s::callee": ["s::caller"]})

    assert added == 1
    assert traverser.get_edge_provenance("s::caller", "s::callee") == AST_CALL_EDGE
    assert traverser.get_callers("s::callee") == ["s::caller"]
    # Folding the same pair again adds no second adjacency entry.
    assert traverser.add_reverse_index({"s::callee": ["s::caller"]}) == 0


# --- (e) find_paths --------------------------------------------------------


def test_find_paths_returns_the_route_between_two_components():
    assert _chain(4).find_paths("s::n0", "s::n3") == [
        ["s::n0", "s::n1", "s::n2", "s::n3"]
    ]


def test_find_paths_to_an_absent_endpoint_is_empty_not_an_error():
    traverser = _chain(3)

    assert traverser.find_paths("s::n0", "s::nope") == []
    assert traverser.find_paths("s::nope", "s::n2") == []


def test_find_paths_respects_max_depth():
    """A path longer than the budget is not reported as no path at all... it is."""
    traverser = _chain(4)

    assert traverser.find_paths("s::n0", "s::n3", max_depth=2) == []
    assert traverser.find_paths("s::n0", "s::n3", max_depth=3) == [
        ["s::n0", "s::n1", "s::n2", "s::n3"]
    ]


def test_find_paths_stops_at_max_paths():
    """The cap is the caller's budget; three routes must not be returned as three."""
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb(
        "s", ["s::a", "s::b", "s::c", "s::d", "s::e"],
        {"s::a": ["s::b", "s::c", "s::e"], "s::b": ["s::d"],
         "s::c": ["s::b"], "s::e": ["s::c"]},
    ))
    traverser._build_reverse_index()

    # Three routes reach s::d, all of different lengths.
    assert len(traverser.find_paths("s::a", "s::d", max_paths=5)) == 3
    assert len(traverser.find_paths("s::a", "s::d", max_paths=2)) == 2


def test_find_paths_terminates_on_a_cycle():
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb(
        "s", ["s::a", "s::b", "s::c"],
        {"s::a": ["s::b"], "s::b": ["s::c"], "s::c": ["s::a"]},
    ))
    traverser._build_reverse_index()

    assert traverser.find_paths("s::a", "s::c") == [["s::a", "s::b", "s::c"]]


def test_find_paths_reports_every_distinct_route_it_was_asked_for():
    """Two independent hops between the same pair are two answers, not one.

    "Which paths reach the payment service?" is a blast-radius question, and an
    answer naming one of two routes understates the coupling it was asked to
    measure.
    """
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb(
        "s", ["s::entry", "s::left", "s::right", "s::target"],
        {"s::entry": ["s::left", "s::right"],
         "s::left": ["s::target"], "s::right": ["s::target"]},
    ))
    traverser._build_reverse_index()

    paths = traverser.find_paths("s::entry", "s::target", max_paths=5)

    assert sorted(paths) == [
        ["s::entry", "s::left", "s::target"],
        ["s::entry", "s::right", "s::target"],
    ]


# --- (f) subgraph ----------------------------------------------------------


def test_a_subgraph_keeps_only_edges_with_both_endpoints_inside_it():
    """A subgraph that leaks a half-edge points at a node it does not contain."""
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb(
        "s", ["s::a", "s::b", "s::c"],
        {"s::a": ["s::b"], "s::b": ["s::c"]},
    ))
    traverser._build_reverse_index()

    subgraph = traverser.get_subgraph(["s::a", "s::b"])

    assert sorted(subgraph["components"]) == ["s::a", "s::b"]
    assert subgraph["edges"] == [("s::a", "s::b")]


def test_a_subgraph_drops_ids_it_has_no_component_for():
    traverser = _chain(2)

    subgraph = traverser.get_subgraph(["s::n0", "s::ghost"])

    assert list(subgraph["components"]) == ["s::n0"]
    assert subgraph["edges"] == []


# --- (g) the node cap and the seeds ----------------------------------------


def test_the_node_cap_bounds_expansion_not_the_seeds():
    """`max_nodes` bounds expansion; every seed the caller named is always returned.

    A seed is the question, not an answer discovered while walking - dropping one
    would silently answer a different question than the one asked. So the cap can
    only limit what the walk *reaches*, and a run that returned every seed and
    expanded nowhere has cut nothing off, hence reports no truncation.
    """
    traverser = GraphTraversal()
    traverser.load_knowledge_base(_kb("s", ["s::a", "s::b", "s::c"]))

    result = traverser.traverse_forward(["s::a", "s::b", "s::c"], max_nodes=1)

    assert set(result.visited_nodes) == {"s::a", "s::b", "s::c"}
    assert not result.truncated
