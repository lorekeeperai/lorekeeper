"""The builder: ID assignment, callee resolution, and the incremental merge.

`kb_builder` is where the exclusion semantics, the route/handler binding and the
incremental retain-and-replace split all meet, and it was the largest module with
no test module of its own. What it produces is the *only* persisted form of the
graph - the resolved call graph is written, the resolution is not - so a callee
bound to the wrong overload, or an edge pruned as dangling by a rename, is
unrecoverable after the run that made it.

Two of its surfaces are already pinned elsewhere and are not restated here: the
one-matcher exclusion rule (`test_language_extractors.py`) with its CLI-level
additivity (`test_cli_ingest.py`), and `build_reverse_index` /
`group_inbound_edges` (`test_lazy_reads.py`).

Extraction runs over real source in a `tmp_path` repo wherever the property is
about what the walk produces; the resolver and the rename map are exercised
directly, because the cases that matter (an overload set, an ambiguous move) are
easier to state as components than to coax out of a grammar.
"""

from pathlib import Path
from typing import List

from lorekeeper.ingestion.connectors.base import ChangedFile
from lorekeeper.ingestion.kb_builder import (
    KnowledgeBaseBuilder,
    KnowledgeBaseLoader,
)
from lorekeeper.ingestion.languages import ExtractedEdge
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.symbol_linker import SymbolImport
from lorekeeper.models.schema import Component, KnowledgeBase


def _builder(sha: str = "sha1") -> KnowledgeBaseBuilder:
    return KnowledgeBaseBuilder("svc", "https://example.com/svc.git", sha)


def _callable(
    qualified_name: str,
    file_path: str,
    arity: int = 0,
    space_id: str = "svc",
) -> Component:
    """A component as the extractor stamps one: ID carries the arity discriminator."""
    return Component(
        id=f"{space_id}::{qualified_name}#{arity}",
        type="function",
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        file_path=file_path,
        start_line=1,
        language="python",
        space_id=space_id,
        arity=arity,
        stable_key=f"{qualified_name.rsplit('.', 1)[-1]}#{arity}",
    )


def _resolve(
    callee: str,
    caller: Component,
    components: List[Component],
    arity=None,
    receiver=None,
    receiver_type=None,
    implements: List[ExtractedEdge] = (),
):
    by_qualified, by_simple = KnowledgeBaseBuilder.build_resolution_index(components)
    return KnowledgeBaseBuilder._resolve_callee(
        callee,
        caller,
        by_qualified,
        by_simple,
        arity,
        receiver,
        receiver_type,
        KnowledgeBaseBuilder.build_implementor_index(implements),
    )


def _implements(implementor: str, abstraction: str) -> ExtractedEdge:
    return ExtractedEdge(implementor, abstraction, "IMPLEMENTS", from_id=f"svc::{implementor}")


def _inherits(subtype: str, supertype: str) -> ExtractedEdge:
    return ExtractedEdge(subtype, supertype, "INHERITS", from_id=f"svc::{subtype}")


def _method(
    qualified_name: str, file_path: str, arity: int = 0, space_id: str = "svc"
) -> Component:
    """A callable the resolver reads as a class member (own-name receiver check)."""
    component = _callable(qualified_name, file_path, arity, space_id)
    component.type = "method"
    return component


# --- (a) what the builder assigns ------------------------------------------


def test_every_component_id_is_namespaced_by_its_own_space(tmp_path: Path):
    """An ID is the graph's only global address; an unnamespaced one collides."""
    (tmp_path / "a.py").write_text(
        "def helper():\n    return 1\n\n\ndef caller():\n    return helper()\n"
    )
    kb = _builder().process_repository(tmp_path, exclude_patterns=[])

    assert kb.components
    assert all(c.id.startswith("svc::") and c.space_id == "svc" for c in kb.components)

    # And every resolved endpoint is a component of this space - a call graph whose
    # endpoints are synthesized strings is traversable only by accident.
    ids = {c.id for c in kb.components}
    endpoints = set(kb.call_graph) | {
        callee for callees in kb.call_graph.values() for callee in callees
    }
    assert endpoints <= ids


def test_a_placeholder_service_name_is_persisted_beside_the_fallback(tmp_path: Path):
    """The builder keeps the hole the ladder skipped, as a declared field."""
    resources = tmp_path / "src" / "main" / "resources"
    resources.mkdir(parents=True)
    (resources / "application.yml").write_text(
        "spring:\n  application:\n    name: ${SERVICE_NAME}\n"
    )
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")

    kb = _builder().process_repository(tmp_path, exclude_patterns=[])

    assert kb.service_name == "svc"
    assert kb.service_name_placeholder == "${SERVICE_NAME}"


def test_the_same_commit_rebuilt_yields_an_identical_graph(tmp_path: Path):
    """Re-ingesting `space_id:commit_sha` is a no-op, which requires this.

    Dedup means the second run normally never happens; `--force` and a redelivered
    trigger mean it sometimes does. If IDs or edges were order-dependent, that
    rebuild would silently republish a *different* graph at the same commit.
    """
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "one.py").write_text("def a():\n    return b()\n\n\ndef b():\n    return 1\n")
    (tmp_path / "pkg" / "two.py").write_text("@app.get('/x')\ndef handler():\n    return {}\n")

    first = _builder().process_repository(tmp_path, exclude_patterns=[])
    second = _builder().process_repository(tmp_path, exclude_patterns=[])

    assert [c.id for c in first.components] == [c.id for c in second.components]
    assert first.call_graph == second.call_graph
    assert first.handled_by == second.handled_by
    assert first.metadata == second.metadata


# --- (b) callee resolution -------------------------------------------------


def test_a_callee_already_qualified_resolves_to_that_exact_component():
    caller = _callable("app.caller", "app.py")
    target = _callable("pkg.mod.run", "mod.py", arity=1)

    assert _resolve("pkg.mod.run", caller, [caller, target]) == target.id


def test_a_unique_simple_name_resolves_from_anywhere_in_the_space():
    """The extractor emits bare last-segment callees, so this is the common path."""
    caller = _callable("app.caller", "app.py")
    target = _callable("other.mod.run", "other.py", arity=1)

    assert _resolve("run", caller, [caller, target]) == target.id


def test_an_ambiguous_simple_name_prefers_the_caller_s_own_file():
    """Two files each defining `run`: the local one is the one being called."""
    caller = _callable("app.caller", "app.py")
    local = _callable("app.run", "app.py", arity=1)
    remote = _callable("other.run", "other.py", arity=1)

    assert _resolve("run", caller, [caller, local, remote]) == local.id


def test_arity_is_what_separates_two_overloads_in_one_file():
    """Overloads share a qualified name, so nothing but the call site's arity picks."""
    caller = _callable("app.caller", "app.py")
    one_arg = _callable("app.Svc.run", "app.py", arity=1)
    two_args = _callable("app.Svc.run", "app.py", arity=2)
    components = [caller, one_arg, two_args]

    assert _resolve("run", caller, components, arity=2) == two_args.id
    assert _resolve("app.Svc.run", caller, components, arity=1) == one_arg.id
    # No arity at the call site leaves the set ambiguous rather than guessing one.
    assert _resolve("run", caller, components) is None


def test_an_arity_mismatch_alone_never_discards_a_unique_candidate():
    """Varargs and defaults mean a mismatch is not proof of a non-match."""
    caller = _callable("app.caller", "app.py")
    varargs = _callable("app.log", "app.py", arity=1)

    assert _resolve("log", caller, [caller, varargs], arity=4) == varargs.id


def test_a_call_through_another_object_never_resolves_to_its_own_caller():
    """The self-call defect: 141 of 723 resolved edges had caller == callee.

    `foodService.createFoodOrder(...)` inside `FoodController.createFoodOrder` used
    to pick the caller, because the receiver was discarded and the same-file
    tie-break then preferred the caller's own file. A self-edge is a false fact
    labelled `source: ast`, which is worse than a missing one.
    """
    caller = _method("ctl.FoodController.createFoodOrder", "ctl.java", arity=2)
    impl = _method("svc.FoodServiceImpl.createFoodOrder", "svc.java", arity=2)

    assert _resolve("createFoodOrder", caller, [caller, impl], 2, "foodService") == impl.id
    # And with the caller as the *only* candidate, no edge beats a wrong one.
    assert _resolve("createFoodOrder", caller, [caller], 2, "foodService") is None


def test_striking_the_caller_does_not_promote_its_own_sibling_overload():
    """`trainService.retrieveByName(a, b)` must not land on the caller's neighbour.

    The caller's class declares two arity-2 `retrieveByName` overloads separated
    only by parameter types. Removing the caller alone left the sibling as the sole
    same-file candidate, so locality resolved a foreign-receiver call to the
    caller's own class. Unresolved is the honest answer once arity has tied.
    """
    caller = _method("ctl.TrainController.retrieveByName", "ctl.java", arity=2)
    sibling = _method("ctl.TrainController.retrieveByName", "ctl.java", arity=2)
    sibling.id = caller.id + ":other"
    impl = _method("svc.TrainServiceImpl.retrieveByName", "svc.java", arity=2)
    iface = _method("svc.TrainService.retrieveByName", "iface.java", arity=2)

    assert (
        _resolve("retrieveByName", caller, [caller, sibling, impl, iface], 2, "trainService")
        is None
    )


def test_recursion_still_resolves_however_the_self_call_is_written():
    """A method that really does call itself is a real edge, not the defect."""
    caller = _method("svc.Tree.walk", "tree.java", arity=1)

    assert _resolve("walk", caller, [caller], 1) == caller.id
    assert _resolve("walk", caller, [caller], 1, "this") == caller.id
    assert _resolve("walk", caller, [caller], 1, "self") == caller.id
    # A static call qualified by the caller's own type is also the caller.
    assert _resolve("walk", caller, [caller], 1, "Tree") == caller.id


def test_a_super_call_resolves_to_the_ancestor_rather_than_the_overrider():
    """`super.m()` addresses the declaration being overridden - never the caller."""
    caller = _method("cfg.WebSecurityConfig.authenticationManager", "cfg.java", arity=0)
    parent = _method("base.Adapter.authenticationManager", "base.java", arity=0)

    assert (
        _resolve("authenticationManager", caller, [caller, parent], 0, "super") == parent.id
    )
    assert _resolve("authenticationManager", caller, [caller], 0, "parent") is None


def test_an_uncaptured_receiver_changes_nothing_about_resolution():
    """None means "not captured", so it must not act as a filter of its own."""
    caller = _method("app.C.run", "app.java", arity=1)
    local = _callable("app.helper", "app.java", arity=1)
    remote = _callable("other.helper", "other.java", arity=1)
    components = [caller, local, remote]

    assert _resolve("helper", caller, components, 1) == local.id
    assert _resolve("helper", caller, components, 1, "collaborator") == local.id


def test_arity_settles_an_ambiguous_name_before_the_callers_file_does():
    """`repo.findById(id)` used to reach the caller's own two-arg `findById`.

    The same-file tie-break returned without consulting arity, so a neighbour whose
    signature contradicts the call site beat the one candidate that matched it.
    """
    caller = _method("svc.PriceServiceImpl.deletePriceConfig", "svc.java", arity=2)
    neighbour = _method("svc.PriceServiceImpl.findById", "svc.java", arity=2)
    repository = _method("repo.PriceConfigRepository.findById", "repo.java", arity=1)

    assert (
        _resolve("findById", caller, [caller, neighbour, repository], 1, "priceConfigRepository")
        == repository.id
    )


def test_an_unresolvable_callee_produces_no_edge_rather_than_a_guess(tmp_path: Path):
    """A call into a library is not an intra-space edge; inventing one is worse."""
    (tmp_path / "a.py").write_text("import json\n\n\ndef caller():\n    return json.dumps({})\n")
    kb = _builder().process_repository(tmp_path, exclude_patterns=[])

    caller_id = next(c.id for c in kb.components if c.name == "caller")
    assert kb.call_graph.get(caller_id, []) == []
    # The raw edge survives, so a later pass can re-resolve without a re-parse.
    assert any(e.to_name == "dumps" for e in kb.extracted_edges)


def test_the_receivers_declared_type_beats_every_bare_name_match():
    """Three same-arity, same-type-hash `createFoodOrder`s: only the type separates them.

    `foodService.createFoodOrder(a, headers)` is declared `FoodService foodService`,
    so the candidate declared on `FoodService` is the callee and the two others are
    not - nothing name-, arity- or locality-based can say that.
    """
    caller = _method("ctl.FoodController.createFoodOrder", "ctl.java", arity=2)
    iface = _method("svc.FoodService.createFoodOrder", "iface.java", arity=2)
    impl = _method("svc.FoodServiceImpl.createFoodOrder", "impl.java", arity=2)
    components = [caller, iface, impl]

    assert (
        _resolve("createFoodOrder", caller, components, 2, "foodService", "FoodService")
        == iface.id
    )
    # And with no abstraction declared, the same call still lands on the type named.
    assert (
        _resolve("createFoodOrder", caller, components, 2, "foodService", "FoodServiceImpl")
        == impl.id
    )


def test_a_call_on_an_abstraction_resolves_to_its_sole_implementor():
    """One implementor is exhaustion, so the hop is deterministic rather than a guess.

    Together with the rung above this is what makes `FoodController.createFoodOrder`
    reach `FoodServiceImpl.createFoodOrder` - the acceptance criterion for the fix.
    """
    caller = _method("ctl.FoodController.createFoodOrder", "ctl.java", arity=2)
    iface = _method("svc.FoodService.createFoodOrder", "iface.java", arity=2)
    impl = _method("svc.FoodServiceImpl.createFoodOrder", "impl.java", arity=2)

    assert (
        _resolve(
            "createFoodOrder",
            caller,
            [caller, iface, impl],
            2,
            "foodService",
            "FoodService",
            [_implements("svc.FoodServiceImpl", "FoodService")],
        )
        == impl.id
    )


def test_an_abstraction_with_several_implementors_picks_none_of_them():
    """Two providers is not exhaustion; the edge stays on the contract it names.

    The alternatives remain readable off the persisted IMPLEMENTS edges, so nothing
    is hidden - what is refused is choosing one of them.
    """
    caller = _method("ctl.Controller.pay", "ctl.java", arity=1)
    iface = _method("svc.PayService.pay", "iface.java", arity=1)
    card = _method("svc.CardPayService.pay", "card.java", arity=1)
    cash = _method("svc.CashPayService.pay", "cash.java", arity=1)

    assert (
        _resolve(
            "pay",
            caller,
            [caller, iface, card, cash],
            1,
            "payService",
            "PayService",
            [
                _implements("svc.CardPayService", "PayService"),
                _implements("svc.CashPayService", "PayService"),
            ],
        )
        == iface.id
    )


def test_a_call_on_a_base_interface_reaches_the_subinterfaces_implementor():
    """`extends*` then `implements`: the implementor provides the base's member too.

    `FoodService <-extends- JunkFoodService <-implements- JunkFoodServiceImpl` is an
    ordinary Java shape, and a single-hop index leaves the base with no implementor.
    """
    caller = _method("ctl.FoodController.order", "ctl.java", arity=1)
    base = _method("svc.FoodService.order", "base.java", arity=1)
    impl = _method("svc.JunkFoodServiceImpl.order", "impl.java", arity=1)

    assert (
        _resolve(
            "order",
            caller,
            [caller, base, impl],
            1,
            "foodService",
            "FoodService",
            [
                _implements("svc.JunkFoodServiceImpl", "JunkFoodService"),
                _inherits("svc.JunkFoodService", "FoodService"),
            ],
        )
        == impl.id
    )


def test_two_subinterfaces_with_their_own_implementors_resolve_to_neither():
    """Closure widens what a base reaches, so it can also make a base undecided.

    The call genuinely could be either implementor, so the edge stays on the base and
    both remain enumerable off the persisted edges - the same refusal as one
    abstraction with two direct providers.
    """
    caller = _method("ctl.Controller.order", "ctl.java", arity=1)
    base = _method("svc.FoodService.order", "base.java", arity=1)
    junk = _method("svc.JunkFoodServiceImpl.order", "junk.java", arity=1)
    health = _method("svc.HealthFoodServiceImpl.order", "health.java", arity=1)
    edges = [
        _implements("svc.JunkFoodServiceImpl", "JunkFoodService"),
        _implements("svc.HealthFoodServiceImpl", "HealthFoodService"),
        _inherits("svc.JunkFoodService", "FoodService"),
        _inherits("svc.HealthFoodService", "FoodService"),
    ]

    assert (
        _resolve("order", caller, [caller, base, junk, health], 1, "svc", "FoodService", edges)
        == base.id
    )
    # Each sub-interface is still decided on its own - only the shared base is not.
    index = KnowledgeBaseBuilder.build_implementor_index(edges)
    assert index["JunkFoodService"] == ["svc.JunkFoodServiceImpl"]
    assert sorted(index["FoodService"]) == [
        "svc.HealthFoodServiceImpl",
        "svc.JunkFoodServiceImpl",
    ]


def test_a_cyclic_extends_chain_terminates():
    """Mutual `extends` is illegal Java, but a partial parse can still assert it."""
    index = KnowledgeBaseBuilder.build_implementor_index(
        [
            _inherits("svc.A", "B"),
            _inherits("svc.B", "A"),
            _implements("svc.Impl", "A"),
        ]
    )
    assert index["A"] == ["svc.Impl"]
    assert index["B"] == ["svc.Impl"]


def test_resolution_reads_facts_and_never_which_language_supplied_them():
    """A language declaring no types and no abstractions must resolve as before.

    The two new rungs are stated over an edge and a field, so a language that
    supplies neither simply does not reach them - there is nothing to switch on.
    """
    caller = _method("app.C.run", "app.js", arity=1)
    local = _callable("app.helper", "app.js", arity=1)
    remote = _callable("other.helper", "other.js", arity=1)
    components = [caller, local, remote]

    # Same inputs a JS extractor produces: a receiver, no type, no IMPLEMENTS.
    assert _resolve("helper", caller, components, 1, "collaborator") == local.id
    assert (
        _resolve("helper", caller, components, 1, "collaborator", None, [])
        == local.id
    )
    # And the resolver takes no language argument at all, so it cannot branch on one.
    import inspect

    parameters = inspect.signature(KnowledgeBaseBuilder._resolve_callee).parameters
    assert not any("lang" in name for name in parameters)


def _spring_repo(root: Path) -> None:
    """The whole Spring shape the fix exists for, as three real files.

    Nothing here is contrived: an `@Autowired` field typed by the interface, an
    interface declaring the method, and one `@Service` implementing it. All three
    `createFoodOrder` declarations share arity 2 *and* their parameter-type hash, so
    no name-, arity- or locality-based rung can separate them.
    """
    (root / "FoodService.java").write_text(
        "package svc;\n"
        "public interface FoodService {\n"
        "    Response createFoodOrder(FoodOrder afoi, HttpHeaders headers);\n"
        "}\n"
    )
    (root / "FoodServiceImpl.java").write_text(
        "package svc;\n"
        "public class FoodServiceImpl implements FoodService {\n"
        "    public Response createFoodOrder(FoodOrder afoi, HttpHeaders headers) {\n"
        "        return null;\n"
        "    }\n"
        "}\n"
    )
    (root / "FoodController.java").write_text(
        "package ctl;\n"
        "public class FoodController {\n"
        "    @Autowired\n"
        "    FoodService foodService;\n"
        "    public HttpEntity createFoodOrder(FoodOrder addFoodOrder, HttpHeaders headers) {\n"
        "        return ok(foodService.createFoodOrder(addFoodOrder, headers));\n"
        "    }\n"
        "}\n"
    )


def test_a_controller_call_reaches_the_implementation_through_the_interface(tmp_path: Path):
    """The acceptance criterion, end to end through the real pipeline.

    Before the receiver was carried this resolved to the *caller* - a self-edge
    labelled `source: ast`. Carrying it made the call honest but unresolved. The
    declared type plus the IMPLEMENTS hop is what reaches the implementation, which
    is the only answer a traversal from a controller can use.
    """
    _spring_repo(tmp_path)
    kb = _builder().process_repository(tmp_path, exclude_patterns=[])

    caller = next(
        c.id for c in kb.components if c.qualified_name == "ctl.FoodController.createFoodOrder"
    )
    impl = next(
        c.id for c in kb.components if c.qualified_name == "svc.FoodServiceImpl.createFoodOrder"
    )
    assert kb.call_graph[caller] == [impl]
    # And the false fact this replaced must not come back.
    assert not any(
        callee == caller_id
        for caller_id, callees in kb.call_graph.items()
        for callee in callees
    )


def test_the_interface_hop_survives_a_commit_that_touches_only_the_caller(tmp_path: Path):
    """An incremental rebuild re-resolves from the merged edge list, not the delta.

    The IMPLEMENTS edge lives in the *implementation's* file. Reading only this
    commit's edges would leave a re-extracted controller with no abstraction to hop
    through, so the edge would silently retarget onto the interface.
    """
    _spring_repo(tmp_path)
    first = _builder().process_repository(tmp_path, exclude_patterns=[])

    (tmp_path / "FoodController.java").write_text(
        (tmp_path / "FoodController.java").read_text().replace("return ok(", "return  ok(")
    )
    kb = _builder("sha2").process_incremental(
        tmp_path,
        first,
        [ChangedFile(path="FoodController.java", change_type="modified")],
        exclude_patterns=[],
    )

    caller = next(
        c.id for c in kb.components if c.qualified_name == "ctl.FoodController.createFoodOrder"
    )
    impl = next(
        c.id for c in kb.components if c.qualified_name == "svc.FoodServiceImpl.createFoodOrder"
    )
    assert kb.call_graph[caller] == [impl]


def test_the_resolution_index_keeps_a_whole_overload_set_per_name():
    """Keyed by name it kept only the last definition, silently losing overloads."""
    one_arg = _callable("app.Svc.run", "app.py", arity=1)
    two_args = _callable("app.Svc.run", "app.py", arity=2)

    by_qualified, by_simple = KnowledgeBaseBuilder.build_resolution_index(
        [one_arg, two_args]
    )

    assert by_qualified["app.Svc.run"] == [one_arg, two_args]
    assert by_simple["run"] == [one_arg, two_args]


# --- (c) route nodes are keyed on the contract -----------------------------


def test_one_http_contract_declared_twice_is_one_node_with_two_handlers(tmp_path: Path):
    """A duplicate ID is a silent overwrite in every ID-keyed map downstream.

    Both declarations are still real, so neither HANDLED_BY edge may be dropped:
    the contract becomes one node answered by two handlers.
    """
    (tmp_path / "api_one.py").write_text("@app.get('/health')\ndef health_one():\n    return {}\n")
    (tmp_path / "api_two.py").write_text("@app.get('/health')\ndef health_two():\n    return {}\n")

    builder = _builder()
    kb = builder.process_repository(tmp_path, exclude_patterns=[])

    route_ids = [c.id for c in kb.components if c.type == "route"]
    assert route_ids == ["svc::route:GET:/health"]
    assert len(kb.components) == len({c.id for c in kb.components})
    assert sorted(kb.handled_by["svc::route:GET:/health"]) == sorted(
        c.id for c in kb.components if c.type == "function"
    )
    # Two declarations, one node: the metadata reports both numbers.
    assert kb.metadata["routes_detected"] == 2
    assert kb.metadata["route_components"] == 1


def test_a_duplicate_callable_id_is_not_swallowed_the_way_a_route_is():
    """Only routes are deduped; a colliding callable is a discriminator bug."""
    builder = _builder()
    twin = _callable("app.Svc.run", "app.py", arity=1)

    accepted = builder._accept_components([twin, twin])

    assert accepted == [twin, twin]


# --- (d) the handler hop ---------------------------------------------------


def test_a_handler_matching_only_by_simple_name_is_not_bound():
    """A wrong handler is worse than a missing one, so there is no fallback.

    An inline anonymous callback is named after its own route, so a simple-name
    fallback would bind it to some unrelated `get_root` elsewhere in the repo.
    """
    builder = _builder()
    route = Component(
        id="svc::route:GET:/",
        type="route",
        name="GET /",
        qualified_name="route:GET:/",
        file_path="router.js",
        start_line=1,
        language="javascript",
        space_id="svc",
        framework="express",
    )
    decoy = _callable("elsewhere.get_root", "other.js", arity=0)
    builder.components = [route, decoy]
    builder.edges = [
        ExtractedEdge(
            from_name="route:GET:/",
            to_name="router.get_root",  # the qualified name of a handler that is absent
            edge_type="HANDLED_BY",
            from_id=route.id,
        )
    ]

    builder._resolve_handled_by()

    assert builder.handled_by == {}
    assert builder.routes_without_handler == 1


# --- (e) seam endpoints are bound while the components are in memory -------


def test_a_client_call_whose_caller_is_absent_is_counted_not_dropped():
    """A seam with no traversable endpoint must be reported, not silently kept."""
    builder = _builder()
    builder.components = [_callable("app.known", "app.py", arity=0)]
    builder.client_calls = [
        ClientCall(
            space_id="svc",
            caller_qualified_name="app.vanished",
            method="GET",
            url_pattern="http://users/api/users/1",
            file_path="app.py",
            line=3,
            client_type="requests",
        )
    ]

    builder._check_seam_referential_integrity()

    assert builder.unresolved_seam_endpoints["call_callers"] == 1
    assert builder.client_calls[0].caller_component_id is None


# --- (f) the metadata has to describe the run that happened ----------------


def test_metadata_counts_edges_rather_than_callers(tmp_path: Path):
    """`len(call_graph)` is the number of callers, and understated every count."""
    (tmp_path / "a.py").write_text(
        "def one():\n    return 1\n\n\ndef two():\n    return 2\n\n\n"
        "def caller():\n    return one() + two()\n"
    )
    kb = _builder().process_repository(tmp_path, exclude_patterns=[])

    caller_id = next(c.id for c in kb.components if c.name == "caller")
    assert len(kb.call_graph[caller_id]) == 2
    assert len(kb.call_graph) == 1
    assert kb.metadata["total_edges"] == 2


def test_a_file_that_could_not_be_read_is_reported_not_counted_as_parsed(tmp_path: Path):
    """A KB whose files failed otherwise reported the discovered count and success."""
    (tmp_path / "ok.py").write_text("def ok():\n    return 1\n")
    (tmp_path / "dangling.py").symlink_to(tmp_path / "nowhere.py")

    kb = _builder().process_repository(tmp_path, exclude_patterns=[])

    assert kb.metadata["discovered_file_count"] == 2
    assert kb.metadata["file_count"] == 1
    assert kb.metadata["parse_failures"] == 1


# --- (g) the incremental retain-and-replace split --------------------------


def test_a_route_contract_is_rebuilt_from_the_file_this_run_parsed(tmp_path: Path):
    """A contract can arrive from both halves; the freshly parsed one wins.

    A route node is keyed on its HTTP contract rather than on a declaration site,
    so the retained and re-extracted halves can legitimately both carry it -
    and appending both would put a duplicate ID in the component set.
    """
    (tmp_path / "one.py").write_text("@app.get('/health')\ndef health_one():\n    return {}\n")
    (tmp_path / "two.py").write_text("@app.get('/health')\ndef health_two():\n    return {}\n")
    kb = _builder().process_repository(tmp_path, exclude_patterns=[])

    rebuilt = _builder("sha2").process_incremental(
        tmp_path, kb, [ChangedFile("two.py", "modified")], exclude_patterns=[]
    )

    route_ids = [c.id for c in rebuilt.components if c.type == "route"]
    assert route_ids == ["svc::route:GET:/health"]
    assert len(rebuilt.components) == len({c.id for c in rebuilt.components})
    assert next(c for c in rebuilt.components if c.type == "route").file_path == "two.py"


def test_a_route_in_an_untouched_file_keeps_its_resolved_handler(tmp_path: Path):
    """Resolution runs over this delta only, so the retained hop must be carried.

    Otherwise the route -> handler hop vanishes on the next unrelated commit.
    """
    (tmp_path / "api.py").write_text("@app.get('/health')\ndef health():\n    return {}\n")
    (tmp_path / "other.py").write_text("def unrelated():\n    return 1\n")
    kb = _builder().process_repository(tmp_path, exclude_patterns=[])
    assert kb.handled_by

    (tmp_path / "other.py").write_text("def unrelated():\n    return 2\n")
    rebuilt = _builder("sha2").process_incremental(
        tmp_path, kb, [ChangedFile("other.py", "modified")], exclude_patterns=[]
    )

    assert rebuilt.handled_by == kb.handled_by
    assert rebuilt.metadata["routes_without_handler"] == 0


def test_calls_from_untouched_files_are_retained_and_touched_ones_replaced(tmp_path: Path):
    """An incremental run that re-links from the previous build resurrects deleted calls.

    The shard is the only persisted record of a space's outbound calls, so the
    merge is what decides whether a call the commit deleted stops producing an edge.
    """
    (tmp_path / "kept.py").write_text("def kept():\n    return 1\n")
    (tmp_path / "edited.py").write_text("def edited():\n    return 1\n")
    kb = _builder().process_repository(tmp_path, exclude_patterns=[])
    kept_id = next(c.id for c in kb.components if c.name == "kept")
    edited_id = next(c.id for c in kb.components if c.name == "edited")

    prior = [
        ClientCall("svc", "kept.kept", "GET", "http://a/x", "kept.py", 2, "requests", kept_id),
        ClientCall("svc", "edited.edited", "GET", "http://b/y", "edited.py", 2, "requests", edited_id),
    ]

    builder = _builder("sha2")
    builder.process_incremental(
        tmp_path, kb, [ChangedFile("edited.py", "modified")], exclude_patterns=[]
    )
    merged = builder.merge_client_calls(prior, kb)

    # The deleted call is gone because its file was re-parsed; the untouched one stays.
    assert [c.url_pattern for c in merged] == ["http://a/x"]


def test_imports_follow_the_same_retain_and_replace_split(tmp_path: Path):
    """A deleted import must stop producing a symbol edge, for the same reason."""
    (tmp_path / "kept.py").write_text("def kept():\n    return 1\n")
    (tmp_path / "edited.py").write_text("def edited():\n    return 1\n")
    kb = _builder().process_repository(tmp_path, exclude_patterns=[])
    kept_id = next(c.id for c in kb.components if c.name == "kept")
    edited_id = next(c.id for c in kb.components if c.name == "edited")

    prior = [
        SymbolImport("svc", "kept.kept", "shared.util.parse", kept_id),
        SymbolImport("svc", "edited.edited", "shared.util.render", edited_id),
    ]

    builder = _builder("sha2")
    builder.process_incremental(
        tmp_path, kb, [ChangedFile("edited.py", "modified")], exclude_patterns=[]
    )
    merged = builder.merge_symbol_imports(prior, kb)

    assert [i.imported_qualified_name for i in merged] == ["shared.util.parse"]


def test_a_moved_component_is_remapped_by_its_path_independent_key():
    """Without the map a rename looks like a deletion and prunes inbound edges."""
    old = _callable("old.pkg.run", "old/pkg.py", arity=1)
    new = _callable("new.pkg.run", "new/pkg.py", arity=1)

    remap = KnowledgeBaseBuilder._rename_id_map([old], [new], [("old/pkg.py", "new/pkg.py")])

    assert remap == {old.id: new.id}


def test_an_ambiguous_move_is_refused_rather_than_remapped_to_one_side():
    """Two components sharing a stable key in one file cannot be told apart.

    Guessing would attribute every inbound edge of one overload to the other, which
    is unrecoverable: only the resolved graph is persisted.
    """
    twin_a = _callable("old.pkg.run", "old/pkg.py", arity=1)
    twin_b = Component(**{**twin_a.model_dump(), "id": "svc::old.pkg.run#1:b"})
    moved = _callable("new.pkg.run", "new/pkg.py", arity=1)

    remap = KnowledgeBaseBuilder._rename_id_map(
        [twin_a, twin_b], [moved], [("old/pkg.py", "new/pkg.py")]
    )

    assert remap == {}


# --- (h) merging spaces for a query ---------------------------------------


def test_merging_knowledge_bases_unions_components_and_call_graphs():
    """The query path's in-memory union; a dropped space is an unreachable node."""
    left = KnowledgeBase(
        space_id="a",
        repo_url="https://example.com/a.git",
        commit_sha="sha1",
        components=[_callable("a.one", "a.py", space_id="a")],
        call_graph={"a::a.one#0": ["a::a.two#0"]},
    )
    right = KnowledgeBase(
        space_id="b",
        repo_url="https://example.com/b.git",
        commit_sha="sha1",
        components=[_callable("b.one", "b.py", space_id="b")],
        call_graph={"b::b.one#0": ["b::b.two#0"]},
    )

    components, call_graph = KnowledgeBaseLoader.merge_knowledge_bases(
        [left, right], cross_repo_edges={"a::a.one#0": ["b::b.one#0"]}
    )

    assert set(components) == {"a::a.one#0", "b::b.one#0"}
    assert sorted(call_graph["a::a.one#0"]) == ["a::a.two#0", "b::b.one#0"]
    assert call_graph["b::b.one#0"] == ["b::b.two#0"]


def test_the_same_edge_arriving_twice_is_merged_once():
    """A cross-repo edge that duplicates an intra-space one must not double-count."""
    kb = KnowledgeBase(
        space_id="a",
        repo_url="https://example.com/a.git",
        commit_sha="sha1",
        components=[_callable("a.one", "a.py", space_id="a")],
        call_graph={"a::a.one#0": ["a::a.two#0"]},
    )

    _, call_graph = KnowledgeBaseLoader.merge_knowledge_bases(
        [kb], cross_repo_edges={"a::a.one#0": ["a::a.two#0"]}
    )

    assert call_graph["a::a.one#0"] == ["a::a.two#0"]
