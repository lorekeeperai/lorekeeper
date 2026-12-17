"""Tests for wiring the cross-repo linker into the pipeline.

Covers the three seams the wiring adds: (1) service boundaries are detected and
collected during ingest, (2) the `link` path aggregates them across spaces and
resolves CALLS_REMOTE edges, and (3) the MCP load path merges those edges into
the traversable graph (both directions).
"""

from pathlib import Path

from lorekeeper.cli import (LinkOutcome,
    _link_spaces,
    _report_passes,
)
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.orchestration.triggers import (LinkJob,
    ReconcilePass,
)
from lorekeeper.models.schema import (InboundEdges,
    Component,
    CrossRepoEdge,
    CrossRepoEdges,
    HttpMatch,
    KnowledgeBase,
    SpaceDeclarations,
    SymbolMatch,
)
from lorekeeper.query.graph_traversal import GraphTraversal
from lorekeeper.query.lazy_graph import RequestGraph
from lorekeeper.storage.local_storage import LocalStorage
from lorekeeper.cross_repo.route_detector import Route
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.symbol_linker import SymbolImport


# --- (1) ingest publishes contracts as graph nodes -------------------------

def test_ingest_publishes_route_contracts_as_graph_nodes(tmp_path: Path):
    """A repo exposing a route and making a client call yields both.

    The route contract is a node in the knowledge base, which is what a caller
    joins against; the outbound call is carried only by the edge shard's match
    template. Nothing projects either into a side file.
    """
    (tmp_path / "api.py").write_text("from flask import Flask\n"
        "app = Flask(__name__)\n\n"
        "@app.route('/api/users/<user_id>', methods=['GET'])\n"
        "def get_user(user_id):\n"
        "    return {'id': user_id}\n"
    )
    (tmp_path / "client.py").write_text("import requests\n\n"
        "def fetch_user(user_id):\n"
        "    return requests.get('http://user-service/api/users/1').json()\n"
    )

    builder = KnowledgeBaseBuilder(space_id="svc", repo_url="https://example.com/svc.git", commit_sha="abc123"
    )
    kb = builder.process_repository(tmp_path, exclude_patterns=[])

    assert any(r.path == "/api/users/<user_id>" and r.method == "GET" for r in builder.routes)
    assert any("user-service" in c.url_pattern and c.method == "GET" for c in builder.client_calls
    )

    # The contract a sibling resolves against is the route node, rebuildable from
    # the persisted component alone.
    route_component = next(c for c in kb.components if c.type == "route")
    rebuilt = Route.from_component(route_component)
    assert (rebuilt.method, rebuilt.path) == ("GET", "/api/users/<user_id>")
    assert rebuilt.route_component_id == route_component.id
    assert kb.handled_by[route_component.id][0] in {c.id for c in kb.components}

    # The space's network identity travels with the object the join already reads.
    assert kb.service_name == "svc"

    # The call's endpoint is bound to a real component while they are in memory, so
    # the edge's source is a node rather than a synthesized string.
    assert builder.client_calls[0].caller_component_id in {c.id for c in kb.components}
    # And the call is self-describing: service, method and path, no URL re-parse.
    match = builder.client_calls[0].to_match()
    assert (match.service, match.method, match.path) == ("user-service", "GET", "/api/users/1"
    )


def test_handled_by_survives_a_knowledge_base_round_trip(tmp_path: Path):
    """The route -> handler hop must be readable back without re-resolving names.

    ``extracted_edges`` keeps the *raw* HANDLED_BY edge so a later re-resolution
    needs no re-parse, but a reader of the persisted KB has to be able to take the
    hop directly - hence the resolved ``handled_by`` field. Both are asserted here
    because each exists for a different reason.
    """
    (tmp_path / "api.py").write_text("@app.get('/api/users/<user_id>')\n"
        "def get_user(user_id):\n"
        "    return {}\n"
    )
    builder = KnowledgeBaseBuilder("svc", "https://example.com/svc.git", "abc123")
    kb = builder.process_repository(tmp_path, exclude_patterns=[])

    reloaded = KnowledgeBase.model_validate_json(kb.model_dump_json())
    route_id = "svc::route:GET:/api/users/<user_id>"
    handler_id = next(c.id for c in reloaded.components if c.name == "get_user")
    assert reloaded.handled_by == {route_id: [handler_id]}
    assert any(e.edge_type == "HANDLED_BY" and e.from_id == route_id
        for e in reloaded.extracted_edges
    )
    # The route node itself round-trips with the metadata that makes it readable.
    route = next(c for c in reloaded.components if c.id == route_id)
    assert (route.type, route.name, route.framework) == ("route", "GET /api/users/<user_id>", "fastapi"
    )
    # ...and it is NOT in the call graph: a framework invokes a handler, a caller
    # does not, so labelling it CALLS would be the old conflation again.
    assert route_id not in reloaded.call_graph

    # Loaded into the traverser, the hop is one step and carries its own label.
    traverser = GraphTraversal()
    traverser.load_knowledge_base(reloaded)
    assert traverser.get_callees(route_id) == [handler_id]
    assert traverser.describe_edge(route_id, handler_id) == {
        "edge_type": "HANDLED_BY",
        "source": "ast",
        "confidence": 1.0,
        "evidence": None,
    }
    # Reverse too, so "which endpoint exposes this handler?" is answerable. The
    assert set(traverser.get_callers(handler_id)) == {route_id, "svc::api"}
    assert traverser.describe_edge("svc::api", handler_id)["edge_type"] == "CONTAINS"


def test_seam_endpoints_bind_to_real_ids_under_a_suffixed_id_scheme():
    """Binding is keyed on component *fields*, so any ID scheme works.

    A signature discriminator is appended to callable IDs
    (``...get_user#1:aa11bb``). Anything that rebuilds an endpoint as
    ``f"{space_id}::{qualified_name}"`` then names nothing and the edge dangles.
    The components below carry that suffix and the binding must still find them.
    """
    builder = KnowledgeBaseBuilder("svc", "https://example.com/svc.git", "abc123")
    builder.components = [
        Component(id="svc::api.get_user#1:aa11bb",
            type="function",
            name="get_user",
            qualified_name="api.get_user",
            file_path="api.py",
            start_line=1,
            language="python",
            space_id="svc",
        ),
        Component(id="svc::client.fetch#0:cc22dd",
            type="function",
            name="fetch",
            qualified_name="client.fetch",
            file_path="client.py",
            start_line=1,
            language="python",
            space_id="svc",
        ),
    ]
    # The route node the same walk emits alongside the handler.
    builder.components.append(Component(id="svc::route:GET:/api/users/{id}",
            type="route",
            name="GET /api/users/{id}",
            qualified_name="route:GET:/api/users/{id}",
            file_path="api.py",
            start_line=1,
            language="python",
            space_id="svc",
            framework="flask",
        )
    )
    builder.routes = [
        Route("svc", "api.get_user", "GET", "/api/users/{id}", "api.py", 1, "flask",
            route_component_id="svc::route:GET:/api/users/{id}",
        )
    ]
    builder.client_calls = [
        ClientCall("svc", "client.fetch", "GET", "http://other/api/x", "client.py", 3, "requests")
    ]

    builder._check_seam_referential_integrity()

    assert builder.routes[0].handler_component_id == "svc::api.get_user#1:aa11bb"
    assert builder.client_calls[0].caller_component_id == "svc::client.fetch#0:cc22dd"
    assert builder.unresolved_seam_endpoints == {"route_handlers": 0, "call_callers": 0}


def test_unbindable_handler_is_a_missing_hop_not_a_dangling_edge():
    """An unnameable handler is still counted - but no longer as a dangling endpoint.

    Routes as nodes split what used to be one number. A route seam's ``CALLS_REMOTE`` endpoint
    is now the **route** node, which the walk always emits, so
    ``unresolved_seam_endpoints`` stays 0 and the inbound edge resolves. What is
    genuinely absent is the second hop, and that is reported separately as
    ``routes_without_handler`` - a framework idiom, not data loss.
    """
    builder = KnowledgeBaseBuilder("svc", "https://example.com/svc.git", "abc123")
    builder.components = [
        Component(id="svc::route:GET:/api/x",
            type="route",
            name="GET /api/x",
            qualified_name="route:GET:/api/x",
            file_path="a.js",
            start_line=1,
            language="javascript",
            space_id="svc",
            framework="express",
        )
    ]
    builder.routes = [
        Route("svc", "nonexistent.handler", "GET", "/api/x", "a.js", 1, "express",
            route_component_id="svc::route:GET:/api/x",
        )
    ]

    builder._check_seam_referential_integrity()
    builder._resolve_handled_by()

    assert builder.routes[0].handler_component_id is None
    assert builder.unresolved_seam_endpoints["route_handlers"] == 0
    assert builder.routes_without_handler == 1
    assert builder.handled_by == {}


def test_a_route_record_naming_no_route_node_is_a_dangling_endpoint():
    """The live invariant behind ``route_handlers``: the route node must exist.

    The walk guarantees it (it stamps the ID of the node it has just created), so
    this is the check that would catch a regression - and it is why the number is
    computed rather than hardcoded to zero.
    """
    builder = KnowledgeBaseBuilder("svc", "https://example.com/svc.git", "abc123")
    builder.routes = [Route("svc", "api.h", "GET", "/api/x", "a.py", 1, "flask")]

    builder._check_seam_referential_integrity()

    assert builder.unresolved_seam_endpoints["route_handlers"] == 1


def test_ingest_reports_seams_whose_endpoint_is_not_a_component(tmp_path: Path):
    """A seam pointing at a nonexistent symbol is counted, not silently kept.

    Neither ``kb_builder`` nor ``server.py`` validates an edge's endpoints, so a
    dangling seam otherwise lets the pipeline report "N edges resolved" while
    contributing zero traversable hops.

    MERGE NOTE: both files now have zero *dangling* seam endpoints, because
    the endpoint is the route node rather than the handler. ``anon.js``'s inline
    handler still has no AST identity, so its route has no ``HANDLED_BY`` edge - and
    that is what ``routes_without_handler`` reports.
    """
    (tmp_path / "api.py").write_text("@app.get('/api/users')\n"
        "def get_users():\n"
        "    return []\n"
    )
    builder = KnowledgeBaseBuilder("svc", "https://example.com/svc.git", "abc123")
    kb = builder.process_repository(tmp_path, exclude_patterns=[])

    assert kb.metadata["routes_detected"] == 1
    assert kb.metadata["route_components"] == 1
    assert kb.metadata["handled_by_edges"] == 1
    assert kb.metadata["routes_without_handler"] == 0
    assert kb.metadata["unresolved_seam_endpoints"] == {
        "route_handlers": 0,
        "call_callers": 0,
    }

    (tmp_path / "anon.js").write_text("router.get('/api/offices', function (req, res) { res.end(); });\n"
    )
    builder = KnowledgeBaseBuilder("svc", "https://example.com/svc.git", "abc123")
    kb = builder.process_repository(tmp_path, exclude_patterns=[])

    assert kb.metadata["routes_detected"] == 2
    assert kb.metadata["route_components"] == 2
    # The anonymous handler's route is still a node, and still addressable.
    assert "svc::route:GET:/api/offices" in {
        c.id for c in kb.components if c.type == "route"
    }
    assert kb.metadata["routes_without_handler"] == 1
    assert kb.metadata["unresolved_seam_endpoints"]["route_handlers"] == 0


# --- (2) link aggregates boundaries and resolves edges ---------------------

class _FakeStorage:
    """In-memory stand-in for S3Storage covering the methods link uses."""

    def __init__(self, kbs: dict, shards: dict | None = None, **_kwargs):
        self._kbs = kbs
        self._shards = shards or {}
        self.kb_reads: list[str] = []
        self.declaration_reads: list[str] = []
        self.written_edges: CrossRepoEdges | None = None

    def read_knowledge_base(self, space_id: str):
        self.kb_reads.append(space_id)
        return self._kbs.get(space_id)

    def read_declarations(self, space_id: str):
        self.declaration_reads.append(space_id)
        kb = self._kbs.get(space_id)
        return None if kb is None else SpaceDeclarations.of(kb)

    def read_cross_repo_edges(self, space_id: str):
        return self._shards.get(space_id)

    def write_cross_repo_edges(self, edges: CrossRepoEdges):
        assert edges.space_id, "cross-repo edges must name their owning space"
        self.written_edges = edges
        return f"spaces/{edges.space_id}/cross_repo_edges.json"


_USER_ROUTE_ID = "user-service::route:GET:/api/users/{id}"


def _route_kb(space_id: str, path: str, method: str = "GET") -> KnowledgeBase:
    """A knowledge base whose only component is one route contract."""
    return KnowledgeBase(space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="abc123",
        service_name=space_id,
        components=[
            Component(id=f"{space_id}::route:{method}:{path}",
                type="route",
                name=f"{method} {path}",
                qualified_name=f"route:{method}:{path}",
                file_path=f"{space_id}/api.py",
                start_line=10,
                language="python",
                space_id=space_id,
                framework="flask",
            )
        ],
    )


def _order_service_call() -> ClientCall:
    """order-service's outbound GET to user-service."""
    return ClientCall(space_id="order-service",
        caller_qualified_name="orders.service.fetch_user",
        method="GET",
        url_pattern="http://user-service/api/users/123",
        file_path="orders/service.py",
        line=25,
        client_type="requests",
        caller_component_id="order-service::orders.service.fetch_user",
    )


def _shard_with_pending_call() -> CrossRepoEdges:
    """order-service's shard, as a previous pass left it: one pending edge."""
    call = _order_service_call()
    return CrossRepoEdges(space_id="order-service",
        edges=[
            CrossRepoEdge(from_id=call.caller_component_id,
                to_id=None,
                match=call.to_match(),
                confidence=0.0,
                evidence="GET http://user-service/api/users/123",
            )
        ],
    )


def test_an_edge_describes_its_own_call_well_enough_to_be_re_linked():
    """A pending edge is the re-link input, so the round-trip must lose nothing.

    Reconciliation reads the shard back and resolves it again. If the template did
    not carry the whole contract, a re-link would either lose the call or rewrite
    it differently - and the shard would stop being idempotent.
    """
    from lorekeeper.cross_repo.linker import pending_edge

    for url in ("http://user-service:8080/api/users/check",
        "http://user-service/api/x?y=1",
        "/api/relative",           # no identity: nothing to resolve, still recorded
        "{url}/api/users",         # host never resolved by the AST pass
        "http://user-service",     # authority only, addressing the service root
    ):
        call = ClientCall(space_id="order-service",
            caller_qualified_name="orders.service.fetch",
            method="POST",
            url_pattern=url,
            file_path="orders/service.py",
            line=1,
            client_type="requests",
            caller_component_id="order-service::orders.service.fetch",
        )
        edge = pending_edge(call, call.caller_component_id)
        rebuilt = ClientCall.from_edge("order-service", edge)
        again = pending_edge(rebuilt, rebuilt.caller_component_id)

        assert again.match == edge.match, url
        assert again.from_id == edge.from_id, url
        assert again.evidence == edge.evidence, url


def test_a_documents_shard_yields_no_call_and_no_import_at_the_re_read():
    """The `from_edge` guards, proven at the two call sites that protect the join.

    `_calls_from_shard`/`_imports_from_shard` are how a re-link reads a space's
    own shard back, and the match type alone is not the discriminator: a
    DOCUMENTS edge legitimately carries an HttpMatch or a SymbolMatch. Read back
    as a call or an import, a doc assertion would enter the code join as one - so
    the guard is asserted here, where the shard is actually re-read, and not only
    on the model.
    """
    from lorekeeper.cli import _calls_from_shard, _imports_from_shard

    doc_space = "eng-docs@confluence"
    shard = CrossRepoEdges(space_id=doc_space,
        edges=[
            CrossRepoEdge(from_id=f"{doc_space}::page.786433",
                to_id="pay-svc@main::route:GET:/orders",
                edge_type="DOCUMENTS",
                match=HttpMatch(service="pay-svc", method="GET", path="/orders"),
                confidence=1.0,
                source="ast",
                evidence="rung 1 (declared: pay-svc -> pay-svc@main): GET /orders -> /orders",
            ),
            CrossRepoEdge(from_id=f"{doc_space}::page.786433",
                to_id="pay-svc@main::billing.core.RefundPolicy",
                edge_type="DOCUMENTS",
                match=SymbolMatch(package="billing.core",
                    qualified_name="billing.core.RefundPolicy",
                ),
                confidence=1.0,
                source="ast",
                evidence="symbol billing.core.RefundPolicy -> pay-svc@main",
            ),
        ],
    )
    storage = _FakeStorage({}, {doc_space: shard})

    assert _calls_from_shard(storage, doc_space) == []
    assert _imports_from_shard(storage, doc_space) == []


def _doc_outcome() -> LinkOutcome:
    """A doc space's outcome: a DOCUMENTS shard plus the per-rung statistics."""
    doc_space = "eng-docs@confluence"
    edges = [
        CrossRepoEdge(from_id=f"{doc_space}::page.786433",
            to_id="pay-svc@main::route:GET:/orders",
            edge_type="DOCUMENTS",
            match=HttpMatch(service="pay-svc", method="GET", path="/orders"),
            confidence=1.0,
            source="ast",
            evidence="rung 1 (declared: pay-svc -> pay-svc@main): GET /orders -> /orders",
        ),
        CrossRepoEdge(from_id=f"{doc_space}::page.786434",
            to_id=None,                       # a pending doc edge: no route yet
            edge_type="DOCUMENTS",
            match=HttpMatch(service="pay-svc", method="GET", path="/refunds"),
            confidence=0.0,
            source="ast",
            evidence="rung 1 (declared: pay-svc -> pay-svc@main): GET /refunds",
        ),
    ]
    return LinkOutcome(hyperspace_id="shop",
        scope=[doc_space, "pay-svc@main"],
        edges=CrossRepoEdges(version="1.0", space_id=doc_space, edges=edges),
        doc_stats={"documents_edges_resolved": 1, "documents_edges_pending": 1},
    )


def test_a_doc_outcome_reports_its_edges_only_under_documents_link():
    """The DOCUMENTS shard rides `LinkOutcome.edges` because the fan-out needs it
    there - so `as_stats` has to keep it out of the `cross_repo_*` counts.

    Those six keys are read as calls and imports: a doc space's status.json
    reported 0 for every one of them before the doc->code join, and letting doc assertions
    raise them is both a silent value-semantics change and the start of the
    summation DOCUMENTS is kept out of. The counts are not lost - `documents_link`
    carries them - so the assertion is "reported elsewhere", not "not reported".
    """
    stats = _doc_outcome().as_stats()

    assert stats["cross_repo_link"] == "linked"        # the pass still ran
    assert stats["cross_repo_link_hyperspace"] == "shop"
    for key in ("cross_repo_edges",
        "cross_repo_pending_edges",
        "cross_repo_edges_total",
        "cross_repo_unmatched_calls",
        "cross_repo_calls",
        "cross_repo_symbol_edges",
    ):
        assert stats[key] == 0, f"{key} counted a DOCUMENTS edge"
    assert stats["documents_link"]["documents_edges_resolved"] == 1
    assert stats["documents_link"]["documents_edges_pending"] == 1


def test_a_code_outcome_still_reports_every_cross_repo_count():
    """The other half of the same guard: zeroing must be doc-only.

    Without this the fix could pass by zeroing the keys for everyone, and no code
    space's status.json would carry an edge count any more.
    """
    call = _order_service_call()
    outcome = LinkOutcome(hyperspace_id="shop",
        scope=["order-service", "user-service"],
        edges=CrossRepoEdges(version="1.0",
            space_id="order-service",
            edges=[
                CrossRepoEdge(from_id=call.caller_component_id,
                    to_id=_USER_ROUTE_ID,
                    match=call.to_match(),
                    confidence=1.0,
                    evidence="GET http://user-service/api/users/123",
                )
            ],
        ),
    )
    stats = outcome.as_stats()

    assert stats["cross_repo_edges"] == 1
    assert stats["cross_repo_calls"] == 1
    assert stats["cross_repo_edges_total"] == 1
    assert stats["cross_repo_pending_edges"] == 0
    assert "documents_link" not in stats and "documents_annotations" not in stats


def test_reconcile_summary_never_sums_documents_with_cross_repo_edges(capsys):
    """One batch, two populations, two clauses.

    A mixed hyperspace reconciles doc and code members together, so a single sum
    would report "N cross-repo edge(s) resolved" over a number that includes
    DOCUMENTS - the forbidden summation, and a number that answers neither
    question. The line is normalised before matching because `console` wraps at 80
    columns when stdout is not a terminal.
    """
    code = LinkOutcome(hyperspace_id="shop",
        scope=["order-service"],
        edges=_shard_with_pending_call(),                  # one pending call edge
    )
    jobs = [LinkJob(space_id="order-service", ok=True, result=code),
        LinkJob(space_id="eng-docs@confluence", ok=True, result=_doc_outcome()),
    ]
    _report_passes([ReconcilePass(hyperspace_id="shop", events=frozenset(), jobs=jobs)],
        label="requested",
    )

    line = " ".join(capsys.readouterr().out.split())
    assert "0 cross-repo edge(s) resolved, 1 pending" in line
    assert "1 DOCUMENTS edge(s) resolved, 1 pending" in line


def test_a_batch_of_code_members_prints_no_documents_clause(capsys):
    """The clause is absent, not zero, when no doc member reconciled - a code-only
    hyperspace's output is what it was before the doc->code join."""
    outcome = LinkOutcome(hyperspace_id="shop",
        scope=["order-service"],
        edges=_shard_with_pending_call(),
    )
    _report_passes([ReconcilePass(hyperspace_id="shop",
            events=frozenset(),
            jobs=[LinkJob(space_id="order-service", ok=True, result=outcome)],
        )],
        label="requested",
    )

    assert "DOCUMENTS" not in capsys.readouterr().out


def test_link_spaces_resolves_cross_repo_edge():
    """One call and one route across two spaces resolve to one CALLS_REMOTE edge."""
    storage = _FakeStorage({"user-service": _route_kb("user-service", "/api/users/{id}")},
        {"order-service": _shard_with_pending_call()},
    )

    edges, routes_count, calls_count = _link_spaces(storage, ["user-service", "order-service"]
    )

    assert routes_count == 1
    assert calls_count == 1
    assert edges is not None and len(edges.edges) == 1
    edge = edges.edges[0]
    assert edge.from_id == "order-service::orders.service.fetch_user"
    # The route node, resolved from the component the target published.
    assert edge.to_id == _USER_ROUTE_ID
    assert edge.edge_type == "CALLS_REMOTE"
    # Resolution never persists: a pass can span several spaces while a
    # shard has exactly one owner, so only `_link_for_space` - which knows whose
    # shard it is writing - writes. That is what keeps one writer per object.
    assert storage.written_edges is None
    assert edges.space_id is None, "an unowned resolution has no shard key"


def test_link_spaces_reads_every_declaration_but_only_the_referenced_target():
    """Discovery is bounded by hyperspace size; matching by the caller's fan-out.

    Two siblings serve the same contract and only one is named by the call. Which
    space answers to that name is only knowable from what each space declares, so
    every member's declaration is read - and then only the one that answers has its
    components opened.
    """
    storage = _FakeStorage({
            "user-service": _route_kb("user-service", "/api/users/{id}"),
            "unrelated-service": _route_kb("unrelated-service", "/api/users/{id}"),
        },
        {"order-service": _shard_with_pending_call()},
    )

    edges, routes_count, calls_count = _link_spaces(storage,
        ["user-service", "unrelated-service", "order-service"],
        caller_space_id="order-service",
    )

    assert storage.declaration_reads == ["user-service", "unrelated-service"]
    assert storage.kb_reads == ["user-service"]
    assert calls_count == 1, "only the caller's own calls are resolved"
    assert routes_count == 1, "candidates come from the referenced target only"
    assert edges is not None and edges.space_id == "order-service"
    assert [e.to_id for e in edges.edges] == [_USER_ROUTE_ID]


def test_a_target_is_found_by_its_declared_name_not_by_its_repository_name():
    """The defect this removes: a repo named nothing like the service it deploys.

    ``billing-monolith`` declares itself ``user-service``, which is what the URL
    addresses. Matching on the repo name reaches nothing and the call stays pending.
    """
    declared = _route_kb("billing-monolith", "/api/users/{id}")
    declared.service_name = "user-service"
    storage = _FakeStorage({"billing-monolith": declared},
        {"order-service": _shard_with_pending_call()},
    )

    edges, routes_count, _calls = _link_spaces(storage,
        ["billing-monolith", "order-service"],
        caller_space_id="order-service",
    )

    assert storage.kb_reads == ["billing-monolith"]
    assert routes_count == 1
    assert [e.to_id for e in edges.edges] == ["billing-monolith::route:GET:/api/users/{id}"]


def _library_kb(space_id: str, qualified_name: str, namespaces: list[str]) -> KnowledgeBase:
    """A space that declares namespaces and one component a sibling can import."""
    return KnowledgeBase(space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="abc123",
        service_name=space_id,
        package_namespaces=namespaces,
        components=[
            Component(id=f"{space_id}::{qualified_name}",
                type="class",
                name=qualified_name.rsplit(".", 1)[-1],
                qualified_name=qualified_name,
                file_path=f"{space_id}/src/Thing.java",
                start_line=1,
                language="java",
                space_id=space_id,
            )
        ],
    )


def _import_of(qualified_name: str) -> SymbolImport:
    """order-service importing one symbol from a sibling."""
    return SymbolImport(space_id="order-service",
        importer_qualified_name="orders.service.Handler",
        imported_qualified_name=qualified_name,
        importer_component_id="order-service::orders.service.Handler",
    )


def test_symbol_discovery_opens_only_the_spaces_whose_declarations_could_serve():
    """An import bounds the candidate set to the namespaces it could name.

    The declared namespaces are matched hierarchically - a provider declaring
    ``edu.fudan.common.entity`` serves an import of ``...entity.Trip`` - and a
    sibling declaring an unrelated tree is never opened at all.
    """
    provider = _library_kb("ts-common", "edu.fudan.common.entity.Trip", ["edu.fudan.common.entity"]
    )
    storage = _FakeStorage({
            "ts-common": provider,
            "unrelated-service": _library_kb("unrelated-service", "com.acme.billing.Ledger", ["com.acme.billing"]
            ),
        }
    )

    edges, _routes, _calls = _link_spaces(storage,
        ["ts-common", "unrelated-service", "order-service"],
        caller_space_id="order-service",
        symbol_imports=[_import_of("edu.fudan.common.entity.Trip")],
    )

    assert storage.declaration_reads == ["ts-common", "unrelated-service"]
    assert storage.kb_reads == ["ts-common"], "the unrelated tree is never opened"
    assert [e.to_id for e in edges.edges] == ["ts-common::edu.fudan.common.entity.Trip"]


def test_an_import_of_a_parent_package_reaches_a_space_declaring_a_child():
    """Hierarchy runs both ways: the import may name an ancestor of the namespace."""
    storage = _FakeStorage({"ts-common": _library_kb("ts-common", "edu.fudan.common", ["edu.fudan.common.entity"]
            )
        }
    )

    edges, _routes, _calls = _link_spaces(storage,
        ["ts-common", "order-service"],
        caller_space_id="order-service",
        symbol_imports=[_import_of("edu.fudan.common")],
    )

    assert storage.kb_reads == ["ts-common"]
    assert [e.to_id for e in edges.edges] == ["ts-common::edu.fudan.common"]


def test_a_space_declaring_no_namespace_is_still_a_symbol_candidate():
    """A store written before the field existed declares nothing, and must not be
    excluded: dropping it would silently lose the edges it can still provide."""
    provider = _library_kb("ts-common", "edu.fudan.common.entity.Trip", [])
    storage = _FakeStorage({"ts-common": provider})

    edges, _routes, _calls = _link_spaces(storage,
        ["ts-common", "order-service"],
        caller_space_id="order-service",
        symbol_imports=[_import_of("edu.fudan.common.entity.Trip")],
    )

    assert storage.kb_reads == ["ts-common"]
    assert [e.to_id for e in edges.edges] == ["ts-common::edu.fudan.common.entity.Trip"]


def test_link_spaces_takes_the_callers_calls_from_the_ingesting_build():
    """A fresh ingest hands over its detected calls; its shard need not exist yet."""
    storage = _FakeStorage({"user-service": _route_kb("user-service", "/api/users/{id}")})

    edges, _routes, calls_count = _link_spaces(storage,
        ["user-service", "order-service"],
        caller_space_id="order-service",
        client_calls=[_order_service_call()],
    )

    assert calls_count == 1
    assert [e.to_id for e in edges.edges] == [_USER_ROUTE_ID]
    assert storage.kb_reads == ["user-service"], "the caller's own KB is never read"


def test_link_spaces_no_calls_returns_none():
    """With routes but no client calls there is nothing to link, and nothing to read."""
    storage = _FakeStorage({"svc": _route_kb("svc", "/api/a")})

    edges, routes_count, calls_count = _link_spaces(storage, ["svc"])

    assert edges is None
    assert routes_count == 0
    assert calls_count == 0
    assert storage.kb_reads == [], "no call means no target to resolve against"
    assert storage.written_edges is None


# --- (3) MCP load path merges cross-repo edges -----------------------------

def _kb(space_id: str, name: str, qualified: str) -> KnowledgeBase:
    component = Component(id=f"{space_id}::{qualified}",
        type="function",
        name=name,
        qualified_name=qualified,
        file_path=f"{name}.py",
        start_line=1,
        language="python",
        space_id=space_id,
    )
    return KnowledgeBase(space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="abc123",
        components=[component],
    )


def test_mcp_merges_cross_repo_edges_both_directions(tmp_path: Path):
    """Stored cross-repo edges become traversable forward and in reverse.

    The graph is assembled per request from the store, so this goes
    through a real `LocalStorage` tree rather than an injected cache. The reverse
    direction is the interesting half: the callee's space is opened because the
    query named a component in it, and the edge is recovered without the caller's
    space being read at all.
    """
    caller = "order-service::orders.service.fetch_user"
    callee = "user-service::users.api.get_user"

    store = LocalStorage(tmp_path)
    store.write_knowledge_base(_kb("order-service", "fetch_user", "orders.service.fetch_user")
    )
    store.write_knowledge_base(_kb("user-service", "get_user", "users.api.get_user"))
    edge = CrossRepoEdge(from_id=caller, to_id=callee, edge_type="CALLS_REMOTE",
        match=HttpMatch(service="user-service", method="GET", path="/api/users/1"),
        confidence=0.8, source="heuristic",
    )
    # MERGE NOTE: this wrote one unowned, bucket-root edge document.
    # The document is now a per-space shard whose writer refuses an unowned one,
    # so the edge is filed in its *caller's* shard - and the reverse direction needs
    # the inbound fragment, because the whole point below is that the caller's space
    # is never read. Both objects are exactly what `ingest` now writes.
    store.write_cross_repo_edges(CrossRepoEdges(space_id="order-service", edges=[edge])
    )
    store.write_inbound_edges(InboundEdges(callee_space="user-service", caller_space="order-service", edges=[edge]
    ))

    forward = RequestGraph(store)
    assert callee in forward.traverser.get_callees(caller)

    reverse = RequestGraph(store)
    assert reverse.traverser.get_callers(callee) == [caller]
    assert reverse.space_reads == ["user-service"]


def test_pending_cross_repo_edges_never_enter_the_graph(tmp_path: Path):
    """A pending edge records a seam, not a hop: it must not enter the call graph.

    ``to_id`` is None while the target route is unknown. Folding that
    into the adjacency list would make the graph claim a traversable edge to
    nothing.

    MERGE NOTE: this drove the removed `_rebuild_traverser` with a
    preset `kb_cache`. Under lazy reads the same property is asserted through the
    real path - the pending edge is persisted in the space's own shard and the graph
    is opened per request - which is strictly closer to production.
    """
    store = LocalStorage(tmp_path)
    caller = "order-service::orders.service.fetch_user"
    store.write_knowledge_base(_kb("order-service", "fetch_user", "orders.service.fetch_user")
    )
    store.write_cross_repo_edges(CrossRepoEdges(space_id="order-service",
        edges=[
            CrossRepoEdge(from_id=caller, to_id=None, edge_type="CALLS_REMOTE",
                match=HttpMatch(service="payment-service", method="GET", path="/api/x"),
                confidence=0.0, source="heuristic",
                evidence="pending: GET http://payment-service/api/x",
            )
        ],
    ))

    graph = RequestGraph(store)
    assert graph.ensure_component(caller) is not None
    assert graph.traverser.get_callees(caller) == []


def test_mcp_request_graph_without_edges(tmp_path: Path):
    """No cross-repo edges: the space still loads and has no phantom callers."""
    store = LocalStorage(tmp_path)
    store.write_knowledge_base(_kb("svc", "handler", "mod.handler"))

    graph = RequestGraph(store)

    assert graph.ensure_component("svc::mod.handler") is not None
    assert graph.traverser.get_callers("svc::mod.handler") == []
