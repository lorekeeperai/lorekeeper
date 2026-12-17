"""The read-only admin API.

Two things these tests are for, beyond the obvious per-view shape:

* **Read-only is asserted, not documented.** `test_no_route_mutates` walks the
  routing table, and `test_every_view_only_reads_the_store` drives every endpoint
  against a store whose write and delete methods raise - so a mutation added
  later fails here rather than shipping.
* **The semantic pane's dark state is a contract.** No populated real-corpus
  vector index exists, so the pane ships disabled; it must say so explicitly
  (`available: false` + a reason) on a 200, because a 500 reads as a bug and an
  empty list reads as "this corpus has nothing like that".

The fixtures build a real `LocalStorage` tree in the stored layout rather
than mocking the store: the keyspace is what the API reads, so faking it would
test the wrong thing.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import quote

import pytest
from starlette.testclient import TestClient

from lorekeeper.admin.app import (
    ALLOWED_METHODS,
    build_admin_app,
    build_app_from_config,
    route_methods,
)
from lorekeeper.admin.reader import (
    DEFAULT_READ_AHEAD,
    EDGE_TYPES,
    NO_VECTOR_INDEX_REASON,
    AdminError,
    AdminReader,
)
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import (
    Component,
    CrossRepoEdge,
    CrossRepoEdges,
    DocumentedBy,
    DocumentPage,
    HttpMatch,
    Hyperspace,
    InboundEdges,
    IngestionStatus,
    KnowledgeBase,
    PageMatch,
    ProseProvenance,
    RawEdge,
    ReverseIndex,
    SymbolMatch,
    SpaceOverview,
    chunk_marker,
)
from lorekeeper.ingestion.documents.base import chunk_key
from lorekeeper.storage.embeddings import VectorHit
from lorekeeper.storage.local_storage import LocalStorage

HYPERSPACE = "shop"


def _component(space: str, qualified: str, **kwargs: Any) -> Component:
    defaults: Dict[str, Any] = {
        "type": "method",
        "name": qualified.rsplit(".", 1)[-1],
        "file_path": f"src/{qualified.split('.')[0]}.java",
        "start_line": 10,
        "language": "java",
    }
    defaults.update(kwargs)
    return Component(
        id=f"{space}::{qualified}",
        qualified_name=qualified,
        space_id=space,
        **defaults,
    )


@pytest.fixture
def store(tmp_path: Path) -> LocalStorage:
    """Three spaces in one hyperspace, with real cross-repo edges between them.

    Shaped after the corpus the map is meant to render: a caller with fan-out 2,
    a service that only receives, and one space that neither calls nor is called -
    which is the majority case in Train Ticket (22 of 47 spaces call out at all).
    Plus a pending edge and an edge into a space outside the hyperspace, because
    both exist in the real store and the map must account for them without
    drawing a node it does not have.
    """
    store = LocalStorage(tmp_path)

    kbs = {
        "orders": [
            _component("orders", "OrderController.create"),
            _component("orders", "OrderController.cancel"),
            _component("orders", "OrderService.persist", type="function"),
            _component("orders", "OrderController", type="class",
                       name="OrderController"),
            _component("orders", "BaseController", type="class",
                       name="BaseController"),
            _component("orders", "route:POST:/api/v1/orders", type="route",
                       name="POST /api/v1/orders", framework="spring"),
        ],
        "payments": [
            _component("payments", "PaymentController.charge"),
            _component("payments", "route:POST:/api/v1/payments", type="route",
                       name="POST /api/v1/payments", framework="spring"),
        ],
        "basic": [
            _component("basic", "BasicController.lookup"),
            _component("basic", "route:GET:/api/v1/basic", type="route",
                       name="GET /api/v1/basic", framework="spring"),
        ],
        "lonely": [
            _component("lonely", "Unconnected.run", type="function"),
        ],
    }

    for space_id, components in kbs.items():
        call_graph: Dict[str, List[str]] = {}
        handled_by: Dict[str, List[str]] = {}
        extracted: List[RawEdge] = []

        if space_id == "orders":
            call_graph = {
                "orders::OrderController.create": ["orders::OrderService.persist"],
                "orders::OrderController.cancel": ["orders::OrderService.persist"],
            }
            handled_by = {
                "orders::route:POST:/api/v1/orders": ["orders::OrderController.create"]
            }
            extracted = [
                # Resolvable: the raw symbol is already a component ID under the
                # ID rule (a class carries no discriminator).
                RawEdge(
                    from_name="OrderController", to_name="BaseController",
                    edge_type="INHERITS", from_id="orders::OrderController",
                ),
                # Not resolvable: a third-party superclass this repo does not hold.
                RawEdge(
                    from_name="OrderController", to_name="HttpServlet",
                    edge_type="INHERITS", from_id="orders::OrderController",
                ),
                RawEdge(
                    from_name="OrderController.create",
                    to_name="OrderService.persist", edge_type="CALLS",
                    from_id="orders::OrderController.create",
                ),
            ]

        store.write_knowledge_base(KnowledgeBase(
            space_id=space_id,
            repo_url=f"https://example.invalid/{space_id}.git",
            commit_sha=f"{space_id}sha",
            components=components,
            call_graph=call_graph,
            handled_by=handled_by,
            extracted_edges=extracted,
        ))
        store.write_status(IngestionStatus(
            space_id=space_id,
            repo_url=f"https://example.invalid/{space_id}.git",
            last_commit_sha=f"{space_id}sha",
            status="completed",
            stats={"components": len(components)},
        ))
        store.write_overview(SpaceOverview(
            space_id=space_id,
            content=f"The {space_id} service. It handles {space_id} things.",
            provenance=ProseProvenance(source="llm", commit_sha=f"{space_id}sha"),
        ))

    # orders calls out to two spaces (fan-out 2): three resolved edges, one
    # pending seam, and one resolved edge leaving the hyperspace.
    store.write_cross_repo_edges(CrossRepoEdges(space_id="orders", edges=[
        CrossRepoEdge(
            from_id="orders::OrderController.create",
            to_id="payments::route:POST:/api/v1/payments",
            match=HttpMatch(service="payments", method="POST", path="/api/v1/payments"),
            confidence=1.0, source="ast", evidence="POST http://payments/api/v1/payments",
        ),
        CrossRepoEdge(
            from_id="orders::OrderController.cancel",
            to_id="payments::route:POST:/api/v1/payments",
            match=HttpMatch(service="payments", method="POST", path="/api/v1/{path}"),
            confidence=0.7, source="heuristic",
            evidence="POST http://payments/api/v1/{path}",
        ),
        CrossRepoEdge(
            from_id="orders::OrderService.persist",
            to_id="basic::route:GET:/api/v1/basic",
            match=HttpMatch(service="basic", method="GET", path="/api/v1/basic"),
            confidence=1.0, source="ast", evidence="GET http://basic/api/v1/basic",
        ),
        # Pending: the seam is known, the serving repo is not ingested.
        CrossRepoEdge(
            from_id="orders::OrderController.create", to_id=None,
            match=HttpMatch(service="audit", method="GET", path="/api/v1/log"),
            confidence=0.5, source="heuristic", evidence="GET http://audit/api/v1/log",
        ),
        # Resolved, but into a space this hyperspace does not name.
        CrossRepoEdge(
            from_id="orders::OrderController.create",
            to_id="outside::route:GET:/api/v1/other",
            match=HttpMatch(service="outside", method="GET", path="/api/v1/other"),
            confidence=1.0, source="ast", evidence="GET http://outside/api/v1/other",
        ),
        # Symbol coupling, not an HTTP call. A shard carries both, and reporting
        # them as one number is what the symbol-coupling edges made wrong.
        CrossRepoEdge(
            from_id="orders::OrderService.persist",
            to_id="basic::BasicController.lookup",
            edge_type="IMPORTS",
            match=SymbolMatch(package="basic.api", qualified_name="basic.api.lookup"),
            confidence=1.0, source="ast", evidence="import basic.api.lookup",
        ),
        # An import of a third-party package: pending forever, because no
        # repository in this hyperspace provides it.
        CrossRepoEdge(
            from_id="orders::OrderService.persist", to_id=None,
            edge_type="IMPORTS",
            match=SymbolMatch(package="org.slf4j", qualified_name="org.slf4j.Logger"),
            confidence=1.0, source="ast", evidence="import org.slf4j.Logger",
        ),
    ]))
    store.write_cross_repo_edges(CrossRepoEdges(space_id="payments", edges=[
        CrossRepoEdge(
            from_id="payments::PaymentController.charge",
            to_id="basic::route:GET:/api/v1/basic",
            match=HttpMatch(service="basic", method="GET", path="/api/v1/basic"),
            confidence=1.0, source="ast", evidence="GET http://basic/api/v1/basic",
        ),
    ]))

    # The reverse halves of the graph, both materialized at ingest and both needed
    # by the component view: intra-space callers here, cross-space ones in the
    # fragment the calling space writes.
    store.write_reverse_index(ReverseIndex(space_id="orders", callers={
        "orders::OrderService.persist": [
            "orders::OrderController.create", "orders::OrderController.cancel",
        ],
    }))
    for caller_space in ("orders", "payments"):
        store.write_inbound_edges(InboundEdges(
            callee_space="basic", caller_space=caller_space,
            edges=[CrossRepoEdge(
                from_id=f"{caller_space}::"
                        + ("OrderService.persist" if caller_space == "orders"
                           else "PaymentController.charge"),
                to_id="basic::route:GET:/api/v1/basic",
                match=HttpMatch(service="basic", method="GET", path="/api/v1/basic"),
                confidence=1.0, source="ast",
                evidence="GET http://basic/api/v1/basic",
            )],
        ))

    store.write_hyperspace(Hyperspace(
        id=HYPERSPACE, name="Shop", description="The shop system",
        space_ids=["orders", "payments", "basic", "lonely"],
    ))
    return store


@pytest.fixture
def client(store: LocalStorage) -> TestClient:
    """The app with no vector bucket - i.e. the shipping configuration."""
    reader = AdminReader(store, config=LorekeeperConfig(s3_vector_bucket=None))
    return TestClient(build_admin_app(reader))


# --- read-only ------------------------------------------------------------


def test_no_route_mutates(client: TestClient):
    """The whole surface is GET. This is the read-only guarantee, checked.

    The admin UI keeps every mutation in the CLI, which is what lets it run with no
    auth escalation and no path to the reconciliation triggers. A POST/PUT/PATCH/
    DELETE route added later trips this.
    """
    surface = route_methods(client.app)
    assert surface, "no routes registered"
    for path, methods in surface.items():
        assert set(methods) <= set(ALLOWED_METHODS), (
            f"{path} accepts {methods}; the admin surface is read-only"
        )


@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
def test_mutating_verbs_are_rejected_on_every_path(client: TestClient, method: str):
    """Not merely absent from the table - actually refused over the wire."""
    paths = [
        "/api/summary",
        "/api/hyperspaces",
        f"/api/hyperspaces/{HYPERSPACE}/graph",
        "/api/spaces",
        "/api/spaces/orders",
        "/api/components",
        "/api/search/components",
        "/api/search/spaces",
        "/api/search/docs",
        "/",
    ]
    for path in paths:
        response = getattr(client, method)(path)
        assert response.status_code in (404, 405), (
            f"{method.upper()} {path} returned {response.status_code}"
        )


class WriteProofStore:
    """Delegates reads; raises on anything that could change stored state.

    Proves the property at the level that matters: not "no route says POST" but
    "no code path reached by a request calls a writer". `AdminReader` takes a
    store by injection, so this is the whole attack surface.
    """

    def __init__(self, inner: LocalStorage):
        self._inner = inner
        self.reads: List[str] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith(("write_", "delete_", "put_", "remove_", "ensure_bucket")):
            raise AssertionError(
                f"the admin API called {name}() - this surface must never write"
            )
        attribute = getattr(self._inner, name)
        if callable(attribute) and name.startswith(("read_", "list_")):
            def recorded(*args: Any, **kwargs: Any) -> Any:
                self.reads.append(name)
                return attribute(*args, **kwargs)
            return recorded
        return attribute


def test_every_view_only_reads_the_store(store: LocalStorage):
    """Drive every view against a store that refuses to be written."""
    guarded = WriteProofStore(store)
    reader = AdminReader(guarded, config=LorekeeperConfig(s3_vector_bucket=None))
    with TestClient(build_admin_app(reader)) as client:
        for path in [
            "/api/summary",
            "/api/hyperspaces",
            f"/api/hyperspaces/{HYPERSPACE}/graph",
            "/api/spaces",
            "/api/spaces/orders",
            "/api/components?limit=5",
            "/api/search/components?q=order",
            "/api/search/spaces?q=order",
            "/api/search/docs?q=order",
        ]:
            assert client.get(path).status_code == 200, path

    assert guarded.reads, "no reads recorded - the guard was not exercised"
    assert all(name.startswith(("read_", "list_")) for name in guarded.reads)


# --- (i) hyperspace list --------------------------------------------------


def test_hyperspace_list_names_members_without_opening_them(client: TestClient):
    body = client.get("/api/hyperspaces").json()
    assert body["count"] == 1
    entry = body["hyperspaces"][0]
    assert entry["id"] == HYPERSPACE
    assert entry["name"] == "Shop"
    assert entry["space_count"] == 4
    assert set(entry["space_ids"]) == {"orders", "payments", "basic", "lonely"}
    assert entry["spaces_not_ingested"] == []


def test_a_declared_but_unmingested_member_is_reported_not_hidden(
    store: LocalStorage, client: TestClient
):
    """A hyperspace declares which repos *may* link; one may not exist yet."""
    store.write_hyperspace(Hyperspace(
        id=HYPERSPACE, name="Shop", space_ids=["orders", "payments", "basic",
                                               "lonely", "not-ingested-yet"],
    ))
    entry = client.get("/api/hyperspaces").json()["hyperspaces"][0]
    assert entry["spaces_not_ingested"] == ["not-ingested-yet"]


# --- (ii) the network map -------------------------------------------------


def test_map_returns_the_hyperspaces_spaces_and_its_calls_remote_edges(
    client: TestClient
):
    body = client.get(f"/api/hyperspaces/{HYPERSPACE}/graph").json()

    assert {n["space_id"] for n in body["nodes"]} == {
        "orders", "payments", "basic", "lonely"
    }
    # orders -> basic carries one HTTP call and one import, so its weight is 2 and
    # its per-type split is what says which is which.
    assert [(e["from_space"], e["to_space"], e["weight"]) for e in body["edges"]] == [
        ("orders", "basic", 2),
        ("orders", "payments", 2),
        ("payments", "basic", 1),
    ]
    orders_basic = next(
        e for e in body["edges"]
        if (e["from_space"], e["to_space"]) == ("orders", "basic")
    )
    assert orders_basic["weight_by_type"] == {"CALLS_REMOTE": 1, "IMPORTS": 1}

    stats = body["stats"]
    # Five resolved in-boundary edges; the pending ones and the out-of-boundary
    # one are counted separately rather than drawn.
    assert stats["resolved_edges"] == 5
    # And they are reported apart: an HTTP call is not a symbol import.
    assert stats["resolved_by_type"] == {
        "CALLS_REMOTE": 4, "IMPORTS": 1, "DOCUMENTS": 0, "REFERENCES_REMOTE": 0,
    }
    assert stats["pending_by_type"] == {
        "CALLS_REMOTE": 1, "IMPORTS": 1, "DOCUMENTS": 0, "REFERENCES_REMOTE": 0,
    }
    assert sum(e["weight"] for e in body["edges"]) == 5
    assert stats["pending_edges"] == 2
    assert stats["edges_out_of_scope"] == 1
    assert stats["space_pairs"] == 3
    assert stats["spaces_with_outbound"] == 2
    assert stats["fan_out_max"] == 2
    # Built from edge shards and status markers; no knowledge base is opened.
    assert stats["space_reads"] == 0


def test_no_map_edge_references_a_node_the_map_does_not_draw(client: TestClient):
    """The map's integrity property: no dangling node.

    A resolved edge into a space outside the hyperspace, and a pending edge with
    no target at all, both exist in the fixture. Neither may produce a node -
    `to_id is None` is not a node - and neither may
    leave an edge pointing at a space the map has no mark for.
    """
    body = client.get(f"/api/hyperspaces/{HYPERSPACE}/graph").json()
    drawn = {n["space_id"] for n in body["nodes"]}

    for edge in body["edges"]:
        assert edge["from_space"] in drawn, edge
        assert edge["to_space"] in drawn, edge

    assert "outside" not in drawn
    assert body["stats"]["dangling_endpoints"] == 0


def test_map_weights_edges_by_fan_out_and_flags_inferred_ones(client: TestClient):
    body = client.get(f"/api/hyperspaces/{HYPERSPACE}/graph").json()
    by_pair = {(e["from_space"], e["to_space"]): e for e in body["edges"]}

    # orders -> payments is two calls, one of them a 0.7 heuristic guess, so the
    # pair is marked inferred and carries the lower confidence.
    pair = by_pair[("orders", "payments")]
    assert pair["weight"] == 2
    assert pair["distinct_targets"] == 1
    assert pair["distinct_callers"] == 2
    assert pair["inferred"] is True
    assert pair["min_confidence"] == 0.7
    assert sorted(pair["sources"]) == ["ast", "heuristic"]

    # orders -> basic is a single proven call site.
    assert by_pair[("orders", "basic")]["inferred"] is False

    nodes = {n["space_id"]: n for n in body["nodes"]}
    assert nodes["orders"]["fan_out"] == 2
    assert nodes["orders"]["fan_in"] == 0
    assert nodes["orders"]["pending_edges"] == 2
    assert nodes["basic"]["fan_in"] == 2
    assert nodes["lonely"]["fan_out"] == nodes["lonely"]["fan_in"] == 0
    assert nodes["orders"]["component_count"] == 6


def test_unknown_hyperspace_is_a_404_not_an_empty_graph(client: TestClient):
    response = client.get("/api/hyperspaces/nope/graph")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_hyperspace"


# --- (iii) space detail ---------------------------------------------------


def test_space_detail_lists_components_and_every_edge_type(client: TestClient):
    body = client.get("/api/spaces/orders").json()

    assert body["space_id"] == "orders"
    assert body["counts"]["components"] == 6
    assert body["counts"]["by_type"]["route"] == 1
    assert len(body["components"]) == 6
    assert body["overview"]["source"] == "llm"

    assert list(body["edge_types"]) == list(EDGE_TYPES)
    edges = body["edges"]
    # The shard's two kinds are bucketed by their own edge_type. Before this split
    # every shard edge was reported as CALLS_REMOTE. Every bucket is
    # present for every space - a code space carries the doc buckets at zero.
    assert body["counts"]["edges"] == {
        "CALLS": 2, "INHERITS": 2, "HANDLED_BY": 1,
        "CONTAINS": 0, "REFERENCES": 0, "DESCRIBED_BY": 0,
        "CALLS_REMOTE": 5, "IMPORTS": 2, "DOCUMENTS": 0, "REFERENCES_REMOTE": 0,
    }
    assert {e["edge_type"] for e in edges["CALLS_REMOTE"]} == {"CALLS_REMOTE"}
    assert {e["edge_type"] for e in edges["IMPORTS"]} == {"IMPORTS"}

    # CALLS and HANDLED_BY are resolved adjacency in knowledge_base.json, so both
    # endpoints name components.
    for edge in edges["CALLS"] + edges["HANDLED_BY"]:
        assert edge["from_resolved"] and edge["to_resolved"], edge
        assert edge["from_name"] and edge["to_name"], edge
    handled = edges["HANDLED_BY"][0]
    assert handled["from_id"] == "orders::route:POST:/api/v1/orders"
    assert handled["to_name"] == "OrderController.create"


def test_inherits_is_reported_as_stored_resolved_only_when_the_id_matches(
    client: TestClient
):
    """The keyspace persists INHERITS unresolved, so the view says so.

    The keyspace holds no resolved INHERITS adjacency (`call_graph` is CALLS-only
    by contract), so the target is the superclass symbol as written. It is linked
    only when that symbol is already a component ID under the design's own ID
    rule; a third-party superclass is returned unresolved rather than guessed at.
    """
    edges = client.get("/api/spaces/orders").json()["edges"]["INHERITS"]
    by_target = {e["to_name"]: e for e in edges}

    assert by_target["BaseController"]["to_resolved"] is True
    assert by_target["BaseController"]["to_id"] == "orders::BaseController"

    assert by_target["HttpServlet"]["to_resolved"] is False
    assert by_target["HttpServlet"]["to_id"] is None


def test_space_detail_separates_pending_from_resolved_outbound_edges(
    client: TestClient
):
    remote = client.get("/api/spaces/orders").json()["edges"]["CALLS_REMOTE"]
    assert len(remote) == 5
    assert sum(1 for e in remote if e["pending"]) == 1
    for edge in remote:
        assert edge["from_resolved"] is True
        assert edge["to_resolved"] is (edge["to_id"] is not None)
        if edge["to_id"]:
            assert edge["to_space"] == edge["to_id"].split("::", 1)[0]


def test_space_detail_is_one_knowledge_base_read(client: TestClient):
    assert client.get("/api/spaces/orders").json()["space_reads"] == 1


def test_unknown_space_is_a_404(client: TestClient):
    response = client.get("/api/spaces/nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_space"


# --- (iv) flat inventory --------------------------------------------------


def test_flat_list_spans_every_space_and_pages(client: TestClient):
    first = client.get("/api/components?limit=4").json()
    assert first["total"] == 11
    assert first["returned"] == 4
    assert first["truncated"] is True
    assert first["space_reads"] == 4

    second = client.get("/api/components?limit=4&offset=4").json()
    third = client.get("/api/components?limit=4&offset=8").json()
    assert third["returned"] == 3
    assert third["truncated"] is False

    ids = [c["id"] for c in first["components"] + second["components"]
           + third["components"]]
    assert len(ids) == len(set(ids)) == 11
    assert {c["space_id"] for c in first["components"] + second["components"]
            + third["components"]} == {"orders", "payments", "basic", "lonely"}


def test_flat_list_filters_by_type_and_space(client: TestClient):
    routes = client.get("/api/components?type=route").json()
    assert routes["total"] == 3
    assert {c["type"] for c in routes["components"]} == {"route"}
    assert all(c.get("framework") == "spring" for c in routes["components"])

    scoped = client.get("/api/components?space_id=payments").json()
    assert scoped["total"] == 2
    assert scoped["space_reads"] == 1


def test_flat_list_rejects_an_unknown_space(client: TestClient):
    response = client.get("/api/components?space_id=nope")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_space"


# --- summary ---------------------------------------------------------------


def test_summary_reports_the_dark_pane_and_its_reason(client: TestClient):
    body = client.get("/api/summary").json()
    assert body["read_only"] is True
    assert body["semantic_search_available"] is False
    assert body["semantic_search_reason"] == NO_VECTOR_INDEX_REASON
    assert body["spaces"] == 4
    assert body["hyperspaces"] == 1
    # Summed from each space's status.json, not by opening a knowledge base.
    assert body["components"] == 11


def test_summary_carries_no_confluence_base_under_default_config(client: TestClient):
    """The field is present and null, never absent, when nothing is set.

    Present-and-null is what lets the frontend distinguish "this deployment has
    no wiki" (render plain text, exactly the output without wiki links) from "old server"
    - and the hermetic conftest guarantees a developer's own lorekeeper.toml
    cannot leak a real site into this assertion.
    """
    body = client.get("/api/summary").json()
    assert "confluence_url" in body
    assert body["confluence_url"] is None


def test_summary_echoes_the_configured_confluence_url_verbatim(store: LocalStorage):
    """The configured value crosses the API unmodified, `/wiki` and all.

    The operator-set shape is the *wiki base* (`https://<site>.atlassian.net/wiki`
    - the form the connector consumes), while every page `file_path` is
    site-rooted and already starts with `/wiki/`. The origin-extraction that
    avoids `/wiki/wiki/...` doubling is deliberately the frontend's job, in one
    helper - so the server must not pre-chew the value here.
    """
    reader = AdminReader(store, config=LorekeeperConfig(s3_vector_bucket=None,
        confluence_url="https://acme.atlassian.net/wiki",
    ))
    body = TestClient(build_admin_app(reader)).get("/api/summary").json()
    assert body["confluence_url"] == "https://acme.atlassian.net/wiki"


def _wiki_helper_script(client: TestClient) -> str:
    """The wiki-link frontend helpers plus `esc`, extracted from the served document.

    Extracted, not transcribed: a copy of the join rule in this file would keep
    passing after the real one regressed. `esc` is included because attribute
    escaping is part of the contract under test, and the anchored regex fails
    loudly if its shape changes rather than silently testing a stale copy.
    """
    body = client.get("/").text
    esc_decl = re.search(r"const esc =[\s\S]*?\}\[c\]\)\);", body)
    block = re.search(r"// admin-ui:helpers:begin([\s\S]*?)// admin-ui:helpers:end", body)
    assert esc_decl, "esc() not found in the served document"
    assert block, "admin-ui helper block not found in the served document"
    return esc_decl.group(0) + "\n" + block.group(1)


_NODE_MISSING = shutil.which("node") is None


def _run_node(script: str) -> None:
    proc = subprocess.run(["node", "-e", script], capture_output=True, text=True,
        check=False,  # the assertion below is the check, with stderr attached
    )
    assert proc.returncode == 0, f"node assertions failed:\n{proc.stderr}"


@pytest.mark.skipif(_NODE_MISSING, reason="node not installed")
def test_wiki_link_joins_the_origin_of_a_wiki_suffixed_base(client: TestClient):
    """The wiki-link trap, asserted against the shape operators actually configure.

    `confluence_url` ends in `/wiki` and every page `file_path` starts with
    `/wiki/` - a naive concatenation yields `/wiki/wiki/...` and a 404. The
    helper must join the *origin* with the path, identically whether the
    operator wrote the base with or without the `/wiki` suffix.
    """
    script = _wiki_helper_script(client) + """
const expect = (cond, msg) => { if (!cond) throw new Error(msg); };

expect(wikiOriginOf("https://acme.atlassian.net/wiki") === "https://acme.atlassian.net",
  "origin must strip the /wiki suffix");
expect(wikiOriginOf("https://acme.atlassian.net") === "https://acme.atlassian.net",
  "a bare site origin passes through");
expect(wikiOriginOf(null) === null && wikiOriginOf("not a url") === null,
  "unset or malformed bases become null, never a dead href");

globalThis.state = { wikiOrigin: wikiOriginOf("https://acme.atlassian.net/wiki") };
const href = wikiHref("/wiki/spaces/OPS/pages/1540269");
expect(href === "https://acme.atlassian.net/wiki/spaces/OPS/pages/1540269",
  "join is origin + file_path verbatim, got: " + href);
expect(!href.includes("/wiki/wiki"), "the /wiki segment must not double");
expect(wikiHref("src/main/java/A.java") === null,
  "a code path never composes a wiki href");

const cell = wikiLink("/wiki/spaces/OPS/pages/1540269", ":1");
expect(cell.includes('href="https://acme.atlassian.net/wiki/spaces/OPS/pages/1540269"'),
  "anchor href carries the joined URL, got: " + cell);
expect(cell.includes('target="_blank"') && cell.includes('rel="noopener noreferrer"'),
  "anchor opens a new tab safely");
expect(cell.includes(":1") && !cell.includes('1540269:1"'),
  "the :line suffix stays in the text and out of the href");
"""
    _run_node(script)


@pytest.mark.skipif(_NODE_MISSING, reason="node not installed")
def test_wiki_link_falls_back_to_the_exact_plain_span(client: TestClient):
    """No base, or a non-wiki path, must render byte-identically to today.

    Byte-identical matters: the unset-config deployment is the shipping default,
    and "mostly the same span" is a diff on every row of every table. The
    escaping leg pins that a hostile path cannot break out of the href
    attribute.
    """
    script = _wiki_helper_script(client) + """
const expect = (cond, msg) => { if (!cond) throw new Error(msg); };

globalThis.state = { wikiOrigin: null };
expect(wikiLink("/wiki/spaces/OPS/pages/1540269")
  === '<span class="mono">/wiki/spaces/OPS/pages/1540269</span>',
  "unset base: a wiki path renders the exact plain span");

state.wikiOrigin = wikiOriginOf("https://acme.atlassian.net/wiki");
expect(wikiLink("src/main/java/A.java")
  === '<span class="mono">src/main/java/A.java</span>',
  "a code path renders the exact plain span even with a base");
expect(wikiLink("-") === '<span class="mono">-</span>',
  "the relation tables' '-' placeholder stays a plain span");
expect(wikiLink("/wiki/spaces/OPS", ":12")
  !== undefined && wikiLink(undefined) === '<span class="mono"></span>',
  "a missing path renders as esc() renders it today, never an anchor");

const hostile = wikiLink('/wiki/x" onclick="alert(1)');
expect(!hostile.includes('" onclick'),
  "esc() must keep a hostile path inside the href attribute: " + hostile);
"""
    _run_node(script)


def test_every_file_cell_routes_through_the_wiki_link_helper(client: TestClient):
    """The wiki-link render sites, pinned at the source level like the tab assertions.

    The tables are client-rendered, so the served document is where "every wiki
    path goes through the one helper" is checkable. The hover tooltip is the
    deliberate exception - it is not clickable UI - and a raw `mono` file span
    surviving anywhere else means a site was missed or a new one dodged the
    helper.
    """
    body = client.get("/").text
    # The three component tables (inventory, space detail, unified search).
    assert "wikiLink(c.file_path)" in body
    # The four relation tables in the component pane keep their "-" placeholder.
    assert 'wikiLink(r.file_path || "-")' in body
    # The component-detail header keeps its :line suffix, outside the href.
    assert "wikiLink(c.file_path, c.start_line" in body
    # The docs pane composes an external anchor beside the internal drill-down.
    assert "wikiHref(r.url_path)" in body
    # The graph tooltip stays plain text.
    assert 'class="muted mono">${esc(c.file_path)}' in body
    # And no File cell still builds the plain span inline.
    assert '(c) => `<span class="mono">${esc(c.file_path)}</span>`' not in body
    assert '(r) => `<span class="mono">${esc(r.file_path || "-")}</span>`' not in body


def test_a_configured_vector_bucket_enables_the_pane_without_any_aws_call(
    store: LocalStorage, monkeypatch
):
    """Config alone lights the pane up; construction must stay free.

    `S3VectorsClient.__init__` builds a boto3 client and calls nothing, so merely
    opening the UI with a bucket configured makes no request - which is what makes
    it safe to wire the path up before an index exists.
    """
    built: List[str] = []

    class FakeBoto:
        pass

    import lorekeeper.storage.embeddings as embeddings

    def fake_client(name: str, **kwargs: Any) -> Any:
        built.append(name)
        return FakeBoto()

    monkeypatch.setattr(embeddings.boto3, "client", fake_client)
    reader = AdminReader(
        store,
        config=LorekeeperConfig(
            s3_vector_bucket="some-vector-bucket", aws_region="us-east-1"
        ),
    )
    assert built == ["s3vectors"]
    assert reader.summary()["semantic_search_available"] is True
    assert reader.summary()["semantic_search_reason"] is None


# --- frontend & wiring ----------------------------------------------------


def test_the_frontend_is_served_as_a_static_document(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    body = response.text
    assert "Lorekeeper" in body
    # Five tabs, not the original six: keyword and semantic search are one box
    # now, answered by the MCP search tools.
    for view in ["hyperspaces", "map", "space", "inventory", "search"]:
        assert f'data-view="{view}"' in body
    assert 'data-view="semantic"' not in body
    # And it advertises what it is.
    assert "read-only" in body


def test_the_frontend_loads_its_graph_library_from_the_package(client: TestClient):
    """Vendored, not a CDN: the UI is served over loopback and must work offline."""
    body = client.get("/").text
    assert "/static/vendor/cytoscape.min.js" in body
    assert "cdn" not in body.lower()

    served = client.get("/static/vendor/cytoscape.min.js")
    assert served.status_code == 200
    assert "Cytoscape" in served.text[:400]


def test_static_assets_are_mounted(client: TestClient):
    assert client.get("/static/index.html").status_code == 200


def test_the_map_pane_can_open_as_its_own_window(client: TestClient):
    """The map opens in a dedicated window and finds a space or component there.

    The window is the same document in `?solo=map` mode, not a second page: a
    separate map file would have to copy the drawing code and drift from it. So
    the document must carry the mode hook before the stylesheet (no flash of the
    full chrome), the control that opens the window, and the find box whose hit
    is selected on the canvas. All of this is one static document, so what the
    server can assert is that each piece is present and that no route was added.
    """
    body = client.get("/").text
    solo_hook = body.index('params.get("solo") === "map"')
    assert solo_hook < body.index("<style>"), "solo mode must be set before first paint"
    assert 'html[data-solo="map"] header' in body, "the header hides in a solo window"
    assert 'id="map-window"' in body
    assert 'window.open(url, "lorekeeper-map"' in body
    for control in ["map-q", "map-q-go", "map-picks", "map-selected"]:
        assert f'id="{control}"' in body, control
    # The find box uses the existing search_components route scoped to the
    # hyperspace's members; it does not need, and must not get, a route of its own.
    assert '"/api/search/components?q="' in body


def test_bad_query_parameters_are_a_400_not_a_traceback(client: TestClient):
    response = client.get("/api/components?limit=banana")
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "admin_error"


def test_limits_are_clamped_so_a_url_cannot_ask_for_everything(client: TestClient):
    body = client.get("/api/components?limit=999999").json()
    assert body["limit"] == 1000


def test_build_from_config_refuses_with_no_store_configured():
    with pytest.raises(AdminError) as excinfo:
        build_app_from_config(config=LorekeeperConfig(s3_kb_bucket=None,
                                                     local_kb_dir=None))
    assert "No knowledge store configured" in str(excinfo.value)


def test_build_from_config_serves_a_local_tree(tmp_path: Path, store: LocalStorage):
    app = build_app_from_config(local_dir=tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/spaces").json()["count"] == 4


def test_the_admin_api_is_not_the_mcp_surface():
    """The admin UI requires its own read API, and this is the check that it stayed one
    - for every view but search, which routes through the MCP tools.

    MCP is the agent contract - a tool schema agents depend on. The admin routes
    must not be MCP tool names, and the read model must not import the MCP
    server. The app module does, for search only: its one use of the server is
    the search backend, and no other route reaches it.
    """
    import lorekeeper.admin.app as admin_app
    import lorekeeper.admin.reader as admin_reader
    from lorekeeper.mcp_server.server import TOOL_NAMES

    reader_source = Path(admin_reader.__file__).read_text()
    assert "mcp_server" not in reader_source, "the admin reader imports the MCP server"

    app_source = Path(admin_app.__file__).read_text()
    assert app_source.count("LorekeeperMCPServer(") == 1
    assert set(re.findall(r'call_tool\(\s*"(\w+)"', app_source)) == {
        "search_code", "search_spaces", "search_docs"}

    reader = AdminReader.__dict__
    assert not set(TOOL_NAMES) & set(reader)


# --- concurrent reads -----------------------------------------------------


def test_read_ahead_yields_in_input_order_however_reads_complete():
    """Paging depends on it, so the slowest read is deliberately first."""
    from lorekeeper.admin.reader import read_ahead

    delays = {"a": 0.05, "b": 0.0, "c": 0.0, "d": 0.0}

    def read(key: str) -> str:
        time.sleep(delays[key])
        return key.upper()

    assert list(read_ahead(["a", "b", "c", "d"], read, window=4)) == [
        ("a", "A"), ("b", "B"), ("c", "C"), ("d", "D"),
    ]


def test_read_ahead_never_exceeds_its_window():
    """The window is the memory bound: exceeding it means holding more of the corpus."""
    from lorekeeper.admin.reader import read_ahead

    lock = threading.Lock()
    live = 0
    peak = 0

    def read(key: str) -> str:
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.01)
        with lock:
            live -= 1
        return key

    list(read_ahead([str(i) for i in range(40)], read, window=5))
    assert peak <= 5


def test_read_ahead_degrades_one_failed_read_to_absent():
    """One unreadable space must degrade its own row, not fail the whole view."""
    from lorekeeper.admin.reader import read_ahead

    def read(key: str) -> str:
        if key == "b":
            raise RuntimeError("unreadable")
        return key.upper()

    assert dict(read_ahead(["a", "b", "c"], read, window=3)) == {
        "a": "A", "b": None, "c": "C",
    }


@pytest.mark.parametrize("view", [
    lambda r: r.summary(),
    lambda r: r.spaces(),
    lambda r: r.hyperspace_graph(HYPERSPACE),
    lambda r: r.components(limit=100),
])
def test_every_view_is_identical_serial_and_concurrent(store: LocalStorage, view):
    """The concurrency must be invisible in the response body, view by view."""
    serial = view(AdminReader(store, config=LorekeeperConfig(), read_window=1))
    concurrent = view(AdminReader(store, config=LorekeeperConfig(), read_window=8))
    assert json.dumps(serial, sort_keys=True, default=str) == json.dumps(
        concurrent, sort_keys=True, default=str
    )


# --- (vii) component detail: the call graph -------------------------------


def test_component_detail_answers_who_calls_this(client: TestClient):
    """Callers come from adjacency, not similarity - nothing in a caller's
    embedding says "I call this"."""
    response = client.get("/api/components/orders::OrderService.persist")
    assert response.status_code == 200
    body = response.json()

    assert body["component"]["qualified_name"] == "OrderService.persist"
    assert body["space_id"] == "orders"
    callers = {c["id"] for c in body["called_by"]}
    assert callers == {"orders::OrderController.create", "orders::OrderController.cancel"}
    assert all(c["resolved"] for c in body["called_by"])
    assert body["counts"]["called_by"] == 2


def test_component_detail_names_callers_in_other_spaces(client: TestClient):
    """Cross-space callers come from `inbound/`, with their provenance intact."""
    body = client.get("/api/components/basic::route:GET:/api/v1/basic").json()

    inbound = {c["from_space"]: c for c in body["called_by_remote"]}
    assert set(inbound) == {"orders", "payments"}
    assert inbound["orders"]["from_id"] == "orders::OrderService.persist"
    assert inbound["orders"]["source"] == "ast"
    assert inbound["orders"]["confidence"] == 1.0
    # 1 KB + 1 reverse index + 1 shard + one fragment per calling space.
    assert body["space_reads"] == 3 + 2


def test_component_detail_reports_outbound_in_both_directions(client: TestClient):
    """What it calls here, and what it calls elsewhere, from two different objects."""
    body = client.get("/api/components/orders::OrderController.create").json()

    assert [c["id"] for c in body["calls_out"]] == ["orders::OrderService.persist"]
    remote = body["calls_remote"]
    assert {c["to_space"] for c in remote if not c["pending"]} == {"payments", "outside"}
    # A pending edge still says what contract it is waiting for.
    pending = [c for c in remote if c["pending"]]
    assert len(pending) == 1
    assert pending[0]["match"]["service"] == "audit"
    assert pending[0]["to_id"] is None


def test_component_detail_carries_route_and_supertype_edges(client: TestClient):
    """HANDLED_BY and INHERITS, including the unresolved supertype."""
    route = client.get("/api/components/orders::route:POST:/api/v1/orders").json()
    assert [h["id"] for h in route["handled_by"]] == ["orders::OrderController.create"]

    klass = client.get("/api/components/orders::OrderController").json()
    supertypes = {i["to_name"]: i["to_resolved"] for i in klass["inherits"]}
    # One superclass is a component in this space; the other is third-party, so it
    # stays the symbol as written rather than being invented into a component.
    assert supertypes == {"BaseController": True, "HttpServlet": False}


def test_an_unknown_component_is_a_404_not_an_empty_call_graph(client: TestClient):
    """"No such component" and "this component calls nothing" are different answers."""
    missing = client.get("/api/components/orders::NoSuchThing.method")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "unknown_component"

    bad_space = client.get("/api/components/nosuchspace::Thing")
    assert bad_space.status_code == 404
    assert bad_space.json()["error"]["code"] == "unknown_space"

    malformed = client.get("/api/components/no-separator-at-all")
    assert malformed.status_code == 404
    assert malformed.json()["error"]["code"] == "unknown_component"


def test_a_component_id_with_a_discriminator_and_slashes_routes(store: LocalStorage):
    """`#` is why the frontend needs `encodeURIComponent` - `encodeURI` leaves it and
    the browser sends only what precedes it. `/` is why the route needs `:path`."""
    store.write_knowledge_base(KnowledgeBase(
        space_id="orders",
        repo_url="https://example.invalid/orders.git",
        commit_sha="orderssha",
        components=[
            _component("orders", "OrderService.persist#2:90dc49", type="function"),
            _component("orders", "route:GET:/api/v1/orders/{id}", type="route",
                       name="GET /api/v1/orders/{id}"),
        ],
    ))
    app = build_admin_app(AdminReader(store, config=LorekeeperConfig()))
    with TestClient(app) as client:
        for component_id in (
            "orders::OrderService.persist#2:90dc49",
            "orders::route:GET:/api/v1/orders/{id}",
        ):
            quoted = quote(component_id, safe="")
            response = client.get(f"/api/components/{quoted}")
            assert response.status_code == 200, (component_id, response.text)
            assert response.json()["component"]["id"] == component_id


# --- (vii) a documenting page is not a remote caller ----------------------


class _DocEdgeStore:
    """A code space and a doc space, joined by the two artifacts Ruling 22 keeps
    apart: a `DOCUMENTS` edge (page -> route) and a space-level `documented_by`
    annotation (collection -> the code space).

    Written by hand into the stored layout, like the `store` fixture above:
    which bucket a fragment's bytes land in IS the property under test, so the
    fragment has to be the real object rather than a stub.
    """

    CODE_SPACE = "pay-svc"
    DOC_SPACE = "pay-docs"

    def __init__(self, tmp_path: Path):
        self.store = LocalStorage(tmp_path)
        self.route_id = f"{self.CODE_SPACE}::route:POST:/payments"
        self.page_id = f"{self.DOC_SPACE}::page.900001"
        self.collection_id = f"{self.DOC_SPACE}::collection.PAY"
        self.store.write_knowledge_base(KnowledgeBase(
            space_id=self.CODE_SPACE,
            repo_url=f"https://example.invalid/{self.CODE_SPACE}.git",
            commit_sha="paysha",
            components=[_component(self.CODE_SPACE, "route:POST:/payments",
                                   type="route", name="POST /payments",
                                   framework="spring")],
        ))
        self.store.write_knowledge_base(KnowledgeBase(
            space_id=self.DOC_SPACE,
            repo_url="https://example.atlassian.net/wiki",
            commit_sha="docsha",
            kind="docs",
            components=[
                _component(self.DOC_SPACE, "page.900001", type="document",
                           name="Payments integration guide",
                           language="confluence",
                           file_path="/wiki/spaces/PAY/pages/900001"),
                _component(self.DOC_SPACE, "collection.PAY", type="collection",
                           name="PAY space", language="confluence",
                           file_path="/wiki/spaces/PAY"),
            ],
        ))

    def _publish(self, annotations: List[DocumentedBy]) -> AdminReader:
        """The doc space's outbound shard AND the code space's inbound fragment:
        the same edge from both sides, which is how the two detail views see it."""
        edge = CrossRepoEdge(
            from_id=self.page_id, to_id=self.route_id, edge_type="DOCUMENTS",
            match=HttpMatch(service="pay-svc", method="POST", path="/payments"),
            confidence=1.0, source="human",
            evidence="page association (label): POST /payments -> /payments",
        )
        self.store.write_cross_repo_edges(CrossRepoEdges(
            space_id=self.DOC_SPACE, edges=[edge],
        ))
        self.store.write_inbound_edges(InboundEdges(
            callee_space=self.CODE_SPACE, caller_space=self.DOC_SPACE,
            edges=[edge], documented_by=annotations,
        ))
        return AdminReader(self.store, config=LorekeeperConfig())

    def with_documents_edge(self) -> Any:
        return self._publish([]), self.route_id, self.page_id

    def with_space_annotation(self) -> AdminReader:
        """The annotation half: a bare service mention targets no component, so
        `DOCUMENTED_BY` is the only shape it can take."""
        return self._publish([DocumentedBy(
            from_id=self.collection_id, to_space=self.CODE_SPACE, source="human",
            evidence="page association (label): pay-svc",
            page_edited_at="2026-08-21T08:00:00.000Z",
        )])

    def with_references_remote_edge(self) -> "AdminReader":
        """A REFERENCES_REMOTE edge in both directions: outbound shard from the
        doc page (tests `references` bucket) and inbound fragment into the sibling
        doc space (tests `referenced_by` bucket)."""
        self.sibling_doc_space = "pay-docs-ops"
        self.sibling_page_id = f"{self.sibling_doc_space}::page.810003"
        # Sibling doc space needs a KB for component_detail to read.
        self.store.write_knowledge_base(KnowledgeBase(
            space_id=self.sibling_doc_space,
            repo_url="https://example.atlassian.net/wiki",
            commit_sha="sibsha",
            kind="docs",
            components=[_component(self.sibling_doc_space, "page.810003", type="document",
                                   name="OPS runbook", language="confluence",
                                   file_path="/wiki/spaces/OPS/pages/810003")],
        ))
        ref_edge = CrossRepoEdge(
            from_id=self.page_id, to_id=self.sibling_page_id,
            edge_type="REFERENCES_REMOTE",
            match=PageMatch(site="https://example.atlassian.net/wiki", page_id="810003"),
            confidence=1.0, source="ast",
            evidence="page link: /wiki/spaces/OPS/pages/810003",
        )
        # Outbound shard: the doc page references the sibling page.
        self.store.write_cross_repo_edges(CrossRepoEdges(
            space_id=self.DOC_SPACE, edges=[ref_edge],
        ))
        # Inbound fragment: the sibling doc space sees the reference from our page.
        self.store.write_inbound_edges(InboundEdges(
            callee_space=self.sibling_doc_space, caller_space=self.DOC_SPACE,
            edges=[ref_edge],
        ))
        return AdminReader(self.store, config=LorekeeperConfig())

    def with_doc_hierarchy(self) -> AdminReader:
        """The three intra-space doc populations, written where ingest writes
        them: `contains` (collection -> root page -> child page), `described_by`
        (collection -> its description component, itself type "document" on the
        kb_builder's own rule), and a same-space `references` (child -> root).

        Rewrites the doc space's knowledge base whole, because that is the object
        `space_detail` reads - the populations have to be in the persisted KB,
        not on the side."""
        self.child_page_id = f"{self.DOC_SPACE}::page.900002"
        self.description_id = f"{self.DOC_SPACE}::collection.PAY.description"
        self.store.write_knowledge_base(KnowledgeBase(
            space_id=self.DOC_SPACE,
            repo_url="https://example.atlassian.net/wiki",
            commit_sha="docsha2",
            kind="docs",
            components=[
                _component(self.DOC_SPACE, "collection.PAY", type="collection",
                           name="PAY space", language="confluence",
                           file_path="/wiki/spaces/PAY"),
                _component(self.DOC_SPACE, "collection.PAY.description",
                           type="document", name="PAY space description",
                           language="confluence", file_path="/wiki/spaces/PAY"),
                _component(self.DOC_SPACE, "page.900001", type="document",
                           name="Payments integration guide",
                           language="confluence",
                           file_path="/wiki/spaces/PAY/pages/900001"),
                _component(self.DOC_SPACE, "page.900002", type="document",
                           name="Refund walkthrough", language="confluence",
                           file_path="/wiki/spaces/PAY/pages/900002"),
            ],
            contains={
                self.collection_id: [self.page_id],
                self.page_id: [self.child_page_id],
            },
            references={self.child_page_id: [self.page_id]},
            described_by={self.collection_id: [self.description_id]},
        ))
        return AdminReader(self.store, config=LorekeeperConfig())


@pytest.fixture
def admin_store(tmp_path: Path) -> _DocEdgeStore:
    """The tree, undecided: a test picks which doc artifacts have been published."""
    return _DocEdgeStore(tmp_path)


def test_admin_component_detail_never_lists_a_page_as_a_remote_caller(admin_store):
    reader, route_id, page_id = admin_store.with_documents_edge()
    detail = reader.component_detail(route_id)
    assert all(e["edge_type"] != "DOCUMENTS" for e in detail["called_by_remote"])
    assert [e["from_id"] for e in detail["documented_by"]] == [page_id]
    page_detail = reader.component_detail(page_id)
    assert all(e["edge_type"] != "DOCUMENTS" for e in page_detail["calls_remote"])
    assert [e["to_id"] for e in page_detail["documents"]] == [route_id]
    # Excluded, not dropped: each bucket is counted like every other one.
    assert detail["counts"]["called_by_remote"] == 0
    assert detail["counts"]["documented_by"] == 1
    assert page_detail["counts"]["calls_remote"] == 0
    assert page_detail["counts"]["documents"] == 1
    # The annotation half lands in the same bucket, labelled apart from the edge.
    annotated = admin_store.with_space_annotation().component_detail(route_id)
    assert [(n["from_id"], n["edge_type"]) for n in annotated["documented_by"]] == [
        (page_id, "DOCUMENTS"),
        (admin_store.collection_id, "DOCUMENTED_BY"),
    ]


def test_admin_component_detail_routes_references_remote_to_its_own_buckets(admin_store):
    """REFERENCES_REMOTE must appear in `references`/`referenced_by`,
    never in `calls_remote`/`documents`/`called_by_remote`/`documented_by`.

    Two surfaces:
    - outbound shard: the doc page has a REFERENCES_REMOTE edge; component_detail
      for the page must put it in `references` (not `calls_remote`/`documents`).
    - inbound fragment: the sibling doc page receives the reference; component_detail
      for the sibling must put it in `referenced_by` (not `called_by_remote`/`documented_by`).
    """
    reader = admin_store.with_references_remote_edge()
    page_id = admin_store.page_id
    sibling_page_id = admin_store.sibling_page_id

    # Outbound view: the source page's `references` bucket
    page_detail = reader.component_detail(page_id)
    assert [e["to_id"] for e in page_detail["references"]] == [sibling_page_id]
    assert all(e["edge_type"] != "REFERENCES_REMOTE" for e in page_detail["calls_remote"])
    assert all(e["edge_type"] != "REFERENCES_REMOTE" for e in page_detail["documents"])
    assert page_detail["counts"]["references"] == 1
    assert page_detail["counts"]["calls_remote"] == 0

    # Inbound view: the target page's `referenced_by` bucket
    sibling_detail = reader.component_detail(sibling_page_id)
    assert [e["from_id"] for e in sibling_detail["referenced_by"]] == [page_id]
    assert all(e["edge_type"] != "REFERENCES_REMOTE" for e in sibling_detail["called_by_remote"])
    assert all(e["edge_type"] != "REFERENCES_REMOTE" for e in sibling_detail["documented_by"])
    assert sibling_detail["counts"]["referenced_by"] == 1
    assert sibling_detail["counts"]["called_by_remote"] == 0


# --- (iii) the doc tier on the space page ----------------------------------


def test_space_detail_reports_the_doc_hierarchy_edges(admin_store):
    """The field finding: the intra-space doc populations must reach
    the space page. `spaceGraphElements` derives graph nodes from the edge set,
    so a doc space whose `contains`/`references`/`described_by` adjacency is not
    reported draws as empty - the whole page tree silently dropped
    (ADMIN_UI_CONFLUENCE.md).
    """
    reader = admin_store.with_doc_hierarchy()
    detail = reader.space_detail(admin_store.DOC_SPACE)

    # Advertised, not merely present: the UI renders named groups only.
    for name in ("CONTAINS", "REFERENCES", "DESCRIBED_BY"):
        assert name in detail["edge_types"], name

    assert detail["counts"]["edges"]["CONTAINS"] == 2
    assert detail["counts"]["edges"]["REFERENCES"] == 1
    assert detail["counts"]["edges"]["DESCRIBED_BY"] == 1

    # Same contract as CALLS from kb.call_graph: resolved component ids, both
    # endpoints named, an AST-grade fact.
    rows = (detail["edges"]["CONTAINS"] + detail["edges"]["REFERENCES"]
            + detail["edges"]["DESCRIBED_BY"])
    for row in rows:
        assert row["from_resolved"] and row["to_resolved"], row
        assert row["from_name"] and row["to_name"], row
        assert row["source"] == "ast" and row["confidence"] == 1.0, row

    assert {(e["from_id"], e["to_id"]) for e in detail["edges"]["CONTAINS"]} == {
        (admin_store.collection_id, admin_store.page_id),
        (admin_store.page_id, admin_store.child_page_id),
    }
    assert [(e["from_id"], e["to_id"]) for e in detail["edges"]["DESCRIBED_BY"]] == [
        (admin_store.collection_id, admin_store.description_id),
    ]
    assert [(e["from_id"], e["to_id"]) for e in detail["edges"]["REFERENCES"]] == [
        (admin_store.child_page_id, admin_store.page_id),
    ]


def test_component_detail_places_a_page_in_its_tree(admin_store):
    """A component's place in the doc tree, on its own page. The
    hierarchy was visible only in the space page's graph, so orienting
    from a page meant leaving it. The knowledge base is already open in this
    view - parent and children are scans over `kb.contains`, and the view's
    read count must not move."""
    reader = admin_store.with_doc_hierarchy()

    root = reader.component_detail(admin_store.page_id)
    for name in ("contains", "contained_by", "describes", "described_by"):
        assert name in root, name
        assert name in root["counts"], name

    assert [r["id"] for r in root["contains"]] == [admin_store.child_page_id]
    assert [r["id"] for r in root["contained_by"]] == [admin_store.collection_id]
    assert root["counts"]["contains"] == 1
    assert root["counts"]["contained_by"] == 1
    # Same-space resolved refs, like calls_out: a full row, linkable.
    for row in root["contains"] + root["contained_by"]:
        assert row["resolved"] is True, row
        assert row["qualified_name"], row

    child = reader.component_detail(admin_store.child_page_id)
    assert [r["id"] for r in child["contained_by"]] == [admin_store.page_id]
    assert child["contains"] == []

    collection = reader.component_detail(admin_store.collection_id)
    assert [r["id"] for r in collection["contains"]] == [admin_store.page_id]
    assert collection["contained_by"] == []

    # The whole feature rides objects already open: 1 KB + 1 reverse index +
    # 1 shard, no inbound fragments in this fixture - and no new read for the doc tree.
    assert root["space_reads"] == 3


def test_component_detail_pairs_a_collection_with_its_description(admin_store):
    """The DESCRIBED_BY pair: the collection names its description
    component, and the description names its collection - a population apart
    from `documented_by`, which is prose about *code*."""
    reader = admin_store.with_doc_hierarchy()

    collection = reader.component_detail(admin_store.collection_id)
    assert [r["id"] for r in collection["described_by"]] == [
        admin_store.description_id
    ]
    assert collection["describes"] == []
    assert collection["counts"]["described_by"] == 1

    description = reader.component_detail(admin_store.description_id)
    assert [r["id"] for r in description["describes"]] == [
        admin_store.collection_id
    ]
    assert description["described_by"] == []
    assert description["counts"]["describes"] == 1

    # A page in the middle of the tree has neither half of the pair.
    root = reader.component_detail(admin_store.page_id)
    assert root["describes"] == [] and root["described_by"] == []


def test_space_detail_advertises_the_documents_shard_bucket(admin_store):
    """The adjacent gap: `DOCUMENTS` rode the doc space's shard into a
    group keyed by its own edge_type, but no `EDGE_TYPES` name claimed it - and
    the UI renders named groups only, so the page -> code join was invisible."""
    reader, route_id, page_id = admin_store.with_documents_edge()
    detail = reader.space_detail(admin_store.DOC_SPACE)

    assert "DOCUMENTS" in detail["edge_types"]
    assert detail["counts"]["edges"]["DOCUMENTS"] == 1
    (row,) = detail["edges"]["DOCUMENTS"]
    assert row["edge_type"] == "DOCUMENTS"
    assert (row["from_id"], row["to_id"]) == (page_id, route_id)

    # The contract is uniform: every advertised bucket is present for every
    # space - this doc space carries the code buckets empty, not absent.
    for name in detail["edge_types"]:
        assert name in detail["edges"], name
        assert name in detail["counts"]["edges"], name


def test_the_frontend_edge_types_mirror_the_readers(client: TestClient):
    """The recurrence guard, added at the doc tier's final review. The frontend keeps
    its own `EDGE_TYPES` const, and it drifted (5 against the reader's 6)
    exactly as was warned when the doc populations landed - which is how `REFERENCES_REMOTE` never
    rendered and a doc space drew empty in the field. Pin the two lists to each
    other, and pin the colour-slot map and badge CSS the entries rely on, so
    the next backend bucket cannot ship invisible."""
    page = client.get("/").text

    const = re.search(r"const EDGE_TYPES = \[(.*?)\];", page, re.DOTALL)
    assert const, "the frontend no longer declares EDGE_TYPES"
    assert re.findall(r'"([A-Z_]+)"', const.group(1)) == list(EDGE_TYPES)

    slots = re.search(r"const EDGE_SLOTS = \{(.*?)\};", page, re.DOTALL)
    assert slots, "the frontend no longer declares EDGE_SLOTS"
    assert set(re.findall(r"([A-Z_]+):", slots.group(1))) == set(EDGE_TYPES)

    for name in EDGE_TYPES:
        assert f'.badge[data-type="{name}"]' in page, f"no badge CSS for {name}"


# --- (v-b) documentation search -------------------------------------------


class _DocSearchStore(_DocEdgeStore):
    """_DocEdgeStore plus stored page bodies - what the docs search reads."""

    def with_documents_written(self) -> LocalStorage:
        """A doc KB with a description carrying prose, plus one stored page."""
        self.description_id = f"{self.DOC_SPACE}::collection.PAY.description"
        self.store.write_knowledge_base(KnowledgeBase(
            space_id=self.DOC_SPACE,
            repo_url="https://example.atlassian.net/wiki",
            commit_sha="docsha3",
            kind="docs",
            components=[
                _component(self.DOC_SPACE, "collection.PAY", type="collection",
                           name="PAY space", language="confluence",
                           file_path="/wiki/spaces/PAY"),
                _component(self.DOC_SPACE, "collection.PAY.description",
                           type="document", name="PAY space description",
                           language="confluence", file_path="/wiki/spaces/PAY",
                           docstring="Payment flows, refunds and retries policy."),
                _component(self.DOC_SPACE, "page.900001", type="document",
                           name="Payments integration guide",
                           language="confluence",
                           file_path="/wiki/spaces/PAY/pages/900001",
                           chunk_count=2),
            ],
        ))
        self.store.write_document(DocumentPage(space_id=self.DOC_SPACE,
            page_id="900001",
            component_id=self.page_id,
            title="Payments integration guide",
            space_key="PAY",
            breadcrumb="PAY space / Payments integration guide",
            url_path="/wiki/spaces/PAY/pages/900001",
            version="3",
            edited_at="2026-08-20T09:00:00.000Z",
            labels=["how-to"],
            genre=["guide"],
            chunks=2,
            commit_sha="docsha3",
            content=(f"{chunk_marker(0)}\nRefunds are processed via the payments API.\n"
                     f"{chunk_marker(1)}\nRetries must carry an idempotency key.\n"),
        ))
        return self.store


@pytest.fixture
def admin_search_store(tmp_path: Path) -> _DocSearchStore:
    return _DocSearchStore(tmp_path)


class _DocChunkIndex:
    """Answers a doc_chunk query with fixed hits; records the filters it got."""

    def __init__(self, hits: list[VectorHit]):
        self.hits = hits
        self.queries: list[dict[str, Any]] = []

    def query(self, vector: list[float], top_k: int = 10, space_ids: Any = None,
              component_type: Any = None, kind: Any = None, genre: Any = None,
              label: Any = None, file_paths: Any = None) -> list[VectorHit]:
        self.queries.append({"top_k": top_k, "space_ids": space_ids,
                             "kind": kind, "genre": genre, "label": label})
        return self.hits[:top_k]


class _StubQueryEmbedder:
    """The embedder contract the search tools need, with no Bedrock behind it."""

    def generate_embedding(self, text: str, **kwargs: Any) -> list[float]:
        return [1.0, 0.0, 0.0]


def _chunk_hit(component_id: str, index: int, space_id: str, score: float) -> VectorHit:
    return VectorHit(id=chunk_key(component_id, index), score=score,
        space_id=space_id, kind="doc_chunk", component_type="document",
        file_path="/wiki/spaces/PAY/pages/900001")


def test_search_docs_endpoint_threads_its_parameters(admin_search_store):
    """The route exists, is GET-only (the routing-table walk covers method
    safety), and hands q/genre/limit through to the `search_docs` tool."""
    store = admin_search_store.with_documents_written()
    index = _DocChunkIndex([
        _chunk_hit(admin_search_store.page_id, 0, admin_search_store.DOC_SPACE, 0.9),
    ])
    app = build_admin_app(AdminReader(store, config=LorekeeperConfig(),
        vector_index=index, embedder=_StubQueryEmbedder()))
    with TestClient(app) as client:
        body = client.get("/api/search/docs?q=refunds&genre=guide&limit=5").json()

    assert body["tool"] == "search_docs"
    assert body["result"]["results"][0]["title"] == "Payments integration guide"
    assert index.queries[0]["genre"] == "guide"
    assert index.queries[0]["top_k"] == 5


def test_search_docs_endpoint_threads_a_label_filter(admin_search_store):
    """The UI's doc label filter is passed to `search_docs` as `label`
    reaches the index, and is echoed in the tool's coverage."""
    store = admin_search_store.with_documents_written()
    index = _DocChunkIndex([
        _chunk_hit(admin_search_store.page_id, 0, admin_search_store.DOC_SPACE, 0.9),
    ])
    app = build_admin_app(AdminReader(store, config=LorekeeperConfig(),
        vector_index=index, embedder=_StubQueryEmbedder()))
    with TestClient(app) as client:
        body = client.get("/api/search/docs?q=refunds&label=how-to").json()

    assert index.queries[0]["label"] == "how-to"
    assert body["result"]["coverage"]["label"] == "how-to"
    assert body["result"]["results"][0]["labels"] == ["how-to"]


# --- (v) search is the MCP tools, called in-process -------------------------


def _stub_index(fake_vectors: Any) -> Any:
    """A real `S3VectorsClient` over the in-process fake, holding component and
    overview vectors - so a query can come back part semantic, part substring."""
    from lorekeeper.models.schema import ComponentEmbedding, overview_vector_key
    from lorekeeper.storage.embeddings import S3VectorsClient

    index = S3VectorsClient(vector_bucket="fake", client=fake_vectors)
    index.put([
        ComponentEmbedding(
            component_id="payments::PaymentController.charge", space_id="payments",
            kind="component", component_type="method",
            file_path="src/PaymentController.java", vector=[1.0, 0.0, 0.0],
        ),
        ComponentEmbedding(
            component_id="orders::OrderController.create", space_id="orders",
            kind="component", component_type="method",
            file_path="src/OrderController.java", vector=[0.6, 0.8, 0.0],
        ),
        ComponentEmbedding(
            component_id=overview_vector_key("basic"), space_id="basic",
            kind="overview", component_type="overview", file_path="overview.md",
            vector=[1.0, 0.0, 0.0],
        ),
        ComponentEmbedding(
            component_id=overview_vector_key("payments"), space_id="payments",
            kind="overview", component_type="overview", file_path="overview.md",
            vector=[0.0, 1.0, 0.0],
        ),
    ])
    return index


def _direct_server(store: Any, index: Any, embedder: Any) -> Any:
    """The MCP server an agent talks to, over the same store, index and embedder."""
    from lorekeeper.mcp_server.server import LorekeeperMCPServer

    server = LorekeeperMCPServer(LorekeeperConfig(s3_vector_bucket=None), storage=store)
    server.vector_index = index
    if embedder is not None:
        server._embedder = embedder
    return server


def _wire(value: Any) -> Any:
    """A tool result as it crosses JSON - what both sides are compared as."""
    return json.loads(json.dumps(value, default=str))


def _same_bytes(served: Any, answered: Any) -> bool:
    """Byte-for-byte on the wire: key order included, which `==` ignores."""
    return json.dumps(served) == json.dumps(_wire(answered))


def _dispatched(store: Any, index: Any, embedder: Any, name: str, arguments: Dict[str, Any]) -> Any:
    """The same tool through `dispatch_tool` - the path an agent's call takes."""
    from lorekeeper.mcp_server.server import dispatch_tool

    return asyncio.run(dispatch_tool(_direct_server(store, index, embedder), name, arguments))


def _admin(store: Any, index: Any, embedder: Any) -> TestClient:
    return TestClient(build_admin_app(AdminReader(store,
        config=LorekeeperConfig(s3_vector_bucket=None),
        vector_index=index, embedder=embedder)))


@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "dark"])
@pytest.mark.parametrize("query, params, arguments", [
    ("charge", "", {}),
    ("lookup", "", {}),
    ("OrderController", "", {}),
    ("Order", "&space_id=orders&type=class", {"space_ids": ["orders"],
                                              "component_type": "class"}),
    ("payments", "&limit=1", {"limit": 1}),
    ("nothing-matches-this", "", {}),
])
def test_component_search_equals_the_search_components_tool(
    store: LocalStorage, fake_vectors, indexed, query, params, arguments
):
    """Components: for the same query and scope the UI's list
    is `search_components`' list - same items, same order, same scores, same
    `match` - with and without a vector index."""
    index = _stub_index(fake_vectors) if indexed else None
    embedder = _StubQueryEmbedder() if indexed else None
    with _admin(store, index, embedder) as client:
        body = client.get(f"/api/search/components?q={quote(query)}{params}").json()

    direct = asyncio.run(_direct_server(store, index, embedder).search_components(
        query, **arguments))
    dispatched = _dispatched(store, index, embedder, "search_code", {"query": query, **arguments})

    assert body["tool"] == "search_components"
    assert body["result"] == _wire(direct)
    assert _same_bytes(body["result"], direct) and _same_bytes(body["result"], dispatched)
    served = [(r["id"], r.get("score"), r["match"]) for r in body["result"]["results"]]
    assert served == [(r["id"], r.get("score"), r["match"]) for r in direct["results"]]
    if indexed and query == "lookup":
        assert {m for _, _, m in served} == {"semantic", "substring"}, (
            "the fixture no longer exercises a mixed answer")


@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "dark"])
@pytest.mark.parametrize("query, params, arguments", [
    ("payments", "", {}),
    ("handles basic things", "", {}),
    ("o", "&limit=2", {"limit": 2}),
    ("nothing-matches-this", "", {}),
])
def test_repository_search_equals_the_search_spaces_tool(
    store: LocalStorage, fake_vectors, indexed, query, params, arguments
):
    """Repositories: the UI's list is `search_spaces`' list."""
    index = _stub_index(fake_vectors) if indexed else None
    embedder = _StubQueryEmbedder() if indexed else None
    with _admin(store, index, embedder) as client:
        body = client.get(f"/api/search/spaces?q={quote(query)}{params}").json()

    direct = asyncio.run(_direct_server(store, index, embedder).search_spaces(
        query, **arguments))
    dispatched = _dispatched(store, index, embedder, "search_spaces", {"query": query, **arguments})

    assert body["tool"] == "search_spaces"
    assert body["result"] == _wire(direct)
    assert _same_bytes(body["result"], direct) and _same_bytes(body["result"], dispatched)
    assert [(r["space_id"], r.get("score"), r["match"]) for r in body["result"]] == [
        (r["space_id"], r.get("score"), r["match"]) for r in direct]


@pytest.mark.parametrize("indexed", [True, False], ids=["indexed", "dark"])
@pytest.mark.parametrize("query, params, arguments", [
    ("refunds", "", {}),
    ("integration", "", {}),
    ("refunds", "&label=how-to", {"label": "how-to"}),
    ("refunds", "&genre=guide&limit=1", {"genre": "guide", "limit": 1}),
    ("refunds", "&space_id=pay-docs", {"space_ids": ["pay-docs"]}),
])
def test_documentation_search_equals_the_search_docs_tool(
    admin_search_store, indexed, query, params, arguments
):
    """Documentation: the UI's list is `search_docs`' list -
    including substring rows that carry `id` without `component_id`."""
    store = admin_search_store.with_documents_written()
    page = admin_search_store.page_id
    index = _DocChunkIndex([
        _chunk_hit(page, 1, admin_search_store.DOC_SPACE, 0.91),
        _chunk_hit(page, 0, admin_search_store.DOC_SPACE, 0.83),
    ]) if indexed else None
    embedder = _StubQueryEmbedder() if indexed else None
    with _admin(store, index, embedder) as client:
        body = client.get(f"/api/search/docs?q={quote(query)}{params}").json()

    direct = asyncio.run(_direct_server(store, index, embedder).search_docs(
        query, **arguments))
    dispatched = _dispatched(store, index, embedder, "search_docs", {"query": query, **arguments})

    assert body["tool"] == "search_docs"
    assert body["result"] == _wire(direct)
    assert _same_bytes(body["result"], direct) and _same_bytes(body["result"], dispatched)
    assert [(r["id"], r.get("score"), r["match"]) for r in body["result"]["results"]] == [
        (r["id"], r.get("score"), r["match"]) for r in direct["results"]]
    if not indexed and not arguments:
        assert body["result"]["results"], "the dark fixture no longer answers"
        assert all("component_id" not in r for r in body["result"]["results"])


def test_each_search_response_carries_the_duration_of_its_tool_call(
    store: LocalStorage, monkeypatch
):
    """The admin API times each tool call and returns the duration with
    that tool's result. The clock brackets the call: a tool made to take 50 ms
    reports at least that."""
    from lorekeeper.mcp_server.server import LorekeeperMCPServer

    delays = {"search_components": 0.05, "search_spaces": 0.0, "search_docs": 0.0}
    for tool, delay in delays.items():
        original = getattr(LorekeeperMCPServer, tool)

        async def slowed(self, *args, _original=original, _delay=delay, **kwargs):
            time.sleep(_delay)
            return await _original(self, *args, **kwargs)

        monkeypatch.setattr(LorekeeperMCPServer, tool, slowed)

    with _admin(store, None, None) as client:
        bodies = {
            tool: client.get(f"/api/search/{path}?q=order").json()
            for tool, path in [("search_components", "components"),
                               ("search_spaces", "spaces"), ("search_docs", "docs")]
        }

    for tool, body in bodies.items():
        assert body["tool"] == tool
        assert isinstance(body["duration_s"], float) and body["duration_s"] >= 0.0
        assert "result" in body
    assert bodies["search_components"]["duration_s"] >= 0.05


def _scoped_store(monkeypatch) -> Any:
    """A real `S3Storage` over the in-process fake S3 - the store whose object
    cache serves only inside a request scope."""
    import boto3

    from lorekeeper.storage.s3_storage import S3Storage
    from tests.unit.test_read_cache import _FakeS3, _kb

    fake = _FakeS3()
    monkeypatch.setattr(boto3, "client", lambda *a, **k: fake)
    storage = S3Storage(bucket_name="kb")
    storage.write_knowledge_base(_kb())
    return storage, fake


def test_an_admin_search_runs_inside_a_request_scope_off_the_event_loop(monkeypatch):
    """The admin search takes the agents' path - `dispatch_tool` on a
    worker thread - so every read happens inside a request scope, and a repeated
    search is served from the validated object cache instead of re-reading cold."""
    from lorekeeper.storage.s3_storage import _READ_SCOPE

    storage, fake = _scoped_store(monkeypatch)
    seen: List[Any] = []
    read = storage.read_knowledge_base

    def recording(space_id: str) -> Any:
        seen.append((_READ_SCOPE.get() is not None, threading.current_thread() is threading.main_thread()))
        return read(space_id)

    monkeypatch.setattr(storage, "read_knowledge_base", recording)
    reader = AdminReader(storage, config=LorekeeperConfig(s3_vector_bucket=None))
    with TestClient(build_admin_app(reader)) as client:
        first = client.get("/api/search/components?q=list").json()
        fake.gets.clear()
        hits_before = storage.cache.hits
        second = client.get("/api/search/components?q=list").json()

    assert first["result"]["results"][0]["id"] == "orders@main::orders.routes.list"
    assert second["result"] == first["result"]
    assert seen and all(scoped for scoped, _ in seen), "a search read ran outside a request scope"
    assert not any(on_main for _, on_main in seen)
    assert "spaces/orders@main/knowledge_base.json" not in fake.gets
    assert storage.cache.hits > hits_before


def test_the_admin_s3_store_takes_the_mcp_servers_cache_settings(monkeypatch):
    """Same `kb_cache_bytes` / `kb_list_reuse_seconds` as `lorekeeper serve`,
    and the admin's own read window."""
    import lorekeeper.storage.s3_storage as s3_storage

    built: List[Any] = []
    original = s3_storage.S3Storage

    class Recording(original):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any):
            super().__init__(*args, **kwargs)
            built.append(self)

    monkeypatch.setattr(s3_storage, "S3Storage", Recording)
    monkeypatch.setattr("boto3.client", lambda *a, **k: object())
    config = LorekeeperConfig(s3_kb_bucket="kb", aws_region="us-east-1", s3_vector_bucket=None,
        local_kb_dir=None, kb_cache_bytes=12345, kb_list_reuse_seconds=7.5)
    build_app_from_config(config=config)

    (store,) = built
    assert store.cache is not None and store.cache.max_bytes == 12345
    assert store.list_reuse_seconds == 7.5
    assert store.max_concurrent_reads == DEFAULT_READ_AHEAD * 2


def test_a_tool_error_carries_its_code_status_and_duration(client: TestClient):
    """An unknown space is the tool's `unknown_space`, on a 404 - never an empty
    list - and the failed call is still timed."""
    response = client.get("/api/search/components?q=x&space_id=nope")
    assert response.status_code == 404
    body = response.json()
    assert body["tool"] == "search_components"
    assert body["error"]["code"] == "unknown_space"
    assert isinstance(body["duration_s"], float)


def test_the_search_ui_renders_each_tool_result_with_its_timing(client: TestClient):
    """No merge and no "found by both" label; one endpoint per tool; the
    line under the box names each tool's count and time."""
    page = client.get("/").text
    assert "mergeHits" not in page
    assert "found by both" not in page
    for path in ["/api/search/components", "/api/search/spaces", "/api/search/docs"]:
        assert f'"{path}"' in page, path
    assert '"/api/search?q=' not in page and "/api/search/semantic" not in page
    assert "toolTiming(tool.label, envelopes[tool.key])" in page
    assert "`${label} ${toolRows(envelope).length} in ${seconds}`" in page


def test_one_file_holds_the_mark_and_carries_both_states(client: TestClient):
    """One copy of the geometry, referenced by the header and the favicon."""
    page = client.get("/").text
    assert '<img class="mark" src="/static/logo.svg"' in page
    assert '<link rel="icon" type="image/svg+xml" href="/static/logo.svg">' in page
    # The geometry must not be inlined anywhere: that is how the two copies drifted.
    assert "104.45" not in page, "the mark's geometry is duplicated into the page"

    logo = client.get("/static/logo.svg")
    assert logo.status_code == 200
    svg = logo.text
    # Sanitised fallback: light ink, which is why the README supplies a dark plate.
    assert 'id="edges" fill="none" stroke="#FFFFFF"' in svg
    assert 'id="nodes" fill="#FFFFFF"' in svg
    # No plate in the file - that treatment belongs to the README markup.
    assert "<rect" not in svg
    # With CSS: follows the OS.
    assert "@media (prefers-color-scheme: dark)" in svg
