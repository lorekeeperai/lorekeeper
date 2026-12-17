"""
The MCP tool surface, exercised over the real protocol.

Every test here goes through a real ``mcp`` client talking JSON-RPC over stdio to
``lorekeeper serve`` in a subprocess. That is deliberate: earlier tools were
validated against *methods* while the protocol did not exist, so a test that calls
``LorekeeperMCPServer`` directly proves nothing about whether an agent can reach
it. The fixture store is a ``LocalStorage`` tree mirroring the S3 keyspace, wired
so a single call chain crosses a repo boundary via a CALLS_REMOTE edge.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import anyio
import pytest

from lorekeeper.mcp_server.server import MCP_TOOLS, TOOL_METHODS, TOOL_NAMES
from lorekeeper.models.schema import (Component,
    CrossRepoEdge,
    CrossRepoEdges,
    HttpMatch,
    IngestionStatus,
    KnowledgeBase,
)
from lorekeeper.storage.local_storage import LocalStorage

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]

# The fixture graph. Two spaces joined by one CALLS_REMOTE edge, so a single
# chain (get_bids -> ... -> load_bids) crosses the repo boundary:
#
#   web-api::api.handlers.get_bids  (route)
#     -> web-api::api.handlers.fetch_bids
#       -> web-api::api.client.call_bid_service
#         =CALLS_REMOTE=> bid-service::bids.routes.list_bids  (route)
#           -> bid-service::bids.store.load_bids
WEB_ROUTE = "web-api::api.handlers.get_bids"
WEB_FETCH = "web-api::api.handlers.fetch_bids"
WEB_CLIENT = "web-api::api.client.call_bid_service"
BID_ROUTE = "bid-service::bids.routes.list_bids"
BID_STORE = "bid-service::bids.store.load_bids"


def _component(component_id: str, ctype: str, file_path: str, line: int, doc: str
) -> Component:
    space_id, qualified_name = component_id.split("::", 1)
    return Component(id=component_id,
        type=ctype,
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        file_path=file_path,
        start_line=line,
        end_line=line + 5,
        signature=f"def {qualified_name.rsplit('.', 1)[-1]}()",
        docstring=doc,
        language="python",
        space_id=space_id,
    )


@pytest.fixture(scope="module")
def kb_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A LocalStorage tree in the production layout, ready for `serve --local-dir`."""
    root = tmp_path_factory.mktemp("lorekeeper-kb")
    store = LocalStorage(root)

    store.write_knowledge_base(KnowledgeBase(space_id="web-api",
        repo_url="https://example.com/web-api.git",
        commit_sha="a" * 40,
        components=[
            _component(WEB_ROUTE, "route", "api/handlers.py", 10, "GET /api/bids"),
            _component(WEB_FETCH, "function", "api/handlers.py", 30, "Fetch bids"),
            _component(WEB_CLIENT, "function", "api/client.py", 5, "Call the bid service"),
        ],
        call_graph={WEB_ROUTE: [WEB_FETCH], WEB_FETCH: [WEB_CLIENT]},
    ))
    store.write_knowledge_base(KnowledgeBase(space_id="bid-service",
        repo_url="https://example.com/bid-service.git",
        commit_sha="b" * 40,
        components=[
            _component(BID_ROUTE, "route", "bids/routes.py", 12, "GET /bids"),
            _component(BID_STORE, "function", "bids/store.py", 8, "Load bids from store"),
        ],
        call_graph={BID_ROUTE: [BID_STORE]},
    ))
    # Edges are a per-space shard and the writer refuses an unowned
    # document, so the shard must name the space whose outbound calls it holds -
    # here web-api, the caller's side of the edge.
    store.write_cross_repo_edges(CrossRepoEdges(space_id="web-api", edges=[
        CrossRepoEdge(from_id=WEB_CLIENT,
            to_id=BID_ROUTE,
            edge_type="CALLS_REMOTE",
            match=HttpMatch(service="bid-service", method="GET", path="/bids"),
            confidence=0.9,
            source="heuristic",
            evidence="GET http://bid-service/bids",
        )
    ]))
    for space_id, url in (("web-api", "https://example.com/web-api.git"),
        ("bid-service", "https://example.com/bid-service.git"),
    ):
        store.write_status(IngestionStatus(space_id=space_id,
            repo_url=url,
            last_commit_sha="a" * 40,
            last_ingested_at=datetime.now(timezone.utc),
            status="completed",
            stats={"components": 3},
        ))
    return root


@asynccontextmanager
async def mcp_session(kb_dir: Path, cwd: Optional[Path] = None):
    """A live MCP session against `lorekeeper serve` in a subprocess."""
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    env = dict(os.environ)
    # The editable install points at the primary checkout; make sure the server
    # subprocess imports the code under test.
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("LOREKEEPER_S3_KB_BUCKET", None)

    params = StdioServerParameters(command=sys.executable,
        args=["-m", "lorekeeper.cli", "serve", "--local-dir", str(kb_dir)],
        env=env,
        cwd=str(cwd or REPO_ROOT),
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


def call_tool_raw(kb_dir: Path, name: str, arguments: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Call one tool over the protocol, returning isError and the raw text."""
    result: Dict[str, Any] = {}

    async def run() -> None:
        async with mcp_session(kb_dir) as session:
            res = await session.call_tool(name, arguments or {})
            result["is_error"] = bool(res.is_error)
            result["text"] = res.content[0].text if res.content else ""

    anyio.run(run)
    return result


def call_tool_json(kb_dir: Path, name: str, arguments: Optional[Dict[str, Any]] = None
) -> Any:
    """Call one tool over the protocol and return its decoded payload."""
    result = call_tool_raw(kb_dir, name, arguments)
    assert result["is_error"] is False, f"{name} returned an error: {result['text']}"
    return json.loads(result["text"])


# --- handshake --------------------------------------------------------------


def test_agent_connects_and_lists_exactly_the_advertised_tools(kb_dir: Path) -> None:
    """A real MCP client completes the handshake and sees the advertised surface."""
    listed: Dict[str, Any] = {}

    async def run() -> None:
        async with mcp_session(kb_dir) as session:
            listed["server"] = session.server_info.name
            tools = await session.list_tools()
            listed["names"] = [tool.name for tool in tools.tools]
            listed["schemas"] = {tool.name: tool.input_schema for tool in tools.tools}

    anyio.run(run)

    assert listed["server"] == "lorekeeper"
    assert sorted(listed["names"]) == sorted(TOOL_NAMES)
    # Each tool arrived with a usable JSON Schema, not an empty placeholder.
    for name, schema in listed["schemas"].items():
        assert schema.get("type") == "object", name


def test_server_starts_when_the_working_directory_holds_an_unrelated_dotenv(kb_dir: Path, tmp_path: Path
) -> None:
    """A `.env` the served repo happens to ship must not stop the server starting.

    `env_file` resolves against the process CWD and the dotenv source does not
    apply `env_prefix`, so foreign keys reached validation, `build_backend` raised,
    and the client saw a dead process rather than a tool surface. Run from such a
    directory for real - the CWD is the whole defect, so a mock cannot show it.
    """
    (tmp_path / ".env").write_text("IMG_REPO=codewisdom\nIMG_TAG=0.2.0\n")
    listed: List[str] = []

    async def run() -> None:
        async with mcp_session(kb_dir, cwd=tmp_path) as session:
            tools = await session.list_tools()
            listed.extend(tool.name for tool in tools.tools)

    anyio.run(run)

    assert sorted(listed) == sorted(TOOL_NAMES)


def test_server_stays_alive_across_calls_and_exits_when_transport_closes(kb_dir: Path,
) -> None:
    """One process answers many calls; closing the transport ends it (no hang)."""
    seen: List[str] = []

    async def run() -> None:
        with anyio.fail_after(90):
            async with mcp_session(kb_dir) as session:
                for _ in range(3):
                    res = await session.call_tool("list_repositories", {})
                    assert res.is_error is False
                    seen.append(res.content[0].text)
                # Still serving after several round trips.
                tools = await session.list_tools()
                assert len(tools.tools) == len(TOOL_NAMES)

    anyio.run(run)

    assert len(seen) == 3


# --- one test per advertised tool -------------------------------------------


def test_tool_search_code(kb_dir: Path) -> None:
    payload = call_tool_json(kb_dir, "search_code", {"query": "bids", "limit": 10})
    results = payload["results"]
    assert isinstance(results, list) and results
    assert {WEB_ROUTE, BID_ROUTE} <= {item["id"] for item in results}
    # Both spaces were searched, and the tool says so.
    assert payload["coverage"]["spaces_searched"] == ["bid-service", "web-api"]


def test_tool_search_code_filters_on_route_type(kb_dir: Path) -> None:
    """`route` is a legal Component.type, so the enum must accept it."""
    payload = call_tool_json(kb_dir, "search_code", {"query": "bids", "component_type": "route"}
    )
    results = payload["results"]
    assert results
    assert {item["type"] for item in results} == {"route"}


def test_tool_get_component(kb_dir: Path) -> None:
    payload = call_tool_json(kb_dir, "get_component", {"component_id": WEB_FETCH})
    assert payload["id"] == WEB_FETCH
    assert payload["qualified_name"] == "api.handlers.fetch_bids"
    assert "api.handlers.get_bids" in [c["qualified_name"] for c in payload["callers"]]
    assert "api.client.call_bid_service" in [
        c["qualified_name"] for c in payload["callees"]
    ]


def test_tool_trace_dependencies_downstream(kb_dir: Path) -> None:
    """Regression for server.py:307 - used to call the non-existent get_call_tree."""
    payload = call_tool_json(kb_dir, "trace_dependencies", {"component_ids": [WEB_ROUTE], "max_depth": 5}
    )
    assert "error" not in payload
    assert payload["root"] == WEB_ROUTE
    assert payload["direction"] == "downstream"

    # The nested tree must actually nest, and cross the repo boundary.
    tree = payload["tree"]
    assert tree["id"] == WEB_ROUTE
    ids_by_depth: Dict[int, List[str]] = {}

    def walk(node: Dict[str, Any]) -> None:
        ids_by_depth.setdefault(node["depth"], []).append(node["id"])
        for child in node["children"]:
            walk(child)

    walk(tree)
    assert ids_by_depth[1] == [WEB_FETCH]
    assert ids_by_depth[2] == [WEB_CLIENT]
    assert ids_by_depth[3] == [BID_ROUTE], "CALLS_REMOTE hop is not traversable"
    assert ids_by_depth[4] == [BID_STORE]


def test_tool_trace_dependencies_upstream(kb_dir: Path) -> None:
    """Regression for server.py:309 - used to call the non-existent get_caller_tree."""
    payload = call_tool_json(kb_dir,
        "trace_dependencies",
        {"component_ids": [BID_STORE], "direction": "upstream", "max_depth": 5},
    )
    assert "error" not in payload
    assert payload["direction"] == "upstream"
    assert payload["tree"]["id"] == BID_STORE
    assert payload["tree"]["children"][0]["id"] == BID_ROUTE


def test_tool_find_call_chain(kb_dir: Path) -> None:
    """Regression for server.py:355 - find_path did not exist, and find_paths
    returns List[List[str]], so a bare rename would have iterated a list of lists."""
    payload = call_tool_json(kb_dir,
        "find_call_chain",
        {"from_component_id": WEB_ROUTE, "to_component_id": BID_STORE},
    )
    assert payload == [
        "api.handlers.get_bids",
        "api.handlers.fetch_bids",
        "api.client.call_bid_service",
        "bids.routes.list_bids",
        "bids.store.load_bids",
    ]


def test_tool_list_repositories(kb_dir: Path) -> None:
    payload = call_tool_json(kb_dir, "list_repositories", {})
    assert {space["space_id"] for space in payload} == {"web-api", "bid-service"}
    assert all(space["repo_url"] for space in payload)


def test_tool_get_file_components(kb_dir: Path) -> None:
    payload = call_tool_json(kb_dir, "get_file_components", {"file_path": "api/handlers.py"}
    )
    assert [item["id"] for item in payload] == [WEB_ROUTE, WEB_FETCH]


def test_unknown_tool_is_an_error_not_a_crash(kb_dir: Path) -> None:
    """A bad tool name must surface as isError, leaving the session usable."""
    outcome: Dict[str, Any] = {}

    async def run() -> None:
        async with mcp_session(kb_dir) as session:
            res = await session.call_tool("no_such_tool", {})
            outcome["is_error"] = bool(res.is_error)
            outcome["text"] = res.content[0].text if res.content else ""
            # Session survived the bad call.
            follow_up = await session.call_tool("list_repositories", {})
            outcome["recovered"] = follow_up.is_error is False

    anyio.run(run)
    assert outcome["is_error"] is True
    assert "no_such_tool" in outcome["text"]
    assert outcome["recovered"] is True


# --- the query path over the wire -------------------------------------------
#
# These go over the protocol on purpose. Four query-path defects survived because
# every prior check was at method level: provenance was produced by the linker,
# asserted on the linker's output, and then thrown away one call later on its way
# to the agent. What matters is what arrives on the wire.
#
# Fixture: three loaded spaces plus one that is *not* loaded, so a caller in an
# unloaded space is reachable (that is the lazy-read normal case).
#
#   gw::gateway.handlers.serve (route)
#     -AST-> gw::gateway.handlers.fetch
#       -AST-> gw::gateway.client.call_out
#         =CALLS_REMOTE 0.9 (service+path matched)=> orders::orders.routes.list_orders
#         =CALLS_REMOTE 0.55 (path only, service unresolved)=> reports::reports.routes.list_reports
#   orders::orders.routes.list_orders -AST-> orders.store.load -AST-> orders.store.query
#   ghost-service::ghost.client.call_orders  =CALLS_REMOTE 0.7=>  orders::orders.routes.list_orders
#     (ghost-service has no spaces/ dir at all, so it is never loaded)

GW_ROUTE = "gw::gateway.handlers.serve"
GW_FETCH = "gw::gateway.handlers.fetch"
GW_CLIENT = "gw::gateway.client.call_out"
ORDERS_ROUTE = "orders::orders.routes.list_orders"
ORDERS_LOAD = "orders::orders.store.load"
ORDERS_QUERY = "orders::orders.store.query"
REPORTS_ROUTE = "reports::reports.routes.list_reports"
GHOST_CALLER = "ghost-service::ghost.client.call_orders"


@pytest.fixture(scope="module")
def honesty_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A store mixing AST edges, a strong guess, a weak guess and an unloaded space."""
    root = tmp_path_factory.mktemp("lorekeeper-honesty")
    store = LocalStorage(root)

    store.write_knowledge_base(KnowledgeBase(space_id="gw",
        repo_url="https://example.com/gw.git",
        commit_sha="c" * 40,
        components=[
            _component(GW_ROUTE, "route", "gateway/handlers.py", 10, "GET /orders"),
            _component(GW_FETCH, "function", "gateway/handlers.py", 40, "Fetch orders"),
            _component(GW_CLIENT, "function", "gateway/client.py", 5, "Outbound call"),
        ],
        call_graph={GW_ROUTE: [GW_FETCH], GW_FETCH: [GW_CLIENT]},
    ))
    store.write_knowledge_base(KnowledgeBase(space_id="orders",
        repo_url="https://example.com/orders.git",
        commit_sha="d" * 40,
        components=[
            _component(ORDERS_ROUTE, "route", "orders/routes.py", 12, "GET /orders"),
            _component(ORDERS_LOAD, "function", "orders/store.py", 8, "Load orders"),
            _component(ORDERS_QUERY, "function", "orders/store.py", 30, "Query rows"),
        ],
        call_graph={ORDERS_ROUTE: [ORDERS_LOAD], ORDERS_LOAD: [ORDERS_QUERY]},
    ))
    store.write_knowledge_base(KnowledgeBase(space_id="reports",
        repo_url="https://example.com/reports.git",
        commit_sha="e" * 40,
        components=[
            _component(REPORTS_ROUTE, "route", "reports/routes.py", 7, "GET /reports"),
        ],
    ))
    # Per-space shard, so the document must name its owning space ("gw",
    # the caller's side). The ghost-caller edge below is deliberately kept in this
    # shard: an endpoint in an unloaded space must be reported as an
    # unresolved placeholder rather than dropped or raised, and a shard is the only
    # place such an edge can reach the graph without inbound/ fragments.
    store.write_cross_repo_edges(CrossRepoEdges(space_id="gw", edges=[
        CrossRepoEdge(from_id=GW_CLIENT, to_id=ORDERS_ROUTE, edge_type="CALLS_REMOTE",
            match=HttpMatch(service="orders", method="GET", path="/orders"),
            confidence=0.9, source="heuristic",
            evidence="GET http://orders/orders (service identity + path matched)",
        ),
        CrossRepoEdge(from_id=GW_CLIENT, to_id=REPORTS_ROUTE, edge_type="CALLS_REMOTE",
            match=HttpMatch(service="reports", method="GET", path="/reports"),
            confidence=0.55, source="heuristic",
            evidence="path-only match; service identity unresolved",
        ),
        # Caller lives in a space that is never loaded (no spaces/ghost-service dir).
        CrossRepoEdge(from_id=GHOST_CALLER, to_id=ORDERS_ROUTE, edge_type="CALLS_REMOTE",
            match=HttpMatch(service="orders", method="GET", path="/orders"),
            confidence=0.7, source="heuristic", evidence="GET http://orders/orders",
        ),
    ]))
    for space_id in ("gw", "orders", "reports"):
        store.write_status(IngestionStatus(space_id=space_id,
            repo_url=f"https://example.com/{space_id}.git",
            last_commit_sha="c" * 40,
            last_ingested_at=datetime.now(timezone.utc),
            status="completed",
            stats={"components": 3},
        ))
    return root


# (a) provenance survives the trip to the agent


def test_get_component_labels_ast_calls_apart_from_heuristic_guesses(honesty_dir: Path,
) -> None:
    """One response must separate a proven call site from two guesses.

    A path-only match is "scored distinctly below any service-matched edge, so a
    guess is visibly a guess", and an agent must be able to tell a proven AST
    fact from an inference. Folding CrossRepoEdges into the untyped call graph as
    bare callee strings destroyed both.
    """
    payload = call_tool_json(honesty_dir, "get_component", {"component_id": GW_CLIENT}
    )

    # The inbound edge is an in-process call: proven, full confidence.
    callers = {c["id"]: c for c in payload["callers"]}
    assert callers[GW_FETCH]["source"] == "ast"
    assert callers[GW_FETCH]["edge_type"] == "CALLS"
    assert callers[GW_FETCH]["confidence"] == 1.0

    callees = {c["id"]: c for c in payload["callees"]}
    assert set(callees) == {ORDERS_ROUTE, REPORTS_ROUTE}

    # Both outbound edges are cross-service inferences, not AST facts.
    for ref in callees.values():
        assert ref["edge_type"] == "CALLS_REMOTE"
        assert ref["source"] == "heuristic"
        assert ref["evidence"]

    # And the path-only guess scores distinctly below the service-matched edge,
    # which in turn scores below the AST call.
    assert callees[REPORTS_ROUTE]["confidence"] == 0.55
    assert callees[ORDERS_ROUTE]["confidence"] == 0.9
    assert (callees[REPORTS_ROUTE]["confidence"]
        < callees[ORDERS_ROUTE]["confidence"]
        < callers[GW_FETCH]["confidence"]
    )
    assert "service identity unresolved" in callees[REPORTS_ROUTE]["evidence"]


def test_trace_dependencies_labels_every_edge_it_crosses(honesty_dir: Path) -> None:
    """Traversal output carries provenance too, not just get_component."""
    payload = call_tool_json(honesty_dir,
        "trace_dependencies",
        {"component_ids": [GW_ROUTE], "max_depth": 5},
    )

    edges_by_node: Dict[str, Optional[Dict[str, Any]]] = {}

    def walk(node: Dict[str, Any]) -> None:
        edges_by_node[node["id"]] = node["edge"]
        for child in node["children"]:
            walk(child)

    walk(payload["tree"])

    # The root was not reached by an edge.
    assert edges_by_node[GW_ROUTE] is None
    # In-process hops are AST facts...
    assert edges_by_node[GW_FETCH]["source"] == "ast"
    assert edges_by_node[ORDERS_LOAD]["source"] == "ast"
    # ...and the repo-crossing hops are visibly guesses, with their own scores.
    assert edges_by_node[ORDERS_ROUTE] == {
        "edge_type": "CALLS_REMOTE",
        "source": "heuristic",
        "confidence": 0.9,
        "evidence": "GET http://orders/orders (service identity + path matched)",
    }
    assert edges_by_node[REPORTS_ROUTE]["confidence"] == 0.55


# (b) a walk that was cut short says so


def test_trace_dependencies_reports_max_depth_truncation(honesty_dir: Path) -> None:
    """max_depth cut the walk short, so `truncated` must be true on the wire.

    Without it, "one callee" at depth 1 is indistinguishable from "only one callee
    exists" - the exact under-report that makes "what breaks if I change this?"
    unanswerable.
    """
    shallow = call_tool_json(honesty_dir,
        "trace_dependencies",
        {"component_ids": [GW_ROUTE], "max_depth": 1},
    )
    assert shallow["truncated"] is True
    assert shallow["limits_hit"] == ["max_depth"]
    assert shallow["complete"] is False
    assert shallow["node_count"] == 2  # root + one level

    # The same query with room to finish reports itself complete.
    full = call_tool_json(honesty_dir,
        "trace_dependencies",
        {"component_ids": [GW_ROUTE], "max_depth": 10},
    )
    assert full["truncated"] is False
    assert full["limits_hit"] == []
    assert full["complete"] is True
    # Whole reachable set: route, fetch, client, both remote routes, load, query.
    assert full["node_count"] == 7


def test_traversal_reports_endpoints_in_unloaded_spaces(honesty_dir: Path) -> None:
    """An upstream walk stopping at a repo boundary reports the endpoint it can't open.

    The edge used to be appended while the node was never visited, so `edges`
    referenced an ID absent from `visited_nodes` and the boundary was invisible.
    """
    payload = call_tool_json(honesty_dir,
        "trace_dependencies",
        {"component_ids": [ORDERS_LOAD], "direction": "upstream", "max_depth": 5},
    )

    unresolved = {e["id"]: e for e in payload["unresolved_endpoints"]}
    assert GHOST_CALLER in unresolved
    ghost = unresolved[GHOST_CALLER]
    assert ghost["resolved"] is False
    assert ghost["space_id"] == "ghost-service"  # recovered from the namespaced ID
    assert ghost["confidence"] == 0.7
    assert payload["complete"] is False

    # It is also present in the tree as an unopenable leaf, not pruned away.
    placeholders = []

    def walk(node: Dict[str, Any]) -> None:
        if not node["resolved"]:
            placeholders.append(node)
        for child in node["children"]:
            walk(child)

    walk(payload["tree"])
    assert [p["id"] for p in placeholders] == [GHOST_CALLER]
    assert placeholders[0]["children"] == []


# (c) an unloaded caller degrades, it does not crash


def test_get_component_survives_a_caller_in_an_unloaded_space(honesty_dir: Path,
) -> None:
    """The clause lazy reads depend on: unguarded `components[c]` used to KeyError.

    Eager loading hid this; under lazy reads a caller in an unloaded space is the
    normal case. The answer must degrade (a typed placeholder) rather than fail.
    """
    result = call_tool_raw(honesty_dir, "get_component", {"component_id": ORDERS_ROUTE}
    )
    assert result["is_error"] is False, f"crashed instead of degrading: {result['text']}"
    payload = json.loads(result["text"])

    callers = {c["id"]: c for c in payload["callers"]}
    assert {GW_CLIENT, GHOST_CALLER} <= set(callers)

    # The loaded caller is fully described...
    assert callers[GW_CLIENT]["resolved"] is True
    assert callers[GW_CLIENT]["qualified_name"] == "gateway.client.call_out"

    # ...and the unloaded one is present, typed, and honest about what is missing.
    ghost = callers[GHOST_CALLER]
    assert ghost["resolved"] is False
    assert ghost["qualified_name"] is None
    assert ghost["space_id"] == "ghost-service"
    assert ghost["edge_type"] == "CALLS_REMOTE"
    assert payload["unresolved_callers"] == [GHOST_CALLER]


# (d) an unknown space_id is an error, not an empty answer


def test_unknown_space_id_is_an_error_not_an_empty_result(honesty_dir: Path) -> None:
    """`[]` for a typo'd space reads as "this code does not exist"."""
    result = call_tool_raw(honesty_dir, "search_code", {"query": "orders", "space_ids": ["odrers"]}
    )
    assert result["is_error"] is True
    body = json.loads(result["text"])
    assert body["error"]["code"] == "unknown_space"
    assert body["error"]["unknown_space_ids"] == ["odrers"]
    assert sorted(body["error"]["known_space_ids"]) == ["gw", "orders", "reports"]


def test_all_tools_share_one_error_shape(honesty_dir: Path) -> None:
    """Every refusal is `{"error": {"code", "message"}}` with isError set."""
    cases = [
        ("search_code", {"query": "x", "space_ids": ["nope"]}, "unknown_space"),
        ("get_component", {"component_id": "nope::nope"}, "unknown_component"),
        ("trace_dependencies", {"component_ids": ["nope::nope"]}, "unknown_component"),
        ("trace_dependencies",
            {"component_ids": [ORDERS_ROUTE], "direction": "sideways"},
            "invalid_argument",
        ),
        ("find_call_chain",
            {"from_component_id": "nope::nope", "to_component_id": ORDERS_ROUTE},
            "unknown_component",
        ),
        ("get_file_components", {"file_path": "x.py", "space_id": "nope"}, "unknown_space"),
    ]
    for name, arguments, expected_code in cases:
        result = call_tool_raw(honesty_dir, name, arguments)
        assert result["is_error"] is True, f"{name} did not report an error"
        body = json.loads(result["text"])
        assert body["error"]["code"] == expected_code, name
        assert body["error"]["message"], name


# (e) partial vector coverage is reported


def test_search_reports_which_spaces_were_searched_how(honesty_dir: Path) -> None:
    """No space here has vectors, so every space is substring-only - and says so."""
    payload = call_tool_json(honesty_dir, "search_code", {"query": "orders"})

    coverage = payload["coverage"]
    assert coverage["spaces_requested"] == ["gw", "orders", "reports"]
    assert coverage["spaces_semantic"] == []
    assert coverage["spaces_substring_only"] == ["gw", "orders", "reports"]
    assert coverage["complete_semantic_coverage"] is False
    assert coverage["total_matches"] == len(payload["results"])


def test_search_reports_the_cap_it_applied(honesty_dir: Path) -> None:
    """A capped result set is flagged, with the true match count alongside."""
    payload = call_tool_json(honesty_dir, "search_code", {"query": "orders", "limit": 1}
    )
    assert len(payload["results"]) == 1
    assert payload["coverage"]["truncated"] is True
    assert payload["coverage"]["total_matches"] > 1


# --- what an agent can see about how much was read ---------------------------


def test_a_trace_reports_the_repos_it_actually_opened(honesty_dir: Path) -> None:
    """The read set is part of the answer, on the wire.

    Under request-scoped lazy reads an agent can no longer assume the whole corpus
    was consulted, so the tool says which repos were. Here the walk starts in gw and
    crosses into orders and reports because edges lead there; a walk with no
    outbound edge stays in one repo.
    """
    payload = call_tool_json(honesty_dir,
        "trace_dependencies",
        {"component_ids": [GW_FETCH], "max_depth": 3},
    )

    assert sorted(payload["spaces_read"]) == ["gw", "orders", "reports"]
    assert payload["space_reads"] == 3

    single = call_tool_json(honesty_dir,
        "trace_dependencies",
        {"component_ids": [ORDERS_LOAD], "max_depth": 3},
    )
    assert single["spaces_read"] == ["orders"]


# --- surface invariants (no subprocess needed) ------------------------------


def test_tool_schemas_are_valid_mcp_tools() -> None:
    """MCP_TOOLS must validate as mcp.types.Tool - i.e. carry `inputSchema`."""
    from mcp import types

    for tool in MCP_TOOLS:
        assert "inputSchema" in tool, f"{tool['name']} uses the wrong schema key"
        assert types.Tool.model_validate(tool).name == tool["name"]


def test_every_advertised_tool_dispatches_to_a_real_method() -> None:
    """The advertised name is the contract; each must bind to an existing method."""
    from lorekeeper.mcp_server.server import LorekeeperMCPServer

    assert sorted(TOOL_METHODS) == sorted(TOOL_NAMES)
    for name, method in TOOL_METHODS.items():
        assert callable(getattr(LorekeeperMCPServer, method, None)), name


# --- routes are addressable nodes, over the protocol --------------------------

# A fixture built the way the pipeline builds one: the route is a
# Component(type="route") whose qualified_name is its HTTP contract, HANDLED_BY
# carries route -> handler, and the CALLS_REMOTE edge targets the ROUTE.
BASIC_ROUTE_PATH = "/api/v1/basicservice/basic/travel"
BASIC_ROUTE = f"ts-basic-service::route:POST:{BASIC_ROUTE_PATH}"
BASIC_HANDLER = "ts-basic-service::fdse.microservice.controller.BasicController.queryForTravel#2:b55aef"
PRESERVE_CALLER = "ts-preserve-service::preserve.service.PreserveServiceImpl.preserve#3:9f10ab"


@pytest.fixture(scope="module")
def route_kb_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two spaces joined by CALLS_REMOTE into a route node."""
    root = tmp_path_factory.mktemp("lorekeeper-routes")
    store = LocalStorage(root)

    route = Component(id=BASIC_ROUTE,
        type="route",
        name=f"POST {BASIC_ROUTE_PATH}",
        qualified_name=f"route:POST:{BASIC_ROUTE_PATH}",
        file_path="src/main/java/fdse/microservice/controller/BasicController.java",
        start_line=36,
        end_line=36,
        language="java",
        space_id="ts-basic-service",
        framework="spring",
    )
    handler = _component(BASIC_HANDLER.split("#")[0], "method",
        "src/main/java/fdse/microservice/controller/BasicController.java", 36,
        "Query travel details",
    )
    handler.id = BASIC_HANDLER
    store.write_knowledge_base(KnowledgeBase(space_id="ts-basic-service",
        repo_url="https://example.com/ts-basic-service.git",
        commit_sha="c" * 40,
        components=[route, handler],
        handled_by={BASIC_ROUTE: [BASIC_HANDLER]},
    ))

    caller = _component(PRESERVE_CALLER.split("#")[0], "method",
        "src/main/java/preserve/service/PreserveServiceImpl.java", 129,
        "Preserve a ticket",
    )
    caller.id = PRESERVE_CALLER
    store.write_knowledge_base(KnowledgeBase(space_id="ts-preserve-service",
        repo_url="https://example.com/ts-preserve-service.git",
        commit_sha="d" * 40,
        components=[caller],
    ))
    store.write_cross_repo_edges(CrossRepoEdges(space_id="ts-preserve-service",
        edges=[CrossRepoEdge(from_id=PRESERVE_CALLER,
            to_id=BASIC_ROUTE,
            edge_type="CALLS_REMOTE",
            match=HttpMatch(service="ts-basic-service", method="POST", path=BASIC_ROUTE_PATH
            ),
            confidence=1.0,
            source="heuristic",
            evidence=f"POST http://ts-basic-service{BASIC_ROUTE_PATH} -> {BASIC_ROUTE_PATH}",
        )],
    ))
    return root


def test_an_agent_can_ask_what_handles_an_http_endpoint(route_kb_dir: Path) -> None:
    """"What handles `POST /api/v1/basicservice/basic/travel`?" - over the wire.

    This is the entry point for the RCA story and it had no answer before routes were nodes:
    routes were detected and then written to a side file as loose dicts, so nothing
    an agent can call - `search_code`, `get_component` - had ever seen them. The
    agent here has only the endpoint string, which is what a log line or an incident
    report actually gives it.
    """
    payload = call_tool_json(route_kb_dir, "search_code", {"query": f"POST {BASIC_ROUTE_PATH}", "limit": 5}
    )
    hits = [r for r in payload["results"] if r["type"] == "route"]
    assert hits, payload["results"]
    assert hits[0]["id"] == BASIC_ROUTE
    assert hits[0]["framework"] == "spring"

    # And from the node, the handler is exactly one HANDLED_BY hop away.
    detail = call_tool_json(route_kb_dir, "get_component", {"component_id": BASIC_ROUTE}
    )
    assert detail["type"] == "route"
    assert detail["framework"] == "spring"
    handled = [c for c in detail["callees"] if c["edge_type"] == "HANDLED_BY"]
    assert [c["id"] for c in handled] == [BASIC_HANDLER]
    # Labelled distinctly from a call: nothing in the service invokes its own
    # handler, the framework does.
    assert handled[0]["source"] == "ast"


def test_a_cross_repo_traversal_lands_on_the_route_not_the_handler(route_kb_dir: Path,
) -> None:
    """CALLS_REMOTE targets the route; the handler is reached through HANDLED_BY.

    The point of retargeting: the caller depends on the *contract*, so
    renaming `queryForTravel` must not move or break this edge. The two-hop shape is
    what keeps the handler reachable anyway.
    """
    payload = call_tool_json(route_kb_dir,
        "trace_dependencies",
        {"component_ids": [PRESERVE_CALLER], "direction": "downstream", "max_depth": 3},
    )
    reached = json.dumps(payload)
    assert BASIC_ROUTE in reached
    assert BASIC_HANDLER in reached

    # And read from the route's side: the remote caller is a caller of the ROUTE.
    detail = call_tool_json(route_kb_dir, "get_component", {"component_id": BASIC_ROUTE}
    )
    remote = [c for c in detail["callers"] if c["edge_type"] == "CALLS_REMOTE"]
    assert [c["id"] for c in remote] == [PRESERVE_CALLER]
    assert remote[0]["confidence"] == 1.0


# --- an id missing its disambiguating suffix is a hint, not a dead end --------


def test_get_component_offers_candidates_for_an_id_missing_its_suffix(route_kb_dir: Path,
) -> None:
    """Dropping the `#arity:type-hash` suffix must not cost the call.

    Measured against a real agent: it asked for an id `search_code` had handed it
    verbatim in the same trial, minus the suffix, and got a bare not-found. The
    refusal now names the ids that do exist - and still refuses, because resolving
    a unique prefix and answering as if the requested component had been found
    would present a guess as a fact.
    """
    truncated_id = BASIC_HANDLER.split("#")[0]
    result = call_tool_raw(route_kb_dir, "get_component", {"component_id": truncated_id}
    )

    assert result["is_error"] is True
    body = json.loads(result["text"])
    assert body["error"]["code"] == "unknown_component"
    assert body["error"]["candidates"] == [BASIC_HANDLER]
    # Visible to an agent that reads only the message.
    assert BASIC_HANDLER in body["error"]["message"]
    # Not answered as though the candidate were what was asked for.
    assert "callers" not in body


# --- the blast-radius report is one JSON payload (JSON since 2026-10-30) -----------------


def test_space_blast_radius_with_mentions_arrives_as_one_json_payload(kb_dir: Path) -> None:
    payload = call_tool_json(kb_dir, "space_blast_radius",
        {"space_id": "bid-service", "include_mentions": True})
    # The graph half: web-api calls bid-service's route, named with the seam it hits.
    assert payload["space_id"] == "bid-service" and "spaces" not in payload
    assert "web-api" in payload["affected_spaces"]
    assert any("bids.routes.list_bids" in d["seam"] for d in payload["affected_spaces"]["web-api"]["direct"])
    # The search half, beside it, with the derived term and the repository the exact engine names.
    mentions = payload["mentions"]
    assert mentions["terms"] == ["bid-service"]
    assert [r["space_id"] for r in mentions["repositories"]] == ["bid-service"]
    assert mentions["semantic"]["available"] is False
    # The flagless form is untouched by the new argument's existence.
    bare = call_tool_json(kb_dir, "space_blast_radius", {"space_id": "bid-service"})
    assert bare["space_id"] == "bid-service" and "mentions" not in bare
    assert {k: v for k, v in payload.items() if k != "mentions"} == bare


def test_the_retired_format_argument_is_an_error_on_the_wire(kb_dir: Path) -> None:
    result = call_tool_raw(kb_dir, "space_blast_radius", {"space_id": "bid-service", "format": "markdown"})
    assert result["is_error"] is True, result["text"]
