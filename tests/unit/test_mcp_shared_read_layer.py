"""Every MCP tool reads through the concurrent read layer, traces take
several seeds, and the tool descriptions stand on their own.

The 40-space fixture from `test_lazy_reads` is reused. Byte-identity claims are
pinned against payloads captured from the earlier server on this fixture, so
"unchanged" means the bytes an agent saw before, not merely what this code
happens to produce today.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from pathlib import Path
from typing import List

import pytest

from lorekeeper.mcp_server.server import (MCP_TOOLS, TOOL_NAMES, InvalidArgumentError,
    LorekeeperMCPServer, UnknownComponentError, UnknownSpaceError, dispatch_tool,
)
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import Component, KnowledgeBase, ProseProvenance, SpaceOverview
from lorekeeper.query.lazy_graph import RequestGraph
from lorekeeper.storage.local_storage import LocalStorage
from tests.unit.test_lazy_reads import (CHAIN_FROM, CHAIN_TO, HUB, HUB_CALLERS, QUIET, SPACE_COUNT,
    CountingStore, _build_store,
)

HUB_ROUTE = f"{HUB}::app.handler"
QUIET_ROUTE = f"{QUIET}::app.handler"


class _ConcurrentStore(CountingStore):
    """A counting store that declares how many reads it serves at once, slows each
    knowledge-base read, and records the reads in flight together."""

    def __init__(self, inner: LocalStorage, max_concurrent_reads: int, delay: float = 0.0):
        super().__init__(inner)
        self.max_concurrent_reads = max_concurrent_reads
        self.delay = delay
        self.threads: List[int] = []
        self.in_flight = 0
        self.peak_in_flight = 0
        self._lock = threading.Lock()

    def read_knowledge_base(self, space_id: str):
        with self._lock:
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
            self.threads.append(threading.get_ident())
        try:
            if self.delay:
                time.sleep(self.delay)
            return super().read_knowledge_base(space_id)
        finally:
            with self._lock:
                self.in_flight -= 1


def _server(store) -> LorekeeperMCPServer:
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    if hasattr(store, "reset"):
        store.reset()
    return server


@pytest.fixture
def tree(tmp_path: Path) -> LocalStorage:
    return _build_store(tmp_path)


@pytest.fixture
def server(tree: LocalStorage) -> LorekeeperMCPServer:
    return _server(CountingStore(tree))


# --- 1. scans read concurrently, answer exactly as a serial scan --------------

SEARCHES = [
    ("handler", {}),
    ("service", {"limit": 5}),
    ("logic", {"space_ids": [HUB, QUIET]}),
    ("app", {"component_type": "route", "limit": 7}),
    ("persistence v1", {"limit": 100}),
    ("store", {"limit": 1}),
    ("nomatch", {}),
]


@pytest.mark.parametrize("query, kwargs", SEARCHES)
def test_a_concurrent_search_answers_byte_for_byte_as_a_serial_one(tree, query, kwargs):
    serial = _server(_ConcurrentStore(tree, max_concurrent_reads=1))
    concurrent = _server(_ConcurrentStore(tree, max_concurrent_reads=8))

    expected = asyncio.run(serial.search_components(query, **kwargs))
    actual = asyncio.run(concurrent.search_components(query, **kwargs))

    assert json.dumps(actual) == json.dumps(expected)
    assert actual["coverage"]["space_reads"] == expected["coverage"]["space_reads"]


def test_a_concurrent_search_reads_every_space_once_in_scope_order(tree):
    store = _ConcurrentStore(tree, max_concurrent_reads=8)
    payload = asyncio.run(_server(store).search_components("handler"))

    assert payload["coverage"]["space_reads"] == SPACE_COUNT
    assert sorted(store.kb_reads) == sorted(f"svc-{i:02d}" for i in range(SPACE_COUNT))
    assert [s["space_id"] for s in payload["coverage"]["per_space"]] == sorted(store.kb_reads)
    assert len(set(store.threads)) > 1


def test_a_search_holds_no_more_than_the_read_window(tree):
    """The per-space bound: never more knowledge bases in flight than the store allows."""
    store = _ConcurrentStore(tree, max_concurrent_reads=4, delay=0.01)
    asyncio.run(_server(store).search_components("handler"))
    assert 1 < store.peak_in_flight <= 4


def test_scan_spaces_hands_spaces_over_in_order_and_counts_them_as_a_serial_scan(tree):
    store = _ConcurrentStore(tree, max_concurrent_reads=6, delay=0.005)
    graph = RequestGraph(store)
    wanted = [f"svc-{i:02d}" for i in (12, 3, 33, 0, 7, 21, 39, 5)] + ["svc-99"]

    handed = []
    for space_id, kb in graph.scan_spaces(wanted):
        handed.append(space_id)
        # The read for this space is counted when it is handed over, not before.
        assert graph.space_reads == handed
        assert kb is None if space_id == "svc-99" else kb.space_id == space_id

    assert handed == wanted
    assert graph.space_reads == wanted
    # Nothing was folded into the traverser: a scan is a projection, not a walk.
    assert graph.traverser.components == {}


def test_scan_spaces_on_a_serial_store_reads_on_the_calling_thread(tree):
    store = _ConcurrentStore(tree, max_concurrent_reads=1)
    graph = RequestGraph(store)
    assert [sid for sid, _ in graph.scan_spaces([HUB, QUIET, CHAIN_TO])] == [HUB, QUIET, CHAIN_TO]
    assert set(store.threads) == {threading.get_ident()}


def test_a_concurrent_scan_is_faster_than_a_serial_one(tree):
    serial = _ConcurrentStore(tree, max_concurrent_reads=1, delay=0.02)
    concurrent = _ConcurrentStore(tree, max_concurrent_reads=10, delay=0.02)

    started = time.perf_counter()
    asyncio.run(_server(serial).search_components("handler"))
    serial_elapsed = time.perf_counter() - started
    started = time.perf_counter()
    asyncio.run(_server(concurrent).search_components("handler"))
    concurrent_elapsed = time.perf_counter() - started

    # 40 reads of 20 ms: ~0.8 s serially, ~0.08 s ten at a time.
    assert concurrent_elapsed < serial_elapsed / 3, (serial_elapsed, concurrent_elapsed)


def test_semantic_hits_stay_first_and_substring_fills_the_rest_under_concurrency(tree, fake_vectors):
    from lorekeeper.models.schema import ComponentEmbedding
    from lorekeeper.storage.embeddings import S3VectorsClient

    index = S3VectorsClient(vector_bucket="vb", region="us-east-1", client=fake_vectors)
    index.put([ComponentEmbedding(component_id=f"{HUB}::app.service", space_id=HUB,
        kind="component", component_type="function", file_path="app/service.py",
        vector=[1.0, 0.0, 0.0])])

    def build(concurrency: int) -> LorekeeperMCPServer:
        server = _server(_ConcurrentStore(tree, max_concurrent_reads=concurrency))
        server.vector_index = index
        server._embed_query = lambda q: [1.0, 0.0, 0.0]
        return server

    serial = asyncio.run(build(1).search_components("handler", limit=4))
    concurrent = asyncio.run(build(8).search_components("handler", limit=4))

    assert json.dumps(concurrent) == json.dumps(serial)
    assert serial["results"][0]["match"] == "semantic"
    assert serial["results"][0]["id"] == f"{HUB}::app.service"
    assert {r["match"] for r in serial["results"][1:]} == {"substring"}
    assert HUB not in serial["coverage"]["spaces_substring_only"]


@pytest.mark.parametrize("file_path, space_id", [
    ("app/service.py", None), ("app/handler.py", QUIET), ("nope.py", None),
])
def test_get_file_components_answers_identically_concurrent_and_serial(tree, file_path, space_id):
    serial = _server(_ConcurrentStore(tree, max_concurrent_reads=1))
    concurrent_store = _ConcurrentStore(tree, max_concurrent_reads=8)
    concurrent = _server(concurrent_store)

    expected = asyncio.run(serial.get_file_components(file_path, space_id=space_id))
    actual = asyncio.run(concurrent.get_file_components(file_path, space_id=space_id))

    assert json.dumps(actual) == json.dumps(expected)
    assert len(concurrent_store.kb_reads) == (1 if space_id else SPACE_COUNT)


def test_get_file_components_without_a_space_reads_concurrently(tree):
    store = _ConcurrentStore(tree, max_concurrent_reads=8)
    results = asyncio.run(_server(store).get_file_components("app/service.py"))
    assert [r["id"] for r in results] == sorted(f"svc-{i:02d}::app.service" for i in range(SPACE_COUNT))
    assert len(set(store.threads)) > 1


# --- 2. trace_dependencies takes component_ids or space_id ---------------------

#: Captured from the earlier server: trace_dependencies(component_id, ...) on this fixture.
GOLDEN_TRACE_QUIET_UP_3 = '{"root": "svc-07::app.handler", "direction": "upstream", "max_depth": 3, "node_count": 1, "edge_count": 0, "truncated": false, "limits_hit": [], "unresolved_endpoints": [], "complete": true, "spaces_read": ["svc-07"], "space_reads": 1, "tree": {"id": "svc-07::app.handler", "name": "app.handler", "type": "route", "file": "app/handler.py", "line": 10, "depth": 0, "resolved": true, "space_id": "svc-07", "edge": null, "children": []}}'
GOLDEN_TRACE_CHAIN_DOWN_2 = '{"root": "svc-00::app.handler", "direction": "downstream", "max_depth": 2, "node_count": 4, "edge_count": 3, "truncated": true, "limits_hit": ["max_depth"], "unresolved_endpoints": [], "complete": false, "spaces_read": ["svc-00", "svc-01"], "space_reads": 2, "tree": {"id": "svc-00::app.handler", "name": "app.handler", "type": "route", "file": "app/handler.py", "line": 10, "depth": 0, "resolved": true, "space_id": "svc-00", "edge": null, "children": [{"id": "svc-00::app.service", "name": "app.service", "type": "function", "file": "app/service.py", "line": 30, "depth": 1, "resolved": true, "space_id": "svc-00", "edge": {"edge_type": "CALLS", "source": "ast", "confidence": 1.0, "evidence": null}, "children": [{"id": "svc-00::app.store", "name": "app.store", "type": "function", "file": "app/store.py", "line": 50, "depth": 2, "resolved": true, "space_id": "svc-00", "edge": {"edge_type": "CALLS", "source": "ast", "confidence": 1.0, "evidence": null}, "children": []}, {"id": "svc-01::app.handler", "name": "app.handler", "type": "route", "file": "app/handler.py", "line": 10, "depth": 2, "resolved": true, "space_id": "svc-01", "edge": {"edge_type": "CALLS_REMOTE", "source": "heuristic", "confidence": 0.9, "evidence": "GET http://svc-01/entry"}, "children": []}]}]}}'


def test_one_component_id_is_the_earlier_tree_byte_for_byte(server):
    assert json.dumps(asyncio.run(server.trace_dependencies(component_ids=[QUIET_ROUTE],
        direction="upstream", max_depth=3))) == GOLDEN_TRACE_QUIET_UP_3
    assert json.dumps(asyncio.run(server.trace_dependencies(component_ids=[f"{CHAIN_FROM}::app.handler"],
        direction="downstream", max_depth=2))) == GOLDEN_TRACE_CHAIN_DOWN_2


def test_one_component_id_over_the_wire_is_the_same_tree(server):
    payload = asyncio.run(dispatch_tool(server, "trace_dependencies",
        {"component_ids": [QUIET_ROUTE], "direction": "upstream", "max_depth": 3}))
    assert json.dumps(payload) == GOLDEN_TRACE_QUIET_UP_3


def test_several_ids_traverse_together_in_one_working_set(server):
    store = server.storage
    payload = asyncio.run(server.trace_dependencies(component_ids=[HUB_ROUTE, QUIET_ROUTE],
        direction="upstream", max_depth=3))

    assert payload["roots"] == [HUB_ROUTE, QUIET_ROUTE]
    assert sorted(payload["affected_spaces"]) == sorted(HUB_CALLERS)
    assert payload["seeds"] == {"count": 2, "routes": 2, "types": 0}
    # The hub has callers; the quiet route is the seam nobody calls, stated.
    assert payload["seams_without_callers"] == {"routes": [QUIET_ROUTE]}
    # One walk: every space read once, the seeds' own spaces first.
    assert store.kb_reads[:2] == [HUB, QUIET]
    assert sorted(store.kb_reads) == sorted([HUB, QUIET, *HUB_CALLERS])
    assert payload["space_reads"] == len(store.kb_reads)


def test_a_space_id_seeds_from_its_routes_and_types_exactly_as_the_blast_radius_does(server):
    traced = asyncio.run(server.trace_dependencies(space_id=HUB, direction="upstream", max_depth=3))
    blast = asyncio.run(server.space_blast_radius(HUB, direction="upstream", max_depth=3))
    assert traced == blast
    assert traced["seeds"] == {"count": 1, "routes": 1, "types": 0}


@pytest.mark.parametrize("space_id", [CHAIN_FROM, HUB, QUIET])
@pytest.mark.parametrize("max_depth", [1, 3])
def test_a_downstream_space_id_trace_equals_the_downstream_blast_radius(server, space_id, max_depth):
    traced = asyncio.run(server.trace_dependencies(space_id=space_id, direction="downstream", max_depth=max_depth))
    blast = asyncio.run(server.space_blast_radius(space_id, direction="downstream", max_depth=max_depth))
    assert traced == blast
    # Every code component of the space is a seed, not only its routes.
    assert traced["seeds"]["count"] == 3


def test_a_space_id_seeds_types_upstream_and_every_code_component_downstream(tmp_path):
    space = "types-svc"
    store = LocalStorage(tmp_path)

    def component(name: str, ctype: str) -> Component:
        return Component(id=f"{space}::app.{name}", type=ctype, name=name,
            qualified_name=f"app.{name}", file_path=f"app/{name}.py", start_line=1,
            language="python", space_id=space)

    store.write_knowledge_base(KnowledgeBase(space_id=space, repo_url="u", commit_sha="a" * 40,
        components=[component("handler", "route"), component("Order", "class"),
            component("Repo", "interface"), component("helper", "function")]))
    server = _server(store)

    up = asyncio.run(server.trace_dependencies(space_id=space, direction="upstream", max_depth=2))
    assert up["seeds"] == {"count": 3, "routes": 1, "types": 2}
    assert up["seams_without_callers"] == {
        "routes": [f"{space}::app.handler"],
        "types": [f"{space}::app.Order", f"{space}::app.Repo"],
    }
    down = asyncio.run(server.trace_dependencies(space_id=space, direction="downstream", max_depth=2))
    assert down["seeds"] == {"count": 4, "routes": 1, "types": 2}
    assert down == asyncio.run(server.space_blast_radius(space, direction="downstream", max_depth=2))


def test_a_downstream_space_id_trace_groups_what_its_code_reaches(server):
    payload = asyncio.run(server.trace_dependencies(space_id=CHAIN_FROM, direction="downstream", max_depth=3))
    assert payload["space_id"] == CHAIN_FROM
    assert list(payload["dependency_spaces"]) == [CHAIN_TO]
    assert payload["dependency_spaces"][CHAIN_TO]["direct"] == [{
        "target": f"{CHAIN_TO}::app.handler",
        "file": "app/handler.py",
        "line": 10,
        "seam": f"{CHAIN_FROM}::app.service",
        "edge": "CALLS_REMOTE/heuristic/0.9",
    }]


def test_an_unknown_component_among_several_is_refused_with_every_missing_id(server):
    with pytest.raises(UnknownComponentError) as raised:
        asyncio.run(server.trace_dependencies(component_ids=[HUB_ROUTE, "svc-05::nope", "svc-99::x"]))
    assert raised.value.details["component_ids"] == ["svc-05::nope", "svc-99::x"]

    with pytest.raises(UnknownComponentError) as raised:
        asyncio.run(server.trace_dependencies(component_ids=["svc-05::nope"]))
    assert raised.value.details == {"component_id": "svc-05::nope"}


def test_an_unknown_space_id_is_refused_without_reading_a_knowledge_base(server):
    with pytest.raises(UnknownSpaceError):
        asyncio.run(server.trace_dependencies(space_id="svc-99"))
    assert server.storage.calls["read_knowledge_base"] == 0


@pytest.mark.parametrize("arguments", [
    {},
    {"component_ids": [HUB_ROUTE], "space_id": HUB},
    {"component_ids": []},
    {"component_ids": HUB_ROUTE},
    {"component_ids": [HUB_ROUTE], "format": "flat"},
    {"space_id": HUB, "format": "json"},
    {"component_ids": [HUB_ROUTE], "direction": "sideways"},
])
def test_argument_errors_are_invalid_argument(server, arguments):
    with pytest.raises(InvalidArgumentError):
        asyncio.run(server.trace_dependencies(**arguments))


def test_a_bad_direction_on_a_space_trace_is_refused_before_any_read(server):
    with pytest.raises(InvalidArgumentError):
        asyncio.run(server.trace_dependencies(space_id=HUB, direction="sideways"))
    assert server.storage.calls["read_knowledge_base"] == 0


def test_the_retired_component_id_argument_is_not_accepted(server):
    with pytest.raises(TypeError):
        asyncio.run(dispatch_tool(server, "trace_dependencies", {"component_id": HUB_ROUTE}))


# --- 3. format: tree or grouped, defaulted by the input -------------------------


def test_format_defaults_to_tree_for_one_id_and_grouped_for_several_or_a_space(server):
    one = asyncio.run(server.trace_dependencies(component_ids=[HUB_ROUTE], direction="upstream"))
    several = asyncio.run(server.trace_dependencies(component_ids=[HUB_ROUTE, QUIET_ROUTE], direction="upstream"))
    space = asyncio.run(server.trace_dependencies(space_id=HUB, direction="upstream"))

    assert "tree" in one and "affected_spaces" not in one
    assert "affected_spaces" in several and "tree" not in several and "trees" not in several
    assert "affected_spaces" in space and space["space_id"] == HUB


def test_format_grouped_overrides_the_single_id_default(server):
    payload = asyncio.run(server.trace_dependencies(component_ids=[HUB_ROUTE], direction="upstream",
        max_depth=3, format="grouped"))
    blast = asyncio.run(server.space_blast_radius(HUB, max_depth=3))

    assert payload["roots"] == [HUB_ROUTE]
    # The same seam, so the same grouped body as the whole-space answer.
    shared = [k for k in blast if k != "space_id"]
    assert [k for k in payload if k != "roots"] == shared
    assert {k: payload[k] for k in shared} == {k: blast[k] for k in shared}


def test_format_tree_overrides_the_several_ids_default(server):
    payload = asyncio.run(server.trace_dependencies(component_ids=[HUB_ROUTE, QUIET_ROUTE],
        direction="upstream", max_depth=1, format="tree"))

    assert payload["roots"] == [HUB_ROUTE, QUIET_ROUTE]
    assert [tree["id"] for tree in payload["trees"]] == [HUB_ROUTE, QUIET_ROUTE]
    hub_children = sorted(child["id"] for child in payload["trees"][0]["children"])
    assert hub_children == sorted(f"{c}::app.service" for c in HUB_CALLERS)
    assert payload["trees"][1]["children"] == []
    assert payload["node_count"] == 2 + len(HUB_CALLERS)


def test_format_tree_for_a_space_id_carries_the_space_and_one_tree_per_seed(server):
    payload = asyncio.run(server.trace_dependencies(space_id=HUB, direction="upstream", format="tree"))
    assert payload["space_id"] == HUB
    assert payload["roots"] == [HUB_ROUTE]
    assert [tree["id"] for tree in payload["trees"]] == [HUB_ROUTE]


def test_include_docs_marks_a_grouped_payload_as_it_marks_a_tree(server):
    payload = asyncio.run(server.trace_dependencies(space_id=HUB, direction="upstream", include_docs=True))
    assert payload["include_docs"] is True
    flagless = asyncio.run(server.trace_dependencies(space_id=HUB, direction="upstream"))
    assert "include_docs" not in flagless


# --- space_blast_radius did not move -------------------------------------------

#: Captured from the earlier server on this fixture.
GOLDEN_BLAST_HUB_UP = '{"space_id": "svc-05", "direction": "upstream", "max_depth": 3, "seeds": {"count": 1, "routes": 1, "types": 0}, "affected_spaces": {"svc-10": {"direct": [{"caller": "svc-10::app.service", "file": "app/service.py", "line": 30, "seam": "svc-05::app.handler", "edge": "CALLS_REMOTE/heuristic/0.8"}], "files": {"app/handler.py": ["app.handler"], "app/service.py": ["app.service"]}, "entry_routes": ["app.handler"], "nodes": 2}, "svc-20": {"direct": [{"caller": "svc-20::app.service", "file": "app/service.py", "line": 30, "seam": "svc-05::app.handler", "edge": "CALLS_REMOTE/heuristic/0.8"}], "files": {"app/handler.py": ["app.handler"], "app/service.py": ["app.service"]}, "entry_routes": ["app.handler"], "nodes": 2}, "svc-30": {"direct": [{"caller": "svc-30::app.service", "file": "app/service.py", "line": 30, "seam": "svc-05::app.handler", "edge": "CALLS_REMOTE/heuristic/0.8"}], "files": {"app/handler.py": ["app.handler"], "app/service.py": ["app.service"]}, "entry_routes": ["app.handler"], "nodes": 2}}, "seams_without_callers": {}, "internal_nodes": 1, "node_count": 7, "edge_count": 6, "truncated": false, "limits_hit": [], "unresolved_endpoints": [], "spaces_read": ["svc-05", "svc-10", "svc-20", "svc-30"], "space_reads": 4, "complete": true}'
GOLDEN_BLAST_CHAIN_DOWN = '{"space_id": "svc-00", "direction": "downstream", "max_depth": 3, "seeds": {"count": 3, "routes": 1, "types": 0}, "dependency_spaces": {"svc-01": {"direct": [{"target": "svc-01::app.handler", "file": "app/handler.py", "line": 10, "seam": "svc-00::app.service", "edge": "CALLS_REMOTE/heuristic/0.9"}], "files": {"app/handler.py": ["app.handler"], "app/service.py": ["app.service"], "app/store.py": ["app.store"]}, "entry_routes": ["app.handler"], "nodes": 3}}, "components_without_dependencies": {"other": ["svc-00::app.store"]}, "internal_nodes": 3, "node_count": 6, "edge_count": 5, "truncated": false, "limits_hit": [], "unresolved_endpoints": [], "spaces_read": ["svc-00", "svc-01"], "space_reads": 2, "complete": true}'


def test_space_blast_radius_payloads_are_byte_identical_to_the_earlier_server(server):
    assert json.dumps(asyncio.run(server.space_blast_radius(HUB))) == GOLDEN_BLAST_HUB_UP
    assert json.dumps(asyncio.run(server.space_blast_radius(CHAIN_FROM, direction="downstream"))) \
        == GOLDEN_BLAST_CHAIN_DOWN
    assert "mentions" not in asyncio.run(server.space_blast_radius(HUB))


# --- 4. descriptions say what each tool answers, and name no other tool --------

#: The shared read layer left space_blast_radius's description as it was, predating the rule; it was
#: rewritten on 2026-10-30 when the report form became JSON, and follows the rule since.
_DESCRIPTION_UNCHANGED: set = set()


def _texts(tool) -> List[str]:
    return [tool["description"], *(prop.get("description", "")
        for prop in tool["inputSchema"]["properties"].values())]


@pytest.mark.parametrize("tool", [t for t in MCP_TOOLS if t["name"] not in _DESCRIPTION_UNCHANGED],
    ids=lambda t: t["name"])
def test_no_description_names_another_tool(tool):
    for other in TOOL_NAMES:
        if other == tool["name"]:
            continue
        for text in _texts(tool):
            assert not re.search(rf"\b{re.escape(other)}\b", text), f"{tool['name']} names {other}"


@pytest.mark.parametrize("tool", [t for t in MCP_TOOLS if t["name"] not in _DESCRIPTION_UNCHANGED],
    ids=lambda t: t["name"])
def test_every_description_opens_with_what_it_answers_and_says_when_to_use_it(tool):
    assert tool["description"].startswith("Answers ")
    assert "Use it" in tool["description"]


def test_the_error_contract_suffix_is_kept_where_it_was():
    from lorekeeper.mcp_server.server import _ERROR_CONTRACT

    with_contract = {t["name"] for t in MCP_TOOLS if t["description"].endswith(_ERROR_CONTRACT)}
    assert with_contract == set(TOOL_NAMES) - {"get_space_overview"}


def test_the_trace_schema_takes_component_ids_or_space_id_and_a_format():
    (tool,) = [t for t in MCP_TOOLS if t["name"] == "trace_dependencies"]
    schema = tool["inputSchema"]
    assert "component_id" not in schema["properties"]
    assert schema["properties"]["component_ids"] == {"type": "array", "items": {"type": "string"},
        "description": schema["properties"]["component_ids"]["description"]}
    assert schema["properties"]["space_id"]["type"] == "string"
    assert schema["properties"]["format"]["enum"] == ["tree", "grouped"]
    assert "default" not in schema["properties"]["format"]
    assert schema["required"] == []


# --- 5. overviews are read through the store, every call ------------------------


def _overview(space_id: str, content: str) -> SpaceOverview:
    return SpaceOverview(space_id=space_id, content=content,
        provenance=ProseProvenance(source="llm", commit_sha="abc123"))


def test_the_server_holds_no_overview_cache(server):
    assert not hasattr(server, "overviews")


def test_a_rewritten_overview_is_current_on_the_next_call_without_a_restart(tree):
    server = _server(tree)
    tree.write_overview(_overview(HUB, "# svc-05\n\nRoutes widgets.\n"))

    assert asyncio.run(server.get_space_overview(HUB))["content"] == "# svc-05\n\nRoutes widgets.\n"
    assert [h["space_id"] for h in asyncio.run(server.search_spaces("widgets"))] == [HUB]

    tree.write_overview(_overview(HUB, "# svc-05\n\nRoutes gadgets.\n"))

    assert asyncio.run(server.get_space_overview(HUB))["content"] == "# svc-05\n\nRoutes gadgets.\n"
    assert asyncio.run(server.search_spaces("widgets")) == []
    assert [h["space_id"] for h in asyncio.run(server.search_spaces("gadgets"))] == [HUB]


def test_a_new_overview_appears_and_a_removed_one_disappears(tree):
    server = _server(tree)
    assert asyncio.run(server.get_space_overview(QUIET)) is None
    tree.write_overview(_overview(QUIET, "# svc-07\n\nQuiet.\n"))
    assert asyncio.run(server.get_space_overview(QUIET))["content"] == "# svc-07\n\nQuiet.\n"
    (tree.key_path(f"spaces/{QUIET}/overview.md")).unlink()
    assert asyncio.run(server.get_space_overview(QUIET)) is None


def test_the_blast_report_reads_the_current_overview(tree):
    server = _server(tree)
    tree.write_overview(_overview(HUB, "# svc-05\n\nOld prose about sprockets.\n"))
    def repositories() -> list:
        payload = asyncio.run(server.space_blast_radius(HUB, include_mentions=True, query="sprockets"))
        return [hit["space_id"] for hit in payload["mentions"]["repositories"]]

    assert repositories() == [HUB]
    tree.write_overview(_overview(HUB, "# svc-05\n\nNew prose about cogs.\n"))
    assert repositories() == []


def test_an_overview_rewritten_in_s3_is_read_fresh_and_an_unchanged_one_from_the_cache(monkeypatch):
    """Through the real S3Storage: the object cache validates each read against the
    request's listing, so the server needs no cache of its own."""
    import boto3

    from tests.unit.test_read_cache import _FakeS3, _kb

    fake = _FakeS3()
    monkeypatch.setattr(boto3, "client", lambda *a, **k: fake)
    from lorekeeper.storage.s3_storage import S3Storage

    storage = S3Storage(bucket_name="kb")
    storage.write_knowledge_base(_kb())
    storage.write_overview(_overview("orders@main", "# orders\n\nTakes orders.\n"))
    server = _server(storage)

    def overview() -> str:
        return asyncio.run(dispatch_tool(server, "get_space_overview", {"space_id": "orders@main"}))["content"]

    assert overview() == "# orders\n\nTakes orders.\n"
    fake.gets.clear()
    assert overview() == "# orders\n\nTakes orders.\n"
    assert "spaces/orders@main/overview.md" not in fake.gets       # served from the validated cache

    storage.write_overview(_overview("orders@main", "# orders\n\nTakes and refunds orders.\n"))
    assert overview() == "# orders\n\nTakes and refunds orders.\n"


# --- item 1, every tool: the small per-space reads fan out too -------------------


class _FanStore:
    """Any store, declaring a concurrency and recording which per-space reads ran
    on which thread. Every other attribute is the inner store's, unchanged."""

    COUNTED = ("read_knowledge_base", "read_overview", "read_status", "read_source",
        "read_declarations", "read_inbound_edges", "read_space_cross_repo_edges")

    def __init__(self, inner, max_concurrent_reads: int, delay: float = 0.0):
        self.inner = inner
        self.max_concurrent_reads = max_concurrent_reads
        self.delay = delay
        self.reads: List[tuple] = []
        self._lock = threading.Lock()

    def __getattr__(self, name):
        attr = getattr(self.inner, name)
        if name not in self.COUNTED:
            return attr

        def counted(*args, **kwargs):
            if self.delay:
                time.sleep(self.delay)
            with self._lock:
                self.reads.append((name, args, threading.get_ident()))
            return attr(*args, **kwargs)
        return counted

    def threads(self, name: str) -> set:
        return {thread for read, _, thread in self.reads if read == name}

    def calls(self, name: str) -> List[tuple]:
        return sorted(args for read, args, _ in self.reads if read == name)


def _both(inner, run):
    """`run(server)` over a serial and a concurrent view of one store: the two
    payloads, and the two stores' read logs."""
    serial, concurrent = _FanStore(inner, 1), _FanStore(inner, 8)
    a = asyncio.run(run(_server(serial)))
    b = asyncio.run(run(_server(concurrent)))
    return a, b, serial, concurrent


def _overview_tree(tree: LocalStorage) -> LocalStorage:
    for index in range(0, SPACE_COUNT, 3):
        space_id = f"svc-{index:02d}"
        tree.write_overview(_overview(space_id, f"# {space_id}\n\nHandles widgets for {space_id}.\n"))
    return tree


@pytest.mark.parametrize("query", ["widgets", "svc-03", "svc-0", "nothing"])
def test_search_spaces_reads_overviews_concurrently_with_the_serial_answer(tree, query):
    inner = _overview_tree(tree)
    a, b, serial, concurrent = _both(inner, lambda s: s.search_spaces(query))
    assert json.dumps(b) == json.dumps(a)
    assert concurrent.calls("read_overview") == serial.calls("read_overview")
    assert len(concurrent.threads("read_overview")) > 1


def test_list_repositories_reads_status_and_kind_concurrently_in_listing_order(tree):
    a, b, serial, concurrent = _both(tree, lambda s: s.list_spaces())
    assert json.dumps(b) == json.dumps(a)
    assert [row["space_id"] for row in b] == sorted(f"svc-{i:02d}" for i in range(SPACE_COUNT))
    assert concurrent.calls("read_status") == serial.calls("read_status")
    assert len(concurrent.threads("read_status")) > 1


def test_search_code_fetches_its_seed_spaces_together_with_the_serial_answer(tree, fake_vectors):
    from lorekeeper.models.schema import ComponentEmbedding
    from lorekeeper.storage.embeddings import S3VectorsClient

    seeds = [f"svc-{i:02d}::app.service" for i in (31, 4, 17, 22, 9)]
    index = S3VectorsClient(vector_bucket="vb", region="us-east-1", client=fake_vectors)
    index.put([ComponentEmbedding(component_id=cid, space_id=cid.split("::")[0], kind="component",
        component_type="function", file_path="app/service.py",
        vector=[1.0, 0.1 * n, 0.0]) for n, cid in enumerate(seeds)])

    async def run(server):
        server.vector_index = index
        server._embed_query = lambda q: [1.0, 0.0, 0.0]
        return await server.search_components("logic", limit=5)

    a, b, serial, concurrent = _both(tree, run)
    assert json.dumps(b) == json.dumps(a)
    assert [r["id"] for r in a["results"]] == seeds
    assert {r["match"] for r in a["results"]} == {"semantic"}
    assert concurrent.calls("read_knowledge_base") == serial.calls("read_knowledge_base")
    assert len(concurrent.threads("read_knowledge_base")) > 1


def test_find_call_chain_finds_the_same_path_and_reads_the_same_spaces(tree):
    a, b, serial, concurrent = _both(tree,
        lambda s: s.get_call_chain(f"{CHAIN_FROM}::app.handler", f"{CHAIN_TO}::app.store"))
    assert a == b == ["app.handler", "app.service", "app.handler", "app.service", "app.store"]
    assert [args for name, args, _ in concurrent.reads if name == "read_knowledge_base"] \
        == [args for name, args, _ in serial.reads if name == "read_knowledge_base"]


def test_find_paths_fetches_each_levels_neighbour_spaces_together(tmp_path):
    """A hub calling into six spaces at once: the serial walk opens them one
    round trip at a time, the prefetched walk opens the whole level together -
    and both find the same path through the same spaces."""
    from lorekeeper.models.schema import CrossRepoEdge, CrossRepoEdges, HttpMatch

    store = LocalStorage(tmp_path)
    leaves = [f"leaf-{i}" for i in range(6)]

    def kb(space_id: str, names: List[str], calls) -> KnowledgeBase:
        return KnowledgeBase(space_id=space_id, repo_url="u", commit_sha="a" * 40,
            components=[Component(id=f"{space_id}::m.{n}", type="function", name=n,
                qualified_name=f"m.{n}", file_path="m.py", start_line=1, language="python",
                space_id=space_id) for n in names],
            call_graph=calls)

    store.write_knowledge_base(kb("hub", ["entry"], {}))
    store.write_cross_repo_edges(CrossRepoEdges(space_id="hub", edges=[
        CrossRepoEdge(from_id="hub::m.entry", to_id=f"{leaf}::m.handler", edge_type="CALLS_REMOTE",
            match=HttpMatch(service=leaf, method="GET", path="/x"), confidence=0.9, source="heuristic",
            evidence="x") for leaf in leaves]))
    for leaf in leaves:
        store.write_knowledge_base(kb(leaf, ["handler", "store"],
            {f"{leaf}::m.handler": [f"{leaf}::m.store"]}))

    def walk(concurrency: int):
        fan = _FanStore(store, concurrency, delay=0.05)
        graph = RequestGraph(fan)
        graph.ensure_space("hub")
        graph.ensure_space("leaf-5")
        started = time.perf_counter()
        paths = graph.traverser.find_paths("hub::m.entry", "leaf-5::m.store", max_depth=4, max_paths=1)
        return paths, graph.space_reads, time.perf_counter() - started, fan

    serial_paths, serial_reads, serial_s, _ = walk(1)
    paths, reads, elapsed, fan = walk(8)

    assert paths == serial_paths == [["hub::m.entry", "leaf-5::m.handler", "leaf-5::m.store"]]
    assert reads == serial_reads
    # Five leaf spaces at 0.05 s a read (KB + shard): ~0.5 s serially, ~0.1 s as one level.
    assert elapsed < serial_s / 2, (serial_s, elapsed)
    assert len(fan.threads("read_knowledge_base")) > 1


def test_find_paths_prefetches_only_what_the_serial_walk_expands(tree):
    """With max_paths=1 the walk stops at the first path; the level prefetch must
    not open the spaces of nodes queued after it."""
    store = _FanStore(tree, 8)
    graph = RequestGraph(store)
    paths = graph.traverser.find_paths(f"{CHAIN_FROM}::app.handler", f"{CHAIN_FROM}::app.store",
        max_depth=5, max_paths=1)
    assert paths == [[f"{CHAIN_FROM}::app.handler", f"{CHAIN_FROM}::app.service", f"{CHAIN_FROM}::app.store"]]
    assert graph.space_reads == [CHAIN_FROM]


def _related_tree(tmp_path, fake_vectors):
    from tests.unit.test_search_docs import _RelatedToTree

    return _RelatedToTree(tmp_path, fake_vectors)


@pytest.mark.parametrize("shape", ["documents", "code_only", "no_index", "unembedded"])
@pytest.mark.parametrize("arguments", [
    {"related_to": "pay-svc"}, {"related_to": "nobody"}, {}, {"related_to": "pay-svc", "label": "x"},
])
def test_search_docs_reads_concurrently_with_the_serial_answer(tmp_path, fake_vectors, shape, arguments):
    """Every search_docs read path: the substring fallback's declarations and doc
    KBs, the coverage block's source.json per space, and related_to's name
    resolution, fragments and doc KBs."""
    tree = _related_tree(tmp_path, fake_vectors)
    build = {"documents": tree.with_documents_fragment, "code_only": tree.with_code_only_fragment,
        "no_index": tree.with_documents_fragment_and_no_index,
        "unembedded": tree.with_documents_fragment_and_unembedded_pages}[shape]
    template, index = build()

    async def run(server):
        server.vector_index = template.vector_index
        server._embed_query = template._embed_query
        return await server.search_docs("payments", **arguments)

    a, b, serial, concurrent = _both(tree.store, run)
    assert json.dumps(b) == json.dumps(a)
    assert b["coverage"]["space_reads"] == a["coverage"]["space_reads"]
    for name in ("read_declarations", "read_source", "read_inbound_edges", "read_knowledge_base"):
        assert concurrent.calls(name) == serial.calls(name), name


def test_search_docs_fans_its_declaration_and_source_reads_out(tmp_path, fake_vectors):
    tree = _related_tree(tmp_path, fake_vectors)
    tree.with_documents_fragment_and_no_index()
    store = _FanStore(tree.store, 8, delay=0.02)
    server = _server(store)
    asyncio.run(server.search_docs("payments", related_to="pay-svc"))
    assert len(store.threads("read_declarations")) > 1
    assert len(store.threads("read_source")) > 1


def test_a_flagged_trace_reads_its_freshness_evidence_concurrently_with_the_serial_answer(tmp_path):
    import tests.unit.test_include_docs_gate as gate

    store = LocalStorage(tmp_path)
    gate._write_code_and_caller(store, fragments=True)
    gate._write_doc_space(store)

    for cid, direction in [(gate.ROUTE_ID, "upstream"), (gate.PAGE_COMPONENT_ID, "downstream"),
            (gate.COLLECTION_ID, "downstream")]:
        a, b, serial, concurrent = _both(store, lambda s: s.trace_dependencies(
            component_ids=[cid], direction=direction, max_depth=3, include_docs=True))
        assert json.dumps(b) == json.dumps(a)
        assert concurrent.calls("read_source") == serial.calls("read_source")
        assert concurrent.calls("read_status") == serial.calls("read_status")
        if cid == gate.ROUTE_ID:
            assert "freshness" in json.dumps(a), "the fixture no longer exercises freshness"


def test_a_flagged_trace_fans_its_freshness_reads_out():
    """Documenting edges from three doc spaces into two code spaces: one source.json
    per doc space and one status per code space, read together - and the
    evidence is what the serial reads give."""
    from types import SimpleNamespace

    edges = [(f"wiki-{i}::page.{i}", f"svc-{i % 2}::app.handler") for i in range(3)]
    provenance = SimpleNamespace(edge_type="DOCUMENTS")
    status = SimpleNamespace(last_ingested_at=None)

    class Store:
        max_concurrent_reads = 8
        def __init__(self):
            self.threads = set()
        def read_source(self, space_id):
            time.sleep(0.05); self.threads.add(threading.get_ident())
            return {"edited_at": {space_id.split("-")[1]: f"edited-{space_id}"}}
        def read_status(self, space_id):
            time.sleep(0.05); self.threads.add(threading.get_ident())
            return status

    def run(store):
        server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
        graph = RequestGraph(store, include_docs=True)
        graph.traverser.get_edge_provenance = lambda a, b: provenance
        result = SimpleNamespace(edges=edges)
        return server._doc_edge_freshness(graph, result)

    concurrent = Store()
    serial = Store(); serial.max_concurrent_reads = 1
    assert run(concurrent) == run(serial) == {
        (f"wiki-{i}::page.{i}", f"svc-{i % 2}::app.handler"):
            {"page_edited_at": f"edited-wiki-{i}", "target_ingested_at": None}
        for i in range(3)
    }
    assert len(concurrent.threads) > 1 and len(serial.threads) == 1


# --- item 1, the blast report's exact engine: its scan goes through the read layer too ---

#: The report's exact engine scanned every knowledge base in scope one at a
#: time - 11.3 s of a 13 s report at 150 live spaces (2026-10-29) - because item 1
#: left space_blast_radius out. Same contract as every other scan: the serial answer,
#: byte for byte, read through the window the store allows.


@pytest.mark.parametrize("needle", ["handler", "svc-05", "widgets", "svc-0", "nothing"])
def test_the_blast_exact_engine_answers_as_a_serial_scan_and_reads_concurrently(tree, needle):
    inner = _overview_tree(tree)
    a, b, serial, concurrent = _both(inner,
        lambda s: asyncio.to_thread(s._blast_keyword_search, needle))
    assert json.dumps(b) == json.dumps(a)
    assert concurrent.calls("read_knowledge_base") == serial.calls("read_knowledge_base")
    assert concurrent.calls("read_overview") == serial.calls("read_overview")
    assert len(concurrent.threads("read_knowledge_base")) > 1
    assert len(concurrent.threads("read_overview")) > 1


def test_the_blast_exact_engine_holds_no_more_than_the_read_window(tree):
    store = _ConcurrentStore(tree, max_concurrent_reads=4, delay=0.01)
    payload = _server(store)._blast_keyword_search("handler")
    assert 1 < store.peak_in_flight <= 4
    assert payload["space_reads"] == SPACE_COUNT


def test_the_blast_report_is_byte_identical_concurrent_and_serial(tree):
    inner = _overview_tree(tree)
    a, b, _, _ = _both(inner, lambda s: s.space_blast_radius(HUB, include_mentions=True))
    assert json.dumps(b) == json.dumps(a)


# --- the instructions steer a whole-repository question to the JSON form first -----


def test_the_instructions_steer_whole_repository_questions_to_the_json_form():
    """The report form reads every knowledge base in the store and runs to tens of
    thousands of characters; an agent should reach for it only when the mentions
    it adds matter, so the instructions must say so rather than recommend it."""
    from lorekeeper.mcp_server.server import SERVER_INSTRUCTIONS

    assert "call space_blast_radius(space_id) first and once" in SERVER_INSTRUCTIONS
    assert "Its payload is the graph answer" in SERVER_INSTRUCTIONS
    assert "include_mentions=true only when" in SERVER_INSTRUCTIONS
    assert "markdown" not in SERVER_INSTRUCTIONS
