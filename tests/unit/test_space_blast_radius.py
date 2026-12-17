"""The blast radius of a whole repository, in one call.

The 40-space fixture from `test_lazy_reads` is reused: HUB is called from three
other spaces, QUIET from none, and CHAIN_FROM calls into CHAIN_TO. Every
assertion is on the grouped answer and on the count of store reads - the tool
must read the space plus the spaces its edges reach, and nothing else.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from lorekeeper.mcp_server.server import (InvalidArgumentError, LorekeeperMCPServer,
    UnknownSpaceError, dispatch_tool,
)
from lorekeeper.models.config import LorekeeperConfig
from tests.unit.test_lazy_reads import (CHAIN_FROM, CHAIN_TO, HUB, HUB_CALLERS, QUIET,
    CountingStore, _build_store,
)


@pytest.fixture
def store(tmp_path: Path) -> CountingStore:
    return CountingStore(_build_store(tmp_path))


@pytest.fixture
def server(store: CountingStore) -> LorekeeperMCPServer:
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    store.reset()
    return server


def test_upstream_groups_every_caller_by_service_file_and_symbol(server, store):
    payload = asyncio.run(server.space_blast_radius(HUB))

    assert payload["direction"] == "upstream"
    assert payload["seeds"] == {"count": 1, "routes": 1, "types": 0}
    assert sorted(payload["affected_spaces"]) == sorted(HUB_CALLERS)
    for caller_space in HUB_CALLERS:
        entry = payload["affected_spaces"][caller_space]
        assert entry["direct"] == [{
            "caller": f"{caller_space}::app.service",
            "file": "app/service.py",
            "line": 30,
            "seam": f"{HUB}::app.handler",
            "edge": "CALLS_REMOTE/heuristic/0.8",
        }]
        # The transitive nodes: the caller's own controller/route, i.e. the
        # user-facing flow that breaks.
        assert entry["files"] == {"app/handler.py": ["app.handler"], "app/service.py": ["app.service"]}
        assert entry["entry_routes"] == ["app.handler"]
        assert entry["nodes"] == 2
    assert payload["seams_without_callers"] == {}
    assert payload["internal_nodes"] == 1
    assert payload["complete"] is True and payload["truncated"] is False


def test_upstream_reads_the_space_and_its_callers_only(server, store):
    asyncio.run(server.space_blast_radius(HUB))
    # One read for the space, one per calling space to name the callers; the
    # thirteen per-route traces this replaces re-read the first one every time.
    assert store.calls["read_knowledge_base"] == 1 + len(HUB_CALLERS)
    assert store.calls["list_inbound_callers"] >= 1
    assert sorted(store.kb_reads) == sorted([HUB, *HUB_CALLERS])


def test_a_space_nobody_calls_says_so_per_seam(server):
    payload = asyncio.run(server.space_blast_radius(QUIET))
    assert payload["affected_spaces"] == {}
    assert payload["seams_without_callers"] == {"routes": [f"{QUIET}::app.handler"]}
    assert payload["complete"] is True


def test_downstream_groups_what_the_space_depends_on(server):
    payload = asyncio.run(server.space_blast_radius(CHAIN_FROM, direction="downstream"))

    assert list(payload["dependency_spaces"]) == [CHAIN_TO]
    entry = payload["dependency_spaces"][CHAIN_TO]
    assert entry["direct"] == [{
        "target": f"{CHAIN_TO}::app.handler",
        "file": "app/handler.py",
        "line": 10,
        "seam": f"{CHAIN_FROM}::app.service",
        "edge": "CALLS_REMOTE/heuristic/0.9",
    }]
    assert entry["entry_routes"] == ["app.handler"]
    # Only the store function reaches nothing beyond the space.
    assert payload["components_without_dependencies"] == {"other": [f"{CHAIN_FROM}::app.store"]}


def test_an_unknown_space_is_refused_without_reading_a_knowledge_base(server, store):
    with pytest.raises(UnknownSpaceError):
        asyncio.run(server.space_blast_radius("svc-99"))
    assert store.calls["read_knowledge_base"] == 0


def test_an_unknown_direction_is_an_invalid_argument(server):
    with pytest.raises(InvalidArgumentError):
        asyncio.run(server.space_blast_radius(HUB, direction="sideways"))


def test_the_tool_is_advertised_and_dispatchable(server):
    payload = asyncio.run(dispatch_tool(server, "space_blast_radius", {"space_id": HUB, "max_depth": 2}))
    assert payload["space_id"] == HUB
    assert sorted(payload["affected_spaces"]) == sorted(HUB_CALLERS)


# --- the report form - three search engines fanned out, one `mentions` block --------------
#
# The report was markdown from 2026-09-28 to 2026-10-30. It is JSON now: an agent reasons over a
# structured block, the markdown ran to ~24k characters for one service, and nothing in the
# product rendered it. `include_mentions` (default false) adds the block; without it the bytes
# are the earlier payload, pinned.


def test_space_ids_returns_one_graph_payload_per_space(server):
    payload = asyncio.run(server.space_blast_radius(space_ids=[HUB, QUIET]))

    assert payload["space_ids"] == [HUB, QUIET]
    assert payload["direction"] == "upstream"
    assert sorted(payload["spaces"]) == sorted([HUB, QUIET])
    assert sorted(payload["spaces"][HUB]["affected_spaces"]) == sorted(HUB_CALLERS)
    assert payload["spaces"][QUIET]["affected_spaces"] == {}
    assert payload["complete"] is True
    assert set(payload["spaces_read"]) >= {HUB, QUIET, *HUB_CALLERS}


def test_a_single_space_id_keeps_the_original_json_shape(server):
    """`space_id` alone is the original contract; nothing about it moved."""
    payload = asyncio.run(server.space_blast_radius(HUB))
    assert "spaces" not in payload and payload["space_id"] == HUB
    assert "search" not in payload
    assert "mentions" not in payload


def test_neither_space_id_nor_space_ids_is_an_invalid_argument(server):
    with pytest.raises(InvalidArgumentError):
        asyncio.run(server.space_blast_radius())


def test_the_retired_format_argument_is_not_accepted(server):
    """`format` (json | markdown) went with the markdown; the tool answers in JSON only."""
    with pytest.raises(TypeError):
        asyncio.run(dispatch_tool(server, "space_blast_radius", {"space_id": HUB, "format": "markdown"}))
    with pytest.raises(TypeError):
        asyncio.run(dispatch_tool(server, "space_blast_radius", {"space_id": HUB, "format": "json"}))


MENTION_KEYS = ["terms", "repositories", "components", "documentation", "exact_total", "semantic",
    "documentation_engine", "documentation_errors", "space_reads"]


def test_include_mentions_adds_the_three_search_sections_as_json(server):
    payload = asyncio.run(server.space_blast_radius(HUB, include_mentions=True, query="service"))

    # The graph half is the earlier payload, untouched by the block beside it.
    assert payload["space_id"] == HUB
    assert sorted(payload["affected_spaces"]) == sorted(HUB_CALLERS)
    assert list(payload)[-1] == "mentions"
    mentions = payload["mentions"]
    assert list(mentions) == MENTION_KEYS
    # `query` overrides the derived term and the exact engine finds every app.service.
    assert mentions["terms"] == ["service"]
    assert mentions["components"] and all(hit["engines"] == ["exact"] for hit in mentions["components"])
    assert any(hit["qualified_name"] == "app.service" for hit in mentions["components"])
    assert mentions["exact_total"] >= len(mentions["components"])
    # No vector index is configured: stated with its reason, not a silent empty list.
    assert mentions["semantic"]["available"] is False and mentions["semantic"]["reason"]
    assert mentions["semantic"]["returned"] == 0
    # No documentation space in the fixture: stated, not hidden.
    assert mentions["documentation"] == [] and mentions["documentation_engine"] is None
    assert mentions["documentation_errors"] == []


def test_the_default_term_is_the_space_name_and_the_exact_engine_names_the_repository(server):
    payload = asyncio.run(server.space_blast_radius(HUB, include_mentions=True))
    mentions = payload["mentions"]
    assert mentions["terms"] == [HUB]
    (hit,) = [r for r in mentions["repositories"] if r["space_id"] == HUB]
    assert "space_id" in hit["matched"]


def test_mentions_do_not_change_what_the_graph_half_reads(server):
    bare = asyncio.run(server.space_blast_radius(HUB))
    with_mentions = asyncio.run(server.space_blast_radius(HUB, include_mentions=True))
    assert {k: v for k, v in with_mentions.items() if k != "mentions"} == bare
    # The search engines account for their own reads, beside the graph's.
    assert with_mentions["mentions"]["space_reads"] >= with_mentions["space_reads"]


def test_a_quiet_space_with_mentions_still_states_its_silent_seams(server):
    payload = asyncio.run(server.space_blast_radius(QUIET, include_mentions=True))
    assert payload["affected_spaces"] == {}
    assert f"{QUIET}::app.handler" in payload["seams_without_callers"]["routes"]
    assert [r["space_id"] for r in payload["mentions"]["repositories"]] == [QUIET]


def test_several_spaces_carry_one_mentions_block_with_one_term_per_space(server):
    payload = asyncio.run(server.space_blast_radius(space_ids=[HUB, QUIET], include_mentions=True))
    assert sorted(payload["spaces"]) == sorted([HUB, QUIET])
    assert all("mentions" not in graph for graph in payload["spaces"].values())
    assert payload["mentions"]["terms"] == [HUB, QUIET]
    assert {r["space_id"] for r in payload["mentions"]["repositories"]} == {HUB, QUIET}


def test_the_schema_retires_format_and_advertises_include_mentions():
    from lorekeeper.mcp_server.server import MCP_TOOLS

    (tool,) = [t for t in MCP_TOOLS if t["name"] == "space_blast_radius"]
    props = tool["inputSchema"]["properties"]
    assert "format" not in props
    assert props["include_mentions"]["type"] == "boolean"
    assert props["include_mentions"]["default"] is False
    assert "include_mentions" in props["query"]["description"]
    assert "markdown" not in tool["description"].lower()
    assert "mentions" in tool["description"]


def test_the_three_engines_run_concurrently(server, monkeypatch):
    import time

    def slow(shape):
        def engine(*args, **kwargs):
            time.sleep(0.3)
            return dict(shape)
        return engine

    monkeypatch.setattr(server, "_blast_keyword_search",
        slow({"spaces": [], "components": [], "total_components": 0, "space_reads": 0}))
    monkeypatch.setattr(server, "_blast_semantic_search",
        slow({"available": False, "reason": "test", "results": [], "seeds": 0,
              "seeds_not_joined": [], "space_reads": 0}))
    monkeypatch.setattr(server, "_blast_docs_search",
        slow({"results": [], "coverage": {"semantic": False, "returned": 0, "space_reads": 0}}))

    started = time.perf_counter()
    merged = asyncio.run(server._blast_search_fanout(["a", "b"]))
    elapsed = time.perf_counter() - started
    # Six engine calls of 0.3 s: sequential would be ~1.8 s, concurrent well under 1 s.
    assert elapsed < 1.0, elapsed
    assert merged["components"] == [] and merged["repositories"] == [] and merged["documentation"] == []


def test_merge_puts_exact_hits_first_and_tags_hits_found_by_both(server):
    exact = [{"id": "s::a", "name": "a", "matched": "name"}, {"id": "s::b", "name": "b", "matched": "docstring"}]
    semantic = [{"id": "s::b", "name": "b", "score": 0.9}, {"id": "s::c", "name": "c", "score": 0.5}]
    merged = server._merge_component_hits(exact, semantic)
    assert [hit["id"] for hit in merged] == ["s::a", "s::b", "s::c"]
    assert merged[0]["engines"] == ["exact"] and merged[0]["score"] is None
    assert merged[1]["engines"] == ["exact", "semantic"] and merged[1]["score"] == 0.9
    assert merged[2]["engines"] == ["semantic"] and merged[2]["matched"] is None


def test_mentions_cross_the_wire_as_one_json_payload(server):
    import json

    from lorekeeper.mcp_server.server import render_tool_payload

    payload = asyncio.run(dispatch_tool(server, "space_blast_radius",
        {"space_ids": [HUB], "include_mentions": True}))
    assert isinstance(payload, dict)
    assert json.loads(render_tool_payload(payload))["mentions"]["terms"] == [HUB]
    assert render_tool_payload({"a": 1}) == '{"a":1}'
