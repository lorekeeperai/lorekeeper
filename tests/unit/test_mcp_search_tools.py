"""The MCP search tools' four gaps - summary matching, space ids, doc
labels, configurable default limits.

Every server here reads a real `LocalStorage` tree (the lazy read path) and,
where a vector index is involved, the `FakeS3VectorsAPI` behind the shipped
`S3VectorsClient` - so filter construction stays the code under test.
"""

import asyncio
from datetime import datetime
from pathlib import Path
from typing import List

import pytest

from lorekeeper.mcp_server.server import (MCP_TOOLS,
    LorekeeperMCPServer,
    tools_for,
)
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import (Component,
    ComponentEmbedding,
    DocumentPage,
    KnowledgeBase,
    ProseProvenance,
    SpaceOverview,
    chunk_marker,
    overview_vector_key,
)
from lorekeeper.storage.embeddings import S3VectorsClient
from lorekeeper.storage.local_storage import LocalStorage


def _function(name: str, space_id: str = "svc", **overrides) -> Component:
    fields = dict(id=f"{space_id}::mod.{name}",
        type="function",
        name=name,
        qualified_name=f"mod.{name}",
        file_path="mod.py",
        start_line=1,
        language="python",
        space_id=space_id,
    )
    fields.update(overrides)
    return Component(**fields)


def _code_server(tmp_path: Path, components: List[Component], **config) -> LorekeeperMCPServer:
    store = LocalStorage(tmp_path / "tree")
    store.write_knowledge_base(KnowledgeBase(space_id="svc",
        repo_url="https://example.com/svc.git",
        commit_sha="abc123",
        components=components,
    ))
    return LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None, **config), storage=store)


# --- 1. summary in substring matching ----------------------------------------


def test_a_query_found_only_in_a_summary_matches_at_the_lowest_rank(tmp_path):
    server = _code_server(tmp_path, [
        _function("settle", summary="Reconciles ledger entries nightly."),
        _function("reconcile_ledger"),
        _function("post", docstring="Posts to the ledger and then reconciles."),
    ])
    assert server.vector_index is None

    only_summary = asyncio.run(server.search_components("nightly"))["results"]
    assert [r["name"] for r in only_summary] == ["settle"]
    assert only_summary[0]["match"] == "substring"

    # Every field outranks the summary: name, then docstring, then summary.
    ranked = asyncio.run(server.search_components("reconcile"))["results"]
    assert [r["name"] for r in ranked] == ["reconcile_ledger", "post", "settle"]


def test_the_summary_rank_sits_below_docstring_and_signature(tmp_path):
    server = _code_server(tmp_path, [])
    ranked = server._substring_search([
        _function("a", summary="xyz"),
        _function("b", docstring="xyz"),
        _function("c", signature="def c(xyz)"),
        _function("d"),
    ], "xyz")

    by_name = {component.name: rank for rank, _, component in ranked}
    assert by_name["a"] < by_name["b"] == by_name["c"]
    assert "d" not in by_name


# --- 2. search_spaces matches ids, with an excerpt ---------------------------


def _spaces_server(tmp_path: Path, overviews, fake=None, vectors=None, **config):
    store = LocalStorage(tmp_path / "tree")
    for space_id, content in overviews.items():
        store.write_knowledge_base(KnowledgeBase(space_id=space_id,
            repo_url=f"https://example.com/{space_id}.git",
            commit_sha="abc123",
            components=[_function("x", space_id=space_id)],
        ))
        store.write_overview(SpaceOverview(space_id=space_id,
            content=content,
            provenance=ProseProvenance(source="llm", commit_sha="abc123"),
        ))
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None, **config), storage=store)
    if fake is not None:
        index = S3VectorsClient(vector_bucket="vb", client=fake)
        index.put([ComponentEmbedding(component_id=overview_vector_key(sid),
                space_id=sid, kind="overview", component_type="overview",
                file_path="overview.md", vector=vector,
            ) for sid, vector in vectors.items()])
        server.vector_index = index
    return server


ORDER_OVERVIEWS = {
    "ts-order-service": "# ts-order-service\n\nTakes train ticket orders.\n",
    "ts-order-other-service": "# ts-order-other-service\n\nOrders for non-high-speed trains.\n",
    "ts-food-service": "# ts-food-service\n\nFood on board. Mentions no repository names.\n",
}


def test_an_exact_space_id_returns_that_space_first_with_an_excerpt(tmp_path):
    # Neither overview's prose holds the query below (the first lines are the
    # headings, so strip them): only the id can match.
    overviews = {sid: content.split("\n", 2)[2] for sid, content in ORDER_OVERVIEWS.items()}
    server = _spaces_server(tmp_path, overviews)

    hits = asyncio.run(server.search_spaces("ts-order-service"))

    assert [h["space_id"] for h in hits] == ["ts-order-service"]
    assert hits[0]["excerpt"] == "Takes train ticket orders.\n"

    partial = asyncio.run(server.search_spaces("ts-order"))
    assert [h["space_id"] for h in partial] == ["ts-order-other-service", "ts-order-service"]
    assert all(h["excerpt"] for h in partial)


def test_an_exact_space_id_ranks_ahead_of_the_semantic_ranking(tmp_path, fake_vectors):
    server = _spaces_server(tmp_path, ORDER_OVERVIEWS, fake=fake_vectors, vectors={
        "ts-food-service": [1.0, 0.0],
        "ts-order-other-service": [0.8, 0.6],
        "ts-order-service": [0.0, 1.0],
    })
    server._embed_query = lambda q: [1.0, 0.0]

    hits = asyncio.run(server.search_spaces("ts-order-service"))

    assert hits[0]["space_id"] == "ts-order-service"
    assert "score" not in hits[0], "the id match is not a semantic hit"
    # The semantic order is kept after it, and the exact hit is not repeated.
    assert [h["space_id"] for h in hits[1:]] == ["ts-food-service", "ts-order-other-service"]
    assert all(h["match"] == "semantic" for h in hits[1:])


def test_the_excerpt_is_a_window_around_a_prose_match(tmp_path):
    body = "# svc\n\n" + ("Filler sentence. " * 80) + "It settles refunds overnight.\n"
    server = _spaces_server(tmp_path, {"svc": body})

    (hit,) = asyncio.run(server.search_spaces("refunds"))

    assert "refunds" in hit["excerpt"]
    assert hit["excerpt"].startswith("…")
    assert len(hit["excerpt"]) <= 601


def test_an_early_prose_match_keeps_the_leading_excerpt(tmp_path):
    body = "# svc\n\nHandles payments for bookings.\n"
    server = _spaces_server(tmp_path, {"svc": body})

    (hit,) = asyncio.run(server.search_spaces("payments"))

    assert hit["excerpt"] == body[:600]


# --- 3. label on search_docs --------------------------------------------------

DOC_SPACE = "wiki@confluence"


def _doc_page(page_id: str) -> Component:
    return Component(id=f"{DOC_SPACE}::page.{page_id}",
        type="document",
        name=f"Page {page_id} runbook",
        qualified_name=f"page.{page_id}",
        file_path=f"/wiki/spaces/ENG/pages/{page_id}",
        start_line=1,
        language="confluence",
        space_id=DOC_SPACE,
        stable_key=f"page.{page_id}",
        chunk_count=1,
    )


@pytest.fixture
def labelled_docs(tmp_path, fake_vectors):
    """Twelve pages; only the two FARTHEST from the query carry `payments`.

    Unfiltered top-K at the default limit of 10 never reaches them, so a label
    filter that merely narrowed already-fetched results would return nothing.
    """
    store = LocalStorage(tmp_path / "tree")
    page_ids = [f"9{i:02d}" for i in range(12)]
    store.write_knowledge_base(KnowledgeBase(space_id=DOC_SPACE,
        repo_url="https://example.atlassian.net/wiki",
        commit_sha="c" * 40,
        kind="docs",
        components=[_doc_page(pid) for pid in page_ids],
    ))
    labelled = set(page_ids[-2:])
    entries = []
    for rank, pid in enumerate(page_ids):
        labels = ["payments"] if pid in labelled else ["ops"]
        store.write_document(DocumentPage(space_id=DOC_SPACE, page_id=pid,
            component_id=f"{DOC_SPACE}::page.{pid}", title=f"Page {pid}",
            space_key="ENG", breadcrumb=f"ENG / Page {pid}",
            url_path=f"/wiki/spaces/ENG/pages/{pid}", version="1",
            labels=labels, chunks=1, commit_sha="c" * 40,
            generated_at=datetime(2026, 9, 1),
            content=f"{chunk_marker(0)}\nBody of {pid}.\n",
        ))
        closeness = 1.0 - rank * 0.05
        entries.append(ComponentEmbedding(component_id=f"{DOC_SPACE}::page.{pid}#c0",
            space_id=DOC_SPACE, kind="doc_chunk", component_type="document",
            file_path=f"/wiki/spaces/ENG/pages/{pid}",
            vector=[closeness, (1 - closeness ** 2) ** 0.5], labels=labels,
        ))
    index = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    index.put(entries)
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    server.vector_index = index
    server._embed_query = lambda q: [1.0, 0.0]
    return server, fake_vectors, labelled


def test_a_label_filter_returns_only_labelled_pages_beyond_the_unfiltered_top_k(labelled_docs):
    server, fake, labelled = labelled_docs

    unfiltered = asyncio.run(server.search_docs("runbook"))
    unfiltered_pages = {r["component_id"].rsplit(".", 1)[1] for r in unfiltered["results"]}
    assert not unfiltered_pages & labelled, "the labelled pages sit outside the unfiltered top-K"

    payload = asyncio.run(server.search_docs("runbook", label="payments"))

    pages = {r["component_id"].rsplit(".", 1)[1] for r in payload["results"]}
    assert pages == labelled
    assert all(r["labels"] == ["payments"] for r in payload["results"])
    assert {"labels": {"$eq": "payments"}} in fake.queries[-1]["filter"]["$and"]
    assert payload["coverage"]["label"] == "payments"
    assert unfiltered["coverage"]["label"] is None


def test_a_label_filter_skips_the_substring_fallback(labelled_docs):
    server, _, _ = labelled_docs

    # With an index that finds nothing under the label, no fallback answers.
    empty = asyncio.run(server.search_docs("runbook", label="no-such-label"))
    assert empty["results"] == []
    assert empty["coverage"]["spaces_substring_only"] == []

    # Without an index: every page's title contains "runbook", so the fallback
    # answers unfiltered - and is skipped as soon as a label is set.
    server.vector_index = None
    unfiltered = asyncio.run(server.search_docs("runbook"))
    assert unfiltered["results"]
    assert unfiltered["coverage"]["spaces_substring_only"] == [DOC_SPACE]

    payload = asyncio.run(server.search_docs("runbook", label="payments"))
    assert payload["results"] == []
    assert payload["coverage"]["spaces_substring_only"] == []


# --- 4. configurable default limits -------------------------------------------


def test_a_configured_default_limit_changes_each_tools_default_count(tmp_path, labelled_docs):
    components = [_function(f"widget_{i:02d}") for i in range(15)]
    assert len(asyncio.run(_code_server(tmp_path / "a", components)
        .search_components("widget"))["results"]) == 10
    assert len(asyncio.run(_code_server(tmp_path / "b", components,
        search_code_default_limit=3).search_components("widget"))["results"]) == 3

    overviews = {f"svc-{i}": f"# svc-{i}\n\nHandles widgets.\n" for i in range(8)}
    assert len(asyncio.run(_spaces_server(tmp_path / "c", overviews)
        .search_spaces("widgets"))) == 5
    assert len(asyncio.run(_spaces_server(tmp_path / "d", overviews,
        search_spaces_default_limit=2).search_spaces("widgets"))) == 2

    server, _, _ = labelled_docs
    assert len(asyncio.run(server.search_docs("runbook"))["results"]) == 10
    server.config = LorekeeperConfig(s3_kb_bucket=None, search_docs_default_limit=4)
    assert len(asyncio.run(server.search_docs("runbook"))["results"]) == 4


def test_a_callers_limit_overrides_the_configured_default(tmp_path, labelled_docs):
    components = [_function(f"widget_{i:02d}") for i in range(15)]
    server = _code_server(tmp_path / "a", components, search_code_default_limit=3)
    assert len(asyncio.run(server.search_components("widget", limit=12))["results"]) == 12

    overviews = {f"svc-{i}": f"# svc-{i}\n\nHandles widgets.\n" for i in range(8)}
    spaces = _spaces_server(tmp_path / "b", overviews, search_spaces_default_limit=2)
    assert len(asyncio.run(spaces.search_spaces("widgets", limit=7))) == 7

    docs, _, _ = labelled_docs
    docs.config = LorekeeperConfig(s3_kb_bucket=None, search_docs_default_limit=4)
    assert len(asyncio.run(docs.search_docs("runbook", limit=11))["results"]) == 11


def test_the_limits_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("LOREKEEPER_SEARCH_SPACES_DEFAULT_LIMIT", "7")
    assert LorekeeperConfig().search_spaces_default_limit == 7


# --- 5. the schemas state each change ------------------------------------------


def _schema(tools, name):
    (tool,) = [t for t in tools if t["name"] == name]
    return tool


def test_the_advertised_limit_defaults_follow_the_configuration():
    built_in = {name: _schema(MCP_TOOLS, name)["inputSchema"]["properties"]["limit"]["default"]
        for name in ("search_code", "search_spaces", "search_docs")}
    assert built_in == {"search_code": 10, "search_spaces": 5, "search_docs": 10}

    served = tools_for(LorekeeperConfig(s3_kb_bucket=None,
        search_code_default_limit=3, search_spaces_default_limit=2,
        search_docs_default_limit=4,
    ))
    assert {name: _schema(served, name)["inputSchema"]["properties"]["limit"]["default"]
        for name in built_in} == {"search_code": 3, "search_spaces": 2, "search_docs": 4}
    # Serving under a config never mutates the module-level surface.
    assert _schema(MCP_TOOLS, "search_code")["inputSchema"]["properties"]["limit"]["default"] == 10
    # Everything but the three defaults is the surface unchanged.
    for tool, original in zip(served, MCP_TOOLS):
        if tool["name"] in built_in:
            tool = {**tool, "inputSchema": {**tool["inputSchema"], "properties": {
                **tool["inputSchema"]["properties"],
                "limit": original["inputSchema"]["properties"]["limit"]}}}
        assert tool == original


def test_the_descriptions_and_schemas_state_each_change():
    code = _schema(MCP_TOOLS, "search_code")
    assert "summary" in code["description"]
    spaces = _schema(MCP_TOOLS, "search_spaces")
    assert "space_id" in spaces["description"] and "excerpt" in spaces["description"]
    docs = _schema(MCP_TOOLS, "search_docs")
    assert docs["inputSchema"]["properties"]["label"]["type"] == "string"
    assert "label" not in docs["inputSchema"]["required"]
    assert "label" in docs["description"]
    for tool in (code, spaces, docs):
        assert "configured default" in tool["inputSchema"]["properties"]["limit"]["description"]
