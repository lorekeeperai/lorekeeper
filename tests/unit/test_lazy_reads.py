"""
A query reads the spaces it touches, and nothing else.

Every assertion here is a **count of store reads**, not a latency. Latency is not
sufficient evidence: a warm cache also answers fast, and it was precisely the warm
cache - unbounded, never invalidated - that this item removes. The number of
`read_knowledge_base` calls is the thing that cannot be faked.

The fixture store holds 40 spaces so "reads only what it touches" is a claim with
teeth: a query that read everything would show 40.

Two failure modes get their own tests because they are the ones a cheap
implementation would hit:

- **Partial callers.** Deriving "who calls X" from whatever the query happened to
  load is complete only when every space that might hold a caller was loaded -
  which lazy reads deliberately avoid. So the caller set is asserted by
  *equality* against the known-correct set, and once more with the global
  cross-repo edge file deleted, proving the per-pair fragments written at ingest
  are doing the work.
- **Staleness.** The old `kb_cache` had no eviction, no TTL and no invalidation, so
  a running server answered forever from its boot-time read and silently defeated
  incremental re-ingest. A space rewritten between two queries must be
  visible to the second one with no restart.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from lorekeeper.ingestion.kb_builder import build_reverse_index, group_inbound_edges
from lorekeeper.mcp_server.server import (LorekeeperMCPServer,
    UnknownSpaceError,
)
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import (Component,
    CrossRepoEdge,
    CrossRepoEdges,
    HttpMatch,
    Hyperspace,
    IngestionStatus,
    KnowledgeBase,
    ProseProvenance,
    ReverseIndex,
    SpaceOverview,
)
from lorekeeper.query.graph_traversal import space_of
from lorekeeper.storage.local_storage import LocalStorage

SPACE_COUNT = 40

# Where the graph crosses a repo boundary.
CHAIN_FROM = "svc-00"           # svc-00::app.service calls into svc-01
CHAIN_TO = "svc-01"
HUB = "svc-05"                  # called from three other spaces
HUB_CALLERS = ("svc-10", "svc-20", "svc-30")
QUIET = "svc-07"                # no cross-space edge in either direction


def _component(space_id: str, name: str, ctype: str, line: int, doc: str) -> Component:
    return Component(id=f"{space_id}::app.{name}",
        type=ctype,
        name=name,
        qualified_name=f"app.{name}",
        file_path=f"app/{name}.py",
        start_line=line,
        end_line=line + 4,
        signature=f"def {name}()",
        docstring=doc,
        language="python",
        space_id=space_id,
    )


def _space_kb(space_id: str, marker: str = "v1") -> KnowledgeBase:
    """Three components per space: handler -> service -> store."""
    return KnowledgeBase(space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="a" * 40,
        components=[
            _component(space_id, "handler", "route", 10, f"entry point {marker}"),
            _component(space_id, "service", "function", 30, f"business logic {marker}"),
            _component(space_id, "store", "function", 50, f"persistence {marker}"),
        ],
        call_graph={
            f"{space_id}::app.handler": [f"{space_id}::app.service"],
            f"{space_id}::app.service": [f"{space_id}::app.store"],
        },
    )


def _cross_repo_edges() -> List[CrossRepoEdge]:
    """One chain hop, plus three callers converging on one hub."""
    edges = [
        CrossRepoEdge(from_id=f"{CHAIN_FROM}::app.service",
            to_id=f"{CHAIN_TO}::app.handler",
            edge_type="CALLS_REMOTE",
            match=HttpMatch(service=CHAIN_TO, method="GET", path="/entry"),
            confidence=0.9,
            source="heuristic",
            evidence=f"GET http://{CHAIN_TO}/entry",
        )
    ]
    edges += [
        CrossRepoEdge(from_id=f"{caller}::app.service",
            to_id=f"{HUB}::app.handler",
            edge_type="CALLS_REMOTE",
            match=HttpMatch(service=HUB, method="GET", path="/entry"),
            confidence=0.8,
            source="heuristic",
            evidence=f"GET http://{HUB}/entry",
        )
        for caller in HUB_CALLERS
    ]
    return edges


class CountingStore:
    """A store that records every read, so a test can assert how many happened."""

    def __init__(self, inner: LocalStorage):
        self.inner = inner
        self.calls: Counter = Counter()
        self.kb_reads: List[str] = []

    def reset(self) -> None:
        self.calls.clear()
        self.kb_reads.clear()

    def __getattr__(self, name: str):
        # Anything not counted below (overviews, declarations, documents, ...)
        # is the inner store's, unchanged: the double narrows what is *measured*,
        # not what the server may call (the search engines read overviews).
        return getattr(self.inner, name)

    # --- counted reads -----------------------------------------------------

    def list_spaces(self) -> List[str]:
        self.calls["list_spaces"] += 1
        return self.inner.list_spaces()

    def read_knowledge_base(self, space_id: str) -> Optional[KnowledgeBase]:
        self.calls["read_knowledge_base"] += 1
        self.kb_reads.append(space_id)
        return self.inner.read_knowledge_base(space_id)

    def read_cross_repo_edges(self):
        self.calls["read_cross_repo_edges"] += 1
        return self.inner.read_cross_repo_edges()

    def read_space_cross_repo_edges(self, space_id: str):
        self.calls["read_space_cross_repo_edges"] += 1
        return self.inner.read_space_cross_repo_edges(space_id)

    def read_status(self, space_id: str):
        self.calls["read_status"] += 1
        return self.inner.read_status(space_id)

    def read_reverse_index(self, space_id: str):
        self.calls["read_reverse_index"] += 1
        return self.inner.read_reverse_index(space_id)

    def list_inbound_callers(self, callee_space: str) -> List[str]:
        self.calls["list_inbound_callers"] += 1
        return self.inner.list_inbound_callers(callee_space)

    def read_inbound_edges(self, callee_space: str, caller_space: str):
        self.calls["read_inbound_edges"] += 1
        return self.inner.read_inbound_edges(callee_space, caller_space)

    def read_overview(self, space_id: str):
        self.calls["read_overview"] += 1
        return self.inner.read_overview(space_id)

    def read_declarations(self, space_id: str):
        self.calls["read_declarations"] += 1
        return self.inner.read_declarations(space_id)


def _build_store(root: Path, *, sharded: bool = True, marker: str = "v1") -> LocalStorage:
    """Write the full keyspace for a 40-space corpus.

    Mirrors what `lorekeeper ingest` produces, using the production publisher so a
    bug in it fails these tests rather than being papered over by a hand-rolled
    fixture. `sharded=False` reproduces a store ingested *before* the per-space
    artifacts existed: knowledge bases plus the single global edge file, nothing
    else.
    """
    from lorekeeper.cli import _publish_cross_repo_artifacts

    store = LocalStorage(root)
    edges = _cross_repo_edges()

    for index in range(SPACE_COUNT):
        space_id = f"svc-{index:02d}"
        kb = _space_kb(space_id, marker)
        store.write_knowledge_base(kb)
        store.write_reverse_index(build_reverse_index(kb))
        store.write_status(IngestionStatus(space_id=space_id,
            repo_url=kb.repo_url,
            last_commit_sha=kb.commit_sha,
            status="completed",
            stats={"components": len(kb.components)},
        ))

    # MERGE NOTE: this wrote one bucket-root cross_repo_edges.json.
    # The document is now a per-space shard and its writer refuses an unowned
    # one, so the outbound edges are grouped by calling space here. `sharded=False`
    # still means "no inbound fragments", which is the condition the compatibility
    # path below is about - it no longer means "no shard", because the shard is now
    # the only form the document takes.
    by_caller: Dict[str, List[CrossRepoEdge]] = {}
    for edge in edges:
        by_caller.setdefault(space_of(edge.from_id), []).append(edge)
    for caller_space, owned in by_caller.items():
        store.write_cross_repo_edges(CrossRepoEdges(space_id=caller_space, edges=owned)
        )
    if sharded:
        _publish_cross_repo_artifacts(store, CrossRepoEdges(edges=edges))
    return store


@pytest.fixture
def store(tmp_path: Path) -> CountingStore:
    return CountingStore(_build_store(tmp_path))


@pytest.fixture
def server(store: CountingStore) -> LorekeeperMCPServer:
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    store.reset()  # constructing the server must not read anything
    return server


# --- (b) there is no cross-request cache ------------------------------------


def test_constructing_the_server_reads_nothing(store: CountingStore) -> None:
    """Cold start is flat in corpus size: the old boot read every space."""
    LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)

    assert store.calls == Counter()


def test_kb_cache_no_longer_exists(server: LorekeeperMCPServer) -> None:
    """The warm cache is gone as a structure, not merely bypassed.

    It had no eviction, no TTL and no invalidation, so the only safe fix was to
    stop keeping graph state between requests at all. `overviews` joined the list
    on 2026-10-09: the prose layer had kept the one-per-space overviews across
    requests as "bounded", and bounded is not the same as current.
    """
    assert not hasattr(server, "kb_cache")
    assert not hasattr(server, "traverser")
    assert not hasattr(server, "embeddings")
    assert not hasattr(server, "overviews")


def test_space_scope_narrows_what_is_queryable_without_loading_it(store: CountingStore,
) -> None:
    """`serve --space` is a scoping list, not a preload.

    Naming spaces used to mean "read these at boot"; it now means "answer only
    about these", which costs nothing until a query touches one.
    """
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store, space_scope=[QUIET, HUB]
    )
    store.reset()

    assert server.available_spaces() == sorted([HUB, QUIET])
    assert store.calls["read_knowledge_base"] == 0

    # A space that exists in the store but is outside the scope is unknown here.
    with pytest.raises(UnknownSpaceError):
        asyncio.run(server.search_components("handler", space_ids=[CHAIN_FROM]))


def test_a_space_reingested_between_two_queries_is_reflected_in_the_second(tmp_path: Path,
) -> None:
    """No restart, no invalidation step - the clause that makes this worth doing.

    The previous server read each space once at boot and never again, so a repo
    re-ingested at a new commit was invisible for the lifetime of the process:
    the incremental sync updated S3 and no reader ever noticed.
    """
    inner = _build_store(tmp_path, marker="v1")
    store = CountingStore(inner)
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)

    before = asyncio.run(server.get_component(f"{QUIET}::app.service"))
    assert before["docstring"] == "business logic v1"

    # Re-ingest that one space at a new commit, exactly as `ingest` would.
    reingested = _space_kb(QUIET, "v2")
    reingested.commit_sha = "b" * 40
    inner.write_knowledge_base(reingested)
    inner.write_reverse_index(build_reverse_index(reingested))

    after = asyncio.run(server.get_component(f"{QUIET}::app.service"))

    assert after["docstring"] == "business logic v2", ("the running server answered from stale state"
    )


def _overview(space_id: str, body: str) -> SpaceOverview:
    # Same commit every time, on purpose: see the test below.
    return SpaceOverview(space_id=space_id,
        content=f"# {space_id}\n\n{body}\n",
        provenance=ProseProvenance(source="llm", commit_sha="a" * 40, confidence=0.6),
    )


def test_an_overview_rewritten_between_two_queries_is_reflected_in_the_second(tmp_path: Path,
) -> None:
    """The overview was the one artifact left in a cross-request cache.

    The prose layer kept `self.overviews` because an overview is a few KB and there is one per
    space, so the cache was bounded by the number of spaces. Bounded was never the
    defect; never invalidated was. Found on the live store on 2026-10-09: a
    `--force` re-ingest at the *same commit* replaced a heuristic inventory with LLM
    prose, and the running server kept serving the inventory while
    `list_repositories` beside it read the fresh status. Same commit here too, so a
    cache keyed by commit would pass this test and still be wrong.
    """
    inner = _build_store(tmp_path)
    inner.write_overview(_overview(QUIET, "Structural inventory only - no model was available."))
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=CountingStore(inner))

    before = asyncio.run(server.get_space_overview(QUIET))
    assert "inventory only" in before["content"]

    # `ingest --force` at the same commit: a new overview.md, nothing else moved.
    inner.write_overview(_overview(QUIET, "Provisions the forty-seven services onto Kubernetes."))

    after = asyncio.run(server.get_space_overview(QUIET))
    assert "Provisions the forty-seven" in after["content"], ("the running server answered from stale state"
    )


def test_search_spaces_sees_an_overview_rewritten_between_two_queries(tmp_path: Path) -> None:
    """Coarse search reads the same overviews, so it had the same staleness to lose."""
    inner = _build_store(tmp_path)
    inner.write_overview(_overview(QUIET, "Structural inventory only."))
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=CountingStore(inner))
    assert [r["space_id"] for r in asyncio.run(server.search_spaces("inventory"))] == [QUIET]

    inner.write_overview(_overview(QUIET, "Provisions the services onto Kubernetes."))

    assert asyncio.run(server.search_spaces("inventory")) == []
    assert [r["space_id"] for r in asyncio.run(server.search_spaces("Kubernetes"))] == [QUIET]


# --- (a) a targeted query reads only the spaces it touches -------------------


def test_get_component_reads_one_space_out_of_forty(server: LorekeeperMCPServer, store: CountingStore
) -> None:
    """A component with no cross-space neighbour costs exactly one read."""
    payload = asyncio.run(server.get_component(f"{QUIET}::app.service"))

    assert payload["id"] == f"{QUIET}::app.service"
    assert store.calls["read_knowledge_base"] == 1
    assert store.kb_reads == [QUIET]
    assert payload["space_reads"] == 1
    # ...out of forty available.
    assert len(store.inner.list_spaces()) == SPACE_COUNT


def test_get_component_reads_neighbour_spaces_and_only_those(server: LorekeeperMCPServer, store: CountingStore
) -> None:
    """Naming a cross-space caller costs one read per neighbouring space.

    Bounded by the component's degree, never by the corpus - and an endpoint still
    reported `resolved: false` therefore means "not in the store", not "we did not
    bother to look".
    """
    payload = asyncio.run(server.get_component(f"{HUB}::app.handler"))

    assert sorted(store.kb_reads) == sorted([HUB, *HUB_CALLERS])
    assert store.calls["read_knowledge_base"] == 1 + len(HUB_CALLERS)
    assert all(ref["resolved"] for ref in payload["callers"])


def test_two_hop_forward_trace_reads_only_the_space_it_crosses_into(server: LorekeeperMCPServer, store: CountingStore
) -> None:
    """A forward walk enters a second repo because an edge does, and stops there."""
    payload = asyncio.run(server.trace_dependencies([f"{CHAIN_FROM}::app.handler"], "downstream", 2)
    )

    assert store.calls["read_knowledge_base"] == 2
    assert sorted(store.kb_reads) == [CHAIN_FROM, CHAIN_TO]
    assert payload["spaces_read"] == [CHAIN_FROM, CHAIN_TO]

    # The hop across the boundary really was taken, and is labelled as a guess.
    reached = set()

    def walk(node: Dict) -> None:
        reached.add(node["id"])
        for child in node["children"]:
            walk(child)

    walk(payload["tree"])
    assert f"{CHAIN_TO}::app.handler" in reached


def test_a_forward_trace_reads_the_per_space_edge_shard_not_the_global_file(server: LorekeeperMCPServer, store: CountingStore
) -> None:
    """The last per-query cost that scaled with corpus size, removed.

    Filtering the linker's whole output to find one space's outbound edges is
    O(all edges); the per-space shard makes it one small read, so a
    forward walk is O(spaces touched) in edges as well as in knowledge bases.
    """
    asyncio.run(server.trace_dependencies([f"{CHAIN_FROM}::app.handler"], "downstream", 3))

    assert store.calls["read_cross_repo_edges"] == 0
    assert store.calls["read_space_cross_repo_edges"] == 2


def test_a_forward_only_query_never_parses_reverse_artifacts(server: LorekeeperMCPServer, store: CountingStore
) -> None:
    """They are separate objects for exactly this reason."""
    asyncio.run(server.trace_dependencies([f"{CHAIN_FROM}::app.handler"], "downstream", 3))

    assert store.calls["read_reverse_index"] == 0
    assert store.calls["list_inbound_callers"] == 0
    assert store.calls["read_inbound_edges"] == 0


def test_find_call_chain_reads_only_the_spaces_on_the_path(server: LorekeeperMCPServer, store: CountingStore
) -> None:
    """Path finding expands across a boundary; it does not scan for one."""
    chain = asyncio.run(server.get_call_chain(f"{CHAIN_FROM}::app.handler", f"{CHAIN_TO}::app.store")
    )

    # svc-00 handler -> service =CALLS_REMOTE=> svc-01 handler -> service -> store
    assert chain == [
        "app.handler", "app.service", "app.handler", "app.service", "app.store"
    ]
    assert sorted(set(store.kb_reads)) == [CHAIN_FROM, CHAIN_TO]


def test_an_unknown_space_is_rejected_without_reading_a_knowledge_base(server: LorekeeperMCPServer, store: CountingStore
) -> None:
    """A typo is still an error, decided from a listing rather than a load."""
    with pytest.raises(UnknownSpaceError):
        asyncio.run(server.search_components("handler", space_ids=["svc-99"]))

    assert store.calls["read_knowledge_base"] == 0


def test_search_scoped_to_spaces_reads_only_those(server: LorekeeperMCPServer, store: CountingStore
) -> None:
    """Naming spaces makes search O(spaces named) instead of O(corpus)."""
    payload = asyncio.run(server.search_components("handler", space_ids=[QUIET, HUB])
    )

    assert store.calls["read_knowledge_base"] == 2
    assert sorted(store.kb_reads) == sorted([QUIET, HUB])
    assert payload["coverage"]["space_reads"] == 2
    assert {r["space_id"] for r in payload["results"]} == {QUIET, HUB}


def test_get_file_components_scoped_to_one_space_reads_one_space(server: LorekeeperMCPServer, store: CountingStore
) -> None:
    results = asyncio.run(server.get_file_components("app/service.py", space_id=QUIET)
    )

    assert [r["id"] for r in results] == [f"{QUIET}::app.service"]
    assert store.calls["read_knowledge_base"] == 1


# --- (c) reverse queries are COMPLETE, from artifacts written at ingest -------


def test_blast_radius_returns_the_complete_caller_set(server: LorekeeperMCPServer, store: CountingStore
) -> None:
    """The caller set is asserted by equality, not by "the count looks low".

    A low read count with a truncated answer would be the worst possible outcome
    for "what breaks if I change this?" - an under-report is indistinguishable
    from "nothing calls it".
    """
    payload = asyncio.run(server.get_component(f"{HUB}::app.handler"))

    assert {ref["id"] for ref in payload["callers"]} == {
        f"{caller}::app.service" for caller in HUB_CALLERS
    }
    # Cross-space callers keep the provenance their edges were written with.
    for ref in payload["callers"]:
        assert ref["edge_type"] == "CALLS_REMOTE"
        assert ref["source"] == "heuristic"
        assert ref["confidence"] == 0.8


def test_blast_radius_is_complete_from_inbound_fragments_alone(tmp_path: Path,
) -> None:
    """With every outbound shard gone, the per-pair fragments must still answer.

    This is the test that proves the fragments are load-bearing: without them a
    lazy reverse query would return only the callers that happen to live in the
    one space it read, i.e. none of these three.

    MERGE NOTE: this deleted the bucket-root cross_repo_edges.json.
    Per-space shards replaced that, so *those* are what gets removed here
    - otherwise the shard-scan compatibility path could answer and the fragments
    would no longer be the thing under test.
    """
    inner = _build_store(tmp_path, sharded=True)
    for shard in (tmp_path / "spaces").glob("*/cross_repo_edges.json"):
        shard.unlink()

    store = CountingStore(inner)
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)

    payload = asyncio.run(server.get_component(f"{HUB}::app.handler"))

    assert {ref["id"] for ref in payload["callers"]} == {
        f"{caller}::app.service" for caller in HUB_CALLERS
    }
    assert store.calls["read_inbound_edges"] == len(HUB_CALLERS)
    # Still only the hub plus its three callers, out of forty spaces.
    assert store.calls["read_knowledge_base"] == 1 + len(HUB_CALLERS)


def test_multi_hop_upstream_trace_is_complete_across_repo_boundaries(server: LorekeeperMCPServer, store: CountingStore
) -> None:
    """Two hops up from the hub: three remote callers, then their own handlers."""
    payload = asyncio.run(server.trace_dependencies([f"{HUB}::app.handler"], "upstream", 2)
    )

    reached = set()

    def walk(node: Dict) -> None:
        reached.add(node["id"])
        for child in node["children"]:
            walk(child)

    walk(payload["tree"])

    expected = {f"{HUB}::app.handler"}
    expected |= {f"{c}::app.service" for c in HUB_CALLERS}
    expected |= {f"{c}::app.handler" for c in HUB_CALLERS}
    assert reached == expected
    assert payload["complete"] is True
    # Four spaces read out of forty, and every one of them is on the answer.
    assert sorted(set(store.kb_reads)) == sorted([HUB, *HUB_CALLERS])


def test_the_materialized_reverse_index_is_what_answers_intra_space_callers(tmp_path: Path,
) -> None:
    """`reverse_index.json` is read, not decorative.

    The space here has an empty forward `call_graph`, so the only possible source
    of an intra-space caller is the object written at ingest. If the read path
    ignored it, this returns no callers.
    """
    store = LocalStorage(tmp_path)
    kb = _space_kb("solo")
    kb.call_graph = {}
    store.write_knowledge_base(kb)
    store.write_reverse_index(ReverseIndex(space_id="solo",
        callers={"solo::app.service": ["solo::app.handler"]},
    ))

    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    payload = asyncio.run(server.get_component("solo::app.service"))

    assert [ref["id"] for ref in payload["callers"]] == ["solo::app.handler"]


def test_reverse_queries_still_work_against_a_store_with_no_fragments(tmp_path: Path,
) -> None:
    """A corpus ingested before fragments existed must not lose callers.

    The fallback reads the global edge file, which is complete but O(all edges) to
    parse - correctness first, and the cost is visible in the read counts.
    """
    inner = _build_store(tmp_path, sharded=False)
    store = CountingStore(inner)
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)

    payload = asyncio.run(server.get_component(f"{HUB}::app.handler"))

    assert {ref["id"] for ref in payload["callers"]} == {
        f"{caller}::app.service" for caller in HUB_CALLERS
    }
    assert store.calls["read_inbound_edges"] == 0
    # The compatibility path scans the per-space shards (there is no global
    assert store.calls["read_space_cross_repo_edges"] >= len(HUB_CALLERS)
    assert store.calls["read_knowledge_base"] == 1 + len(HUB_CALLERS)


def test_a_fragment_era_space_nobody_calls_does_not_scan_the_corpus(tmp_path: Path,
) -> None:
    """In a store whose link step writes fragments, "no fragment" means
    "no caller" - the answer - not "go and read every other shard to check".

    Only `status.json` decides it: the space's own link record proves the store
    is fragment-era. One 2 KB read replaces one shard read per space in the
    corpus (46 reads and ~1.3 s per trace on the 47-space train-ticket store).
    """
    inner = _build_store(tmp_path)
    inner.write_status(IngestionStatus(space_id=QUIET,
        repo_url=f"https://example.com/{QUIET}.git",
        last_commit_sha="a" * 40,
        status="completed",
        stats={"components": 3, "cross_repo_link": "linked",
               "cross_repo_link_hyperspace": "hs"},
    ))
    store = CountingStore(inner)
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)

    payload = asyncio.run(server.trace_dependencies([f"{QUIET}::app.handler"], "upstream", 3))

    assert payload["tree"]["children"] == []
    assert payload["complete"] is True
    assert store.calls["read_status"] == 1
    # Its own outbound shard, folded when the space loaded - and no other.
    assert store.calls["read_space_cross_repo_edges"] == 1


def test_a_space_without_a_link_record_still_gets_the_compatibility_scan(tmp_path: Path,
) -> None:
    """The gate is evidence-based: no link record, no assumption. The fixture's
    statuses carry none, so the quiet space still pays the scan - the legacy
    store's correctness is untouched."""
    store = CountingStore(_build_store(tmp_path))
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)

    asyncio.run(server.trace_dependencies([f"{QUIET}::app.handler"], "upstream", 3))

    assert store.calls["read_status"] == 1
    assert store.calls["read_space_cross_repo_edges"] == SPACE_COUNT


def test_a_pending_edge_does_not_break_the_no_fragment_reverse_path(tmp_path: Path,
) -> None:
    """An upstream walk must survive a seam whose target was never resolved.

    A pending edge records that a seam exists and carries no `to_id`, so filtering
    the scanned shards by callee space dereferenced None and *every* upstream trace
    raised - on exactly the store that has no inbound fragments, which is the only
    path that scans shards. The resolved callers must still arrive.
    """
    inner = _build_store(tmp_path, sharded=False)
    inner.write_cross_repo_edges(CrossRepoEdges(space_id=QUIET, edges=[
        CrossRepoEdge(from_id=f"{QUIET}::app.service",
            to_id=None,
            edge_type="CALLS_REMOTE",
            match=HttpMatch(service="never-ingested", method="POST", path="/pending"),
            confidence=0.5,
            source="heuristic",
            evidence="POST http://never-ingested/pending",
        )
    ]))
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=CountingStore(inner)
    )

    payload = asyncio.run(server.trace_dependencies([f"{HUB}::app.handler"], "upstream", 1)
    )

    assert {child["id"] for child in payload["tree"]["children"]} == {
        f"{caller}::app.service" for caller in HUB_CALLERS
    }


# --- amendment (i): `cli search` was a second eager-load-everything path -----


def _run_search(store: CountingStore, monkeypatch, *args: str):
    """Invoke `lorekeeper search` against a counting store instead of S3."""
    from click.testing import CliRunner

    from lorekeeper.cli import cli

    monkeypatch.setattr("lorekeeper.cli.S3Storage", lambda **kwargs: store)
    result = CliRunner().invoke(cli, ["search", *args])
    assert result.exit_code == 0, result.output
    return result


def test_cli_search_keeps_only_the_rows_it_prints(store: CountingStore, monkeypatch
) -> None:
    """Fixing only the MCP server would have left this path loading everything.

    An unfiltered substring search still has to visit every space - there is
    nowhere else to look without a vector index - but each is read exactly once and only the
    printed rows are retained, while the true match count is still reported.
    """
    result = _run_search(store, monkeypatch, "handler", "--limit", "3")

    assert store.calls["read_knowledge_base"] == SPACE_COUNT
    assert len(set(store.kb_reads)) == SPACE_COUNT, "a space was read twice"
    assert f"Found {SPACE_COUNT} results" in result.output
    assert result.output.count("app.handler") == 3


def test_cli_search_scoped_to_one_space_reads_one_space(store: CountingStore, monkeypatch
) -> None:
    """`--space-id` no longer defaults to "every space in the bucket"."""
    _run_search(store, monkeypatch, "handler", "--space-id", QUIET)

    assert store.kb_reads == [QUIET]
    assert store.calls["list_spaces"] == 0


# --- the ingest-side builders ------------------------------------------------


def test_build_reverse_index_records_only_intra_space_pairs() -> None:
    """A cross-space callee must not land in a space's own reverse index.

    It belongs in an inbound fragment: this space cannot know, and must not claim,
    who calls into another repo.
    """
    kb = _space_kb("own")
    kb.call_graph = dict(kb.call_graph)
    kb.call_graph["own::app.service"] = ["own::app.store", "other::app.handler"]

    index = build_reverse_index(kb)

    assert index.space_id == "own"
    assert index.callers == {
        "own::app.service": ["own::app.handler"],
        "own::app.store": ["own::app.service"],
    }


def test_build_reverse_index_populates_doc_maps_and_leaves_code_spaces_empty() -> None:
    """The three doc reverse maps are the inversions of the KB's typed fields.

    Verified properties:
    - inversion direction: forward parent->[children] yields contained_by child->[parents]
      and similarly for references->referenced_by and described_by->describes;
    - sorted keys and sorted id lists (deterministic output for diffing);
    - a code-space KB (no doc typed fields) yields all three maps {}.
    """
    # --- code space: all three maps must be empty ---
    code_kb = _space_kb("svc")
    code_index = build_reverse_index(code_kb)
    assert code_index.contained_by == {}
    assert code_index.referenced_by == {}
    assert code_index.describes == {}

    # --- doc space: inversion direction, sort, and multi-entry handling ---
    doc_space = "wiki@confluence"
    collection_a = f"{doc_space}::collection.A"
    collection_b = f"{doc_space}::collection.B"
    page_1 = f"{doc_space}::page.1"
    page_2 = f"{doc_space}::page.2"
    page_3 = f"{doc_space}::page.3"
    desc_a = f"{doc_space}::collection.A.description"

    doc_kb = KnowledgeBase(space_id=doc_space,
        repo_url="https://example.atlassian.net/wiki",
        commit_sha="d" * 40,
        kind="docs",
        components=[],
        contains={
            collection_a: [page_1, page_2],
            collection_b: [page_3],
        },
        references={
            page_1: [page_2, page_3],
        },
        described_by={
            collection_a: [desc_a],
        },
    )
    doc_index = build_reverse_index(doc_kb)

    # contains inversion: each child maps to its parent(s), sorted
    assert doc_index.contained_by == {
        page_1: [collection_a],
        page_2: [collection_a],
        page_3: [collection_b],
    }
    # references inversion: each target maps to its referencing page(s)
    assert doc_index.referenced_by == {
        page_2: [page_1],
        page_3: [page_1],
    }
    # described_by inversion: each description maps to its collection(s)
    assert doc_index.describes == {
        desc_a: [collection_a],
    }
    # keys and value lists are sorted (verified on a multi-entry case)
    assert list(doc_index.contained_by.keys()) == sorted([page_1, page_2, page_3])
    assert list(doc_index.referenced_by.keys()) == sorted([page_2, page_3])


def test_group_inbound_edges_keys_by_callee_and_caller_space() -> None:
    """One fragment per (callee space, caller space) pair; intra-space skipped."""
    edges = _cross_repo_edges() + [
        CrossRepoEdge(from_id="svc-00::app.handler",
            to_id="svc-00::app.store",
            edge_type="CALLS_REMOTE",
            match=HttpMatch(service="svc-00", method="GET", path="/store"),
            confidence=1.0,
            source="ast",
        )
    ]

    grouped = group_inbound_edges(edges)

    assert (CHAIN_TO, CHAIN_FROM) in grouped
    assert set(grouped) == {(CHAIN_TO, CHAIN_FROM)} | {
        (HUB, caller) for caller in HUB_CALLERS
    }
    # Provenance travels into the fragment, so a reverse answer stays labelled.
    assert grouped[(HUB, HUB_CALLERS[0])][0].confidence == 0.8


def test_ingest_writes_the_artifacts_a_lazy_reverse_query_needs(tmp_path: Path, monkeypatch
) -> None:
    """The writer is wired into `ingest`, not just available as a function.

    Without this the read path would be correct and the objects it depends on would
    never exist - and the fallback would quietly hide it.
    """
    from click.testing import CliRunner

    from lorekeeper.cli import cli

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "calc.py").write_text("def add(a, b):\n"
        "    return a + b\n"
        "\n"
        "def total(x):\n"
        "    return add(x, 1)\n"
    )

    store = LocalStorage(tmp_path / "kb")
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "test-bucket")
    monkeypatch.setattr("lorekeeper.cli.S3Storage", lambda **kwargs: store)
    store.write_hyperspace(Hyperspace(id="solo", name="solo"))

    # MERGE NOTE: --hyperspace is required for the link step to run
    # at all - the hyperspace is the linking boundary and a space in none
    # gets no cross-repo edges (and so no shard). Without it this test asserted on a
    # shard that the merged pipeline correctly declines to write.
    result = CliRunner().invoke(cli,
        [
            "ingest", str(repo), "--space-id", "repo",
            "--hyperspace", "solo", "--no-embeddings",
        ],
    )
    assert result.exit_code == 0, result.output

    index = store.read_reverse_index("repo")
    assert index is not None, "ingest did not write spaces/repo/reverse_index.json"
    # MERGE NOTE: the IDs were spelled out as "repo::calc.add".
    # A signature discriminator was appended to callable IDs, so they now read
    # "repo::calc.add#2". Derived from the KB - the property is that the reverse
    # index inverts the call graph, not that IDs have a given shape.
    kb = store.read_knowledge_base("repo")
    by_name = {c.name: c.id for c in kb.components}
    assert index.callers == {by_name["add"]: [by_name["total"]]}

    # The space is in a hyperspace, so the linker wrote its outbound shard - empty,
    # because a one-space hyperspace has nothing to link to.
    shard = store.read_space_cross_repo_edges("repo")
    assert shard is not None and shard.edges == []


def test_publishing_fragments_retracts_ones_the_edges_no_longer_justify(tmp_path: Path,
) -> None:
    """A stale fragment would report a caller that no longer calls.

    Only the caller space writes `from_<caller>.json`, so it is also the only thing
    that can say the edge is gone.
    """
    from lorekeeper.cli import _publish_cross_repo_artifacts

    store = LocalStorage(tmp_path)
    edges = _cross_repo_edges()

    written, retracted = _publish_cross_repo_artifacts(store, CrossRepoEdges(edges=edges)
    )
    assert (written, retracted) == (1 + len(HUB_CALLERS), 0)
    assert store.list_inbound_callers(HUB) == sorted(HUB_CALLERS)

    # svc-30 stops calling the hub.
    remaining = [e for e in edges if not e.from_id.startswith("svc-30")]
    written, retracted = _publish_cross_repo_artifacts(store, CrossRepoEdges(edges=remaining)
    )

    assert retracted == 1
    assert store.list_inbound_callers(HUB) == ["svc-10", "svc-20"]
    assert store.read_inbound_edges(HUB, "svc-30") is None


# --- a component's untargeted seams, at no extra read -----------------------


def _store_with_seams(tmp_path: Path) -> CountingStore:
    """QUIET's service makes three calls no hop can follow, plus a topic site:
    a placeholder host, an identity with no route in scope, and no identity."""
    from lorekeeper.models.schema import TopicMatch

    inner = _build_store(tmp_path)
    caller = f"{QUIET}::app.service"
    inner.write_cross_repo_edges(CrossRepoEdges(space_id=QUIET, edges=[
        CrossRepoEdge(from_id=caller,
            to_id=None,
            edge_type="CALLS_REMOTE",
            match=HttpMatch(method="POST", path="/api/v1/orders",
                placeholder="${ORDER_SERVICE_URL}",
            ),
            confidence=0.0,
            source="ast",
            evidence="unresolved: POST http://${ORDER_SERVICE_URL}/api/v1/orders - host is "
            "the placeholder ${ORDER_SERVICE_URL}, no literal identity",
        ),
        CrossRepoEdge(from_id=caller,
            to_id=None,
            edge_type="CALLS_REMOTE",
            match=HttpMatch(service="never-ingested", method="GET", path="/pending"),
            confidence=0.0,
            source="heuristic",
            evidence="pending: GET http://never-ingested/pending (service 'never-ingested' "
            "has no matching route in scope)",
        ),
        # The remainder: no identity at all, so `pending` with `service` null -
        # told apart from the one above by `service`, not by a third status.
        CrossRepoEdge(from_id=caller,
            to_id=None,
            edge_type="CALLS_REMOTE",
            match=HttpMatch(method="GET", path="/api/local"),
            confidence=0.0,
            source="heuristic",
            evidence="GET /api/local",
        ),
        # Not an HTTP seam: a topic site is its own population and stays out.
        CrossRepoEdge(from_id=caller,
            to_id=None,
            edge_type="EMITS",
            match=TopicMatch(topic="{topic}", raw="{topic}", client_type="kafka"),
            confidence=0.0,
            source="ast",
            evidence="pending: topic {topic} is not a literal (unresolved value)",
        ),
    ]))
    return CountingStore(inner)


def _seams_server(tmp_path: Path):
    store = _store_with_seams(tmp_path)
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    store.reset()
    return server, store


def test_get_component_shows_its_placeholder_seam_as_unresolved_naming_its_variable(
    tmp_path: Path,
) -> None:
    """The done-when: the call surfaces with `status: unresolved` and its variable -
    from the shard the fold already reads, so `space_reads` does not move."""
    server, store = _seams_server(tmp_path)

    payload = asyncio.run(server.get_component(f"{QUIET}::app.service"))

    assert payload["seams"] == [
        {
            "method": "POST",
            "service": None,
            "target": "http://${ORDER_SERVICE_URL}/api/v1/orders",
            "status": "unresolved",
            "variable": "ORDER_SERVICE_URL",
            "placeholder": "${ORDER_SERVICE_URL}",
            "evidence": "unresolved: POST http://${ORDER_SERVICE_URL}/api/v1/orders - host is "
            "the placeholder ${ORDER_SERVICE_URL}, no literal identity",
            "source": "ast",
            "tried": [],  # nothing was attempted for any of the three
        },
        {
            "method": "GET",
            "service": "never-ingested",
            "target": "http://never-ingested/pending",
            "status": "pending",
            "variable": None,
            "placeholder": None,
            "evidence": "pending: GET http://never-ingested/pending (service 'never-ingested' "
            "has no matching route in scope)",
            "source": "heuristic",
            "tried": [],  # nothing was attempted for any of the three
        },
        {
            "method": "GET",
            "service": None,
            "target": "/api/local",
            "status": "pending",
            "variable": None,
            "placeholder": None,
            "evidence": "GET /api/local",
            "source": "heuristic",
            "tried": [],  # nothing was attempted for any of the three
        },
    ]
    assert payload["space_reads"] == 1
    assert store.kb_reads == [QUIET]
    # Zero additional reads of any kind: the same lookup over the same store
    # without the seams costs exactly the same calls.
    control = CountingStore(_build_store(tmp_path / "control"))
    control_server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=control)
    control.reset()
    asyncio.run(control_server.get_component(f"{QUIET}::app.service"))
    assert store.calls == control.calls


def test_get_component_always_carries_a_seams_list(server: LorekeeperMCPServer) -> None:
    payload = asyncio.run(server.get_component(f"{CHAIN_FROM}::app.service"))

    assert payload["seams"] == []


def test_a_downstream_trace_attaches_seams_only_to_the_nodes_that_have_them(
    tmp_path: Path,
) -> None:
    """Flagless byte-identity: a node with no seam carries no key, and upstream
    traces never do - so every existing trace's payload is unchanged."""
    server, store = _seams_server(tmp_path)

    payload = asyncio.run(server.trace_dependencies([f"{QUIET}::app.handler"], "downstream", 3))

    root = payload["tree"]
    assert "seams" not in root
    [service] = root["children"]
    assert service["id"] == f"{QUIET}::app.service"
    assert [(s["status"], s["service"], s["variable"]) for s in service["seams"]] == [
        ("unresolved", None, "ORDER_SERVICE_URL"),
        ("pending", "never-ingested", None),
        ("pending", None, None),
    ]
    [store_node] = service["children"]
    assert "seams" not in store_node
    assert payload["space_reads"] == 1
    assert store.calls["read_space_cross_repo_edges"] == 1

    upstream = asyncio.run(server.trace_dependencies([f"{QUIET}::app.store"], "upstream", 3))

    def keys(node: Dict) -> set:
        return {"seams" in node} | set().union(*(keys(c) for c in node["children"]))

    assert keys(upstream["tree"]) == {False}
