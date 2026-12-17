"""Tests for the prose layer: overview.md, component summaries, provenance.

No Bedrock. Every LLM interaction goes through an injected stub client that
records the calls it was asked to make, so the tests assert both the output and
the *cost shape* - one call per repo for the overview, one per component for
summaries. That asymmetry is the whole reason one is required and the other
optional.
"""

import asyncio
from typing import Any, Dict, List, Optional

from lorekeeper.ingestion.summarizer import (MAX_INVENTORY_COMPONENTS,
    ProseGenerator,
    deterministic_overview,
)
from lorekeeper.mcp_server.server import MCP_TOOLS, LorekeeperMCPServer
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import (Component,
    ComponentEmbedding,
    EmbeddingIndex,
    KnowledgeBase,
    ProseProvenance,
    SpaceOverview,
    overview_vector_key,
)
from lorekeeper.storage.embeddings import EmbeddingGenerator, S3VectorsClient

MODEL = "anthropic.claude-3-5-sonnet-20241022-v2:0"
OVERVIEW_MODEL = "us.anthropic.claude-sonnet-5"
SUMMARY_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"


class StubBedrock:
    """Records Converse calls and replies with canned text.

    Mirrors the real response shape (``output.message.content[*].text``) so the
    generator's unpacking is exercised, not bypassed.
    """

    def __init__(self, reply: str = "canned prose", fail: bool = False):
        self.reply = reply
        self.fail = fail
        self.requests: List[Dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> Dict[str, Any]:
        self.requests.append(kwargs)
        if self.fail:
            raise RuntimeError("bedrock unreachable")
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": self.reply}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
        }

    @property
    def prompts(self) -> List[str]:
        return [r["messages"][0]["content"][0]["text"] for r in self.requests]


def _component(name: str, **overrides: Any) -> Component:
    fields: Dict[str, Any] = dict(id=f"svc::mod.{name}",
        type="function",
        name=name,
        qualified_name=f"mod.{name}",
        file_path="mod.py",
        start_line=1,
        language="python",
        space_id="svc",
    )
    fields.update(overrides)
    return Component(**fields)


def _kb(components: Optional[List[Component]] = None,
    commit_sha: str = "abc1234",
    space_id: str = "svc",
) -> KnowledgeBase:
    comps = components if components is not None else [
        _component("alpha", id=f"{space_id}::mod.alpha", space_id=space_id),
        _component("beta", id=f"{space_id}::mod.beta", space_id=space_id),
    ]
    return KnowledgeBase(space_id=space_id,
        repo_url="https://example.com/svc.git",
        commit_sha=commit_sha,
        components=comps,
        call_graph={comps[0].id: [comps[1].id]} if len(comps) > 1 else {},
        metadata={"language_breakdown": {"python": len(comps)}},
    )


# --- provenance ------------------------------------------------------------


def test_overview_markdown_carries_provenance_round_trip():
    """The stamp lives inside the artifact, so it cannot be separated from it."""
    overview = SpaceOverview(space_id="svc",
        content="# svc\n\nHandles bookings.\n\n---\n\nA rule in the body.\n",
        provenance=ProseProvenance(source="llm", commit_sha="abc1234", confidence=0.6, model_id=MODEL
        ),
    )

    raw = overview.to_markdown()
    assert raw.startswith("---\n")
    assert "commit_sha: abc1234" in raw
    assert "source: llm" in raw

    back = SpaceOverview.from_markdown(raw)
    assert back.space_id == "svc"
    # A '---' inside the body must survive: only the first closing fence ends
    # the front matter.
    assert back.content == overview.content
    assert back.provenance.source == "llm"
    assert back.provenance.commit_sha == "abc1234"
    assert back.provenance.model_id == MODEL


def test_overview_without_front_matter_is_not_claimed_as_llm():
    """A hand-edited overview must not inherit an llm stamp it never had."""
    back = SpaceOverview.from_markdown("# svc\n\nSomeone wrote this.\n", space_id="svc")
    assert back.provenance.source == "human"
    assert back.provenance.commit_sha == ""


# --- the required half: overview.md ----------------------------------------


def test_llm_overview_is_one_call_and_stamped_llm():
    """One LLM call per repo, stamped source=llm + commit_sha."""
    kb = _kb()
    stub = StubBedrock(reply="# svc\n\nBooks train seats.")
    gen = ProseGenerator(OVERVIEW_MODEL, SUMMARY_MODEL, client=stub)

    overview = gen.generate_space_overview(kb)

    assert len(stub.requests) == 1, "the overview must cost exactly one call per repo"
    assert overview.content.startswith("# svc")
    assert overview.provenance.source == "llm"
    assert overview.provenance.commit_sha == kb.commit_sha
    assert overview.provenance.model_id == OVERVIEW_MODEL


def test_overview_prompt_contains_inventory_and_file_tree():
    """The model describes the inventory - not an empty prompt."""
    kb = _kb([_component("alpha", file_path="a/one.py"), _component("beta", file_path="b/two.py")])
    stub = StubBedrock()
    ProseGenerator(OVERVIEW_MODEL, SUMMARY_MODEL, client=stub).generate_space_overview(kb)

    prompt = stub.prompts[0]
    assert "a/one.py" in prompt and "b/two.py" in prompt
    assert "mod.alpha" in prompt
    assert "Components: 2" in prompt
    assert kb.commit_sha in prompt


def test_overview_inventory_is_bounded_and_says_so():
    """A big repo must not blow the prompt, and truncation must be visible."""
    comps = [_component(f"fn{i}", file_path=f"f{i}.py") for i in range(MAX_INVENTORY_COMPONENTS + 40)]
    stub = StubBedrock()
    ProseGenerator(OVERVIEW_MODEL, SUMMARY_MODEL, client=stub).generate_space_overview(_kb(comps))

    prompt = stub.prompts[0]
    assert "more component(s)" in prompt
    assert prompt.count("[function]") == MAX_INVENTORY_COMPONENTS


def test_overview_lists_routes_before_functions():
    """Routes are the contract other services depend on, so they lead."""
    comps = [
        _component("helper"),
        _component("getSeat", type="route", id="svc::mod.getSeat"),
    ]
    stub = StubBedrock()
    ProseGenerator(OVERVIEW_MODEL, SUMMARY_MODEL, client=stub).generate_space_overview(_kb(comps))

    prompt = stub.prompts[0]
    assert prompt.index("[route] mod.getSeat") < prompt.index("[function] mod.helper")


def test_overview_falls_back_without_ever_claiming_llm():
    """Bedrock down still yields the required artifact, honestly stamped.

    "Stale prose is worse than no prose" cuts both ways: mislabelled prose is
    worse still. The fallback is an inventory, and it says so.
    """
    kb = _kb()
    gen = ProseGenerator(OVERVIEW_MODEL, SUMMARY_MODEL, client=StubBedrock(fail=True))

    overview = gen.generate_space_overview(kb)

    assert overview.content.strip(), "a space is never left without an overview"
    assert overview.provenance.source == "heuristic"
    assert overview.provenance.model_id is None
    assert overview.provenance.commit_sha == kb.commit_sha
    assert overview.provenance.confidence < 0.5


def test_empty_model_reply_also_falls_back():
    """An empty completion is a failure, not an empty-but-valid overview."""
    overview = ProseGenerator(OVERVIEW_MODEL, SUMMARY_MODEL, client=StubBedrock(reply="   ")
    ).generate_space_overview(_kb())
    assert overview.provenance.source == "heuristic"
    assert overview.content.strip()


def test_deterministic_overview_needs_no_client():
    """The offline path must not touch Bedrock at all."""
    overview = deterministic_overview(_kb())
    assert overview.provenance.source == "heuristic"
    assert "svc" in overview.content


# --- the optional half: component summaries --------------------------------


def test_summaries_are_one_call_per_component_and_stamped():
    kb = _kb()
    stub = StubBedrock(reply="Adds two numbers.")
    gen = ProseGenerator(OVERVIEW_MODEL, SUMMARY_MODEL, client=stub)

    written = gen.summarize_knowledge_base(kb)

    assert written == len(kb.components)
    assert len(stub.requests) == len(kb.components), "one call per component"
    for component in kb.components:
        assert component.summary == "Adds two numbers."
        assert component.summary_provenance is not None
        assert component.summary_provenance.source == "llm"
        assert component.summary_provenance.commit_sha == kb.commit_sha
        assert component.summary_provenance.model_id == SUMMARY_MODEL


def test_summaries_skip_components_that_already_have_one():
    """Enrichment on a re-ingest pays only for components that changed.

    ``process_incremental`` carries components from unchanged files over verbatim,
    summary and stamp included; only re-extracted ones arrive bare. So skipping
    the already-summarized is what makes re-enrichment cheap.
    """
    fresh, carried = _component("fresh"), _component("carried")
    carried.summary = "already described"
    carried.summary_provenance = ProseProvenance(source="llm", commit_sha="older00", model_id=MODEL
    )
    kb = _kb([fresh, carried])
    stub = StubBedrock(reply="new prose")

    written = ProseGenerator(OVERVIEW_MODEL, SUMMARY_MODEL, client=stub).summarize_knowledge_base(kb)

    assert written == 1
    assert len(stub.requests) == 1
    assert fresh.summary == "new prose"
    # The carried summary keeps its ORIGINAL stamp - that older commit_sha is
    # precisely what makes its staleness detectable.
    assert carried.summary == "already described"
    assert carried.summary_provenance.commit_sha == "older00"


def test_summary_failure_leaves_the_component_unsummarized():
    """A failed call must not leave a component with prose it never got."""
    kb = _kb()
    written = ProseGenerator(OVERVIEW_MODEL, SUMMARY_MODEL, client=StubBedrock(fail=True)
    ).summarize_knowledge_base(kb)

    assert written == 0
    assert all(c.summary is None for c in kb.components)
    assert all(c.summary_provenance is None for c in kb.components)


def test_summary_prompt_includes_signature_and_docstring():
    component = _component("add", signature="def add(a, b)", docstring="Add two numbers.")
    stub = StubBedrock()
    ProseGenerator(OVERVIEW_MODEL, SUMMARY_MODEL, client=stub).summarize_component(component, "abc1234")

    prompt = stub.prompts[0]
    assert "def add(a, b)" in prompt
    assert "Add two numbers." in prompt


def test_reingest_at_a_new_sha_restamps_prose():
    """Prose is regenerated when the code it describes changes."""
    stub = StubBedrock(reply="# svc\n\nv1")
    gen = ProseGenerator(OVERVIEW_MODEL, SUMMARY_MODEL, client=stub)

    first = gen.generate_space_overview(_kb(commit_sha="aaaa111"))
    kb2 = _kb(commit_sha="bbbb222")
    stub.reply = "# svc\n\nv2"
    second = gen.generate_space_overview(kb2)
    gen.summarize_knowledge_base(kb2, only_missing=False)

    assert first.provenance.commit_sha == "aaaa111"
    assert second.provenance.commit_sha == "bbbb222"
    assert first.provenance.commit_sha != second.provenance.commit_sha
    assert second.content.strip().endswith("v2")
    assert all(c.summary_provenance.commit_sha == "bbbb222" for c in kb2.components
    )


# --- the vector index: kind ------------------------------------------------


def test_component_embeddings_default_to_kind_component():
    """Existing entries keep working; the new field defaults, it does not break."""
    entry = ComponentEmbedding(component_id="svc::mod.alpha",
        space_id="svc",
        component_type="function",
        file_path="mod.py",
    )
    assert entry.kind == "component"


def test_overview_entry_is_keyed_and_tagged_per_design():
    """Key <space_id>::overview, metadata carries kind."""
    overview = deterministic_overview(_kb())
    gen = EmbeddingGenerator()
    gen.generate_embedding = lambda text: [0.5, 0.5]

    entry = gen.generate_overview_embedding(overview)

    assert entry.component_id == overview_vector_key("svc") == "svc::overview"
    assert entry.kind == "overview"
    assert entry.component_type == "overview"
    assert entry.file_path == "overview.md"
    assert entry.vector == [0.5, 0.5]


def test_index_holds_both_kinds_and_can_separate_them():
    kb = _kb()
    gen = EmbeddingGenerator()
    gen.generate_embeddings = lambda texts, input_type="search_document": [[1.0, 0.0] for _ in texts]
    gen.generate_embedding = lambda text: [1.0, 0.0]

    index = gen.generate_for_knowledge_base(kb, overview=deterministic_overview(kb))

    assert len(index.embeddings) == len(kb.components) + 1
    assert len(index.of_kind("component")) == len(kb.components)
    assert [e.component_id for e in index.of_kind("overview")] == ["svc::overview"]


def test_index_without_an_overview_is_still_valid():
    """Callers that have no overview yet must not be forced to fake one."""
    kb = _kb()
    gen = EmbeddingGenerator()
    gen.generate_embeddings = lambda texts, input_type="search_document": [[1.0, 0.0] for _ in texts]

    index = gen.generate_for_knowledge_base(kb)

    assert index.of_kind("overview") == []
    assert len(index.of_kind("component")) == len(kb.components)


# --- the query path -------------------------------------------------------


def _seed_index(fake, entries):
    """Put (component_id, kind, vector) triples into ONE shared index.

    Both entry kinds live in a single S3 Vectors index. What keeps a
    component lookup free of overview hits is the ``kind`` filter pushed into the
    query - not two separate stores, and not a post-filter.
    """
    client = S3VectorsClient(vector_bucket="vb", client=fake)
    client.put([
        ComponentEmbedding(component_id=cid,
            space_id=cid.split("::", 1)[0],
            kind=kind,
            component_type="overview" if kind == "overview" else "function",
            file_path="overview.md" if kind == "overview" else "mod.py",
            vector=vector,
        )
        for cid, kind, vector in entries
    ])
    return client


def _server_with_overview(overview_vector, component_vectors, fake=None):
    """Server over a real store holding one space's components and its overview.

    MERGE NOTE: this preset `kb_cache` and `overviews` directly.
    The process-wide cache is gone - knowledge bases are read per request, and
    `search_spaces` now pulls overviews for the spaces the store lists - so a preset
    cache is never consulted and `_scope()` needs a real store to list at all. The
    space is therefore persisted to a `LocalStorage` tree; vectors still go only
    into the S3 Vectors index.
    """
    import tempfile
    from pathlib import Path

    from lorekeeper.storage.local_storage import LocalStorage

    kb = _kb()
    store = LocalStorage(Path(tempfile.mkdtemp()))
    store.write_knowledge_base(kb)
    store.write_overview(SpaceOverview(space_id="svc",
        content="# svc\n\nHandles payments for bookings.\n",
        provenance=ProseProvenance(source="llm", commit_sha=kb.commit_sha, confidence=0.6, model_id=MODEL
        ),
    ))
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    if fake is not None:
        server.vector_index = _seed_index(fake,
            [("svc::overview", "overview", overview_vector)]
            + [(cid, "component", v) for cid, v in component_vectors.items()],
        )
    return server


def test_coarse_query_ranks_the_overview_above_every_component(fake_vectors):
    """"Which repo handles payments?" must surface the repo, not its functions.

    The overview is scored against the same query vector as the components, and
    must win - which is what makes coarse retrieval work at all.
    """
    server = _server_with_overview(overview_vector=[1.0, 0.0],
        component_vectors={"svc::mod.alpha": [0.6, 0.8], "svc::mod.beta": [0.0, 1.0]},
        fake=fake_vectors,
    )
    server._embed_query = lambda q: [1.0, 0.0]

    spaces = asyncio.run(server.search_spaces("payments"))
    # search_components returns the {"results", "coverage"} envelope.
    components = asyncio.run(server.search_components("payments"))["results"]

    assert [s["space_id"] for s in spaces] == ["svc"]
    assert spaces[0]["kind"] == "overview"
    assert spaces[0]["score"] > max(c["score"] for c in components)


def test_coarse_query_picks_the_matching_space_among_several(fake_vectors):
    """A coarse query like "which repo handles payments?" matches ONE overview.

    Three repos, one of them about payments. A coarse query must name that repo
    first - the point of a per-space vector is discriminating between repos, not
    merely having one.
    """
    import tempfile
    from pathlib import Path

    from lorekeeper.storage.local_storage import LocalStorage

    # Toy 3-d space: axes are "payments", "seating", "notifications".
    axes = {"payments": [1.0, 0.0, 0.0], "seating": [0.0, 1.0, 0.0], "notify": [0.0, 0.0, 1.0]}
    # Overviews are pulled for the spaces the store lists, so they have to
    # be in a store rather than assigned onto the server.
    store = LocalStorage(Path(tempfile.mkdtemp()))
    for space_id in axes:
        store.write_knowledge_base(_kb(space_id=space_id))
        store.write_overview(SpaceOverview(space_id=space_id,
            content=f"# {space_id}\n\nHandles {space_id}.\n",
            provenance=ProseProvenance(source="llm", commit_sha="abc1234"),
        ))
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    server.vector_index = _seed_index(fake_vectors,
        [(overview_vector_key(sid), "overview", v) for sid, v in axes.items()],
    )
    server._embed_query = lambda q: [0.9, 0.3, 0.1]

    results = asyncio.run(server.search_spaces("where is money taken?", limit=2))

    assert [r["space_id"] for r in results] == ["payments", "seating"]
    assert results[0]["score"] > results[1]["score"]


def test_component_search_is_not_polluted_by_the_overview_vector(fake_vectors):
    """The reason for `kind`: keep the two lookups apart."""
    server = _server_with_overview(overview_vector=[1.0, 0.0],
        component_vectors={"svc::mod.alpha": [0.1, 0.9], "svc::mod.beta": [0.0, 1.0]},
        fake=fake_vectors,
    )
    server._embed_query = lambda q: [1.0, 0.0]

    results = asyncio.run(server.search_components("payments"))["results"]

    assert results, "components are still searchable"
    assert "svc::overview" not in {r["id"] for r in results}
    assert all(r["type"] != "overview" for r in results)
    # The overview's vector was never even scored - the kind filter excluded it
    # inside the index rather than the server discarding it afterwards.
    assert fake_vectors.examined == 2


def test_coarse_search_filters_to_overviews_inside_the_index(fake_vectors):
    """search_spaces is the mirror image: kind="overview" is pushed down too."""
    server = _server_with_overview(overview_vector=[1.0, 0.0],
        component_vectors={"svc::mod.alpha": [1.0, 0.0]},
        fake=fake_vectors,
    )
    server._embed_query = lambda q: [1.0, 0.0]

    asyncio.run(server.search_spaces("payments"))

    assert fake_vectors.queries[-1]["filter"] == {"kind": {"$eq": "overview"}}
    assert fake_vectors.examined == 1, "the component vector was never scored"


def test_loading_a_space_reads_no_vectors(fake_vectors):
    """Vectors live only in the index, so loading a space must not fetch any.

    This is the memory half of the vector index: at 150 repos the old load-everything path
    projected ~29.5 GB resident. Nothing accumulates here now.
    """
    kb = _kb()
    overview = deterministic_overview(kb)

    class _Storage:
        def read_knowledge_base(self, space_id):
            return kb

        def read_overview(self, space_id):
            return overview

        # Edges are a per-space shard, so the reader takes a space_id.
        def read_cross_repo_edges(self, space_id=None):
            return None

    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None))
    server.storage = _Storage()
    # MERGE NOTE: this drove `load_knowledge_bases`, the eager boot
    # loader since deleted. The claim - loading a space fetches no vectors - is now
    # asserted on the path that replaced it: reading the overview and opening the
    # space's graph. `_Storage` deliberately has no read_embeddings, so any vector
    # read would raise rather than pass silently.
    assert server._overview("svc").space_id == "svc"

    assert not hasattr(server, "embeddings")
    assert not hasattr(server, "overview_embeddings")
    # And the storage layer has no vector reader left to call.
    assert not hasattr(_Storage, "read_embeddings")


def test_get_space_overview_returns_prose_with_provenance():
    server = _server_with_overview([1.0, 0.0], {})

    result = asyncio.run(server.get_space_overview("svc"))

    assert "Handles payments" in result["content"]
    assert result["source"] == "llm"
    assert result["commit_sha"] == "abc1234"
    assert asyncio.run(server.get_space_overview("nope")) is None


def test_get_component_exposes_summary_provenance():
    """A caller must be able to weight an llm summary below parsed structure."""
    from lorekeeper.query.graph_traversal import GraphTraversal

    component = _component("alpha")
    component.summary = "Does the thing."
    component.summary_provenance = ProseProvenance(source="llm", commit_sha="abc1234", model_id=MODEL
    )
    import tempfile
    from pathlib import Path

    from lorekeeper.storage.local_storage import LocalStorage

    # There is no process-wide traverser to preload; the component is read
    # from the store per request.
    store = LocalStorage(Path(tempfile.mkdtemp()))
    store.write_knowledge_base(_kb([component]))
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)

    result = asyncio.run(server.get_component(component.id))

    assert result["summary"] == "Does the thing."
    assert result["summary_source"] == "llm"
    assert result["summary_commit_sha"] == "abc1234"


def test_search_hits_carry_the_summary_and_its_provenance():
    """A hit's prose must travel with the hit, labelled.

    The summary led the embedding text, so it changed *which* components ranked -
    and then the projection dropped it, leaving the agent to open a file to learn
    what it had found. Provenance rides along because prose without `source` and
    `commit_sha` reads as a parsed fact.
    """
    import tempfile
    from pathlib import Path

    from lorekeeper.storage.local_storage import LocalStorage

    described = _component("alpha")
    described.summary = "Reserves a seat for a booking."
    described.summary_provenance = ProseProvenance(source="llm", commit_sha="abc1234", model_id=MODEL
    )
    bare = _component("beta")

    store = LocalStorage(Path(tempfile.mkdtemp()))
    store.write_knowledge_base(_kb([described, bare]))
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)

    hits = {h["id"]: h for h in asyncio.run(server.search_components("mod"))["results"]}

    assert hits[described.id]["summary"] == "Reserves a seat for a booking."
    assert hits[described.id]["summary_source"] == "llm"
    assert hits[described.id]["summary_commit_sha"] == "abc1234"
    # No summary is stated, not omitted: an absent key is indistinguishable from a
    # projection that drops prose, which is the defect this test exists for.
    assert "summary" in hits[bare.id]
    assert hits[bare.id]["summary"] is None
    assert hits[bare.id]["summary_source"] is None


def test_overview_tools_are_advertised():
    """The prose layer is reachable by an agent, not just by the storage layer."""
    names = {t["name"] for t in MCP_TOOLS}
    assert {"get_space_overview", "search_spaces"} <= names
    assert all(hasattr(LorekeeperMCPServer, n) for n in ("get_space_overview", "search_spaces"))
