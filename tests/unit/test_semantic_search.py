"""Semantic search through the S3 Vectors index.

The server holds no vectors. Every test here drives the real ``S3VectorsClient``
against ``FakeS3VectorsAPI`` (tests/conftest.py), which mimics the AWS API - so
what is under test is the filter Lorekeeper *sends*, not a reimplementation of
ranking.

`search_components` returns `{"results": [...], "coverage": {...}}`:
a bare list could not report which spaces were actually searched semantically, so
top-K out of a few spaces out of forty looked like the whole answer.
"""

import asyncio
import tempfile
from pathlib import Path
from typing import Dict, List

import pytest
from botocore.exceptions import ClientError

from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import (
    Component,
    ComponentEmbedding,
    KnowledgeBase,
)
from lorekeeper.mcp_server.server import (
    LorekeeperMCPServer,
    NoKnowledgeBaseError,
    UnknownSpaceError,
)
from lorekeeper.storage.embeddings import (
    MissingResource,
    S3VectorsClient,
    build_metadata_filter,
    components_to_embed,
)
from lorekeeper.storage.local_storage import LocalStorage


def _component(name: str, space_id: str = "svc") -> Component:
    return Component(
        id=f"{space_id}::{name}",
        type="function",
        name=name,
        qualified_name=f"mod.{name}",
        file_path="mod.py",
        start_line=1,
        language="python",
        space_id=space_id,
    )


def _kb(space_id: str, components) -> KnowledgeBase:
    return KnowledgeBase(
        space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="abc123",
        components=components,
    )


def _index(fake, vectors, kind="component", component_type="function"):
    """Seed the fake index with {component_id: vector} and return the client."""
    client = S3VectorsClient(vector_bucket="vb", region="us-east-1", client=fake)
    client.put([
        ComponentEmbedding(
            component_id=cid,
            space_id=cid.split("::", 1)[0],
            kind=kind,
            component_type=component_type,
            file_path="mod.py",
            vector=vector,
        )
        for cid, vector in vectors.items()
    ])
    return client


def _server_with(components, fake=None, vectors=None):
    """Server over a real store tree, backed by the fake vector index (no S3).

    MERGE NOTE: this used to assign `server.kb_cache` directly.
    The server holds no knowledge bases between requests - they are read
    per query - so a preset cache would no longer be consulted and every test here
    would silently degrade to "no candidates". The spaces are therefore persisted to
    a real `LocalStorage` tree in the production layout, which is what the lazy path
    reads. Vectors still go only into the S3 Vectors index: no
    `embeddings.json` is written, because that object no longer exists.
    """
    store = LocalStorage(Path(tempfile.mkdtemp()))
    by_space: Dict[str, List[Component]] = {}
    for component in components:
        by_space.setdefault(component.space_id, []).append(component)
    for space_id, members in by_space.items():
        store.write_knowledge_base(_kb(space_id, members))

    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    if vectors is not None:
        server.vector_index = _index(fake, vectors)
    return server


def _search(server, *args, **kwargs):
    """Run a search and return just the result rows."""
    return asyncio.run(server.search_components(*args, **kwargs))["results"]


# --- ranking ---------------------------------------------------------------


def test_semantic_ranking_orders_by_index_distance(fake_vectors):
    """Results come back in the index's order, scored as cosine similarity."""
    server = _server_with(
        [_component("alpha"), _component("beta"), _component("gamma")],
        fake_vectors,
        {
            "svc::alpha": [1.0, 0.0, 0.0],
            "svc::beta": [0.0, 1.0, 0.0],
            "svc::gamma": [0.0, 0.0, 1.0],
        },
    )
    server._embed_query = lambda q: [0.9, 0.1, 0.0]

    results = _search(server, "anything")

    assert [r["name"] for r in results] == ["alpha", "beta", "gamma"]
    assert all(r["match"] == "semantic" for r in results)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    # Cosine similarity, not the raw distance the API returns.
    assert 0.9 < scores[0] <= 1.0


def test_top_k_is_pushed_into_the_index(fake_vectors):
    """`limit` is the index's topK, so the server never sees the rest."""
    server = _server_with(
        [_component(n) for n in ("alpha", "beta", "gamma")],
        fake_vectors,
        {
            "svc::alpha": [1.0, 0.0],
            "svc::beta": [0.9, 0.1],
            "svc::gamma": [0.0, 1.0],
        },
    )
    server._embed_query = lambda q: [1.0, 0.0]

    payload = asyncio.run(server.search_components("x", limit=1))

    assert len(payload["results"]) == 1
    assert fake_vectors.queries[-1]["topK"] == 1
    # The cap is reported. With topK pushed into the index the true total
    # is unknowable here, so `truncated` is set and the total is flagged inexact
    # rather than presenting one hit as the whole answer.
    assert payload["coverage"]["truncated"] is True
    assert payload["coverage"]["total_matches_is_exact"] is False


# --- filter pushdown -------------------------------------------------------


def test_component_type_filter_reaches_the_index(fake_vectors):
    """The metadata exists so the filter is evaluated server-side."""
    func, klass = _component("handler"), _component("Widget")
    klass.type = "class"
    client = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    client.put([
        ComponentEmbedding(
            component_id="svc::handler", space_id="svc", component_type="function",
            file_path="mod.py", vector=[1.0, 0.0],
        ),
        ComponentEmbedding(
            component_id="svc::Widget", space_id="svc", component_type="class",
            file_path="mod.py", vector=[0.0, 1.0],
        ),
    ])
    server = _server_with([func, klass])
    server.vector_index = client
    server._embed_query = lambda q: [0.5, 0.5]

    results = _search(server, "x", component_type="class")

    assert [r["name"] for r in results] == ["Widget"]
    # The claim: the filter went INTO the query...
    assert fake_vectors.queries[-1]["filter"] == {
        "$and": [{"kind": {"$eq": "component"}}, {"type": {"$eq": "class"}}]
    }
    # ...and only the matching vector had its distance computed. A post-filter
    # over a full scan would have examined both.
    assert fake_vectors.examined == 1


def test_space_filter_bounds_the_vectors_examined(fake_vectors):
    """A single-space query must not touch the other spaces' vectors."""
    here, there = _component("alpha", "svc-a"), _component("alpha", "svc-b")
    server = _server_with(
        [here, there],
        fake_vectors,
        {"svc-a::alpha": [1.0, 0.0], "svc-b::alpha": [0.9, 0.1]},
    )
    server._embed_query = lambda q: [1.0, 0.0]

    results = _search(server, "x", space_ids=["svc-a"])

    assert [r["space_id"] for r in results] == ["svc-a"]
    assert fake_vectors.queries[-1]["filter"] == {
        "$and": [
            {"kind": {"$eq": "component"}},
            {"space_id": {"$eq": "svc-a"}},
        ]
    }
    assert fake_vectors.examined == 1, "the other space's vector was never scored"


def test_multiple_space_ids_become_an_in_clause():
    """Two spaces is one query with $in, not two queries or a client-side filter."""
    assert build_metadata_filter(["a", "b"], None) == {
        "$and": [
            {"kind": {"$eq": "component"}},
            {"space_id": {"$in": ["a", "b"]}},
        ]
    }


def test_component_search_always_filters_to_kind_component(fake_vectors):
    """kind is not optional: overview vectors must not pollute a lookup."""
    server = _server_with([_component("alpha")], fake_vectors, {"svc::alpha": [1.0, 0.0]})
    server._embed_query = lambda q: [1.0, 0.0]

    asyncio.run(server.search_components("x"))

    assert fake_vectors.queries[-1]["filter"] == {"kind": {"$eq": "component"}}


# --- the index client itself ------------------------------------------------


def test_a_missing_index_is_refused_and_never_created_here(fake_vectors):
    """The index is a stack resource; `ensure_index` verifies, `lorekeeper init` creates."""
    with pytest.raises(MissingResource, match="lorekeeper init"):
        S3VectorsClient(vector_bucket="vb", dimension=1536, client=fake_vectors).ensure_index()

    assert fake_vectors.indexes == {}


def test_puts_are_batched_within_the_api_limit(fake_vectors):
    """PutVectors takes at most 500 keys per request."""
    client = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    written = client.put([
        ComponentEmbedding(
            component_id=f"svc::c{i}", space_id="svc", component_type="function",
            file_path="mod.py", vector=[1.0, 0.0],
        )
        for i in range(1100)
    ])

    assert written == 1100
    assert fake_vectors.puts == [500, 500, 100]
    assert max(fake_vectors.puts) <= S3VectorsClient.BATCH_SIZE


def test_colliding_ids_are_collapsed_rather_than_rejected(fake_vectors):
    """PutVectors rejects a request with a duplicate key; IDs still collide.

    Two components sharing an ID is a real state of the pinned corpus (26 of
    them), and it must not make an ingest throw. Last wins, matching LWW - and
    the collapse has to span batches, because colliding keys can straddle one.
    """
    client = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    client.BATCH_SIZE = 2
    written = client.put([
        ComponentEmbedding(
            component_id="svc::dup", space_id="svc", component_type="function",
            file_path="a.py", vector=[1.0, 0.0],
        ),
        ComponentEmbedding(
            component_id="svc::other", space_id="svc", component_type="function",
            file_path="b.py", vector=[0.0, 1.0],
        ),
        ComponentEmbedding(
            component_id="svc::dup", space_id="svc", component_type="function",
            file_path="c.py", vector=[0.5, 0.5],
        ),
    ])

    assert written == 2
    assert set(fake_vectors.vectors) == {"svc::dup", "svc::other"}
    assert fake_vectors.vectors["svc::dup"]["metadata"]["file_path"] == "c.py"


def test_index_metadata_matches_the_design_shape(fake_vectors):
    """Metadata is {space_id, kind, type, file_path}."""
    client = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    client.put([
        ComponentEmbedding(
            component_id="svc::mod.alpha", space_id="svc", kind="component",
            component_type="function", file_path="mod.py", vector=[1.0, 0.0],
        )
    ])

    stored = fake_vectors.vectors["svc::mod.alpha"]
    assert stored["metadata"] == {
        "space_id": "svc",
        "kind": "component",
        "type": "function",
        "file_path": "mod.py",
    }


def test_empty_vectors_are_not_indexed(fake_vectors):
    """A failed embedding must not become a zero vector in a cosine index."""
    client = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    written = client.put([
        ComponentEmbedding(
            component_id="svc::broken", space_id="svc", component_type="function",
            file_path="mod.py", vector=[],
        )
    ])

    assert written == 0
    assert fake_vectors.vectors == {}


# --- what the index holds, which is not what the knowledge base says --------


def test_a_collapsed_duplicate_is_counted_not_only_logged(fake_vectors):
    """Every call succeeded, one component still has no vector of its own.

    Two components sharing an ID means `put` keeps one and drops the other, so a
    knowledge base of N components reaches the index as fewer than N vectors with
    nothing having failed. The count is the only way an operator sees that.
    """
    client = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    written = client.put([
        ComponentEmbedding(
            component_id="svc::dup", space_id="svc", component_type="function",
            file_path="a.py", vector=[1.0, 0.0],
        ),
        ComponentEmbedding(
            component_id="svc::dup", space_id="svc", component_type="function",
            file_path="b.py", vector=[0.0, 1.0],
        ),
        ComponentEmbedding(
            component_id="svc::solo", space_id="svc", component_type="function",
            file_path="c.py", vector=[0.5, 0.5],
        ),
    ])

    assert written == 2
    assert client.collapsed_keys == 1


def test_an_empty_vector_is_not_counted_as_a_collapsed_duplicate(fake_vectors):
    """A failed embedding is `embedding_failures`; the two must stay distinct."""
    client = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    client.put([
        ComponentEmbedding(
            component_id="svc::broken", space_id="svc", component_type="function",
            file_path="mod.py", vector=[],
        )
    ])

    assert client.collapsed_keys == 0


def test_the_keys_a_space_holds_are_read_in_one_paged_listing(fake_vectors):
    """One ListVectors walk, not one lookup per component."""
    client = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    client.LIST_PAGE_SIZE = 2
    client.put([
        ComponentEmbedding(
            component_id=f"svc::c{i}", space_id="svc", component_type="function",
            file_path="mod.py", vector=[1.0, 0.0],
        )
        for i in range(5)
    ])

    keys = client.keys_for_space("svc")

    assert keys == {f"svc::c{i}" for i in range(5)}
    # 5 keys at 2 per page: three pages, and no request per component.
    assert len(fake_vectors.lists) == 3
    assert [call["maxResults"] for call in fake_vectors.lists] == [2, 2, 2]


def test_another_spaces_keys_are_not_mistaken_for_this_ones(fake_vectors):
    """ListVectors takes no metadata filter, so the prefix is the space scope."""
    client = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    client.put([
        ComponentEmbedding(
            component_id="svc::alpha", space_id="svc", component_type="function",
            file_path="mod.py", vector=[1.0, 0.0],
        ),
        ComponentEmbedding(
            component_id="other::alpha", space_id="other", component_type="function",
            file_path="mod.py", vector=[0.0, 1.0],
        ),
    ])

    assert client.keys_for_space("svc") == {"svc::alpha"}


def test_no_index_yet_reads_as_no_vectors_yet(fake_vectors):
    """A prior --no-embeddings ingest leaves a KB to diff and no index to list."""
    def _missing(**kwargs):
        raise ClientError({"Error": {"Code": "NotFoundException"}}, "ListVectors")

    fake_vectors.list_vectors = _missing
    client = S3VectorsClient(vector_bucket="vb", client=fake_vectors)

    assert client.keys_for_space("svc") == set()


def test_a_listing_that_fails_for_any_other_reason_is_not_swallowed(fake_vectors):
    """Treating an unreadable index as an empty one would silently re-embed all."""
    def _throttled(**kwargs):
        raise ClientError({"Error": {"Code": "TooManyRequestsException"}}, "ListVectors")

    fake_vectors.list_vectors = _throttled
    client = S3VectorsClient(vector_bucket="vb", client=fake_vectors)

    with pytest.raises(ClientError):
        client.keys_for_space("svc")


def test_a_component_with_no_vector_is_re_embedded_however_little_it_changed():
    """The re-embed set is what the index holds, not what two KBs agree on.

    A lost vector write is invisible to a KB-to-KB diff, and the freshness gate
    stops the next run at this commit before it ever looks - so the component is
    unsearchable forever unless the absent key is itself a reason to embed.
    """
    kept, lost = _component("kept"), _component("lost")
    kb = _kb("svc", [kept, lost])

    unchanged = components_to_embed(kb, prior_kb=kb)
    assert unchanged == [], "nothing moved, so the diff alone has nothing to do"

    targets = components_to_embed(kb, prior_kb=kb, indexed_ids={kept.id})

    assert [c.id for c in targets] == [lost.id]


# --- fallback --------------------------------------------------------------


def test_falls_back_to_substring_without_a_vector_index():
    """No index configured => substring matching, no scores."""
    server = _server_with([_component("alpha"), _component("beta")])
    assert server.vector_index is None

    results = _search(server, "beta")

    assert [r["name"] for r in results] == ["beta"]
    assert results[0]["match"] == "substring"
    assert "score" not in results[0]


def test_falls_back_to_substring_when_query_embed_fails(fake_vectors):
    """Index present but the query can't be embedded => substring fallback."""
    server = _server_with([_component("alpha")], fake_vectors, {"svc::alpha": [1.0, 0.0]})
    server._embed_query = lambda q: None  # simulate Bedrock unavailable

    payload = asyncio.run(server.search_components("alpha"))

    assert [r["name"] for r in payload["results"]] == ["alpha"]
    assert payload["results"][0]["match"] == "substring"
    assert not fake_vectors.queries, "no vector query was attempted"
    # The failure is reported, not hidden behind results that look semantic.
    assert payload["coverage"]["semantic_query_embedded"] is False
    assert payload["coverage"]["spaces_semantic"] == []


def test_falls_back_to_substring_when_the_index_errors(fake_vectors):
    """An unreachable index degrades; it does not raise out of the tool."""
    server = _server_with([_component("alpha")], fake_vectors, {"svc::alpha": [1.0, 0.0]})
    server._embed_query = lambda q: [1.0, 0.0]

    def _boom(**kwargs):
        raise RuntimeError("index unavailable")

    fake_vectors.query_vectors = _boom

    results = _search(server, "alpha")

    assert [r["name"] for r in results] == ["alpha"]
    assert results[0]["match"] == "substring"


def test_a_seed_from_an_unloaded_space_is_skipped_not_raised(fake_vectors):
    """The index can name a component this server has not loaded (coverage reports it)."""
    server = _server_with([_component("alpha")], fake_vectors, {
        "svc::alpha": [1.0, 0.0],
        "other::ghost": [0.99, 0.01],
    })
    server._embed_query = lambda q: [1.0, 0.0]

    payload = asyncio.run(server.search_components("x"))

    assert [r["id"] for r in payload["results"]] == ["svc::alpha"]
    # Coverage reports the gap: the ghost seed was counted, not hidden.
    assert payload["coverage"]["seeds_skipped_unloaded"] == 1


# --- what the S3 Vectors index removed --------------------------------------


def test_the_server_holds_no_vectors():
    """The whole point: nothing accumulates vectors in the query tier."""
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None))

    assert not hasattr(server, "embeddings")
    assert not hasattr(server, "overview_embeddings")


def test_the_json_vector_blob_is_gone():
    """`embeddings.json` was the vector store, not a backup of it."""
    from lorekeeper.storage import s3_storage

    for backend in (s3_storage.S3Storage, LocalStorage):
        assert not hasattr(backend, "write_embeddings")
        assert not hasattr(backend, "read_embeddings")


def test_no_backing_store_is_asked_for_a_vector():
    """S3 Vectors is the only place a vector is stored, so the read surface
    declares no vector reader for a backend to satisfy."""
    from lorekeeper.mcp_server.server import KnowledgeStore

    assert "read_embeddings" not in vars(KnowledgeStore)


def test_the_placeholder_scan_is_gone():
    """`SemanticSearchService` and the module-level cosine went with it."""
    from lorekeeper.storage import embeddings

    assert not hasattr(embeddings, "SemanticSearchService")
    assert not hasattr(embeddings, "cosine_similarity")


# --- partial vector coverage is reported, not silently short-circuited


def test_partial_vector_coverage_falls_back_per_space_and_reports_it(fake_vectors):
    """One space of three is indexed: the other two still get substring matches.

    Previously the semantic path returned as soon as it had any hit, so top-K from
    the single embedded space was the whole answer and the other spaces were never
    searched - and nothing said so.

    MERGE NOTE: this expressed "this space has vectors" by seeding
    vectors. The same condition is now set up by seeding only one space into the
    *index*, and coverage is derived from which spaces the index answered for. The
    property is unchanged.
    """
    server = _server_with(
        [
            _component("load_bids", "embedded"),
            _component("load_bids", "plain-a"),
            _component("load_bids", "plain-b"),
        ],
        fake_vectors,
        {"embedded::load_bids": [1.0, 0.0]},
    )
    server._embed_query = lambda q: [1.0, 0.0]

    payload = asyncio.run(server.search_components("load_bids"))

    coverage = payload["coverage"]
    assert coverage["spaces_semantic"] == ["embedded"]
    assert coverage["spaces_substring_only"] == ["plain-a", "plain-b"]
    assert coverage["complete_semantic_coverage"] is False
    assert coverage["spaces_searched"] == ["embedded", "plain-a", "plain-b"]

    # All three spaces contributed a hit - the two without vectors were not skipped.
    by_space = {r["space_id"]: r["match"] for r in payload["results"]}
    assert by_space == {
        "embedded": "semantic",
        "plain-a": "substring",
        "plain-b": "substring",
    }


def test_full_vector_coverage_is_reported_as_complete(fake_vectors):
    """With every space indexed, coverage says so - the honest positive case."""
    server = _server_with(
        [_component("alpha")], fake_vectors, {"svc::alpha": [1.0, 0.0]}
    )
    server._embed_query = lambda q: [1.0, 0.0]

    coverage = asyncio.run(server.search_components("alpha"))["coverage"]

    assert coverage["complete_semantic_coverage"] is True
    assert coverage["spaces_substring_only"] == []


def test_substring_results_are_ranked_not_insertion_ordered(tmp_path):
    """An exact name match outranks a match buried in a docstring."""
    buried = _component("unrelated")
    buried.docstring = "calls the alpha helper"
    exact = _component("alpha")
    server = _server_with([buried, exact])

    results = _search(server, "alpha")

    assert [r["name"] for r in results] == ["alpha", "unrelated"]


# --- an unknown space_id is an error, never an empty answer -----------------


def test_unknown_space_id_raises_instead_of_returning_empty(tmp_path):
    """A typo'd space must not read as "this code does not exist"."""
    server = _server_with([_component("alpha")])

    with pytest.raises(UnknownSpaceError) as excinfo:
        asyncio.run(server.search_components("alpha", space_ids=["typo-service"]))

    payload = excinfo.value.as_dict()["error"]
    assert payload["code"] == "unknown_space"
    assert payload["unknown_space_ids"] == ["typo-service"]
    assert payload["known_space_ids"] == ["svc"]


def test_partly_unknown_space_list_still_errors(tmp_path):
    """One good space does not license silently dropping the bad one."""
    server = _server_with([_component("alpha")])

    with pytest.raises(UnknownSpaceError) as excinfo:
        asyncio.run(server.search_components("alpha", space_ids=["svc", "nope"]))

    assert excinfo.value.as_dict()["error"]["unknown_space_ids"] == ["nope"]


def test_search_with_no_store_configured_is_an_error():
    """No store is a different answer from "nothing matched"."""
    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None))

    with pytest.raises(NoKnowledgeBaseError):
        asyncio.run(server.search_components("anything"))


def test_search_against_an_empty_store_is_an_error(tmp_path):
    """A store with no spaces at all is also not "nothing matched"."""
    server = LorekeeperMCPServer(
        LorekeeperConfig(s3_kb_bucket=None), storage=LocalStorage(tmp_path)
    )

    with pytest.raises(NoKnowledgeBaseError):
        asyncio.run(server.search_components("anything"))


def test_get_file_components_rejects_unknown_space(tmp_path):
    """Same error contract on the other space-scoped tool."""
    # No eager traverser build - the graph is opened per request.
    server = _server_with([_component("alpha")])

    with pytest.raises(UnknownSpaceError):
        asyncio.run(server.get_file_components("mod.py", space_id="typo"))

    # The known space still answers.
    assert asyncio.run(server.get_file_components("mod.py", space_id="svc"))
