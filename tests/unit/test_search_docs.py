"""Doc-space vector and search behaviour over ``FakeS3VectorsAPI``.

F9's `ensure_index` guard ships alone: `dimension` and `distanceMetric` are the
only irreversible choices in the vector layer, and before the guard a changed
embedding model was accepted silently and surfaced later as a `PutVectors`
rejection partway through writing a space - behind a `status.json` that may
already claim the commit.

F2 covers both tiers of `search_components`: the semantic pass's
`kind="component"` filter is locked (it already existed), and the substring
fallback - which never reaches the index - is the regression half.
"""

import asyncio
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, get_args

import pytest

from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import (Component,
    ComponentEmbedding,
    ComponentType,
    CrossRepoEdge,
    CrossRepoEdges,
    DocumentPage,
    DocumentedBy,
    HttpMatch,
    InboundEdges,
    IngestionStatus,
    KnowledgeBase,
    PageMatch,
)
from lorekeeper.mcp_server.server import (MCP_TOOLS,
    _CODE_TYPES,
    _DOC_TYPES,
    LorekeeperMCPServer,
)
from lorekeeper.mcp_server.server import (TOOL_METHODS,
    UnknownComponentError,
)
from lorekeeper.storage.embeddings import (MissingResource,
    S3VectorsClient,
    VectorIndexMismatch,
    build_metadata_filter,
)
from lorekeeper.storage.local_storage import LocalStorage
from tests.corpus import doc_fixture


def _client(fake, dimension=1536):
    return S3VectorsClient(vector_bucket="vb", dimension=dimension, client=fake)


def _existing_index(fake, dimension=1536, metric="cosine"):
    """Pre-seed the fake with an index created by some earlier configuration."""
    fake.indexes["components"] = {
        "vectorBucketName": "vb",
        "indexName": "components",
        "dataType": "float32",
        "dimension": dimension,
        "distanceMetric": metric,
    }


# --- F9: ensure_index refuses a mismatched index -----------------------------


def test_a_mismatched_dimension_raises_before_any_write(fake_vectors):
    """A changed embedding model must fail here, not as a mid-space PutVectors."""
    _existing_index(fake_vectors, dimension=1024)

    with pytest.raises(VectorIndexMismatch, match="1024"):
        _client(fake_vectors, dimension=1536).ensure_index()

    assert fake_vectors.puts == []


def test_a_mismatched_distance_metric_alone_raises(fake_vectors):
    _existing_index(fake_vectors, dimension=1536, metric="euclidean")

    with pytest.raises(VectorIndexMismatch, match="euclidean"):
        _client(fake_vectors, dimension=1536).ensure_index()

    assert fake_vectors.puts == []


def test_a_matching_index_passes_at_the_cost_of_exactly_one_get_index(fake_vectors):
    """The check is one extra API call per ingest - the cost the decision names."""
    _existing_index(fake_vectors, dimension=1536, metric="cosine")

    _client(fake_vectors, dimension=1536).ensure_index()

    assert fake_vectors.index_gets == ["components"]


def test_an_absent_index_is_a_missing_resource_not_a_creation(fake_vectors):
    """Nothing is created on first use: the error names `lorekeeper init` instead."""
    with pytest.raises(MissingResource, match="lorekeeper init"):
        _client(fake_vectors, dimension=1536).ensure_index()

    assert fake_vectors.indexes == {}
    assert fake_vectors.puts == []


# --- the fake's filter semantics over list-valued metadata (O6, measured) ----


def test_the_fake_index_matches_lists_the_way_s3_vectors_does(fake_vectors):
    """`$eq`/`$in` are any-element; `$ne`/`$nin` the exact complement (O6).

    Without list-awareness a list-valued `genre` matches nothing, every genre
    test returns zero hits, and the cheap "fix" is making `genre` a scalar -
    which would re-decide A2. The three vectors, four filtered queries and the
    unfiltered control here are the O6 probe's, with its measured hit counts.
    """
    fake_vectors.put_vectors(vectorBucketName="vb", indexName="components", vectors=[
        {"key": "a", "data": {"float32": [1.0, 0.0]},
         "metadata": {"genre": ["runbook", "payments"]}},
        {"key": "b", "data": {"float32": [1.0, 0.0]},
         "metadata": {"genre": ["archive"]}},
        {"key": "c", "data": {"float32": [1.0, 0.0]},
         "metadata": {"genre": ["runbook", "archive"]}},
    ])

    def hits(metadata_filter):
        response = fake_vectors.query_vectors(queryVector={"float32": [1.0, 0.0]},
            topK=10, filter=metadata_filter,
        )
        return sorted(v["key"] for v in response["vectors"])

    assert hits({"genre": {"$eq": "runbook"}}) == ["a", "c"]
    assert hits({"genre": {"$in": ["runbook", "draft"]}}) == ["a", "c"]
    assert hits({"genre": {"$ne": "archive"}}) == ["a"]
    assert hits({"genre": {"$nin": ["archive", "draft"]}}) == ["a"]
    assert hits(None) == ["a", "b", "c"]


# --- genre/labels on the write path (rules 1-3), and the filter clauses ------


def _doc_chunk_entry(genre=None, labels=None, vector=None):
    return ComponentEmbedding(component_id="platform-docs@confluence::page.786433#c0",
        space_id="platform-docs@confluence",
        kind="doc_chunk",
        component_type="document",
        file_path="/wiki/spaces/ENG/pages/786433",
        vector=vector or [1.0, 0.0],
        genre=genre or [],
        labels=labels or [],
    )


def test_doc_chunk_metadata_carries_both_keys_with_the_sentinel_on_both():
    """Rule 1, as the owner amended it on 2026-08-27: the `["unlabelled"]`
    sentinel covers BOTH keys, so `$nin` behaves identically on either - and
    because S3 Vectors rejects an empty array in metadata outright (measured
    the same day), an unlabelled page's `labels` could not be `[]` anyway."""
    unlabelled = _doc_chunk_entry().to_index_metadata()
    assert unlabelled["genre"] == ["unlabelled"]
    assert unlabelled["labels"] == ["unlabelled"]

    labelled = _doc_chunk_entry(genre=["runbook"],
        labels=["runbook", "payments"],
    ).to_index_metadata()
    assert labelled["genre"] == ["runbook"]
    assert labelled["labels"] == ["runbook", "payments"]
    assert not any(isinstance(v, list) and v == [] for v in labelled.values()), \
        "an empty array never reaches the index - PutVectors rejects it"


def test_code_and_overview_vectors_carry_no_genre_or_labels_keys():
    """Rule 3's write half: the keys are per-VECTOR-kind, not per-space."""
    component = ComponentEmbedding(component_id="svc@main::mod.f#1",
        space_id="svc@main", kind="component", component_type="function",
        file_path="mod.py", vector=[1.0, 0.0],
    ).to_index_metadata()
    overview = ComponentEmbedding(component_id="platform-docs@confluence::overview",
        space_id="platform-docs@confluence", kind="overview",
        component_type="overview", file_path="overview.md", vector=[1.0, 0.0],
    ).to_index_metadata()

    for metadata in (component, overview):
        assert "genre" not in metadata and "labels" not in metadata


def test_a_genre_filter_is_pushed_into_the_index_walk(fake_vectors):
    """Q3's whole justification: correct at any corpus size because the clause
    is evaluated inside the walk, never over a full scan's output."""
    index = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    index.put([
        _doc_chunk_entry(genre=["runbook", "payments"], labels=["runbook"]),
        ComponentEmbedding(component_id="platform-docs@confluence::page.655565#c0",
            space_id="platform-docs@confluence", kind="doc_chunk",
            component_type="document", file_path="/wiki/spaces/ENG/pages/655565",
            vector=[1.0, 0.0], genre=["adr"], labels=["adr"],
        ),
    ])

    hits = index.query([1.0, 0.0], kind="doc_chunk", genre="runbook")

    assert [h.id for h in hits] == ["platform-docs@confluence::page.786433#c0"]
    # The recorded filter document is the proof of WHICH clause ran...
    recorded = fake_vectors.queries[-1]["filter"]
    assert {"genre": {"$eq": "runbook"}} in (recorded.get("$and") or [recorded])
    # ...and `examined` that it ran inside the walk: the adr chunk's distance
    # was never computed.
    assert fake_vectors.examined == 1


def test_a_label_filter_is_pushed_into_the_index_walk(fake_vectors):
    """`labels` mirrors `genre` - one clause, evaluated inside the index
    walk, matching any element of the list-valued key."""
    index = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    index.put([
        _doc_chunk_entry(genre=["runbook"], labels=["how-to", "payments"]),
        ComponentEmbedding(component_id="platform-docs@confluence::page.655565#c0",
            space_id="platform-docs@confluence", kind="doc_chunk",
            component_type="document", file_path="/wiki/spaces/ENG/pages/655565",
            vector=[1.0, 0.0], genre=["adr"], labels=["adr"],
        ),
    ])

    hits = index.query([1.0, 0.0], kind="doc_chunk", label="how-to")

    assert [h.id for h in hits] == ["platform-docs@confluence::page.786433#c0"]
    assert fake_vectors.queries[-1]["filter"] == {"$and": [
        {"kind": {"$eq": "doc_chunk"}},
        {"labels": {"$eq": "how-to"}},
    ]}


def test_a_label_filter_excludes_label_less_pages_via_the_sentinel(fake_vectors):
    """Measured live 2026-08-29: every deployed doc-chunk vector carries the
    `labels` key - `['unlabelled']` when the page has none (the 2026-08-27
    sentinel decision; S3 Vectors rejects empty arrays) - so key-absence cannot
    occur and a real-label filter excludes label-less pages by plain non-match.
    Filtering FOR the sentinel finds them, which is a feature, not a hole."""
    index = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    index.put([_doc_chunk_entry(genre=[], labels=[])])

    assert index.query([1.0, 0.0], kind="doc_chunk", label="how-to") == []

    unlabelled = index.query([1.0, 0.0], kind="doc_chunk", label="unlabelled")
    assert [h.id for h in unlabelled] == ["platform-docs@confluence::page.786433#c0"]


def test_a_label_filter_is_refused_off_the_doc_kind():
    """The same guard genre has, for the same reason: code vectors carry no
    `labels` key, so the clause would silently drop every one of them."""
    with pytest.raises(ValueError):
        build_metadata_filter(kind="component", label="how-to")


def test_a_genre_clause_outside_doc_chunks_raises_instead_of_returning_nothing():
    """Rule 3: a code vector has no `genre` key, so a clause naming it silently
    drops all of them - a quietly narrower result set, not an error. Enforced
    in the one place every filter is built."""
    from lorekeeper.storage.embeddings import build_metadata_filter

    with pytest.raises(ValueError, match="doc_chunk"):
        build_metadata_filter(genre="runbook")
    with pytest.raises(ValueError, match="doc_chunk"):
        build_metadata_filter(kind=None, genre="runbook")
    assert build_metadata_filter(kind="doc_chunk", genre="runbook") is not None


def test_file_paths_narrow_like_space_ids_one_eq_many_in():
    """(b)'s `related_to` clause, shaped now so a second widening of this
    function is not a second chance to get the `$and` assembly wrong."""
    from lorekeeper.storage.embeddings import build_metadata_filter

    one = build_metadata_filter(kind="doc_chunk",
        file_paths=["/wiki/spaces/ENG/pages/786433"],
    )
    assert {"file_path": {"$eq": "/wiki/spaces/ENG/pages/786433"}} in one["$and"]

    many = build_metadata_filter(kind="doc_chunk",
        file_paths=["/wiki/a", "/wiki/b", "/wiki/a"],
    )
    assert {"file_path": {"$in": ["/wiki/a", "/wiki/b"]}} in many["$and"]


# --- F2: a code search never returns document/collection components ----------


def _code_component(name: str, space_id: str = "svc@main") -> Component:
    return Component(id=f"{space_id}::mod.{name}",
        type="function",
        name=name,
        qualified_name=f"mod.{name}",
        file_path="mod.py",
        start_line=1,
        language="python",
        space_id=space_id,
    )


def _doc_component(page_id: str, title: str,
    space_id: str = "platform-docs@confluence",
) -> Component:
    return Component(id=f"{space_id}::page.{page_id}",
        type="document",
        name=title,
        qualified_name=f"page.{page_id}",
        file_path=f"/wiki/spaces/ENG/pages/{page_id}",
        start_line=1,
        language="confluence",
        space_id=space_id,
        stable_key=f"page.{page_id}",
        chunk_count=2,
    )


def _server_over(components: List[Component]) -> LorekeeperMCPServer:
    """Server over a real LocalStorage tree - what the lazy read path reads."""
    store = LocalStorage(Path(tempfile.mkdtemp()))
    by_space: Dict[str, List[Component]] = {}
    for component in components:
        by_space.setdefault(component.space_id, []).append(component)
    for space_id, members in by_space.items():
        store.write_knowledge_base(KnowledgeBase(space_id=space_id,
            repo_url=f"https://example.com/{space_id}",
            commit_sha="abc123",
            kind="docs" if members[0].type in ("document", "collection") else "code",
            components=members,
        ))
    return LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)


def test_the_substring_fallback_never_returns_a_document(fake_vectors):
    """The regression half: the fallback never reaches the index's kind filter.

    With no vector index every space falls back to substring, which is exactly
    when a doc space in scope would start answering code searches.
    """
    server = _server_over([
        _code_component("alpha"),
        _doc_component("786433", "rollback plan for alpha"),
    ])
    assert server.vector_index is None

    only_doc_matches = asyncio.run(server.search_components("rollback"))
    assert only_doc_matches["results"] == []

    both_match = asyncio.run(server.search_components("alpha"))
    assert [r["name"] for r in both_match["results"]] == ["alpha"]


def test_the_semantic_pass_pushes_kind_component_into_the_index(fake_vectors):
    """A lock, not a regression test: the semantic pass already filtered.

    Proven off the recorded filter document plus `examined` - the fake computes a
    distance only for vectors the filter admits, so the count shows the clause was
    evaluated inside the walk, not over a full scan's output.
    """
    server = _server_over([
        _code_component("alpha"),
        _doc_component("786433", "alpha rollback"),
    ])
    index = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    index.put([
        ComponentEmbedding(component_id="svc@main::mod.alpha",
            space_id="svc@main",
            kind="component",
            component_type="function",
            file_path="mod.py",
            vector=[1.0, 0.0],
        ),
        ComponentEmbedding(component_id="platform-docs@confluence::page.786433#c0",
            space_id="platform-docs@confluence",
            kind="doc_chunk",
            component_type="document",
            file_path="/wiki/spaces/ENG/pages/786433",
            vector=[1.0, 0.0],
        ),
    ])
    server.vector_index = index
    server._embed_query = lambda q: [1.0, 0.0]

    payload = asyncio.run(server.search_components("alpha"))

    recorded = fake_vectors.queries[-1]["filter"]
    assert {"kind": {"$eq": "component"}} in (recorded.get("$and") or [recorded])
    assert fake_vectors.examined == 1, "the doc chunk's distance was never computed"
    assert [r["id"] for r in payload["results"]] == ["svc@main::mod.alpha"]


def test_the_search_code_enum_lists_exactly_the_code_types():
    """What makes `_CODE_TYPES` a maintained set: the schema must agree with it."""
    (tool,) = [t for t in MCP_TOOLS if t["name"] == "search_code"]
    enum = tool["inputSchema"]["properties"]["component_type"]["enum"]

    assert set(enum) == _CODE_TYPES


def test_the_code_and_doc_type_sets_partition_the_schema_vocabulary():
    """The invariant the derivation buys: every `ComponentType` lands in one set.

    The enum-agreement test above compares two values this module controls, so it
    cannot see a *new* component type. This one can: a type added to the schema
    and to neither set would be silently unsearchable by both tiers.
    """
    vocabulary = set(get_args(ComponentType))

    assert _CODE_TYPES | _DOC_TYPES == vocabulary
    assert not _CODE_TYPES & _DOC_TYPES


# --- the two new tools over the shipped write path ---------------------------


@pytest.fixture
def doc_server(fake_confluence, fake_vectors, tmp_path):
    """A server over a LocalStorage tree the SHIPPED ingest helpers wrote.

    The doc KB, source.json and page bodies come from `process_documents` +
    `_write_doc_space_objects` - the production write path - so what the tools
    read here is what a real ingest leaves behind. Chunk vectors are seeded with
    stub embeddings; their metadata is the real `to_index_metadata` output.
    """
    import lorekeeper.cli as cli_module
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
    from lorekeeper.storage.local_storage import LocalStorage
    from tests.unit.test_confluence_connector import _connector

    space_id = "platform-docs@confluence"
    connector = _connector(fake_confluence)
    prepared = connector.prepare("confluence")
    builder = KnowledgeBaseBuilder(space_id=space_id,
        repo_url="https://acme.atlassian.net/wiki",
        commit_sha=prepared.commit_sha,
    )
    kb, chunks = builder.process_documents(prepared.path)

    store = LocalStorage(tmp_path / "tree")
    store.write_knowledge_base(kb)
    cli_module._write_doc_space_objects(store, space_id=space_id, kb=kb,
        builder=builder, chunks=chunks, prepared_path=prepared.path,
        prior_source=None, prior_kb=None, selectors_changed=False,
        commit_sha=prepared.commit_sha, connector=connector,
    )
    prepared.cleanup()

    # A code space beside it, so kind narrowing is observable.
    store.write_knowledge_base(KnowledgeBase(space_id="catalog-api@main",
        repo_url="https://example.com/catalog-api.git",
        commit_sha="abc123",
        service_name="catalog-api",
        components=[_code_component("list_reviews", space_id="catalog-api@main")],
    ))

    index = S3VectorsClient(vector_bucket="vb", client=fake_vectors)
    index.put([
        ComponentEmbedding(component_id=chunk.key,
            space_id=space_id,
            kind="doc_chunk",
            component_type=("collection" if "::collection." in chunk.key else "document"),
            file_path=next(c.file_path for c in kb.components
                if c.id == chunk.component_id
            ),
            vector=[1.0, 0.0] if "786433" in chunk.key else [0.0, 1.0],
            genre=builder.document_genres.get(chunk.component_id, []),
            labels=builder.document_labels.get(chunk.component_id, []),
        )
        for chunk in chunks
    ])

    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    server.vector_index = index
    server._embed_query = lambda q: [1.0, 0.0]
    return server, fake_vectors


def test_search_docs_returns_chunk_hits_with_the_exact_embedded_excerpt(doc_server):
    server, fake = doc_server

    payload = asyncio.run(server.search_docs("how do we roll back"))

    hit = payload["results"][0]
    assert hit["id"].startswith("platform-docs@confluence::page.786433#c")
    assert hit["component_id"] == "platform-docs@confluence::page.786433"
    assert hit["match"] == "semantic"
    assert hit["breadcrumb"].startswith("Engineering / Engineering homepage")
    assert hit["title"] == "Implementation Plan - Product Reviews"
    assert hit["edited_at"] == "2026-08-19T11:03:17.000Z"
    # V1's whole justification: the excerpt IS the span that was embedded.
    page = server.storage.read_document("platform-docs@confluence", "786433")
    index = int(hit["id"].rsplit("#c", 1)[1])
    assert hit["excerpt"] == page.chunk_excerpt(index)
    # The kind filter went INTO the index walk.
    recorded = fake.queries[-1]["filter"]
    assert {"kind": {"$eq": "doc_chunk"}} in (recorded.get("$and") or [recorded])


def test_search_docs_genre_narrows_inside_the_index(doc_server):
    server, fake = doc_server

    payload = asyncio.run(server.search_docs("rollback", genre="runbook"))

    assert payload["results"], "786433 is labelled runbook"
    assert all(r["component_id"].endswith("page.786433") for r in payload["results"])
    recorded = fake.queries[-1]["filter"]
    assert {"genre": {"$eq": "runbook"}} in recorded["$and"]
    assert payload["coverage"]["genre"] == "runbook"


def test_search_docs_coverage_says_how_the_corpus_was_assembled(doc_server):
    server, _ = doc_server

    coverage = asyncio.run(server.search_docs("rollback"))["coverage"]

    source = coverage["sources"]["platform-docs@confluence"]
    assert source["assembled_by"] == doc_fixture.SELECTORS
    assert source["collections_in_scope"] == ["ARCH", "ENG"]
    assert source["site_spaces_not_ingested"] == ["OPS", "PROD"]
    assert source["unlabelled_pages"] == 7   # the fixture census (doc_fixture); fixture gained 810001/810002
    assert source["ingested_by"] == "you@acme.com"
    assert source["statement"] == ("this corpus reflects what "
        "you@acme.com can read"
    )
    assert coverage["total_matches_is_exact"] in (True, False)


def test_search_docs_related_to_is_the_labelled_fallback(doc_server):
    server, _ = doc_server

    payload = asyncio.run(server.search_docs("reviews", related_to="catalog-api"))

    related = payload["coverage"]["related_to"]
    assert related["resolved_space"] == "catalog-api@main"
    assert related["structural_narrowing"] is False
    assert related["structural_candidates"] == 0
    assert all(r["match"] == "semantic" for r in payload["results"])

    unresolved = asyncio.run(server.search_docs("reviews", related_to="pay-svc"))
    assert unresolved["coverage"]["related_to"]["resolved_space"] is None


def test_search_docs_substring_fallback_reads_only_doc_spaces(doc_server):
    server, _ = doc_server
    server.vector_index = None

    payload = asyncio.run(server.search_docs("Architecture principles"))

    # The page's title and the collection's description both match - the
    # fallback covers document titles AND collection descriptions.
    # Key rename, text preserved - description is its own component
    # (type="document", id=collection.ARCH.description), collection itself has no docstring.
    assert sorted(hit["id"] for hit in payload["results"]) == [
        "platform-docs@confluence::collection.ARCH.description",
        "platform-docs@confluence::page.557059",
    ]
    assert all(hit["match"] == "substring" for hit in payload["results"])
    # The code space beside it was never a candidate - the F2 leak, inverted.
    code_hits = asyncio.run(server.search_docs("list_reviews"))
    assert code_hits["results"] == []
    assert "catalog-api@main" not in code_hits["coverage"]["spaces_substring_only"]


def test_get_document_serves_the_whole_page_from_the_store(doc_server):
    server, _ = doc_server

    document = asyncio.run(server.get_document("platform-docs@confluence::page.786433"))

    assert document["title"] == "Implementation Plan - Product Reviews"
    assert document["edited_at"] == "2026-08-19T11:03:17.000Z"
    assert document["genre"] == ["runbook"]
    assert document["labels"] == ["runbook", "payments"]
    assert document["source"] == "human"
    assert "<!-- lk:chunk c0 -->" in document["content"]


def test_get_document_refuses_a_chunk_key_and_an_absent_page(doc_server):
    server, _ = doc_server

    with pytest.raises(UnknownComponentError, match="chunk key"):
        asyncio.run(server.get_document("platform-docs@confluence::page.786433#c1"))
    with pytest.raises(UnknownComponentError, match="not found"):
        asyncio.run(server.get_document("platform-docs@confluence::page.999999"))
    with pytest.raises(UnknownComponentError, match="Not a document id"):
        asyncio.run(server.get_document("platform-docs@confluence::collection.ENG"))


def test_the_space_kind_marker_rides_both_discovery_tools(doc_server):
    server, _ = doc_server

    spaces = {s["space_id"]: s for s in asyncio.run(server.list_spaces())}
    assert spaces["platform-docs@confluence"]["space_kind"] == "docs"
    assert spaces["catalog-api@main"]["space_kind"] == "code"

    server.vector_index = None
    hits = asyncio.run(server.search_spaces("Engineering"))
    for hit in hits:
        assert hit["kind"] == "overview", "the vector kind keeps its name"
        assert "space_kind" in hit


def test_the_two_new_tools_are_advertised_and_dispatchable():
    names = [tool["name"] for tool in MCP_TOOLS]
    assert "search_docs" in names and "get_document" in names
    assert TOOL_METHODS["search_docs"] == "search_docs"
    assert TOOL_METHODS["get_document"] == "get_document"
    assert set(TOOL_METHODS) == set(names), "TOOL_METHODS stays total over MCP_TOOLS"
    (search_tool,) = [t for t in MCP_TOOLS if t["name"] == "search_docs"]
    genre_enum = search_tool["inputSchema"]["properties"]["genre"]["enum"]
    from lorekeeper.ingestion.documents.base import GENRE_VOCABULARY

    assert genre_enum == list(GENRE_VOCABULARY)


# --- related_to narrows structurally, or says it did not ---------------------

RELATED_CODE_SPACE = "pay-svc@main"
RELATED_DOC_SPACE = "pay-docs@confluence"
RELATED_CALLER_SPACE = "checkout-web@main"
RELATED_ROUTE_ID = f"{RELATED_CODE_SPACE}::route:POST:/payments"
RELATED_PAGE_ID = f"{RELATED_DOC_SPACE}::page.900001"
RELATED_COLLECTION_ID = f"{RELATED_DOC_SPACE}::collection.PAY"
RELATED_INGESTED_AT = datetime(2026, 8, 26, 9, 30, 0)

#: 900001 is joined to the route by a DOCUMENTS edge; 900002 rides in on the
#: collection-level association (a container covers every page under it); 900003
#: sits in another collection and must be narrowed OUT.
RELATED_PAGES = {
    "900001": ("Payments integration guide", "PAY"),
    "900002": ("Payments rollback runbook", "PAY"),
    "900003": ("Unrelated ops note", "OPS"),
}


class _RecordingIndex(S3VectorsClient):
    """`S3VectorsClient` that keeps the `file_paths` argument it was last given.

    The filter document already reaches `FakeS3VectorsAPI.queries`, but an
    ABSENT `file_path` clause is exactly what the empty-page-set mode turns on -
    and "no clause was asked for" and "a clause was asked for and silently
    dropped" look identical from the filter document. Recording what the server
    passed makes "never emitted from an empty set" assertable at the seam.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.last_file_paths = None

    def query(self, query_vector, **kwargs):
        self.last_file_paths = kwargs.get("file_paths")
        return super().query(query_vector, **kwargs)


def _related_page(page_id: str, title: str, collection_key: str) -> Component:
    """A page whose `file_path` sits under its collection's - the prefix rule."""
    return Component(id=f"{RELATED_DOC_SPACE}::page.{page_id}",
        type="document",
        name=title,
        qualified_name=f"page.{page_id}",
        file_path=f"/wiki/spaces/{collection_key}/pages/{page_id}",
        start_line=1,
        language="confluence",
        space_id=RELATED_DOC_SPACE,
        stable_key=f"page.{page_id}",
        chunk_count=1,
    )


def _related_collection(collection_key: str) -> Component:
    return Component(id=f"{RELATED_DOC_SPACE}::collection.{collection_key}",
        type="collection",
        name=f"{collection_key} space",
        qualified_name=f"collection.{collection_key}",
        file_path=f"/wiki/spaces/{collection_key}",
        start_line=1,
        language="confluence",
        space_id=RELATED_DOC_SPACE,
        stable_key=f"collection.{collection_key}",
    )


class _RelatedToTree:
    """A code space, a doc space that documents part of it, and the two inbound
    fragment shapes `related_to`'s two modes turn on.

    Written by hand (the `test_include_docs_gate.py` idiom) rather than through
    the shipped Confluence path, because the property under test is *which
    fragment bytes sit under `inbound/pay-svc@main/`* - and the code-callers-only
    shape is one a doc ingest never writes, so no ingest fixture can produce it.
    """

    def __init__(self, tmp_path: Path, fake_vectors):
        self.fake = fake_vectors
        self.store = LocalStorage(tmp_path / "tree")
        self.store.write_knowledge_base(KnowledgeBase(space_id=RELATED_CODE_SPACE,
            repo_url="https://example.com/pay-svc.git",
            commit_sha="a" * 40,
            service_name="pay-svc",
            components=[
                Component(id=RELATED_ROUTE_ID,
                    type="route",
                    name="POST /payments",
                    qualified_name="route:POST:/payments",
                    file_path="payments/api.py",
                    start_line=12,
                    language="python",
                    space_id=RELATED_CODE_SPACE,
                    framework="flask",
                ),
            ],
        ))
        self.store.write_status(IngestionStatus(space_id=RELATED_CODE_SPACE,
            repo_url="https://example.com/pay-svc.git",
            last_commit_sha="a" * 40,
            last_ingested_at=RELATED_INGESTED_AT,
            status="completed",
        ))
        self.store.write_knowledge_base(KnowledgeBase(space_id=RELATED_CALLER_SPACE,
            repo_url="https://example.com/checkout-web.git",
            commit_sha="b" * 40,
            service_name="checkout-web",
            components=[_code_component("pay", space_id=RELATED_CALLER_SPACE)],
        ))
        self.store.write_knowledge_base(KnowledgeBase(space_id=RELATED_DOC_SPACE,
            repo_url="https://example.atlassian.net/wiki",
            commit_sha="c" * 40,
            kind="docs",
            components=[_related_collection("PAY"), _related_collection("OPS")]
            + [_related_page(page_id, title, key)
               for page_id, (title, key) in RELATED_PAGES.items()],
        ))

    def _server(self):
        """A fresh server over the tree as it now stands, with every page's chunk
        in the index at the same distance - so what comes back is decided by the
        filter and by nothing else."""
        index = _RecordingIndex(vector_bucket="vb", client=self.fake)
        index.put([
            ComponentEmbedding(component_id=f"{RELATED_DOC_SPACE}::page.{page_id}#c0",
                space_id=RELATED_DOC_SPACE,
                kind="doc_chunk",
                component_type="document",
                file_path=f"/wiki/spaces/{key}/pages/{page_id}",
                vector=[1.0, 0.0],
            )
            for page_id, (_, key) in RELATED_PAGES.items()
        ])
        server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None),
            storage=self.store,
        )
        server.vector_index = index
        server._embed_query = lambda q: [1.0, 0.0]
        return server, index

    def with_documents_fragment(self):
        """What a doc ingest writes: the component-level `DOCUMENTS` edge plus the
        space-level association, in the one fragment the doc space owns."""
        self.store.write_inbound_edges(InboundEdges(callee_space=RELATED_CODE_SPACE,
            caller_space=RELATED_DOC_SPACE,
            edges=[CrossRepoEdge(from_id=RELATED_PAGE_ID,
                to_id=RELATED_ROUTE_ID,
                edge_type="DOCUMENTS",
                match=HttpMatch(service="pay-svc", method="POST", path="/payments"),
                confidence=1.0,
                source="human",
                evidence="page association (label): POST /payments -> /payments",
            )],
            documented_by=[DocumentedBy(from_id=RELATED_COLLECTION_ID,
                to_space=RELATED_CODE_SPACE,
                source="human",
                evidence="page association (label): pay-svc",
                page_edited_at="2026-08-21T08:00:00.000Z",
            )],
        ))
        return self._server()

    def with_code_only_fragment(self):
        """The normal undocumented-service shape: `inbound/` IS populated, by a
        code caller. Fragments are present and the doc union is still empty."""
        self.store.write_inbound_edges(InboundEdges(callee_space=RELATED_CODE_SPACE,
            caller_space=RELATED_CALLER_SPACE,
            edges=[CrossRepoEdge(from_id=f"{RELATED_CALLER_SPACE}::mod.pay",
                to_id=RELATED_ROUTE_ID,
                edge_type="CALLS_REMOTE",
                match=HttpMatch(service="pay-svc", method="POST", path="/payments"),
                confidence=1.0,
                source="ast",
                evidence="POST http://pay-svc/payments",
            )],
        ))
        return self._server()

    def with_documents_fragment_and_no_index(self):
        """The doc edge published, and nothing to spend it on: no vector index, so
        the substring pass answers and no filter is ever emitted. The union is
        still there to be found, which is the whole point of the case."""
        server, index = self.with_documents_fragment()
        server.vector_index = None
        return server, index

    def with_documents_fragment_and_unembedded_pages(self):
        """The reachable half-state: the doc KB names the pages, the index holds no
        chunk for them. The filter IS emitted and returns nothing, after which the
        unfiltered substring pass answers - so emission alone cannot mean narrowed.
        """
        server, index = self.with_documents_fragment()
        index.delete([f"{RELATED_DOC_SPACE}::page.{page_id}#c0"
            for page_id in RELATED_PAGES
        ])
        return server, index

    def with_references_remote_only_fragment(self):
        """A fragment whose edges are ONLY REFERENCES_REMOTE (doc -> doc).

        This exercises the server.py:882 holder bucket's DOCUMENTS equality
        deliberately: a page linking a sibling doc space via REFERENCES_REMOTE
        is not "documents pay-svc", so it must not contribute a holder.
        """
        # A sibling doc space that holds a page referencing the pay-svc code space's
        # route page via a REFERENCES_REMOTE edge.
        sibling_doc_space = "ops-docs@confluence"
        sibling_page_id = f"{sibling_doc_space}::page.810003"
        self.store.write_knowledge_base(KnowledgeBase(space_id=sibling_doc_space,
            repo_url="https://acme.atlassian.net/wiki",
            commit_sha="d" * 40,
            kind="docs",
            components=[Component(id=sibling_page_id,
                type="document",
                name="OPS runbook page 810003",
                qualified_name="page.810003",
                file_path="/wiki/spaces/OPS/pages/810003",
                start_line=1,
                language="confluence",
                space_id=sibling_doc_space,
                stable_key="page.810003",
                chunk_count=1,
            )],
        ))
        # Write a fragment into the code space's inbound dir from the sibling doc
        # space, but using only a REFERENCES_REMOTE edge (not DOCUMENTS).
        self.store.write_inbound_edges(InboundEdges(callee_space=RELATED_CODE_SPACE,
            caller_space=sibling_doc_space,
            edges=[CrossRepoEdge(from_id=sibling_page_id,
                to_id=RELATED_ROUTE_ID,
                edge_type="REFERENCES_REMOTE",
                match=HttpMatch(service="pay-svc", method="POST", path="/payments"),
                confidence=1.0,
                source="ast",
                evidence="page link to pay-svc route",
            )],
        ))
        return self._server()


@pytest.fixture
def related_to_tree(fake_vectors, tmp_path):
    """The tree, undecided: a test picks the fragment shape it wants."""
    return _RelatedToTree(tmp_path, fake_vectors)


def test_related_to_narrows_structurally_when_fragments_hold_doc_edges(related_to_tree):
    server, fake_index = related_to_tree.with_documents_fragment()
    payload = asyncio.run(server.search_docs("integration guide", related_to="pay-svc"))
    related = payload["coverage"]["related_to"]
    assert related["structural_narrowing"] is True
    assert related["structural_candidates"] >= 1
    assert fake_index.last_file_paths            # the filter reached the index
    assert all(hit.get("narrowed_by") == "documents_edges"
        for hit in payload["results"] if hit["match"] == "semantic"
    )
    # The narrowing is structural, not decorative: the equally-ranked page in the
    # other collection is gone, and the one that rode in on the collection-level
    # association is present.
    assert {hit["component_id"] for hit in payload["results"]} == {
        f"{RELATED_DOC_SPACE}::page.900001", f"{RELATED_DOC_SPACE}::page.900002",
    }
    # Q5's target-side half: evidence about the code the pages describe.
    assert related["target_last_ingested_at"] == RELATED_INGESTED_AT.isoformat()


def test_related_to_with_code_only_fragments_stays_a_labelled_semantic_fallback(
    related_to_tree,
):
    """The review's empty-page-set case: fragments exist (code callers), the
    union is empty - the filter must NOT be emitted and the label must not lie."""
    server, fake_index = related_to_tree.with_code_only_fragment()
    payload = asyncio.run(server.search_docs("guide", related_to="pay-svc"))
    related = payload["coverage"]["related_to"]
    assert related["structural_narrowing"] is False
    assert related["structural_candidates"] == 0
    assert not fake_index.last_file_paths
    # A plain semantic answer, and labelled as one: every page still ranks.
    assert len(payload["results"]) == len(RELATED_PAGES)
    assert all("narrowed_by" not in hit for hit in payload["results"])
    # Q5's target-side half is about the target, not about the narrowing, so it
    # is reported in this mode too.
    assert related["target_last_ingested_at"] == RELATED_INGESTED_AT.isoformat()


def test_related_to_reports_candidates_without_claiming_narrowing_it_never_carried(
    related_to_tree,
):
    """`structural_candidates` and `structural_narrowing` answer two questions.

    The union exists and is reported; with no vector index nothing carries it, the
    unfiltered substring pass answers, and the flag must not dress that answer up
    as structural. `bool(structural_paths)` said True here - it recorded that a
    filter COULD be built, which is not what the caller is being told.
    """
    server, fake_index = related_to_tree.with_documents_fragment_and_no_index()
    payload = asyncio.run(server.search_docs("ops", related_to="pay-svc"))
    related = payload["coverage"]["related_to"]
    assert related["structural_candidates"] == 2      # the union WAS computed
    assert related["structural_narrowing"] is False   # ... and nothing carried it
    assert fake_index.last_file_paths is None         # no query reached the index
    assert all("narrowed_by" not in hit for hit in payload["results"])
    # The proof the answer is unnarrowed: what came back is exactly what the
    # structural set excludes. The fallback's own result set is unchanged and is
    # left alone - only the label was wrong.
    assert all(hit["match"] == "substring" for hit in payload["results"])
    assert {hit["id"] for hit in payload["results"]} == {
        f"{RELATED_DOC_SPACE}::collection.OPS", f"{RELATED_DOC_SPACE}::page.900003",
    }


def test_related_to_emitted_a_filter_that_answered_nothing_is_not_narrowing(
    related_to_tree,
):
    """Emission is necessary and not sufficient: the filtered query must also be
    the one that ANSWERED. Here it is emitted, returns nothing (the pages are in
    the KB and not in the index), and the unfiltered substring pass supplies the
    results - which are therefore not narrowed, whatever the filter asked for."""
    server, fake_index = related_to_tree.with_documents_fragment_and_unembedded_pages()
    payload = asyncio.run(server.search_docs("ops", related_to="pay-svc"))
    related = payload["coverage"]["related_to"]
    assert fake_index.last_file_paths                 # the filter WAS emitted
    assert related["structural_candidates"] == 2
    assert related["structural_narrowing"] is False
    assert all(hit["match"] == "substring" for hit in payload["results"])
    assert all("narrowed_by" not in hit for hit in payload["results"])


def test_related_to_ignores_references_remote_edges(related_to_tree):
    """A page referencing a page is not "documents service X": the holder
    bucket keys on the DOCUMENTS equality deliberately (server.py:882)."""
    server, _ = related_to_tree.with_references_remote_only_fragment()
    results = asyncio.run(server.search_docs("runbook", related_to="pay-svc"))
    # The REFERENCES_REMOTE-only fragment contributed no holder:
    assert all("810003" not in r["id"] for r in results["results"])


# --- get_document.references (Ruling F) --------------------------------------

DOC_SPACE = "wiki-test@confluence"


def _refs_server(tmp_path):
    """A minimal server for get_document.references tests.

    Store contains:
    - KB for DOC_SPACE with references mapping page.1 -> [DOC_SPACE::page.2]
    - DocumentPage bodies for page.1, page.2, page.9 (page.9 has no references)
    - CrossRepoEdges shard for DOC_SPACE with three REFERENCES_REMOTE edges
      from DOC_SPACE::page.1: one resolved (ops-docs@confluence::page.810003),
      one tombstoned (810004), one pending (810099).
    """
    from datetime import datetime, timezone

    store = LocalStorage(tmp_path / "refs-tree")

    # KB with same-space references map (Task 3's field)
    store.write_knowledge_base(KnowledgeBase(space_id=DOC_SPACE,
        repo_url="https://example.atlassian.net/wiki",
        commit_sha="a" * 40,
        kind="docs",
        components=[
            Component(id=f"{DOC_SPACE}::page.1",
                type="document",
                name="Page One",
                qualified_name="page.1",
                file_path="/wiki/spaces/TEST/pages/1",
                start_line=1,
                language="confluence",
                space_id=DOC_SPACE,
                stable_key="page.1",
                chunk_count=1,
            ),
            Component(id=f"{DOC_SPACE}::page.2",
                type="document",
                name="Page Two",
                qualified_name="page.2",
                file_path="/wiki/spaces/TEST/pages/2",
                start_line=1,
                language="confluence",
                space_id=DOC_SPACE,
                stable_key="page.2",
                chunk_count=1,
            ),
            Component(id=f"{DOC_SPACE}::page.9",
                type="document",
                name="Page Nine",
                qualified_name="page.9",
                file_path="/wiki/spaces/TEST/pages/9",
                start_line=1,
                language="confluence",
                space_id=DOC_SPACE,
                stable_key="page.9",
                chunk_count=1,
            ),
        ],
        # Same-space REFERENCES adjacency: page.1 -> [page.2]; page.9 absent (no links)
        references={f"{DOC_SPACE}::page.1": [f"{DOC_SPACE}::page.2"]},
    ))

    # Document bodies (needed so get_document doesn't 404)
    _ts = datetime(2026, 8, 1, 12, 0, 0, tzinfo=timezone.utc)
    for pid, title in [("1", "Page One"), ("2", "Page Two"), ("9", "Page Nine")]:
        store.write_document(DocumentPage(
            space_id=DOC_SPACE,
            page_id=pid,
            component_id=f"{DOC_SPACE}::page.{pid}",
            title=title,
            space_key="TEST",
            breadcrumb=f"TEST / {title}",
            url_path=f"/wiki/spaces/TEST/pages/{pid}",
            version="1",
            chunks=1,
            commit_sha="a" * 40,
            generated_at=_ts,
            content=f"<!-- lk:chunk c0 -->\n{title} body.",
        ))

    # Remote shard: one resolved, one tombstoned, one pending
    store.write_cross_repo_edges(CrossRepoEdges(
        space_id=DOC_SPACE,
        edges=[
            # Resolved: ops-docs@confluence::page.810003
            CrossRepoEdge(from_id=f"{DOC_SPACE}::page.1",
                to_id="ops-docs@confluence::page.810003",
                edge_type="REFERENCES_REMOTE",
                match=PageMatch(site="https://example.atlassian.net/wiki",
                    page_id="810003"),
                confidence=1.0,
                source="ast",
                evidence="page link: /wiki/spaces/OPS/pages/810003 -> ops-docs@confluence",
            ),
            # Tombstoned: page 810004
            CrossRepoEdge(from_id=f"{DOC_SPACE}::page.1",
                to_id=None,
                edge_type="REFERENCES_REMOTE",
                match=PageMatch(site="https://example.atlassian.net/wiki",
                    page_id="810004"),
                confidence=1.0,
                source="ast",
                evidence="deleted: page 810004 ('Legacy deploy checklist') left ops-docs@confluence (deleted_upstream)",
            ),
            # Pending: page 810099 (target not yet ingested)
            CrossRepoEdge(from_id=f"{DOC_SPACE}::page.1",
                to_id=None,
                edge_type="REFERENCES_REMOTE",
                match=PageMatch(site="https://example.atlassian.net/wiki",
                    page_id="810099"),
                confidence=1.0,
                source="ast",
                evidence="pending: page 810099 (https://example.atlassian.net/wiki/spaces/OPS/pages/810099)",
            ),
        ],
    ))

    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    return server


def test_get_document_references_reports_resolved_pending_and_deleted(tmp_path):
    # store: a doc KB whose references field maps page.1 -> [page.2]; a shard
    # with, from page.1: a resolved REFERENCES_REMOTE (to ops::page.810003), a
    # pending one (810099), and a tombstoned one (810004, evidence
    # "deleted: page 810004 ('Legacy deploy checklist') left ops-docs@confluence (deleted_upstream)").
    server = _refs_server(tmp_path)
    payload = asyncio.run(server.get_document(f"{DOC_SPACE}::page.1"))
    assert payload["references"] == [
        {"page_id": "2", "status": "resolved", "target": f"{DOC_SPACE}::page.2"},
        {"page_id": "810003", "status": "resolved", "target": "ops-docs@confluence::page.810003"},
        {"page_id": "810004", "status": "deleted", "reason": "deleted_upstream"},
        {"page_id": "810099", "status": "pending"},
    ]
    assert list(payload)[-1] == "references"          # appended after content


def test_get_document_without_references_emits_no_key(tmp_path):
    server = _refs_server(tmp_path)
    payload = asyncio.run(server.get_document(f"{DOC_SPACE}::page.9"))
    assert "references" not in payload                # the byte guarantee
