"""The doc ingest end to end: build, write order, retraction.

Grows with the slice: `process_documents` over the connector's prepared tree
first; the CLI wiring, F1's retraction and F5's selector diff land beside it.
"""

import json
from typing import List, Optional

import httpx
import pytest
from click.testing import CliRunner

import lorekeeper.cli as cli_module
from lorekeeper.cli import cli
from lorekeeper.ingestion.connectors.confluence import ConfluenceConnector
from lorekeeper.ingestion.documents.base import chunk_key
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from tests.corpus import doc_fixture
# The stubbed pipeline (MemoryStorage + FakeS3VectorsAPI + stub Bedrock) is the
# same one the code-space CLI tests run against; the doc path must live with it.
from tests.integration.test_cli_ingest import (MemoryStorage,  # noqa: F401
    stubbed_pipeline,
)

_SPACE = "platform-docs@confluence"
_SITE = "https://acme.atlassian.net/wiki"
_HOST = "https://acme.atlassian.net"


@pytest.fixture
def doc_pipeline(stubbed_pipeline, fake_confluence, monkeypatch):  # noqa: F811
    """The stubbed pipeline plus a Confluence connector over the fake API.

    `get_connector` is redirected to build the real connector with the mock
    transport injected - dispatch, selector attach and the run-shape decision
    all stay `_run_ingest`'s own code. `prepare_full` records every
    `prepare(full=)` the run made, because G2's property is only checkable
    there.
    """
    prepare_full: List[bool] = []
    original_prepare = ConfluenceConnector.prepare

    def _prepare(self, branch, *, cache_dir=None, full=True):
        prepare_full.append(full)
        return original_prepare(self, branch, cache_dir=cache_dir, full=full)

    monkeypatch.setattr(ConfluenceConnector, "prepare", _prepare)

    def _get_connector(repo_url, config):
        return ConfluenceConnector(repo_url, config,
            client=httpx.Client(base_url=_HOST,
                transport=httpx.MockTransport(fake_confluence.handler),
            ),
        )

    monkeypatch.setattr(cli_module, "get_connector", _get_connector)
    # The ingesting account: what the coverage block's honest sentence quotes.
    monkeypatch.setenv("LOREKEEPER_CONFLUENCE_EMAIL", "you@acme.com")
    stubbed_pipeline["fake_confluence"] = fake_confluence
    stubbed_pipeline["prepare_full"] = prepare_full
    return stubbed_pipeline


def _selector_args(selectors: Optional[List[str]] = None) -> List[str]:
    flags = {"space": "--confluence-space", "page": "--confluence-page",
        "tree": "--confluence-tree", "label": "--confluence-label",
    }
    args: List[str] = []
    for selector in (selectors if selectors is not None else doc_fixture.SELECTORS):
        if selector.startswith("exclude:"):
            op, _, value = selector[len("exclude:"):].partition(":")
            args += [f"--confluence-exclude-{op}", value]
        else:
            op, _, value = selector.partition(":")
            args += [flags[op], value]
    return args


def _ingest_docs(*extra: str, selectors: Optional[List[str]] = None,
    space_id: Optional[str] = _SPACE, expect_ok: bool = True,
):
    args = ["ingest", _SITE, "--hyperspace", "shop"]
    if space_id:
        args += ["--space-id", space_id]
    args += _selector_args(selectors)
    args += list(extra)
    result = CliRunner().invoke(cli, args)
    if expect_ok:
        assert result.exit_code == 0, result.output
    return result


def _docs_storage() -> MemoryStorage:
    written = [s for s in MemoryStorage.instances if s.keys]
    assert written, "the doc ingest wrote nothing"
    return written[-1]


def _prepared(fake_confluence, selectors: Optional[List[str]] = None,
    prior_source: Optional[dict] = None, full: bool = True,
):
    from tests.unit.test_confluence_connector import _connector

    connector = _connector(fake_confluence, selectors, prior_source=prior_source)
    return connector.prepare("confluence", full=full)


def _build(prepared, existing_kb=None):
    builder = KnowledgeBaseBuilder(space_id=_SPACE, repo_url=_SITE,
        commit_sha=prepared.commit_sha,
    )
    kb, chunks = builder.process_documents(prepared.path, owners=("platform-team",),
        existing_kb=existing_kb,
    )
    return builder, kb, chunks


# --- process_documents over the fixture ----------------------------------------


def test_process_documents_builds_a_doc_kb_with_no_network_identity(fake_confluence):
    prepared = _prepared(fake_confluence)
    try:
        _, kb, chunks = _build(prepared)
    finally:
        prepared.cleanup()

    assert kb.kind == "docs"
    assert kb.service_name is None
    assert kb.package_namespaces == [], "package_of over page.* must never be called"
    assert kb.owners == ["platform-team"]
    assert kb.call_graph == {} and kb.extracted_edges == [] and kb.handled_by == {}

    by_type = {}
    for component in kb.components:
        by_type.setdefault(component.type, []).append(component)
    assert sorted(c.qualified_name for c in by_type["collection"]) == [
        "collection.ARCH", "collection.ENG",
    ]
    # Key rename, text preserved - description components are type
    # "document"; filter to page.* for the page census, descriptions are collection.*
    assert sorted(c.qualified_name for c in by_type["document"]
        if c.qualified_name.startswith("page.")
    ) == [f"page.{pid}" for pid in sorted(doc_fixture.EXPECTED_PAGE_IDS)]
    assert set(by_type) == {"collection", "document"}

    eng = next(c for c in by_type["collection"] if c.qualified_name == "collection.ENG")
    assert eng.name == "Engineering"
    # Key rename, text preserved - collection's docstring is None; the
    # description component (collection.ENG.description) carries the text
    eng_desc = next(c for c in by_type["document"]
        if c.qualified_name == "collection.ENG.description"
    )
    assert eng_desc.docstring and "Engineering space" in eng_desc.docstring
    assert eng.file_path == "/wiki/spaces/ENG"
    assert eng.language == "confluence"

    plan = next(c for c in by_type["document"] if c.qualified_name == "page.786433")
    assert plan.name == "Implementation Plan - Product Reviews"
    assert plan.file_path == "/wiki/spaces/ENG/pages/786433"
    assert plan.stable_key == "page.786433"
    # No discriminator: a document is not a callable, so its id is exact.
    assert plan.id == f"{_SPACE}::page.786433"
    assert plan.summary is None, "--enrich is ignored for doc spaces (D12)"


def test_chunk_count_is_truthful_and_chunk_keys_derive_from_the_kb(fake_confluence):
    """F1's foundation: `chunk_count` is what keeps chunk keys derivable."""
    prepared = _prepared(fake_confluence)
    try:
        _, kb, chunks = _build(prepared)
    finally:
        prepared.cleanup()

    by_component: dict = {}
    for chunk in chunks:
        by_component.setdefault(chunk.component_id, []).append(chunk)

    for component in kb.components:
        own = by_component.get(component.id, [])
        assert component.chunk_count == len(own), component.id
        assert [c.key for c in own] == [
            chunk_key(component.id, i) for i in range(len(own))
        ]

    # The rich fixture page is longer than one chunk cap, so it must split.
    plan = next(c for c in kb.components if c.qualified_name == "page.786433")
    assert (plan.chunk_count or 0) >= 2
    # Every chunk's embedded text opens with its breadcrumb.
    for chunk in by_component[plan.id]:
        assert chunk.text.startswith("Engineering / Engineering homepage / "
            "Implementation Plan - Product Reviews"
        )


def test_doc_kb_metadata_reports_the_census_the_benchmark_reads(fake_confluence):
    prepared = _prepared(fake_confluence)
    try:
        _, kb, _ = _build(prepared)
    finally:
        prepared.cleanup()

    assert kb.metadata["collections"] == 2
    assert kb.metadata["documents"] == doc_fixture.EXPECTED_PAGES
    assert kb.metadata["selectors"] == doc_fixture.SELECTORS
    # 491712, 655565 and the three unlabelled ladder pages; 800003 carries the
    # `pay-svc` label that is its only route to rung 3.
    # 5 -> 7: fixture gained 810001 and 810002, both carry no label.
    assert kb.metadata["unlabelled_pages"] == 7
    assert kb.metadata["dropped_non_current"] == doc_fixture.EXPECTED_NON_CURRENT_DROPPED
    assert kb.metadata["adf_unknown_nodes"] == {"extension": 1}
    assert kb.metadata["ingested_by"] == "you@acme.com"
    # The five new typed-population metadata keys
    # fixture gained 810001/810002
    assert kb.metadata["contains_edges"] == 10
    assert kb.metadata["described_by_edges"] == 2
    assert kb.metadata["references_edges"] == 5
    assert kb.metadata["max_tree_depth"] == 2
    assert kb.metadata["orphan_pages"] == 1


# --- the CLI end to end -----------------------------------------------------------


def test_a_doc_ingest_end_to_end_writes_every_object_with_status_last(doc_pipeline):
    _ingest_docs("--owner", "platform-team")
    storage = _docs_storage()

    kb = storage.read_knowledge_base(_SPACE)
    assert kb.kind == "docs"
    assert kb.owners == ["platform-team"]
    assert kb.commit_sha and len(kb.commit_sha) == 64, "the digest is the commit"

    source = storage.read_source(_SPACE)
    assert source["selectors"] == doc_fixture.SELECTORS
    assert sorted(source["resolved"]) == sorted(doc_fixture.EXPECTED_PAGE_IDS)
    assert source["labels"]["786433"] == ["runbook", "payments"]
    assert source["edited_at"]["786433"] == "2026-08-19T11:03:17.000Z"
    assert source["parents"] == {"655565": "491712", "786433": "491712",
        "800001": "491712", "800002": "491712",
        "800003": "491712", "800004": "491712",
        "810001": "491712",
        # fixture gained 810001/810002; 810002 is an orphan (parent 700001
        # is excluded), so it is absent from the in-set-filtered parents map.
    }
    assert source["positions"] == {"491712": 1, "557059": 1, "655565": 1,
        "786433": 2, "800001": 4, "800002": 5,
        "800003": 6, "800004": 7,
        "810001": 8, "810002": 1,
        # fixture gained 810001/810002
    }
    assert source["tombstones"] == []
    assert source["ingested_by"] == "you@acme.com"

    assert storage.list_document_keys(_SPACE) == sorted(doc_fixture.EXPECTED_PAGE_IDS)
    page = storage.read_document(_SPACE, "786433")
    plan = next(c for c in kb.components if c.qualified_name == "page.786433")
    assert page.chunks == plan.chunk_count, "the one field whose untruth leaks vectors"
    assert page.chunk_excerpt(0) is not None
    assert page.edited_at == "2026-08-19T11:03:17.000Z"

    # The write order the status-last invariant covers: source.json after the
    # KB, bodies after the manifest, status.json after everything.
    keys = storage.keys
    assert keys[-1] == f"spaces/{_SPACE}/status.json"
    assert keys.index(f"spaces/{_SPACE}/knowledge_base.json") \
        < keys.index(f"spaces/{_SPACE}/source.json") \
        < keys.index(f"spaces/{_SPACE}/documents/786433.md")
    assert storage.read_status(_SPACE).status == "completed"

    # Vectors: one per chunk plus the overview - and NO kind="component" entry.
    indexed = doc_pipeline["vectors"].vectors
    assert f"{_SPACE}::overview" in indexed
    kinds = {v["metadata"]["kind"] for v in indexed.values()}
    assert kinds == {"doc_chunk", "overview"}
    for component in kb.components:
        for i in range(component.chunk_count or 0):
            assert chunk_key(component.id, i) in indexed

    # G2: the first ingest of a space is a full fetch.
    assert doc_pipeline["prepare_full"] == [True]


def test_a_re_ingest_at_an_unmoved_digest_rewrites_nothing(doc_pipeline):
    _ingest_docs()
    before = dict(MemoryStorage.store["test-bucket"])

    again = _ingest_docs(expect_ok=False)

    assert again.exit_code == 0, again.output
    assert "Already ingested" in again.output
    assert MemoryStorage.store["test-bucket"] == before


def test_an_incremental_ingest_fetches_selectively_and_re_embeds_only_what_moved(
    doc_pipeline,
):
    _ingest_docs()

    # Empty the index so the second run's WRITTEN KEY SET is observable - the
    # design's own warning: `puts` holds batch sizes, `vectors` holds keys.
    doc_pipeline["vectors"].vectors.clear()
    fake = doc_pipeline["fake_confluence"]
    fake.pages["786433"]["version"]["number"] = 8
    _ingest_docs("--incremental")

    assert doc_pipeline["prepare_full"] == [True, False], \
        "only a provably incremental run may fetch selectively (G2)"
    storage = _docs_storage()
    assert storage.read_source(_SPACE)["resolved"]["786433"] == 8

    # Only the moved page's chunks were re-embedded: had any unchanged PAGE
    # been re-embedded, its keys would be back in the (emptied) index. The two
    # collection chunks reappear because the emptied index is missing them and
    # a chunk with no vector is a target however little it changed - the same
    # lost-write insurance `components_to_embed` gives components.
    kb = storage.read_knowledge_base(_SPACE)
    plan = next(c for c in kb.components if c.qualified_name == "page.786433")
    assert set(doc_pipeline["vectors"].vectors) == (
        {chunk_key(plan.id, i) for i in range(plan.chunk_count or 0)}
        # Key rename, text preserved - description component owns the chunk
        | {f"{_SPACE}::collection.ENG.description#c0", f"{_SPACE}::collection.ARCH.description#c0"}
        | {f"{_SPACE}::overview"}
    )
    unchanged = {key for key in doc_pipeline["vectors"].vectors if "::page." in key
        and not key.startswith(f"{_SPACE}::page.786433")
    }
    assert unchanged == set(), "an unchanged page's chunks must never re-embed"


def test_a_dropped_page_retracts_exactly_its_chunks_and_its_body(doc_pipeline):
    """F1, both halves: chunk keys are derivable from the KB, and the body goes
    with them. The deleted set is EXACT - a superset means deleting a live
    page's vectors."""
    _ingest_docs()
    kb_before = _docs_storage().read_knowledge_base(_SPACE)
    by_id = {c.id: c for c in kb_before.components}
    page = next(c for c in kb_before.components if c.qualified_name == "page.557059")
    arch = next(c for c in kb_before.components
        if c.qualified_name == "collection.ARCH"
    )
    # Key rename, text preserved - description is its own component
    arch_description = by_id[f"{_SPACE}::collection.ARCH.description"]

    fake = doc_pipeline["fake_confluence"]
    del fake.pages["557059"]
    doc_pipeline["vectors"].deleted.clear()
    _ingest_docs()

    # The page went, and ARCH stopped contributing any page, so its collection
    # went with it (collection + description component) - and nothing else.
    expected = {page.id, arch.id, arch_description.id}
    expected |= {chunk_key(page.id, i) for i in range(page.chunk_count or 0)}
    expected |= {chunk_key(arch.id, i) for i in range(arch.chunk_count or 0)}
    expected |= {chunk_key(arch_description.id, i) for i in range(arch_description.chunk_count or 0)}
    assert set(doc_pipeline["vectors"].deleted) == expected

    storage = _docs_storage()
    assert "557059" not in storage.list_document_keys(_SPACE)
    assert storage.read_document(_SPACE, "557059") is None

    (tombstone,) = storage.read_source(_SPACE)["tombstones"]
    assert tombstone["page_id"] == "557059"
    assert tombstone["reason"] == "deleted_upstream"
    assert tombstone["last_version"] == 2
    assert tombstone["title"] == "Architecture principles"

    # The deletion is part of the order status.json vouches for. (`keys[0]` is
    # the in_progress marker `begin()` writes; the completion is the LAST key.)
    keys = storage.keys
    assert keys[-1] == f"spaces/{_SPACE}/status.json"
    assert f"delete:spaces/{_SPACE}/documents/557059.md" in keys[:-1]


def test_a_page_archived_after_ingest_is_retracted_with_an_archived_tombstone(
    doc_pipeline,
):
    """The half of D13 the benchmark probe structurally cannot reach: archived
    between two ingests, the page leaves the KB and the index through the same
    retraction path as a deleted one - but its tombstone says `archived`,
    which is recoverable by un-archiving where `deleted_upstream` is not."""
    _ingest_docs()
    kb_before = _docs_storage().read_knowledge_base(_SPACE)
    plan = next(c for c in kb_before.components if c.qualified_name == "page.786433")

    doc_pipeline["fake_confluence"].pages["786433"]["status"] = "archived"
    doc_pipeline["vectors"].deleted.clear()
    _ingest_docs()

    expected = {plan.id} | {chunk_key(plan.id, i) for i in range(plan.chunk_count or 0)}
    assert set(doc_pipeline["vectors"].deleted) == expected

    storage = _docs_storage()
    kb = storage.read_knowledge_base(_SPACE)
    assert "page.786433" not in {c.qualified_name for c in kb.components}
    assert "786433" not in storage.list_document_keys(_SPACE)

    (tombstone,) = storage.read_source(_SPACE)["tombstones"]
    assert tombstone["page_id"] == "786433"
    assert tombstone["reason"] == "archived"


def test_a_doc_space_id_derives_from_exactly_one_whole_space(doc_pipeline):
    _ingest_docs(selectors=["space:ENG"], space_id=None)

    assert "spaces/ENG@confluence/knowledge_base.json" in MemoryStorage.store["test-bucket"]


def test_branch_is_ignored_for_a_confluence_source_with_a_notice(doc_pipeline):
    result = _ingest_docs("--branch", "dev", selectors=["space:ENG"], space_id=None)

    assert "--branch is ignored" in result.output
    assert "spaces/ENG@confluence/knowledge_base.json" in MemoryStorage.store["test-bucket"]


def test_confluence_selectors_against_a_git_url_are_an_error(stubbed_pipeline, tmp_path):  # noqa: F811
    (tmp_path / "app.py").write_text("def f():\n    return 1\n")
    result = CliRunner().invoke(cli,
        ["ingest", str(tmp_path), "--hyperspace", "shop", "--space-id", "svc",
         "--confluence-space", "ENG"],
    )

    assert result.exit_code != 0
    assert "connector" in result.output


def test_a_source_file_authors_the_same_selector_set_and_owners(doc_pipeline, tmp_path):
    source_file = tmp_path / "docs.toml"
    source_file.write_text(
        '[[source]]\n'
        'confluence_space = "ENG"\n'
        'owners = ["platform-team"]\n'
        '\n'
        '[[source]]\n'
        'confluence_space = "ARCH"\n'
        '\n'
        '[[source]]\n'
        'confluence_tree = "786433"\n'
        'exclude_label = ["meeting-notes"]\n'
    )
    _ingest_docs("--source-file", str(source_file), selectors=[])

    storage = _docs_storage()
    assert storage.read_source(_SPACE)["selectors"] == doc_fixture.SELECTORS
    assert storage.read_knowledge_base(_SPACE).owners == ["platform-team"]


def test_source_json_carries_references_titles_and_associations(doc_pipeline, tmp_path):
    """The manifest of record gains the link pass's whole input."""
    source_file = tmp_path / "docs.toml"
    source_file.write_text(
        '[[source]]\n'
        'confluence_space = "ENG"\n'
        'documents = ["pay-svc@main"]\n'
        '\n'
        '[[source]]\n'
        'confluence_space = "ARCH"\n'
        '\n'
        '[[source]]\n'
        'confluence_tree = "786433"\n'
        '\n'
        '[[source]]\n'
        'exclude_label = ["meeting-notes"]\n'
    )
    _ingest_docs("--source-file", str(source_file), selectors=[])

    source = _docs_storage().read_source(_SPACE)
    # D11: the association anchors on the container the include names, and it is
    # a sibling of `selectors` - inside the canonical string it would trip F5.
    assert source["declared_associations"] == {"space:ENG": ["pay-svc@main"]}
    # L1's diff base, verbatim from the source (the fixture title's dash is an
    # ASCII hyphen, not an en-dash).
    assert source["titles"]["786433"] == "Implementation Plan - Product Reviews"
    refs = source["references"]
    assert set(refs) == set(source["resolved"])           # one block per page
    for block in refs.values():
        assert set(block) == {"tokens", "candidates", "endpoints", "symbols",
            "jira_keys", "links",
        }
        assert block["tokens"] == sorted(block["tokens"])


def test_an_incremental_run_carries_unfetched_pages_references_verbatim(doc_pipeline):
    """The reference blocks follow the component carry rule: a page the
    selective fetch skipped keeps its prior block, not a block re-derived from
    a body this run never read."""
    _ingest_docs()
    before = _docs_storage().read_source(_SPACE)["references"]

    doc_pipeline["fake_confluence"].pages["786433"]["version"]["number"] = 8
    _ingest_docs("--incremental")

    after = _docs_storage().read_source(_SPACE)["references"]
    assert set(after) == set(before), "the resolved set did not change"
    for page_id in after:
        if page_id != "786433":
            assert after[page_id] == before[page_id]


def _chunk_keys(kb, qualified_name: str) -> set:
    """Every chunk key of one document, derived from the KB the run just wrote."""
    component = next(c for c in kb.components if c.qualified_name == qualified_name)
    return {chunk_key(component.id, i) for i in range(component.chunk_count or 0)}


def test_retitling_an_ancestor_re_embeds_descendant_breadcrumbs_incrementally(
    doc_pipeline,
):
    """L1: only the renamed page's own version moves, so without the cascade
    the descendants' embedded breadcrumbs go stale until a full rebuild."""
    _ingest_docs()
    fake = doc_pipeline["fake_confluence"]
    index = doc_pipeline["vectors"]
    # The index is left POPULATED on purpose, and only the put log is reset.
    # Clearing the vectors would empty `keys_for_space`, and `chunks_to_embed`'s
    # "not in indexed_ids" clause would then re-embed every chunk on its own -
    # leaving the cascade, the condition actually under test, deciding nothing.
    index.put_keys.clear()
    fake.start_run()
    fake.retitle("491712", "Engineering home")   # ENG homepage; 786433 is a child
    _ingest_docs("--incremental")

    assert doc_pipeline["prepare_full"] == [True, False], "still a selective fetch"
    storage = _docs_storage()
    page = storage.read_document(_SPACE, "786433")
    # Equality, not a prefix: "Engineering homepage" also starts with
    # "Engineering home", so a prefix assertion passes on the STALE breadcrumb.
    assert page.breadcrumb == ("Engineering / Engineering home / "
        "Implementation Plan - Product Reviews"
    )
    # Two halves, two assertions. The stored body above moves with `prepare`'s
    # fetch; the vectors move only because `changed_files` marked the same set
    # modified. With the index still full and every chunk key still accounted
    # for by the prior KB, `changed_component_ids` is the only clause that can
    # select a chunk - so a re-put here means the cascade named it.
    kb = storage.read_knowledge_base(_SPACE)
    re_put = set(index.put_keys)
    assert _chunk_keys(kb, "page.786433") <= re_put, \
        "the descendant's chunks were not re-embedded, so its vectors still " \
        "carry the old breadcrumb"
    assert _chunk_keys(kb, "page.655565") <= re_put, "the other descendant too"
    assert not _chunk_keys(kb, "page.557059") & re_put, \
        "an unrelated sibling's chunks were re-embedded"
    # And that sibling was not even re-fetched.
    assert "557059" not in fake.fetched_since_last_run
    # The retitled homepage plus every child of it in the resolved set - which
    # the ladder pages 800001-800004 joined, and 810001 too.
    # 810002's parent is 700001 (excluded), so the cascade does not reach it.
    assert fake.fetched_since_last_run == {"491712", "655565", "786433",
        "800001", "800002", "800003", "800004",
        "810001",
        # fixture gained 810001/810002
    }


def test_enrich_on_a_doc_space_is_ignored_with_a_notice(doc_pipeline):
    result = _ingest_docs("--enrich")

    assert "--enrich ignored for doc spaces" in result.output
    kb = _docs_storage().read_knowledge_base(_SPACE)
    assert all(c.summary is None for c in kb.components)
    # The overview is still written and embedded - deterministic, not LLM prose.
    assert doc_pipeline["converse"] == 0
    assert _docs_storage().read_overview(_SPACE).provenance.source == "heuristic"


def test_every_doc_chunk_vector_carries_genre_and_labels(doc_pipeline):
    """Done-when 2, through the shipped ingest: key presence on every chunk,
    the sentinel on both keys for an unlabelled page (owner, 2026-08-27), and
    the front matter carrying the same mapping the vectors got."""
    _ingest_docs()
    indexed = doc_pipeline["vectors"].vectors

    doc_chunks = {key: entry for key, entry in indexed.items()
        if entry["metadata"]["kind"] == "doc_chunk"
    }
    assert doc_chunks
    for key, entry in doc_chunks.items():
        assert "genre" in entry["metadata"], key
        assert "labels" in entry["metadata"], key
        assert entry["metadata"]["genre"] != [], key
        assert entry["metadata"]["labels"] != [], key

    plan = doc_chunks[f"{_SPACE}::page.786433#c0"]["metadata"]
    assert plan["genre"] == ["runbook"], "payments maps to no genre and stays out"
    assert plan["labels"] == ["runbook", "payments"]

    homepage = doc_chunks[f"{_SPACE}::page.491712#c0"]["metadata"]
    assert homepage["genre"] == ["unlabelled"]
    assert homepage["labels"] == ["unlabelled"]

    # Key rename, text preserved - description component owns the chunk
    collection = doc_chunks[f"{_SPACE}::collection.ENG.description#c0"]["metadata"]
    assert collection["genre"] == ["unlabelled"]

    # The stored records keep labels VERBATIM - the sentinel is the index's.
    storage = _docs_storage()
    page = storage.read_document(_SPACE, "491712")
    assert page.labels == [] and page.genre == []
    assert storage.read_document(_SPACE, "786433").genre == ["runbook"]
    assert storage.read_source(_SPACE)["labels"]["491712"] == []


def test_the_hyperspace_doc_config_overlays_the_genre_map(doc_pipeline):
    from lorekeeper.models.schema import HyperspaceDocConfig

    MemoryStorage("test-bucket").write_doc_config(HyperspaceDocConfig(hyperspace_id="shop", genre_map={"payments": "reference"}),
    )
    _ingest_docs()

    plan = doc_pipeline["vectors"].vectors[f"{_SPACE}::page.786433#c0"]["metadata"]
    assert sorted(plan["genre"]) == ["reference", "runbook"]
    assert _docs_storage().read_document(_SPACE, "786433").genre == [
        "runbook", "reference",
    ]


def test_a_selector_change_at_an_equal_digest_still_rewrites_source(doc_pipeline):
    """F5's narrow case: a set that changes but resolves to the same pages
    yields an identical digest, so BOTH digest gates - the --incremental
    freshness gate and `_is_duplicate_ingest` - would otherwise skip every
    write and leave `source.json` stale behind a status that claims the commit."""
    _ingest_docs(selectors=["space:ENG"])
    first = _docs_storage().read_source(_SPACE)

    # 786433 is already in ENG: the resolved set - and so the digest - is equal.
    result = _ingest_docs("--incremental", selectors=["space:ENG", "page:786433"])

    assert "Up to date" not in result.output
    assert "Already ingested" not in result.output
    storage = _docs_storage()
    second = storage.read_source(_SPACE)
    assert second["commit_sha"] == first["commit_sha"], "the narrow case: equal digest"
    assert second["selectors"] == ["space:ENG", "page:786433"]
    assert f"spaces/{_SPACE}/source.json" in storage.keys, "rewritten, not skipped"
    # G2: the promoted run fetched whole - a selective fetch cannot back it.
    assert doc_pipeline["prepare_full"] == [True, True]


def test_a_dropped_selector_retracts_its_documents_chunks_and_bodies(doc_pipeline):
    """Dropping `space:ARCH` is not a "changed page": only the selector diff
    turns it into the full build whose replacement writes retract everything."""
    _ingest_docs(selectors=["space:ENG", "space:ARCH"])
    kb_before = _docs_storage().read_knowledge_base(_SPACE)
    by_id = {c.id: c for c in kb_before.components}
    page = next(c for c in kb_before.components if c.qualified_name == "page.557059")
    arch = next(c for c in kb_before.components
        if c.qualified_name == "collection.ARCH"
    )
    # Key rename, text preserved - description is its own component
    arch_description = by_id[f"{_SPACE}::collection.ARCH.description"]
    doc_pipeline["vectors"].deleted.clear()

    _ingest_docs("--incremental", selectors=["space:ENG"])

    expected = {page.id, arch.id, arch_description.id}
    expected |= {chunk_key(page.id, i) for i in range(page.chunk_count or 0)}
    expected |= {chunk_key(arch.id, i) for i in range(arch.chunk_count or 0)}
    expected |= {chunk_key(arch_description.id, i) for i in range(arch_description.chunk_count or 0)}
    assert set(doc_pipeline["vectors"].deleted) == expected

    storage = _docs_storage()
    kb = storage.read_knowledge_base(_SPACE)
    assert "page.557059" not in {c.qualified_name for c in kb.components}
    assert "557059" not in storage.list_document_keys(_SPACE)
    (tombstone,) = storage.read_source(_SPACE)["tombstones"]
    assert tombstone["page_id"] == "557059"
    assert tombstone["reason"] == "deselected"
    assert doc_pipeline["prepare_full"] == [True, True]


def test_delete_space_retraction_covers_the_whole_chunk_population(monkeypatch,
    fake_vectors, fake_confluence,
):
    """`_retract_space_vectors` is F1's second call site: before it, deleting a
    doc space leaked every chunk vector. Nothing in the benchmark harness can
    observe this wiring - this test is the only guard."""
    from lorekeeper.storage.embeddings import S3VectorsClient

    prepared = _prepared(fake_confluence)
    try:
        _, kb, chunks = _build(prepared)
    finally:
        prepared.cleanup()

    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    monkeypatch.setenv("LOREKEEPER_S3_VECTOR_BUCKET", "vb")
    monkeypatch.setattr(cli_module, "S3VectorsClient",
        lambda **kwargs: S3VectorsClient(vector_bucket="vb", client=fake_vectors),
    )

    cli_module._retract_space_vectors(_SPACE, kb)

    expected = {chunk.key for chunk in chunks}
    expected |= {component.id for component in kb.components}
    expected |= {f"{_SPACE}::overview"}
    assert set(fake_vectors.deleted) == expected


def test_an_incremental_build_carries_unchanged_components_verbatim(fake_confluence):
    """Chunks are recomputed only for fetched pages; the rest carry over."""
    full = _prepared(fake_confluence)
    try:
        _, prior_kb, _ = _build(full)
    finally:
        full.cleanup()

    from tests.unit.test_confluence_connector import _FakeConfluenceAPI

    bumped = _FakeConfluenceAPI.from_fixture()
    bumped.pages["786433"]["version"]["number"] = 8
    # Every page at its current version, so only the bump above moved.
    # fixture gained 810001/810002
    prior_source = {"resolved": {"491712": 3, "655565": 11, "786433": 7, "557059": 2,
        "800001": 1, "800002": 1, "800003": 1, "800004": 1,
        "810001": 1, "810002": 1,
    }}
    incremental = _prepared(bumped, prior_source=prior_source, full=False)
    try:
        builder, kb, chunks = _build(incremental, existing_kb=prior_kb)
    finally:
        incremental.cleanup()

    # Key rename, text preserved - filter to page.* for the page census
    assert {c.qualified_name for c in kb.components
        if c.type == "document" and c.qualified_name.startswith("page.")
    } == {f"page.{pid}" for pid in doc_fixture.EXPECTED_PAGE_IDS}
    carried = next(c for c in kb.components if c.qualified_name == "page.655565")
    prior_carried = next(c for c in prior_kb.components
        if c.qualified_name == "page.655565"
    )
    assert carried == prior_carried, "an unchanged page's component is carried verbatim"
    # Only the moved page (and the collection descriptions) were re-chunked.
    # Key rename, text preserved - descriptions own the chunk keys
    assert {c.component_id.split("::", 1)[1] for c in chunks} == {
        "collection.ARCH.description", "collection.ENG.description", "page.786433",
    }
    assert [d.doc_id for d in builder.extracted_documents] == ["786433"]


def _load_malformed_pages() -> dict:
    """The F10 pages, deliberately NOT in doc_fixture: invisible to
    load_pages() (a sibling directory) and to every space listing (their
    spaceId exists on no fixture space) - only this file serves them.

    Their ids are 9000xx and not 8000xx because the ladder pages took the
    800001-800004 block in the real fixture, and this test injects its pages into
    the same fake by `pages.update(...)`: a shared id would silently REPLACE a
    ladder page with a malformed one, which reads as a census failure rather than
    as the collision it is.
    """
    malformed_dir = doc_fixture.FIXTURE_DIR / "malformed" / "pages"
    return {path.stem: json.loads(path.read_text()) for path in sorted(malformed_dir.glob("*.json"))}


def test_a_malformed_adf_value_is_a_counted_parse_failure_with_no_artifacts(doc_pipeline):
    """F10, end to end: one page both layers reject (truncated) and one the
    CST passes but the decode rejects (trailing comment). Each ingests as a
    COUNTED failure - no component, no chunks, no documents/<id>.md, no
    vectors - where slice (a) shipped an uncounted zero-block page."""
    malformed = _load_malformed_pages()
    assert sorted(malformed) == ["900001", "900002"]
    doc_pipeline["fake_confluence"].pages.update(malformed)

    _ingest_docs(selectors=doc_fixture.SELECTORS + ["page:900001", "page:900002"])

    storage = _docs_storage()
    kb = storage.read_knowledge_base(_SPACE)
    assert kb.metadata["parse_failures"] == 2

    names = {c.qualified_name for c in kb.components}
    assert "page.900001" not in names and "page.900002" not in names
    # The healthy fixture pages are untouched by the malformed neighbors.
    assert {f"page.{pid}" for pid in doc_fixture.EXPECTED_PAGE_IDS} <= names

    assert "900001" not in storage.list_document_keys(_SPACE)
    assert "900002" not in storage.list_document_keys(_SPACE)
    assert storage.read_document(_SPACE, "900001") is None

    indexed = doc_pipeline["vectors"].vectors
    assert not [key for key in indexed if "page.900001" in key or "page.900002" in key]


# --- the doc->code join, end to end -----------------------------------------------


class _DocAndCodePipeline:
    """`doc_pipeline` plus a hand-written code sibling in the same hyperspace.

    The sibling is written straight into the store rather than ingested: the join
    reads a code space's *declarations* and its route/class components, so a
    two-component knowledge base is the whole of what one contributes here, and
    running a second extraction to produce it would only add a second thing to
    debug. It is the same `_sibling_kb()` shape Task 7's unit tests resolve
    against, so a rung that fires there fires here for the same reason.
    """

    doc_space = _SPACE
    sibling_space = "pay-svc@main"

    def __init__(self, pipeline, tmp_path) -> None:
        self.pipeline = pipeline
        self.tmp_path = tmp_path

    def ingest_sibling(self) -> MemoryStorage:
        """Land the code space: its knowledge base plus its membership.

        The hyperspace `stubbed_pipeline` pre-created is appended to, never
        replaced - a space belongs to exactly one hyperspace, and ingestion never
        creates one.
        """
        from tests.unit.test_doc_linker import _sibling_kb

        store = MemoryStorage("test-bucket")
        store.write_knowledge_base(_sibling_kb())
        membership = store.read_hyperspace("shop")
        if self.sibling_space not in membership.space_ids:
            membership.space_ids.append(self.sibling_space)
        store.write_hyperspace(membership)
        return store

    def _source_file(self, *, associations_only: bool) -> str:
        """The authored form: `documents` can only hang off a [[source]] table.

        `associations_only` narrows to ARCH, whose single page names no service
        any member declares - so that run resolves the operator's claim and
        nothing else, which is the annotation-only fragment the retraction sweep
        has to keep.
        """
        if associations_only:
            body = ('[[source]]\n'
                'confluence_space = "ARCH"\n'
                f'documents = ["{self.sibling_space}"]\n'
            )
        else:
            # The same set `doc_fixture.SELECTORS` names, authored as tables so
            # the ENG include can carry the association.
            body = ('[[source]]\n'
                'confluence_space = "ENG"\n'
                f'documents = ["{self.sibling_space}"]\n'
                '\n'
                '[[source]]\n'
                'confluence_space = "ARCH"\n'
                '\n'
                '[[source]]\n'
                'confluence_tree = "786433"\n'
                '\n'
                '[[source]]\n'
                'exclude_label = ["meeting-notes"]\n'
            )
        path = self.tmp_path / ("docs-assoc.toml" if associations_only else "docs.toml")
        path.write_text(body)
        return str(path)

    def run(self, *, skip_sibling: bool = False, associations_only: bool = False
    ) -> MemoryStorage:
        """The sibling first, then the doc ingest - so a rung has a target.

        Order is the whole point of `skip_sibling`: with the code space absent the
        doc ingest links against a hyperspace that declares nothing, which is the
        docs-before-code arrival the reconcile pass has to heal.
        """
        if not skip_sibling:
            self.ingest_sibling()
        _ingest_docs("--source-file",
            self._source_file(associations_only=associations_only), selectors=[],
        )
        return _docs_storage()

    def reconcile(self) -> None:
        """`hyperspace reconcile` - the same pass a membership change drives."""
        result = CliRunner().invoke(cli, ["hyperspace", "reconcile", "shop"])
        assert result.exit_code == 0, result.output


@pytest.fixture
def doc_pipeline_with_code_sibling(doc_pipeline, tmp_path):
    return _DocAndCodePipeline(doc_pipeline, tmp_path)


def test_a_doc_ingest_links_documents_edges_and_publishes_annotated_fragments(
    doc_pipeline_with_code_sibling,
):
    """End to end: fixture doc space + a code sibling in one hyperspace."""
    pipeline = doc_pipeline_with_code_sibling
    store = pipeline.run()

    shard = store.read_cross_repo_edges(pipeline.doc_space)
    kinds = {e.edge_type for e in shard.edges}
    # A doc shard holds the doc->code join AND the doc->doc references.
    assert kinds <= {"DOCUMENTS", "REFERENCES_REMOTE"}
    fragment = store.read_inbound_edges("pay-svc@main", pipeline.doc_space)
    assert fragment is not None
    assert any(a.evidence == "declared" for a in fragment.documented_by)
    # The doc pass ran, rather than failing into the link step's non-fatal
    # `except`: without this a swallowed error reads as "no edges to find".
    stats = store.read_status(pipeline.doc_space).stats
    assert stats["cross_repo_link"] == "linked"
    assert stats["documents_annotations"] == len(fragment.documented_by)
    assert stats["documents_link"]["declared_associations"] == 1


def test_page_links_with_no_resolving_space_are_pending_references_remote(doc_pipeline):
    """810001's three non-own links (810003, 810004, 810099) pend in the shard;
    655565 resolves intra-space and is the KB field's population, not an edge."""
    _ingest_docs()
    storage = _docs_storage()
    shard = storage.read_cross_repo_edges(_SPACE)
    refs = [e for e in shard.edges if e.edge_type == "REFERENCES_REMOTE"]
    assert sorted(e.match.page_id for e in refs) == ["810003", "810004", "810099"]
    assert all(e.pending for e in refs)
    stats = storage.read_status(_SPACE).stats
    assert stats["documents_link"]["references_remote_pending"] == 3
    assert stats["documents_link"]["references_remote_resolved"] == 0


def test_a_doc_spaces_status_carries_no_cross_repo_edge_count(
    doc_pipeline_with_code_sibling,
):
    """A doc ingest must not raise the keys that count calls and imports.

    The DOCUMENTS shard rides `LinkOutcome.edges` (the fragment fan-out reads it
    there), so `as_stats` would otherwise report doc assertions under
    `cross_repo_edges`/`cross_repo_calls` - keys that read 0 in every doc space's
    status.json before the doc->code join, and that a reader takes as "how much of the call
    graph is traversable". Asserted end to end rather than on the model alone,
    because the whole point is what the persisted object says.
    """
    pipeline = doc_pipeline_with_code_sibling
    store = pipeline.run()

    shard = store.read_cross_repo_edges(pipeline.doc_space)
    assert shard.edges, "vacuous unless the pass actually produced DOCUMENTS edges"
    stats = store.read_status(pipeline.doc_space).stats
    for key in ("cross_repo_edges",
        "cross_repo_pending_edges",
        "cross_repo_edges_total",
        "cross_repo_unmatched_calls",
        "cross_repo_calls",
        "cross_repo_symbol_edges",
    ):
        assert stats[key] == 0, f"{key} counted a DOCUMENTS edge"
    # Not lost, just reported as its own population.
    link = stats["documents_link"]
    assert link["documents_edges_resolved"] + link["documents_edges_pending"] > 0


def test_docs_before_code_heals_on_reconcile_with_no_doc_reingest(
    doc_pipeline_with_code_sibling,
):
    """The registration blocker fix: the doc space registers off its
    source.json references, so the sibling's arrival resolves rung 1."""
    pipeline = doc_pipeline_with_code_sibling
    store = pipeline.run(skip_sibling=True)            # doc space alone: nothing resolves
    assert store.read_inbound_edges("pay-svc@main", pipeline.doc_space) is None
    pipeline.ingest_sibling()                          # code space lands
    pipeline.reconcile()                               # the pass the event drives
    fragment = store.read_inbound_edges("pay-svc@main", pipeline.doc_space)
    assert fragment is not None and (fragment.edges or fragment.documented_by)


def test_an_association_only_edit_takes_effect_without_force(doc_pipeline, tmp_path):
    first = tmp_path / "a.toml"
    first.write_text('[[source]]\nconfluence_space = "ENG"\n')
    _ingest_docs("--source-file", str(first), selectors=[])
    second = tmp_path / "b.toml"
    second.write_text('[[source]]\nconfluence_space = "ENG"\ndocuments = ["pay-svc@main"]\n')
    result = _ingest_docs("--source-file", str(second), selectors=[])

    # Same digest, same selectors: the duplicate gate owns this run, and before
    # the doc->code join it returned having silently discarded the edit.
    assert "Associations refreshed" in result.output
    # The counts, not just the fact. The line has to disclose scale, so the add
    # case names what it added.
    assert "0 -> 1 claims" in result.output
    source = _docs_storage().read_source(_SPACE)
    assert source["declared_associations"] == {"space:ENG": ["pay-svc@main"]}

    # And back out: the table that authors none retracts them - `owners`
    # semantics, and the one outcome the old fixed message hid completely. The
    # gate is the same gate, so what has to differ is the output an operator
    # reads; asserted as a difference and not only as two substrings, because
    # the defect was two runs being indistinguishable.
    wiped = _ingest_docs("--source-file", str(first), selectors=[])
    assert "Associations refreshed" in wiped.output
    assert "1 -> 0 claims" in wiped.output and "all retracted" in wiped.output
    assert wiped.output != result.output
    assert _docs_storage().read_source(_SPACE)["declared_associations"] == {}


def test_an_annotation_only_fragment_survives_republish(doc_pipeline_with_code_sibling):
    """The retraction-union fix: no edges, one declared association."""
    pipeline = doc_pipeline_with_code_sibling
    store = pipeline.run(associations_only=True)
    assert not store.read_cross_repo_edges(pipeline.doc_space).edges
    pipeline.reconcile()                               # a second publish pass
    fragment = store.read_inbound_edges("pay-svc@main", pipeline.doc_space)
    assert fragment is not None and fragment.documented_by


# --- hierarchy, typed fields, description component (Task 3) ------------------


def test_the_doc_kb_carries_the_three_typed_populations(doc_pipeline):
    """Contains/references/described_by, resolved ids, sibling order."""
    _ingest_docs()
    kb = _docs_storage().read_knowledge_base(_SPACE)
    eng = f"{_SPACE}::collection.ENG"
    # fixture gained 810001/810002; 810002 is an orphan (parent 700001
    # excluded) so it attaches to collection.ENG directly, both at position 1
    # so sibling order is id string order: 491712 < 810002.
    assert kb.contains[eng] == [f"{_SPACE}::page.491712", f"{_SPACE}::page.810002"]
    assert kb.contains[f"{_SPACE}::collection.ARCH"] == [f"{_SPACE}::page.557059"]
    # 810001 is a child of 491712 at position 8, so it sorts last.
    assert kb.contains[f"{_SPACE}::page.491712"] == [f"{_SPACE}::page.655565",
        f"{_SPACE}::page.786433", f"{_SPACE}::page.800001", f"{_SPACE}::page.800002",
        f"{_SPACE}::page.800003", f"{_SPACE}::page.800004",
        f"{_SPACE}::page.810001",
    ]
    assert kb.described_by[eng] == [f"{_SPACE}::collection.ENG.description"]
    assert kb.references[f"{_SPACE}::page.491712"] == [f"{_SPACE}::page.655565",
        f"{_SPACE}::page.786433",
    ]
    assert kb.references[f"{_SPACE}::page.786433"] == [f"{_SPACE}::page.557059",
        f"{_SPACE}::page.655565",
    ]
    # 810001 links to 655565 (same-space); the OPS links are cross-space/pending.
    assert kb.references[f"{_SPACE}::page.810001"] == [f"{_SPACE}::page.655565"]
    assert kb.metadata["contains_edges"] == 10
    assert kb.metadata["described_by_edges"] == 2
    assert kb.metadata["references_edges"] == 5
    assert kb.metadata["max_tree_depth"] == 2
    assert kb.metadata["orphan_pages"] == 1


def test_the_description_is_its_own_component_and_the_collection_carries_none(doc_pipeline):
    """Ruling A: the slice's ONE sanctioned byte event - a key rename, text preserved."""
    _ingest_docs()
    kb = _docs_storage().read_knowledge_base(_SPACE)
    by_id = {c.id: c for c in kb.components}
    coll = by_id[f"{_SPACE}::collection.ENG"]
    desc = by_id[f"{_SPACE}::collection.ENG.description"]
    assert coll.docstring is None and coll.chunk_count == 0
    assert desc.type == "document"
    assert desc.qualified_name == "collection.ENG.description" == desc.stable_key
    assert desc.name == "Engineering description"
    assert desc.docstring.startswith("Engineering space - ")
    assert desc.chunk_count == 1 and desc.file_path == "/wiki/spaces/ENG"


def test_an_empty_description_yields_no_component_and_no_edge(doc_pipeline):
    """An absent edge, not an edge to an empty node (spec §1)."""
    fake = doc_pipeline["fake_confluence"]
    # Blank ENG's description in the fake's space-detail store - the dict
    # from_fixture loaded out of space_ENG.json; grep _collection_detail in
    # test_confluence_connector.py for the attribute's real name.
    fake.space_details["ENG"]["description"]["plain"]["value"] = ""
    _ingest_docs()
    kb = _docs_storage().read_knowledge_base(_SPACE)
    ids = {c.id for c in kb.components}
    assert f"{_SPACE}::collection.ENG.description" not in ids
    assert f"{_SPACE}::collection.ENG" not in kb.described_by
    assert kb.metadata["described_by_edges"] == 1     # ARCH is still described


def test_an_orphan_page_attaches_to_its_collection_and_is_counted(doc_pipeline):
    """Ruling H: 810002's parent is the label-excluded 700001 - selected page,
    unselected parent, the definition of an orphan."""
    _ingest_docs()
    storage = _docs_storage()
    kb = storage.read_knowledge_base(_SPACE)
    assert f"{_SPACE}::page.810002" in kb.contains[f"{_SPACE}::collection.ENG"]
    assert kb.metadata["orphan_pages"] == 1
    assert "810002" not in storage.read_source(_SPACE)["parents"]
    page = storage.read_document(_SPACE, "810002")
    assert page.breadcrumb == "Engineering / Orphaned retro notes"


# --- Q14 reaper, B6 warning, print clauses --------------------------------


def test_reap_tombstones_is_carried_only_returned_and_unreferenced_drop():
    """Ruling I: rules (a)/(b) filter CARRIED entries; fresh removals append later."""
    from lorekeeper.cli import _reap_tombstones
    carried = [
        {"page_id": "1", "title": "returned", "last_version": 1, "reason": "deleted_upstream", "removed_at": "t"},
        {"page_id": "2", "title": "referenced", "last_version": 1, "reason": "archived", "removed_at": "t"},
        {"page_id": "3", "title": "forgotten", "last_version": 1, "reason": "deselected", "removed_at": "t"},
    ]
    # Own blocks empty; a SIBLING's block is what keeps entry 2 alive - the
    # "own or any sibling doc space's" half of rule (b).
    blocks = [{}, {"9": {"links": [{"href": "/pages/2", "page_id": "2"}]}}]

    kept = _reap_tombstones(carried, {"1": 1}, blocks)

    assert [t["page_id"] for t in kept] == ["2"]     # 1 returned, 3 unreferenced


def test_a_returned_page_loses_its_tombstone_on_the_next_ingest(doc_pipeline):
    _ingest_docs()
    fake = doc_pipeline["fake_confluence"]
    removed = fake.pages.pop("655565")
    _ingest_docs()                                    # writes the fresh tombstone
    assert [t["page_id"] for t in _docs_storage().read_source(_SPACE)["tombstones"]] == ["655565"]

    fake.pages["655565"] = removed                    # the page returns
    _ingest_docs()

    assert _docs_storage().read_source(_SPACE)["tombstones"] == []


def test_a_referenced_tombstone_is_kept_and_an_unreferenced_one_is_reaped(doc_pipeline):
    """557059 is linked by 786433's references block; 800002 is linked by nothing
    in the OWN space (810001's link block lives in the same space here, so use a
    page genuinely unreferenced: 800002)."""
    _ingest_docs()
    fake = doc_pipeline["fake_confluence"]
    del fake.pages["557059"]
    del fake.pages["800002"]
    _ingest_docs()                                    # both tombstones fresh: recorded
    stones = {t["page_id"] for t in _docs_storage().read_source(_SPACE)["tombstones"]}
    assert stones == {"557059", "800002"}

    fake.retitle("655565", "Standards - Python services v2")  # any digest-moving change
    _ingest_docs()

    stones = {t["page_id"] for t in _docs_storage().read_source(_SPACE)["tombstones"]}
    assert stones == {"557059"}                       # referenced kept, unreferenced reaped


def test_two_doc_spaces_selecting_one_page_warn_and_never_forbid(doc_pipeline):
    """B6: same site, overlapping resolved sets - a warning naming both spaces
    and the pages, and a successful ingest."""
    _ingest_docs()
    result = _ingest_docs(space_id="eng-two@confluence", selectors=["tree:786433"])

    assert "eng-two@confluence and platform-docs@confluence both select page(s)" in result.output
    assert "786433" in result.output
    assert "(B6: warn, never forbid)" in result.output


def test_the_references_population_prints_its_own_clause(doc_pipeline):
    """Ruling D: never summed into the DOCUMENTS clause; only when non-zero."""
    result = _ingest_docs()
    assert "0 REFERENCES edge(s) resolved, 3 pending, 0 deleted" in result.output
