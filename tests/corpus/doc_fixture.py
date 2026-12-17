"""Loader over ``tests/fixtures/confluence`` - the doc corpus, and its pin.

The code side has a pinned corpus SHA (``corpora.py``); the doc side's analogue
is this file's committed counts. Imported by ``benchmarks/baseline.py`` and by
the unit suite, so a fixture change cannot move only one of them: if the fixture
gains a page, ``docs.documents`` moves and ``FIXTURE_INTACT`` tells the reviewer
whether that was the fixture or the extractor. A fixture change therefore
requires re-baselining ``docs.*`` deliberately, here and in ``BASELINES``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "confluence"

#: The site the fixture corpus belongs to. A deliberately neutral example host
#: (the fixture used to carry a real customer site, which then leaked into
#: probe notes and docs that quoted it); hermetic code takes the site from
#: here, never from `lorekeeper.toml`, whose `confluence_url` is the *live*
#: site and machine-specific. Same-site classification compares whole
#: hostnames, and four page bodies carry hrefs on this host, so changing this
#: value means changing those fixtures with it - together, or the
#: REFERENCES/REFERENCES_REMOTE censuses move.
SITE = "https://acme.atlassian.net/wiki"
HOST = "https://acme.atlassian.net"
EMAIL = "you@acme.com"

#: The fixture corpus' canonical selector list. `tree:786433` is load-bearing:
#: it is the one selector that reaches the archived page 329999 (through
#: `descendants`, the endpoint measured to ignore `status`), so removing it
#: silently stops exercising the D13 drop. The exclude subtracts the labelled
#: meeting-notes page 700001 - and 329999 deliberately carries no label, or the
#: exclude would subtract it before the drop ever fired.
SELECTORS: List[str] = ["space:ENG", "space:ARCH", "tree:786433",
    "exclude:label:meeting-notes",
]

#: What the selectors resolve to, with the archived page already dropped.
EXPECTED_PAGE_IDS = frozenset({"491712", "655565", "786433", "557059",
    "800001", "800002", "800003", "800004", "810001", "810002",
})
EXPECTED_COLLECTIONS = ("ARCH", "ENG")
ARCHIVED_PAGE_ID = "329999"

#: The committed census - the doc side's corpus pin (design step 0 of the
#: neutrality procedure). If the fixture gains a page or a section, these move
#: and `docs.fixture_intact` says so; re-baseline `docs.*` deliberately.
#: Re-baselined 2026-08-27 for the ladder pages 800001-800004: one page per
#: rung (declared name, alias prose, label-only, mermaid/mention), which is why
#: four of the eight carry a single chunk each.
#: Re-baselined 2026-08-28: fixture gained 810001 (the reference-legs
#: page, ENG child of 491712 at position 8) and 810002 (the deliberate orphan,
#: Ruling H, ENG page whose parent 700001 is label-excluded). OPS pages
#: 810003/810004 are in the fixture but reached only by the probe-local
#: `space:OPS` selector, so no default census sees them.
EXPECTED_PAGES = 10
EXPECTED_COLLECTION_COUNT = 2
EXPECTED_CHUNKS = 17          # 15 page chunks + one per collection description (keyed collection.<KEY>.description)
EXPECTED_NON_CURRENT_DROPPED = 1


def load_spaces() -> List[Dict[str, Any]]:
    """The site's space listing (four spaces; only ENG and ARCH are selected)."""
    return json.loads((FIXTURE_DIR / "spaces.json").read_text())


def load_space_details() -> Dict[str, Dict[str, Any]]:
    """Per-space detail (description + homepageId), keyed by space key."""
    return {
        path.stem.removeprefix("space_"): json.loads(path.read_text())
        for path in sorted(FIXTURE_DIR.glob("space_*.json"))
    }


def load_pages() -> Dict[str, Dict[str, Any]]:
    """Full page objects (ADF body included), keyed by page id."""
    return {
        path.stem: json.loads(path.read_text())
        for path in sorted((FIXTURE_DIR / "pages").glob("*.json"))
    }


def load_labels() -> Dict[str, List[str]]:
    """Page labels, verbatim; `[]` for an unlabelled page."""
    return json.loads((FIXTURE_DIR / "labels.json").read_text())


# --- the fixture as a store -------------------------------------------------------
#
# Two builders over the same bytes, so the unit suite, the benchmark probes and the
# fixture-backed evaluation catalogs (evaluation/data/fixture/) measure one corpus.
# Both run SHIPPED code end to end - the connector over the fake REST API, the
# builder's `process_documents`, the CLI's doc-space writer - because baseline.py's own
# scars (`bind_seam_endpoints`, `probe_call_graph`) record what a probe over a
# reimplementation costs: wrong by 178 edges. The imports are local so this module
# stays a plain loader for everything that only wants the census.

#: The space id the fixture-backed evaluation store uses - the design record's own
#: example id, so a catalog pin reads like the doc that explains it.
STORE_SPACE_ID = "platform-docs@confluence"
#: Every space belongs to exactly one hyperspace; this is the fixture store's.
STORE_HYPERSPACE_ID = "fixture"


def build_doc_extraction(store_root: Path, *,
    fake: Any = None,
    selectors: Optional[List[str]] = None,
    space_id: str = STORE_SPACE_ID,
) -> Tuple[Any, Any, Any, List[Any], Any, Any]:
    """The fixture doc space through the shipped extraction path into a LocalStorage.

    Returns ``(connector, builder, kb, chunks, store, resolution)`` - what the benchmark
    probes consume. Writes the KB, `source.json` and the page bodies; NOT status, overview
    or hyperspace membership, which `build_doc_store` adds for a store a server can serve.

    Re-runnable against an existing store: the WRITER sees the prior source.json
    from the store (so a second build of the same space tombstones deleted pages through
    the shipped writer), while the CONNECTOR is deliberately constructed without one, so
    the second build is a full re-fetch, never incremental.
    """
    import httpx

    from lorekeeper.cli import _write_doc_space_objects
    from lorekeeper.ingestion.connectors.confluence import (ConfluenceConnector,
        parse_selector,
    )
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
    from lorekeeper.models.config import LorekeeperConfig
    from lorekeeper.storage.local_storage import LocalStorage
    from tests.unit.test_confluence_connector import _FakeConfluenceAPI

    if fake is None:
        fake = _FakeConfluenceAPI.from_fixture()
    if selectors is None:
        selectors = list(SELECTORS)
    # The fixture's own site and account (this module is the census, so it owns them) -
    # never lorekeeper.toml's confluence_url, which is the live site.
    connector = ConfluenceConnector(SITE,
        LorekeeperConfig(confluence_email=EMAIL),
        selectors=[parse_selector(s) for s in selectors],
        client=httpx.Client(base_url=HOST, transport=httpx.MockTransport(fake.handler)),
    )
    prepared = connector.prepare("confluence")
    builder = KnowledgeBaseBuilder(space_id=space_id, repo_url=SITE, commit_sha=prepared.commit_sha)
    kb, chunks = builder.process_documents(prepared.path)

    store = LocalStorage(store_root)
    store.write_knowledge_base(kb)
    _write_doc_space_objects(store,
        space_id=space_id,
        kb=kb,
        builder=builder,
        chunks=chunks,
        prepared_path=prepared.path,
        prior_source=store.read_source(space_id),
        prior_kb=None,
        selectors_changed=False,
        commit_sha=prepared.commit_sha,
        connector=connector,
    )
    resolution = connector._resolve()
    prepared.cleanup()
    return connector, builder, kb, chunks, store, resolution


def build_doc_store(store_root: Path, *,
    space_id: str = STORE_SPACE_ID,
    hyperspace_id: str = STORE_HYPERSPACE_ID,
    fake: Any = None,
    selectors: Optional[List[str]] = None,
) -> Any:
    """The fixture doc space as a complete, servable store: a LocalStorage.

    `build_doc_extraction` plus the objects `_run_ingest` writes around it, in its order:
    the reverse index, the overview (deterministic for a doc space - a collection census,
    which is what makes the space findable through `search_spaces`), the hyperspace
    membership, and `status.json` LAST, because its presence is the completion marker that
    `list_repositories` reads the commit and component count from.

    No vector index: S3 Vectors is the only place a vector lives, so a server over this
    store answers every search by the substring fallback. That is the shape the fixture
    evaluation catalogs pin, not a gap to paper over.
    """
    from datetime import datetime, timezone

    from lorekeeper.ingestion.kb_builder import build_reverse_index
    from lorekeeper.ingestion.summarizer import deterministic_overview
    from lorekeeper.models.schema import Hyperspace, IngestionStatus

    _connector, _builder, kb, chunks, store, _resolution = build_doc_extraction(store_root,
        fake=fake, selectors=selectors, space_id=space_id,
    )
    store.write_reverse_index(build_reverse_index(kb))
    store.write_overview(deterministic_overview(kb))
    record = store.read_hyperspace(hyperspace_id) or Hyperspace(id=hyperspace_id,
        name=hyperspace_id, space_ids=[],
    )
    if space_id not in record.space_ids:
        record.space_ids = sorted({*record.space_ids, space_id})
        store.write_hyperspace(record)
    store.write_status(IngestionStatus(space_id=space_id,
        repo_url=kb.repo_url,
        last_commit_sha=kb.commit_sha,
        last_ingested_at=datetime.now(timezone.utc),
        status="completed",
        stats={"components": len(kb.components), "kind": kb.kind, "chunks": len(chunks)},
    ))
    return store
