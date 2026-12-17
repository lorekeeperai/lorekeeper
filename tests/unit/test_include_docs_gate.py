"""The include_docs gate and the doc-tier traversal.

Eight properties, in the order they matter:

- **A10.** A store that gains a doc shard and a doc-written inbound fragment
  must not move a single byte of a flagless `trace_dependencies` payload. The
  gate sits at `add_cross_repo_edges`, the only fold point for cross-repo edges,
  so this holds by construction rather than by a filter per consumer - and the
  test is what keeps it that way.
- **A10 sibling.** A store that additionally gains KB typed fields
  (contains/references/described_by), a doc ReverseIndex, and REFERENCES_REMOTE
  shard+fragment edges must also not move a single byte of a flagless trace.
- **With the flag** the documenting page is a real node, labelled `DOCUMENTS`
  and carrying Q5's freshness *evidence* (the page's own edit time against the
  target space's ingest time) rather than a staleness verdict.
- **The `ensure_reverse` carve-out (Ruling 15).** A store ingested before
  inbound fragments existed answers reverse queries from the shard scan. Its
  branch now keys on whether a fragment held an edge outside DOC_EDGE_TYPES,
  not on "a fragment held a non-DOCUMENTS edge": a doc space writing the first
  fragment a legacy store ever had must not silence its code callers.
- **Forward from a page** crosses into code only with the flag, which is the
  same gate seen from the other side.
- **Flagged downstream doc trace** follows the doc tier's own labels: CONTAINS
  to pages, DESCRIBED_BY to descriptions, REFERENCES between pages - never CALLS.
- **Upstream reverse doc answers** come from materialized reverse-index reads
  (ensure_reverse's doc folds), not from whatever the forward KB fold happened
  to load: a reverse-only entry in the stored index reaches through folds that
  the forward adjacency cannot provide.
- **REFERENCES_REMOTE freshness exclusion.** Freshness evidence is doc-to-code
  only (Q5); the DOCUMENTS equality at the stamp site is deliberate, pinned here.

The fixtures build a `LocalStorage` tree by hand (the `test_lazy_reads.py`
idiom) and hand back an `add_*` callable, so a test can measure the store
before and after the doc artifacts land without rebuilding the server.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Callable, Tuple

import pytest

from lorekeeper.mcp_server.server import LorekeeperMCPServer
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import (Component,
    CrossRepoEdge,
    CrossRepoEdges,
    DocumentedBy,
    HttpMatch,
    InboundEdges,
    IngestionStatus,
    KnowledgeBase,
    PageMatch,
    ReverseIndex,
)
from lorekeeper.storage.local_storage import LocalStorage

CODE_SPACE = "order-service@main"
CALLER_SPACE = "checkout-web@main"
DOC_SPACE = "ops-wiki@main"
DOC_SPACE_B = "ops-docs@confluence"

PAGE_ID = "800001"
PAGE_EDITED_AT = "2026-08-20T09:15:00.000Z"
CODE_INGESTED_AT = datetime(2026, 8, 25, 11, 30, 0)

ROUTE_QN = "route:GET:/orders"
ROUTE_ID = f"{CODE_SPACE}::{ROUTE_QN}"
HANDLER_ID = f"{CODE_SPACE}::app.orders.list_orders"
CALLER_ID = f"{CALLER_SPACE}::app.checkout.place_order"
CALLER_ENTRY_ID = f"{CALLER_SPACE}::app.checkout.submit"
PAGE_COMPONENT_ID = f"{DOC_SPACE}::page.{PAGE_ID}"
PAGE2_COMPONENT_ID = f"{DOC_SPACE}::page.5"
COLLECTION_ID = f"{DOC_SPACE}::collection.ENG"
DESCRIPTION_ID = f"{DOC_SPACE}::collection.ENG.description"
PAGE_B_COMPONENT_ID = f"{DOC_SPACE_B}::page.810003"
PAGE3_COMPONENT_ID = f"{DOC_SPACE}::page.3"
# PAGE4 exists ONLY in the reverse index (referenced_by), not in the KB's references
# field. This ensures test_an_upstream_flagged_trace_answers_containment_from_the_reverse_index
# cannot pass from the forward _add_edge bidirectionality alone.
PAGE4_COMPONENT_ID = f"{DOC_SPACE}::page.4"


def _function(space_id: str, qualified_name: str, line: int) -> Component:
    return Component(id=f"{space_id}::{qualified_name}",
        type="function",
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        file_path=f"{qualified_name.split('.')[1]}/app.py",
        start_line=line,
        end_line=line + 6,
        signature=f"def {qualified_name.rsplit('.', 1)[-1]}()",
        language="python",
        space_id=space_id,
    )


def _code_kb() -> KnowledgeBase:
    """The served space: one route node plus the handler one HANDLED_BY hop on."""
    return KnowledgeBase(space_id=CODE_SPACE,
        repo_url=f"https://example.com/{CODE_SPACE.split('@')[0]}.git",
        commit_sha="c" * 40,
        service_name="order-service",
        components=[
            Component(id=ROUTE_ID,
                type="route",
                name="GET /orders",
                qualified_name=ROUTE_QN,
                file_path="orders/api.py",
                start_line=12,
                language="python",
                space_id=CODE_SPACE,
                framework="flask",
            ),
            _function(CODE_SPACE, "app.orders.list_orders", 20),
        ],
        handled_by={ROUTE_ID: [HANDLER_ID]},
    )


def _caller_kb() -> KnowledgeBase:
    """The consuming space: an entry point calling the component that calls out."""
    return KnowledgeBase(space_id=CALLER_SPACE,
        repo_url=f"https://example.com/{CALLER_SPACE.split('@')[0]}.git",
        commit_sha="d" * 40,
        service_name="checkout-web",
        components=[
            _function(CALLER_SPACE, "app.checkout.submit", 8),
            _function(CALLER_SPACE, "app.checkout.place_order", 40),
        ],
        call_graph={CALLER_ENTRY_ID: [CALLER_ID]},
    )


def _doc_kb() -> KnowledgeBase:
    """A doc space holding page, collection, and description components, plus the
    typed KB fields (contains/references/described_by)."""
    return KnowledgeBase(space_id=DOC_SPACE,
        repo_url="https://example.atlassian.net/wiki",
        commit_sha="e" * 40,
        kind="docs",
        components=[
            Component(id=PAGE_COMPONENT_ID,
                type="document",
                name="Order service runbook",
                qualified_name=f"page.{PAGE_ID}",
                file_path=f"/wiki/spaces/OPS/pages/{PAGE_ID}",
                start_line=1,
                language="confluence",
                space_id=DOC_SPACE,
                stable_key=f"page.{PAGE_ID}",
                chunk_count=0,
            ),
            Component(id=PAGE2_COMPONENT_ID,
                type="document",
                name="Detailed runbook page 2",
                qualified_name="page.5",
                file_path="/wiki/spaces/OPS/pages/5",
                start_line=1,
                language="confluence",
                space_id=DOC_SPACE,
                stable_key="page.5",
                chunk_count=0,
            ),
            Component(id=COLLECTION_ID,
                type="collection",
                name="Engineering",
                qualified_name="collection.ENG",
                file_path="/wiki/spaces/OPS",
                start_line=1,
                language="confluence",
                space_id=DOC_SPACE,
                stable_key="collection.ENG",
                chunk_count=0,
            ),
            Component(id=DESCRIPTION_ID,
                type="document",
                name="Engineering description",
                qualified_name="collection.ENG.description",
                file_path="/wiki/spaces/OPS",
                start_line=1,
                language="confluence",
                space_id=DOC_SPACE,
                stable_key="collection.ENG.description",
                chunk_count=0,
            ),
            Component(id=PAGE3_COMPONENT_ID,
                type="document",
                name="Related note",
                qualified_name="page.3",
                file_path="/wiki/spaces/OPS/pages/3",
                start_line=1,
                language="confluence",
                space_id=DOC_SPACE,
                stable_key="page.3",
                chunk_count=0,
            ),
            Component(id=PAGE4_COMPONENT_ID,
                type="document",
                name="Reverse-only note",
                qualified_name="page.4",
                file_path="/wiki/spaces/OPS/pages/4",
                start_line=1,
                language="confluence",
                space_id=DOC_SPACE,
                stable_key="page.4",
                chunk_count=0,
            ),
        ],
        contains={COLLECTION_ID: [PAGE_COMPONENT_ID], PAGE_COMPONENT_ID: [PAGE2_COMPONENT_ID]},
        references={PAGE_COMPONENT_ID: [PAGE2_COMPONENT_ID, PAGE3_COMPONENT_ID]},
        described_by={COLLECTION_ID: [DESCRIPTION_ID]},
    )


def _doc_kb_b() -> KnowledgeBase:
    """A minimal doc space for the cross-space REFERENCES_REMOTE target."""
    return KnowledgeBase(space_id=DOC_SPACE_B,
        repo_url="https://acme.atlassian.net/wiki",
        commit_sha="f" * 40,
        kind="docs",
        components=[
            Component(id=PAGE_B_COMPONENT_ID,
                type="document",
                name="OPS runbook page 810003",
                qualified_name="page.810003",
                file_path="/wiki/spaces/OPS/pages/810003",
                start_line=1,
                language="confluence",
                space_id=DOC_SPACE_B,
                stable_key="page.810003",
                chunk_count=0,
            )
        ],
    )


def _call_edge() -> CrossRepoEdge:
    """The code seam: checkout-web calls the order-service route."""
    return CrossRepoEdge(from_id=CALLER_ID,
        to_id=ROUTE_ID,
        edge_type="CALLS_REMOTE",
        match=HttpMatch(service="order-service", method="GET", path="/orders"),
        confidence=1.0,
        source="ast",
        evidence="GET http://order-service/orders",
    )


def _documents_edge() -> CrossRepoEdge:
    """The doc seam: the runbook page documents the route (rung 2, `human`)."""
    return CrossRepoEdge(from_id=PAGE_COMPONENT_ID,
        to_id=ROUTE_ID,
        edge_type="DOCUMENTS",
        match=HttpMatch(service="order-service", method="GET", path="/orders"),
        confidence=1.0,
        source="human",
        evidence="page association (label): GET /orders -> /orders",
    )


def _write_code_and_caller(store: LocalStorage, *, fragments: bool) -> None:
    """The two code spaces, with the caller's outbound shard always written.

    `fragments=False` reproduces a store ingested before inbound fragments
    existed: the caller's shard is the only record of the seam, so a reverse
    query has to find it by scanning shards.
    """
    for kb in (_code_kb(), _caller_kb()):
        store.write_knowledge_base(kb)
    store.write_status(IngestionStatus(space_id=CODE_SPACE,
        repo_url=_code_kb().repo_url,
        last_commit_sha="c" * 40,
        last_ingested_at=CODE_INGESTED_AT,
        status="completed",
    ))
    store.write_cross_repo_edges(CrossRepoEdges(space_id=CALLER_SPACE, edges=[_call_edge()])
    )
    if fragments:
        store.write_inbound_edges(InboundEdges(callee_space=CODE_SPACE,
            caller_space=CALLER_SPACE,
            edges=[_call_edge()],
        ))


def _references_remote_edge(resolved: bool) -> CrossRepoEdge:
    if resolved:
        return CrossRepoEdge(from_id=PAGE_COMPONENT_ID, to_id=PAGE_B_COMPONENT_ID,
            edge_type="REFERENCES_REMOTE",
            match=PageMatch(site="https://acme.atlassian.net/wiki", page_id="810003"),
            confidence=1.0, source="ast",
            evidence="page link: /wiki/spaces/OPS/pages/810003 -> ops-docs@confluence",
        )
    return CrossRepoEdge(from_id=PAGE_COMPONENT_ID, to_id=None,
        edge_type="REFERENCES_REMOTE",
        match=PageMatch(site="https://acme.atlassian.net/wiki", page_id="810099"),
        confidence=0.0, source="ast",
        evidence="pending: page 810099 (no doc space in the hyperspace resolves it)",
    )


def _write_doc_space(store: LocalStorage) -> None:
    """Everything a doc space publishes that the read side can reach: the KB, the
    reverse index, the outbound shard (with REFERENCES_REMOTE edges),
    the annotated inbound fragments, and `source.json`'s `edited_at` (Q5)."""
    store.write_knowledge_base(_doc_kb())
    store.write_knowledge_base(_doc_kb_b())
    # PAGE4 appears ONLY in contained_by (no forward counterpart in kb.contains).
    # This ensures the upstream-containment test cannot pass from _add_edge's
    # bidirectionality alone: only ensure_reverse's doc fold can reach PAGE4.
    store.write_reverse_index(ReverseIndex(space_id=DOC_SPACE, callers={},
        contained_by={
            PAGE_COMPONENT_ID: [COLLECTION_ID],
            PAGE2_COMPONENT_ID: [PAGE_COMPONENT_ID],
            PAGE4_COMPONENT_ID: [PAGE2_COMPONENT_ID],
        },
        referenced_by={PAGE2_COMPONENT_ID: [PAGE_COMPONENT_ID], PAGE3_COMPONENT_ID: [PAGE_COMPONENT_ID]},
        describes={DESCRIPTION_ID: [COLLECTION_ID]},
    ))
    store.write_cross_repo_edges(CrossRepoEdges(space_id=DOC_SPACE,
        edges=[_documents_edge(), _references_remote_edge(True), _references_remote_edge(False)])
    )
    # The doc-written fragment for the code space carries DOCUMENTS + REFERENCES_REMOTE
    # so the legacy carve-out test exercises a mixed-type fragment.
    store.write_inbound_edges(InboundEdges(callee_space=CODE_SPACE,
        caller_space=DOC_SPACE,
        edges=[_documents_edge(), _references_remote_edge(True)],
        documented_by=[
            DocumentedBy(from_id=PAGE_COMPONENT_ID,
                to_space=CODE_SPACE,
                source="human",
                evidence="page association (label): order-service",
                page_edited_at=PAGE_EDITED_AT,
            )
        ],
    ))
    # The cross-doc-space fragment for the REFERENCES_REMOTE edge.
    store.write_inbound_edges(InboundEdges(callee_space=DOC_SPACE_B,
        caller_space=DOC_SPACE,
        edges=[_references_remote_edge(True)],
    ))
    store.write_source(DOC_SPACE, {
        "version": "1.0",
        "space_id": DOC_SPACE,
        "resolved": {PAGE_ID: 4},
        "edited_at": {PAGE_ID: PAGE_EDITED_AT},
        "titles": {PAGE_ID: "Order service runbook"},
    })


def _server(store: LocalStorage) -> LorekeeperMCPServer:
    return LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)


@pytest.fixture
def doc_edge_store(tmp_path: Path,
) -> Tuple[LorekeeperMCPServer, Callable[[], None], str]:
    """A fragment-era store, plus the callable that lands the doc artifacts."""
    store = LocalStorage(tmp_path)
    _write_code_and_caller(store, fragments=True)

    def add_doc_artifacts() -> None:
        _write_doc_space(store)

    return _server(store), add_doc_artifacts, ROUTE_ID


@pytest.fixture
def legacy_store(tmp_path: Path,
) -> Tuple[LorekeeperMCPServer, Callable[[], None], str, str]:
    """A store with NO inbound fragments: its callers come from the shard scan."""
    store = LocalStorage(tmp_path)
    _write_code_and_caller(store, fragments=False)

    def add_doc_fragment() -> None:
        _write_doc_space(store)

    return _server(store), add_doc_fragment, ROUTE_ID, CALLER_ID


def test_trace_without_the_flag_is_byte_identical_with_doc_edges_present(doc_edge_store):
    """Build the store WITHOUT doc artifacts, trace, serialize; add the doc
    shard + fragment; trace again flagless. The two payloads must be equal to
    the byte - node counts, spaces_read, the tree, everything."""
    server, add_doc_artifacts, route_id = doc_edge_store
    # Deliberately no sort_keys: the wire serialization does not sort either, so
    # key order is bytes an agent can see. Normalizing it here would let a later
    # refactor reorder the payload and still pass (Ruling 35).
    before = json.dumps(asyncio.run(server.trace_dependencies([route_id], "upstream", 3)))
    add_doc_artifacts()
    after = json.dumps(asyncio.run(server.trace_dependencies([route_id], "upstream", 3)))
    assert after == before


def test_with_the_flag_the_documenting_page_appears_with_provenance_and_freshness(
    doc_edge_store,
):
    server, add_doc_artifacts, route_id = doc_edge_store
    add_doc_artifacts()
    payload = asyncio.run(server.trace_dependencies([route_id], "upstream", 3,
        include_docs=True,
    ))
    pages = [n for n in payload["tree"]["children"] if n["type"] == "document"]
    assert pages, payload
    assert pages[0]["edge"]["edge_type"] == "DOCUMENTS"
    assert set(pages[0]["freshness"]) == {"page_edited_at", "target_ingested_at"}


def test_doc_fragments_do_not_flip_a_legacy_store_off_the_compat_scan(legacy_store):
    """The ensure_reverse carve-out: a fragment-less store's code callers come
    from the shard scan, and a doc-written fragment must not silence them."""
    server, add_doc_fragment, route_id, legacy_caller = legacy_store
    before = asyncio.run(server.trace_dependencies([route_id], "upstream", 2))
    assert legacy_caller in {n["id"] for n in before["tree"]["children"]}
    add_doc_fragment()
    after = asyncio.run(server.trace_dependencies([route_id], "upstream", 2))
    assert legacy_caller in {n["id"] for n in after["tree"]["children"]}


def test_a_forward_trace_from_a_page_crosses_into_code_only_with_the_flag(doc_edge_store):
    server, add_doc_artifacts, _route = doc_edge_store
    add_doc_artifacts()
    page = f"{DOC_SPACE}::page.800001"
    flagless = asyncio.run(server.trace_dependencies([page], "downstream", 2))
    assert flagless["tree"]["children"] == []
    flagged = asyncio.run(server.trace_dependencies([page], "downstream", 2,
        include_docs=True,
    ))
    assert any(n["type"] == "route" for n in flagged["tree"]["children"])


def _nodes(tree):
    yield tree
    for child in tree["children"]:
        yield from _nodes(child)


def test_trace_without_the_flag_is_byte_identical_with_the_doc_populations(doc_edge_store):
    """A10's sibling case: a store gaining contains/references/described_by KB
    fields, doc reverse maps, and REFERENCES_REMOTE shard+fragment edges must
    not move one byte of a flagless trace."""
    server, add_doc_artifacts, route_id = doc_edge_store
    # Deliberately no sort_keys - the same rule as the original A10 pin.
    before = json.dumps(asyncio.run(server.trace_dependencies([route_id], "upstream", 3)))
    add_doc_artifacts()
    after = json.dumps(asyncio.run(server.trace_dependencies([route_id], "upstream", 3)))
    assert after == before


def test_a_flagged_downstream_trace_walks_the_doc_shape_with_its_own_labels(doc_edge_store):
    """DESCRIBED_BY to the description, CONTAINS to pages, REFERENCES between
    pages - each hop its own label, never CALLS.

    Also pins the documented deterministic collapse: PAGE_COMPONENT_ID contains
    AND references PAGE2_COMPONENT_ID; the fold order (contains > references) means
    the PAGE->PAGE2 hop carries CONTAINS, not REFERENCES.
    """
    server, add_doc_artifacts, _ = doc_edge_store
    add_doc_artifacts()
    payload = asyncio.run(server.trace_dependencies([COLLECTION_ID], "downstream", 3,
        include_docs=True))
    labels = {n["edge"]["edge_type"] for n in _nodes(payload["tree"]) if n.get("edge")}
    assert {"CONTAINS", "DESCRIBED_BY", "REFERENCES"} <= labels
    # Collapse: PAGE->PAGE2 is in both contains and references; CONTAINS wins.
    page2_nodes = [n for n in _nodes(payload["tree"]) if n["id"] == PAGE2_COMPONENT_ID]
    assert page2_nodes and page2_nodes[0]["edge"]["edge_type"] == "CONTAINS"


def test_an_upstream_flagged_trace_answers_containment_from_the_reverse_index(doc_edge_store):
    """Reverse doc answers are materialized reads from ensure_reverse's doc folds,
    not derived from the forward KB adjacency.

    PAGE4 exists ONLY in the stored reverse index's contained_by map (its parent
    PAGE2 does not appear in the KB's contains field as containing PAGE4). The
    forward _add_edge bidirectionality can never reach PAGE4 - only the
    ensure_reverse contained_by fold can. Tracing upstream from PAGE4 must find
    PAGE2 (its container) to prove the fold is actually running.
    """
    server, add_doc_artifacts, _ = doc_edge_store
    add_doc_artifacts()
    payload = asyncio.run(server.trace_dependencies([PAGE4_COMPONENT_ID], "upstream", 2,
        include_docs=True))
    reached = {n["id"] for n in _nodes(payload["tree"])}
    assert PAGE2_COMPONENT_ID in reached          # container of PAGE4, via contained_by only


def test_a_references_remote_hop_carries_no_freshness_stamp(doc_edge_store):
    """Freshness evidence stays doc->code (Q5): the DOCUMENTS equality at the
    stamp site is deliberate, and this pins the exclusion."""
    server, add_doc_artifacts, _ = doc_edge_store
    add_doc_artifacts()
    payload = asyncio.run(server.trace_dependencies([PAGE_B_COMPONENT_ID], "upstream", 2,
        include_docs=True))
    hops = [n for n in _nodes(payload["tree"]) if n["id"] == PAGE_COMPONENT_ID]
    assert hops and all("freshness" not in n for n in hops)
