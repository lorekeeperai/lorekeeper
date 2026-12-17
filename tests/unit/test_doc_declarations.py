"""A doc space's declared identity, and the code linker's exclusion of it (F3).

A doc space cannot opt out of symbol-resolution candidacy by declaring nothing:
`_may_declare_any` deliberately returns True for a space with no declared
namespace (stores written before the field existed), and `_declared_service_name`
falls back to the repo name, so a doc space stays HTTP-addressable too. The
exclusion therefore needs the declared `kind`, checked before the full KB read -
F3's real cost is that read, paid on every sibling ingest.

The fixtures here are **deliberately colliding**. A doc space that does not
collide is dropped by the existing rules before its KB is read, so a test with a
non-colliding one would pass with F3 fully present; each exclusion test carries a
control proving the same space, declared `code`, would have been read.
"""

from typing import Dict, List, Optional

from lorekeeper.cli import _link_spaces
from lorekeeper.cross_repo.symbol_linker import SymbolImport
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.models.schema import (Component,
    KnowledgeBase,
    SpaceDeclarations,
)
from lorekeeper.storage.s3_storage import (DECLARATION_PREFIX_BYTES,
    declarations_from_prefix,
)


class _CountingStorage:
    """In-memory S3Storage stand-in that records which reads the linker paid for."""

    def __init__(self, kbs: Dict[str, KnowledgeBase]):
        self._kbs = kbs
        self.kb_reads: List[str] = []
        self.declaration_reads: List[str] = []

    def read_knowledge_base(self, space_id: str) -> Optional[KnowledgeBase]:
        self.kb_reads.append(space_id)
        return self._kbs.get(space_id)

    def read_declarations(self, space_id: str) -> Optional[SpaceDeclarations]:
        self.declaration_reads.append(space_id)
        kb = self._kbs.get(space_id)
        return None if kb is None else SpaceDeclarations.of(kb)

    def read_cross_repo_edges(self, space_id: str):
        return None


def _doc_kb(space_id: str = "eng-docs@confluence", owners: tuple = ()) -> KnowledgeBase:
    """A doc space as slice (a) writes one: no service name, no namespaces."""
    return KnowledgeBase(space_id=space_id,
        repo_url="https://acme.atlassian.net/wiki",
        commit_sha="9f2c" + "0" * 60,
        service_name=None,
        package_namespaces=[],
        kind="docs",
        owners=list(owners),
        components=[
            Component(id=f"{space_id}::collection.ENG",
                type="collection",
                name="Engineering",
                qualified_name="collection.ENG",
                file_path="/wiki/spaces/ENG",
                start_line=1,
                language="confluence",
                space_id=space_id,
                stable_key="collection.ENG",
                chunk_count=1,
            ),
            Component(id=f"{space_id}::page.786433",
                type="document",
                name="Implementation Plan - Product Reviews",
                qualified_name="page.786433",
                file_path="/wiki/spaces/ENG/pages/786433",
                start_line=1,
                language="confluence",
                space_id=space_id,
                stable_key="page.786433",
                chunk_count=4,
            ),
        ],
    )


def _code_kb(space_id: str, namespace: str, symbol: str) -> KnowledgeBase:
    return KnowledgeBase(space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="abc123",
        service_name=space_id.split("@")[0],
        package_namespaces=[namespace],
        components=[
            Component(id=f"{space_id}::{symbol}",
                type="class",
                name=symbol.rsplit(".", 1)[-1],
                qualified_name=symbol,
                file_path="src/x.java",
                start_line=1,
                language="java",
                space_id=space_id,
            )
        ],
    )


def _route_kb(space_id: str) -> KnowledgeBase:
    service = space_id.split("@")[0]
    return KnowledgeBase(space_id=space_id,
        repo_url=f"https://example.com/{service}.git",
        commit_sha="abc123",
        service_name=service,
        components=[
            Component(id=f"{space_id}::route:GET:/api/users",
                type="route",
                name="GET /api/users",
                qualified_name="route:GET:/api/users",
                file_path="src/api.py",
                start_line=1,
                language="python",
                space_id=space_id,
                framework="flask",
            )
        ],
    )


# --- kind/owners through the 4 KB prefix, doc-space half ---------------------


def test_a_doc_space_declares_docs_and_owners_inside_the_prefix():
    kb = _doc_kb(owners=("platform-team", "alice@example.com"))
    raw = kb.model_dump_json(indent=2, exclude_none=True)

    assert raw.index('"kind"') < raw.index('"components"')
    assert raw.index('"owners"') < raw.index('"components"')
    assert raw.index('"components"') < DECLARATION_PREFIX_BYTES

    declared = declarations_from_prefix(kb.space_id, raw[:DECLARATION_PREFIX_BYTES])
    assert declared is not None
    assert declared.kind == "docs"
    assert declared.owners == ["platform-team", "alice@example.com"]
    assert declared.service_name is None
    assert declared.package_namespaces == []


# --- F3: the linker never reads a doc space's knowledge base -----------------


def test_a_colliding_doc_space_is_not_a_linker_candidate():
    """Empty `package_namespaces` is the broadest candidacy `_may_declare_any` grants.

    The doc space here would be offered every import - the honest worst case for a
    field-based exclusion - so `kind` is the only thing standing between it and a
    full KB read on every sibling ingest.
    """
    provider = _code_kb("ts-common@master", "edu.fudan.common", "edu.fudan.common.entity.Trip"
    )
    doc_space = _doc_kb()
    storage = _CountingStorage({
        "ts-common@master": provider,
        "eng-docs@confluence": doc_space,
    })
    imports = [
        SymbolImport(space_id="order-service@master",
            importer_qualified_name="orders.App",
            imported_qualified_name="edu.fudan.common.entity.Trip",
            importer_component_id="order-service@master::orders.App",
        )
    ]

    edges, _, _ = _link_spaces(storage,
        ["order-service@master", "ts-common@master", "eng-docs@confluence"],
        caller_space_id="order-service@master",
        client_calls=[],
        symbol_imports=imports,
    )

    assert "eng-docs@confluence" not in storage.kb_reads
    # The declaration read is the paid-for prefix read; the exclusion happens there.
    assert "eng-docs@confluence" in storage.declaration_reads
    # And the real edge still resolves - the exclusion must not cost the join.
    assert edges is not None
    resolved = [e for e in edges.edges if e.to_id]
    assert [e.to_id for e in resolved] == ["ts-common@master::edu.fudan.common.entity.Trip"]

    # Control: the same space declared `code` IS read - proof the fixture collides
    # and this test would fail with the exclusion reverted.
    control = _CountingStorage({
        "ts-common@master": provider,
        "eng-docs@confluence": doc_space.model_copy(update={"kind": "code"}),
    })
    _link_spaces(control,
        ["order-service@master", "ts-common@master", "eng-docs@confluence"],
        caller_space_id="order-service@master",
        client_calls=[],
        symbol_imports=imports,
    )
    assert "eng-docs@confluence" in control.kb_reads


def test_a_doc_space_whose_fallback_name_is_addressed_is_still_excluded():
    """The `addressed` half: a doc space is never an HTTP target either.

    `_declared_service_name` falls back to the space-id's source half, so a doc
    space named `user-service@confluence` answers to a URL naming `user-service`
    unless the kind excludes it first.
    """
    call = ClientCall(space_id="order-service@master",
        caller_qualified_name="orders.service.fetch_user",
        method="GET",
        url_pattern="http://user-service/api/users",
        file_path="orders/service.py",
        line=25,
        client_type="requests",
        caller_component_id="order-service@master::orders.service.fetch_user",
    )
    doc_space = _doc_kb(space_id="user-service@confluence")
    storage = _CountingStorage({
        "user-service@master": _route_kb("user-service@master"),
        "user-service@confluence": doc_space,
    })

    edges, _, _ = _link_spaces(storage,
        ["order-service@master", "user-service@master", "user-service@confluence"],
        caller_space_id="order-service@master",
        client_calls=[call],
        symbol_imports=[],
    )

    assert "user-service@confluence" not in storage.kb_reads
    assert edges is not None
    resolved = [e for e in edges.edges if e.to_id]
    assert [e.to_id for e in resolved] == ["user-service@master::route:GET:/api/users"]

    # Control: declared `code`, the same space is read as an HTTP candidate.
    control = _CountingStorage({
        "user-service@master": _route_kb("user-service@master"),
        "user-service@confluence": doc_space.model_copy(update={"kind": "code"}),
    })
    _link_spaces(control,
        ["order-service@master", "user-service@master", "user-service@confluence"],
        caller_space_id="order-service@master",
        client_calls=[call],
        symbol_imports=[],
    )
    assert "user-service@confluence" in control.kb_reads
