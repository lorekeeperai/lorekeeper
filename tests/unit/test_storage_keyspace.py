"""One keyspace, two backends: the contract S3Storage and LocalStorage share.

Both classes claim to implement the same layout - LocalStorage exists so a tree
can be copied to a bucket and back - but until now nothing asserted a single key
either of them writes, and nothing asserted they agree. The consequence is on
record: a `CrossRepoEdges` with no `space_id` was accepted in one place and
raised in another, and that mismatch shipped in `benchmarks/query_scale.py`.

So every contract test here runs against *both* backends from one body. A
divergence fails on the backend that diverges and names it, rather than being
invisible because each backend had its own suite asserting its own behaviour.

The S3 backend runs against `_FakeS3API`, an in-process stand-in for the boto3
`s3` client. It mimics the *AWS API* - including DELETE succeeding on a key that
does not exist - so `S3Storage`'s own key construction, pagination and error
mapping stay the code under test.
"""

import inspect
from typing import Callable, Dict, List, NamedTuple

import boto3
import pytest
from botocore.exceptions import ClientError

from lorekeeper.mcp_server.server import KnowledgeStore
from lorekeeper.models.schema import (
    Component,
    ConfigRow,
    CrossRepoEdge,
    CrossRepoEdges,
    DocumentPage,
    EnvContract,
    HttpMatch,
    Hyperspace,
    InboundEdges,
    IngestionStatus,
    KnowledgeBase,
    ProseProvenance,
    ReverseIndex,
    SpaceConfiguration,
    SpaceEnvContracts,
    SpaceOverview,
)
from lorekeeper.storage.local_storage import LocalStorage
from lorekeeper.storage.s3_storage import (
    S3Storage,
    caller_space_of_inbound_key,
    inbound_key,
    reverse_index_key,
)


# --- an in-process S3 -------------------------------------------------------


class _Body:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


def _no_such_key(operation: str) -> ClientError:
    return ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "The specified key does not exist."}},
        operation,
    )


class _FakeS3API:
    """In-process stand-in for the boto3 ``s3`` client, at the AWS API surface."""

    def __init__(self):
        self.objects: Dict[str, bytes] = {}
        self.metadata: Dict[str, Dict[str, str]] = {}
        self.content_types: Dict[str, str] = {}
        self.buckets: List[str] = []

    def put_object(self, *, Bucket, Key, Body, ContentType=None, Metadata=None):
        self.objects[Key] = Body
        self.metadata[Key] = dict(Metadata or {})
        self.content_types[Key] = ContentType
        return {}

    def get_object(self, *, Bucket, Key, Range=None):
        if Key not in self.objects:
            raise _no_such_key("GetObject")
        body = self.objects[Key]
        if Range is not None:
            # bytes=<first>-<last>, inclusive - what a declaration read sends.
            first, last = Range.removeprefix("bytes=").split("-")
            body = body[int(first):int(last) + 1]
        return {"Body": _Body(body), "Metadata": self.metadata.get(Key, {})}

    def delete_object(self, *, Bucket, Key):
        # Real S3 reports success even when the key was never there.
        self.objects.pop(Key, None)
        return {}

    def head_bucket(self, *, Bucket):
        if Bucket not in self.buckets:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadBucket")
        return {}

    def create_bucket(self, *, Bucket, **kwargs):
        self.buckets.append(Bucket)
        return {}

    def get_paginator(self, operation: str):
        assert operation == "list_objects_v2"
        return _FakePaginator(self)


class _FakePaginator:
    def __init__(self, api: _FakeS3API):
        self._api = api

    def paginate(self, *, Bucket, Prefix="", Delimiter=None):
        keys = sorted(k for k in self._api.objects if k.startswith(Prefix))
        if Delimiter is None:
            return [{"Contents": [{"Key": k} for k in keys]}]

        contents, prefixes = [], []
        for key in keys:
            rest = key[len(Prefix):]
            head, sep, _ = rest.partition(Delimiter)
            if sep:
                candidate = f"{Prefix}{head}{Delimiter}"
                if candidate not in prefixes:
                    prefixes.append(candidate)
            else:
                contents.append({"Key": key})
        return [{"Contents": contents, "CommonPrefixes": [{"Prefix": p} for p in prefixes]}]


# --- the two backends behind one handle -------------------------------------


class _Backend(NamedTuple):
    store: object
    keys: Callable[[], List[str]]
    name: str


@pytest.fixture(params=["s3", "local"])
def backend(request, tmp_path, monkeypatch) -> _Backend:
    """The same keyspace contract, once per implementation."""
    if request.param == "s3":
        api = _FakeS3API()
        monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: api)
        return _Backend(S3Storage(bucket_name="kb-bucket"), lambda: sorted(api.objects), "s3")

    root = tmp_path / "tree"
    return _Backend(
        LocalStorage(root),
        lambda: sorted(
            str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
        ),
        "local",
    )


# --- fixtures for the artifacts themselves ---------------------------------

_SPACE = "orders@main"
_CALLER = "gateway@main"
_SHA = "b" * 40


def _component(space_id: str, qualified_name: str) -> Component:
    return Component(
        id=f"{space_id}::{qualified_name}",
        type="function",
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        file_path="orders/routes.py",
        start_line=12,
        language="python",
        space_id=space_id,
    )


def _knowledge_base(space_id: str = _SPACE) -> KnowledgeBase:
    return KnowledgeBase(
        space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha=_SHA,
        service_name="orders",
        components=[_component(space_id, "orders.routes.list"),
                    _component(space_id, "orders.store.fetch")],
        call_graph={f"{space_id}::orders.routes.list": [f"{space_id}::orders.store.fetch"]},
    )


def _edge(from_space: str = _CALLER, to_space: str = _SPACE) -> CrossRepoEdge:
    return CrossRepoEdge(
        from_id=f"{from_space}::gateway.client.list_orders",
        to_id=f"{to_space}::orders.routes.list",
        edge_type="CALLS_REMOTE",
        match=HttpMatch(service="orders", method="GET", path="/orders"),
        confidence=0.9,
        source="heuristic",
        evidence="service name matched the declared identity",
    )


def _overview(space_id: str = _SPACE) -> SpaceOverview:
    return SpaceOverview(
        space_id=space_id,
        content="# orders\n\nOwns the order lifecycle.\n",
        provenance=ProseProvenance(
            source="llm", commit_sha=_SHA, confidence=0.8, model_id="a-model"
        ),
    )


def _write_every_artifact(store) -> None:
    """One space's complete published state, plus the hyperspace holding it."""
    store.write_knowledge_base(_knowledge_base())
    store.write_reverse_index(ReverseIndex(
        space_id=_SPACE,
        callers={f"{_SPACE}::orders.store.fetch": [f"{_SPACE}::orders.routes.list"]},
    ))
    store.write_cross_repo_edges(CrossRepoEdges(space_id=_CALLER, edges=[_edge()]))
    store.write_overview(_overview())
    store.write_status(IngestionStatus(
        space_id=_SPACE, repo_url="https://example.com/orders.git",
        last_commit_sha=_SHA, status="completed",
    ))
    store.write_inbound_edges(InboundEdges(
        callee_space=_SPACE, caller_space=_CALLER, edges=[_edge()],
    ))
    store.write_hyperspace(Hyperspace(
        id="commerce", name="Commerce", space_ids=[_SPACE, _CALLER],
    ))


# --- (a) the keyspace ------------------------------------------------------


def test_every_artifact_lands_at_its_documented_key(backend):
    """The exact key set for one published space - no more, no fewer."""
    _write_every_artifact(backend.store)

    assert backend.keys() == [
        "hyperspaces/commerce.json",
        f"inbound/{_SPACE}/from_{_CALLER}.json",
        f"spaces/{_CALLER}/cross_repo_edges.json",
        f"spaces/{_SPACE}/knowledge_base.json",
        f"spaces/{_SPACE}/overview.md",
        f"spaces/{_SPACE}/reverse_index.json",
        f"spaces/{_SPACE}/status.json",
    ]


def test_each_writer_returns_the_key_it_wrote(backend):
    """The returned key is what callers log and assert on; it must be the real one."""
    store = backend.store

    assert store.write_knowledge_base(_knowledge_base()) == (
        f"spaces/{_SPACE}/knowledge_base.json"
    )
    assert store.write_reverse_index(ReverseIndex(space_id=_SPACE)) == (
        reverse_index_key(_SPACE)
    )
    assert store.write_cross_repo_edges(CrossRepoEdges(space_id=_SPACE)) == (
        f"spaces/{_SPACE}/cross_repo_edges.json"
    )
    assert store.write_overview(_overview()) == f"spaces/{_SPACE}/overview.md"
    assert store.write_inbound_edges(
        InboundEdges(callee_space=_SPACE, caller_space=_CALLER)
    ) == inbound_key(_SPACE, _CALLER)

    assert backend.keys() == sorted(backend.keys()), "keys must be plain relative paths"


def test_each_artifact_round_trips_through_the_store(backend):
    """Write then read must return the same document, on either backend."""
    _write_every_artifact(backend.store)
    store = backend.store

    written = _knowledge_base()
    store.write_knowledge_base(written)
    kb = store.read_knowledge_base(_SPACE)
    assert kb == written
    assert kb.call_graph == {
        f"{_SPACE}::orders.routes.list": [f"{_SPACE}::orders.store.fetch"]
    }

    assert store.read_reverse_index(_SPACE).callers == {
        f"{_SPACE}::orders.store.fetch": [f"{_SPACE}::orders.routes.list"]
    }
    assert store.read_cross_repo_edges(_CALLER).edges == [_edge()]
    assert store.read_status(_SPACE).last_commit_sha == _SHA
    assert store.read_hyperspace("commerce").space_ids == [_SPACE, _CALLER]
    assert store.list_hyperspaces() == ["commerce"]
    assert set(store.list_spaces()) == {_SPACE, _CALLER}


def test_a_missing_object_reads_as_none_rather_than_raising(backend):
    """A mid-run space is partially present; a reader must survive the gaps."""
    store = backend.store

    assert store.read_knowledge_base("never-ingested") is None
    assert store.read_reverse_index("never-ingested") is None
    assert store.read_cross_repo_edges("never-ingested") is None
    assert store.read_space_cross_repo_edges("never-ingested") is None
    assert store.read_status("never-ingested") is None
    assert store.read_overview("never-ingested") is None
    assert store.read_inbound_edges("never-ingested", _CALLER) is None
    assert store.read_hyperspace("no-such-hyperspace") is None
    assert store.list_spaces() == []
    assert store.list_hyperspaces() == []
    assert store.list_inbound_callers("never-ingested") == []
    assert store.list_inbound_fragments() == []


def test_a_reader_sees_a_partially_written_space(backend):
    """Half a space is a legitimate observation, not an error."""
    store = backend.store
    store.write_knowledge_base(_knowledge_base())

    assert store.read_knowledge_base(_SPACE) is not None
    # The rest of the space has not been published yet.
    assert store.read_overview(_SPACE) is None
    assert store.read_status(_SPACE) is None
    assert store.read_cross_repo_edges(_SPACE) is None
    # ... and the space is already listable, which is what makes the gap reachable.
    assert store.list_spaces() == [_SPACE]


# --- (b) the edge shard's owning space -------------------------------------


def test_an_edge_shard_with_no_owning_space_is_refused(backend):
    """The mismatch that shipped: accepted in one place, raised in another."""
    unowned = CrossRepoEdges(edges=[_edge()])

    with pytest.raises(ValueError):
        backend.store.write_cross_repo_edges(unowned)

    assert backend.keys() == [], "a refused write must leave nothing behind"


def test_an_edge_shard_owned_by_another_space_is_refused(backend):
    """A shard key names one writer; a document owned elsewhere has no key here."""
    with pytest.raises(ValueError):
        backend.store.write_space_cross_repo_edges(
            _SPACE, CrossRepoEdges(space_id=_CALLER, edges=[_edge()])
        )

    assert backend.keys() == []


def test_an_unowned_shard_is_stamped_with_the_space_it_is_written_under(backend):
    """`write_space_cross_repo_edges` supplies the owner its caller named."""
    key = backend.store.write_space_cross_repo_edges(
        _CALLER, CrossRepoEdges(edges=[_edge()])
    )

    assert key == f"spaces/{_CALLER}/cross_repo_edges.json"
    assert backend.store.read_cross_repo_edges(_CALLER).space_id == _CALLER


def test_rewriting_a_shard_replaces_it_instead_of_merging(backend):
    """Full replacement is the only thing that can retract a call that is gone."""
    store = backend.store
    stale = _edge()
    other = CrossRepoEdge(
        from_id=f"{_CALLER}::gateway.client.cancel",
        to_id=f"{_SPACE}::orders.routes.cancel",
        match=HttpMatch(service="orders", method="POST", path="/orders/cancel"),
        confidence=0.9, source="heuristic",
    )
    store.write_cross_repo_edges(CrossRepoEdges(space_id=_CALLER, edges=[stale, other]))

    store.write_cross_repo_edges(CrossRepoEdges(space_id=_CALLER, edges=[other]))

    assert store.read_cross_repo_edges(_CALLER).edges == [other]


# --- (c) inbound fragments -------------------------------------------------


def test_an_inbound_fragment_is_keyed_by_both_spaces(backend):
    """The writer/reader split lives in this key; a mismatch loses the fragment."""
    store = backend.store
    store.write_inbound_edges(InboundEdges(
        callee_space=_SPACE, caller_space=_CALLER, edges=[_edge()],
    ))

    assert backend.keys() == [f"inbound/{_SPACE}/from_{_CALLER}.json"]
    assert store.read_inbound_edges(_SPACE, _CALLER).edges == [_edge()]
    # Not symmetric: the pair is ordered, and reading it backwards finds nothing.
    assert store.read_inbound_edges(_CALLER, _SPACE) is None


def test_inbound_listings_name_the_calling_spaces(backend):
    """A reverse query reads K fragments, so the listing must name exactly them."""
    store = backend.store
    for caller in ("gateway@main", "billing@main"):
        store.write_inbound_edges(InboundEdges(
            callee_space=_SPACE, caller_space=caller, edges=[_edge(from_space=caller)],
        ))
    store.write_inbound_edges(InboundEdges(
        callee_space="shipping@main", caller_space=_SPACE, edges=[],
    ))

    assert store.list_inbound_callers(_SPACE) == ["billing@main", "gateway@main"]
    assert store.list_inbound_callers("shipping@main") == [_SPACE]
    assert store.list_inbound_fragments() == [
        (_SPACE, "billing@main"),
        (_SPACE, "gateway@main"),
        ("shipping@main", _SPACE),
    ]


def test_retracting_a_fragment_removes_only_that_pair(backend):
    """Only the caller writes its fragment, so only it can say the edge is gone."""
    store = backend.store
    for caller in (_CALLER, "billing@main"):
        store.write_inbound_edges(InboundEdges(
            callee_space=_SPACE, caller_space=caller, edges=[_edge(from_space=caller)],
        ))

    store.delete_inbound_edges(_SPACE, _CALLER)

    assert store.read_inbound_edges(_SPACE, _CALLER) is None
    assert store.list_inbound_callers(_SPACE) == ["billing@main"]
    # Retracting something already gone is not an error.
    store.delete_inbound_edges(_SPACE, _CALLER)


def test_a_fragment_key_round_trips_through_its_helpers():
    """`inbound_key` and `caller_space_of_inbound_key` are a writer/reader pair."""
    assert caller_space_of_inbound_key(inbound_key(_SPACE, _CALLER)) == _CALLER
    assert caller_space_of_inbound_key(f"from_{_CALLER}.json") == _CALLER


def test_a_key_that_is_not_a_fragment_yields_no_caller():
    """The listings filter on this, so a false positive invents a calling space."""
    assert caller_space_of_inbound_key(f"inbound/{_SPACE}/knowledge_base.json") is None
    assert caller_space_of_inbound_key(f"inbound/{_SPACE}/from_.json") is None
    assert caller_space_of_inbound_key(f"inbound/{_SPACE}/from_{_CALLER}.txt") is None


# --- (d) prose -------------------------------------------------------------


def test_an_overview_keeps_its_provenance_through_the_store(backend):
    """The stamp travels inside the artifact; a store that drops it hides staleness."""
    backend.store.write_overview(_overview())

    back = backend.store.read_overview(_SPACE)
    assert back.space_id == _SPACE
    assert back.content == "# orders\n\nOwns the order lifecycle.\n"
    assert back.provenance.source == "llm"
    assert back.provenance.commit_sha == _SHA
    assert back.provenance.model_id == "a-model"


def test_an_overview_is_stored_as_markdown_not_json(backend):
    """The `.md` must be readable prose, or a copy to a bucket buys nothing."""
    backend.store.write_overview(_overview())

    key = f"spaces/{_SPACE}/overview.md"
    assert key in backend.keys()
    raw = (
        backend.store.s3_client.objects[key].decode("utf-8")
        if backend.name == "s3"
        else backend.store.key_path(key).read_text()
    )
    assert raw.startswith("---\n")
    assert "Owns the order lifecycle." in raw


# --- (d2) doc-space objects -------------------------------------------------


def _document_page(page_id: str = "786433") -> DocumentPage:
    return DocumentPage(
        space_id=_SPACE,
        page_id=page_id,
        component_id=f"{_SPACE}::page.{page_id}",
        title="Implementation Plan",
        space_key="ENG",
        breadcrumb="Engineering / Implementation Plan",
        url_path=f"/wiki/spaces/ENG/pages/{page_id}",
        version="7",
        edited_at="2026-08-19T11:03:17.000Z",
        labels=["runbook", "payments"],
        genre=["runbook"],
        chunks=2,
        commit_sha=_SHA,
        content=(
            "<!-- lk:chunk c0 -->\n"
            "Engineering / Implementation Plan\n\nContext and scope.\n"
            "<!-- lk:chunk c1 -->\n"
            "Engineering / Implementation Plan / Rollback\n\nFlag first.\n"
        ),
    )


def test_doc_space_objects_land_at_their_keys_and_round_trip(backend):
    source = {
        "version": "1.0",
        "space_id": _SPACE,
        "selectors": ["space:ENG"],
        "resolved": {"786433": 7},
    }
    backend.store.write_source(_SPACE, source)
    backend.store.write_document(_document_page())

    assert f"spaces/{_SPACE}/source.json" in backend.keys()
    assert f"spaces/{_SPACE}/documents/786433.md" in backend.keys()
    assert backend.store.read_source(_SPACE) == source

    page = backend.store.read_document(_SPACE, "786433")
    assert page.title == "Implementation Plan"
    assert page.chunks == 2
    assert page.labels == ["runbook", "payments"]
    assert page.genre == ["runbook"]
    # Q5's page-side timestamp survives the round trip, verbatim.
    assert page.edited_at == "2026-08-19T11:03:17.000Z"
    # The marker slice is the exact span that was embedded (V1).
    assert page.chunk_excerpt(1) == (
        "Engineering / Implementation Plan / Rollback\n\nFlag first."
    )
    assert page.chunk_excerpt(9) is None


def test_document_bodies_are_listed_and_deleted_per_page(backend):
    """`get_document` reads the object directly, so a page that leaves the set
    must lose its body - a KB tombstone alone keeps serving it forever."""
    backend.store.write_document(_document_page("786433"))
    backend.store.write_document(_document_page("655565"))

    assert backend.store.list_document_keys(_SPACE) == ["655565", "786433"]

    backend.store.delete_document(_SPACE, "655565")
    assert backend.store.list_document_keys(_SPACE) == ["786433"]
    assert backend.store.read_document(_SPACE, "655565") is None
    # Deleting an absent body succeeds, the way S3 DELETE does.
    backend.store.delete_document(_SPACE, "655565")


def test_a_missing_doc_object_reads_as_none(backend):
    assert backend.store.read_source(_SPACE) is None
    assert backend.store.read_document(_SPACE, "786433") is None
    assert backend.store.list_document_keys(_SPACE) == []


def test_the_hyperspace_doc_config_round_trips_at_its_own_key(backend):
    """Operator-authored, single-writer: never a field on the Hyperspace, which
    every member ingest read-modify-writes."""
    from lorekeeper.models.schema import HyperspaceDocConfig

    config = HyperspaceDocConfig(hyperspace_id="shop",
        genre_map={"payments": "reference"},
    )
    backend.store.write_doc_config(config)

    assert "hyperspaces/shop/doc_config.json" in backend.keys()
    read = backend.store.read_doc_config("shop")
    assert read.genre_map == {"payments": "reference"}
    assert backend.store.read_doc_config("absent") is None

    # It lives under the hyperspaces prefix but is NOT a hyperspace: a listing
    # that returned `shop/doc_config` would hand every membership walk a
    # phantom member.
    backend.store.write_hyperspace(Hyperspace(id="shop", name="Shop"))
    assert backend.store.list_hyperspaces() == ["shop"]


def test_a_doc_knowledge_base_round_trips_with_its_declared_kind(backend):
    kb = KnowledgeBase(
        space_id=_SPACE,
        repo_url="https://acme.atlassian.net/wiki",
        commit_sha=_SHA,
        service_name=None,
        package_namespaces=[],
        kind="docs",
        owners=["platform-team"],
        components=[
            Component(
                id=f"{_SPACE}::page.786433",
                type="document",
                name="Implementation Plan",
                qualified_name="page.786433",
                file_path="/wiki/spaces/ENG/pages/786433",
                start_line=1,
                language="confluence",
                space_id=_SPACE,
                stable_key="page.786433",
                chunk_count=2,
            )
        ],
    )
    backend.store.write_knowledge_base(kb)

    read = backend.store.read_knowledge_base(_SPACE)
    assert read.kind == "docs"
    assert read.owners == ["platform-team"]
    assert read.package_namespaces == []
    assert read.components[0].chunk_count == 2

    declared = backend.store.read_declarations(_SPACE)
    assert declared.kind == "docs"
    assert declared.owners == ["platform-team"]


# --- (e) the read surface both backends claim to satisfy -------------------


@pytest.mark.parametrize("cls", [S3Storage, LocalStorage])
def test_both_backends_satisfy_the_declared_read_surface(cls):
    """`KnowledgeStore` says both satisfy it, so the server may hold either."""
    required = sorted(name for name in vars(KnowledgeStore) if not name.startswith("_"))

    assert [name for name in required if not hasattr(cls, name)] == []


# --- (f) configuration rows ------------------------------------------------


def _configuration() -> SpaceConfiguration:
    return SpaceConfiguration(
        space_id=_SPACE,
        commit_sha=_SHA,
        rows=[
            ConfigRow(
                key="spring.datasource.url",
                raw="jdbc:mysql://${DB_HOST:db}/orders",
                placeholders=["DB_HOST"],
                fallbacks={"DB_HOST": "db"},
                file="src/main/resources/application.yml",
                line=9,
                format="spring-yaml",
            ),
            ConfigRow(
                key="spring.datasource.password",
                placeholders=["DB_PASSWORD"],
                file="src/main/resources/application.yml",
                line=11,
                format="spring-yaml",
                denied=True,
            ),
        ],
        files_read=1,
        secrets_denied=["spring.datasource.password"],
    )


def test_configuration_lands_beside_the_knowledge_base_and_round_trips(backend):
    """Its own object under the space's prefix - never inside knowledge_base.json."""
    key = backend.store.write_configuration(_configuration())
    assert key == f"spaces/{_SPACE}/configuration.json"
    assert backend.keys() == [key]
    assert backend.store.read_configuration(_SPACE) == _configuration()
    assert backend.store.read_configuration(_CALLER) is None


def test_both_backends_write_configuration_byte_for_byte(tmp_path, monkeypatch):
    """A local tree is copied to a bucket and back, so the bytes must agree."""
    api = _FakeS3API()
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: api)
    S3Storage(bucket_name="kb-bucket").write_configuration(_configuration())
    local = LocalStorage(tmp_path / "tree")
    local.write_configuration(_configuration())
    key = f"spaces/{_SPACE}/configuration.json"
    assert api.objects[key] == local.key_path(key).read_bytes()
    # Written `exclude_none`: a denied row carries no null value fields at all.
    assert b'"raw": null' not in api.objects[key]


def test_the_configuration_methods_share_one_signature():
    """The query tier is handed either backend, so neither may grow its own shape."""
    for name in ("write_configuration", "read_configuration"):
        assert inspect.signature(getattr(S3Storage, name)) == inspect.signature(
            getattr(LocalStorage, name)
        )


# --- (g) environment contracts -----------------------------------------------------


def _env_contracts() -> SpaceEnvContracts:
    return SpaceEnvContracts(
        space_id=_SPACE,
        commit_sha=_SHA,
        rows=[
            EnvContract(
                workload_id=f"{_SPACE}::kubernetes_deployment.api",
                container="api",
                kind="env",
                variable="ORDER_MYSQL_HOST",
                chain=['kubernetes_secret.db["order"]', "local.db_host"],
                alternatives=[['kubernetes_secret.db["order"]', "helm_release.shared"]],
                conditional="var.independent_db",
                instance="order",
                source="inferred",
                file="workloads.tf",
                line=12,
            ),
            EnvContract(
                workload_id=f"{_SPACE}::kubernetes_deployment.api",
                kind="env",
                variable="ORDER_MYSQL_PASSWORD",
                chain=["var.db_password"],
                denied=True,
                file="workloads.tf",
                line=14,
            ),
        ],
        unresolved_chains=1,
    )


def test_env_contracts_land_beside_the_knowledge_base_and_round_trip(backend):
    """Its own object under the space's prefix - never inside knowledge_base.json."""
    key = backend.store.write_env_contracts(_env_contracts())
    assert key == f"spaces/{_SPACE}/env_contracts.json"
    assert backend.keys() == [key]
    assert backend.store.read_env_contracts(_SPACE) == _env_contracts()
    assert backend.store.read_env_contracts(_CALLER) is None


def test_both_backends_write_env_contracts_byte_for_byte(tmp_path, monkeypatch):
    """A local tree is copied to a bucket and back, so the bytes must agree."""
    api = _FakeS3API()
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: api)
    S3Storage(bucket_name="kb-bucket").write_env_contracts(_env_contracts())
    local = LocalStorage(tmp_path / "tree")
    local.write_env_contracts(_env_contracts())
    key = f"spaces/{_SPACE}/env_contracts.json"
    assert api.objects[key] == local.key_path(key).read_bytes()
    # Written `exclude_none`: a denied row carries no null value fields at all.
    assert b'"literal": null' not in api.objects[key]


def test_the_env_contract_methods_share_one_signature():
    for name in ("write_env_contracts", "read_env_contracts"):
        assert inspect.signature(getattr(S3Storage, name)) == inspect.signature(
            getattr(LocalStorage, name)
        )
