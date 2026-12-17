"""What is S3 about `S3Storage`, as opposed to the keyspace it shares.

The layout, the round-trips, the absent-object reads and the owning-space refusals
are one contract run against both backends in `test_storage_keyspace.py`, and are
not restated here. What cannot be shared with a filesystem is what this module
covers: the object metadata a `HeadObject` answers from, the content types, the
paginator, bucket provisioning, and the mapping of a `ClientError` onto either
`None` or a raise.

That last one is the load-bearing case. Every reader turns `NoSuchKey` into
`None` because a mid-run space is legitimately half-written - so an `AccessDenied`
or a throttle mapped the same way would report an unreadable store as an empty
one, and an ingest would then treat a space it cannot see as a space that does not
exist.

The fake below is the boto3 `s3` client at the AWS API surface, with two things
the shared fake has no need for: pages small enough that a listing must actually
paginate, and injectable per-key failures.
"""

from typing import Dict, List, Optional

import boto3
import pytest
from botocore.exceptions import ClientError

from lorekeeper.models.schema import (
    Component,
    CrossRepoEdge,
    CrossRepoEdges,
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
from lorekeeper.storage.s3_storage import MissingResource, S3Storage

BUCKET = "kb-bucket"
_SPACE = "orders@main"
_CALLER = "gateway@main"
_SHA = "c" * 40


# --- an in-process S3 that paginates and can fail -------------------------


class _Body:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


def _error(code: str, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, operation)


class _FakeS3API:
    """The boto3 ``s3`` surface, paginated two keys at a time."""

    PAGE_SIZE = 2

    def __init__(self):
        self.objects: Dict[str, bytes] = {}
        self.metadata: Dict[str, Dict[str, str]] = {}
        self.content_types: Dict[str, str] = {}
        self.buckets: List[str] = []
        self.created: List[dict] = []
        self.deleted: List[str] = []
        #: key -> error code raised by ``get_object``/``delete_object`` for it.
        self.fail: Dict[str, str] = {}
        #: error code raised by ``head_bucket`` instead of the usual 404/success.
        self.head_bucket_error: Optional[str] = None

    def put_object(self, *, Bucket, Key, Body, ContentType=None, Metadata=None):
        self.objects[Key] = Body
        self.metadata[Key] = dict(Metadata or {})
        self.content_types[Key] = ContentType
        return {}

    def get_object(self, *, Bucket, Key):
        if Key in self.fail:
            raise _error(self.fail[Key], "GetObject")
        if Key not in self.objects:
            raise _error("NoSuchKey", "GetObject")
        return {"Body": _Body(self.objects[Key]), "Metadata": self.metadata.get(Key, {})}

    def delete_object(self, *, Bucket, Key):
        if Key in self.fail:
            raise _error(self.fail[Key], "DeleteObject")
        # Real S3 reports success even when the key was never there.
        self.objects.pop(Key, None)
        self.deleted.append(Key)
        return {}

    def head_bucket(self, *, Bucket):
        if self.head_bucket_error:
            raise _error(self.head_bucket_error, "HeadBucket")
        if Bucket not in self.buckets:
            raise _error("404", "HeadBucket")
        return {}

    def create_bucket(self, *, Bucket, **kwargs):
        self.buckets.append(Bucket)
        self.created.append({"Bucket": Bucket, **kwargs})
        return {}

    def get_paginator(self, operation: str):
        assert operation == "list_objects_v2"
        return _FakePaginator(self)


class _FakePaginator:
    """Splits a listing into pages, as the real paginator does."""

    def __init__(self, api: _FakeS3API):
        self._api = api

    def paginate(self, *, Bucket, Prefix="", Delimiter=None):
        keys = sorted(k for k in self._api.objects if k.startswith(Prefix))
        size = _FakeS3API.PAGE_SIZE

        if Delimiter is None:
            return [
                {"Contents": [{"Key": k} for k in keys[i:i + size]]}
                for i in range(0, len(keys), size)
            ] or [{}]

        # With a delimiter, S3 collapses each group to one CommonPrefix for the
        # whole listing - a prefix is never repeated on a later page.
        contents, prefixes = [], []
        for key in keys:
            head, sep, _ = key[len(Prefix):].partition(Delimiter)
            if sep:
                candidate = f"{Prefix}{head}{Delimiter}"
                if candidate not in prefixes:
                    prefixes.append(candidate)
            else:
                contents.append({"Key": key})
        pages = []
        for i in range(0, max(len(prefixes), len(contents)), size):
            pages.append({
                "Contents": contents[i:i + size],
                "CommonPrefixes": [{"Prefix": p} for p in prefixes[i:i + size]],
            })
        return pages or [{}]


@pytest.fixture
def api(monkeypatch) -> _FakeS3API:
    fake = _FakeS3API()
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: fake)
    return fake


@pytest.fixture
def storage(api: _FakeS3API) -> S3Storage:
    return S3Storage(bucket_name=BUCKET, region="us-east-1")


# --- artifact fixtures -----------------------------------------------------


def _component(space_id: str, qualified_name: str) -> Component:
    return Component(
        id=f"{space_id}::{qualified_name}",
        type="function",
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        file_path="orders/routes.py",
        start_line=1,
        language="python",
        space_id=space_id,
    )


def _knowledge_base(space_id: str = _SPACE) -> KnowledgeBase:
    return KnowledgeBase(
        space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha=_SHA,
        service_name="orders",
        components=[_component(space_id, "orders.routes.list")],
    )


def _edge(pending: bool = False) -> CrossRepoEdge:
    return CrossRepoEdge(
        from_id=f"{_CALLER}::gateway.client.list_orders",
        to_id=None if pending else f"{_SPACE}::orders.routes.list",
        match=HttpMatch(service="orders", method="GET", path="/orders"),
        confidence=0.0 if pending else 0.9,
    )


def _overview() -> SpaceOverview:
    return SpaceOverview(
        space_id=_SPACE,
        content="# orders\n\nOwns the order lifecycle.\n",
        provenance=ProseProvenance(
            source="llm", commit_sha=_SHA, confidence=0.8, model_id="a-model"
        ),
    )


# --- (a) metadata a HeadObject can answer from ----------------------------


def test_a_knowledge_base_carries_its_commit_in_object_metadata(storage, api):
    """"Which commit is this space at?" must not need a GET of the whole KB."""
    kb = _knowledge_base()
    storage.write_knowledge_base(kb)

    assert api.metadata[f"spaces/{_SPACE}/knowledge_base.json"] == {
        "space_id": _SPACE,
        "commit_sha": _SHA,
        "created_at": kb.created_at.isoformat(),
    }


def test_configuration_is_json_and_its_head_reports_its_counts(storage, api):
    storage.write_configuration(
        SpaceConfiguration(space_id=_SPACE, commit_sha=_SHA, secrets_denied=["db.password"])
    )
    key = f"spaces/{_SPACE}/configuration.json"
    assert api.content_types[key] == "application/json"
    assert api.metadata[key] == {
        "space_id": _SPACE,
        "commit_sha": _SHA,
        "rows": "0",
        "secrets_denied": "1",
    }


def test_env_contracts_are_json_and_their_head_reports_their_counts(storage, api):
    storage.write_env_contracts(
        SpaceEnvContracts(space_id=_SPACE, commit_sha=_SHA, unresolved_chains=2)
    )
    key = f"spaces/{_SPACE}/env_contracts.json"
    assert api.content_types[key] == "application/json"
    assert api.metadata[key] == {
        "space_id": _SPACE,
        "commit_sha": _SHA,
        "rows": "0",
        "denied": "0",
        "unresolved_chains": "2",
    }


def test_an_overview_carries_its_provenance_in_object_metadata(storage, api):
    """The stamp is in the front matter too; here it is readable without a GET."""
    overview = _overview()
    storage.write_overview(overview)

    assert api.metadata[f"spaces/{_SPACE}/overview.md"] == {
        "space_id": _SPACE,
        "source": "llm",
        "commit_sha": _SHA,
        "generated_at": overview.provenance.generated_at.isoformat(),
    }


def test_a_shard_reports_its_resolved_and_pending_counts(storage, api):
    """Pending edges are the reconcile queue, so their count belongs in the head."""
    storage.write_cross_repo_edges(
        CrossRepoEdges(space_id=_CALLER, edges=[_edge(), _edge(pending=True)])
    )

    assert api.metadata[f"spaces/{_CALLER}/cross_repo_edges.json"] == {
        "space_id": _CALLER,
        "edges": "2",
        "pending": "1",
    }


def test_the_index_and_fragment_heads_report_their_sizes(storage, api):
    storage.write_reverse_index(
        ReverseIndex(space_id=_SPACE, callers={f"{_SPACE}::orders.routes.list": []})
    )
    storage.write_inbound_edges(
        InboundEdges(callee_space=_SPACE, caller_space=_CALLER, edges=[_edge()])
    )

    assert api.metadata[f"spaces/{_SPACE}/reverse_index.json"]["callees"] == "1"
    assert api.metadata[f"inbound/{_SPACE}/from_{_CALLER}.json"]["edges"] == "1"


def test_prose_is_written_as_markdown_and_the_rest_as_json(storage, api):
    """A bucket consumer picks the parser off the content type."""
    storage.write_knowledge_base(_knowledge_base())
    storage.write_overview(_overview())
    storage.write_status(
        IngestionStatus(space_id=_SPACE, repo_url="https://example.com/o.git")
    )
    storage.write_hyperspace(Hyperspace(id="commerce", name="Commerce"))

    assert api.content_types[f"spaces/{_SPACE}/overview.md"] == (
        "text/markdown; charset=utf-8"
    )
    for key in (
        f"spaces/{_SPACE}/knowledge_base.json",
        f"spaces/{_SPACE}/status.json",
        "hyperspaces/commerce.json",
    ):
        assert api.content_types[key] == "application/json"


# --- (b) a failure that is not a missing key must not read as absent ------


@pytest.mark.parametrize(
    "key_suffix, read",
    [
        ("knowledge_base.json", lambda s: s.read_knowledge_base(_SPACE)),
        ("reverse_index.json", lambda s: s.read_reverse_index(_SPACE)),
        ("cross_repo_edges.json", lambda s: s.read_cross_repo_edges(_SPACE)),
        ("status.json", lambda s: s.read_status(_SPACE)),
        ("overview.md", lambda s: s.read_overview(_SPACE)),
        ("configuration.json", lambda s: s.read_configuration(_SPACE)),
        ("env_contracts.json", lambda s: s.read_env_contracts(_SPACE)),
    ],
)
def test_an_unreadable_object_raises_rather_than_reading_as_absent(
    storage, api, key_suffix, read
):
    """An empty store and a store we cannot read are different answers.

    Collapsing them would let an ingest treat a space it has no permission to see
    as one that was never ingested - and then overwrite it.
    """
    api.fail[f"spaces/{_SPACE}/{key_suffix}"] = "AccessDenied"

    with pytest.raises(ClientError):
        read(storage)


def test_an_unreadable_inbound_fragment_or_hyperspace_raises_too(storage, api):
    api.fail[f"inbound/{_SPACE}/from_{_CALLER}.json"] = "AccessDenied"
    api.fail["hyperspaces/commerce.json"] = "SlowDown"

    with pytest.raises(ClientError):
        storage.read_inbound_edges(_SPACE, _CALLER)
    with pytest.raises(ClientError):
        storage.read_hyperspace("commerce")


def test_a_failed_listing_raises_rather_than_reporting_an_empty_bucket(storage, api):
    """A listing is what a reverse query trusts to name every calling space."""

    def boom(operation: str):
        raise _error("AccessDenied", "ListObjectsV2")

    api.get_paginator = boom

    for listing in (
        lambda: storage.list_spaces(),
        lambda: storage.list_hyperspaces(),
        lambda: storage.list_inbound_callers(_SPACE),
        lambda: storage.list_inbound_fragments(),
    ):
        with pytest.raises(ClientError):
            listing()


# --- (c) the paginator ----------------------------------------------------


def test_every_listing_spans_all_of_its_pages(storage, api):
    """A listing that reads only the first page silently truncates the graph.

    Enough objects here to force several pages, so a missing pagination loop shows
    up as a short answer rather than as a passing test on a one-page fixture.
    """
    callers = [f"caller{i}@main" for i in range(5)]
    for caller in callers:
        storage.write_inbound_edges(
            InboundEdges(callee_space=_SPACE, caller_space=caller)
        )
        storage.write_knowledge_base(_knowledge_base(caller))
    for i in range(5):
        storage.write_hyperspace(Hyperspace(id=f"hs{i}", name=f"HS {i}"))

    assert storage.list_inbound_callers(_SPACE) == sorted(callers)
    assert storage.list_inbound_fragments() == sorted(
        (_SPACE, caller) for caller in callers
    )
    assert storage.list_hyperspaces() == [f"hs{i}" for i in range(5)]
    assert sorted(storage.list_spaces()) == sorted(callers)


def test_a_space_is_listed_once_however_many_objects_it_owns(storage, api):
    """`list_spaces` is a delimiter listing, so a space is one common prefix."""
    storage.write_knowledge_base(_knowledge_base())
    storage.write_reverse_index(ReverseIndex(space_id=_SPACE))
    storage.write_overview(_overview())
    storage.write_status(
        IngestionStatus(space_id=_SPACE, repo_url="https://example.com/o.git")
    )

    assert storage.list_spaces() == [_SPACE]


# --- (d) removing a space ------------------------------------------------


def test_deleting_a_space_removes_its_whole_prefix_and_names_the_keys(storage, api):
    """The returned keys are what the caller reports; they must be the real ones."""
    storage.write_knowledge_base(_knowledge_base())
    storage.write_reverse_index(ReverseIndex(space_id=_SPACE))
    storage.write_overview(_overview())
    # Under the space's prefix, so delete-space needs no change for it.
    storage.write_configuration(SpaceConfiguration(space_id=_SPACE, commit_sha=_SHA))
    # likewise.
    storage.write_env_contracts(SpaceEnvContracts(space_id=_SPACE, commit_sha=_SHA))
    storage.write_knowledge_base(_knowledge_base(_CALLER))
    storage.write_inbound_edges(
        InboundEdges(callee_space=_SPACE, caller_space=_CALLER)
    )

    removed = storage.delete_space_objects(_SPACE)

    assert removed == [
        f"spaces/{_SPACE}/configuration.json",
        f"spaces/{_SPACE}/env_contracts.json",
        f"spaces/{_SPACE}/knowledge_base.json",
        f"spaces/{_SPACE}/overview.md",
        f"spaces/{_SPACE}/reverse_index.json",
    ]
    assert storage.read_knowledge_base(_SPACE) is None
    # A sibling's prefix, and the fragments this space did not write, are untouched.
    assert storage.read_knowledge_base(_CALLER) is not None
    assert storage.read_inbound_edges(_SPACE, _CALLER) is not None


def test_retracting_a_shard_leaves_no_object_rather_than_an_empty_one(storage, api):
    """An empty shard still asserts a scope the departing space no longer has."""
    storage.write_cross_repo_edges(CrossRepoEdges(space_id=_CALLER, edges=[_edge()]))

    storage.delete_cross_repo_edges(_CALLER)

    assert f"spaces/{_CALLER}/cross_repo_edges.json" not in api.objects
    assert storage.read_cross_repo_edges(_CALLER) is None
    # Retracting a shard that is already gone is not an error.
    storage.delete_cross_repo_edges(_CALLER)


def test_a_retraction_that_fails_is_raised_rather_than_reported_as_done(storage, api):
    """A swallowed failure leaves a shard claiming edges from a departed space."""
    storage.write_cross_repo_edges(CrossRepoEdges(space_id=_CALLER, edges=[_edge()]))
    api.fail[f"spaces/{_CALLER}/cross_repo_edges.json"] = "AccessDenied"

    with pytest.raises(ClientError):
        storage.delete_cross_repo_edges(_CALLER)


# --- (e) the bucket ------------------------------------------------------


def test_an_existing_bucket_is_verified_and_never_recreated(storage, api):
    api.buckets.append(BUCKET)

    assert storage.ensure_bucket_exists() is True
    assert api.created == []


def test_a_missing_bucket_is_refused_naming_init_and_is_not_created(storage, api):
    """Buckets are stack resources: the only thing that creates one is `lorekeeper init`."""
    with pytest.raises(MissingResource, match="lorekeeper init"):
        storage.ensure_bucket_exists()

    assert api.created == []


def test_a_missing_bucket_in_another_region_is_not_created_either(api):
    storage = S3Storage(bucket_name=BUCKET, region="eu-west-1")

    with pytest.raises(MissingResource, match=BUCKET):
        storage.ensure_bucket_exists()

    assert api.created == []


def test_a_bucket_we_cannot_inspect_is_reported_rather_than_assumed_absent(storage, api):
    """A 403 is not "no bucket", and it is not "go ahead" either: the error says which."""
    api.head_bucket_error = "403"

    with pytest.raises(MissingResource, match="403"):
        storage.ensure_bucket_exists()

    assert api.created == []
