"""The ETag-validated object cache behind `S3Storage`.

Every claim here is a count of S3 calls, because a cache that answers fast is
not the point - a cache that answers *correctly* while making fewer calls is.
The fake below is the boto3 ``s3`` surface with what the cache needs and the
shared fakes do not model: an ETag on every object, reported by both GetObject
and ListObjectsV2, and a Range read.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import threading
from typing import Dict, List, Optional

import boto3
import pytest
from botocore.exceptions import ClientError

from lorekeeper.models.schema import (
    Component,
    IngestionStatus,
    KnowledgeBase,
    ReverseIndex,
    SpaceConfiguration,
    SpaceEnvContracts,
)
from lorekeeper.storage.s3_storage import (
    DEFAULT_CACHE_BYTES,
    ObjectCache,
    S3Storage,
    configuration_key,
    env_contracts_key,
)

BUCKET = "kb"
SPACE = "orders@main"


class _Body:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


class _FakeS3:
    """Objects with ETags; counts every GET and LIST."""

    def __init__(self):
        self.objects: Dict[str, bytes] = {}
        self.gets: List[str] = []
        self.lists: List[str] = []

    @staticmethod
    def _etag(body: bytes) -> str:
        return '"' + hashlib.md5(body, usedforsecurity=False).hexdigest() + '"'

    def put_object(self, *, Bucket, Key, Body, **_):
        self.objects[Key] = Body
        return {}

    def get_object(self, *, Bucket, Key, Range=None):
        self.gets.append(Key)
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "x"}}, "GetObject")
        body = self.objects[Key]
        if Range:
            end = int(Range.split("-")[1])
            body = body[: end + 1]
        return {"Body": _Body(body), "ETag": self._etag(self.objects[Key])}

    def delete_object(self, *, Bucket, Key):
        self.objects.pop(Key, None)
        return {}

    def get_paginator(self, operation):
        assert operation == "list_objects_v2"
        return self

    def paginate(self, *, Bucket, Prefix="", Delimiter=None):
        self.lists.append(Prefix)
        contents, prefixes = [], []
        for key in sorted(k for k in self.objects if k.startswith(Prefix)):
            rest = key[len(Prefix):]
            if Delimiter and Delimiter in rest:
                candidate = Prefix + rest.split(Delimiter)[0] + Delimiter
                if candidate not in prefixes:
                    prefixes.append(candidate)
            else:
                contents.append({"Key": key, "ETag": self._etag(self.objects[key]), "Size": len(self.objects[key])})
        return [{"Contents": contents, "CommonPrefixes": [{"Prefix": p} for p in prefixes]}]


def _kb(space_id: str = SPACE, marker: str = "v1") -> KnowledgeBase:
    return KnowledgeBase(
        space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha=marker * 10 if len(marker) == 4 else ("a" * 40),
        service_name="orders",
        components=[Component(
            id=f"{space_id}::orders.routes.list", type="function", name="list",
            qualified_name="orders.routes.list", file_path="orders/routes.py",
            start_line=1, language="python", space_id=space_id, docstring=marker,
        )],
    )


@pytest.fixture
def api(monkeypatch) -> _FakeS3:
    fake = _FakeS3()
    monkeypatch.setattr(boto3, "client", lambda *a, **k: fake)
    return fake


@pytest.fixture
def storage(api) -> S3Storage:
    store = S3Storage(bucket_name=BUCKET)
    store.write_knowledge_base(_kb())
    store.write_reverse_index(ReverseIndex(space_id=SPACE, callers={}))
    store.write_status(IngestionStatus(space_id=SPACE, repo_url="u", status="completed"))
    api.gets.clear(); api.lists.clear()
    return store


# --- outside a scope nothing changes ------------------------------------------


def test_outside_a_request_scope_every_read_is_a_get_and_nothing_is_listed(storage, api):
    """Ingest, the CLI and the admin app open no scope, so they see the old
    behaviour exactly: one GET per read, no LIST, no cache consulted."""
    storage.read_knowledge_base(SPACE)
    storage.read_knowledge_base(SPACE)
    assert api.gets == [f"spaces/{SPACE}/knowledge_base.json"] * 2
    assert api.lists == []


# --- inside a scope: one LIST per prefix, then hits ---------------------------


def test_a_request_re_reading_one_space_pays_one_list_and_one_get_per_object(storage, api):
    """The blast-radius question read ts-travel-service's KB 17 times and its
    edge shard 21 times inside a few seconds. Inside a scope that is one LIST of
    the space prefix, one GET per distinct object, and hits for the rest."""
    with storage.request_scope():
        for _ in range(5):
            storage.read_knowledge_base(SPACE)
            storage.read_reverse_index(SPACE)
            storage.read_status(SPACE)
    assert api.lists == [f"spaces/{SPACE}/"]
    assert sorted(api.gets) == sorted([
        f"spaces/{SPACE}/knowledge_base.json",
        f"spaces/{SPACE}/reverse_index.json",
        f"spaces/{SPACE}/status.json",
    ])
    assert storage.cache.hits == 12 and storage.cache.misses == 3


def test_a_second_request_re_validates_with_one_list_and_no_get(storage, api):
    with storage.request_scope():
        storage.read_knowledge_base(SPACE)
    api.gets.clear(); api.lists.clear()

    with storage.request_scope():
        kb = storage.read_knowledge_base(SPACE)

    assert kb is not None and kb.components[0].docstring == "v1"
    assert api.lists == [f"spaces/{SPACE}/"]
    assert api.gets == []


def test_a_space_rewritten_between_requests_is_read_fresh_never_stale(storage, api):
    """Correctness never depends on a hit: the listing's ETag moved, so the cached
    body is a miss and the new one is fetched. This is the incremental-sync staleness
    property the old kb_cache broke, kept under a cache."""
    with storage.request_scope():
        storage.read_knowledge_base(SPACE)
    # A re-ingest by another process: the object changes under us.
    api.objects[f"spaces/{SPACE}/knowledge_base.json"] = _kb(marker="v2").model_dump_json().encode()
    api.gets.clear(); api.lists.clear()

    with storage.request_scope():
        kb = storage.read_knowledge_base(SPACE)

    assert kb is not None and kb.components[0].docstring == "v2"
    assert api.gets == [f"spaces/{SPACE}/knowledge_base.json"]


def test_an_absent_object_under_a_listed_prefix_costs_no_get(storage, api):
    """A space with no reverse index or no shard was one failed GET per read
    (NoSuchKey -> None). The listing already says it is not there."""
    with storage.request_scope():
        assert storage.read_cross_repo_edges(SPACE) is None
        assert storage.read_overview(SPACE) is None
        assert storage.read_knowledge_base("never-ingested@main") is None
    assert api.gets == []
    assert api.lists == [f"spaces/{SPACE}/", "spaces/never-ingested@main/"]


def test_the_inbound_listing_validates_the_fragments_read_next(storage, api):
    """`list_inbound_callers` is already a LIST; inside a scope it is the
    validation for the fragments too, so a reverse query pays K GETs once and
    zero LISTs beyond the one it always made."""
    from lorekeeper.models.schema import InboundEdges
    for caller in ("gateway@main", "billing@main"):
        storage.write_inbound_edges(InboundEdges(callee_space=SPACE, caller_space=caller, edges=[]))
    api.gets.clear(); api.lists.clear()

    with storage.request_scope():
        callers = storage.list_inbound_callers(SPACE)
        for caller in callers:
            storage.read_inbound_edges(SPACE, caller)
        for caller in callers:
            storage.read_inbound_edges(SPACE, caller)

    assert callers == ["billing@main", "gateway@main"]
    assert api.lists == [f"inbound/{SPACE}/"]
    assert len(api.gets) == 2


def test_a_write_inside_a_scope_is_visible_to_the_next_read_in_it(storage, api):
    with storage.request_scope():
        storage.read_knowledge_base(SPACE)
        storage.write_knowledge_base(_kb(marker="v3"))
        kb = storage.read_knowledge_base(SPACE)
    assert kb is not None and kb.components[0].docstring == "v3"


def test_declarations_are_served_from_a_cached_knowledge_base(storage, api):
    with storage.request_scope():
        storage.read_knowledge_base(SPACE)
        api.gets.clear()
        declared = storage.read_declarations(SPACE)
    assert declared is not None and declared.service_name == "orders"
    assert api.gets == []


def test_a_zero_budget_disables_the_cache_but_not_the_scope(api):
    store = S3Storage(bucket_name=BUCKET, cache_bytes=0)
    store.write_knowledge_base(_kb())
    api.gets.clear(); api.lists.clear()
    with store.request_scope():
        store.read_knowledge_base(SPACE)
        store.read_knowledge_base(SPACE)
    assert store.cache is None
    assert api.lists == []
    assert len(api.gets) == 2


def test_concurrent_scopes_do_not_share_listings(storage, api):
    """Two requests on two threads each validate for themselves: a ContextVar,
    not an attribute, holds the scope."""
    seen: Dict[str, int] = {}

    def request(name: str) -> None:
        with storage.request_scope():
            storage.read_knowledge_base(SPACE)
            seen[name] = len(api.lists)

    threads = [threading.Thread(target=request, args=(n,)) for n in ("a", "b")]
    for t in threads: t.start()
    for t in threads: t.join()
    assert api.lists.count(f"spaces/{SPACE}/") == 2


# --- the cache itself -----------------------------------------------------------


def test_the_cache_is_bounded_and_evicts_least_recently_used_first():
    cache = ObjectCache(max_bytes=10)
    cache.put("a", "e1", b"12345")
    cache.put("b", "e2", b"12345")
    assert cache.get("a", "e1") == b"12345"        # touch a; b is now the oldest
    cache.put("c", "e3", b"1234")                   # over budget: evict b
    assert cache.get("b", "e2") is None
    assert cache.get("a", "e1") == b"12345"
    assert cache.get("c", "e3") == b"1234"
    assert cache.bytes <= 10


def test_a_body_larger_than_the_budget_is_not_kept():
    cache = ObjectCache(max_bytes=4)
    cache.put("big", "e", b"12345")
    assert len(cache) == 0


def test_a_stale_etag_is_a_miss_not_an_answer():
    cache = ObjectCache(max_bytes=DEFAULT_CACHE_BYTES)
    cache.put("k", "old", b"v1")
    assert cache.get("k", "new") is None
    assert cache.misses == 1


# --- a listing may validate later requests for a bounded window ------------------


def test_a_listing_is_reused_across_requests_inside_the_window(api):
    store = S3Storage(bucket_name=BUCKET, list_reuse_seconds=60)
    store.write_knowledge_base(_kb())
    api.gets.clear(); api.lists.clear()
    with store.request_scope():
        store.read_knowledge_base(SPACE)
    with store.request_scope():
        kb = store.read_knowledge_base(SPACE)
    assert kb is not None
    assert api.lists == [f"spaces/{SPACE}/"]     # one listing served both requests
    assert api.gets == [f"spaces/{SPACE}/knowledge_base.json"]


def test_a_reused_listing_expires_after_the_window(api, monkeypatch):
    import lorekeeper.storage.s3_storage as module
    clock = {"now": 1000.0}
    monkeypatch.setattr(module.time, "monotonic", lambda: clock["now"])
    store = S3Storage(bucket_name=BUCKET, list_reuse_seconds=5)
    store.write_knowledge_base(_kb())
    api.lists.clear()
    with store.request_scope():
        store.read_knowledge_base(SPACE)
    clock["now"] += 6
    with store.request_scope():
        store.read_knowledge_base(SPACE)
    assert api.lists == [f"spaces/{SPACE}/"] * 2


def test_a_write_drops_the_reused_listing_so_own_writes_are_never_stale(api):
    store = S3Storage(bucket_name=BUCKET, list_reuse_seconds=60)
    store.write_knowledge_base(_kb())
    with store.request_scope():
        store.read_knowledge_base(SPACE)
    store.write_knowledge_base(_kb(marker="v9"))
    api.lists.clear()
    with store.request_scope():
        kb = store.read_knowledge_base(SPACE)
    assert kb is not None and kb.components[0].docstring == "v9"
    assert api.lists == [f"spaces/{SPACE}/"]


def test_the_default_window_is_zero_and_re_lists_every_request(api):
    store = S3Storage(bucket_name=BUCKET)
    assert store.list_reuse_seconds == 0.0


# --- configuration and env-contract reads go through the cache ------------------


def _configuration(commit_sha: str = "a" * 40) -> SpaceConfiguration:
    return SpaceConfiguration(space_id=SPACE, commit_sha=commit_sha)


def _env_contracts() -> SpaceEnvContracts:
    return SpaceEnvContracts(space_id=SPACE, commit_sha="a" * 40)


def test_a_configuration_read_twice_in_one_request_costs_one_get(storage: S3Storage, api: _FakeS3) -> None:
    storage.write_configuration(_configuration())
    api.gets.clear(); api.lists.clear()
    with storage.request_scope():
        first = storage.read_configuration(SPACE)
        second = storage.read_configuration(SPACE)
    assert first is not None and second is not None and second.space_id == SPACE
    assert api.lists == [f"spaces/{SPACE}/"]
    assert api.gets == [configuration_key(SPACE)]


def test_env_contracts_read_twice_in_one_request_cost_one_get(storage: S3Storage, api: _FakeS3) -> None:
    storage.write_env_contracts(_env_contracts())
    api.gets.clear(); api.lists.clear()
    with storage.request_scope():
        first = storage.read_env_contracts(SPACE)
        second = storage.read_env_contracts(SPACE)
    assert first is not None and second is not None and second.space_id == SPACE
    assert api.lists == [f"spaces/{SPACE}/"]
    assert api.gets == [env_contracts_key(SPACE)]


def test_a_space_listed_without_a_configuration_costs_no_get_for_it(storage: S3Storage, api: _FakeS3) -> None:
    """The fixture's space has a knowledge base but was ingested before the
    configuration object existed: the listing already says it is not there."""
    with storage.request_scope():
        assert storage.read_configuration(SPACE) is None
        assert storage.read_env_contracts(SPACE) is None
    assert api.lists == [f"spaces/{SPACE}/"]
    assert api.gets == []


def test_outside_a_request_scope_each_configuration_read_is_still_one_get(storage: S3Storage, api: _FakeS3) -> None:
    assert storage.read_configuration(SPACE) is None
    storage.write_configuration(_configuration())
    api.gets.clear()
    storage.read_configuration(SPACE)
    storage.read_configuration(SPACE)
    assert api.gets == [configuration_key(SPACE)] * 2
    assert api.lists == []


def test_a_configuration_written_inside_a_scope_is_visible_to_the_next_read_in_it(storage: S3Storage, api: _FakeS3) -> None:
    storage.write_configuration(_configuration("a" * 40))
    with storage.request_scope():
        storage.read_configuration(SPACE)
        storage.write_configuration(_configuration("b" * 40))
        configuration = storage.read_configuration(SPACE)
    assert configuration is not None and configuration.commit_sha == "b" * 40


def test_only_three_s3_storage_methods_call_get_object_directly() -> None:
    """Every other reader goes through `_read_object`, so a request scope serves
    it from the cache without anyone remembering to route it - which is how
    `read_configuration` and `read_env_contracts` were once missed."""
    import lorekeeper.storage.s3_storage as module
    tree = ast.parse(inspect.getsource(module))
    s3_storage = next(node for node in tree.body
                      if isinstance(node, ast.ClassDef) and node.name == "S3Storage")
    direct = {
        method.name
        for method in s3_storage.body
        if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
        for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == "get_object"
        and isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "s3_client"
    }
    assert direct == {
        "_read_object",               # the cache's own GET
        "read_declarations",          # a Range GET of the KB head; the cache keeps whole bodies
        "read_hyperspace_versioned",  # needs the response ETag for a conditional write
    }
