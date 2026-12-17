"""The hyperspace record cannot lose an update.

Every member's ingest may mutate ``hyperspaces/<id>.json``. Two writers that both
read version v must not both land: the first write with ``expected_version=v``
wins, the second gets ``HyperspaceConflict`` and has to re-read. The same contract
runs against S3Storage (a stub client that honours ``IfMatch`` the way S3 does)
and LocalStorage (which emulates it with a content hash).
"""

import hashlib
import threading
from typing import Dict, List

import boto3
import pytest
from botocore.exceptions import ClientError

from lorekeeper.models.schema import Hyperspace
from lorekeeper.storage.local_storage import HyperspaceConflict as LocalConflict
from lorekeeper.storage.local_storage import LocalStorage
from lorekeeper.storage.s3_storage import HyperspaceConflict, S3Storage

BUCKET = "kb-bucket"
_KEY = "hyperspaces/hs.json"


class _Body:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload


def _error(code: str, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, operation)


class _ConditionalS3API:
    """The boto3 ``s3`` put/get surface with ETags and ``IfMatch`` honoured."""

    def __init__(self):
        self.objects: Dict[str, bytes] = {}
        self.puts: List[dict] = []
        #: error code the next conditional put raises instead of evaluating IfMatch.
        self.next_put_error = None

    @staticmethod
    def _etag(body: bytes) -> str:
        return '"' + hashlib.md5(body, usedforsecurity=False).hexdigest() + '"'

    def put_object(self, *, Bucket, Key, Body, **kwargs):
        self.puts.append({"Bucket": Bucket, "Key": Key, **kwargs})
        if "IfMatch" in kwargs:
            if self.next_put_error:
                code, self.next_put_error = self.next_put_error, None
                raise _error(code, "PutObject")
            if Key not in self.objects:
                raise _error("NoSuchKey", "PutObject")
            if self._etag(self.objects[Key]) != kwargs["IfMatch"]:
                raise _error("PreconditionFailed", "PutObject")
        self.objects[Key] = Body
        return {"ETag": self._etag(Body)}

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise _error("NoSuchKey", "GetObject")
        body = self.objects[Key]
        return {"Body": _Body(body), "ETag": self._etag(body)}


@pytest.fixture
def s3_api(monkeypatch):
    fake = _ConditionalS3API()
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: fake)
    return fake


@pytest.fixture
def s3_store(s3_api):
    return S3Storage(bucket_name=BUCKET, region="us-east-1")


@pytest.fixture
def local_store(tmp_path):
    return LocalStorage(tmp_path)


@pytest.fixture(params=["s3", "local"])
def store(request, s3_api, tmp_path):
    if request.param == "s3":
        return S3Storage(bucket_name=BUCKET, region="us-east-1")
    return LocalStorage(tmp_path)


def _hs(*space_ids: str) -> Hyperspace:
    return Hyperspace(id="hs", name="HS", space_ids=list(space_ids))


def test_local_storage_reexports_the_one_conflict_type():
    # p4's retry loop catches one class whichever backend it runs on.
    assert LocalConflict is HyperspaceConflict


def test_absent_record_reads_as_none_none(store):
    assert store.read_hyperspace_versioned("hs") == (None, None)


def test_second_writer_of_the_same_version_loses(store):
    store.write_hyperspace(_hs("a@main"))
    first, v = store.read_hyperspace_versioned("hs")
    second, v2 = store.read_hyperspace_versioned("hs")
    assert v is not None and v == v2

    store.write_hyperspace(_hs(*first.space_ids, "b@main"), expected_version=v)
    with pytest.raises(HyperspaceConflict):
        store.write_hyperspace(_hs(*second.space_ids, "c@main"), expected_version=v2)

    # The winner's update survived; the loser re-reads a new version and lands.
    after, v3 = store.read_hyperspace_versioned("hs")
    assert after.space_ids == ["a@main", "b@main"]
    assert v3 != v
    store.write_hyperspace(_hs(*after.space_ids, "c@main"), expected_version=v3)
    assert store.read_hyperspace("hs").space_ids == ["a@main", "b@main", "c@main"]


def test_unconditional_write_still_overwrites(store):
    store.write_hyperspace(_hs("a@main"))
    _, v = store.read_hyperspace_versioned("hs")
    store.write_hyperspace(_hs("x@main"))
    store.write_hyperspace(_hs("y@main"))
    assert store.read_hyperspace("hs").space_ids == ["y@main"]
    with pytest.raises(HyperspaceConflict):
        store.write_hyperspace(_hs("z@main"), expected_version=v)


def test_conditional_write_on_a_deleted_record_conflicts(store):
    # The writer read a record that is gone by the time it writes: its version
    # matches nothing, so it lost the race exactly as a changed ETag would.
    with pytest.raises(HyperspaceConflict):
        store.write_hyperspace(_hs("a@main"), expected_version='"stale"')


def test_s3_passes_if_match_only_when_a_version_is_expected(s3_store, s3_api):
    s3_store.write_hyperspace(_hs("a@main"))
    _, v = s3_store.read_hyperspace_versioned("hs")
    s3_store.write_hyperspace(_hs("a@main", "b@main"), expected_version=v)

    assert "IfMatch" not in s3_api.puts[0]
    assert s3_api.puts[1]["IfMatch"] == v
    assert s3_api.puts[1]["Key"] == _KEY


def test_s3_concurrent_conditional_write_409_is_a_conflict(s3_store, s3_api):
    s3_store.write_hyperspace(_hs("a@main"))
    _, v = s3_store.read_hyperspace_versioned("hs")
    s3_api.next_put_error = "ConditionalRequestConflict"
    with pytest.raises(HyperspaceConflict):
        s3_store.write_hyperspace(_hs("a@main", "b@main"), expected_version=v)


def test_s3_other_errors_are_not_conflicts(s3_store, s3_api):
    # A denied or throttled write is not a lost race: retrying on it would spin.
    s3_store.write_hyperspace(_hs("a@main"))
    _, v = s3_store.read_hyperspace_versioned("hs")
    s3_api.next_put_error = "AccessDenied"
    with pytest.raises(ClientError) as raised:
        s3_store.write_hyperspace(_hs("b@main"), expected_version=v)
    assert not isinstance(raised.value, HyperspaceConflict)


def test_local_emulation_is_atomic_across_threads(local_store):
    # Many threads race from one version; exactly one may land.
    local_store.write_hyperspace(_hs())
    _, v = local_store.read_hyperspace_versioned("hs")
    barrier = threading.Barrier(8)
    outcomes: List[str] = []

    def writer(n: int):
        barrier.wait()
        try:
            local_store.write_hyperspace(_hs(f"s{n}@main"), expected_version=v)
            outcomes.append("won")
        except HyperspaceConflict:
            outcomes.append("lost")

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert outcomes.count("won") == 1
    assert outcomes.count("lost") == 7
