"""Write safety for concurrent and repeated ingests.

The defect this suite pins is **write safety, not read cost**. Previously,
``write_cross_repo_edges`` PUT a single bucket-root ``cross_repo_edges.json`` with
no ``If-Match``/ETag/lock anywhere in ``s3_storage.py``, so two ingests running at
the same time both read the document, both linked, and the slower PUT silently
discarded the other's edges - no error, just missing cross-repo edges. That makes
the obvious way to onboard several hundred repos (parallel ingestion) unsafe.

Three mechanisms are asserted here:

1. **Sharding** (a): edges live at ``spaces/<id>/cross_repo_edges.json`` and hold
   only the edges that *originate* there, so an ingest writes exactly the objects
   it owns and the single-writer invariant holds with no locking.
   ``test_concurrent_ingests_of_different_spaces_keep_both_edge_sets`` runs two
   ingests **in parallel** and asserts both survive;
   ``test_the_shared_edge_document_loses_an_edge_under_the_same_schedule`` replays
   the identical schedule against the old shared object and shows an edge
   being lost - without that control the parallel test could pass vacuously.
2. **Serialization** (d): NOT here. Ordering of same-space ingests belongs to
   the trigger tier as a queue keyed on `space_id`; this module
   holds no lock. What remains testable here is dedup on `space_id:commit_sha`.
   Historical note - an earlier revision took an exclusive lease
   built on S3 conditional writes (``IfNoneMatch`` to take it, ``IfMatch`` to
   steal an expired one and to release only the lease we hold), and a
   ``space_id:commit_sha`` already stored is a no-op.
3. **The ``--space-id`` footgun**: a space is one repo and every write is a full
   replacement, so reusing an ID across two repos destroyed the first. It is now
   rejected unless declared as a rename.

The stub S3 client below models conditional writes faithfully - ETags,
412 on a failed precondition, atomic compare-and-set - because a fake that
cannot fail a conditional PUT would make the concurrency tests prove nothing.
"""

from __future__ import annotations

import io
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest
from botocore.exceptions import ClientError

from lorekeeper.cli import _link_for_space, cli
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.linker import pending_edge
from lorekeeper.cross_repo.route_detector import route_qualified_name
from lorekeeper.models.schema import (Component,
    CrossRepoEdge,
    CrossRepoEdges,
    HttpMatch,
    Hyperspace,
    KnowledgeBase,
)
from lorekeeper.storage.s3_storage import S3Storage

BUCKET = "kb-bucket"
SHARED_EDGE_KEY = "cross_repo_edges.json"  # the old bucket-root object


# --- a stub S3 that can actually fail a conditional write -------------------


class _ConditionalS3Client:
    """In-memory S3 with ETags and conditional put/delete.

    Only the semantics the lease depends on are modelled, but those are modelled
    properly: every mutation is atomic under one lock (as S3's conditional writes
    are), ``IfNoneMatch='*'`` fails with 412 when the key exists, and ``IfMatch``
    fails with 412 unless the current ETag matches.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.objects: Dict[str, bytes] = {}
        self.etags: Dict[str, str] = {}
        self.writes: List[str] = []
        self._seq = 0
        # Set to a Barrier to force an interleaving at a given key's write.
        self.write_barrier: Optional[threading.Barrier] = None
        self.barrier_key: Optional[str] = None

    @staticmethod
    def _precondition_failed(op: str) -> ClientError:
        return ClientError({"Error": {"Code": "PreconditionFailed", "Message": "At least one of the "
                       "pre-conditions you specified did not hold"}},
            op,
        )

    def put_object(self,
        Bucket: str,
        Key: str,
        Body: bytes,
        IfNoneMatch: Optional[str] = None,
        IfMatch: Optional[str] = None,
        **kwargs,
    ):
        # The barrier trips *outside* the lock: the point is to let both callers
        # finish reading before either writes, which is the schedule that loses an
        # update on a shared object.
        if self.write_barrier is not None and Key == self.barrier_key:
            self.write_barrier.wait(timeout=10)

        with self._lock:
            exists = Key in self.objects
            if IfNoneMatch == "*" and exists:
                raise self._precondition_failed("PutObject")
            if IfMatch is not None and self.etags.get(Key) != IfMatch:
                raise self._precondition_failed("PutObject")

            self._seq += 1
            etag = f'"etag-{self._seq}"'
            self.objects[Key] = Body
            self.etags[Key] = etag
            self.writes.append(Key)
            return {"ETag": etag}

    def get_object(self, Bucket: str, Key: str, Range: Optional[str] = None, **kwargs):
        with self._lock:
            if Key not in self.objects:
                raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject"
                )
            body = self.objects[Key]
            if Range is not None:
                first, last = Range.removeprefix("bytes=").split("-")
                body = body[int(first):int(last) + 1]
            return {"Body": io.BytesIO(body), "ETag": self.etags[Key]}

    def delete_object(self, Bucket: str, Key: str, IfMatch: Optional[str] = None, **kwargs):
        with self._lock:
            if Key not in self.objects:
                raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "DeleteObject"
                )
            if IfMatch is not None and self.etags.get(Key) != IfMatch:
                raise self._precondition_failed("DeleteObject")
            del self.objects[Key]
            del self.etags[Key]
            return {}

    def get_paginator(self, name: str):
        assert name == "list_objects_v2", name
        return _StubPaginator(self)

    def head_bucket(self, Bucket: str):
        return {}


class _StubPaginator:
    def __init__(self, client: _ConditionalS3Client):
        self.client = client

    def paginate(self, Bucket: str, Prefix: str = "", Delimiter: Optional[str] = None):
        with self.client._lock:
            keys = sorted(k for k in self.client.objects if k.startswith(Prefix))
        if Delimiter:
            prefixes = sorted({
                    Prefix + k[len(Prefix):].split(Delimiter, 1)[0] + Delimiter
                    for k in keys
                    if Delimiter in k[len(Prefix):]
                }
            )
            return [{"CommonPrefixes": [{"Prefix": p} for p in prefixes]}]
        return [{"Contents": [{"Key": k} for k in keys]}]


@pytest.fixture
def s3(monkeypatch) -> _ConditionalS3Client:
    """A conditional-write S3 stub that every real ``S3Storage`` will use."""
    stub = _ConditionalS3Client()
    monkeypatch.setattr("lorekeeper.storage.s3_storage.boto3.client", lambda *a, **kw: stub
    )
    return stub


@pytest.fixture
def storage(s3: _ConditionalS3Client) -> S3Storage:
    """The real storage layer, so keys and conditional writes are the real ones."""
    return S3Storage(bucket_name=BUCKET, region="us-east-1")


# --- seam fixtures ----------------------------------------------------------


def _route_id(space_id: str, path: str) -> str:
    """The route node's ID - the target CALLS_REMOTE lands on."""
    return f"{space_id}::{route_qualified_name('POST', path)}"


def _serving_kb(space_id: str, handler: str, path: str) -> KnowledgeBase:
    """A space's graph: the route contract it publishes, and its handler."""
    route = Component(id=_route_id(space_id, path),
        type="route",
        name=f"POST {path}",
        qualified_name=route_qualified_name("POST", path),
        file_path=f"{space_id}/src/api.py",
        start_line=10,
        language="java",
        space_id=space_id,
        framework="spring",
    )
    handler_component = Component(id=f"{space_id}::{handler}",
        type="method",
        name=handler.rsplit(".", 1)[-1],
        qualified_name=handler,
        file_path=f"{space_id}/src/api.py",
        start_line=11,
        language="java",
        space_id=space_id,
    )
    return KnowledgeBase(space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="abc123",
        service_name=space_id,
        components=[route, handler_component],
        handled_by={route.id: [handler_component.id]},
    )


def _call(space_id: str, caller: str, url: str) -> ClientCall:
    return ClientCall(space_id=space_id,
        caller_qualified_name=caller,
        method="POST",
        url_pattern=url,
        file_path=f"{space_id}/src/client.py",
        line=25,
        client_type="resttemplate",
        caller_component_id=f"{space_id}::{caller}",
    )


def _call_shard(space_id: str, caller: str, url: str) -> CrossRepoEdges:
    """The space's shard as a previous pass left it - the record of its calls."""
    call = _call(space_id, caller, url)
    return CrossRepoEdges(space_id=space_id, edges=[pending_edge(call, call.caller_component_id)]
    )


def _two_callers_one_hyperspace(storage: S3Storage) -> None:
    """Two spaces that each call the third, all in one hyperspace.

    ``orders`` and ``billing`` are the two spaces ingested concurrently;
    ``users`` serves both their calls, so a correct run produces one edge in each
    caller's own shard - and a lost update is visible as one of them missing.
    """
    storage.write_cross_repo_edges(_call_shard("orders", "orders.svc.check", "http://users/api/check")
    )
    storage.write_cross_repo_edges(_call_shard("billing", "billing.svc.check", "http://users/api/check")
    )
    storage.write_knowledge_base(_serving_kb("users", "users.api.check", "/api/check"))
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders", "billing", "users"]
        )
    )


# --- (a) the shard: one owner per object ------------------------------------


def test_edge_shard_lives_under_its_owning_space(storage: S3Storage, s3):
    """``spaces/<id>/cross_repo_edges.json``, not a bucket-root object."""
    key = storage.write_cross_repo_edges(CrossRepoEdges(space_id="orders",
            edges=[
                CrossRepoEdge(from_id="orders::orders.svc.check",
                    to_id="users::users.api.check",
                    match=HttpMatch(service="users", method="POST", path="/api/check"),
                    confidence=0.9,
                )
            ],
        )
    )

    assert key == "spaces/orders/cross_repo_edges.json"
    assert SHARED_EDGE_KEY not in s3.objects, "no bucket-root edge document any more"

    reloaded = storage.read_cross_repo_edges("orders")
    assert reloaded is not None
    assert reloaded.space_id == "orders"
    assert [e.to_id for e in reloaded.edges] == ["users::users.api.check"]
    assert storage.read_cross_repo_edges("billing") is None


def test_unowned_edge_document_cannot_be_persisted(storage: S3Storage, s3):
    """A document spanning several spaces has no single writer, so it has no key.

    This is the invariant that makes the single-writer rule enforceable rather
    than merely intended: the union the query path builds in memory is exactly
    such a document, and the storage layer refuses it.
    """
    with pytest.raises(ValueError, match="must name their owning space"):
        storage.write_cross_repo_edges(CrossRepoEdges(edges=[]))

    assert s3.objects == {}


def test_pending_edge_round_trips_with_no_target(storage: S3Storage):
    """An unresolved call is persisted, not dropped."""
    storage.write_cross_repo_edges(CrossRepoEdges(space_id="orders",
            edges=[
                CrossRepoEdge(from_id="orders::orders.svc.check",
                    to_id=None,
                    match=HttpMatch(service="users", method="POST", path="/api/check"),
                    confidence=0.0,
                    evidence="POST http://users/api/check",
                )
            ],
        )
    )

    edge = storage.read_cross_repo_edges("orders").edges[0]
    assert edge.to_id is None and edge.pending
    assert edge.evidence == "POST http://users/api/check"


# --- (a) the parallel-ingest evidence, and its control ----------------------


def test_concurrent_ingests_of_different_spaces_keep_both_edge_sets(storage: S3Storage, s3
):
    """Two link passes running **at the same time** must both survive.

    The barrier forces the losing schedule: both threads complete all of their
    reads before either writes. On a shared object that is precisely when the
    slower PUT discards the other's edges (see the control below); on per-space
    shards the two writes address different keys, so both land.
    """
    _two_callers_one_hyperspace(storage)
    barrier = threading.Barrier(2)

    class _BarrieredStorage:
        """The real storage, tripping a barrier just before the shard write."""

        def __init__(self, inner: S3Storage):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def write_cross_repo_edges(self, edges: CrossRepoEdges) -> str:
            barrier.wait(timeout=10)
            return self._inner.write_cross_repo_edges(edges)

    errors: List[BaseException] = []

    def run(space_id: str) -> None:
        try:
            _link_for_space(_BarrieredStorage(storage), space_id)
        except BaseException as exc:  # pragma: no cover - surfaced by the assert
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=(sid,)) for sid in ("orders", "billing")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)

    assert not errors, errors
    assert not any(t.is_alive() for t in threads)

    # Both spaces' edges survived, each in its own shard.
    orders = storage.read_cross_repo_edges("orders")
    billing = storage.read_cross_repo_edges("billing")
    assert orders is not None and billing is not None
    assert [(e.from_id, e.to_id) for e in orders.edges] == [
        ("orders::orders.svc.check", _route_id("users", "/api/check"))
    ]
    assert [(e.from_id, e.to_id) for e in billing.edges] == [
        ("billing::billing.svc.check", _route_id("users", "/api/check"))
    ]
    # Neither run touched the space that merely served the routes.
    assert storage.read_cross_repo_edges("users") is None


def test_the_shared_edge_document_loses_an_edge_under_the_same_schedule(storage: S3Storage, s3
):
    """Control: the old shared-object write really does lose an edge on this schedule.

    Reproduced here because the code is gone: previously, ``_link_for_space``
    resolved edges and ``write_cross_repo_edges`` PUT them to one bucket-root
    ``cross_repo_edges.json``, read-modify-write, with no ``If-Match`` anywhere
    (``s3_storage.py:239-266`` in the hyperspace-authoring change). That change's
    union-across-hyperspaces loop narrowed the window but could not close it: it
    can only union edges whose seam records are *already visible*, and a
    concurrently ingesting space's are not.

    Without this control the parallel test above would be untrustworthy - it must
    be shown to discriminate between the two designs, not merely to pass.
    """
    _two_callers_one_hyperspace(storage)
    barrier = threading.Barrier(2)
    s3.write_barrier = barrier
    s3.barrier_key = SHARED_EDGE_KEY

    def legacy_link(space_id: str) -> None:
        """The old sequence: read the shared document, union, PUT it back."""
        try:
            body = s3.get_object(Bucket=BUCKET, Key=SHARED_EDGE_KEY)["Body"].read()
            existing = CrossRepoEdges.model_validate_json(body.decode())
        except ClientError:
            existing = CrossRepoEdges()

        resolved = CrossRepoEdge(from_id=f"{space_id}::{space_id}.svc.check",
            to_id="users::users.api.check",
            match=HttpMatch(service="users", method="POST", path="/api/check"),
            confidence=0.9,
        )
        merged = CrossRepoEdges(edges=[*existing.edges, resolved])
        # No IfMatch: whoever PUTs last wins, silently.
        s3.put_object(Bucket=BUCKET,
            Key=SHARED_EDGE_KEY,
            Body=merged.model_dump_json().encode(),
        )

    threads = [
        threading.Thread(target=legacy_link, args=(sid,))
        for sid in ("orders", "billing")
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)

    final = CrossRepoEdges.model_validate_json(s3.objects[SHARED_EDGE_KEY].decode())
    froms = {e.from_id for e in final.edges}
    assert len(final.edges) == 1, ("the shared-object write no longer loses an update on this schedule, so "
        "the parallel test above is no longer discriminating - re-derive the "
        "schedule before trusting it."
    )
    assert froms in ({"orders::orders.svc.check"},
        {"billing::billing.svc.check"},
    ), froms
    # And the loss is silent: no error was raised, nothing recorded it.
    assert s3.writes.count(SHARED_EDGE_KEY) == 2, "both writes 'succeeded'"


# --- (d) same-space ingests are serialized ---------------------------------

# --- ingest-level behaviour -------------------------------------------------


@pytest.fixture
def bucket_env(monkeypatch):
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", BUCKET)
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")


def _git_repo(path: Path, body: str) -> Path:
    """A real git repo, so ``commit_sha`` is a real SHA and dedup is meaningful."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "api.py").write_text(body)
    env = {
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "init"]):
        subprocess.run(["git", *args], cwd=path, check=True, env=env,
                       capture_output=True)
    return path


CLIENT_CALL_SRC = ("import requests\n\n"
    "def fetch_user(user_id):\n"
    "    return requests.get('http://users/api/check').json()\n"
)


def test_ingest_writes_only_its_own_objects(bucket_env, s3, tmp_path: Path
):
    """One repo's ingest writes only the objects it owns.

    Asserted as an exact key set, and against a store that already holds a
    sibling space - if the run re-linked unaffected spaces, the sibling's shard
    would be rewritten and show up here.
    """
    storage = S3Storage(bucket_name=BUCKET)
    _two_callers_one_hyperspace(storage)
    _link_for_space(storage, "billing")  # the sibling's edges, resolved earlier
    before = dict(s3.objects)
    s3.writes.clear()

    result = _invoke_ingest(_git_repo(tmp_path / "orders", CLIENT_CALL_SRC),
        space_id="orders",
        hyperspace="shop",
    )
    assert result.exit_code == 0, result.output

    assert set(s3.writes) == {
        "spaces/orders/knowledge_base.json",
        "spaces/orders/cross_repo_edges.json",
        # overview.md is required per space, so an ingest writes it too.
        "spaces/orders/overview.md",
        # Ingest writes the intra-space reverse index, so a reverse query
        # never has to derive it from whatever a lazy read happened to load.
        "spaces/orders/reverse_index.json",
        # The space's configuration rows, its own object under its prefix.
        "spaces/orders/configuration.json",
        # The space's environment contracts, its own object likewise.
        "spaces/orders/env_contracts.json",
        "spaces/orders/status.json",
        "hyperspaces/shop.json",  # membership, already recorded, re-stamped
    }

    # Nothing under another space's prefix moved.
    for key, body in before.items():
        if key.startswith("spaces/billing/") or key.startswith("spaces/users/"):
            assert s3.objects[key] == body, f"{key} was rewritten"


def test_reingesting_the_same_commit_writes_nothing(bucket_env, s3, tmp_path: Path):
    """Dedup on ``space_id:commit_sha``."""
    repo = _git_repo(tmp_path / "orders", CLIENT_CALL_SRC)

    first = _invoke_ingest(repo, space_id="orders")
    assert first.exit_code == 0, first.output
    s3.writes.clear()

    second = _invoke_ingest(repo, space_id="orders")

    assert second.exit_code == 0, second.output
    assert "Already ingested" in second.output
    # Only the transient lease was touched; no durable object was rewritten.
    assert s3.writes == []


def test_forced_reingest_bypasses_dedup(bucket_env, s3, tmp_path: Path):
    """``--force`` is the escape hatch, so dedup never becomes a dead end."""
    repo = _git_repo(tmp_path / "orders", CLIENT_CALL_SRC)
    assert _invoke_ingest(repo, space_id="orders").exit_code == 0
    s3.writes.clear()

    forced = _invoke_ingest(repo, space_id="orders", extra=["--force"])

    assert forced.exit_code == 0, forced.output
    assert "spaces/orders/knowledge_base.json" in s3.writes


# --- the --space-id reuse footgun ------------------------------------------


def test_reusing_a_space_id_for_a_second_repo_is_rejected(bucket_env, s3, tmp_path: Path
):
    """A space is one repo, and every write is a full replacement.

    So reusing a ``--space-id`` across two repos does not merge them - it
    destroys the first. The KB written by the first repo must still be intact
    after the second attempt.
    """
    first_repo = _git_repo(tmp_path / "orders", CLIENT_CALL_SRC)
    assert _invoke_ingest(first_repo, space_id="orders").exit_code == 0
    kb_before = s3.objects["spaces/orders/knowledge_base.json"]

    other_repo = _git_repo(tmp_path / "unrelated", "def unrelated():\n    return 1\n")
    clash = _invoke_ingest(other_repo, space_id="orders")

    assert clash.exit_code == 1
    assert "already holds" in clash.output
    assert "--rename" in clash.output, "the error must name the legitimate case"
    assert s3.objects["spaces/orders/knowledge_base.json"] == kb_before, ("the first repo's knowledge base was destroyed"
    )


def test_rename_declares_the_same_repo_at_a_new_url(bucket_env, s3, tmp_path: Path):
    """The one legitimate reuse - a moved repo - is still possible, explicitly."""
    repo = _git_repo(tmp_path / "orders", CLIENT_CALL_SRC)
    assert _invoke_ingest(repo, space_id="orders").exit_code == 0

    moved = _git_repo(tmp_path / "orders-renamed", CLIENT_CALL_SRC)
    result = _invoke_ingest(moved, space_id="orders", extra=["--rename"])

    assert result.exit_code == 0, result.output
    assert "Rename accepted" in result.output
    status = S3Storage(bucket_name=BUCKET).read_status("orders")
    assert status is not None and status.repo_url == str(moved)


def test_ingesting_the_same_repo_again_is_not_treated_as_reuse(bucket_env, s3, tmp_path: Path
):
    """Cosmetic URL differences (``.git``, trailing slash) are the same repo."""
    repo = _git_repo(tmp_path / "orders", CLIENT_CALL_SRC)
    assert _invoke_ingest(repo, space_id="orders").exit_code == 0

    again = _invoke_ingest(Path(str(repo) + "/"), space_id="orders", extra=["--force"]
    )

    assert again.exit_code == 0, again.output
    assert "already holds" not in again.output


# --- end to end: two real ingests in parallel ------------------------------


def test_two_parallel_ingests_produce_two_complete_spaces(bucket_env, s3, tmp_path: Path
):
    """The whole ``ingest`` command, twice, at the same time.

    ``_link_for_space`` is exercised in parallel above; this runs the real CLI so
    the assertion covers every object an ingest writes, not just the shard. Click
    is driven directly rather than through ``CliRunner`` because ``CliRunner``
    swaps ``sys.stdout`` process-wide, which two concurrent invocations would
    corrupt.
    """
    storage = S3Storage(bucket_name=BUCKET)
    storage.write_knowledge_base(_serving_kb("users", "users.api.check", "/api/check"))
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders", "billing", "users"])
    )

    repos = {
        space_id: _git_repo(tmp_path / space_id, CLIENT_CALL_SRC)
        for space_id in ("orders", "billing")
    }
    errors: Dict[str, BaseException] = {}
    ready = threading.Barrier(2)

    def run(space_id: str) -> None:
        try:
            ready.wait(timeout=10)
            cli.main([
                    "ingest", str(repos[space_id]),
                    "--space-id", space_id,
                    "--hyperspace", "shop",
                    "--no-embeddings",
                ],
                standalone_mode=False,
                obj={},
            )
        except BaseException as exc:  # pragma: no cover - surfaced by the assert
            errors[space_id] = exc

    threads = [threading.Thread(target=run, args=(sid,)) for sid in repos]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)

    assert not errors, errors
    assert not any(t.is_alive() for t in threads)

    for space_id in ("orders", "billing"):
        status = storage.read_status(space_id)
        assert status is not None and status.status == "completed", space_id
        kb = storage.read_knowledge_base(space_id)
        assert kb is not None, space_id

        # MERGE NOTE: the caller ID was spelled out as
        # "<space>::api.fetch_user". A signature discriminator was appended to
        # callable IDs, so the real ID is "...fetch_user#1". Read it off the KB
        # instead: the property is that the shard's edge is attributed to the
        # calling component, not that the ID has a particular shape.
        caller = next(c.id for c in kb.components if c.name == "fetch_user")

        shard = storage.read_cross_repo_edges(space_id)
        assert shard is not None, f"{space_id} lost its edge shard"
        assert shard.space_id == space_id
        calls = [e for e in shard.edges if e.edge_type == "CALLS_REMOTE"]
        assert [e.from_id for e in calls] == [caller], shard.edges
        # Detection is what limits this to a pending edge today:
        # the seam is recorded either way, which is the point of the shard. The
        # a second population in the same shard, told apart by edge_type.
        assert len(calls) == 1 and len(shard.edges) == 2
        assert {e.edge_type for e in shard.edges} == {"CALLS_REMOTE", "IMPORTS"}

    assert SHARED_EDGE_KEY not in s3.objects


# --- helper -----------------------------------------------------------------


def _invoke_ingest(repo: Path,
    space_id: str,
    hyperspace: str = "shop",
    extra: Optional[List[str]] = None,
):
    """Run ``lorekeeper ingest`` through CliRunner (single-threaded callers only).

    The hyperspace is created first: every ingest names one, and none creates one.
    """
    from click.testing import CliRunner

    storage = S3Storage(bucket_name=BUCKET)
    if storage.read_hyperspace(hyperspace) is None:
        storage.write_hyperspace(Hyperspace(id=hyperspace, name=hyperspace))

    args = [
        "ingest", str(repo), "--space-id", space_id,
        "--hyperspace", hyperspace, "--no-embeddings",
    ]
    args += extra or []
    return CliRunner().invoke(cli, args)
