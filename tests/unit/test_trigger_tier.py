"""Ingestion trigger tier and hyperspace reconciliation.

Four holes are closed here, and each is pinned by a test shown to discriminate
rather than merely to pass - by a paired control, or by a mutation of the
implementation that makes it fail.

**1. Same-space exclusion did not exist.** The write model is "one writer
per object, serialized per space, last-write-wins", and it is explicit that
serialization is what raises last-write-wins from per-object to per-space:
"without it, two runs can interleave and leave a mix of commits that never existed
together". Sharding gave the per-object half; the per-space half is a
property of the trigger tier, and nothing implemented it.
``test_serialized_...`` runs two ingests of **one** space at **different commits**
genuinely in parallel and asserts every stored object describes one commit;
``test_unserialized_ingests_of_one_space_leave_a_mix_of_commits`` replays the
identical schedule with the queue removed and shows ``knowledge_base.json`` and
``status.json`` disagreeing about which commit the space holds. Without that
control the first test could pass vacuously.

**2. A hyperspace membership change reconciled nothing.** ``hyperspace add-space``
updated ``hyperspaces/<id>.json`` and stopped, so a pending edge whose target
arrived later stayed pending forever - and the read path never repairs it,
which makes this trigger the *only* thing that can resolve it. The move
test is the discriminating one: it is built so reconciling the **old** hyperspace
un-resolves an edge while reconciling the **new** one resolves a different edge, so
an implementation that reconciles only one side fails.

**3. Reconciliation rode on the ingest queue.** There are **two**
queues, because the two conflict domains differ: an ingest writes one space's
objects, a reconcile pass spans a hyperspace. Section 5's cascade guard is the
highest-value assertion in the file - a pass that publishes an event never
terminates, so it is asserted three ways (the queue's own publish counter, a spy on
every publisher production code has, and a bounded control that shows a cascading
implementation would be caught).

What *consumes* those events is carried by the schema rather than by any
consumer: two events (``ingestion-completed``,
``membership-changed``), each naming its ``source``, and "a member ignores an event
it is the ``source`` of". So the ingesting space doing nothing on its own
completion is asserted as a property of the scope derivation, not of a caller's
exclusion list, and the event-dependent scope is pinned in both directions -
``ingestion-completed`` re-examines pending edges **and** edges into the ingested
space (a route the re-ingest *removed* must un-resolve the caller's edge), while
``membership-changed`` re-examines **all** of them.

**4. Incremental trusted a diff base it had not checked.** Incremental
"is valid only where the connector can produce a forward diff from the recorded
``last_commit_sha``, and is otherwise promoted to **full**". Section 6 compares a
promoted run against a genuinely full build of the same tree - graph *and* seam
shard - because the same value gates both and a narrower promotion would publish
v1's seams under v2's commit.

The stubs below are the real ``S3Storage`` over an in-memory S3, and the real
``ingest`` pipeline over a stub connector; only the transport under storage and the
source of commits are faked, because the properties asserted are about what the
production code writes.
"""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest
from botocore.exceptions import ClientError
from click.testing import CliRunner

from lorekeeper import cli as cli_module
from lorekeeper.cli import (_handle_request,
    _reconcile_space,
    cli,
)
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.route_detector import route_qualified_name
from lorekeeper.ingestion.connectors.base import PreparedRepo, PushEvent
from lorekeeper.models.schema import (CrossRepoEdge,
    HttpMatch,
    Hyperspace,
)
from lorekeeper.orchestration.triggers import (INGEST_MODES,
    INGESTION_COMPLETED,
    MEMBERSHIP_CHANGED,
    OPERATOR_SOURCE,
    DrainResult,
    EventTransport,
    HyperspaceEvent,
    IngestQueue,
    IngestRequest,
    ReconcileQueue,
    ReExamineScope,
    Registration,
    SpaceLinkGate,
    detect_ci_provider,
    ingestion_completed_event,
    membership_changed_event,
    registers_for_scope,
    request_from_ci_env,
    request_from_push_event,
    scheduled_requests,
    scope_for_member,
    target_space_of,
)
from lorekeeper.storage.s3_storage import S3Storage

BUCKET = "kb-bucket"


# --- in-memory S3, with an optional interleaving gate -----------------------


class _MemoryS3:
    """Enough S3 for ``S3Storage``, plus a hook on every write.

    The hook is where the concurrency schedule is imposed: ``put_object`` is the
    single choke point through which every object an ingest publishes passes, and
    it sees the key, so a schedule can be expressed in terms of the real keyspace
    rather than in terms of internal call order.
    """

    def __init__(self, gate=None) -> None:
        self._lock = threading.Lock()
        self.objects: Dict[str, bytes] = {}
        self.writes: List[str] = []
        self.deletes: List[str] = []
        self._gate = gate

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs):
        with self._lock:
            self.objects[Key] = Body
            self.writes.append(Key)
        # After the store, and outside the lock: a schedule that stalls a writer
        # *before* its first write only reorders the runs, and two runs that write
        # the same keys in either order still leave a consistent state. Stalling
        # *after* a write is what splits one run across the other's, which is the
        # interleaving serialization exists to prevent.
        if self._gate is not None:
            self._gate(Key)
        return {"ETag": '"etag"'}

    def get_object(self, Bucket: str, Key: str, **kwargs):
        with self._lock:
            if Key not in self.objects:
                raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject"
                )
            return {"Body": io.BytesIO(self.objects[Key]), "ETag": '"etag"'}

    def delete_object(self, Bucket: str, Key: str, **kwargs):
        with self._lock:
            if Key not in self.objects:
                raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}},
                    "DeleteObject",
                )
            del self.objects[Key]
            self.deletes.append(Key)
            return {}

    def get_paginator(self, name: str):
        assert name == "list_objects_v2", name
        return _StubPaginator(self)

    def head_bucket(self, Bucket: str):
        return {}


class _StubPaginator:
    def __init__(self, client: _MemoryS3):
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
def s3(monkeypatch) -> _MemoryS3:
    stub = _MemoryS3()
    monkeypatch.setattr("lorekeeper.storage.s3_storage.boto3.client", lambda *a, **kw: stub
    )
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", BUCKET)
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    return stub


@pytest.fixture
def storage(s3: _MemoryS3) -> S3Storage:
    return S3Storage(bucket_name=BUCKET, region="us-east-1")


# --- a source connector whose commit the test chooses ----------------------


class _BranchConnector:
    """Serves a chosen (path, commit_sha) per branch.

    Two ingests of one space at two different commits is modelled as two branches
    of one repo at two commits - the same repo_url, so the ``--space-id`` reuse
    guard is not involved, and two distinct SHAs, so dedup is not involved either.
    That is a real race (a mainline build and a hotfix build of one repo landing
    together), and it is the exact hazard serialization prevents.
    """

    name = "stub-branch"
    supports_remote_diff = False

    #: branch -> (repo path, commit sha); set by the test before ingesting.
    branches: Dict[str, Tuple[Path, str]] = {}
    prepared_count: Dict[str, int] = {}

    def __init__(self, repo_url: str, config, **kwargs) -> None:
        self.repo_url = repo_url
        self.config = config

    def prepare(self, branch: str, *, cache_dir: Optional[Path] = None) -> PreparedRepo:
        path, sha = self.branches[branch]
        type(self).prepared_count[branch] = (type(self).prepared_count.get(branch, 0) + 1
        )
        return PreparedRepo(path=path, commit_sha=sha, branch=branch, is_temp=False)

    def resolve_head(self, branch: str) -> str:
        return self.branches[branch][1]

    def cleanup(self) -> None:
        pass


@pytest.fixture
def branch_connector(monkeypatch):
    _BranchConnector.branches = {}
    _BranchConnector.prepared_count = {}
    monkeypatch.setattr(cli_module, "get_connector", lambda repo_url, config: _BranchConnector(repo_url, config)
    )
    return _BranchConnector


def _source(tmp_path: Path, name: str, body: str) -> Path:
    repo = tmp_path / name
    repo.mkdir(parents=True, exist_ok=True)
    (repo / "api.py").write_text(body)
    return repo


#: One client call out to another service, so an ingest produces a seam record.
CALLER_SRC = ("import requests\n\n\n"
    "def fetch_user(user_id):\n"
    "    return requests.get('http://users/api/check').json()\n"
)


# =========================================================================
# 1. the request: one shape, every origin
# =========================================================================


def test_every_origin_reduces_to_the_same_request_shape():
    """Nothing downstream knows which origin a request came from."""
    pipeline = request_from_ci_env({
            "GITHUB_ACTIONS": "true",
            "GITHUB_REPOSITORY": "acme/payments",
            "GITHUB_SERVER_URL": "https://github.com",
            "GITHUB_SHA": "a" * 40,
            "GITHUB_REF_NAME": "main",
        }
    )
    webhook = request_from_push_event(PushEvent(repo_url="https://github.com/acme/payments",
            branch="main",
            after_sha="a" * 40,
        )
    )
    manual = IngestRequest.for_repo("https://github.com/acme/payments", branch="main", commit_sha="a" * 40
    )

    fields = lambda r: (r.space_id, r.repo_url, r.branch, r.commit_sha, r.mode)
    assert fields(pipeline) == fields(webhook) == fields(manual)
    # Only the provenance differs, and it is carried for observability alone.
    assert (pipeline.origin, webhook.origin, manual.origin) == ("pipeline", "webhook", "manual"
    )
    # Identical facts therefore share one idempotency key across origins: a
    # pipeline step and the webhook for the same push are one unit of work.
    assert pipeline.dedup_key == webhook.dedup_key == manual.dedup_key


@pytest.mark.parametrize("env,expected_provider,expected_sha,expected_branch,expected_url",
    [
        ({
                "GITLAB_CI": "true",
                "CI_PROJECT_URL": "https://gitlab.com/acme/api",
                "CI_COMMIT_SHA": "b" * 40,
                "CI_COMMIT_REF_NAME": "release",
            },
            "gitlab-ci", "b" * 40, "release", "https://gitlab.com/acme/api",
        ),
        ({
                "BITBUCKET_BUILD_NUMBER": "42",
                "BITBUCKET_GIT_HTTP_ORIGIN": "https://bitbucket.org/ws/api",
                "BITBUCKET_COMMIT": "c" * 40,
                "BITBUCKET_BRANCH": "develop",
            },
            "bitbucket-pipelines", "c" * 40, "develop", "https://bitbucket.org/ws/api",
        ),
        ({
                "CODEBUILD_BUILD_ID": "p:1",
                "CODEBUILD_SOURCE_REPO_URL": "https://github.com/acme/api",
                "CODEBUILD_RESOLVED_SOURCE_VERSION": "d" * 40,
                "CODEBUILD_WEBHOOK_HEAD_REF": "main",
            },
            "codebuild", "d" * 40, "main", "https://github.com/acme/api",
        ),
        ({
                "JENKINS_URL": "https://ci.example.com",
                "GIT_URL": "https://github.com/acme/api.git",
                "GIT_COMMIT": "e" * 40,
                "BRANCH_NAME": "main",
            },
            "jenkins", "e" * 40, "main", "https://github.com/acme/api.git",
        ),
    ],
)
def test_pipeline_origin_reads_repo_branch_and_sha_from_its_runner(env, expected_provider, expected_sha, expected_branch, expected_url
):
    """The pipeline-step origin needs no endpoint and no signature scheme.

    "The pipeline already knows its repo, branch and exact SHA, so it submits the
    request directly ... just an authenticated caller". That is only
    true if the three facts really are recoverable from the runner, per host.
    """
    assert detect_ci_provider(env) == expected_provider

    request = request_from_ci_env(env)

    assert request.origin == "pipeline"
    assert request.commit_sha == expected_sha
    assert request.branch == expected_branch
    assert request.repo_url == expected_url
    # The derived space is the repo *on that branch*, so two branches of one repo
    # cannot land on one address.
    assert request.space_id == f"api@{expected_branch}"


def test_pipeline_origin_refuses_to_guess_outside_ci():
    """Silently defaulting to "main" of some repo would ingest the wrong thing."""
    with pytest.raises(ValueError, match="no CI environment detected"):
        request_from_ci_env({})


def test_reconciliation_is_not_an_ingest_mode():
    """``mode`` stays ``full`` or ``incremental``.

    A reconcile has no commit of its own, so ``space_id:commit_sha`` cannot
    identify one and "two membership changes at the same commit are two distinct
    reconciles that must not collapse". Carrying it as a third ``mode`` value
    would put a differently-keyed unit of work on a queue keyed for ingestion, so
    the enum is closed and the reconcile travels as a :class:`HyperspaceEvent`.
    """
    assert INGEST_MODES == ("full", "incremental")
    with pytest.raises(ValueError, match="unknown mode 'reconcile'"):
        IngestRequest(space_id="orders", repo_url="https://h/o", mode="reconcile")

    # Nor is there an origin for it: the event is keyed by hyperspace, not space.
    with pytest.raises(ValueError, match="unknown origin 'hyperspace'"):
        IngestRequest(space_id="orders", repo_url="https://h/o", origin="hyperspace")

    # An ingest always names what to fetch - there is no longer a mode that does
    # not fetch, so repo_url is unconditional.
    with pytest.raises(ValueError, match="needs a repo_url"):
        IngestRequest(space_id="orders", mode="full")


def test_the_event_schema_is_the_two_events_design_1_7_names():
    """The event table, including who may be each event's ``source``.

    The schema is load-bearing, not descriptive: "a member ignores an event it is
    the ``source`` of", so an ``ingestion-completed`` sourced by the operator would
    silence nobody and a ``membership-changed`` sourced by a *member* would silence
    exactly the member the change was about. Both are rejected at construction, and
    an ``ingestion-completed`` carries no membership delta because an ingest changes
    no membership.
    """
    ingested = ingestion_completed_event("shop", "users")
    assert (ingested.name, ingested.hyperspace_id, ingested.source) == (INGESTION_COMPLETED, "shop", "users"
    )
    assert (ingested.added, ingested.removed) == (frozenset(), frozenset())
    assert not hasattr(ingested, "commit_sha"), "a reconcile has no commit of its own"

    changed = membership_changed_event("shop", added=["users"], removed=["audit"])
    assert (changed.name, changed.hyperspace_id) == (MEMBERSHIP_CHANGED, "shop")
    assert changed.source == OPERATOR_SOURCE
    assert (changed.added, changed.removed) == (frozenset({"users"}), frozenset({"audit"}))

    # No member can ever equal the operator source, so the self-ignore cannot
    # silence a member by accident: `cli._SPACE_ID_FORBIDDEN` bars ':' from every
    # space_id, and the operator token carries one.
    assert ":" in OPERATOR_SOURCE
    assert any(c in OPERATOR_SOURCE for c in cli_module._SPACE_ID_FORBIDDEN)

    with pytest.raises(ValueError, match="unknown event 'reconcile-requested'"):
        HyperspaceEvent(name="reconcile-requested", hyperspace_id="shop", source="users")
    with pytest.raises(ValueError, match="must name its hyperspace"):
        HyperspaceEvent(name=INGESTION_COMPLETED, hyperspace_id="", source="users")
    with pytest.raises(ValueError, match="must name its source"):
        HyperspaceEvent(name=INGESTION_COMPLETED, hyperspace_id="shop", source="")
    with pytest.raises(ValueError, match="sourced by the operator action, not by a member"):
        HyperspaceEvent(name=MEMBERSHIP_CHANGED, hyperspace_id="shop", source="users")
    with pytest.raises(ValueError, match="sourced by the space that ingested"):
        HyperspaceEvent(name=INGESTION_COMPLETED, hyperspace_id="shop", source=OPERATOR_SOURCE
        )
    with pytest.raises(ValueError, match="carries no membership delta"):
        HyperspaceEvent(name=INGESTION_COMPLETED,
            hyperspace_id="shop",
            source="users",
            added=frozenset({"audit"}),
        )


def test_a_completed_ingest_publishes_one_event_into_its_one_hyperspace(s3, storage: S3Storage, monkeypatch
):
    """One event, not a loop: a space belongs to exactly one hyperspace.

    The unrelated hyperspaces are the discriminating half - a loop over "every
    hyperspace this space is in" would publish into any that happened to list it.
    """
    published: List[HyperspaceEvent] = []
    monkeypatch.setattr(cli_module, "_publish_events",
        lambda _s, events, **_k: published.extend(events) or [],
    )
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders", "users"])
    )
    storage.write_hyperspace(Hyperspace(id="other", name="Other", space_ids=["unrelated"])
    )

    cli_module._publish_ingest_completion(storage, "users")

    assert [(e.name, e.hyperspace_id, e.source) for e in published] == [
        (INGESTION_COMPLETED, "shop", "users")
    ]


def test_scheduled_sweep_enqueues_only_spaces_whose_tip_moved():
    """The scheduled sweep safety net, and the freshness comparison it is allowed."""
    tips = {
        "moved": "f" * 40,
        "same": "1" * 40,
        "unreachable": None,
        "new": "3" * 40,
    }
    spaces = [
        ("moved", "https://h/moved", "main", "0" * 40),
        ("same", "https://h/same", "main", "1" * 40),
        ("unreachable", "https://h/unreachable", "main", "2" * 40),
        ("never-ingested", "https://h/new", "main", ""),
    ]

    requests = scheduled_requests(spaces, lambda url, ref: tips[url.rsplit("/", 1)[-1]]
    )

    assert [r.space_id for r in requests] == ["moved", "never-ingested"]
    assert all(r.origin == "schedule" for r in requests)
    # An unreachable host is not a change: re-ingesting on a network blip would
    # make the safety net the largest source of churn in the system.
    assert "unreachable" not in [r.space_id for r in requests]


# =========================================================================
# 2. the queue: idempotency, ordering, per-space serialization
# =========================================================================


def test_a_redelivered_trigger_is_folded_not_queued_twice():
    """Idempotent on ``space_id:commit_sha``."""
    ran: List[str] = []
    queue = IngestQueue(lambda r: ran.append(r.dedup_key), workers=1)

    first = queue.submit(IngestRequest(space_id="orders", repo_url="https://h/o", commit_sha="a" * 40)
    )
    # The same push, redelivered by the host and re-run by CI: three origins, one
    # unit of work.
    second = queue.submit(IngestRequest(space_id="orders", repo_url="https://h/o", commit_sha="a" * 40,
            origin="webhook",
        )
    )
    third = queue.submit(IngestRequest(space_id="orders", repo_url="https://h/o", commit_sha="a" * 40,
            mode="full", origin="pipeline",
        )
    )

    assert first.accepted
    assert second.coalesced and third.coalesced
    assert queue.coalesced_count == 2

    queue.process_all(timeout=10)
    assert ran == ["orders:" + "a" * 40]


def test_a_different_commit_for_the_same_space_is_queued_behind_it():
    """Dedup must not swallow real work: a new commit is a new unit."""
    order: List[str] = []
    queue = IngestQueue(lambda r: order.append(r.commit_sha), workers=4)

    queue.submit(IngestRequest(space_id="orders", repo_url="https://h/o", commit_sha="a" * 40))
    queue.submit(IngestRequest(space_id="orders", repo_url="https://h/o", commit_sha="b" * 40))
    queue.process_all(timeout=10)

    assert order == ["a" * 40, "b" * 40], "same-space requests run in submission order"
    assert queue.peak_concurrency_per_space["orders"] == 1


def test_one_space_is_serialized_while_different_spaces_run_in_parallel():
    """Ordered per space; different spaces proceed freely.

    Both halves matter. Ordering alone is satisfiable with a global lock, which
    would serialize an entire onboarding run of several hundred repos; parallelism
    alone is what the missing mechanism already permits.
    """
    live = {"count": 0, "peak": 0}
    per_space_peak: Dict[str, int] = {}
    lock = threading.Lock()
    inside: Dict[str, int] = {}

    def handler(request: IngestRequest) -> None:
        with lock:
            live["count"] += 1
            live["peak"] = max(live["peak"], live["count"])
            inside[request.space_id] = inside.get(request.space_id, 0) + 1
            per_space_peak[request.space_id] = max(per_space_peak.get(request.space_id, 0), inside[request.space_id]
            )
        time.sleep(0.15)
        with lock:
            inside[request.space_id] -= 1
            live["count"] -= 1

    queue = IngestQueue(handler, workers=4)
    for space_id in ("orders", "billing"):
        for sha in ("a" * 40, "b" * 40):
            queue.submit(IngestRequest(space_id=space_id, repo_url=f"https://h/{space_id}", commit_sha=sha
                )
            )

    completions = queue.process_all(timeout=30)

    assert len(completions) == 4
    assert all(c.ok for c in completions)
    assert per_space_peak == {"orders": 1, "billing": 1}, "one space, one run at a time"
    assert live["peak"] == 2, "two spaces really did run at the same time"


def test_a_failed_request_is_recorded_and_does_not_block_the_space():
    """A worker must not die on a bad request, and must release the space."""
    seen: List[str] = []

    def handler(request: IngestRequest) -> None:
        seen.append(request.commit_sha)
        if request.commit_sha.startswith("a"):
            raise RuntimeError("boom")

    queue = IngestQueue(handler, workers=2)
    queue.submit(IngestRequest(space_id="orders", repo_url="https://h/o", commit_sha="a" * 40))
    queue.submit(IngestRequest(space_id="orders", repo_url="https://h/o", commit_sha="b" * 40))
    completions = queue.process_all(timeout=20)

    assert [c.ok for c in completions] == [False, True]
    assert completions[0].error == "boom"
    assert seen == ["a" * 40, "b" * 40]


# =========================================================================
# 3. THE HEADLINE: two ingests of one space, at different commits, in parallel
# =========================================================================


class _StallFirstWriter:
    """Impose the schedule that leaves a mix of commits, if two runs overlap.

    Strict alternation is *not* enough to produce a mix: two runs that write the
    same key sequence in lockstep leave the later writer's value on every key,
    which is a consistent (if surprising) state. A mix needs the interleaving to
    reverse partway, so this stalls whichever run writes ``knowledge_base.json``
    first until the *other* run has finished. The loser then overwrites
    ``overview.md`` and ``status.json`` after the winner's ``knowledge_base.json``
    has already landed, and the space ends up claiming a commit its graph is not
    from.

    ``enter`` rendezvouses briefly so both runs are counted before either writes.
    When the queue is doing its job the second run has not started, the rendezvous
    times out, ``_active`` never reaches 2 and no stall is imposed - the same
    machinery in both arms of the experiment, discriminating only on whether the
    concurrency it is looking for exists.
    """

    RENDEZVOUS = 1.0
    STALL_LIMIT = 30.0

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._active = 0
        self._completed = 0
        self._stalled = False
        self.peak_active = 0

    def enter(self) -> None:
        with self._cv:
            self._active += 1
            self.peak_active = max(self.peak_active, self._active)
            self._cv.notify_all()
            deadline = time.monotonic() + self.RENDEZVOUS
            while self._active < 2:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._cv.wait(timeout=remaining)

    def leave(self) -> None:
        with self._cv:
            self._active -= 1
            self._completed += 1
            self._cv.notify_all()

    def gate(self, key: str) -> None:
        if not key.endswith("knowledge_base.json"):
            return
        with self._cv:
            if self._stalled or self._active < 2:
                return
            self._stalled = True
            deadline = time.monotonic() + self.STALL_LIMIT
            while self._completed == 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                self._cv.wait(timeout=remaining)


def _onboard(storage: S3Storage, *space_ids: str, hyperspace_id: str = "shop") -> None:
    """The membership a space already has by the time anything re-triggers it.

    Only a first ingest names a hyperspace; a trigger re-ingests, so its space is
    a member already.
    """
    storage.write_hyperspace(Hyperspace(id=hyperspace_id, name=hyperspace_id, space_ids=list(space_ids))
    )


def _two_commits_of_one_space(tmp_path: Path, connector, gate: _StallFirstWriter
) -> Tuple[IngestRequest, IngestRequest]:
    """Two requests for space ``orders``, at two commits, via two branches."""
    connector.branches = {
        "main": (_source(tmp_path, "orders-main", CALLER_SRC),
            "1" * 40,
        ),
        "hotfix": (_source(tmp_path,
                "orders-hotfix",
                CALLER_SRC + "\n\ndef hotfix_only():\n    return 1\n",
            ),
            "2" * 40,
        ),
    }
    return (IngestRequest(space_id="orders", repo_url="https://h/orders", branch="main",
            commit_sha="1" * 40, mode="full", origin="pipeline",
        ),
        IngestRequest(space_id="orders", repo_url="https://h/orders", branch="hotfix",
            commit_sha="2" * 40, mode="full", origin="pipeline",
        ),
    )


def _stored_commits(storage: S3Storage, space_id: str) -> Dict[str, Optional[str]]:
    """What each commit-bearing object says this space is at.

    Three objects carry the commit independently: the graph itself, the prose
    provenance stamp (mandatory precisely so staleness is
    detectable), and ``status.json``, the commit marker written last. A space in a
    state that never existed is a space where these disagree.
    """
    kb = storage.read_knowledge_base(space_id)
    overview = storage.read_overview(space_id)
    status = storage.read_status(space_id)
    return {
        "knowledge_base.json": kb.commit_sha if kb else None,
        "overview.md": overview.provenance.commit_sha if overview else None,
        "status.json": status.last_commit_sha if status else None,
    }


def _run_in_parallel(targets) -> List[BaseException]:
    errors: List[BaseException] = []
    threads = []
    for fn in targets:
        def wrapper(fn=fn):
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
        threads.append(threading.Thread(target=wrapper))
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=180)
    assert not any(t.is_alive() for t in threads), "a run never finished"
    return errors


def test_serialized_ingests_of_one_space_leave_it_at_a_single_commit(monkeypatch, branch_connector, tmp_path: Path
):
    """The queue is what makes last-write-wins per *space*.

    Two real ingests of one space at two different commits are submitted at the
    same instant to a queue with two workers available. The queue must run them
    one after the other, so every object the space owns describes the same commit.
    """
    gate = _StallFirstWriter()
    stub = _MemoryS3(gate=gate.gate)
    monkeypatch.setattr("lorekeeper.storage.s3_storage.boto3.client", lambda *a, **kw: stub
    )
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", BUCKET)
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    storage = S3Storage(bucket_name=BUCKET, region="us-east-1")

    _onboard(storage, "orders")
    first, second = _two_commits_of_one_space(tmp_path, branch_connector, gate)

    def handler(request: IngestRequest):
        gate.enter()
        try:
            return _handle_request(storage, request, no_embeddings=True)
        finally:
            gate.leave()

    queue = IngestQueue(handler, workers=2)
    assert queue.submit(first).accepted
    assert queue.submit(second).accepted

    completions = queue.process_all(timeout=180)

    assert len(completions) == 2 and all(c.ok for c in completions), completions
    # Not vacuous: both runs really executed, and in submission order.
    assert branch_connector.prepared_count == {"main": 1, "hotfix": 1}

    commits = _stored_commits(storage, "orders")
    assert len(set(commits.values())) == 1, (f"the space holds a mix of commits that never existed together: {commits}"
    )
    # The winner is the last request, because it ran last - LWW per space.
    assert set(commits.values()) == {"2" * 40}
    # And the hotfix-only component is present, i.e. the graph really is the
    # second commit's graph rather than a partial overwrite of the first's.
    kb = storage.read_knowledge_base("orders")
    assert any(c.name == "hotfix_only" for c in kb.components)

    assert queue.peak_concurrency_per_space["orders"] == 1
    assert gate.peak_active == 1, ("two ingests of one space were in flight simultaneously - the queue did "
        "not serialize them"
    )


def test_unserialized_ingests_of_one_space_leave_a_mix_of_commits(monkeypatch, branch_connector, tmp_path: Path
):
    """CONTROL: the same two ingests, the same schedule, no queue.

    This is the failure the write model describes - "two runs can interleave and leave
    a mix of commits that never existed together" - and it is the state the store
    is in today, because the `_ingest.lock` that used to prevent it was removed as
    the wrong mechanism in the wrong layer and the queue that replaces it did not
    exist.

    Without this control the serialized test above proves nothing: it must be
    shown that the schedule really does break an unserialized run, not merely that
    a serialized one survives it.
    """
    gate = _StallFirstWriter()
    stub = _MemoryS3(gate=gate.gate)
    monkeypatch.setattr("lorekeeper.storage.s3_storage.boto3.client", lambda *a, **kw: stub
    )
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", BUCKET)
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    storage = S3Storage(bucket_name=BUCKET, region="us-east-1")

    _onboard(storage, "orders")
    first, second = _two_commits_of_one_space(tmp_path, branch_connector, gate)

    def run(request: IngestRequest):
        def go():
            gate.enter()
            try:
                _handle_request(storage, request, no_embeddings=True)
            finally:
                gate.leave()
        return go

    errors = _run_in_parallel([run(first), run(second)])
    assert not errors, errors

    assert gate.peak_active == 2, "the runs did not actually overlap"

    commits = _stored_commits(storage, "orders")
    assert len(set(commits.values())) > 1, ("the unserialized path no longer interleaves on this schedule, so the "
        "serialized test above is no longer discriminating - re-derive the "
        f"schedule before trusting it. Stored: {commits}"
    )
    # Concretely: status.json is the commit marker and it disagrees with the graph
    # it claims to summarise, so a reader is told the space is at a commit whose
    # components it is not holding.
    assert commits["status.json"] != commits["knowledge_base.json"]
    # And the corruption is silent - both runs "succeeded".
    assert storage.read_status("orders").status == "completed"


def test_the_trigger_command_no_ops_a_commit_already_stored(s3, branch_connector, tmp_path: Path
):
    """End-to-end idempotency: dedup outlives the queue, via ``status.json``.

    Coalescing only covers a request that is still queued. A pipeline stage re-run
    days later has to be a no-op too, and there are two durable checks against the
    commit marker: the incremental freshness comparison ("if it
    matches the last ingested SHA the run is skipped") and, for a full rebuild
    that skips that comparison, dedup on ``space_id:commit_sha``.
    Both are asserted, because a re-run pipeline stage can arrive in either mode.
    """
    _onboard(S3Storage(bucket_name=BUCKET), "orders")
    branch_connector.branches = {
        "main": (_source(tmp_path, "orders", CALLER_SRC), "1" * 40)
    }
    runner = CliRunner()
    args = [
        "trigger", "https://h/orders", "--space-id", "orders",
        "--commit-sha", "1" * 40, "--no-embeddings",
    ]

    first = runner.invoke(cli, args + ["--mode", "full"])
    assert first.exit_code == 0, first.output
    assert "Accepted" in first.output
    s3.writes.clear()

    redelivered = runner.invoke(cli, args)
    assert redelivered.exit_code == 0, redelivered.output
    assert "Up to date" in redelivered.output
    assert s3.writes == [], "a redelivered trigger rewrote objects"

    rebuilt = runner.invoke(cli, args + ["--mode", "full"])
    assert rebuilt.exit_code == 0, rebuilt.output
    assert "Already ingested" in rebuilt.output
    assert s3.writes == [], "dedup on space_id:commit_sha rewrote objects"


def test_the_trigger_command_submits_the_pipeline_step_origin(s3, branch_connector, tmp_path: Path, monkeypatch
):
    """`lorekeeper trigger --from-ci` is the whole of the pipeline-step origin.

    One command in a CI job, no endpoint to expose and no signature scheme: the
    runner's own environment supplies the repo, branch and exact SHA, and the job
    is already an authenticated caller.
    """
    # The runner names the branch, so the space it derives is `payments@main`.
    _onboard(S3Storage(bucket_name=BUCKET), "payments@main")
    branch_connector.branches = {
        "main": (_source(tmp_path, "payments", CALLER_SRC), "5" * 40)
    }
    for name, value in {
        "GITHUB_ACTIONS": "true",
        "GITHUB_REPOSITORY": "acme/payments",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_SHA": "5" * 40,
        "GITHUB_REF_NAME": "main",
        "LOREKEEPER_REPO_URL": "https://h/payments",
    }.items():
        monkeypatch.setenv(name, value)

    result = CliRunner().invoke(cli, ["trigger", "--from-ci", "--no-embeddings"])

    assert result.exit_code == 0, result.output
    assert "pipeline (github-actions)" in result.output
    assert "payments@main at 55555555" in result.output
    status = S3Storage(bucket_name=BUCKET).read_status("payments@main")
    assert status is not None and status.last_commit_sha == "5" * 40


def test_the_reconcile_sweep_reports_only_the_spaces_whose_tip_moved(s3, storage: S3Storage, branch_connector
):
    """The scheduled-reconciliation origin, end to end.

    Also the durability answer for an in-process queue: a request lost when the
    submitting process died is picked up here, which is why this origin is not
    optional for the transport chosen.
    """
    _plant_space(storage, "stale")
    _plant_space(storage, "current")
    branch_connector.branches = {"main": (Path("/unused"), "9" * 40)}

    # `stale` has moved on; `current` is at the tip the connector reports.
    from lorekeeper.models.schema import IngestionStatus

    storage.write_status(IngestionStatus(space_id="stale", repo_url="https://h/stale",
            last_commit_sha="0" * 40, status="completed",
        )
    )

    result = CliRunner().invoke(cli, ["reconcile", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "Spaces whose tip moved" in result.output
    assert "stale" in result.output
    # Exactly one space was enqueued: the up-to-date one was skipped by comparing
    # against its commit marker, with no fetch - the same comparison
    # `ingest --incremental` makes.
    assert "1 not enqueued" in result.output


# =========================================================================
# 4. hyperspace reconciliation
# =========================================================================


def _route_node(space_id: str, handler: str, path: str):
    """The route contract as it is published: a node in the space's own graph."""
    from lorekeeper.models.schema import Component

    return Component(id=f"{space_id}::{route_qualified_name('GET', path)}",
        type="route",
        name=f"GET {path}",
        qualified_name=route_qualified_name("GET", path),
        file_path=f"{space_id}/src/api.py",
        start_line=10,
        language="java",
        space_id=space_id,
        framework="spring",
    )


def _client_call(space_id: str, caller: str, url: str) -> ClientCall:
    return ClientCall(space_id=space_id,
        caller_qualified_name=caller,
        method="GET",
        url_pattern=url,
        file_path=f"{space_id}/src/client.py",
        line=25,
        client_type="resttemplate",
        caller_component_id=f"{space_id}::{caller}",
    )


def _plant_space(storage: S3Storage,
    space_id: str,
    *,
    routes=(),
    calls=(),
) -> None:
    """A space that has been ingested: its graph, its edge shard, prose, a marker.

    Route contracts are nodes in the knowledge base and outbound calls live only
    in the space's own edge shard, which is what a reconcile reads back.
    """
    from lorekeeper.models.schema import (Component,
        CrossRepoEdges,
        IngestionStatus,
        KnowledgeBase,
        ProseProvenance,
        ReverseIndex,
        SpaceOverview,
    )
    from lorekeeper.cross_repo.linker import pending_edge

    # Written even when empty: linking is unconditional, so an ingested space
    # always has a shard.
    storage.write_cross_repo_edges(CrossRepoEdges(space_id=space_id,
            edges=[pending_edge(c, c.caller_component_id) for c in calls],
        )
    )
    storage.write_knowledge_base(KnowledgeBase(space_id=space_id,
            repo_url=f"https://h/{space_id}",
            commit_sha="9" * 40,
            service_name=space_id,
            components=[
                Component(id=f"{space_id}::marker",
                    name="marker",
                    type="function",
                    qualified_name="marker",
                    file_path="src/api.py",
                    start_line=1,
                    language="python",
                    space_id=space_id,
                ),
                *routes,
            ],
            call_graph={},
        )
    )
    storage.write_overview(SpaceOverview(space_id=space_id,
            content=f"{space_id} overview",
            provenance=ProseProvenance(source="heuristic", commit_sha="9" * 40),
        )
    )
    storage.write_reverse_index(ReverseIndex(space_id=space_id, callers={}))
    storage.write_status(IngestionStatus(space_id=space_id,
            repo_url=f"https://h/{space_id}",
            last_commit_sha="9" * 40,
            status="completed",
        )
    )


#: Objects reconciliation must never rewrite: it is scoped to cross-repo
#: edges, "touching no component, no call graph and no prose". ``status.json`` is
#: included because a reconcile changes no commit, so re-stamping the commit
#: marker would claim an ingest that did not happen.
_UNTOUCHABLE_SUFFIXES = ("knowledge_base.json",
    "overview.md",
    "reverse_index.json",
    "status.json",
)


def _snapshot_untouchable(s3: _MemoryS3) -> Dict[str, bytes]:
    return {
        key: body
        for key, body in s3.objects.items()
        if key.endswith(_UNTOUCHABLE_SUFFIXES)
    }


def _assert_untouched(s3: _MemoryS3, before: Dict[str, bytes]) -> None:
    for key, body in before.items():
        assert key in s3.objects, f"{key} was deleted by a reconcile"
        assert s3.objects[key] == body, (f"{key} was rewritten by a reconcile; reconciliation is scoped "
            "to cross-repo edges and it touches no component, no call graph and "
            "no prose"
        )
    rewritten = [
        k for k in s3.writes if k.endswith(_UNTOUCHABLE_SUFFIXES)
    ]
    assert rewritten == [], f"reconcile wrote non-edge objects: {rewritten}"


def _edges(storage: S3Storage, space_id: str):
    shard = storage.read_cross_repo_edges(space_id)
    return shard.edges if shard else []


def test_add_space_resolves_a_pending_edge_without_re_ingesting_anything(s3, storage: S3Storage
):
    """The correctness reason this trigger cannot be deferred.

    ``orders`` calls ``users``, but was ingested while ``users`` was outside its
    hyperspace, so the edge is *pending*. The read path never resolves it, so
    the only thing that can ever resolve it is the reconciliation a
    membership change triggers. Before this item, ``add-space`` updated
    ``hyperspaces/<id>.json`` and triggered nothing, and the edge stayed pending
    forever.
    """
    _plant_space(storage, "orders", calls=[_client_call("orders", "orders.svc.check",
                                                      "http://users/api/check")])
    _plant_space(storage, "users", routes=[_route_node("users", "users.api.check",
                                                       "/api/check")])
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders"]))

    # Link once at the old membership: users is not in scope, so this is pending.
    _reconcile_space(storage, "orders")
    pending = _edges(storage, "orders")
    assert len(pending) == 1 and pending[0].pending, pending
    assert pending[0].to_id is None

    before = _snapshot_untouchable(s3)
    s3.writes.clear()

    result = CliRunner().invoke(cli, ["hyperspace", "add-space", "shop", "users"])

    assert result.exit_code == 0, result.output
    # Only `orders` registers: it holds the pending edge. `users` serves a route
    # and calls nothing, so its shard is empty and it has nothing to re-resolve.
    assert "Reconciled 1 member(s)" in result.output
    assert "1 member(s) had nothing to re-resolve" in result.output

    resolved = _edges(storage, "orders")
    assert len(resolved) == 1, resolved
    assert not resolved[0].pending, "the pending edge was not resolved"
    assert resolved[0].to_id == f"users::{route_qualified_name('GET', '/api/check')}"

    # Nothing was re-ingested: the resolution came from re-running the join over
    # seam records already in the store, which is what makes it affordable.
    _assert_untouched(s3, before)

    # The resolution is durable, not computed on read: the stored shard itself
    # holds the target (no query-time repair).
    assert storage.read_cross_repo_edges("orders").edges[0].to_id is not None

    # And the reverse direction was published, so "what breaks if I change this?"
    # sees the new caller without loading every space.
    assert "inbound/users/from_orders.json" in s3.objects


def test_moving_a_space_reconciles_both_the_old_and_the_new_hyperspace(s3, storage: S3Storage
):
    """Every member of each affected hyperspace reconciles - the old and the new.

    Built so the two sides move in opposite directions, which is what makes it
    discriminating: reconciling only the *new* hyperspace would resolve ``cart``'s
    edge but leave ``orders`` asserting a resolved edge to a space it may no
    longer resolve against; reconciling only the *old* one would do the reverse.
    Only reconciling both produces the state asserted below.
    """
    pay_route = [_route_node("payments", "payments.api.pay", "/api/pay")]
    caller = lambda sid: [_client_call(sid, f"{sid}.svc.pay", "http://payments/api/pay")]

    _plant_space(storage, "payments", routes=pay_route)
    _plant_space(storage, "orders", calls=caller("orders"))
    _plant_space(storage, "cart", calls=caller("cart"))
    storage.write_hyperspace(Hyperspace(id="alpha", name="Alpha", space_ids=["orders", "payments"])
    )
    storage.write_hyperspace(Hyperspace(id="beta", name="Beta", space_ids=["cart"]))

    _reconcile_space(storage, "orders")
    _reconcile_space(storage, "cart")
    assert not _edges(storage, "orders")[0].pending, "orders starts resolved"
    assert _edges(storage, "cart")[0].pending, "cart starts pending"

    before = _snapshot_untouchable(s3)
    s3.writes.clear()

    result = CliRunner().invoke(cli,
        ["hyperspace", "move-space", "payments", "--from", "alpha", "--to", "beta"],
    )

    assert result.exit_code == 0, result.output

    # The old hyperspace was reconciled: orders may no longer resolve against
    # payments, so its edge is a pending seam again rather than a stale claim.
    assert _edges(storage, "orders")[0].pending, ("the OLD hyperspace was not reconciled - orders still asserts an edge "
        "scoped by a membership that no longer exists"
    )
    # The new one was reconciled: cart's pending edge resolved.
    assert not _edges(storage, "cart")[0].pending, ("the NEW hyperspace was not reconciled - cart's pending edge is still "
        "pending although its target is now a sibling"
    )
    # Two passes, one per affected hyperspace - which is the property that matters
    # and the one coalescing guarantees, whatever the member sets contain.
    #
    # The job count is deliberately not asserted: `payments` is a candidate in both
    # passes (the changed space for `alpha`, a member of `beta`) and has never
    # linked, so whether the second pass sees it with a shard or without depends on
    # which pass reaches it first. Both outcomes are correct - a space with an empty
    # shard has nothing to re-resolve - and the passes racing on it is exactly the
    # no-shared-lease property the reconcile queue relies on, since each writes the same
    # whole object.
    assert "of 2 affected pass(es)" in result.output

    _assert_untouched(s3, before)

    # The retraction half of the reverse index: orders no longer resolves into
    # payments, so the fragment that claimed it does must be gone.
    assert "inbound/payments/from_orders.json" not in s3.objects
    assert "inbound/payments/from_cart.json" in s3.objects


def test_remove_space_no_longer_exists():
    """Leaving a hyperspace without joining another is not an operation any more.

    A space belongs to exactly one hyperspace, so the verb whose only meaning was
    orphaning is gone - ``move-space`` and ``delete-space`` are what remain.
    """
    listing = CliRunner().invoke(cli, ["hyperspace", "--help"])

    assert "remove-space" not in listing.output
    assert "move-space" in listing.output and "delete-space" in listing.output

    gone = CliRunner().invoke(cli, ["hyperspace", "remove-space", "shop", "orders"])
    assert gone.exit_code != 0
    assert "No such command" in gone.output


def _shop_with_a_resolved_edge(storage: S3Storage) -> None:
    """orders calls users, both in one hyperspace, orders' edge already resolved."""
    _plant_space(storage, "orders", calls=[_client_call("orders", "orders.svc.check",
                                                      "http://users/api/check")])
    _plant_space(storage, "users", routes=[_route_node("users", "users.api.check",
                                                       "/api/check")])
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders", "users"])
    )
    _reconcile_space(storage, "orders")


def test_delete_space_removes_its_objects_across_every_prefix(s3, storage: S3Storage
):
    """Deletion spans the space's prefix, the fragments it wrote, and its membership.

    Leaving a fragment behind would keep a reverse query returning a caller from a
    repo that no longer exists.
    """
    _shop_with_a_resolved_edge(storage)
    assert not _edges(storage, "orders")[0].pending
    assert "inbound/users/from_orders.json" in s3.objects
    users_before = {
        k: v for k, v in _snapshot_untouchable(s3).items() if "/users/" in k
    }
    s3.writes.clear()

    result = CliRunner().invoke(cli, ["hyperspace", "delete-space", "orders", "--yes"])

    assert result.exit_code == 0, result.output
    assert [k for k in s3.objects if k.startswith("spaces/orders/")] == []
    assert "inbound/users/from_orders.json" not in s3.objects
    assert storage.read_hyperspace("shop").space_ids == ["users"]
    # The surviving sibling is untouched: only the departing space's writes moved.
    _assert_untouched(s3, users_before)


def test_delete_space_destroys_nothing_without_confirmation(s3, storage: S3Storage):
    """Rebuilding a knowledge base costs real Bedrock spend, so it asks first."""
    _shop_with_a_resolved_edge(storage)
    before = dict(s3.objects)

    declined = CliRunner().invoke(cli, ["hyperspace", "delete-space", "orders"], input="n\n"
    )

    assert declined.exit_code == 1
    assert "nothing was deleted" in declined.output
    assert s3.objects == before, "a declined confirmation deleted objects anyway"
    assert storage.read_hyperspace("shop").space_ids == ["orders", "users"]

    confirmed = CliRunner().invoke(cli, ["hyperspace", "delete-space", "orders"], input="y\n"
    )
    assert confirmed.exit_code == 0, confirmed.output
    assert [k for k in s3.objects if k.startswith("spaces/orders/")] == []


def test_delete_space_reconciles_the_siblings_that_pointed_at_it(s3, storage: S3Storage
):
    """A sibling's resolved edge into the deleted space must not stay resolved."""
    _plant_space(storage, "orders", calls=[_client_call("orders", "orders.svc.check",
                                                      "http://users/api/check")])
    _plant_space(storage, "users", routes=[_route_node("users", "users.api.check",
                                                       "/api/check")])
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders", "users"])
    )
    _reconcile_space(storage, "orders")
    assert not _edges(storage, "orders")[0].pending

    result = CliRunner().invoke(cli, ["hyperspace", "delete-space", "users", "--yes"])

    assert result.exit_code == 0, result.output
    assert _edges(storage, "orders")[0].pending, ("orders still asserts an edge into a space that no longer exists"
    )
    assert "inbound/users/from_orders.json" not in s3.objects


# --- batching ------------------------------------------------------------


def test_a_move_publishes_one_membership_change_to_each_side():
    """A move publishes to both the old and the new hyperspace.

    One event per affected hyperspace, and the payload is what distinguishes the
    two sides: the moved space is in the old hyperspace's ``removed`` - which is
    the only thing that makes it a candidate of that pass at all, since it is no
    longer in that member list - and in the new one's ``added``.

    Note what the event does *not* carry: a member list. Membership determines the
    candidate set for every edge, so every member re-resolves all of its edges off
    this event; enumerating them into the payload would be the push-based fan-out
    "nothing registers a member; a member registers itself" replaced.
    """
    old = membership_changed_event("alpha", removed=["mover"])
    new = membership_changed_event("beta", added=["mover"])

    assert (old.hyperspace_id, old.removed, old.added) == ("alpha", frozenset({"mover"}), frozenset()
    )
    assert (new.hyperspace_id, new.added, new.removed) == ("beta", frozenset({"mover"}), frozenset()
    )
    assert {e.source for e in (old, new)} == {OPERATOR_SOURCE}, ("no member is the source of a membership-changed, so every member acts"
    )
    # Every edge is in scope for a member on either side, without the event naming
    # a single one of them.
    for event in (old, new):
        assert event.scope() == ReExamineScope(everything=True)


def test_adding_n_spaces_in_one_change_reconciles_each_member_once(s3, storage: S3Storage, monkeypatch
):
    """N spaces added together is one membership change, not N.

    "Adding N spaces to a 150-member hyperspace one at a time would reconcile
    O(N x 150) times, so membership changes should coalesce." The observable cost
    is the number of per-space link jobs, so that is what is counted - and every
    space here holds an outbound call, so each one is a job the predicate lets
    through rather than a member that trivially declines.
    """
    members = ["m1", "m2", "m3"]
    added = ["n1", "n2", "n3", "n4"]
    for space_id in members + added:
        _plant_space(storage, space_id,
            calls=[_client_call(space_id, f"{space_id}.svc.check",
                              "http://users/api/check")],
        )
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=members))
    # Give each existing member a shard, so the predicate has something to read.
    for space_id in members:
        _reconcile_space(storage, space_id)

    calls: List[str] = []
    real = cli_module._reconcile_space

    def counting(store, space_id):
        calls.append(space_id)
        return real(store, space_id)

    monkeypatch.setattr(cli_module, "_reconcile_space", counting)

    result = CliRunner().invoke(cli, ["hyperspace", "add-space", "shop", *added])

    assert result.exit_code == 0, result.output
    # Each of the seven links exactly once: the three existing members on their
    # pending edge, the four arrivals on their first link. Seven, not 28.
    expected = len(members) + len(added)
    assert sorted(calls) == sorted(members + added), sorted(calls)
    assert len(calls) == expected, (f"{len(calls)} link jobs for {expected} members: adding {len(added)} "
        f"spaces cost O(N x members) instead of O(members)"
    )


def _spy_queue(members: Dict[str, List[str]],
    *,
    registers=lambda space_id, scope: True,
    link=lambda space_id: None,
    workers: int = 1,
) -> ReconcileQueue:
    return ReconcileQueue(members_of=lambda hid: members.get(hid, []),
        registers=registers,
        link=link,
        workers=workers,
    )


def test_five_events_before_a_pass_starts_cost_exactly_one_pass():
    """Registrations coalesce into the next pass that has not started.

    Five members of one hyperspace completing together is the case the design is
    built for: keying the queue per hyperspace and folding gives one pass, not
    five, and the pass must carry the union of the events - which is why it holds a
    set and not the latest one.
    """
    members = {"shop": ["m1", "m2", "m3", "m4", "m5"]}
    linked: List[str] = []
    queue = _spy_queue(members, link=lambda sid: linked.append(sid))

    for member in members["shop"]:
        queue.publish(ingestion_completed_event("shop", member))

    assert queue.accepted_count == 5, "each event had a distinct source"
    assert queue.coalesced_count == 0

    passes = queue.process_all(timeout=10)

    assert len(passes) == 1, (f"{len(passes)} passes for 5 events: coalescing folded nothing, so five "
        "members completing together cost five whole-hyperspace passes"
    )
    assert {e.source for e in passes[0].events} == frozenset(members["shop"]), ("the pass carried only the latest event, so a member holding an edge into "
        "an earlier one's space would not have registered"
    )
    assert queue.peak_passes_per_hyperspace == {"shop": 1}
    assert sorted(linked) == members["shop"]


def test_a_duplicate_event_for_a_pending_pass_folds_without_a_second_pass():
    """Registrations coalesce per hyperspace."""
    queue = _spy_queue({"shop": ["m1"]})

    first = queue.publish(ingestion_completed_event("shop", "m1"))
    second = queue.publish(ingestion_completed_event("shop", "m1"))

    assert first.accepted
    assert second.coalesced and "already in the pending pass" in second.reason
    assert len(queue.process_all(timeout=10)) == 1


def test_three_events_arriving_mid_pass_produce_exactly_one_follow_up():
    """A registration "folds into the next pass that has **not yet
    started**".

    A running pass "has already begun reading shards and cannot absorb a late
    registration", so dropping these three would lose them - and the design is
    equally explicit that they "coalesce with each other into that single
    follow-up, so one dirty flag suffices". Both failure modes are asserted: **not
    0**, which silently loses three events, and **not 3**, which is the O(N) storm
    the coalescing set exists to prevent.
    """
    members = {"shop": ["m1", "m2", "m3", "m4"]}
    late = ["late1", "late2", "late3"]
    started = threading.Event()

    def link(space_id: str) -> None:
        # The first link job of the first pass is the moment the pass is
        # unambiguously running: its event set has already been drained.
        if not started.is_set():
            started.set()
            for name in late:
                queue.publish(ingestion_completed_event("shop", name))

    queue = _spy_queue(members, link=link)
    queue.publish(ingestion_completed_event("shop", "m1"))

    passes = queue.process_all(timeout=10)

    assert started.is_set(), "the mid-pass events never went in; the test proved nothing"
    assert len(passes) == 2, (f"{len(passes)} passes: expected the initial one plus exactly one "
        f"follow-up. 1 means the three mid-pass events were silently dropped; "
        f"4 means each got its own pass instead of coalescing."
    )
    assert {e.source for e in passes[0].events} == frozenset({"m1"})
    assert {e.source for e in passes[1].events} == frozenset(late), ("the follow-up must carry all three, not just the last one to arrive"
    )
    assert queue.peak_passes_per_hyperspace == {"shop": 1}, ("two passes for one hyperspace overlapped; at most one may run"
    )


def test_different_hyperspaces_reconcile_concurrently():
    """The reconcile queue is keyed per hyperspace precisely so unrelated
    systems do not serialize behind each other."""
    members = {f"h{i}": [f"m{i}"] for i in range(4)}
    inside = threading.Barrier(len(members), timeout=10)

    def link(space_id: str) -> None:
        inside.wait()  # times out unless all four passes overlap

    queue = _spy_queue(members, link=link, workers=4)
    for hid in members:
        queue.publish(ingestion_completed_event(hid, "trigger"))

    passes = queue.process_all(timeout=20)

    assert len(passes) == len(members)
    assert not [job for p in passes for job in p.jobs if not job.ok], ("a pass failed - the barrier timed out, so passes for different "
        "hyperspaces were serialized"
    )


def test_link_jobs_in_one_pass_need_no_shared_lease():
    """No lease is needed. Each job "rewrites only its own shard, and
    a shard is written as a whole object", so nothing has to be held across them.

    A barrier is the discriminating shape: it can only be crossed if the jobs
    genuinely overlap, which a lease would forbid.
    """
    members = {"shop": ["m1", "m2", "m3"]}
    together = threading.Barrier(3, timeout=10)

    queue = _spy_queue(members, link=lambda sid: together.wait(), workers=3)
    queue.publish(ingestion_completed_event("shop", "trigger"))

    passes = queue.process_all(timeout=20)

    assert len(passes) == 1
    assert [job.ok for job in passes[0].jobs] == [True, True, True], ("the barrier timed out: the per-space link jobs were serialized as though "
        "they shared a lease"
    )


# --- the source self-ignore and the event-dependent scope -------------------


def _edge(from_space: str, to: Optional[str]) -> CrossRepoEdge:
    target = (to or "unknown::x").split("::", 1)[0]
    return CrossRepoEdge(from_id=f"{from_space}::caller",
        to_id=to,
        match=HttpMatch(service=target, method="GET", path="/api/check"),
        confidence=0.9,
        source="ast",
    )


def test_a_member_ignores_an_event_it_is_the_source_of():
    """A member ignores an event it is the ``source`` of.

    The exclusion "falls out of the event schema rather than being a rule consumers
    must remember", so this is asserted as a property of the scope derivation and
    not of any caller: the ingesting space's scope over its own event is *empty*,
    while a sibling's is not.

    And the corollary the design draws immediately after: "No member is the source
    of a ``membership-changed``, so every member acts on that one" - including the
    space the change is about, which is precisely the member a source-based
    exclusion would have wrongly silenced.
    """
    ingested = ingestion_completed_event("shop", "users")

    assert scope_for_member("users", [ingested]).empty, ("the ingesting space acted on its own completion; it linked against the "
        "final membership moments earlier, so this rewrites an identical shard"
    )
    assert not scope_for_member("orders", [ingested]).empty, ("a sibling ignored an event it is not the source of"
    )

    # Every member acts on a membership-changed, the moved space included.
    changed = membership_changed_event("shop", added=["users"])
    for member in ("users", "orders", "billing"):
        assert not scope_for_member(member, [changed]).empty, member

    # Coalescing does not fold the sources together: a space that sourced one event
    # of a pass must still act on the others.
    both = [ingested, ingestion_completed_event("shop", "billing")]
    users_scope = scope_for_member("users", both)
    assert not users_scope.empty
    assert users_scope.into_spaces == frozenset({"billing"}), ("the coalesced pass either silenced users entirely or made it re-examine "
        "edges into itself"
    )


def test_what_a_member_re_examines_depends_on_the_event():
    """What a member re-examines depends on the event.

    On ``ingestion-completed``: **pending** edges plus edges whose **target lies in
    the ingested space**. On ``membership-changed``: **all** of them. The negative
    arm is what stops the scope collapsing to "everything always", which would make
    an ingest into a 150-member hyperspace 150 link jobs.
    """
    ingested = ingestion_completed_event("shop", "users")
    changed = membership_changed_event("shop")
    into_users = [_edge("orders", "users::api.check")]
    into_billing = [_edge("orders", "billing::api.charge")]
    pending = [_edge("orders", None)]

    ingest_scope = scope_for_member("orders", [ingested])
    assert ingest_scope == ReExamineScope(pending=True, into_spaces=frozenset({"users"}))

    # (a) a pending edge may now resolve, and nothing else can resolve it.
    assert registers_for_scope(pending, ingest_scope)
    # (b) an edge into the ingested space may now be broken.
    assert registers_for_scope(into_users, ingest_scope)
    # (c) an edge into an untouched space is out of scope - the tight half.
    assert not registers_for_scope(into_billing, ingest_scope), ("an ingest completion put an edge into an untouched space in scope, so the "
        "scope is decorative and the fan-out is 'everyone' again"
    )
    assert not registers_for_scope([], ingest_scope), "an empty shard asserts no call"

    # A membership change puts every edge in scope, including (c).
    member_scope = scope_for_member("orders", [changed])
    assert member_scope == ReExamineScope(everything=True)
    for edges in (pending, into_users, into_billing):
        assert registers_for_scope(edges, member_scope)
    assert not registers_for_scope([], member_scope), ("an empty shard still asserts no call: re-running the join over it can only "
        "reproduce the empty result already stored"
    )

    # Component IDs are globally namespaced, which is what makes the target space
    # derivable from the member's own shard with no side lookup.
    assert target_space_of(_edge("orders", "users::api.check")) == "users"
    assert target_space_of(_edge("orders", None)) is None


def test_being_named_in_added_does_not_by_itself_register_a_member():
    """Linking is unconditional, so "no shard yet" is not a state a member can be in.

    Every space has a shard from its first ingest, so registration turns only on
    what that shard holds - being named in ``added`` adds nothing.
    """
    added = scope_for_member("newcomer", [membership_changed_event("shop", added=["newcomer"])]
    )
    bystander = scope_for_member("old", [membership_changed_event("shop", added=["newcomer"])]
    )

    assert added == bystander, "the payload changed a member's scope"
    assert not registers_for_scope([], added), "an empty shard already answers the join"


def test_no_reconcile_defers_the_link_and_says_so(s3, storage: S3Storage):
    """Staging several changes into one pass is legitimate; forgetting is not."""
    _plant_space(storage, "orders", calls=[_client_call("orders", "orders.svc.check",
                                                      "http://users/api/check")])
    _plant_space(storage, "users", routes=[_route_node("users", "users.api.check",
                                                       "/api/check")])
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders"]))
    _reconcile_space(storage, "orders")

    deferred = CliRunner().invoke(cli, ["hyperspace", "add-space", "shop", "users", "--no-reconcile"]
    )
    assert deferred.exit_code == 0, deferred.output
    assert "--no-reconcile" in deferred.output
    assert _edges(storage, "orders")[0].pending, "linking should not have run"

    later = CliRunner().invoke(cli, ["hyperspace", "reconcile", "shop"])
    assert later.exit_code == 0, later.output
    assert not _edges(storage, "orders")[0].pending


def test_ingesting_a_space_into_a_hyperspace_reconciles_its_new_siblings(s3, branch_connector, tmp_path: Path, storage: S3Storage
):
    """First ingest into a hyperspace is the *same* operation.

    "There is no separate path for 'first ingest' versus 'joined later', which is
    what removes any window in which a member publishes its contracts before its
    siblings have seen them." So a sibling holding a pending edge into the
    arriving space must be resolved by the arrival itself, with no second command.
    """
    _plant_space(storage, "orders",
        calls=[_client_call("orders", "orders.svc.check", "http://users/api/check")],
    )
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders"]))
    _reconcile_space(storage, "orders")
    assert _edges(storage, "orders")[0].pending

    # `users` arrives, declaring the hyperspace as it is ingested.
    users_src = ("from flask import Flask\n\n"
        "app = Flask(__name__)\n\n\n"
        "@app.route('/api/check', methods=['GET'])\n"
        "def check():\n"
        "    return 'ok'\n"
    )
    branch_connector.branches = {
        "main": (_source(tmp_path, "users", users_src), "7" * 40)
    }

    result = CliRunner().invoke(cli,
        [
            "ingest", "https://h/users", "--space-id", "users",
            "--hyperspace", "shop", "--no-embeddings",
        ],
    )

    assert result.exit_code == 0, result.output
    assert not _edges(storage, "orders")[0].pending, ("the sibling's pending edge survived the arrival of its target - that is "
        "the window this trigger removes"
    )

def test_re_ingesting_an_existing_member_resolves_a_siblings_pending_edge(s3, branch_connector, tmp_path: Path, storage: S3Storage
):
    """The event is published on **every** completed ingest.

    "A completed ingest publishes an `ingestion-completed` event to each hyperspace
    the space belongs to", and this is the case it exists for:
    "the latter is what resolves a pending edge whose target arrived after the
    caller's last ingest". Here `users` is *already* a member, so nothing about
    membership changes - only its content does. Publishing only for newly gained
    memberships would leave `orders` pending forever, since the read path
    never repairs an edge.

    This is the ``pending`` half of the ingestion-completed scope; the test below
    is the ``target lies in the ingested space`` half, which is the one the earlier
    draft of this branch did not have.
    """
    _plant_space(storage, "orders",
        calls=[_client_call("orders", "orders.svc.check", "http://users/api/check")],
    )
    # Both are members from the start, and `users` serves nothing yet.
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders", "users"])
    )
    _plant_space(storage, "users")
    _reconcile_space(storage, "orders")
    assert _edges(storage, "orders")[0].pending, "no route to match yet"

    # `users` is re-ingested and now serves the route `orders` was looking for.
    users_src = ("from flask import Flask\n\n"
        "app = Flask(__name__)\n\n\n"
        "@app.route('/api/check', methods=['GET'])\n"
        "def check():\n"
        "    return 'ok'\n"
    )
    branch_connector.branches = {
        "main": (_source(tmp_path, "users", users_src), "7" * 40)
    }

    result = CliRunner().invoke(cli, ["ingest", "https://h/users", "--space-id", "users",
              "--hyperspace", "shop", "--no-embeddings"]
    )

    assert result.exit_code == 0, result.output
    assert not _edges(storage, "orders")[0].pending, ("a re-ingest of an already-joined member published no event, so the "
        "sibling's pending edge stayed pending - and nothing else can resolve it"
    )


def test_a_route_removed_by_a_re_ingest_un_resolves_the_caller_s_edge(s3, branch_connector, tmp_path: Path, storage: S3Storage
):
    """The second half of the ingestion-completed scope.

    "On ``ingestion-completed`` it re-resolves its **pending** edges **and** any edge
    whose **target lies in the ingested space** - the first can now resolve, the
    second can now break, since a removed or renamed route leaves a resolved edge
    pointing at a component that no longer exists."

    This is the discriminating direction, and the one a pending-only scope gets
    wrong: `orders` holds a **resolved**, non-pending edge, so a scope that
    re-examined only pending edges would decline and leave the edge asserting a
    route that no longer answers - which is worse than a pending edge, because it
    looks resolved. Nothing else can catch it: the read path never repairs an
    edge, and `users` may not write `orders`' shard.
    """
    _plant_space(storage, "orders",
        calls=[_client_call("orders", "orders.svc.check", "http://users/api/check")],
    )
    _plant_space(storage, "users",
        routes=[_route_node("users", "users.api.check", "/api/check")],
    )
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders", "users"])
    )
    _reconcile_space(storage, "orders")
    resolved = _edges(storage, "orders")[0]
    assert not resolved.pending and resolved.to_id is not None, ("the premise failed: the edge must start out resolved for this to test "
        "anything about a resolved edge breaking"
    )
    target_before = resolved.to_id
    assert target_before.startswith("users::")

    # `users` is re-ingested and no longer serves `/api/check`; it serves something
    # else, so it is a live space with a real graph rather than an empty one.
    users_v2 = ("from flask import Flask\n\n"
        "app = Flask(__name__)\n\n\n"
        "@app.route('/api/other', methods=['GET'])\n"
        "def other():\n"
        "    return 'ok'\n"
    )
    branch_connector.branches = {
        "main": (_source(tmp_path, "users", users_v2), "7" * 40)
    }

    result = CliRunner().invoke(cli, ["ingest", "https://h/users", "--space-id", "users",
              "--hyperspace", "shop", "--no-embeddings"]
    )

    assert result.exit_code == 0, result.output
    after = _edges(storage, "orders")
    assert len(after) == 1, "the call site is still in orders' source, so the edge stays"
    assert after[0].to_id is None and after[0].pending, (f"orders still claims {after[0].to_id!r} after the route was removed: the "
        "ingestion-completed scope re-examined only pending edges, so a resolved "
        "edge calcified against a component that no longer exists"
    )


# =========================================================================
# 5. the cascade guard (reconciliation does not cascade)
# =========================================================================


def test_a_reconcile_pass_publishes_no_event(s3, storage: S3Storage, monkeypatch):
    """Reconciliation does not cascade."

    "A member resolves against the route and component nodes of the spaces it
    references, which change only on ingest - never against another member's edge
    shard. One member's reconcile therefore cannot invalidate another's, and a
    reconcile publishes no event: only ingest completions and membership changes
    do."

    This is the highest-value assertion in the item: a regression here does not
    return a wrong answer, it never returns at all - every pass would enqueue the
    next one. The control below shows the assertion discriminates.
    """
    # Spied *before* anything links, and that ordering is deliberate: a cascading
    # `_reconcile_space` recurses through the publisher, so leaving the real one in
    # place during setup would hang the test instead of failing it. Every path
    # production code has to publish an event is stubbed here, so a pass that
    # reaches any of them is caught even if the queue below never sees the event.
    reached: List[str] = []
    for name in ("_publish_events", "_publish_ingest_completion", "_reconcile_membership_change"
    ):
        monkeypatch.setattr(cli_module, name,
            lambda *a, _n=name, **k: reached.append(_n) or [],
        )

    _plant_space(storage, "orders", calls=[_client_call("orders", "orders.svc.check",
                                                      "http://users/api/check")])
    _plant_space(storage, "users", routes=[_route_node("users", "users.api.check",
                                                       "/api/check")])
    # `orders` links while `users` is out of scope, so its edge is pending; then
    # `users` joins. Publishing the ask by hand is the point of this test - it is
    # about what the *pass* does, not about which command raised the ask.
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders"]))
    _reconcile_space(storage, "orders")
    assert _edges(storage, "orders")[0].pending
    assert reached == [], f"linking one space published an event via {reached}"
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["orders", "users"])
    )

    queue = cli_module._reconcile_queue(storage)
    queue.publish(ingestion_completed_event("shop", "users"))
    before = queue.published_count
    assert before == 1

    passes = queue.process_all(timeout=10)

    published_by_the_pass = queue.published_count - before
    assert published_by_the_pass == 0, (f"the pass published {published_by_the_pass} event(s): reconciliation "
        "cascades, and every pass enqueues the next one forever"
    )
    assert queue.pass_count == 1, (f"{queue.pass_count} passes for one event - it did not settle in one round"
    )
    assert reached == [], f"a reconcile pass published an event via {reached}"

    # And it did the work, so none of the above passed by doing nothing. `users` is
    # the event's source, so it declines its own completion; `orders` resolves.
    assert len(passes) == 1 and passes[0].registered == ["orders"]
    assert passes[0].declined == ["users"], ("the ingesting space acted on its own ingestion-completed"
    )
    assert not _edges(storage, "orders")[0].pending


def test_the_cascade_guard_discriminates():
    """Control for the test above: a pass that publishes does *not* settle.

    Without this, `pass_count == 1` could be passing because the queue never runs
    a follow-up at all - which would break the mid-pass coalescing requirement
    instead. Here the link job publishes (the regression), bounded so the test
    terminates, and the counters move exactly where the guard reads them.
    """
    rounds = {"n": 0}

    def link(space_id: str) -> None:
        if rounds["n"] < 5:
            rounds["n"] += 1
            queue.publish(ingestion_completed_event("shop", f"round{rounds['n']}"))

    queue = _spy_queue({"shop": ["m1"]}, link=link)
    queue.publish(ingestion_completed_event("shop", "start"))
    queue.process_all(timeout=20)

    assert queue.published_count == 6, "the control did not publish from a pass"
    assert queue.pass_count > 1, ("a publishing pass produced no follow-up, so the guard's pass_count == 1 "
        "would hold even for a cascading implementation"
    )


# =========================================================================
# 6. incremental is valid only where a forward diff exists
# =========================================================================


V1_SRC = ("from flask import Flask\n\n"
    "app = Flask(__name__)\n\n\n"
    "@app.route('/api/one', methods=['GET'])\n"
    "def one():\n"
    "    return 'one'\n"
)

V2_SRC = V1_SRC + ("\n\n@app.route('/api/two', methods=['GET'])\n"
    "def two():\n"
    "    return 'two'\n"
)


class _NoForwardDiffConnector(_BranchConnector):
    """A connector that cannot produce a forward diff from the recorded commit.

    The real shapes this stands in for: a shallow clone whose history cannot be
    deepened, a host compare API that does not know the base, or a base commit
    rewritten out of the branch by a force-push. All of them surface here, at the
    one call that produces the diff.
    """

    name = "stub-no-diff"
    diff_attempts: List[tuple] = []

    def changed_files(self, base_sha: str, head_sha: str, *, prepared=None):
        type(self).diff_attempts.append((base_sha, head_sha))
        raise RuntimeError(f"commit {base_sha[:8]} is not in this clone")


def _component_names(storage: S3Storage, space_id: str) -> List[str]:
    kb = storage.read_knowledge_base(space_id)
    return sorted(c.qualified_name for c in kb.components)


def _route_paths(storage: S3Storage, space_id: str) -> List[str]:
    kb = storage.read_knowledge_base(space_id)
    return sorted(c.qualified_name for c in kb.components if c.type == "route")


def test_an_incremental_run_with_no_forward_diff_is_promoted_to_a_full_build(s3, monkeypatch, tmp_path: Path, storage: S3Storage
):
    """Incremental "is valid only where the connector can produce a
    forward diff from the recorded ``last_commit_sha``, and is otherwise promoted
    to **full**, which is order-independent."

    The result must be a *whole* build, not a mix: a partial component set would
    drop route contracts and lose every cross-repo edge into this space. So the
    promoted run is compared against a genuinely full build of the same tree,
    object for object.
    """
    _NoForwardDiffConnector.branches = {}
    _NoForwardDiffConnector.diff_attempts = []
    monkeypatch.setattr(cli_module, "get_connector",
        lambda repo_url, config: _NoForwardDiffConnector(repo_url, config),
    )
    v1 = _source(tmp_path, "v1", V1_SRC)
    v2 = _source(tmp_path, "v2", V2_SRC)
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop"))

    # A first, ordinary full ingest at v1.
    _NoForwardDiffConnector.branches = {"main": (v1, "a" * 40)}
    first = CliRunner().invoke(cli, ["ingest", "https://h/svc", "--space-id", "svc", "--hyperspace", "shop",
              "--no-embeddings"]
    )
    assert first.exit_code == 0, first.output
    v1_names = _component_names(storage, "svc")
    assert "api.one" in v1_names and "api.two" not in v1_names, v1_names

    # v2 lands, and the recorded commit is no longer reachable for a diff.
    _NoForwardDiffConnector.branches = {"main": (v2, "b" * 40)}
    promoted = CliRunner().invoke(cli,
        ["ingest", "https://h/svc", "--space-id", "svc", "--incremental",
         "--hyperspace", "shop", "--no-embeddings"],
    )

    assert promoted.exit_code == 0, promoted.output
    assert _NoForwardDiffConnector.diff_attempts == [("a" * 40, "b" * 40)], ("the forward diff was never attempted, so nothing was promoted"
    )
    assert "Promoted to full" in promoted.output, ("a promotion that is not reported is indistinguishable from an incremental "
        "run that happened to see no changes"
    )

    # The control: the same tree, built full into a fresh space.
    _NoForwardDiffConnector.branches = {"main": (v2, "b" * 40)}
    control = CliRunner().invoke(cli, ["ingest", "https://h/svc-full", "--space-id", "svc-full",
              "--hyperspace", "shop", "--no-embeddings"]
    )
    assert control.exit_code == 0, control.output

    promoted_names = _component_names(storage, "svc")
    assert promoted_names == _component_names(storage, "svc-full"), ("the promoted run left a partial mix: its graph does not match a full "
        "build of the same commit"
    )
    assert "api.two" in promoted_names, ("the component added in v2 is missing, so the run reused the v1 graph"
    )
    assert storage.read_status("svc").last_commit_sha == "b" * 40

    # The route contracts are whole too - they are the nodes a sibling resolves
    # against, so a partial set would lose every cross-repo edge into this space.
    promoted_routes = _route_paths(storage, "svc")
    assert promoted_routes == _route_paths(storage, "svc-full"), ("the promoted run published a partial set of route contracts"
    )
    assert len(promoted_routes) == 2


def test_a_reachable_diff_base_still_takes_the_incremental_path(s3, branch_connector, monkeypatch, tmp_path: Path, storage: S3Storage
):
    """The other side of the promotion: it must not swallow the incremental path.

    A promotion that fired unconditionally would satisfy every assertion above
    while making `--incremental` a synonym for `--full`, which is the cost the
    design's "only where" is guarding.
    """
    seen: List[tuple] = []

    def changed_files(self, base_sha, head_sha, *, prepared=None):
        seen.append((base_sha, head_sha))
        return []

    monkeypatch.setattr(_BranchConnector, "changed_files", changed_files, raising=False)
    v1 = _source(tmp_path, "inc1", V1_SRC)
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop"))

    branch_connector.branches = {"main": (v1, "a" * 40)}
    first = CliRunner().invoke(cli, ["ingest", "https://h/inc", "--space-id", "inc", "--hyperspace", "shop",
              "--no-embeddings"]
    )
    assert first.exit_code == 0, first.output

    branch_connector.branches = {"main": (v1, "b" * 40)}
    second = CliRunner().invoke(cli,
        ["ingest", "https://h/inc", "--space-id", "inc", "--incremental",
         "--hyperspace", "shop", "--no-embeddings"],
    )

    assert second.exit_code == 0, second.output
    assert seen == [("a" * 40, "b" * 40)]
    assert "Promoted to full" not in second.output, ("a diff the connector *could* produce was discarded and the run promoted "
        "anyway"
    )
    assert "0 changed file(s)" in second.output


def test_incremental_alone_still_early_returns_at_an_unchanged_head(s3, branch_connector, tmp_path: Path, storage: S3Storage
):
    """The freshness gate is what makes a redelivered trigger free; --force is opt-in.

    Asserted separately from the --force case below so that widening the gate cannot
    quietly turn every incremental run into a full rebuild.
    """
    v1 = _source(tmp_path, "fresh1", V1_SRC)
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop"))
    branch_connector.branches = {"main": (v1, "a" * 40)}
    args = ["ingest", "https://h/fresh", "--space-id", "fresh", "--hyperspace", "shop",
            "--no-embeddings"]

    assert CliRunner().invoke(cli, args).exit_code == 0

    # The tree moves under an unchanged commit - so a re-parse would be visible.
    branch_connector.branches = {"main": (_source(tmp_path, "fresh2", V2_SRC), "a" * 40)}
    s3.writes.clear()
    again = CliRunner().invoke(cli, args + ["--incremental"])

    assert again.exit_code == 0, again.output
    assert "Up to date" in again.output
    assert s3.writes == [], "an up-to-date incremental run rewrote objects"
    assert "api.two" not in _component_names(storage, "fresh")


def test_incremental_force_reparses_at_an_unchanged_head(s3, branch_connector, monkeypatch, tmp_path: Path, storage: S3Storage
):
    """--force means re-ingest, at both gates or at neither.

    The dedup gate advertises "Use --force to re-ingest anyway" while the freshness
    gate above it returned first and never read the flag, so the advertised escape
    did not exist on an incremental run. Re-parsing in full is what makes it useful:
    the same commit yields a different graph whenever the exclude set or an
    extractor changed, and the diff the connector would compute is empty.
    """
    seen: List[tuple] = []
    monkeypatch.setattr(_BranchConnector, "changed_files",
        lambda self, base_sha, head_sha, *, prepared=None: seen.append((base_sha, head_sha)) or [],
        raising=False,
    )
    v1 = _source(tmp_path, "forced1", V1_SRC)
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop"))
    branch_connector.branches = {"main": (v1, "a" * 40)}
    args = ["ingest", "https://h/forced", "--space-id", "forced", "--hyperspace", "shop",
            "--no-embeddings"]

    assert CliRunner().invoke(cli, args).exit_code == 0
    assert "api.two" not in _component_names(storage, "forced")

    branch_connector.branches = {"main": (_source(tmp_path, "forced2", V2_SRC), "a" * 40)}
    forced = CliRunner().invoke(cli, args + ["--incremental", "--force"])

    assert forced.exit_code == 0, forced.output
    assert "Up to date" not in forced.output, "--force did not bypass the freshness gate"
    assert "Already ingested" not in forced.output, "--force did not bypass the dedup gate"
    assert seen == [], "a forced run took the incremental path; its diff base is its own commit"
    assert "api.two" in _component_names(storage, "forced"), (
        "the forced run reused the stored graph instead of re-parsing the tree"
    )
    # A full re-parse of one commit must land the same graph as a full build of it.
    branch_connector.branches = {"main": (_source(tmp_path, "ctl", V2_SRC), "c" * 40)}
    assert CliRunner().invoke(cli,
        ["ingest", "https://h/ctl", "--space-id", "ctl", "--hyperspace", "shop", "--no-embeddings"],
    ).exit_code == 0
    assert _component_names(storage, "forced") == _component_names(storage, "ctl")


# =========================================================================
# 7. transport (the technology is out of scope)
# =========================================================================


def test_the_reconcile_queue_is_one_implementation_of_the_transport_interface():
    """The concrete transport is deliberately not part of the design.

    So the publish side is an interface with a single method and the in-process
    queue is its default, exactly as the ingest half is an in-process stand-in for
    an SQS FIFO. A hosted fan-out substitutes here without a caller changing,
    which is what keeps the two-key topology a design decision and the transport
    an implementation one.
    """
    assert issubclass(ReconcileQueue, EventTransport)
    assert EventTransport.publish.__isabstractmethod__

    # A caller only ever needs `publish` / `publish_all`, so a substitute needs
    # nothing else - here one that batches events for a real queue elsewhere.
    forwarded: List[HyperspaceEvent] = []

    class _Forwarding(EventTransport):
        def publish(self, event: HyperspaceEvent):
            forwarded.append(event)
            return Registration(event, True)

    _Forwarding().publish_all([ingestion_completed_event("shop", "orders")])

    assert [(e.name, e.hyperspace_id, e.source) for e in forwarded] == [
        (INGESTION_COMPLETED, "shop", "orders")
    ]


def test_a_pass_declines_a_member_whose_edges_point_at_untouched_spaces(s3, storage: S3Storage
):
    """The tight half of the ingestion-completed scope, through real storage.

    `scope_for_member` / `registers_for_scope` are pure and pinned above, but the
    adapter that reads the shard is where "everyone registers" would creep back in,
    so a sloppy default there would make an ingest into a 150-member hyperspace 150
    link passes again while every pure test still passed.

    `billing` holds one resolved edge, into `users`. When the space that ingested is
    `payments`, nothing about `billing`'s resolution can have moved, so it must not
    run - even though it is a member of the hyperspace being reconciled. The
    membership-changed control below is the paired arm: the same three members, the
    same shards, and `billing` *does* run, because that event puts all of its edges
    in scope. Without the control, a scope stuck at "nothing" would pass this test.
    """
    _plant_space(storage, "users", routes=[_route_node("users", "users.api.check",
                                                       "/api/check")])
    _plant_space(storage, "payments", routes=[_route_node("payments", "payments.api.pay",
                                                          "/api/pay")])
    _plant_space(storage, "billing", calls=[_client_call("billing", "billing.svc.check",
                                                      "http://users/api/check")])
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop",
                   space_ids=["users", "payments", "billing"])
    )
    # Everyone links once, so every member has a shard and the no-shard arm of the
    # adapter is out of the picture for what follows.
    for space_id in ("users", "payments", "billing"):
        _reconcile_space(storage, space_id)
    assert not _edges(storage, "billing")[0].pending

    queue = cli_module._reconcile_queue(storage)
    queue.publish(ingestion_completed_event("shop", "payments"))
    passes = queue.process_all(timeout=10)

    assert len(passes) == 1
    assert passes[0].registered == [], (f"{passes[0].registered} registered for an ingest of `payments`: no member "
        "holds a pending edge or an edge into it, so the pass had nothing to do"
    )
    assert sorted(passes[0].declined) == ["billing", "payments", "users"]

    # Control: the same shards, a membership-changed, and `billing` is in scope.
    membership = cli_module._reconcile_queue(storage)
    membership.publish(membership_changed_event("shop"))
    changed_passes = membership.process_all(timeout=10)

    assert changed_passes[0].registered == ["billing"], (f"{changed_passes[0].registered} registered for a membership change: a "
        "membership-changed puts ALL of a member's edges in scope, so billing's "
        "resolved edge into users must be re-examined"
    )
    # users and payments hold empty shards - they assert no outbound call at all.
    assert sorted(changed_passes[0].declined) == ["payments", "users"]


def test_a_links_only_doc_space_registers_for_a_pending_scope(s3, storage: S3Storage):
    """A doc space whose references blocks hold ONLY `links` must register for a
    pending-scoped pass - otherwise a REFERENCES_REMOTE edge pointing at a
    sibling would never heal once the sibling arrives.
    """
    from lorekeeper.models.schema import Hyperspace, KnowledgeBase

    # Plant a minimal "docs" KB so read_declarations returns kind="docs".
    storage.write_knowledge_base(KnowledgeBase(space_id="wiki-docs",
        repo_url="https://wiki.example.com",
        commit_sha="a" * 40,
        service_name=None,
        kind="docs",
        components=[],
        call_graph={},
    ))
    storage.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["wiki-docs"]))
    # Write a source.json with ONLY `links` in the references block (no candidates,
    # endpoints, symbols, or tokens) - this is the links-only case that previously
    # fell through the predicate.
    storage.write_source("wiki-docs", {
        "resolved": {"99": 1},
        "references": {
            "99": {
                "tokens": [],
                "candidates": [],
                "endpoints": [],
                "symbols": [],
                "jira_keys": [],
                "links": [{"href": "/wiki/pages/42", "page_id": "42"}],
            }
        },
        "tombstones": [],
    })
    # No shard written, so shard arm returns False; only the references-block arm
    # can make this space register for a pending scope.
    from lorekeeper.orchestration.triggers import ReExamineScope
    registers = cli_module._registers_for_pass(storage, "wiki-docs",
        ReExamineScope(pending=True, everything=False),
    )
    assert registers, (
        "a links-only doc space must register for a pending scope so "
        "its REFERENCES_REMOTE edges can be resolved when a sibling arrives"
    )


# --- symbol coupling is independent of ingest order ------------------------


#: A provider and two consumers of one symbol. Each consumer also imports a
#: platform symbol, which no ingest order can ever resolve.
_SYMBOL_PROVIDER = ("lib-common", ["com.acme.util"], "src/main/java/com/acme/util/Response.java", b"""
package com.acme.util;

public class Response {
    public int status() { return 200; }
}
""")

_SYMBOL_CONSUMERS = [
    ("orders", ["order.service"], "src/main/java/order/service/OrderService.java", b"""
package order.service;

import com.acme.util.Response;
import java.util.List;

public class OrderService {
    public Response place() { return null; }
}
"""),
    ("billing", ["billing.service"], "src/main/java/billing/service/BillingService.java", b"""
package billing.service;

import com.acme.util.Response;
import java.util.List;

public class BillingService {
    public Response charge() { return null; }
}
"""),
]

_PROVIDED_SYMBOL = "com.acme.util.Response"
_PLATFORM_SYMBOL = "java.util.List"
_HYPERSPACE = "estate"


def _ingest_symbol_space(storage: S3Storage, space: tuple) -> None:
    """One space's ingest, in the order the pipeline writes it.

    Graph, then membership, then the link, then the marker, then the completion
    event - so a member never re-links against a half-written sibling, and the
    reconcile a completion causes is part of the ingest rather than a later repair.
    """
    from lorekeeper.cross_repo.symbol_linker import imports_from_edges
    from lorekeeper.ingestion.languages import get_extractor
    from lorekeeper.models.schema import IngestionStatus, KnowledgeBase

    space_id, namespaces, rel_path, source = space
    extracted = get_extractor("java").extract_all(rel_path, space_id, source)

    storage.write_knowledge_base(KnowledgeBase(space_id=space_id,
            repo_url=f"https://h/{space_id}",
            commit_sha="9" * 40,
            service_name=space_id,
            package_namespaces=namespaces,
            components=extracted.components,
            call_graph={},
        )
    )

    record = storage.read_hyperspace(_HYPERSPACE)
    members = list(record.space_ids) if record else []
    storage.write_hyperspace(Hyperspace(id=_HYPERSPACE, name="Estate", space_ids=members + [space_id])
    )

    cli_module._link_for_space(storage,
        space_id,
        client_calls=[],
        symbol_imports=imports_from_edges(space_id, extracted.edges, extracted.components),
    )
    storage.write_status(IngestionStatus(space_id=space_id,
            repo_url=f"https://h/{space_id}",
            last_commit_sha="9" * 40,
            status="completed",
        )
    )
    cli_module._publish_ingest_completion(storage, space_id, workers=1)


def _symbol_edges(storage: S3Storage, space_id: str) -> List[CrossRepoEdge]:
    from lorekeeper.cross_repo.symbol_linker import SYMBOL_EDGE_TYPE

    return [e for e in _edges(storage, space_id) if e.edge_type == SYMBOL_EDGE_TYPE]


def _resolved_symbol_targets(storage: S3Storage) -> Dict[str, List[str]]:
    """Per consumer, the provider components its resolved symbol edges name."""
    return {
        space_id: sorted(e.to_id for e in _symbol_edges(storage, space_id) if not e.pending)
        for space_id in sorted(storage.list_spaces())
    }


def test_a_provider_ingested_last_still_resolves_its_consumers_symbol_edges(s3, storage: S3Storage, monkeypatch
):
    """The invariant the dropped pending edge violated: order must not change the graph.

    Both consumers are ingested while the provider does not exist, so neither can
    resolve ``com.acme.util.Response`` at its own ingest. The provider arriving
    last publishes one ``ingestion-completed``, and that - not a re-ingest of the
    consumers - is what must resolve their edges. An unresolved import that left no
    record is unrecoverable here: there is nothing in the shard to retry, and the
    read path is forbidden from repairing it.

    Guarded by counting ingests: a consumer is ingested exactly once, so a pass
    that "resolved" the edges by re-running an ingest would fail.
    """
    ingested: List[str] = []
    original = cli_module._link_for_space

    def counting_link(storage_arg, space_id, **kwargs):
        # An ingest hands the linker its freshly parsed imports; a reconcile passes
        # none and reads the shard. Only the former is an ingest.
        if kwargs.get("symbol_imports") is not None:
            ingested.append(space_id)
        return original(storage_arg, space_id, **kwargs)

    monkeypatch.setattr(cli_module, "_link_for_space", counting_link)

    for consumer in _SYMBOL_CONSUMERS:
        _ingest_symbol_space(storage, consumer)

    # Before the provider exists the import is pending, not absent - that record is
    # the whole mechanism, and dropping it is the defect this test pins.
    for consumer_id in ("orders", "billing"):
        pending = [e for e in _symbol_edges(storage, consumer_id) if e.pending]
        assert _PROVIDED_SYMBOL in {e.match.qualified_name for e in pending}, (f"{consumer_id} kept no record of importing {_PROVIDED_SYMBOL}, so no "
            "reconcile can ever resolve it"
        )

    _ingest_symbol_space(storage, _SYMBOL_PROVIDER)

    provider_component = f"lib-common::{_PROVIDED_SYMBOL}"
    assert _resolved_symbol_targets(storage) == {
        "billing": [provider_component],
        "lib-common": [],
        "orders": [provider_component],
    }
    assert sorted(ingested) == ["billing", "lib-common", "orders"], (f"{ingested}: each space was ingested once, so the consumers' edges were "
        "resolved by the reconcile the provider's completion triggered"
    )
    # The platform symbol stays pending in every order - it has no provider to find.
    for consumer_id in ("orders", "billing"):
        assert [e.match.qualified_name for e in _symbol_edges(storage, consumer_id) if e.pending
        ] == [_PLATFORM_SYMBOL]


@pytest.mark.parametrize("order", [
        ("lib-common", "orders", "billing"),
        ("orders", "billing", "lib-common"),
        ("orders", "lib-common", "billing"),
        ("billing", "lib-common", "orders"),
    ],
)
def test_symbol_edges_reach_the_same_total_in_every_ingest_order(s3, storage: S3Storage, order: tuple
):
    """The same estate, four ingest orders, one graph.

    Provider first, provider last, and provider in the middle - the last of which
    is the case a fix that only handles "provider last" would still get wrong, since
    ``billing`` links after the provider exists while ``orders`` linked before it.
    """
    by_id = {space[0]: space for space in (_SYMBOL_PROVIDER, *_SYMBOL_CONSUMERS)}
    for space_id in order:
        _ingest_symbol_space(storage, by_id[space_id])

    provider_component = f"lib-common::{_PROVIDED_SYMBOL}"
    assert _resolved_symbol_targets(storage) == {
        "billing": [provider_component],
        "lib-common": [],
        "orders": [provider_component],
    }


# --- an honest drain and one link step per space -----------------------------


def test_a_reconcile_stopped_at_its_deadline_says_so_and_names_the_space():
    """A partial drain is an error, so it must be distinguishable.

    ``slow`` is still linking when the deadline passes: ``process_all`` returns
    within its stop grace, ``drained`` is False, and ``slow`` is named rather
    than left to die with a daemon thread.
    """
    release = threading.Event()

    def link(space_id: str) -> None:
        if space_id == "slow":
            release.wait(timeout=5)

    queue = ReconcileQueue(members_of=lambda hid: ["fast", "slow"],
        registers=lambda space_id, scope: True,
        link=link,
        workers=2,
        stop_grace=0.2,
    )
    queue.publish(ingestion_completed_event("shop", "trigger"))
    started = time.monotonic()
    try:
        queue.process_all(timeout=0.3)
    finally:
        release.set()

    assert time.monotonic() - started < 3, "process_all did not stop at its deadline"
    drain = queue.last_drain
    assert drain.drained is False
    assert "slow" in drain.unfinished_spaces
    assert "fast" not in drain.unfinished_spaces, "a finished link job was reported as unfinished"
    assert drain.unfinished_hyperspaces == ("shop",)


def test_a_deadline_names_the_spaces_of_events_never_claimed():
    """Events still pending at the deadline were offered to nobody, so the
    spaces they name are unfinished too - best effort, from the events alone."""
    release = threading.Event()
    queue = ReconcileQueue(members_of=lambda hid: {"h1": ["busy"]}.get(hid, []),
        registers=lambda space_id, scope: True,
        link=lambda space_id: release.wait(timeout=5),
        workers=1,
        stop_grace=0.2,
    )
    queue.publish(ingestion_completed_event("h1", "trigger"))
    queue.publish(membership_changed_event("h2", added=["joiner"]))
    try:
        queue.process_all(timeout=0.3)
    finally:
        release.set()

    drain = queue.last_drain
    assert not drain.drained
    assert set(drain.unfinished_hyperspaces) == {"h1", "h2"}
    assert {"busy", "joiner"} <= set(drain.unfinished_spaces)


def test_a_full_drain_reports_drained_with_nothing_left():
    queue = _spy_queue({"shop": ["m1", "m2"]}, workers=2)
    queue.publish(ingestion_completed_event("shop", "trigger"))
    queue.process_all(timeout=10)
    assert queue.last_drain.drained is True
    assert queue.last_drain.unfinished_hyperspaces == ()
    assert queue.last_drain.unfinished_spaces == ()

    unbounded = _spy_queue({"shop": ["m1"]})
    unbounded.publish(ingestion_completed_event("shop", "trigger"))
    unbounded.process_all()
    assert unbounded.last_drain == DrainResult(drained=True)


def test_an_ingest_queue_stopped_at_its_deadline_names_what_it_left():
    release = threading.Event()

    def handler(request: IngestRequest) -> None:
        if request.space_id == "slow":
            release.wait(timeout=5)

    queue = IngestQueue(handler, workers=1, stop_grace=0.2)
    queue.submit(IngestRequest(space_id="slow", repo_url="https://x/slow"))
    queue.submit(IngestRequest(space_id="later", repo_url="https://x/later"))
    try:
        queue.process_all(timeout=0.3)
    finally:
        release.set()

    assert queue.last_drain.drained is False
    assert set(queue.last_drain.unfinished_spaces) == {"slow", "later"}, ("the in-flight request and the one never claimed must both be named"
    )

    done = IngestQueue(lambda request: None, workers=2)
    done.submit(IngestRequest(space_id="a", repo_url="https://x/a"))
    done.process_all(timeout=10)
    assert done.last_drain.drained and done.last_drain.unfinished_spaces == ()


def test_two_hyperspaces_passes_never_link_one_space_at_once():
    """One link step per space at a time, across passes (the fifth defect).

    Two queues stand in for two ingests' processes-worth of passes over two
    hyperspaces that share member ``a``. Each ``link`` records concurrency: ``a``
    must never exceed 1, while the distinct spaces still overlap - a gate that
    serialized everything would pass the first assertion and fail the second.
    """
    lock = threading.Lock()
    active: Dict[str, int] = {}
    peak: Dict[str, int] = {}
    total = [0, 0]  # current, peak across all spaces

    def link(space_id: str) -> None:
        with lock:
            active[space_id] = active.get(space_id, 0) + 1
            peak[space_id] = max(peak.get(space_id, 0), active[space_id])
            total[0] += 1
            total[1] = max(total[1], total[0])
        time.sleep(0.05)
        with lock:
            active[space_id] -= 1
            total[0] -= 1

    first = _spy_queue({"h1": ["a", "b"]}, link=link, workers=2)
    second = _spy_queue({"h2": ["a", "c"]}, link=link, workers=2)
    passes: List = []
    for _ in range(3):
        first.publish(ingestion_completed_event("h1", "trigger"))
        second.publish(ingestion_completed_event("h2", "trigger"))
        runners = [threading.Thread(target=lambda q=q: passes.extend(q.process_all(timeout=20)))
            for q in (first, second)
        ]
        for runner in runners:
            runner.start()
        for runner in runners:
            runner.join(timeout=30)

    assert first.last_drain.drained and second.last_drain.drained
    assert passes and all(job.ok for p in passes for job in p.jobs)
    assert peak["a"] == 1, f"two link steps for space 'a' overlapped (peak {peak['a']})"
    assert total[1] > 1, "distinct spaces were serialized; the gate must be per space"


def test_the_link_gate_excludes_per_space_and_admits_distinct_spaces():
    gate = SpaceLinkGate()
    order: List[str] = []
    with gate.hold("a"):
        waiter = threading.Thread(target=lambda: (gate.acquire("a"), order.append("a2"), gate.release("a")))
        waiter.start()
        assert gate.acquire("b", timeout=1), "a distinct space waited on 'a'"
        gate.release("b")
        assert not gate.acquire("a", timeout=0.1), "'a' was granted twice"
        time.sleep(0.1)
        order.append("a1-done")
    waiter.join(timeout=5)
    assert order == ["a1-done", "a2"]
