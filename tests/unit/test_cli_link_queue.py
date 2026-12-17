"""The link queue at the CLI: every path honours the four rules the storage and queue gave it.

p1 made the hyperspace record conditionally writable, p2 made the in-process
queue report a stopped drain and hold one link step per space, p3 built the SQS
FIFO transport. None of that reaches an operator until the CLI uses it, so each
test here drives the CLI's own functions or commands over real ``LocalStorage``
(which emulates S3's ``IfMatch``), and the discriminating ones carry a control
that shows the old behaviour failing the same assertion.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Dict, List

import pytest
from click.testing import CliRunner

from lorekeeper import cli as cli_module
from lorekeeper.cli import SiblingReadCache, _record_membership, cli
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.linker import pending_edge
from lorekeeper.cross_repo.route_detector import route_qualified_name
from lorekeeper.models.schema import (Component,
    CrossRepoEdges,
    Hyperspace,
    IngestionStatus,
    KnowledgeBase,
)
from lorekeeper.orchestration.triggers import (LINK_GATE,
    ReconcileQueue,
    membership_changed_event,
)
from lorekeeper.storage.local_storage import LocalStorage
from tests.unit.fake_sqs_fifo import FakeSqsFifo

QUEUE_URL = "https://sqs.us-east-1.amazonaws.com/000000000000/lk-link-steps.fifo"


@pytest.fixture
def local(tmp_path: Path, monkeypatch) -> LocalStorage:
    """LocalStorage that ``lorekeeper.cli`` constructs in place of S3Storage."""
    store = LocalStorage(tmp_path / "store")
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "test-bucket")
    monkeypatch.delenv("LOREKEEPER_RECONCILE_QUEUE_URL", raising=False)
    monkeypatch.setattr(cli_module, "S3Storage", lambda **_kwargs: store)
    return store


def _call(space_id: str, target: str) -> ClientCall:
    return ClientCall(space_id=space_id,
        caller_qualified_name=f"{space_id}.client.call_{target}",
        method="GET",
        url_pattern=f"http://{target}/api/check",
        file_path="src/client.py",
        line=1,
        client_type="requests",
        caller_component_id=f"{space_id}::{space_id}.client",
    )


def _plant(store: LocalStorage, space_id: str, *, calls_to=(), commit: str = "9" * 40) -> None:
    """An ingested space: a KB serving GET /api/check under its own name, status,
    and a shard holding its calls pending."""
    store.write_knowledge_base(KnowledgeBase(space_id=space_id,
        repo_url=f"https://h/{space_id}",
        commit_sha=commit,
        service_name=space_id,
        components=[
            Component(id=f"{space_id}::{space_id}.client",
                name="client",
                type="function",
                qualified_name=f"{space_id}.client",
                file_path="src/client.py",
                start_line=1,
                language="python",
                space_id=space_id,
            ),
            Component(id=f"{space_id}::{route_qualified_name('GET', '/api/check')}",
                name="GET /api/check",
                type="route",
                qualified_name=route_qualified_name("GET", "/api/check"),
                file_path="src/api.py",
                start_line=10,
                language="java",
                space_id=space_id,
                framework="spring",
            ),
        ],
        call_graph={},
    ))
    store.write_status(IngestionStatus(space_id=space_id,
        repo_url=f"https://h/{space_id}",
        last_commit_sha=commit,
        status="completed",
    ))
    store.write_cross_repo_edges(CrossRepoEdges(space_id=space_id,
        edges=[pending_edge(c, c.caller_component_id)
            for c in (_call(space_id, t) for t in calls_to)],
    ))


# --- (a) membership CAS ---------------------------------------------------


def _race_two_ingests(store: LocalStorage) -> None:
    """Both writers read the same version before either writes: the losing schedule."""
    both_read = threading.Barrier(2, timeout=5)
    first_read = threading.local()
    real_read = store.read_hyperspace_versioned

    def read_then_wait(hyperspace_id):
        result = real_read(hyperspace_id)
        if not getattr(first_read, "done", False):
            first_read.done = True
            both_read.wait()
        return result

    store.read_hyperspace_versioned = read_then_wait  # type: ignore[method-assign]
    errors: List[BaseException] = []

    def ingest(space_id: str) -> None:
        try:
            _record_membership(store, "shop", space_id)
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    threads = [threading.Thread(target=ingest, args=(sid,)) for sid in ("cart", "orders")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not errors, errors


def test_two_interleaved_ingests_both_keep_their_membership(local: LocalStorage):
    local.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["users"]))

    _race_two_ingests(local)

    assert sorted(local.read_hyperspace("shop").space_ids) == ["cart", "orders", "users"]


def test_without_the_condition_the_same_schedule_loses_a_member(local: LocalStorage,
    monkeypatch,
):
    """The control: expected_version forced to None is the unconditional write."""
    local.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["users"]))
    real_write = local.write_hyperspace
    monkeypatch.setattr(local, "write_hyperspace",
        lambda record, *, expected_version=None: real_write(record, expected_version=None),
    )

    _race_two_ingests(local)

    members = local.read_hyperspace("shop").space_ids
    assert "users" in members
    assert len(members) == 2, f"{members}: the unconditional write should have lost one"


def test_a_record_deleted_under_the_retry_is_the_no_longer_exists_error(local: LocalStorage):
    """p1: a write to a deleted record conflicts; the re-read then finds nothing."""
    local.write_hyperspace(Hyperspace(id="shop", name="Shop"))
    real_read = local.read_hyperspace_versioned
    reads = []

    def read_then_delete(hyperspace_id):
        result = real_read(hyperspace_id)
        if not reads:
            local.key_path(f"hyperspaces/{hyperspace_id}.json").unlink()
        reads.append(result)
        return result

    local.read_hyperspace_versioned = read_then_delete  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="no longer exists"):
        _record_membership(local, "shop", "cart")
    assert len(reads) == 2, "the loop retried a vanished record instead of stopping"


def test_membership_commands_write_conditionally(local: LocalStorage):
    """add-space / update / move-space all go through the conditional write."""
    local.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["cart"]))
    local.write_hyperspace(Hyperspace(id="basket", name="Basket"))
    versions: List[object] = []
    real_write = local.write_hyperspace

    def recording(record, *, expected_version=None):
        versions.append(expected_version)
        return real_write(record, expected_version=expected_version)

    local.write_hyperspace = recording  # type: ignore[method-assign]
    runner = CliRunner()
    for args in (["hyperspace", "update", "shop", "--name", "Shop 2"],
        ["hyperspace", "add-space", "shop", "orders", "--no-reconcile"],
        ["hyperspace", "move-space", "orders", "--from", "shop", "--to", "basket",
            "--no-reconcile"],
    ):
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, result.output

    assert len(versions) == 4 and all(versions), versions
    assert local.read_hyperspace("shop").space_ids == ["cart"]
    assert local.read_hyperspace("shop").name == "Shop 2"
    assert local.read_hyperspace("basket").space_ids == ["orders"]


# --- (a) hyperspace repair ------------------------------------------------


def _repair_store(store: LocalStorage) -> None:
    _plant(store, "users")
    _plant(store, "orders", calls_to=["users"])   # its ingest died before recording membership
    _plant(store, "stray")                        # a member of another hyperspace now
    status = store.read_status("stray")
    status.stats["cross_repo_link_hyperspace"] = "shop"
    store.write_status(status)
    store.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["users"]))
    store.write_hyperspace(Hyperspace(id="other", name="Other", space_ids=["stray"]))


def test_repair_dry_run_lists_the_orphan_and_writes_nothing(local: LocalStorage):
    _repair_store(local)
    before = local.key_path("hyperspaces/shop.json").read_bytes()

    result = CliRunner().invoke(cli, ["hyperspace", "repair", "shop", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "would record 1 space(s)" in result.output and "orders" in result.output
    assert local.key_path("hyperspaces/shop.json").read_bytes() == before


def test_repair_records_the_orphan_reconciles_and_never_steals(local: LocalStorage,
    monkeypatch,
):
    _repair_store(local)
    published = []
    real_publish = cli_module._publish_events

    def spy(storage, events, **kwargs):
        published.extend(events)
        return real_publish(storage, events, **kwargs)

    monkeypatch.setattr(cli_module, "_publish_events", spy)

    result = CliRunner().invoke(cli, ["hyperspace", "repair", "shop"])

    assert result.exit_code == 0, result.output
    assert local.read_hyperspace("shop").space_ids == ["users", "orders"]
    assert local.read_hyperspace("other").space_ids == ["stray"], "repair moved a member"
    assert "Not moved:" in result.output and "stray" in result.output
    assert [(e.name, e.hyperspace_id, sorted(e.added)) for e in published] == [
        ("membership-changed", "shop", ["orders"])
    ]
    # The reconcile really ran: orders' call into users resolved.
    assert [e.to_id for e in local.read_cross_repo_edges("orders").edges] == [
        f"users::{route_qualified_name('GET', '/api/check')}"
    ]


# --- (b) a partial drain is an error --------------------------------------


def _slow_link(monkeypatch, seconds: float) -> List[str]:
    started: List[str] = []

    def slow(storage, space_id, reads=None):
        started.append(space_id)
        time.sleep(seconds)
        return cli_module.LinkOutcome(hyperspace_id="shop")

    monkeypatch.setattr(cli_module, "_reconcile_space", slow)
    return started


def test_a_reconcile_past_its_timeout_exits_non_zero_and_names_the_space(
    local: LocalStorage, monkeypatch,
):
    _plant(local, "users")
    _plant(local, "orders", calls_to=["users"])
    local.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["users", "orders"]))
    started = _slow_link(monkeypatch, 1.0)
    # A stop joins workers for a grace period first; shorter than the job, so the
    # job is still running when the drain gives up on it.
    monkeypatch.setattr(cli_module, "ReconcileQueue",
        lambda **kwargs: ReconcileQueue(**kwargs, stop_grace=0.1),
    )

    result = CliRunner().invoke(cli, ["hyperspace", "reconcile", "shop", "--timeout", "0.2"])

    assert started == ["orders"]
    assert result.exit_code == 1, result.output
    assert "stopped at its deadline" in result.output
    assert "orders" in result.output.split("stopped at its deadline", 1)[1]


def test_the_unbounded_default_drains(local: LocalStorage, monkeypatch):
    _plant(local, "users")
    _plant(local, "orders", calls_to=["users"])
    local.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["users", "orders"]))
    _slow_link(monkeypatch, 0.5)

    result = CliRunner().invoke(cli, ["hyperspace", "reconcile", "shop"])

    assert result.exit_code == 0, result.output
    assert "stopped at its deadline" not in result.output


def test_trigger_and_sweep_expose_their_timeouts():
    for command in ("trigger", "reconcile"):
        result = CliRunner().invoke(cli, [command, "--help"])
        assert "--timeout" in result.output, command


# --- (c) pass-scoped sibling reads ----------------------------------------


class _Counting:
    """Counts sibling reads per space; everything else passes through."""

    def __init__(self, inner: LocalStorage) -> None:
        self._inner = inner
        self.declarations: Dict[str, int] = {}
        self.kbs: Dict[str, int] = {}
        self._lock = threading.Lock()

    def read_declarations(self, space_id):
        with self._lock:
            self.declarations[space_id] = self.declarations.get(space_id, 0) + 1
        return self._inner.read_declarations(space_id)

    def read_knowledge_base(self, space_id):
        with self._lock:
            self.kbs[space_id] = self.kbs.get(space_id, 0) + 1
        return self._inner.read_knowledge_base(space_id)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_one_pass_reads_each_sibling_once(local: LocalStorage):
    members = [f"s{i}" for i in range(6)]
    for space_id in members:
        # Every member calls every sibling by its declared name, so every sibling's
        # KB is opened by every job - the worst case for the old per-job reads.
        _plant(local, space_id, calls_to=[m for m in members if m != space_id])
    local.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=members))
    counting = _Counting(local)

    passes = cli_module._publish_events(counting, [membership_changed_event("shop")],
        label="test", timeout=None,
    )

    assert sorted(job.space_id for p in passes for job in p.jobs) == members
    assert all(job.ok for p in passes for job in p.jobs)
    assert counting.declarations and max(counting.declarations.values()) == 1, counting.declarations
    assert counting.kbs and max(counting.kbs.values()) == 1, counting.kbs
    # And it still resolved: every call found its sibling.
    for space_id in members:
        assert all(e.to_id for e in local.read_cross_repo_edges(space_id).edges), space_id


def test_without_the_cache_the_same_pass_reads_siblings_per_job(local: LocalStorage):
    """The control: direct reads (reads=None) are the N x (N-1) the cache removes."""
    members = [f"s{i}" for i in range(6)]
    for space_id in members:
        _plant(local, space_id, calls_to=[m for m in members if m != space_id])
    local.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=members))
    counting = _Counting(local)

    for space_id in members:
        cli_module._reconcile_space(counting, space_id)

    assert max(counting.declarations.values()) == len(members)
    assert max(counting.kbs.values()) == len(members) - 1


def test_a_sibling_re_ingested_mid_run_is_read_again(local: LocalStorage):
    _plant(local, "users", commit="1" * 40)
    counting = _Counting(local)
    now = [0.0]
    cache = SiblingReadCache(counting, clock=lambda: now[0])

    first = cache.read_declarations("users")
    cache.read_knowledge_base("users")
    cache.read_declarations("users")
    assert counting.declarations == {"users": 1} and counting.kbs == {"users": 1}

    # The sibling re-ingests: a new commit, a new declared name.
    _plant(local, "users", commit="2" * 40)
    kb = local.read_knowledge_base("users")
    kb.service_name = "users-v2"
    local.write_knowledge_base(kb)
    now[0] += 60  # past the status re-read bound

    second = cache.read_declarations("users")
    cache.read_knowledge_base("users")

    assert counting.declarations == {"users": 2} and counting.kbs == {"users": 2}
    assert first.service_name == "users" and second.service_name == "users-v2"

    # Same commit on the next status read: served from the entry, not re-fetched.
    now[0] += 60
    cache.read_declarations("users")
    assert counting.declarations == {"users": 2}


def test_concurrent_jobs_fetch_one_sibling_once(local: LocalStorage):
    _plant(local, "users")
    gate = threading.Event()
    real = local.read_knowledge_base
    fetched: List[str] = []

    class Slow(_Counting):
        def read_knowledge_base(self, space_id):
            fetched.append(space_id)
            gate.wait(timeout=5)
            return real(space_id)

    cache = SiblingReadCache(Slow(local))
    threads = [threading.Thread(target=cache.read_knowledge_base, args=("users",))
        for _ in range(4)]
    for thread in threads:
        thread.start()
    time.sleep(0.1)
    gate.set()
    for thread in threads:
        thread.join(timeout=5)

    assert fetched == ["users"]


# --- (d) the ingest's own link step, and the queue ------------------------


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "svc"
    repo.mkdir()
    (repo / "api.py").write_text("import requests\n\n"
        "def fetch_user(user_id):\n"
        "    return requests.get('http://users/api/check').json()\n"
    )
    return repo


def _shop_of_three(store: LocalStorage) -> List[str]:
    members = ["m1", "m2", "m3"]
    for space_id in members:
        _plant(store, space_id, calls_to=["svc"])  # pending on the arrival
    store.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=members))
    return members


def _ingest(repo: Path) -> List[str]:
    return ["ingest", str(repo), "--space-id", "svc", "--hyperspace", "shop",
        "--no-embeddings"]


def test_a_queued_ingest_enqueues_one_message_per_member_and_links_only_itself(
    local: LocalStorage, sample_repo: Path, monkeypatch,
):
    members = _shop_of_three(local)
    sqs = FakeSqsFifo()
    sqs.create_queue(QUEUE_URL)
    monkeypatch.setenv("LOREKEEPER_RECONCILE_QUEUE_URL", QUEUE_URL)
    monkeypatch.setattr(cli_module, "_sqs_client", lambda config: sqs)
    linked: List[str] = []
    real_link = cli_module._link_for_space

    def spy(storage, space_id, **kwargs):
        linked.append(space_id)
        return real_link(storage, space_id, **kwargs)

    monkeypatch.setattr(cli_module, "_link_for_space", spy)

    result = CliRunner().invoke(cli, _ingest(sample_repo))

    assert result.exit_code == 0, result.output
    assert linked == ["svc"], f"{linked}: the ingest ran another space's link step"
    assert "Queued 3 link step(s)" in result.output
    messages = sqs.queue(QUEUE_URL).messages
    assert sorted(m.group_id for m in messages) == members
    assert all(json.loads(m.body)["space_id"] == m.group_id for m in messages)
    assert len({m.dedup_id for m in messages}) == 3


def test_an_in_process_ingest_reconciles_its_siblings_without_deadlock(
    local: LocalStorage, sample_repo: Path,
):
    """The queue holds each job's space in LINK_GATE; the job must not take it again."""
    members = _shop_of_three(local)
    outcome = {}

    def run():
        outcome["result"] = CliRunner().invoke(cli, _ingest(sample_repo))

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=60)

    assert not worker.is_alive(), "ingest-triggered reconcile deadlocked on LINK_GATE"
    result = outcome["result"]
    assert result.exit_code == 0, result.output
    assert "Reconciled 3 member(s)" in result.output
    assert sorted(local.read_hyperspace("shop").space_ids) == sorted(members + ["svc"])


def test_the_ingest_link_step_waits_for_its_own_space_and_fails_loudly(
    local: LocalStorage, sample_repo: Path, monkeypatch,
):
    _shop_of_three(local)
    monkeypatch.setattr(cli_module, "INGEST_LINK_TIMEOUT", 0.2)
    assert LINK_GATE.acquire("svc", timeout=1)
    try:
        result = CliRunner().invoke(cli, _ingest(sample_repo))
    finally:
        LINK_GATE.release("svc")

    assert result.exit_code == 1, result.output
    assert "'svc' is still held" in result.output
    status = local.read_status("svc")
    assert status.status == "failed", "a link step that never ran was reported complete"


def test_an_ingest_whose_triggered_pass_stops_exits_non_zero_but_stays_complete(
    local: LocalStorage, sample_repo: Path, monkeypatch,
):
    _shop_of_three(local)
    real_publish = cli_module._publish_events
    monkeypatch.setattr(cli_module, "_publish_events",
        lambda storage, events, **kwargs: real_publish(storage, events,
            **{**kwargs, "timeout": 0.2}),
    )
    _slow_link(monkeypatch, 1.0)

    result = CliRunner().invoke(cli, _ingest(sample_repo))

    assert result.exit_code == 1, result.output
    assert "stopped at its deadline" in result.output
    assert local.read_status("svc").status == "completed"


# --- (d) end to end: N concurrent ingests, both transports ------------------
#
# The real ingest pipeline over local directories, so each run records its
# membership with the conditional write, links itself inside LINK_GATE and
# publishes its completion. Space i serves GET /api/check and calls space i+1's,
# so every edge resolves only if the arrivals are reconciled in the right order.

INGESTS = 6


class _AtomicLocalStorage(LocalStorage):
    """LocalStorage whose writes land whole, the way an S3 PUT does.

    ``LocalStorage._write`` truncates and then writes, so under the threads below
    a reader can see an empty status.json or hyperspace record and fail to parse
    it. That is a property of the local double, not of S3; publishing through a
    rename keeps what is measured here - the link steps - from tripping on it.
    """

    def _write(self, key: str, body: str) -> str:
        path = self.key_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        scratch = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
        scratch.write_text(body)
        scratch.replace(path)
        return key


def _ring_repos(root: Path, count: int = INGESTS) -> Dict[str, Path]:
    repos = {}
    for i in range(count):
        repo = root / f"s{i}"
        repo.mkdir(parents=True)
        (repo / "app.py").write_text("import requests\n"
            "from flask import Flask\n"
            "app = Flask(__name__)\n\n"
            "@app.route('/api/check')\n"
            "def check():\n"
            "    return 'ok'\n\n"
            "def call_next():\n"
            f"    return requests.get('http://s{(i + 1) % count}/api/check').json()\n"
        )
        repos[f"s{i}"] = repo
    return repos


def _shards(store: LocalStorage) -> Dict[str, List[tuple]]:
    """Each space's shard as comparable content: timestamps are not results."""
    out = {}
    for space_id in store.list_spaces():
        shard = store.read_cross_repo_edges(space_id)
        out[space_id] = sorted((e.from_id, e.to_id, e.edge_type, e.match.model_dump_json())
            for e in (shard.edges if shard else [])
        )
    return out


class _LinkSpy:
    """Peak concurrent `_link_for_space` calls per space, across every thread."""

    def __init__(self, monkeypatch) -> None:
        self._lock = threading.Lock()
        self._running: Dict[str, int] = {}
        self.peak: Dict[str, int] = {}
        real = cli_module._link_for_space

        def spy(storage, space_id, *args, **kwargs):
            with self._lock:
                self._running[space_id] = self._running.get(space_id, 0) + 1
                self.peak[space_id] = max(self.peak.get(space_id, 0), self._running[space_id])
            try:
                return real(storage, space_id, *args, **kwargs)
            finally:
                with self._lock:
                    self._running[space_id] -= 1

        monkeypatch.setattr(cli_module, "_link_for_space", spy)


def _serial_reference(tmp_path: Path, repos: Dict[str, Path], monkeypatch) -> Dict[str, List[tuple]]:
    """The same spaces ingested one after another, then one full reconcile."""
    store = _AtomicLocalStorage(tmp_path / "serial")
    monkeypatch.setattr(cli_module, "S3Storage", lambda **_kwargs: store)
    store.write_hyperspace(Hyperspace(id="shop", name="Shop"))
    for space_id, repo in repos.items():
        cli_module._run_ingest(str(repo), space_id=space_id, hyperspace="shop",
            no_embeddings=True,
        )
    result = CliRunner().invoke(cli, ["hyperspace", "reconcile", "shop"])
    assert result.exit_code == 0, result.output
    return _shards(store)


def _ingest_concurrently(repos: Dict[str, Path]) -> List[tuple]:
    """Every ingest released at once; returns the ones that exited non-zero."""
    start = threading.Barrier(len(repos), timeout=10)
    failures: List[tuple] = []

    def run(space_id: str, repo: Path) -> None:
        start.wait()
        try:
            cli_module._run_ingest(str(repo), space_id=space_id, hyperspace="shop",
                no_embeddings=True,
            )
        except SystemExit as exc:
            if exc.code:
                failures.append((space_id, exc.code))

    threads = [threading.Thread(target=run, args=item, daemon=True) for item in repos.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
    assert not any(thread.is_alive() for thread in threads), "an ingest never finished"
    return failures


@pytest.fixture
def ring(tmp_path: Path, monkeypatch):
    """Repos, the serial reference built from them, and a fresh concurrent store."""
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "test-bucket")
    monkeypatch.delenv("LOREKEEPER_RECONCILE_QUEUE_URL", raising=False)
    # One console across threads: the live progress display is not what is tested.
    monkeypatch.setattr(cli_module.console, "quiet", True)
    repos = _ring_repos(tmp_path / "repos")
    serial = _serial_reference(tmp_path, repos, monkeypatch)
    # The reference must itself be the answer, or equality below proves nothing.
    # The branch stores an IMPORTS edge to a package no space in the hyperspace
    # exports as pending (to_id None) - resolve at ingest, never at query time - so the ring's
    # "every edge resolved" holds for its HTTP calls; the pending imports compare as content.
    assert all(
        edges and all(e[1] for e in edges if e[2] == "CALLS_REMOTE") for edges in serial.values()
    ), serial

    store = _AtomicLocalStorage(tmp_path / "concurrent")
    monkeypatch.setattr(cli_module, "S3Storage", lambda **_kwargs: store)
    store.write_hyperspace(Hyperspace(id="shop", name="Shop"))
    return repos, serial, store


def test_concurrent_in_process_ingests_end_with_the_serial_edges(ring, monkeypatch):
    repos, serial, store = ring
    spy = _LinkSpy(monkeypatch)

    failures = _ingest_concurrently(repos)

    assert not failures, failures
    assert sorted(store.read_hyperspace("shop").space_ids) == sorted(repos)
    assert spy.peak and max(spy.peak.values()) == 1, spy.peak
    assert _shards(store) == serial


def test_concurrent_queued_ingests_end_with_the_serial_edges(ring, monkeypatch):
    repos, serial, store = ring
    sqs = FakeSqsFifo()
    sqs.create_queue(QUEUE_URL)
    monkeypatch.setenv("LOREKEEPER_RECONCILE_QUEUE_URL", QUEUE_URL)
    monkeypatch.setattr(cli_module, "_sqs_client", lambda config: sqs)
    spy = _LinkSpy(monkeypatch)
    from lorekeeper.orchestration.sqs_transport import LinkStepConsumer

    ingests_done = threading.Event()
    failed_steps: List[str] = []

    def worker() -> None:
        # One consumer run per receive, as the Lambda runs them: handle the
        # batch, then delete what it acknowledged.
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            records = sqs.receive_message(QueueUrl=QUEUE_URL, MaxNumberOfMessages=10
                ).get("Messages") or []
            if records:
                reads = SiblingReadCache(store)
                consumer = LinkStepConsumer(registers=lambda space_id, scope: cli_module._registers_for_pass(store, space_id, scope, reads),
                    link=lambda space_id: cli_module._reconcile_space(store, space_id, reads),
                )
                result = consumer.handle([{"messageId": r["MessageId"], "body": r["Body"],
                        "attributes": r["Attributes"]} for r in records]
                )
                handles = {r["MessageId"]: r["ReceiptHandle"] for r in records}
                for message_id in result.acknowledged:
                    sqs.delete_message(QueueUrl=QUEUE_URL, ReceiptHandle=handles[message_id])
                failed_steps.extend(job.space_id for job in result.failed)
            elif ingests_done.is_set() and sqs.depth(QUEUE_URL) == 0:
                return
            else:
                ingests_done.wait(0.005)

    workers = [threading.Thread(target=worker, daemon=True) for _ in range(3)]
    for thread in workers:
        thread.start()
    failures = _ingest_concurrently(repos)
    ingests_done.set()
    for thread in workers:
        thread.join(timeout=70)

    assert not any(thread.is_alive() for thread in workers), "the queue never drained"
    assert not failures and not failed_steps, (failures, failed_steps)
    assert sqs.depth(QUEUE_URL) == 0
    assert sorted(store.read_hyperspace("shop").space_ids) == sorted(repos)
    assert spy.peak and max(spy.peak.values()) == 1, spy.peak
    assert _shards(store) == serial


# --- (d) the fifth defect, as data loss -------------------------------------


def _fifth_defect_run(tmp_path: Path, monkeypatch) -> Dict[str, object]:
    """A pass's link step for A reads A's old shard; A's ingest saves a newer one.

    The pass job stalls between its read and its save until either the ingest
    has saved (the ungated schedule) or the ingest is queued behind it in
    LINK_GATE (the gated one), so both schedules are forced, not raced.
    """
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "test-bucket")
    monkeypatch.delenv("LOREKEEPER_RECONCILE_QUEUE_URL", raising=False)
    monkeypatch.setattr(cli_module.console, "quiet", True)

    repo = tmp_path / "a"
    repo.mkdir()
    (repo / "app.py").write_text("import requests\n\n"
        "def call_b():\n"
        "    return requests.get('http://b/api/check').json()\n"
    )
    inner = _AtomicLocalStorage(tmp_path / "store")
    _plant(inner, "b")
    # A as its previous ingest left it: one call, to a path B does not serve.
    _plant(inner, "a")
    old = _call("a", "b")
    old.url_pattern = "http://b/api/old"
    inner.write_cross_repo_edges(CrossRepoEdges(space_id="a",
        edges=[pending_edge(old, old.caller_component_id)],
    ))
    status = inner.read_status("a")
    status.repo_url = str(repo)
    inner.write_status(status)
    inner.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["a", "b"]))

    read_old = threading.Event()
    ingest_saved = threading.Event()
    stalled_reads = []

    class Interleaving:
        def __getattr__(self, name):
            return getattr(inner, name)

        def read_cross_repo_edges(self, space_id):
            shard = inner.read_cross_repo_edges(space_id)
            in_pass_job = "-link" in threading.current_thread().name
            if space_id == "a" and in_pass_job and not stalled_reads:
                stalled_reads.append(space_id)
                read_old.set()
                # Until the ingest has saved, or is waiting on this job's hold.
                while not ingest_saved.is_set() and len(LINK_GATE._queues.get("a", ())) < 2:
                    ingest_saved.wait(0.005)
            return shard

        def write_cross_repo_edges(self, edges):
            key = inner.write_cross_repo_edges(edges)
            if edges.space_id == "a" and "-link" not in threading.current_thread().name:
                ingest_saved.set()
            return key

    store = Interleaving()
    monkeypatch.setattr(cli_module, "S3Storage", lambda **_kwargs: store)

    queue = cli_module._reconcile_queue(store, workers=1)
    queue.publish(membership_changed_event("shop"))
    pass_thread = threading.Thread(target=queue.process_all, daemon=True)
    pass_thread.start()
    assert read_old.wait(10), "the pass never reached A's link step"

    exits: List[object] = []

    def ingest() -> None:
        try:
            cli_module._run_ingest(str(repo), space_id="a", hyperspace="shop",
                no_embeddings=True,
            )
        except SystemExit as exc:
            exits.append(exc.code)

    ingest_thread = threading.Thread(target=ingest, daemon=True)
    ingest_thread.start()
    ingest_thread.join(timeout=30)
    pass_thread.join(timeout=30)
    assert not ingest_thread.is_alive() and not pass_thread.is_alive()
    assert not any(exits), exits
    paths = sorted(  # the shard also holds IMPORTS edges, which have no path
        e.match.path for e in inner.read_cross_repo_edges("a").edges if hasattr(e.match, "path")
    )
    return {"paths": paths, "status": inner.read_status("a").status}


def test_overlapping_link_steps_for_one_space_keep_the_newer_shard(tmp_path, monkeypatch):
    run = _fifth_defect_run(tmp_path, monkeypatch)

    assert run["status"] == "completed"
    assert run["paths"] == ["/api/check"], (f"{run['paths']}: A's shard was overwritten by a link step that read "
        "its calls before the ingest replaced them"
    )


def test_without_the_gate_the_older_link_step_wins(tmp_path, monkeypatch):
    """The control: LINK_GATE as a no-op is the ungated schedule, and it loses data."""
    monkeypatch.setattr(LINK_GATE, "acquire", lambda *args, **kwargs: True)
    monkeypatch.setattr(LINK_GATE, "release", lambda *args, **kwargs: None)

    run = _fifth_defect_run(tmp_path, monkeypatch)

    assert run["status"] == "completed"
    assert run["paths"] == ["/api/old"], run["paths"]


# --- (b) trigger and sweep exit codes ---------------------------------------


def _blocking_ingest_queue(monkeypatch) -> threading.Event:
    """Every ingest request blocks until released; a stop does not wait long for it."""
    release = threading.Event()
    monkeypatch.setattr(cli_module, "_handle_request",
        lambda storage, request, **kwargs: release.wait(10),
    )
    real_queue = cli_module.IngestQueue
    monkeypatch.setattr(cli_module, "IngestQueue",
        lambda handler, **kwargs: real_queue(handler, **kwargs, stop_grace=0.1),
    )
    return release


def test_trigger_past_its_timeout_exits_non_zero_and_names_the_space(local, monkeypatch):
    release = _blocking_ingest_queue(monkeypatch)
    try:
        result = CliRunner().invoke(cli, ["trigger", "https://h/orders", "--space-id", "orders",
            "--commit-sha", "a" * 40, "--timeout", "0.2"])
    finally:
        release.set()

    assert result.exit_code == 1, result.output
    assert "stopped at its deadline" in result.output
    assert "orders" in result.output.split("stopped at its deadline", 1)[1]


def test_the_sweep_past_its_timeout_exits_non_zero_and_names_the_space(local, monkeypatch):
    _plant(local, "orders", commit="1" * 40)

    class MovedTip:
        def __init__(self, *args, **kwargs):
            pass

        def resolve_head(self, ref):
            return "2" * 40

        def cleanup(self):
            pass

    monkeypatch.setattr(cli_module, "get_connector", MovedTip)
    release = _blocking_ingest_queue(monkeypatch)
    try:
        result = CliRunner().invoke(cli, ["reconcile", "--timeout", "0.2"])
    finally:
        release.set()

    assert result.exit_code == 1, result.output
    assert "stopped at its deadline" in result.output
    assert "orders" in result.output.split("stopped at its deadline", 1)[1]
