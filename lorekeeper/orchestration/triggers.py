"""
Ingestion trigger tier and hyperspace reconciliation.

Ingestion is always *asked for*; it never watches. Just as the ``SourceConnector``
normalizes **how a repo is fetched** across hosts, this module normalizes
**how we are told to fetch it** across origins: every origin reduces to one
``IngestRequest``, and nothing downstream knows which origin it came from.

**Two queues, because there are two conflict domains**. An ingest
writes only its own space's objects; a reconcile pass spans every member of
a hyperspace. Keying everything per hyperspace would serialize ingestion - the
expensive half - across members that never conflict.

===================  =================  ==========================  ============
queue                key                enqueued by                 ordering
===================  =================  ==========================  ============
:class:`IngestQueue`   ``space_id``       any origin below            one at a
                                                                     time per
                                                                     space
:class:`ReconcileQueue` ``hyperspace_id`` an ``ingestion-completed``  coalescing;
                                          or ``membership-changed``   one running
                                          event                       + one
                                                                     pending
===================  =================  ==========================  ============

Required of the ingest half, independent of transport:

* **idempotent on** ``space_id:commit_sha`` - a redelivered webhook, a re-run
  pipeline stage and a tip sweep that overlaps a push must not produce duplicate
  work. Two layers give this: :meth:`IngestQueue.submit` folds a request whose key
  is already queued, and the worker's own durable check against ``status.json``
  (``cli._is_duplicate_ingest``) no-ops a commit already stored.
* **exclusion per space is required; strict ordering is not.** Two ingests of one
  space must not interleave, and :class:`IngestQueue` is the only place that
  holds: without it two ingests of one space at different commits interleave
  across that space's objects and leave a mix of commits that never existed
  together. Their *order* is not guaranteed - it cannot be, since independent
  origins (a webhook and a CI step for one push) arrive in arbitrary order
  upstream of any queue. Only incremental depends on order, through its diff
  base, and that is resolved by promoting an incremental run whose
  forward diff the connector cannot produce to **full** (``cli._run_ingest``).
* **accepted asynchronously** - :meth:`IngestQueue.submit` returns an
  :class:`Acceptance` as soon as the request is queued, not when ingestion
  finishes; progress is observable via that space's ``status.json``.
* **authenticated per origin** - a pipeline authenticates as a caller (it runs
  with the operator's credentials and reads its own repo/branch/SHA out of its own
  environment, so there is no payload to forge); a webhook would be verified by
  host signature. Nothing here accepts an unauthenticated request, because nothing
  here listens on a socket.

And of the reconcile half (an ingest publishes the event; a member consumes
it):

* **Reconciliation is not an ingest mode.** ``mode`` is ``full`` or
  ``incremental`` and nothing else. A reconcile has no commit of its own, so
  ``space_id:commit_sha`` cannot identify one, and two membership changes at the
  same commit are two distinct reconciles that must not collapse. It therefore
  travels as a :class:`HyperspaceEvent` on a differently-keyed queue, not as a
  third ``mode`` value on :class:`IngestRequest`.
* **Two events, each naming its** ``source``:
  ``ingestion-completed``, whose source is the space that ingested, and
  ``membership-changed``, whose source is the operator action and therefore never
  a member.
* **Enqueued by an ingest completing or an operator action, never by a clock.**
  An ``ingestion-completed`` is published *after* the causing ingest has written
  its ``status.json``, so no member re-links against a half-written sibling.
* **Fan-out is event-driven: each member registers itself.** It ignores an event
  it is the ``source`` of, and what it re-examines depends on the event -
  :func:`scope_for_member` derives that scope and :func:`registers_for_scope`
  answers it against the member's own shard.
* **A registration arriving mid-pass gets a follow-up pass, not a dedup**, and
  every registration arriving during one run coalesces into that single
  follow-up, so one dirty flag suffices - no counter.
* **One round per event; reconciliation does not cascade.** A pass publishes no
  event: only ingest completions and membership changes do.

**Transport.** The concrete transport technology is deliberately not part of
the design. Both queues here are the smallest in-process thing satisfying the
semantics, and each names the hosted shape it stands in for:
:class:`IngestQueue` is SQS FIFO with ``MessageGroupId = space_id`` and
``MessageDeduplicationId = space_id:commit_sha``; :class:`ReconcileQueue` is a
per-``hyperspace_id`` queue behind :class:`EventTransport`, whose only method is
:meth:`~EventTransport.publish`, so a hosted fan-out (SNS to a queue per
hyperspace) substitutes without touching a caller. What neither in-process queue
provides is durability across a process crash; that is what the *scheduled tip
sweep* origin exists to repair, and it is the design's own safety net for a
dropped trigger from any origin.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import (Callable,
    Deque,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from lorekeeper.ingestion.connectors.base import PushEvent
from lorekeeper.models.schema import CrossRepoEdge

logger = logging.getLogger(__name__)


#: The whole of the ``mode`` field. There is no third value: a reconcile
#: is not an ingest mode (see :class:`HyperspaceEvent`).
INGEST_MODES = ("full", "incremental")

#: Recognized origins. The origin is carried for observability only -
#: every handler below treats all origins identically, which is the point.
ORIGINS = ("pipeline", "schedule", "webhook", "manual")


@dataclass(frozen=True)
class IngestRequest:
    """The one internal request every origin reduces to.

    ``commit_sha`` is the trigger's *assertion* of "current", not a promise: the
    worker still resolves the branch through the connector and dedups on what it
    actually got. An origin that cannot name a SHA (a manual run) leaves it empty,
    which costs only the pre-fetch half of idempotency.
    """

    space_id: str
    repo_url: str = ""
    branch: str = "main"
    commit_sha: str = ""
    mode: str = "incremental"
    origin: str = "manual"

    def __post_init__(self) -> None:
        if not self.space_id:
            raise ValueError("an ingest request must name its space")
        if self.mode not in INGEST_MODES:
            raise ValueError(f"unknown mode {self.mode!r}; expected one of {INGEST_MODES}"
            )
        if self.origin not in ORIGINS:
            raise ValueError(f"unknown origin {self.origin!r}; expected one of {ORIGINS}")
        if not self.repo_url:
            raise ValueError(f"an ingest fetches the repo, so it needs a repo_url "
                f"(space {self.space_id!r})"
            )

    @classmethod
    def for_repo(cls, repo_url: str, **kwargs) -> "IngestRequest":
        """Build a request, deriving ``space_id`` from ``repo_url`` when absent.

        The deriver is imported lazily: it lives next to the ID validation it
        pairs with, and importing the CLI at module scope would make this module
        unimportable from the CLI.
        """
        if not kwargs.get("space_id"):
            from lorekeeper.cli import _derive_space_id

            kwargs["space_id"] = _derive_space_id(repo_url, kwargs.get("branch") or "main"
            )
        return cls(repo_url=repo_url, **kwargs)

    @property
    def dedup_key(self) -> str:
        """``space_id:commit_sha``, the idempotency key for an ingest.

        ``full`` and ``incremental`` at one commit produce the same stored state,
        so they share a key rather than each getting one.
        """
        return f"{self.space_id}:{self.commit_sha or '*'}"

    def describe(self) -> str:
        # " at " rather than "@": a space ID already carries an @branch, and two
        # of them in one string reads as neither.
        at = f" at {self.commit_sha[:8]}" if self.commit_sha else ""
        return f"{self.space_id}{at} ({self.mode}, via {self.origin})"


@dataclass
class Acceptance:
    """What :meth:`IngestQueue.submit` returns - durably queued, or folded."""

    request: IngestRequest
    accepted: bool
    reason: Optional[str] = None

    @property
    def coalesced(self) -> bool:
        return not self.accepted


@dataclass(frozen=True)
class DrainResult:
    """Whether a ``process_all`` drained, and what it left when it did not.

    A deadline that stops the wait is not a drain, and the two used to be
    indistinguishable to a caller: one warning, then the same return value, while
    the daemon workers died with the process mid-reconcile. ``drained`` is the
    distinction; the two tuples name what a caller must report as not done.
    ``unfinished_spaces`` is best effort by construction - a pass stopped before it
    asked every candidate cannot know which of the rest would have registered, so
    it names them all rather than guess.
    """

    drained: bool
    unfinished_hyperspaces: Tuple[str, ...] = ()
    unfinished_spaces: Tuple[str, ...] = ()


#: Once a deadline stops the wait, how long ``process_all`` still joins workers
#: whose current job is mid-flight. Whatever is still running after it is named in
#: :attr:`DrainResult.unfinished_spaces`, never abandoned silently.
STOP_GRACE_SECONDS = 10.0


@dataclass
class Completion:
    """The outcome of one handler run, so a caller can report failures."""

    request: IngestRequest
    ok: bool
    error: Optional[str] = None
    result: object = None


class IngestQueue:
    """Per-space FIFO with a worker pool: the exclusion point for a space's writes.

    Ordering is per ``space_id``, not global: at most one request per space is
    ever in flight, while different spaces run concurrently. That is what raises
    last-write-wins from per-object to per-space without a lock anywhere in
    storage - the mechanism belongs here rather than in the keyspace.

    The queue is agnostic about what a request *does*: ``handler`` is supplied by
    the caller, so this module never imports the pipeline.
    """

    def __init__(self,
        handler: Callable[[IngestRequest], object],
        *,
        workers: int = 4,
        name: str = "lorekeeper-trigger",
        stop_grace: float = STOP_GRACE_SECONDS,
    ) -> None:
        self._handler = handler
        self._worker_count = max(1, workers)
        self._name = name
        self._stop_grace = stop_grace

        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._pending: Dict[str, Deque[IngestRequest]] = {}
        #: space_ids with pending work, in arrival order (fairness across spaces).
        self._ready: Deque[str] = deque()
        self._inflight: Set[str] = set()
        self._queued_keys: Set[str] = set()

        self._completions: List[Completion] = []
        self._coalesced = 0
        self._accepted = 0
        self._threads: List[threading.Thread] = []
        self._draining = False
        #: Set when a deadline stops the wait: no worker claims anything after it.
        self._stopping = False
        self.last_drain = DrainResult(drained=True)

        #: Peak simultaneous handler runs, and the peak per space. The per-space
        #: figure is the exclusion invariant made observable: it must stay 1.
        self._running = 0
        self.peak_concurrency = 0
        self.peak_concurrency_per_space: Dict[str, int] = {}

    # --- submission ------------------------------------------------------

    def submit(self, request: IngestRequest) -> Acceptance:
        """Queue a request and return immediately; acceptance is asynchronous.

        A request whose :attr:`~IngestRequest.dedup_key` is already queued is
        folded into the queued one rather than appended. This is the coalescing
        half of idempotency, and it makes a redelivered trigger free.
        """
        with self._lock:
            if request.dedup_key in self._queued_keys:
                self._coalesced += 1
                logger.debug("Coalesced %s", request.describe())
                return Acceptance(request, False, f"already queued as {request.dedup_key}"
                )

            self._queued_keys.add(request.dedup_key)
            queue = self._pending.setdefault(request.space_id, deque())
            queue.append(request)
            if request.space_id not in self._ready:
                self._ready.append(request.space_id)
            self._accepted += 1
            self._wake.notify_all()
            return Acceptance(request, True)

    def submit_all(self, requests: Iterable[IngestRequest]) -> List[Acceptance]:
        return [self.submit(r) for r in requests]

    # --- draining --------------------------------------------------------

    def process_all(self, timeout: Optional[float] = None) -> List[Completion]:
        """Run every queued request to completion, then stop the workers.

        Requests submitted *while* this is running are picked up too, which is
        what lets a handler enqueue follow-on work. Whether the deadline cut that
        short is in :attr:`last_drain`.
        """
        self._draining = False
        self._stopping = False
        self._threads = [
            threading.Thread(target=self._worker, name=f"{self._name}-{i}", daemon=True)
            for i in range(self._worker_count)
        ]
        for thread in self._threads:
            thread.start()

        deadline = None if timeout is None else time.monotonic() + timeout
        timed_out = False
        with self._lock:
            while self._pending_count() or self._inflight:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    timed_out = True
                    self._stopping = True
                    logger.warning("Ingest queue stopped at its deadline")
                    break
                self._wake.wait(timeout=0.05 if remaining is None else min(0.05, remaining))
            self._draining = True
            self._wake.notify_all()

        _join_bounded(self._threads, None if timed_out else 10.0, self._stop_grace)

        with self._lock:
            unfinished = {sid for sid, q in self._pending.items() if q} | self._inflight
            self.last_drain = DrainResult(drained=not timed_out,
                unfinished_spaces=tuple(sorted(unfinished)),
            )
        return list(self._completions)

    def _pending_count(self) -> int:
        return sum(len(q) for q in self._pending.values())

    # --- worker ----------------------------------------------------------

    def _worker(self) -> None:
        while True:
            request = self._claim()
            if request is None:
                return
            try:
                result = self._handler(request)
                completion = Completion(request, True, result=result)
            except BaseException as exc:  # noqa: BLE001 - a failed run is data
                # ``_run_ingest`` reports errors by exiting, so SystemExit is a
                # normal failure here, not a shutdown request.
                logger.warning("Trigger failed for %s: %s", request.describe(), exc)
                completion = Completion(request, False, error=str(exc) or type(exc).__name__)
            finally:
                self._release(request.space_id)
            with self._lock:
                self._completions.append(completion)
                self._wake.notify_all()

    def _claim(self) -> Optional[IngestRequest]:
        """Take the next request whose space is not already in flight."""
        with self._lock:
            while True:
                if self._stopping:
                    return None  # past the deadline: what is left stays pending
                for space_id in list(self._ready):
                    if space_id in self._inflight:
                        continue  # exclusion per space: wait for the current run
                    queue = self._pending.get(space_id)
                    if not queue:
                        self._ready.remove(space_id)
                        continue
                    request = queue.popleft()
                    if not queue:
                        self._ready.remove(space_id)
                    self._queued_keys.discard(request.dedup_key)
                    self._inflight.add(space_id)
                    self._running += 1
                    self.peak_concurrency = max(self.peak_concurrency, self._running)
                    self.peak_concurrency_per_space[space_id] = max(self.peak_concurrency_per_space.get(space_id, 0), 1
                    )
                    return request
                if self._draining:
                    return None
                self._wake.wait(timeout=0.05)

    def _release(self, space_id: str) -> None:
        with self._lock:
            self._inflight.discard(space_id)
            self._running -= 1
            self._wake.notify_all()

    # --- reporting -------------------------------------------------------

    @property
    def accepted_count(self) -> int:
        return self._accepted

    @property
    def coalesced_count(self) -> int:
        return self._coalesced


# =========================================================================
# reconciliation (the second queue)
# =========================================================================


#: The two hyperspace events. Nothing else is published into a
#: hyperspace, and in particular a reconcile pass publishes neither of them.
INGESTION_COMPLETED = "ingestion-completed"
MEMBERSHIP_CHANGED = "membership-changed"
HYPERSPACE_EVENTS = (INGESTION_COMPLETED, MEMBERSHIP_CHANGED)

#: The ``source`` of a ``membership-changed`` is "the operator
#: action, not a member", which is the whole reason every member acts on that
#: event. The token contains ``':'``, which ``cli._SPACE_ID_FORBIDDEN`` bars from
#: every ``space_id``, so no member can ever compare equal to it - the
#: self-ignore below cannot silence a member by accident.
OPERATOR_SOURCE = "operator:membership-change"


@dataclass(frozen=True)
class HyperspaceEvent:
    """One event published into one hyperspace.

    ============================  ==========================  ====================
    event                         ``source``                   payload
    ============================  ==========================  ====================
    ``ingestion-completed``       the space that ingested      ``hyperspace_id``
    ``membership-changed``        the operator action          ``hyperspace_id``,
                                  (:data:`OPERATOR_SOURCE`)    ``added``,
                                                               ``removed``
    ============================  ==========================  ====================

    Deliberately *not* an :class:`IngestRequest`. A reconcile has no commit of its
    own, fetches nothing, and re-runs the join at whatever commit each member is
    already stored at, so ``space_id:commit_sha`` cannot identify one and a third
    ``mode`` value would only smuggle a differently-keyed unit of work onto a
    queue keyed for ingestion.

    It is an *event*, not an instruction to a named member: the fan-out is
    event-driven ("nothing registers a member; a member registers
    itself"), so the event names only the hyperspace, its source and what moved,
    and each member decides for itself what it must re-examine
    (:func:`scope_for_member`).
    """

    name: str
    hyperspace_id: str
    source: str
    added: FrozenSet[str] = frozenset()
    removed: FrozenSet[str] = frozenset()

    def __post_init__(self) -> None:
        if self.name not in HYPERSPACE_EVENTS:
            raise ValueError(f"unknown event {self.name!r}; expected one of {HYPERSPACE_EVENTS}"
            )
        if not self.hyperspace_id:
            raise ValueError(f"a {self.name} event must name its hyperspace")
        if not self.source:
            raise ValueError(f"a {self.name} event must name its source "
                f"(hyperspace {self.hyperspace_id!r})"
            )
        if self.name == MEMBERSHIP_CHANGED and self.source != OPERATOR_SOURCE:
            # No member is the source of a membership-changed, so
            # every member acts on that one. A member-sourced one would silence
            # exactly the member the change was about.
            raise ValueError(f"a {MEMBERSHIP_CHANGED} is sourced by the operator action, not by "
                f"a member; got {self.source!r}"
            )
        if self.name == INGESTION_COMPLETED:
            if self.source == OPERATOR_SOURCE:
                raise ValueError(f"an {INGESTION_COMPLETED} is sourced by the space that ingested"
                )
            if self.added or self.removed:
                # The payload of this event is `hyperspace_id`
                # alone; an ingest changes no membership.
                raise ValueError(f"an {INGESTION_COMPLETED} carries no membership delta "
                    f"(hyperspace {self.hyperspace_id!r})"
                )

    def describe(self) -> str:
        delta = ""
        if self.added:
            delta += f" +{','.join(sorted(self.added))}"
        if self.removed:
            delta += f" -{','.join(sorted(self.removed))}"
        return f"{self.name} in {self.hyperspace_id} from {self.source}{delta}"

    def scope(self) -> "ReExamineScope":
        """What this event asks a member (that is not its source) to re-examine.

        On ``ingestion-completed`` it re-resolves its **pending**
        edges and any edge whose **target lies in the ingested space** - the first
        can now resolve, the second can now break, since a removed or renamed
        route leaves a resolved edge pointing at a component that no longer
        exists. On ``membership-changed`` it re-resolves **all** of its edges,
        because membership determines the candidate set for every one of them.
        """
        if self.name == MEMBERSHIP_CHANGED:
            return ReExamineScope(everything=True)
        return ReExamineScope(pending=True, into_spaces=frozenset({self.source}))


def ingestion_completed_event(hyperspace_id: str, space_id: str) -> HyperspaceEvent:
    """The event a completed ingest publishes into one hyperspace."""
    return HyperspaceEvent(name=INGESTION_COMPLETED, hyperspace_id=hyperspace_id, source=space_id
    )


def membership_changed_event(hyperspace_id: str,
    *,
    added: Iterable[str] = (),
    removed: Iterable[str] = (),
) -> HyperspaceEvent:
    """The event an operator's membership change publishes into one hyperspace.

    A move publishes to both the old and the new hyperspace, with the
    moved space in the old one's ``removed`` and the new one's ``added`` - which is
    what lets the departed space retract its own shard off the old hyperspace's
    event while joining the new one off the new hyperspace's.
    """
    return HyperspaceEvent(name=MEMBERSHIP_CHANGED,
        hyperspace_id=hyperspace_id,
        source=OPERATOR_SOURCE,
        added=frozenset(added),
        removed=frozenset(removed),
    )


@dataclass
class Registration:
    """What :meth:`EventTransport.publish` returns.

    ``accepted`` is True when the event added something to the pending pass, and
    False when an identical one is already in it - "registrations coalesce per
    hyperspace".
    """

    event: HyperspaceEvent
    accepted: bool
    reason: Optional[str] = None

    @property
    def coalesced(self) -> bool:
        return not self.accepted


@dataclass
class LinkJob:
    """One per-space link job inside a pass.

    These need **no shared lease**: each rewrites only its own
    space's shard, and a shard is written as a whole object, so a concurrent
    reader sees the old or the new shard and never a partial one. The
    single-writer invariant therefore holds by construction, and jobs in a
    pass may run concurrently.
    """

    space_id: str
    ok: bool
    error: Optional[str] = None
    result: object = None


@dataclass
class ReconcilePass:
    """One reconciliation pass over one hyperspace.

    ``events`` is the **set** of events that coalesced into this pass, not the
    latest one. Two reasons it cannot be reduced to the latest:

    * the scope each event asks for differs, and a member must re-examine the
      union - evaluating only the most recent event would drop the edge an earlier
      ``ingestion-completed`` invalidated;
    * the ``source`` self-ignore is *per event*, so a space that sourced one of the
      coalesced events must still act on the others. Folding the sources together
      would silence a member that has real work from a sibling's event.
    """

    hyperspace_id: str
    events: FrozenSet[HyperspaceEvent]
    registered: List[str] = field(default_factory=list)
    declined: List[str] = field(default_factory=list)
    jobs: List[LinkJob] = field(default_factory=list)

    @property
    def failures(self) -> List[LinkJob]:
        return [job for job in self.jobs if not job.ok]


def target_space_of(edge: CrossRepoEdge) -> Optional[str]:
    """The space a resolved edge points into, or None when it is pending.

    Component IDs are globally namespaced ``<space_id>::<qualified_name>``, so the owning space is the prefix - which is why the
    predicate below "is derivable from what the member already stores" and needs
    no side lookup.
    """
    if not edge.to_id:
        return None
    return edge.to_id.split("::", 1)[0]


@dataclass(frozen=True)
class ReExamineScope:
    """What one member must re-examine for one pass.

    Not a boolean, because the scope is **event-dependent**: an
    ``ingestion-completed`` puts only two kinds of edge in scope while a
    ``membership-changed`` puts every edge in scope, and a coalesced pass has to
    carry the union rather than the strongest or the latest.

    * ``pending`` - the member's unresolved edges may now resolve.
    * ``into_spaces`` - edges resolved *into* one of these spaces may now be
      broken, because a removed or renamed route leaves a resolved edge pointing
      at a component that no longer exists.
    * ``everything`` - every edge, resolved or not: membership determines the
      candidate set for all of them.
    """

    everything: bool = False
    pending: bool = False
    into_spaces: FrozenSet[str] = frozenset()

    @property
    def empty(self) -> bool:
        """Nothing is in scope, so this member declines the pass."""
        return not (self.everything or self.pending or self.into_spaces)


def scope_for_member(space_id: str, events: Iterable[HyperspaceEvent]
) -> ReExamineScope:
    """Union the scopes of every event this member is **not** the source of.

    This is where the two consumer-side rules meet, and both fall out of
    the event schema rather than being special cases a consumer must remember:

    * **"A member ignores an event it is the ``source`` of."** The ingesting space
      linked against the final membership moments earlier, so acting on its own
      completion would rewrite an identical shard. There is no exclusion list
      anywhere - the ``source`` field is the whole mechanism, which is also why
      every member acts on a ``membership-changed``: no member is its source.
    * **"What a member re-examines depends on the event."** Each event contributes
      its own scope (:meth:`HyperspaceEvent.scope`) and the member re-examines the
      union, so a pass that coalesced an ingest completion and a membership change
      re-examines everything, while a pass of two ingest completions re-examines
      pending edges plus edges into either ingested space.
    """
    everything = False
    pending = False
    into: Set[str] = set()
    for event in events:
        if event.source == space_id:
            continue
        scope = event.scope()
        everything = everything or scope.everything
        pending = pending or scope.pending
        into.update(scope.into_spaces)
    return ReExamineScope(everything=everything, pending=pending, into_spaces=frozenset(into)
    )


def registers_for_scope(edges: Iterable[CrossRepoEdge], scope: ReExamineScope
) -> bool:
    """Answer a member's scope against its own shard.

    "A member with nothing in scope declines." An empty shard asserts "linked, no
    outbound call", and re-running the join over it can only reproduce that.

    Everything read here is the member's own shard: registration needs no new
    artifact and no read of anyone else's objects.
    """
    if scope.empty:
        return False
    if scope.everything:
        return any(True for _ in edges)
    for edge in edges:
        if scope.pending and edge.to_id is None:
            return True
        if target_space_of(edge) in scope.into_spaces:
            return True
    return False


def _join_bounded(threads: Sequence[threading.Thread],
    per_thread: Optional[float],
    grace: float,
) -> None:
    """Join workers: each within ``per_thread`` on a drain, all within ``grace`` on a stop.

    After a deadline the grace is one budget across every worker, not one each, so
    a stopped drain returns in bounded time however many workers are mid-job.
    """
    if per_thread is not None:
        for thread in threads:
            thread.join(timeout=per_thread)
        return
    until = time.monotonic() + grace
    for thread in threads:
        thread.join(timeout=max(0.0, until - time.monotonic()))


class SpaceLinkGate:
    """One link step per space at a time, from read to save, across every pass.

    A link step reads its space's edge shard, resolves it and rewrites it whole, so
    two for one space may overlap and let the later save carry results from the
    earlier one's older reads. The per-hyperspace
    exclusion of :class:`ReconcileQueue` does not cover it: a space's own ingest and
    a pass another ingest started, or passes of two hyperspaces, both reach the same
    space. So the exclusion is per ``space_id`` and process-wide
    (:data:`LINK_GATE`), and distinct spaces never wait on each other - the
    in-process counterpart of an SQS FIFO ``MessageGroupId = space_id``.

    Waiters are served in arrival order per space. Not reentrant: a holder that
    asks again for its own space waits for itself.
    """

    def __init__(self) -> None:
        self._cv = threading.Condition()
        #: space_id -> waiters in arrival order; the head holds the space.
        self._queues: Dict[str, Deque[object]] = {}

    def acquire(self,
        space_id: str,
        *,
        timeout: Optional[float] = None,
        cancelled: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Block until ``space_id`` is this caller's; False on timeout or cancel.

        ``cancelled`` is polled while waiting, so a drain stopped at its deadline
        does not leave a job queued behind a long link step.
        """
        token = object()
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cv:
            queue = self._queues.setdefault(space_id, deque())
            queue.append(token)
            while queue[0] is not token:
                remaining = None if deadline is None else deadline - time.monotonic()
                if (remaining is not None and remaining <= 0) or (cancelled and cancelled()):
                    queue.remove(token)
                    if not queue:
                        del self._queues[space_id]
                    self._cv.notify_all()
                    return False
                wait = 0.05 if remaining is None else min(0.05, remaining)
                self._cv.wait(timeout=wait if cancelled else remaining)
            return True

    def release(self, space_id: str) -> None:
        with self._cv:
            queue = self._queues.get(space_id)
            if not queue:
                raise RuntimeError(f"release of {space_id!r}, which is not held")
            queue.popleft()
            if not queue:
                del self._queues[space_id]
            self._cv.notify_all()

    @contextmanager
    def hold(self, space_id: str) -> Iterator[None]:
        self.acquire(space_id)
        try:
            yield
        finally:
            self.release(space_id)


#: The process-wide gate every link step - a pass's or an ingest's own - goes through.
LINK_GATE = SpaceLinkGate()


class EventTransport(ABC):
    """The publish side of the reconcile queue.

    One method, because that is the whole contract a publisher needs: an ingest
    completing (or an operator's membership change) hands over events and is done.
    The concrete transport is out of scope, so this is the seam a
    hosted fan-out substitutes at - an SNS topic per hyperspace, or one queue with
    ``MessageGroupId = hyperspace_id`` - without any caller changing.
    """

    @abstractmethod
    def publish(self, event: HyperspaceEvent) -> Registration:
        """Publish ``event`` into ``event.hyperspace_id``."""

    def publish_all(self, events: Iterable[HyperspaceEvent]) -> List[Registration]:
        return [self.publish(event) for event in events]


class ReconcileQueue(EventTransport):
    """Coalescing per-hyperspace queue: the in-process default.

    Per ``hyperspace_id`` there is at most **one pass running and one pending**.
    The pending pass is a *coalescing set* of events plus, implicitly, a dirty flag
    - the set being non-empty *is* the flag, which is why one flag suffices and no
    counter is needed:

    * events arriving before a pass starts fold into that one pass, so five members
      completing together cost one pass, not five;
    * events arriving *during* a pass cannot be absorbed by it (it has already
      begun reading shards), so they accumulate into the next pending set and
      produce **exactly one** follow-up between them - not one each, and not zero.

    Different hyperspaces run concurrently; only the per-hyperspace pass is
    exclusive. Within a pass, the per-space link jobs run concurrently too, which
    is sound precisely because they need no shared lease (:class:`LinkJob`). Each
    job still holds its own space in :data:`LINK_GATE`, because the same space can
    be linked by another hyperspace's pass or by its own ingest at the same time.

    Nothing here decides *what* a pass does with a member: ``members_of``,
    ``registers`` and ``link`` are injected, so this module never imports storage
    or the linker. The event half - who ignores what, and what each member must
    re-examine - stays here, in :func:`scope_for_member`, because it is derivable
    from the events alone.
    """

    def __init__(self,
        *,
        members_of: Callable[[str], Sequence[str]],
        registers: Callable[[str, ReExamineScope], bool],
        link: Callable[[str], object],
        workers: int = 4,
        name: str = "lorekeeper-reconcile",
        stop_grace: float = STOP_GRACE_SECONDS,
    ) -> None:
        self._members_of = members_of
        self._registers = registers
        self._link = link
        self._worker_count = max(1, workers)
        self._name = name
        self._stop_grace = stop_grace

        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        #: hyperspace_id -> the coalescing set of events for the single pending pass.
        self._pending: Dict[str, Set[HyperspaceEvent]] = {}
        #: hyperspace_ids with a pass in flight (at most one each).
        self._running: Set[str] = set()

        self._passes: List[ReconcilePass] = []
        self._published = 0
        self._accepted = 0
        self._coalesced = 0
        self._threads: List[threading.Thread] = []
        self._draining = False
        #: Set when a deadline stops the wait: no new pass, candidate or link job starts.
        self._stopping = False
        #: space_id -> link jobs owed to it and not completed (a count, because two
        #: hyperspaces' passes can both owe one space a job).
        self._unlinked: Dict[str, int] = {}
        self.last_drain = DrainResult(drained=True)

        #: Peak simultaneous passes per hyperspace - the exclusion invariant made
        #: observable. It must stay 1.
        self.peak_passes_per_hyperspace: Dict[str, int] = {}

    # --- publish ---------------------------------------------------------

    def publish(self, event: HyperspaceEvent) -> Registration:
        """Fold ``event`` into the pending pass for its hyperspace."""
        with self._lock:
            self._published += 1
            events = self._pending.setdefault(event.hyperspace_id, set())
            if event in events:
                self._coalesced += 1
                logger.debug("Coalesced %s", event.describe())
                return Registration(event, False, f"{event.describe()} is already in the pending pass"
                )
            events.add(event)
            self._accepted += 1
            self._wake.notify_all()
            return Registration(event, True)

    # --- draining --------------------------------------------------------

    def process_all(self, timeout: Optional[float] = None) -> List[ReconcilePass]:
        """Run passes until nothing is pending, then stop the workers.

        Asks published *while* this runs are picked up, which is what produces the
        single follow-up a mid-pass registration is owed. Whether the deadline cut
        that short, and what it left, is in :attr:`last_drain`.
        """
        self._draining = False
        self._stopping = False
        # Fresh per call: a job a previous stopped drain left running settles its
        # own call's ledger, not this one's.
        self._unlinked = {}
        self._threads = [
            threading.Thread(target=self._worker, name=f"{self._name}-{i}", daemon=True)
            for i in range(self._worker_count)
        ]
        for thread in self._threads:
            thread.start()

        deadline = None if timeout is None else time.monotonic() + timeout
        timed_out = False
        with self._lock:
            while self._pending_count() or self._running:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    timed_out = True
                    self._stopping = True
                    logger.warning("Reconcile queue stopped at its deadline")
                    break
                self._wake.wait(timeout=0.05 if remaining is None else min(0.05, remaining))
            self._draining = True
            self._wake.notify_all()

        _join_bounded(self._threads, None if timed_out else 10.0, self._stop_grace)

        with self._lock:
            unfinished = {sid for sid, owed in self._unlinked.items() if owed > 0}
            for events in self._pending.values():
                # Never claimed, so never offered to anyone: name what the events
                # themselves name, since asking for members is a storage read.
                for event in events:
                    if event.source != OPERATOR_SOURCE:
                        unfinished.add(event.source)
                    unfinished.update(event.added | event.removed)
            hyperspaces = set(self._running) | {h for h, events in self._pending.items() if events}
            self.last_drain = DrainResult(drained=not timed_out,
                unfinished_hyperspaces=tuple(sorted(hyperspaces)),
                unfinished_spaces=tuple(sorted(unfinished)),
            )
        return list(self._passes)

    def _pending_count(self) -> int:
        return sum(1 for events in self._pending.values() if events)

    # --- worker ----------------------------------------------------------

    def _worker(self) -> None:
        while True:
            claim = self._claim()
            if claim is None:
                return
            hyperspace_id, events = claim
            try:
                result = self._run_pass(hyperspace_id, events)
            finally:
                self._release(hyperspace_id)
            with self._lock:
                self._passes.append(result)
                self._wake.notify_all()

    def _claim(self) -> Optional[tuple]:
        """Drain one hyperspace's whole pending set, if no pass is running for it."""
        with self._lock:
            while True:
                if self._stopping:
                    return None  # past the deadline: what is left stays pending
                for hyperspace_id, events in list(self._pending.items()):
                    if not events or hyperspace_id in self._running:
                        continue
                    # The entire pending set is taken at once: that is the
                    # coalescing, and it is why the set - not the latest event -
                    # is what the pass carries.
                    self._pending[hyperspace_id] = set()
                    self._running.add(hyperspace_id)
                    self.peak_passes_per_hyperspace[hyperspace_id] = max(self.peak_passes_per_hyperspace.get(hyperspace_id, 0), 1
                    )
                    return hyperspace_id, frozenset(events)
                if self._draining:
                    return None
                self._wake.wait(timeout=0.05)

    def _release(self, hyperspace_id: str) -> None:
        with self._lock:
            self._running.discard(hyperspace_id)
            self._wake.notify_all()

    def _run_pass(self, hyperspace_id: str, events: FrozenSet[HyperspaceEvent]
    ) -> ReconcilePass:
        """Offer the pass to every candidate, then link the ones that register.

        Candidates are the hyperspace's current members plus the spaces the events
        name. The second half is not a synonym for the first: a space in a
        ``membership-changed``'s ``removed`` is no longer a member, and it is the
        only writer that can retract the edges its lost membership had scoped
        ("a departed space retracts its own shard ... again its own write").

        Each candidate's scope is derived from the events it is not the source of,
        so a candidate with an empty scope declines without a storage read - which
        is how the ingesting space ends up doing nothing on its own completion.

        A deadline stops the pass between steps: the candidates not yet asked and
        the jobs not yet started are left owed, so :attr:`last_drain` names them.
        """
        result = ReconcilePass(hyperspace_id=hyperspace_id, events=events)
        owed = self._unlinked
        named = sorted({sid for e in events for sid in (*e.added, *e.removed)})
        candidates = list(dict.fromkeys([*self._members_of(hyperspace_id), *named]))
        for index, space_id in enumerate(candidates):
            if self._stopping:
                with self._lock:
                    for unasked in candidates[index:]:
                        owed[unasked] = owed.get(unasked, 0) + 1
                break
            scope = scope_for_member(space_id, events)
            if not scope.empty and self._registers(space_id, scope):
                result.registered.append(space_id)
            else:
                result.declined.append(space_id)

        if not result.registered:
            return result
        with self._lock:
            for space_id in result.registered:
                owed[space_id] = owed.get(space_id, 0) + 1

        # Per-space link jobs, run concurrently because they need no shared lease;
        # each holds only its own space against every other link step for it.
        def run(space_id: str) -> LinkJob:
            stopped = lambda: self._stopping  # noqa: E731
            not_started = LinkJob(space_id, False, error="not started: the drain hit its deadline")
            if stopped() or not LINK_GATE.acquire(space_id, cancelled=stopped):
                return not_started
            if stopped():
                LINK_GATE.release(space_id)
                return not_started
            try:
                job = LinkJob(space_id, True, result=self._link(space_id))
            except BaseException as exc:  # noqa: BLE001 - a failed link is data
                logger.warning("Reconcile failed for %s: %s", space_id, exc)
                job = LinkJob(space_id, False, error=str(exc) or type(exc).__name__)
            finally:
                LINK_GATE.release(space_id)
            with self._lock:
                owed[space_id] -= 1
            return job

        with ThreadPoolExecutor(max_workers=min(self._worker_count, len(result.registered)),
            thread_name_prefix=f"{self._name}-link",
        ) as pool:
            result.jobs = list(pool.map(run, result.registered))
        return result

    # --- reporting -------------------------------------------------------

    @property
    def published_count(self) -> int:
        """Every event this queue has seen - the cascade counter.

        A pass must publish nothing ("a reconcile publishes no event:
        only ingest completions and membership changes do"), so this figure not
        moving across :meth:`process_all` is what shows reconciliation terminates
        instead of looping.
        """
        return self._published

    @property
    def accepted_count(self) -> int:
        return self._accepted

    @property
    def coalesced_count(self) -> int:
        return self._coalesced

    @property
    def pass_count(self) -> int:
        return len(self._passes)


# --- origins -------------------------------------------------------------
#
# Each function below turns one origin into requests or asks and nothing else.
# They are pure (or take their I/O as an argument) so the reduction each origin
# performs is testable without that origin's transport.


#: How each CI system names the three facts a pipeline step already knows. The
#: pipeline-step origin needs no endpoint and no signature scheme precisely
#: because these are handed to it by its own runner.
_CI_PROVIDERS = (("github-actions",
        "GITHUB_ACTIONS",
        ("GITHUB_SHA",),
        ("GITHUB_REF_NAME", "GITHUB_HEAD_REF"),
        ("LOREKEEPER_REPO_URL",),
    ),
    ("gitlab-ci",
        "GITLAB_CI",
        ("CI_COMMIT_SHA",),
        ("CI_COMMIT_REF_NAME", "CI_DEFAULT_BRANCH"),
        ("CI_PROJECT_URL", "CI_REPOSITORY_URL"),
    ),
    ("bitbucket-pipelines",
        "BITBUCKET_BUILD_NUMBER",
        ("BITBUCKET_COMMIT",),
        ("BITBUCKET_BRANCH",),
        ("BITBUCKET_GIT_HTTP_ORIGIN",),
    ),
    ("codebuild",
        "CODEBUILD_BUILD_ID",
        ("CODEBUILD_RESOLVED_SOURCE_VERSION", "CODEBUILD_SOURCE_VERSION"),
        ("CODEBUILD_WEBHOOK_HEAD_REF", "CODEBUILD_SOURCE_VERSION"),
        ("CODEBUILD_SOURCE_REPO_URL",),
    ),
    ("jenkins",
        "JENKINS_URL",
        ("GIT_COMMIT",),
        ("BRANCH_NAME", "GIT_BRANCH"),
        ("GIT_URL",),
    ),
)


def _first(env: Mapping[str, str], names: Sequence[str]) -> str:
    for name in names:
        value = env.get(name)
        if value:
            return value
    return ""


def detect_ci_provider(env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Name the CI system this process is running under, or None."""
    env = os.environ if env is None else env
    for provider, marker, *_ in _CI_PROVIDERS:
        if env.get(marker):
            return provider
    return None


def request_from_ci_env(env: Optional[Mapping[str, str]] = None,
    *,
    space_id: Optional[str] = None,
    repo_url: Optional[str] = None,
    branch: Optional[str] = None,
    mode: str = "incremental",
) -> IngestRequest:
    """Reduce a **CI/CD pipeline step** to an ``IngestRequest``.

    "The pipeline already knows its repo, branch and exact SHA, so it submits the
    request directly: no payload parsing and no signature scheme, just an
    authenticated caller." This reads exactly those three facts out of the
    runner's own environment, which is why this origin is the reliable primary
    path: it runs *after* the merge it describes, and it cannot be silently
    dropped the way a webhook can.

    Explicit arguments win over the environment, so a monorepo step that ingests
    a subdirectory as its own space can name it.
    """
    env = os.environ if env is None else env
    provider = detect_ci_provider(env)
    if provider is None:
        raise ValueError("no CI environment detected (looked for GitHub Actions, GitLab CI, "
            "Bitbucket Pipelines, CodeBuild/CodePipeline and Jenkins markers). "
            "Pass --repo-url/--commit-sha explicitly to submit by hand."
        )

    _, _, sha_names, branch_names, url_names = next(row for row in _CI_PROVIDERS if row[0] == provider
    )
    resolved_url = repo_url or _first(env, url_names)
    if not resolved_url and provider == "github-actions":
        # Actions exposes owner/repo and the server separately, never a clone URL.
        repo = env.get("GITHUB_REPOSITORY", "")
        server = env.get("GITHUB_SERVER_URL", "https://github.com")
        resolved_url = f"{server.rstrip('/')}/{repo}" if repo else ""
    if not resolved_url:
        raise ValueError(f"{provider} did not expose a repository URL; pass --repo-url."
        )

    return IngestRequest.for_repo(resolved_url,
        space_id=space_id,
        branch=branch or _first(env, branch_names) or "main",
        commit_sha=_first(env, sha_names),
        mode=mode,
        origin="pipeline",
    )


def request_from_push_event(event: PushEvent,
    *,
    space_id: Optional[str] = None,
    mode: str = "incremental",
) -> IngestRequest:
    """Reduce a **host webhook** push event to an ``IngestRequest``.

    This is only the reduction. The webhook *origin* also needs an inbound trust
    boundary - a public endpoint plus per-host signature verification - and that
    is deliberately not built here: it waits until seconds-level freshness is
    actually required. Nothing in this repo listens
    on a socket, so nothing can reach this function with an unverified payload;
    an endpoint added later must verify the signature *before* calling it, or it
    becomes a way to make someone else's repo consume your ingestion budget.
    """
    return IngestRequest.for_repo(event.repo_url,
        space_id=space_id,
        branch=event.branch,
        commit_sha=event.after_sha or "",
        mode=mode,
        origin="webhook",
    )


def scheduled_requests(spaces: Iterable[tuple],
    resolve_head: Callable[[str, str], Optional[str]],
    *,
    mode: str = "incremental",
) -> List[IngestRequest]:
    """Reduce a **scheduled tip sweep** to ``IngestRequest``s.

    "Periodically resolve each space's branch tip (``resolve_head``) and enqueue
    an *ingest* for anything that moved. This is the safety net for missed or
    failed triggers from any origin" - including a request lost when an
    in-process queue's host died, which is why this origin is not optional for
    the transport chosen here.

    This is a scheduled **ingest** sweep and is unrelated to cross-repo
    reconciliation, which is never scheduled: it is enqueued by an ingest
    completing or by a membership change, never by a clock.

    Args:
        spaces: ``(space_id, repo_url, branch, last_commit_sha)`` tuples, read
            from each space's ``status.json`` by the caller.
        resolve_head: ``(repo_url, branch) -> sha``; returns None when the tip
            cannot be resolved (an unreachable host must not look like a change).
    """
    requests: List[IngestRequest] = []
    for space_id, repo_url, branch, last_sha in spaces:
        if not repo_url:
            continue
        head = resolve_head(repo_url, branch)
        if not head or head in ("", "unknown"):
            continue
        if head == last_sha:
            continue  # matches the last ingested SHA, so skip
        requests.append(IngestRequest(space_id=space_id,
                repo_url=repo_url,
                branch=branch,
                commit_sha=head,
                mode=mode,
                origin="schedule",
            )
        )
    return requests
