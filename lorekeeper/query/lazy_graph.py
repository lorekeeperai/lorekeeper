"""
Request-scoped, ID-derived loading of the knowledge graph.

The namespaced component ID *is* the address: `<space_id>::…` names
the object that holds a component, so a query can resolve the owning space from
any ID and read just that object. `RequestGraph` is the unit that does it - one
per query, discarded when the query ends.

Two properties follow from being request-scoped rather than cached:

- **Bounded.** A query holds the spaces it actually touched, not the corpus. The
  eager load it replaces read every space in the bucket at boot (~1.8 KB of RAM
  per component, ~2.4 GB at 150 repos) and charged that to a one-component
  lookup.
- **Never stale.** There is no cross-request state to invalidate, so a space
  re-ingested between two queries is visible to the second one with no restart
  and no invalidation step. The old `kb_cache` had no eviction, no TTL and no
  invalidation, which silently defeated incremental re-ingest: a running
  server answered forever from whatever it read at boot.

A bounded cross-request LRU could be layered on later purely for latency, but
correctness must not depend on it - which is why there is none here.

**Reverse queries read materialized objects, not whatever happens to be loaded.**
Deriving "who calls X" from the loaded working set is complete only if every
space that could hold a caller was loaded, which is exactly what lazy reads do
not do. So cross-space callers come from the per-pair fragments written at
ingest: `LIST inbound/<space>/` names the handful of spaces that call in, and
each is one small read (K reads, not N).
"""

from __future__ import annotations

import contextvars
import logging
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
from typing import Callable, Deque, Dict, Iterator, List, Optional, Set, Tuple, TypeVar

from lorekeeper.models.schema import (Component,
    CrossRepoEdge,
    CrossRepoEdges,
    DOC_EDGE_TYPES,
    KnowledgeBase,
)
from lorekeeper.query.graph_traversal import (CONTAINS_EDGE,
    DESCRIBED_BY_EDGE,
    IMPORTS_EDGE,
    GraphTraversal,
    REFERENCES_EDGE,
    space_of,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")
U = TypeVar("U")


class LazyGraphTraversal(GraphTraversal):
    """
    A `GraphTraversal` whose adjacency arrives from the store as the walk needs it.

    Only the two neighbour accessors are overridden, so every traversal
    invariant (depth/node limits, `truncated`, `limits_hit`,
    `unresolved_targets`, edge provenance) is the base class's, unchanged. The
    difference is *when* data is present: asking for a component's callees loads
    its space, and asking for its callers additionally loads that space's reverse
    artifacts.
    """

    def __init__(self, owner: "RequestGraph"):
        super().__init__(expand=owner.ensure_component_space,
            include_documents=owner.include_docs,
        )
        self._owner = owner

    def get_callees(self, component_id: str) -> List[str]:
        self._owner.ensure_space(space_of(component_id))
        return super().get_callees(component_id)

    def get_callers(self, component_id: str) -> List[str]:
        self._owner.ensure_reverse(space_of(component_id))
        return super().get_callers(component_id)

    def _prefetch(self, component_ids: List[str]) -> None:
        self._owner.ensure_spaces([space_of(cid) for cid in component_ids])


class RequestGraph:
    """
    The working set of one query: spaces are read on demand and then discarded.

    Not thread-safe and not reusable across queries - that is the point. Create
    one, answer one question, drop it.
    """

    def __init__(self, storage: object, include_docs: bool = False):
        self.storage = storage
        # Read by the traverser's constructor, so it has to be set first: the
        # gate is a property of the graph, decided once when the request opens
        # it, never per fold site.
        self.include_docs = include_docs
        self.traverser = LazyGraphTraversal(self)

        # Every space this query asked the store for, in order. The headline
        # measurement of lazy loading is the length of this list versus the corpus size.
        self.space_reads: List[str] = []
        self.spaces_loaded: List[str] = []
        self.spaces_absent: Set[str] = set()

        self._attempted: Set[str] = set()
        self._reverse_loaded: Set[str] = set()
        self._space_ids: Optional[List[str]] = None
        # The declared kind of every space this query loaded: the
        # reverse fold below keys its docs gate on it, as the forward fold does.
        self._space_kinds: Dict[str, str] = {}
        # Per folded space, the shard edges with no `to_id`, keyed by
        # `from_id` - pending seams and placeholder hosts. The traverser drops them
        # (a seam with no target is not a hop), so without this they reached no
        # tool at all. Filled from the shard `_fold_space` already reads: zero
        # additional reads, and only for spaces this query opened anyway.
        self.untargeted_edges: Dict[str, List[CrossRepoEdge]] = {}

    # --- what exists (a LIST, not a read) ----------------------------------

    def space_ids(self) -> List[str]:
        """
        Every space in the store, listed once per query.

        A LIST, not a read: an unknown `space_id` is still detectable as a caller
        mistake without opening a single knowledge base.
        """
        if self._space_ids is None:
            self._space_ids = sorted(self.storage.list_spaces())
        return self._space_ids

    # --- loading -----------------------------------------------------------

    def ensure_space(self, space_id: Optional[str]) -> bool:
        """
        Read one space's knowledge base, at most once per query.

        A space that is absent is remembered as absent, so an edge pointing into
        a repo that was never ingested costs one failed read for the whole query
        rather than one per edge.

        Returns:
            True when the space is loaded and its components are inspectable.
        """
        if not space_id:
            return False
        if space_id in self._attempted:
            return space_id not in self.spaces_absent

        kb, shard = self._read_space(space_id)
        return self._fold_space(space_id, kb, shard)

    def ensure_spaces(self, space_ids: List[str]) -> None:
        """
        Read several spaces together, then fold them in order.

        The reads - one knowledge base and one edge shard per space - are
        independent objects, so they go out through `_fan_out` when the store
        allows concurrency; folding into the traverser is not thread-safe and
        stays on the calling thread, in the order given. Reads exactly the
        spaces `ensure_space` would have read one at a time: nothing new is
        opened, the same objects arrive in fewer round trips.
        """
        pending = [sid for sid in dict.fromkeys(space_ids) if sid and sid not in self._attempted]
        if len(pending) <= 1:
            for sid in pending:
                self.ensure_space(sid)
            return
        for sid, (kb, shard) in zip(pending, self._fan_out(self._read_space, pending)):
            self._fold_space(sid, kb, shard)

    def _read_space(self, space_id: str) -> tuple:
        """Storage only - safe on a worker thread. The shard is read only when the KB exists."""
        kb = self.storage.read_knowledge_base(space_id)
        shard = self.storage.read_space_cross_repo_edges(space_id) if kb is not None else None
        return kb, shard

    def _fold_space(self, space_id: str, kb: Optional[KnowledgeBase], shard: Optional[CrossRepoEdges]) -> bool:
        """Account for one read and fold its result into the graph (calling thread only)."""
        if space_id in self._attempted:
            return space_id not in self.spaces_absent
        self._attempted.add(space_id)
        self.space_reads.append(space_id)
        if kb is None:
            logger.debug(f"No knowledge base for space {space_id}")
            self.spaces_absent.add(space_id)
            return False

        self._space_kinds[space_id] = kb.kind
        self.traverser.load_knowledge_base(kb)
        self.spaces_loaded.append(space_id)
        if shard is not None:
            self._fold_shard(shard)
        return True

    def _fold_shard(self, shard: CrossRepoEdges) -> None:
        """
        Fold one space's edge shard, whichever path read it.

        Targeted edges go to the traverser. Edges with no `to_id` (pending
        seams and placeholder hosts) are kept in `untargeted_edges` by
        `from_id`, since the traverser drops them and the seam views read them
        from here. Both `_fold_space` and `_fold_outbound` come through
        this one place, so neither path can lose the seams.
        """
        self.traverser.add_cross_repo_edges(shard)
        for edge in shard.edges:
            if edge.to_id is None:
                self.untargeted_edges.setdefault(edge.from_id, []).append(edge)

    def scan_space(self, space_id: str) -> Optional[KnowledgeBase]:
        """
        Read one space *without* folding it into the graph, and count the read.

        For scans - substring search, "components in this file" - where the answer
        is a filtered projection rather than a walk. Nothing is retained, so peak
        memory stays at one space however many are scanned.
        """
        self.space_reads.append(space_id)
        return self.storage.read_knowledge_base(space_id)

    def scan_spaces(self, space_ids: List[str]) -> Iterator[Tuple[str, Optional[KnowledgeBase]]]:
        """
        `scan_space` over several spaces: read concurrently, handed over in order.

        The reads go out the way `_fan_out`'s do - at most `max_concurrent_reads`
        in flight, each under a copy of the caller's context so the request scope
        that validates the cache travels with it - but the knowledge bases come
        back one at a time, in the order given, and the next read is issued only
        as one is handed over. A caller that filters each space and lets it go
        before asking for the next therefore holds the read window plus the space
        in hand, never the whole scope: `scan_space`'s bound, widened by exactly
        the concurrency the store allows. Reads are counted in the order a serial
        scan counts them, and a store that reads one at a time scans serially.
        """
        window = min(len(space_ids), self._read_concurrency())
        if window <= 1:
            for space_id in space_ids:
                yield space_id, self.scan_space(space_id)
            return
        with ThreadPoolExecutor(max_workers=window) as pool:
            pending: Deque[Tuple[str, Future]] = deque()
            upcoming = iter(space_ids)

            def submit(space_id: str) -> None:
                pending.append((space_id, pool.submit(contextvars.copy_context().run, self.storage.read_knowledge_base, space_id)))

            for space_id in islice(upcoming, window):
                submit(space_id)
            while pending:
                space_id, future = pending.popleft()
                kb = future.result()
                for following in islice(upcoming, 1):
                    submit(following)
                self.space_reads.append(space_id)
                yield space_id, kb
                # Let the space go before waiting on the next, so the bound holds.
                del kb, future

    def fan_out(self, read: Callable[[T], U], items: List[T]) -> List[U]:
        """
        `[read(item) for item in items]` for small per-space objects, concurrently.

        The tools' declaration, overview, status and `source.json` reads go
        through the same fan-out as the traversal's fragment reads (`_fan_out`):
        at most `max_concurrent_reads` in flight, results in input order, each
        under a copy of the caller's context. Nothing is counted in
        `space_reads`, which counts knowledge bases, and nothing is folded - the
        caller consumes the results on its own thread.
        """
        return self._fan_out(read, items)

    def ensure_component_space(self, component_id: str) -> bool:
        """Load whichever space owns this ID (the `expand` hook for traversal)."""
        return self.ensure_space(space_of(component_id))

    def ensure_component(self, component_id: str) -> Optional[Component]:
        """Load the owning space and return the component, or None if absent."""
        self.ensure_component_space(component_id)
        return self.traverser.components.get(component_id)

    def ensure_reverse(self, space_id: Optional[str]) -> None:
        """
        Make "who calls into this space" complete, from objects written at ingest.

        Split from `ensure_space` so a forward-only query never pays to parse
        reverse artifacts. Two scopes:

        - **Intra-space** callers come from `spaces/<id>/reverse_index.json` when
          it exists. The space's own `call_graph` expresses the same pairs, so
          this is a saving rather than the only source - and loading it keeps the
          object load-bearing instead of decorative.
        - **Cross-space** callers come from `inbound/<id>/from_<caller>.json`.
          These are the ones lazy reads cannot derive: the calling space is the
          only place that knows it calls in.

        MERGE NOTE: this used to fall back to a global
        `cross_repo_edges.json` when a space had no inbound fragments. That document
        is now sharded per space, so there is no store-wide object left to scan - and
        a scan of every other space's shard would be exactly the O(corpus) read
        lazy loading exists to remove. A space with no fragments now simply has no
        recorded cross-space callers, which is the honest answer.
        """
        if not space_id or space_id in self._reverse_loaded:
            return
        self._reverse_loaded.add(space_id)
        if not self.ensure_space(space_id):
            return

        index = self.storage.read_reverse_index(space_id)
        if index:
            self.traverser.add_reverse_index(index.callers)
            # Reverse doc answers are materialized reads too.
            # The gate is the DOC population's - an infra space's maps fold
            # whatever the flag says, mirroring load_knowledge_base.
            if self.include_docs or self._space_kinds.get(space_id) != "docs":
                self.traverser.add_reverse_index(index.contained_by, CONTAINS_EDGE)
                self.traverser.add_reverse_index(index.describes, DESCRIBED_BY_EDGE)
                self.traverser.add_reverse_index(index.referenced_by, REFERENCES_EDGE)
                self.traverser.add_reverse_index(index.imported_by, IMPORTS_EDGE)

        caller_spaces = self.storage.list_inbound_callers(space_id)
        fragments = self._fan_out(
            lambda caller_space: self.storage.read_inbound_edges(space_id, caller_space),
            caller_spaces,
        )
        code_edges_seen = False
        for fragment in fragments:
            if fragment:
                if any(edge.edge_type not in DOC_EDGE_TYPES for edge in fragment.edges):
                    code_edges_seen = True
                self.traverser.add_cross_repo_edges(fragment.edges)
        if code_edges_seen:
            # Fragment-era store: the code fragments are the complete reverse
            # answer, exactly as before doc fragments existed.
            return
        # No fragment held a CODE edge. Either there are no fragments at all
        # (the original compat case) or every fragment is doc-written - and a
        # doc fragment must not silence a legacy store's shard-scan callers:
        # fall through either way.
        if self._store_publishes_fragments(space_id):
            # Fragment-era store with no code fragment for this space: nothing
            # calls in. That is the answer, and the scan below would read every
            # other shard in the corpus to arrive at the same one.
            return

        # Compatibility path for a store whose spaces were ingested before inbound
        # fragments were written. MERGE NOTE: this used to scan the
        # bucket-root cross_repo_edges.json, which was deleted in favour of
        # per-space shards - so the scan is over the shards instead. Still the
        # expensive path (one read per space rather than one per *calling* space),
        # which is exactly why ingest publishes fragments; it is kept because
        # dropping it would silently return "nothing calls this" for such a store,
        # and a wrong answer is worse than a slow one.
        for candidate in self.space_ids():
            if candidate == space_id:
                continue
            shard = self.storage.read_space_cross_repo_edges(candidate)
            if shard:
                # A pending edge has no target, so it belongs to no callee space.
                self.traverser.add_cross_repo_edges([
                    edge for edge in shard.edges
                    if edge.to_id is not None and space_of(edge.to_id) == space_id
                ])

    def _fan_out(self, read: Callable[[T], U], items: List[T]) -> List[U]:
        """
        ``[read(item) for item in items]``, concurrently when the store allows it.

        The K inbound fragments of a space are independent objects, and each read
        is one S3 round trip (~25 ms); serially, "who calls this space" costs
        K round trips before the walk can continue. Fanned out they cost
        one. The store says how many reads it can take at once
        (`max_concurrent_reads`; a backend without the attribute reads one at a
        time, exactly as before). Order is preserved. Each worker runs under a
        copy of the caller's context, so the request scope that validates the
        cache travels with the read.
        """
        workers = min(len(items), self._read_concurrency())
        if workers <= 1:
            return [read(item) for item in items]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(contextvars.copy_context().run, read, item) for item in items]
            return [future.result() for future in futures]

    def _read_concurrency(self) -> int:
        """Reads the store can serve at once; a backend without the attribute reads one at a time."""
        return int(getattr(self.storage, "max_concurrent_reads", 1) or 1)

    def _store_publishes_fragments(self, space_id: str) -> bool:
        """
        Whether this store's link step writes inbound fragments.

        The shard scan below exists for stores ingested before fragments were
        written, where an absent fragment means "not recorded" rather than "no
        caller". In a fragment-era store it means "no caller", and the scan is
        pure cost: measured on a 47-space corpus, every upstream trace that
        reached a service nobody calls read the 46 other shards (~1.3 s, ~3 MB)
        and added no edge - 20 of the 47 spaces triggered it.

        The evidence is the space's own `status.json`: the fragment-writing link
        step records `stats.cross_repo_link` there (`cli.py`, `as_stats`). A space
        carrying that record was linked by the step that also publishes the
        fragments its callers write, so their absence is authoritative. A status
        without the record, or a store whose backend has no `read_status` at all,
        is the legacy case and keeps the scan. One 2 KB read decides it.
        """
        read_status = getattr(self.storage, "read_status", None)
        if read_status is None:
            return False
        status = read_status(space_id)
        return bool(status is not None and status.stats.get("cross_repo_link"))

    # No vector reader here: S3 Vectors is the only place a vector is stored, and the
    # MCP server queries it top-K, so the query tier holds none.

    # --- cross-repo edges --------------------------------------------------

    def _fold_outbound(self, space_id: str) -> None:
        """
        Make this space's calls *out* traversable.

        Forward direction only: an edge whose `from_id` lives here. Inbound edges
        are deliberately left for `ensure_reverse`, so a forward walk does not
        acquire callers it was never asked about.

        Reads the space's own edge shard: one small object rather than a scan of
        every resolved edge in the corpus. The shard is the only form the
        document takes, so there is no global-file fallback to fall back to.
        (`ensure_space` now reads the shard alongside the knowledge base via
        `_read_space`; this remains for callers that fold a space by hand.)
        """
        shard = self.storage.read_space_cross_repo_edges(space_id)
        if shard is not None:
            self._fold_shard(shard)

    # --- reporting ---------------------------------------------------------

    def stats(self) -> Dict[str, object]:
        """What this query actually read - the evidence for "only what it needs"."""
        return {
            "space_reads": len(self.space_reads),
            "spaces_read": list(self.space_reads),
            "spaces_absent": sorted(self.spaces_absent),
            "components_loaded": len(self.traverser.components),
        }
