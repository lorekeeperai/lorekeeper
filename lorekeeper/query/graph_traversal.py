"""
In-memory graph traversal for Option B.
Loads merged knowledge bases, builds reverse index, and provides BFS/DFS traversal.
"""

import logging
from typing import Any, Callable, Dict, Iterable, List, Set, Optional, Tuple, Union
from collections import deque
from dataclasses import dataclass, field

from lorekeeper.models.schema import (Component,
    CrossRepoEdge,
    CrossRepoEdges,
    DOC_EDGE_TYPES,
    KnowledgeBase,
)
from lorekeeper.storage.s3_storage import S3Storage

logger = logging.getLogger(__name__)

ID_SEPARATOR = "::"


def space_of(component_id: str) -> Optional[str]:
    """
    Recover the owning space from a namespaced component ID.

    IDs are `<space_id>::<qualified_name>`, so the space is
    readable off an endpoint even when that space is not loaded - which is what
    lets an out-of-scope endpoint be reported as a typed placeholder instead of
    being dropped.
    """
    if ID_SEPARATOR not in component_id:
        return None
    return component_id.split(ID_SEPARATOR, 1)[0]


@dataclass(frozen=True)
class EdgeProvenance:
    """
    How an edge came to exist - the trust label an agent needs.

    Carried per edge so a 0.7 heuristic cross-service guess is never rendered
    the same way as a deterministic in-process call: a guess is "scored
    distinctly below any service-matched edge, so a guess is visibly a guess".
    """

    edge_type: str = "CALLS"
    source: str = "ast"
    confidence: Optional[float] = 1.0
    evidence: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "edge_type": self.edge_type,
            "source": self.source,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }


# Intra-space call edges. The call *site* is a Tree-sitter AST fact and an edge
# only survives ingest if its target resolved inside the space, so the edge is
# labelled `ast`; unresolved callees are dropped upstream
# (kb_builder._build_call_graph). Target resolution itself is name-based
# (kb_builder._resolve_callee) - improving it is not this label's job.
AST_CALL_EDGE = EdgeProvenance(edge_type="CALLS", source="ast", confidence=1.0, evidence=None
)

# Route -> handler. Also an AST fact - the mapping annotation/registration
# and the handler declaration are both parsed, and the edge only persists if the
# handler resolved inside the space - but it is NOT a call: nothing in the service
# invokes its own handler, the framework does. Labelled distinctly so a walk that
# arrives over CALLS_REMOTE and steps on to the handler can say which hop was
# which, instead of reporting the route as "calling" the handler.
HANDLED_BY_EDGE = EdgeProvenance(edge_type="HANDLED_BY", source="ast", confidence=1.0, evidence=None
)

# An edge folded in from a caller->[callee] mapping that carries no provenance of
# its own. Reported as unknown rather than silently promoted to an AST fact.
UNKNOWN_EDGE = EdgeProvenance(edge_type="CALLS_REMOTE", source="unknown", confidence=None, evidence=None
)

#: The doc tier's own labels. Distinct provenance so a CONTAINS hop is
#: never rendered as a call; source "ast", confidence 1.0 - the tree is a
#: parsed fact, not a heuristic.
CONTAINS_EDGE = EdgeProvenance(edge_type="CONTAINS", source="ast", confidence=1.0)
DESCRIBED_BY_EDGE = EdgeProvenance(edge_type="DESCRIBED_BY", source="ast", confidence=1.0)
REFERENCES_EDGE = EdgeProvenance(edge_type="REFERENCES", source="ast", confidence=1.0)
#: An in-space import resolved to its target. Its own label, so a hop taken
#: through an import is never rendered as a call.
IMPORTS_EDGE = EdgeProvenance(edge_type="IMPORTS", source="ast", confidence=1.0)


@dataclass
class TraversalResult:
    """
    Result of a graph traversal operation.

    The completeness fields are part of the answer, not diagnostics: without
    them a walk cut short by `max_nodes`/`max_depth`, or stopped at an endpoint
    in an unloaded space, is indistinguishable from "nothing calls it".

    Invariant: every ID appearing in `edges` is either in `visited_nodes` or in
    `unresolved_targets`, so an edge never points at something the caller was
    told nothing about.
    """

    seed_nodes: List[str]
    visited_nodes: List[str]
    edges: List[Tuple[str, str]]  # (from, to) pairs
    depth_map: Dict[str, int]  # node_id -> depth from seed
    truncated: bool = False
    limits_hit: List[str] = field(default_factory=list)  # "max_nodes" / "max_depth"
    unresolved_targets: List[str] = field(default_factory=list)  # endpoints not loaded
    missing_seeds: List[str] = field(default_factory=list)  # seeds not in the graph


class GraphTraversal:
    """
    In-memory graph traversal engine.
    Implements Option B query mechanics: load KB, merge, build reverse index, traverse.
    """

    def __init__(self, expand: Optional[Callable[[str], bool]] = None,
        include_documents: bool = False,
    ):
        """
        Initialize graph traversal engine.

        Args:
            expand: Optional hook called with a component ID that is not loaded.
                Returning True means "I have now loaded it, look again". This is
                what makes traversal lazy: the walk asks for the space it
                just crossed into instead of every space being loaded up front.
                Left None the graph is closed and behaves exactly as before.
            include_documents: Whether DOCUMENTS edges (a doc space's
                assertion about code) may enter this graph at all. Default False,
                so a graph opened without asking for docs is the code graph
                exactly as it was before the edge population existed.
        """
        self.components: Dict[str, Component] = {}
        self.call_graph: Dict[str, List[str]] = {}  # Forward: caller -> [callees]
        self.reverse_index: Dict[str, List[str]] = {}  # Reverse: callee -> [callers]
        self.loaded_spaces: Set[str] = set()
        # (from_id, to_id) -> provenance. Parallel to call_graph so the adjacency
        # list stays cheap to walk while the trust label survives the merge.
        self.edge_provenance: Dict[Tuple[str, str], EdgeProvenance] = {}
        self._expand = expand
        self.include_documents = include_documents

    def _add_edge(self, from_id: str, to_id: str, provenance: EdgeProvenance
    ) -> bool:
        """
        Record one forward edge and its provenance. Returns True if new.

        Both directions are maintained here, so `reverse_index` is correct as soon
        as an edge is known rather than only after a separate rebuild pass. Under
        incremental (lazy) loading there is no single point at which everything is
        present, so a "build it at the end" step has no end to run at.

        Where the same pair arrives twice, the higher-confidence record wins so a
        merge order cannot downgrade a known edge.
        """
        callees = self.call_graph.setdefault(from_id, [])
        is_new = to_id not in callees
        if is_new:
            callees.append(to_id)

        callers = self.reverse_index.setdefault(to_id, [])
        if from_id not in callers:
            callers.append(from_id)

        key = (from_id, to_id)
        existing = self.edge_provenance.get(key)
        if existing is None or (provenance.confidence or 0) > (existing.confidence or 0):
            self.edge_provenance[key] = provenance
        return is_new

    def _prefetch(self, component_ids: List[str]) -> None:
        """Hook: make these components' spaces present, together. No-op here."""

    def _resolve(self, component_id: str) -> bool:
        """
        Is this endpoint inspectable, fetching its space if a fetcher is wired?

        A miss is asked about exactly once per graph: `expand` is expected to
        remember its own attempts, and a space that is genuinely absent must not
        be re-fetched on every edge that points into it.
        """
        if component_id in self.components:
            return True
        if self._expand is None:
            return False
        self._expand(component_id)
        return component_id in self.components

    def get_edge_provenance(self, from_id: str, to_id: str
    ) -> Optional[EdgeProvenance]:
        """Provenance for one forward edge, or None if there is no such edge."""
        return self.edge_provenance.get((from_id, to_id))

    def describe_edge(self, from_id: str, to_id: str) -> Dict[str, Any]:
        """
        Provenance of one forward edge as a JSON-ready dict.

        An edge present in the adjacency list but with no recorded provenance is
        reported `source: "unknown"` - never as a proven fact.
        """
        return (self.get_edge_provenance(from_id, to_id) or UNKNOWN_EDGE).as_dict()

    def add_cross_repo_edges(self, edges: Union[CrossRepoEdges, Iterable[CrossRepoEdge], None]
    ) -> int:
        """
        Fold resolved cross-repo edges into the forward graph, keeping provenance.

        This is the only place cross-repo edges enter the graph. Folding them in
        as bare callee strings is what made a heuristic guess indistinguishable
        from an AST call, so `edge_type`/`source`/`confidence`/`evidence`
        travel with each one.

        Returns:
            Number of edges newly added to the adjacency list.
        """
        if edges is None:
            return 0
        edge_list = edges.edges if isinstance(edges, CrossRepoEdges) else list(edges)

        added = 0
        for edge in edge_list:
            # MERGE NOTE: a *pending* edge has no
            # target yet - it records that a seam exists, not where it lands.
            # They were introduced after this method was written; folding a None
            # target into the adjacency list would present it as a traversable hop
            # to nothing. Guarded here because this is the only place cross-repo
            # edges enter the graph, so every caller gets the guard.
            if edge.to_id is None:
                continue
            # DOCUMENTS edges enter a graph only when it was
            # opened with docs included. This is the ONLY fold point for
            # cross-repo edges, so byte-identity without the flag is by
            # construction - nothing downstream needs its own filter.
            # The predicate is the doc POPULATION (DOC_EDGE_TYPES),
            # never one literal - REFERENCES_REMOTE rides the same gate.
            if edge.edge_type in DOC_EDGE_TYPES and not self.include_documents:
                continue
            provenance = EdgeProvenance(edge_type=edge.edge_type,
                source=edge.source,
                confidence=edge.confidence,
                evidence=edge.evidence,
            )
            if self._add_edge(edge.from_id, edge.to_id, provenance):
                added += 1
        return added

    def load_knowledge_base(self, kb: KnowledgeBase) -> None:
        """
        Load a knowledge base into memory.

        Args:
            kb: KnowledgeBase to load
        """
        logger.info(f"Loading KB for space {kb.space_id}")

        # Add components
        for component in kb.components:
            self.components[component.id] = component

        # Merge call graph (forward direction), labelling each edge as an AST call.
        for caller_id, callee_ids in kb.call_graph.items():
            for callee_id in callee_ids:
                self._add_edge(caller_id, callee_id, AST_CALL_EDGE)

        # Route -> handler. Folded into the same adjacency so a traversal
        # that lands on a route over CALLS_REMOTE continues to the handler in one
        # hop, but with its own provenance label so it is never read as a call.
        for route_id, handler_ids in kb.handled_by.items():
            for handler_id in handler_ids:
                self._add_edge(route_id, handler_id, HANDLED_BY_EDGE)

        # The doc tier's typed fields. Gated - a flagless page trace
        # must keep children == [] - behind the SAME flag as the cross-repo
        # fold (D6), so flagless byte-identity holds by construction. Fold
        # order contains > described_by > references: provenance is keyed per
        # (from, to) pair, so a parent that also links its child keeps the
        # structural label (a documented, deterministic collapse).
        # The gate is the DOC population's, not the maps'. An infra
        # space writes CONTAINS and REFERENCES into the same maps - identical
        # edge types, no doc-specific field - and they are AST structure like
        # `handled_by`, so a non-doc space folds them whatever the flag says.
        # A code space carries empty maps, so nothing it answered changes.
        if self.include_documents or kb.kind != "docs":
            for parent_id, child_ids in kb.contains.items():
                for child_id in child_ids:
                    self._add_edge(parent_id, child_id, CONTAINS_EDGE)
            for collection_id, description_ids in kb.described_by.items():
                for description_id in description_ids:
                    self._add_edge(collection_id, description_id, DESCRIBED_BY_EDGE)
            for page_id, target_ids in kb.references.items():
                for target_id in target_ids:
                    self._add_edge(page_id, target_id, REFERENCES_EDGE)
            for importer_id, target_ids in kb.imports.items():
                for target_id in target_ids:
                    self._add_edge(importer_id, target_id, IMPORTS_EDGE)

        self.loaded_spaces.add(kb.space_id)

        logger.info(f"Loaded {len(kb.components)} components, {len(kb.call_graph)} call edges, "
            f"{sum(len(v) for v in kb.handled_by.values())} HANDLED_BY edges"
        )

    def add_reverse_index(self, callers: Dict[str, List[str]],
        provenance: EdgeProvenance = AST_CALL_EDGE,
    ) -> int:
        """
        Fold a materialized intra-space reverse index (callee -> [callers]).

        Only for `spaces/<id>/reverse_index.json`, whose writer records pairs
        wholly inside one space - hence the `ast` label, matching the forward
        edges the same call graph produced. Cross-space callers arrive as
        `CrossRepoEdge`s through `add_cross_repo_edges`, keeping their own
        provenance.

        The optional `provenance` parameter (Ruling E) defaults to AST_CALL_EDGE
        so all existing call sites are byte-identical. The doc reverse maps
        (contained_by, referenced_by, describes) pass their own provenance so
        their edges carry the correct structural label, not CALLS.

        Returns:
            Number of edges newly added to the adjacency list.
        """
        added = 0
        for callee_id, caller_ids in callers.items():
            for caller_id in caller_ids:
                if self._add_edge(caller_id, callee_id, provenance):
                    added += 1
        return added

    def load_multiple_spaces(self,
        storage: S3Storage,
        space_ids: List[str],
        cross_repo_edges: Union[
            CrossRepoEdges, Iterable[CrossRepoEdge], Dict[str, List[str]], None
        ] = None
    ) -> None:
        """
        Load multiple knowledge bases and merge them.

        Args:
            storage: S3 storage instance
            space_ids: List of space IDs to load
            cross_repo_edges: Optional cross-repo edges to add. Prefer
                `CrossRepoEdges` (or a list of `CrossRepoEdge`) so provenance is
                preserved; a bare caller->[callee] mapping is still accepted but
                its edges are labelled `source: "unknown"`.
        """
        logger.info(f"Loading {len(space_ids)} spaces")

        for space_id in space_ids:
            kb = storage.read_knowledge_base(space_id)
            if kb:
                self.load_knowledge_base(kb)
            else:
                logger.warning(f"KB not found for space {space_id}")

        # Add cross-repo edges if provided
        if isinstance(cross_repo_edges, dict):
            for caller_id, callee_ids in cross_repo_edges.items():
                for callee_id in callee_ids:
                    self._add_edge(caller_id, callee_id, UNKNOWN_EDGE)
        elif cross_repo_edges is not None:
            self.add_cross_repo_edges(cross_repo_edges)

        # Build reverse index
        self._build_reverse_index()

        logger.info(f"Loaded total: {len(self.components)} components, "
            f"{sum(len(v) for v in self.call_graph.values())} edges"
        )

    def _build_reverse_index(self) -> None:
        """
        Rebuild the reverse index from scratch over the whole forward graph.

        `_add_edge` maintains both directions as edges arrive, so this is a full
        recompute rather than the only way the reverse index gets populated - under
        incremental (lazy) loading there is no "end of loading" for a build pass to
        run at. It stays because it is cheap and makes the invariant checkable
        after a bulk merge.
        """
        logger.debug("Building reverse index")

        self.reverse_index = {}

        for caller_id, callee_ids in self.call_graph.items():
            for callee_id in callee_ids:
                if callee_id not in self.reverse_index:
                    self.reverse_index[callee_id] = []
                if caller_id not in self.reverse_index[callee_id]:
                    self.reverse_index[callee_id].append(caller_id)

        logger.debug(f"Built reverse index with {len(self.reverse_index)} entries")

    def get_component(self, component_id: str) -> Optional[Component]:
        """Get component by ID."""
        return self.components.get(component_id)

    def get_callees(self, component_id: str) -> List[str]:
        """Get direct callees of a component (forward direction)."""
        return self.call_graph.get(component_id, [])

    def get_callers(self, component_id: str) -> List[str]:
        """Get direct callers of a component (backward direction)."""
        return self.reverse_index.get(component_id, [])

    def traverse_forward(self,
        seed_ids: List[str],
        max_depth: int = 5,
        max_nodes: int = 1000
    ) -> TraversalResult:
        """
        Forward traversal (BFS): seed -> callees -> their callees -> ...

        Args:
            seed_ids: Starting component IDs
            max_depth: Maximum depth to traverse
            max_nodes: Maximum nodes to visit

        Returns:
            TraversalResult with visited nodes and edges
        """
        return self._bfs_traverse(seed_ids, max_depth, max_nodes, direction="forward")

    def traverse_backward(self,
        seed_ids: List[str],
        max_depth: int = 5,
        max_nodes: int = 1000
    ) -> TraversalResult:
        """
        Backward traversal (BFS): seed -> callers -> their callers -> ...

        Args:
            seed_ids: Starting component IDs
            max_depth: Maximum depth to traverse
            max_nodes: Maximum nodes to visit

        Returns:
            TraversalResult with visited nodes and edges
        """
        return self._bfs_traverse(seed_ids, max_depth, max_nodes, direction="backward")

    def traverse_bidirectional(self,
        seed_ids: List[str],
        max_depth: int = 3,
        max_nodes: int = 500
    ) -> TraversalResult:
        """
        Bidirectional traversal: both forward (callees) and backward (callers).

        Args:
            seed_ids: Starting component IDs
            max_depth: Maximum depth in each direction
            max_nodes: Maximum nodes to visit

        Returns:
            TraversalResult with visited nodes and edges
        """
        # Do forward traversal
        forward_result = self._bfs_traverse(seed_ids, max_depth, max_nodes // 2, direction="forward"
        )

        # Do backward traversal
        backward_result = self._bfs_traverse(seed_ids, max_depth, max_nodes // 2, direction="backward"
        )

        # Merge results
        all_visited = set(forward_result.visited_nodes + backward_result.visited_nodes)
        all_edges = list(set(forward_result.edges + backward_result.edges))

        # Merge depth maps (take minimum depth)
        depth_map = {}
        for node_id in all_visited:
            d1 = forward_result.depth_map.get(node_id, float('inf'))
            d2 = backward_result.depth_map.get(node_id, float('inf'))
            depth_map[node_id] = min(d1, d2)

        # Completeness is the union: a limit hit in either direction truncates the
        # combined answer, and an endpoint unresolved either way stays unresolved.
        limits_hit = list(dict.fromkeys(forward_result.limits_hit + backward_result.limits_hit)
        )
        unresolved = [
            node_id
            for node_id in dict.fromkeys(forward_result.unresolved_targets + backward_result.unresolved_targets
            )
            if node_id not in all_visited
        ]

        return TraversalResult(seed_nodes=seed_ids,
            visited_nodes=list(all_visited),
            edges=all_edges,
            depth_map=depth_map,
            truncated=forward_result.truncated or backward_result.truncated,
            limits_hit=limits_hit,
            unresolved_targets=unresolved,
            missing_seeds=list(forward_result.missing_seeds),
        )

    def _bfs_traverse(self,
        seed_ids: List[str],
        max_depth: int,
        max_nodes: int,
        direction: str = "forward"
    ) -> TraversalResult:
        """
        BFS traversal in specified direction.

        Args:
            seed_ids: Starting nodes
            max_depth: Maximum depth
            max_nodes: Maximum nodes to visit
            direction: "forward" or "backward"

        Returns:
            TraversalResult, including whether the walk was cut short and which
            endpoints it could not resolve. A limit is only reported as hit when
            it actually cut something off: reaching `max_depth` on a leaf, or
            filling `max_nodes` exactly as the frontier empties, truncates
            nothing and is reported as complete.
        """
        visited: Set[str] = set()
        edges: List[Tuple[str, str]] = []
        depth_map: Dict[str, int] = {}
        queue: deque = deque()
        missing_seeds: List[str] = []
        unresolved: Dict[str, None] = {}  # ordered set of endpoints not loaded
        limits_hit: Dict[str, None] = {}  # ordered set of limit names

        # Initialize queue with seed nodes
        for seed_id in seed_ids:
            if seed_id in self.components:
                queue.append((seed_id, 0))
                visited.add(seed_id)
                depth_map[seed_id] = 0
            else:
                missing_seeds.append(seed_id)

        # BFS. `max_nodes` caps how many nodes are *visited*, so the queue is
        # always drained: a frontier of leaves then costs nothing and, crucially,
        # cannot be mistaken for unexplored work.
        while queue:
            node_id, depth = queue.popleft()

            # Get neighbors based on direction
            if direction == "forward":
                neighbors = self.get_callees(node_id)
            else:  # backward
                neighbors = self.get_callers(node_id)

            if depth >= max_depth:
                # Only a depth stop that abandons something is truncation: an edge
                # back to a node already in the result cut nothing off.
                if any(n not in visited for n in neighbors):
                    limits_hit["max_depth"] = None
                continue

            # The neighbours about to be resolved may live in several
            # spaces; a lazy graph fetches those together instead of one per
            # `_resolve`. Only here, after the depth check, so the set of spaces
            # a walk opens is exactly what it opened before.
            self._prefetch([n for n in neighbors if n not in visited])

            for neighbor_id in neighbors:
                # Fetches the neighbour's space when the graph is lazy;
                # a plain membership test when it is not.
                resolved = self._resolve(neighbor_id)

                # At the cap, skip the edge as well as the node: recording it would
                # leave the result referencing an ID the caller was told nothing
                # about. The skip is reported instead.
                if resolved and neighbor_id not in visited and len(visited) >= max_nodes:
                    limits_hit["max_nodes"] = None
                    continue

                # Record edge (always store as from->to, adjust based on direction)
                if direction == "forward":
                    edges.append((node_id, neighbor_id))
                else:
                    edges.append((neighbor_id, node_id))

                if not resolved:
                    # The edge exists but its endpoint is not loaded (typically a
                    # different space): the walk stops here, and says so.
                    unresolved[neighbor_id] = None
                    continue

                # Visit neighbor if not seen
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    depth_map[neighbor_id] = depth + 1
                    queue.append((neighbor_id, depth + 1))

        logger.debug(f"BFS {direction}: visited {len(visited)} nodes, "
            f"found {len(edges)} edges, max depth {max(depth_map.values(), default=0)}, "
            f"limits hit {list(limits_hit) or 'none'}, "
            f"{len(unresolved)} unresolved endpoints"
        )

        return TraversalResult(seed_nodes=seed_ids,
            visited_nodes=list(visited),
            edges=edges,
            depth_map=depth_map,
            truncated=bool(limits_hit),
            limits_hit=list(limits_hit),
            unresolved_targets=list(unresolved),
            missing_seeds=missing_seeds,
        )

    def find_paths(self,
        from_id: str,
        to_id: str,
        max_depth: int = 10,
        max_paths: int = 5
    ) -> List[List[str]]:
        """
        Find paths between two components.

        Args:
            from_id: Source component ID
            to_id: Target component ID
            max_depth: Maximum path length
            max_paths: Maximum number of paths to return

        Returns:
            List of paths (each path is a list of component IDs)
        """
        # `_resolve` fetches the endpoints' spaces when the graph is lazy; the
        # intermediate hops are fetched as `get_callees` reaches them.
        if not self._resolve(from_id) or not self._resolve(to_id):
            return []

        paths: List[List[str]] = []
        queue: deque = deque([([from_id], 0)])
        # The level-at-a-time prefetch the BFS traversals make.
        # The queue is in depth order, so when a depth comes up every entry on it
        # is already queued; the spaces of exactly the nodes the loop below will
        # expand at that depth are fetched together, and the walk then expands
        # them one by one as before - same paths, same order, same spaces read.
        prefetched_depth = -1

        while queue and len(paths) < max_paths:
            if queue[0][1] > prefetched_depth:
                prefetched_depth = queue[0][1]
                self._prefetch(self._expanded_at_depth(queue, prefetched_depth, to_id,
                    max_depth, max_paths - len(paths)))
            path, depth = queue.popleft()
            current = path[-1]

            # Check if we reached the target
            if current == to_id:
                paths.append(path)
                continue

            # Stop if too deep
            if depth >= max_depth:
                continue

            # Explore neighbors
            for neighbor_id in self.get_callees(current):
                if neighbor_id not in path:  # Avoid cycles in same path
                    new_path = path + [neighbor_id]
                    queue.append((new_path, depth + 1))

        logger.debug(f"Found {len(paths)} paths from {from_id} to {to_id}")
        return paths

    @staticmethod
    def _expanded_at_depth(queue: deque, depth: int, to_id: str, max_depth: int,
        paths_wanted: int,
    ) -> List[str]:
        """The nodes `find_paths` will expand at `depth`, in the order it expands them.

        Mirrors the loop: an entry on the target is a path, not an expansion,
        and the walk stops once `paths_wanted` more paths are found; a node at
        `max_depth` is never expanded.
        """
        if depth >= max_depth:
            return []
        nodes: List[str] = []
        for path, entry_depth in queue:
            if entry_depth != depth:
                break
            if path[-1] == to_id:
                paths_wanted -= 1
                if paths_wanted <= 0:
                    break
                continue
            nodes.append(path[-1])
        return nodes

    def get_subgraph(self,
        component_ids: List[str],
        include_edges: bool = True
    ) -> Dict:
        """
        Extract a subgraph containing specified components.

        Args:
            component_ids: Component IDs to include
            include_edges: Whether to include edges between components

        Returns:
            Dict with components and edges
        """
        subgraph_components = {}
        subgraph_edges = []

        for comp_id in component_ids:
            component = self.components.get(comp_id)
            if component:
                subgraph_components[comp_id] = component

        if include_edges:
            for comp_id in component_ids:
                # Get edges where both endpoints are in the subgraph
                callees = self.get_callees(comp_id)
                for callee_id in callees:
                    if callee_id in component_ids:
                        subgraph_edges.append((comp_id, callee_id))

        return {
            "components": subgraph_components,
            "edges": subgraph_edges
        }

    def get_statistics(self) -> Dict:
        """Get statistics about the loaded graph."""
        total_edges = sum(len(callees) for callees in self.call_graph.values())

        return {
            "total_components": len(self.components),
            "total_edges": total_edges,
            "loaded_spaces": list(self.loaded_spaces),
            "component_types": self._count_by_type(),
            "avg_out_degree": total_edges / len(self.components) if self.components else 0
        }

    def _count_by_type(self) -> Dict[str, int]:
        """Count components by type."""
        counts: Dict[str, int] = {}
        for component in self.components.values():
            comp_type = component.type
            counts[comp_type] = counts.get(comp_type, 0) + 1
        return counts
