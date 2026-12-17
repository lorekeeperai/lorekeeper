"""The admin UI's read model over the stored keyspace.

One class, `AdminReader`, projecting the stored objects into the six views the UI
needs. It reads and only reads: `read_*` and `list_*` on the store, nothing else,
which is what makes the whole surface safe to expose without auth escalation.

Reads are per view, not per boot - a view opens only the objects it needs:

* the hyperspace list and the flat space list are LISTs plus one small object per
  space (`hyperspaces/<id>.json`, `status.json`) - no knowledge base is opened;
* the network map reads one edge shard per member space - edges are sharded per
  space precisely so a consumer can read them without loading graphs;
* space detail opens exactly one `knowledge_base.json`;
* the flat inventory does open every space in scope - a cross-corpus list has
  nowhere else to look - but one at a time, keeping only the page being
  assembled, so peak memory is one space rather than the corpus. That is the
  same discipline `LorekeeperMCPServer.search_components` uses.

Search is not here: the admin app's search endpoints call the MCP search
tools in-process, over this reader's store, config, vector index and embedder.

There is no cross-request cache here: every index is materialized at ingest, so a
view only has to read what it needs, and holding nothing means a re-ingested space
is visible to the next request with no invalidation step.
"""

from __future__ import annotations

import logging
import statistics
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import islice
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Tuple,
)

from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import (
    Component,
    CrossRepoEdge,
    CrossRepoEdges,
    DOC_EDGE_TYPES,
    DocumentPage,
    Hyperspace,
    InboundEdges,
    IngestionStatus,
    KnowledgeBase,
    ReverseIndex,
    SpaceDeclarations,
    SpaceOverview,
)
from lorekeeper.query.graph_traversal import space_of

logger = logging.getLogger(__name__)

#: Reads in flight per corpus-wide view, and so also the peak number of objects
#: held: a window, not "submit everything", which would hold the whole corpus.
DEFAULT_READ_AHEAD = 8

#: Edge types the space-detail view reports, knowledge-base groups ahead of
#: shard groups, in the order the UI lists them.
#: `CALLS` and `HANDLED_BY` come from resolved adjacency persisted in
#: `knowledge_base.json`; `INHERITS` exists only as a raw extracted edge (see
#: `_inherits_edges`); `CALLS_REMOTE` and `IMPORTS` both come from the space's own
#: edge shard and must be counted apart - an HTTP call and a symbol import are
#: different relationships, and on the pinned corpus imports outnumber calls 16:1.
#: `REFERENCES_REMOTE` is the doc-to-doc link population; it rides the
#: same shard as CALLS_REMOTE/IMPORTS but belongs in its own bucket in the detail
#: view (not calls_remote) because a page referencing a page is not a code call.
#: `CONTAINS`/`REFERENCES`/`DESCRIBED_BY` are the intra-space doc
#: adjacency and `DOCUMENTS` is the page->route shard population. All four
#: existed in the store before they were named here - and an unnamed group is
#: invisible, because the UI renders named groups only: a fully ingested doc
#: space drew as "No intra-space edges to draw" (the ADMIN_UI_CONFLUENCE.md
#: field finding). Every named bucket is present for every space; a code space
#: carries the doc buckets empty, and vice versa.
EDGE_TYPES: Tuple[str, ...] = (
    "CALLS", "INHERITS", "HANDLED_BY", "CONTAINS", "REFERENCES", "DESCRIBED_BY",
    "CALLS_REMOTE", "IMPORTS", "DOCUMENTS", "REFERENCES_REMOTE",
)

#: Shard edge types, i.e. the subset of EDGE_TYPES that a cross-repo shard carries.
#: Pre-seeded as buckets wherever shard edges are grouped or counted, so
#: `DOCUMENTS` is a stable, advertised bucket rather than a dynamic one - the
#: hyperspace-map counters increment via `.get(type, 0)`, so seeding the key
#: only adds a zero to `resolved_by_type`/`pending_by_type`.
SHARD_EDGE_TYPES: Tuple[str, ...] = (
    "CALLS_REMOTE", "IMPORTS", "DOCUMENTS", "REFERENCES_REMOTE",
)

#: Why the semantic pane is dark when no vector bucket is configured. Shown in
#: the UI verbatim - a disabled pane that does not say why is indistinguishable
#: from a broken one.
NO_VECTOR_INDEX_REASON = (
    "No S3 Vectors index is configured. Semantic search needs "
    "LOREKEEPER_S3_VECTOR_BUCKET pointing at a vector bucket whose index has been "
    "populated by an ingest run with embeddings enabled. The Search tab covers "
    "repository and component names in the meantime."
)


class AdminStore(Protocol):
    """The read surface the admin UI needs from a backing store.

    `S3Storage` and `LocalStorage` both satisfy it, so the UI serves from a
    bucket or from a local directory with no code change. Deliberately narrower
    than either class: every write and delete method they have is absent here, so
    a store handed to `AdminReader` is only reachable through reads.
    """

    def list_hyperspaces(self) -> List[str]: ...
    def read_hyperspace(self, hyperspace_id: str) -> Optional[Hyperspace]: ...
    def list_spaces(self) -> List[str]: ...
    def read_knowledge_base(self, space_id: str) -> Optional[KnowledgeBase]: ...
    def read_status(self, space_id: str) -> Optional[IngestionStatus]: ...
    def read_overview(self, space_id: str) -> Optional[SpaceOverview]: ...
    def read_cross_repo_edges(self, space_id: str) -> Optional[CrossRepoEdges]: ...
    def list_inbound_callers(self, callee_space: str) -> List[str]: ...
    # The component view's reverse half: intra-space callers from the reverse index,
    # cross-space ones from the fragments the calling spaces wrote.
    def read_reverse_index(self, space_id: str) -> Optional[ReverseIndex]: ...
    def list_inbound_fragments(self) -> List[Tuple[str, str]]: ...
    def read_inbound_edges(
        self, callee_space: str, caller_space: str
    ) -> Optional[InboundEdges]: ...
    # The doc tier: the docs search joins a chunk hit to its stored
    # page (title, breadcrumb, the exact embedded excerpt), and its substring
    # fallback decides doc-ness from the declaration prefix so a code space's
    # KB is never opened for it.
    def read_declarations(self, space_id: str) -> SpaceDeclarations | None: ...
    def read_document(self, space_id: str, page_id: str) -> DocumentPage | None: ...


class AdminError(Exception):
    """An admin read could not be answered, and says why.

    One shape for the whole API, mirroring the reasoning behind the MCP server's
    `ToolError`: an unknown hyperspace must not be returned as an empty graph,
    because "this system has no cross-repo edges" and "you typed the wrong id"
    are different answers.
    """

    code = "admin_error"
    status = 400

    def as_dict(self) -> Dict[str, Any]:
        return {"error": {"code": self.code, "message": str(self)}}


class UnknownHyperspace(AdminError):
    code = "unknown_hyperspace"
    status = 404


class UnknownSpace(AdminError):
    code = "unknown_space"
    status = 404


class UnknownComponent(AdminError):
    code = "unknown_component"
    status = 404


def read_ahead(
    keys: Sequence[str],
    read: Callable[[str], Any],
    window: int = DEFAULT_READ_AHEAD,
) -> Iterator[Tuple[str, Any]]:
    """Yield `(key, read(key))` in input order, `window` reads in flight.

    Input order matters: `components()` pages off a running index, so
    completion-order iteration would make paging non-deterministic. A failed read
    yields `None`, which is the absent-object path every caller already handles.
    """
    if window <= 1 or len(keys) <= 1:
        for key in keys:
            yield key, _read_or_none(read, key)
        return

    with ThreadPoolExecutor(max_workers=window, thread_name_prefix="admin-read") as pool:
        pending: Deque[Tuple[str, Future]] = deque()
        upcoming = iter(keys)
        for key in islice(upcoming, window):
            pending.append((key, pool.submit(_read_or_none, read, key)))
        while pending:
            key, future = pending.popleft()
            # Pull the next read only now, so the window never exceeds `window`.
            nxt = next(upcoming, None)
            if nxt is not None:
                pending.append((nxt, pool.submit(_read_or_none, read, nxt)))
            yield key, future.result()


def _read_or_none(read: Callable[[str], Any], key: str) -> Any:
    """One read, with a failure degraded to an absent object."""
    try:
        return read(key)
    except Exception as exc:
        logger.warning(f"Admin read failed for {key}: {exc}")
        return None


class AdminReader:
    """Projects the stored keyspace into the admin UI's views."""

    def __init__(
        self,
        store: AdminStore,
        config: Optional[LorekeeperConfig] = None,
        vector_index: Optional[Any] = None,
        embedder: Optional[Any] = None,
        read_window: int = DEFAULT_READ_AHEAD,
    ):
        """
        Args:
            store: Backing store - `S3Storage` or `LocalStorage`.
            config: Configuration; read from the environment when omitted.
            vector_index: An `S3VectorsClient`-shaped object. Passing one enables
                the semantic pane without consulting the config (tests inject a
                fake here). When omitted, one is built only if a vector bucket is
                configured - constructing the client makes no AWS call.
            embedder: An `EmbeddingGenerator`-shaped object for the query vector,
                handed to the MCP search tools the search endpoints call.
                When omitted, the tools build their own lazily on the first
                semantic query, so merely opening the UI never touches Bedrock.
        """
        self.store = store
        self.config = config or LorekeeperConfig()
        self._embedder = embedder
        self._vector_index = vector_index
        self._semantic_unavailable: Optional[str] = None
        # Pinned to 1 by tests that assert read order or count a fake store's calls.
        self._read_window = max(1, read_window)

        if self._vector_index is None:
            if self.config.s3_vector_bucket:
                from lorekeeper.storage.embeddings import S3VectorsClient

                self._vector_index = S3VectorsClient(
                    vector_bucket=self.config.s3_vector_bucket,
                    index_name=self.config.vector_index_name,
                    region=self.config.aws_region,
                    profile=self.config.aws_profile,
                )
            else:
                self._semantic_unavailable = NO_VECTOR_INDEX_REASON

    @property
    def vector_index(self) -> Optional[Any]:
        """The vector index the search tools query, or None when none is configured."""
        return self._vector_index

    @property
    def embedder(self) -> Optional[Any]:
        """The injected query embedder, or None to let the search tools build one."""
        return self._embedder

    # --- (i) hyperspace list ----------------------------------------------

    def hyperspaces(self) -> Dict[str, Any]:
        """Every hyperspace, with its member count.

        A LIST plus one small object per hyperspace. Member spaces are named but
        not opened: a hyperspace is a named set of space_ids, so listing it needs
        nothing from the spaces themselves.
        """
        known = set(self.store.list_spaces())
        items: List[Dict[str, Any]] = []

        for hyperspace_id in self.store.list_hyperspaces():
            hyperspace = self.store.read_hyperspace(hyperspace_id)
            if hyperspace is None:
                continue
            members = list(hyperspace.space_ids)
            items.append({
                "id": hyperspace.id,
                "name": hyperspace.name,
                "description": hyperspace.description,
                "space_count": len(members),
                "space_ids": members,
                # A member that is not in the store is a real condition, not a
                # rendering bug: the hyperspace declares which repos *may* link,
                # and one of them may simply not be ingested yet.
                "spaces_not_ingested": sorted(s for s in members if s not in known),
                "updated_at": _iso(hyperspace.updated_at),
            })

        return {"hyperspaces": items, "count": len(items)}

    # --- (ii) network map of a hyperspace ---------------------------------

    def hyperspace_graph(self, hyperspace_id: str) -> Dict[str, Any]:
        """The spaces in a hyperspace and the `CALLS_REMOTE` edges between them.

        Nodes are spaces, edges are space -> space, and an edge's weight is how
        many `CALLS_REMOTE` edges run that way. Node `fan_out` is the count of
        distinct callee spaces - the measure the map is laid out by, and the one
        the corpus measurement reports (median 3, max 11, 25 of 47
        spaces calling out at all).

        **No edge can reference a node the map does not draw.** Three cases are
        kept apart rather than collapsed, because each means something different:

        * a *pending* edge has no target at all - `to_id is None` is not a node -
          so it is counted, never drawn;
        * an edge resolving into a space outside this hyperspace is out of
          scope for this map (a space may belong to several hyperspaces), so it
          is counted separately and not drawn;
        * an endpoint whose ID carries no space prefix cannot be placed at all
          and is counted as dangling. That count is the map's integrity number
          and should be zero.
        """
        hyperspace = self.store.read_hyperspace(hyperspace_id)
        if hyperspace is None:
            raise UnknownHyperspace(f"No such hyperspace: {hyperspace_id}")

        members = list(dict.fromkeys(hyperspace.space_ids))
        member_set = set(members)
        ingested = set(self.store.list_spaces())

        # (from_space, to_space) -> accumulator
        pairs: Dict[Tuple[str, str], Dict[str, Any]] = {}
        pending_by_space: Dict[str, int] = {s: 0 for s in members}
        # Both counted per type: the map's headline numbers were 99% imports
        # reported as calls.
        pending_by_type: Dict[str, int] = {t: 0 for t in SHARD_EDGE_TYPES}
        resolved_by_type: Dict[str, int] = {t: 0 for t in SHARD_EDGE_TYPES}
        outbound_total = 0
        out_of_scope = 0
        dangling = 0

        for space_id, shard in self._read_each(members, self.store.read_cross_repo_edges):
            if shard is None:
                continue
            for edge in shard.edges:
                if edge.to_id is None:
                    pending_by_space[space_id] += 1
                    pending_by_type[edge.edge_type] = (
                        pending_by_type.get(edge.edge_type, 0) + 1
                    )
                    continue
                target_space = space_of(edge.to_id)
                source_space = space_of(edge.from_id) or space_id
                if target_space is None or source_space is None:
                    dangling += 1
                    continue
                if target_space not in member_set or source_space not in member_set:
                    out_of_scope += 1
                    continue
                outbound_total += 1
                resolved_by_type[edge.edge_type] = (
                    resolved_by_type.get(edge.edge_type, 0) + 1
                )
                key = (source_space, target_space)
                acc = pairs.setdefault(key, {
                    "from_space": source_space,
                    "to_space": target_space,
                    "weight": 0,
                    "targets": set(),
                    "callers": set(),
                    "min_confidence": 1.0,
                    "sources": set(),
                    "edge_types": set(),
                    "weight_by_type": {},
                    "examples": [],
                })
                acc["weight"] += 1
                acc["weight_by_type"][edge.edge_type] = (
                    acc["weight_by_type"].get(edge.edge_type, 0) + 1
                )
                acc["targets"].add(edge.to_id)
                acc["callers"].add(edge.from_id)
                acc["min_confidence"] = min(acc["min_confidence"], edge.confidence)
                acc["sources"].add(edge.source)
                acc["edge_types"].add(edge.edge_type)
                if len(acc["examples"]) < 5 and edge.evidence:
                    acc["examples"].append(edge.evidence)

        edges = [
            {
                "from_space": acc["from_space"],
                "to_space": acc["to_space"],
                "weight": acc["weight"],
                "distinct_targets": len(acc["targets"]),
                "distinct_callers": len(acc["callers"]),
                "min_confidence": round(acc["min_confidence"], 3),
                # An edge carrying any non-`ast` provenance is a guess, and a
                # guess must be visibly a guess. The UI dashes these rather than
                # recolouring them, so the signal is not colour-alone.
                "inferred": acc["sources"] != {"ast"},
                "sources": sorted(acc["sources"]),
                "edge_types": sorted(acc["edge_types"]),
                "weight_by_type": dict(sorted(acc["weight_by_type"].items())),
                # A pair carries one kind or the other on the pinned corpus - 89
                # call pairs, 40 import pairs, no overlap - so the map can colour a
                # pair by kind. `edge_types` is what to check if that ever changes.
                "primary_edge_type": max(
                    acc["weight_by_type"].items(), key=lambda kv: (kv[1], kv[0])
                )[0],
                "evidence": acc["examples"],
            }
            for acc in sorted(
                pairs.values(), key=lambda a: (a["from_space"], a["to_space"])
            )
        ]

        fan_out: Dict[str, int] = {s: 0 for s in members}
        fan_in: Dict[str, int] = {s: 0 for s in members}
        out_weight: Dict[str, int] = {s: 0 for s in members}
        in_weight: Dict[str, int] = {s: 0 for s in members}
        for edge in edges:
            fan_out[edge["from_space"]] += 1
            fan_in[edge["to_space"]] += 1
            out_weight[edge["from_space"]] += edge["weight"]
            in_weight[edge["to_space"]] += edge["weight"]

        statuses = dict(self._read_each(members, self.store.read_status))
        nodes = [
            {
                "space_id": space_id,
                "fan_out": fan_out[space_id],
                "fan_in": fan_in[space_id],
                "outbound_edges": out_weight[space_id],
                "inbound_edges": in_weight[space_id],
                "pending_edges": pending_by_space[space_id],
                "ingested": space_id in ingested,
                "component_count": _component_count(statuses[space_id]),
                "last_commit_sha": (
                    statuses[space_id].last_commit_sha if statuses[space_id] else None
                ),
            }
            for space_id in members
        ]

        callers = [n["fan_out"] for n in nodes if n["fan_out"]]
        return {
            "hyperspace": {
                "id": hyperspace.id,
                "name": hyperspace.name,
                "description": hyperspace.description,
            },
            "nodes": nodes,
            "edges": edges,
            "stats": {
                "spaces": len(nodes),
                "spaces_ingested": sum(1 for n in nodes if n["ingested"]),
                "space_pairs": len(edges),
                # `resolved_edges` is every kind; the per-type split is what to
                # read. Lumping them reported 628 "calls" that were 233 calls plus
                # 395 imports, and 4165 "pending" that were 45 calls plus 4120
                # imports to third-party packages no repository here provides.
                "resolved_edges": outbound_total,
                "resolved_by_type": resolved_by_type,
                "pending_edges": sum(pending_by_space.values()),
                "pending_by_type": pending_by_type,
                "spaces_with_outbound": len(callers),
                "fan_out_median": (
                    round(statistics.median(callers), 1) if callers else 0
                ),
                "fan_out_max": max(callers) if callers else 0,
                # Resolved edges leaving this hyperspace's boundary: real edges,
                # not drawn here because one endpoint is not a node of this map.
                "edges_out_of_scope": out_of_scope,
                # Endpoints that name no space at all. The map's integrity number.
                "dangling_endpoints": dangling,
                # Knowledge bases opened, as elsewhere in the codebase. The map
                # is built from edge shards and status markers, so it is zero:
                # edges are sharded per space precisely so a consumer can read
                # them without loading graphs.
                "space_reads": 0,
            },
        }

    # --- (iii) space detail ------------------------------------------------

    def space_detail(
        self, space_id: str, component_limit: int = 500, edge_limit: int = 2000
    ) -> Dict[str, Any]:
        """One space: its components, and its edges in every `EDGE_TYPES` bucket -
        the code populations (`CALLS`/`INHERITS`/`HANDLED_BY` plus the shard's
        `CALLS_REMOTE`/`IMPORTS`) and the doc populations (`CONTAINS`/`REFERENCES`/
        `DESCRIBED_BY` from the knowledge base, `DOCUMENTS`/`REFERENCES_REMOTE`
        from the shard).

        Exactly one `knowledge_base.json` read, plus the space's own small
        objects (`overview.md`, `status.json`, its edge shard, and the LIST that
        names who calls in).
        """
        kb = self.store.read_knowledge_base(space_id)
        if kb is None:
            raise UnknownSpace(f"No such space, or it has no knowledge base: {space_id}")

        by_id = {c.id: c for c in kb.components}
        components = sorted(
            kb.components, key=lambda c: (c.file_path, c.start_line, c.qualified_name)
        )

        calls = [
            _edge(by_id, caller_id, callee_id, "CALLS", source="ast", confidence=1.0)
            for caller_id, callee_ids in sorted(kb.call_graph.items())
            for callee_id in callee_ids
        ]
        handled_by = [
            _edge(by_id, route_id, handler_id, "HANDLED_BY", source="ast", confidence=1.0)
            for route_id, handler_ids in sorted(kb.handled_by.items())
            for handler_id in handler_ids
        ]
        inherits = self._inherits_edges(kb, by_id)

        # The doc tier's intra-space adjacency, reported exactly as CALLS
        # is - these resolved populations are persisted into the knowledge
        # base, and leaving them unread drew a fully ingested doc space as empty
        # (the UI derives graph nodes from the edge set, so unreported adjacency
        # is an unreported page tree).
        contains = [
            _edge(by_id, parent_id, child_id, "CONTAINS", source="ast", confidence=1.0)
            for parent_id, child_ids in sorted(kb.contains.items())
            for child_id in child_ids
        ]
        references = [
            _edge(by_id, page_id, target_id, "REFERENCES", source="ast", confidence=1.0)
            for page_id, target_ids in sorted(kb.references.items())
            for target_id in target_ids
        ]
        described_by = [
            _edge(by_id, subject_id, description_id, "DESCRIBED_BY",
                  source="ast", confidence=1.0)
            for subject_id, description_ids in sorted(kb.described_by.items())
            for description_id in description_ids
        ]

        shard = self.store.read_cross_repo_edges(space_id)
        # `to_name` is deliberately absent: the target is a component in *another*
        # space, so naming it would mean reading that space's knowledge base -
        # one extra read per distinct neighbour on a page that is otherwise a
        # single read. `to_id` is already legible (a route ID is its HTTP
        # contract) and `to_space` is enough to link through to that space's page.
        shard_rows = [
            {
                "edge_type": edge.edge_type,
                "from_id": edge.from_id,
                "from_name": (
                    by_id[edge.from_id].qualified_name
                    if edge.from_id in by_id else None
                ),
                "from_resolved": edge.from_id in by_id,
                "to_id": edge.to_id,
                "to_space": space_of(edge.to_id) if edge.to_id else None,
                # Resolved means the edge has a target at all. A pending edge
                # records that a seam exists and names no component.
                "to_resolved": edge.to_id is not None,
                "pending": edge.pending,
                "source": edge.source,
                "confidence": edge.confidence,
                "evidence": edge.evidence,
            }
            for edge in (shard.edges if shard else [])
        ]
        # Split on the edge's own type. Dumping the whole shard into CALLS_REMOTE
        # reported 85 of seat-service's 94 shard edges as HTTP calls when they were
        # third-party imports.
        by_edge_type: Dict[str, List[Dict[str, Any]]] = {
            name: [] for name in SHARD_EDGE_TYPES
        }
        for row in shard_rows:
            by_edge_type.setdefault(row["edge_type"], []).append(row)

        overview = self.store.read_overview(space_id)
        status = self.store.read_status(space_id)

        by_type: Dict[str, int] = {}
        by_language: Dict[str, int] = {}
        for component in kb.components:
            by_type[component.type] = by_type.get(component.type, 0) + 1
            by_language[component.language] = by_language.get(component.language, 0) + 1

        edge_groups = {
            "CALLS": calls,
            "INHERITS": inherits,
            "HANDLED_BY": handled_by,
            "CONTAINS": contains,
            "REFERENCES": references,
            "DESCRIBED_BY": described_by,
            **by_edge_type,
        }

        return {
            "space_id": space_id,
            "repo_url": kb.repo_url,
            "commit_sha": kb.commit_sha,
            "created_at": _iso(kb.created_at),
            "status": _status_dict(status),
            "overview": (
                {
                    "content": overview.content,
                    "source": overview.provenance.source,
                    "commit_sha": overview.provenance.commit_sha,
                    "generated_at": _iso(overview.provenance.generated_at),
                }
                if overview else None
            ),
            "counts": {
                "components": len(kb.components),
                "by_type": dict(sorted(by_type.items())),
                "by_language": dict(sorted(by_language.items())),
                "edges": {name: len(group) for name, group in edge_groups.items()},
                # Cross-space callers, from `LIST inbound/<space>/` - the handful
                # of spaces that call in, without opening any of them.
                "inbound_caller_spaces": len(
                    self.store.list_inbound_callers(space_id)
                ),
            },
            "inbound_caller_spaces": self.store.list_inbound_callers(space_id),
            "components": [
                _component_dict(c) for c in components[:component_limit]
            ],
            "components_truncated": len(components) > component_limit,
            "edges": {
                name: group[:edge_limit] for name, group in edge_groups.items()
            },
            "edges_truncated": {
                name: len(group) > edge_limit for name, group in edge_groups.items()
            },
            "edge_types": list(EDGE_TYPES),
            "space_reads": 1,
        }

    # --- (vii) one component and its call graph ---------------------------

    def component_detail(self, component_id: str) -> Dict[str, Any]:
        """One component, with who calls it and what it calls.

        Answers "who calls X", which similarity ranking cannot: callers are a graph
        fact. Read from `call_graph`, `reverse_index.json`, this space's edge shard
        and the `inbound/` fragments - 3 + K objects for K calling spaces, and no
        other space's knowledge base.

        `DOCUMENTS` edges and `documented_by` annotations ride in those same two
        objects but are a separate population, so they get their own two
        buckets: a page that describes a route is not one of its callers, and a
        view that showed it as one would be reporting prose as coupling.
        """
        space_id = space_of(component_id)
        if space_id is None:
            raise UnknownComponent(
                f"Not a component id: {component_id!r}. Expected <space_id>::<qualified_name>."
            )
        if space_id not in set(self.store.list_spaces()):
            raise UnknownSpace(f"Unknown space_id: {space_id}")

        kb = self.store.read_knowledge_base(space_id)
        if kb is None:
            raise UnknownComponent(f"No knowledge base for space {space_id}")

        by_id = {c.id: c for c in kb.components}
        component = by_id.get(component_id)
        if component is None:
            raise UnknownComponent(
                f"No component {component_id} in space {space_id}"
            )

        # A target in this space resolves to a full row; one elsewhere is named and
        # linked, because opening its space would make this view corpus-sized.
        def ref(target_id: str) -> Dict[str, Any]:
            local = by_id.get(target_id)
            if local is not None:
                return {**_component_dict(local), "resolved": True}
            return {
                "id": target_id,
                "space_id": space_of(target_id),
                "qualified_name": target_id.split("::", 1)[-1],
                "resolved": False,
            }

        calls_out = [ref(t) for t in kb.call_graph.get(component_id, [])]

        reverse = self.store.read_reverse_index(space_id)
        called_by = [
            ref(caller)
            for caller in (reverse.callers.get(component_id, []) if reverse else [])
        ]

        shard = self.store.read_cross_repo_edges(space_id)

        def outbound(edge: CrossRepoEdge) -> Dict[str, Any]:
            return {
                "to_id": edge.to_id,
                "to_space": space_of(edge.to_id) if edge.to_id else None,
                "pending": edge.to_id is None,
                "edge_type": edge.edge_type,
                "confidence": edge.confidence,
                "source": edge.source,
                "evidence": edge.evidence,
                "match": edge.match.model_dump() if edge.match else None,
            }

        # `DOCUMENTS` is a separate edge population: a page that
        # describes a route is not a caller of it, and summing the two would
        # report prose as coupling. Same row shape, own bucket - the split is
        # here rather than in the UI so no consumer can re-merge them.
        # `REFERENCES_REMOTE` (doc->doc) is a third bucket - a page
        # linking a sibling doc page is neither a code call nor a DOCUMENTS
        # assertion about a code service.
        calls_remote = [outbound(edge) for edge in (shard.edges if shard else [])
            if edge.from_id == component_id and edge.edge_type not in DOC_EDGE_TYPES
        ]
        documents = [outbound(edge) for edge in (shard.edges if shard else [])
            if edge.from_id == component_id and edge.edge_type == "DOCUMENTS"
        ]
        references = [outbound(edge) for edge in (shard.edges if shard else [])
            if edge.from_id == component_id and edge.edge_type == "REFERENCES_REMOTE"
        ]

        # Only the spaces that actually call into this one, from the fragment list.
        callers_elsewhere = [
            caller for callee, caller in self.store.list_inbound_fragments()
            if callee == space_id
        ]
        called_by_remote: List[Dict[str, Any]] = []
        documented_by: List[Dict[str, Any]] = []
        referenced_by: List[Dict[str, Any]] = []
        provisioned_by: List[Dict[str, Any]] = []
        for caller_space, fragment in self._read_each(
            callers_elsewhere, lambda cs: self.store.read_inbound_edges(space_id, cs)
        ):
            for edge in (fragment.edges if fragment else []):
                if edge.to_id != component_id:
                    continue
                row: Dict[str, Any] = {
                    "from_id": edge.from_id,
                    "from_space": space_of(edge.from_id) or caller_space,
                    "edge_type": edge.edge_type,
                    "confidence": edge.confidence,
                    "source": edge.source,
                    "evidence": edge.evidence,
                }
                # The other side of the same split: a documenting page arrives in
                # the very object cross-space callers arrive in, so it has to be
                # routed out here or it reads as a caller.
                # REFERENCES_REMOTE fragment edges go into their own bucket
                # (referenced_by), leaving called_by_remote/documented_by untouched.
                if edge.edge_type == "DOCUMENTS":
                    documented_by.append(row)
                elif edge.edge_type == "REFERENCES_REMOTE":
                    referenced_by.append(row)
                else:
                    called_by_remote.append(row)
            # A space-level association names no component (it cannot: a bare
            # service mention has no target), so it belongs to every component in
            # the space it is about - reported beside the component-level edges
            # under its own type rather than invented into one.
            for note in (fragment.documented_by if fragment else []):
                if note.to_space != space_id:
                    continue
                documented_by.append({
                    "from_id": note.from_id,
                    "from_space": space_of(note.from_id) or caller_space,
                    "edge_type": "DOCUMENTED_BY",
                    # Explicitly null, not absent: one bucket holds both
                    # populations, so a consumer iterating it must not have to
                    # branch on key presence. `DocumentedBy` carries no
                    # confidence and must not gain one - a bare service mention
                    # is a human label with nothing to score, and a fabricated
                    # 1.0 would read as a measured match.
                    "confidence": None,
                    "source": note.source,
                    "evidence": note.evidence,
                })
            # The infra half of the same shape - the resources that provision
            # the service this component belongs to. Space-level, so every component
            # in the space carries it, under its own type.
            for provision in (fragment.provisioned_by if fragment else []):
                if provision.to_space != space_id:
                    continue
                provisioned_by.append({
                    "from_id": provision.from_id,
                    "from_space": space_of(provision.from_id) or caller_space,
                    "edge_type": "PROVISIONED_BY",
                    "confidence": None,
                    "source": provision.source,
                    "evidence": provision.evidence,
                })

        handled_by = [ref(t) for t in kb.handled_by.get(component_id, [])]
        inherits = [
            edge for edge in self._inherits_edges(kb, by_id)
            if edge["from_id"] == component_id
        ]

        # The component's place in the doc tree - parent, children, and
        # the DESCRIBED_BY pair - from the knowledge base this view already has
        # open. The hierarchy is on the space page's graph, which left it
        # visible in exactly one place; orienting from a page meant leaving it.
        # Parent and describer are reverse scans over the same small maps, so no
        # extra object is read and `space_reads` stays 3 + K. `described_by`
        # here is the collection <-> description-component pair, a
        # population apart from `documented_by` above, which is prose about
        # *code*.
        contains = [ref(child_id) for child_id in kb.contains.get(component_id, [])]
        contained_by = [
            ref(parent_id)
            for parent_id, child_ids in sorted(kb.contains.items())
            if component_id in child_ids
        ]
        described_by = [ref(d) for d in kb.described_by.get(component_id, [])]
        describes = [
            ref(subject_id)
            for subject_id, description_ids in sorted(kb.described_by.items())
            if component_id in description_ids
        ]

        return {
            "component": _component_dict(component),
            "space_id": space_id,
            "calls_out": calls_out,
            "called_by": called_by,
            "calls_remote": calls_remote,
            "called_by_remote": called_by_remote,
            "documents": documents,
            "documented_by": documented_by,
            "provisioned_by": provisioned_by,
            "references": references,
            "referenced_by": referenced_by,
            "contains": contains,
            "contained_by": contained_by,
            "describes": describes,
            "described_by": described_by,
            "handled_by": handled_by,
            "inherits": inherits,
            "counts": {
                "calls_out": len(calls_out),
                "called_by": len(called_by),
                "calls_remote": len(calls_remote),
                "called_by_remote": len(called_by_remote),
                "documents": len(documents),
                "documented_by": len(documented_by),
                "provisioned_by": len(provisioned_by),
                "references": len(references),
                "referenced_by": len(referenced_by),
                "contains": len(contains),
                "contained_by": len(contained_by),
                "describes": len(describes),
                "described_by": len(described_by),
                "handled_by": len(handled_by),
                "inherits": len(inherits),
            },
            # 1 KB + 1 reverse index + 1 shard + one fragment per calling space.
            "space_reads": 3 + len(callers_elsewhere),
        }

    @staticmethod
    def _inherits_edges(
        kb: KnowledgeBase, by_id: Dict[str, Component]
    ) -> List[Dict[str, Any]]:
        """`INHERITS` edges, exactly as `knowledge_base.json` holds them.

        `Class -> INHERITS -> Class` is a first-class AST edge, but the keyspace
        persists no resolved `INHERITS` adjacency: the resolved `call_graph`
        "keeps only CALLS (INHERITS is discarded)" (`RawEdge`), so the only stored
        form is the raw extracted edge, whose `to_name` is the superclass symbol
        *as written in the source*.

        So this reports what is stored and no more. The target is linked when the
        raw name is already a component ID under the ID rule
        (`<space_id>::<qualified_name>`, with no discriminator on a class);
        otherwise the edge is returned with `to_resolved: false` and the raw
        symbol. Name-resolving superclasses here would be inventing an
        unspecified resolver, in a read-only view.
        """
        edges: List[Dict[str, Any]] = []
        for raw in kb.extracted_edges:
            if raw.edge_type != "INHERITS":
                continue
            candidate_id = f"{kb.space_id}::{raw.to_name}"
            target = by_id.get(candidate_id)
            from_component = by_id.get(raw.from_id) if raw.from_id else None
            edges.append({
                "edge_type": "INHERITS",
                "from_id": raw.from_id,
                "from_name": (
                    from_component.qualified_name if from_component else raw.from_name
                ),
                "from_resolved": from_component is not None,
                "to_id": target.id if target else None,
                "to_name": target.qualified_name if target else raw.to_name,
                "to_resolved": target is not None,
                "source": "ast",
                "confidence": 1.0,
                "evidence": None,
            })
        return sorted(edges, key=lambda e: (e["from_name"] or "", e["to_name"] or ""))

    # --- (iv) flat inventory across every space ---------------------------

    def components(
        self,
        space_ids: Optional[Sequence[str]] = None,
        component_type: Optional[str] = None,
        language: Optional[str] = None,
        offset: int = 0,
        limit: int = 100,
    ) -> Dict[str, Any]:
        """The flat list across all spaces and components.

        Genuinely O(spaces in scope): a corpus-wide inventory has nowhere else to
        look. But one space is held at a time and only the requested page
        survives each iteration, so peak memory is one knowledge base - the same
        bound `search_components` keeps.
        """
        scope = self._resolve_scope(space_ids)
        window_end = offset + limit
        page: List[Dict[str, Any]] = []
        total = 0
        reads = 0

        for space_id, kb in self._read_each(scope, self.store.read_knowledge_base):
            reads += 1
            if kb is None:
                continue
            matching = sorted(
                (
                    c for c in kb.components
                    if (not component_type or c.type == component_type)
                    and (not language or c.language == language)
                ),
                key=lambda c: (c.space_id, c.file_path, c.start_line, c.qualified_name),
            )
            for component in matching:
                index = total
                total += 1
                if offset <= index < window_end:
                    page.append(_component_dict(component))
            # This space's components go out of scope here.

        return {
            "components": page,
            "total": total,
            "offset": offset,
            "limit": limit,
            "returned": len(page),
            "truncated": total > offset + len(page),
            "spaces_in_scope": list(scope),
            "space_reads": reads,
            "filters": {
                "space_ids": list(space_ids) if space_ids else None,
                "component_type": component_type,
                "language": language,
            },
        }

    # --- shared -----------------------------------------------------------

    def spaces(self) -> Dict[str, Any]:
        """Every ingested space with its commit marker - a LIST plus `status.json`.

        No knowledge base is opened, so this stays flat in corpus size: the
        component count comes from the per-run stats `status.json` records.
        """
        space_ids = sorted(self.store.list_spaces())
        memberships = self._memberships()
        items = []
        for space_id, status in self._read_each(space_ids, self.store.read_status):
            items.append({
                "space_id": space_id,
                "hyperspaces": memberships.get(space_id, []),
                "component_count": _component_count(status),
                **_status_dict(status),
            })
        return {"spaces": items, "count": len(items), "space_reads": 0}

    def _memberships(self) -> Dict[str, List[str]]:
        """space_id -> the hyperspaces that name it (its linking boundaries)."""
        memberships: Dict[str, List[str]] = {}
        for hyperspace_id in self.store.list_hyperspaces():
            hyperspace = self.store.read_hyperspace(hyperspace_id)
            if hyperspace is None:
                continue
            for space_id in hyperspace.space_ids:
                memberships.setdefault(space_id, []).append(hyperspace.id)
        return memberships

    def _read_each(
        self, keys: Sequence[str], read: Callable[[str], Any]
    ) -> Iterator[Tuple[str, Any]]:
        """`read_ahead` bound to this reader's window. See its docstring."""
        return read_ahead(keys, read, self._read_window)

    def _resolve_scope(self, space_ids: Optional[Sequence[str]]) -> List[str]:
        """The spaces a corpus-wide view should read, rejecting unknown ones.

        Decided from a LIST, so a typo is rejected without opening a knowledge
        base. An unknown space is a caller mistake, not an empty result: dropping
        it silently would read as "that repository has no code".
        """
        known = sorted(self.store.list_spaces())
        if not space_ids:
            return known
        unknown = sorted({s for s in space_ids if s not in set(known)})
        if unknown:
            raise UnknownSpace(f"Unknown space_id(s): {', '.join(unknown)}")
        return list(dict.fromkeys(space_ids))

    def summary(self) -> Dict[str, Any]:
        """Headline counts for the UI's landing pane. LISTs and small objects only."""
        space_ids = sorted(self.store.list_spaces())
        hyperspace_ids = self.store.list_hyperspaces()
        components = 0
        for _, status in self._read_each(space_ids, self.store.read_status):
            components += _component_count(status) or 0
        return {
            "spaces": len(space_ids),
            "hyperspaces": len(hyperspace_ids),
            "components": components,
            "semantic_search_available": self._vector_index is not None,
            "semantic_search_reason": self._semantic_unavailable,
            "read_only": True,
            # The operator-configured wiki base, verbatim (None when the
            # deployment has no wiki). The frontend joins its *origin* with a doc
            # component's site-rooted `file_path` - the value here typically ends
            # in `/wiki` while every page path starts with `/wiki/`, so the join
            # must not be a concatenation, and doing it client-side keeps that
            # rule in one place.
            "confluence_url": self.config.confluence_url,
        }


# --- serialization helpers -------------------------------------------------


def _iso(value: Any) -> Optional[str]:
    return value.isoformat() if value is not None else None


def _component_count(status: Optional[IngestionStatus]) -> Optional[int]:
    if status is None:
        return None
    value = status.stats.get("components")
    return value if isinstance(value, int) else None


def _status_dict(status: Optional[IngestionStatus]) -> Dict[str, Any]:
    if status is None:
        return {
            "repo_url": None,
            "last_commit_sha": None,
            "last_ingested_at": None,
            "ingest_status": None,
            "error_message": None,
        }
    return {
        "repo_url": status.repo_url,
        "last_commit_sha": status.last_commit_sha,
        "last_ingested_at": _iso(status.last_ingested_at),
        "ingest_status": status.status,
        "error_message": status.error_message,
    }


def _component_dict(component: Component) -> Dict[str, Any]:
    payload = {
        "id": component.id,
        "space_id": component.space_id,
        "type": component.type,
        "name": component.name,
        "qualified_name": component.qualified_name,
        "file_path": component.file_path,
        "start_line": component.start_line,
        "end_line": component.end_line,
        "language": component.language,
        "signature": component.signature,
        "docstring": component.docstring,
        "summary": component.summary,
    }
    # Route components only: the serving framework is what makes an
    # endpoint's node interpretable beyond its path.
    if component.framework:
        payload["framework"] = component.framework
    if component.summary_provenance:
        payload["summary_source"] = component.summary_provenance.source
        payload["summary_commit_sha"] = component.summary_provenance.commit_sha
    return payload


def _edge(
    by_id: Dict[str, Component],
    from_id: str,
    to_id: str,
    edge_type: str,
    source: str,
    confidence: float,
) -> Dict[str, Any]:
    """One resolved intra-space edge, with both endpoints named where possible."""
    from_component = by_id.get(from_id)
    to_component = by_id.get(to_id)
    return {
        "edge_type": edge_type,
        "from_id": from_id,
        "from_name": from_component.qualified_name if from_component else None,
        "from_resolved": from_component is not None,
        "to_id": to_id,
        "to_name": to_component.qualified_name if to_component else None,
        "to_resolved": to_component is not None,
        "source": source,
        "confidence": confidence,
        "evidence": None,
    }
