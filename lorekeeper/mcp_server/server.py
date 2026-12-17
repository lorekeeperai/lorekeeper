"""
MCP server for Lorekeeper - exposes knowledge base to AI coding agents.
Implements tools for semantic search, graph traversal, and component lookup.

The tool surface (`MCP_TOOLS`) is the contract: advertised names are what an agent
sees, and `TOOL_METHODS` maps each one onto the method that answers it. Transport
is stdio (the only one agent hosts speak today); `serve_stdio` runs until the
client closes the stream.
"""

import asyncio
import copy
import json
import logging
import sys
import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Protocol, Set, Tuple, cast
from pathlib import Path

from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import (CODE_COMPONENT_TYPES,
    Component,
    CrossRepoEdge,
    CrossRepoEdges,
    DOC_COMPONENT_TYPES,
    DocumentPage,
    HttpMatch,
    InboundEdges,
    Hyperspace,
    IngestionStatus,
    KnowledgeBase,
    PageMatch,
    ReverseIndex,
    SpaceDeclarations,
    SpaceOverview,
    embedding_pin_conflict,
    embedding_pin_missing_warning,
)
from lorekeeper.ingestion.documents.base import (GENRE_VOCABULARY,
    split_chunk_key,
)
from lorekeeper.storage.s3_storage import S3Storage
from lorekeeper.storage.embeddings import (EmbeddingGenerator,
    S3VectorsClient,
    VectorHit,
)
# TraversalResult is still needed: _serialize_tree rebuilds the nested tree
# from it. cosine_similarity is not - the in-memory scan it served was replaced
# with a real S3 Vectors query, so nothing ranks vectors in this process any more.
from lorekeeper.query.graph_traversal import TraversalResult, space_of
from lorekeeper.query.lazy_graph import RequestGraph
from lorekeeper.cross_repo.client_detector import render_http_target

logger = logging.getLogger(__name__)

SERVER_NAME = "lorekeeper"
SERVER_VERSION = "0.1.0"


class ToolError(Exception):
    """
    A tool could not answer, and says why.

    One shape for every tool: an unknown space, a missing component and an
    unconfigured store all arrive as `{"error": {"code", "message", ...}}` with
    the protocol's `isError` set. Previously some tools returned `[]`/`None`
    (indistinguishable from "this code does not exist") while others returned an
    ad-hoc in-band `{"error": ...}`.
    """

    code = "tool_error"

    def __init__(self, message: str, **details: Any):
        super().__init__(message)
        self.details = details

    def as_dict(self) -> Dict[str, Any]:
        return {"error": {"code": self.code, "message": str(self), **self.details}}


class UnknownSpaceError(ToolError):
    """A requested space_id is not present in the knowledge base."""

    code = "unknown_space"


class UnknownComponentError(ToolError):
    """A requested component_id is not present in the knowledge base."""

    code = "unknown_component"


class NoKnowledgeBaseError(ToolError):
    """No knowledge base is loaded, so no answer is possible (not "no results")."""

    code = "no_knowledge_base"


class InvalidArgumentError(ToolError):
    """An argument was outside the tool's documented domain."""

    code = "invalid_argument"


ERROR_SCHEMA = {
    "type": "object",
    "description": ("Returned with isError=true when a tool cannot answer. `code` is one of "
        "unknown_space, unknown_component, no_knowledge_base, invalid_argument, "
        "unknown_tool, internal_error. An empty result set is NOT an error - it "
        "means no match was found."
    ),
    "properties": {
        "error": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "message": {"type": "string"},
            },
            "required": ["code", "message"],
        }
    },
    "required": ["error"],
}


#: Node types `search_code` may return, and the doc types it must not. A doc
#: space in scope must not answer a code search, and the semantic pass's
#: `kind="component"` filter cannot help the substring fallback, which never
#: reaches the index. Both come from the schema's own vocabulary - the advertised
#: enum below is built from the same set, so the tool cannot advertise a type the
#: filter drops.
_CODE_TYPES = CODE_COMPONENT_TYPES
_DOC_TYPES = DOC_COMPONENT_TYPES


class KnowledgeStore(Protocol):
    """The read surface the MCP server needs from a backing store.

    `S3Storage` and `LocalStorage` both satisfy it, so the server runs against S3
    or a local directory with no code change. `list_spaces` and
    `list_inbound_callers` are listings rather than reads: they let the server
    reject an unknown space, and find the spaces that call into one, without
    opening a single knowledge base.
    """

    def list_spaces(self) -> List[str]: ...
    def read_knowledge_base(self, space_id: str) -> Optional[KnowledgeBase]: ...
    # The boot-time embedding-pin gate reads every hyperspace record
    # before the server answers anything - records, never knowledge bases.
    def list_hyperspaces(self) -> list[str]: ...
    def read_hyperspace(self, hyperspace_id: str) -> Hyperspace | None: ...
    # The declared identities alone, off the 4 KB prefix - what `space_kind`
    # and `related_to` resolution read, at one ranged read per space in scope.
    def read_declarations(self, space_id: str) -> Optional[SpaceDeclarations]: ...
    # A doc space's page bodies and manifest of record. `get_document`
    # serves the body straight from the store, with no Confluence call.
    def read_document(self, space_id: str, page_id: str) -> Optional[DocumentPage]: ...
    def read_source(self, space_id: str) -> Optional[Dict[str, Any]]: ...
    # No vector reader is declared: S3 Vectors is the only place a vector is
    # stored, so neither backend has one to satisfy.
    # Both names read the per-space shard; there is
    # no store-wide edge document any more, so neither is argument-free.
    def read_cross_repo_edges(self, space_id: str) -> Optional[CrossRepoEdges]: ...
    def read_space_cross_repo_edges(self, space_id: str
    ) -> Optional[CrossRepoEdges]: ...
    def read_reverse_index(self, space_id: str) -> Optional[ReverseIndex]: ...
    def list_inbound_callers(self, callee_space: str) -> List[str]: ...
    def read_status(self, space_id: str) -> Optional[IngestionStatus]: ...
    def read_reverse_index(self, space_id: str) -> Optional[ReverseIndex]: ...
    def list_inbound_callers(self, callee_space: str) -> List[str]: ...
    def read_inbound_edges(self, callee_space: str, caller_space: str
    ) -> Optional[InboundEdges]: ...


def _seam_status(edge: CrossRepoEdge) -> str:
    """`unresolved` or `pending` for an untargeted HTTP edge, off stored fields only.

    A placeholder host is unresolved - except one the link-time resolver rebuilt to an
    in-scope service with no such route: U12 persists that edge with the hole still as
    its `match` (so a re-link re-resolves it) and `source: inferred`, and until U14 the
    hole made `seams` call it unresolved while its evidence said `pending:`. The source
    is the stored record of the rebuild; nothing is resolved or inferred here.
    """
    match = edge.match
    if not isinstance(match, HttpMatch) or not match.placeholder:
        return "pending"
    return "pending" if edge.source == "inferred" else "unresolved"


class LorekeeperMCPServer:
    """
    MCP server exposing the Lorekeeper knowledge base to AI agents.

    Holds **no graph state between requests**. Every tool opens a
    `RequestGraph`, reads only the spaces that answering needs, and discards it.
    That removes the eviction/TTL/invalidation problem of the previous warm
    `kb_cache` rather than solving it: because nothing is retained, a space
    re-ingested between two queries is reflected in the second one with no
    restart and no invalidation step, and a one-component lookup no longer pays
    for the whole corpus.

    The only state that survives a request is the config, the store handle and
    the query embedder - a client object, not data, so it cannot go stale.
    """

    def __init__(self,
        config: LorekeeperConfig,
        storage: Optional[KnowledgeStore] = None,
        space_scope: Optional[List[str]] = None,
    ):
        """
        Initialize MCP server.

        Args:
            config: Lorekeeper configuration
            storage: Backing store. Defaults to S3 when a bucket is configured;
                pass a `LocalStorage` to serve from a local directory instead.
            space_scope: Restrict every tool to these spaces. A scoping list in
                the sense that "a Hyperspace names a set of spaces that
                *may* be queried together - it is a scoping list, not an
                instruction to load them all up front"), so naming spaces here
                costs nothing until a query touches one.
        """
        self.config = config
        if storage is not None:
            self.storage: Optional[KnowledgeStore] = storage
        else:
            self.storage = S3Storage(bucket_name=config.s3_kb_bucket,
                region=config.aws_region,
                profile=config.aws_profile,
                cache_bytes=config.kb_cache_bytes,
                list_reuse_seconds=config.kb_list_reuse_seconds,
            ) if config.s3_kb_bucket else None

        self.space_scope = list(space_scope) if space_scope else None

        # Semantic search is served by the S3 Vectors index, not by
        # vectors held here. The server holds NO vectors at all: a query embeds
        # the question, asks the index for top-K seed IDs with its filters
        # evaluated server-side, and joins those IDs back to structure. Absent an
        # index, search_components degrades to substring matching.
        self.vector_index: Optional[S3VectorsClient] = (S3VectorsClient(vector_bucket=config.s3_vector_bucket,
                index_name=config.vector_index_name,
                region=config.aws_region,
                profile=config.aws_profile,
            )
            if config.s3_vector_bucket else None
        )
        # No overview cache either. `self.overviews` used to persist across requests on
        # the grounds that an overview is a few KB and there is one per space, so
        # the dict was bounded by the number of spaces. Bounded was never the defect
        # of the old kb_cache; never invalidated was, and this one had the same
        # hole: on 2026-10-09 a `--force` re-ingest at the same commit
        # replaced a space's heuristic inventory with LLM prose and a running
        # server kept serving the inventory, while `list_repositories` beside it
        # read the fresh status. Overviews are now read per request like every
        # other object, and `search_spaces` holds the ones it reads for one call.
        # The query embedder is built lazily on first use and reused: it is a
        # Bedrock client, so it holds no knowledge-base data.
        self._embedder: Optional[EmbeddingGenerator] = None
        # Tool calls run on worker threads; two first searches must not
        # build two embedders.
        self._embedder_lock = threading.Lock()
        # The same question embeds to the same vector (verified byte-for-
        # byte), and agents repeat queries across a session; a bounded memo saves
        # the Bedrock round trip. Bounded and copied on the way out.
        self._query_vectors: "OrderedDict[str, List[float]]" = OrderedDict()
        self._query_vectors_size = max(0, int(getattr(config, "query_embedding_cache_size", 256)))

    def _scope(self, include_docs: bool = False) -> RequestGraph:
        """
        Open a working set for one request.

        Args:
            include_docs: Whether DOCUMENTS edges may enter this working set.
                Every other tool leaves it False, so the graph they
                walk is the code graph and nothing about it moved.

        Raises:
            NoKnowledgeBaseError: no store is configured, so "no results" would
                mean "not connected" rather than "this code does not exist".
        """
        if not self.storage:
            raise NoKnowledgeBaseError("No knowledge store is configured: set LOREKEEPER_S3_KB_BUCKET or "
                "serve a local directory with --local-dir"
            )
        return RequestGraph(self.storage, include_docs=include_docs)

    def available_spaces(self) -> List[str]:
        """Spaces this server will answer about: the store's, narrowed by scope."""
        if not self.storage:
            return []
        known = sorted(self.storage.list_spaces())
        if self.space_scope is None:
            return known
        allowed = set(self.space_scope)
        return [sid for sid in known if sid in allowed]

    # MERGE NOTE: the eager `load_knowledge_bases` +
    # `_rebuild_traverser` pair that used to sit here is deliberately gone. It read
    # every space's knowledge base (and every space's edge shard) at
    # boot and held one process-wide traverser - exactly the "eager-load every space
    # in the bucket" cost lazy loading exists to remove. Its two jobs are preserved, not
    # dropped: per-space edge shards are folded in by RequestGraph._fold_outbound as
    # a space is crossed into, and overviews are read on demand in
    # get_space_overview/search_spaces. Scope is now per request, via `_scope()`.

    def _require_spaces(self, space_ids: Optional[List[str]], graph: RequestGraph
    ) -> List[str]:
        """
        Resolve the spaces a request should search, rejecting unknown ones.

        Decided from a **listing**, so a typo is still rejected without reading a
        knowledge base. A space_id the store does not have is a caller mistake
        (typo, stale config), not an empty result: silently dropping it and
        returning `[]` reads as "this code does not exist".
        """
        known = graph.space_ids()
        if self.space_scope is not None:
            allowed = set(self.space_scope)
            known = [sid for sid in known if sid in allowed]

        if not known:
            raise NoKnowledgeBaseError("The knowledge store holds no spaces; nothing can be searched",
                loaded_space_ids=[],
            )

        if not space_ids:
            return known

        unknown = [sid for sid in space_ids if sid not in known]
        if unknown:
            raise UnknownSpaceError(f"Unknown space_id(s): {', '.join(sorted(unknown))}",
                unknown_space_ids=sorted(unknown),
                known_space_ids=known,
            )
        return list(dict.fromkeys(space_ids))

    async def search_components(self,
        query: str,
        space_ids: Optional[List[str]] = None,
        component_type: Optional[str] = None,
        limit: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Search for components matching query.

        Semantic path: embed the query, ask the S3 Vectors index for
        top-K seed IDs with ``space_id``/``type``/``kind`` pushed in as a metadata
        filter, then join those IDs back to structure. Only ``limit`` vectors are
        ever considered here - the candidate walk happens inside the index, so
        neither the corpus nor a single space's vectors are loaded to answer a
        query.

        Every requested space that the semantic pass did not answer is then
        substring-searched, and the coverage block says which spaces got which
        treatment. Returning top-K out of whichever spaces happened to be indexed -
        with no fallback for the others and no coverage report - was the defect.

        MERGE NOTE: "does this space have vectors?" used to be decided
        by consulting a resident per-component embedding dict, since deleted
        (vectors live only in S3 Vectors; the server holds none - that is what
        makes ``query_tier_resident_bytes`` 0). Coverage is therefore derived from
        the index *response* instead of from resident state: a requested space with
        at least one returned seed was answered semantically, the rest fall back.
        Both properties survive - no vectors are held, and no space is silently
        left unanswered or reported as searched when it was not.


        Args:
            query: Search query
            space_ids: Optional list of space IDs to search
            component_type: Optional component type filter
            limit: Maximum results to return; omitted, the configured
                ``search_code_default_limit``

        Reads the spaces concurrently through `RequestGraph.scan_spaces`
        and keeps only the best `limit` hits from each pass, merging and trimming
        one space before the next is handed over - so peak memory is the store's
        read window of knowledge bases rather than the whole corpus, and results,
        order and `space_reads` are exactly a serial scan's. An unfiltered search
        still *reads* every space in scope - a substring scan has nowhere else to
        look without vectors in a real index - but it no longer *holds*
        them, and it is never answered from stale boot-time state. Naming
        `space_ids` makes it O(spaces named).

        Returns:
            {"results": [...], "coverage": {...}}. Each result carries "match"
            ("semantic" or "substring") and, for semantic hits, a "score".
            `coverage.space_reads` is how many knowledge bases were opened.

        Raises:
            NoKnowledgeBaseError: no store, or the store holds no spaces
            UnknownSpaceError: a requested space_id is not in the knowledge base
        """
        if limit is None:
            limit = self.config.search_code_default_limit
        graph = self._scope()
        requested = self._require_spaces(space_ids, graph)

        # --- semantic pass: ONE filtered top-K query, no resident vectors -----
        # S3 Vectors is the only place a vector is stored, so ranking is one index
        # query with its filters pushed down and `query_tier_resident_bytes` is 0.
        semantic_results: List[Dict[str, Any]] = []
        seeds_skipped_unloaded = 0
        query_vector: Optional[List[float]] = None

        if self.vector_index is not None:
            query_vector = self._embed_query(query)
            if query_vector is not None:
                # The *caller's* space filter goes into the query, not `requested`:
                # an unfiltered search asks the whole index and then reports the
                # seeds it could not join.
                semantic_results, seeds_skipped_unloaded = self._semantic_search(query_vector, limit, graph, space_ids, component_type
                )

        semantic_by_space: Dict[str, int] = {sid: 0 for sid in requested}
        for result in semantic_results:
            if result["space_id"] in semantic_by_space:
                semantic_by_space[result["space_id"]] += 1

        # --- substring pass over every space the semantic pass did not answer --
        # A space with no returned seed is not "searched semantically", whether it
        # has no vectors, no index entry, or simply lost the top-K race. Falling
        # back for it is what stops top-K out of a few spaces from being presented
        # as the whole answer.
        substring_spaces = [sid for sid in requested if not semantic_by_space[sid]]
        substring_ranked: List[tuple[int, str, Component]] = []
        per_space: List[Dict[str, Any]] = []
        candidate_count = 0
        semantic_total = 0
        substring_total = 0

        for space_id, kb in graph.scan_spaces(requested):
            if kb is None:
                per_space.append({
                    "space_id": space_id,
                    "candidates": 0,
                    "with_vectors": 0,
                    "mode": "unreadable",
                })
                continue

            candidates = [
                component
                for component in kb.components
                if (not component_type or component.type == component_type)
                and component.type in _CODE_TYPES
            ]
            candidate_count += len(candidates)
            if space_id in substring_spaces:
                mode = "substring"
                # Rank inside the loop and keep only the best `limit`, so this
                # space's components go out of scope before the next one is read -
                # that bound is the whole point of lazy reads.
                ranked = self._substring_search(candidates, query)
                substring_total += len(ranked)
                substring_ranked = self._best_substring(substring_ranked + ranked, limit
                )
            else:
                mode = "semantic"
                semantic_total += semantic_by_space[space_id]

            per_space.append({
                "space_id": space_id,
                "candidates": len(candidates),
                "semantic_hits": semantic_by_space[space_id],
                "mode": mode,
            })
            # The space's components go out of scope here; only the trimmed
            # top-`limit` survives into the next iteration.

        # Index distances and substring ranks are not on a comparable scale, so
        # they are not interleaved: ranked semantic hits first, then substring
        # hits. Only what is actually returned gets serialized.
        results = list(semantic_results[:limit])
        for _, _, component in substring_ranked[: max(0, limit - len(results))]:
            results.append(self._component_to_result(component, match="substring"))

        total_matches = semantic_total + substring_total
        semantic_spaces = [
            s["space_id"] for s in per_space if s["mode"] in ("semantic", "mixed")
        ]
        # MERGE NOTE: an exact `total_matches` used to be reported
        # because every candidate was scanned in process. topK is pushed into the
        # index, so when the semantic pass comes back full the index may hold more
        # and this process cannot know how many. Reporting `truncated` from the
        # observable total alone would then claim a complete answer, which is the
        # dishonesty coverage reporting exists to prevent - so a filled semantic page also counts
        # as truncated. `total_matches` stays a *lower bound* and says so here.
        semantic_page_full = len(semantic_results) >= limit
        return {
            "results": results,
            "coverage": {
                "spaces_requested": requested,
                "spaces_searched": [
                    s["space_id"] for s in per_space if s["mode"] != "unreadable"
                ],
                "spaces_semantic": semantic_spaces,
                "spaces_substring_only": substring_spaces,
                "semantic_query_embedded": query_vector is not None,
                "complete_semantic_coverage": len(semantic_spaces) == len(requested),
                "per_space": per_space,
                "candidates": candidate_count,
                # Lower bound: the semantic side is capped at `limit` by the index.
                "total_matches": total_matches,
                "total_matches_is_exact": not semantic_page_full,
                "returned": len(results),
                "truncated": total_matches > len(results) or semantic_page_full,
                # Seeds the index returned for spaces this server has not loaded.
                "seeds_skipped_unloaded": seeds_skipped_unloaded,
                # How many knowledge bases this one query actually opened.
                "space_reads": len(graph.space_reads),
            },
        }

    @staticmethod
    def _best_semantic(scored: List[tuple[float, Component]], limit: int
    ) -> List[tuple[float, Component]]:
        """Keep the highest-scoring `limit` hits seen so far."""
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored[:limit]

    @staticmethod
    def _best_substring(ranked: List[tuple[int, str, Component]], limit: int
    ) -> List[tuple[int, str, Component]]:
        """Keep the best-ranked `limit` hits seen so far (ties by qualified name)."""
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return ranked[:limit]

    def _embed_query(self, query: str) -> Optional[List[float]]:
        """
        Embed a query string, building the embedder lazily. Returns None on any
        failure so the caller can fall back to substring matching.

        A query is embedded as ``search_query`` against a corpus embedded as
        ``search_document`` - the asymmetry is what the retrieval quality rests on.
        """
        with self._embedder_lock:
            cached = self._query_vectors.get(query)
            if cached is not None:
                self._query_vectors.move_to_end(query)
                return list(cached)
        try:
            embedder = self.warm_embedder()
            vector = embedder.generate_embedding(query, input_type="search_query")
        except Exception as e:
            logger.warning(f"Query embedding failed, falling back to substring: {e}")
            return None
        if vector is not None and self._query_vectors_size > 0:
            with self._embedder_lock:
                self._query_vectors[query] = list(vector)
                self._query_vectors.move_to_end(query)
                while len(self._query_vectors) > self._query_vectors_size:
                    self._query_vectors.popitem(last=False)
        return vector

    def warm_embedder(self) -> EmbeddingGenerator:
        """
        Build the query embedder now rather than on the first search.

        The first `_embed_query` paid ~0.75 s constructing the Bedrock client
        and opening its connection; a boot-time build moves that off the first
        question. A client object, not data, so holding it cannot go stale.
        """
        with self._embedder_lock:
            if self._embedder is None:
                self._embedder = EmbeddingGenerator(model_id=self.config.models.embedding.id,
                    region=self.config.aws_region,
                    profile=self.config.aws_profile
                )
            return self._embedder

    def _semantic_search(self,
        query_vector: List[float],
        limit: int,
        graph: RequestGraph,
        space_ids: Optional[List[str]] = None,
        component_type: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Top-K from the vector index, joined back to the loaded components.

        The filters go *into* the query. ``kind="component"`` is not optional: it
        is what keeps the per-space overview vectors out of a fine-grained lookup.

        Returns ``(results, seeds_skipped)``. An index-returned ID naming a
        component in a space this server has not loaded is skipped and *counted*,
        rather than silently dropped: that count is the coverage gap to report.
        """
        try:
            hits: List[VectorHit] = self.vector_index.query(query_vector,
                top_k=limit,
                space_ids=space_ids,
                component_type=component_type,
                kind="component",
            )
        except Exception as e:
            logger.warning(f"Vector query failed, falling back to substring: {e}")
            return [], 0

        results: List[Dict[str, Any]] = []
        skipped = 0
        # The seeds' spaces, read together and folded in hit order - the
        # spaces and order the per-hit loop below would have read them in.
        graph.ensure_spaces([space_of(hit.id) for hit in hits])
        for hit in hits:
            component = graph.ensure_component(hit.id)
            if component is None:
                logger.debug(f"Seed {hit.id} is not in a loaded space; skipping")
                skipped += 1
                continue
            results.append(self._component_to_result(component, score=hit.score, match="semantic")
            )
        return results, skipped

    # MERGE NOTE: `_lookup_component` resolved a seed against the
    # process-wide traverser/kb_cache, both since removed. Seeds are now
    # joined through the per-request `RequestGraph.ensure_component`, which loads the
    # seed's own space on demand - so an index hit costs one space read, not a
    # preloaded corpus, and a seed naming an absent space still returns None and is
    # counted as skipped.

    def _substring_search(self, candidates: List[Component], query: str
    ) -> List[tuple[int, str, Component]]:
        """
        Case-insensitive substring match over name/qualified_name/docstring/
        signature/summary, plus the identities a component declares, ranked
        with its name, and the variable names it uses, ranked with its qualified name.

        Scans every candidate and ranks by where the query matched (exact name >
        name > qualified name > docstring/signature > summary), so the caller
        gets the best
        matches rather than an arbitrary insertion-order first-N and can report the
        true match count. Breaking at the limit mid-scan was the defect.

        Returns:
            `(rank, qualified_name, component)` triples, best match first. The
            sort key is returned with the match so hits from separately-read
            spaces can be merged without re-scoring.
        """
        query_lower = query.lower()
        ranked: List[tuple[int, str, Component]] = []

        for component in candidates:
            name = (component.name or "").lower()
            qualified = (component.qualified_name or "").lower()
            other = " ".join(filter(None, [
                component.docstring or "",
                component.signature or ""
            ])).lower()
            # The component's own description, matched at the lowest
            # rank - below every parsed field, since it is often generated prose.
            summary = (component.summary or "").lower()

            declared = [
                value.lower()
                for values in (component.declares or {}).values()
                for value in values or []
            ]
            variables = [value.lower() for value in component.variables or []]

            # Five ranks (exact name > name > qualified name > docstring/signature >
            # summary) with the declared identities beside the name and the variable
            # names beside the qualified name.
            if name == query_lower or query_lower in declared:
                rank = 4
            elif query_lower in name or any(query_lower in value for value in declared):
                rank = 3
            elif query_lower in qualified or any(query_lower in value for value in variables):
                rank = 2
            elif query_lower in other:
                rank = 1
            elif query_lower in summary:
                rank = 0
            else:
                continue

            ranked.append((rank, component.qualified_name, component))

        # Best rank first; qualified name breaks ties so the order is stable.
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return ranked

    @staticmethod
    def _component_to_result(component: Component,
        score: Optional[float] = None,
        match: str = "substring"
    ) -> Dict[str, Any]:
        """Serialize a component to the search-result dict shape."""
        provenance = component.summary_provenance
        result = {
            "id": component.id,
            "type": component.type,
            "name": component.name,
            "qualified_name": component.qualified_name,
            "file_path": component.file_path,
            "start_line": component.start_line,
            "signature": component.signature,
            "docstring": component.docstring,
            # Stated even when absent: an omitted key is indistinguishable from a
            # projection that drops prose. Never prose without its provenance.
            "summary": component.summary,
            "summary_source": provenance.source if provenance else None,
            "summary_commit_sha": provenance.commit_sha if provenance else None,
            "space_id": component.space_id,
            "language": component.language,
            "match": match
        }
        # Route components only: which framework serves the endpoint. Added
        # conditionally so a callable's result keeps the shape it already had.
        if component.framework:
            result["framework"] = component.framework
        if score is not None:
            result["score"] = round(score, 4)
        return result

    async def get_space_overview(self, space_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a space's prose overview - the answer to "what does this service do?".

        This is the graph's only coarse-grained entry point: the
        structural graph can say what a repo contains and how it connects, but
        nothing structural answers what it is *for*.

        The provenance travels with the prose so a caller can weight it below
        deterministic structure and, via commit_sha, judge whether it is stale.

        Args:
            space_id: Space ID

        Returns:
            Overview content plus provenance, or None if the space has none
        """
        overview = self._overview(space_id)
        if overview is None:
            return None

        return {
            "space_id": overview.space_id,
            "content": overview.content,
            "source": overview.provenance.source,
            "commit_sha": overview.provenance.commit_sha,
            "confidence": overview.provenance.confidence,
            "model_id": overview.provenance.model_id,
            "generated_at": overview.provenance.generated_at.isoformat(),
            # Which infra resources provision this service, off the inbound
            # fragments its infra siblings wrote - K small reads, bounded by the
            # spaces that call in, never a corpus scan.
            # And which resource each of its configuration variables reaches
            # (`connects_to`), off the SAME fragments in the same pass: both kinds are
            # written by the infra space into one object, so reading it twice would
            # double the overview's reads for nothing.
            **self._infra_annotations(space_id),
            # How many of this space's outbound calls are still placeholder seams
            # nothing resolved - the gap made visible beside what DID join. Counted
            # off the space's own shard (materialized at link time, one read), never
            # off a loaded working set; `get_component` names each with its chain.
            "unresolved_seams": self._unresolved_seam_count(space_id),
            # A `${...}` service name the identity ladder skipped (U1 persists it in
            # the declaration prefix, as written, so it can be resolved later), null
            # when the name was literal or absent. One ranged read of the prefix.
            "service_name_placeholder": self._service_name_placeholder(space_id),
        }

    def _unresolved_seam_count(self, space_id: str) -> int:
        """Outbound HTTP seams in this space's shard whose status is `unresolved`."""
        if self.storage is None:
            return 0
        # The query path's shard reader (`lazy_graph` reads the same object): the
        # older argument-free name is the retired store-wide document.
        shard = self.storage.read_space_cross_repo_edges(space_id)
        if shard is None:
            return 0
        return sum(
            1
            for edge in shard.edges
            if edge.pending
            and edge.edge_type == "CALLS_REMOTE"
            and isinstance(edge.match, HttpMatch)
            and _seam_status(edge) == "unresolved"
        )

    def _service_name_placeholder(self, space_id: str) -> Optional[str]:
        """The declared service name left as a placeholder, off the declaration prefix."""
        if self.storage is None:
            return None
        declared = self.storage.read_declarations(space_id)
        return declared.service_name_placeholder if declared is not None else None

    def _infra_annotations(self, space_id: str) -> Dict[str, List[Dict[str, Any]]]:
        """The `provisioned_by` and `connects_to` annotations on this
        space's inbound fragments, one read per fragment. Materialized at link time by
        the infra space; nothing here joins or infers."""
        provisioned: List[Dict[str, Any]] = []
        connects: List[Dict[str, Any]] = []
        if self.storage is None:
            return {"provisioned_by": provisioned, "connects_to": connects}
        for caller_space in sorted(self.storage.list_inbound_callers(space_id)):
            fragment = self.storage.read_inbound_edges(space_id, caller_space)
            if fragment is None:
                continue
            for note in fragment.provisioned_by:
                if note.to_space != space_id:
                    continue
                provisioned.append({
                    "resource_id": note.from_id,
                    "from_space": caller_space,
                    "source": note.source,
                    "evidence": note.evidence,
                })
            # `resource_id`, not `from_id`, for the same reason the provisioning row
            # says it: one name for the infra resource across both annotation kinds.
            for join in fragment.connects_to:
                if join.to_space != space_id:
                    continue
                connects.append({
                    "resource_id": join.from_id,
                    "instance": join.instance,
                    "from_space": caller_space,
                    "variable": join.variable,
                    "via": join.via,
                    "kind": join.kind,
                    "source": join.source,
                    "alternatives": list(join.alternatives),
                    "evidence": join.evidence,
                })
        return {"provisioned_by": provisioned, "connects_to": connects}

    async def search_spaces(self, query: str, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Coarse retrieval: which repository does X? Ranks space overviews, not
        components.

        Deliberately a separate entry point from ``search_components``. "Which
        repo handles payments?" should match one overview per candidate repo; if
        it ran over the component index it would return fifty functions that each
        mention payment and never name the repo. Both kinds share one index, and
        it is the ``kind`` filter pushed into the query that keeps them apart.

        A space whose id contains the query also matches: an exact id
        ranks first, ahead of the semantic ranking over overviews, and a partial
        id ranks with the substring hits. Every hit carries an excerpt; where the
        query occurs in the overview prose, the excerpt is a window around it.

        Args:
            query: Natural-language query
            limit: Maximum spaces to return; omitted, the configured
                ``search_spaces_default_limit``

        Returns:
            Matching spaces, best first, each with its overview and score
        """
        if limit is None:
            limit = self.config.search_spaces_default_limit
        # MERGE NOTE: this returned [] unless `overviews` had
        # been filled by the eager boot-time loader, since removed - i.e. coarse search
        # would have silently answered "no repo does that" for every query. Overviews
        # are now pulled on demand for the spaces in scope. That is a *listing* plus
        # one small markdown object per space, not a knowledge base each, so it stays
        # within lazy reads: `space_reads` (knowledge bases opened) is still 0 here.
        # Read through the store each call, so a re-ingested overview is
        # current without a restart; the store's object cache validates each read.
        graph = self._scope()
        # Request-scoped: read every candidate's overview for
        # this query and drop them at the end - no cache across requests.
        overviews: Dict[str, SpaceOverview] = {}
        candidates = graph.space_ids()
        # Read concurrently, kept in listing order.
        for candidate_space, overview in zip(candidates, graph.fan_out(self._overview, candidates)):
            if overview is not None:
                overviews[candidate_space] = overview
        if not overviews:
            return []

        # The id is matched directly, not left to the overview prose. An
        # exact id is the one answer to "which repo is X?", so it goes first. The
        # id is compared stripped; the prose keeps its original comparison.
        id_query = query.strip().lower()
        prose_query = query.lower()
        exact = [overview for sid, overview in overviews.items()
            if id_query and sid.lower() == id_query
        ]
        partial = [overview for sid, overview in overviews.items()
            if id_query and id_query in sid.lower() and sid.lower() != id_query
        ]
        taken = {overview.space_id for overview in exact}

        def by_id(overview: SpaceOverview, match: str) -> Dict[str, Any]:
            return self._overview_to_result(overview, match=match,
                space_kind=self._space_kind(overview.space_id), query=prose_query,
            )

        leading = [by_id(overview, "substring") for overview in exact]

        query_vector = (self._embed_query(query) if self.vector_index is not None else None
        )

        if query_vector is not None:
            try:
                hits = self.vector_index.query(query_vector, top_k=limit, kind="overview"
                )
            except Exception as e:
                logger.warning(f"Overview vector query failed: {e}")
                hits = []
            results = [
                self._overview_to_result(overviews[hit.space_id], score=hit.score, match="semantic",
                    space_kind=self._space_kind(hit.space_id), query=prose_query,
                )
                for hit in hits
                if hit.space_id in overviews and hit.space_id not in taken
            ]
            if results:
                # The semantic order is kept as it came back; a partial-id match
                # the index did not rank fills any room left after it.
                ranked_ids = taken | {r["space_id"] for r in results}
                trailing = [by_id(overview, "substring") for overview in partial
                    if overview.space_id not in ranked_ids
                ]
                return (leading + results + trailing)[:limit]

        # Fallback mirrors search_components: substring over the space id and the
        # prose itself - an id match ranks above a prose-only one.
        id_hits = [by_id(overview, "substring") for overview in partial]
        id_taken = taken | {overview.space_id for overview in partial}
        prose_hits = [
            self._overview_to_result(overview, match="substring",
                space_kind=self._space_kind(overview.space_id), query=prose_query,
            )
            for overview in overviews.values()
            if overview.space_id not in id_taken
            and prose_query in overview.content.lower()
        ]
        return (leading + id_hits + prose_hits)[:limit]

    def _space_kind(self, space_id: str) -> str:
        """`code | docs | infra`, off the declaration prefix; unreadable reads as `code`."""
        declared = self.storage.read_declarations(space_id) if self.storage else None
        return declared.kind if declared is not None else "code"

    async def search_docs(self, query: str,
        space_ids: Optional[List[str]] = None,
        related_to: Optional[str] = None,
        genre: Optional[str] = None,
        limit: Optional[int] = None,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Search prose documentation: heading-bounded chunks, ranked semantically.

        The semantic pass is one filtered top-K query with ``kind="doc_chunk"``
        pushed into the index - not optional, for the same reason
        ``kind="component"`` is not optional in `search_components`. The
        returned excerpt is the exact span that was embedded, sliced out of the
        page body at its chunk marker; one GET serves every hit on the same
        page, memoised for the life of this request and discarded (the
        request-scoped rule, not a cache).

        ``related_to`` has two modes and says which one answered. The name
        resolves to a space through the declaration prefix; the space's
        `inbound/` fragments are then read for `DOCUMENTS` sources and
        ``documented_by`` holders. A **non-empty** union narrows the index query
        by ``file_path`` and every hit carries ``narrowed_by``; an **empty** one
        leaves the semantic query alone, which is the normal undocumented-service
        case rather than a failure - a service's code callers populate
        `inbound/` too. Either way the coverage block reports it truthfully:
        ``structural_narrowing`` follows the query that ANSWERED, so it is false
        whenever the unfiltered substring pass supplied the results, while
        ``structural_candidates`` still reports the union that was found. An
        unresolvable name is reported in coverage, not raised.

        The substring fallback matches document titles and collection
        descriptions from the KB, filtered to doc node types - the F2 leak
        inverted, fixed once - and deliberately NOT page bodies: that would be
        an O(pages) read per query.

        ``label`` narrows to pages carrying that verbatim page label,
        pushed into the index query the way ``genre`` is and echoed in coverage.
        While a label filter is active the substring fallback is skipped: it
        cannot honour a vector-side filter (labels live on vectors and pages,
        not on KB components), and answering outside the filter would present
        unfiltered hits as filtered ones. ``limit`` omitted takes the configured
        ``search_docs_default_limit``.
        """
        if limit is None:
            limit = self.config.search_docs_default_limit
        graph = self._scope()
        requested = self._require_spaces(space_ids, graph)

        related = None
        if related_to:
            related = self._resolve_related_name(related_to, graph)

        structural_paths: List[str] = []
        structural_pages = 0
        if related is not None:
            structural_paths, structural_pages = self._documents_page_paths(related, graph
            )

        semantic_results: List[Dict[str, Any]] = []
        query_vector: Optional[List[float]] = None
        # Set only where a filtered query actually returned. Every path that
        # skips or abandons that query - no index, no embedding, a raising
        # `query` - leaves it False, so it cannot claim narrowing for results the
        # unfiltered substring pass produced.
        filtered_query_ran = False
        pages: Dict[Tuple[str, str], Optional[DocumentPage]] = {}
        if self.vector_index is not None:
            query_vector = self._embed_query(query)
            if query_vector is not None:
                try:
                    hits = self.vector_index.query(query_vector,
                        top_k=limit,
                        space_ids=space_ids,
                        kind="doc_chunk",
                        genre=genre,
                        label=label,
                        # Never from an empty list: an empty `$in` is rejected by
                        # S3 Vectors, and dropping the clause silently would let
                        # a plain semantic answer be labelled structural.
                        file_paths=structural_paths or None,
                    )
                    filtered_query_ran = bool(structural_paths)
                except Exception as e:
                    logger.warning(f"Doc vector query failed, falling back to substring: {e}")
                    hits = []
                for hit in hits:
                    result = self._doc_hit_to_result(hit, pages)
                    if result is not None:
                        if structural_paths:
                            # Only a query that actually carried the filter may
                            # claim structure - the label is per-query, not per
                            # `related_to`.
                            result["narrowed_by"] = "documents_edges"
                        semantic_results.append(result)

        results = list(semantic_results[:limit])
        substring_spaces: List[str] = []
        if not semantic_results and label is None:
            # One declaration read per space decides whether it can hold a doc hit
            # at all; a code space's KB is never opened here. The
            # declarations are read together, and the doc spaces' knowledge bases
            # through the ordered concurrent scan.
            kinds = graph.fan_out(self._space_kind, requested)
            substring_spaces = [sid for sid, kind in zip(requested, kinds) if kind == "docs"]
            for space_id, kb in graph.scan_spaces(substring_spaces):
                if kb is None:
                    continue
                query_lower = query.lower()
                for component in kb.components:
                    if component.type not in _DOC_TYPES:
                        continue
                    haystack = f"{component.name} {component.docstring or ''}".lower()
                    if query_lower not in haystack:
                        continue
                    results.append({
                        "id": component.id,
                        "type": component.type,
                        "title": component.name,
                        "space_id": component.space_id,
                        "url_path": component.file_path,
                        "excerpt": (component.docstring or "")[:600],
                        "match": "substring",
                    })
            results = results[:limit]

        coverage = self._doc_coverage(requested, graph,
            semantic=query_vector is not None and bool(semantic_results),
            substring_spaces=substring_spaces,
            related_to=related_to,
            related=related,
            genre=genre,
            label=label,
            returned=len(results),
            page_full=len(semantic_results) >= limit,
            # The narrowed query must also be the one that ANSWERED. When it
            # returns nothing the substring pass takes over with no filter at all
            # (its result set is untouched by design), so the results on the wire
            # are unnarrowed and the flag has to say so.
            narrowed=filtered_query_ran and bool(semantic_results),
            structural_pages=structural_pages,
        )
        coverage["space_reads"] = len(graph.space_reads)
        return {"results": results, "coverage": coverage}

    def _documents_page_paths(self, related_space: str, graph: RequestGraph
    ) -> Tuple[List[str], int]:
        """The pages that document `related_space`, as chunk-filter `file_path`s.

        LIST `inbound/<space>/`, read the fragments present, union the
        `DOCUMENTS` edge sources and the `documented_by` holders, then map those
        component ids to `file_path`s - one doc-KB read per *contributing* doc
        space, because the ids are component ids and the chunk filter key is
        `file_path`. The cost is stated because it is paid per query.

        An empty union means the labelled semantic fallback, never an empty
        `$in`: S3 Vectors rejects empty arrays, and a silently-dropped clause
        would mislabel a plain semantic answer as structural. "No fragment" is
        NOT the trigger - a service's code callers populate `inbound/` too, so
        fragments-present-but-union-empty is the normal undocumented case.

        Returns:
            The deduplicated, sorted `file_path`s, and how many components the
            union named (pages plus containers - `structural_candidates`).
        """
        if self.storage is None:
            return [], 0
        holders: Dict[str, Set[str]] = {}
        caller_spaces = self.storage.list_inbound_callers(related_space)
        # The fragments read together, consumed in listing order.
        fragments = graph.fan_out(
            lambda caller_space: self.storage.read_inbound_edges(related_space, caller_space),
            caller_spaces,
        )
        for caller_space, fragment in zip(caller_spaces, fragments):
            if fragment is None:
                continue
            for edge in fragment.edges:
                if edge.edge_type == "DOCUMENTS":
                    holders.setdefault(caller_space, set()).add(edge.from_id)
            for note in fragment.documented_by:
                holders.setdefault(caller_space, set()).add(note.from_id)
        paths: List[str] = []
        pages = 0
        for doc_space, kb in graph.scan_spaces(sorted(holders)):
            if kb is None:
                continue
            by_id = {c.id: c for c in kb.components}
            for component_id in sorted(holders[doc_space]):
                component = by_id.get(component_id)
                if component is None:
                    continue
                pages += 1
                if component.type == "collection":
                    # A container association covers every page under it.
                    prefix = component.file_path.rstrip("/") + "/"
                    paths.extend(c.file_path for c in kb.components
                        if c.type == "document" and c.file_path.startswith(prefix)
                    )
                else:
                    paths.append(component.file_path)
        return sorted(dict.fromkeys(paths)), pages

    def _resolve_related_name(self, related_to: str, graph: RequestGraph) -> Optional[str]:
        """The space whose declared identity answers to `related_to`, or None.

        One 4 KB ranged read per space in scope - the server's actual notion of
        scope - which is why `benchmarks/query_scale.py` has to be re-run for
        this tool. Resolving a human-supplied name to a space is query-time
        identity work the tier already does; it is not edge repair. The
        reads go out together; the first match in scope order still wins.
        """
        wanted = related_to.lower()
        scope = self.available_spaces()
        read = (lambda sid: self.storage.read_declarations(sid) if self.storage else None)
        for space_id, declared in zip(scope, graph.fan_out(read, scope)):
            name = (declared.service_name if declared and declared.service_name
                else space_id.split("@")[0]
            )
            if name.lower() == wanted:
                return space_id
        return None

    def _doc_hit_to_result(self, hit: VectorHit,
        pages: Dict[Tuple[str, str], Optional[DocumentPage]],
    ) -> Optional[Dict[str, Any]]:
        """One chunk hit joined to its excerpt - the exact embedded span (V1)."""
        component_id, index = split_chunk_key(hit.id)
        qualified = component_id.split("::", 1)[-1]
        result: Dict[str, Any] = {
            "id": hit.id,
            "component_id": component_id,
            "type": hit.component_type,
            "space_id": hit.space_id,
            "url_path": hit.file_path,
            "score": round(hit.score, 4),
            "match": "semantic",
        }
        if qualified.startswith("page.") and index is not None and self.storage:
            page_id = qualified[len("page."):]
            key = (hit.space_id, page_id)
            if key not in pages:
                pages[key] = self.storage.read_document(hit.space_id, page_id)
            page = pages[key]
            if page is not None:
                result["title"] = page.title
                result["breadcrumb"] = page.breadcrumb
                result["excerpt"] = page.chunk_excerpt(index)
                result["labels"] = page.labels
                result["genre"] = page.genre
                result["edited_at"] = page.edited_at
        return result

    def _doc_coverage(self, requested: List[str], graph: RequestGraph, *,
        semantic: bool,
        substring_spaces: List[str],
        related_to: Optional[str],
        related: Optional[str],
        genre: Optional[str],
        label: Optional[str],
        returned: int,
        page_full: bool,
        narrowed: bool,
        structural_pages: int,
    ) -> Dict[str, Any]:
        """Q6/Q7/Q10 are one feature: how the answer's corpus was assembled."""
        sources: Dict[str, Any] = {}
        read_source = (lambda sid: self.storage.read_source(sid) if self.storage else None)
        # One `source.json` per requested space, read together, in order.
        for space_id, source in zip(requested, graph.fan_out(read_source, requested)):
            if source is None:
                continue
            site_spaces = list(source.get("site_spaces") or [])
            covered = sorted(source.get("collections") or {})
            ingested_by = str(source.get("ingested_by") or "")
            sources[space_id] = {
                "assembled_by": list(source.get("selectors") or []),
                "collections_in_scope": covered,
                "site_spaces_not_ingested": [key for key in site_spaces
                    if key not in covered
                ],
                "unlabelled_pages": sum(1 for labels in (source.get("labels") or {}).values()
                    if not labels
                ),
                "ingested_by": ingested_by,
                # The access posture's one honest sentence - what replaces
                # enforcement.
                "statement": f"this corpus reflects what {ingested_by or 'the ingesting account'} can read",
            }
        coverage: Dict[str, Any] = {
            "spaces_requested": requested,
            "semantic_query_embedded": semantic,
            "spaces_substring_only": substring_spaces,
            "sources": sources,
            "genre": genre,
            "label": label,
            "returned": returned,
            # Mirrors search_code's contract: a filled semantic page may mean
            # the index holds more than this process can know.
            "total_matches_is_exact": not page_full,
            "truncated": page_full,
        }
        if related_to:
            target_status = (self.storage.read_status(related) if related and self.storage
                else None
            )
            coverage["related_to"] = {
                "name": related_to,
                "resolved_space": related,
                # Two questions, answered apart: how many components the union
                # named, and whether a filter built from them answered THIS
                # request. Three ways they disagree, all real: a resolved
                # collection with no `type == "document"` children under its
                # prefix (counted as a candidate, contributes no path); a filtered
                # query that returned nothing, after which the unfiltered
                # substring pass answers; and no filtered query at all - no vector
                # index, no embedding, a raising `query`. Hence a flag computed
                # from what ran, never re-derived here from the candidate count.
                "structural_candidates": structural_pages,
                "structural_narrowing": narrowed,
                # Q5's target-side half; the page-side edited_at rides each hit.
                "target_last_ingested_at": (target_status.last_ingested_at.isoformat()
                    if target_status and target_status.last_ingested_at else None
                ),
            }
        return coverage

    async def get_document(self, document_id: str) -> Dict[str, Any]:
        """
        One whole document from the store, with provenance - no Confluence call.

        Mirrors `get_space_overview`: the body is read straight from
        `documents/<page_id>.md`. A chunk key is refused - it addresses a span,
        not a document - and an absent page is `unknown_component`, which is
        also what a page that left the selector set becomes once its body is
        retracted.
        """
        if not self.storage:
            raise NoKnowledgeBaseError("No knowledge store is configured: set LOREKEEPER_S3_KB_BUCKET or "
                "serve a local directory with --local-dir"
            )
        base_id, chunk_index = split_chunk_key(document_id)
        if chunk_index is not None:
            raise UnknownComponentError(f"{document_id} is a chunk key; it addresses one embedded span. "
                f"Pass the document id instead: {base_id}",
                component_id=document_id,
            )
        space_id = space_of(document_id)
        qualified = document_id.split("::", 1)[-1]
        if not space_id or not qualified.startswith("page."):
            raise UnknownComponentError(f"Not a document id: {document_id}. A document id is "
                f"<space_id>::page.<page_id>, exactly as search_docs returned it.",
                component_id=document_id,
            )
        page = self.storage.read_document(space_id, qualified[len("page."):])
        if page is None:
            raise UnknownComponentError(f"Document not found: {document_id}", component_id=document_id
            )
        payload: Dict[str, Any] = {
            "document_id": page.component_id,
            "space_id": page.space_id,
            "page_id": page.page_id,
            "title": page.title,
            "space_key": page.space_key,
            "breadcrumb": page.breadcrumb,
            "url_path": page.url_path,
            "version": page.version,
            # Both of Q5's timestamps: the page's own edit time, and the ingest
            # that captured it. A digest is not a timestamp and an ingest time
            # is not an edit time.
            "edited_at": page.edited_at,
            "generated_at": page.generated_at.isoformat(),
            "commit_sha": page.commit_sha,
            "labels": page.labels,
            "genre": page.genre,
            "chunks": page.chunks,
            "source": page.source,
            "content": page.content,
        }
        references = self._document_references(space_id, page.component_id)
        # Emitted ONLY when non-empty (Ruling F): a page with no links keeps
        # byte-identical payloads, the same conditional-key rule as
        # trace_dependencies' include_docs.
        if references:
            payload["references"] = references
        return payload

    def _overview(self, space_id: str) -> Optional[SpaceOverview]:
        """One space's overview, read from the store every time.

        This used to read once and keep the result for the life of the process,
        on the grounds that an overview is a few KB and there is exactly one per
        space, so the dict was bounded by the number of spaces. It was also never
        invalidated, so a space whose overview was rewritten - a `--force`
        re-ingest at the same commit, found on the live store 2026-10-09 -
        kept its old prose until the server restarted, which is exactly the
        staleness lazy loading removed for knowledge bases. One small read per request
        is the price of the guarantee that a query reflects the store as it is.
        """
        if not self.storage:
            return None
        overview: SpaceOverview | None = self.storage.read_overview(space_id)
        return overview

    @staticmethod
    def _overview_to_result(overview: SpaceOverview,
        score: Optional[float] = None,
        match: str = "substring",
        excerpt_chars: int = 600,
        space_kind: str = "code",
        query: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Serialize an overview hit; excerpt rather than the whole document.

        With a ``query`` that occurs in the prose, the excerpt is a window of
        ``excerpt_chars`` around its first occurrence; otherwise it is
        the overview's opening, as before.

        `space_kind`, not `kind`: this payload already carries `kind:
        "overview"` (the *vector* kind), and reusing the word for the declared
        space kind is exactly the identity conflation the two names exist to
        prevent.
        """
        result = {
            "space_id": overview.space_id,
            "kind": "overview",
            "space_kind": space_kind,
            "excerpt": _excerpt_around(overview.content, query, excerpt_chars),
            "source": overview.provenance.source,
            "commit_sha": overview.provenance.commit_sha,
            "match": match,
        }
        if score is not None:
            result["score"] = round(score, 4)
        return result

    @staticmethod
    def _endpoint(graph: RequestGraph, endpoint_id: str, from_id: str, to_id: str
    ) -> Dict[str, Any]:
        """
        Describe one end of an edge, with the edge's provenance attached.

        Every lookup is guarded: an endpoint whose space this query did not open,
        or whose space is not in the store at all, becomes a typed placeholder
        (`resolved: false`, `qualified_name: null`, space recovered from the ID)
        rather than a KeyError or a silent omission. Under lazy reads that is the
        normal case, not an edge case.
        """
        component = graph.traverser.components.get(endpoint_id)
        return {
            "id": endpoint_id,
            "qualified_name": component.qualified_name if component else None,
            "space_id": component.space_id if component else space_of(endpoint_id),
            "resolved": component is not None,
            **graph.traverser.describe_edge(from_id, to_id),
        }

    @staticmethod
    def _seams(graph: RequestGraph, component_id: str) -> List[Dict[str, Any]]:
        """This component's outbound HTTP seams with no target.

        A `CALLS_REMOTE` edge with no `to_id` is not a hop, so the traverser drops
        it - which left a seam the ingest deliberately persisted visible to no tool.
        Two kinds, told apart by `status`: `unresolved` when the host is a
        placeholder (the seam names the `variable` it waits on) - except one the
        ingest-time resolver rebuilt to a service with no route, which is `pending`
        (`_seam_status`) - and `pending` when there is no target yet - either the service is known but no route is in scope, or
        the call names no identity at all (the remainder: a relative path,
        localhost, an IP - and every older placeholder edge, until its
        space is re-linked). `service` is on each entry, possibly null, so the two
        pending cases are told apart without a third status. Read off the shard
        the fold already read, never inferred here: nothing is resolved at query
        time. The status vocabulary follows `_document_references`.
        """
        seams: List[Dict[str, Any]] = []
        for edge in graph.untargeted_edges.get(component_id, []):
            if edge.edge_type != "CALLS_REMOTE" or not isinstance(edge.match, HttpMatch):
                continue
            match = edge.match
            seams.append({
                "method": match.method,
                "service": match.service,
                "target": render_http_target(match),
                "status": _seam_status(edge),
                "variable": match.variable,
                "placeholder": match.placeholder,
                "evidence": edge.evidence,
                "source": edge.source,
                # What the link-time resolution consulted, as stored on the edge; an
                # empty list when nothing was attempted (a hole naming no variable,
                # or a shard written before U14 - the query path does not re-derive it).
                "tried": list(edge.tried or []),
            })
        return seams

    @staticmethod
    def _discriminator_candidates(graph: RequestGraph, component_id: str
    ) -> List[str]:
        """Loaded ids that are `component_id` plus its `#arity[:type-hash]` suffix.

        Costs no extra read: the owning space is already loaded by the lookup that
        missed. The boundary check keeps a shorter name from matching a longer one.
        """
        return sorted(cid
            for cid in graph.traverser.components
            if cid.startswith(component_id)
            and cid[len(component_id):len(component_id) + 1] in ("#", ":")
        )

    async def get_component(self, component_id: str) -> Dict[str, Any]:
        """
        Get detailed information about a component.

        Reads the component's own space, then one space per *distinct neighbouring
        space* so a caller or callee can be named rather than reported as an
        opaque ID - bounded by the component's degree, never by the corpus. An
        endpoint still marked `resolved: false` therefore means "not in the store",
        not "we did not look".

        Args:
            component_id: Component ID

        Returns:
            Component details. `callers`/`callees` are objects, not bare names:
            each carries the edge's `edge_type`, `source`, `confidence` and
            `evidence`, so an in-process AST call (`source: "ast"`) is
            distinguishable from a heuristic cross-service guess.
            `space_reads` reports how many knowledge bases were opened.
            `seams` (always a list) holds the outbound HTTP calls with
            no target - `status: unresolved` with the `variable` a placeholder
            host names, or `status: pending` - see `_seams`. Each carries `tried`,
            the resolution chain stored at link time.

        Raises:
            NoKnowledgeBaseError: no store is configured
            UnknownComponentError: no such component. Carries `candidates` when
                ids exist that differ only by the disambiguating suffix; still a
                refusal, because answering for one would present a guess as a fact.
        """
        graph = self._scope()

        component = graph.ensure_component(component_id)
        if not component:
            candidates = self._discriminator_candidates(graph, component_id)
            if candidates:
                raise UnknownComponentError(f"Component not found: {component_id}. These ids differ from it only "
                    f"by the disambiguating suffix - retry with one of them: "
                    f"{', '.join(candidates)}",
                    component_id=component_id,
                    candidates=candidates,
                )
            raise UnknownComponentError(f"Component not found: {component_id}", component_id=component_id
            )

        # Callers come from the reverse artifacts written at ingest, so they are
        # complete even though only this space was read.
        callers = graph.traverser.get_callers(component_id)
        callees = graph.traverser.get_callees(component_id)

        for endpoint_id in list(callers) + list(callees):
            graph.ensure_component_space(endpoint_id)

        caller_refs = [self._endpoint(graph, c, c, component_id) for c in callers]
        callee_refs = [self._endpoint(graph, c, component_id, c) for c in callees]

        return {
            "id": component.id,
            "type": component.type,
            "name": component.name,
            "qualified_name": component.qualified_name,
            "file_path": component.file_path,
            "start_line": component.start_line,
            "end_line": component.end_line,
            "signature": component.signature,
            # Route components only: the serving framework, which is what
            # makes an endpoint's node interpretable beyond its path.
            "framework": component.framework,
            "docstring": component.docstring,
            "summary": component.summary,
            # Prose provenance so the caller can weight an LLM summary below the
            # parsed structure beside it, and spot one generated from an older
            # commit than the component it describes.
            "summary_source": (component.summary_provenance.source
                if component.summary_provenance else None
            ),
            "summary_commit_sha": (component.summary_provenance.commit_sha
                if component.summary_provenance else None
            ),
            "space_id": component.space_id,
            "language": component.language,
            "callers": caller_refs,
            "callees": callee_refs,
            # Endpoints the store could not produce: known to exist, not inspectable.
            "unresolved_callers": [r["id"] for r in caller_refs if not r["resolved"]],
            "unresolved_callees": [r["id"] for r in callee_refs if not r["resolved"]],
            "seams": self._seams(graph, component.id),
            "spaces_read": list(graph.space_reads),
            "space_reads": len(graph.space_reads),
        }

    async def trace_dependencies(self,
        component_ids: Optional[List[str]] = None,
        direction: str = "downstream",
        max_depth: int = 5,
        include_docs: bool = False,
        space_id: Optional[str] = None,
        format: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Trace dependencies from one or more components, or from a whole space.

        Every seed is walked together, in one traversal over one working set, so
        a repository's thirteen routes cost one walk rather than thirteen.

        Args:
            component_ids: Components to start from. Exactly one of this and
                `space_id` is required.
            direction: "downstream" (what this calls) or "upstream" (what calls this)
            max_depth: Maximum traversal depth
            include_docs: Also walk DOCUMENTS edges - the wiki pages that
                document a component. Default False, and the flagless
                answer is byte-identical to the code-only one even over a store
                that holds doc edges: the gate is in the graph the request opens,
                so no doc space is crossed into and `spaces_read` cannot move.
                The `include_docs` key appears in the payload only when true, for
                the same reason.
            space_id: A space to start from instead, seeded exactly as
                `_blast_radius_graph` seeds it: upstream its route nodes, classes
                and interfaces; downstream every code component.
            format: "tree" - the nested walk, the original payload byte for byte
                when one component id is given (several seeds give `roots` and
                `trees`); or "grouped" - the `_blast_radius_graph` shape, by
                service -> file -> symbol. Omitted: "tree" for exactly one
                component id, "grouped" for several or for a space_id.

        Returns:
            The walk, plus its completeness: `truncated` / `limits_hit` when a
            limit cut it short, and `unresolved_endpoints` for edges whose far
            side the store could not produce. Without those an under-report is
            indistinguishable from "nothing calls it". `spaces_read` names the
            repos actually opened - the walk crosses into a space only when an
            edge does.
            Downstream, a tree node whose component makes outbound HTTP calls with
            no target carries `seams` (as in `get_component`) - only
            when non-empty, so a trace over a store without them is
            byte-identical to before.

        Raises:
            NoKnowledgeBaseError: no store is configured
            UnknownComponentError: a component id is not in the knowledge base
            UnknownSpaceError: no such space, or the space has no knowledge base
            InvalidArgumentError: neither or both of component_ids and space_id,
                an empty or non-list component_ids, an unknown direction or format
        """
        if component_ids is not None and space_id is not None:
            raise InvalidArgumentError("Pass component_ids or space_id, not both",
                argument="component_ids",
            )
        if component_ids is None and space_id is None:
            raise InvalidArgumentError("component_ids or space_id is required",
                argument="component_ids",
            )
        if component_ids is not None:
            if not isinstance(component_ids, list) or not all(isinstance(cid, str) for cid in component_ids):
                raise InvalidArgumentError("component_ids must be a list of component id strings",
                    argument="component_ids",
                )
            if not component_ids:
                raise InvalidArgumentError("component_ids must name at least one component",
                    argument="component_ids",
                )
            component_ids = list(dict.fromkeys(component_ids))
        if format is None:
            format = "tree" if component_ids is not None and len(component_ids) == 1 else "grouped"
        if format not in ("tree", "grouped"):
            raise InvalidArgumentError(f"Unknown format: {format}",
                argument="format",
                allowed=["tree", "grouped"],
            )

        graph = self._scope(include_docs=include_docs)

        if component_ids is not None:
            # The seeds' own spaces, read together; one id reads exactly the one
            # space it always did.
            graph.ensure_spaces([space_of(cid) for cid in component_ids])
            missing = [cid for cid in component_ids if cid not in graph.traverser.components]
            if missing and len(component_ids) == 1:
                raise UnknownComponentError(f"Component not found: {missing[0]}", component_id=missing[0]
                )
            if missing:
                raise UnknownComponentError(f"Component not found: {', '.join(missing)}", component_ids=missing
                )

        if direction not in ("downstream", "upstream"):
            raise InvalidArgumentError(f"Unknown direction: {direction}",
                argument="direction",
                allowed=["downstream", "upstream"],
            )

        if component_ids is not None:
            seeds = component_ids
            home = {space_of(cid) for cid in seeds}
        else:
            own = self._open_subject_space(graph, space_id)
            seam_types = {"route", "class", "interface"} if direction == "upstream" else CODE_COMPONENT_TYPES
            seeds = sorted(c.id for c in own if c.type in seam_types)
            home = {space_id}

        if direction == "downstream":
            result = graph.traverser.traverse_forward(seeds, max_depth=max_depth
            )
        else:
            result = graph.traverser.traverse_backward(seeds, max_depth=max_depth
            )

        if format == "grouped":
            header: Dict[str, Any] = {"space_id": space_id} if space_id is not None else {"roots": seeds}
            payload: Dict[str, Any] = {
                **header,
                "direction": direction,
                "max_depth": max_depth,
                **self._grouped_trace(graph, result, seeds, direction, home),
            }
        else:
            unresolved = [
                self._endpoint(graph,
                    endpoint_id,
                    *((parent, endpoint_id) if direction == "downstream"
                      else (endpoint_id, parent))
                )
                for endpoint_id, parent in self._unresolved_parents(result, direction)
            ]

            # None flagless, so `_serialize_tree` adds no "freshness" key and the
            # per-hop evidence costs no read on the code-only path.
            freshness = self._doc_edge_freshness(graph, result) if include_docs else None

            walk: Dict[str, Any] = {
                "direction": direction,
                "max_depth": max_depth,
                "node_count": len(result.visited_nodes),
                "edge_count": len(set(result.edges)),
                "truncated": result.truncated,
                "limits_hit": result.limits_hit,
                "unresolved_endpoints": unresolved,
                "complete": not result.truncated and not unresolved,
                "spaces_read": list(graph.space_reads),
                "space_reads": len(graph.space_reads),
            }
            if component_ids is not None and len(component_ids) == 1:
                # The original payload, byte for byte.
                payload = {
                    "root": seeds[0],
                    **walk,
                    "tree": self._serialize_tree(graph, seeds[0], result, direction,
                        freshness=freshness,
                    )
                }
            else:
                payload = {
                    **({"space_id": space_id} if space_id is not None else {}),
                    "roots": seeds,
                    **walk,
                    "trees": [
                        self._serialize_tree(graph, seed, result, direction, freshness=freshness)
                        for seed in seeds
                    ],
                }
        # Only when true: adding the key unconditionally would move the flagless
        # payload's bytes, which is exactly what A10 forbids.
        if include_docs:
            payload["include_docs"] = True
        return payload

    async def space_blast_radius(self,
        space_id: Optional[str] = None,
        direction: str = "upstream",
        max_depth: int = 3,
        include_types: bool = True,
        max_nodes: int = 2000,
        space_ids: Optional[List[str]] = None,
        query: Optional[str] = None,
        include_mentions: bool = False,
    ) -> Dict[str, Any]:
        """
        Blast radius of one or more repositories, with the mentions beside it.

        The graph half is `_blast_radius_graph`: one pass per
        requested space. `space_id` alone returns that pass's payload exactly as
        before; `space_ids` wraps one payload per space.

        ``include_mentions`` adds the half the graph cannot see. While the graph
        passes run on worker threads, three search engines fan out beside them -
        the exact engine over space ids, overview prose and component names; the
        semantic engine over the vector index; the documentation engine - and
        their hits merge the way the admin UI's search pane merges them (exact
        first, then the semantic hits exact did not already name, documentation
        as its own population) into one ``mentions`` object appended to the
        payload. The search term is each space's name without its branch, or
        `query` when given. Every empty section is present rather than dropped,
        and a dark engine says why: silence is a result.

        The block is a key, not a format. It was rendered as markdown
        (2026-09-28 to 2026-10-30) so that an agent read a report rather than a
        JSON-encoded string; in practice the report ran to ~24k characters for one
        service, an agent reasons over structure better than over tables, and
        nothing in the product rendered it. `format` was retired with it - a
        caller passing it is refused by the signature, as `trace_dependencies`'
        retired `component_id` is. Off by default so the flagless bytes stay the
        graph payload and the engines' reads are paid only when asked for.

        Args:
            space_id: One repository (`space_id`, as listed by list_repositories)
            direction: "upstream" (who depends on the space) or "downstream"
                (what the space depends on)
            max_depth: Hops from the seams, 3 by default: caller method, its
                controller, its route - the user-facing flow that breaks
            include_types: Upstream only: also seed from classes and interfaces,
                so cross-repo IMPORTS callers are included
            max_nodes: Cap on visited nodes per space; `truncated` says if hit
            space_ids: Several repositories; one graph pass each
            query: Search term for the three engines (with include_mentions);
                defaults to each space's name without its branch
            include_mentions: Also run the three engines and append `mentions`

        Raises:
            NoKnowledgeBaseError: no store is configured
            UnknownSpaceError: no such space, or the space has no knowledge base
            InvalidArgumentError: unknown direction, or no space named
        """
        if direction not in ("downstream", "upstream"):
            raise InvalidArgumentError(f"Unknown direction: {direction}",
                argument="direction",
                allowed=["downstream", "upstream"],
            )
        subjects = list(dict.fromkeys([*([space_id] if space_id else []), *(space_ids or [])]))
        if not subjects:
            raise InvalidArgumentError("space_id or space_ids is required",
                argument="space_id",
            )
        single = space_ids is None and space_id is not None

        if not include_mentions:
            graphs = {
                sid: self._blast_radius_graph(sid, direction, max_depth, include_types, max_nodes)
                for sid in subjects
            }
            # `space_id` alone: the original contract, byte for byte.
            return graphs[subjects[0]] if single else self._wrap_blast_spaces(subjects, direction,
                max_depth, graphs)

        terms = [query.strip()] if query and query.strip() else [
            self._space_search_term(sid) for sid in subjects
        ]
        graph_payloads, mentions = await asyncio.gather(
            asyncio.gather(*(
                asyncio.to_thread(self._blast_radius_graph, sid, direction, max_depth,
                    include_types, max_nodes)
                for sid in subjects
            )),
            self._blast_search_fanout(terms),
        )
        graphs = dict(zip(subjects, graph_payloads))
        payload = graphs[subjects[0]] if single else self._wrap_blast_spaces(subjects, direction,
            max_depth, graphs)
        # Appended, never interleaved: every key before it is the flagless payload in its order.
        return {**payload, "mentions": mentions}

    @staticmethod
    def _wrap_blast_spaces(subjects: List[str], direction: str, max_depth: int,
        graphs: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """`space_ids`: one graph payload per space under one summary."""
        spaces_read = sorted({s for payload in graphs.values() for s in payload["spaces_read"]})
        return {
            "space_ids": subjects,
            "direction": direction,
            "max_depth": max_depth,
            "spaces": graphs,
            "truncated": any(payload["truncated"] for payload in graphs.values()),
            "complete": all(payload["complete"] for payload in graphs.values()),
            "spaces_read": spaces_read,
            "space_reads": len(spaces_read),
        }

    def _blast_radius_graph(self, space_id: str, direction: str, max_depth: int,
        include_types: bool, max_nodes: int,
    ) -> Dict[str, Any]:
        """
        Blast radius of a whole repository in one call.

        Upstream: every seam the space exposes - its route nodes and, with
        `include_types`, its classes and interfaces - traced backwards together,
        in one working set, and the callers grouped by *service -> file ->
        symbol* with the seam each one hits. Downstream: every component of the
        space traced forwards, grouped the same way, answering "what does this
        repository depend on".

        Replaces the round trip an agent otherwise makes per seam (13 traces for
        one 13-route service, each re-reading the same objects), and makes the
        answer complete by construction: the IMPORTS population (who uses the
        space's types) and the CALLS_REMOTE population (who calls its endpoints)
        are two different consumer sets, and a per-route trace only ever sees
        the second. `seams_without_callers` states silence explicitly - a seam
        with no recorded caller is a result, not an absence - so the caller need
        not go and verify it elsewhere.

        Args:
            space_id: The repository (`space_id`, as listed by list_repositories)
            direction: "upstream" (who depends on this space) or "downstream"
                (what this space depends on)
            max_depth: Hops from the seams, 3 by default: caller method, its
                controller, its route - the user-facing flow that breaks
            include_types: Upstream only: also seed from the space's classes and
                interfaces, so cross-repo IMPORTS callers are included
            max_nodes: Cap on visited nodes; `truncated` says if it was hit

        Raises:
            NoKnowledgeBaseError: no store is configured
            UnknownSpaceError: no such space, or the space has no knowledge base
            InvalidArgumentError: unknown direction
        """
        if direction not in ("downstream", "upstream"):
            raise InvalidArgumentError(f"Unknown direction: {direction}",
                argument="direction",
                allowed=["downstream", "upstream"],
            )
        graph = self._scope()
        own = self._open_subject_space(graph, space_id)
        upstream = direction == "upstream"
        if upstream:
            seam_types = {"route"} | ({"class", "interface"} if include_types else set())
            seeds = sorted(c.id for c in own if c.type in seam_types)
            result = graph.traverser.traverse_backward(seeds, max_depth=max_depth, max_nodes=max_nodes)
        else:
            seeds = sorted(c.id for c in own if c.type in CODE_COMPONENT_TYPES)
            result = graph.traverser.traverse_forward(seeds, max_depth=max_depth, max_nodes=max_nodes)

        return {
            "space_id": space_id,
            "direction": direction,
            "max_depth": max_depth,
            **self._grouped_trace(graph, result, seeds, direction, {space_id}),
        }

    def _open_subject_space(self, graph: RequestGraph, space_id: str) -> List[Component]:
        """Load the space a whole-space question is about, and return its components.

        Raises:
            UnknownSpaceError: no such space, or the space has no knowledge base
        """
        self._require_spaces([space_id], graph)
        if not graph.ensure_space(space_id):
            raise UnknownSpaceError(f"Space {space_id} is listed but has no knowledge base",
                unknown_space_ids=[space_id],
            )
        return [c for c in graph.traverser.components.values() if c.space_id == space_id]

    def _grouped_trace(self, graph: RequestGraph, result: TraversalResult, seeds: List[str],
        direction: str, home: Set[str],
    ) -> Dict[str, Any]:
        """
        A walk grouped by *service -> file -> symbol*, with the seam each direct hit reaches.

        The grouped half of `_blast_radius_graph`, shared with
        `trace_dependencies(format="grouped")` so both answer from one
        implementation. `home` is the subject's own spaces - the one space a
        blast radius is about, or the spaces the seeds live in: a node outside
        them is an affected (upstream) or a dependency (downstream) node, and an
        edge crossing out of them is a direct caller or target.

        Returns:
            Every key of the grouped payload after its header (`space_id` or
            `roots`, `direction`, `max_depth`), in payload order.
        """
        upstream = direction == "upstream"

        # Parent is the node nearer the seams: the callee upstream, the caller downstream.
        def parent_child(from_id: str, to_id: str) -> Tuple[str, str]:
            return (to_id, from_id) if upstream else (from_id, to_id)

        children: Dict[str, List[str]] = {}
        crossings: List[Tuple[str, str, str, str]] = []  # (seam, foreign, from_id, to_id)
        for from_id, to_id in set(result.edges):
            parent, child = parent_child(from_id, to_id)
            children.setdefault(parent, []).append(child)
            if space_of(parent) in home and space_of(child) not in home:
                crossings.append((parent, child, from_id, to_id))

        components = graph.traverser.components
        unresolved = set(result.unresolved_targets)
        affected: Dict[str, Dict[str, Any]] = {}
        internal_nodes = 0
        for node_id in result.visited_nodes:
            node_space = space_of(node_id)
            if node_space in home:
                internal_nodes += 1
                continue
            entry = affected.setdefault(node_space or "?", {
                "direct": [], "files": {}, "entry_routes": [], "nodes": 0,
            })
            entry["nodes"] += 1
            component = components.get(node_id)
            if component is not None:
                entry["files"].setdefault(component.file_path, []).append(component.qualified_name)
                if component.type == "route":
                    entry["entry_routes"].append(component.qualified_name)

        for seam, foreign, from_id, to_id in crossings:
            component = components.get(foreign)
            entry = affected.setdefault(space_of(foreign) or "?", {
                "direct": [], "files": {}, "entry_routes": [], "nodes": 0,
            })
            edge = graph.traverser.describe_edge(from_id, to_id)
            entry["direct"].append({
                "caller" if upstream else "target": foreign,
                "file": component.file_path if component else None,
                "line": component.start_line if component else None,
                "seam": seam,
                "edge": f"{edge.get('edge_type')}/{edge.get('source')}/{edge.get('confidence')}",
                **({"resolved": False} if foreign in unresolved or component is None else {}),
            })

        for entry in affected.values():
            entry["direct"].sort(key=lambda d: (d["seam"], d.get("caller") or d.get("target") or ""))
            entry["files"] = {path: sorted(set(names)) for path, names in sorted(entry["files"].items())}
            entry["entry_routes"] = sorted(set(entry["entry_routes"]))
        affected = dict(sorted(affected.items(), key=lambda kv: (-len(kv[1]["direct"]), -kv[1]["nodes"], kv[0])))

        # A seam "has callers" when anything beyond the space is reachable from
        # it in the result - directly or through the space's own code.
        def reaches_outside(seed: str) -> bool:
            stack, seen = [seed], {seed}
            while stack:
                node = stack.pop()
                for child in children.get(node, []):
                    if child in seen:
                        continue
                    if space_of(child) not in home:
                        return True
                    seen.add(child)
                    stack.append(child)
            return False

        seed_types = {seed: components[seed].type for seed in seeds if seed in components}
        silent = [seed for seed in seeds if not reaches_outside(seed)]
        # Split by kind: a route nobody calls is the actionable line; a type no
        # other repo imports is the normal case for a service's own entities.
        silent_by_kind = {
            "routes": [seed for seed in silent if seed_types.get(seed) == "route"],
            "types": [seed for seed in silent if seed_types.get(seed) in ("class", "interface")],
            "other": [seed for seed in silent if seed_types.get(seed) not in ("route", "class", "interface")],
        }
        silent_by_kind = {kind: ids for kind, ids in silent_by_kind.items() if ids}
        payload: Dict[str, Any] = {
            "seeds": {
                "count": len(seeds),
                "routes": sum(1 for sid in seeds if seed_types.get(sid) == "route"),
                "types": sum(1 for sid in seeds if seed_types.get(sid) in ("class", "interface")),
            },
            "affected_spaces" if upstream else "dependency_spaces": affected,
            "seams_without_callers" if upstream else "components_without_dependencies": silent_by_kind,
            "internal_nodes": internal_nodes,
            "node_count": len(result.visited_nodes),
            "edge_count": len(set(result.edges)),
            "truncated": result.truncated,
            "limits_hit": result.limits_hit,
            "unresolved_endpoints": [
                self._endpoint(graph, endpoint_id,
                    *((parent, endpoint_id) if not upstream else (endpoint_id, parent)))
                for endpoint_id, parent in self._unresolved_parents(result, direction)
            ],
            "spaces_read": list(graph.space_reads),
            "space_reads": len(graph.space_reads),
        }
        payload["complete"] = not result.truncated and not payload["unresolved_endpoints"]
        return payload

    # --- the report form - three engines, one markdown ---------------------------

    @staticmethod
    def _space_search_term(space_id: str) -> str:
        """The default search term for a space: its name without the branch."""
        return space_id.split("@", 1)[0]

    @staticmethod
    def _keyword_rank(component: Component, needle: str) -> Tuple[Optional[int], str]:
        """Where a keyword matched a component, best field first.

        The admin reader's ladder (`_match_rank`), implemented here rather than
        imported: exact name, name, qualified name, file path - a question a
        human asks of an inventory - then docstring/signature/summary.
        """
        name = (component.name or "").lower()
        if name == needle:
            return 4, "name"
        if needle in name:
            return 3, "name"
        if needle in (component.qualified_name or "").lower():
            return 2, "qualified_name"
        if needle in (component.file_path or "").lower():
            return 1, "file_path"
        haystack = " ".join(filter(None, [component.docstring or "",
            component.signature or "", component.summary or ""])).lower()
        if needle in haystack:
            return 0, "docstring"
        return None, ""

    @staticmethod
    def _prose_excerpt(text: str, needle: str, window: int = 160) -> str:
        """A window of prose around the first match, for a repository hit."""
        index = text.lower().find(needle)
        if index < 0:
            return text[:window]
        start = max(0, index - window // 2)
        return text[start:start + window]

    def _blast_keyword_search(self, needle: str, limit: int = 20) -> Dict[str, Any]:
        """The exact engine: case-insensitive substring over repositories and components.

        Two result groups, as the admin reader returns them: a repository hit
        matches a space id or its overview prose; a component hit matches by the
        `_keyword_rank` ladder. Knowledge bases are handed over one at a time, in
        scope order, and the running list is trimmed to `limit` before the next is
        consumed, so the per-space memory bound holds; the reads behind
        them go out through the request graph's concurrent scan, at most
        `max_concurrent_reads` in flight, and the overviews through the same
        fan-out `search_spaces` uses. Until 2026-10-30 both loops read serially -
        space_blast_radius had been left out of the read layer - which
        made the report linear in store size at one round trip per space: 11.3 s
        of a 13 s report at 150 live spaces, against 1.5 s for the graph half; 2.8 s
        and 5 s after, the remainder being the parse of 150 knowledge bases under
        the GIL, which no wider read window shortens.
        """
        needle_lower = needle.strip().lower()
        empty = {"spaces": [], "components": [], "total_components": 0, "space_reads": 0}
        if not needle_lower:
            return empty
        graph = self._scope()
        scope = self._require_spaces(None, graph)

        spaces: List[Dict[str, Any]] = []
        for sid, overview in zip(scope, graph.fan_out(self._overview, scope)):
            in_id = needle_lower in sid.lower()
            in_prose = bool(overview and needle_lower in overview.content.lower())
            if not (in_id or in_prose):
                continue
            spaces.append({
                "space_id": sid,
                "matched": [field for field, hit in (("space_id", in_id), ("overview", in_prose)) if hit],
                "excerpt": (self._prose_excerpt(overview.content, needle_lower)
                    if in_prose and overview else None),
                "rank": 2 if sid.lower() == needle_lower else (1 if in_id else 0),
            })
        spaces.sort(key=lambda hit: (-hit["rank"], hit["space_id"]))

        ranked: List[Tuple[int, str, Dict[str, Any]]] = []
        total = 0
        for sid, kb in graph.scan_spaces(scope):
            if kb is None:
                continue
            hits: List[Tuple[int, str, Dict[str, Any]]] = []
            for component in kb.components:
                rank, field = self._keyword_rank(component, needle_lower)
                if rank is None:
                    continue
                total += 1
                payload = self._component_to_result(component, match="substring")
                payload["matched"] = field
                hits.append((rank, component.qualified_name, payload))
            ranked = sorted(ranked + hits, key=lambda item: (-item[0], item[1]))[:limit]

        return {
            "spaces": spaces[:limit],
            "components": [payload for _, _, payload in ranked],
            "total_components": total,
            "space_reads": len(graph.space_reads),
        }

    def _blast_semantic_search(self, query: str, limit: int = 20) -> Dict[str, Any]:
        """The semantic engine, or an explicit statement of why it did not run.

        Always carries `available`; when false, `reason` is printed verbatim. A
        disabled engine that answered "no results" would be indistinguishable
        from a corpus that has none - the failure this shape exists to avoid.
        """
        def unavailable(reason: str) -> Dict[str, Any]:
            return {"available": False, "reason": reason, "results": [], "seeds": 0,
                "seeds_not_joined": 0, "space_reads": 0}

        if self.vector_index is None:
            return unavailable("No vector index is configured (LOREKEEPER_S3_VECTOR_BUCKET), "
                "so the semantic engine did not run.")
        vector = self._embed_query(query)
        if vector is None:
            return unavailable("The query could not be embedded, so no vector search was run.")
        try:
            hits: List[VectorHit] = self.vector_index.query(vector, top_k=limit, kind="component")
        except Exception as exc:  # reported on the page, never raised
            return unavailable(f"The vector index could not be queried: "
                f"{type(exc).__name__}: {exc}")
        graph = self._scope()
        results: List[Dict[str, Any]] = []
        skipped = 0
        for hit in hits:
            component = graph.ensure_component(hit.id)
            if component is None:
                skipped += 1
                continue
            results.append(self._component_to_result(component, score=hit.score, match="semantic"))
        return {"available": True, "reason": None, "results": results, "seeds": len(hits),
            "seeds_not_joined": skipped, "space_reads": len(graph.space_reads)}

    def _blast_docs_search(self, query: str, limit: int = 10) -> Dict[str, Any]:
        """The documentation engine: `search_docs`, the reference the admin reader mirrors.

        Runs on its own event loop because the fan-out puts it on a worker thread.
        A failure is reported in coverage, as the UI does for a failed request.
        """
        try:
            return asyncio.run(self.search_docs(query, limit=limit))
        except Exception as exc:  # reported, never raised: the other engines still answer
            return {"results": [], "coverage": {"semantic": False, "returned": 0,
                "space_reads": 0, "error": f"{type(exc).__name__}: {exc}"}}

    async def _blast_search_fanout(self, terms: List[str]) -> Dict[str, Any]:
        """Fan the three engines out for every term, concurrently, and merge.

        Every engine is synchronous work (botocore reads, a Bedrock embed, CPU
        over a parsed knowledge base), so each call gets a worker thread - the
        UI's `Promise.all` over three requests, done server-side.
        """
        calls = []
        for term in terms:
            calls += [
                asyncio.to_thread(self._blast_keyword_search, term),
                asyncio.to_thread(self._blast_semantic_search, term),
                asyncio.to_thread(self._blast_docs_search, term),
            ]
        outcomes = await asyncio.gather(*calls)

        def count(value: Any) -> int:
            return len(value) if isinstance(value, (list, tuple)) else int(value or 0)

        exact_spaces: Dict[str, Dict[str, Any]] = {}
        exact_components: Dict[str, Dict[str, Any]] = {}
        semantic_hits: Dict[str, Dict[str, Any]] = {}
        doc_hits: Dict[str, Dict[str, Any]] = {}
        exact_total = 0
        semantic_returned = 0
        seeds_not_joined = 0
        reads = 0
        semantic_available = True
        reasons: List[str] = []
        docs_semantic = False
        docs_errors: List[str] = []
        for index in range(len(terms)):
            keyword, semantic, docs = outcomes[3 * index], outcomes[3 * index + 1], outcomes[3 * index + 2]
            for hit in keyword["spaces"]:
                seen = exact_spaces.get(hit["space_id"])
                if seen is None or hit.get("rank", 0) > seen.get("rank", 0):
                    exact_spaces[hit["space_id"]] = hit
            for hit in keyword["components"]:
                exact_components.setdefault(hit["id"], hit)
            exact_total += keyword["total_components"]
            reads += keyword["space_reads"]
            if semantic["available"]:
                for hit in semantic["results"]:
                    seen = semantic_hits.get(hit["id"])
                    if seen is None or (hit.get("score") or 0) > (seen.get("score") or 0):
                        semantic_hits[hit["id"]] = hit
                semantic_returned += len(semantic["results"])
            else:
                semantic_available = False
                if semantic.get("reason"):
                    reasons.append(semantic["reason"])
            seeds_not_joined += count(semantic.get("seeds_not_joined"))
            reads += semantic.get("space_reads", 0)
            coverage = docs.get("coverage") or {}
            for hit in docs["results"]:
                seen = doc_hits.get(hit["id"])
                if seen is None or (hit.get("score") or 0) > (seen.get("score") or 0):
                    doc_hits[hit["id"]] = hit
            docs_semantic = docs_semantic or bool(coverage.get("semantic"))
            if coverage.get("error"):
                docs_errors.append(coverage["error"])
            reads += coverage.get("space_reads", 0)

        repositories = sorted(exact_spaces.values(), key=lambda h: (-h.get("rank", 0), h["space_id"]))
        documentation = sorted(doc_hits.values(),
            key=lambda h: (h.get("score") is None, -(h.get("score") or 0), h.get("title") or h["id"]))
        return {
            "terms": terms,
            "repositories": repositories,
            "components": self._merge_component_hits(list(exact_components.values()),
                list(semantic_hits.values())),
            "documentation": documentation,
            "exact_total": exact_total,
            "semantic": {
                "available": semantic_available,
                "reason": "; ".join(dict.fromkeys(reasons)) or None,
                "returned": semantic_returned,
                "seeds_not_joined": seeds_not_joined,
            },
            "documentation_engine": ("semantic" if docs_semantic
                else ("substring" if documentation else None)),
            "documentation_errors": docs_errors,
            "space_reads": reads,
        }

    @staticmethod
    def _merge_component_hits(exact: List[Dict[str, Any]], semantic: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Exact hits first, then the semantic ones exact did not already name.

        A hit both engines found is one row tagged with both, carrying the
        semantic score - the admin UI's `mergeHits`, so an agent and a person
        looking at the same question see the same table.
        """
        by_id: Dict[str, Dict[str, Any]] = {}
        for hit in exact:
            by_id[hit["id"]] = {**hit, "engines": ["exact"], "score": None}
        for hit in semantic:
            seen = by_id.get(hit["id"])
            if seen is not None:
                seen["engines"] = ["exact", "semantic"]
                seen["score"] = hit.get("score")
            else:
                by_id[hit["id"]] = {**hit, "engines": ["semantic"], "matched": None}
        return list(by_id.values())

    def _doc_edge_freshness(self, graph: RequestGraph, result: TraversalResult
    ) -> Dict[Tuple[str, str], Dict[str, Any]]:
        """Q5: evidence, not a verdict - the page's own edit time and the
        target space's ingest time, one read_source per doc space in the tree
        and one read_status per referenced code space."""
        edges: List[Tuple[str, str, str, str]] = []  # (from_id, to_id, doc_space, code_space)
        for from_id, to_id in set(result.edges):
            provenance = graph.traverser.get_edge_provenance(from_id, to_id)
            if provenance is None or provenance.edge_type != "DOCUMENTS":
                continue
            doc_space, code_space = space_of(from_id), space_of(to_id)
            if doc_space is None or code_space is None:
                # An ID with no `::` names no space, so there is no manifest to
                # read an edit time from and no status to read an ingest time
                # from. A persisted edge always has both; guarded so a malformed
                # one loses its freshness block instead of the whole trace.
                continue
            edges.append((from_id, to_id, doc_space, code_space))

        # One read_source per doc space and one read_status per code
        # space, the same reads as before, issued together.
        doc_spaces = list(dict.fromkeys(doc for _, _, doc, _ in edges))
        code_spaces = list(dict.fromkeys(code for _, _, _, code in edges))
        sources = graph.fan_out(
            lambda sid: self.storage.read_source(sid) if self.storage else None, doc_spaces)
        statuses = graph.fan_out(
            lambda sid: self.storage.read_status(sid) if self.storage else None, code_spaces)
        edited: Dict[str, Dict[str, Any]] = {
            sid: dict((source or {}).get("edited_at") or {}) for sid, source in zip(doc_spaces, sources)
        }
        ingested: Dict[str, Optional[str]] = {
            sid: (status.last_ingested_at.isoformat() if status and status.last_ingested_at else None)
            for sid, status in zip(code_spaces, statuses)
        }
        freshness: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for from_id, to_id, doc_space, code_space in edges:
            page_id = from_id.split("::", 1)[-1].removeprefix("page.")
            freshness[(from_id, to_id)] = {
                "page_edited_at": edited[doc_space].get(page_id),
                "target_ingested_at": ingested[code_space],
            }
        return freshness

    def _document_references(self, space_id: str, component_id: str) -> List[Dict[str, Any]]:
        """The page's outgoing page links, with the resolution verdict.
        Direct storage reads outside the RequestGraph - the Q5
        precedent: `spaces_read` cannot move, and the reads happen only when
        the document exists. Q14's promise is visible here: a dangling
        reference to a DELETED page says so, with the tombstone's reason - the
        verdict rides the persisted edge evidence, written by the linker."""
        entries: List[Dict[str, Any]] = []
        kb = self.storage.read_knowledge_base(space_id) if self.storage else None
        for target in (kb.references.get(component_id, []) if kb else []):
            entries.append({"page_id": target.split("::", 1)[-1].removeprefix("page."),
                "status": "resolved", "target": target,
            })
        shard = self.storage.read_cross_repo_edges(space_id) if self.storage else None
        remote = [edge for edge in (shard.edges if shard else [])
            if edge.from_id == component_id and edge.edge_type == "REFERENCES_REMOTE"
        ]
        for edge in sorted(remote, key=lambda e: cast(PageMatch, e.match).page_id):
            entry: Dict[str, Any] = {"page_id": cast(PageMatch, edge.match).page_id}
            if edge.to_id:
                entry["status"] = "resolved"
                entry["target"] = edge.to_id
            elif (edge.evidence or "").startswith("deleted:"):
                entry["status"] = "deleted"
                # `deleted: page <id> ('<title>') left <space> (<reason>)` -
                # rsplit survives parens in the title.
                entry["reason"] = (edge.evidence or "").rsplit("(", 1)[-1].rstrip(")")
            else:
                entry["status"] = "pending"
            entries.append(entry)
        return entries

    @staticmethod
    def _unresolved_parents(result: TraversalResult, direction: str
    ) -> List[tuple[str, str]]:
        """Pair each unresolved endpoint with the visited node the edge came from."""
        unresolved = set(result.unresolved_targets)
        pairs: List[tuple[str, str]] = []
        seen: Set[str] = set()
        for from_id, to_id in result.edges:
            endpoint, parent = ((to_id, from_id) if direction == "downstream" else (from_id, to_id)
            )
            if endpoint in unresolved and endpoint not in seen:
                seen.add(endpoint)
                pairs.append((endpoint, parent))
        return pairs

    def _serialize_tree(self,
        graph: RequestGraph,
        root_id: str,
        result: TraversalResult,
        direction: str,
        freshness: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Project a flat `TraversalResult` into a nested tree for JSON output.

        `traverse_*` returns visited nodes, (from, to) edges and a depth map - not a
        tree - so the nesting is reconstructed here. Edges are always recorded in
        call direction, so an upstream trace follows them backwards. Only edges that
        descend one level in `depth_map` are followed, which both keeps the result a
        tree (a node appears at its shortest depth) and guarantees termination on
        cyclic call graphs.

        Each node carries the provenance of the edge that reached it, so a
        heuristic cross-service hop is visibly a guess. Endpoints the store could
        not produce have no depth, so they are attached as `resolved: false`
        leaves rather than pruned - dropping them is what made a walk that
        stopped at a repo boundary look like a walk that found nothing there.

        `freshness` is keyed by the same (from_id, to_id) pair as `edge_of`, and
        a node gets the key only when that pair is in it - so a caller passing
        None (every code-only trace) moves no byte of the output.

        `seams` follows the same rule: downstream only - an untargeted
        call is something a node *depends on*, never something that calls it - and
        only on a node that has one.
        """
        step = 1 if direction == "downstream" else -1
        unresolved = set(result.unresolved_targets)
        children: Dict[str, List[str]] = {}
        edge_of: Dict[str, tuple[str, str]] = {}  # child -> (from_id, to_id)

        for from_id, to_id in set(result.edges):
            parent, child = (from_id, to_id) if step == 1 else (to_id, from_id)
            parent_depth = result.depth_map.get(parent)
            if parent_depth is None:
                continue
            child_depth = result.depth_map.get(child)
            if child_depth is None:
                # No depth: either an unresolved endpoint (kept as a leaf) or a
                # node the node cap stopped us from visiting.
                if child not in unresolved:
                    continue
            elif child_depth != parent_depth + 1:
                continue
            children.setdefault(parent, []).append(child)
            edge_of[child] = (from_id, to_id)

        def build(node_id: str, depth: int) -> Dict[str, Any]:
            component = graph.traverser.components.get(node_id)
            node: Dict[str, Any] = {
                "id": node_id,
                "name": component.qualified_name if component else None,
                "type": component.type if component else None,
                "file": component.file_path if component else None,
                "line": component.start_line if component else None,
                "depth": result.depth_map.get(node_id, depth),
                "resolved": component is not None,
                "space_id": component.space_id if component else space_of(node_id),
                "edge": (graph.traverser.describe_edge(*edge_of[node_id])
                    if node_id in edge_of
                    else None
                ),
                "children": [
                    build(child, depth + 1)
                    for child in sorted(children.get(node_id, []))
                ],
            }
            if freshness and node_id in edge_of and edge_of[node_id] in freshness:
                node["freshness"] = freshness[edge_of[node_id]]
            if step == 1:
                seams = self._seams(graph, node_id)
                if seams:
                    node["seams"] = seams
            return node

        return build(root_id, 0)

    async def get_call_chain(self,
        from_component_id: str,
        to_component_id: str,
        max_depth: int = 10
    ) -> Optional[List[str]]:
        """
        Find call chain between two components.

        Args:
            from_component_id: Source component
            to_component_id: Target component
            max_depth: Maximum search depth

        Returns:
            Qualified names along the path, or None when no path exists. A hop the
            store could not produce is rendered as its raw component ID rather
            than dropped, so the chain is never silently shortened.

        Raises:
            NoKnowledgeBaseError: no store is configured
            UnknownComponentError: either endpoint is not in the knowledge base
        """
        graph = self._scope()

        missing = [
            cid
            for cid in (from_component_id, to_component_id)
            if graph.ensure_component(cid) is None
        ]
        if missing:
            # Distinguishes "no such component" from the legitimate "no path".
            raise UnknownComponentError(f"Component not found: {', '.join(missing)}", component_ids=missing
            )

        # find_paths returns every path it found (List[List[str]]); this tool's
        # contract is a single chain, so take the shortest - BFS yields it first.
        # Intermediate spaces are read as the walk reaches them.
        paths = graph.traverser.find_paths(from_component_id, to_component_id, max_depth, max_paths=1
        )
        if not paths:
            return None

        return [
            component.qualified_name if component else cid
            for cid, component in ((cid, graph.traverser.components.get(cid)) for cid in paths[0]
            )
        ]

    async def list_spaces(self) -> List[Dict[str, Any]]:
        """
        List all available spaces.

        Returns:
            List of space information

        Raises:
            NoKnowledgeBaseError: no store is configured, so the empty list would
                mean "no repositories exist" rather than "not connected"
        """
        if not self.storage:
            raise NoKnowledgeBaseError("No knowledge store is configured: set LOREKEEPER_S3_KB_BUCKET or "
                "serve a local directory with --local-dir"
            )

        space_ids = self.available_spaces()
        spaces = []
        # Each space's status and declared kind, read together through the
        # request's fan-out and assembled in listing order.
        reads = self._scope().fan_out(
            lambda sid: (self.storage.read_status(sid), self._space_kind(sid)), space_ids)

        for space_id, (status, space_kind) in zip(space_ids, reads):
            spaces.append({
                "space_id": space_id,
                # `space_kind`, deliberately not `kind`: the vector metadata's
                # `kind` is per-vector (component/overview/doc_chunk) and this
                # is per-space (code/docs) - two facts that must not share a
                # word in one payload.
                "space_kind": space_kind,
                "repo_url": status.repo_url if status else None,
                "last_commit_sha": status.last_commit_sha if status else None,
                "last_ingested_at": status.last_ingested_at.isoformat() if status and status.last_ingested_at else None,
                "component_count": status.stats.get("components") if status else None
            })

        return spaces

    async def get_file_components(self,
        file_path: str,
        space_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Get all components in a file.

        Naming `space_id` makes this one read. Without it a file path is not an
        address - the same relative path exists in many repos - so every space in
        scope is scanned, read concurrently and filtered one at a time in scope
        order.

        Args:
            file_path: Relative file path
            space_id: Optional space ID to filter

        Returns:
            List of components in the file

        Raises:
            NoKnowledgeBaseError: no store is configured
            UnknownSpaceError: `space_id` is not in the knowledge base
        """
        graph = self._scope()
        # Same contract as search: a typo'd space is an error, not "no files".
        spaces = self._require_spaces([space_id] if space_id else None, graph)

        results = []
        for _, kb in graph.scan_spaces(spaces):
            if kb is None:
                continue
            for component in kb.components:
                if component.file_path != file_path:
                    continue
                results.append({
                    "id": component.id,
                    "type": component.type,
                    "name": component.name,
                    "qualified_name": component.qualified_name,
                    "start_line": component.start_line,
                    "end_line": component.end_line,
                    "signature": component.signature
                })

        return sorted(results, key=lambda x: x["start_line"])


# MCP Tool Definitions
# The advertised names are the contract an agent sees; TOOL_METHODS below binds each
# to the method that answers it. The schema key is "inputSchema" because that is what
# the MCP spec (and mcp.types.Tool) requires.
#
# Every description opens with the question the tool answers and when to reach for it
# - an agent choosing between this surface and grep needs the selection cue first - and
# names no other tool: each one reads on its own.
# Descriptions also state the trust and completeness contract, because a caller that
# cannot see it will read an under-report as an absence: every edge is labelled
# with how it was found, and every truncated answer says so. `mcp.types.Tool`
# drops unknown top-level keys, so the error shape is documented in the text and
# in the server `instructions` rather than as a sibling schema.

_ERROR_CONTRACT = (" On failure returns isError with "
    '{"error":{"code","message"}}; code is one of unknown_space, '
    "unknown_component, no_knowledge_base, invalid_argument. An empty result is "
    "not an error."
)

def _excerpt_around(text: str, query: Optional[str], window: int) -> str:
    """`window` chars of `text` around the first `query` hit, else its opening.

    A hit inside the opening half-window leaves the excerpt byte-identical to
    the original ``text[:window]``; only a later hit moves it, marked by a
    leading ellipsis."""
    index = text.lower().find(query) if query else -1
    start = max(0, index - window // 2)
    if start == 0:
        return text[:window]
    return "…" + text[start:start + window].strip()


# Tool name -> the config field holding its default result count. The
# module-level MCP_TOOLS advertises the fields' built-in defaults; the served
# surface (`tools_for`) advertises the running server's configured values.
_LIMIT_SETTINGS: Dict[str, str] = {
    "search_code": "search_code_default_limit",
    "search_spaces": "search_spaces_default_limit",
    "search_docs": "search_docs_default_limit",
}


def _built_in_limit(tool_name: str) -> int:
    return LorekeeperConfig.model_fields[_LIMIT_SETTINGS[tool_name]].default


MCP_TOOLS = [
    {
        "name": "search_code",
        "description": ("Answers 'where is the code for X': finds components - functions, classes, methods "
            "and route nodes (service endpoints) - by name or meaning, and returns their ids. Use "
            "it when you know a name or part of one, an endpoint path or a behaviour, and want "
            "the component and its id. Matches name, qualified name, signature and docstring, so "
            "'createFoodOrder' finds the method and '/api/v1/foodservice/orders' finds the "
            "endpoint that serves it; the substring pass also matches each component's summary, "
            "ranked below every other field, so a word found only in what a component does still "
            "finds it. It also reads what a component declares and the variables it uses: an "
            "exact declared identity ranks with the name, a declared-name substring next, a "
            "variable-name substring last - so 'ts-order-service' finds the Deployment that runs "
            "it. component_type='route' returns only endpoints. The returned `id` "
            "(`space_id::qualified_name`) is what every component argument takes. Each hit "
            "carries its summary with summary_source and summary_commit_sha, so you often need "
            "not open the file - weight summary_source='llm' prose below the parsed fields beside "
            "it, and read summary=null as 'no summary was generated', not 'not returned'. Ranks "
            "semantically only when a vector index is configured; otherwise each space falls back "
            "to literal substring matching, and coverage says which spaces got which treatment. "
            "Naming space_ids reads only those repositories; omitting it reads every repository. "
            "Check truncated before treating the result set as complete."
            + _ERROR_CONTRACT
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query"
                },
                "space_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of repository spaces to search"
                },
                "component_type": {
                    "type": "string",
                    "enum": sorted(CODE_COMPONENT_TYPES),
                    "description": "Filter by component type"
                },
                "limit": {
                    "type": "integer",
                    "default": _built_in_limit("search_code"),
                    "description": "Maximum results to return; omitted, the server's "
                        "configured default (search_code_default_limit)"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "get_space_overview",
        "description": ("Answers 'what is this repository for': its responsibilities and its seams (the "
            "endpoints it serves and consumes), as prose. Use it to orient in an unfamiliar "
            "repository before looking inside it - the graph says what a repository contains and "
            "how it connects, but only this says what it is *for*. Takes a space_id, or the "
            "prefix of any component id (`space_id::qualified_name`). Returns null when that "
            "repository has no overview - which is an absence of prose, not of code. The prose "
            "carries its provenance (source + generating commit), so weight source='llm' text "
            "below parsed structure and check commit_sha for staleness. Beside the prose: "
            "`provisioned_by` (the infra resources that deploy this repository), `connects_to` "
            "(the resource each configuration variable reaches, via which workload) and "
            "`unresolved_seams` - how many outbound calls still have a placeholder host nothing "
            "resolved; each such call is listed, with its `variable` and the sources `tried`, on "
            "the component that makes it. `service_name_placeholder` is the declared service name "
            "when it was a placeholder (`${SERVICE_NAME}`) the ingest could not use, else null."
        ),
        # MERGE NOTE: was "parameters". These two tool defs were
        # written before the key was renamed to the spec-required "inputSchema";
        # left as "parameters" the SDK advertises a tool with no schema.
        "inputSchema": {
            "type": "object",
            "properties": {
                "space_id": {
                    "type": "string",
                    "description": "Space ID (one repository)"
                }
            },
            "required": ["space_id"]
        }
    },
    {
        "name": "search_spaces",
        "description": ("Answers 'which repository does X': ranks whole-repository overviews against a "
            "capability and returns repositories, not functions. Use it when you know what you "
            "are looking for but not where it lives, and pass the space_ids it returns to narrow "
            "a code search. A repository whose space_id contains the query also matches, and an "
            "exact space_id ('which repo is ts-order-service?' -> query 'ts-order-service') "
            "returns that repository first. Every hit carries an excerpt of its overview, a "
            "window around the query where the prose contains it. Semantic ranking requires a "
            "configured vector index; without one this is a literal substring match over the "
            "space id and the overview prose, so pass a keyword ('payment', 'food') rather than a "
            "question ('which repo handles payments' matches nothing). An empty list means no "
            "overview contained the term, not that no repository has the capability - the "
            "repository names themselves are often enough."
            + _ERROR_CONTRACT
        ),
        # See the MERGE NOTE on get_space_overview: "parameters" -> "inputSchema".
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language description of the capability sought"
                },
                "limit": {
                    "type": "integer",
                    "default": _built_in_limit("search_spaces"),
                    "description": "Maximum repositories to return; omitted, the server's "
                        "configured default (search_spaces_default_limit)"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "get_component",
        "description": ("Answers 'what directly touches this component': where one component is defined, its "
            "signature and summary, and its immediate callers and callees - one hop, no further. "
            "Use it when one level around a single component is enough; it is the cheap answer. "
            "Takes a component_id (`space_id::qualified_name`) exactly as a search returned it - "
            "callables carry a trailing #arity[:type-hash], and an id with that suffix dropped is "
            "refused with the matching ids in `candidates` for you to retry with. Each "
            "caller/callee is an object carrying edge_type, source (ast = proven call site, "
            "heuristic/llm = inferred), confidence and evidence, plus resolved=false when that "
            "endpoint's repo is not in the store. An empty callers list means nothing in the "
            "store calls it. `seams` lists its outbound HTTP calls that reach no component: "
            "status=unresolved when the host is a placeholder (with the `variable` it names), "
            "status=pending when there is no target yet - either the `service` is known but no "
            "route is in scope, or the call names no identity (`service` null). A placeholder "
            "host the ingest rebuilt to a service with no matching route is status=pending, not "
            "unresolved. Each seam's `tried` lists the sources its host was looked up in at "
            "ingest (config, infra, provider:<name>), empty when nothing could be attempted."
            + _ERROR_CONTRACT
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "component_id": {
                    "type": "string",
                    "description": "Component ID (format: space_id::qualified_name)"
                }
            },
            "required": ["component_id"]
        }
    },
    {
        "name": "space_blast_radius",
        "description": ("Answers 'what breaks if I change this repository' and 'who depends on this "
            "service' for a whole repository in one call: every seam the space exposes - its "
            "route nodes and, with include_types, its classes and interfaces - traced backwards "
            "together, callers grouped by service, then file, then symbol, each with the seam it "
            "hits, plus the entry routes of each affected service (the user-facing flows that "
            "break). direction='downstream' answers what the space depends on, grouped the same "
            "way. Use it before changing anything in a repository, instead of tracing its routes "
            "one at a time: one call, one working set, and both consumer populations - callers "
            "of the endpoints (CALLS_REMOTE) and importers of the types (IMPORTS), which a "
            "per-route trace never sees. seams_without_callers lists the seams with no recorded "
            "caller so silence is a stated result. Takes a space_id (or space_ids, several at "
            "once) exactly as the repository listing gives it; check truncated/limits_hit and "
            "unresolved_endpoints before treating the answer as complete. The response is always "
            "JSON. include_mentions=true appends a `mentions` object with what the graph cannot "
            "see - the repositories, components and documentation whose text names the space, "
            "from an exact engine, the semantic index and the documentation index run together "
            "and merged exact-first, each engine stating when it could not run. It reads every "
            "repository in the store, so ask for it only when those mentions matter."
            + _ERROR_CONTRACT
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "space_id": {
                    "type": "string",
                    "description": "Space ID (one repository) whose blast radius to compute; or use space_ids"
                },
                "direction": {
                    "type": "string",
                    "enum": ["downstream", "upstream"],
                    "default": "upstream",
                    "description": "Upstream = who depends on this space, Downstream = what it depends on"
                },
                "max_depth": {
                    "type": "integer",
                    "default": 3,
                    "description": "Hops from the seams (caller method, its controller, its route)"
                },
                "include_types": {
                    "type": "boolean",
                    "default": True,
                    "description": "Upstream only: also seed from classes and interfaces (IMPORTS callers)"
                },
                "space_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Several repositories at once; one graph pass each. Use this or space_id."
                },
                "include_mentions": {
                    "type": "boolean",
                    "default": False,
                    "description": ("Also run the exact, semantic and documentation engines and append "
                        "`mentions`: the repositories, components and documentation whose text "
                        "names the space. Reads every repository in the store; off by default.")
                },
                "query": {
                    "type": "string",
                    "description": ("With include_mentions only: the term the exact, semantic and "
                        "documentation engines search for. Defaults to each space's name without "
                        "its branch.")
                }
            },
            "required": []
        }
    },
    {
        "name": "trace_dependencies",
        "description": ("Answers 'what breaks if I change this' (direction='upstream') and 'what does this "
            "depend on' (direction='downstream'), recursively and across repository boundaries. "
            "Use it before changing anything shared - an endpoint, a shared type, a method other "
            "services reach - and in preference to text search: a cross-repo caller assembles the "
            "URL at runtime from a service name and a path, so its source often does not contain "
            "the route's declared path at all (a caller writing 'stations/{id}' against a route "
            "declared 'stations/{stationsId}'), and grep finds none of those callers. Start from "
            "component_ids - one id, or several walked together in one traversal (every route of "
            "a feature, say) - or from space_id, which seeds upstream from that repository's "
            "routes, classes and interfaces and downstream from all its code; pass exactly one of "
            "the two. format='tree' returns the nested walk, each node carrying the provenance of "
            "the edge that reached it; format='grouped' returns what the walk reached by service "
            "-> file -> symbol, each direct caller (or target) with the seam it hits and the "
            "edge, each affected service's entry routes, and the seams nobody calls stated rather "
            "than omitted. Default: tree for one component id, grouped for several or for a "
            "space_id. Check truncated/limits_hit before concluding the answer is complete, and "
            "unresolved_endpoints for edges whose far side is not in the store. Downstream, a "
            "tree node with outbound HTTP calls that reach no component carries `seams` "
            "(status=unresolved with the placeholder's `variable`, or pending: no target yet, "
            "`service` known with no route in scope or null for no identity), present only when "
            "non-empty. Set include_docs=true to also walk DOCUMENTS edges - wiki pages that "
            "document a component: upstream from a route then includes the runbooks and guides "
            "that reference it, each hop labelled source=ast/human/llm and, in the tree, with "
            "freshness evidence (page edited_at vs target last_ingested_at - judge staleness "
            "yourself). With the flag a doc space's own shape is walkable too: CONTAINS (space -> "
            "pages, parent -> child), DESCRIBED_BY (space -> its description) and "
            "REFERENCES/REFERENCES_REMOTE (page -> page links, including across wiki spaces). "
            "Default false: without it the answer is exactly the code graph."
            + _ERROR_CONTRACT
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "component_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Components to start from (format: space_id::qualified_name), "
                        "walked together in one traversal. Use this or space_id."
                },
                "space_id": {
                    "type": "string",
                    "description": "A repository to start from instead: upstream its routes, classes "
                        "and interfaces; downstream every code component. Use this or component_ids."
                },
                "direction": {
                    "type": "string",
                    "enum": ["downstream", "upstream"],
                    "default": "downstream",
                    "description": "Downstream = what this calls, Upstream = what calls this"
                },
                "max_depth": {
                    "type": "integer",
                    "default": 5,
                    "description": "Maximum traversal depth"
                },
                "format": {
                    "type": "string",
                    "enum": ["tree", "grouped"],
                    "description": "tree = the nested walk, one tree for one id or one per seed for "
                        "several; grouped = all seeds' reach by service -> file -> symbol, with the "
                        "seams nobody calls. Default: tree for one component id, grouped for several "
                        "ids or a space_id."
                },
                "include_docs": {
                    "type": "boolean",
                    "default": False,
                    "description": "Also traverse doc->code "
                        "DOCUMENTS (wiki pages), plus CONTAINS/DESCRIBED_BY/REFERENCES "
                        "within a wiki space and REFERENCES_REMOTE between wiki spaces"
                },
            },
            "required": []
        }
    },
    {
        "name": "find_call_chain",
        "description": ("Answers 'how does this component reach that one': the shortest chain of calls "
            "between two component ids, hops in other repositories included. Use it when you "
            "already suspect a connection and need the path that proves it - not whether a change "
            "reaches something, but how. Both ids are `space_id::qualified_name`. Returns null "
            "when no chain exists; an unknown component is an error, not a null."
            + _ERROR_CONTRACT
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "from_component_id": {
                    "type": "string",
                    "description": "Source component ID"
                },
                "to_component_id": {
                    "type": "string",
                    "description": "Target component ID"
                },
                "max_depth": {
                    "type": "integer",
                    "default": 10,
                    "description": "Maximum search depth"
                }
            },
            "required": ["from_component_id", "to_component_id"]
        }
    },
    {
        "name": "search_docs",
        "description": ("Answers the questions the code cannot - 'what is our retry policy', 'how do I roll "
            "this back' - from prose documentation: runbooks, ADRs, implementation plans and "
            "guides ingested from a wiki. Use it for process, policy and operational knowledge; "
            "it holds no functions, classes or routes, so a code question asked here returns "
            "nothing. Hits are heading-bounded chunks, each carrying its breadcrumb (where in the "
            "wiki it sits), an excerpt that is the exact span that was ranked, the page's own "
            "edited_at, and the component_id that addresses the whole page. genre narrows to one "
            "kind of document ('runbook', 'adr', ...); label narrows to pages carrying one "
            "verbatim page label, evaluated inside the index and echoed in coverage - with label "
            "set there is no substring fallback, so an empty result means no labelled page "
            "matched; related_to takes a service name and narrows to the pages that "
            "documentation-to-code edges actually attach to it, each such hit labelled "
            "narrowed_by=documents_edges. When nothing documents that service the search stays a "
            "plain semantic one and coverage says so (structural_narrowing=false) rather than "
            "implying a structural answer. The coverage block says how the corpus was assembled: "
            "which selectors, which wiki spaces are NOT ingested, how many pages carry no label, "
            "and which account's read access the corpus reflects. The graph is as-of-now - no "
            "history for docs or code - and incident history does not exist here: finding the "
            "runbook works, 'has this failed before' does not."
            + _ERROR_CONTRACT
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language question or phrase to rank chunks against"
                },
                "space_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional doc space IDs to search; omitting it asks the whole index"
                },
                "related_to": {
                    "type": "string",
                    "description": "A service name; narrows to the pages that document it, when any do"
                },
                "genre": {
                    "type": "string",
                    "enum": list(GENRE_VOCABULARY),
                    "description": "Narrow to one document genre, evaluated inside the index"
                },
                "label": {
                    "type": "string",
                    "description": "Narrow to pages carrying this verbatim page label, "
                        "evaluated inside the index; skips the substring fallback"
                },
                "limit": {
                    "type": "integer",
                    "default": _built_in_limit("search_docs"),
                    "description": "Maximum chunks to return; omitted, the server's "
                        "configured default (search_docs_default_limit)"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "get_document",
        "description": ("Answers 'what does the whole page say': one documentation page from the knowledge "
            "store, front matter and all - no wiki call, no credential. Use it when a "
            "documentation excerpt is not enough and you want the full runbook or plan; the "
            "document_id is the component_id a documentation hit carries (`space_id::page.<id>`). "
            "Returns the page body with its chunk markers, the breadcrumb, labels and genre, and "
            "both timestamps: edited_at is when a human last edited the page, "
            "generated_at/commit_sha are when this copy was ingested - judge staleness yourself, "
            "nothing here does. A chunk key (ending #cN) is refused with the document id to retry "
            "with. The graph is as-of-now: only the current version of a page is stored, for docs "
            "as for code. When the page links other wiki pages the payload carries `references` - "
            "each link's page_id with status resolved/pending/deleted (deleted names the "
            "tombstone reason) - at the cost of two extra same-space reads."
            + _ERROR_CONTRACT
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "document_id": {
                    "type": "string",
                    "description": "Document id (format: space_id::page.<page_id>)"
                }
            },
            "required": ["document_id"]
        }
    },
    {
        "name": "list_repositories",
        "description": ("Answers 'what can this knowledge base answer about': every repository it holds, each "
            "with its git URL, last ingested commit and component count. Use it first - one cheap "
            "call, no arguments - and before assuming a repository is absent. Each space_id is "
            "the prefix of every component id in that repository (`space_id::qualified_name`) and "
            "the value every space_id or space_ids argument takes; a stale last_commit_sha is "
            "your warning that answers about that repo lag its working tree."
            + _ERROR_CONTRACT
        ),
        "inputSchema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "get_file_components",
        "description": ("Answers 'what is defined in this file': every component in one file, in line order, "
            "with its id. Use it to turn a file path - from a diff, a stack trace, or a file you "
            "are about to edit - into component ids the graph takes. Name space_id to make it a "
            "single read; without it every repository in scope is scanned, because the same "
            "relative path exists in many repos. An empty list means no component was extracted "
            "from that path in the spaces searched."
            + _ERROR_CONTRACT
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Relative file path within repository"
                },
                "space_id": {
                    "type": "string",
                    "description": "Optional space ID to filter"
                }
            },
            "required": ["file_path"]
        }
    }
]

# Advertised tool name -> method on LorekeeperMCPServer. The advertised name is the
# contract (agents and MCP configs reference it), so where a method was named
# differently the mapping - not a rename - reconciles the two.
TOOL_METHODS: Dict[str, str] = {
    "search_code": "search_components",
    # MERGE NOTE: these two tools were added to MCP_TOOLS on a
    # branch that predated the dispatch map, so they arrived advertised but
    # unmapped - i.e. listed over the protocol and then unreachable. Registered
    # here so the prose layer is actually callable; TOOL_METHODS must stay a
    # total map over MCP_TOOLS (test_every_advertised_tool_is_dispatchable).
    "get_space_overview": "get_space_overview",
    "search_spaces": "search_spaces",
    "get_component": "get_component",
    "trace_dependencies": "trace_dependencies",
    "space_blast_radius": "space_blast_radius",
    "find_call_chain": "get_call_chain",
    "list_repositories": "list_spaces",
    "get_file_components": "get_file_components",
    "search_docs": "search_docs",
    "get_document": "get_document",
}

TOOL_NAMES = [tool["name"] for tool in MCP_TOOLS]


def tools_for(config: LorekeeperConfig) -> List[Dict[str, Any]]:
    """MCP_TOOLS as served under `config`: each search tool's advertised `limit`
    default is the configured one, so the schema states what an omitted
    `limit` returns. Every other byte of the surface is MCP_TOOLS unchanged."""
    tools = copy.deepcopy(MCP_TOOLS)
    for tool in tools:
        setting = _LIMIT_SETTINGS.get(tool["name"])
        if setting is not None:
            tool["inputSchema"]["properties"]["limit"]["default"] = getattr(config, setting)
    return tools


class UnknownToolError(ValueError):
    """Raised when a caller asks for a tool the server does not advertise."""


async def dispatch_tool(server: LorekeeperMCPServer,
    name: str,
    arguments: Optional[Dict[str, Any]] = None
) -> Any:
    """
    Invoke an advertised tool by name.

    Args:
        server: Backend holding the loaded knowledge bases
        name: Advertised tool name (must appear in MCP_TOOLS)
        arguments: Tool arguments, keyed as in the tool's inputSchema

    Returns:
        Whatever the backing method returns (JSON-serializable)

    Raises:
        UnknownToolError: if `name` is not advertised
    """
    method_name = TOOL_METHODS.get(name)
    if method_name is None:
        raise UnknownToolError(f"Unknown tool: {name}. Available: {', '.join(TOOL_NAMES)}"
        )

    method = getattr(server, method_name)
    # One request, one validation scope. Inside it the store LISTs each
    # prefix it touches once and serves every still-current object from its
    # cache; a store without the notion (LocalStorage, test fakes) runs as before.
    request_scope = getattr(server.storage, "request_scope", None)
    if request_scope is None:
        return await method(**(arguments or {}))
    with request_scope():
        return await method(**(arguments or {}))


def render_tool_payload(payload: Any) -> str:
    """
    Serialize a tool result (or error body) for the wire.

    Compact separators: the agent reads tokens, not whitespace, and `indent=2`
    was 27 % of the bytes on a blast-radius question (55 KB vs 41 KB for the same
    16 results). Same keys, same order, same values; only the whitespace moved.
    """
    if isinstance(payload, str):
        # A report is already text for the agent; JSON-encoding it would
        # hand over one quoted line with every newline escaped.
        return payload
    return json.dumps(payload, separators=(",", ":"), default=str)


def _run_tool_to_completion(server: LorekeeperMCPServer, name: str, arguments: Dict[str, Any]) -> Any:
    """Run one tool call on the calling thread, with an event loop of its own."""
    return asyncio.run(dispatch_tool(server, name, arguments))


async def run_tool_offloaded(server: LorekeeperMCPServer, name: str,
    arguments: Optional[Dict[str, Any]] = None,
) -> Any:
    """
    Dispatch a tool call on a worker thread, so the transport's loop stays free.

    Every handler is synchronous work in an ``async def``: botocore reads, a
    Bedrock embed, CPU over a parsed knowledge base. Awaited on the transport's
    loop they blocked it, so a second request waited for the first to finish -
    eight concurrent light traces took 2.8 s, the same as sequentially, and 0.5 s
    when each ran on its own thread. `asyncio.to_thread` copies the
    calling context, so the request scope opened in `dispatch_tool` is the
    thread's own; the store's cache is locked; boto3 clients are thread-safe.
    """
    return await asyncio.to_thread(_run_tool_to_completion, server, name, dict(arguments or {}))


# The instructions an agent host shows its model. A module constant rather than an
# inline literal so the guidance can be pinned by a test: it steers whole-repository
# questions to space_blast_radius's graph answer and names when the mentions block
# earns its cost (2026-10-30; the block reads every knowledge base in the store).
SERVER_INSTRUCTIONS = (
    "Lorekeeper exposes a code knowledge graph over many repositories: "
    "components (functions, classes, methods and route nodes - the endpoints "
    "that are a service's seams) and the edges between them, including edges "
    "that cross a repository boundary.\n\n"
    "Reach for this instead of text search whenever the question is 'what "
    "else is affected'. Grep is fine inside one file; it is wrong at a "
    "service boundary, in three ways this graph is not:\n"
    "- A caller does not write the callee's string. Cross-repo callers build "
    "the URL at runtime from a service name plus a path, and the literal they "
    "do contain often differs from the route's declared path - a caller "
    "writing 'stations/{id}' against a route declared 'stations/{stationsId}'. "
    "Grepping the declared path finds none of them; upstream "
    "trace_dependencies on the route node finds them all.\n"
    "- Substrings over-reach. 'basic/travel' is a substring of "
    "'basic/travels', so a grep-driven edit silently catches a sibling "
    "endpoint. Route nodes are distinct values; strings are not.\n"
    "- A shared type and the endpoint that carries it have different consumer "
    "sets. The services importing a common entity and the services calling "
    "the endpoint that returns it are two different populations; grepping the "
    "type name finds the importers and misses the callers, grepping the path "
    "does the reverse. Full blast radius needs both edge populations, which "
    "is what a trace over IMPORTS and CALLS_REMOTE gives you.\n\n"
    "Route: list_repositories to see what is here, search_spaces or "
    "get_space_overview to pick a repository, search_code to turn a name into "
    "a component id, then get_component for one hop or trace_dependencies for "
    "a tree, and find_call_chain to show the path between two ids. Every id "
    "is `space_id::qualified_name` and every graph tool takes one. When the "
    "question is about a whole repository - its blast radius, who depends on "
    "it, what it depends on - call space_blast_radius(space_id) first and "
    "once; do not trace its routes one at a time. Its payload is the graph answer: "
    "the affected services, their direct callers and entry routes, and the seams "
    "nobody calls. Pass include_mentions=true only when you also need what the "
    "graph cannot see - the repositories, components and documentation that merely "
    "mention the space - knowing it runs the exact, semantic and documentation "
    "engines over the whole store and appends a `mentions` object several times "
    "the size of the graph answer.\n\n"
    "Repositories are read per request and only where a query reaches: a "
    "component lookup opens its own repo (plus its neighbours' repos, to "
    "name them), and a trace crosses into another repo only when an edge "
    "does. Every answer therefore reflects the current store - there is no "
    "warm cache to go stale - and reports spaces_read.\n\n"
    "Every edge is labelled with how it was found: source='ast' is a proven "
    "call site, 'heuristic'/'llm' is inferred and carries a confidence "
    "below 1.0 - treat those as guesses, not facts. Results that were cut "
    "short set truncated=true and list limits_hit; endpoints in repos that "
    "are not loaded appear with resolved=false rather than being omitted. "
    "An absent caller is therefore always distinguishable from an "
    "unreported one.\n\n"
    "Errors use one shape: " + json.dumps(ERROR_SCHEMA)
)


def build_mcp_server(backend: LorekeeperMCPServer) -> "Any":
    """
    Wrap the backend in a real MCP server: advertise MCP_TOOLS, dispatch calls.

    Imported lazily so the module stays importable (and the rest of the package
    testable) on installs without the `mcp` SDK.
    """
    import mcp.types as types
    from mcp.server.lowlevel import Server

    async def on_list_tools(ctx: Any, params: Any) -> Any:
        return types.ListToolsResult(tools=[types.Tool.model_validate(tool)
            for tool in tools_for(backend.config)]
        )

    async def on_call_tool(ctx: Any, params: Any) -> Any:
        try:
            result = await run_tool_offloaded(backend, params.name, dict(params.arguments or {}))
        except ToolError as exc:
            # An expected refusal (unknown space, missing component, ...): one
            # error shape, on the protocol's error channel so it can never be
            # mistaken for data.
            logger.info(f"Tool {params.name} refused: {exc.code}: {exc}")
            return types.CallToolResult(content=[types.TextContent(type="text", text=render_tool_payload(exc.as_dict()))],
                is_error=True,
            )
        except Exception as exc:  # surfaced to the agent, not fatal to the server
            logger.exception(f"Tool {params.name} failed")
            code = "unknown_tool" if isinstance(exc, UnknownToolError) else "internal_error"
            body = {"error": {
                "code": code,
                "message": f"{type(exc).__name__}: {exc}",
            }}
            return types.CallToolResult(content=[types.TextContent(type="text", text=render_tool_payload(body))],
                is_error=True,
            )

        return types.CallToolResult(content=[types.TextContent(type="text", text=render_tool_payload(result))]
        )

    return Server(name=SERVER_NAME,
        version=SERVER_VERSION,
        instructions=SERVER_INSTRUCTIONS,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


async def serve_stdio(backend: LorekeeperMCPServer) -> None:
    """
    Serve MCP over stdio, blocking until the client closes the transport.

    Nothing may be written to stdout while this runs - stdout is the JSON-RPC
    channel. Callers are responsible for pointing logging at stderr.
    """
    from mcp.server.stdio import stdio_server

    mcp_server = build_mcp_server(backend)
    logger.info(f"Serving MCP over stdio: {len(TOOL_NAMES)} tools, "
        f"{len(backend.available_spaces())} spaces queryable "
        "(read per request, nothing preloaded)"
    )
    async with stdio_server() as (read_stream, write_stream):
        await mcp_server.run(read_stream, write_stream, mcp_server.create_initialization_options()
        )
    logger.info("Transport closed, shutting down")


async def build_backend(config: Optional[LorekeeperConfig] = None,
    space_ids: Optional[List[str]] = None,
    local_dir: Optional[Path] = None,
) -> LorekeeperMCPServer:
    """
    Construct the backend. No knowledge base is read until a tool is called.

    Boot is a LIST plus the hyperspace records - the embedding-pin gate
    reads each `hyperspaces/<id>.json` to refuse a mismatched configuration
    before any query is answered. Still flat in the size of the corpus
    (records, never spaces) instead of ~4 s / ~2.4 GB at 150 repos; `space_ids`
    is a *scoping* list saying which spaces may be queried, not an instruction
    to load them.

    Args:
        config: Configuration (read from the environment when omitted)
        space_ids: Restrict queries to these spaces; all of them when omitted
        local_dir: Serve from this local directory instead of S3
    """
    config = config or LorekeeperConfig()

    storage: Optional[KnowledgeStore] = None
    root = local_dir or (Path(config.local_kb_dir) if config.local_kb_dir else None)
    if root:
        from lorekeeper.storage.local_storage import LocalStorage

        storage = LocalStorage(root)
        logger.info(f"Serving knowledge base from local directory {root}")

    backend = LorekeeperMCPServer(config, storage=storage, space_scope=list(space_ids) if space_ids else None
    )
    if not backend.storage:
        logger.warning("No knowledge store configured - tools will answer, but with no data. "
            "Set LOREKEEPER_S3_KB_BUCKET or pass a local directory."
        )
    # The embedding pin, checked at boot - the last honest place to
    # refuse. A query embedded by a different model than the corpus fails
    # nowhere at query time (the index answers, the rankings are garbage), so
    # a pinned record that disagrees with this configuration must stop the
    # server before it answers anything. Boot stays flat in corpus size: this
    # reads the handful of hyperspace records, never a knowledge base. An
    # unpinned record predates the pin - the stated rule is warn and proceed.
    if backend.storage is not None:
        for hyperspace_id in backend.storage.list_hyperspaces():
            record = backend.storage.read_hyperspace(hyperspace_id)
            if record is None:
                continue
            conflict = embedding_pin_conflict(record, config.models.embedding.id,
                config.models.embedding.dimension,
            )
            if conflict:
                raise ValueError(conflict)
            if record.embedding_model_id is None:
                logger.warning("%s", embedding_pin_missing_warning(hyperspace_id))
    if backend.vector_index is not None:
        # Semantic search is configured, so the first search would build
        # the Bedrock client on the request path; build it here instead.
        try:
            backend.warm_embedder()
        except Exception as exc:  # the search path degrades to substring anyway
            logger.warning(f"Query embedder not built at boot: {exc}")
    return backend


async def main() -> None:
    """Load the knowledge bases and serve MCP over stdio until the client leaves."""
    backend = await build_backend()
    await serve_stdio(backend)


if __name__ == "__main__":
    # stderr: stdout belongs to the JSON-RPC transport.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    asyncio.run(main())
