"""
Embedding generation using AWS Bedrock, and the S3 Vectors index that stores the
result. Implements the semantic search layer for Option B.

Bedrock produces the vector; **S3 Vectors is the only place one is stored.** There
is no JSON copy and no in-memory scan: a query is one ``QueryVectors`` call that
returns top-K seed IDs, with ``space_id``/``kind``/``type`` filters evaluated
inside the index.
"""

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, List, Dict, Optional, Sequence, Set, Tuple

if TYPE_CHECKING:
    from lorekeeper.ingestion.documents.chunker import DocumentChunk
import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import (ClientError,
    CredentialRetrievalError,
    NoCredentialsError,
    PartialCredentialsError,
    ProfileNotFound,
    SSOError,
    TokenRetrievalError,
)

from lorekeeper.models.config import is_cohere_embedding
from lorekeeper.models.schema import (Component,
    ComponentEmbedding,
    EmbeddingIndex,
    EmbeddingKind,
    KnowledgeBase,
    SpaceOverview,
    overview_vector_key,
)

logger = logging.getLogger(__name__)

#: botocore raises a dedicated class when no usable credential could be produced.
_UNUSABLE_CLIENT = (NoCredentialsError,
    PartialCredentialsError,
    CredentialRetrievalError,
    TokenRetrievalError,
    SSOError,
    ProfileNotFound,
)

#: An expired or rejected credential arrives as a ClientError, which has no
#: dedicated class - so match its structured error code, never its message.
_UNUSABLE_CLIENT_CODES = frozenset({
    "AccessDeniedException",
    "ExpiredToken",
    "ExpiredTokenException",
    "InvalidClientTokenId",
    "InvalidSignatureException",
    "UnauthorizedException",
    "UnrecognizedClientException",
})


def _cannot_be_about_one_text(exc: BaseException) -> bool:
    """True when the client cannot talk to Bedrock at all, whatever the input.

    Retrying such a failure per component turns one broken run into thousands of
    attributed component failures, each paid for at the full retry budget.
    """
    if isinstance(exc, _UNUSABLE_CLIENT):
        return True
    if isinstance(exc, ClientError):
        code = exc.response.get("Error", {}).get("Code", "")
        return code in _UNUSABLE_CLIENT_CODES
    return False


def identity_lines(component: Component) -> List[str]:
    """What the component declares and the variables it uses, one line per kind.

    The identities a caller addresses are not always the component's name: a
    Terraform Deployment is labelled ``ts_order_service`` and declares
    ``ts-order-service``, and the variables a contract names (``ORDER_MYSQL_HOST``)
    sit in ``env_contracts.json``, on no component. Neither reached the embedding
    input or the overview inventory, so search could not find the resource that
    provisions a service by the name the service goes by.

    Folded generically, every kind of ``declares`` in sorted order, so a kind a later
    unit adds appears without a change here. Values are sorted and deduped so two
    builds over one commit write one text; an empty dict, an empty kind or an empty
    variable list writes nothing - a component with nothing to fold keeps the exact
    text it had, which is what keeps ``components_to_embed`` from re-embedding it.
    Only what the component DECLARES or a contract NAMES is written - names, never
    a value.
    """
    lines: List[str] = []
    declared = component.declares or {}
    for kind in sorted(declared):
        values = sorted(set(declared[kind] or []))
        if values:
            lines.append(f"declares {kind}: {', '.join(values)}")
    names = sorted(set(component.variables or []))
    if names:
        lines.append(f"uses variables: {', '.join(names)}")
    return lines


def embedding_text(component: Component, source_code: Optional[str] = None) -> str:
    """The exact text a component is embedded from.

    Its own function so a re-ingest can ask whether a component's vector would
    change *before* paying Bedrock for it - see ``components_to_embed``.
    """
    # Meaning first, identity second, filterable facts last and on one line: a
    # query matches prose, and every field here is also queryable as metadata.
    text_parts: List[str] = []

    if component.summary:
        text_parts.append(component.summary)

    if component.docstring:
        text_parts.append(component.docstring)

    text_parts.append(component.signature or component.qualified_name)

    if component.signature:
        text_parts.append(component.qualified_name)

    text_parts.append(f"{component.type} in {component.language} at {component.file_path}")

    text_parts.extend(identity_lines(component))

    # The evaluated values are what an operator searches for - a queue's
    # real name, a VPC id - so they join the input, and only for the components an
    # artefact spoke about, which is what lets components_to_embed re-embed exactly those.
    evaluated = getattr(component, "evaluated", None)
    if evaluated is not None and evaluated.values:
        rendered = ", ".join(f"{key}={value}" for key, value in evaluated.values.items())
        text_parts.append(f"evaluated: {rendered}")

    if source_code:
        text_parts.append(source_code)

    return "\n".join(text_parts)


def components_to_embed(kb: KnowledgeBase,
    prior_kb: Optional[KnowledgeBase] = None,
    indexed_ids: Optional[Set[str]] = None,
) -> List[Component]:
    """The components an ingest has to embed: new, missing a vector, or changed.

    Without `prior_kb` that is all of them - a full build has nothing to compare
    against. With one, an incremental run embeds only what actually moved:
    one Bedrock call per component, so re-embedding a whole merged knowledge base
    after a one-file commit cost as much as the full build it was meant to avoid.

    The test is the embedding *input*, not the file diff: a component whose text is
    unchanged has an unchanged vector already in the index, and one whose summary or
    signature changed needs a new one whichever file it came from.

    `indexed_ids` is what the index actually holds, and it overrides that
    comparison: a component with no vector is a target however little it changed.
    Two knowledge bases agreeing says nothing about whether the write landed, and
    the freshness gate means no later run at this commit will look again.
    """
    if prior_kb is None:
        return list(kb.components)
    prior = {c.id: embedding_text(c) for c in prior_kb.components}
    return [c for c in kb.components
            if prior.get(c.id) != embedding_text(c)
            or (indexed_ids is not None and c.id not in indexed_ids)]


def chunks_to_embed(chunks: Sequence["DocumentChunk"],
    prior_kb: Optional[KnowledgeBase] = None,
    indexed_ids: Optional[Set[str]] = None,
    changed_component_ids: Optional[Set[str]] = None,
) -> List["DocumentChunk"]:
    """The chunks an ingest has to embed: new, missing a vector, or moved.

    The chunk analogue of `components_to_embed`, diffing chunk keys. A chunk's
    embedding input is its text, which the prior knowledge base does not hold -
    so `changed_component_ids` (from the source-version diff) stands in for the
    content comparison: a chunk of a document whose version moved always
    re-embeds, however its keys line up. Without it, a re-fetched page whose
    chunk count happened not to change would silently keep last ingest's
    vectors - a wrong answer, not a failure.

    A chunk whose key the prior KB already accounts for AND the index holds,
    on an unmoved document, is skipped - the --force-at-an-unchanged-digest
    case, where the digest proves the text identical.
    """
    if prior_kb is None:
        return list(chunks)
    from lorekeeper.ingestion.documents.base import chunk_key

    prior_keys: Set[str] = set()
    for component in prior_kb.components:
        for i in range(component.chunk_count or 0):
            prior_keys.add(chunk_key(component.id, i))
    changed = changed_component_ids or set()
    return [c for c in chunks
            if c.component_id in changed
            or c.key not in prior_keys
            or (indexed_ids is not None and c.key not in indexed_ids)]


class EmbeddingGenerator:
    """Generates embeddings using AWS Bedrock."""

    def __init__(self,
        model_id: str = "global.cohere.embed-v4:0",
        region: str = "us-east-1",
        client: Optional[Any] = None,
        profile: Optional[str] = None,
        batch_size: int = 96,
        concurrency: int = 4,
    ):
        """
        Initialize embedding generator.

        Args:
            model_id: Bedrock embedding model ID. It selects the wire format, so
                changing the model is configuration only.
            region: AWS region
            client: Pre-built ``bedrock-runtime`` client (tests/injection)
            profile: Named AWS profile; None uses the default credential chain
            batch_size: Texts per request. A model that cannot batch takes 1.
            concurrency: Requests in flight.
        """
        self.model_id = model_id
        self.region = region
        # Adaptive retry belongs here, not in an operator's environment: raising
        # concurrency is what makes RPM throttling likely.
        cfg = BotoConfig(retries={"max_attempts": 10, "mode": "adaptive"},
            max_pool_connections=max(10, concurrency * 2),
        )
        # Only a named profile builds a Session; without one the default client
        # keeps the default credential chain (and the injection seam) unchanged.
        self.bedrock_runtime = client or (boto3.Session(profile_name=profile).client('bedrock-runtime', region_name=region, config=cfg)
            if profile else boto3.client('bedrock-runtime', region_name=region, config=cfg)
        )
        self.batch_size = max(1, batch_size)
        self.concurrency = max(1, concurrency)
        #: Requests actually issued - one per batch, not one per text.
        self.requests_made = 0
        self._requests_lock = threading.Lock()
        # Cohere and Titan disagree on request keys, response shape and output
        # dimension; the model ID is what picks between them.
        self._cohere = is_cohere_embedding(model_id)
        #: Dimension of the last vector the model returned; 0 until one has been.
        self.dimensions = 0

    @staticmethod
    def _clip(text: str) -> str:
        # ~7500 tokens at 4 chars/token, inside both models' input limit.
        return text[:30000] if len(text) > 30000 else text

    def generate_embeddings(self, texts: Sequence[str], input_type: str = "search_document"
    ) -> List[List[float]]:
        """One request for up to ``batch_size`` texts, in the order given.

        Args:
            texts: Texts to embed. Must not exceed ``batch_size``.
            input_type: The corpus embeds as ``search_document`` and a query as
                ``search_query``. Cohere-only; Titan has no equivalent.

        Returns:
            One vector per input text, positionally aligned.
        """
        if not texts:
            return []
        if len(texts) > self.batch_size:
            raise ValueError(f"{len(texts)} texts exceeds batch_size {self.batch_size}")
        if not self._cohere and len(texts) > 1:
            raise ValueError(f"{self.model_id} accepts one text per request; set batch_size=1")

        clipped = [self._clip(t) for t in texts]
        if self._cohere:
            body = json.dumps({
                "texts": clipped,
                "input_type": input_type,
                "embedding_types": ["float"],
            })
        else:
            body = json.dumps({"inputText": clipped[0], "normalize": True})

        response = self.bedrock_runtime.invoke_model(modelId=self.model_id,
            body=body,
            contentType='application/json',
            accept='application/json'
        )
        with self._requests_lock:
            self.requests_made += 1

        response_body = json.loads(response['body'].read())
        # Cohere keys its vectors by embedding type; Titan returns just the one.
        vectors = (response_body["embeddings"]["float"] if self._cohere
            else [response_body["embedding"]]
        )
        # A short response would otherwise misalign vectors with components.
        if len(vectors) != len(clipped):
            raise ValueError(f"model returned {len(vectors)} vectors for {len(clipped)} texts")

        self.dimensions = len(vectors[0])
        return vectors

    def generate_embedding(self, text: str, input_type: str = "search_document"
    ) -> List[float]:
        """One text's vector - the query path, and any single-component caller."""
        return self.generate_embeddings([text], input_type)[0]

    def generate_component_embedding(self, component: Component, source_code: Optional[str] = None
    ) -> Tuple[List[float], str]:
        """
        Generate embedding for a component.

        Args:
            component: Component to embed
            source_code: Optional source code snippet

        Returns:
            Tuple of (embedding_vector, text_content_used)
        """
        text_content = embedding_text(component, source_code)
        embedding = self.generate_embedding(text_content)

        return embedding, text_content

    def generate_overview_embedding(self, overview: SpaceOverview
    ) -> ComponentEmbedding:
        """
        Embed a space overview as its own index entry.

        Keyed ``<space_id>::overview`` and tagged ``kind="overview"`` so coarse
        retrieval works - "which repo handles payments?" should match one overview,
        not fifty functions - without polluting component lookups.

        Args:
            overview: The space's SpaceOverview

        Returns:
            The overview's ComponentEmbedding entry
        """
        text_content = f"Repository overview: {overview.space_id}\n{overview.content}"
        return ComponentEmbedding(component_id=overview_vector_key(overview.space_id),
            space_id=overview.space_id,
            kind="overview",
            component_type="overview",
            file_path="overview.md",
            vector=self.generate_embedding(text_content),
        )

    def generate_for_knowledge_base(self,
        kb: KnowledgeBase,
        overview: Optional[SpaceOverview] = None,
        components: Optional[Sequence[Component]] = None,
    ) -> EmbeddingIndex:
        """
        Generate an embedding for every component in a knowledge base, plus the
        space overview when one is supplied.

        Args:
            kb: KnowledgeBase whose components to embed
            overview: The space's overview, embedded as its own ``kind="overview"``
                entry. Omitted only when no overview exists.
            components: The subset to embed - ``components_to_embed`` on an
                incremental run. Defaults to every component in `kb`.

        Returns:
            EmbeddingIndex ready to publish into the vector index
        """
        targets = list(kb.components if components is None else components)
        batches = [targets[i:i + self.batch_size]
                   for i in range(0, len(targets), self.batch_size)]

        def entry(component: Component, vector: List[float]) -> ComponentEmbedding:
            return ComponentEmbedding(component_id=component.id,
                space_id=component.space_id,
                kind="component",
                component_type=component.type,
                file_path=component.file_path,
                vector=vector,
            )

        def run_batch(batch: List[Component]) -> List[ComponentEmbedding]:
            try:
                vectors = self.generate_embeddings([embedding_text(c) for c in batch])
                return [entry(c, v) for c, v in zip(batch, vectors, strict=True)]
            except Exception as exc:
                # A client that cannot reach Bedrock at all fails the run once, rather
                # than once per component at the full retry budget.
                if _cannot_be_about_one_text(exc):
                    raise
                # One bad text must not cost the other 95 their vectors, and the
                # failure has to name the component that caused it.
                if len(batch) == 1:
                    logger.warning(f"Failed to embed component {batch[0].id}: {exc}")
                    return []
                logger.warning(f"Batch of {len(batch)} failed ({exc}); retrying individually")
                return [e for c in batch for e in run_batch([c])]

        embeddings: List[ComponentEmbedding] = []
        dimensions = 0
        if batches:
            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                for done in pool.map(run_batch, batches):
                    embeddings.extend(done)
        if embeddings:
            dimensions = len(embeddings[0].vector)

        if overview is not None:
            try:
                overview_entry = self.generate_overview_embedding(overview)
                dimensions = dimensions or len(overview_entry.vector)
                embeddings.append(overview_entry)
            except Exception as e:
                logger.warning(f"Failed to embed overview for {kb.space_id}: {e}")

        return EmbeddingIndex(space_id=kb.space_id,
            model_id=self.model_id,
            dimensions=dimensions,
            embeddings=embeddings,
        )

    def generate_for_document_chunks(self,
        kb: KnowledgeBase,
        chunks: Sequence["DocumentChunk"],
        overview: Optional[SpaceOverview] = None,
        genres: Optional[Dict[str, List[str]]] = None,
        labels: Optional[Dict[str, List[str]]] = None,
    ) -> EmbeddingIndex:
        """A doc space's vectors: one per chunk, plus the space overview.

        The chunk analogue of ``generate_for_knowledge_base``: for a doc space
        the retrieval unit is the chunk, so no ``kind="component"`` vector is
        written at all - the document and collection components are graph
        nodes, not embeddings. Each entry's ``type``/``file_path`` come from
        the chunk's parent component, which is what document-scoped filtering
        narrows on; ``genres``/``labels`` are per-component maps stamped on
        every chunk of that component, so two chunks of one page cannot
        disagree.
        """
        by_id = {c.id: c for c in kb.components}
        genres = genres or {}
        labels = labels or {}
        batches = [list(chunks)[i:i + self.batch_size]
                   for i in range(0, len(chunks), self.batch_size)]

        def entry(chunk: "DocumentChunk", vector: List[float]) -> ComponentEmbedding:
            parent = by_id.get(chunk.component_id)
            return ComponentEmbedding(component_id=chunk.key,
                space_id=kb.space_id,
                kind="doc_chunk",
                component_type=parent.type if parent else "document",
                file_path=parent.file_path if parent else "",
                vector=vector,
                genre=genres.get(chunk.component_id, []),
                labels=labels.get(chunk.component_id, []),
            )

        def run_batch(batch: List["DocumentChunk"]) -> List[ComponentEmbedding]:
            try:
                vectors = self.generate_embeddings([c.text for c in batch])
                return [entry(c, v) for c, v in zip(batch, vectors, strict=True)]
            except Exception as exc:
                if _cannot_be_about_one_text(exc):
                    raise
                if len(batch) == 1:
                    logger.warning(f"Failed to embed chunk {batch[0].key}: {exc}")
                    return []
                logger.warning(f"Batch of {len(batch)} chunks failed ({exc}); retrying individually"
                )
                return [e for c in batch for e in run_batch([c])]

        embeddings: List[ComponentEmbedding] = []
        dimensions = 0
        if batches:
            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                for done in pool.map(run_batch, batches):
                    embeddings.extend(done)
        if embeddings:
            dimensions = len(embeddings[0].vector)
        if overview is not None:
            try:
                overview_entry = self.generate_overview_embedding(overview)
                dimensions = dimensions or len(overview_entry.vector)
                embeddings.append(overview_entry)
            except Exception as exc:
                logger.warning(f"Failed to embed overview for {kb.space_id}: {exc}")

        return EmbeddingIndex(space_id=kb.space_id,
            model_id=self.model_id,
            dimensions=dimensions,
            embeddings=embeddings,
        )

    # MERGE NOTE: `batch_generate_embeddings` was here and is deleted. It
    # had no callers, and its failure path appended a zero vector - which is not a
    # missing entry but an entry that scores cosine 0.0 against every query, so a
    # throttled call became a permanently unreachable component instead of an error.


@dataclass(frozen=True)
class VectorHit:
    """One top-K result from the index: a seed component ID plus its metadata.

    The query path is ``S->>V: query`` / ``V-->>S: seed component
    id(s)`` - the index answers with identity, and the service layer joins that
    back to structure by component ID. So a hit deliberately carries no
    component body, no source text and no vector.
    """

    id: str
    score: float
    space_id: str
    kind: str
    component_type: str
    file_path: str


def build_metadata_filter(space_ids: Optional[Sequence[str]] = None,
    component_type: Optional[str] = None,
    kind: Optional[EmbeddingKind] = "component",
    *,
    genre: Optional[str] = None,
    label: str | None = None,
    file_paths: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Build the S3 Vectors metadata filter for a query.

    This is the whole point of the metadata: S3 Vectors "performs
    vector search and filter evaluation in tandem", so a filter built here is
    evaluated *inside* the index while it walks candidates - it is not a
    post-filter over a full result set, and it never materialises the vectors it
    rejects.

    ``genre`` is refused unless ``kind == "doc_chunk"``. Code vectors carry no
    `genre` key, so a clause naming it silently drops every one of them - and
    the failure is a quietly narrower result set, not an error. The guard lives
    here because this is the one place every filter is built, so a call site
    added later cannot get it wrong. ``$eq`` against a list matches ANY
    element, so a page whose genre is ``["runbook","payments"]`` matches
    ``runbook`` - no primary-genre rule is needed.

    ``file_paths`` follows the ``space_ids`` shape. For a doc chunk `file_path`
    IS the document identity, which is what `related_to` narrows on;
    unused in slice (a), added here because a second widening of this function
    is a second chance to get the ``$and`` assembly wrong.

    Returns None when nothing is constrained, so the caller omits ``filter``
    entirely rather than sending an empty document.
    """
    if genre is not None and kind != "doc_chunk":
        raise ValueError("genre filters doc chunks only; kind must be 'doc_chunk'")
    # `label` (the verbatim page labels) mirrors `genre` (their mapped,
    # closed-vocabulary form) - same guard, same reason, same any-element `$eq`
    # semantics. Label-less pages carry the `['unlabelled']` sentinel (written
    # unconditionally since 2026-08-27; S3 Vectors rejects empty arrays), so a
    # real-label clause excludes them by plain non-match and key-absence never
    # has to be special-cased.
    if label is not None and kind != "doc_chunk":
        raise ValueError("label filters doc chunks only; kind must be 'doc_chunk'")

    clauses: List[Dict[str, Any]] = []

    if kind is not None:
        clauses.append({"kind": {"$eq": kind}})
    if component_type:
        clauses.append({"type": {"$eq": component_type}})
    if space_ids:
        unique = list(dict.fromkeys(space_ids))
        clauses.append({"space_id": {"$eq": unique[0]} if len(unique) == 1 else {"$in": unique}}
        )
    if genre is not None:
        clauses.append({"genre": {"$eq": genre}})
    if label is not None:
        clauses.append({"labels": {"$eq": label}})
    if file_paths:
        unique = list(dict.fromkeys(file_paths))
        clauses.append({"file_path": {"$eq": unique[0]} if len(unique) == 1 else {"$in": unique}}
        )

    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class MissingResource(RuntimeError):
    """A bucket or index the config names is absent; only `lorekeeper init` creates one."""


class VectorIndexMismatch(RuntimeError):
    """An existing index disagrees with the configured embedding model.

    ``dimension`` and ``distanceMetric`` are fixed at index creation - the only
    two things in the vector layer a full-fidelity copy cannot undo - so this is
    a misconfiguration, not a transient failure. Its own type so the trigger
    tier can tell the two apart.
    """


class S3VectorsClient:
    """The vector index: a real Amazon S3 Vectors bucket + index.

    Replaces the JSON-blob-plus-linear-cosine arrangement that preceded it. The
    index is keyed ``<space_id>::<component_id>``
    for components (which the namespaced component ID already is) and
    ``<space_id>::overview`` for a space overview - and carries
    ``{space_id, kind, type, file_path}`` as filterable metadata.

    Cosine is the index's distance metric, so nothing here computes similarity.
    ``QueryVectors`` returns a *distance*; ``1 - distance`` is the cosine
    similarity, which is what the ``score`` field of a hit reports (so scores stay
    comparable with what the previous cosine path produced).
    """

    #: PutVectors/DeleteVectors accept at most 500 keys per request.
    BATCH_SIZE = 500

    #: ListVectors returns at most 1000 keys per page.
    LIST_PAGE_SIZE = 1000

    def __init__(self,
        vector_bucket: str,
        index_name: str = "components",
        region: str = "us-east-1",
        dimension: Optional[int] = None,
        client: Optional[Any] = None,
        profile: Optional[str] = None,
    ):
        """
        Args:
            vector_bucket: S3 Vectors vector bucket name
            index_name: Vector index within that bucket
            region: AWS region
            dimension: Vector dimensionality, taken from the embedding model's own
                response. Required to create an index; unused to query or delete.
            client: Pre-built ``s3vectors`` client (tests/injection)
            profile: Named AWS profile; None uses the default credential chain
        """
        self.vector_bucket = vector_bucket
        self.index_name = index_name
        self.region = region
        self.dimension = dimension
        self.client = client or (boto3.Session(profile_name=profile).client("s3vectors", region_name=region)
            if profile else boto3.client("s3vectors", region_name=region)
        )
        #: Entries the last `put` dropped because another shared their key.
        self.collapsed_keys = 0

    # --- write path (ingest) ---

    def ensure_index(self) -> None:
        """Verify the vector index exists and matches the model; never create it.

        The vector bucket and index are resources of the `lorekeeper` CloudFormation
        stack, so a missing one means `lorekeeper init` has not been run for this
        config. Distance metric and dimension are fixed at creation, so an index
        that does not match the configured model is refused here, before a single
        vector is written, rather than discovered as a rejected batch.

        Raises:
            ValueError: no dimension to verify against.
            MissingResource: the bucket or index is absent.
            VectorIndexMismatch: dimension or distanceMetric differs.
        """
        if not self.dimension:
            raise ValueError("cannot verify a vector index without a dimension - it must come "
                "from the embedding model's response, not a default"
            )
        try:
            self._assert_index_compatible()
        except ClientError as e:
            if e.response["Error"]["Code"] not in ("NotFoundException", "ResourceNotFoundException"):
                raise
            raise MissingResource(f"vector index {self.index_name!r} in bucket {self.vector_bucket!r} does not "
                f"exist. The vector bucket and index are created only by the `lorekeeper` "
                f"stack - run `lorekeeper init`."
            ) from e

    def _assert_index_compatible(self) -> None:
        """Raise unless the existing index matches the configured model.

        Raises:
            VectorIndexMismatch: dimension or distanceMetric differs.
        """
        response = self.client.get_index(vectorBucketName=self.vector_bucket,
            indexName=self.index_name,
        )
        index = response.get("index") or {}
        found_dimension = index.get("dimension")
        found_metric = index.get("distanceMetric")
        if found_dimension != self.dimension or found_metric != "cosine":
            raise VectorIndexMismatch(f"index {self.index_name!r} in {self.vector_bucket!r} was created with "
                f"dimension={found_dimension}, distanceMetric={found_metric!r}; the "
                f"configured embedding model needs dimension={self.dimension}, "
                f"distanceMetric='cosine'. Neither can change on an existing index - "
                f"fix the configured model, or migrate to a new index."
            )

    def put(self, entries: Iterable[ComponentEmbedding]) -> int:
        """Upsert entries into the index. Returns the number written.

        Keys are deterministic, so a re-ingest of the same component overwrites
        rather than duplicating - which is what makes last-write-wins hold for
        the index as well as for the JSON objects.
        """
        # PutVectors rejects a request containing a duplicate key outright, and
        # component IDs are not unique yet (26 colliding IDs in the pinned
        # corpus), so collapse them here - last wins, the same LWW rule the rest
        # of the write model uses. Deduping per batch would not do: two colliding
        # IDs can straddle a batch boundary.
        deduped: Dict[str, ComponentEmbedding] = {}
        collapsed = 0
        for entry in entries:
            if not entry.vector:
                logger.warning(f"Skipping {entry.component_id}: empty vector")
                continue
            if entry.component_id in deduped:
                # Counted, not only logged: the collapsed component stays in the
                # knowledge base with no vector of its own, and it is unsearchable.
                collapsed += 1
                logger.warning(f"Duplicate index key {entry.component_id}; keeping the last "
                    "(component IDs are not unique yet)"
                )
            deduped[entry.component_id] = entry
        self.collapsed_keys = collapsed

        batch: List[Dict[str, Any]] = []
        written = 0

        for entry in deduped.values():
            batch.append({
                "key": entry.component_id,
                "data": {"float32": [float(v) for v in entry.vector]},
                "metadata": entry.to_index_metadata(),
            })
            if len(batch) >= self.BATCH_SIZE:
                written += self._put_batch(batch)
                batch = []

        if batch:
            written += self._put_batch(batch)

        logger.info(f"Upserted {written} vectors into {self.index_name}")
        return written

    def _put_batch(self, batch: List[Dict[str, Any]]) -> int:
        self.client.put_vectors(vectorBucketName=self.vector_bucket,
            indexName=self.index_name,
            vectors=batch,
        )
        return len(batch)

    def keys_for_space(self, space_id: str) -> Set[str]:
        """Every key the index currently holds for `space_id`.

        One paginated ListVectors walk returning keys only, never a lookup per
        component - that would make an incremental run cost what a full one does.
        ListVectors takes no metadata filter, so the space scope is the key prefix
        and the walk is bounded by the whole index rather than by this space.
        """
        prefix = f"{space_id}::"
        keys: Set[str] = set()
        token: Optional[str] = None
        while True:
            request: Dict[str, Any] = {
                "vectorBucketName": self.vector_bucket,
                "indexName": self.index_name,
                "maxResults": self.LIST_PAGE_SIZE,
            }
            if token:
                request["nextToken"] = token
            try:
                response = self.client.list_vectors(**request)
            except ClientError as e:
                # An index that does not exist yet holds no vectors - same answer.
                if e.response["Error"]["Code"] != "NotFoundException":
                    raise
                return set()
            keys.update(v["key"] for v in response.get("vectors", [])
                        if v["key"].startswith(prefix))
            token = response.get("nextToken")
            if not token:
                return keys

    def delete(self, keys: Sequence[str]) -> int:
        """Retract keys from the index (space deletion, or components that went away)."""
        deleted = 0
        keys = list(keys)
        for i in range(0, len(keys), self.BATCH_SIZE):
            chunk = keys[i:i + self.BATCH_SIZE]
            self.client.delete_vectors(vectorBucketName=self.vector_bucket,
                indexName=self.index_name,
                keys=chunk,
            )
            deleted += len(chunk)
        if deleted:
            logger.info(f"Deleted {deleted} vectors from {self.index_name}")
        return deleted

    # --- read path (query) ---

    def query(self,
        query_vector: List[float],
        top_k: int = 10,
        space_ids: Optional[Sequence[str]] = None,
        component_type: Optional[str] = None,
        kind: Optional[EmbeddingKind] = "component",
        *,
        genre: Optional[str] = None,
        label: str | None = None,
        file_paths: Optional[Sequence[str]] = None,
    ) -> List[VectorHit]:
        """Top-K nearest neighbours, filtered inside the index.

        Nothing is held in memory beyond the ``top_k`` hits returned: the walk
        over candidates happens in S3 Vectors, so query cost is independent of how
        many repos are indexed.
        """
        request: Dict[str, Any] = {
            "vectorBucketName": self.vector_bucket,
            "indexName": self.index_name,
            "topK": top_k,
            "queryVector": {"float32": [float(v) for v in query_vector]},
            "returnMetadata": True,
            "returnDistance": True,
        }
        metadata_filter = build_metadata_filter(space_ids, component_type, kind,
            genre=genre, label=label, file_paths=file_paths,
        )
        if metadata_filter is not None:
            request["filter"] = metadata_filter

        response = self.client.query_vectors(**request)

        hits = []
        for item in response.get("vectors", []):
            metadata = item.get("metadata") or {}
            hits.append(VectorHit(id=item["key"],
                # cosine distance -> cosine similarity
                score=1.0 - float(item.get("distance", 1.0)),
                space_id=str(metadata.get("space_id", "")),
                kind=str(metadata.get("kind", "")),
                component_type=str(metadata.get("type", "")),
                file_path=str(metadata.get("file_path", "")),
            ))
        return hits
