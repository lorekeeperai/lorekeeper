"""The prose extraction tier's shared shapes.

Sibling of ``languages/``, mirroring its structure deliberately: the base owns
the walk and the naming, a source supplies hooks, and the import direction is
one-way - ``languages/base.py`` imports nothing from ``connectors/``, and
neither does this module. The source-neutral meta dataclasses live here rather
than in a connector so the tier's ABC does not have to import one, and a second
prose source cannot make this file import two of them; the connector's job is to
*fill* the neutral shape.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import (Any,
    ClassVar,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
)

logger = logging.getLogger(__name__)

#: Separates a document component id from a chunk ordinal.
#: ``signature_discriminator`` (languages/base.py) emits ``#<arity>`` with a
#: numeric arity, so ``#c3`` cannot collide with ``#3``. One module composes and
#: parses a chunk key: a key composed here and re-derived by string arithmetic
#: elsewhere drifts, and the drift *deletes live vectors* or silently drops hits
#: with no error, since a delete on an absent key is a no-op.
CHUNK_DISCRIMINATOR = "#c"

#: The label budget per page (rule 4): well inside the 2 KB filterable metadata
#: budget a vector shares with `genre`, `file_path` and the rest. Larger label
#: sets are a labelling accident, not a use case.
MAX_LABELS_PER_PAGE = 32
MAX_LABEL_BYTES = 1024

#: The closed genre vocabulary. `unlabelled` is a member - it is the sentinel a
#: page with no *mapped* label carries, so `$nin` queries behave and because S3
#: Vectors rejects an empty array in metadata outright (measured 2026-08-27).
GENRE_VOCABULARY = ("runbook", "adr", "guide", "spec", "meeting-notes",
    "reference", "unlabelled",
)


def map_genres(labels: Sequence[str], genre_map: Optional[Mapping[str, str]] = None
) -> Tuple[List[str], List[str]]:
    """``(genres, unmapped_labels)`` for one page's labels.

    A **document-level** fact, computed once per document and stamped on every
    chunk - mapping per chunk would let two chunks of one page disagree. The
    identity map over the closed vocabulary applies first (a page labelled
    ``runbook`` is a runbook with no operator config at all); the hyperspace's
    ``doc_config.json`` overlays it. An unmapped label contributes nothing to
    ``genre`` - it is still in ``labels`` verbatim, so nothing is lost, and the
    reported count (`docs.unmapped_labels`) is how the map gets maintained.
    Deliberately NOT inherited down the hierarchy (rule 5): an unlabelled child
    of a "Runbooks" parent is not a runbook.
    """
    effective: Dict[str, str] = {genre: genre for genre in GENRE_VOCABULARY
        if genre != "unlabelled"
    }
    effective.update(genre_map or {})
    genres: List[str] = []
    unmapped: List[str] = []
    for label in labels:
        genre = effective.get(label)
        if genre is None:
            unmapped.append(label)
        elif genre in GENRE_VOCABULARY and genre not in genres:
            genres.append(genre)
    return genres, unmapped


def chunk_key(component_id: str, index: int) -> str:
    """The vector-index key of one chunk: ``<component_id>#c<index>``."""
    return f"{component_id}{CHUNK_DISCRIMINATOR}{index}"


def split_chunk_key(key: str) -> Tuple[str, Optional[int]]:
    """``(component_id, index)``, or ``(key, None)`` if it is not a chunk key."""
    base, sep, suffix = key.rpartition(CHUNK_DISCRIMINATOR)
    if sep and suffix.isdigit():
        return base, int(suffix)
    return key, None


@dataclass(frozen=True)
class DocumentSourceMeta:
    """One document as the source system describes it, in neutral terms."""

    doc_id: str
    title: str
    collection_key: str
    parent_id: Optional[str]
    position: Optional[int]
    #: Opaque to the tier - the connector compares versions, nothing here does.
    version: str
    #: The page's own last-edit time (Q5's page-side timestamp). Captured at
    #: fetch because nothing else can supply it later without re-fetching.
    edited_at: Optional[datetime]
    url_path: str


@dataclass(frozen=True)
class CollectionSourceMeta:
    """One collection (a Confluence space) as the source system describes it."""

    key: str
    title: str
    description: str
    homepage_id: Optional[str]


@dataclass(frozen=True)
class Block:
    """The walk's output unit and the chunker's input."""

    kind: Literal["heading", "paragraph", "list", "table", "code", "quote", "panel"]
    level: Optional[int]  # headings only
    text: str             # already rendered to markdown
    links: List[str] = field(default_factory=list)  # hrefs in this block's marks


@dataclass(frozen=True)
class AttachmentRef:
    """An attachment's name/type/url only; content extraction is deferred (Q8)."""

    name: str
    type: str
    url: str


@dataclass(frozen=True)
class Reference:
    """A link as the walk saw it: the raw href, plus the page-id capture.

    Collected here, resolved by later slices - the walk never resolves a link,
    the same way it never names a component.
    """

    href: str
    page_id: Optional[str] = None


@dataclass(frozen=True)
class ServiceCandidate:
    """A service-name candidate and the position that yielded it.

    Position matters twice: unresolved counting covers code_mark/mermaid/mention
    only (an unresolved url_host is an external-dropped link, never rung-4
    input), and the evidence string names it.
    """

    name: str
    position: Literal["code_mark", "mermaid", "mention", "url_host"]


@dataclass(frozen=True)
class EndpointRef:
    """An endpoint a page names in code-marked content: `METHOD /path`."""

    method: str
    path: str


@dataclass(frozen=True)
class SymbolRef:
    """A dotted qualified name a page names in code-marked content."""

    qualified_name: str


def _dedupe(items: Sequence[Any]) -> List[Any]:
    """Order-preserving dedupe for hashable reference records."""
    return list(dict.fromkeys(items))


@dataclass
class ExtractedDocument:
    """One document, extracted: prose blocks plus everything around them."""

    doc_id: str
    title: str
    collection_key: str
    breadcrumb: str
    blocks: List[Block]
    labels: List[str]
    version: str
    edited_at: Optional[datetime]
    url_path: str
    attachments: List[AttachmentRef] = field(default_factory=list)
    references: List[Reference] = field(default_factory=list)
    service_candidates: List[ServiceCandidate] = field(default_factory=list)
    endpoint_refs: List[EndpointRef] = field(default_factory=list)
    symbol_refs: List[SymbolRef] = field(default_factory=list)
    jira_keys: List[str] = field(default_factory=list)
    #: Distinct whole tokens of the rendered text (code blocks included), the
    #: rung-1/2 dictionary-scan input. Computed by extract_all from the blocks -
    #: dictionary-INDEPENDENT, so link time is a set intersection with no page
    #: body read. Alias values are single tokens (the doc-config command
    #: enforces it), which is what makes the intersection exact.
    tokens: List[str] = field(default_factory=list)


@dataclass
class ExtractedCollection:
    """One collection, extracted: its description is its prose."""

    key: str
    title: str
    description: str
    homepage_id: Optional[str]


@dataclass
class DocumentExtractionResult:
    """Mirrors ``ExtractionResult`` in ``languages/base.py``."""

    documents: List[ExtractedDocument] = field(default_factory=list)
    collections: List[ExtractedCollection] = field(default_factory=list)
    #: Unknown source node types the walk degraded to text - how the next ADF
    #: node type gets noticed (`docs.adf_unknown_nodes`).
    unknown_nodes: Counter = field(default_factory=Counter)
    parse_failed: bool = False


class DocumentExtractor(ABC):
    """One prose source system's extraction, on one shared walk.

    Mirrors ``LanguageExtractor``: the base owns the walk and the naming, a
    subclass supplies source-specific hooks, and a hook must never *name*
    anything - names come from the walk. That rule is what makes a document's
    component id byte-identical to the id every later slice's edge points at,
    which is the same property seams have.

    ``parse`` records what it finds beyond blocks - attachments, references, the unknown-node
    counter and ``parse_failed`` - on the instance, reset by each ``extract_all``.
    """

    name: ClassVar[str] = "abstract"
    collection_type: ClassVar[str] = "collection"

    def __init__(self) -> None:
        self.unknown_nodes: Counter = Counter()
        self.attachments: List[AttachmentRef] = []
        self.references: List[Reference] = []
        self.service_candidates: List[ServiceCandidate] = []
        self.endpoint_refs: List[EndpointRef] = []
        self.symbol_refs: List[SymbolRef] = []
        self.jira_keys: List[str] = []
        self.parse_failed: bool = False

    @abstractmethod
    def parse(self, source: bytes) -> List[Block]:
        """The one source-specific hook: raw document bytes -> ordered blocks.

        The boundary moved from a decoded envelope ``Mapping`` to bytes at
        Nothing here needs the envelope - every meta field
        already arrives from the manifest - and the syntactic layer wants the
        bytes raw. Failure is signalled by setting ``parse_failed`` on the
        instance, never by raising; ``extract_all`` resets it alongside the
        collectors and copies it into the result, so ``process_documents``'
        skip-and-count works unmodified.
        """

    def qualify(self, doc_id: str) -> str:
        """``page.<id>`` - id, never title. Confluence ids survive retitle and
        re-parent, which is the property ``stable_key`` exists for; a
        title-derived id would drop every inbound edge on a rename."""
        return f"page.{doc_id}"

    def qualify_collection(self, key: str) -> str:
        """``collection.<KEY>`` - "space" is Lorekeeper's storage address."""
        return f"{self.collection_type}.{key}"

    def qualify_description(self, key: str) -> str:
        """``collection.<KEY>.description`` - the description component.
        Tier-owned like qualify/qualify_collection: the chunk keys
        derive from this string, so a call site that re-derived it would move
        embedded keys silently."""
        return f"{self.qualify_collection(key)}.description"

    def extract_all(self, doc_path: str, space_id: str, source_bytes: bytes, *,
        meta: DocumentSourceMeta,
        parents: Mapping[str, str],
        titles: Mapping[str, str],
        collections: Mapping[str, CollectionSourceMeta],
        labels: Sequence[str] = (),
    ) -> DocumentExtractionResult:
        """One walk over one document, producing blocks and the breadcrumb.

        Takes ``parents``/``titles``/``collections`` - neutral maps - rather
        than a precomputed breadcrumb, so the tier *composes* the string instead
        of receiving it: the breadcrumb is embedded text, and two composers
        would eventually disagree and re-embed the corpus.
        """
        # Lazy: the chunker imports this module's shapes, and the breadcrumb
        # composer lives there because slice (c) must call the same function.
        from lorekeeper.ingestion.documents.chunker import compose_breadcrumb
        from lorekeeper.ingestion.documents.references import token_census

        self.unknown_nodes = Counter()
        self.attachments = []
        self.references = []
        self.parse_failed = False
        self.service_candidates = []
        self.endpoint_refs = []
        self.symbol_refs = []
        self.jira_keys = []

        blocks = self.parse(source_bytes)
        if self.parse_failed:
            logger.warning("%s: unparseable document payload for %s", space_id, doc_path)
            return DocumentExtractionResult(parse_failed=True)

        collection = collections.get(meta.collection_key)
        breadcrumb = compose_breadcrumb(meta.doc_id,
            parents=parents,
            titles=titles,
            collection_title=collection.title if collection else meta.collection_key,
        )
        document = ExtractedDocument(doc_id=meta.doc_id,
            title=meta.title,
            collection_key=meta.collection_key,
            breadcrumb=breadcrumb,
            blocks=blocks,
            labels=_capped_labels(labels, meta.doc_id),
            version=meta.version,
            edited_at=meta.edited_at,
            url_path=meta.url_path,
            attachments=list(self.attachments),
            references=list(self.references),
            service_candidates=list(self.service_candidates),
            endpoint_refs=_dedupe(self.endpoint_refs),
            symbol_refs=_dedupe(self.symbol_refs),
            jira_keys=list(dict.fromkeys(self.jira_keys)),
            tokens=token_census(blocks),
        )
        return DocumentExtractionResult(documents=[document],
            unknown_nodes=Counter(self.unknown_nodes),
        )


def _capped_labels(labels: Sequence[str], doc_id: str) -> List[str]:
    """Rule 4: capped with an ingest warning, never a silent budget overrun."""
    kept: List[str] = []
    used = 0
    for label in labels:
        cost = len(label.encode("utf-8")) + 2  # the serialized quotes/comma
        if len(kept) >= MAX_LABELS_PER_PAGE or used + cost > MAX_LABEL_BYTES:
            dropped = len(labels) - len(kept)
            logger.warning("page %s: %d label(s) dropped over the per-page cap (%d labels / %d bytes)",
                doc_id, dropped, MAX_LABELS_PER_PAGE, MAX_LABEL_BYTES,
            )
            break
        kept.append(label)
        used += cost
    return kept


_REGISTRY: Dict[str, Type[DocumentExtractor]] = {}


def register_document_source(cls: Type[DocumentExtractor]) -> Type[DocumentExtractor]:
    """Class decorator: register a prose source for name-based dispatch."""
    _REGISTRY[cls.name] = cls
    return cls


def registered_document_sources() -> List[Type[DocumentExtractor]]:
    """Registered extractor classes, in registration order."""
    return list(_REGISTRY.values())


def get_document_extractor(name: str) -> Optional[DocumentExtractor]:
    """A fresh extractor for `name`, or None - the registry, not a string match.

    Dispatching the ingest through this rather than `connector.name ==
    "confluence"` is what makes a second prose source a registration instead of
    a second `elif` - identity by string convention is the failure
    `service_identity.py` exists to prevent.
    """
    cls = _REGISTRY.get(name)
    return cls() if cls is not None else None
