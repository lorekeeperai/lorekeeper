"""Prose extraction tier - the ``languages/`` sibling for documents."""

from lorekeeper.ingestion.documents.base import (AttachmentRef,
    Block,
    CollectionSourceMeta,
    DocumentExtractionResult,
    DocumentExtractor,
    DocumentSourceMeta,
    ExtractedCollection,
    ExtractedDocument,
    Reference,
    chunk_key,
    get_document_extractor,
    register_document_source,
    registered_document_sources,
    split_chunk_key,
)

# Importing the module runs its @register_document_source decorator.
from lorekeeper.ingestion.documents.confluence_adf import ConfluenceAdfExtractor

__all__ = [
    "AttachmentRef",
    "Block",
    "CollectionSourceMeta",
    "ConfluenceAdfExtractor",
    "DocumentExtractionResult",
    "DocumentExtractor",
    "DocumentSourceMeta",
    "ExtractedCollection",
    "ExtractedDocument",
    "Reference",
    "chunk_key",
    "get_document_extractor",
    "register_document_source",
    "registered_document_sources",
    "split_chunk_key",
]
