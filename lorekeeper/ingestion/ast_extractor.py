"""
AST extraction facade.

Historically this module hand-rolled line-based heuristics per language. That was
replaced with real Tree-sitter, grammar-driven extraction living in the
pluggable ``lorekeeper.ingestion.languages`` tier. This module remains as a thin
adapter so existing callers keep importing ``ASTExtractor`` / ``ExtractedEdge``
/ ``ExtractedEntity`` unchanged; all real work is delegated to the registry.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from lorekeeper.models.schema import Component
from lorekeeper.ingestion.languages import (
    ExtractedEdge,
    ExtractedEntity,
    ExtractionResult,
    LanguageExtractor,
    get_extractor,
)

logger = logging.getLogger(__name__)

__all__ = ["ASTExtractor", "ExtractedEntity", "ExtractedEdge", "ExtractionResult"]


class ASTExtractor:
    """Registry-backed adapter that extracts components/edges for one language."""

    def __init__(self, language: str):
        self.language = language
        self._extractor: LanguageExtractor | None = get_extractor(language)
        if self._extractor is None:
            logger.warning("Unsupported language: %s", language)

    def filter_files(self, paths: Sequence[Path]) -> List[Path]:
        """The files the language wants parsed, out of those discovered."""
        if self._extractor is None:
            return list(paths)
        return self._extractor.filter_files(paths)

    def extract_from_file(
        self, file_path: str, space_id: str, source_code: bytes
    ) -> Tuple[List[Component], List[ExtractedEdge]]:
        """Extract components and intra-repo edges from one file."""
        if self._extractor is None:
            return [], []
        return self._extractor.extract_from_file(file_path, space_id, source_code)

    def extract_all(
        self, file_path: str, space_id: str, source_code: bytes
    ) -> ExtractionResult:
        """Extract components, edges **and** service seams from one file."""
        if self._extractor is None:
            return ExtractionResult()
        return self._extractor.extract_all(file_path, space_id, source_code)

    def build_call_graph(
        self, components: List[Component], edges: List[ExtractedEdge]
    ) -> Dict[str, List[str]]:
        """Build a call graph (adjacency list) from resolved ``CALLS`` edges."""
        name_to_id = {comp.qualified_name: comp.id for comp in components}
        call_graph: Dict[str, List[str]] = {}
        for edge in edges:
            if edge.edge_type != "CALLS":
                continue
            # from_id first: a qualified name is shared by a method's overloads,
            # so name_to_id alone attributes the edge to whichever came last.
            from_id = edge.from_id or name_to_id.get(edge.from_name)
            to_id = name_to_id.get(edge.to_name)
            if from_id and to_id:
                call_graph.setdefault(from_id, [])
                if to_id not in call_graph[from_id]:
                    call_graph[from_id].append(to_id)
        return call_graph
