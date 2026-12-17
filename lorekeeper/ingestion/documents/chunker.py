"""Heading-bounded chunking, and the breadcrumb composer both (a) and (c) call.

Chunk keys and breadcrumbs are permanent: slice (c) must reproduce the
breadcrumb string byte-identically or every chunk's embedding input changes and
the whole corpus re-embeds. That is why the composition lives in exactly one
tier-owned function here, and why the chunk-key pair lives in one module
(``base.py``) - never inlined at a call site.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence

from lorekeeper.ingestion.documents.base import (Block,
    ExtractedDocument,
    chunk_key,
)

logger = logging.getLogger(__name__)

#: O2's defaults. ~1,200 characters is roughly one screen of a Confluence page
#: and, on the fixture, close to one H2 section - so the common case is one
#: chunk per section with no split at all. The model is not the constraint
#: (Cohere clips at 30,000 chars); this is a *retrieval precision* choice, and a
#: re-embed of one space is all a revision costs. No overlap: the breadcrumb
#: already restores the context an overlap window recovers, and overlap
#: multiplies the chunk population - cost, plus duplicate top-K hits (F6's
#: dilution in miniature).
DEFAULT_MAX_CHARS = 1200
#: A heading-only section embeds to almost no signal and outranks nothing;
#: merging it forward puts it where a reader would look for it.
DEFAULT_MIN_CHARS = 200

#: Heading levels that open a new chunk. Level 4+ headings stay inside their
#: parent chunk - deep headings are usually a sub-step, and splitting on them
#: produces chunks of one sentence.
_BOUNDARY_LEVEL = 3


@dataclass(frozen=True)
class DocumentChunk:
    """One retrieval unit: exactly what gets embedded, breadcrumb included."""

    component_id: str
    index: int
    key: str
    breadcrumb: str
    text: str


def compose_breadcrumb(doc_id: str, *, parents: Mapping[str, str],
    titles: Mapping[str, str], collection_title: str,
) -> str:
    """Walk ``parents`` upward, join titles with " / ", collection title first.

    In the tier rather than in the connector or in ``cli.py`` because the
    breadcrumb is *embedded text*, not metadata: it is prefixed to every chunk's
    embedding input. The doc graph has the same tree as ``contains`` adjacency,
    and if it composes the string a second time, a different join or a
    key-instead-of-title changes every chunk's embedding input and re-embeds the
    corpus. (c) calls this with a map derived from its edges; the function is
    the agreement.

    A ``parent_id`` outside ``titles`` - the parent was excluded, or is in
    another collection - terminates the walk, and the breadcrumb starts at the
    first ancestor that *is* in the set. Not an error: a ``tree:`` selector
    rooted mid-space is the normal case. A cycle terminates at the first repeat
    and logs.
    """
    trail: List[str] = [titles.get(doc_id, doc_id)]
    seen = {doc_id}
    current = doc_id
    while True:
        parent = parents.get(current)
        if parent is None or parent not in titles:
            break
        if parent in seen:
            logger.warning("parent cycle at %s while composing a breadcrumb", parent)
            break
        trail.append(titles[parent])
        seen.add(parent)
        current = parent
    return " / ".join([collection_title, *reversed(trail)])


def chunk_document(doc: ExtractedDocument, *, component_id: str,
    max_chars: int = DEFAULT_MAX_CHARS, min_chars: int = DEFAULT_MIN_CHARS,
) -> List[DocumentChunk]:
    """Heading-bounded chunks, each embedded with the breadcrumb prefixed.

    The breadcrumb is prefixed to the *embedding input* and to the persisted
    span, and it is excluded from the size budget: it is the same ~80 characters
    on every chunk of a page, so counting it would shrink long pages' real
    content.
    """
    return chunk_blocks(doc.blocks,
        component_id=component_id,
        breadcrumb=doc.breadcrumb,
        max_chars=max_chars,
        min_chars=min_chars,
    )


def chunk_blocks(blocks: Sequence[Block], *, component_id: str, breadcrumb: str,
    max_chars: int = DEFAULT_MAX_CHARS, min_chars: int = DEFAULT_MIN_CHARS,
) -> List[DocumentChunk]:
    """The boundary rule, in order: headings <= 3 open, the cap splits at a
    block boundary (a block is never split: a table half-embedded is worse than
    a long chunk), short chunks merge forward, ids are assigned last."""
    pieces: List[_Piece] = []
    trail: List[Block] = []  # open heading stack, one entry per level as reached

    for block in blocks:
        if block.kind == "heading" and (block.level or 1) <= _BOUNDARY_LEVEL:
            trail = [b for b in trail if (b.level or 1) < (block.level or 1)]
            trail.append(block)
            pieces.append(_Piece(trail=[_heading_text(b) for b in trail], blocks=[block])
            )
            continue
        if not pieces:
            pieces.append(_Piece(trail=[], blocks=[]))
        piece = pieces[-1]
        # 3. A chunk that would exceed the cap splits at the last block
        # boundary before it.
        if piece.blocks and piece.size + len(block.text) > max_chars:
            pieces.append(_Piece(trail=list(piece.trail), blocks=[]))
            piece = pieces[-1]
        piece.blocks.append(block)

    # 4. A chunk under min_chars merges forward into the next sibling, carrying
    # the earlier heading trail; a lone trailing short chunk merges backward.
    merged: List[_Piece] = []
    pending: Optional[_Piece] = None
    for piece in pieces:
        if pending is not None:
            piece = _Piece(trail=pending.trail, blocks=pending.blocks + piece.blocks)
            pending = None
        if piece.size < min_chars:
            pending = piece
            continue
        merged.append(piece)
    if pending is not None:
        if merged:
            merged[-1] = _Piece(trail=merged[-1].trail,
                blocks=merged[-1].blocks + pending.blocks,
            )
        elif pending.blocks:
            merged.append(pending)

    # 5. Ids are assigned AFTER all merging and splitting, `c0..cN` in document
    # order, so chunk_count == N + 1 exactly.
    chunks: List[DocumentChunk] = []
    for index, piece in enumerate(merged):
        crumb = breadcrumb
        if index > 0 and piece.trail:
            crumb = f"{breadcrumb} / {' > '.join(piece.trail)}"
        body = "\n\n".join(block.text for block in piece.blocks if block.text)
        chunks.append(DocumentChunk(component_id=component_id,
            index=index,
            key=chunk_key(component_id, index),
            breadcrumb=crumb,
            text=f"{crumb}\n\n{body}",
        ))
    return chunks


def _heading_text(block: Block) -> str:
    return block.text.lstrip("#").strip()


@dataclass
class _Piece:
    """A chunk in the making: its heading trail and the blocks so far."""

    trail: List[str]
    blocks: List[Block]

    @property
    def size(self) -> int:
        """The size the cap budgets: block text only, never the breadcrumb."""
        return sum(len(block.text) for block in self.blocks)
