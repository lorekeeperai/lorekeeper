"""Chunk boundaries, the size cap, the breadcrumb, and the chunk-key round trip.

`chunk_count == N + 1` exactly is the one truth F1 rests on: chunk keys are
derivable from the knowledge base only if the count is assigned AFTER all
merging and splitting.
"""

from typing import List

from lorekeeper.ingestion.documents.base import (Block,
    chunk_key,
    split_chunk_key,
)
from lorekeeper.ingestion.documents.chunker import (DEFAULT_MAX_CHARS,
    chunk_blocks,
    compose_breadcrumb,
)

_ID = "platform-docs@confluence::page.786433"
_CRUMB = "Engineering / Implementation Plan - Product Reviews"


def _heading(level: int, text: str) -> Block:
    return Block(kind="heading", level=level, text=f"{'#' * level} {text}")


def _para(text: str) -> Block:
    return Block(kind="paragraph", level=None, text=text)


def _chunks(blocks: List[Block], max_chars: int = DEFAULT_MAX_CHARS,
    min_chars: int = 0,
):
    return chunk_blocks(blocks, component_id=_ID, breadcrumb=_CRUMB,
        max_chars=max_chars, min_chars=min_chars,
    )


# --- the chunk-key pair -----------------------------------------------------------


def test_the_chunk_key_pair_round_trips_and_never_eats_an_arity():
    assert chunk_key(_ID, 3) == f"{_ID}#c3"
    assert split_chunk_key(chunk_key(_ID, 3)) == (_ID, 3)
    # `#<arity>` is a signature discriminator, not a chunk ordinal.
    assert split_chunk_key("svc@main::mod.f#1") == ("svc@main::mod.f#1", None)
    assert split_chunk_key("svc@main::mod.f#1:ab12cd") == ("svc@main::mod.f#1:ab12cd", None)
    assert split_chunk_key(_ID) == (_ID, None)


# --- boundaries -------------------------------------------------------------------


def test_an_h2_opens_a_chunk_and_an_h4_does_not():
    chunks = _chunks([
        _para("Intro."),
        _heading(2, "Rollback"),
        _para("Flag first."),
        _heading(4, "Backoff parameters"),
        _para("Base 200ms."),
        _heading(3, "Verification"),
        _para("Dashboards."),
    ])

    texts = [c.text for c in chunks]
    assert len(chunks) == 3
    assert "Intro." in texts[0]
    assert "## Rollback" in texts[1] and "#### Backoff parameters" in texts[1]
    assert "### Verification" in texts[2]


def test_a_block_is_never_split_by_the_size_cap():
    """A table half-embedded is worse than a long chunk."""
    table = Block(kind="table", level=None, text="| a |\n" * 300)
    chunks = _chunks([_para("small"), table], max_chars=100)

    assert len(chunks) == 2
    assert chunks[1].text.endswith(table.text)


def test_the_cap_splits_at_the_last_block_boundary_and_keeps_the_trail():
    first = _para("x" * 700)
    second = _para("y" * 700)
    chunks = _chunks([_heading(2, "Rollout plan"), first, second], max_chars=1200)

    assert len(chunks) == 2
    assert "x" * 700 in chunks[0].text and "y" * 700 in chunks[1].text
    assert chunks[1].breadcrumb == f"{_CRUMB} / Rollout plan"


def test_a_short_section_merges_forward_carrying_the_earlier_trail():
    chunks = _chunks([
        _heading(2, "Stub"),
        _para("x" * 120),          # under min_chars: merges into the next
        _heading(2, "Real section"),
        _para("y" * 400),
    ], min_chars=200)

    (merged,) = [c for c in chunks if "x" * 120 in c.text]
    assert "y" * 400 in merged.text
    assert len(chunks) == 1


def test_a_lone_trailing_short_chunk_merges_backward():
    chunks = _chunks([
        _heading(2, "Body"),
        _para("y" * 400),
        _heading(2, "Stub tail"),
        _para("z" * 50),
    ], min_chars=200)

    assert len(chunks) == 1
    assert "z" * 50 in chunks[0].text


def test_ids_are_contiguous_after_merging_so_chunk_count_is_truthful():
    chunks = _chunks([
        _heading(2, "A"), _para("a" * 300),
        _heading(2, "Stub"), _para("s" * 20),
        _heading(2, "B"), _para("b" * 300),
    ], min_chars=100)

    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert [c.key for c in chunks] == [chunk_key(_ID, i) for i in range(len(chunks))]


# --- the breadcrumb in the embedded text --------------------------------------------


def test_the_breadcrumb_is_prefixed_to_the_embedded_text_and_outside_the_budget():
    body = "x" * 1100
    chunks = _chunks([_para(body)], max_chars=1200)

    assert len(chunks) == 1, f"the {len(_CRUMB)}-char breadcrumb must not count against the cap"
    assert chunks[0].text.startswith(_CRUMB + "\n\n")
    assert chunks[0].text.endswith(body)


def test_the_first_chunk_keeps_the_page_breadcrumb_without_a_trail():
    chunks = _chunks([
        _heading(1, "Overview"),
        _para("a" * 300),
        _heading(2, "Rollback"),
        _para("b" * 300),
    ])

    assert chunks[0].breadcrumb == _CRUMB
    # The trail is "as reached": the open H1 stays ahead of the H2.
    assert chunks[1].breadcrumb == f"{_CRUMB} / Overview > Rollback"


def test_the_trail_reads_h1_gt_h2_gt_h3_as_reached():
    chunks = _chunks([
        _heading(1, "Plan"), _para("a" * 250),
        _heading(2, "Rollback"), _para("b" * 250),
        _heading(3, "Verification"), _para("c" * 250),
    ])

    assert chunks[2].breadcrumb == f"{_CRUMB} / Plan > Rollback > Verification"


# --- compose_breadcrumb ---------------------------------------------------------------


def _crumb(doc_id: str, parents: dict, titles: dict, collection: str = "Engineering"
) -> str:
    return compose_breadcrumb(doc_id, parents=parents, titles=titles,
        collection_title=collection,
    )


def test_compose_breadcrumb_walks_parents_collection_title_first():
    crumb = _crumb("786433",
        parents={"786433": "491712"},
        titles={"786433": "Implementation Plan", "491712": "Engineering homepage"},
    )
    assert crumb == "Engineering / Engineering homepage / Implementation Plan"


def test_a_parent_outside_the_set_terminates_the_walk_without_error():
    crumb = _crumb("786433",
        parents={"786433": "999999"},
        titles={"786433": "Implementation Plan"},
    )
    assert crumb == "Engineering / Implementation Plan"


def test_a_parent_cycle_terminates_at_the_first_repeat(caplog):
    crumb = _crumb("a",
        parents={"a": "b", "b": "a"},
        titles={"a": "A", "b": "B"},
    )
    assert crumb == "Engineering / B / A"


def test_collection_chunking_over_a_synthetic_paragraph():
    """The collection's description is chunked by the same function - c0.

    Key rename, text preserved. The component_id is now the
    description component's id (collection.<KEY>.description), so the chunk key
    moves from collection.ENG#c0 to collection.ENG.description#c0. The text
    bytes are byte-identical - only the key moved.
    """
    description = Block(kind="paragraph", level=None,
        text="Engineering space - the day-to-day working space.",
    )
    (chunk,) = chunk_blocks([description],
        component_id="platform-docs@confluence::collection.ENG.description",  # key rename, text preserved
        breadcrumb="Engineering",
        min_chars=0,
    )
    assert chunk.key == "platform-docs@confluence::collection.ENG.description#c0"  # key rename, text preserved
    assert chunk.text.startswith("Engineering\n\n")
