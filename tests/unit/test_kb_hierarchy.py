"""The one-derivation hierarchy helper and the shared reference-carry rule.

One derivation feeds BOTH compose_breadcrumb's maps and the contains adjacency
(chunker.py's "the function is the agreement") - these tests pin the derivation;
the byte agreement is pinned by the conformance capture.
"""

from lorekeeper.ingestion.kb_builder import (derive_hierarchy,
    merge_reference_blocks,
)

_RESOLVED = {"1": 1, "2": 1, "3": 1, "9": 1}


def test_children_order_is_position_then_id_with_absentees_last():
    h = derive_hierarchy(_RESOLVED, {"2": "1", "3": "1", "9": "1"}, {"3": 1, "2": 2}, [])
    assert h.children == {"1": ["3", "2", "9"]}      # 9 has no position: sorts last


def test_roots_and_orphans_are_both_top_level_but_counted_apart():
    h = derive_hierarchy(_RESOLVED, {"2": "1"}, {}, ["3"])
    assert h.top_level == ["1", "3", "9"]            # sibling order over roots AND orphans
    assert h.orphans == ["3"]


def test_the_parents_map_is_the_in_set_manifest_map_verbatim():
    """What compose_breadcrumb receives is what the connector persisted."""
    h = derive_hierarchy(_RESOLVED, {"2": "1", "3": "1"}, {}, [])
    assert h.parents == {"2": "1", "3": "1"}


def test_depth_is_one_at_a_root_and_counts_document_chains():
    h = derive_hierarchy(_RESOLVED, {"2": "1", "3": "2"}, {}, [])
    assert h.max_depth == 3


def test_a_parent_cycle_contributes_no_depth_and_does_not_hang():
    h = derive_hierarchy({"1": 1, "2": 1}, {"1": "2", "2": "1"}, {}, [])
    assert h.max_depth == 0                          # unreachable from any top-level page


def test_merge_is_fresh_else_carried_else_dropped():
    merged = merge_reference_blocks({"1": {"links": ["fresh"]}},
        {"1": {"links": ["stale"]}, "2": {"links": ["carried"]}, "4": {"links": ["gone"]}},
        {"1": 1, "2": 1, "3": 1},
    )
    assert merged == {"1": {"links": ["fresh"]}, "2": {"links": ["carried"]}}
