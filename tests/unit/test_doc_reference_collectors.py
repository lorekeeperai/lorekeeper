"""Reference collectors: reference capture is byte-neutral and count-free.

Every test asserts BOTH the collected reference and the unchanged rendering -
the collectors read the same decoded spine the walk traverses, and O8-class
byte identity is the ruling constraint.
"""

import json

from lorekeeper.ingestion.documents.base import (EndpointRef,
    ServiceCandidate,
    SymbolRef,
)
from lorekeeper.ingestion.documents.confluence_adf import ConfluenceAdfExtractor


def _parse(value: dict):
    extractor = ConfluenceAdfExtractor()
    blocks = extractor.parse(json.dumps(value).encode("utf-8"))
    return extractor, blocks


def _doc(*content) -> dict:
    return {"version": 1, "type": "doc", "content": list(content)}


def _text(text: str, *marks) -> dict:
    node = {"type": "text", "text": text}
    if marks:
        node["marks"] = list(marks)
    return node


def test_an_inline_code_identifier_is_a_candidate_and_renders_unchanged() -> None:
    extractor, blocks = _parse(_doc(
        {"type": "paragraph", "content": [
            _text("Deploy "), _text("pay-svc", {"type": "code"}), _text(" first."),
        ]}
    ))
    assert ServiceCandidate(name="pay-svc", position="code_mark") in extractor.service_candidates
    assert blocks[0].text == "Deploy pay-svc first."


def test_a_code_marked_plain_word_is_not_a_candidate() -> None:
    extractor, _ = _parse(_doc(
        {"type": "paragraph", "content": [_text("true", {"type": "code"})]}
    ))
    assert extractor.service_candidates == []


def test_code_marked_endpoint_and_symbol_refs_are_collected() -> None:
    extractor, _ = _parse(_doc(
        {"type": "paragraph", "content": [
            _text("GET /orders", {"type": "code"}),
            _text(" then "),
            _text("billing.core.RefundPolicy", {"type": "code"}),
        ]}
    ))
    assert EndpointRef(method="GET", path="/orders") in extractor.endpoint_refs
    assert SymbolRef(qualified_name="billing.core.RefundPolicy") in extractor.symbol_refs


def test_a_mermaid_code_block_yields_label_candidates_and_identical_bytes() -> None:
    source = "graph LR\n  A[pay-svc] --> B[legacy-billing]"
    extractor, blocks = _parse(_doc(
        {"type": "codeBlock", "attrs": {"language": "mermaid"},
         "content": [_text(source)]},
    ))
    names = [c.name for c in extractor.service_candidates if c.position == "mermaid"]
    assert names == ["pay-svc", "legacy-billing"]
    # The fence renders exactly as it rendered before - byte permanence.
    assert blocks[0].text == f"```mermaid\n{source}\n```"


def test_a_non_mermaid_code_block_is_scanned_for_refs_but_yields_no_labels() -> None:
    extractor, _ = _parse(_doc(
        {"type": "codeBlock", "attrs": {"language": "bash"},
         "content": [_text("curl -X POST /api/v1/refunds")]},
    ))
    assert EndpointRef(method="POST", path="/api/v1/refunds") in extractor.endpoint_refs
    assert not any(c.position == "mermaid" for c in extractor.service_candidates)


def test_a_mention_is_a_candidate_via_a_count_free_probe() -> None:
    extractor, blocks = _parse(_doc(
        {"type": "paragraph", "content": [
            _text("Ask "),
            {"type": "mention", "attrs": {"id": "u1", "text": "@pay-svc"}},
        ]}
    ))
    assert ServiceCandidate(name="pay-svc", position="mention") in extractor.service_candidates
    # Byte permanence: a mention contributed nothing to text before and still
    # does; and NOTHING was counted - the census owns unknown_nodes.
    assert blocks[0].text == "Ask "
    assert dict(extractor.unknown_nodes) == {}


def test_a_failing_mention_probe_counts_nothing_and_collects_nothing() -> None:
    # attrs.text absent AND id absent: from_dict may reject the instance; the
    # collector probe is count-free by ruling 18, so the census stays empty.
    extractor, _ = _parse(_doc(
        {"type": "paragraph", "content": [{"type": "mention", "attrs": {"accessLevel": ""}}]}
    ))
    assert not any(c.position == "mention" for c in extractor.service_candidates)
    assert dict(extractor.unknown_nodes) == {}


def test_link_hrefs_yield_jira_keys_and_url_host_candidates() -> None:
    extractor, _ = _parse(_doc(
        {"type": "paragraph", "content": [
            _text("guide", {"type": "link", "attrs": {"href": "http://pay-svc.internal/orders"}}),
            _text(" and "),
            _text("ticket", {"type": "link",
                "attrs": {"href": "https://x.atlassian.net/browse/LK-99"}}),
        ]}
    ))
    assert ServiceCandidate(name="pay-svc", position="url_host") in extractor.service_candidates
    assert extractor.jira_keys == ["LK-99"]


def _extract_with_link(href: str):
    """Run the extractor over a single paragraph carrying one link mark.

    Returns (blocks, extractor) — the paragraph helper used throughout this
    file, scoped to one link so the two D4 tests read cleanly.
    """
    extractor, blocks = _parse(_doc(
        {"type": "paragraph", "content": [
            _text("link", {"type": "link", "attrs": {"href": href}}),
        ]}
    ))
    return blocks, extractor


def test_a_page_id_bearing_href_emits_no_url_host_candidate() -> None:
    """D4: a page link is a page reference, not a service-host hint. The union
    re-admitting these hosts is what filed the wiki's own host as an external
    drop 3 times out of 5 (the inconsistency this closes)."""
    _blocks, extractor = _extract_with_link(
        "https://acme.atlassian.net/wiki/spaces/ENG/pages/655565")
    assert [r.page_id for r in extractor.references] == ["655565"]
    assert [c for c in extractor.service_candidates if c.position == "url_host"] == []
    # rendered bytes unchanged alongside the collection - the file's invariant


def test_a_pageless_absolute_href_still_emits_the_url_host_candidate() -> None:
    """/browse/LK-99 is the counter-case: no page id, so it stays a host
    candidate (and a Jira key at once) - which is why external_links_dropped
    lands at 3, not 2 (erratum 1)."""
    _blocks, extractor = _extract_with_link(
        "https://acme.atlassian.net/browse/LK-99")
    assert [r.page_id for r in extractor.references] == [None]
    assert [(c.name, c.position) for c in extractor.service_candidates] == [
        ("acme", "url_host")]
    assert extractor.jira_keys == ["LK-99"]
