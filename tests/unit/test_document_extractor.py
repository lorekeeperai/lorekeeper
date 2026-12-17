"""The ADF parse: verdicts, census, one walk; node mapping and link marks."""

import json
from datetime import datetime

import pytest

from lorekeeper.ingestion.documents import (AttachmentRef,
    ConfluenceAdfExtractor,
    get_document_extractor,
    registered_document_sources,
)
from lorekeeper.ingestion.documents.base import (CollectionSourceMeta,
    DocumentSourceMeta,
)
from tests.corpus import doc_fixture


def _adf(*content) -> bytes:
    """One ADF document as the value's own bytes - what `pages/<id>.adf.json`
    holds and what `parse` receives (R2/R7)."""
    return json.dumps({"version": 1, "type": "doc", "content": list(content)}).encode()


def _walk(*content):
    extractor = ConfluenceAdfExtractor()
    return extractor, extractor.parse(_adf(*content))


def _adf_value(page: dict) -> bytes:
    """The envelope's ADF value string, UTF-8 - byte-identical to the
    `pages/<id>.adf.json` artifact the connector writes (R2)."""
    return page["body"]["atlas_doc_format"]["value"].encode("utf-8")


def _text(value: str, *marks) -> dict:
    node = {"type": "text", "text": value}
    if marks:
        node["marks"] = list(marks)
    return node


def _para(*content) -> dict:
    return {"type": "paragraph", "content": list(content)}


# --- registry ------------------------------------------------------------------


def test_the_registry_dispatches_by_source_name_not_string_convention():
    assert ConfluenceAdfExtractor in registered_document_sources()
    assert isinstance(get_document_extractor("confluence"), ConfluenceAdfExtractor)
    assert get_document_extractor("github") is None


def test_qualify_names_by_id_never_by_title():
    extractor = ConfluenceAdfExtractor()
    assert extractor.qualify("786433") == "page.786433"
    assert extractor.qualify_collection("ENG") == "collection.ENG"


# --- node-type mapping -----------------------------------------------------------


def test_headings_render_with_their_level_and_paragraphs_as_prose():
    _, blocks = _walk(
        {"type": "heading", "attrs": {"level": 2}, "content": [_text("Rollback")]},
        _para(_text("Disable the flag.")),
    )
    assert [(b.kind, b.level, b.text) for b in blocks] == [
        ("heading", 2, "## Rollback"),
        ("paragraph", None, "Disable the flag."),
    ]


def test_a_list_is_one_flattened_block():
    """A list is one retrieval unit - nesting it into chunks would split a
    procedure mid-step."""
    _, blocks = _walk({"type": "orderedList", "content": [
        {"type": "listItem", "content": [_para(_text("First"))]},
        {"type": "listItem", "content": [
            _para(_text("Second")),
            {"type": "bulletList", "content": [
                {"type": "listItem", "content": [_para(_text("Nested"))]},
            ]},
        ]},
    ]})
    (block,) = blocks
    assert block.kind == "list"
    assert block.text == "- First\n- Second\n  - Nested"


def test_a_table_is_one_markdown_block_never_split():
    _, blocks = _walk({"type": "table", "content": [
        {"type": "tableRow", "content": [
            {"type": "tableHeader", "content": [_para(_text("Check"))]},
            {"type": "tableHeader", "content": [_para(_text("Owner"))]},
        ]},
        {"type": "tableRow", "content": [
            {"type": "tableCell", "content": [_para(_text("Errors"))]},
            {"type": "tableCell", "content": [_para(_text("platform"))]},
        ]},
    ]})
    (block,) = blocks
    assert block.kind == "table"
    assert block.text.splitlines() == [
        "| Check | Owner |",
        "| --- | --- |",
        "| Errors | platform |",
    ]


def test_a_code_block_keeps_its_language_fence():
    _, blocks = _walk({"type": "codeBlock", "attrs": {"language": "bash"},
        "content": [_text("reviews-backfill --dry-run")],
    })
    assert blocks[0].kind == "code"
    assert blocks[0].text == "```bash\nreviews-backfill --dry-run\n```"


def test_quotes_and_panels_keep_their_bodies():
    _, blocks = _walk(
        {"type": "blockquote", "content": [_para(_text("The contract is the API."))]},
        {"type": "panel", "attrs": {"panelType": "info"},
         "content": [_para(_text("Pager owns the first response."))]},
        {"type": "expand", "attrs": {"title": "Details"},
         "content": [_para(_text("Hidden body."))]},
    )
    assert [b.kind for b in blocks] == ["quote", "panel", "panel"]
    assert blocks[0].text == "> The contract is the API."
    assert blocks[1].text == "info: Pager owns the first response."
    assert blocks[2].text == "Details: Hidden body."


def test_a_link_marks_href_lands_on_its_own_block_and_is_collected():
    extractor, blocks = _walk(
        _para(_text("see "),
              _text("the standards",
                    {"type": "link", "attrs": {"href": "https://x/wiki/spaces/ENG/pages/655565"}}),
        ),
        _para(_text("unlinked prose")),
    )
    assert blocks[0].links == ["https://x/wiki/spaces/ENG/pages/655565"]
    assert blocks[1].links == []
    # The walk collects the reference with its /pages/<id> capture - it never
    # resolves it; resolution belongs to the slices that own edges.
    (reference,) = extractor.references
    assert reference.page_id == "655565"


def test_cards_contribute_their_url_as_text_and_link():
    extractor, blocks = _walk(_para({"type": "inlineCard",
        "attrs": {"url": "https://x/wiki/spaces/ARCH/pages/557059"}},
    ))
    assert blocks[0].text == "https://x/wiki/spaces/ARCH/pages/557059"
    assert blocks[0].links == ["https://x/wiki/spaces/ARCH/pages/557059"]
    assert extractor.references[0].page_id == "557059"


def test_media_becomes_an_attachment_ref_with_no_text():
    extractor, blocks = _walk({"type": "mediaSingle", "content": [
        {"type": "media", "attrs": {"id": "att-1", "type": "file",
                                     "alt": "rollout.png"}},
    ]})
    assert blocks == []
    (attachment,) = extractor.attachments
    assert (attachment.name, attachment.type) == ("rollout.png", "file")


def test_an_unknown_node_degrades_to_its_content_and_the_census_counts_it():
    """An unknown node must degrade to its text, never raise. The count is now
    R4's census: `extension` is channel 2 (content-bearing, its class lacks a
    `content` field). `status` and `decisionList` HAVE classes on the 1.0.1
    wheel and are no longer unknown - they render byte-identically to the old
    degrade (their typed access is the reference collectors', not a rendering change)."""
    extractor, blocks = _walk(
        {"type": "extension", "attrs": {"extensionKey": "toc"},
         "content": [_para(_text("toc body"))]},
        {"type": "status", "text": "DONE"},
        {"type": "decisionList"},
    )
    assert [b.text for b in blocks] == ["toc body", "DONE"]
    assert extractor.unknown_nodes == {"extension": 1}


def test_rules_and_hard_breaks_are_whitespace():
    _, blocks = _walk({"type": "rule"},
        _para(_text("one"), {"type": "hardBreak"}, _text("two")),
    )
    assert [b.text for b in blocks] == ["one\ntwo"]


# --- extract_all over the fixture ------------------------------------------------


def _meta(page: dict, key: str = "ENG") -> DocumentSourceMeta:
    return DocumentSourceMeta(doc_id=page["id"],
        title=page["title"],
        collection_key=key,
        parent_id=page.get("parentId"),
        position=page.get("position"),
        version=str(page["version"]["number"]),
        edited_at=datetime.fromisoformat(page["version"]["createdAt"]),
        url_path=f"/wiki/spaces/{key}/pages/{page['id']}",
    )


def test_extract_all_composes_the_breadcrumb_from_the_neutral_maps():
    pages = doc_fixture.load_pages()
    extractor = ConfluenceAdfExtractor()

    result = extractor.extract_all("pages/786433.adf.json", "platform-docs@confluence",
        _adf_value(pages["786433"]),
        meta=_meta(pages["786433"]),
        parents={"786433": "491712", "655565": "491712"},
        titles={pid: pages[pid]["title"] for pid in pages},
        collections={"ENG": CollectionSourceMeta(key="ENG", title="Engineering",
            description="d", homepage_id="491712",
        )},
        labels=["runbook", "payments"],
    )

    (document,) = result.documents
    assert document.breadcrumb == (
        "Engineering / Engineering homepage / Implementation Plan - Product Reviews"
    )
    assert document.labels == ["runbook", "payments"]
    assert document.blocks, "the fixture page has prose"
    assert result.unknown_nodes == {"extension": 1}
    assert not result.parse_failed


def test_a_parent_outside_the_set_starts_the_breadcrumb_at_the_first_present_ancestor():
    pages = doc_fixture.load_pages()
    extractor = ConfluenceAdfExtractor()

    result = extractor.extract_all("pages/786433.adf.json", "platform-docs@confluence",
        _adf_value(pages["786433"]),
        meta=_meta(pages["786433"]),
        parents={"786433": "491712"},           # 491712 itself was not selected
        titles={"786433": pages["786433"]["title"]},
        collections={"ENG": CollectionSourceMeta(key="ENG", title="Engineering",
            description="d", homepage_id="491712",
        )},
    )

    assert result.documents[0].breadcrumb == (
        "Engineering / Implementation Plan - Product Reviews"
    )


def test_an_unparseable_payload_reports_parse_failed_not_a_raise():
    extractor = ConfluenceAdfExtractor()
    pages = doc_fixture.load_pages()

    result = extractor.extract_all("pages/786433.adf.json", "s@c", b"not json{",
        meta=_meta(pages["786433"]),
        parents={},
        titles={},
        collections={},
    )

    assert result.parse_failed
    assert result.documents == []


# --- verdicts, census and the parser cache ---


def test_an_empty_value_is_zero_blocks_and_not_a_failure():
    """The R5 carve-out: b"" is the connector's empty-value artifact. A
    body-less page is legitimate, and counting it would move the accounting
    for real pages."""
    extractor = ConfluenceAdfExtractor()
    assert extractor.parse(b"") == []
    assert not extractor.parse_failed


def test_the_truncated_value_trips_the_cst_before_the_decode(monkeypatch):
    """R5's verdict order, proven: the CST is the FIRST verdict, so the decode
    must never even run for a value tree-sitter rejects."""
    import lorekeeper.ingestion.documents.confluence_adf as adf_module

    def _boom(*args, **kwargs):
        raise AssertionError("json.loads must not run: has_error is the first verdict")

    extractor = ConfluenceAdfExtractor()
    monkeypatch.setattr(adf_module.json, "loads", _boom)
    blocks = extractor.parse(b'{"version": 1, "type": "doc", "content": [')

    assert extractor.parse_failed
    assert blocks == []


def test_a_trailing_comment_passes_the_cst_and_fails_the_decode(monkeypatch):
    """The grammar is JSONC- and error-tolerant (measured): a commented value
    parses CLEAN at the CST, so only the decode verdict catches it - F10's
    exact path, and why a parse_failed that listened only to the CST would
    leave the defect alive."""
    import lorekeeper.ingestion.documents.confluence_adf as adf_module

    calls: list = []
    real_loads = json.loads

    def _recording(*args, **kwargs):
        calls.append(args)
        return real_loads(*args, **kwargs)

    extractor = ConfluenceAdfExtractor()
    monkeypatch.setattr(adf_module.json, "loads", _recording)
    blocks = extractor.parse(b'{"version": 1, "type": "doc", "content": []} // note')

    assert extractor.parse_failed
    assert blocks == []
    assert calls, "the CST passed the commented value; only the decode can reject it"


@pytest.mark.parametrize("value", [b"{}", b"[]", b'{"content": []}', b'"prose"', b"   "])
def test_a_decodable_non_doc_root_is_a_counted_parse_failure(value):
    """The behavior table's second row (F10's intent): {} and a missing
    `version` fail the root verdict's explicit check (measured 2026-08-27:
    shallow from_dict holds on ANY mapping once content: [] is substituted, so
    the raise alone cannot catch these), a list and a bare string fail the
    root-mapping check, and whitespace-only passes the CST but fails the
    decode."""
    extractor = ConfluenceAdfExtractor()
    assert extractor.parse(value) == []
    assert extractor.parse_failed


def test_the_census_counts_a_no_class_type_once_and_its_content_still_renders():
    """Channel 1: layoutSection/layoutColumn have no class on the 1.0.1 wheel
    (the live census measured 17 and 36 occurrences), and their bodies must
    keep rendering through the degrade - the library would drop them
    warn-only, which is exactly what the census runs before."""
    extractor, blocks = _walk({"type": "layoutSection", "content": [
        {"type": "layoutColumn", "content": [_para(_text("column body"))]},
    ]})
    assert [b.text for b in blocks] == ["column body"]
    assert extractor.unknown_nodes == {"layoutSection": 1, "layoutColumn": 1}


def test_a_semantic_case_validation_failure_degrades_and_counts_once():
    """Channel 3 (measured at the design stage): a heading without attrs.level
    fails from_dict's validation, degrades to its decoded content exactly like
    an unknown, and counts once."""
    extractor, blocks = _walk({"type": "heading", "content": [_text("Rollback")]})
    assert [(b.kind, b.text) for b in blocks] == [("paragraph", "Rollback")]
    assert extractor.unknown_nodes == {"heading": 1}


def test_a_node_counted_by_the_census_is_not_recounted_by_a_probe_failure():
    """Count-once across channels: a text node carrying a content array is
    channel 2 (NodeText has no content field), and its probe also fails - one
    count, not two. This is the dedupe that holds docs.adf_unknown_nodes at 1
    for the fixture's extension."""
    extractor, blocks = _walk(_para({"type": "text", "content": [_text("nested")]}))
    assert blocks[0].text == "nested"
    assert extractor.unknown_nodes == {"text": 1}


def test_an_unknown_mark_counts_in_its_own_namespace_and_the_text_survives():
    """Unknown marks are censused against the mark mapping as `mark:<type>` -
    a collision-proof namespace, since node and mark names share none today
    but are not guaranteed to. The library drops unknown marks from the typed
    instance silently (measured), so the text bytes are unchanged."""
    from atlas_doc_parser.marks.parse_mark import MARK_TYPE_TO_CLASS_MAPPING

    assert "futureMark" not in MARK_TYPE_TO_CLASS_MAPPING
    extractor, blocks = _walk(_para(_text("styled", {"type": "futureMark"})))
    assert blocks[0].text == "styled"
    assert extractor.unknown_nodes == {"mark:futureMark": 1}


def test_the_parser_is_cached_once_per_class_across_instances():
    """The languages/base.py idiom (R7 mirrors the CACHE, never the registry -
    a languages/-tier .json registration would claim every package.json in
    every code repo): grammars are immutable and shareable, so two extractors
    share one Parser."""
    ConfluenceAdfExtractor._parser_cache.clear()
    first = ConfluenceAdfExtractor()
    second = ConfluenceAdfExtractor()
    first.parse(b'{"version": 1, "type": "doc", "content": []}')
    second.parse(b'{"version": 1, "type": "doc", "content": []}')
    assert len(ConfluenceAdfExtractor._parser_cache) == 1
    assert ConfluenceAdfExtractor._parser() is ConfluenceAdfExtractor._parser()


def test_extract_all_with_an_empty_value_yields_a_zero_block_document():
    """The carve-out end to end: extract_all over b"" produces a real document
    with zero blocks and parse_failed False - NOT the bare failed result."""
    pages = doc_fixture.load_pages()
    extractor = ConfluenceAdfExtractor()
    result = extractor.extract_all("pages/786433.adf.json", "s@c", b"",
        meta=_meta(pages["786433"]),
        parents={},
        titles={},
        collections={},
    )
    assert not result.parse_failed
    (document,) = result.documents
    assert document.blocks == []


def test_an_explicit_null_marks_is_rendered_and_never_raises():
    """Totality (R5): from_dict accepts `"marks": null` with marks=None
    (measured at review), so the marks read must tolerate any non-list -
    OPT, None or garbage - rather than raising out of parse."""
    extractor, blocks = _walk(_para({"type": "text", "text": "hello", "marks": None}))
    assert [b.text for b in blocks] == ["hello"]
    assert not extractor.parse_failed


# --- totality guards (final review) ---


@pytest.mark.parametrize("marks_value,node_text", [
    # Truthy non-iterable scalars on ANY node's marks raise TypeError in
    # `for mark in marks or []` without the isinstance guard. The census visits
    # every node, so this is a broad blast radius. Each case here would have
    # raised before the guard; a string ("link") is deliberately excluded -
    # strings are iterable, so they never raised (the guard is still correct
    # for them, but they are not regression cases).
    (5, "census scalar marks integer"),
    (True, "census scalar marks boolean"),
    (3.14, "census scalar marks float"),
])
def test_census_marks_scalar_does_not_raise(marks_value, node_text):
    """Important-1: census `for mark in node.get("marks") or []` raises
    TypeError when marks is a truthy non-iterable scalar. The census visits
    every node, so any structural node with scalar marks would blow up parse.
    The guard `isinstance(marks, list)` makes iteration total. The text child
    of the paragraph still renders - the scalar marks is on the paragraph node,
    not the text node."""
    # Build a paragraph with a truthy scalar marks value - the census hits it.
    node = {"type": "paragraph", "content": [
        {"type": "text", "text": node_text},
    ], "marks": marks_value}
    extractor = ConfluenceAdfExtractor()
    blocks = extractor.parse(
        json.dumps({"version": 1, "type": "doc", "content": [node]}).encode()
    )
    # The text child still renders; parse did not raise.
    assert any(node_text in b.text for b in blocks)
    assert not extractor.parse_failed


@pytest.mark.parametrize("bad_input,expected_blocks,expected_attachments,description", [
    # (a) scalar `content` on a paragraph - _block guards to [] before calling _inline.
    (
        json.dumps({"version": 1, "type": "doc",
                    "content": [{"type": "paragraph", "content": 5}]}).encode(),
        [],
        [],
        "scalar content on paragraph",
    ),
    # (b) non-Mapping rows in a table - non-Mapping rows skipped, table still rendered.
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "table", "content": [42, "not-a-row"]}
        ]}).encode(),
        [("table", "", [])],
        [],
        "non-Mapping rows in table",
    ),
    # (b) non-Mapping item in a list - bad item skipped, valid listItem renders.
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "bulletList", "content": [99, {"type": "listItem",
             "content": [{"type": "paragraph", "content": [{"type": "text",
             "text": "ok"}]}]}]}
        ]}).encode(),
        [("list", "- ok", [])],
        [],
        "non-Mapping item in list",
    ),
    # (c) heading with attrs.level as a non-integer string - int("two") raises ValueError;
    #     the guard falls back to level 1 (the same `or 1` default).
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "heading", "attrs": {"level": "two"},
             "content": [{"type": "text", "text": "Title"}]}
        ]}).encode(),
        [("heading", "# Title", [])],
        [],
        "heading with string level falls back to level 1",
    ),
    # (d) scalar root content - _blocks guards to [] on non-list input.
    (
        json.dumps({"version": 1, "type": "doc", "content": 42}).encode(),
        [],
        [],
        "scalar root content",
    ),
    # _collect_media: attrs is a truthy scalar - guard treats it as {}; all fields are empty
    # strings; one AttachmentRef("","","") is still collected (media branch ran, guard only
    # replaced scalar attrs with {}, so attrs.get("alt"/"id"/"url") all return None -> "").
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "mediaSingle", "content": [
                {"type": "media", "attrs": 99}
            ]}
        ]}).encode(),
        [],
        [AttachmentRef("", "", "")],
        "scalar attrs on media node",
    ),
])
def test_degenerate_shapes_degrade_without_raising(bad_input, expected_blocks, expected_attachments, description):
    """Important-2: measured raise paths (round 1) that survive all four verdicts.
    Each guard degrades to a pinned output; parse_failed must stay False - node-level
    degeneration is never a document-level verdict."""
    extractor = ConfluenceAdfExtractor()
    blocks = extractor.parse(bad_input)
    assert not extractor.parse_failed
    actual = [(b.kind, b.text, b.links) for b in blocks]
    assert actual == expected_blocks, description
    assert extractor.attachments == expected_attachments, (
        f"wrong attachments for: {description}"
    )
    # Heading fallback path must pin level=1 (the heading-specific test was deleted in round 2;
    # this guard covers the fallback cases that remain in this suite).
    for b in blocks:
        if b.kind == "heading":
            assert b.level == 1, f"heading fallback level not pinned for: {description}"


# --- totality guards round 2 (final review residuals) ---


@pytest.mark.parametrize("bad_input,expected_blocks,expected_attachments,description", [
    # 1. _inline_degrade -> _inline(scalar): a text node whose probe fails
    # (missing "text" field → ParamError) calls _inline_degrade; that function
    # checks node.get("content") which is 5 (truthy), so it calls _inline(5 or [])
    # = _inline(5), which raises TypeError without the guard.
    # After guard: _inline(5) returns ("", []) → the paragraph is empty and dropped.
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "paragraph", "content": [
                {"type": "text", "content": 5}  # no "text" key → probe fails
            ]}
        ]}).encode(),
        [],
        [],
        "_inline_degrade -> _inline(scalar content)",
    ),
    # 2. _inline fallback elif: an unknown inline node with scalar content -
    # elif node.get("content") evaluates 5 as truthy, then calls
    # _inline(node.get("content") or []) = _inline(5), raising TypeError.
    # After guard: _inline(5) returns ("", []); the paragraph's text is empty
    # so it is dropped (the `if not text.strip() and not links` check).
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "paragraph", "content": [
                {"type": "unknownInline", "content": 5}
            ]}
        ]}).encode(),
        [],
        [],
        "_inline fallback elif with scalar content",
    ),
    # 3. _list_lines: item.get("content") or [] where content is a scalar -
    #    `5 or []` is 5, then `for child in 5` raises TypeError.
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "bulletList", "content": [
                {"type": "listItem", "content": 5}
            ]}
        ]}).encode(),
        [("list", "", [])],
        [],
        "_list_lines item.get(content) scalar",
    ),
    # 4. _list_lines: child is a non-Mapping scalar - child.get raises AttributeError.
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "bulletList", "content": [
                {"type": "listItem", "content": [
                    42,
                    {"type": "paragraph", "content": [{"type": "text", "text": "ok"}]}
                ]}
            ]}
        ]}).encode(),
        [("list", "- ok", [])],
        [],
        "_list_lines non-Mapping child skipped, valid sibling renders",
    ),
    # 5. _list_lines: nested sublist child.get("content") or [] where content is scalar.
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "bulletList", "content": [
                {"type": "listItem", "content": [
                    {"type": "bulletList", "content": 5}
                ]}
            ]}
        ]}).encode(),
        [("list", "", [])],
        [],
        "_list_lines nested sublist scalar content",
    ),
    # 6. _list_lines -> _inline(scalar): child.get("content") or [] where content=scalar,
    #    the else branch passes it to _inline.
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "bulletList", "content": [
                {"type": "listItem", "content": [
                    {"type": "paragraph", "content": 5}
                ]}
            ]}
        ]}).encode(),
        [("list", "", [])],
        [],
        "_list_lines -> _inline(scalar child content)",
    ),
    # 7. _table: row.get("content") or [] where content is a scalar - TypeError.
    # After guard: row_content = [] → no cells → rendered.append("| " + "" + " |") = "|  |".
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "table", "content": [
                {"type": "tableRow", "content": 5}
            ]}
        ]}).encode(),
        [("table", "|  |", [])],
        [],
        "_table row scalar content -> empty row rendered",
    ),
    # 8. _table: non-Mapping cell - cell.get raises AttributeError.
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "table", "content": [
                {"type": "tableRow", "content": [
                    42,
                    {"type": "tableCell", "content": [
                        {"type": "paragraph", "content": [{"type": "text", "text": "ok"}]}
                    ]}
                ]}
            ]}
        ]}).encode(),
        [("table", "| ok |", [])],
        [],
        "_table non-Mapping cell skipped, valid sibling renders",
    ),
    # 9a. _collect_media: mediaSingle with scalar content - TypeError on iteration.
    # Guard: isinstance(content, list) check on _collect_media; scalar content → no children
    # iterated → no attachment collected.
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "mediaSingle", "content": 5}
        ]}).encode(),
        [],
        [],
        "_collect_media scalar content on mediaSingle",
    ),
    # 9b. _collect_media: non-Mapping child - _collect_media(scalar) hits the
    #     media-type check node.get("type") which raises AttributeError.
    # Guard: isinstance(child, Mapping) check skips scalar children → no attachment collected.
    (
        json.dumps({"version": 1, "type": "doc", "content": [
            {"type": "mediaSingle", "content": [42]}
        ]}).encode(),
        [],
        [],
        "_collect_media non-Mapping child",
    ),
    # 10. heading int(inf) -> OverflowError not in (ValueError, TypeError).
    #     `1e309` is valid JSON and json.loads decodes it to float('inf').
    #     from_dict accepts inf as level; int(inf) raises OverflowError.
    (
        b'{"version": 1, "type": "doc", "content": [{"type": "heading", "attrs": {"level": 1e309}, "content": [{"type": "text", "text": "Big"}]}]}',
        [("heading", "# Big", [])],
        [],
        "heading int(inf) OverflowError -> falls back to level 1",
    ),
])
def test_totality_guards_round2(bad_input, expected_blocks, expected_attachments, description):
    """Important-2 residuals: ten measured escapes from the final whole-branch
    review that survived all four verdicts and raised out of parse. Every guard
    must degrade to the pinned output with parse_failed False."""
    extractor = ConfluenceAdfExtractor()
    blocks = extractor.parse(bad_input)
    assert not extractor.parse_failed, f"parse_failed set unexpectedly: {description}"
    actual = [(b.kind, b.text, b.links) for b in blocks]
    assert actual == expected_blocks, f"wrong output for: {description}"
    assert extractor.attachments == expected_attachments, (
        f"wrong attachments for: {description}"
    )
    # Heading fallback path must pin level=1 (the heading-specific test was deleted in round 2;
    # this guard covers the OverflowError/fallback cases that remain in this suite).
    for b in blocks:
        if b.kind == "heading":
            assert b.level == 1, f"heading fallback level not pinned for: {description}"
