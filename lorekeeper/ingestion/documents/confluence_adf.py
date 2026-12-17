"""The ADF parse: two layers over the value's own bytes, one walk.

Replaces a hand-rolled envelope walk. ``tree-sitter-json`` owns the
tolerant first verdict over the raw ADF bytes (``root.has_error``);
``json.loads`` builds the traversal spine; ``atlas_doc_parser``'s typed
classes are probed shallowly for the semantic cases only. Rendering stays
Lorekeeper's (R3): the library reads, it never writes an embedded byte.

Things this walk deliberately does NOT do, each measured (O9 and the
design-stage probes, 2026-08-27):

- It never walks the typed AST. ``from_dict`` silently removes unknown-type
  nodes from ``content`` arrays and unknown marks from ``marks``, so a typed
  spine cannot reproduce the pinned bytes. The decoded spine is a correctness
  requirement, not an optimization.
- It never probes the structural cases (``paragraph``, the lists, ``table``
  and its cells, ``blockquote``), the ``media`` collectors or
  ``rule``/``hardBreak``. Attachments are front-matter bytes: probing
  ``media`` would make their survival contingent on the library's attrs
  validation, and a validation quirk could silently drop them.
- It never reads an optional typed field bare. An unset field on a typed attrs
  object - and an absent ``attrs`` object itself - is ``func_args``' ``OPT``
  sentinel, which is TRUTHY, so ``str(OPT)`` would put the literal bytes
  ``OPT`` into a code fence on any page whose ``codeBlock`` carries no
  language. Every typed read on an optional field goes through ``_attr``.
  Exception: ``typed.text`` on a ``NodeText`` instance is read bare (``str(typed.text
  or "")``), because the library *requires* ``text`` on a successfully probed
  text node - a probe that reached this point can never yield ``OPT`` there;
  ``"text": null`` yields ``""`` via ``or ""``, byte-identical to the old walk.
- It does not resolve a link and does not name a component (unchanged from
  the earlier walk): ``Reference`` holds the raw href plus the ``/pages/<id>`` capture;
  ids come from ``qualify``.

Counting is one rule (R4): each decoded node counts into ``unknown_nodes`` at
most once, by the first applicable channel - (1) type with no class, (2)
content-bearing node whose class lacks a ``content`` field, (3) semantic-case
instance-validation failure. Channels 1+2 are the census, a pre-pass over the
decoded document before any ``from_dict`` can lose anything; unknown mark
types count as ``mark:<type>``; ``attrs`` is excluded (an attribute is not a
node type). Failure is verdict-ordered but total (R5, fixes F10): the CST's
``has_error`` first, then the decode, then the ROOT-level ``from_dict`` plus
an explicit ``version``-presence check (measured: shallow ``from_dict`` holds
on any mapping once ``content: []`` is substituted, so the behavior table's
non-doc roots are unreachable by the raise alone). A node-level validation
failure is a counted degrade, never a page failure - ``from_dict`` raises on
the committed fixture's own ``extension`` node (Appendix B of the record).
The one carve-out: an empty value is zero blocks and not a failure - a
body-less page is legitimate.
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Any, Dict, List, Mapping, Optional, Set, Tuple

import tree_sitter_json
from atlas_doc_parser.marks.parse_mark import MARK_TYPE_TO_CLASS_MAPPING
from atlas_doc_parser.nodes.parse_node import NODE_TYPE_TO_CLASS_MAPPING
from func_args.api import OPT
from tree_sitter import Language, Parser

from lorekeeper.ingestion.documents.base import (AttachmentRef,
    Block,
    DocumentExtractor,
    Reference,
    ServiceCandidate,
    register_document_source,
)
from lorekeeper.ingestion.documents.mermaid import mermaid_node_labels
from lorekeeper.ingestion.documents.references import (endpoint_refs_in,
    host_candidate_of, is_identifier_shaped, jira_key_of, symbol_refs_in,
)

#: The page-id capture in a Confluence href - the only structure a link is
#: trusted to carry at this tier.
_PAGE_ID_IN_HREF = re.compile(r"/pages/(\d+)")

#: The typed link mark, isinstance-checked during link collection: unknown
#: marks never survive ``from_dict`` (measured, warn-only), so only real
#: classes appear in a typed node's ``marks``.
_MARK_LINK = MARK_TYPE_TO_CLASS_MAPPING["link"]

#: The typed code mark - a single code-marked identifier token is how docs
#: actually write a deployment name in prose (the owner's candidate ruling).
_MARK_CODE = MARK_TYPE_TO_CLASS_MAPPING["code"]

#: Per-class answer to "can this class hold a subtree?" - R4's channel-2
#: census asks it for every node, and ``dataclasses.fields`` is not free.
_HAS_CONTENT_FIELD: Dict[type, bool] = {}


def _has_content_field(cls: type) -> bool:
    cached = _HAS_CONTENT_FIELD.get(cls)
    if cached is None:
        cached = any(field.name == "content" for field in dataclasses.fields(cls))
        _HAS_CONTENT_FIELD[cls] = cached
    return cached


@register_document_source
class ConfluenceAdfExtractor(DocumentExtractor):
    """Confluence Cloud's ``atlas_doc_format`` as the one registered source."""

    name = "confluence"

    # One Parser per concrete class, the languages/base.py idiom. R7 mirrors
    # the CACHE, never the registry: a languages/-tier .json registration
    # would claim every package.json and lockfile in every code repo.
    _parser_cache: Dict[str, Parser] = {}

    @classmethod
    def _grammar(cls) -> Any:
        """The ``tree_sitter_json.language()`` capsule."""
        return tree_sitter_json.language()

    @classmethod
    def _parser(cls) -> Parser:
        parser = cls._parser_cache.get(cls.__name__)
        if parser is None:
            parser = Parser(Language(cls._grammar()))
            cls._parser_cache[cls.__name__] = parser
        return parser

    def __init__(self) -> None:
        super().__init__()
        #: id() of every decoded node already counted - R4's count-once rule.
        #: Safe as identity: json.loads never aliases two positions to one
        #: object, and the set is reset per parse.
        self._counted: Set[int] = set()

    def parse(self, source: bytes) -> List[Block]:
        """ADF value bytes -> blocks: verdicts, census, one walk."""
        self._counted = set()
        if source == b"":
            # The R5 carve-out: the connector's empty-value artifact. A
            # body-less page is legitimate, and counting it would move the
            # accounting for real pages.
            return []
        # Verdict 1 - the CST gate. An explicit has_error check, never a
        # try/except: tree-sitter yields ERROR nodes rather than raising.
        if self._parser().parse(source).root_node.has_error:
            self.parse_failed = True
            return []
        # Verdict 2 - the decode. The CST cannot certify it: the grammar is
        # JSONC- and error-tolerant, so a commented, whitespace-only or
        # double-rooted value parses clean here and still fails json.loads
        # (measured on the pinned wheels).
        try:
            document = json.loads(source)
        except (ValueError, UnicodeDecodeError):
            self.parse_failed = True
            return []
        if not isinstance(document, Mapping):
            self.parse_failed = True
            return []
        # The census (R4 channels 1+2), before any from_dict can lose
        # anything.
        self._census(document)
        # Verdict 3 - the root verdict (R5, refined at the design stage to the
        # document ROOT). Two checks, both measured 2026-08-27: shallow
        # from_dict holds on ANY mapping once `content: []` is substituted,
        # so a missing `version` - the behavior table's decodable-non-doc
        # case - needs its own check; the raise clause covers what the
        # library's validation does reject.
        if "version" not in document:
            self.parse_failed = True
            return []
        shallow = {key: value for key, value in document.items() if key != "content"}
        shallow["content"] = []
        try:
            NODE_TYPE_TO_CLASS_MAPPING["doc"].from_dict(shallow)
        except Exception:
            self.parse_failed = True
            return []
        # One walk over the decoded spine.
        return self._blocks(document.get("content") or [])

    # --- census and probes --------------------------------------------------

    def _census(self, root: Mapping[str, Any]) -> None:
        """R4 channels 1+2, structurally: the root and the elements of
        ``content`` arrays are nodes; mark types are censused separately
        against the mark mapping as ``mark:<type>``; ``attrs`` is excluded -
        ``attrs.type: "file"`` on a ``media`` node is an attribute, not a
        node type."""
        stack: List[Any] = [root]
        while stack:
            node = stack.pop()
            if not isinstance(node, Mapping):
                continue  # not a node; the walk skips it the same way
            node_type = str(node.get("type") or "")
            cls = NODE_TYPE_TO_CLASS_MAPPING.get(node_type)
            content = node.get("content")
            if cls is None:
                # Channel 1: no class. The library would drop the whole
                # subtree warn-only - which is exactly why this pre-pass runs
                # before any from_dict.
                self._count_once(node, node_type)
            elif content and not _has_content_field(cls):
                # Channel 2: the class holds no subtree even though a
                # class-presence census would call the type covered.
                # NodeExtension declares type/attrs/marks only (measured on
                # the 1.0.1 wheel); the committed fixture's extension is this
                # channel's only exerciser.
                self._count_once(node, node_type)
            marks = node.get("marks")
            # Guard: marks is not always a list - a truthy scalar (5, true) would
            # raise TypeError in `for mark in scalar`. Iterate only when it is
            # actually a list; any other shape contributes no mark counts.
            if isinstance(marks, list):
                for mark in marks:
                    if isinstance(mark, Mapping):
                        mark_type = str(mark.get("type") or "")
                        if mark_type not in MARK_TYPE_TO_CLASS_MAPPING:
                            self._count_once(mark, f"mark:{mark_type}")
            if isinstance(content, list):
                stack.extend(content)

    def _count_once(self, node: Mapping[str, Any], key: str) -> None:
        """R4's one rule: a node counts at most once, by its first channel."""
        if id(node) in self._counted:
            return
        self._counted.add(id(node))
        self.unknown_nodes[key or "<untyped>"] += 1

    def _probe(self, node: Mapping[str, Any]) -> Optional[Any]:
        """A shallow typed instance for a semantic case, or None after a
        counted degrade (R4's third channel).

        Shallow: ``from_dict`` over the node minus ``content``, ``content:
        []`` where the class has the field - measured to hold for every
        semantic and structural case probed. Broad except: the library raises
        ``ParamError`` mostly, but a bare ``KeyError`` on untyped children is
        measured, and a narrow except would leave channel 3 leaky.
        """
        node_type = str(node.get("type") or "")
        cls = NODE_TYPE_TO_CLASS_MAPPING.get(node_type)
        if cls is None:
            return None  # censused by channel 1; the caller degrades
        shallow = {key: value for key, value in node.items() if key != "content"}
        if _has_content_field(cls):
            shallow["content"] = []
        try:
            return cls.from_dict(shallow)
        except Exception:
            self._count_once(node, node_type)
            return None

    def _probe_quiet(self, node: Mapping[str, Any]) -> Optional[Any]:
        """A shallow typed instance for a COLLECTOR, or None - never counted.

        `_probe` counts a validation failure into R4's channel 3, which is the
        census `docs.adf_unknown_nodes` pins; a collector-initiated probe must
        not move a rendering metric, so this variant swallows the failure and
        simply yields no candidate (ruling 18).
        """
        node_type = str(node.get("type") or "")
        cls = NODE_TYPE_TO_CLASS_MAPPING.get(node_type)
        if cls is None:
            return None
        shallow = {key: value for key, value in node.items() if key != "content"}
        if _has_content_field(cls):
            shallow["content"] = []
        try:
            return cls.from_dict(shallow)
        except Exception:
            return None

    @staticmethod
    def _attr(typed: Any, name: str) -> Any:
        """One attrs field off a typed instance, or None when unset.

        An unset field on a ``func_args`` model is the OPT sentinel - so is
        an absent ``attrs`` object - and OPT is TRUTHY: read bare,
        ``str(OPT)`` becomes a corpus-visible byte (a ``codeBlock`` with no
        language would fence as ```` ```OPT ````). This sanitizer is what
        keeps the typed reads byte-compatible with the dict walk's
        ``attrs.get(...) or ...`` shape."""
        attrs = getattr(typed, "attrs", None)
        if attrs is None or attrs is OPT:
            return None
        value = getattr(attrs, name, None)
        return None if value is OPT else value

    # --- the walk ---------------------------------------------------------

    def _blocks(self, nodes: Any) -> List[Block]:
        # Guard: `content` is structurally always a list, but a degenerate doc
        # may supply a scalar. A truthy scalar bypasses `or []` and then
        # iterating it raises TypeError. Treat any non-list as empty.
        if not isinstance(nodes, list):
            return []
        blocks: List[Block] = []
        for node in nodes:
            if isinstance(node, Mapping):
                blocks.extend(self._block(node))
        return blocks

    def _block(self, node: Mapping[str, Any]) -> List[Block]:
        node_type = str(node.get("type") or "")
        raw_content = node.get("content")
        # Guard: content is structurally a list, but a degenerate node may
        # supply a scalar. `raw_content or []` passes a truthy scalar through;
        # isinstance ensures every downstream consumer (inline, list, blocks)
        # always receives a proper list.
        content: List[Any] = raw_content if isinstance(raw_content, list) else []

        if node_type == "heading":
            typed = self._probe(node)
            if typed is None:
                return self._degrade(node)
            # `or 1` deliberately kept from the dict walk: a level of 0 or
            # None renders as level 1, not as a bare line. try/except covers
            # non-integer string levels (ValueError) and float infinity
            # (OverflowError: `int(float('inf'))` raises it; a JSON number like
            # 1e309 decodes to inf in Python's json.loads and from_dict accepts
            # it, so OverflowError is a reachable path, not just a TypeError).
            raw_level = self._attr(typed, "level") or 1
            try:
                level = int(raw_level)
            except (ValueError, TypeError, OverflowError):
                level = 1
            text, links = self._inline(content)
            return [Block(kind="heading", level=level,
                text=f"{'#' * level} {text}".strip(), links=links,
            )]
        if node_type == "paragraph":
            text, links = self._inline(content)
            if not text.strip() and not links:
                return []
            return [Block(kind="paragraph", level=None, text=text, links=links)]
        if node_type in ("bulletList", "orderedList"):
            # Flattened: a list is one retrieval unit, and nesting it into
            # chunks would split a procedure mid-step.
            lines, links = self._list_lines(content)
            return [Block(kind="list", level=None, text="\n".join(lines), links=links)]
        if node_type == "table":
            return [self._table(content)]
        if node_type == "codeBlock":
            typed = self._probe(node)
            if typed is None:
                return self._degrade(node)
            language = str(self._attr(typed, "language") or "")
            text, _ = self._inline(content)
            # Collectors only - the fence below renders byte-identically.
            self._collect_code_text(text)
            if language == "mermaid":
                for label in mermaid_node_labels(text):
                    token = label.strip().lower()
                    if token:
                        self.service_candidates.append(ServiceCandidate(name=token, position="mermaid")
                        )
            return [Block(kind="code", level=None,
                text=f"```{language}\n{text}\n```", links=[],
            )]
        if node_type == "blockquote":
            inner = self._blocks(content)
            quoted = "\n".join(f"> {line}"
                for block in inner for line in block.text.splitlines()
            )
            links = [href for block in inner for href in block.links]
            return [Block(kind="quote", level=None, text=quoted, links=links)]
        if node_type in ("panel", "expand", "nestedExpand"):
            # Common on real pages; ingesting them as their body beats
            # dropping them.
            typed = self._probe(node)
            if typed is None:
                return self._degrade(node)
            inner = self._blocks(content)
            title = str(self._attr(typed, "title") or self._attr(typed, "panelType") or "")
            body = "\n\n".join(block.text for block in inner)
            text = f"{title}: {body}" if title else body
            links = [href for block in inner for href in block.links]
            return [Block(kind="panel", level=None, text=text, links=links)]
        if node_type in ("inlineCard", "blockCard", "embedCard"):
            typed = self._probe(node)
            if typed is None:
                return self._degrade(node)
            url = str(self._attr(typed, "url") or "")
            if url:
                self._collect_link(url)
            return [Block(kind="paragraph", level=None, text=url, links=[url] if url else [])]
        if node_type in ("mediaSingle", "media", "mediaGroup"):
            # Q8: metadata only, no content extraction - and deliberately
            # NEVER probed: attachments are front-matter bytes, and probing
            # would make their survival contingent on the library's attrs
            # validation (the R4 watch-for).
            self._collect_media(node)
            return []
        if node_type in ("rule", "hardBreak"):
            return []

        # Anything else is the degrade - counted by the census or channel 3,
        # never here.
        return self._degrade(node)

    def _degrade(self, node: Mapping[str, Any]) -> List[Block]:
        """Recurse content, else emit text, else nothing - byte-identical to
        the earlier walk's unknown handling because it is the same code shape over the
        same decoded dicts. The counting moved to the census and channel 3
        (R4); this function only renders."""
        content = node.get("content") or []
        if content:
            return self._blocks(content)
        if node.get("text"):
            return [Block(kind="paragraph", level=None, text=str(node["text"]), links=[])]
        return []

    def _inline(self, nodes: Any) -> Tuple[str, List[str]]:
        """Inline text plus the hrefs found in this run's marks."""
        # Guard: nodes is always a list from valid ADF, but _inline_degrade and
        # the _inline fallback path pass node.get("content") or [] - and a truthy
        # scalar content bypasses `or []`, then iterating raises TypeError.
        if not isinstance(nodes, list):
            return "", []
        parts: List[str] = []
        links: List[str] = []
        for node in nodes:
            if not isinstance(node, Mapping):
                continue
            node_type = str(node.get("type") or "")
            if node_type == "text":
                typed = self._probe(node)
                if typed is None:
                    # Channel-3 degrade: keep the decoded text's bytes; the
                    # marks that made validation fail contribute nothing,
                    # exactly as a href-less link mark contributed nothing to
                    # the dict walk.
                    text, inner_links = self._inline_degrade(node)
                    parts.append(text)
                    links.extend(inner_links)
                    continue
                # `text` is bare (not via _attr): the library REQUIRES it on a
                # NodeText, so a successful probe here can never yield OPT;
                # `"text": null` yields None, producing "" via `or ""` -
                # byte-identical to the old walk's `node.get("text") or ""`.
                parts.append(str(typed.text or ""))
                for mark in (typed.marks if isinstance(typed.marks, list) else []):
                    if isinstance(mark, _MARK_LINK):
                        href = str(self._attr(mark, "href") or "")
                        if href:
                            links.append(href)
                            self._collect_link(href)
                    elif isinstance(mark, _MARK_CODE):
                        # Collector only: the rendered bytes are the text node's
                        # own, already appended above, unchanged.
                        self._collect_code_text(str(typed.text or ""))
            elif node_type == "inlineCard":
                typed = self._probe(node)
                if typed is None:
                    text, inner_links = self._inline_degrade(node)
                    parts.append(text)
                    links.extend(inner_links)
                    continue
                url = str(self._attr(typed, "url") or "")
                if url:
                    parts.append(url)
                    links.append(url)
                    self._collect_link(url)
            elif node_type == "mention":
                # The typed access is what the ladder
                # consumes. Count-free probe (ruling 18); the mention still
                # emits NOTHING to the rendered text, exactly as the degrade
                # did, so the bytes cannot move.
                typed = self._probe_quiet(node)
                mention_text = str(self._attr(typed, "text") or "") if typed else ""
                token = mention_text.lstrip("@").strip().lower()
                if token:
                    self.service_candidates.append(ServiceCandidate(name=token, position="mention")
                    )
            elif node_type == "hardBreak":
                parts.append("\n")
            elif node_type in ("media", "mediaSingle", "mediaGroup"):
                self._collect_media(node)
            elif node.get("content"):
                text, inner_links = self._inline(node.get("content") or [])
                parts.append(text)
                links.extend(inner_links)
            elif node.get("text"):
                parts.append(str(node["text"]))
            # A typed-but-unrenderable inline node (a contentless mention,
            # emoji, date...) emits nothing, exactly as the dict walk's
            # unknown fallback emitted nothing - it is just no longer counted
            # (the census owns counting).
        return "".join(parts), links

    def _inline_degrade(self, node: Mapping[str, Any]) -> Tuple[str, List[str]]:
        """The inline shape of the degrade: content, else text, else nothing."""
        content = node.get("content")
        # Guard: content is structurally a list; a truthy scalar bypasses `or []`
        # and raises TypeError in _inline's for-loop. isinstance ensures only a
        # real list is treated as content; a scalar falls through to the text check.
        if isinstance(content, list) and content:
            return self._inline(content)
        if node.get("text"):
            return str(node["text"]), []
        return "", []

    def _list_lines(self, items: Any, indent: int = 0
    ) -> Tuple[List[str], List[str]]:
        # Guard: items is always a list from valid ADF, but a degenerate nested
        # sublist may pass child.get("content") or [] where content is a scalar.
        # A truthy scalar bypasses `or []` and then `for item in scalar` raises
        # TypeError. Treat any non-list as empty.
        if not isinstance(items, list):
            return [], []
        lines: List[str] = []
        links: List[str] = []
        for item in items:
            # Guard: non-Mapping items (scalars) cannot be .get()-ed.
            if not isinstance(item, Mapping):
                continue
            item_content = item.get("content")
            # Guard: item content is structurally a list; a truthy scalar bypasses
            # `or []` and raises TypeError in `for child in scalar`.
            if not isinstance(item_content, list):
                continue
            for child in item_content:
                # Guard: non-Mapping children (scalars) cannot be .get()-ed.
                if not isinstance(child, Mapping):
                    continue
                child_type = str(child.get("type") or "")
                if child_type in ("bulletList", "orderedList"):
                    # child.get("content") or [] still safe: _list_lines now
                    # guards its `items` argument at entry.
                    nested, nested_links = self._list_lines(child.get("content") or [],
                        indent + 1,
                    )
                    lines.extend(nested)
                    links.extend(nested_links)
                else:
                    # _inline now guards its nodes argument; passing a scalar
                    # child content is safe, but prefer explicit guard here too
                    # so the invariant is visible at the call site.
                    text, item_links = self._inline(child.get("content") or [])
                    if text.strip():
                        lines.append(f"{'  ' * indent}- {text}")
                    links.extend(item_links)
        return lines, links

    def _table(self, rows: List[Mapping[str, Any]]) -> Block:
        """Whole, as one markdown table: a table half-embedded is worse than a
        long chunk."""
        rendered: List[str] = []
        links: List[str] = []
        for index, row in enumerate(rows):
            # Guard: a degenerate table may have non-Mapping rows (scalars,
            # lists). row.get on a non-Mapping raises AttributeError; skip
            # rather than crash - the degrade for a bad row is an empty row.
            if not isinstance(row, Mapping):
                continue
            cells: List[str] = []
            header = False
            row_content = row.get("content")
            # Guard: row content is structurally a list; a truthy scalar bypasses
            # `or []` and raises TypeError in `for cell in scalar`.
            if not isinstance(row_content, list):
                row_content = []
            for cell in row_content:
                # Guard: non-Mapping cells cannot be .get()-ed.
                if not isinstance(cell, Mapping):
                    continue
                if str(cell.get("type")) == "tableHeader":
                    header = True
                text, cell_links = self._inline_of_blocks(cell.get("content") or [])
                cells.append(text)
                links.extend(cell_links)
            rendered.append("| " + " | ".join(cells) + " |")
            if index == 0 and header:
                rendered.append("|" + "|".join(" --- " for _ in cells) + "|")
        return Block(kind="table", level=None, text="\n".join(rendered), links=links)

    def _inline_of_blocks(self, nodes: List[Mapping[str, Any]]) -> Tuple[str, List[str]]:
        """A cell's blocks flattened to one line."""
        blocks = self._blocks(nodes)
        text = " ".join(block.text for block in blocks if block.text)
        links = [href for block in blocks for href in block.links]
        return text, links

    # --- collectors ---------------------------------------------------------

    def _collect_link(self, href: str) -> None:
        matched = _PAGE_ID_IN_HREF.search(href)
        self.references.append(Reference(href=href,
            page_id=matched.group(1) if matched else None,
        ))
        key = jira_key_of(href)
        if key:
            self.jira_keys.append(key)
        if matched:
            # A page link is a page reference, not a service-host
            # hint. Emitting url_host here is what re-admitted the wiki's own
            # host as an external drop through the linker's union (3 of the
            # committed 5) - the fix is at the source, so the union needs no
            # special case.
            return
        host = host_candidate_of(href)
        if host:
            # An unresolved url_host is an external-dropped link at link time,
            # never rung-4 input - the position is what says so.
            self.service_candidates.append(ServiceCandidate(name=host, position="url_host")
            )

    def _collect_media(self, node: Mapping[str, Any]) -> None:
        if str(node.get("type")) in ("mediaSingle", "mediaGroup"):
            content = node.get("content")
            # Guard: content is structurally a list; a scalar bypasses `or []`
            # and raises TypeError in iteration. Non-Mapping children would
            # raise AttributeError in the recursive call's node.get("type").
            if isinstance(content, list):
                for child in content:
                    if isinstance(child, Mapping):
                        self._collect_media(child)
            return
        raw_attrs = node.get("attrs")
        # Guard: attrs is structurally a mapping, but a degenerate media node
        # may supply a scalar. A truthy scalar bypasses `or {}` and then
        # attrs.get raises AttributeError; isinstance ensures safe .get calls.
        attrs: Mapping[str, Any] = raw_attrs if isinstance(raw_attrs, Mapping) else {}
        self.attachments.append(AttachmentRef(name=str(attrs.get("alt") or attrs.get("id") or ""),
            type=str(attrs.get("type") or ""),
            url=str(attrs.get("url") or ""),
        ))

    def _collect_code_text(self, text: str) -> None:
        """References out of code-marked content: the candidate ruling's
        positions. One whole identifier-shaped token is a service candidate;
        any code-marked text is scanned for endpoint and symbol refs."""
        token = text.strip()
        if is_identifier_shaped(token):
            self.service_candidates.append(ServiceCandidate(name=token.lower(), position="code_mark")
            )
        self.endpoint_refs.extend(endpoint_refs_in(text))
        self.symbol_refs.extend(symbol_refs_in(text))
