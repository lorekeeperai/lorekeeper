"""Structured values read by a grammar, and their canonical text.

HCL (tree-sitter-hcl) and JSON (tree-sitter-json) values are evaluated here to plain
Python - ``str``, ``bool``, ``None``, ``Number`` (the source text, so ``1.50`` stays
``1.50``), ``list``, ``dict`` - when, and only when, they are literal. Anything that
references something (``var.x``, ``"${...}"``, a function call, a ``for``) raises
``NotLiteral``: a value the plan has to evaluate is not one this tier may write
down. ``render`` gives a collection the canonical HCL-ish text ``raw`` stores.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from typing import Any

import tree_sitter_hcl
import tree_sitter_json
from tree_sitter import Language, Node, Parser


class NotLiteral(Exception):
    """The expression references something; only the plan can evaluate it."""


class Number(str):
    """A numeric literal, kept as written."""


class Redacted:
    """A collection member withheld by the secret rule; renders as ``<denied>``."""

    def __repr__(self) -> str:
        return "<denied>"


REDACTED = Redacted()


def redact(value: Any, is_secret: Callable[[str], bool]) -> tuple[Any, bool]:
    """``value`` with every member under a secret-shaped key replaced by ``REDACTED``.

    Recursive through maps and lists: a key rule that only sees the row's own key
    (``var.db``) cannot see ``password`` one level down, and ``raw`` renders the
    whole collection.
    """
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        changed = False
        for key, inner in value.items():
            if is_secret(key):
                out[key], changed = REDACTED, True
            else:
                out[key], inner_changed = redact(inner, is_secret)
                changed = changed or inner_changed
        return out, changed
    if isinstance(value, list):
        items = [redact(inner, is_secret) for inner in value]
        return [item for item, _ in items], any(flag for _, flag in items)
    return value, False


_PARSERS: dict[str, Parser] = {}


def _parser(kind: str) -> Parser:
    # Built once per process and reused, like the Terraform tier's own parser; the
    # grammar is imported here rather than through terraform.py so the two walks
    # stay independent.
    if kind not in _PARSERS:
        grammar = tree_sitter_hcl.language() if kind == "hcl" else tree_sitter_json.language()
        _PARSERS[kind] = Parser(Language(grammar))
    return _PARSERS[kind]


def parse(kind: str, data: bytes) -> Node:
    """The root node; raises ``ValueError`` on a syntax error anywhere in the file."""
    root = _parser(kind).parse(data).root_node
    if root.has_error:
        raise ValueError(f"{kind} syntax error")
    return root


def text(node: Node) -> str:
    return (node.text or b"").decode("utf-8", "replace")


def line_of(node: Node) -> int:
    return int(node.start_point[0]) + 1


def _string(node: Node) -> str:
    try:
        decoded = json.loads(text(node))
    except ValueError:
        decoded = text(node)[1:-1]
    return decoded if isinstance(decoded, str) else text(node)


def _named(node: Node) -> list[Node]:
    return [child for child in node.children if child.is_named]


def hcl_value(node: Node) -> Any:
    """The literal value of an HCL expression node; raises ``NotLiteral``."""
    kind = node.type
    if kind in ("expression", "literal_value", "collection_value"):
        children = _named(node)
        if len(children) != 1:
            raise NotLiteral(kind)
        return hcl_value(children[0])
    if kind == "string_lit":
        return _string(node)
    if kind == "numeric_lit":
        return Number(text(node))
    if kind == "bool_lit":
        return text(node) == "true"
    if kind == "null_lit":
        return None
    if kind == "tuple":
        return [hcl_value(child) for child in _named(node) if child.type == "expression"]
    if kind == "object":
        out: dict[str, Any] = {}
        for elem in (c for c in _named(node) if c.type == "object_elem"):
            exprs = [c for c in _named(elem) if c.type == "expression"]
            if len(exprs) != 2:
                raise NotLiteral("object_elem")
            out[_object_key(exprs[0])] = hcl_value(exprs[1])
        return out
    if kind == "operation":
        unary = _named(node)[0] if _named(node) else None
        if unary is not None and unary.type == "unary_operation" and text(unary).startswith("-"):
            operand = hcl_value(_named(unary)[0])
            if isinstance(operand, Number):
                return Number("-" + operand)
        raise NotLiteral(kind)
    if kind == "template_expr":
        heredoc = _named(node)[0] if _named(node) else None
        if heredoc is not None and heredoc.type == "heredoc_template":
            parts = [
                c for c in _named(heredoc) if c.type not in ("heredoc_start", "heredoc_identifier")
            ]
            if all(part.type == "template_literal" for part in parts):
                return "".join(text(part) for part in parts)
        raise NotLiteral(kind)
    raise NotLiteral(kind)


def literal_expression(source: str) -> Any:
    """``source`` read as one HCL expression's literal value (JSON is valid HCL here).

    Raises ``ValueError`` when it does not parse and ``NotLiteral`` when it
    references something.
    """
    root = parse("hcl", b"x = " + source.encode("utf-8"))
    body = next((c for c in root.children if c.type == "body"), None)
    attributes = list(hcl_attributes(body))
    if len(attributes) != 1:
        raise ValueError("not one expression")
    return hcl_value(attributes[0][2])


def _object_key(expr: Node) -> str:
    """An object key: a bare identifier is its own name, a string its value."""
    children = _named(expr)
    if len(children) == 1 and children[0].type == "variable_expr":
        return text(children[0])
    value = hcl_value(expr)
    if not isinstance(value, str):
        raise NotLiteral("object key")
    return value


def hcl_attributes(body: Node | None) -> Iterator[tuple[str, Node, Node]]:
    """``(name, attribute node, expression node)`` for each attribute of a body."""
    if body is None:
        return
    for child in body.children:
        if child.type != "attribute":
            continue
        ident = next((c for c in child.children if c.type == "identifier"), None)
        expr = next((c for c in child.children if c.type == "expression"), None)
        if ident is not None and expr is not None:
            yield text(ident), child, expr


def hcl_blocks(body: Node | None) -> Iterator[tuple[str, list[str], Node, Node | None]]:
    """``(type, labels, block node, body)`` for each block of a body."""
    if body is None:
        return
    for child in body.children:
        if child.type != "block":
            continue
        named = _named(child)
        if not named or named[0].type != "identifier":
            continue
        labels = [
            _string(n) if n.type == "string_lit" else text(n)
            for n in named[1:]
            if n.type in ("string_lit", "identifier")
        ]
        inner = next((c for c in named if c.type == "body"), None)
        yield text(named[0]), labels, child, inner


def json_value(node: Node) -> Any:
    """A tree-sitter-json value node as Python (every JSON value is literal)."""
    kind = node.type
    if kind == "string":
        return _string(node)
    if kind == "number":
        return Number(text(node))
    if kind in ("true", "false"):
        return kind == "true"
    if kind == "null":
        return None
    if kind == "array":
        return [json_value(child) for child in _named(node) if child.type != "comment"]
    if kind == "object":
        return {key: json_value(value) for key, _, value in json_pairs(node)}
    raise NotLiteral(kind)


def json_pairs(obj: Node) -> Iterator[tuple[str, Node, Node]]:
    """``(key, pair node, value node)`` for each pair of a JSON object, in order."""
    for pair in obj.children:
        if pair.type != "pair":
            continue
        key = pair.child_by_field_name("key")
        value = pair.child_by_field_name("value")
        if key is not None and value is not None:
            yield _string(key), pair, value


def json_root_object(root: Node) -> Node | None:
    """The document's top-level object, or None when the document is not one."""
    return next((child for child in root.children if child.type == "object"), None)


def json_leaves(node: Node, prefix: str = "") -> Iterator[tuple[str, int, Any]]:
    """``(dotted path, line, scalar)`` for every non-null scalar under a JSON value."""
    if node.type == "object":
        for key, pair, value in json_pairs(node):
            path = f"{prefix}.{key}" if prefix else key
            if value.type in ("object", "array"):
                yield from json_leaves(value, path)
            else:
                scalar = json_value(value)
                if scalar is not None:
                    yield path, line_of(pair), scalar
    elif node.type == "array":
        for index, item in enumerate(c for c in _named(node) if c.type != "comment"):
            path = f"{prefix}[{index}]"
            if item.type in ("object", "array"):
                yield from json_leaves(item, path)
            else:
                scalar = json_value(item)
                if scalar is not None:
                    yield path, line_of(item), scalar


def _is_identifier(key: str) -> bool:
    return (
        bool(key)
        and (key[0].isalpha() or key[0] == "_")
        and all(ch.isalnum() or ch in "_-" for ch in key)
    )


def render(value: Any) -> str:
    """Canonical text: a scalar as its own text, a collection in HCL-ish syntax."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, Number):
        return str(value)
    if isinstance(value, str):
        return value
    return _render_nested(value)


def _render_nested(value: Any) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_render_nested(v) for v in value) + "]"
    if isinstance(value, dict):
        pairs = (
            f"{k if _is_identifier(k) else json.dumps(k)} = {_render_nested(v)}"
            for k, v in value.items()
        )
        return "{" + ", ".join(pairs) + "}"
    if isinstance(value, Redacted):
        return "<denied>"
    if isinstance(value, str) and not isinstance(value, Number):
        return json.dumps(value)
    return render(value)


def is_collection(value: Any) -> bool:
    return isinstance(value, (list, dict))
