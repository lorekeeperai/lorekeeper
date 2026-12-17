"""YAML as nodes, for readers that must say which line a value is on.

``yaml.safe_load_all`` is two stages - compose a node graph with the safe loader,
then construct Python objects from it - and only the first knows where a value was
written. The readers stop after the first stage (``compose_all`` with the same
``SafeLoader``, so nothing beyond YAML's core schema is ever instantiated) and read
scalars as the text the file holds, which is also what ``raw`` means.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

_NULL = "tag:yaml.org,2002:null"
_MERGE = "<<"


def documents(text: str) -> list[Node]:
    """Every document of a YAML stream, as nodes; raises ``yaml.YAMLError``."""
    return [node for node in yaml.compose_all(text, Loader=yaml.SafeLoader) if node is not None]


def line_of(node: Node) -> int:
    """1-based line the node starts on."""
    return int(node.start_mark.line) + 1


def scalar(node: Node | None) -> str | None:
    """A scalar's text, or None for a null, a missing node or a collection."""
    if not isinstance(node, ScalarNode) or node.tag == _NULL:
        return None
    return str(node.value)


def get(node: Node | None, *path: str) -> Node | None:
    """The value node at ``path`` through nested mappings, or None."""
    current = node
    for key in path:
        if not isinstance(current, MappingNode):
            return None
        current = next(
            (v for k, v in current.value if isinstance(k, ScalarNode) and k.value == key), None
        )
    return current


def items(node: Node | None) -> Iterator[tuple[str, ScalarNode, Node]]:
    """``(key text, key node, value node)`` for a mapping's scalar keys, in order."""
    if isinstance(node, MappingNode):
        for key, value in node.value:
            if isinstance(key, ScalarNode):
                yield str(key.value), key, value


def sequence(node: Node | None) -> list[Node]:
    """A sequence's items; empty for anything else."""
    return list(node.value) if isinstance(node, SequenceNode) else []


def leaves(node: Node, prefix: str = "", line: int = 0) -> Iterator[tuple[str, int, str]]:
    """``(dotted path, line, scalar text)`` for every non-null scalar under ``node``.

    Mapping keys join with ``.``, sequence items index as ``[i]`` (Spring's and
    Helm's own spelling), a ``<<`` merge key folds its mapping into the parent, and
    the line is the line the KEY is written on - where a reader looks for it.
    """
    if isinstance(node, MappingNode):
        for key, key_node, value in items(node):
            if key == _MERGE:
                merged = value.value if isinstance(value, SequenceNode) else [value]
                for each in merged:
                    yield from leaves(each, prefix, line_of(key_node))
                continue
            path = f"{prefix}.{key}" if prefix else key
            yield from leaves(value, path, line_of(key_node))
    elif isinstance(node, SequenceNode):
        for index, item in enumerate(node.value):
            yield from leaves(item, f"{prefix}[{index}]", line_of(item))
    else:
        text = scalar(node)
        if text is not None and prefix:
            yield prefix, line or line_of(node), text


def plain(node: Node | None) -> Any:
    """``node`` as plain Python - dicts, lists, scalar text - keyed as ``leaves`` keys it.

    For the tree-shaped checks (``base.secret_payload_paths``) that must see a
    mapping's siblings, which a stream of leaves cannot. A ``<<`` merge folds into
    its mapping as in ``leaves``, explicit keys winning.
    """
    if isinstance(node, MappingNode):
        merged: dict[str, Any] = {}
        explicit: dict[str, Any] = {}
        for key, _, value in items(node):
            if key == _MERGE:
                for each in value.value if isinstance(value, SequenceNode) else [value]:
                    inner = plain(each)
                    if isinstance(inner, dict):
                        merged.update(inner)
            else:
                explicit[key] = plain(value)
        return {**merged, **explicit}
    if isinstance(node, SequenceNode):
        return [plain(item) for item in node.value]
    return scalar(node)


def owner_of(document: Node) -> str | None:
    """The reader whose SHAPE a YAML document is, or None for plain configuration.

    One predicate, used by the readers that own a shape and by the generic
    flattener that must leave those documents alone - a Kubernetes ``Secret`` under
    ``config/`` was denied by ``k8s-manifest`` and stored in clear by
    ``yaml-config`` while each reader decided ownership for itself.

    * ``k8s-manifest`` - a document carrying ``apiVersion`` and ``kind``;
    * ``compose`` - a top-level ``services`` mapping.
    """
    if scalar(get(document, "apiVersion")) is not None and scalar(get(document, "kind")):
        return "k8s-manifest"
    if isinstance(get(document, "services"), MappingNode):
        return "compose"
    return None
