"""Configuration written as code: Python settings modules, PHP config arrays.

Read off the tree-sitter grammar the language tier already depends on, and only
the shapes a settings file is written in: a module-level ``NAME = <literal>`` in
Python, a top-level ``return [ 'k' => ... ]`` in a Laravel-style ``config/*.php``,
nested dicts / arrays as dotted keys. A hole here is a **call** - ``os.getenv("X",
"fb")``, ``os.environ["X"]``, django-environ's ``env("X", default=...)``, PHP's
``env('X', 'fb')`` - recognised by its shape; anything else (a computed value, a
function of something) is skipped, because evaluating code is not reading
configuration.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import PurePosixPath

import tree_sitter_php
import tree_sitter_python
from tree_sitter import Language, Node, Parser

from lorekeeper.ingestion.configuration.base import (ConfigurationReader,
    register_configuration_reader,
)
from lorekeeper.models.schema import ConfigRow

#: ``(raw, literal, placeholder, fallback)`` - one value as a row will carry it.
Value = tuple[str, str | None, str | None, str | None]


def _text(node: Node) -> str:
    return (node.text or b"").decode("utf-8", "replace")


def _named(node: Node) -> list[Node]:
    return [child for child in node.children if child.is_named]


def _line(node: Node) -> int:
    return int(node.start_point[0]) + 1


# --- Python ----------------------------------------------------------------------

_PY_LITERALS = frozenset({"string", "concatenated_string", "integer", "float", "true", "false"})
#: Callees that read one environment variable: ``(name argument, fallback argument)``.
_PY_ENV_CALLS = frozenset({"os.environ.get", "os.getenv", "environ.get", "getenv", "env"})


def _py_literal(node: Node) -> str | None:
    """A literal's value as text; None for anything that is not a literal."""
    if node.type not in _PY_LITERALS:
        return None
    if any(child.type == "interpolation" for child in node.children):
        return None  # an f-string is computed
    try:
        value = ast.literal_eval(_text(node))
    except (ValueError, SyntaxError):
        return None
    return value if isinstance(value, str) else str(value)


def _py_env(node: Node) -> tuple[str, str | None] | None:
    """``(variable, fallback)`` when ``node`` reads one environment variable."""
    if node.type == "subscript":
        value = node.child_by_field_name("value")
        index = node.child_by_field_name("subscript")
        if value is not None and _text(value) in ("os.environ", "environ") and index is not None:
            name = _py_literal(index)
            return (name, None) if name else None
        return None
    if node.type != "call":
        return None
    function = node.child_by_field_name("function")
    arguments = node.child_by_field_name("arguments")
    if function is None or arguments is None:
        return None
    callee = _text(function)
    # django-environ's typed readers: env.str("X"), env.int("X", default=...).
    if callee not in _PY_ENV_CALLS and not callee.startswith("env."):
        return None
    positional = [a for a in _named(arguments) if a.type != "keyword_argument"]
    keywords: dict[str, Node] = {}
    for argument in _named(arguments):
        keyword = argument.child_by_field_name("name")
        value = argument.child_by_field_name("value")
        if argument.type == "keyword_argument" and keyword is not None and value is not None:
            keywords[_text(keyword)] = value
    if not positional:
        return None
    name = _py_literal(positional[0])
    if not name:
        return None
    default = positional[1] if len(positional) > 1 else keywords.get("default")
    return name, (_py_literal(default) if default is not None else None)


def _py_values(node: Node, key: str) -> Iterator[tuple[str, int, Value]]:
    if node.type == "dictionary":
        for pair in (c for c in _named(node) if c.type == "pair"):
            k, v = pair.child_by_field_name("key"), pair.child_by_field_name("value")
            name = _py_literal(k) if k is not None else None
            if name is not None and v is not None:
                yield from _py_values(v, f"{key}.{name}")
        return
    literal = _py_literal(node)
    if literal is not None:
        yield key, _line(node), (literal, literal, None, None)
        return
    env = _py_env(node)
    if env is not None:
        yield key, _line(node), (_text(node), None, env[0], env[1])


_PY_PARSER: Parser | None = None
_PHP_PARSER: Parser | None = None


def _python() -> Parser:
    global _PY_PARSER
    if _PY_PARSER is None:
        _PY_PARSER = Parser(Language(tree_sitter_python.language()))
    return _PY_PARSER


def _php() -> Parser:
    global _PHP_PARSER
    if _PHP_PARSER is None:
        _PHP_PARSER = Parser(Language(tree_sitter_php.language_php()))
    return _PHP_PARSER


class _CodeReader(ConfigurationReader):
    def _rows(self, rel_path: str, values: Iterator[tuple[str, int, Value]]) -> list[ConfigRow]:
        rows: list[ConfigRow] = []
        for key, line, (raw, literal, variable, fallback) in values:
            rows.append(
                self.row(
                    key=key,
                    raw=raw,
                    file=rel_path,
                    line=line,
                    literal=literal,
                    literal_ok=literal is not None,
                    placeholders=[variable] if variable else None,
                    fallbacks={variable: fallback} if variable and fallback is not None else None,
                )
            )
        return rows


@register_configuration_reader
class PythonSettingsReader(_CodeReader):
    """``settings.py``, ``settings/*.py``, and ``config.py`` at a package root."""

    name = "python-settings"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        path = PurePosixPath(rel_path)
        if path.name == "settings.py" or (path.suffix == ".py" and path.parent.name == "settings"):
            return True
        if path.name != "config.py":
            return False
        package = (path.parent / "__init__.py").as_posix().removeprefix("./")
        return package in tree

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        root = _python().parse(data).root_node

        def module_level() -> Iterator[tuple[str, int, Value]]:
            for statement in root.children:
                if statement.type != "expression_statement":
                    continue
                for assignment in (c for c in statement.children if c.type == "assignment"):
                    left = assignment.child_by_field_name("left")
                    right = assignment.child_by_field_name("right")
                    if left is not None and right is not None and left.type == "identifier":
                        yield from _py_values(right, _text(left))

        return self._rows(rel_path, module_level())


# --- PHP -------------------------------------------------------------------------


def _php_literal(node: Node) -> str | None:
    if node.type == "string":
        content = "".join(_text(c) for c in node.children if c.type == "string_content")
        # A single-quoted PHP string has two escapes, \' and \\.
        return content.replace("\\'", "'").replace("\\\\", "\\")
    if node.type == "encapsed_string":
        if any(
            c.is_named and c.type not in ("string_content", "escape_sequence")
            for c in node.children
        ):
            return None  # interpolates a variable
        return "".join(_text(c) for c in node.children if c.type == "string_content")
    if node.type in ("integer", "float"):
        return _text(node)
    if node.type == "boolean":
        return _text(node).lower()
    return None


def _php_env(node: Node) -> tuple[str, str | None] | None:
    if node.type != "function_call_expression":
        return None
    function = node.child_by_field_name("function")
    arguments = node.child_by_field_name("arguments")
    if function is None or arguments is None or _text(function) not in ("env", "getenv"):
        return None
    args = [
        next((c for c in _named(a) if c.type != "name"), None)
        for a in _named(arguments)
        if a.type == "argument"
    ]
    if not args or args[0] is None:
        return None
    name = _php_literal(args[0])
    if not name:
        return None
    fallback = _php_literal(args[1]) if len(args) > 1 and args[1] is not None else None
    return name, fallback


def _php_values(node: Node, key: str) -> Iterator[tuple[str, int, Value]]:
    if node.type == "array_creation_expression":
        position = 0
        for element in (c for c in _named(node) if c.type == "array_element_initializer"):
            parts = _named(element)
            if len(parts) == 2:
                name = _php_literal(parts[0])
                value = parts[1]
            elif len(parts) == 1:
                name, value = str(position), parts[0]
                position += 1
            else:
                continue
            if name is not None:
                yield from _php_values(value, f"{key}.{name}" if key else name)
        return
    literal = _php_literal(node)
    if literal is not None:
        yield key, _line(node), (literal, literal, None, None)
        return
    env = _php_env(node)
    if env is not None:
        yield key, _line(node), (_text(node), None, env[0], env[1])


@register_configuration_reader
class PhpConfigReader(_CodeReader):
    """``config/*.php`` returning an array: keys as Laravel's ``config()`` names them."""

    name = "php-config"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        path = PurePosixPath(rel_path)
        return path.suffix == ".php" and path.parent.name == "config"

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        root = _php().parse(data).root_node
        # `config('database.connections.mysql.host')` addresses the file stem first.
        stem = PurePosixPath(rel_path).stem

        def returned() -> Iterator[tuple[str, int, Value]]:
            for statement in root.children:
                if statement.type == "return_statement":
                    for value in _named(statement):
                        yield from _php_values(value, stem)

        return self._rows(rel_path, returned())
