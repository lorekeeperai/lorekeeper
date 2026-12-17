"""HOCON, minimally: ``application.conf`` / ``reference.conf`` (Ktor, Akka).

No dependency parses HOCON, and the format is large (object merging, includes,
self-references, multi-line arrays, triple-quoted strings). This is **not** a HOCON
parser: it reads the subset application configs are written in - nested ``{}``
blocks, ``key = value`` / ``key: value``, dotted keys, quoted and unquoted values,
``${X}`` / ``${?X}`` substitutions as holes, ``//`` and ``#`` comments - and
**counts** every line outside it (``unparsed["hocon"]``) instead of guessing. An
``include`` is ignored: what it pulls in is another file's rows.

HOCON's fallback idiom is two assignments, ``port = 8080`` then ``port = ${?PORT}``
(the environment wins when set); the second row records the first's literal as
``PORT``'s fallback, the same thing Spring writes as ``${PORT:8080}``.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import ClassVar

from lorekeeper.ingestion.configuration.base import (ConfigurationReader,
    HoleStyle,
    register_configuration_reader,
)
from lorekeeper.models.schema import ConfigRow

_NAMES = frozenset({"application.conf", "reference.conf"})


def _strip_comment(line: str) -> str:
    quote = False
    for index, ch in enumerate(line):
        if ch == '"':
            quote = not quote
        elif not quote and (ch == "#" or line.startswith("//", index)):
            return line[:index]
    return line


def _split_key(text: str) -> tuple[str, str]:
    """``(key, rest)``: a quoted key, or an unquoted run up to ``= : {`` or a space."""
    if text.startswith('"'):
        end = text.find('"', 1)
        if end < 0:
            return "", text
        return text[1:end], text[end + 1 :]
    for index, ch in enumerate(text):
        if ch in "=:{ \t":
            return text[:index], text[index:]
    return text, ""


def _value(text: str) -> str:
    """A value's text: quoted segments unquoted, substitutions kept as written."""
    out: list[str] = []
    index = 0
    while index < len(text):
        ch = text[index]
        if ch == '"':
            end = text.find('"', index + 1)
            end = len(text) if end < 0 else end
            out.append(text[index + 1 : end])
            index = end + 1
        elif text.startswith("${", index):
            end = text.find("}", index)
            end = len(text) - 1 if end < 0 else end
            out.append(text[index : end + 1])
            index = end + 1
        else:
            out.append(ch)
            index += 1
    return "".join(out).strip()


@register_configuration_reader
class HoconReader(ConfigurationReader):
    """``application.conf`` / ``reference.conf``."""

    name = "hocon"
    hole_style: ClassVar[HoleStyle] = "braced"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        return PurePosixPath(rel_path).name in _NAMES

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        rows: list[ConfigRow] = []
        stack: list[str] = []
        literals: dict[str, str] = {}
        in_array = False
        for number, raw in enumerate(self.text(data).splitlines(), start=1):
            line = _strip_comment(raw).strip().rstrip(",").strip()
            if in_array:
                in_array = "]" not in line
                continue
            if not line:
                continue
            if line == "}":
                if stack:
                    stack.pop()
                else:
                    self.skip()
                continue
            if line.startswith("include "):
                continue
            key, rest = _split_key(line)
            rest = rest.strip()
            if rest.startswith(("=", ":")):
                rest = rest[1:].strip()
            elif not rest.startswith("{"):
                self.skip()
                continue
            if not key:
                self.skip()
                continue
            if rest == "{":
                stack.append(key)
                continue
            if rest.startswith("{") or (rest.startswith("[") and "]" not in rest):
                # A one-line object or a multi-line array is outside the subset.
                in_array = rest.startswith("[")
                self.skip()
                continue
            full = ".".join([*stack, key])
            value = _value(rest)
            row = self._assignment(rel_path, number, full, value, literals.get(full))
            if row.literal is not None:
                literals[full] = row.literal
            rows.append(row)
        return rows

    def _assignment(
        self, rel_path: str, line: int, key: str, value: str, earlier: str | None
    ) -> ConfigRow:
        fallbacks: dict[str, str] = {}
        if earlier is not None and value.startswith("${?") and value.endswith("}"):
            fallbacks[value[3:-1].strip()] = earlier
        return self.row(key=key, raw=value, file=rel_path, line=line, fallbacks=fallbacks)
