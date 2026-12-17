"""``.env`` files: ``KEY=value`` as dotenv loaders and compose read them.

Keys are bare (``ORDER_MYSQL_HOST``), the name the process sees. ``.env`` is the
base (0); ``.env.<name>`` is the ``<name>`` alternative (1) - which one a
deployment loads is not in the repository. A committed template
(``.env.example``, ``.sample``, ``.template``, ``.dist``) counts its literals; its
stand-ins (empty, ``<user>``, ``changeme``) hold no literal.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import ClassVar

from lorekeeper.ingestion.configuration.base import (ConfigurationReader,
    HoleStyle,
    is_template_marker,
    register_configuration_reader,
)
from lorekeeper.models.schema import ConfigRow

_TEMPLATES = frozenset({"example", "sample", "template", "dist"})


def _profile(name: str) -> str | None:
    return name[len(".env.") :] if name.startswith(".env.") else None


def _is_key(key: str) -> bool:
    return bool(key) and not key[0].isdigit() and all(ch.isalnum() or ch in "_.-" for ch in key)


def _quote_end(text: str, quote: str, start: int) -> int:
    """The index of the quote closing ``text[0]``, scanning from ``start``.

    ``>= len(text)`` when it does not close; a ``\\`` escapes the next character
    inside double quotes. Resumable: scanning a longer ``text`` from the returned
    index continues where this scan stopped.
    """
    end = start
    while end < len(text):
        if text[end] == "\\" and quote == '"':
            end += 2
            continue
        if text[end] == quote:
            break
        end += 1
    return end


def parse_value(text: str) -> tuple[str, bool]:
    """``(value, expands)`` of the text after ``=``.

    Double quotes keep spaces and ``#`` and expand ``${X}``; single quotes are
    literal, as in the shell; an unquoted value ends at a `` #`` comment.
    """
    stripped = text.strip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = _quote_end(stripped, quote, 1)
        body = stripped[1:end]
        if quote == '"':
            body = body.replace('\\"', '"').replace("\\n", "\n")
        return body, quote == '"'
    comment = stripped.find(" #")
    if comment >= 0:
        stripped = stripped[:comment]
    return stripped.rstrip(), True


@register_configuration_reader
class DotenvReader(ConfigurationReader):
    """``.env`` and ``.env.*``."""

    name = "dotenv"
    hole_style: ClassVar[HoleStyle] = "shell"
    #: The line numbers the last ``read`` saw and did not take as a pair (a key the
    #: grammar refuses, a line with no ``=``) - what ``skip`` counts, by line.
    unread_lines: list[int]

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        name = PurePosixPath(rel_path).name
        return name == ".env" or name.startswith(".env.")

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        profile = _profile(PurePosixPath(rel_path).name)
        template = profile in _TEMPLATES
        rows: list[ConfigRow] = []
        self.unread_lines = []
        lines = self.text(data).splitlines()
        index = 0
        while index < len(lines):
            number, line = index + 1, lines[index]
            index += 1
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("export "):
                stripped = stripped[len("export ") :].lstrip()
            key, sep, rest = stripped.partition("=")
            key = key.strip()
            if not sep or not _is_key(key):
                self.skip()
                self.unread_lines.append(number)
                continue
            text = rest.lstrip()
            if text[:1] in ("'", '"'):
                # A quote that does not close on its line runs on to the line that
                # closes it (or to the end of the file): one value, newlines kept.
                quote = text[0]
                end = _quote_end(text, quote, 1)
                while end >= len(text) and index < len(lines):
                    text += "\n" + lines[index]
                    index += 1
                    end = _quote_end(text, quote, end)
                rest = text
            value, expands = parse_value(rest)
            rows.append(
                self.row(
                    key=key,
                    raw=value,
                    file=rel_path,
                    line=number,
                    precedence=1 if profile else 0,
                    profile=profile,
                    literal_ok=not (template and is_template_marker(value)),
                    holes=expands,
                )
            )
        return rows
