"""Spring Boot configuration: ``application*`` and ``bootstrap*`` YAML and properties.

Where Spring looks is part of the format: a file under ``src/test/resources``
configures a test, and an ``application.yml`` under ``docs/`` configures nothing,
so neither is read. Precedence is Spring's own layering, flattened to two ranks -
the base file 0, a profile's file or document 1 *with the profile named*: which
profiles a deployment activates is not in the repository, so a profile value is an
alternative beside the base value, never its replacement (D5).
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import ClassVar

from lorekeeper.ingestion.configuration import _yaml
from lorekeeper.ingestion.configuration.base import (ConfigurationReader,
    HoleStyle,
    in_secret_payload,
    register_configuration_reader,
    secret_payload_paths,
)
from lorekeeper.models.schema import ConfigRow

_STEMS = ("application", "bootstrap")
#: Directories Spring reads its config from, as path suffixes.
_LOCATIONS = ("src/main/resources", "src/main/resources/config", "config")


def spring_file(rel_path: str, suffixes: tuple[str, ...]) -> tuple[str, str | None] | None:
    """``(stem, profile or None)`` when ``rel_path`` is a Spring config file, else None."""
    path = PurePosixPath(rel_path)
    if path.suffix not in suffixes:
        return None
    parent = path.parent.as_posix()
    if parent != "." and not any(parent == loc or parent.endswith("/" + loc) for loc in _LOCATIONS):
        return None
    stem = path.stem
    for base in _STEMS:
        if stem == base:
            return base, None
        if stem.startswith(base + "-") and len(stem) > len(base) + 1:
            return base, stem[len(base) + 1 :]
    return None


@register_configuration_reader
class SpringYamlReader(ConfigurationReader):
    """``application*.yml`` / ``bootstrap*.yml``: dotted keys, ``${X:fallback}`` holes."""

    name = "spring-yaml"
    hole_style: ClassVar[HoleStyle] = "spring"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        return spring_file(rel_path, (".yml", ".yaml")) is not None

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        spring = spring_file(rel_path, (".yml", ".yaml"))
        file_profile = spring[1] if spring else None
        rows: list[ConfigRow] = []
        for document in _yaml.documents(self.text(data)):
            # A `---` document scoped to a profile (Boot 2.4+ `on-profile`, and the
            # older `spring.profiles`) is that profile's alternative, like a file.
            scoped = _yaml.scalar(
                _yaml.get(document, "spring", "config", "activate", "on-profile")
            ) or _yaml.scalar(_yaml.get(document, "spring", "profiles"))
            profile = scoped or file_profile
            payload = secret_payload_paths(_yaml.plain(document))
            for key, line, value in _yaml.leaves(document):
                rows.append(
                    self.row(
                        key=key,
                        raw=value,
                        file=rel_path,
                        line=line,
                        precedence=1 if profile else 0,
                        profile=profile,
                        denied=in_secret_payload(key, payload),
                    )
                )
        return rows


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """``(first line number, joined text)`` per properties entry, comments dropped.

    A line ending in an odd number of backslashes continues on the next, whose
    leading whitespace is not part of the value (``java.util.Properties``).
    """
    out: list[tuple[int, str]] = []
    pending: tuple[int, str] | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        if pending is None:
            stripped = line.lstrip()
            if not stripped or stripped[0] in "#!":
                continue
            start, body = number, stripped
        else:
            start, body = pending[0], pending[1] + line.lstrip()
        trailing = len(body) - len(body.rstrip("\\"))
        if trailing % 2:
            pending = (start, body[:-1])
            continue
        pending = None
        out.append((start, body))
    if pending is not None:
        out.append(pending)
    return out


_ESCAPES = {"t": "\t", "n": "\n", "r": "\r", "f": "\f"}


def _unescape(text: str) -> str:
    out: list[str] = []
    index = 0
    while index < len(text):
        ch = text[index]
        if ch == "\\" and index + 1 < len(text):
            nxt = text[index + 1]
            if nxt == "u" and index + 6 <= len(text):
                try:
                    out.append(chr(int(text[index + 2 : index + 6], 16)))
                    index += 6
                    continue
                except ValueError:
                    pass
            out.append(_ESCAPES.get(nxt, nxt))
            index += 2
            continue
        out.append(ch)
        index += 1
    return "".join(out)


def split_property(entry: str) -> tuple[str, str]:
    """``(key, value)`` of one logical properties line.

    The key ends at the first unescaped ``=``, ``:`` or whitespace; the separator
    is surrounding whitespace plus at most one ``=``/``:``.
    """
    index = 0
    while index < len(entry):
        ch = entry[index]
        if ch == "\\":
            index += 2
            continue
        if ch in "=: \t\f":
            break
        index += 1
    key = entry[:index]
    rest = entry[index:].lstrip(" \t\f")
    if rest[:1] in ("=", ":"):
        rest = rest[1:].lstrip(" \t\f")
    return _unescape(key), _unescape(rest)


@register_configuration_reader
class SpringPropertiesReader(ConfigurationReader):
    """``application*.properties`` / ``bootstrap*.properties``."""

    name = "spring-properties"
    hole_style: ClassVar[HoleStyle] = "spring"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        return spring_file(rel_path, (".properties",)) is not None

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        spring = spring_file(rel_path, (".properties",))
        profile = spring[1] if spring else None
        rows: list[ConfigRow] = []
        for line, entry in _logical_lines(self.text(data)):
            key, value = split_property(entry)
            if not key:
                self.skip()
                continue
            rows.append(
                self.row(
                    key=key,
                    raw=value,
                    file=rel_path,
                    line=line,
                    precedence=1 if profile else 0,
                    profile=profile,
                )
            )
        return rows
