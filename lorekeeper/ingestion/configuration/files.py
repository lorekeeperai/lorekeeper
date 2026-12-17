"""JSON and TOML application config: ``config/*.json``, ``package.json``,
``composer.json``, ``pyproject.toml``, ``config/*.toml``.

A manifest is read only where it configures something: ``package.json``'s
``config`` object (npm exposes it to the process as ``npm_package_config_*``) and
its ``name``, ``composer.json``'s ``name`` and ``extra``, ``pyproject.toml``'s
``project.name`` and ``tool.*`` tables. Dependency lists and versions are not
configuration and would only be noise for the later units that search these rows.

JSON is walked with ``tree-sitter-json`` (a dependency) rather than
``json.loads``: the standard parser cannot say which line a value is on, and a
row without a line is provenance with a hole in it. TOML is parsed by ``tomllib``,
which has the same blind spot, so its lines come from a small locator over the
file's own table headers and assignments - nearest written ancestor wins.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, datetime, time
from pathlib import PurePosixPath
from typing import Any, ClassVar

import tomllib

from lorekeeper.ingestion.configuration import _values, _yaml
from lorekeeper.ingestion.configuration.base import (ConfigurationReader,
    HoleStyle,
    in_secret_payload,
    register_configuration_reader,
    secret_payload_paths,
)
from lorekeeper.ingestion.configuration.containers import ComposeReader, HelmValuesReader
from lorekeeper.models.schema import ConfigRow

#: ``(file name, key prefix, top-level keys read)``; None reads every key.
_MANIFESTS: dict[str, tuple[str, tuple[str, ...] | None]] = {
    "package.json": ("package", ("name", "config")),
    "composer.json": ("composer", ("name", "extra")),
}


@register_configuration_reader
class JsonConfigReader(ConfigurationReader):
    """``config/*.json`` flattened; ``package.json`` / ``composer.json`` selectively."""

    name = "json-config"
    #: A ``${X}`` written into a JSON value is a template its loader expands.
    hole_style: ClassVar[HoleStyle] = "braced"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        path = PurePosixPath(rel_path)
        return path.name in _MANIFESTS or (path.suffix == ".json" and path.parent.name == "config")

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        obj = _values.json_root_object(_values.parse("json", data))
        if obj is None:
            return []
        name = PurePosixPath(rel_path).name
        prefix, wanted = _MANIFESTS.get(name, ("", None))
        # Decided over the whole document, so a Secret under `items[N]` of a
        # `kind: List` (`kubectl get -o json`) is seen as one.
        payload = secret_payload_paths(_values.json_value(obj), prefix)
        rows: list[ConfigRow] = []
        for key, pair, value in _values.json_pairs(obj):
            if wanted is not None and key not in wanted:
                continue
            path = f"{prefix}.{key}" if prefix else key
            if value.type in ("object", "array"):
                leaves = list(_values.json_leaves(value, path))
            else:
                scalar = _values.json_value(value)
                leaves = [] if scalar is None else [(path, _values.line_of(pair), scalar)]
            for leaf, line, scalar in leaves:
                rows.append(
                    self.row(
                        key=leaf,
                        raw=_values.render(scalar),
                        file=rel_path,
                        line=line,
                        denied=in_secret_payload(leaf, payload),
                    )
                )
        return rows


def _toml_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    return str(value)


def _toml_leaves(value: Any, prefix: str) -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, inner in value.items():
            yield from _toml_leaves(inner, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(value, list):
        for index, inner in enumerate(value):
            yield from _toml_leaves(inner, f"{prefix}[{index}]")
    else:
        yield prefix, value


def _toml_key_parts(text: str) -> list[str]:
    """``a."b.c".d`` -> ``["a", "b.c", "d"]``."""
    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    for ch in text.strip():
        if quote:
            if ch == quote:
                quote = None
            else:
                current.append(ch)
        elif ch in ("'", '"'):
            quote = ch
        elif ch == ".":
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    parts.append("".join(current).strip())
    return [part for part in parts if part]


def _toml_lines(text: str) -> dict[str, int]:
    """Dotted key -> the line it is written on: table headers and assignments."""
    lines: dict[str, int] = {}
    table: list[str] = []
    arrays: dict[str, int] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[["):
            name = ".".join(_toml_key_parts(line[2:].split("]]")[0]))
            index = arrays.get(name, -1) + 1
            arrays[name] = index
            table = [f"{name}[{index}]"]
            lines.setdefault(table[0], number)
            continue
        if line.startswith("["):
            table = [".".join(_toml_key_parts(line[1:].split("]")[0]))]
            lines.setdefault(table[0], number)
            continue
        key, sep, _ = line.partition("=")
        if sep:
            full = ".".join([*table, *_toml_key_parts(key)])
            lines.setdefault(full, number)
    return lines


def _line_for(key: str, lines: dict[str, int]) -> int:
    candidate = key
    while candidate:
        if candidate in lines:
            return lines[candidate]
        cut = max(candidate.rfind("."), candidate.rfind("["))
        candidate = candidate[:cut] if cut > 0 else ""
    return 1


@register_configuration_reader
class TomlConfigReader(ConfigurationReader):
    """``pyproject.toml`` (``project.name``, ``tool.*``) and ``config/*.toml``."""

    name = "toml-config"
    hole_style: ClassVar[HoleStyle] = "braced"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        path = PurePosixPath(rel_path)
        return path.name == "pyproject.toml" or (
            path.suffix == ".toml" and path.parent.name == "config"
        )

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        text = self.text(data)
        document = tomllib.loads(text)
        if PurePosixPath(rel_path).name == "pyproject.toml":
            project = document.get("project")
            selected: dict[str, Any] = {}
            if isinstance(project, dict) and "name" in project:
                selected["project"] = {"name": project["name"]}
            if isinstance(document.get("tool"), dict):
                selected["tool"] = document["tool"]
            document = selected
        lines = _toml_lines(text)
        payload = secret_payload_paths(document)
        return [
            self.row(
                key=key,
                raw=_toml_text(value),
                file=rel_path,
                line=_line_for(key, lines),
                denied=in_secret_payload(key, payload),
            )
            for key, value in _toml_leaves(document, "")
        ]


@register_configuration_reader
class YamlConfigReader(ConfigurationReader):
    """``config/*.yaml`` / ``config/*.yml`` flattened, like ``config/*.json``.

    Named in the task's U2 row (Python's ``config.yaml``, Symfony's
    ``parameters.yaml``). Spring's own ``config/application*`` / ``bootstrap*`` are
    left to ``spring-yaml``, so no file is read as two formats.
    """

    name = "yaml-config"
    hole_style: ClassVar[HoleStyle] = "braced"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        path = PurePosixPath(rel_path)
        return (
            path.suffix in (".yaml", ".yml")
            and path.parent.name == "config"
            and not path.stem.startswith(("application", "bootstrap"))
            # A file another reader owns by NAME is that reader's alone.
            and path.name != "Chart.yaml"
            and not ComposeReader().matches(rel_path, tree)
            and not HelmValuesReader().matches(rel_path, tree)
        )

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        rows: list[ConfigRow] = []
        for document in _yaml.documents(self.text(data)):
            # A document another reader owns by SHAPE (a manifest, a compose file)
            # is read there, with that reader's rules - a Secret's values are never
            # flattened here.
            if _yaml.owner_of(document) is not None:
                continue
            payload = secret_payload_paths(_yaml.plain(document))
            for key, line, value in _yaml.leaves(document):
                rows.append(
                    self.row(
                        key=key,
                        raw=value,
                        file=rel_path,
                        line=line,
                        denied=in_secret_payload(key, payload),
                    )
                )
        return rows
