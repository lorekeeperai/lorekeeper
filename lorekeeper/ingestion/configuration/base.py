"""The configuration tier's shared shapes and its one walk.

Sibling of ``languages/`` and ``documents/``, with the same registry shape: a
reader is a small class decorated ``@register_configuration_reader``, the package
``__init__`` imports every reader so registration is an import side effect, and
the base owns everything a reader must not decide for itself - which files are
walked, the caps, the secret rule, the order rows are stored in.

The tier **reads; it resolves nothing and joins nothing.** A hole stays a hole
that names its variable (``models/placeholders.py`` is the one rule for what a
hole is), an inline fallback is recorded as the format defines it, and an
alternative - a profile, a ``-var-file`` - is recorded beside the base value and
never chosen over it.
"""

from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

from lorekeeper.ingestion.configuration.secrets import secure_row
from lorekeeper.ingestion.kb_builder import should_exclude
from lorekeeper.models.placeholders import HOLE, hole_variable
from lorekeeper.models.schema import ConfigRow, SpaceConfiguration

logger = logging.getLogger(__name__)

#: A configuration file larger than this is not read at all - truncating a YAML or
#: JSON document mid-structure yields wrong rows, not fewer. The 512 KB figure is
#: the precedent ``service_identity`` set for the same kind of file.
MAX_FILE_BYTES = 512 * 1024

#: Files read per space before the walk stops and records ``files_capped``. A
#: repository with more configuration files than this is vendoring someone else's;
#: the cap keeps one such space from dominating an ingest.
MAX_FILES_PER_SPACE = 2000

#: How a format writes a hole's inline fallback.
#: ``spring`` - ``${X:fallback}`` (also Spring's relaxed, dotted names);
#: ``shell`` - ``${X:-fallback}`` / ``${X-fallback}`` and the bare ``$X`` form
#: (dotenv, compose, Dockerfile);
#: ``braced`` - ``${X}`` (and HOCON's optional ``${?X}``) with no inline fallback:
#: HOCON's fallback is an earlier assignment of the same key, which its reader
#: records itself, and a Kubernetes value has none;
#: ``none`` - the format has no in-string holes (TOML, JSON, Python, PHP: their
#: holes are function calls the reader recognises structurally).
HoleStyle = Literal["spring", "shell", "braced", "none"]

_SHELL_NAME_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_")


def scan_holes(text: str, *, style: HoleStyle) -> tuple[list[str], dict[str, str]]:
    """``(placeholder names in order, deduped; {name: inline fallback})`` for ``text``.

    The holes are found with ``placeholders.HOLE`` and named with ``hole_variable``
    - the same rule the HTTP, topic and service-name populations use - and then
    filtered to the forms a configuration format actually writes: the brace-only
    ``{name}`` form is the AST resolver's rendering of an unfollowed binding, never
    something a YAML or ``.env`` file means as a hole (``/api/{id}`` is a literal
    path), and the bare ``$X`` form is a hole only where a shell expands it.
    """
    names: list[str] = []
    fallbacks: dict[str, str] = {}
    if style == "none" or not text:
        return names, fallbacks
    for match in HOLE.finditer(text):
        hole = match.group(0)
        fallback: str | None = None
        if hole.startswith("${"):
            inner = hole[2:-1]
            if style == "braced":
                inner = inner.removeprefix("?")
            name = hole_variable("${" + inner + "}")
            if name is None:
                continue
            if style == "shell":
                # A shell name is an identifier; `${X-fb}` is X with a fallback,
                # where Spring's relaxed binding would read one hyphenated name.
                cut = next((i for i, ch in enumerate(name) if ch not in _SHELL_NAME_CHARS), None)
                if cut is not None:
                    name = name[:cut]
            rest = inner.strip()[len(name) :]
            if style == "spring" and rest.startswith(":"):
                fallback = rest[1:]
            elif style == "shell":
                for operator in (":-", ":=", "-", "="):
                    if rest.startswith(operator):
                        fallback = rest[len(operator) :]
                        break
        elif hole.startswith("$") and style == "shell":
            name = hole[1:]
        else:
            continue
        if name not in names:
            names.append(name)
        if fallback is not None and name not in fallbacks:
            fallbacks[name] = fallback
    return names, fallbacks


class ConfigurationReader(ABC):
    """One configuration format: which files it reads, and the rows a file yields.

    The base owns the walk, the caps and the secret rule; a reader supplies
    ``matches`` and ``read`` and builds its rows with ``row`` so holes are read the
    same way everywhere. A reader may raise on input that is not valid in its
    format - the walk counts it under the reader's name in ``unparsed`` and moves
    on; a reader that skips a *part* of a file it otherwise read calls ``skip``.
    """

    name: ClassVar[str]
    hole_style: ClassVar[HoleStyle] = "none"

    def __init__(self, deny_extra: Sequence[str] = ()) -> None:
        self.skipped = 0
        #: The run's additions to the deny list, for a reader that must apply the
        #: key rule inside a value (a Terraform map's members).
        self.deny_extra = tuple(deny_extra)

    @abstractmethod
    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        """Whether this reader reads ``rel_path`` (POSIX, repo-relative).

        ``tree`` is every repo-relative file path the walk will consider, so a
        matcher can ask about a sibling (Helm values belong to a directory holding
        ``Chart.yaml``) without touching the filesystem.
        """

    @abstractmethod
    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        """The rows ``data`` (the file's bytes) yields, in source order."""

    def finish(self, rows: list[ConfigRow]) -> list[ConfigRow]:
        """A space-level pass over every reader's rows, before the secret rule.

        The default is the identity. Terraform overrides it: a ``TF_VAR_*`` set by
        a ``.env`` or a compose file is a Terraform input, and ``sensitive``
        denies a variable wherever its value is written.
        """
        return rows

    def skip(self, count: int = 1) -> None:
        """Count a part of a file this reader saw and did not read."""
        self.skipped += count

    @staticmethod
    def text(data: bytes) -> str:
        """``data`` as UTF-8 (a BOM tolerated); raises on anything else."""
        return data.decode("utf-8-sig")

    def row(
        self,
        *,
        key: str,
        raw: str | None,
        file: str,
        line: int,
        precedence: int = 0,
        profile: str | None = None,
        literal: str | None = None,
        literal_ok: bool = True,
        placeholders: Sequence[str] | None = None,
        fallbacks: dict[str, str] | None = None,
        denied: bool = False,
        holes: bool = True,
    ) -> ConfigRow:
        """A row with its holes read off ``raw`` in this reader's ``hole_style``.

        ``placeholders`` / ``fallbacks`` given explicitly are prepended to the ones
        found in ``raw`` (a structural hole - ``os.getenv("X")`` - has no in-string
        syntax to find). ``literal`` defaults to ``raw`` when the value holds no
        hole; ``literal_ok=False`` says the value is a template marker
        (``<password>``, ``changeme``) that holds no literal either; ``holes=False``
        says the format quoted the value against expansion (a single-quoted
        ``.env`` value), so ``${X}`` in it is text.
        """
        found, found_fallbacks = scan_holes(raw or "", style=self.hole_style)
        if not holes:
            found, found_fallbacks = [], {}
        names = list(dict.fromkeys([*(placeholders or ()), *found]))
        merged = {**found_fallbacks, **(fallbacks or {})}
        if literal is None and literal_ok and not names:
            literal = raw
        return ConfigRow(
            key=key,
            raw=raw,
            literal=literal if literal_ok else None,
            placeholders=names,
            fallbacks=merged,
            file=file,
            line=line,
            format=self.name,
            precedence=precedence,
            profile=profile,
            denied=denied,
        )


_REGISTRY: dict[str, type[ConfigurationReader]] = {}


def register_configuration_reader(
    cls: type[ConfigurationReader],
) -> type[ConfigurationReader]:
    """Class decorator: register a configuration format for the walk."""
    _REGISTRY[cls.name] = cls
    return cls


def registered_configuration_readers() -> list[type[ConfigurationReader]]:
    """Every registered reader class, in registration order."""
    return list(_REGISTRY.values())


#: Values a committed template writes where the real value goes
#: (``terraform.tfvars.example``, ``.env.example``): a hole with no literal.
_TEMPLATE_MARKERS = frozenset({"replace_me", "replaceme", "changeme", "change_me", "todo", "xxx"})


def is_template_marker(value: str | None) -> bool:
    """Whether ``value`` is a template's stand-in rather than a value."""
    if value is None:
        return True
    stripped = value.strip()
    return (
        not stripped
        or (stripped.startswith("<") and stripped.endswith(">"))
        or stripped.lower() in _TEMPLATE_MARKERS
    )


#: The fields of a Kubernetes ``Secret`` that hold its values.
_SECRET_PAYLOAD_FIELDS = frozenset({"data", "stringData", "binaryData", "binary_data"})


def secret_payload_paths(value: Any, prefix: str = "") -> frozenset[str]:
    """Every dotted path, under ``value``, that holds a Kubernetes ``Secret``'s payload.

    Decided by the TREE, not by the key string: any mapping whose ``kind`` is
    ``Secret`` - the document root, ``items[N]`` of a ``kind: List`` (what ``kubectl
    get secret -o json`` writes), with or without ``apiVersion``, or a Secret nested
    under any other wrapper (Helm ``extraObjects``) - marks its ``data`` /
    ``stringData`` / ``binaryData`` children. Fix round 4: the earlier backstop read
    only the root's ``kind`` and the key's first segment, so a ``kind: List`` wrapper
    stored ``items[0].stringData.dsn`` in clear. ``value`` is plain Python (dicts,
    lists, scalars); paths are spelled as the flatteners spell keys (``a.b[0].c``).
    """
    found: set[str] = set()

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            is_secret = node.get("kind") == "Secret"
            for key, inner in node.items():
                child = f"{path}.{key}" if path else str(key)
                if is_secret and key in _SECRET_PAYLOAD_FIELDS:
                    found.add(child)
                walk(inner, child)
        elif isinstance(node, list):
            for index, inner in enumerate(node):
                walk(inner, f"{path}[{index}]")

    walk(value, prefix)
    return frozenset(found)


def in_secret_payload(key: str, paths: frozenset[str]) -> bool:
    """Whether the flattened ``key`` is, or lies under, one of ``paths``."""
    return any(key == path or key.startswith((f"{path}.", f"{path}[")) for path in paths)


def _sort_key(row: ConfigRow) -> tuple[str, int, str, str, str, int]:
    return (row.file, row.line, row.key, row.format, row.profile or "", row.precedence)


def read_configuration(
    repo_path: Path,
    exclude_patterns: Iterable[str],
    *,
    space_id: str,
    commit_sha: str,
    deny_extra: Sequence[str] = (),
) -> SpaceConfiguration:
    """Read a checkout's configuration into one ``SpaceConfiguration``.

    One walk, pruned with the ingest's own ``should_exclude`` (so ``--exclude``
    means the same thing to the code and the configuration of a space) and sorted
    so the order is the repository's, not the filesystem's. Each file goes to
    every reader whose ``matches`` says so; then each reader's ``finish`` sees the
    space's rows; then the secret rule runs over every row - last, so nothing a
    ``finish`` derives escapes it.
    """
    repo_path = Path(repo_path)
    excludes = list(exclude_patterns)
    paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_path):
        rel_dir = Path(dirpath).relative_to(repo_path)
        dirnames[:] = sorted(d for d in dirnames if not should_exclude(str(rel_dir / d), excludes))
        for filename in sorted(filenames):
            rel = (rel_dir / filename).as_posix()
            if not should_exclude(rel, excludes):
                paths.append(rel)
    tree = frozenset(paths)

    readers = [cls(deny_extra) for cls in registered_configuration_readers()]
    rows: list[ConfigRow] = []
    unparsed: Counter[str] = Counter()
    files_read = 0
    capped = False
    too_large: list[str] = []
    for rel in paths:
        wanted = [reader for reader in readers if reader.matches(rel, tree)]
        if not wanted:
            continue
        if files_read >= MAX_FILES_PER_SPACE:
            capped = True
            break
        full = repo_path / rel
        try:
            if full.stat().st_size > MAX_FILE_BYTES:
                logger.debug("configuration file over the size cap, not read: %s", rel)
                too_large.append(rel)  # counted, not only logged
                continue
            data = full.read_bytes()
        except OSError as err:
            logger.debug("configuration file unreadable: %s (%s)", rel, err)
            continue
        files_read += 1
        for reader in wanted:
            try:
                rows.extend(reader.read(rel, data))
            except Exception as err:  # noqa: BLE001 - a bad file never fails an ingest
                # Configuration is read beside the code, never instead of it: one
                # malformed file (or a reader's blind spot) is counted under the
                # reader's name and the walk goes on.
                logger.debug("%s could not read %s: %s", reader.name, rel, err)
                unparsed[reader.name] += 1

    for reader in readers:
        try:
            rows = reader.finish(rows)
        except Exception as err:  # noqa: BLE001 - same rule as `read`: counted, never fatal
            logger.debug("%s finish pass failed: %s", reader.name, err)
            unparsed[reader.name] += 1
        if reader.skipped:
            unparsed[reader.name] += reader.skipped

    secured = sorted((secure_row(row, deny_extra) for row in rows), key=_sort_key)
    return SpaceConfiguration(
        space_id=space_id,
        commit_sha=commit_sha,
        rows=secured,
        files_read=files_read,
        files_capped=capped,
        files_too_large=too_large,
        secrets_denied=sorted({row.key for row in secured if row.denied}),
        unparsed=dict(sorted(unparsed.items())),
    )


def configuration_stats(configuration: SpaceConfiguration) -> dict[str, int]:
    """The per-run counts ``status.json`` carries: rows, distinct holes, denied rows, and
    files skipped as over the size cap."""
    return {
        "config_rows": len(configuration.rows),
        "config_placeholders": len(
            {name for row in configuration.rows for name in row.placeholders}
        ),
        "config_secrets_denied": sum(1 for row in configuration.rows if row.denied),
        "config_files_too_large": len(configuration.files_too_large),
    }
