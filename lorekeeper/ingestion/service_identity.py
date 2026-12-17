"""Space identity (storage address) and service identity (network name).

Three identities used to be one string. A space's ID is its storage address - it
prefixes every S3 key and every component ID - and one repo on two branches is two
spaces, so the branch belongs in it. The name a caller's URL addresses is a
different fact: nothing enforces that a repo directory equals a service's DNS
name, and a repo can deploy under another name, deploy twice, or hold several
services. So the network name is read from what the repo *declares* and the repo
name is only the fallback.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from lorekeeper.ingestion.fixture_paths import is_fixture_path
from lorekeeper.models.placeholders import is_placeholder

logger = logging.getLogger(__name__)

#: Separates the source name from the branch in a space ID. Legal in an S3 key and
#: not a component-ID separator, so it disturbs neither addressing nor the ``::`` split.
SPACE_ID_BRANCH_SEP = "@"


def space_id_for(source_name: str, branch: str) -> str:
    """Compose a space ID from a source name and the branch it was ingested from."""
    return f"{source_name}{SPACE_ID_BRANCH_SEP}{branch}"


def repo_name_of(space_id: str) -> str:
    """The source half of a space ID, i.e. everything before the first separator.

    First-separator so a branch containing ``@`` stays in the branch half, the
    same convention as the first-``::`` split in a component ID. A space ID with
    no separator is its own source name.
    """
    return space_id.split(SPACE_ID_BRANCH_SEP, 1)[0]


def image_basename(image: str) -> str:
    """`acme/order-service:1.2` -> `order-service`: the last path segment,
    before a digest (`@sha256:...`) or a tag (`:1.2`). A registry port
    (`registry:5000/...`) sits in an earlier segment, so it is never mistaken for a tag.

    Here, not in the CLI, so the ingestion tier's workload reader can
    use it without importing the CLI; `lorekeeper.cli` re-exports it."""
    last = image.rsplit("/", 1)[-1]
    return last.split("@", 1)[0].split(":", 1)[0]


def branch_of(space_id: str) -> Optional[str]:
    """The branch half of a space ID, or None when the ID carries no branch."""
    source, sep, branch = space_id.partition(SPACE_ID_BRANCH_SEP)
    return branch if sep and branch else None


@dataclass(frozen=True)
class ServiceIdentity:
    """A resolved service name and the kind of evidence it came from.

    ``placeholder`` is the first declared name the ladder *skipped*
    because it was a hole - ``${SERVICE_NAME}``, as written. It is never the name
    (``name`` is still the next rung, or the fallback), but it is no longer
    forgotten either: the space declares where its name comes from, and that is
    the seam a later unit resolves through.
    """

    name: str
    evidence: str
    placeholder: Optional[str] = None


# A '#' only opens a comment at line start or after whitespace, so a value like
# `password: Abcd1234#` keeps its last character.
_COMMENT = re.compile(r"(?:^|\s)#")
_DOC_BREAK = re.compile(r"(?m)^---[ \t]*$")
#: A Dockerfile names only its *base* image; the one place it declares its own
#: is the OCI title label.
_OCI_TITLE = re.compile(r"""(?im)^\s*LABEL\s+.*?\borg\.opencontainers\.image\.title\s*=\s*(?:"([^"]*)"|(\S+))"""
)
_K8S_DNS_KINDS = ("Service", "Deployment")
#: A declaration this far into a config file is not one; the cap bounds a `*.yaml`
#: glob that matches something enormous.
_MAX_READ_CHARS = 512 * 1024


def _yaml_key_paths(text: str) -> List[Dict[Tuple[str, ...], Optional[str]]]:
    """Per YAML document, map each key's path to its scalar value (None if a mapping).

    An indentation-scoped key reader, not a YAML parser: it sees the plain nested
    keys the readers below ask for and is blind to flow mappings, anchors and
    block scalars.
    """
    documents: List[Dict[Tuple[str, ...], Optional[str]]] = []
    for raw_document in _DOC_BREAK.split(text):
        found: Dict[Tuple[str, ...], Optional[str]] = {}
        stack: List[Tuple[int, str]] = []
        for raw_line in raw_document.splitlines():
            comment = _COMMENT.search(raw_line)
            line = (raw_line[: comment.start()] if comment else raw_line).rstrip()
            stripped = line.strip()
            if not stripped or stripped.startswith("-"):
                continue
            key, separator, value = stripped.partition(":")
            if not separator or not key or '"' in key or "'" in key:
                continue
            indent = len(line) - len(line.lstrip())
            while stack and stack[-1][0] >= indent:
                stack.pop()
            path = tuple(name for _, name in stack) + (key,)
            scalar = value.strip().strip("\"'")
            found[path] = scalar or None
            if not scalar:
                stack.append((indent, key))
        documents.append(found)
    return documents


def _spring_name(path: Path, text: str) -> Optional[str]:
    """``spring.application.name``, from a Spring YAML or properties file."""
    if path.suffix == ".properties":
        for line in text.splitlines():
            key, separator, value = line.partition("=")
            if separator and key.strip() == "spring.application.name":
                return value.strip()
        return None
    for document in _yaml_key_paths(text):
        name = document.get(("spring", "application", "name"))
        if name:
            return name
    return None


def _kubernetes_name(path: Path, text: str) -> Optional[str]:
    """A ``Service``'s ``metadata.name`` - which *is* the DNS name - else a ``Deployment``'s."""
    fallback: Optional[str] = None
    for document in _yaml_key_paths(text):
        kind = document.get(("kind",))
        name = document.get(("metadata", "name"))
        if not name or kind not in _K8S_DNS_KINDS:
            continue
        if kind == "Service":
            return name
        fallback = fallback or name
    return fallback


_ROOT_CONTEXTS = (".", "./")


def _builds_from_root(document: dict[tuple[str, ...], str | None], key: str) -> bool:
    """Whether a compose service builds from the repo root.

    ``build: .``/``./``, or a ``build`` mapping whose ``context`` is the root or
    absent - compose defaults ``context`` to the project directory.
    """
    build = ("services", key, "build")
    if build not in document:
        return False
    if document[build] is not None:
        return document[build] in _ROOT_CONTEXTS
    context = build + ("context",)
    return context not in document or document[context] in _ROOT_CONTEXTS


def _compose_name(path: Path, text: str) -> Optional[str]:
    """The compose service key for *this* repo: the one built from it, or a sole unbuilt one.

    A lone service built from a subdirectory (``build: ./services/x``) is a wrapper
    around another project - a monorepo's or a sidecar's - and declares nothing
    about this repo; a lone service with no ``build`` is still this repo's.
    """
    for document in _yaml_key_paths(text):
        keys = list(dict.fromkeys(key[1] for key in document
                if len(key) == 2 and key[0] == "services"
        ))
        if not keys:
            continue
        if len(keys) == 1:
            key = keys[0]
            if ("services", key, "build") not in document or _builds_from_root(document, key):
                return key
            continue
        own = [key for key in keys if _builds_from_root(document, key)]
        if len(own) == 1:
            return own[0]
    return None


def _helm_name(path: Path, text: str) -> Optional[str]:
    """A chart's release name override from its values file."""
    for document in _yaml_key_paths(text):
        for key in ("fullnameOverride", "nameOverride"):
            name = document.get((key,))
            if name:
                return name
    return None


def _chart_name(path: Path, text: str) -> Optional[str]:
    """A Helm chart's own ``name`` - what the release is called absent a values override."""
    for document in _yaml_key_paths(text):
        name = document.get(("name",))
        if name:
            return name
    return None


def _ktor_name(path: Path, text: str) -> Optional[str]:
    """``ktor.application.id`` from a HOCON ``application*.conf``.

    U2's HOCON reader already reads dotted keys, nested braces and quoted or bare
    values into rows keyed by the full dotted path, so it is reused rather than
    written a second time here. Imported at call time because the configuration
    package imports ``kb_builder``, which imports this module: a top-level import
    would be a cycle.

    The *last* assignment is the value as written: HOCON's fallback idiom is
    ``id = orders`` then ``id = ${?APP_ID}``, the same thing Spring spells
    ``${APP_ID:orders}`` - a hole, which ``_declared`` rejects and U1 records.
    """
    from lorekeeper.ingestion.configuration.hocon import HoconReader

    try:
        rows = HoconReader().read(path.name, text.encode("utf-8"))
    except (UnicodeError, ValueError, RecursionError):
        # See _MALFORMED: the reader is iterative today; this keeps it so.
        return None
    found: Optional[str] = None
    for row in rows:
        if row.key == "ktor.application.id" and row.raw:
            found = row.raw
    return found


#: A malformed manifest must never abort the ladder: ``resolve_service_name`` runs
#: inside ``kb_builder`` with no guard, so a raise here fails the whole ingest. Both
#: stdlib parsers recurse - ~2 KB of ``a=[[[...]]]`` in a pyproject, or 100k ``[``
#: inside the read cap in a package.json, is a ``RecursionError``, not a decode error.
_MALFORMED = (ValueError, RecursionError)


def _json_object(text: str) -> Dict[str, object]:
    """A JSON manifest's top-level object, or an empty one if the file is not one."""
    try:
        data = json.loads(text)
    except _MALFORMED:
        return {}
    return data if isinstance(data, dict) else {}


def _package_json_name(path: Path, text: str) -> Optional[str]:
    """``package.json`` ``name``; a scoped ``@scope/name`` is published *as* ``name``."""
    name = _json_object(text).get("name")
    if not isinstance(name, str):
        return None
    if name.startswith("@") and "/" in name:
        return name.split("/", 1)[1]
    return name


def _pyproject_name(path: Path, text: str) -> Optional[str]:
    """``[project].name`` (PEP 621), else ``[tool.poetry].name`` for a Poetry project."""
    try:
        data = tomllib.loads(text)
    except _MALFORMED:  # TOMLDecodeError is a ValueError
        return None
    project = data.get("project")
    if isinstance(project, dict) and isinstance(project.get("name"), str):
        return str(project["name"])
    poetry = data.get("tool", {}).get("poetry") if isinstance(data.get("tool"), dict) else None
    if isinstance(poetry, dict) and isinstance(poetry.get("name"), str):
        return str(poetry["name"])
    return None


def _composer_name(path: Path, text: str) -> Optional[str]:
    """``composer.json`` ``name`` is ``vendor/package``; the package part is the service.

    Taken here rather than loosened in ``_declared``, which rejects a ``/`` for
    every rung because a hostname cannot carry one.
    """
    name = _json_object(text).get("name")
    if not isinstance(name, str):
        return None
    return name.rsplit("/", 1)[-1] if "/" in name else name


def _dockerfile_name(path: Path, text: str) -> Optional[str]:
    """The image title the Dockerfile labels itself with, if any."""
    match = _OCI_TITLE.search(text)
    if not match:
        return None
    return match.group(1) or match.group(2)


_Reader = Callable[[Path, str], Optional[str]]

#: Reader per evidence kind, most authoritative first, and the filenames it reads.
#: The ladder reaches past Spring and containers, keeping it declared-first:
#: a deployment-facing name (manifest, compose, Helm values, then the chart itself)
#: beats a framework's application id, which beats a package manifest's name, which
#: beats an image title - the further a declaration sits from what is deployed, the
#: lower it ranks, and the repo name is still only what is left when none exists.
_READERS: Tuple[Tuple[str, _Reader, Tuple[str, ...]], ...] = (
    ("spring", _spring_name, ("application*.yml", "application*.yaml",
        "application*.properties", "bootstrap*.yml", "bootstrap*.yaml",
        "bootstrap*.properties",
    )),
    ("kubernetes", _kubernetes_name, ("*.yml", "*.yaml")),
    # Canonical names only: ``docker-compose.<profile>.yml`` is an override layered
    # on the canonical file (an integration or CI profile), not a declaration.
    ("compose", _compose_name, ("docker-compose.yml", "docker-compose.yaml",
        "compose.yml", "compose.yaml",
    )),
    ("helm", _helm_name, ("values.yaml", "values.yml")),
    ("chart", _chart_name, ("Chart.yaml",)),
    ("ktor", _ktor_name, ("application*.conf",)),
    ("package-json", _package_json_name, ("package.json",)),
    ("pyproject", _pyproject_name, ("pyproject.toml",)),
    ("composer", _composer_name, ("composer.json",)),
    ("dockerfile", _dockerfile_name, ("Dockerfile", "Dockerfile.*")),
)

#: ``repo-name`` is not evidence - it is what is left when nothing declares a name.
EVIDENCE_ORDER: Tuple[str, ...] = tuple(kind for kind, _, _ in _READERS) + ("repo-name",)


#: Package manifests name a *package*, and in a monorepo every workspace member has
#: one. Only a manifest at the root or one directory down (``app/package.json``) is
#: taken as the service's; deeper is a member, not the service.
#:
#: ``chart`` is held to the same depth: a ``Chart.yaml`` under ``charts/<name>/`` is a
#: subchart dependency or a vendored third-party chart, never the service this repo
#: is. ts-infra is the case that showed it - its three vendored charts
#: ``charts/{mysql,nacos,rabbitmq}`` would otherwise have named an infra space
#: ``mysql``, and infra is never the service it provisions.
#:
#: ``helm`` (a values override) likewise: ``charts/x/values.yaml`` is the vendored
#: chart's own release name, and ts-infra's vendored charts must never name it.
_SHALLOW_MANIFEST_KINDS = frozenset({"helm", "chart", "package-json", "pyproject", "composer"})
_SHALLOW_MANIFEST_MAX_PARTS = 2
#: Kinds where several files at one depth naming *different* things are a tie, which
#: is recorded and never picked - sorting by path is not a reason to choose one.
#: Compose answers the same question inside one file (several service keys and no
#: build context is no evidence); two charts, or a ``client/`` and a ``server/``
#: package.json with none at the root, are the across-files form of it.
_TIE_IS_NO_EVIDENCE_KINDS = frozenset({"chart", "package-json", "pyproject", "composer"})
#: A dependency or build tree is full of other projects' manifests. Guarded here as
#: well as by the ingest's excludes, because a repo's exclude set routinely misses
#: ``vendor/`` or a stray ``.venv/`` and the first ``node_modules`` package.json would
#: otherwise become the service's name.
_SHALLOW_MANIFEST_IGNORED_DIRS = frozenset(
    {"node_modules", "vendor", ".venv", "site-packages", "dist", "build"}
)
#: Kinds read only from the repository root. A compose file anywhere else - a
#: ``test/.../docker-compose.yml``, a ``deploy/`` stack - stands up *other* services
#: around this one, or this one under a fixture name.
_ROOT_ONLY_KINDS = frozenset({"compose"})
#: Kinds whose files are skipped under a fixture path (``fixture_paths``): a test,
#: CI or vendored-subchart manifest names what the fixture stands up, not the repo.
#: Redundant with root-only for compose, and kept explicit.
_FIXTURE_BLIND_KINDS = frozenset({"kubernetes", "compose"})


def _is_member_manifest(relative_parts: Tuple[str, ...]) -> bool:
    """A package manifest that names something other than the repo's own service."""
    if len(relative_parts) > _SHALLOW_MANIFEST_MAX_PARTS:
        return True
    return any(part in _SHALLOW_MANIFEST_IGNORED_DIRS for part in relative_parts[:-1])


def _is_excluded(relative: str, exclude_patterns: Sequence[str]) -> bool:
    """Mirror the builder's exclusion so a build output is not read as a declaration."""
    return any(fnmatch.fnmatch(relative, pattern) or pattern in relative
        for pattern in exclude_patterns
    )


def _candidates(repo_path: Path, exclude_patterns: Sequence[str]
) -> Dict[str, List[Path]]:
    """Group the files each reader wants, shallowest first so a root file wins."""
    by_evidence: Dict[str, List[Path]] = {kind: [] for kind, _, _ in _READERS}
    files = [path for path in repo_path.rglob("*") if path.is_file()]
    tree: frozenset[str] = frozenset(path.relative_to(repo_path).as_posix() for path in files)
    for path in files:
        relative = str(path.relative_to(repo_path))
        if _is_excluded(relative, exclude_patterns):
            continue
        for kind, _, globs in _READERS:
            if not any(fnmatch.fnmatch(path.name, pattern) for pattern in globs):
                continue
            parts = path.relative_to(repo_path).parts
            if kind in _SHALLOW_MANIFEST_KINDS and _is_member_manifest(parts):
                continue
            if kind in _ROOT_ONLY_KINDS and len(parts) != 1:
                continue
            if kind in _FIXTURE_BLIND_KINDS and is_fixture_path(
                path.relative_to(repo_path).as_posix(), tree
            ):
                continue
            by_evidence[kind].append(path)
    for paths in by_evidence.values():
        paths.sort(key=lambda p: (len(p.parts), str(p)))
    return by_evidence


def _declared(name: Optional[str]) -> Optional[str]:
    """Accept a declared name only if it is usable as a hostname at match time."""
    if not name:
        return None
    name = name.strip()
    # An unexpanded placeholder declares where the name comes from, not the name.
    if not name or "${" in name or any(c.isspace() for c in name) or "/" in name:
        return None
    return name


def _read_text(path: Path) -> Optional[str]:
    try:
        with path.open(errors="ignore") as handle:
            return handle.read(_MAX_READ_CHARS)
    except OSError:
        return None


def _is_tie(kind: str, reader: _Reader, paths: Sequence[Path]) -> bool:
    """Whether the files the name would come from declare more than one usable name.

    Judged at the shallowest depth that yields a usable name - the group the ladder
    would take its winner from - not merely the shallowest depth: a root chart whose
    ``name`` is a hole, or missing, does not make its two disagreeing children any
    less of a tie.
    """
    names: Dict[str, Path] = {}
    depth: Optional[int] = None
    for path in paths:  # sorted shallowest first by _candidates
        if names and len(path.parts) != depth:
            break
        depth = len(path.parts)
        text = _read_text(path)
        name = _declared(reader(path, text)) if text is not None else None
        if name:
            names.setdefault(name, path)
    if len(names) <= 1:
        return False
    logger.debug("Service name evidence %s is a tie, none taken: %s",
        kind,
        ", ".join(f"{name} ({path})" for name, path in sorted(names.items())),
    )
    return True


def resolve_service_name(repo_path: Path,
    fallback: str,
    exclude_patterns: Sequence[str] = (),
) -> ServiceIdentity:
    """Resolve the name a caller's URL addresses this repo by.

    Args:
        repo_path: Working copy to read declarations from.
        fallback: Used when nothing declares a name - the repo name.
        exclude_patterns: The ingest's exclude set, so build outputs are skipped.
    """
    by_evidence = _candidates(repo_path, exclude_patterns)
    # The first hole the ladder skips, kept while it carries on down -
    # rejecting it as the name is right, dropping it was not.
    placeholder: Optional[str] = None
    for kind, reader, _ in _READERS:
        if kind in _TIE_IS_NO_EVIDENCE_KINDS and _is_tie(kind, reader, by_evidence[kind]):
            continue
        for path in by_evidence[kind]:
            text = _read_text(path)
            if text is None:
                continue
            raw = reader(path, text)
            name = _declared(raw)
            if name:
                return ServiceIdentity(name=name, evidence=kind, placeholder=placeholder)
            if placeholder is None and raw and is_placeholder(raw):
                placeholder = raw.strip()
    return ServiceIdentity(name=fallback, evidence="repo-name", placeholder=placeholder)
