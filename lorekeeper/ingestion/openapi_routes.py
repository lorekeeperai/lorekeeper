"""OpenAPI 3 / Swagger 2 documents as route components.

A service that publishes its contract as an OpenAPI or Swagger document declares
routes no AST walk can see: a connexion or code-generated server routes from the
document itself, so the handler code carries no ``app.get('/x')`` to read. Each
``(method, path)`` operation of such a document becomes the same
``Component(type="route")`` the language walk emits (``base._route_component``),
named through the one ``route_qualified_name`` path, plus the ``Route`` record
that goes with it - so the cross-repo linker needs nothing new to match a call
against it.

The reader is pure: bytes in, ``SpecRoutes`` out, never an exception. Two things
are deliberately narrow:

* **Prefix.** Swagger 2's ``basePath``; OpenAPI 3's ``servers[*].url`` path, only
  when every server agrees on it and it holds no ``{variable}`` - a prefix the
  document itself is unsure of is not guessed, it is noted.
* **``$ref``.** A ``paths`` value or a path item that is a ``$ref`` is followed one
  hop, only to a file inside the repository; anything else is counted in
  ``skipped_refs``. Schema references are never followed - a route needs none.
"""

from __future__ import annotations

import json
import logging
import os
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import yaml
from yaml.nodes import MappingNode, SequenceNode

from lorekeeper.cross_repo.route_detector import Route, route_qualified_name
from lorekeeper.ingestion.configuration import _values, _yaml
from lorekeeper.ingestion.configuration.base import MAX_FILE_BYTES
from lorekeeper.ingestion.fixture_paths import TEST_DIR_NAMES, is_fixture_path
from lorekeeper.ingestion.kb_builder import should_exclude
from lorekeeper.ingestion.languages.seams import OperationBinding, join_route_path
from lorekeeper.models.schema import Component

logger = logging.getLogger(__name__)

#: The ``language`` and ``framework`` a spec-contributed route component carries.
OPENAPI = "openapi"

#: The keys of a path item that are operations; every other key (``parameters``,
#: ``summary``, ``servers``, ``x-*``, ``$ref``) is not.
OPERATION_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")

#: File suffixes discovery reads.
DOCUMENT_SUFFIXES = (".yaml", ".yml", ".json")

#: The cheap text check before a parse: a top-level-looking ``openapi:`` /
#: ``swagger:`` key, bare (YAML) or quoted (JSON / YAML).
_VERSION_KEY = re.compile(rb"""(?:^|\n)[ \t]*[{]?[ \t]*["']?(?:openapi|swagger)["']?[ \t]*:""")

#: How deep a document is converted; a deeper one is not a contract anyone wrote.
_MAX_DEPTH = 200

#: What a document - or a ``$ref`` target - that does not parse raises: a syntax
#: error (``ValueError``, ``json.JSONDecodeError``), bad YAML, bytes that are not
#: UTF-8. Anything else is a bug in this reader, and is logged as one.
_PARSE_ERRORS = (ValueError, yaml.YAMLError, UnicodeDecodeError)

#: connexion's extension naming the module whose function serves an operation.
_ROUTER_CONTROLLER = "x-openapi-router-controller"


@dataclass
class SpecRoutes:
    """What one OpenAPI / Swagger document contributes to a space."""

    components: list[Component] = field(default_factory=list)
    routes: list[Route] = field(default_factory=list)
    #: route component id -> operationId, for the operations that declare one.
    operation_ids: dict[str, str] = field(default_factory=dict)
    #: connexion-style operation -> handler bindings: a dotted ``operationId`` is
    #: the handler's qualified name, ``x-openapi-router-controller`` qualifies a
    #: dotless one.
    bindings: list[OperationBinding] = field(default_factory=list)
    #: ``$ref`` entries under ``paths`` that were not followed.
    skipped_refs: int = 0
    #: Why something was not read: a disagreeing prefix, a malformed document.
    notes: list[str] = field(default_factory=list)


class _Map:
    """A mapping read from YAML or JSON: key -> (value, 1-based line of the key)."""

    __slots__ = ("entries",)

    def __init__(self) -> None:
        self.entries: dict[str, tuple[Any, int]] = {}

    def get(self, key: str) -> Any:
        entry = self.entries.get(key)
        return entry[0] if entry is not None else None


# --- loading ---------------------------------------------------------------------


def _from_yaml(node: Any, memo: dict[int, Any] | None = None, depth: int = 0) -> Any:
    """``node`` as ``_Map`` / list / scalar text. An aliased node is converted once
    (``memo``), so a document of nested aliases costs its size, not its expansion."""
    memo = {} if memo is None else memo
    if id(node) in memo:
        return memo[id(node)]
    if depth > _MAX_DEPTH:
        raise ValueError("document nested too deeply")
    if isinstance(node, SequenceNode):
        items: list[Any] = []
        memo[id(node)] = items
        items.extend(_from_yaml(item, memo, depth + 1) for item in _yaml.sequence(node))
        return items
    if isinstance(node, MappingNode):
        mapping = _Map()
        memo[id(node)] = mapping
        for key, key_node, value in _yaml.items(node):
            if key not in mapping.entries:
                mapping.entries[key] = (_from_yaml(value, memo, depth + 1), _yaml.line_of(key_node))
        return mapping
    return _yaml.scalar(node)


def _from_json(node: Any, depth: int = 0) -> Any:
    if depth > _MAX_DEPTH:
        raise ValueError("document nested too deeply")
    kind = node.type
    if kind == "object":
        mapping = _Map()
        for pair in node.named_children:
            if pair.type != "pair":
                continue
            key_node = pair.child_by_field_name("key")
            value_node = pair.child_by_field_name("value")
            if key_node is None or value_node is None:
                continue
            key = _from_json(key_node, depth + 1)
            if isinstance(key, str) and key not in mapping.entries:
                mapping.entries[key] = (_from_json(value_node, depth + 1), _values.line_of(pair))
        return mapping
    if kind == "array":
        return [_from_json(child, depth + 1) for child in node.named_children
                if child.type != "comment"]
    if kind == "string":
        decoded = json.loads(_values.text(node))
        return decoded if isinstance(decoded, str) else None
    if kind == "null":
        return None
    return _values.text(node)  # number / true / false, as written


def _load(data: bytes) -> Any:
    """The document's top-level value; raises on anything that does not parse."""
    text = data.decode("utf-8-sig")
    if text.lstrip().startswith("{"):
        try:
            root = _values.parse("json", data)
            values = [child for child in root.named_children if child.type != "comment"]
            if len(values) == 1:
                return _from_json(values[0])
        except ValueError:
            pass  # not JSON after all - a YAML flow mapping is read as YAML below
    documents = _yaml.documents(text)
    if not documents:
        raise ValueError("empty YAML document")
    return _from_yaml(documents[0])


def _version(root: Any) -> str | None:
    """``"3"`` for OpenAPI 3.x, ``"2"`` for Swagger 2.0, None for anything else."""
    if not isinstance(root, _Map):
        return None
    openapi = root.get("openapi")
    if isinstance(openapi, str) and openapi.strip().startswith("3"):
        return "3"
    swagger = root.get("swagger")
    if isinstance(swagger, str) and swagger.strip() == "2.0":
        return "2"
    return None


def is_openapi_document(data: bytes) -> bool:
    """Whether ``data`` is an OpenAPI 3.x or Swagger 2.0 document, YAML or JSON.

    A cheap text check for an ``openapi`` / ``swagger`` key first, so a repository's
    other YAML and JSON is never parsed; then a parse that confirms the key is a
    top-level one with a version this reader understands.
    """
    if not _VERSION_KEY.search(data):
        return False
    try:
        return _version(_load(data)) is not None
    except _PARSE_ERRORS:
        return False  # a file that does not parse is not a spec
    except Exception as err:  # noqa: BLE001 - one odd file never fails discovery
        logger.warning("OpenAPI candidate check failed unexpectedly (%s: %s)", type(err).__name__, err)
        return False


# --- reading ---------------------------------------------------------------------


def _server_path(url: str) -> str:
    """The path component of a server URL, as ``/a/b`` (``""`` for none)."""
    url = url.split("#", 1)[0].split("?", 1)[0]
    if "://" in url:
        rest = url.split("://", 1)[1]
        slash = rest.find("/")
        url = rest[slash:] if slash >= 0 else ""
    stripped = url.strip("/")
    return f"/{stripped}" if stripped else ""


_SERVER_TEMPLATE = re.compile(r"\{[^}]*\}|<[^>]*>")


def _templated_server(server: _Map) -> bool:
    """Whether a server object's URL depends on the deployment."""
    variables = server.get("variables")
    if isinstance(variables, _Map) and variables.entries:
        return True
    return bool(_SERVER_TEMPLATE.search(server.get("url")))


def _prefix(root: _Map, version: str, rel_path: str, notes: list[str]) -> str | None:
    if version == "2":
        base_path = root.get("basePath")
        return base_path if isinstance(base_path, str) else None
    servers = root.get("servers")
    if not isinstance(servers, list):
        return None
    entries = [
        server for server in servers if isinstance(server, _Map) and isinstance(server.get("url"), str)
    ]
    # A server URL with a template variable anywhere - `{host}`, a
    # `<port>` placeholder, a declared `variables` map - is deployment-dependent:
    # its path is a gateway's external view, while a sibling calls the service at
    # its own path. It contributes no prefix; only literal URLs that agree do.
    literal = [server.get("url") for server in entries if not _templated_server(server)]
    if len(literal) < len(entries):
        notes.append(f"{rel_path}: servers templated; no prefix applied")
    paths = sorted({_server_path(url) for url in literal})
    if not paths:
        return None
    if len(paths) > 1:
        notes.append(
            f"{rel_path}: servers disagree on the path prefix ({', '.join(p or '/' for p in paths)});"
            " routes are read without one"
        )
        return None
    return paths[0] or None


def _pointer(document: Any, fragment: str) -> Any:
    """The node a ``#/json/pointer`` fragment selects, or None."""
    fragment = unquote(fragment)
    if fragment in ("", "/"):
        return document
    if not fragment.startswith("/"):
        return None
    node = document
    for token in fragment[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(node, _Map):
            if token not in node.entries:
                return None
            node = node.get(token)
        elif isinstance(node, list) and token.isdigit() and int(token) < len(node):
            node = node[int(token)]
        else:
            return None
    return node


def _ref_of(value: Any) -> str | None:
    if isinstance(value, _Map):
        ref = value.get("$ref")
        if isinstance(ref, str):
            return ref
    return None


def _follow(ref: str, rel_path: str, root: _Map, repo_root: Path | None) -> _Map | None:
    """The mapping a ``$ref`` names, one hop and inside the repository; else None."""
    file_part, _, fragment = ref.partition("#")
    if not file_part:
        document: Any = root
    else:
        if "://" in file_part or posixpath.isabs(file_part) or repo_root is None:
            return None
        target = posixpath.normpath(posixpath.join(posixpath.dirname(rel_path), unquote(file_part)))
        if target == ".." or target.startswith("../"):
            return None
        # One bad ref (a NUL in the path, an unreadable or unparsable target) is a
        # skipped ref, never the whole document.
        try:
            root_dir = Path(repo_root).resolve()
            full = (root_dir / target).resolve()
            if root_dir not in full.parents or not full.is_file():
                return None
            if full.stat().st_size > MAX_FILE_BYTES:
                return None
            document = _load(full.read_bytes())
        except (OSError, *_PARSE_ERRORS):
            return None
    node = _pointer(document, fragment)
    # A target that is itself a reference would be a second hop.
    if not isinstance(node, _Map) or _ref_of(node) is not None:
        return None
    return node


def _read(rel_path: str, data: bytes, space_id: str, repo_root: Path | None) -> SpecRoutes:
    spec = SpecRoutes()
    root = _load(data)
    version = _version(root)
    if version is None or not isinstance(root, _Map):
        spec.notes.append(f"{rel_path}: not an OpenAPI 3 or Swagger 2 document")
        return spec
    prefix = _prefix(root, version, rel_path, spec.notes)

    paths = root.get("paths")
    paths_line = root.entries.get("paths", (None, 1))[1]
    paths_by_ref = False
    ref = _ref_of(paths)
    if ref is not None:
        paths = _follow(ref, rel_path, root, repo_root)
        if paths is None:
            spec.skipped_refs += 1
            return spec
        paths_by_ref = True
    if not isinstance(paths, _Map):
        return spec

    for path_key, (item, item_line) in paths.entries.items():
        if not path_key.startswith("/"):
            continue  # an ``x-`` extension, not a path
        ref = _ref_of(item)
        ref_line: int | None = None
        if ref is not None:
            target = None if paths_by_ref else _follow(ref, rel_path, root, repo_root)
            if target is None:
                spec.skipped_refs += 1
                continue
            merged = _Map()
            merged.entries.update(target.entries)
            merged.entries.update((k, v) for k, v in item.entries.items() if k != "$ref")
            item, ref_line = merged, item_line
        if not isinstance(item, _Map):
            continue
        route_path = join_route_path(prefix, path_key)
        item_controller = item.get(_ROUTER_CONTROLLER)
        for key, (operation, op_line) in item.entries.items():
            method = key.lower()
            if method not in OPERATION_METHODS:
                continue
            # An operation written in another file is recorded where THIS file
            # declares it - the ``$ref`` that brought it in.
            line = paths_line if paths_by_ref else (ref_line or op_line)
            controller = operation.get(_ROUTER_CONTROLLER) if isinstance(operation, _Map) else None
            _add_operation(spec, space_id, rel_path, method.upper(), route_path, operation, line,
                controller=controller if controller is not None else item_controller,
            )
    return spec


def _add_operation(spec: SpecRoutes, space_id: str, rel_path: str, method: str, path: str,
    operation: Any, line: int, *, controller: Any = None,
) -> None:
    qualified_name = route_qualified_name(method, path)
    component_id = f"{space_id}::{qualified_name}"
    if component_id in spec.operation_ids or any(c.id == component_id for c in spec.components):
        return  # ``/a`` and ``/a/`` are one contract; the first declaration wins
    operation_id = operation.get("operationId") if isinstance(operation, _Map) else None
    operation_id = operation_id if isinstance(operation_id, str) and operation_id else None
    # The same fields, in the same way, as ``LanguageExtractor._route_component``.
    # (mypy reads pydantic's positional ``Field(None, ...)`` defaults as required.)
    component = Component(  # type: ignore[call-arg]
        id=component_id,
        type="route",
        name=f"{method} {path}",
        qualified_name=qualified_name,
        file_path=rel_path,
        start_line=line,
        end_line=line,
        language=OPENAPI,
        space_id=space_id,
        stable_key=qualified_name,
        framework=OPENAPI,
        operation_id=operation_id,
    )
    spec.components.append(component)
    spec.routes.append(Route(space_id=space_id,
        handler_qualified_name="",
        method=method,
        path=path,
        file_path=rel_path,
        line=line,
        framework=OPENAPI,
        route_component_id=component.id,
    ))
    if operation_id:
        spec.operation_ids[component.id] = operation_id
        handler = _connexion_handler(operation_id, controller)
        if handler is not None:
            spec.bindings.append(OperationBinding(operation_id, handler, rel_path, line))


def _connexion_handler(operation_id: str, controller: Any) -> str | None:
    """The handler connexion resolves an operation to, when the document says.

    A dotted ``operationId`` is ``module.function`` already; a dotless one is a
    function of the ``x-openapi-router-controller`` module, when there is one.
    """
    if "." in operation_id:
        return operation_id
    if isinstance(controller, str) and controller.strip():
        return f"{controller.strip()}.{operation_id}"
    return None


def read_openapi_routes(rel_path: str, data: bytes, space_id: str, *,
    repo_root: Path | None = None,
) -> SpecRoutes:
    """The route components and records one OpenAPI / Swagger document declares.

    ``repo_root`` is where a ``$ref`` to another file is looked up; without it only
    same-document references are followed. Never raises: a document that does not
    parse yields an empty ``SpecRoutes`` with a ``notes`` entry.
    """
    try:
        return _read(rel_path, data, space_id, repo_root)
    except _PARSE_ERRORS as err:
        return SpecRoutes(notes=[f"{rel_path}: not read ({type(err).__name__}: {err})"])
    except Exception as err:  # noqa: BLE001 - one bad document never fails an ingest
        logger.warning("%s: OpenAPI document not read, unexpected %s: %s", rel_path, type(err).__name__, err)
        return SpecRoutes(notes=[f"{rel_path}: not read ({type(err).__name__}: {err})"])


def discover_openapi_documents(repo_path: Path, exclude_patterns: list[str], *,
    notes: list[str] | None = None,
    fixtures: list[Path] | None = None,
) -> list[Path]:
    """Every OpenAPI / Swagger document of a repository, in repository order.

    The walk is ``KnowledgeBaseBuilder._discover_files``'s: excluded directories are
    pruned with the ingest's ``should_exclude`` and names are sorted. A file over
    the configuration readers' size cap is not read; one that looks like a spec is
    named in ``notes``.

    A document under a fixture path (``is_fixture_path`` - ``test/``,
    ``docker/``, a vendored chart) describes a mock or another project, not this
    service's contract, and is not returned; it is appended to ``fixtures`` when
    given, so the caller can count what was skipped.
    """
    repo_path = Path(repo_path)
    found: list[Path] = []
    tree: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(repo_path):
        rel_dir = Path(dirpath).relative_to(repo_path)
        dirnames[:] = sorted(d for d in dirnames
            if not should_exclude(str(rel_dir / d), exclude_patterns)
        )
        for filename in sorted(filenames):
            tree.add((rel_dir / filename).as_posix())
            if not filename.lower().endswith(DOCUMENT_SUFFIXES):
                continue
            rel = str(rel_dir / filename)
            if should_exclude(rel, exclude_patterns):
                continue
            full = Path(dirpath) / filename
            try:
                if full.stat().st_size > MAX_FILE_BYTES:
                    with open(full, "rb") as handle:
                        head = handle.read(4096)
                    if _VERSION_KEY.search(head) and notes is not None:
                        notes.append(
                            f"{(rel_dir / filename).as_posix()}: over the {MAX_FILE_BYTES}-byte"
                            " size cap, not read"
                        )
                    continue
                data = full.read_bytes()
            except OSError as err:
                logger.debug("OpenAPI candidate unreadable: %s (%s)", rel, err)
                continue
            if is_openapi_document(data):
                found.append(full)
    files = frozenset(tree)
    kept: list[Path] = []
    for full in found:
        # `spec/` and `specs/` are where API documents live, so not fixtures here.
        if is_fixture_path(full.relative_to(repo_path).as_posix(), files, names=TEST_DIR_NAMES):
            if fixtures is not None:
                fixtures.append(full)
        else:
            kept.append(full)
    return kept
