"""
Cross-space infra seams: module sources and remote state.

An infra space's graph stops at its own repository. Two constructs
name something outside it, and both are the ``IMPORTS`` shape - a consumer
naming a provider, resolvable at ingest against what the hyperspace's members
declare, and pending when nobody does:

* ``module "x" { source = "git::https://host/org/repo.git//dir?ref=v1" }`` names
  a **repository**. The provider is the sibling space whose ``repo_url`` is the
  same repository once both are normalised (``git::``, ``.git``, ``git@host:``,
  ``ssh://``, case and trailing slashes all stripped), and the target is that
  space's ``module`` directory node for ``dir`` - or ``[root]`` when there is
  none. A registry address (``terraform-aws-modules/vpc/aws``) names no
  repository at all: it stays pending as its own population, the way platform
  imports do, because no member can ever be it.
* ``data "terraform_remote_state" "x" { backend = "s3" config = { key = ... } }``
  names a **state**. The provider is the sibling that declares that backend key in
  its own ``terraform { backend "s3" { key = ... } }`` block; the declaration
  rides the knowledge base's declaration prefix (``state_keys``) like
  ``service_name`` does, so discovery reads a 4 KB prefix per member and opens
  only the match.

Three rules carried over from the HTTP and symbol linkers, because each is a way
this pass could otherwise produce a plausible wrong edge:

* **the candidate set is the consumer's, never the provider's** - a repository
  holding fifty modules of which one is sourced yields one edge;
* **an unresolved seam is a pending edge with its match template**, so a
  reconcile retries from the shard alone and no re-parse is needed;
* **a ``ref`` is a tag, a space is a branch, and the two are not the same
  thing.** The edge resolves to the space and says in ``evidence`` which ref it
  was pinned to and whether that differs from the branch - never pretending a
  branch is a tag.

The outputs a consumer reads through a cross-space call (``module.x.vpc_id``)
ride the match template and the evidence rather than becoming edges of their own
(TD21): inside one space the builder reaches through to the output node; across
spaces the module node is the target and its ``CONTAINS`` leads on to the
outputs, so a per-output edge would duplicate a hop the graph already has.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

from lorekeeper.models.schema import (
    Component,
    CrossRepoEdge,
    ModuleSourceMatch,
    RemoteStateMatch,
    SpaceDeclarations,
)

logger = logging.getLogger(__name__)

#: A module call's edge to the module directory it instantiates in another space.
MODULE_EDGE_TYPE: Literal["USES_MODULE"] = "USES_MODULE"
#: A remote-state data source's edge to the root module whose state it reads.
STATE_EDGE_TYPE: Literal["READS_STATE"] = "READS_STATE"

#: The root module's directory node. Brackets, because no directory path can dot
#: into them - a directory literally named ``root`` stays distinguishable. Owned
#: here rather than by the extractor so the linker names the same node the
#: extractor emits without importing the language tier.
ROOT_MODULE = "[root]"

#: Terraform's "forced getter" prefixes. Only ``git::`` names a repository.
_FORCED_GETTERS = ("git::", "hg::", "s3::", "gcs::")

#: ``user@host:path`` (scp-like) - a git address with no scheme.
_SCP_LIKE = re.compile(r"^(?:[\w.-]+@)?([\w.-]+\.[\w.-]+):(?!//)([\w./~-]+)$")


def module_node_name(subdir: str) -> str:
    """``modules/vpc`` -> ``modules.vpc``; the root -> ``[root]``."""
    cleaned = subdir.strip("/")
    return cleaned.replace("/", ".") if cleaned and cleaned != "." else ROOT_MODULE


def branch_of_space(space_id: str) -> str | None:
    """The branch half of ``<source>@<branch>``, or None when the id carries none."""
    _, sep, branch = space_id.partition("@")
    return branch if sep and branch else None


@dataclass(frozen=True)
class ParsedSource:
    """A module ``source`` taken apart: what it names, and where inside it."""

    #: ``host/org/repo``, lower-cased host - or None when the source is not a repository.
    repository: str | None
    subdir: str
    ref: str | None
    local: bool = False
    registry: bool = False


def normalize_repository(url: str) -> str | None:
    """One identity for every spelling of a repository, or None for a non-repository.

    ``https://github.com/acme/x.git``, ``git::https://github.com/acme/x``,
    ``git@github.com:acme/x.git``, ``ssh://git@github.com/acme/x`` and
    ``GitHub.com/acme/x/`` are one repository: ``github.com/acme/x``. A local
    path, a bare word, or anything without a host and an ``org/repo`` path is not
    one. GitLab subgroups keep their full path.
    """
    text = url.strip()
    text = text.removeprefix("git::")
    if not text or text.startswith(("/", ".", "~")) or "\\" in text:
        return None
    scp = _SCP_LIKE.match(text)
    if scp:
        host, path = scp.group(1), scp.group(2)
    else:
        if "://" not in text:
            first = text.split("/", 1)[0]
            if "." not in first:
                return None
            text = "https://" + text
        parts = urlsplit(text)
        host = parts.hostname or ""
        path = parts.path
    path = path.strip("/")
    path = path.removesuffix(".git")
    if not host or "/" not in path:
        return None
    return f"{host.lower()}/{path}"


def _looks_like_registry(text: str) -> bool:
    """``NAMESPACE/NAME/PROVIDER``, optionally behind a registry hostname."""
    parts = text.split("/")
    if not all(parts) or " " in text:
        return False
    return len(parts) == 3 or (len(parts) == 4 and "." in parts[0])


def parse_module_source(source: str) -> ParsedSource:
    """Take a module ``source`` apart.

    Terraform's own rules: a source is local only when it begins ``./`` or
    ``../``; a ``//`` after the address (not the scheme's) opens a subdirectory;
    ``?ref=`` pins a revision; ``git::`` forces the git getter; ``hg::``, ``s3::``
    and ``gcs::`` name things that are not repositories.
    """
    text = source.strip()
    if text.startswith(("./", "../")):
        return ParsedSource(None, "", None, local=True)
    forced: str | None = None
    for prefix in _FORCED_GETTERS:
        if text.startswith(prefix):
            forced, text = prefix[:-2], text[len(prefix) :]
            break
    query: str | None = None
    if "?" in text:
        text, query = text.split("?", 1)
    scheme_end = text.find("://")
    separator = text.find("//", scheme_end + 3 if scheme_end >= 0 else 0)
    subdir = ""
    if separator >= 0:
        subdir, text = text[separator + 2 :].strip("/"), text[:separator]
    ref: str | None = None
    for part in (query or "").split("&"):
        key, _, value = part.partition("=")
        if key == "ref" and value:
            ref = value
    if forced in ("hg", "s3", "gcs"):
        return ParsedSource(None, subdir, ref)
    repository = normalize_repository(text)
    if repository is None:
        return ParsedSource(
            None, subdir, ref, registry=forced is None and _looks_like_registry(text)
        )
    return ParsedSource(repository, subdir, ref)


@dataclass
class ModuleSource:
    """One ``module`` block whose source is outside this space, and who calls it."""

    space_id: str
    caller_qualified_name: str
    caller_component_id: str | None
    source: str
    #: The outputs read through this call (``module.x.<out>``), from every file
    #: of the calling directory. Evidence, not edges (TD21).
    outputs: list[str] = field(default_factory=list)

    def parsed(self) -> ParsedSource:
        return parse_module_source(self.source)

    def to_match(self) -> ModuleSourceMatch:
        parsed = self.parsed()
        return ModuleSourceMatch(
            repository=parsed.repository,
            subdir=parsed.subdir,
            ref=parsed.ref,
            source=self.source,
            outputs=list(self.outputs),
        )

    @classmethod
    def from_edge(cls, space_id: str, edge: CrossRepoEdge) -> ModuleSource | None:
        """Rebuild the record from the space's own persisted edge - the re-link input."""
        if edge.edge_type != MODULE_EDGE_TYPE or not isinstance(edge.match, ModuleSourceMatch):
            return None
        return cls(
            space_id=space_id,
            caller_qualified_name=edge.from_id.split("::", 1)[-1],
            caller_component_id=edge.from_id,
            source=edge.match.source,
            outputs=list(edge.match.outputs),
        )


@dataclass
class RemoteState:
    """One ``terraform_remote_state`` data source: the state it reads, and who reads it."""

    space_id: str
    caller_qualified_name: str
    caller_component_id: str | None
    backend: str
    key: str

    @property
    def state_key(self) -> str:
        """``<backend>:<key>`` - the form a provider declares in ``state_keys``."""
        return f"{self.backend}:{self.key}"

    def to_match(self) -> RemoteStateMatch:
        return RemoteStateMatch(backend=self.backend, key=self.key)

    @classmethod
    def from_edge(cls, space_id: str, edge: CrossRepoEdge) -> RemoteState | None:
        if edge.edge_type != STATE_EDGE_TYPE or not isinstance(edge.match, RemoteStateMatch):
            return None
        return cls(
            space_id=space_id,
            caller_qualified_name=edge.from_id.split("::", 1)[-1],
            caller_component_id=edge.from_id,
            backend=edge.match.backend,
            key=edge.match.key,
        )


@dataclass
class InfraLinkResult:
    """Resolved and pending infra edges, and the counts that keep them apart."""

    edges: list[CrossRepoEdge]
    statistics: dict[str, int]
    #: ``(record source, [candidate spaces])`` per source more than one sibling is
    #: the repository of. The edge takes the branch matching the ref, else the
    #: first in sorted order; recording the rest keeps the choice visible.
    ambiguous: list[tuple[str, list[str]]] = field(default_factory=list)


class InfraLinker:
    """Resolve a space's module sources and remote-state reads against its siblings."""

    def __init__(
        self,
        module_sources: Iterable[ModuleSource],
        remote_states: Iterable[RemoteState],
        declarations: Mapping[str, SpaceDeclarations],
        load_components: Callable[[str], Iterable[Component]],
        owner_space_id: str | None = None,
    ) -> None:
        self._module_sources = list(module_sources)
        self._remote_states = list(remote_states)
        self._declarations = dict(declarations)
        self._load = load_components
        self._owner = owner_space_id
        self._components: dict[str, dict[str, Component]] = {}

    # --- discovery off the declarations -----------------------------------------

    def _by_repository(self) -> dict[str, list[str]]:
        index: dict[str, list[str]] = {}
        for space_id, declared in sorted(self._declarations.items()):
            if space_id == self._owner or declared.kind == "docs":
                continue
            repository = normalize_repository(declared.repo_url or "")
            if repository:
                index.setdefault(repository, []).append(space_id)
        return index

    def _by_state_key(self) -> dict[str, list[str]]:
        index: dict[str, list[str]] = {}
        for space_id, declared in sorted(self._declarations.items()):
            if space_id == self._owner or declared.kind == "docs":
                continue
            for key in declared.state_keys:
                index.setdefault(key, []).append(space_id)
        return index

    def _component(self, space_id: str, qualified_name: str) -> Component | None:
        """A sibling's component by name, opening that sibling once."""
        if space_id not in self._components:
            self._components[space_id] = {
                c.qualified_name: c for c in self._load(space_id) if c.type == "module"
            }
        return self._components[space_id].get(qualified_name)

    # --- the join -------------------------------------------------------------

    def link(self) -> InfraLinkResult:
        stats = {
            "module_sources": len(self._module_sources),
            "module_edges_resolved": 0,
            "module_edges_pending": 0,
            "module_sources_registry": 0,
            "remote_states": len(self._remote_states),
            "state_edges_resolved": 0,
            "state_edges_pending": 0,
        }
        result = InfraLinkResult(edges=[], statistics=stats)
        by_repository = self._by_repository()
        by_state_key = self._by_state_key()

        for record in self._module_sources:
            parsed = record.parsed()
            if parsed.local:
                continue  # an intra-space REFERENCES edge, never a seam record
            from_id = (
                record.caller_component_id or f"{record.space_id}::{record.caller_qualified_name}"
            )
            match = record.to_match()
            if parsed.repository is None:
                kind = "registry" if parsed.registry else "unresolvable"
                if parsed.registry:
                    stats["module_sources_registry"] += 1
                stats["module_edges_pending"] += 1
                result.edges.append(
                    _pending(
                        from_id,
                        MODULE_EDGE_TYPE,
                        match,
                        f"pending: {kind} source {record.source} names no repository",
                    )
                )
                continue
            candidates = by_repository.get(parsed.repository, [])
            if not candidates:
                stats["module_edges_pending"] += 1
                result.edges.append(
                    _pending(
                        from_id,
                        MODULE_EDGE_TYPE,
                        match,
                        f"pending: no space in scope is repository {parsed.repository}",
                    )
                )
                continue
            chosen, ambiguous = _choose(candidates, parsed.ref)
            if ambiguous:
                result.ambiguous.append((record.source, list(candidates)))
            node = self._component(chosen, module_node_name(parsed.subdir))
            if node is None:
                stats["module_edges_pending"] += 1
                result.edges.append(
                    _pending(
                        from_id,
                        MODULE_EDGE_TYPE,
                        match,
                        f"pending: {chosen} has no module directory {parsed.subdir or ROOT_MODULE}",
                    )
                )
                continue
            branch = branch_of_space(chosen) or "-"
            if parsed.ref and parsed.ref != branch:
                ref_note = f"ref {parsed.ref} differs from branch {branch}"
            elif parsed.ref:
                ref_note = f"ref {parsed.ref} is the branch"
            else:
                ref_note = f"no ref pinned; branch {branch}"
            outputs = ", ".join(record.outputs) or "-"
            stats["module_edges_resolved"] += 1
            result.edges.append(
                CrossRepoEdge(
                    from_id=from_id,
                    to_id=node.id,
                    edge_type=MODULE_EDGE_TYPE,
                    match=match,
                    # An exact repository match into a directory that exists is not a
                    # guess; only the choice between two branches of one repository is.
                    confidence=0.7 if ambiguous else 1.0,
                    source="ast",
                    evidence=(
                        f"module source {record.source} -> {chosen} (branch {branch}; "
                        f"{ref_note}); outputs: {outputs}"
                    ),
                )
            )

        for state in self._remote_states:
            from_id = (
                state.caller_component_id or f"{state.space_id}::{state.caller_qualified_name}"
            )
            state_match = state.to_match()
            candidates = by_state_key.get(state.state_key, [])
            if not candidates:
                stats["state_edges_pending"] += 1
                result.edges.append(
                    _pending(
                        from_id,
                        STATE_EDGE_TYPE,
                        state_match,
                        f"pending: no space in scope declares state {state.state_key}",
                    )
                )
                continue
            chosen, ambiguous = _choose(candidates, None)
            if ambiguous:
                result.ambiguous.append((state.state_key, list(candidates)))
            root = self._component(chosen, ROOT_MODULE)
            if root is None:
                stats["state_edges_pending"] += 1
                result.edges.append(
                    _pending(
                        from_id,
                        STATE_EDGE_TYPE,
                        state_match,
                        f"pending: {chosen} declares state {state.state_key} but has no root module node",
                    )
                )
                continue
            stats["state_edges_resolved"] += 1
            result.edges.append(
                CrossRepoEdge(
                    from_id=from_id,
                    to_id=root.id,
                    edge_type=STATE_EDGE_TYPE,
                    match=state_match,
                    confidence=0.7 if ambiguous else 1.0,
                    source="ast",
                    evidence=f"remote state {state.state_key} -> {chosen}",
                )
            )

        logger.info(
            "Infra linking: %d/%d module source(s) resolved (%d registry, pending), "
            "%d/%d remote state(s) resolved",
            stats["module_edges_resolved"],
            stats["module_sources"],
            stats["module_sources_registry"],
            stats["state_edges_resolved"],
            stats["remote_states"],
        )
        return result


def _choose(candidates: list[str], ref: str | None) -> tuple[str, bool]:
    """One space out of the siblings that are the same repository.

    Two spaces are one repository on two branches. The branch equal to the pinned
    ref wins when there is one; otherwise the first in sorted order, and the
    choice is reported as ambiguous rather than silently made.
    """
    ordered = sorted(candidates)
    if len(ordered) == 1:
        return ordered[0], False
    if ref:
        for space_id in ordered:
            if branch_of_space(space_id) == ref:
                return space_id, False
    return ordered[0], True


_InfraEdgeType = Literal["USES_MODULE", "READS_STATE"]
_InfraMatch = ModuleSourceMatch | RemoteStateMatch


def _pending(
    from_id: str, edge_type: _InfraEdgeType, match: _InfraMatch, evidence: str
) -> CrossRepoEdge:
    return CrossRepoEdge(
        from_id=from_id,
        to_id=None,
        edge_type=edge_type,
        match=match,
        confidence=0.0,
        source="ast",
        evidence=evidence,
    )
