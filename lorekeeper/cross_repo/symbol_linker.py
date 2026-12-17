"""
Cross-space symbol coupling: resolves an import to the sibling component it names.

HTTP is one coupling mechanism, not the architecture. A library consumed by a
sibling repo produces no URL and no route, so a route/path join sees nothing -
yet the coupling is stronger and cheaper to resolve than an HTTP one, because
there is no template to match: the consumer writes ``import a.b.C``, the provider
declares a component whose qualified name is exactly ``a.b.C``, and resolution is
an **existence check** on that name in another space.

Three properties this pass keeps, each of which is a way the equivalent HTTP pass
can go wrong and this one must not:

* **only referenced symbols become edges.** Candidates come from the consumer's
  import list, never from the provider's exports - a package exposing 50 types of
  which 2 are imported yields 2 edges. A wildcard import is therefore dropped at
  the language tier: it names a package, and expanding it would claim the
  provider's entire exposure on one consumer's behalf;
* **an unresolved import is a pending edge**, carrying its match template and no
  ``to_id``, exactly as an unresolved HTTP call does. It is the only record that
  the import exists, so without it a provider ingested after its consumers leaves
  nothing for a reconcile to retry. Most such imports name platform symbols that
  will never resolve, so they are counted as their own population and never summed
  with the resolved one;
* **same-space imports are not cross-space edges.** They are intra-repo structure,
  already carried as raw ``IMPORTS`` edges by the space that parsed them.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Literal, Optional, Tuple

from lorekeeper.models.schema import (Component,
    CrossRepoEdge,
    CrossRepoEdges,
    SymbolMatch,
)

logger = logging.getLogger(__name__)

#: Edge type for a resolved cross-space symbol reference. Distinct from
#: ``CALLS_REMOTE`` so the two edge populations are never summed as one.
SYMBOL_EDGE_TYPE: Literal["IMPORTS"] = "IMPORTS"


def package_of(qualified_name: str) -> str:
    """The package/module half of a qualified symbol name."""
    return qualified_name.rsplit(".", 1)[0] if "." in qualified_name else ""


@dataclass(frozen=True)
class SymbolImport:
    """One symbol a space imports, and the component that imports it."""

    space_id: str
    importer_qualified_name: str
    imported_qualified_name: str
    importer_component_id: Optional[str] = None

    def to_match(self) -> SymbolMatch:
        """The contract this import looks for."""
        return SymbolMatch(package=package_of(self.imported_qualified_name),
            qualified_name=self.imported_qualified_name,
        )

    @classmethod
    def from_edge(cls, space_id: str, edge: CrossRepoEdge) -> Optional["SymbolImport"]:
        """Rebuild an import from the space's own persisted edge - the re-link input.

        The shard is the only record of what a space imports once the build that
        parsed it is gone, so a reconcile reads its own edges back rather than
        re-parsing the repo. Returns None for an edge of another mechanism.
        """
        # Same guard as ClientCall.from_edge - a DOCUMENTS edge carries
        # a SymbolMatch too, and it is never re-link input for the code join.
        if edge.edge_type != SYMBOL_EDGE_TYPE:
            return None
        if not isinstance(edge.match, SymbolMatch):
            return None
        return cls(space_id=space_id,
            importer_qualified_name=edge.from_id.split("::", 1)[-1],
            imported_qualified_name=edge.match.qualified_name,
            importer_component_id=edge.from_id,
        )


def imports_from_edges(space_id: str, edges: Iterable, components: Iterable[Component] = ()
) -> List[SymbolImport]:
    """Collect a space's ``IMPORTS`` raw edges as import records.

    ``components`` binds an importer whose edge carries no ``from_id`` (an edge
    read back off a persisted knowledge base built before the ID was stamped);
    when it cannot be bound the record is still produced and the resolver reports
    the endpoint as unresolved rather than dropping the coupling silently.
    """
    ids_by_name: Dict[str, List[str]] = {}
    for component in components:
        ids_by_name.setdefault(component.qualified_name, []).append(component.id)
    for ids in ids_by_name.values():
        ids.sort()

    collected: List[SymbolImport] = []
    for edge in edges:
        if getattr(edge, "edge_type", None) != SYMBOL_EDGE_TYPE:
            continue
        bound = ids_by_name.get(edge.from_name)
        collected.append(SymbolImport(space_id=space_id,
                importer_qualified_name=edge.from_name,
                imported_qualified_name=edge.to_name,
                importer_component_id=edge.from_id or (bound[0] if bound else None),
            )
        )
    return collected


@dataclass
class SymbolLinkResult:
    """Result of resolving imports against sibling spaces' components."""

    matched_edges: List[CrossRepoEdge]
    statistics: Dict[str, int]
    #: Imports no space in scope declares. Persisted as ``CrossRepoEdge`` with no
    #: ``to_id`` so the import survives as re-link input; kept apart from
    #: ``matched_edges`` so the two populations are never summed as one.
    pending_edges: List[CrossRepoEdge] = field(default_factory=list)
    #: ``(import, [candidates])`` per import more than one space could serve. The
    #: edge takes the top of a total order; recording the rest keeps that visible.
    ambiguous_imports: List[Tuple[SymbolImport, List[str]]] = field(default_factory=list)


class SymbolLinker:
    """Resolves imports to the components other spaces declare."""

    def __init__(self, imports: Iterable[SymbolImport], components: Iterable[Component]):
        """
        Args:
            imports: The importing space's own import records.
            components: Candidate provider components. The caller scopes these to
                one hyperspace; the linker neither widens nor narrows that set.
        """
        self.imports = list(imports)
        # Keyed on the ``qualified_name`` *field*, never on the shape of the ID:
        # that is what makes the existence check survive a change to the ID scheme.
        self._providers: Dict[str, List[Tuple[str, str]]] = {}
        for component in components:
            self._providers.setdefault(component.qualified_name, []).append((component.space_id, component.id)
            )
        # Sorted so two spaces declaring one qualified name resolve to the same
        # provider on every run, rather than to whichever arrived first.
        for owners in self._providers.values():
            owners.sort()

    def link_imports_to_symbols(self) -> SymbolLinkResult:
        """Resolve every import, and report what could not be."""
        edges: List[CrossRepoEdge] = []
        pending: List[CrossRepoEdge] = []
        ambiguous: List[Tuple[SymbolImport, List[str]]] = []
        unresolved_endpoints = 0
        third_party = 0

        for record in self.imports:
            owners = [
                owner
                for owner in self._providers.get(record.imported_qualified_name, [])
                if owner[0] != record.space_id
            ]

            from_id = record.importer_component_id
            if not from_id:
                unresolved_endpoints += 1
                from_id = f"{record.space_id}::{record.importer_qualified_name}"

            if not owners:
                # No provider in scope yet. Persisted with no target so the next
                # link retries it from the shard alone.
                third_party += 1
                pending.append(CrossRepoEdge(from_id=from_id,
                    to_id=None,
                    edge_type=SYMBOL_EDGE_TYPE,
                    match=record.to_match(),
                    confidence=0.0,
                    source="ast",
                    evidence=(f"pending: import {record.imported_qualified_name} "
                        f"(no space in scope declares it)"
                    ),
                ))
                continue

            space_id, to_id = owners[0]
            if len(owners) > 1:
                ambiguous.append((record, [f"{s}::{cid}" for s, cid in owners]))
                logger.debug("Ambiguous import: %s is declared by %d spaces; took %s by total order",
                    record.imported_qualified_name, len(owners), space_id,
                )

            evidence = f"import {record.imported_qualified_name} -> {space_id}"
            if len(owners) > 1:
                evidence += f" (ambiguous: {len(owners)} spaces declare it)"

            edges.append(CrossRepoEdge(from_id=from_id,
                to_id=to_id,
                edge_type=SYMBOL_EDGE_TYPE,
                match=record.to_match(),
                # An existence check on an exact name, so a resolved edge is not a
                # guess; only the choice between duplicate declarations is.
                confidence=0.7 if len(owners) > 1 else 1.0,
                source="ast",
                evidence=evidence,
            ))

        statistics = {
            'total_imports': len(self.imports),
            'matched_imports': len(edges),
            'third_party_imports': third_party,
            'pending_imports': len(pending),
            'ambiguous_imports': len(ambiguous),
            'unresolved_endpoints': unresolved_endpoints,
            'provider_symbols': len({e.to_id for e in edges}),
            'consumer_spaces': len({e.from_id.split("::", 1)[0] for e in edges}),
        }
        return SymbolLinkResult(matched_edges=edges,
            statistics=statistics,
            pending_edges=pending,
            ambiguous_imports=ambiguous,
        )


def create_symbol_edges(imports: Iterable[SymbolImport],
    components: Iterable[Component],
    owner_space_id: Optional[str] = None,
) -> CrossRepoEdges:
    """Resolve a space's imports into cross-space edges.

    Args:
        imports: The importing space's own import records.
        components: Candidate provider components, already scoped to one
            hyperspace by the caller.
        owner_space_id: The space that owns the resulting shard, when the result is
            persistable. None for an unowned in-memory resolution.

    Returns:
        CrossRepoEdges holding the resolved symbol edges **and** the pending ones
        (``to_id is None``). An import with no provider in scope cannot be told
        from an un-ingested sibling's, so it is kept rather than dropped: the shard
        is the space's complete outbound view and its only re-link input.
    """
    result = SymbolLinker(imports, components).link_imports_to_symbols()
    stats = result.statistics

    edges = list(result.matched_edges)
    if owner_space_id is not None:
        # A shard holds one space's own edges, so pending ones are attributed to
        # its owner; an unowned in-memory resolution keeps them all.
        edges.extend(edge for edge in result.pending_edges
            if edge.from_id.split("::", 1)[0] == owner_space_id
        )
    else:
        edges.extend(result.pending_edges)

    logger.info("Symbol linking complete: %d/%d imports resolved to %d provider symbol(s) "
        "across %d consumer space(s); %d named nothing in scope and stay pending",
        stats['matched_imports'],
        stats['total_imports'],
        stats['provider_symbols'],
        stats['consumer_spaces'],
        stats['pending_imports'],
    )
    if stats['unresolved_endpoints']:
        logger.warning("  %d symbol edge(s) could not bind their importing component and fell "
            "back to the <space>::<qualified_name> form; those edges may dangle.",
            stats['unresolved_endpoints'],
        )

    return CrossRepoEdges(version="1.0",
        space_id=owner_space_id,
        edges=edges,
    )
