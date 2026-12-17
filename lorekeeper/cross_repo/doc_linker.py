"""The doc -> code join: the four-rung ladder and the ``DOCUMENTS`` population.

Three properties are inherited from the two sibling linkers, deliberately, because
each one was a bug there first:

* **consumer-side candidacy** - candidates come from the *doc* side's references
  (``source.json``), never from a code space's exposure. A target exposing 50
  routes of which a page names 2 yields 2 edges, so onboarding a well-documented
  service cannot flood the graph;
* **pending carries no ``to_id``** - an endpoint or symbol whose provider is not
  ingested yet is persisted with ``to_id=None`` and a self-describing ``match``,
  so the next pass retries from the edge alone. Nothing is inferred at query time;
* **a genuine tie is recorded, not resolved** - two spaces answering one name is
  reported in ``DocLinkResult.ties`` and the edge takes the top of a *total order*,
  never whatever the input happened to list first (``linker._route_sort_key``'s
  lesson: reversing the input used to flip an edge's target).

Two more are its own:

* **annotations are space-level and live only in fragments.** A bare service
  mention targets no component, so it is a ``DocumentedBy`` and not an edge with a
  ``to_id`` of None - which every consumer skips as *pending*. They are derived on
  every pass and written only into the inbound fragments, so there is no forward
  copy to drift out of agreement with the ladder that produced it;
* **an unresolved name is counted, never edged.** A candidate no rung resolves
  yields no edge and no annotation. The honest silence, made visible in
  ``unresolved_service_names`` - guessing was the whole failure mode rung 4 exists
  to replace with an operator-reviewed alias entry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import (Any, Callable, Dict, FrozenSet, Iterable, List, Literal, Mapping,
    NamedTuple, Optional, Protocol, Sequence, Set, Tuple,
)
from urllib.parse import urlsplit

from lorekeeper.cross_repo.linker import _fit_rank, _paths_match_fuzzy, _route_sort_key
from lorekeeper.cross_repo.route_detector import Route, normalize_path
from lorekeeper.cross_repo.symbol_linker import package_of
from lorekeeper.models.schema import (Component, CrossRepoEdge, DocumentedBy,
    HttpMatch, HyperspaceDocConfig, KnowledgeBase, PageMatch, ProvenanceSource,
    SpaceDeclarations, SymbolMatch,
)

logger = logging.getLogger(__name__)

#: The edge label for this population. Its own literal so it is never summed with
#: ``CALLS_REMOTE``/``IMPORTS`` and never re-read as a call or an import. Annotated
#: as the Literal rather than ``str`` so a typo cannot reach the persisted field
#: past the type checker.
DOC_EDGE_TYPE: Literal["DOCUMENTS"] = "DOCUMENTS"

#: The doc->doc population. Its own literal, like DOC_EDGE_TYPE, so a typo
#: cannot reach the persisted field past the type checker.
REFERENCES_REMOTE_EDGE_TYPE: Literal["REFERENCES_REMOTE"] = "REFERENCES_REMOTE"

#: Positions whose unresolved candidates feed rung 4. An unresolved url_host is
#: an external-dropped link (the base-URL class), never LLM input.
_UNRESOLVED_POSITIONS = frozenset({"code_mark", "mermaid", "mention"})

#: Every statistic this pass reports, always present and always initialised to 0.
#: The probe and ``LinkOutcome.as_stats`` read these names, so an absent key is a
#: KeyError at the call site rather than a zero - hence "always present".
_STATISTIC_KEYS = ("documents_edges_resolved",
    "documents_edges_pending",
    "documents_ties",
    "declared_associations",
    "ladder_rung1_declared",
    "ladder_rung2_alias",
    "ladder_rung3_label",
    "ladder_rung4_llm",
    "unresolved_service_names",
    "external_links_dropped",
    "endpoints_unassociated",
    "symbols_no_provider",
    "associations_unresolved",
    "unresolved_endpoints",
    # REFERENCES_REMOTE population counters; always present and init 0
    # so every doc space's status.json documents_link block carries them.
    "references_remote_resolved",
    "references_remote_pending",
    "references_remote_tombstoned",
    "references_remote_ties",
)

#: Sort order of the scoping rungs. Associations sort last because they are an
#: operator's blanket claim, and a rung that matched something *on the page* is
#: the more specific attribution for an edge that page produced.
_ORDER_DECLARED = 1
_ORDER_ALIAS = 2
_ORDER_LABEL = 3
_ORDER_ASSOCIATION = 4


@dataclass(frozen=True)
class PageReferences:
    page_id: str
    component_id: str
    tokens: FrozenSet[str]
    candidates: Tuple[Tuple[str, str], ...]      # (name, position)
    endpoints: Tuple[Tuple[str, str], ...]       # (method, path)
    symbols: Tuple[str, ...]
    links: Tuple[Tuple[str, Optional[str]], ...] # (href, page_id)


class DocSibling(NamedTuple):
    """One sibling doc space's link-relevant slice of source.json.

    Read once per pass (K membership-bounded reads, D5) and shared by three
    consumers - the REFERENCES_REMOTE resolver here, the Q14 reaper and the B6
    overlap warning in the pipeline - so the three can never disagree about
    what a sibling resolves."""

    space_id: str
    site: Optional[str]
    resolved: Mapping[str, Any]
    tombstones: Sequence[Mapping[str, Any]]
    references: Mapping[str, Any]


def page_references_from_source(space_id: str, source: Mapping[str, Any]
) -> List[PageReferences]:
    """The link input, off the manifest of record - one path for ingest and
    reconcile (the pipeline writes source.json before the link step runs)."""
    references = dict(source.get("references") or {})
    pages: List[PageReferences] = []
    for page_id in sorted(source.get("resolved") or {}):
        block = references.get(page_id) or {}
        pages.append(PageReferences(page_id=page_id,
            component_id=f"{space_id}::page.{page_id}",
            tokens=frozenset(str(t).lower() for t in (block.get("tokens") or [])),
            candidates=tuple((str(c.get("name", "")).lower(), str(c.get("position", "")))
                for c in (block.get("candidates") or []) if c.get("name")
            ),
            endpoints=tuple((str(e.get("method", "")), str(e.get("path", "")))
                for e in (block.get("endpoints") or []) if e.get("path")
            ),
            symbols=tuple(str(s) for s in (block.get("symbols") or [])),
            links=tuple((str(l.get("href", "")), l.get("page_id"))
                for l in (block.get("links") or [])
            ),
        ))
    return pages


@dataclass
class LadderDictionary:
    """Rungs 1-2's whole knowledge: what the hyperspace declares and aliases.

    Values are LISTS sorted by space id - a name two spaces declare is a
    genuine tie, recorded by the resolver, never collapsed here.
    """

    declared: Dict[str, List[str]] = field(default_factory=dict)   # name -> [space_id]
    aliases: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    # alias value -> (declared name, "human"|"llm")

    def known(self) -> FrozenSet[str]:
        return frozenset(self.declared) | frozenset(self.aliases)


def build_dictionary(declarations: Iterable[SpaceDeclarations],
    doc_config: Optional[HyperspaceDocConfig],
) -> LadderDictionary:
    dictionary = LadderDictionary()
    for declared in sorted(declarations, key=lambda d: d.space_id):
        if declared.kind == "docs" or not declared.service_name:
            continue        # a doc space is never a target; F3's rule again
        name = declared.service_name.lower()
        bucket = dictionary.declared.setdefault(name, [])
        if declared.space_id not in bucket:
            bucket.append(declared.space_id)
    for service, values in sorted((doc_config.aliases if doc_config else {}).items()):
        provenance = doc_config.alias_provenance if doc_config else {}
        for value in values:
            dictionary.aliases[str(value).lower()] = (service.lower(),
                provenance.get(value, "human"),
            )
    return dictionary


@dataclass
class DocLinkResult:
    """One doc space's whole link outcome, for its own shard and its fragments."""

    edges: List[CrossRepoEdge] = field(default_factory=list)
    #: Space-level assertions. Kept apart from ``edges`` because they are a
    #: different vocabulary, not a weaker edge: the fan-out writes them into the
    #: inbound fragments and the shard never sees them.
    annotations: List[DocumentedBy] = field(default_factory=list)
    statistics: Dict[str, int] = field(default_factory=dict)
    #: Distinct candidate names no rung resolved, deduped per hyperspace and
    #: sorted. Rung 4's input; nothing persisted depends on it.
    unresolved_names: List[str] = field(default_factory=list)
    #: ``(what was looked up, [the space ids that answered])`` for every genuine
    #: tie - ladder name, endpoint ref or symbol. Recorded, never resolved.
    ties: List[Tuple[str, List[str]]] = field(default_factory=list)


@dataclass(frozen=True)
class _Resolution:
    """One name's ladder outcome: which rung answered, and with what."""

    name: str
    order: int
    label: str                  # names the rung in an edge's evidence
    source: ProvenanceSource
    evidence: str               # the annotation's evidence, verbatim
    statistic: str              # which per-rung metric this outcome belongs to
    spaces: Tuple[str, ...]     # sorted; >1 is a tie, and takes spaces[0]


@dataclass(frozen=True)
class _Scope:
    """A space an endpoint ref on one page may resolve against, and why.

    An endpoint ref resolves *only* through one of these - the same
    no-path-only-fallback rule ``linker.py`` enforces for client calls.
    """

    space_id: str
    order: int
    label: str
    source: ProvenanceSource
    how: str                    # what matched, for the edge's evidence
    #: True when the rung that built this scope had to take ``spaces[0]`` out of a
    #: tie, so the *space* this edge resolved in is itself an arbitrary choice. It
    #: is carried this far because a guess must be visibly a guess: an edge whose
    #: target space was picked out of two identically-named services is no cleaner
    #: than one that picked between two equally-fitting routes, and the symbol path
    #: already downgrades on exactly that ambiguity. Defaults False because an
    #: association names its target space outright - the operator made the choice,
    #: so there is nothing arbitrary left to disclose.
    ambiguous: bool = False


def _shares_namespace(declared: str, imported: str) -> bool:
    """True when one dotted name is the other's ancestor, or they are equal."""
    return (declared == imported
        or declared.startswith(f"{imported}.")
        or imported.startswith(f"{declared}.")
    )


def _may_declare(declared: Optional[SpaceDeclarations], package: str) -> bool:
    """True when this space could hold a symbol in that package.

    A local mirror of ``cli._may_declare_any`` for a single package rather than an
    import: the CLI tier imports this module, so the dependency only runs one way.
    The permissive clause is the load-bearing half and is copied intact - a space
    that declares no namespace was written before the field existed, and excluding
    it would silently drop the symbols it can still provide.
    """
    if not package:
        return False
    if declared is None or not declared.package_namespaces:
        return True
    return any(_shares_namespace(namespace, package)
        for namespace in declared.package_namespaces
    )


def _first_dns_label(href: str) -> str:
    """The host's first DNS label, lowercased - the candidate a base URL yields.

    ``http://pay-svc.internal:8080/orders`` -> ``pay-svc``. Empty when the href
    carries no host at all (a relative or ``mailto:`` link), which the caller
    treats as "no host to resolve" rather than as a resolvable one.
    """
    try:
        host = urlsplit(href).hostname or ""
    except ValueError:
        return ""       # a malformed href is a dropped link, never an exception
    return host.split(".")[0].lower()


def _hostname_of(url: str) -> Optional[str]:
    """The full hostname, or None for a relative link - same-site classification
    compares whole hostnames, never first labels (two Atlassian sites share the
    label `atlassian`)."""
    if "://" not in url:
        return None
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def link_document_references(space_id: str,
    pages: Sequence[PageReferences],
    dictionary: LadderDictionary,
    *,
    declarations: Iterable[SpaceDeclarations],
    declared_associations: Mapping[str, Sequence[str]],
    collection_component_ids: Mapping[str, str],
    own_components: Sequence[Component],
    edited_at: Mapping[str, str],
    page_labels: Mapping[str, Sequence[str]],
    read_kb: Callable[[str], Optional[KnowledgeBase]],
    own_resolved: Optional[Mapping[str, Any]] = None,
    own_tombstones: Optional[Sequence[Mapping[str, Any]]] = None,
    site: Optional[str] = None,
    doc_siblings: Optional[Sequence[DocSibling]] = None,
    parents: Optional[Mapping[str, str]] = None,
) -> DocLinkResult:
    """Resolve one doc space's references into ``DOCUMENTS`` edges + annotations.

    Everything is walked in a sorted order - pages by id, names, labels, endpoint
    refs and symbol refs each as a sorted *set* - so the result is independent of
    the order ``source.json`` happened to list them in, and a duplicated candidate
    (the references block persists them un-deduped) can neither double-count nor
    produce a second edge.

    Args:
        space_id: The doc space being linked; it owns every edge produced.
        pages: Its per-page references, from ``page_references_from_source``.
        dictionary: Rungs 1-2's declared-name and alias maps.
        declarations: The *other* members of the hyperspace. Doc spaces are
            excluded from candidacy by ``kind``.
        declared_associations: ``selector canonical -> [target space id]`` (D11).
        collection_component_ids: ``space:<KEY>`` -> the collection component's
            id, for anchoring a ``space:`` association on its container.
        own_components: The doc space's own components, for ``from_id``
            resolution. Never string arithmetic when a component set is supplied.
        edited_at: ``page_id -> the page's own last-edit time``, verbatim.
        page_labels: ``page_id -> [label]``, rung 3's input (labels, not genres).
        read_kb: Reads a space's knowledge base; memoised for this call only.
        own_resolved: The doc space's own resolved page-id set, for classifying
            same-space page links as KB population (not an edge).
        own_tombstones: The doc space's own tombstone list, checked before
            siblings' (own space first, then siblings in space-id order).
        site: The doc space's Confluence wiki base URL; foreign-host links drop
            before any resolution attempt.
        doc_siblings: Pre-read sibling doc spaces; passed by the ingest hoist,
            read here otherwise (reconcile / association-refresh path).
        parents: ``page_id -> parent_page_id`` (the persisted parents map), for
            expanding tree: associations to the root's full descendant set.
    """
    result = DocLinkResult(statistics={key: 0 for key in _STATISTIC_KEYS})
    stats = result.statistics

    declared_by_space = {d.space_id: d for d in declarations}
    members = frozenset(declared_by_space)
    # Sorted so the symbol existence check walks providers in one fixed order.
    code_spaces = sorted(sid for sid, d in declared_by_space.items()
        if d.kind != "docs" and sid != space_id
    )
    service_names = {sid: (d.service_name or sid) for sid, d in declared_by_space.items()}

    kb_cache: Dict[str, Optional[KnowledgeBase]] = {}

    def _kb(target: str) -> Optional[KnowledgeBase]:
        """One read per space per call. There is no warm cache across calls."""
        if target not in kb_cache:
            kb_cache[target] = read_kb(target)
        return kb_cache[target]

    routes_cache: Dict[str, List[Route]] = {}

    def _routes(target: str) -> List[Route]:
        """A space's published contracts, rebuilt off its own route components.

        The route node *is* the contract - nothing projects it into a second
        object - so the candidate set is read back rather than re-detected.
        """
        if target not in routes_cache:
            kb = _kb(target)
            routes = [route
                for component in (kb.components if kb else [])
                if component.type == "route"
                for route in (Route.from_component(component),)
                if route is not None
            ]
            routes_cache[target] = sorted(routes, key=_route_sort_key)
        return routes_cache[target]

    # Keyed on the ``qualified_name`` *field*, never on the shape of the id, so the
    # lookup survives a change to the ID scheme. Built once: a per-page linear scan
    # is O(pages x components), which a doc space with thousands of pages pays for.
    own_by_name: Dict[str, List[str]] = {}
    for component in own_components:
        own_by_name.setdefault(component.qualified_name, []).append(component.id)
    for bound_ids in own_by_name.values():
        bound_ids.sort()

    anchors: Dict[str, Optional[str]] = {}

    def _anchor(qualified_name: str) -> Optional[str]:
        """The doc-side component an edge or annotation hangs off, or None.

        ``_EndpointIndex``'s rule, on the doc side: when a component set was
        supplied and does not hold this name, the endpoint is *unresolved* and
        the caller skips - never synthesized. That is the parse-failure case
        (ruling 33): a page whose fetch succeeded but whose parse failed keeps its
        prior references block in ``source.json`` while having no component in the
        KB, and an id composed for it would dangle. The composed fallback applies
        only when no component set was supplied at all (the in-memory tests and
        the store-wide control), where there is nothing to resolve against.
        """
        if qualified_name in anchors:
            return anchors[qualified_name]        # counted once per distinct component
        bound = own_by_name.get(qualified_name)
        if bound:
            anchors[qualified_name] = bound[0]
            return bound[0]
        stats["unresolved_endpoints"] += 1
        resolved = None if own_by_name else f"{space_id}::{qualified_name}"
        anchors[qualified_name] = resolved
        return resolved

    seen_ties: Set[Tuple[str, Tuple[str, ...]]] = set()

    def _record_tie(name: str, spaces: Sequence[str]) -> None:
        """Report a tie once per (subject, answering set) for the whole pass."""
        key = (name, tuple(spaces))
        if key in seen_ties:
            return
        seen_ties.add(key)
        result.ties.append((name, list(spaces)))
        logger.debug("Ambiguous doc reference: %s is answered by %s; took %s by total order",
            name, list(spaces), spaces[0],
        )

    def _resolve(name: str) -> Optional[_Resolution]:
        """Rung 1 then rung 2 for one name. First rung wins; None is honest."""
        spaces = dictionary.declared.get(name)
        if spaces:
            evidence = f"declared: {name} -> {spaces[0]}"
            if len(spaces) > 1:
                evidence += f" (ambiguous: {len(spaces)} spaces declare it)"
            return _Resolution(name=name, order=_ORDER_DECLARED, label="rung 1",
                source="ast", evidence=evidence, statistic="ladder_rung1_declared",
                spaces=tuple(spaces),
            )
        alias = dictionary.aliases.get(name)
        if alias is None:
            return None
        service, provenance = alias
        spaces = dictionary.declared.get(service)
        if not spaces:
            return None     # an alias for a service no space declares resolves nowhere
        # Rung 2' keeps rung 4 separately attributable: the entry is an accepted
        # LLM proposal, so the hit is the LLM rung's, not the operator's.
        if provenance == "llm":
            return _Resolution(name=name, order=_ORDER_ALIAS, label="rung 2'",
                source="llm", evidence=f"alias(llm): {name} -> {service}",
                statistic="ladder_rung4_llm", spaces=tuple(spaces),
            )
        return _Resolution(name=name, order=_ORDER_ALIAS, label="rung 2",
            source="human", evidence=f"alias: {name} -> {service}",
            statistic="ladder_rung2_alias", spaces=tuple(spaces),
        )

    # --- REFERENCES_REMOTE support: site classification and tombstone lookup ----
    own_host = _hostname_of(site) if site else None
    siblings = sorted(doc_siblings or (), key=lambda s: s.space_id)

    def _find_tombstone(page_id: str) -> Optional[Tuple[str, Mapping[str, Any]]]:
        """Own space first, then siblings in space-id order - deterministic when
        several record the same id. Page-id match, host-blind: retention errs
        long, never short (the reaper's rule, mirrored here)."""
        for owner_space, stones in [(space_id, own_tombstones or ())] + [
            (sib.space_id, sib.tombstones or ()) for sib in siblings
        ]:
            for entry in stones:
                if str(entry.get("page_id")) == page_id:
                    return owner_space, entry
        return None

    # --- Declared associations (D11) -------------------------------------------
    # Walked before the pages: a `space:` association covers every page in the
    # space, so its scope has to exist before the first page is resolved.
    scope_every_page: List[_Scope] = []
    scope_by_page: Dict[str, List[_Scope]] = {}
    claimed_associations: Set[Tuple[str, str]] = set()
    #: ``(anchor, target) -> the page id`` for every bound `page:`/`tree:` claim.
    #: Its annotation row is *deferred* past the page loop because a ladder rung on
    #: the same page asserts the same ``(from_id, to_space)`` pair with a more
    #: specific provenance, and the dedupe rule is one annotation per pair keeping
    #: the first by rung order - an association is the last rung, so the rung wins.
    #: Emitting here and deduping only within this loop is what produced two rows
    #: with conflicting provenance for one assertion. `space:` claims are not
    #: deferred: their anchor is the collection, which no page rung can collide with.
    deferred_claims: Dict[Tuple[str, str], str] = {}
    for canonical in sorted(declared_associations):
        selector, _, value = str(canonical).partition(":")
        if selector == "space":
            # The anchor is the collection component, which the caller resolved
            # from its own component set. Absent means the collection is not in
            # the KB, and inventing an id here would dangle.
            anchor = collection_component_ids.get(canonical)
        elif selector in ("page", "tree"):
            anchor = _anchor(f"page.{value}")
        else:
            anchor = None
        for target in sorted(set(declared_associations[canonical])):
            if anchor is None or target not in members:
                stats["associations_unresolved"] += 1
                continue
            scope = _Scope(space_id=target, order=_ORDER_ASSOCIATION,
                label="association", source="human", how=canonical,
            )
            if selector == "space":
                scope_every_page.append(scope)
            elif selector == "tree":
                # A tree: association scopes the root AND its
                # descendants - the descendant set is a hierarchy fact, and the
                # persisted parents map is that fact one hop earlier than the
                # contains adjacency built from it.
                children: Dict[str, List[str]] = {}
                for child, parent in (parents or {}).items():
                    children.setdefault(str(parent), []).append(str(child))
                stack, tree_pages = [value], set()
                while stack:
                    pid = stack.pop()
                    if pid in tree_pages:
                        continue
                    tree_pages.add(pid)
                    stack.extend(children.get(pid, []))
                for tree_pid in tree_pages:
                    scope_by_page.setdefault(tree_pid, []).append(scope)
            else:
                scope_by_page.setdefault(value, []).append(scope)
            if (anchor, target) in claimed_associations:
                continue
            claimed_associations.add((anchor, target))
            # Counted here rather than at emission: the statistic is the operator's
            # claims that BOUND - a real anchor and a member target - which is what
            # a `space:` claim has always counted. Its own annotation sits on the
            # collection while every page it covers carries its own rung
            # annotations, and it counts once regardless of that overlap. A page
            # claim the ladder independently confirms bound just as well;
            # suppressing its row below dedupes the *provenance* of one assertion,
            # it does not reject the claim. This also keeps
            # `declared_associations + associations_unresolved` equal to the number
            # of distinct claim pairs, which is what makes the two commensurable.
            stats["declared_associations"] += 1
            if selector == "space":
                result.annotations.append(DocumentedBy(from_id=anchor, to_space=target,
                    source="human", evidence="declared", page_edited_at=None,
                ))
            else:
                deferred_claims[(anchor, target)] = value

    unresolved: Set[str] = set()
    #: Every ``(from_id, to_space)`` pair a page rung has already asserted. The
    #: deferred association claims read it after the loop so one assertion never
    #: leaves two rows carrying different provenance.
    annotated: Set[Tuple[str, str]] = set()

    for page in sorted(pages, key=lambda p: p.page_id):
        # --- Rungs 1-2: the dictionary scan ----------------------------------
        # Tokens are intersected with what the hyperspace knows (you can only find
        # what you know, so prose words never become unresolved names); every
        # structured candidate is a candidate whether or not it is known, which is
        # exactly how an unresolved name becomes visible.
        names = sorted((page.tokens & dictionary.known())
            | {name for name, _ in page.candidates}
        )
        resolutions: List[_Resolution] = []
        resolved_names: Set[str] = set()
        for name in names:
            resolution = _resolve(name)
            if resolution is None:
                continue
            resolved_names.add(name)
            resolutions.append(resolution)

        # --- Rung 3: the page's own labels (verbatim `labels`, never `genre`) --
        # Resolved through the same dictionary, but re-stamped as rung 3 `human`
        # whichever rung answered the lookup: what a rung-3 hit attributes is the
        # operator who applied the label, not the map entry that spelled it out.
        for label in sorted({str(raw) for raw in (page_labels.get(page.page_id) or [])}):
            resolution = _resolve(label.lower())
            if resolution is None:
                continue
            resolutions.append(_Resolution(name=label, order=_ORDER_LABEL,
                label="rung 3", source="human", evidence=f"label: {label}",
                statistic="ladder_rung3_label", spaces=resolution.spaces,
            ))

        resolutions.sort(key=lambda r: (r.order, r.label, r.name))
        for resolution in resolutions:
            if len(resolution.spaces) > 1:
                _record_tie(resolution.name, list(resolution.spaces))

        # --- Unresolved names and external links, counted either way ---------
        # Counted before the anchor check: a page whose component is missing still
        # has honestly unresolved names, and dropping them would hide the very
        # thing rung 4 exists to propose an alias for.
        unresolved |= {name for name, position in page.candidates
            if position in _UNRESOLVED_POSITIONS and name not in resolved_names
        }
        # One drop per distinct external host, so the url_host candidate and the
        # link href it came from are the same drop rather than two.
        dropped: Set[str] = set()
        hostless = 0
        # A parse-failed page (carried block, no component this
        # run) emits no doc->doc edge - its from_id would dangle; the links heal at
        # the ingest where the page parses again.
        page_has_component = bool(own_by_name.get(f"page.{page.page_id}")) or not own_by_name
        seen_page_ids: Set[str] = set()
        for href, linked_page in page.links:
            if linked_page:
                if not page_has_component:
                    continue    # Ruling M5: no component → skip all doc->doc edges
                # The ladder. Foreign site -> drop; own space -> the KB
                # references field's population (not this pass's); sibling ->
                # resolved (tie by total order); tombstoned -> deleted, its own
                # counter; otherwise pending. One edge per (page, target).
                link_host = _hostname_of(href)
                if link_host and own_host and link_host != own_host:
                    label = _first_dns_label(href)
                    if label and _resolve(label) is None:
                        dropped.add(label)
                    continue
                if linked_page in (own_resolved or {}):
                    continue
                if linked_page in seen_page_ids:
                    continue
                seen_page_ids.add(linked_page)
                # Ruling M9: page-id resolution is same-site only - a page id is
                # unique per site, not globally; a foreign-site sibling whose
                # resolved map happens to contain the same numeric id would mint a
                # plausible-looking wrong edge at confidence 1.0.
                page_owners = [sib.space_id for sib in siblings
                    if sib.site == site and linked_page in (sib.resolved or {})
                ]
                if page_owners:
                    ambiguous = len(page_owners) > 1
                    if ambiguous:
                        _record_tie(f"page {linked_page}", page_owners)
                    result.edges.append(CrossRepoEdge(from_id=page.component_id,
                        to_id=f"{page_owners[0]}::page.{linked_page}",
                        edge_type=REFERENCES_REMOTE_EDGE_TYPE,
                        match=PageMatch(site=site or "", page_id=linked_page),
                        confidence=0.7 if ambiguous else 1.0, source="ast",
                        evidence=(f"page link: {href} -> {page_owners[0]}"
                            + (f" (ambiguous: {len(page_owners)} doc spaces resolve it)"
                                if ambiguous else ""
                            )
                        ),
                    ))
                    stats["references_remote_resolved"] += 1
                    continue
                found = _find_tombstone(linked_page)
                if found is not None:
                    owner_space, entry = found
                    result.edges.append(CrossRepoEdge(from_id=page.component_id,
                        to_id=None,
                        edge_type=REFERENCES_REMOTE_EDGE_TYPE,
                        match=PageMatch(site=site or "", page_id=linked_page),
                        confidence=0.0, source="ast",
                        evidence=(f"deleted: page {linked_page} "
                            f"('{entry.get('title') or ''}') left {owner_space} "
                            f"({entry.get('reason') or 'deleted_upstream'})"
                        ),
                    ))
                    stats["references_remote_tombstoned"] += 1
                    continue
                result.edges.append(CrossRepoEdge(from_id=page.component_id,
                    to_id=None,
                    edge_type=REFERENCES_REMOTE_EDGE_TYPE,
                    match=PageMatch(site=site or "", page_id=linked_page),
                    confidence=0.0, source="ast",
                    evidence=(f"pending: page {linked_page} "
                        "(no doc space in the hyperspace resolves it)"
                    ),
                ))
                stats["references_remote_pending"] += 1
                continue
            host = _first_dns_label(href)
            if not host:
                hostless += 1   # neither a page link nor a host: nothing to resolve
            elif _resolve(host) is None:
                dropped.add(host)
        dropped |= {name for name, position in page.candidates
            if position == "url_host" and name not in resolved_names
        }
        stats["external_links_dropped"] += len(dropped) + hostless

        anchor = _anchor(f"page.{page.page_id}")
        if anchor is None:
            # Ruling 33: no component, so no edge and no annotation can hang off
            # this page. Counted in `unresolved_endpoints` by `_anchor`.
            continue

        # --- Annotations: one per (page, target space), first rung wins -------
        page_scopes: Dict[str, _Scope] = {}
        for resolution in resolutions:
            target = resolution.spaces[0]
            if target in page_scopes:
                continue        # an earlier rung already claimed this pair
            page_scopes[target] = _Scope(space_id=target, order=resolution.order,
                label=resolution.label, source=resolution.source,
                how=resolution.evidence,
                # More than one space answered the name and the resolver took the
                # first by total order, so every edge this scope produces inherits
                # that arbitrary choice.
                ambiguous=len(resolution.spaces) > 1,
            )
            result.annotations.append(DocumentedBy(from_id=anchor, to_space=target,
                source=resolution.source, evidence=resolution.evidence,
                page_edited_at=edited_at.get(page.page_id),
            ))
            annotated.add((anchor, target))
            stats[resolution.statistic] += 1
        for scope in scope_every_page + scope_by_page.get(page.page_id, []):
            page_scopes.setdefault(scope.space_id, scope)
        scopes = sorted(page_scopes.values(),
            key=lambda s: (s.order, s.label, s.how, s.space_id),
        )

        # --- Endpoint refs: only within the page-associated services ---------
        endpoints = sorted(set(page.endpoints))
        if not scopes:
            # No association at all: not a candidate anywhere. No edge, and the
            # ref is counted rather than matched store-wide by path.
            stats["endpoints_unassociated"] += len(endpoints)
            endpoints = []
        for method, path in endpoints:
            call_path = normalize_path(path)
            candidates: List[Tuple[Tuple[Any, ...], Route, _Scope]] = []
            for scope in scopes:
                for route in _routes(scope.space_id):
                    if (method and route.method.upper() not in ("ALL", method.upper())):
                        continue
                    if not _paths_match_fuzzy(call_path, normalize_path(route.path)):
                        continue
                    candidates.append((_fit_rank(call_path, route) + _route_sort_key(route),
                        route, scope,
                    ))
            candidates.sort(key=lambda c: c[0])
            if not candidates:
                # The identity resolved but exposes no such route: a known
                # contract waiting for its other half, not a licence to look the
                # path up store-wide.
                scope = scopes[0]
                service = service_names.get(scope.space_id)
                result.edges.append(CrossRepoEdge(from_id=anchor, to_id=None,
                    edge_type=DOC_EDGE_TYPE,
                    match=HttpMatch(service=service, method=method, path=path),
                    confidence=0.0, source=scope.source,
                    evidence=(f"pending: {scope.label} ({scope.how}): {method} {path} "
                        f"(no matching route in {service})"
                    ),
                ))
                stats["documents_edges_pending"] += 1
                continue
            key, route, scope = candidates[0]
            # Only an equal *fit* is a genuine tie. A worse-fitting candidate is not
            # ambiguous with the winner, it is simply worse - `_fit_rank`'s first two
            # elements are the fit, the rest is only what makes the pick reproducible.
            fit = key[:2]
            tied = [other for other_key, other, _ in candidates if other_key[:2] == fit]
            if len(tied) > 1:
                _record_tie(f"{method} {path}", sorted({other.space_id for other in tied}))
            # Two independent guesses, one confidence. The route pick is ambiguous
            # when the fit ties; the *scope* is ambiguous when the ladder name it
            # came from was answered by more than one space, in which case a sibling
            # service may expose the identical route and this edge points into an
            # arbitrarily chosen one of them. Only the route tie is recorded as a
            # tie - the scope's was already recorded under the ladder name, and
            # recording it twice would double-count `documents_ties`.
            ambiguous = len(tied) > 1 or scope.ambiguous
            result.edges.append(CrossRepoEdge(from_id=anchor,
                # The ROUTE component, never the handler: renaming or splitting
                # the handler leaves the contract - and this edge - untouched.
                to_id=route.route_component_id or f"{route.space_id}::{route.qualified_name}",
                edge_type=DOC_EDGE_TYPE,
                match=HttpMatch(service=service_names.get(route.space_id),
                    method=method, path=path,
                ),
                confidence=0.7 if ambiguous else 1.0, source=scope.source,
                evidence=f"{scope.label} ({scope.how}): {method} {path} -> {route.path}",
            ))
            stats["documents_edges_resolved"] += 1

        # --- Symbol refs: exact qualified-name existence, hyperspace-wide -----
        # Not scoped by page association: a symbol name is globally unambiguous in
        # a way a path is not, so the check is existence, never a fuzzy match.
        for symbol in sorted(set(page.symbols)):
            package = package_of(symbol)
            owners: List[Tuple[str, str]] = []
            for target in code_spaces:
                if not _may_declare(declared_by_space.get(target), package):
                    continue
                kb = _kb(target)
                owners.extend((target, component.id)
                    for component in (kb.components if kb else [])
                    if component.qualified_name == symbol
                )
            owners.sort()
            if not owners:
                result.edges.append(CrossRepoEdge(from_id=anchor, to_id=None,
                    edge_type=DOC_EDGE_TYPE,
                    match=SymbolMatch(package=package, qualified_name=symbol),
                    confidence=0.0, source="ast",
                    evidence=(f"pending: symbol {symbol} "
                        f"(no space in scope declares it)"
                    ),
                ))
                stats["symbols_no_provider"] += 1
                continue
            owning_spaces = sorted({owner for owner, _ in owners})
            ambiguous = len(owning_spaces) > 1
            if ambiguous:
                _record_tie(symbol, owning_spaces)
            owner, to_id = owners[0]
            evidence = f"symbol {symbol} -> {owner}"
            if ambiguous:
                evidence += f" (ambiguous: {len(owning_spaces)} spaces declare it)"
            result.edges.append(CrossRepoEdge(from_id=anchor, to_id=to_id,
                edge_type=DOC_EDGE_TYPE,
                match=SymbolMatch(package=package, qualified_name=symbol),
                confidence=0.7 if ambiguous else 1.0, source="ast",
                evidence=evidence,
            ))
            stats["documents_edges_resolved"] += 1

    # --- The deferred page-anchored association rows ---------------------------
    # Every bound `page:`/`tree:` claim no rung on that page already asserted, in
    # claim order so the output does not depend on a dict's. A claim whose page is
    # not in `pages` at all (a stale selector, or a page this pass did not resolve)
    # still lands: it bound, and its anchor was checked against the component set.
    for claim_anchor, claim_target in sorted(deferred_claims):
        if (claim_anchor, claim_target) in annotated:
            continue        # a rung on that page asserts this pair more specifically
        result.annotations.append(DocumentedBy(from_id=claim_anchor,
            to_space=claim_target, source="human", evidence="declared",
            page_edited_at=edited_at.get(deferred_claims[(claim_anchor, claim_target)]),
        ))

    result.unresolved_names = sorted(unresolved)
    stats["unresolved_service_names"] = len(result.unresolved_names)
    result.ties.sort()
    # The populations never merge: page ties are REFERENCES_REMOTE's, the
    # rest are the doc->code join's. One result list, partitioned by the
    # subject shape ("page <id>" is this pass's own composition).
    page_ties = sum(1 for name, _ in result.ties if name.startswith("page "))
    stats["references_remote_ties"] = page_ties
    stats["documents_ties"] = len(result.ties) - page_ties
    return result


class AliasProposer(Protocol):
    """Rung 4's interface (A7): proposes alias-map entries, never edges."""

    def propose(self, unresolved: Sequence[str], declared_names: Sequence[str]
    ) -> Mapping[str, str]:
        """unresolved name -> the declared service it aliases (subset ok)."""
        ...


def names_needing_proposals(unresolved: Sequence[str],
    doc_config: Optional[HyperspaceDocConfig],
    existing_proposals: Mapping[str, Any],
) -> List[str]:
    """Once per distinct name per hyperspace: minus names already aliased and
    names already proposed. Delete the proposals file and nothing breaks - no
    persisted edge depends on this rung."""
    aliased = {value.lower() for values in (doc_config.aliases if doc_config else {}).values()
        for value in values
    }
    proposed = {str(name).lower() for name in existing_proposals}
    return [name for name in unresolved
        if name.lower() not in aliased and name.lower() not in proposed
    ]
