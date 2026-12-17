"""
Cross-repository linker: matches outbound client calls to the routes that serve them.

A ``ClientCall`` names a service and a path, a ``Route`` declares a service's path,
and a match produces a ``CALLS_REMOTE`` edge between two real component IDs - from
the calling function to the **route component** that serves it, with the
handler one ``HANDLED_BY`` hop beyond. Candidates are the caller's own references,
never a callee's exposure: a target exposing 50 routes of which 2 are called yields
2 edges.

Six things this pass used to get wrong, each of which produced an edge a
traversal would either follow to nowhere or follow to the wrong place:

* **endpoints were synthesized**, ``f"{space_id}::{qualified_name}"``, which stops
  being a real component ID the moment the extractor appends anything to it (a
  signature discriminator, so overloads do not collide). Every edge then
  dangles. Endpoints are now *resolved*, never built - see ``_EndpointIndex``;
* **a contradicting identity was ignored**: when the named service had no matching
  route the code fell through to a store-wide path lookup, so a call to
  ``http://payment-service/api/users`` could produce an edge into
  ``billing-service`` at confidence 0.7. There is no path-only fallback any more;
  an identity that resolves but finds no route yields a *pending* edge;
* **no same-space guard**, so a call could match a route in an unrelated space or
  in its own - an intra-space ``CALLS_REMOTE`` contradicting the intra-repo
  ``CALLS`` graph, while candidates are scoped to *other* spaces;
* **the fuzzy path comparison was on a dead branch** and the index was built by a
  different normalizer than the lookup, so parameterized routes never matched.
  There is now one normalizer (``route_detector.normalize_path``) and every
  candidate goes through the segment comparison;
* **the normalizer corrupted typed converters** by substituting ``:param`` before
  ``<...>``, and never stripped query strings. Both fixed in ``normalize_path``;
* **the result was order-dependent**: ``routes[0]`` with ordering inherited from
  ``list_spaces()``, so reversing the input flipped an edge's target. Candidates
  are now ranked by a total order and a genuine tie is *recorded* rather than
  silently resolved to whatever arrived first.
"""

import logging
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Tuple
from dataclasses import dataclass, field

from lorekeeper.models.schema import Component, CrossRepoEdge, CrossRepoEdges, HttpMatch
from lorekeeper.cross_repo.route_detector import Route, normalize_path
from lorekeeper.cross_repo.client_detector import ClientCall, render_http_target

if TYPE_CHECKING:
    from lorekeeper.seams.join import HostResolution

logger = logging.getLogger(__name__)

#: Resolves one placeholder-host call to a rebuilt contract (or a recorded failure),
#: or None when there was nothing to attempt. Supplied by whoever read the caller's
#: configuration and its infra siblings' contracts; the linker only consults it.
HostResolver = Callable[[ClientCall, HttpMatch], Optional["HostResolution"]]


@dataclass
class LinkResult:
    """Result of linking client calls to routes."""
    matched_edges: List[CrossRepoEdge]
    unmatched_calls: List[ClientCall]
    statistics: Dict[str, int]
    #: Calls whose target service resolved but whose route did not. Persisted as
    #: ``CrossRepoEdge`` with no ``to_id`` so the seam is not lost
    #: and can resolve later, instead of being guessed at by path alone.
    pending_edges: List[CrossRepoEdge] = field(default_factory=list)
    #: Two kinds of entry. A **route tie**: more than one equally-ranked candidate
    #: route, as ``(call, [candidate route descriptions])`` - the edge is still
    #: emitted for the top-ranked candidate; this is what makes the ambiguity
    #: visible rather than hidden behind an arbitrary index. An **identity tie**:
    #: two rungs of the Kubernetes DNS ladder name two different
    #: spaces, as ``(call, [space ids])`` - no edge is emitted at all, only a
    #: pending one carrying the ambiguity, because which *service* is meant is not
    #: a choice a total order may make.
    ambiguous_calls: List[Tuple[ClientCall, List[str]]] = field(default_factory=list)
    #: Calls whose host is a placeholder (``${ORDER_SERVICE_URL}``,
    #: ``{url}``, ``{expr}``). Pending-shaped - no ``to_id``, confidence 0.0 - but a
    #: population of their own: a pending edge's identity resolved and only the
    #: route is missing, while here the identity is *a variable nobody has read
    #: yet*. They used to sit in ``unmatched_calls`` beside relative paths and
    #: local hosts, so "no identity at all" and "an identity not yet known" were
    #: one number and the hole was lost.
    placeholder_edges: List[CrossRepoEdge] = field(default_factory=list)
    #: Placeholder-host calls a resolver rebuilt AND a route matched: resolved
    #: `CALLS_REMOTE` edges with `source="inferred"`, also in `matched_edges` - this is
    #: the subset, so the literal population (`matched_edges` minus these) is countable
    #: apart and never moves.
    inferred_edges: List[CrossRepoEdge] = field(default_factory=list)


class _EndpointIndex:
    """Resolves a (space, qualified name) edge endpoint to a real component ID.

    Resolution is keyed on the ``Component.space_id`` and
    ``Component.qualified_name`` *fields*, never on the shape of
    ``Component.id``. That is what makes it survive a change to the ID scheme:
    the extractor appends ``#<arity>[:<hash>]`` to callable IDs, so
    ``f"{space}::{qualified_name}"`` no longer names anything, but the fields the
    lookup uses are unchanged.

    Two sources feed it, and they are the same resolution done at different
    times:

    * a record that already carries its endpoint ID - stamped by the owning space
      at ingest while its components were in memory, or read off the route node
      itself (the production path);
    * an explicit component set handed to the linker, for callers that hold
      components but un-annotated records (the benchmark probe, and tests).
    """

    def __init__(self, components: Optional[Iterable[Component]] = None):
        self._by_name: Dict[Tuple[str, str], List[str]] = {}
        for component in components or ():
            key = (component.space_id, component.qualified_name)
            self._by_name.setdefault(key, []).append(component.id)
        # Sorted so a component set that legitimately holds two components with
        # the same qualified name (an overload, which the ID discriminator keeps
        # distinct) resolves to the same one on every run.
        for ids in self._by_name.values():
            ids.sort()

    def __len__(self) -> int:
        return len(self._by_name)

    def resolve(self, space_id: str, qualified_name: str, carried_id: Optional[str] = None
    ) -> Tuple[str, bool]:
        """Resolve one endpoint.

        Args:
            space_id: Owning space of the endpoint.
            qualified_name: Endpoint's qualified name within that space.
            carried_id: ID the seam record already carries, if any.

        Returns:
            ``(component_id, resolved)``. ``resolved`` is False when neither the
            record nor the component set could name a component, in which case
            the legacy ``<space>::<qualified_name>`` form is returned so an edge
            is still produced - but the caller can count how many endpoints are
            unverified rather than assuming they are all real.
        """
        if carried_id:
            return carried_id, True

        candidates = self._by_name.get((space_id, qualified_name))
        if candidates:
            return candidates[0], True

        return f"{space_id}::{qualified_name}", False


class CrossRepoLinker:
    """Links client calls to service routes across repositories."""

    def __init__(self,
        routes: List[Route],
        client_calls: List[ClientCall],
        space_id_to_service_name: Optional[Dict[str, str]] = None,
        components: Optional[Iterable[Component]] = None,
        host_resolver: Optional[HostResolver] = None,
        namespaces: Iterable[str] = (),
        infra_spaces: Iterable[str] = (),
    ):
        """
        Initialize linker.

        Args:
            routes: Candidate routes. The caller is responsible for having
                already scoped these to one hyperspace - the linker
                will not widen that set, but it does not narrow it either.
            client_calls: Client calls to resolve.
            space_id_to_service_name: Optional mapping of space IDs to the service
                name a URL would address them by. Defaults to the space ID.
            components: Optional component set used to resolve seam endpoints to
                real component IDs when the records do not carry them.
            host_resolver: Consulted for a placeholder-host call only.
                A rebuilt contract is matched like a literal one; the edge keeps the
                call's contract as written, so a re-link re-resolves it.
            namespaces: The Kubernetes namespaces the hyperspace's infra
                spaces declare. The only labels the DNS ladder's rung 3 may strip;
                empty (the default) means a namespace-qualified host never
                collapses, which is every existing caller's behaviour.
            infra_spaces: Spaces that answer here only for a gateway
                hostname. They are offered for the host as written and never
                for a DNS form: the infra space is never the target of a call to a
                Kubernetes service name - the code space whose name matches is.
        """
        # Sorted so neither index construction nor candidate ranking can inherit
        # the arrival order of `storage.list_spaces()`. This is the root of the
        # non-determinism: with an unsorted input, two runs over the same corpus
        # produced different edge *targets*, not merely a different edge order.
        self.routes = sorted(routes, key=_route_sort_key)
        self.client_calls = list(client_calls)
        self.space_id_to_service_name = space_id_to_service_name or {}
        self.endpoints = _EndpointIndex(components)
        self.host_resolver = host_resolver
        self.namespaces: set[str] = {ns.lower() for ns in namespaces if ns}
        self.infra_spaces: set[str] = set(infra_spaces)
        self._build_service_route_index()
        # The names an in-scope space answers to, routes or not: a rebuilt host is
        # pending only when it IS one of them; a value naming none is no sibling's.
        self._known_services = {
            self._service_name_of(space_id) for space_id in self.space_id_to_service_name
        } | set(self.service_route_index)

    def _service_name_of(self, space_id: str) -> str:
        """Service name a URL would address this space by, lowercased.

        Hostnames are case-insensitive, and ``extract_service_from_url`` returns
        the host lowercased, so the index has to be keyed the same way or a
        mixed-case space ID never matches its own calls.
        """
        return self.space_id_to_service_name.get(space_id, space_id).lower()

    def _build_service_route_index(self) -> None:
        """Build index: service_name -> {normalized path -> routes}"""
        self.service_route_index: Dict[str, Dict[str, List[Route]]] = {}

        for route in self.routes:
            service_name = self._service_name_of(route.space_id)
            by_path = self.service_route_index.setdefault(service_name, {})
            by_path.setdefault(normalize_path(route.path), []).append(route)
        # Which spaces answer to each declared name - every space the
        # caller named, plus every space a route came from (whose name defaults to
        # its id). What the DNS ladder asks of a rung is "does this name a declared
        # service, and whose", not "does it have routes": a rung naming a service
        # with no matching route is still that rung's win, and goes pending there.
        self._spaces_by_name: Dict[str, set[str]] = {}
        for space_id in set(self.space_id_to_service_name) | {r.space_id for r in self.routes}:
            self._spaces_by_name.setdefault(self._service_name_of(space_id), set()).add(space_id)

    def link_calls_to_routes(self) -> LinkResult:
        """
        Link all client calls to their target routes.

        Returns:
            LinkResult with matched edges, pending edges and statistics
        """
        edges: List[CrossRepoEdge] = []
        pending: List[CrossRepoEdge] = []
        placeholders: List[CrossRepoEdge] = []
        inferred: List[CrossRepoEdge] = []
        unmatched: List[ClientCall] = []
        ambiguous: List[Tuple[ClientCall, List[str]]] = []
        unresolved_endpoints = 0
        dns_forms = 0

        for call in self.client_calls:
            match = call.to_match()
            # A placeholder host the resolver rebuilt is matched on the REBUILT
            # contract - the identity a literal on either side, or a provider, put
            # where the hole was - while the edge keeps `match`, the contract as the
            # call wrote it: the shard is the call's re-link input, and a persisted
            # literal would never be re-resolved when the value behind it changes.
            resolution = (self.host_resolver(call, match)
                if self.host_resolver is not None and match.placeholder else None
            )
            lookup = (resolution.match
                if resolution is not None and resolution.match is not None else match
            )
            # The Kubernetes DNS ladder - on the REBUILT host, not on
            # `match.service`: the host a placeholder resolved to is the one the
            # caller meant, and the call's own contract is what the edge keeps).
            service_name, rung, identity_tie = self._resolve_identity(lookup.service, call.space_id
            )

            from_id, from_ok = self.endpoints.resolve(call.space_id, call.caller_qualified_name, call.caller_component_id
            )
            if not from_ok:
                unresolved_endpoints += 1

            if identity_tie:
                # Two rungs name two different spaces (`a.ns` declared by one, `a` by
                # another). Neither is picked: picking is how a wrong edge is born.
                # Recorded beside the route ties, and kept as a pending seam so the
                # call is not lost from the owner's complete outbound view.
                ambiguous.append((call, identity_tie))
                logger.debug("Ambiguous identity: %s names %s through different rungs",
                    lookup.service, ", ".join(identity_tie),
                )
                pending.append(CrossRepoEdge(from_id=from_id,
                    to_id=None,
                    edge_type="CALLS_REMOTE",
                    match=match,
                    confidence=0.0,
                    source="heuristic",
                    evidence=(f"pending: {match.method} {render_http_target(match)} "
                        f"(ambiguous identity: '{lookup.service}' names "
                        f"{', '.join(identity_tie)} through different kubernetes dns rungs)"
                    ),
                ))
                continue

            # Fix round 1: the infra exclusion has to reach the route lookup too. A
            # gateway named after the service shares the index entry, so excluding it
            # only when the rung was chosen still let its route win by total order.
            matched_route, tied = self._find_matching_route(lookup, call.space_id, service_name,
                excluded_spaces=self.infra_spaces if rung > 1 else frozenset(),
            )
            # Each branch below adds at most one edge for this call; the sizes say
            # which population it landed in, so the chain can be stamped after.
            sizes = (len(edges), len(pending), len(placeholders))
            if matched_route is not None:
                if tied:
                    ambiguous.append((call, [_describe(r) for r in (matched_route, *tied)])
                    )
                    logger.debug("Ambiguous: %s %s has %d indistinguishable routes in %s; "
                        "took %s by total order",
                        call.method, call.url_pattern, len(tied) + 1,
                        matched_route.space_id, matched_route.handler_qualified_name,
                    )

                # The target is the **route**, not the handler. A route is
                # what the caller addressed; the handler is an implementation detail
                # one HANDLED_BY hop away. Aiming the edge at the handler made every
                # handler rename look like a deleted endpoint, and made the answer to
                # "who calls GET /api/x?" depend on a symbol no caller ever named.
                # Still *resolved* against the component set / the ID the record
                # carries, never synthesized: see _EndpointIndex.
                to_id, to_ok = self.endpoints.resolve(matched_route.space_id,
                    matched_route.qualified_name,
                    matched_route.route_component_id,
                )
                if not to_ok:
                    unresolved_endpoints += 1

                evidence = (f"{match.method} {render_http_target(match)} -> {matched_route.path}"
                )
                if tied:
                    evidence += f" (ambiguous: {len(tied) + 1} indistinguishable routes)"
                if resolution is not None:
                    evidence += f"; {resolution.evidence}"
                if rung > 1:
                    evidence += f" via kubernetes dns form: {match.service}"
                    dns_forms += 1

                confidence = self._calculate_confidence(matched_route, service_name, ambiguous=bool(tied)
                )
                # A rung weaker than a repository's own value caps the score.
                if resolution is not None and resolution.confidence_cap is not None:
                    confidence = min(confidence, resolution.confidence_cap)
                edge = CrossRepoEdge(from_id=from_id,  # kept to collect `inferred`
                    to_id=to_id,
                    edge_type="CALLS_REMOTE",
                    match=match,
                    confidence=confidence,
                    source="inferred" if resolution is not None else "heuristic",
                    resolved_by=resolution.rung if resolution is not None else None,
                    evidence=evidence,
                )
                edges.append(edge)
                if resolution is not None:
                    inferred.append(edge)
            elif service_name and resolution is not None and service_name in self._known_services:
                # Rebuilt to the name of an in-scope space that has no such route:
                # pending like any identity-known call, but its
                # contract is still the hole, so a re-link retries the whole resolution
                # rather than a literal frozen at this pass.
                pending.append(CrossRepoEdge(from_id=from_id,
                    to_id=None,
                    edge_type="CALLS_REMOTE",
                    match=match,
                    confidence=0.0,
                    source="inferred",
                    evidence=(f"pending: {match.method} {render_http_target(match)} "
                        f"(service '{service_name}' has no matching route in scope); "
                        f"{resolution.evidence}; {resolution.tried_text}"
                    ),
                ))
            elif service_name and resolution is None:  # literal hosts only
                # The identity resolved; only the route is missing - because the
                # serving space has not been ingested, or is outside this
                # hyperspace, or exposes no such path. That is a seam waiting to
                # resolve, not a licence to guess at one by path alone.
                pending.append(CrossRepoEdge(from_id=from_id,
                    to_id=None,
                    edge_type="CALLS_REMOTE",
                    match=match,
                    confidence=0.0,
                    source="heuristic",
                    evidence=(f"pending: {match.method} {render_http_target(match)} "
                        f"(service '{service_name}' has no matching route in scope)"
                        + (f" via kubernetes dns form: {match.service}" if rung > 1 else "")
                    ),
                ))
            elif match.placeholder:
                # No identity, but not *no* information - the host is a
                # hole that names the variable it would be read from. Recorded as
                # an unresolved seam carrying it, never resolved here: guessing a
                # service from a variable name is how a wrong edge is born. The
                # seam and its hole are read off the AST, so the source is `ast`
                # (the topic linker's precedent for a placeholder site).
                placeholders.append(CrossRepoEdge(from_id=from_id,
                    to_id=None,
                    edge_type="CALLS_REMOTE",
                    match=match,
                    confidence=0.0,
                    source="ast",
                    # A resolution that was attempted says what it tried
                    # (or which literals tied); one never attempted keeps U1's text.
                    evidence=_placeholder_evidence(match, resolution, service_name)
                    # Where an anonymous host came from at runtime.
                    + (f"; host from {match.url_origin}" if match.url_origin else ""),
                ))
            else:
                unmatched.append(call)
                logger.debug("Unmatched call (no service identity): %s %s from %s",
                    call.method, call.url_pattern, call.caller_qualified_name,
                )
            # The chain the resolution walked, as a field beside the evidence: parsed
            # here, once, from the resolution itself (never back out of the evidence
            # text, and never at query time). A tie's evidence names the literals but
            # not the chain, so the field is the only place that says what was tried.
            if resolution is not None:
                for population, size in zip((edges, pending, placeholders), sizes):
                    if len(population) > size:
                        population[-1].tried = list(resolution.tried)

        statistics = {
            'total_calls': len(self.client_calls),
            'matched_calls': len(edges),
            'pending_calls': len(pending),
            'placeholder_calls': len(placeholders),
            'placeholder_resolved': len(inferred),
            'unmatched_calls': len(unmatched),
            'ambiguous_calls': len(ambiguous),
            # Matched calls whose host resolved through rung 2 or 3 of the
            # Kubernetes DNS ladder - a namespace-qualified or `.svc` form.
            'kubernetes_dns_forms': dns_forms,
            'unresolved_endpoints': unresolved_endpoints,
            'total_routes': len(self.routes),
            'match_rate': len(edges) / len(self.client_calls) if self.client_calls else 0
        }

        return LinkResult(matched_edges=edges,
            unmatched_calls=unmatched,
            statistics=statistics,
            pending_edges=pending,
            ambiguous_calls=ambiguous,
            placeholder_edges=placeholders,
            inferred_edges=inferred,
        )

    def _resolve_identity(self, host: Optional[str], caller_space_id: str
    ) -> Tuple[Optional[str], int, List[str]]:
        """The name a host is looked up under, the rung that named it, and any tie.

        Walks ``candidate_identities`` and takes the first rung whose name
        some *other* space declares. Rungs 2 and 3 never offer an infra space (it
        answers for a gateway hostname as written, TD26). When a later rung names a
        space the winning rung does not, the host is a tie between them: returned
        as the sorted space list, and the caller records it rather than picking.

        Returns:
            ``(name, rung, tie)``. With no rung naming anyone, ``(host, 1, [])`` -
            the pre-U8 lookup, so pending/unmatched behave exactly as before.
        """
        if not host:
            return host, 1, []
        hits: List[Tuple[str, int, set[str]]] = []
        for name, rung in candidate_identities(host, self.namespaces):
            owners = self._spaces_by_name.get(name, set()) - {caller_space_id}
            if rung > 1:
                owners -= self.infra_spaces
            if owners:
                hits.append((name, rung, owners))
        if not hits:
            return host, 1, []
        name, rung, owners = hits[0]
        named = set().union(*(o for _, _, o in hits))
        if named != owners:
            return name, rung, sorted(named)
        return name, rung, []

    def _find_matching_route(self, match: HttpMatch, caller_space_id: str,
        service_name: Optional[str] = None,
        excluded_spaces: AbstractSet[str] = frozenset(),
    ) -> Tuple[Optional[Route], List[Route]]:
        """
        Find the route that matches a client call, plus any it cannot be told from.

        There is deliberately **no path-only fallback**. Matching turns on the
        service identity, not just the path: at several hundred repos a path like
        ``GET /api/users/{id}`` recurs in dozens of unrelated repos, so a
        path-only match is not a weaker version of a real match - it is a
        different, unrelated edge. When the identity does not resolve the call is
        reported unmatched; when it resolves but no route does, the caller emits a
        pending edge.

        Args:
            match: The contract the call looks for
            caller_space_id: Space making the call, excluded from the candidates
            service_name: The name the call is looked up under - the DNS ladder's
                pick. Defaults to ``match.service``, the host as written.
            excluded_spaces: Spaces whose routes are never candidates - the infra
                spaces, for a call the DNS ladder resolved past rung 1.

        Returns:
            ``(best, tied)``. ``best`` is None when nothing matches. ``tied`` holds
            the other candidates that scored *identically* on the discriminating
            part of the rank - a real ambiguity. Candidates that merely also
            matched are not in it: a call to ``/trainfoods/{tripId}`` fuzzily
            matches ``/trainfoods/welcome`` too, but the exact match to
            ``/trainfoods/{tripId}`` is strictly better, so that is not ambiguous
            and must not be scored as though it were.
        """
        service = service_name if service_name is not None else match.service
        if not service:
            return None, []

        service_routes = self.service_route_index.get(service)
        if not service_routes:
            return None, []

        call_path = normalize_path(match.path)
        matches: List[Route] = []
        for route_path, routes in service_routes.items():
            if not _paths_match_fuzzy(call_path, route_path):
                continue
            for route in routes:
                # Candidates come from the *other* spaces: a route in the caller's
                # own space is an intra-repo call the CALLS graph already holds, so
                # a CALLS_REMOTE for it would contradict that graph.
                if route.space_id == caller_space_id:
                    continue
                if route.space_id in excluded_spaces:
                    continue
                if self._methods_match(match.method, route.method):
                    matches.append(route)

        if not matches:
            return None, []

        ranked = sorted(matches, key=lambda r: _candidate_rank(call_path, r))
        best = ranked[0]
        best_fit = _fit_rank(call_path, best)
        tied = [r for r in ranked[1:] if _fit_rank(call_path, r) == best_fit]
        return best, tied

    def _methods_match(self, call_method: str, route_method: str) -> bool:
        """Check if HTTP methods match."""
        call_method = call_method.upper()
        route_method = route_method.upper()

        if call_method == route_method:
            return True

        # Some frameworks use 'ALL' to mean any method
        if route_method == 'ALL':
            return True

        return False

    def _calculate_confidence(self,
        route: Route,
        service_name: Optional[str],
        ambiguous: bool = False,
    ) -> float:
        """
        Calculate confidence score for a match.

        The scale has only two values now, because the ways a match could be weak
        have been removed rather than discounted. A match is reachable *only*
        through the service index and *only* past a method check, so service and
        method always agree - the old additive score kept adding 0.3 for "the
        service matched" and 0.2 for "the method matched" on conditions that can no
        longer be false, which made 0.7 look like a legitimate weaker match when it
        was in fact the score of a path-only guess into an unnamed service.

        What remains genuinely uncertain is *which* of several indistinguishable
        routes is meant, so that - and only that - is scored below a clean match: a
        guess must be visibly a guess.

        Args:
            route: Matched route
            service_name: Identity the call's template named
            ambiguous: Whether another candidate fit equally well

        Returns:
            1.0 for a service-matched, method-matched, unambiguous edge; 0.7 when
            the choice between equally-fitting routes was arbitrary. (A pending
            edge is scored 0.0 by its caller - it has no target to be confident in.)
        """
        assert service_name == self._service_name_of(route.space_id), ("a match must come from the service index, never from a path-only lookup"
        )
        return 0.7 if ambiguous else 1.0


def _placeholder_evidence(match: HttpMatch,
    resolution: Optional["HostResolution"],
    rebuilt_service: Optional[str],
) -> str:
    """Why a placeholder-host call is still a placeholder edge.

    Never attempted (no resolver, or a hole naming no variable): U1's text. Attempted
    and failed: the resolution's own account (a tie, no value, a value naming no
    service). Rebuilt to a host no in-scope space declares: an unresolved seam, not a
    pending one - the identity is a value read from configuration, and no sibling of
    this hyperspace is that service - with the chain that produced it.
    """
    if resolution is None:
        return (f"unresolved: {match.method} {render_http_target(match)} - host is "
            f"the placeholder {match.placeholder}, no literal identity"
        )
    if resolution.match is None or not rebuilt_service:
        return resolution.evidence
    return (f"unresolved: {match.method} {render_http_target(match)} - rebuilt host "
        f"'{rebuilt_service}' names no sibling ({resolution.evidence}); {resolution.tried_text}"
    )
#: The cluster-DNS suffixes rung 2 strips, longest first so
#: `.svc.cluster.local` is never left as `.svc.cluster.local` minus `.svc`.
KUBERNETES_DNS_SUFFIXES: Tuple[str, ...] = (".svc.cluster.local", ".svc")


def candidate_identities(host: str, namespaces: AbstractSet[str]) -> List[Tuple[str, int]]:
    """The names a host may address a service by, with the rung each came from.

    The Kubernetes DNS ladder. A caller in a cluster writes
    ``ts-order-service``, ``ts-order-service.train-ticket``,
    ``ts-order-service.train-ticket.svc`` or ``...svc.cluster.local`` (a port is
    already gone - ``urlsplit`` drops it). The rungs, in order:

    1. the host as written;
    2. the host with a trailing ``.svc.cluster.local`` or ``.svc`` removed;
    3. the result of (2) with its last label removed, **only** when that label is
       in ``namespaces`` - the namespaces an infra sibling declares. Never
       otherwise: ``payment.internal`` is a domain, not ``payment`` in a namespace,
       and stripping an undeclared label would invent an identity.

    Nothing else - no fuzzy suffix trimming, no "first label" guess. A rung that
    yields the same name as the one before it is not repeated.

    Args:
        host: The host as the caller wrote it (lowercased by ``urlsplit``).
        namespaces: Declared namespaces, lowercased.
    """
    rungs: List[Tuple[str, int]] = [(host, 1)]
    stripped = host
    for suffix in KUBERNETES_DNS_SUFFIXES:
        if host.endswith(suffix) and len(host) > len(suffix):
            stripped = host[: -len(suffix)]
            rungs.append((stripped, 2))
            break
    head, dot, label = stripped.rpartition(".")
    if dot and head and label.lower() in namespaces:
        rungs.append((head, 3))
    return rungs


def _paths_match_fuzzy(path1: str, path2: str) -> bool:
    """Check if two normalized paths match, treating ``*`` as a single-segment wildcard.

    Both paths are already normalized (route params collapsed to ``*``), but a
    concrete call path like ``/api/users/123`` keeps its literal id segment. Compare
    segment-by-segment so ``/api/users/123`` matches the route shape ``/api/users/*``:
    segment counts must be equal, and each pair matches when equal or either side is ``*``.
    """
    segs1 = path1.strip("/").split("/")
    segs2 = path2.strip("/").split("/")
    if len(segs1) != len(segs2):
        return False
    return all(a == b or a == "*" or b == "*" for a, b in zip(segs1, segs2))


def _route_sort_key(route: Route) -> Tuple:
    """Total order over routes, so index construction is input-order independent."""
    return (route.space_id,
        route.path,
        route.method,
        route.handler_qualified_name,
        route.file_path,
        route.line,
    )


def _fit_rank(call_path: str, route: Route) -> Tuple[int, int]:
    """How well a route fits a call path, on the merits. Lower is a better fit.

    Two candidates with the same fit are genuinely indistinguishable - that is the
    ambiguity worth reporting. A candidate with a worse fit is not ambiguous with
    the winner, it is simply worse: an exact path match beats a wildcard-coerced
    one, and among coerced matches the one that needed fewer segments coerced is
    the tighter fit.
    """
    route_path = normalize_path(route.path)
    coerced = sum(1
        for a, b in zip(call_path.strip("/").split("/"), route_path.strip("/").split("/"))
        if a != b
    )
    return (0 if call_path == route_path else 1, coerced)


def _candidate_rank(call_path: str, route: Route) -> Tuple:
    """Total order over candidates for one call path. Lower sorts first.

    Fit first, then the route's own fields. The second half is what makes the
    choice reproducible when the fit ties - the case that used to be decided by
    whatever ``list_spaces()`` happened to return first, so that reversing the
    input flipped an edge's target.
    """
    return _fit_rank(call_path, route) + _route_sort_key(route)


def _describe(route: Route) -> str:
    """One-line identification of a route, for ambiguity reporting."""
    return f"{route.space_id}::{route.handler_qualified_name} [{route.method} {route.path}]"


def pending_edge(call: ClientCall, from_id: Optional[str] = None) -> CrossRepoEdge:
    """Represent an unresolved outbound call as a pending edge.

    An outbound call whose target route is not in scope is not a failure to be
    dropped: it is a known contract waiting for its other half. Persisting it in
    the caller's shard with its match template and **no** ``to_id`` is what lets
    resolution be eventual and idempotent - and is the only record that the call
    exists at all.

    Confidence is 0.0 because nothing has been matched yet - a pending edge
    asserts only that the call exists, never where it lands.

    MERGE NOTE: ``from_id`` used to be built here as
    ``f"{space_id}::{qualified_name}"``. That synthesis was removed
    because callable IDs carry a signature discriminator, so the string names
    no component and the edge's *source* dangles - a pending edge has no target by
    design, but its source must still be a real node. Callers pass the ID resolved
    against the component set; the synthesized form remains only as the last-resort
    fallback the endpoint index itself falls back to.
    """
    match = call.to_match()
    return CrossRepoEdge(from_id=from_id or f"{call.space_id}::{call.caller_qualified_name}",
        to_id=None,
        edge_type="CALLS_REMOTE",
        match=match,
        confidence=0.0,
        source="heuristic",
        evidence=f"{match.method} {render_http_target(match)}",
    )


def create_cross_repo_edges_file(all_routes: List[Route],
    all_client_calls: List[ClientCall],
    space_id_to_service_name: Optional[Dict[str, str]] = None,
    components: Optional[Iterable[Component]] = None,
    owner_space_id: Optional[str] = None,
    host_resolver: Optional[HostResolver] = None,
    namespaces: Iterable[str] = (),
    infra_spaces: Iterable[str] = (),
) -> CrossRepoEdges:
    """
    Create cross-repo edges from detected routes and calls.

    Args:
        all_routes: Candidate routes (in a hyperspace-scoped run, the sibling
            spaces' routes), already scoped to one hyperspace by the caller
        all_client_calls: Client calls to resolve
        space_id_to_service_name: Optional service name mapping
        components: Optional component set for resolving seam endpoints to real
            component IDs. Without it endpoints fall back to the
            ``<space>::<qualified_name>`` form and may dangle.
        owner_space_id: The space that owns the resulting shard. When set, the
            result is persistable and this space's unresolved calls are carried as
            **pending** edges, so the shard is that space's complete outbound view.
            When None the result is an unowned in-memory resolution (the store-wide
            control, the benchmark harness).
        namespaces: Declared Kubernetes namespaces; see ``CrossRepoLinker``.
        infra_spaces: Gateway-only spaces, never a DNS-form target.

    Returns:
        CrossRepoEdges holding resolved edges **and** pending ones (an
        unresolved outbound call is first-class and nothing is discarded). A
        pending edge is identified by ``to_id is None``.
    """
    linker = CrossRepoLinker(all_routes, all_client_calls, space_id_to_service_name, components,
        host_resolver=host_resolver,
        namespaces=namespaces,
        infra_spaces=infra_spaces,
    )
    result = linker.link_calls_to_routes()
    stats = result.statistics

    # MERGE NOTE: two *different* unresolved cases, both first-class,
    # and each branch only emitted one of them.
    #   * `pending_edges`: the target service resolved but no route in scope.
    #   * unmatched calls: no service identity at all, carried so the owner's shard is that
    #     space's COMPLETE outbound view.
    # Both are kept. When a shard owner is named the document is one space's view, so
    # pending edges are attributed to that space only; unowned in-memory runs (the
    # benchmark harness, the store-wide control) keep the pending list whole.
    # A third case is split out of the unmatched one: `placeholder_edges`, a host that is
    # a hole naming its variable - an identity not yet known rather than none at all.
    # It is persisted exactly as pending edges are (owner's only when owned,
    # whole when unowned), and the unmatched case keeps only the true remainder: relative
    # paths, local hosts and IPs.
    edges = list(result.matched_edges)
    if owner_space_id is not None:
        edges.extend(edge for edge in result.pending_edges
            if edge.from_id.split("::", 1)[0] == owner_space_id
        )
        edges.extend(edge for edge in result.placeholder_edges
            if edge.from_id.split("::", 1)[0] == owner_space_id
        )
        edges.extend(# from_id resolved against the component set, not synthesized: see
            # pending_edge's own merge note.
            pending_edge(call, linker.endpoints.resolve(call.space_id, call.caller_qualified_name, call.caller_component_id
            )[0])
            for call in result.unmatched_calls
            if call.space_id == owner_space_id
        )
    else:
        edges.extend(result.pending_edges)
        edges.extend(result.placeholder_edges)

    logger.info("Cross-repo linking complete:")
    logger.info(f"  Total routes: {stats['total_routes']}")
    logger.info(f"  Total calls: {stats['total_calls']}")
    logger.info(f"  Matched: {stats['matched_calls']}")
    logger.info(f"  Pending (identity resolved, no route in scope): {stats['pending_calls']}")
    logger.info(f"  Placeholder host (unresolved seam, names its variable): "
        f"{stats['placeholder_calls']}"
    )
    logger.info(
        f"  Placeholder host resolved (inferred, matched): {stats['placeholder_resolved']}"
    )
    logger.info(f"  Unmatched (no service identity): {stats['unmatched_calls']}")
    logger.info(f"  Ambiguous: {stats['ambiguous_calls']}")
    if stats['kubernetes_dns_forms']:
        logger.info(f"  Through a kubernetes dns form: {stats['kubernetes_dns_forms']}")
    logger.info(f"  Match rate: {stats['match_rate']:.1%}")
    if stats['unresolved_endpoints']:
        logger.warning("  %d edge endpoint(s) did not resolve to a component and fell back to "
            "the <space>::<qualified_name> form; those edges may dangle.",
            stats['unresolved_endpoints'],
        )

    return CrossRepoEdges(version="1.0",
        space_id=owner_space_id,
        edges=edges,
    )
