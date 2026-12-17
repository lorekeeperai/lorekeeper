"""
Route/handler seam records, and the adapter that reads them off the AST.

The ``Route`` record is the contract the cross-repo linker joins on:
a handler's qualified name, the HTTP method, and the path a caller addresses.

**Detection itself lives in the language tier** (``ingestion/languages/``),
one ``@register_language`` extractor per language over a real Tree-sitter grammar.
It used to live here as line-based regex, and the results were not merely
low-recall - they were wrong in ways that produced graph nodes for endpoints that
do not exist:

* a class-level Spring ``@RequestMapping`` was attached to whatever the next
  ``public``/``private`` line named, which on a real controller is the
  ``private static final Logger`` field - so every controller emitted a route on a
  nonexistent ``getLogger`` handler, and the real method-level route was recorded
  without its class prefix (i.e. at an address nobody can call);
* ``current_class`` was never cleared on dedent, so every module-level handler
  after the first class in a file was misqualified;
* ``app.set('view engine', 'pug')`` became a route with path *"view engine"*,
  ``app.use('/api/v1', router)`` became method ``USE``, and the first identifier
  after the path was taken as the handler - which is always the middleware;
* qualified names were built by string surgery (``.replace('.js', '')`` turned
  ``routes/index.jsx`` into ``routes.indexx``), so they could not match the AST
  component IDs even when the route itself was right;
* Kotlin and PHP were not dispatched at all and yielded zero routes.

``RouteDetector`` is kept as an adapter so existing callers keep one entry point,
but it now delegates to the registry - there is exactly one implementation.
"""

import re
from typing import Dict, List, Optional
from dataclasses import dataclass
from urllib.parse import urlsplit

from lorekeeper.models.schema import Component


#: Marker that opens a route's *qualified name*. A qualified name is otherwise a
#: dotted chain of language identifiers, and ``:`` is not a legal identifier
#: character in any supported language, so a name beginning ``route:`` can never
#: collide with a class/function/method name - which is what lets route components
#: share the one ``<space_id>::<qualified_name>`` ID space with callables.
ROUTE_QUALIFIER = "route:"


def route_qualified_name(method: str, path: str) -> str:
    """The qualified name of the route component for one HTTP contract.

    **A route is addressed by its contract, not by a symbol.** Callables are keyed
    on ``<qualified_name>#<arity>[:<hash>]`` because what identifies a callable is
    its declaration; nothing about a route's identity lives in the handler - a
    caller writes ``GET /api/v1/basicservice/basic/travel`` and neither knows nor
    cares which method answers it. So the key is ``method`` + ``path``: the pair a
    caller actually addresses.

    That is precisely why ``CALLS_REMOTE`` targets this and not the handler: renaming, moving or splitting the handler leaves the contract -
    and therefore every inbound cross-repo edge - untouched, with the handler still
    one ``HANDLED_BY`` hop away. Pointing the edge at the handler made a rename look
    like a deleted endpoint.

    The path is kept **as declared**, not normalized: the ID is the contract as the
    source states it, so it stays greppable and an agent can search for the path it
    read in a log. Normalization (``normalize_path``) stays the *matching* step's
    job - one normalizer, in one place - so declaring ``/users/{id}`` where
    a sibling declares ``/users/{userId}`` yields two nodes for one wire contract,
    which is a naming inconsistency in the source rather than something to paper
    over here.

    Args:
        method: HTTP verb, or ``ALL`` for a mapping that declares no verb.
        path: Route path, already joined with any type-level prefix.

    Returns:
        ``route:<METHOD>:<path>``, e.g. ``route:GET:/api/v1/basicservice/basic/travel``.
    """
    return f"{ROUTE_QUALIFIER}{method.upper()}:{path}"


def parse_route_qualified_name(qualified_name: str) -> Optional[tuple]:
    """Read ``(method, path)`` back out of a route component's qualified name.

    Split at most twice: a path may itself contain ``:`` (``/users/<int:id>``).
    """
    if not qualified_name.startswith(ROUTE_QUALIFIER):
        return None
    rest = qualified_name[len(ROUTE_QUALIFIER):]
    method, sep, path = rest.partition(":")
    if not sep:
        return None
    return method, path


@dataclass
class Route:
    """A detected service route/endpoint."""
    space_id: str
    handler_qualified_name: str  # Qualified name of handler function/method
    method: str  # HTTP method (GET, POST, etc.), or ALL for "any verb"
    path: str  # Route path or RPC method name
    file_path: str
    line: int
    framework: str  # flask, fastapi, spring, express, symfony, django, ...
    # ID of the component that *is* this route's handler, resolved against the
    # owning space's own component set at ingest. See the matching field
    # on ``ClientCall`` for why the ID is carried rather than reconstructed.
    handler_component_id: Optional[str] = None
    # ID of the component that *is* this route - the target a
    # ``CALLS_REMOTE`` edge lands on. Stamped by the AST walk that created the
    # component, so the linker resolves an endpoint it was handed rather than
    # rebuilding one from a name.
    route_component_id: Optional[str] = None

    @property
    def qualified_name(self) -> str:
        """Qualified name of this route's own component.

        One naming path, as with the handler: the walk names the route component
        with this same function, so the linker's lookup key and the component's
        ``qualified_name`` field agree by construction rather than by convention.
        """
        return route_qualified_name(self.method, self.path)

    @classmethod
    def from_component(cls, component: "Component", handler_qualified_name: str = ""
    ) -> Optional["Route"]:
        """Rebuild a linking candidate from a persisted ``Component(type="route")``.

        The route node *is* the published contract - nothing projects it into a
        second object. None when the qualified name is not a route contract.
        """
        parsed = parse_route_qualified_name(component.qualified_name)
        if parsed is None:
            return None
        method, path = parsed
        return cls(space_id=component.space_id,
            handler_qualified_name=handler_qualified_name,
            method=method,
            path=path,
            file_path=component.file_path,
            line=component.start_line,
            framework=component.framework or "",
            route_component_id=component.id,
        )


class RouteDetector:
    """Reads exposed routes off the AST via the language registry."""

    def detect_routes_in_file(self,
        file_path: str,
        space_id: str,
        source_code: str,
        language: str
    ) -> List[Route]:
        """
        Detect all routes in a file.

        Args:
            file_path: Relative file path
            space_id: Space ID
            source_code: Source code content
            language: Programming language

        Returns:
            List of detected routes. Empty for a language with no registered
            extractor, or one whose extractor declares no route frameworks.
        """
        # Imported lazily: the language tier imports this module for the Route
        # record, so a module-level import here would be circular.
        from lorekeeper.ingestion.languages import get_extractor

        extractor = get_extractor(language)
        if extractor is None:
            return []
        return extractor.extract_all(file_path, space_id, source_code.encode("utf-8", errors="replace")
        ).routes


def normalize_path(path: str) -> str:
    """
    Collapse a route path or a concrete request path to one comparable shape.

    **This is the single normalizer**, and it lives next to the ``Route`` record
    rather than in the linker because the route *index* and the *lookup* against
    it must agree exactly: they previously did not. A now-deleted
    ``build_route_index`` applied only the ``{id}`` and ``:id`` substitutions while
    ``linker._normalize_path`` also handled ``<id>`` and stripped the trailing
    slash, so index keys and lookup keys were built by different rules and a
    Flask/Django route could never be found in the index it was stored in. There
    is now exactly one function, so there is nothing left to disagree.

    Substitution order matters. Applying ``:[^/]+`` before ``<[^>]+>`` turns a
    typed converter ``<int:user_id>`` into ``<int*`` - the ``:`` rule consumes the
    closing ``>`` - which is not the ``*`` sentinel the segment comparison
    recognises, so typed routes could not match. The bracket forms are therefore
    substituted first, and only then the bare ``:param`` form.

    Query string and fragment are dropped: a route ``/api/x`` serves
    ``/api/x?y=1``, so a query left on the key guarantees a miss.

    Args:
        path: A declared route path (``/api/users/{id}``, ``/api/users/<int:id>``,
            ``/api/users/:id``) or a concrete request path (``/api/users/123``).

    Returns:
        Normalized path with every declared parameter replaced by ``*``. Literal
        segments of a concrete path are left alone - the segment comparison in
        ``linker._paths_match_fuzzy`` is what lets ``123`` meet ``*``.

    Examples:
        '/api/users/{id}'        -> '/api/users/*'
        '/api/users/:id'         -> '/api/users/*'
        '/api/users/<int:id>'    -> '/api/users/*'
        '/api/users/'            -> '/api/users'
        '/api/x?y=1#frag'        -> '/api/x'
    """
    # Drop query/fragment before any substitution, so a '?'/'#' cannot survive
    # into a lookup key. Only for real paths - an unresolved '{url}...' prefix is
    # left intact so it stays visibly unmatched rather than becoming plausible.
    if path.startswith("/"):
        path = urlsplit(path).path

    normalized = re.sub(r"\{[^}]*\}", "*", path)  # {id}, {user_id} style
    normalized = re.sub(r"<[^>]*>", "*", normalized)  # <id>, <int:user_id> style
    normalized = re.sub(r":[^/]+", "*", normalized)  # :id (Express/Rails) style

    if normalized != "/" and normalized.endswith("/"):
        normalized = normalized[:-1]

    return normalized


# ``build_route_index`` used to live here: a store-wide path -> routes index, built
# by its own normalization rules and consumed only by the linker's path-only
# fallback. Both are gone. The fallback produced edges into services the
# call never named, and a second normalizer is exactly what let index keys and
# lookup keys diverge. The linker now builds one service-scoped index through
# ``normalize_path``.
