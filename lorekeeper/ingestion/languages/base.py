"""
Pluggable, grammar-driven language extractors.

Every supported language is a real Tree-sitter grammar behind one small
``LanguageExtractor`` subclass. The base class owns the *language-agnostic*
logic - a single AST walk that produces components (classes / functions /
methods) and intra-repo edges (``CALLS`` / ``INHERITS`` / ``IMPLEMENTS``) - so a
subclass only declares which grammar node types mean what, plus a couple of
naming hooks.

Adding a language = subclass ``LanguageExtractor``, decorate with
``@register_language``, import it in ``__init__``. Nothing else in the pipeline
changes: file discovery, the KB builder, and the call-graph resolver all read
the registry. This mirrors the connector tier (``@register_connector``).
"""

from __future__ import annotations

import hashlib
import logging
import re
from functools import partial
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
from typing import Callable, cast, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple, Type

from tree_sitter import Language, Node, Parser

from lorekeeper.cross_repo.client_detector import ClientCall, extract_placeholder_from_url
from lorekeeper.cross_repo.infra_linker import ModuleSource, RemoteState
from lorekeeper.cross_repo.topic_linker import Direction, TopicUse
from lorekeeper.cross_repo.route_detector import Route, route_qualified_name
from lorekeeper.ingestion.languages.seams import (ClientCallSpec,
    ClientTarget,
    OperationBinding,
    OperationBindingSpec,
    RouteSpec,
    TopicSpec,
    join_route_path,
)
from lorekeeper.ingestion.languages.seams import DatasourceSpec
from lorekeeper.models.placeholders import ANONYMOUS_HOLE, hole_variable
from lorekeeper.models.schema import Component, ComponentType

if TYPE_CHECKING:  # a type only; the record lives beside the env pass
    from lorekeeper.ingestion.env_bindings import TerraformEnvFacts

logger = logging.getLogger(__name__)

#: Separator between a qualified name and its signature discriminator in a
#: component ID. Not a legal identifier character in any supported
#: language, so it can never appear in a qualified name.
ID_DISCRIMINATOR = "#"

#: Guard on the string-value resolver: a URL built from more than this many
#: chained bindings is not worth following, and the bound also stops a pathological
#: expression from costing real time.
_MAX_RESOLVE_DEPTH = 8
#: Cap on the alternatives one URL expression may resolve to (a name bound in
#: several branches, or a concatenation of such names). Past this the site is
#: not a two-way switch but a table, and its edges belong to a different tool.
_MAX_URL_ALTERNATIVES = 8

#: Characters allowed in the placeholder emitted for a value we cannot resolve.
#: Nodes that only wrap a value (``await x``, ``(x)``) - seen through
#: when asking which expression a URL's host came from.
_VALUE_WRAPPERS = frozenset({"await_expression", "await", "parenthesized_expression"})
#: A scheme on its own, the literal head of ``http://${host}/x``.
_BARE_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://$")
_SIMPLE_NAME = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$.]*$")

#: Sentinel distinguishing "inherit from the parent frame" from an explicit ``None``.
_UNSET = object()

#: Receiver tokens denoting the calling object itself, in every supported language.
SELF_RECEIVERS = frozenset({"this", "self", "static"})

#: Member-access separators, for reading the bound name out of a receiver expression.
_MEMBER_ACCESS = ("->", "::", ".")


@dataclass
class ExtractedEntity:
    """Raw extracted entity before Component conversion."""

    type: str
    name: str
    qualified_name: str
    file_path: str
    start_line: int
    end_line: int
    signature: Optional[str] = None
    docstring: Optional[str] = None


@dataclass
class ExtractedEdge:
    """An edge between two entities (call, import, inheritance)."""

    from_name: str  # qualified name of the source component
    to_name: str  # simple/last-segment callee, or superclass symbol (unresolved)
    edge_type: str  # "CALLS" | "INHERITS" | "IMPLEMENTS" | "IMPORTS"
    # The source component's ID. A qualified name alone no longer identifies a
    # component (overloads share one), so the caller side of an edge must carry
    # the ID or an edge from one overload can be attributed to another.
    from_id: Optional[str] = None
    # Argument count at the call site, used to pick between overloads of the
    # callee. None when the grammar exposes no argument list.
    to_arity: Optional[int] = None
    # Receiver the call is made through, as written. None means "not captured",
    # never "no receiver", so resolution reads it as an absence of evidence.
    to_receiver: Optional[str] = None
    # Simple name of the receiver's declared type. None means the language
    # declares none here, so resolution narrows on the remaining rungs.
    to_receiver_type: Optional[str] = None


@dataclass
class SeamSymbols:
    """Per-file string-valued bindings, used to resolve a client call's URL.

    Real inter-service URLs are almost never a literal at the call site. In Train
    Ticket the shape is::

        String basic_service_url = getServiceUrl("ts-basic-service");
        restTemplate.exchange(basic_service_url + "/api/v1/basicservice/...", ...)

    so the callee's identity lives two hops away - in a local binding and in a
    one-line helper. Recovering it is dataflow, not pattern matching, which is why
    the line-regex detector found 1 of 146 call sites.

    ``assignments`` keeps *every* value bound to a name in source order, because a
    URL variable is often declared empty and then assigned in branches; the
    resolver prefers the last binding that yields a usable value.
    ``helpers`` holds single-``return`` functions so a call to one can be inlined.
    """

    assignments: Dict[str, List[Node]] = field(default_factory=dict)
    helpers: Dict[str, Tuple[List[str], Node]] = field(default_factory=dict)

    def with_arguments(self, params: List[str], args: List[Node]) -> "SeamSymbols":
        """Return a copy with ``params`` bound to ``args`` (helper inlining)."""
        bound = dict(self.assignments)
        for name, value in zip(params, args):
            bound[name] = [value]
        return SeamSymbols(bound, self.helpers)


class _Frame(NamedTuple):
    """One node plus the lexical context the walk carries into it.

    ``enclosing`` carries a ``(qualified_name, component_id)`` pair rather than a
    bare qualified name. Both halves are load-bearing and neither can be dropped:

    * ``component_id`` - overloads share a qualified name, so a ``CALLS`` edge
      must name its source by ID or an edge from one overload is attributed to
      another (``ExtractedEdge.from_id``).
    * ``qualified_name`` - a route/client-call seam is keyed by the handler's
      *qualified name*, because that is what the linker joins on across repos
      (``ClientCall.caller_qualified_name``).

    Do not "simplify" this back to a single string: that silently drops
    ``from_id`` and re-breaks overload attribution.
    """

    node: Node
    scope: Tuple[str, ...]
    enclosing: Optional[Tuple[str, str]]
    in_class: bool
    route_prefix: Optional[str]
    #: Remote service the enclosing type declares itself a client of, if any.
    client_target: Optional[ClientTarget]
    symbols: SeamSymbols
    #: ``bound name -> declared type`` in scope. Layered per type and per callable,
    #: never per file - two classes may name one field differently.
    declared_types: Dict[str, str]


@dataclass
class ExtractionResult:
    """Everything one file yields: graph content plus its service seams.

    ``components`` holds route components alongside callables: a route is a
    graph node, so it is produced by the same walk and travels the same path into
    ``knowledge_base.json`` rather than being split off into a side file that only
    the linker reads.
    """

    components: List[Component] = field(default_factory=list)
    edges: List[ExtractedEdge] = field(default_factory=list)
    routes: List[Route] = field(default_factory=list)
    client_calls: List[ClientCall] = field(default_factory=list)
    #: The grammar rejected the file, so this result is empty because nothing could
    #: be read - not because the file holds nothing. Reported rather than only
    #: logged: a KB whose every file failed otherwise looked like an empty repo.
    parse_failed: bool = False
    #: The grammar recovered from a syntax error and the result holds what it could
    #: read. Distinct from ``parse_failed``: content was extracted, but
    #: its shape came out of recovery, so the file is counted rather than trusted.
    parse_degraded: bool = False
    #: The infra tier's seams, the way ``routes`` / ``client_calls`` are the
    #: HTTP tier's: module calls whose source is outside this space, remote-state
    #: reads, the backend state keys this file declares, and the outputs each module
    #: call is read through (``module.x.<out>``), keyed by the call's qualified name.
    module_sources: List[ModuleSource] = field(default_factory=list)
    remote_states: List[RemoteState] = field(default_factory=list)
    state_keys: List[str] = field(default_factory=list)
    module_outputs: Dict[str, List[str]] = field(default_factory=dict)
    #: Queue coupling: publish and consume sites, one record each, keyed by
    #: the enclosing callable exactly as ``client_calls`` are.
    topic_uses: List[TopicUse] = field(default_factory=list)
    #: The environment a Terraform file hands its workloads, as written,
    #: with the file's locals, instance expressions and sensitive variables - the env
    #: pass's input, resolved across files by the builder. None for every other
    #: language, which has no such thing to say.
    env_facts: Optional[TerraformEnvFacts] = None
    #: Driver calls that open a datasource, one record per site, file path
    #: filled in. Folded into the KB's declared ``databases`` by the builder; the
    #: raw DSN text itself is never persisted.
    datasource_uses: List[DatasourceSpec] = field(default_factory=list)
    #: ``operationId -> handler`` pairs this file declares (an
    #: openapi-backend style handler map), handler named. Joined onto the spec's
    #: routes by the builder; a pair no spec route claims is dropped there.
    operation_bindings: list[OperationBinding] = field(default_factory=list)


class LanguageExtractor(ABC):
    """
    Base class for a single language's Tree-sitter extraction.

    Subclasses declare the grammar and the node-type vocabulary; the base
    walks the tree once and emits components + edges uniformly. The only
    per-language logic that cannot be data-driven (callee resolution off a
    call node, superclass lists, package/namespace prefix) is expressed as
    small overridable hooks with sensible defaults.
    """

    #: Canonical language name (matches ``Component.language`` and config).
    name: str = ""
    #: File suffixes owned by this language, e.g. ``(".py",)``.
    extensions: Tuple[str, ...] = ()
    #: Grammar node types that define a type (class/interface/enum/trait/...).
    class_node_types: frozenset = frozenset()
    #: Grammar node types that define a callable (function/method/constructor).
    function_node_types: frozenset = frozenset()
    #: Grammar node types that represent a call site.
    call_node_types: frozenset = frozenset()
    #: Node types ``route_table_specs`` is asked about - an object literal
    #: that declares a route (a hapi table entry, fastify's ``route({...})``). Empty
    #: means the language declares no routes that way, and the walk never asks.
    route_table_node_types: frozenset[str] = frozenset()
    #: Node types binding a name to an initializer (``name``/``value`` fields).
    declarator_node_types: frozenset = frozenset()
    #: Node types re-assigning a name (``left``/``right`` fields).
    assignment_node_types: frozenset = frozenset()
    #: Node types ``datasource_spec`` is asked about - a call, a ``new``,
    #: an assignment (Kotlin's ``jdbcUrl = ...``). Empty means the language has no
    #: datasource hook, and the walk never calls it.
    datasource_node_types: frozenset = frozenset()
    #: Numeric literal node types, read as text where a datasource field
    #: (a port) is a number - the string resolver renders a number as a hole.
    number_node_types: frozenset = frozenset()
    #: Whether this language's ``module`` node is the FILE (Python, JS, TS:
    #: the namespace is the path) or the declared NAMESPACE spanning files (Java,
    #: Kotlin, PHP: a package or namespace). Decides the node's ``file_path``/span.
    module_is_file_scoped: bool = False
    #: Whether an import is attributed to the module node rather than to the
    #: file's outermost type. True where the importing unit *is* the module
    #: (Python, JS, TS); Java, Kotlin and PHP keep the type, as their IMPORTS edges
    #: always had - a change there would move every measured cross-space edge.
    imports_owned_by_module: bool = False
    #: ``(file_path, module prefix)`` of the file being walked, for the
    #: import producers that resolve a relative import against the file's package.
    _import_context: Tuple[str, str] = ("", "")
    #: The bindings in scope at the call site a ``client_call_spec``
    #: hook is reading, so the hook can follow an options argument written as a
    #: name (`bound_literal`). Set by `_client_call_specs` only; the walk is per
    #: file and single-threaded, as for ``_import_context``.
    _call_symbols: SeamSymbols | None = None
    #: Node types of a function written without a name (a callback, a
    #: lambda). Not components - the walk only layers their locals into scope.
    anonymous_function_node_types: frozenset[str] = frozenset()
    #: Node types that delimit a statement list (a ``{ ... }`` body). They decide
    #: whether two bindings of one name are a *sequence* or *alternatives*: a later
    #: binding in the same or an enclosing block replaces the earlier one, while a
    #: binding in a sibling block (the other arm of an ``if``/``else``) does not.
    #: A grammar whose branch bodies are not one of these can extend the set.
    block_node_types: frozenset = frozenset({
        "block", "statement_block", "compound_statement", "suite", "statements",
        "control_structure_body", "switch_block", "case_statement",
        "switch_block_statement_group",
    })

    # Cache one Parser per concrete subclass (grammars are immutable/shareable).
    _parser_cache: Dict[str, Parser] = {}

    @classmethod
    @abstractmethod
    def _grammar(cls):
        """Return the Tree-sitter grammar (the ``tree_sitter_<lang>.language()`` capsule)."""

    @classmethod
    def _parser(cls) -> Parser:
        parser = cls._parser_cache.get(cls.__name__)
        if parser is None:
            parser = Parser(Language(cls._grammar()))
            cls._parser_cache[cls.__name__] = parser
        return parser

    # --- overridable per-language hooks ---------------------------------

    @staticmethod
    def _text(node: Optional[Node]) -> str:
        """Decode a node's source text (empty string for a missing node)."""
        if node is None:
            return ""
        return node.text.decode("utf-8", errors="ignore")

    def filter_files(self, paths: Sequence[Path]) -> List[Path]:
        """The files of this language a build should parse, out of those discovered.

        Identity by default. A language whose source rules make one file silence
        another overrides it - OpenTofu ignores ``main.tf`` when ``main.tofu`` sits
        beside it - so the shadow rule lives with the language that
        has it rather than in the builder's discovery loop.
        """
        return list(paths)

    def node_name(self, node: Node) -> Optional[str]:
        """Simple name of a class/function node. Default: the ``name`` field."""
        name_node = node.child_by_field_name("name")
        return self._text(name_node) if name_node is not None else None

    def module_prefix(self, file_path: str, root: Node) -> str:
        """
        Namespace prefix for qualified names.

        Default reads a top-level package/namespace declaration (Java, Kotlin,
        PHP). Languages without one (Python) override to derive it from the
        file path.
        """
        for child in root.children:
            if child.type in self._namespace_node_types:
                name_node = child.child_by_field_name("name")
                target = name_node if name_node is not None else child
                text = self._text(target).strip()
                # Strip a leading keyword the field may not exclude.
                for kw in ("package", "namespace"):
                    if text.startswith(kw + " "):
                        text = text[len(kw) + 1 :].strip()
                return text.rstrip(";").strip()
        return ""

    #: Node types holding a package/namespace declaration (for the default prefix).
    _namespace_node_types: frozenset = frozenset()

    #: Node types holding a callable's parameter list when the grammar does not
    #: expose it as a ``parameters`` field (Kotlin: ``function_value_parameters``).
    _parameter_list_node_types: frozenset = frozenset()
    #: Node types holding a call site's argument list when the grammar does not
    #: expose it as an ``arguments`` field (Kotlin: ``value_arguments``).
    _argument_list_node_types: frozenset = frozenset()

    def parameter_list(self, node: Node) -> Optional[Node]:
        """The node holding a callable's declared parameters, or None."""
        params = node.child_by_field_name("parameters")
        if params is not None:
            return params
        for child in node.children:
            if child.type in self._parameter_list_node_types:
                return child
        return None

    def argument_list(self, call_node: Node) -> Optional[Node]:
        """The node holding a call site's arguments, or None."""
        args = call_node.child_by_field_name("arguments")
        if args is not None:
            return args
        for child in call_node.children:
            if child.type in self._argument_list_node_types:
                return child
        return None

    @staticmethod
    def _slot_count(container: Optional[Node]) -> Optional[int]:
        """Count the real entries in a parameter/argument list (skip punctuation)."""
        if container is None:
            return None
        return sum(1
            for child in container.children
            # tree_sitter Node.is_named is a getset descriptor, not a method.
            if child.is_named and "comment" not in child.type  # nosemgrep: is-function-without-parentheses
        )

    def parameter_count(self, node: Node) -> Optional[int]:
        """Arity of a callable, or None when the grammar exposes no parameter list."""
        return self._slot_count(self.parameter_list(node))

    def callee_arity(self, call_node: Node) -> Optional[int]:
        """Argument count at a call site, or None when unavailable."""
        return self._slot_count(self.argument_list(call_node))

    def parameter_type_signature(self, node: Node) -> Optional[str]:
        """
        Comma-joined parameter *types* with parameter names excluded, or None
        when the language/declaration carries no static types.

        Used only to separate same-arity overloads (``f(String)`` vs
        ``f(List<String>)``). Names are deliberately excluded so renaming a
        parameter - which changes nothing a caller can observe - does not
        change the component's ID.
        """
        params = self.parameter_list(node)
        if params is None:
            return None
        types: List[str] = []
        for child in params.children:
            # tree_sitter Node.is_named is a getset descriptor, not a method.
            if not child.is_named or "comment" in child.type:  # nosemgrep: is-function-without-parentheses
                continue
            type_node = child.child_by_field_name("type")
            if type_node is None:
                return None  # an untyped parameter makes the whole list useless
            types.append("".join(self._text(type_node).split()))
        return ",".join(types)

    @abstractmethod
    def callee_name(self, call_node: Node) -> Optional[str]:
        """Return the simple (last-segment) name of the callee for a call node."""

    def callee_receiver(self, call_node: Node) -> Optional[str]:
        """The receiver a call is made through, as written, or None for a bare call.

        Returning None must mean "this call site has no receiver in the grammar",
        because resolution cannot distinguish that from a language that never
        implements this hook - so a wrong receiver is worse than none.
        """
        return None

    def superclass_names(self, class_node: Node) -> List[str]:
        """Return the names of the base classes a type extends."""
        return []

    def implemented_names(self, class_node: Node) -> List[str]:
        """Abstractions this type declares an implementation of.

        Separate from ``superclass_names`` because the two are separate edges: a
        language that does not declare abstraction apart from implementation must
        assert none here rather than repeat its supertypes.
        """
        return []

    def type_kind(self, class_node: Node) -> str:
        """``"interface"`` where the language marks a declaration-only type, else ``"class"``."""
        return "class"

    def type_bindings(self, node: Node) -> List[Tuple[str, str]]:
        """``(bound name, declared type)`` pairs this node declares.

        The type is a simple name - a receiver's *declared* type is what narrows
        resolution, and the package it lives in is not part of that judgement.
        """
        return []

    @staticmethod
    def _simple_type_name(text: str) -> str:
        """Reduce a written type to the bare identifier: ``: a.b.C<T>`` -> ``C``."""
        text = text.strip().lstrip(":").strip().split("<")[0].strip()
        for separator in ("\\", "->", "::", "."):
            text = text.rsplit(separator, 1)[-1]
        return text.strip("?[] ")

    # --- seam hooks -----------------------------------------------------
    # Every hook below defaults to "this language declares no seams", so a
    # language can adopt seam detection one framework at a time. What a hook
    # must never do is *name* anything: names come from the walk, which uses the
    # same module_prefix/qualify path that names components.

    def type_route_prefix(self, class_node: Node) -> Optional[str]:
        """Path prefix declared at type level (Spring's class ``@RequestMapping``).

        Returning a prefix here is what makes a controller's routes carry their
        true address: the prefix is concatenated onto each method-level mapping
        and is *not* itself a route, because no handler answers it.
        """
        return None

    def route_specs(self, func_node: Node) -> List[RouteSpec]:
        """Routes declared *on a definition* (annotations / decorators)."""
        return []

    def topic_specs(self, func_node: Node) -> List[TopicSpec]:
        """Topic subscriptions declared *on a definition*: a listener
        annotation binding the method to a topic or queue."""
        return []

    def topic_use_spec(self, call_node: Node, resolve: Callable[[Node], str]
    ) -> Optional[TopicSpec]:
        """A publish or consume call site, or None. ``resolve`` is the
        same string resolver client calls use, so a topic bound in a constant
        two lines up is read like a URL is."""
        return None

    def datasource_spec(self, node: Node, resolve: Callable[[Node], str]
    ) -> Optional[DatasourceSpec]:
        """A driver call that opens a datasource, or None.

        Asked about every node of a ``datasource_node_types`` type, at any scope -
        ``engine = create_engine(URL)`` is module-level far more often than not, so
        unlike a client call it needs no enclosing callable. ``resolve`` is the
        string resolver client calls use; ``datasource_text`` wraps it for fields
        that may be a number.
        """
        return None

    def datasource_text(self, node: Node, resolve: Callable[[Node], str]) -> str:
        """A datasource field's text: a numeric literal as written, else resolved."""
        if node.type in self.number_node_types:
            return (node.text or b"").decode("utf-8", errors="ignore")
        return resolve(node)

    def registered_route_specs(self, call_node: Node) -> List[RouteSpec]:
        """Routes declared *by a call* (``app.get('/x', handler)``).

        The handler is an argument, so the spec carries ``handler_node`` (or
        ``handler_symbol``) and the walk resolves the name.
        """
        return []

    def route_table_specs(self, node: Node) -> list[RouteSpec]:
        """Routes declared *as a literal*: ``{ method, path, handler }``.

        Asked about every node of a ``route_table_node_types`` type, at any scope -
        a hapi route table is usually a module export, registered somewhere else
        entirely. The handler is a value in the literal, so the spec carries
        ``handler_node`` and the walk names it as it names a registration's.
        """
        return []

    def operation_binding_specs(self, node: Node) -> list[OperationBindingSpec]:
        """``operationId -> handler`` pairs declared *as a literal*.

        Asked about the same nodes as ``route_table_specs``. Each spec carries the
        handler expression; the walk names it as it names a registration-style
        route's handler, so the name matches the handler's component.
        """
        return []

    def call_route_prefix(self, call_node: Node) -> str | None:
        """Path prefix a call applies to the routes declared inside it.

        The call-site counterpart of ``type_route_prefix``: when a call wraps route
        declarations in its arguments and mounts them under a prefix, returning it
        here joins it onto every route below. ``None`` leaves the prefix as is.
        """
        return None

    def call_route_prefix_receiver(self, call_node: Node) -> Node | None:
        """The child of a prefix-mounting call that is *not* under its prefix (final review).

        A builder chain's receiver - ``route().GET("/a", h).nest(path("/p"), ...)`` -
        registered its routes before the mount, so it keeps the enclosing prefix;
        only the call's own arguments are mounted. ``None``: every child is mounted.
        """
        return None

    def handler_qualified_symbol(self, node: Node, symbols: SeamSymbols) -> str | None:
        """An already-qualified name for a handler expression, or ``None``.

        For a handler the language can name across files (a member of an imported
        module, say); the result is used verbatim, so it must be the qualified name
        the handler's component carries. ``None`` falls back to ``handler_symbol``
        qualified in the current scope.
        """
        return None

    def client_call_spec(self, call_node: Node, resolve: Callable[[Node], str]
    ) -> Optional[ClientCallSpec]:
        """An outbound HTTP/RPC call at ``call_node``, or ``None``.

        ``resolve`` evaluates an expression node to a string using the file's
        bindings, so a hook reads the URL argument rather than a line of text.
        """
        return None

    def type_client_target(self, class_node: Node) -> Optional[ClientTarget]:
        """Remote service this type declares itself a client of (``@FeignClient``).

        Returning a target switches the members below it from *serving* a contract
        to *addressing* one - the identity is declared, so no URL is parsed.
        """
        return None

    def declared_client_call_specs(self, func_node: Node, target: ClientTarget
    ) -> List[ClientCallSpec]:
        """Outbound calls declared *on a definition* inside a client type.

        A Feign method is a call site the AST never sees invoked: Spring supplies
        the body, so the contract lives entirely in the annotation.
        """
        return []

    def imported_symbols(self, root: Node) -> List[str]:
        """Fully-qualified symbols this file imports, in source order.

        The *symbol* an import names, never the package it sits in: a wildcard
        import names no symbol and must yield none, or one consumer would claim
        every type its provider exports.
        """
        return []

    def bindings(self, node: Node) -> List[Tuple[str, Node]]:
        """``(name, value_expression)`` pairs this node binds.

        Default covers the two universal shapes: a declarator with ``name``/
        ``value`` fields, and an assignment with ``left``/``right`` fields.
        """
        pairs: List[Tuple[str, Node]] = []
        if node.type in self.declarator_node_types:
            name = node.child_by_field_name("name")
            value = node.child_by_field_name("value")
            if name is not None and value is not None:
                pairs.append((self._binding_name(name), value))
        if node.type in self.assignment_node_types:
            left = node.child_by_field_name("left")
            right = node.child_by_field_name("right")
            if left is not None and right is not None:
                pairs.append((self._binding_name(left), right))
        return pairs

    @staticmethod
    def _binding_name(node: Node) -> str:
        """Normalize a binding target to the bare name used for lookups."""
        return node.text.decode("utf-8", errors="ignore").strip().lstrip("$")

    def helper_return(self, node: Node) -> Optional[Tuple[str, List[str], Node]]:
        """``(name, parameter_names, return_expression)`` for an inlinable helper.

        Only single-expression ``return`` bodies qualify. This is what lets
        ``getServiceUrl("ts-basic-service")`` - whose body is
        ``return "http://" + serviceName;`` - resolve to a real host without
        hardcoding the helper's name anywhere.
        """
        return None

    def string_literal_value(self, node: Node) -> Optional[str]:
        """The string this node denotes, if it is a plain literal."""
        return None

    def concat_operands(self, node: Node) -> Optional[List[Node]]:
        """Operands if ``node`` is a string concatenation, else ``None``."""
        return None

    def interpolation_parts(self, node: Node) -> Optional[List[object]]:
        """Parts of an interpolated string (``str`` literals and ``Node`` holes)."""
        return None

    def variable_reference_name(self, node: Node) -> Optional[str]:
        """The bound name this node reads, if it is a simple variable reference."""
        return None

    def inlinable_call(self, node: Node) -> Optional[Tuple[str, List[Node]]]:
        """``(callee_name, argument_nodes)`` if ``node`` is a plain call."""
        return None

    def config_reference(self, node: Node, symbols: SeamSymbols) -> Optional[str]:
        """The configuration key ``node`` reads its value from, or None.

        ``System.getenv("ORDER_URL")``, ``@Value("${order.url}")``, ``env('X')`` -
        the value is not in the source, but *where it comes from* is, and that is
        what a later pass resolves against the space's configuration rows. Only a
        key written as a literal qualifies: a computed key (``getenv(name)``) is
        not read off the source, so it stays the anonymous ``{expr}`` hole rather
        than becoming an identity guessed from an expression. A default the
        accessor carries is never part of the answer - folding it would invent a
        host from a code default. Languages with no hook (Terraform) keep None.
        """
        return None

    def _key_argument(self, args: Sequence[Node]) -> Optional[str]:
        """The key an accessor call names in its first argument, if it is a literal."""
        if not args:
            return None
        key = self.string_literal_value(args[0])
        return key or None

    @staticmethod
    def template_key(text: Optional[str]) -> Optional[str]:
        """The key a Spring-style ``${key}`` / ``${key:default}`` string names.

        The placeholder rule is ``models.placeholders``'s, not a second parser, so
        the key an annotation yields is byte-identical to what ``hole_variable``
        reads back off the rendered ``${key}``. Only text that is exactly one
        ``${...}`` hole names a key: a literal is a value, and in a mixed
        ``http://${h}:${p}`` no one key holds the whole value.
        """
        if not text or not text.startswith("${"):
            return None
        return hole_variable(text)

    # --- string-value resolution ----------------------------------------

    def resolve_string(self,
        node: Node,
        symbols: SeamSymbols,
        depth: int = 0,
        seen: Tuple[str, ...] = (),
    ) -> str:
        """Evaluate an expression to the string it builds, as far as the AST allows.

        Anything that cannot be followed (a method parameter, a field read from
        config) becomes a ``{name}`` placeholder rather than being dropped, because
        ``{name}`` is exactly the route-parameter shape the linker already
        normalizes to a wildcard - so a partially-resolved URL still matches.

        One value: the last of the *reaching* alternatives `resolve_strings`
        finds. For a name bound once, or declared empty and then assigned, that is
        the assigned value; for a name bound in two branch arms it is the second
        arm - which is why a call site's URL goes through `resolve_strings`, and
        this is what the other arguments (a verb, a header) go through.
        """
        return self.resolve_strings(node, symbols, depth, seen)[-1]

    def resolve_strings(self,
        node: Node,
        symbols: SeamSymbols,
        depth: int = 0,
        seen: Tuple[str, ...] = (),
        use: Optional[Node] = None,
    ) -> List[str]:
        """Every string ``node`` may evaluate to - one per *reaching* binding.

        ``resolve_string`` answers with a single value, and for a name bound more
        than once that is the last binding. That is right when a variable is
        declared empty and assigned once, and wrong when it is assigned in both
        arms of an ``if``/``else``: the arms are alternatives, and the last one
        happens to be the ``else``. A caller choosing between two services on a
        key prefix (``if (id.startsWith("G")) url = travel + …; else url =
        travel2 + …;``) then links to the second service only - every such call
        site in a corpus is silently attributed to one arm.

        A binding *reaches* the use when it is positioned before it and no later
        binding in the same or an enclosing block has replaced it
        (`_reaching_bindings`). The alternatives are the cross product over the
        parts of a concatenation, capped at ``_MAX_URL_ALTERNATIVES``, fully
        resolved values preferred over ones still holding a placeholder, in
        source order, without duplicates. Never empty: an unresolvable node is
        its placeholder, exactly as in ``resolve_string``.

        ``use`` is the expression whose value is being asked for (the URL
        argument); a binding positioned after it cannot reach it. Bindings
        *inside* it - the arguments of an inlined helper call - are not "after".
        """
        if depth > _MAX_RESOLVE_DEPTH:
            return [self._placeholder(node)]
        use = node if use is None else use

        literal = self.string_literal_value(node)
        if literal is not None:
            return [literal]

        parts = self.interpolation_parts(node)
        if parts is not None:
            return self._string_product([
                [part] if isinstance(part, str)
                else self.resolve_strings(part, symbols, depth + 1, seen, use)
                for part in parts
            ])

        operands = self.concat_operands(node)
        if operands is not None:
            return self._string_product([
                self.resolve_strings(operand, symbols, depth + 1, seen, use)
                for operand in operands
            ])

        name = self.variable_reference_name(node)
        if name is not None and name not in seen:
            resolved: List[str] = []
            for value in self._reaching_bindings(symbols.assignments.get(name) or [], use):
                for alternative in self.resolve_strings(value, symbols, depth + 1, seen + (name,), use):
                    if alternative and alternative not in resolved:
                        resolved.append(alternative)
            complete = [value for value in resolved if "{" not in value]
            chosen = complete or resolved
            if chosen:
                return chosen[:_MAX_URL_ALTERNATIVES]

        call = self.inlinable_call(node)
        if call is not None:
            callee, args = call
            helper = symbols.helpers.get(callee)
            if helper is not None:
                params, return_expression = helper
                return self.resolve_strings(return_expression,
                    symbols.with_arguments(params, args),
                    depth + 1,
                    seen + (callee,),
                    use,
                )

        # Consulted only once the binding and helper lookups have
        # failed, so a value the source does hold (a literal, an inlined
        # `getServiceUrl("ts-x")`) still wins and no resolved call moves. The hole
        # is written the way Spring writes one, so `hole_variable` reads the key
        # back unchanged and the configuration rows - keyed the same - can meet it.
        # A key that would not read back as itself (`a}b` renders a hole naming
        # `a`) is not rendered: a hole that names the wrong key is worse than one
        # naming none.
        key = self.config_reference(node, symbols)
        if key is not None and hole_variable(f"${{{key}}}") == key:
            return [f"${{{key}}}"]

        return [self._placeholder(node)]

    @staticmethod
    def _string_product(parts: List[List[str]]) -> List[str]:
        """Concatenate one choice from each part, every combination, bounded."""
        out = [""]
        for alternatives in parts:
            out = [head + tail for head in out for tail in (alternatives or [""])]
            if len(out) > _MAX_URL_ALTERNATIVES:
                out = out[:_MAX_URL_ALTERNATIVES]
        return out

    def _reaching_bindings(self, candidates: List[Node], use: Node) -> List[Node]:
        """The bindings that can still hold the name's value at ``use``.

        Two rules, both structural, both cheap:

        - A binding positioned after ``use`` cannot reach it (a loop-carried value
          is the one case this misses, and it errs toward the old answer). A
          binding *inside* ``use`` - the argument an inlined helper was called
          with - is not "after" it.
        - A later binding **kills** an earlier one when it sits in the same block
          or an enclosing block: control that reaches the use has passed through
          it, so the earlier value is gone. A later binding in a *sibling* block
          (the other arm of a branch) kills nothing: whichever arm ran, one of the
          two values is live, and the use sees both as alternatives.

        Blocks are the grammar's statement-list nodes (`block_node_types`); a
        branch body written without braces has none of its own, and its bindings
        then read as sequential - the previous behaviour, never a new wrong edge.
        """
        live = [value for value in candidates if value.start_byte < use.end_byte]
        paths = [self._block_path(value) for value in live]
        kept: List[Node] = []
        for index, value in enumerate(live):
            path = paths[index]
            killed = any(
                later.start_byte > value.start_byte and path[: len(paths[later_index])] == paths[later_index]
                for later_index, later in enumerate(live)
                if later_index > index
            )
            if not killed:
                kept.append(value)
        return kept

    def _block_path(self, node: Node) -> Tuple[int, ...]:
        """Ids of the statement-list nodes enclosing ``node``, outermost first."""
        path: List[int] = []
        current = node.parent
        while current is not None:
            if current.type in self.block_node_types:
                path.append(current.id)
            current = current.parent
        return tuple(reversed(path))

    @staticmethod
    def _placeholder(node: Node) -> str:
        """Render an unresolvable expression as a route-style path parameter.

        Always non-empty inside the braces: ``{name}`` is what both the route index
        and the linker already normalize to a single-segment wildcard, so a URL that
        is only partly resolvable still matches a route. A bare ``{}`` would slip
        past those ``\\{[^}]+\\}`` patterns and never match.
        """
        text = node.text.decode("utf-8", errors="ignore").strip()
        return f"{{{text}}}" if _SIMPLE_NAME.match(text) else "{expr}"

    def _classify(self, node: Node) -> Tuple[Optional[str], Optional[str]]:
        """
        Classify a node for the walk: returns ``(kind, name)`` where kind is
        ``"class"`` / ``"function"`` / ``"call"`` / ``None``.

        The default is purely data-driven off the node-type sets. Languages whose
        definitions aren't captured by a fixed node type (e.g. JS/TS functions
        bound to a ``const`` via an arrow/function expression) override this to
        recognize those forms, delegating to ``super()._classify`` for the rest.
        """
        node_type = node.type
        if node_type in self.class_node_types:
            return "class", self.node_name(node)
        if node_type in self.function_node_types:
            return "function", self.node_name(node)
        if node_type in self.call_node_types:
            return "call", None
        return None, None

    # --- the shared walk -------------------------------------------------

    def extract_from_file(self, file_path: str, space_id: str, source_code: bytes
    ) -> Tuple[List[Component], List[ExtractedEdge]]:
        """
        Extract components and intra-repo edges from one file.

        Returns ``(components, edges)``. Edges carry unresolved callee/superclass
        symbols; the KB builder resolves ``CALLS`` targets against the component
        set when it builds the call graph.
        """
        result = self.extract_all(file_path, space_id, source_code)
        return result.components, result.edges

    def extract_all(self, file_path: str, space_id: str, source_code: bytes
    ) -> ExtractionResult:
        """
        One walk over one file producing components, edges **and** service seams.

        Seams share the walk (rather than getting their own pass) precisely so
        they share the naming: a route's handler qualified name is produced by the
        same ``qualify(scope, name)`` call that names the handler component, which
        is what makes the two byte-identical.
        """
        result = ExtractionResult()
        components, edges = result.components, result.edges

        try:
            tree = self._parser().parse(source_code)
        except Exception as exc:  # noqa: BLE001 - a bad parse must not abort the repo
            logger.warning("Parse failed for %s (%s): %s", file_path, self.name, exc)
            result.parse_failed = True
            return result

        root = tree.root_node
        prefix = self.module_prefix(file_path, root)
        # For the import producers that resolve a relative path: the walk
        # is per file and single-threaded, so the current file is instance state.
        self._import_context = (file_path, prefix)

        def qualify(scope: Tuple[str, ...], name: str) -> str:
            segments = ([prefix] if prefix else []) + list(scope) + [name]
            return ".".join(segments)

        # File-level bindings (fields, module constants) plus every inlinable
        # helper, collected up front because a field may be declared *after* the
        # method that reads it. Locals are layered on per function below - sharing
        # one flat table would let a `requestUrl` in one method resolve a call in
        # another, which is a wrong answer rather than a missing one.
        file_symbols = self._file_symbols(root)

        # Route components already emitted for this file, keyed by ID. Two
        # registrations of the same method+path are two records but *one* HTTP
        # contract, so they share one node (and give it two HANDLED_BY edges) -
        # emitting it twice would put a duplicate ID in the component set, which is
        # exactly the collision unique component IDs exist to prevent.
        route_components: Dict[str, Component] = {}

        # Iterative DFS avoids Python recursion limits on large/deep files.
        # ``frame.enclosing`` is the enclosing callable as
        # (qualified_name, component_id) - the ID is needed because overloads
        # share a qualified name; see _Frame.
        stack: List[_Frame] = [
            _Frame(root, (), None, False, None, None, file_symbols, {})
        ]
        while stack:
            frame = stack.pop()
            node = frame.node
            kind, name = self._classify(node)

            # A datasource is opened at any scope, so this sits ahead of
            # the dispatch below rather than inside its enclosing-callable branch.
            if node.type in self.datasource_node_types:
                # Bound now, not looked up when called: the hook is synchronous, but a
                # partial cannot see a later frame by construction.
                datasource = self.datasource_spec(node, partial(self.resolve_string, symbols=frame.symbols)
                )
                if datasource is not None:
                    datasource.file_path = file_path
                    result.datasource_uses.append(datasource)

            # A route declared as a literal is one at any scope too - a route
            # table is data, so it is read here and the node's children still go
            # through the dispatch below.
            if node.type in self.route_table_node_types:
                for spec in self.route_table_specs(node):
                    handler = self._registered_handler_name(spec,
                        qualify,
                        frame.scope,
                        frame.symbols,
                        enclosing=frame.enclosing[0] if frame.enclosing is not None else None,
                    )
                    self._emit_route(result,
                        route_components,
                        spec,
                        handler,
                        frame.route_prefix,
                        space_id,
                        file_path,
                    )
                for binding in self.operation_binding_specs(node):
                    handler_name = self._binding_handler_name(binding, qualify, frame.scope, frame.symbols)
                    if handler_name is not None:
                        result.operation_bindings.append(OperationBinding(binding.operation_id,
                            handler_name,
                            file_path,
                            binding.line,
                        ))

            if kind == "class":
                if not name:
                    self._push_children(stack, frame)
                    continue
                qn = qualify(frame.scope, name)
                component = self._component(node, space_id, self.type_kind(node), name, qn, file_path, frame.scope
                )
                components.append(component)
                for parent in self.superclass_names(node):
                    edges.append(ExtractedEdge(qn, parent, "INHERITS", from_id=component.id)
                    )
                for abstraction in self.implemented_names(node):
                    edges.append(ExtractedEdge(qn, abstraction, "IMPLEMENTS", from_id=component.id)
                    )
                # Members defined directly under a type become methods.
                # A type-level mapping is a prefix for the members below it, not a
                # route of its own - nothing handles the prefix by itself.
                self._push_children(stack,
                    frame,
                    scope=frame.scope + (name,),
                    in_class=True,
                    route_prefix=self.type_route_prefix(node) or frame.route_prefix,
                    client_target=self.type_client_target(node) or frame.client_target,
                    # This type's fields, so a call through one knows its type.
                    declared_types=self._scoped_types(node, frame.declared_types, skip_function_bodies=True
                    ),
                )

            elif kind == "function":
                if not name:
                    self._push_scope_children(stack, frame)
                    continue
                qn = qualify(frame.scope, name)
                comp_type = "method" if frame.in_class else "function"
                component = self._component(node, space_id, comp_type, name, qn, file_path, frame.scope
                )
                components.append(component)
                if frame.client_target is not None:
                    # Inside a declared client, a mapping annotation addresses a
                    # *remote* contract - the type serves nothing of its own.
                    for spec in self.declared_client_call_specs(node, frame.client_target):
                        result.client_calls.append(self._client_call(spec, qn, space_id, file_path)
                        )
                else:
                    for spec in self.route_specs(node):
                        self._emit_route(result,
                            route_components,
                            spec,
                            qn,
                            frame.route_prefix,
                            space_id,
                            file_path,
                        )
                # A listener annotation is a subscription declared on the method:
                # the seam's caller is the method, exactly as a route's
                # handler is.
                for topic_spec in self.topic_specs(node):
                    result.topic_uses.append(self._topic_use(topic_spec, qn, space_id, file_path))
                # Inside a body we are a function scope, not a class scope.
                self._push_children(stack,
                    frame,
                    scope=frame.scope + (name,),
                    # (qualified_name, component_id): the name addresses seams,
                    # the ID attributes edges to the right overload.
                    enclosing=(qn, component.id),
                    in_class=False,
                    # Layer on this function's locals; the outer scope is the
                    # enclosing frame's, so a closure still sees its parent's.
                    symbols=self._scoped_symbols(node, frame.symbols),
                    declared_types=self._scoped_types(node, frame.declared_types, skip_function_bodies=True),
                )

            elif kind == "call":
                if frame.enclosing is not None:
                    callee = self.callee_name(node)
                    if callee:
                        receiver = self.callee_receiver(node)
                        edges.append(ExtractedEdge(frame.enclosing[0],
                                callee,
                                "CALLS",
                                from_id=frame.enclosing[1],
                                to_arity=self.callee_arity(node),
                                to_receiver=receiver,
                                to_receiver_type=self._receiver_type(receiver, frame.declared_types
                                ),
                            )
                        )
                    for spec in self._client_call_specs(node, frame.symbols):
                        # The seam is keyed by the caller's *qualified name*: that
                        # is what the cross-repo linker joins on. One spec
                        # per URL the call can address: a URL bound in both
                        # arms of an if/else is two seams, not the last one.
                        result.client_calls.append(self._client_call(spec, frame.enclosing[0], space_id, file_path
                            )
                        )
                    use_spec = self.topic_use_spec(node, lambda n: self.resolve_string(n, frame.symbols))
                    if use_spec is not None:
                        result.topic_uses.append(self._topic_use(use_spec, frame.enclosing[0], space_id, file_path)
                        )
                for spec in self.registered_route_specs(node):
                    handler = self._registered_handler_name(spec,
                        qualify,
                        frame.scope,
                        frame.symbols,
                        enclosing=frame.enclosing[0] if frame.enclosing is not None else None,
                    )
                    self._emit_route(result,
                        route_components,
                        spec,
                        handler,
                        frame.route_prefix,
                        space_id,
                        file_path,
                    )
                # Recurse to catch calls nested in the arguments - under the prefix
                # this call mounts them at, if it mounts them at one.
                call_prefix = self.call_route_prefix(node)
                if call_prefix is not None:
                    pushed = len(stack)
                    self._push_children(stack,
                        frame,
                        route_prefix=join_route_path(frame.route_prefix, call_prefix),
                    )
                    unmounted = self.call_route_prefix_receiver(node)
                    for index in range(pushed, len(stack)):
                        if unmounted is not None and stack[index].node == unmounted:
                            stack[index] = stack[index]._replace(route_prefix=frame.route_prefix)
                else:
                    self._push_children(stack, frame)

            elif node.type in self.anonymous_function_node_types:
                self._push_scope_children(stack, frame)

            else:
                self._push_children(stack, frame)

        self._emit_module(result, prefix, file_path, space_id, root)
        self._emit_imports(result, root)
        return result

    def _emit_module(self, result: ExtractionResult, prefix: str, file_path: str, space_id: str,
        root: Node,
    ) -> None:
        """One ``module`` node per namespace a file declares, with ``CONTAINS`` to its
        top-level declarations.

        The namespace is what ``module_prefix`` already computes to name every
        component, so the node's id is the prefix every member's id begins with -
        one naming path. A file-scoped language (Python, JS, TS) gets the
        file as the node's path and span; a namespace-scoped one (Java, Kotlin,
        PHP) gets the directory and no span, because the package spans files and
        every file in it emits the same node - the builder keeps one, on the route
        precedent. A file declaring no namespace (a packageless Java file) declares
        no module, so it gets no node and its members no ``CONTAINS``.
        """
        if not prefix:
            return
        if self.module_is_file_scoped:
            path = file_path.replace("\\", "/")
            end_row, end_col = root.end_point
            end_line: Optional[int] = max(1, end_row + (1 if end_col > 0 else 0))
        else:
            parent = str(PurePosixPath(file_path.replace("\\", "/")).parent)
            path = "" if parent in (".", "") else parent
            path = path or "."
            end_line = None
        module = Component(id=f"{space_id}::{prefix}",
            type="module",
            name=prefix.rsplit(".", 1)[-1],
            qualified_name=prefix,
            file_path=path,
            start_line=1,
            end_line=end_line,
            language=self.name,
            space_id=space_id,
            # A namespace rename is a new module: nothing path-independent to carry.
            stable_key=None,
        )
        members = [
            component
            for component in result.components
            if component.type not in ("route", "module")
            and component.qualified_name.rpartition(".")[0] == prefix
        ]
        result.components.append(module)
        for member in members:
            result.edges.append(ExtractedEdge(prefix, member.qualified_name, "CONTAINS", from_id=module.id)
            )

    def _emit_imports(self, result: ExtractionResult, root: Node) -> None:
        """Record what this file imports, attributed to the unit that imports it.

        An import is file-scoped while every graph node is a declaration, so the
        edge is attributed to the file's outermost declaration - the component
        whose compilation is what needs the symbol - or, for a language whose
        importing unit *is* the module (Python, JS, TS), to the module node.
        A file declaring nothing (a Java ``package-info``) yields no edge rather
        than a nameless source.
        """
        modules = [component for component in result.components if component.type == "module"]
        declarations = [
            component
            for component in result.components
            if component.type not in ("route", "module")
        ]
        if self.imports_owned_by_module and modules:
            owner = modules[0]
        elif declarations:
            owner = min(declarations, key=lambda c: (c.start_line, c.qualified_name))
        else:
            # A namespace-scoped file declaring nothing (a Java `package-info`) has
            # imports and no unit to hang them on; the package node is not one -
            # its imports are annotations' business, not the package's coupling.
            return
        for symbol in self.imported_symbols(root):
            result.edges.append(ExtractedEdge(owner.qualified_name, symbol, "IMPORTS", from_id=owner.id
                )
            )

    # --- seam record construction ---------------------------------------

    def _emit_route(self,
        result: ExtractionResult,
        route_components: Dict[str, Component],
        spec: RouteSpec,
        handler_qualified_name: str,
        route_prefix: Optional[str],
        space_id: str,
        file_path: str,
    ) -> None:
        """Record one route as a seam record **and** as a graph node.

        Three things happen together, deliberately in one place:

        * the ``Route`` seam record the cross-repo linker joins on;
        * a ``Component(type="route")`` - the node a ``CALLS_REMOTE`` edge lands on
          and that ``search_components``/``get_component`` can answer for. Before
          this, routes were detected and then dumped into a side file as loose dicts,
          so "what handles ``GET /api/bids``?" had no answer;
        * an unresolved ``HANDLED_BY`` edge from the route to its handler. Emitted
          unresolved, like every other edge the walk produces, because the handler
          may be defined later in the file or (Express) named only as an argument;
          ``kb_builder`` resolves it against the space's component set.

        The route's own ID is stamped onto the record here rather than looked up
        later: the node was just created, so the record carries the real ID and the
        linker never has to rebuild one from a name.
        """
        route = self._route(spec, handler_qualified_name, route_prefix, space_id, file_path
        )
        component = self._route_component(route, spec, space_id, file_path)
        route.route_component_id = component.id

        if component.id not in route_components:
            route_components[component.id] = component
            result.components.append(component)

        result.edges.append(ExtractedEdge(component.qualified_name,
                handler_qualified_name,
                "HANDLED_BY",
                from_id=component.id,
            )
        )
        result.routes.append(route)

    def _route_component(self, route: Route, spec: RouteSpec, space_id: str, file_path: str
    ) -> Component:
        """The node for one HTTP contract.

        ``name`` is the contract as a caller writes it (``GET /api/v1/...``) because
        that is the string an agent has in hand - out of a log line, a trace, an
        incident report - and it is what the substring ranker matches on, so the
        headline question is answerable with the text the agent already has.

        ``stable_key`` is the contract itself: unlike a Python/JS callable, whose
        qualified name (and therefore ID) is derived from the file path, a route's
        identity contains no path at all, so moving the declaration between files
        changes nothing and the incremental rebuild has nothing to remap.
        """
        return Component(id=f"{space_id}::{route.qualified_name}",
            type="route",
            name=f"{route.method.upper()} {route.path}",
            qualified_name=route.qualified_name,
            file_path=file_path,
            start_line=spec.line,
            end_line=spec.line,
            language=self.name,
            space_id=space_id,
            stable_key=route.qualified_name,
            framework=spec.framework,
        )

    def _route(self,
        spec: RouteSpec,
        handler_qualified_name: str,
        route_prefix: Optional[str],
        space_id: str,
        file_path: str,
    ) -> Route:
        return Route(space_id=space_id,
            handler_qualified_name=handler_qualified_name,
            method=spec.method,
            path=join_route_path(route_prefix, spec.path),
            file_path=file_path,
            line=spec.line,
            framework=spec.framework,
        )

    def _client_call_specs(self, call_node: Node, symbols: SeamSymbols
    ) -> List[ClientCallSpec]:
        """The outbound calls at one call site: one per URL it can address.

        Every language hook asks ``resolve`` for the URL argument exactly once,
        so the node it asked about is the URL node. When that node has more than
        one reaching value (`resolve_strings`), the hook is re-run once per value
        with a resolver that answers that value for the URL node and resolves
        everything else as before - so a hook that inspects or reshapes the URL
        it was given keeps doing so, per alternative.
        """
        previous, self._call_symbols = self._call_symbols, symbols
        try:
            return self._client_call_specs_in_scope(call_node, symbols)
        finally:
            self._call_symbols = previous

    def _client_call_specs_in_scope(self, call_node: Node, symbols: SeamSymbols
    ) -> list[ClientCallSpec]:
        asked: list[Node] = []

        def record(node: Node) -> str:
            asked.append(node)
            return self.resolve_string(node, symbols)

        spec = self.client_call_spec(call_node, record)
        if spec is None:
            return []
        if len(asked) != 1:
            return self._with_url_origins([spec], symbols)
        url_node = asked[0]
        alternatives = self.resolve_strings(url_node, symbols)
        if len(alternatives) <= 1:
            return self._with_url_origins([spec], symbols)

        def same_node(node: Node) -> bool:
            return (node.start_byte, node.end_byte) == (url_node.start_byte, url_node.end_byte)

        specs: List[ClientCallSpec] = []
        for alternative in alternatives:
            candidate = self.client_call_spec(call_node,
                lambda node, value=alternative: value if same_node(node) else self.resolve_string(node, symbols),
            )
            if candidate is not None and candidate not in specs:
                specs.append(candidate)
        return self._with_url_origins(specs or [spec], symbols)

    def bound_literal(self, node: Node, literal_types: frozenset[str]) -> Node | None:
        """``node`` when it is a literal of ``literal_types``, else the literal its name holds.

        An options argument is as often a name as an inline object
        (``const opts = { method: 'POST' }; fetch(url, opts)``). The name's value
        is the last of its bindings that reaches the call (`_reaching_bindings`,
        the rule `resolve_string` answers with); when that binding is not a
        literal of the wanted type - a parameter, a builder call - there is no
        object to read and the answer is None, so the hook keeps its default.
        Only meaningful inside a ``client_call_spec`` hook (`_call_symbols`).
        """
        if node.type in literal_types:
            return node
        name = self.variable_reference_name(node)
        symbols = self._call_symbols
        if name is None or symbols is None:
            return None
        reaching = self._reaching_bindings(symbols.assignments.get(name) or [], node)
        if not reaching:
            return None
        value = self._unwrapped(reaching[-1])
        return value if value.type in literal_types else None

    def _with_url_origins(self, specs: list[ClientCallSpec], symbols: SeamSymbols
    ) -> list[ClientCallSpec]:
        """Fill ``url_origin`` on each spec whose host is the anonymous hole."""
        for spec in specs:
            if (
                spec.url_origin is None
                and spec.url_node is not None
                and extract_placeholder_from_url(spec.url) == ANONYMOUS_HOLE
            ):
                spec.url_origin = self.url_origin_of(spec.url_node, symbols)
        return specs

    def url_origin_of(self, url_node: Node, symbols: SeamSymbols) -> str | None:
        """``"call <callee>(...)"`` when the URL's host came from a runtime call.

        The anonymous ``{expr}`` host says only that the value is computed. When
        the host-position expression - the URL node itself, the leading part of
        the template or concatenation it is built from, or the last value bound
        to the name that part reads - is a call that is not a configuration
        accessor, the call is named so the unresolved seam says where its host
        comes from (``registry.lookupService(name)``). Evidence only: the
        callee is never turned into an identity.
        """
        node: Node | None = url_node
        seen: set[str] = set()
        for _ in range(_MAX_RESOLVE_DEPTH):
            if node is None:
                return None
            node = self._unwrapped(node)
            parts = self.interpolation_parts(node)
            if parts is not None:
                # `http://${host}/x`: a bare scheme literal is not the host.
                if parts and isinstance(parts[0], str) and _BARE_SCHEME.match(parts[0]):
                    parts = parts[1:]
                head = parts[0] if parts else None
                node = head if isinstance(head, Node) else None
                continue
            operands = self.concat_operands(node)
            if operands is not None:
                # `'http://' + host + '/x'`: the same bare-scheme skip.
                if len(operands) > 1 and _BARE_SCHEME.match(self.string_literal_value(operands[0]) or ""):
                    operands = operands[1:]
                node = operands[0] if operands else None
                continue
            name = self.variable_reference_name(node)
            if name is not None:
                bound = symbols.assignments.get(name) or []
                if name in seen or not bound:
                    return None
                seen.add(name)
                node = bound[-1]
                continue
            call = self.inlinable_call(node)
            if call is None or self.config_reference(node, symbols) is not None:
                return None
            return f"call {call[0]}(...)"
        return None

    @staticmethod
    def _unwrapped(node: Node) -> Node:
        """``node`` without the ``await`` / parentheses that only wrap a value."""
        while node.type in _VALUE_WRAPPERS and node.named_child_count == 1:
            child = node.named_children[0]
            if child is None:
                break
            node = child
        return node

    def _client_call(self, spec: ClientCallSpec, caller: str, space_id: str, file_path: str
    ) -> ClientCall:
        return ClientCall(space_id=space_id,
            caller_qualified_name=caller,
            method=spec.method,
            url_pattern=spec.url,
            file_path=file_path,
            line=spec.line,
            client_type=spec.client_type,
            url_origin=spec.url_origin,
        )

    def _topic_use(self, spec: TopicSpec, caller: str, space_id: str, file_path: str
    ) -> TopicUse:
        direction: Direction = "EMITS" if spec.direction == "EMITS" else "SUBSCRIBES"
        return TopicUse(space_id=space_id,
            caller_qualified_name=caller,
            direction=direction,
            raw=spec.topic,
            client_type=spec.client_type,
            file_path=file_path,
            line=spec.line,
        )

    def _registered_handler_name(self,
        spec: RouteSpec,
        qualify: Callable[[Tuple[str, ...], str], str],
        scope: Tuple[str, ...],
        symbols: SeamSymbols,
        *,
        enclosing: str | None = None,
    ) -> str:
        """Name the handler of a registration-style route.

        A named symbol goes through ``qualify`` like any other component, so the ID
        matches. An inline anonymous handler has no AST identity to borrow, so it
        gets a stable name anchored on the route it serves; that name will not be in
        the component set, and the ingest-time integrity check counts it rather than
        letting it pass as resolved.

        A name the language qualifies itself (``handler_qualified_symbol``) is used
        verbatim: it already carries its module, which need not be this file's.

        A handler the spec marks ``handler_in_owner`` (Java's ``this::fn``) is a
        method of the type enclosing the registering method, so it is named in that
        type: ``enclosing`` (the registering callable's qualified name) minus its
        last segment. Registered outside any callable, the scope already is the type.
        """
        node = spec.handler_node
        if node is not None:
            qualified = self.handler_qualified_symbol(node, symbols)
            if qualified is not None:
                return qualified
        if spec.handler_symbol:
            if spec.handler_in_owner and enclosing:
                return f"{enclosing.rsplit('.', 1)[0]}.{spec.handler_symbol}"
            return qualify(scope, spec.handler_symbol)
        if node is not None:
            symbol = self.handler_symbol(node)
            if symbol:
                return qualify(scope, symbol)
        slug = re.sub(r"[^A-Za-z0-9]+", "_", spec.path).strip("_") or "root"
        return qualify(scope, f"{spec.method.lower()}_{slug}")

    def _binding_handler_name(self,
        spec: OperationBindingSpec,
        qualify: Callable[[tuple[str, ...], str], str],
        scope: tuple[str, ...],
        symbols: SeamSymbols,
    ) -> str | None:
        """Name a handler-map value the way ``_registered_handler_name`` names a
        registration's handler: the language's own qualified name first, else the
        simple name qualified in scope. No anonymous slug - a binding to nothing is
        not a binding."""
        qualified = self.handler_qualified_symbol(spec.handler_node, symbols)
        if qualified is not None:
            return qualified
        symbol = self.handler_symbol(spec.handler_node)
        return qualify(scope, symbol) if symbol else None

    def handler_symbol(self, node: Node) -> Optional[str]:
        """Simple name of a handler passed as an argument, if it names a symbol."""
        text = node.text.decode("utf-8", errors="ignore").strip()
        if _SIMPLE_NAME.match(text):
            return text.split(".")[-1]
        return None

    # --- binding collection ---------------------------------------------

    def _file_symbols(self, root: Node) -> SeamSymbols:
        """File-scope bindings (fields, module constants) plus all helpers."""
        symbols = SeamSymbols(self._bindings_in(root, skip_function_bodies=True), {}
        )
        # Helpers are functions, so they live inside the bodies just skipped.
        for node in self._iter_in_order(root):
            helper = self.helper_return(node)
            if helper is not None:
                name, params, return_expression = helper
                symbols.helpers[name] = (params, return_expression)
        return symbols

    def _scoped_symbols(self, func_node: Node, outer: SeamSymbols) -> SeamSymbols:
        """``outer`` with this function's own locals layered on top.

        Only the function's *own* locals: a nested function's body - named or not -
        is skipped, because its bindings are not visible here. Before,
        a ``const url`` inside a callback reached the parent's ``fetch(url)`` as an
        alternative. The nested function layers them on when the walk enters it.
        """
        local = self._bindings_in(func_node, skip_function_bodies=True)
        if not local:
            return outer
        merged = dict(outer.assignments)
        # A local *shadows* an outer binding of the same name rather than
        # extending it, so a field is not consulted for a name the method rebinds.
        merged.update(local)
        return SeamSymbols(merged, outer.helpers)

    def _scoped_types(self, node: Node, outer: Dict[str, str], skip_function_bodies: bool = False
    ) -> Dict[str, str]:
        """``outer`` with the types ``node`` declares layered on top."""
        local = {}
        for child in self._iter_in_order(node, skip_function_bodies):
            for name, declared in self.type_bindings(child):
                if name and declared:
                    local[name] = declared
        if not local:
            return outer
        merged = dict(outer)
        merged.update(local)
        return merged

    @staticmethod
    def _receiver_type(receiver: Optional[str], declared_types: Dict[str, str]
    ) -> Optional[str]:
        """The declared type of the name ``receiver`` reads, or None.

        Only a bare name or one member access off the calling object is read: in a
        longer chain the trailing name is a member of something else, whose type is
        not this scope's to claim.
        """
        if not receiver:
            return None
        segments = [receiver.strip()]
        for separator in _MEMBER_ACCESS:
            segments = [part for chunk in segments for part in chunk.split(separator)]
        segments = [segment.strip().lstrip("$") for segment in segments]
        if len(segments) == 2 and segments[0] in SELF_RECEIVERS:
            segments = segments[1:]
        if len(segments) != 1:
            return None
        return declared_types.get(segments[0])

    def _bindings_in(self, root: Node, skip_function_bodies: bool = False
    ) -> Dict[str, List[Node]]:
        """Every ``name -> [value expressions]`` bound under ``root``, in order."""
        found: Dict[str, List[Node]] = {}
        for node in self._iter_in_order(root, skip_function_bodies):
            if node is root:
                continue
            for name, value in self.bindings(node):
                if name:
                    found.setdefault(name, []).append(value)
        return found

    def _iter_in_order(self, root: Node, skip_function_bodies: bool = False
    ) -> Iterator[Node]:
        """Pre-order traversal in source order (bindings must be ordered)."""
        stack = [root]
        while stack:
            node = stack.pop()
            yield node
            # An unnamed function's body is a scope of its own too: its
            # bindings are layered on when the walk enters it, never hoisted out.
            if (skip_function_bodies
                and node is not root
                and (node.type in self.function_node_types
                     or node.type in self.anonymous_function_node_types)
            ):
                continue
            stack.extend(reversed(node.children))

    def _push_scope_children(self, stack: list[_Frame], frame: _Frame) -> None:
        """Push an unnamed function's children with its own locals layered on.

        An anonymous or arrow function is a scope like a named one: its locals
        layer on - and shadow - the enclosing frame's, exactly as a named
        function's do, so a ``const url`` in one ``it()`` callback never reaches a
        sibling callback's call, while a closure still sees its parent's
        bindings. It is not a component, so the caller (``enclosing``) and the
        qualified-name scope are the enclosing function's. Within one function
        every reaching binding still yields its own record.
        """
        self._push_children(stack,
            frame,
            symbols=self._scoped_symbols(frame.node, frame.symbols),
            declared_types=self._scoped_types(frame.node, frame.declared_types, skip_function_bodies=True),
        )

    @staticmethod
    def _push_children(stack: List["_Frame"],
        frame: "_Frame",
        scope: Optional[Tuple[str, ...]] = None,
        # (qualified_name, component_id) - see _Frame.
        enclosing: Optional[Tuple[str, str]] = _UNSET,
        in_class: Optional[bool] = None,
        route_prefix: Optional[str] = _UNSET,
        client_target: Optional[ClientTarget] = _UNSET,
        symbols: Optional[SeamSymbols] = None,
        declared_types: Optional[Dict[str, str]] = None,
    ) -> None:
        """Push ``frame``'s children, inheriting the frame unless overridden."""
        child_frame = _Frame(frame.node,
            frame.scope if scope is None else scope,
            frame.enclosing if enclosing is _UNSET else enclosing,
            frame.in_class if in_class is None else in_class,
            frame.route_prefix if route_prefix is _UNSET else route_prefix,
            frame.client_target if client_target is _UNSET else client_target,
            frame.symbols if symbols is None else symbols,
            frame.declared_types if declared_types is None else declared_types,
        )
        # Push in reverse so the stack pops children in source order.
        for child in reversed(frame.node.children):
            stack.append(child_frame._replace(node=child))

    def signature_discriminator(self, node: Node, comp_type: str) -> str:
        """
        The suffix that makes an overload's ID distinct.

        ``#<arity>`` for every callable, plus ``:<hash>`` of the parameter *type*
        list when the language has types and arity alone would still collide
        (``f(String)`` vs ``f(List<String>)``). Empty for non-callables.

        Deliberately derived from nothing but this declaration: it does not
        depend on what else the file contains, so adding or removing a sibling
        overload never renames an existing component.
        """
        if comp_type not in ("function", "method"):
            return ""
        arity = self.parameter_count(node)
        if arity is None:
            return ""
        suffix = f"{ID_DISCRIMINATOR}{arity}"
        type_signature = self.parameter_type_signature(node)
        if type_signature:
            # Changing this rewrites every stored component ID and vector key.
            digest = hashlib.sha256(type_signature.encode("utf-8")).hexdigest()[:6]
            suffix = f"{suffix}:{digest}"
        return suffix

    def _component(self,
        node: Node,
        space_id: str,
        comp_type: str,
        name: str,
        qualified_name: str,
        file_path: str,
        scope: Tuple[str, ...] = (),
    ) -> Component:
        params = self.parameter_list(node)
        signature = f"{name}{self._text(params)}" if params is not None else None
        discriminator = self.signature_discriminator(node, comp_type)
        arity = self.parameter_count(node) if comp_type in ("function", "method") else None
        # Path-independent identity: the in-file scope chain plus
        # the signature discriminator. Languages that derive the namespace from
        # the file path (Python, JS) change every qualified_name - and therefore
        # every ID - on a rename; this key does not, so the incremental rebuild
        # can tell a rename from a delete and carry inbound edges across.
        stable_key = ".".join(list(scope) + [name]) + discriminator
        return Component(id=f"{space_id}::{qualified_name}{discriminator}",
            type=cast(ComponentType, comp_type),
            name=name,
            qualified_name=qualified_name,
            file_path=file_path,
            start_line=node.start_point[0] + 1,
            end_line=node.end_point[0] + 1,
            signature=signature,
            language=self.name,
            space_id=space_id,
            stable_key=stable_key,
            arity=arity,
        )


# --- registry (mirrors connectors.register_connector) --------------------

_REGISTRY: List[Type[LanguageExtractor]] = []


def register_language(cls: Type[LanguageExtractor]) -> Type[LanguageExtractor]:
    """Class decorator: register a language extractor for name/extension dispatch."""
    _REGISTRY.append(cls)
    return cls


def registered_languages() -> List[Type[LanguageExtractor]]:
    """Return registered language extractor classes, in registration order."""
    return list(_REGISTRY)


def get_extractor(language: str) -> Optional[LanguageExtractor]:
    """Instantiate the extractor for a language name, or ``None`` if unsupported."""
    for cls in _REGISTRY:
        if cls.name == language:
            return cls()
    return None


def language_extensions() -> Dict[str, List[str]]:
    """Registry-derived ``{language: [extensions]}`` map for file discovery."""
    return {cls.name: list(cls.extensions) for cls in _REGISTRY}


def language_of_path(path: Path) -> Optional[str]:
    """Return the registered language owning ``path``'s suffix, or ``None``.

    Longest matching suffix wins: ``x.tf.json`` is claimed by the
    ``.tf.json`` extension and never by a language owning bare ``.json``, whatever
    the registration order. Matching on ``Path.suffix`` alone saw only ``.json``.
    """
    name = path.name
    best: Optional[Tuple[str, str]] = None
    for cls in _REGISTRY:
        for extension in cls.extensions:
            if name.endswith(extension) and (best is None or len(extension) > len(best[0])):
                best = (extension, cls.name)
    return best[1] if best else None
