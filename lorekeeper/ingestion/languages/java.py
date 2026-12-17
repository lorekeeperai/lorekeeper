"""
Java language extractor (Tree-sitter).

Also carries the Spring seam reader: a controller's address is split
across a type-level ``@RequestMapping`` and a method-level ``@GetMapping``, and an
outbound ``RestTemplate`` call names its target through a local variable rather
than a literal. Both are read off the AST here; the base walk does the naming.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import tree_sitter_java
from tree_sitter import Node

from lorekeeper.ingestion.languages.base import SeamSymbols, register_language
from lorekeeper.ingestion.languages.jvm_chains import ChainLink, JvmClientChains
from lorekeeper.ingestion.languages.seams import (
    LISTENER_ANNOTATIONS,
    MICRONAUT_CLIENT_ANNOTATION,
    MICRONAUT_CLIENT_ARGUMENTS,
    MP_BASE_URI_ARGUMENTS,
    MP_CONFIG_KEY_ARGUMENTS,
    MP_REST_CLIENT_ANNOTATION,
    TEMPLATE_SEND_METHODS,
    TopicSpec,
    FEIGN_PATH_ARGUMENTS,
    FEIGN_SERVICE_ARGUMENTS,
    REST_TEMPLATE_METHODS,
    REST_TEMPLATE_RECEIVER_HINTS,
    ROUTE_PATH_ARGUMENTS,
    ROUTER_VERBS,
    SPRING_MAPPING_METHODS,
    WEBFLUX_ROUTE_METHODS,
    ClientCallSpec,
    ClientTarget,
    RouteSpec,
    annotation_route_prefix,
    annotation_route_specs,
    client_target_url,
    declared_client_route_calls,
    declared_client_target,
    normalize_method,
)

#: Spring config accessors that take the key as their first argument.
_PROPERTY_ACCESSORS = frozenset({"getProperty", "getRequiredProperty"})
#: ``@Value``'s one attribute; ``@ConfigurationProperties``' prefix and its alias.
_VALUE_ARGUMENTS = frozenset({"value"})
_PREFIX_ARGUMENTS = frozenset({"prefix", "value"})
#: Vert.x ``Route`` methods that attach the handler to a router call.
_VERTX_HANDLER_METHODS = frozenset({"handler", "blockingHandler"})
#: Expressions a call-style route's handler is written as.
_HANDLER_EXPRESSION_TYPES = frozenset({"method_reference", "lambda_expression"})
#: Where the search for an enclosing WebFlux `nest(...)` stops: a routing function
#: never spans a declaration.
_NEST_SEARCH_STOPS = frozenset({"method_declaration", "constructor_declaration", "class_body",
    "field_declaration"})


@register_language
class JavaExtractor(JvmClientChains):
    name = "java"
    extensions = (".java",)
    class_node_types = frozenset(
        {
            "class_declaration",
            "interface_declaration",
            "enum_declaration",
            "record_declaration",
            "annotation_type_declaration",
        }
    )
    function_node_types = frozenset({"method_declaration", "constructor_declaration"})
    call_node_types = frozenset({"method_invocation"})
    #: Unnamed functions scope their own locals (see the base walk).
    anonymous_function_node_types = frozenset({"lambda_expression"})
    _namespace_node_types = frozenset({"package_declaration"})
    declarator_node_types = frozenset({"variable_declarator"})
    assignment_node_types = frozenset({"assignment_expression"})

    @classmethod
    def _grammar(cls):
        return tree_sitter_java.language()

    def callee_name(self, call_node: Node) -> Optional[str]:
        name = call_node.child_by_field_name("name")
        return self._text(name) if name is not None else None

    def callee_receiver(self, call_node: Node) -> Optional[str]:
        return self._text(call_node.child_by_field_name("object")) or None

    def imported_symbols(self, root: Node) -> List[str]:
        """Each ``import a.b.C;``, as the qualified name it names.

        ``import a.b.*;`` is skipped: the grammar leaves the ``scoped_identifier``
        at the package, so admitting it would name a package as though it were a
        symbol. ``import static a.b.C.m`` is kept - it names a member, and whether
        that member is a component is what resolution answers.
        """
        symbols: List[str] = []
        for child in root.children:
            if child.type != "import_declaration":
                continue
            if any(c.type == "asterisk" for c in child.children):
                continue
            name = next(
                (c for c in child.children if c.type in ("scoped_identifier", "identifier")),
                None,
            )
            if name is not None:
                symbols.append(self._text(name))
        return symbols

    # --- seams: annotation routes (Spring, JAX-RS, Micronaut) -------------

    def type_route_prefix(self, class_node: Node) -> Optional[str]:
        return annotation_route_prefix(
            self._annotations(class_node), self._annotation_name, self._annotation_paths
        )

    def route_specs(self, func_node: Node) -> List[RouteSpec]:
        return annotation_route_specs(
            self._annotations(func_node),
            self._annotation_name,
            self._annotation_paths,
            self._annotation_verb,
            func_node.start_point[0] + 1,
            self._annotation_has_arguments,
        )

    # --- seams: call-style routes (Vert.x, WebFlux functional) -------------

    def registered_route_specs(self, call_node: Node) -> list[RouteSpec]:
        """Routes a call registers.

        Vert.x chains the handler onto a router call -
        ``router.get("/x").handler(h)``, ``router.route(HttpMethod.GET, "/x")`` -
        so the route is the outer ``.handler(...)``, never the bare verb call, which
        registers nothing. WebFlux's functional routing passes path and handler
        together: ``route().GET("/x", h::fn)`` or ``route(GET("/x"), h::fn)``; the
        predicate ``GET("/x")`` is only part of a route, never one by itself.
        """
        name = self.callee_name(call_node) or ""
        if name in _VERTX_HANDLER_METHODS:
            spec = self._vertx_route(call_node)
        elif name in WEBFLUX_ROUTE_METHODS:
            spec = self._webflux_builder_route(call_node, name)
        elif name == "route":
            spec = self._webflux_route_call(call_node)
        else:
            spec = None
        return [spec] if spec is not None else []

    def call_route_prefix(self, call_node: Node) -> str | None:
        """WebFlux ``nest(path("/p"), ...)`` mounts the routes inside it at ``/p``.

        Also ``RouterFunctions.nest(...)`` and the builder's ``.nest(path("/p"),
        b -> ...)``. A ``nest`` whose predicate is not a literal ``path(...)`` has
        no prefix to give - and the routes under it are not emitted at all (see
        ``_under_unknown_nest``): a route under an unknown prefix is a wrong path.
        """
        if (self.callee_name(call_node) or "") != "nest":
            return None
        return self._nest_prefix(call_node)

    def call_route_prefix_receiver(self, call_node: Node) -> Node | None:
        """A builder's ``.nest(...)`` mounts its arguments, never its receiver chain."""
        return call_node.child_by_field_name("object")

    def _nest_prefix(self, nest_call: Node) -> str | None:
        """The literal path of a ``nest(path("<literal>"), routes)`` call, else None."""
        args = self._call_arguments(nest_call)
        if len(args) != 2 or args[0].type != "method_invocation":
            return None
        predicate = args[0]
        predicate_args = self._call_arguments(predicate)
        if (self.callee_name(predicate) or "") != "path" or len(predicate_args) != 1:
            return None
        return self._route_path(predicate_args[0])

    def _under_unknown_nest(self, call_node: Node) -> bool:
        """Whether ``call_node`` sits in the arguments of a ``nest`` with no literal path."""
        child, node = call_node, call_node.parent
        while node is not None and node.type not in _NEST_SEARCH_STOPS:
            if (
                node.type == "method_invocation"
                and child == node.child_by_field_name("arguments")
                and (self.callee_name(node) or "") == "nest"
                and self._nest_prefix(node) is None
            ):
                return True
            child, node = node, node.parent
        return False

    def _vertx_route(self, call_node: Node) -> RouteSpec | None:
        args = self._call_arguments(call_node)
        router_call = call_node.child_by_field_name("object")
        if len(args) != 1 or router_call is None or router_call.type != "method_invocation":
            return None
        receiver = router_call.child_by_field_name("object")
        if receiver is None:
            return None
        # `client.get("/remote").handler(...)` is Vert.x's own HTTP client.
        if "client" in self._text(receiver).split(".")[-1].lower():
            return None
        verb = self.callee_name(router_call) or ""
        router_args = self._call_arguments(router_call)
        method: str | None
        if verb in ROUTER_VERBS and len(router_args) == 1:
            method, path_node = verb.upper(), router_args[0]
        elif verb == "route" and len(router_args) == 1:
            method, path_node = "ALL", router_args[0]
        elif verb == "route" and len(router_args) == 2:
            method, path_node = normalize_method(self._text(router_args[0])), router_args[1]
        else:
            return None
        path = self._route_path(path_node)
        if method is None or path is None:
            return None
        return self._call_route(method, path, "vertx", call_node, args[0])

    def _webflux_builder_route(self, call_node: Node, verb: str) -> RouteSpec | None:
        """``.GET("/x", [predicate,] handler)`` on a ``RouterFunctions`` builder."""
        args = self._call_arguments(call_node)
        if len(args) < 2 or args[-1].type not in _HANDLER_EXPRESSION_TYPES:
            return None
        path = self._route_path(args[0])
        if path is None or self._under_unknown_nest(call_node):
            return None
        return self._call_route(verb, path, "webflux", call_node, args[-1])

    def _webflux_route_call(self, call_node: Node) -> RouteSpec | None:
        """``route(GET("/x"), handler)``: the predicate's verb and path, routed."""
        args = self._call_arguments(call_node)
        if len(args) != 2 or args[-1].type not in _HANDLER_EXPRESSION_TYPES:
            return None
        predicate = args[0]
        if predicate.type != "method_invocation":
            return None
        verb = self.callee_name(predicate) or ""
        predicate_args = self._call_arguments(predicate)
        if verb not in WEBFLUX_ROUTE_METHODS or len(predicate_args) != 1:
            return None
        path = self._route_path(predicate_args[0])
        if path is None or self._under_unknown_nest(call_node):
            return None
        return self._call_route(verb, path, "webflux", call_node, args[-1])

    def _call_route(
        self, method: str, path: str, framework: str, call_node: Node, handler: Node
    ) -> RouteSpec:
        """A call-registered route, its handler named per its expression.

        ``this::fn`` is a method of the type enclosing the registration, so the
        walk names it there; ``Type::fn`` or ``field::fn`` keeps the scope
        qualification (resolving the field's type would be a guess); a lambda is
        anonymous and gets the walk's route-anchored name.
        """
        symbol: str | None = None
        in_owner = False
        if handler.type == "method_reference":
            parts = handler.named_children
            member = parts[-1] if len(parts) >= 2 else None
            if member is not None and member.type == "identifier":
                symbol = self._text(member)
                in_owner = parts[0].type == "this"
        return RouteSpec(
            method=method,
            path=path,
            framework=framework,
            line=call_node.start_point[0] + 1,
            handler_node=handler,
            handler_symbol=symbol,
            handler_in_owner=in_owner,
        )

    def _route_path(self, node: Node) -> str | None:
        """A route path argument: a string literal starting with ``/``, or None."""
        if node.type != "string_literal":
            return None
        path = self._literal(node)
        return path if path.startswith("/") else None

    @staticmethod
    def _call_arguments(call_node: Node) -> list[Node]:
        arguments = call_node.child_by_field_name("arguments")
        return list(arguments.named_children) if arguments is not None else []

    def _annotations(self, node: Node) -> List[Node]:
        modifiers = next((child for child in node.children if child.type == "modifiers"), None)
        if modifiers is None:
            return []
        return [
            child
            for child in modifiers.children
            if child.type in ("annotation", "marker_annotation")
        ]

    @staticmethod
    def _annotation_has_arguments(annotation: Node) -> bool:
        arguments = annotation.child_by_field_name("arguments")
        return arguments is not None and arguments.named_child_count > 0

    def _annotation_name(self, annotation: Node) -> str:
        name = annotation.child_by_field_name("name")
        return self._text(name).split(".")[-1] if name is not None else ""

    def _annotation_paths(
        self, annotation: Node, keys: frozenset[str] = ROUTE_PATH_ARGUMENTS
    ) -> list[str]:
        """Path values of a mapping annotation, from any of its accepted forms.

        Spring accepts ``@GetMapping("/x")``, ``@GetMapping(path = "/x")`` and
        ``@GetMapping(value = {"/x", "/y"})``; ``keys`` are the argument names that
        carry a path (Micronaut adds ``uri``).
        """
        arguments = annotation.child_by_field_name("arguments")
        if arguments is None:
            return []
        paths: List[str] = []
        for child in arguments.named_children:
            if child.type == "string_literal":
                paths.append(self._literal(child))
            elif child.type == "element_value_pair":
                key = child.child_by_field_name("key")
                if self._text(key) not in keys:
                    continue
                value = child.child_by_field_name("value")
                if value is None:
                    continue
                if value.type == "string_literal":
                    paths.append(self._literal(value))
                else:
                    paths.extend(
                        self._literal(item)
                        for item in value.named_children
                        if item.type == "string_literal"
                    )
        return [p for p in paths if p]

    def _annotation_verb(self, annotation: Node) -> Optional[str]:
        arguments = annotation.child_by_field_name("arguments")
        if arguments is None:
            return None
        for child in arguments.named_children:
            if child.type != "element_value_pair":
                continue
            if self._text(child.child_by_field_name("key")) != "method":
                continue
            value = child.child_by_field_name("value")
            if value is None:
                continue
            # `RequestMethod.PUT`, or `{RequestMethod.GET, ...}` - the first verb
            # wins; emitting one route per verb would over-count the annotation.
            candidates = [value] + list(value.named_children)
            for candidate in candidates:
                verb = normalize_method(self._text(candidate))
                if verb:
                    return verb
        return None

    # --- seams: Feign declared clients ----------------------------------

    def type_client_target(self, class_node: Node) -> Optional[ClientTarget]:
        for annotation in self._annotations(class_node):
            declared = self._declared_client_target(class_node, annotation)
            if declared is not None:
                return declared
            if self._annotation_name(annotation) != "FeignClient":
                continue
            service = self._annotation_string(annotation, FEIGN_SERVICE_ARGUMENTS, positional=True)
            if service:
                return ClientTarget(
                    service=service,
                    path_prefix=self._annotation_string(annotation, FEIGN_PATH_ARGUMENTS),
                )
        return None

    def _declared_client_target(self, class_node: Node, annotation: Node) -> ClientTarget | None:
        """A Micronaut ``@Client`` or MicroProfile ``@RegisterRestClient`` interface."""
        if self.type_kind(class_node) != "interface":
            return None
        name = self._annotation_name(annotation)
        if name == MICRONAUT_CLIENT_ANNOTATION:
            written = self._annotation_string(annotation, MICRONAUT_CLIENT_ARGUMENTS, positional=True)
            prefix = self._annotation_string(annotation, FEIGN_PATH_ARGUMENTS)
            client_type = "micronaut-client"
        elif name == MP_REST_CLIENT_ANNOTATION:
            written = self._annotation_string(
                annotation, MP_BASE_URI_ARGUMENTS
            ) or self._annotation_string(annotation, MP_CONFIG_KEY_ARGUMENTS)
            prefix = self.type_route_prefix(class_node)
            client_type = "mp-rest-client"
        else:
            return None
        if not written:
            # A bare annotation reads its URL from configuration keyed by the
            # interface: the host is a hole named after it, never a route.
            written = f"${{{self._type_simple_name(class_node)}}}"
        return declared_client_target(written, self.template_key(written), prefix, client_type)

    def _type_simple_name(self, class_node: Node) -> str:
        named = class_node.child_by_field_name("name") or next(
            (c for c in class_node.children if c.type in ("identifier", "type_identifier")), None
        )
        return self._text(named)

    def declared_client_call_specs(
        self, func_node: Node, target: ClientTarget
    ) -> List[ClientCallSpec]:
        if target.client_type != "feign":
            return declared_client_route_calls(
                self.route_specs(func_node), target, func_node.start_point[0] + 1
            )
        specs: List[ClientCallSpec] = []
        for annotation in self._annotations(func_node):
            name = self._annotation_name(annotation)
            method = SPRING_MAPPING_METHODS.get(name)
            if method is None:
                continue
            if name == "RequestMapping":
                # A caller issues one verb, so a mapping naming none declares no
                # outbound contract - unlike a route, where it means "any verb".
                method = self._annotation_verb(annotation)
                if method is None:
                    continue
            for path in self._annotation_paths(annotation) or [""]:
                specs.append(
                    ClientCallSpec(
                        method=method,
                        url=client_target_url(target, path),
                        client_type="feign",
                        line=func_node.start_point[0] + 1,
                    )
                )
        return specs

    def _annotation_string(
        self, annotation: Node, keys: frozenset, positional: bool = False
    ) -> Optional[str]:
        """First string value under any of ``keys``, or the bare positional one."""
        arguments = annotation.child_by_field_name("arguments")
        if arguments is None:
            return None
        for child in arguments.named_children:
            if child.type == "string_literal":
                if positional:
                    return self._literal(child) or None
            elif child.type == "element_value_pair":
                if self._text(child.child_by_field_name("key")) not in keys:
                    continue
                value = child.child_by_field_name("value")
                if value is not None and value.type == "string_literal":
                    return self._literal(value) or None
        return None

    # --- seams: queue coupling --------------------------------------------

    def topic_specs(self, func_node: Node) -> List[TopicSpec]:
        specs: List[TopicSpec] = []
        for annotation in self._annotations(func_node):
            binding = LISTENER_ANNOTATIONS.get(self._annotation_name(annotation))
            if binding is None:
                continue
            client, keys = binding
            for topic in self._annotation_strings(annotation, keys):
                specs.append(
                    TopicSpec(
                        direction="SUBSCRIBES",
                        topic=topic,
                        client_type=client,
                        line=func_node.start_point[0] + 1,
                    )
                )
        return specs

    def _annotation_strings(self, annotation: Node, keys: frozenset) -> List[str]:
        """Every string under any of ``keys`` (single or array), or the positional one."""
        arguments = annotation.child_by_field_name("arguments")
        if arguments is None:
            return []
        values: List[str] = []
        for child in arguments.named_children:
            if child.type == "string_literal":
                values.append(self._literal(child))
            elif child.type == "element_value_pair":
                if self._text(child.child_by_field_name("key")) not in keys:
                    continue
                value = child.child_by_field_name("value")
                if value is None:
                    continue
                if value.type == "string_literal":
                    values.append(self._literal(value))
                else:
                    values.extend(
                        self._literal(item)
                        for item in value.named_children
                        if item.type == "string_literal"
                    )
        return [v for v in values if v]

    def topic_use_spec(
        self, call_node: Node, resolve: Callable[[Node], str]
    ) -> Optional[TopicSpec]:
        name = self._text(call_node.child_by_field_name("name"))
        binding = TEMPLATE_SEND_METHODS.get(name)
        if binding is None:
            return None
        hints, fixed_client = binding
        receiver = (self.callee_receiver(call_node) or "").lower()
        client = next((hint for hint in hints if hint in receiver), None)
        if client is None:
            return None
        arguments = call_node.child_by_field_name("arguments")
        args = list(arguments.named_children) if arguments is not None else []
        if not args:
            return None
        return TopicSpec(
            direction="EMITS",
            topic=resolve(args[0]),
            client_type=fixed_client or client,
            line=call_node.start_point[0] + 1,
        )

    # --- seams: RestTemplate client calls -------------------------------

    def client_call_spec(
        self, call_node: Node, resolve: Callable[[Node], str]
    ) -> Optional[ClientCallSpec]:
        name = self._text(call_node.child_by_field_name("name"))
        if name not in REST_TEMPLATE_METHODS:
            return self.chain_client_call_spec(call_node, resolve)
        method = REST_TEMPLATE_METHODS[name]
        arguments = call_node.child_by_field_name("arguments")
        if arguments is None:
            return None
        args = list(arguments.named_children)
        if not args:
            return None

        if method is None:
            # `exchange` is a common word, so require a template-ish receiver
            # before treating it as HTTP, then read the verb off argument 2.
            receiver = (self.callee_receiver(call_node) or "").lower()
            if not any(hint in receiver for hint in REST_TEMPLATE_RECEIVER_HINTS):
                return None
            method = (normalize_method(self._text(args[1])) if len(args) > 1 else None) or "GET"

        return ClientCallSpec(
            method=method,
            url=resolve(args[0]),
            client_type="resttemplate",
            line=call_node.start_point[0] + 1,
            url_node=args[0],
        )

    # --- seams: client chains (see jvm_chains) ------------------------------

    def chain_link(self, node: Node) -> ChainLink | None:
        if node.type != "method_invocation":
            return None
        return ChainLink(
            node, self.callee_name(node) or "", self._call_arguments(node), node.child_by_field_name("object")
        )

    def chain_parent(self, node: Node) -> Node | None:
        parent = node.parent
        if parent is not None and parent.type == "method_invocation":
            receiver = parent.child_by_field_name("object")
            if receiver is not None and receiver.id == node.id:
                return parent
        return None

    def construction(self, node: Node) -> tuple[str, list[Node]] | None:
        if node.type != "object_creation_expression":
            return None
        return self._text(node.child_by_field_name("type")), self._call_arguments(node)

    # --- string-value resolution -----------------------------------------

    def helper_return(self, node: Node) -> Optional[Tuple[str, List[str], Node]]:
        if node.type != "method_declaration":
            return None
        name = node.child_by_field_name("name")
        body = node.child_by_field_name("body")
        if name is None or body is None:
            return None
        statements = [child for child in body.named_children if child.type != "comment"]
        if len(statements) != 1 or statements[0].type != "return_statement":
            return None
        returned = next(
            (child for child in statements[0].named_children if child.type != "comment"),
            None,
        )
        if returned is None:
            return None
        parameters = node.child_by_field_name("parameters")
        params = [
            self._text(param.child_by_field_name("name"))
            for param in (parameters.named_children if parameters is not None else [])
            if param.type == "formal_parameter"
        ]
        return self._text(name), params, returned

    def string_literal_value(self, node: Node) -> Optional[str]:
        return self._literal(node) if node.type == "string_literal" else None

    def concat_operands(self, node: Node) -> Optional[List[Node]]:
        if node.type != "binary_expression":
            return None
        operator = node.child_by_field_name("operator")
        if operator is None or self._text(operator) != "+":
            return None
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        return [n for n in (left, right) if n is not None]

    def variable_reference_name(self, node: Node) -> Optional[str]:
        if node.type == "identifier":
            return self._text(node)
        if node.type == "field_access":
            # `this.serviceUrl` reads the field named on the right.
            field = node.child_by_field_name("field")
            return self._text(field) if field is not None else None
        return None

    # --- seams: hosts read from configuration ------------------------------

    def bindings(self, node: Node) -> List[Tuple[str, Node]]:
        """The base pairs, plus every field or parameter Spring injects from config.

        ``@Value("${station-service.url}") String url;`` has no initializer, so it
        bound nothing and a URL built from it rendered the code name, ``{url}``.
        Binding the name to its own declaration lets ``config_reference`` read the
        key off the annotation when the URL is resolved. The injected key also
        *replaces* an initializer: the key names where the value comes from, and a
        ``= "http://localhost"`` beside it is a code default - exactly the invented
        identity a seam must not carry - which the resolver, preferring a fully
        resolved binding, would otherwise pick.
        """
        pairs = super().bindings(node)
        if node.type not in ("variable_declarator", "formal_parameter"):
            return pairs
        if self._injected_key(node) is None:
            return pairs
        name = self._text(node.child_by_field_name("name"))
        return [pair for pair in pairs if pair[0] != name] + [(name, node)]

    def config_reference(self, node: Node, symbols: SeamSymbols) -> Optional[str]:
        if node.type in ("variable_declarator", "formal_parameter"):
            return self._injected_key(node)
        if node.type != "method_invocation":
            return None
        name = self._text(node.child_by_field_name("name"))
        receiver = self.callee_receiver(node)
        arguments = node.child_by_field_name("arguments")
        args = list(arguments.named_children) if arguments is not None else []
        # `getenv` is a common enough word that only `System`'s is the process
        # environment; `getProperty` is the accessor on Spring's `Environment`
        # whatever the field holding it is called (`environment`, `env`), and on
        # `System` and `Properties` it reads a key too.
        if name == "getenv" and receiver == "System":
            return self._key_argument(args)
        if name in _PROPERTY_ACCESSORS and receiver:
            return self._key_argument(args)
        return None

    def _injected_key(self, node: Node) -> Optional[str]:
        """The key Spring injects into this field or parameter, or None.

        ``@Value`` on the declaration wins; a field of a type annotated
        ``@ConfigurationProperties(prefix = "p")`` otherwise reads ``p.<field>``,
        with the field name kept as written - relaxed binding accepts it, and a
        kebab-case spelling would be a key the source never wrote. A ``static``
        field is not bound by Spring, so a constant stays the literal it holds.
        """
        declaration = node.parent if node.type == "variable_declarator" else node
        if declaration is None:
            return None
        if node.type == "variable_declarator" and declaration.type != "field_declaration":
            return None
        for annotation in self._annotations(declaration):
            if self._annotation_name(annotation) == "Value":
                # A literal or mixed `@Value` names no single key; it keeps the
                # rendering it always had rather than falling through to a prefix.
                return self.template_key(
                    self._annotation_string(annotation, _VALUE_ARGUMENTS, positional=True)
                )
        if declaration.type != "field_declaration" or self._is_static(declaration):
            return None
        body = declaration.parent
        owner = body.parent if body is not None else None
        if owner is None or owner.type not in self.class_node_types:
            return None
        for annotation in self._annotations(owner):
            if self._annotation_name(annotation) != "ConfigurationProperties":
                continue
            prefix = self._annotation_string(annotation, _PREFIX_ARGUMENTS, positional=True)
            field = self._text(node.child_by_field_name("name"))
            return f"{prefix}.{field}" if prefix and field else None
        return None

    def _is_static(self, declaration: Node) -> bool:
        modifiers = next((c for c in declaration.children if c.type == "modifiers"), None)
        return modifiers is not None and any(c.type == "static" for c in modifiers.children)

    def inlinable_call(self, node: Node) -> Optional[Tuple[str, List[Node]]]:
        if node.type != "method_invocation":
            return None
        name = self._text(node.child_by_field_name("name"))
        arguments = node.child_by_field_name("arguments")
        args = list(arguments.named_children) if arguments is not None else []
        return (name, args) if name else None

    @staticmethod
    def _literal(node: Node) -> str:
        """Contents of a Java string literal (the grammar keeps the quotes)."""
        return "".join(
            child.text.decode("utf-8", errors="ignore")
            for child in node.children
            if child.type == "string_fragment"
        )

    def superclass_names(self, class_node: Node) -> List[str]:
        superclass = class_node.child_by_field_name("superclass")
        if superclass is not None:
            return self._supertype_names(superclass)
        # An interface's `extends` list is an unnamed `extends_interfaces` child, not a
        # field, so a field lookup alone sees nothing for `interface A extends B`.
        extends = next((c for c in class_node.children if c.type == "extends_interfaces"), None)
        return self._supertype_names(extends) if extends is not None else []

    @staticmethod
    def _supertype_names(node: Node) -> List[str]:
        """Supertype names: a generic type's arguments are not supertypes of it."""
        found: List[str] = []
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type == "type_arguments":
                continue
            if current.type == "type_identifier":
                found.append(current.text.decode("utf-8", errors="ignore"))
            else:
                stack.extend(reversed(current.children))
        return found

    def implemented_names(self, class_node: Node) -> List[str]:
        interfaces = class_node.child_by_field_name("interfaces")
        return self._supertype_names(interfaces) if interfaces is not None else []

    def type_kind(self, class_node: Node) -> str:
        return "interface" if class_node.type == "interface_declaration" else "class"

    def type_bindings(self, node: Node) -> List[Tuple[str, str]]:
        if node.type in ("formal_parameter", "spread_parameter"):
            name = node.child_by_field_name("name") or self._first_declarator_name(node)
            declared = node.child_by_field_name("type")
            if name is not None and declared is not None:
                return [(self._text(name), self._simple_type_name(self._text(declared)))]
            return []
        if node.type not in ("field_declaration", "local_variable_declaration"):
            return []
        declared = node.child_by_field_name("type")
        if declared is None:
            return []
        simple = self._simple_type_name(self._text(declared))
        return [
            (self._text(child.child_by_field_name("name")), simple)
            for child in node.children
            if child.type == "variable_declarator" and child.child_by_field_name("name") is not None
        ]

    @staticmethod
    def _first_declarator_name(node: Node) -> Optional[Node]:
        return next((c for c in node.children if c.type == "identifier"), None)
