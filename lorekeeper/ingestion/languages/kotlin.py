"""
Kotlin language extractor (Tree-sitter).

Kotlin was fully extracted for components but contributed **zero** seams
because the old line-based detectors dispatched on python/js/ts/java only. Spring
Boot is as idiomatic in Kotlin as in Java, so the annotation vocabulary is shared
verbatim from ``seams``; only the AST shapes differ (an annotation's arguments hang
off a ``constructor_invocation``, and strings are templates rather than
concatenations).
"""

from __future__ import annotations

from collections.abc import Callable

import tree_sitter_kotlin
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
    ClientCallSpec,
    ClientTarget,
    DatasourceSpec,
    RouteSpec,
    annotation_route_prefix,
    annotation_route_specs,
    client_target_url,
    declared_client_route_calls,
    declared_client_target,
    normalize_method,
)

#: ``@ConfigurationProperties``' prefix and its ``value`` alias.
_PREFIX_ARGUMENTS = frozenset({"prefix", "value"})

#: Receivers a verb call is Ktor's own routing DSL on; any other receiver is
#: read as Javalin's ``app.get("/x") { ctx -> }``.
_KTOR_RECEIVERS = frozenset({"this", "routing", "route"})

#: Ktor client request methods: a verb, or ``request`` with the verb
#: set in its lambda (``method = HttpMethod.Post``).
_KTOR_CLIENT_METHODS = (ROUTER_VERBS - {"all"}) | {"request"}


@register_language
class KotlinExtractor(JvmClientChains):
    name = "kotlin"
    extensions = (".kt", ".kts")
    # `class_declaration` covers both `class` and `interface`; objects are separate.
    class_node_types = frozenset({"class_declaration", "object_declaration"})
    function_node_types = frozenset({"function_declaration"})
    call_node_types = frozenset({"call_expression"})
    #: Unnamed functions scope their own locals (see the base walk).
    anonymous_function_node_types = frozenset({"lambda_literal", "anonymous_function"})
    _namespace_node_types = frozenset({"package_header"})
    # Kotlin exposes neither list as a named grammar field.
    _parameter_list_node_types = frozenset({"function_value_parameters"})
    _argument_list_node_types = frozenset({"value_arguments"})
    datasource_node_types = frozenset({"call_expression", "assignment"})
    # http4k's `"/x" bind GET to handler` is a chain of infix calls.
    route_table_node_types = frozenset({"infix_expression"})
    number_node_types = frozenset({"integer_literal"})

    @classmethod
    def _grammar(cls):
        return tree_sitter_kotlin.language()

    # --- seams: annotation routes (Spring, JAX-RS, Micronaut) -------------

    def type_route_prefix(self, class_node: Node) -> str | None:
        return annotation_route_prefix(
            self._annotations(class_node), self._annotation_name, self._annotation_paths
        )

    def route_specs(self, func_node: Node) -> list[RouteSpec]:
        return annotation_route_specs(
            self._annotations(func_node),
            self._annotation_name,
            self._annotation_paths,
            self._annotation_verb,
            func_node.start_point[0] + 1,
            lambda annotation: bool(self._annotation_arguments(annotation)),
        )

    # --- seams: call-style routes (Ktor, Javalin) and http4k --------------

    def registered_route_specs(self, call_node: Node) -> list[RouteSpec]:
        """A verb call carrying its handler: Ktor's ``get("/x") { }`` or Javalin's.

        Kotlin hangs a trailing lambda off an outer call wrapping the verb call,
        so the route is that outer call; the inner ``get("/x")`` carries no
        handler and is no route, as ``map.get("key")`` is not. A method reference
        passed as the second argument (``get("/x", ::fn)``) is a handler too. A
        receiver naming a client is an HTTP client's request, never a route.
        Without a path the call answers at its ``route("/p")`` prefix alone - only
        in Ktor's DSL, since Javalin always names a path.
        """
        parts = self._verb_call(call_node)
        if parts is None:
            return []
        verb, receiver, args, handler = parts
        if verb not in ROUTER_VERBS:
            return []
        receiver_name = self._text(receiver).split(".")[-1] if receiver is not None else None
        if receiver_name is not None and "client" in receiver_name.lower():
            return []
        framework = "ktor" if receiver_name in (None, *_KTOR_RECEIVERS) else "javalin"
        if not args:
            if framework != "ktor":
                return []
            path = ""
        else:
            path = self._route_path(args[0]) or ""
            if not path:
                return []
        return [self._call_route(verb.upper(), path, framework, call_node, handler)]

    def call_route_prefix(self, call_node: Node) -> str | None:
        """Ktor's ``route("/p") { ... }`` mounts the routes inside it at ``/p``.

        So does http4k's ``"/p" bind routes(...)``: the sub-router's paths are
        relative to the ``bind`` path it is mounted on.
        """
        if self._is_http4k_routes(call_node):
            mount = self._infix(call_node.parent) if call_node.parent is not None else None
            if mount is not None and mount[1] == "bind" and mount[2] == call_node:
                return self._route_path(mount[0])
            return None
        parts = self._verb_call(call_node)
        if parts is None:
            return None
        name, receiver, args, handler = parts
        if name != "route" or receiver is not None or len(args) != 1:
            return None
        if handler.type != "lambda_literal":
            return None
        return self._route_path(args[0])

    def route_table_specs(self, node: Node) -> list[RouteSpec]:
        """http4k: ``"/x" bind GET to handler``, or ``"/x" bind handler`` (any verb).

        The chain parses as ``("/x" bind GET) to handler``, so the route is the
        outer ``to``; the inner ``bind`` naming a verb is only part of it.
        """
        operands = self._infix(node)
        if operands is None:
            return []
        left, operator, right = operands
        if operator == "to":
            bound = self._infix(left)
            if bound is None or bound[1] != "bind":
                return []
            method = self._http4k_verb(bound[2])
            path = self._route_path(bound[0])
            if method is None or path is None:
                return []
            return [self._call_route(method, path, "http4k", node, right)]
        if operator != "bind" or self._http4k_verb(right) is not None:
            return []
        if self._is_http4k_routes(right):
            return []  # a mounted sub-router: its routes carry the path instead
        path = self._route_path(left)
        return [self._call_route("ALL", path, "http4k", node, right)] if path else []

    def _verb_call(self, call_node: Node) -> tuple[str, Node | None, list[Node], Node] | None:
        """``(name, receiver, arguments, handler)`` of a call carrying a handler.

        The handler is the trailing lambda, or a method reference or a plain name
        as the second of two arguments; a call carrying neither returns ``None``.
        """
        last = call_node.children[-1] if call_node.child_count else None
        if last is not None and last.type == "annotated_lambda":
            handler = self._child_of_type(last, "lambda_literal")
            inner = call_node.child(0)
            if inner is not None and inner.type == "call_expression":
                callee, args = inner.child(0), self._call_arguments(inner)
            else:
                callee, args = inner, []
        else:
            callee = call_node.child(0)
            args = self._call_arguments(call_node)
            handler = (
                args[1]
                if len(args) == 2
                and (args[1].type == "identifier" or self._method_reference(args[1]))
                else None
            )
            args = args[:1]
        if handler is None or callee is None or len(args) > 1:
            return None
        if callee.type == "identifier":
            return self._text(callee), None, args, handler
        if callee.type == "navigation_expression" and callee.named_children:
            name = callee.named_children[-1]
            if name.type == "identifier" and len(callee.named_children) == 2:
                return self._text(name), callee.named_children[0], args, handler
        return None

    def _is_http4k_routes(self, node: Node) -> bool:
        """A receiver-less ``routes(...)`` call: http4k's router."""
        callee = node.child(0) if node.type == "call_expression" else None
        return callee is not None and callee.type == "identifier" and self._text(callee) == "routes"

    def _route_path(self, node: Node) -> str | None:
        """A route path written as a plain string literal starting with ``/``."""
        value = self.string_literal_value(node)
        return value if value is not None and value.startswith("/") else None

    def _infix(self, node: Node) -> tuple[Node, str, Node] | None:
        """``(left, operator, right)`` of an infix call such as ``a bind b``."""
        if node.type != "infix_expression" or len(node.named_children) != 3:
            return None
        left, operator, right = node.named_children
        return left, self._text(operator), right

    def _http4k_verb(self, node: Node) -> str | None:
        """``GET`` or ``Method.GET`` as http4k writes it: an upper-case constant."""
        if node.type not in ("identifier", "navigation_expression"):
            return None
        written = self._text(node).split(".")[-1]
        method = normalize_method(written)
        return method if method == written else None

    @staticmethod
    def _method_reference(node: Node) -> bool:
        """``::fn``, ``this::fn`` or ``Type::fn``."""
        if node.type == "callable_reference":
            return True
        return node.type == "navigation_expression" and any(c.type == "::" for c in node.children)

    def _call_route(
        self, method: str, path: str, framework: str, node: Node, handler: Node
    ) -> RouteSpec:
        """A call-registered route, its handler named per its expression.

        ``::fn`` and ``this::fn`` name a member of the enclosing scope's owner,
        so the walk names it there; ``Type::fn`` keeps the scope qualification;
        a plain name is scope-qualified; a lambda is anonymous and gets the
        walk's route-anchored name.
        """
        symbol: str | None = None
        in_owner = False
        if handler.type == "identifier":
            symbol = self._text(handler)
        elif self._method_reference(handler):
            member = handler.named_children[-1] if handler.named_children else None
            if member is not None and member.type == "identifier":
                symbol = self._text(member)
                in_owner = handler.type == "callable_reference" or (
                    handler.named_children[0].type == "this_expression"
                )
        return RouteSpec(
            method=method,
            path=path,
            framework=framework,
            line=node.start_point[0] + 1,
            handler_node=handler,
            handler_symbol=symbol,
            handler_in_owner=in_owner,
        )

    def _annotations(self, node: Node) -> list[Node]:
        modifiers = next((child for child in node.children if child.type == "modifiers"), None)
        if modifiers is None:
            return []
        return [child for child in modifiers.children if child.type == "annotation"]

    def _annotation_name(self, annotation: Node) -> str:
        for child in annotation.named_children:
            if child.type == "constructor_invocation":
                return self._last_identifier(self._first_of_type(child, "user_type")) or ""
            if child.type == "user_type":
                return self._last_identifier(child) or ""
        return ""

    def _annotation_arguments(self, annotation: Node) -> list[Node]:
        invocation = self._child_of_type(annotation, "constructor_invocation")
        if invocation is None:
            return []
        values = self._child_of_type(invocation, "value_arguments")
        return list(values.named_children) if values is not None else []

    def _annotation_paths(
        self, annotation: Node, keys: frozenset[str] = ROUTE_PATH_ARGUMENTS
    ) -> list[str]:
        """Path values of a mapping annotation; ``keys`` name the path arguments."""
        paths: list[str] = []
        for argument in self._annotation_arguments(annotation):
            named = self._child_of_type(argument, "simple_identifier") or self._child_of_type(
                argument, "identifier"
            )
            if named is not None and self._text(named) not in keys:
                continue
            literal = self._first_of_type(argument, "string_literal")
            if literal is not None:
                value = self._literal(literal)
                if value:
                    paths.append(value)
        return paths

    def _annotation_verb(self, annotation: Node) -> str | None:
        for argument in self._annotation_arguments(annotation):
            verb = normalize_method(self._text(argument).split("=")[-1])
            if verb:
                return verb
        return None

    # --- seams: queue coupling --------------------------------------------

    def topic_specs(self, func_node: Node) -> list[TopicSpec]:
        specs: list[TopicSpec] = []
        for annotation in self._annotations(func_node):
            binding = LISTENER_ANNOTATIONS.get(self._annotation_name(annotation))
            if binding is None:
                continue
            client, keys = binding
            for argument in self._annotation_arguments(annotation):
                named = self._child_of_type(argument, "simple_identifier") or self._child_of_type(
                    argument, "identifier"
                )
                if named is not None and self._text(named) not in keys:
                    continue
                for literal in self._all_of_type(argument, "string_literal"):
                    value = self._literal(literal)
                    if value:
                        specs.append(
                            TopicSpec(
                                direction="SUBSCRIBES",
                                topic=value,
                                client_type=client,
                                line=func_node.start_point[0] + 1,
                            )
                        )
        return specs

    def _all_of_type(self, node: Node, node_type: str) -> list[Node]:
        found: list[Node] = []
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type == node_type:
                found.append(current)
                continue
            stack.extend(reversed(current.children))
        return found

    def topic_use_spec(self, call_node: Node, resolve: Callable[[Node], str]) -> TopicSpec | None:
        name = self.callee_name(call_node) or ""
        binding = TEMPLATE_SEND_METHODS.get(name)
        if binding is None:
            return None
        hints, fixed_client = binding
        receiver = (self.callee_receiver(call_node) or "").lower()
        client = next((hint for hint in hints if hint in receiver), None)
        if client is None:
            return None
        arguments = self._first_of_type(call_node, "value_arguments")
        args = list(arguments.named_children) if arguments is not None else []
        if not args:
            return None
        # A `value_argument` wraps the expression (and an optional name); the
        # resolver wants the expression.
        first = args[0]
        if first.type == "value_argument" and first.named_children:
            first = first.named_children[-1]
        return TopicSpec(
            direction="EMITS",
            topic=resolve(first),
            client_type=fixed_client or client,
            line=call_node.start_point[0] + 1,
        )

    # --- seams: Feign declared clients ----------------------------------

    def type_client_target(self, class_node: Node) -> ClientTarget | None:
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
        """A Micronaut ``@Client`` or MicroProfile ``@RegisterRestClient`` interface.

        Read as ``@Value`` is (``_annotation_template``): a ``${key}`` must be
        written escaped in Kotlin to be a configuration key.
        """
        if self.type_kind(class_node) != "interface":
            return None
        name = self._annotation_name(annotation)
        if name == MICRONAUT_CLIENT_ANNOTATION:
            written = self._annotation_template(annotation, MICRONAUT_CLIENT_ARGUMENTS)
            prefix = self._annotation_string(annotation, FEIGN_PATH_ARGUMENTS)
            client_type = "micronaut-client"
        elif name == MP_REST_CLIENT_ANNOTATION:
            written = self._annotation_template(
                annotation, MP_BASE_URI_ARGUMENTS, positional=False
            ) or self._annotation_template(annotation, MP_CONFIG_KEY_ARGUMENTS, positional=False)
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
    ) -> list[ClientCallSpec]:
        if target.client_type != "feign":
            return declared_client_route_calls(
                self.route_specs(func_node), target, func_node.start_point[0] + 1
            )
        specs: list[ClientCallSpec] = []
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
    ) -> str | None:
        """First string value under any of ``keys``, or the bare positional one."""
        for argument in self._annotation_arguments(annotation):
            named = self._child_of_type(argument, "simple_identifier") or self._child_of_type(
                argument, "identifier"
            )
            if named is None:
                if not positional:
                    continue
            elif self._text(named) not in keys:
                continue
            literal = self._first_of_type(argument, "string_literal")
            if literal is not None:
                value = self._literal(literal)
                if value:
                    return value
        return None

    # --- seams: RestTemplate client calls -------------------------------

    def client_call_spec(
        self, call_node: Node, resolve: Callable[[Node], str]
    ) -> ClientCallSpec | None:
        callee = self.callee_name(call_node)
        if callee not in REST_TEMPLATE_METHODS:
            return self.chain_client_call_spec(call_node, resolve) or self._ktor_client_spec(
                call_node, resolve
            )
        method = REST_TEMPLATE_METHODS[callee]
        values = self._child_of_type(call_node, "value_arguments")
        if values is None:
            return None
        args = [next(iter(argument.named_children), argument) for argument in values.named_children]
        if not args:
            return None
        if method is None:
            receiver = self._text(call_node.child(0)).lower()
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

    # --- seams: client chains and the Ktor client ---------------------------

    def chain_link(self, node: Node) -> ChainLink | None:
        if node.type != "call_expression" or node.child_count == 0:
            return None
        callee = node.child(0)
        if callee is None:
            return None
        if callee.type == "identifier":
            return ChainLink(node, self._text(callee), self._call_arguments(node), None)
        if callee.type != "navigation_expression" or len(callee.named_children) != 2:
            return None
        receiver, name = callee.named_children
        if name.type != "identifier":
            return None
        return ChainLink(node, self._text(name), self._call_arguments(node), receiver)

    def chain_parent(self, node: Node) -> Node | None:
        navigation = node.parent
        if navigation is None or navigation.type != "navigation_expression":
            return None
        first = navigation.child(0)
        call = navigation.parent
        if first is None or first.id != node.id or call is None or call.type != "call_expression":
            return None
        head = call.child(0)
        return call if head is not None and head.id == navigation.id else None

    def construction(self, node: Node) -> tuple[str, list[Node]] | None:
        """``Type(args)`` - Kotlin has no ``new``, so a capitalised callee constructs."""
        if node.type != "call_expression" or node.child_count == 0:
            return None
        callee = node.child(0)
        if callee is None or callee.type not in ("identifier", "navigation_expression"):
            return None
        written = self._text(callee)
        if not written.split(".")[-1][:1].isupper():
            return None
        return written, self._call_arguments(node)

    def _ktor_client_spec(
        self, call_node: Node, resolve: Callable[[Node], str]
    ) -> ClientCallSpec | None:
        """``client.get(url)``, ``client.post(url) { }``, ``client.request(url) { method = ... }``
        or ``client.get { url(u) }`` - Ktor's HTTP client.

        Matched at the call naming the verb; the configuring lambda trails it,
        directly or on the call wrapping it. ``get`` is too common a word, so the
        receiver must name a client and the URL must be URL-shaped.
        """
        link = self.chain_link(call_node)
        if link is None or link.name not in _KTOR_CLIENT_METHODS or link.receiver is None:
            return None
        if "client" not in self._text(link.receiver).split(".")[-1].lower():
            return None
        statements = self._lambda_statements(self._trailing_lambda(call_node))
        url_node = link.args[0] if link.args else self._ktor_url_argument(statements)
        if url_node is None:
            return None
        url = resolve(url_node)
        if "/" not in url:
            return None
        method = "GET" if link.name == "request" else link.name.upper()
        for statement in statements:
            if statement.type == "assignment" and len(statement.named_children) == 2:
                target, value = statement.named_children
                if self._text(target) == "method":
                    method = normalize_method(self._text(value)) or method
        return ClientCallSpec(
            method=method,
            url=url,
            client_type="ktor-client",
            line=call_node.start_point[0] + 1,
            url_node=url_node,
        )

    def _trailing_lambda(self, call_node: Node) -> Node | None:
        """The lambda configuring a call: its own last child, or its wrapper's."""
        for owner in (call_node, call_node.parent):
            if owner is None or owner.type != "call_expression" or not owner.child_count:
                continue
            head = owner.child(0)
            if owner is not call_node and (head is None or head.id != call_node.id):
                continue
            last = owner.children[-1]
            if last.type == "annotated_lambda":
                return self._child_of_type(last, "lambda_literal")
        return None

    def _lambda_statements(self, lambda_node: Node | None) -> list[Node]:
        if lambda_node is None:
            return []
        statements: list[Node] = []
        for child in lambda_node.named_children:
            statements.extend(child.named_children if child.type == "statements" else [child])
        return statements

    def _ktor_url_argument(self, statements: list[Node]) -> Node | None:
        """``u`` of a ``url(u)`` statement in the request's lambda."""
        for statement in statements:
            link = self.chain_link(statement)
            if link is not None and link.receiver is None and link.name == "url" and len(link.args) == 1:
                return link.args[0]
        return None

    # --- seams: datasources -----------------------------------------------

    def datasource_spec(self, node: Node, resolve: Callable[[Node], str]) -> DatasourceSpec | None:
        line = node.start_point[0] + 1
        if node.type == "assignment":
            # HikariCP: `config.jdbcUrl = ...`, or `jdbcUrl = ...` inside `apply {}`.
            target = node.named_children[0] if node.named_children else None
            value = node.named_children[-1] if len(node.named_children) > 1 else None
            if target is None or value is None or self._last_identifier(target) != "jdbcUrl":
                return None
            return DatasourceSpec(call="jdbcUrl", line=line, url=resolve(value))
        # Exposed: `Database.connect(url, driver, user, password)`, positional or
        # named. Only `url` and `driver` are read; the credentials never are.
        callee = node.child(0)
        if callee is None or callee.type != "navigation_expression":
            return None
        written = self._text(callee)
        if written != "Database.connect" and not written.endswith(".Database.connect"):
            return None
        values = self._child_of_type(node, "value_arguments")
        positional: list[Node] = []
        named: dict[str, Node] = {}
        for argument in values.named_children if values is not None else []:
            if argument.type != "value_argument" or not argument.named_children:
                continue
            if any(child.type == "=" for child in argument.children):
                named[self._text(argument.named_children[0])] = argument.named_children[-1]
            else:
                positional.append(argument.named_children[-1])
        url = named.get("url") or (positional[0] if positional else None)
        driver = named.get("driver") or (positional[1] if len(positional) > 1 else None)
        if url is None:
            return None
        return DatasourceSpec(
            call="Database.connect",
            line=line,
            url=resolve(url),
            engine=resolve(driver) if driver is not None else None,
        )

    # --- string-value resolution -----------------------------------------

    def bindings(self, node: Node) -> list[tuple[str, Node]]:
        """``val x = expr`` - a ``property_declaration`` exposes no name/value fields."""
        injected = self._injected_binding(node)
        if injected is not None:
            return [injected]
        if node.type != "property_declaration":
            return []
        declaration = self._child_of_type(node, "variable_declaration")
        if declaration is None:
            return []
        name = self._last_identifier(declaration)
        value = None
        for child in node.named_children:
            if child is declaration:
                continue
            value = child
        if not name or value is None:
            return []
        return [(name, value)]

    def helper_return(self, node: Node) -> tuple[str, list[str], Node] | None:
        if node.type != "function_declaration":
            return None
        name = node.child_by_field_name("name")
        body = self._child_of_type(node, "function_body")
        if name is None or body is None:
            return None
        inner = list(body.named_children)
        if len(inner) != 1:
            return None
        returned = inner[0]
        if returned.type == "block":
            statements = list(returned.named_children)
            if len(statements) != 1 or statements[0].type != "return_expression":
                return None
            returned = next(iter(statements[0].named_children), None)
            if returned is None:
                return None
        parameters = self._child_of_type(node, "function_value_parameters")
        params = [
            self._last_identifier(param) or ""
            for param in (parameters.named_children if parameters is not None else [])
            if param.type == "parameter"
        ]
        return self._text(name), params, returned

    def string_literal_value(self, node: Node) -> str | None:
        if node.type != "string_literal":
            return None
        if any(child.type == "interpolation" for child in node.children):
            return None
        return self._literal(node)

    def interpolation_parts(self, node: Node) -> list[object] | None:
        if node.type != "string_literal":
            return None
        if not any(child.type == "interpolation" for child in node.children):
            return None
        parts: list[object] = []
        for child in node.children:
            if child.type == "string_content":
                parts.append(self._text(child))
            elif child.type == "interpolation":
                inner = next(iter(child.named_children), None)
                parts.append(inner if inner is not None else self._text(child))
        return parts

    def concat_operands(self, node: Node) -> list[Node] | None:
        if node.type not in ("binary_expression", "additive_expression"):
            return None
        operator = node.child_by_field_name("operator")
        if operator is not None and self._text(operator) != "+":
            return None
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if left is None or right is None:
            children = list(node.named_children)
            return children if len(children) == 2 else None
        return [left, right]

    def variable_reference_name(self, node: Node) -> str | None:
        if node.type in ("identifier", "simple_identifier"):
            return self._text(node)
        if node.type == "navigation_expression":
            return self._last_identifier(node)
        return None

    def inlinable_call(self, node: Node) -> tuple[str, list[Node]] | None:
        if node.type != "call_expression":
            return None
        callee = self.callee_name(node)
        values = self._child_of_type(node, "value_arguments")
        args = [
            next(iter(argument.named_children), argument)
            for argument in (values.named_children if values is not None else [])
        ]
        return (callee, args) if callee else None

    # --- seams: hosts read from configuration ------------------------------

    def _injected_binding(self, node: Node) -> tuple[str, Node] | None:
        """``(name, declaration)`` for a property Spring injects from configuration.

        Java's rule in Kotlin's shapes: a ``lateinit var`` or a constructor
        ``val`` carrying ``@Value("\\${key}")``, or a property of a type annotated
        ``@ConfigurationProperties``, binds its name to its own declaration so
        ``config_reference`` can read the key when a URL is resolved through it.
        It *replaces* any initializer: the key names where the value comes from,
        and the initializer is a code default - the invented identity a seam must
        not carry, and the one the resolver would otherwise prefer as a literal.
        """
        if node.type not in ("property_declaration", "class_parameter"):
            return None
        if self._injected_key(node) is None:
            return None
        name = self._declared_name(node)
        return (name, node) if name else None

    def config_reference(self, node: Node, symbols: SeamSymbols) -> str | None:
        if node.type in ("property_declaration", "class_parameter"):
            return self._injected_key(node)
        if node.type != "call_expression":
            return None
        callee = self.callee_name(node)
        # `System.getenv("K")` reads the environment, `System.getProperty("k")` a
        # JVM system property; both name their key in the first argument.
        if callee in ("getenv", "getProperty") and self.callee_receiver(node) == "System":
            return self._key_argument(self._call_arguments(node))
        # Ktor: `environment.config.property("a.b").getString()` - the key is on
        # the inner `property(...)` call, and the outer `getString()` is the read.
        if callee == "getString":
            target = node.child(0) if node.child_count else None
            inner = target.child(0) if target is not None and target.child_count else None
            if (
                inner is not None
                and inner.type == "call_expression"
                and self.callee_name(inner) == "property"
                and (self.callee_receiver(inner) or "").split(".")[-1] == "config"
            ):
                return self._key_argument(self._call_arguments(inner))
        return None

    def _call_arguments(self, call_node: Node) -> list[Node]:
        values = self._child_of_type(call_node, "value_arguments")
        return [
            next(iter(argument.named_children), argument)
            for argument in (values.named_children if values is not None else [])
        ]

    def _declared_name(self, node: Node) -> str | None:
        if node.type == "class_parameter":
            return self._last_identifier(node)
        return self._last_identifier(self._child_of_type(node, "variable_declaration"))

    def _injected_key(self, node: Node) -> str | None:
        """The key Spring injects into this property, or None (see Java's rule).

        A constructor parameter without ``val``/``var`` is not a property, so a
        ``@ConfigurationProperties`` prefix does not reach it; ``@Value`` does,
        because Spring injects a constructor argument either way.
        """
        for annotation in self._annotations(node):
            if self._annotation_name(annotation) == "Value":
                return self.template_key(self._annotation_template(annotation))
        if node.type == "class_parameter":
            if not any(child.type in ("val", "var") for child in node.children):
                return None
            owner = node.parent.parent.parent if node.parent and node.parent.parent else None
        else:
            body = node.parent
            owner = body.parent if body is not None and body.type == "class_body" else None
        if owner is None or owner.type != "class_declaration":
            return None
        for annotation in self._annotations(owner):
            if self._annotation_name(annotation) != "ConfigurationProperties":
                continue
            prefix = self._annotation_string(annotation, _PREFIX_ARGUMENTS, positional=True)
            name = self._declared_name(node)
            return f"{prefix}.{name}" if prefix and name else None
        return None

    def _annotation_template(
        self, annotation: Node, keys: frozenset[str] = frozenset({"value"}), positional: bool = True
    ) -> str | None:
        """``@Value``'s string as Spring reads it.

        Kotlin makes the author escape the dollar - ``"\\${key}"`` - because an
        unescaped ``${key}`` is Kotlin's own interpolation of a constant named
        ``key``, not a configuration key; so only the escaped form is decoded, and
        a string holding an interpolation names no key.
        """
        for argument in self._annotation_arguments(annotation):
            named = self._child_of_type(argument, "identifier")
            if named is not None and self._text(named) not in keys:
                continue
            if named is None and not positional:
                continue
            literal = self._first_of_type(argument, "string_literal")
            if literal is None or any(c.type == "interpolation" for c in literal.children):
                return None
            return "".join(
                self._text(child)[1:] if child.type == "escape_sequence" else self._text(child)
                for child in literal.children
                if child.type in ("string_content", "escape_sequence")
            )
        return None

    @staticmethod
    def _child_of_type(node: Node, node_type: str) -> Node | None:
        return next((c for c in node.children if c.type == node_type), None)

    @staticmethod
    def _literal(node: Node) -> str:
        return "".join(
            child.text.decode("utf-8", errors="ignore")
            for child in node.children
            if child.type == "string_content"
        )

    def imported_symbols(self, root: Node) -> list[str]:
        """Each ``import a.b.C``, as the qualified name it names.

        ``import a.b.*`` is skipped for the reason Java's is: it names a package,
        not a symbol. An ``as`` alias renames the local binding only, so the
        imported name is what resolution matches on.
        """
        symbols: list[str] = []
        for node in root.children:
            if node.type not in ("import", "import_header"):
                continue
            if any(child.type == "*" for child in node.children):
                continue
            name = next(
                (c for c in node.children if c.type in ("qualified_identifier", "identifier")), None
            )
            if name is not None:
                symbols.append(self._text(name))
        return list(dict.fromkeys(symbols))

    def callee_name(self, call_node: Node) -> str | None:
        # The callee expression is the first child (value_arguments follow it).
        if call_node.child_count == 0:
            return None
        target = call_node.child(0)
        if target.type == "identifier":
            return self._text(target)
        if target.type == "navigation_expression":
            # e.g. obj.call / a.b.c -> the trailing identifier is the callee.
            for child in reversed(target.children):
                if child.type == "identifier":
                    return self._text(child)
        return None

    def callee_receiver(self, call_node: Node) -> str | None:
        if call_node.child_count == 0:
            return None
        target = call_node.child(0)
        if target.type != "navigation_expression":
            return None
        return self._text(target.child(0)) or None

    def superclass_names(self, class_node: Node) -> list[str]:
        # An interface constructs nothing, so every supertype it names is inherited.
        if self.type_kind(class_node) == "interface":
            return self._supertypes(class_node, constructed=None)
        # Only a superclass is constructed, so the parenthesised specifier is it.
        return self._supertypes(class_node, constructed=True)

    def implemented_names(self, class_node: Node) -> list[str]:
        if self.type_kind(class_node) == "interface":
            return []  # an interface's supertypes are abstractions, not implementations
        return self._supertypes(class_node, constructed=False)

    def _supertypes(self, class_node: Node, constructed: bool | None) -> list[str]:
        names: list[str] = []
        for child in class_node.children:
            if child.type != "delegation_specifiers":
                continue
            for spec in child.children:
                if spec.type != "delegation_specifier":
                    continue
                invokes = self._child_of_type(spec, "constructor_invocation") is not None
                if constructed is not None and invokes is not constructed:
                    continue
                ident = self._last_identifier(self._first_of_type(spec, "user_type"))
                if ident:
                    names.append(ident)
        return names

    def type_kind(self, class_node: Node) -> str:
        return (
            "interface"
            if any(child.type == "interface" for child in class_node.children)
            else "class"
        )

    def type_bindings(self, node: Node) -> list[tuple[str, str]]:
        declaration = (
            node
            if node.type == "parameter"
            else (
                self._child_of_type(node, "variable_declaration")
                if node.type == "property_declaration"
                else None
            )
        )
        if declaration is None:
            return []
        name = self._last_identifier(declaration)
        declared = self._child_of_type(declaration, "user_type")
        if not name or declared is None:
            return []
        return [(name, self._simple_type_name(self._text(declared)))]

    @staticmethod
    def _first_of_type(node: Node | None, node_type: str) -> Node | None:
        if node is None:
            return None
        stack = [node]
        while stack:
            current = stack.pop()
            if current.type == node_type:
                return current
            stack.extend(current.children)
        return None

    @staticmethod
    def _last_identifier(node: Node | None) -> str | None:
        if node is None:
            return None
        result: str | None = None
        for child in node.children:
            if child.type == "identifier":
                result = child.text.decode("utf-8", errors="ignore")
        if result is None and node.type == "identifier":
            result = node.text.decode("utf-8", errors="ignore")
        return result
