"""
PHP language extractor (Tree-sitter).

Like Kotlin, PHP once produced **zero** seams because the line detectors
covered python/js/ts/java only. Covered here: Symfony/PHP-8 attribute routes
(``#[Route('/x', methods: ['GET'])]``), Laravel-style registration
(``$router->get('/x', ...)`` / ``Route::get(...)``), Slim registration
(``$app->get``, ``$app->map``, ``$app->group('/p', ...)``) and Guzzle client calls.
"""

from __future__ import annotations

from collections.abc import Callable

import tree_sitter_php
from tree_sitter import Node

from lorekeeper.ingestion.languages.base import LanguageExtractor, SeamSymbols, register_language
from lorekeeper.ingestion.languages.seams import (
    ROUTE_PATH_ARGUMENTS,
    ROUTER_VERBS,
    ClientCallSpec,
    DatasourceSpec,
    RouteSpec,
    normalize_method,
)

#: Attribute names that declare a route. ``Route`` carries its verbs in a
#: ``methods:`` argument; the verb-named attributes imply their own.
_ROUTE_ATTRIBUTES = frozenset({"Route", "Get", "Post", "Put", "Delete", "Patch"})
#: Receiver names treated as an HTTP client (Guzzle, and Symfony HttpClient's
#: ``$client->request(...)`` / ``HttpClient::create()->request(...)``).
_CLIENT_HINTS = ("client", "http", "guzzle")
#: Option-array keys carrying a client call's URL, in order.
_OPTIONS_URL_KEYS = ("url", "uri")
#: Curl's option setters - one option, or an array of them.
_CURL_SETOPT = "curl_setopt"
_CURL_SETOPT_ARRAY = "curl_setopt_array"
#: Receiver names treated as a router when registering a route.
_ROUTER_HINTS = ("router", "route", "app", "group")
#: Receiver variables that are a Slim app or route group.
_SLIM_RECEIVERS = frozenset({"$app", "$group"})
#: The parameter type a Slim group closure receives its route collector as.
_SLIM_COLLECTOR_TYPE = "RouteCollectorProxy"
#: Global functions whose first argument is a configuration key:
#: Laravel's ``env``/``config`` and PHP's own ``getenv``.
_KEY_FUNCTIONS = frozenset({"env", "getenv", "config"})
#: Superglobals indexed by an environment variable name.
_ENV_SUPERGLOBALS = frozenset({"$_ENV", "$_SERVER"})


@register_language
class PhpExtractor(LanguageExtractor):
    name = "php"
    extensions = (".php",)
    class_node_types = frozenset(
        {
            "class_declaration",
            "interface_declaration",
            "trait_declaration",
            "enum_declaration",
        }
    )
    function_node_types = frozenset({"function_definition", "method_declaration"})
    call_node_types = frozenset(
        {
            "function_call_expression",
            "member_call_expression",
            "nullsafe_member_call_expression",
            "scoped_call_expression",
        }
    )
    _namespace_node_types = frozenset({"namespace_definition"})
    assignment_node_types = frozenset({"assignment_expression"})
    #: Unnamed functions scope their own locals (see the base walk).
    anonymous_function_node_types = frozenset({"anonymous_function", "arrow_function"})
    datasource_node_types = frozenset({"object_creation_expression"})

    @classmethod
    def _grammar(cls):
        # `language_php()` is the full grammar (handles interleaved HTML);
        # `language_php_only()` would reject files without a `<?php` tag.
        return tree_sitter_php.language_php()

    # --- seams: attribute routes ----------------------------------------

    def route_specs(self, func_node: Node) -> list[RouteSpec]:
        specs: list[RouteSpec] = []
        for attribute in self._attributes(func_node):
            name = self._attribute_name(attribute)
            if name not in _ROUTE_ATTRIBUTES:
                continue
            arguments = self._child_of_type(attribute, "arguments")
            args = list(arguments.named_children) if arguments is not None else []
            path = self._attribute_path(args)
            if path is None:
                continue
            for method in self._attribute_methods(name, args):
                specs.append(
                    RouteSpec(
                        method=method,
                        path=path,
                        framework="symfony",
                        line=attribute.start_point[0] + 1,
                    )
                )
        return specs

    def _attributes(self, node: Node) -> list[Node]:
        attributes: list[Node] = []
        for child in node.children:
            if child.type != "attribute_list":
                continue
            for group in child.children:
                if group.type != "attribute_group":
                    continue
                attributes.extend(item for item in group.children if item.type == "attribute")
        return attributes

    def _attribute_name(self, attribute: Node) -> str:
        name = self._child_of_type(attribute, "name")
        return self._text(name).split("\\")[-1] if name is not None else ""

    def _attribute_path(self, args: list[Node]) -> str | None:
        for argument in args:
            label = self._child_of_type(argument, "name")
            if label is not None and self._text(label) not in ROUTE_PATH_ARGUMENTS:
                continue
            literal = self._string_child(argument)
            if literal is not None:
                return literal
        return None

    def _attribute_methods(self, attribute_name: str, args: list[Node]) -> list[str]:
        if attribute_name != "Route":
            return [attribute_name.upper()]
        for argument in args:
            label = self._child_of_type(argument, "name")
            if label is None or self._text(label) != "methods":
                continue
            array = self._child_of_type(argument, "array_creation_expression")
            if array is None:
                continue
            found = [
                verb
                for verb in (normalize_method(self._text(item)) for item in array.named_children)
                if verb
            ]
            if found:
                return found
        return ["ALL"]

    # --- seams: router registration --------------------------------------

    def registered_route_specs(self, call_node: Node) -> list[RouteSpec]:
        framework = self._router_framework(call_node)
        if framework is None:
            return []
        verb = self._text(call_node.child_by_field_name("name"))
        args = self._argument_nodes(call_node)
        if verb == "map":
            # Slim: `$app->map(['GET', 'POST'], '/x', handler)`.
            if len(args) < 3:
                return []
            methods = self._literal_verbs(args[0])
            args = args[1:]
        elif verb in ROUTER_VERBS:
            methods = ["ALL" if verb == "all" else verb.upper()]
        else:
            return []
        if len(args) < 2:
            return []
        path = self._string_child(args[0])
        if path is None or not path.startswith("/"):
            return []
        handler = args[-1]
        handler_symbol = self._handler_from_action(handler)
        return [
            RouteSpec(
                method=method,
                path=path,
                framework=framework,
                line=call_node.start_point[0] + 1,
                handler_symbol=handler_symbol,
                handler_node=handler,
            )
            for method in methods
        ]

    def call_route_prefix(self, call_node: Node) -> str | None:
        """Slim's ``$app->group('/p', function ($group) { ... })`` mounts at ``/p``."""
        if self._router_framework(call_node) is None:
            return None
        if self._text(call_node.child_by_field_name("name")) != "group":
            return None
        args = self._argument_nodes(call_node)
        prefix = self._string_child(args[0]) if args else None
        return prefix if prefix is not None and prefix.startswith("/") else None

    def _router_framework(self, call_node: Node) -> str | None:
        """The framework a call's receiver registers routes for, or ``None``.

        ``$app`` / ``$group``, and the ``RouteCollectorProxy`` parameter of a group
        closure under any name, are Slim; any other router-named receiver keeps
        the Laravel attribution.
        """
        if call_node.type not in ("member_call_expression", "scoped_call_expression"):
            return None
        receiver = self.callee_receiver(call_node) or self._text(call_node.child(0))
        if receiver in _SLIM_RECEIVERS or self._is_slim_collector(call_node, receiver):
            return "slim"
        if any(hint in receiver.lower() for hint in _ROUTER_HINTS):
            return "laravel"
        return None

    def _is_slim_collector(self, call_node: Node, receiver: str) -> bool:
        """Whether ``receiver`` is a ``RouteCollectorProxy`` closure parameter.

        A PHP closure sees only its own parameters (and ``use`` imports), so the
        search stops at the nearest ``function``; an arrow function inherits its
        parent's scope, so the search passes through it.
        """
        node = call_node.parent
        while node is not None:
            if node.type in ("anonymous_function", "arrow_function"):
                parameters = node.child_by_field_name("parameters")
                for param in parameters.named_children if parameters is not None else []:
                    declared = param.child_by_field_name("type")
                    name = param.child_by_field_name("name")
                    if (
                        param.type == "simple_parameter"
                        and declared is not None
                        and name is not None
                        and self._text(name) == receiver
                        and self._text(declared).split("\\")[-1] == _SLIM_COLLECTOR_TYPE
                    ):
                        return True
                if node.type == "anonymous_function":
                    return False
            elif node.type in self.function_node_types:
                return False
            node = node.parent
        return False

    def _argument_nodes(self, call_node: Node) -> list[Node]:
        arguments = call_node.child_by_field_name("arguments")
        return list(arguments.named_children) if arguments is not None else []

    def _literal_verbs(self, argument: Node) -> list[str]:
        """The verbs of a literal verb list; nothing if any item is not a literal verb."""
        array = self._child_of_type(argument, "array_creation_expression")
        if array is None:
            return []
        verbs: list[str] = []
        for item in array.named_children:
            literal = self._string_child(item)
            verb = normalize_method(literal) if literal is not None else None
            if verb is None:
                return []
            verbs.append(verb)
        return verbs

    def _handler_from_action(self, argument: Node) -> str | None:
        """The ``Class.method`` a handler argument names, or ``None``.

        ``"UserController@index"`` (Laravel) and ``"UserController:index"`` (Slim
        3) name a *method*, so keep both segments: dropping the class would
        qualify the handler as ``<namespace>.index``, which is not the component ID
        of anything. So do Slim 4's ``[UserController::class, 'index']`` and an
        invokable ``UserController::class`` (its ``__invoke``). A namespaced class
        keeps its last segment only.
        """
        value = next(iter(argument.named_children), argument)
        if value.type == "class_constant_access_expression":
            controller = self._class_constant_class(value)
            return f"{controller}.__invoke" if controller else None
        if value.type == "array_creation_expression":
            items = [next(iter(i.named_children), i) for i in value.named_children]
            if len(items) != 2 or items[0].type != "class_constant_access_expression":
                return None
            controller = self._class_constant_class(items[0])
            method = self._string_child(items[1])
            return f"{controller}.{method}" if controller and method else None
        action = self._string_child(argument)
        if not action:
            return None
        separator = "@" if "@" in action else ":"
        if action.count(separator) != 1:
            return None
        controller, _, method = action.partition(separator)
        controller = controller.split("\\")[-1]
        return f"{controller}.{method}" if controller and method else None

    def _class_constant_class(self, node: Node) -> str | None:
        """``Foo::class`` -> ``Foo``; any other class constant names no handler."""
        parts = list(node.named_children)
        if len(parts) != 2 or self._text(parts[1]) != "class":
            return None
        return self._text(parts[0]).split("\\")[-1] or None

    # --- seams: Guzzle client calls --------------------------------------

    def client_call_spec(
        self, call_node: Node, resolve: Callable[[Node], str]
    ) -> ClientCallSpec | None:
        if call_node.type == "function_call_expression":
            return self._curl_spec(call_node, resolve) or self._file_get_contents(call_node, resolve)
        if call_node.type not in (
            "member_call_expression",
            "nullsafe_member_call_expression",
            "scoped_call_expression",
        ):
            return None
        name = self._text(call_node.child_by_field_name("name"))
        receiver = (self.callee_receiver(call_node) or "").lower()
        args = self._argument_values(call_node)
        if not args:
            return None
        line = call_node.start_point[0] + 1
        known_client = any(hint in receiver for hint in _CLIENT_HINTS)
        if not known_client or call_node.type == "scoped_call_expression":
            return self._options_array_spec(args, name, known_client, resolve, line)

        if name == "request" and len(args) >= 2:
            # Guzzle / Symfony HttpClient: request(METHOD, URL)
            return ClientCallSpec(
                method=normalize_method(self._text(args[0])) or "GET",
                url=resolve(args[1]),
                client_type="guzzle",
                line=line,
                url_node=args[1],
            )
        verb = normalize_method(name)
        if verb is None or verb == "ALL":
            return self._options_array_spec(args, name, known_client, resolve, line)
        return ClientCallSpec(method=verb, url=resolve(args[0]), client_type="guzzle", line=line, url_node=args[0])

    def _argument_values(self, call_node: Node) -> list[Node]:
        """A call's argument expressions, unwrapped from their ``argument`` nodes."""
        arguments = call_node.child_by_field_name("arguments")
        return [
            next(iter(argument.named_children), argument)
            for argument in (arguments.named_children if arguments is not None else [])
        ]

    def _options_array_spec(
        self,
        args: list[Node],
        callee: str,
        known_client: bool,
        resolve: Callable[[Node], str],
        line: int,
    ) -> ClientCallSpec | None:
        """``$this->send(['url' => $u, 'method' => 'POST'])`` - the options rule.

        The last argument is an array literal with a ``url`` / ``uri`` key; the
        call is a client call when its receiver is a known client or the array's
        ``method`` is an HTTP verb.
        """
        if not args or args[-1].type != "array_creation_expression" or not callee:
            return None
        options = args[-1]
        url_node = next((node for key in _OPTIONS_URL_KEYS if (node := self._array_value(options, key))), None)
        if url_node is None:
            return None
        method_node = self._array_value(options, "method")
        verb = normalize_method(self._text(method_node)) if method_node is not None else None
        if verb == "ALL":
            verb = None
        if verb is None and not known_client:
            return None
        url = resolve(url_node)
        base_node = self._array_value(options, "baseURL")
        if base_node is not None and "://" not in url:
            url = f"{resolve(base_node).rstrip('/')}/{url.lstrip('/')}"
        return ClientCallSpec(method=verb or "GET", url=url, client_type=callee, line=line, url_node=url_node)

    def _array_value(self, array: Node, key: str) -> Node | None:
        """The value under ``key`` in an array literal - a string key, or a bare
        constant name (``CURLOPT_URL``)."""
        for element in array.named_children:
            if element.type != "array_element_initializer" or element.named_child_count != 2:
                continue
            name, value = element.named_children[0], element.named_children[1]
            if name is None or value is None:
                continue
            literal = self.string_literal_value(name)
            if (literal if literal is not None else (self._text(name) if name.type == "name" else None)) == key:
                return value
        return None

    def _curl_spec(self, call_node: Node, resolve: Callable[[Node], str]) -> ClientCallSpec | None:
        """``curl_setopt($ch, CURLOPT_URL, $url)`` / ``curl_setopt_array($ch, [...])``.

        GET unless the handle is also given ``CURLOPT_POST`` (POST) or
        ``CURLOPT_CUSTOMREQUEST`` (that verb) - in the same array, or by a
        ``curl_setopt`` on the same handle variable in the same function.
        """
        function = self._text(call_node.child_by_field_name("function")).lstrip("\\")
        if function not in (_CURL_SETOPT, _CURL_SETOPT_ARRAY):
            return None
        args = self._argument_values(call_node)
        if not args:
            return None
        handle = self._text(args[0])
        if function == _CURL_SETOPT:
            if len(args) < 3 or self._text(args[1]) != "CURLOPT_URL":
                return None
            url_node = args[2]
            options: dict[str, Node] = {}
        else:
            if len(args) < 2 or args[1].type != "array_creation_expression":
                return None
            found = self._array_value(args[1], "CURLOPT_URL")
            if found is None:
                return None
            url_node = found
            options = {
                key: value
                for key in ("CURLOPT_POST", "CURLOPT_CUSTOMREQUEST")
                if (value := self._array_value(args[1], key)) is not None
            }
        for key, value in self._curl_handle_options(call_node, handle).items():
            options.setdefault(key, value)
        return ClientCallSpec(
            method=self._curl_method(options),
            url=resolve(url_node),
            client_type="curl",
            line=call_node.start_point[0] + 1,
            url_node=url_node,
        )

    def _curl_handle_options(self, call_node: Node, handle: str) -> dict[str, Node]:
        """The verb options ``curl_setopt`` sets on ``handle`` in the enclosing function."""
        scope = call_node
        while scope.type not in self.function_node_types and scope.parent is not None:
            scope = scope.parent
        options: dict[str, Node] = {}
        for node in self._iter_in_order(scope):
            if node.type != "function_call_expression" or node == call_node:
                continue
            if self._text(node.child_by_field_name("function")).lstrip("\\") != _CURL_SETOPT:
                continue
            args = self._argument_values(node)
            if len(args) < 3 or self._text(args[0]) != handle:
                continue
            option = self._text(args[1])
            if option in ("CURLOPT_POST", "CURLOPT_CUSTOMREQUEST"):
                options[option] = args[2]
        return options

    def _curl_method(self, options: dict[str, Node]) -> str:
        custom = options.get("CURLOPT_CUSTOMREQUEST")
        if custom is not None:
            literal = self.string_literal_value(custom)
            verb = normalize_method(literal) if literal is not None else None
            if verb is not None and verb != "ALL":
                return verb
        post = options.get("CURLOPT_POST")
        if post is not None and self._text(post).lower() in ("true", "1"):
            return "POST"
        return "GET"

    def _file_get_contents(
        self, call_node: Node, resolve: Callable[[Node], str]
    ) -> ClientCallSpec | None:
        """``file_get_contents('http://...')`` is a real outbound HTTP GET in PHP."""
        function = call_node.child_by_field_name("function")
        if function is None or self._text(function).lstrip("\\") != "file_get_contents":
            return None
        arguments = call_node.child_by_field_name("arguments")
        args = [
            next(iter(argument.named_children), argument)
            for argument in (arguments.named_children if arguments is not None else [])
        ]
        if not args:
            return None
        url = resolve(args[0])
        if not url.startswith("http"):
            return None
        return ClientCallSpec(
            method="GET",
            url=url,
            client_type="file_get_contents",
            line=call_node.start_point[0] + 1,
            url_node=args[0],
        )

    # --- seams: datasources -----------------------------------------------

    def datasource_spec(self, node: Node, resolve: Callable[[Node], str]) -> DatasourceSpec | None:
        """``new PDO("<dsn>", $user, $pass)``: the DSN only - the user and the
        password are the next two arguments and are never resolved."""
        name = next((c for c in node.named_children if c.type in ("name", "qualified_name")), None)
        if name is None or self._last_segment(self._text(name)) != "PDO":
            return None
        arguments = self._child_of_type(node, "arguments")
        args = [
            next(iter(argument.named_children), argument)
            for argument in (arguments.named_children if arguments is not None else [])
        ]
        if not args:
            return None
        return DatasourceSpec(call="new PDO", line=node.start_point[0] + 1, url=resolve(args[0]))

    # --- string-value resolution -----------------------------------------

    def bindings(self, node: Node) -> list[tuple[str, Node]]:
        pairs = super().bindings(node)
        if node.type == "property_element":
            # `private $base = "http://...";`
            name = node.child_by_field_name("name")
            value = node.child_by_field_name("default_value")
            if name is not None and value is not None:
                pairs.append((self._binding_name(name), value))
        return pairs

    def helper_return(self, node: Node) -> tuple[str, list[str], Node] | None:
        if node.type not in ("method_declaration", "function_definition"):
            return None
        name = node.child_by_field_name("name")
        body = node.child_by_field_name("body")
        if name is None or body is None:
            return None
        statements = [child for child in body.named_children if child.type != "comment"]
        if len(statements) != 1 or statements[0].type != "return_statement":
            return None
        returned = next(iter(statements[0].named_children), None)
        if returned is None:
            return None
        parameters = node.child_by_field_name("parameters")
        params = [
            self._binding_name(param.child_by_field_name("name") or param)
            for param in (parameters.named_children if parameters is not None else [])
            if param.type in ("simple_parameter", "variadic_parameter")
        ]
        return self._text(name), params, returned

    def string_literal_value(self, node: Node) -> str | None:
        if node.type not in ("encapsed_string", "string"):
            return None
        if any(child.type == "variable_name" for child in node.children):
            return None  # interpolated - handled below
        return self._literal(node)

    def interpolation_parts(self, node: Node) -> list[object] | None:
        if node.type != "encapsed_string":
            return None
        if not any(child.type == "variable_name" for child in node.children):
            return None
        parts: list[object] = []
        for child in node.children:
            if child.type == "string_content":
                parts.append(self._text(child))
            elif child.type == "variable_name":
                parts.append(child)
        return parts

    def concat_operands(self, node: Node) -> list[Node] | None:
        if node.type != "binary_expression":
            return None
        operator = node.child_by_field_name("operator")
        if operator is None or self._text(operator) != ".":
            return None
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        return [n for n in (left, right) if n is not None]

    def variable_reference_name(self, node: Node) -> str | None:
        if node.type == "variable_name":
            return self._binding_name(node)
        if node.type in ("member_access_expression", "nullsafe_member_access_expression"):
            # `$this->base` reads the property named on the right.
            name = node.child_by_field_name("name")
            return self._text(name) if name is not None else None
        return None

    def inlinable_call(self, node: Node) -> tuple[str, list[Node]] | None:
        if node.type not in (
            "function_call_expression",
            "member_call_expression",
            "scoped_call_expression",
        ):
            return None
        name = self.callee_name(node)
        arguments = node.child_by_field_name("arguments")
        args = [
            next(iter(argument.named_children), argument)
            for argument in (arguments.named_children if arguments is not None else [])
        ]
        return (name, args) if name else None

    # --- seams: hosts read from configuration ------------------------------

    def config_reference(self, node: Node, symbols: SeamSymbols) -> str | None:
        if node.type == "subscript_expression":
            # `$_ENV['KEY']` / `$_SERVER['KEY']`.
            parts = list(node.named_children)
            if len(parts) == 2 and self._text(parts[0]) in _ENV_SUPERGLOBALS:
                return self._key_argument(parts[1:])
            return None
        if node.type != "function_call_expression":
            return None
        # The global function only: a leading `\` is the global namespace, but a
        # namespaced `Foo\env()` is somebody else's function.
        function = self._text(node.child_by_field_name("function")).lstrip("\\")
        if function not in _KEY_FUNCTIONS:
            return None
        arguments = node.child_by_field_name("arguments")
        args = [
            next(iter(argument.named_children), argument)
            for argument in (arguments.named_children if arguments is not None else [])
        ]
        return self._key_argument(args)

    def _string_child(self, node: Node) -> str | None:
        """The string literal directly inside an argument/attribute node."""
        if node.type in ("encapsed_string", "string"):
            return self._literal(node)
        for child in node.named_children:
            if child.type in ("encapsed_string", "string"):
                return self._literal(child)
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
        """Each ``use A\\B\\C;``, as the dotted qualified name it names.

        A group ``use A\\B\\{C, D as E};`` is one clause per member; ``use
        function`` and ``use const`` name callables and constants the same way. An
        alias renames the local binding only.
        """
        symbols: list[str] = []
        for node in root.children:
            if node.type != "namespace_use_declaration":
                continue
            group = next((c for c in node.children if c.type == "namespace_use_group"), None)
            if group is not None:
                prefix_node = next((c for c in node.children if c.type == "namespace_name"), None)
                # The group's namespace keeps its backslashes; the member is dotted on.
                prefix = (
                    self._text(prefix_node).strip().lstrip("\\") if prefix_node is not None else ""
                )
                for clause in group.named_children:
                    if clause.type != "namespace_use_clause":
                        continue
                    name = next(
                        (c for c in clause.children if c.type in ("qualified_name", "name")), None
                    )
                    if name is not None:
                        member = self._text(name).strip().lstrip("\\")
                        symbols.append(
                            self._dotted(f"{prefix}\\{member}") if prefix else self._dotted(member)
                        )
                continue
            for clause in node.children:
                if clause.type != "namespace_use_clause":
                    continue
                name = next(
                    (c for c in clause.children if c.type in ("qualified_name", "name")), None
                )
                if name is not None:
                    symbols.append(self._dotted(self._text(name)))
        return list(dict.fromkeys(symbols))

    @staticmethod
    def _dotted(name: str) -> str:
        """``App\\Models\\User`` -> ``App\\Models.User``: PHP components keep the
        namespace's backslashes and dot only the member, so the imported name is
        spelled the way the target's ``qualified_name`` is."""
        cleaned = name.strip().lstrip("\\")
        namespace, sep, member = cleaned.rpartition("\\")
        return f"{namespace}.{member}" if sep else member

    def callee_name(self, call_node: Node) -> str | None:
        if call_node.type == "function_call_expression":
            func = call_node.child_by_field_name("function")
            return self._last_segment(self._text(func)) if func is not None else None
        # member / nullsafe-member / scoped calls expose the method via `name`.
        name = call_node.child_by_field_name("name")
        return self._text(name) if name is not None else None

    def callee_receiver(self, call_node: Node) -> str | None:
        # A scoped call names its receiver `scope` (`self::`, `Foo::`, `parent::`).
        field = "scope" if call_node.type == "scoped_call_expression" else "object"
        return self._text(call_node.child_by_field_name(field)) or None

    def superclass_names(self, class_node: Node) -> list[str]:
        return self._clause_names(class_node, "base_clause")

    def implemented_names(self, class_node: Node) -> list[str]:
        if self.type_kind(class_node) == "interface":
            return []  # `interface A extends B` names an abstraction, not an implementation
        return self._clause_names(class_node, "class_interface_clause")

    def _clause_names(self, class_node: Node, clause_type: str) -> list[str]:
        names: list[str] = []
        for child in class_node.children:
            if child.type == clause_type:
                names.extend(self._names(child))
        return names

    def type_kind(self, class_node: Node) -> str:
        return "interface" if class_node.type == "interface_declaration" else "class"

    def type_bindings(self, node: Node) -> list[tuple[str, str]]:
        declared = node.child_by_field_name("type")
        if declared is None:
            return []
        simple = self._simple_type_name(self._text(declared))
        if node.type == "simple_parameter":
            name = node.child_by_field_name("name")
            return [(self._binding_name(name), simple)] if name is not None else []
        if node.type != "property_declaration":
            return []
        return [
            (self._binding_name(child.child_by_field_name("name")), simple)
            for child in node.children
            if child.type == "property_element" and child.child_by_field_name("name") is not None
        ]

    @staticmethod
    def _names(node: Node) -> list[str]:
        found: list[str] = []
        for child in node.children:
            if child.type in ("name", "qualified_name"):
                text = child.text.decode("utf-8", errors="ignore")
                found.append(text.split("\\")[-1])
        return found

    @staticmethod
    def _last_segment(text: str) -> str:
        # Namespaced call like \App\make -> make.
        return text.replace("\\", "/").rstrip("/").split("/")[-1] if text else text
