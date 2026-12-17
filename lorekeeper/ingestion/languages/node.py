"""
Node.js language extractors: JavaScript and TypeScript (Tree-sitter).

JS/TS share one implementation (`_NodeExtractorBase`); only the grammar, name,
and file extensions differ. Two wrinkles the other languages don't have:

* Functions are frequently bound to a name via a `const`/`let`/`var`
  declarator whose value is an anonymous arrow/function expression
  (`const handler = () => {...}`), or to a CommonJS export (`exports.f = ...`,
  `module.exports = { f: ... }`). `_classify` recognizes those forms so the
  function is captured under the binding name.
* Class heritage differs between grammars - plain JS uses a bare
  `class_heritage (identifier)`, while TS uses `extends_clause` /
  `implements_clause`. `superclass_names` handles both.
"""

from __future__ import annotations

import posixpath
from collections.abc import Callable, Mapping
from types import MappingProxyType

import tree_sitter_javascript
import tree_sitter_typescript
from tree_sitter import Node

from lorekeeper.ingestion.languages.base import LanguageExtractor, SeamSymbols, register_language
from lorekeeper.ingestion.languages.seams import (
    CONFIG_MODULE_NAMES,
    DatasourceSpec,
    NEST_MAPPING_METHODS,
    OBJECT_ROUTE_HANDLER_KEYS,
    OBJECT_ROUTE_PATH_KEYS,
    TopicSpec,
    ROUTER_VERBS,
    ClientCallSpec,
    OperationBindingSpec,
    RouteSpec,
    normalize_method,
)

#: Member calls that publish to or consume from a topic or queue:
#: method -> (direction, the option-object key carrying the identity, client, a
#: receiver hint or "" when the method name alone is specific enough).
_JS_TOPIC_METHODS = {
    "publish": ("EMITS", "TopicArn", "sns", ""),
    "sendMessage": ("EMITS", "QueueUrl", "sqs", ""),
    "sendMessageBatch": ("EMITS", "QueueUrl", "sqs", ""),
    "receiveMessage": ("SUBSCRIBES", "QueueUrl", "sqs", ""),
    "send": ("EMITS", "topic", "kafka", "producer"),
    "subscribe": ("SUBSCRIBES", "topic", "kafka", "consumer"),
}

_JS_EXTENSIONS = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".d.ts")
_FUNCTION_VALUE_TYPES = frozenset({"arrow_function", "function_expression"})
#: What a CommonJS module assigns its exports to.
_EXPORT_TARGETS = frozenset({"exports", "module.exports"})
#: HTTP client objects whose verb methods are outbound calls, including
#: wreck, request (and its promise wrapper ``rp``), undici, needle and ky.
_HTTP_CLIENTS = frozenset(
    {"axios", "http", "https", "got", "superagent", "wreck", "request", "rp", "undici", "needle", "ky"}
)
#: Clients that are themselves callable with a URL first -
#: ``request(url)``, ``rp(url)``, ``ky(url, { method })``.
_URL_CALLABLE_CLIENTS = frozenset({"request", "rp", "ky"})
#: ``client.method(...)`` / ``client(...)`` pairs whose first argument
#: is the verb and the second the URL - ``Wreck.request('PUT', url)``,
#: ``needle('post', url, data)``. A bare call is keyed with an empty method.
_METHOD_FIRST_CALLS = frozenset({("wreck", "request"), ("needle", "")})
#: undici's members that take ``(url, { method })`` like ``fetch``.
_UNDICI_FETCH_METHODS = frozenset({"fetch", "request"})
#: Option-object keys carrying a client call's URL, in order.
_OPTIONS_URL_KEYS = ("url", "uri")
#: Client names that are also everyday identifiers - Express's
#: and Koa's ``request.get(header)``, supertest's ``request(app)``. A call through
#: one (or through a client written in another case, ``Request.get``) is taken
#: only when its URL has a URL's shape.
_AMBIGUOUS_CLIENTS = frozenset({"request", "rp"})
#: Client names conventionally written capitalised - hapi's docs import Wreck as
#: ``Wreck`` - and so matched as written rather than only case-insensitively.
_CAPITALISED_CLIENTS = frozenset({"Wreck"})
#: Objects whose members are environment variables: Node's process
#: environment and Vite's build-time one.
_ENV_OBJECTS = frozenset({"process.env", "import.meta.env"})
#: Framework a route object is attributed to, by the key its path is under.
_OBJECT_ROUTE_FRAMEWORKS = {"path": "hapi", "url": "fastify"}
#: Calls whose object-literal argument maps operationIds to handlers -
#: openapi-backend's ``api.register({...})``.
_BINDING_REGISTER_CALLS = frozenset({"register"})
#: Final review: what a string argument ends with when it names an API document -
#: a call handed a spec path and a handler map binds the map, whatever it is called.
_SPEC_PATH_SUFFIXES = (".yaml", ".yml", ".json")
#: The constructor whose options' ``handlers`` object is a handler map.
_BINDING_BACKEND_CONSTRUCTOR = "OpenAPIBackend"
#: Values a handler map's ``key: value`` pair may hold: a name or a member of one
#: (a ``{ name }`` shorthand is a name too).
_BINDING_VALUE_TYPES = frozenset({"identifier", "member_expression"})

#: Constructors that open a datasource -> the engine they imply. Matched
#: on the constructor's last segment (`new Pool`, `new pg.Pool`).
_JS_DATASOURCE_CONSTRUCTORS = {"Pool": "postgresql", "MongoClient": "mongodb"}
#: Member calls that open one -> (receivers it is made through, engine).
_JS_DATASOURCE_METHODS = {
    "createConnection": (frozenset({"mysql", "mysql2", "mongoose"}), None),
    "createPool": (frozenset({"mysql", "mysql2"}), "mysql"),
    "connect": (frozenset({"mongoose"}), "mongodb"),
}
#: The option-object keys a datasource field is read from. Nothing else is read -
#: `user` and `password` are never resolved.
_JS_DATASOURCE_FIELDS = {"host": "host", "port": "port", "database": "database"}


#: The literal an options argument is: both grammars call it `object`.
_OBJECT_TYPES = frozenset({"object"})


class _NodeExtractorBase(LanguageExtractor):
    """Shared JS/TS extraction; grammar + name + extensions set by subclasses."""

    class_node_types = frozenset(
        {
            "class_declaration",
            "abstract_class_declaration",
            "interface_declaration",
            "enum_declaration",
        }
    )
    # Anonymous arrow/function expressions are handled via _classify (below),
    # so only inherently-named forms are listed here.
    function_node_types = frozenset(
        {
            "function_declaration",
            "generator_function_declaration",
            "method_definition",
            "method_signature",
            "abstract_method_signature",
        }
    )
    call_node_types = frozenset({"call_expression"})
    #: Unnamed functions scope their own locals (see the base walk).
    anonymous_function_node_types = frozenset({"arrow_function", "function_expression", "generator_function"})
    declarator_node_types = frozenset({"variable_declarator"})
    assignment_node_types = frozenset({"assignment_expression"})
    datasource_node_types = frozenset({"call_expression", "new_expression"})
    # Both grammars call an object literal `object`.
    route_table_node_types = frozenset({"object"})
    number_node_types = frozenset({"number"})

    # The module is the file, and the file is what imports.
    module_is_file_scoped = True
    imports_owned_by_module = True
    #: File-scope name -> module it imports; reset per file in _file_symbols.
    _import_bindings: Mapping[str, str] = MappingProxyType({})

    def imported_symbols(self, root: Node) -> list[str]:
        """Each import, as the qualified name it names.

        A relative source (``./x``, ``../lib/util.js``) is resolved against the
        file's directory and dotted the way ``module_prefix`` dots a path, so a
        named import ``{ a }`` becomes ``src.lib.util.a`` - the name the target
        file's component carries. A default, namespace or side-effect import
        names the module itself, which is a node. A package import
        (``axios``) is kept as written: nothing in the space declares it, and the
        raw edge is what the cross-space join reads. ``require("./q")`` is the
        same statement in CommonJS clothing.
        """
        symbols: list[str] = []

        for node in root.children:
            if node.type != "import_statement":
                continue
            source_node = node.child_by_field_name("source")
            if source_node is None:
                continue
            module = self._module_of(self._text(source_node).strip("\"'`"))
            clause = next((c for c in node.children if c.type == "import_clause"), None)
            if clause is None:
                symbols.append(module)
                continue
            named_any = False
            for child in clause.named_children:
                if child.type == "named_imports":
                    for spec in child.named_children:
                        if spec.type != "import_specifier":
                            continue
                        name = spec.child_by_field_name("name") or spec
                        symbols.append(f"{module}.{self._text(name)}")
                        named_any = True
                else:
                    symbols.append(module)
                    named_any = True
            if not named_any:
                symbols.append(module)

        stack = list(root.children)
        while stack:
            node = stack.pop()
            if node.type == "call_expression":
                function = node.child_by_field_name("function")
                arguments = node.child_by_field_name("arguments")
                if (
                    function is not None
                    and self._text(function) == "require"
                    and arguments is not None
                ):
                    strings = [a for a in arguments.named_children if a.type == "string"]
                    if len(strings) == 1:
                        symbols.append(self._module_of(self._text(strings[0]).strip("\"'`")))
            stack.extend(node.children)
        return list(dict.fromkeys(symbols))

    def _module_of(self, source: str) -> str:
        """The qualified name of the module an import source names.

        A relative source is resolved against the current file's directory and
        dotted the way ``module_prefix`` dots a path; a package source is kept as
        written.
        """
        if not source.startswith(("./", "../")):
            return source
        file_path, _ = self._import_context
        directory = posixpath.dirname(file_path.replace("\\", "/"))
        joined = (
            posixpath.normpath(posixpath.join(directory, source))
            if directory
            else posixpath.normpath(source)
        )
        for ext in sorted(_JS_EXTENSIONS, key=len, reverse=True):
            if joined.endswith(ext):
                joined = joined[: -len(ext)]
                break
        return joined.strip("/").replace("/", ".")

    # --- import bindings: the module a file-scope name stands for ------------

    def _file_symbols(self, root: Node) -> SeamSymbols:
        # Per-file instance state, like ``_import_context``: the walk is per file
        # and single-threaded. Kept out of ``SeamSymbols.assignments`` because an
        # import source is not a value the URL resolver should ever read.
        self._import_bindings = self._file_import_bindings(root)
        return super()._file_symbols(root)

    def _module_binding(self, name: str) -> str | None:
        """What file-scope ``name`` was imported as, or ``None``.

        The module's qualified name for ``import X from './m'``, ``import * as X``
        and ``const X = require('./m')``; ``<module>.<member>`` for a named import
        or a destructured require. Only relative sources are recorded - a package
        is not a module in this space.
        """
        return self._import_bindings.get(name)

    def _file_import_bindings(self, root: Node) -> dict[str, str]:
        bindings: dict[str, str] = {}
        for node in root.children:
            if node.type == "import_statement":
                source_node = node.child_by_field_name("source")
                source = self._text(source_node).strip("\"'`") if source_node is not None else ""
                clause = next((c for c in node.children if c.type == "import_clause"), None)
                if clause is None or not source.startswith(("./", "../")):
                    continue
                module = self._module_of(source)
                for child in clause.named_children:
                    if child.type == "identifier":  # default import
                        bindings[self._text(child)] = module
                    elif child.type == "namespace_import":
                        alias = next((c for c in child.named_children if c.type == "identifier"), None)
                        if alias is not None:
                            bindings[self._text(alias)] = module
                    elif child.type == "named_imports":
                        for spec in child.named_children:
                            name = spec.child_by_field_name("name")
                            if spec.type != "import_specifier" or name is None:
                                continue
                            local = spec.child_by_field_name("alias") or name
                            bindings[self._text(local)] = f"{module}.{self._text(name)}"
            elif node.type in ("lexical_declaration", "variable_declaration"):
                for declarator in node.named_children:
                    if declarator.type == "variable_declarator":
                        self._require_bindings(declarator, bindings)
        return bindings

    def _require_bindings(self, declarator: Node, bindings: dict[str, str]) -> None:
        """``const X = require('./m')`` and ``const { y, y: z } = require('./m')``."""
        source = self._require_source(declarator.child_by_field_name("value"))
        target = declarator.child_by_field_name("name")
        if source is None or target is None or not source.startswith(("./", "../")):
            return
        module = self._module_of(source)
        if target.type == "identifier":
            bindings[self._text(target)] = module
        elif target.type == "object_pattern":
            for prop in target.named_children:
                if prop.type == "shorthand_property_identifier_pattern":
                    bindings[self._text(prop)] = f"{module}.{self._text(prop)}"
                elif prop.type == "pair_pattern":
                    key = prop.child_by_field_name("key")
                    local = prop.child_by_field_name("value")
                    if key is not None and local is not None and local.type == "identifier":
                        bindings[self._text(local)] = f"{module}.{self._text(key)}"

    def _require_source(self, node: Node | None) -> str | None:
        """The source of ``require('<source>')``, or ``None`` for anything else."""
        if node is None or node.type != "call_expression":
            return None
        function = node.child_by_field_name("function")
        arguments = node.child_by_field_name("arguments")
        if function is None or self._text(function) != "require" or arguments is None:
            return None
        args = list(arguments.named_children)
        if len(args) != 1 or args[0].type != "string":
            return None
        return self._text(args[0]).strip("\"'`")

    def handler_qualified_symbol(self, node: Node, symbols: SeamSymbols) -> str | None:
        """``Handler.getAll`` / ``getAll`` named after the module they were imported from.

        ``X.y`` with ``X`` a module binding is ``<module>.y``; a bare name imported
        by name is its binding. A name rebound in scope since the import (a local
        ``const Handler = ...``) is not the import any more, so it is ``None``, as
        is every other expression - ``handler_symbol`` names those.
        """
        member: str | None = None
        if node.type == "member_expression":
            receiver = node.child_by_field_name("object")
            prop = node.child_by_field_name("property")
            if receiver is None or receiver.type != "identifier" or prop is None:
                return None
            name, member = self._text(receiver), self._text(prop)
        elif node.type in ("identifier", "shorthand_property_identifier"):
            name = self._text(node)
        else:
            return None
        binding = self._bound_import(name, symbols)
        if binding is None:
            return None
        return f"{binding}.{member}" if member else binding

    def _bound_import(self, name: str, symbols: SeamSymbols) -> str | None:
        """``_module_binding(name)``, unless ``name`` was rebound in scope since.

        A local ``const X = ...`` is not the import any more; only a
        ``const X = require(...)`` of this very module is the import itself.
        """
        binding = self._module_binding(name)
        if binding is None:
            return None
        bound = symbols.assignments.get(name)
        if bound:
            # bound[-1] is the last value expression bound to the name (per
            # LanguageExtractor.bindings), not its declarator.
            source = self._require_source(bound[-1])
            if source is None or self._module_of(source) != binding:
                return None
        return binding

    def module_prefix(self, file_path: str, root: Node) -> str:
        # No package/namespace construct; module is the file path (like Python).
        stem = file_path
        for ext in sorted(_JS_EXTENSIONS, key=len, reverse=True):
            if stem.endswith(ext):
                stem = stem[: -len(ext)]
                break
        return stem.replace("\\", "/").strip("/").replace("/", ".")

    def _classify(self, node: Node) -> tuple[str | None, str | None]:
        named = self._named_function_value(node)
        if named is not None:
            return "function", named[0]
        return super()._classify(node)

    def parameter_list(self, node: Node) -> Node | None:
        # For the bound forms below the parameters live on the arrow/function
        # value, not on the node _classify named.
        named = self._named_function_value(node)
        if named is not None:
            return super().parameter_list(named[1])
        return super().parameter_list(node)

    def _named_function_value(self, node: Node) -> tuple[str, Node] | None:
        """``(name, function value)`` for an anonymous function bound to a name.

        The callable is an arrow/function expression with no name of its own; the
        name lives on what it is bound to:

        * ``const foo = () => {}`` - the declarator;
        * ``exports.foo = ...`` / ``module.exports.foo = ...`` - the export;
        * ``module.exports = { foo: ... }`` - the key, but only in the object that
          *is* the export: a pair in any other object (a route object's inline
          ``handler``) is not a name the module declares.
        """
        if node.type == "variable_declarator":
            name_node, value = node.child_by_field_name("name"), node.child_by_field_name("value")
            if name_node is None or name_node.type != "identifier":
                return None
        elif node.type == "assignment_expression":
            left, value = node.child_by_field_name("left"), node.child_by_field_name("right")
            if (
                left is None
                or left.type != "member_expression"
                or self._text(left.child_by_field_name("object")) not in _EXPORT_TARGETS
            ):
                return None
            name_node = left.child_by_field_name("property")
        elif node.type == "pair":
            if not self._is_export_object(node.parent):
                return None
            name_node, value = node.child_by_field_name("key"), node.child_by_field_name("value")
            if name_node is None or name_node.type != "property_identifier":
                return None
        else:
            return None
        if name_node is None or value is None or value.type not in _FUNCTION_VALUE_TYPES:
            return None
        return self._text(name_node), value

    def _is_export_object(self, obj: Node | None) -> bool:
        """Is ``obj`` the object literal assigned to ``module.exports``/``exports``?"""
        if obj is None or obj.type != "object":
            return False
        assignment = obj.parent
        return (
            assignment is not None
            and assignment.type == "assignment_expression"
            and assignment.child_by_field_name("right") == obj
            and self._text(assignment.child_by_field_name("left")) in _EXPORT_TARGETS
        )

    def callee_name(self, call_node: Node) -> str | None:
        func = call_node.child_by_field_name("function")
        if func is None:
            return None
        if func.type == "member_expression":
            prop = func.child_by_field_name("property")
            return self._text(prop) if prop is not None else None
        if func.type == "identifier":
            return self._text(func)
        # super(...) and other exotic callees are not resolvable symbols.
        return None

    def callee_receiver(self, call_node: Node) -> str | None:
        func = call_node.child_by_field_name("function")
        if func is None or func.type != "member_expression":
            return None
        return self._text(func.child_by_field_name("object")) or None

    def superclass_names(self, class_node: Node) -> list[str]:
        return self._heritage_names(class_node, implemented=False)

    def implemented_names(self, class_node: Node) -> list[str]:
        """TS ``implements``. JS has no such clause, so this yields nothing there."""
        return self._heritage_names(class_node, implemented=True)

    def type_kind(self, class_node: Node) -> str:
        return "interface" if class_node.type == "interface_declaration" else "class"

    def _heritage_names(self, class_node: Node, implemented: bool) -> list[str]:
        names: list[str] = []
        for heritage in class_node.children:
            # An interface's `extends` sits outside class_heritage, and extending an
            # abstraction is inheritance, never implementation.
            if heritage.type == "extends_type_clause":
                if not implemented:
                    names.extend(self._clause_names(heritage))
                continue
            if heritage.type != "class_heritage":
                continue
            for clause in heritage.children:
                if clause.type == "implements_clause":
                    if implemented:
                        names.extend(self._clause_names(clause))
                elif implemented:
                    continue
                elif clause.type == "extends_clause":
                    value = clause.child_by_field_name("value")
                    if value is not None:
                        names.append(self._simple(self._text(value)))
                    else:
                        names.extend(self._clause_names(clause))
                else:
                    # Bare JS heritage: `class A extends B` with no clause node.
                    names.extend(self._clause_names(heritage))
                    break
        return names

    def _clause_names(self, node: Node) -> list[str]:
        return [
            self._simple(self._text(child))
            for child in node.children
            if child.type
            in (
                "identifier",
                "type_identifier",
                "generic_type",
                "member_expression",
                "nested_type_identifier",
            )
        ]

    def type_bindings(self, node: Node) -> list[tuple[str, str]]:
        """TS type annotations. JS declares none, so every lookup misses there."""
        if node.type in ("public_field_definition", "variable_declarator"):
            name = node.child_by_field_name("name")
        elif node.type in ("required_parameter", "optional_parameter"):
            name = node.child_by_field_name("pattern")
        else:
            return []
        declared = node.child_by_field_name("type")
        if name is None or declared is None:
            return []
        return [(self._text(name), self._simple_type_name(self._text(declared)))]

    @staticmethod
    def _simple(text: str) -> str:
        # Reduce `pkg.Base` / `Base<T>` to the base identifier.
        text = text.split("<")[0].strip()
        return text.split(".")[-1] if text else text

    # --- seams: Express-style route registration ------------------------

    def registered_route_specs(self, call_node: Node) -> list[RouteSpec]:
        """Routes from ``app.get('/path', ...middleware, handler)``.

        Three discriminators keep this from swallowing every ``x.get(...)``:

        * the verb must be a router verb - ``use`` mounts a sub-router and ``set``
          writes a config value, so neither declares a route;
        * there must be at least two arguments, which rules out Express's
          *settings getter* ``req.app.get('env')``;
        * the first argument must be a literal path starting with ``/``, which
          rules out ``app.set('view engine', 'pug')``-shaped calls generally.

        The handler is the **last** argument. Taking the first (as the line regex
        did) binds every route to its middleware instead of its handler.
        """
        function = call_node.child_by_field_name("function")
        if function is None or function.type != "member_expression":
            return []
        verb = self._text(function.child_by_field_name("property"))
        if verb not in ROUTER_VERBS:
            return []
        arguments = call_node.child_by_field_name("arguments")
        args = list(arguments.named_children) if arguments is not None else []
        if len(args) < 2 or args[0].type != "string":
            return []
        path = self._literal(args[0])
        if not path.startswith("/"):
            return []
        return [
            RouteSpec(
                method="ALL" if verb == "all" else verb.upper(),
                path=path,
                framework="express",
                line=call_node.start_point[0] + 1,
                handler_node=args[-1],
            )
        ]

    # --- seams: hapi / fastify route objects -----------------------------

    def route_table_specs(self, node: Node) -> list[RouteSpec]:
        """Routes from ``{ method: 'GET', path: '/x', handler: h }``.

        hapi's route table entry (``path``) and fastify's ``route({...})`` options
        (``url``) are one shape, read off the literal wherever it sits. Three
        discriminators keep it from swallowing every object with a ``method``:

        * the path must be a string literal starting with ``/`` - an HTTP client's
          ``{ method, url: 'http://...' }`` options fail this;
        * there must be a handler, under one of ``OBJECT_ROUTE_HANDLER_KEYS``;
        * the method must be a literal verb, an array of them, or ``'*'`` - a
          computed verb is not a contract this file states.

        ``'*'`` anywhere in the method is every verb, so it is one ``ALL`` route and
        nothing else: the other verbs it lists are already inside it.
        """
        path_key = next((key for key in OBJECT_ROUTE_PATH_KEYS if self._object_property(node, key) is not None), None)
        if path_key is None:
            return []
        path = self._object_property(node, path_key)
        if path is None or path.type != "string":
            return []
        route_path = self._literal(path)
        if not route_path.startswith("/"):
            return []
        handler = None
        for handler_key in OBJECT_ROUTE_HANDLER_KEYS:
            handler = self._object_path(node, handler_key)
            if handler is not None:
                break
        if handler is None:
            return []
        method = self._object_property(node, "method")
        methods = self._route_object_methods(method) if method is not None else []
        return [
            RouteSpec(
                method=verb,
                path=route_path,
                framework=_OBJECT_ROUTE_FRAMEWORKS[path_key],
                line=node.start_point[0] + 1,
                handler_node=handler,
            )
            for verb in methods
        ]

    def _route_object_methods(self, method: Node) -> list[str]:
        """The verbs a route object's ``method`` names; ``[]`` if not all literal."""
        if method.type == "string":
            values = [method]
        elif method.type == "array":
            values = list(method.named_children)
        else:
            return []
        if not values or any(value.type != "string" for value in values):
            return []
        texts = [self._literal(value) for value in values]
        if "*" in texts:
            return ["ALL"]
        verbs: list[str] = []
        for text in texts:
            verb = normalize_method(text)
            if verb is None:
                return []
            if verb not in verbs:
                verbs.append(verb)
        return verbs

    def _object_path(self, obj: Node, dotted_key: str) -> Node | None:
        """The value at ``options.handler``-style nested keys of an object literal."""
        value: Node | None = obj
        for key in dotted_key.split("."):
            if value is None or value.type != "object":
                return None
            value = self._object_property(value, key, shorthand=True)
        return value

    # --- seams: operationId -> handler maps -----------------------------

    def operation_binding_specs(self, node: Node) -> list[OperationBindingSpec]:
        """``{ OperationId: handler, ... }`` where it is a handler map.

        An object literal whose every value is a name or a member of one (a
        function or a literal anywhere disqualifies it), in one of the contexts
        that make its keys operationIds:

        * ``module.exports = {...}`` / ``exports = {...}``;
        * any argument of a ``*.register(...)`` call (openapi-backend);
        * an argument of any call that also has a string-literal argument ending
          in ``.yaml`` / ``.yml`` / ``.json`` - a spec path beside a handler map,
          whatever the callee is called (a shape, not a name);
        * the ``handlers`` of ``new OpenAPIBackend({...})``.

        A pair no spec route claims is dropped by the builder, so a plain export
        object costs a count, never an edge.
        """
        if node.type != "object" or not self._is_handler_map_context(node):
            return []
        specs: list[OperationBindingSpec] = []
        for child in node.named_children:
            if child.type == "comment":
                continue
            if child.type == "shorthand_property_identifier":
                key, value = self._text(child), child
            elif child.type == "pair":
                key_node = child.child_by_field_name("key")
                value_node = child.child_by_field_name("value")
                if key_node is None or value_node is None or value_node.type not in _BINDING_VALUE_TYPES:
                    return []
                if key_node.type == "property_identifier":
                    key = self._text(key_node)
                elif key_node.type == "string":
                    key = self._literal(key_node)
                else:
                    return []
                value = value_node
            else:
                return []  # a spread, a method: not a plain handler map
            if not key:
                return []
            specs.append(OperationBindingSpec(key, value, child.start_point[0] + 1))
        return specs

    def _is_handler_map_context(self, obj: Node) -> bool:
        if self._is_export_object(obj):
            return True
        parent = obj.parent
        if parent is None:
            return False
        if parent.type == "arguments":
            call = parent.parent
            if call is None or call.type != "call_expression":
                return False
            callee = self.callee_name(call)
            if callee in _BINDING_REGISTER_CALLS:
                return True
            return any(
                arg.type == "string" and self._literal(arg).lower().endswith(_SPEC_PATH_SUFFIXES)
                for arg in parent.named_children
            )
        if parent.type == "pair":
            key = parent.child_by_field_name("key")
            options = parent.parent
            arguments = options.parent if options is not None else None
            new = arguments.parent if arguments is not None else None
            if (
                key is None
                or self._text(key).strip("\"'") != "handlers"
                or parent.child_by_field_name("value") != obj
                or arguments is None
                or arguments.type != "arguments"
                or new is None
                or new.type != "new_expression"
            ):
                return False
            constructor = self._text(new.child_by_field_name("constructor"))
            return constructor.rsplit(".", 1)[-1] == _BINDING_BACKEND_CONSTRUCTOR
        return False

    # --- seams: fetch / axios client calls ------------------------------

    def client_call_spec(
        self, call_node: Node, resolve: Callable[[Node], str]
    ) -> ClientCallSpec | None:
        function = call_node.child_by_field_name("function")
        arguments = call_node.child_by_field_name("arguments")
        if function is None or arguments is None:
            return None
        if function.type not in ("identifier", "member_expression"):
            return None
        args = list(arguments.named_children)
        if not args:
            return None
        line = call_node.start_point[0] + 1
        callee = self.callee_name(call_node) or ""
        bare = function.type == "identifier"
        # The client a call is made through: the callee itself for a bare call
        # (`request(url)`), else the receiver's last segment (`Wreck.get`).
        written = callee if bare else (self.callee_receiver(call_node) or "").split(".")[-1]
        client = written.lower()
        # A bare `{name}` is a parameter or a header name, not a URL, for these.
        ambiguous = client in _HTTP_CLIENTS and (
            client in _AMBIGUOUS_CLIENTS or (written != client and written not in _CAPITALISED_CLIENTS)
        )

        def spec(method: str, url_node: Node, client_type: str) -> ClientCallSpec | None:
            url = resolve(url_node)
            if ambiguous and not _url_shaped(url):
                return None
            return ClientCallSpec(method=method, url=url, client_type=client_type, line=line, url_node=url_node)

        if bare and callee == "fetch":
            return spec(self._fetch_method(args), args[0], "fetch")
        if not bare and client == "undici" and callee in _UNDICI_FETCH_METHODS:
            return spec(self._fetch_method(args), args[0], "undici")
        # An options object passed by name reads as the object it holds.
        first_options = self.bound_literal(args[0], _OBJECT_TYPES)
        last_options = self.bound_literal(args[-1], _OBJECT_TYPES)

        if (client, "" if bare else callee) in _METHOD_FIRST_CALLS:
            verb = normalize_method(self._text(args[0]))
            if verb is None or verb == "ALL" or len(args) < 2:
                return None
            return spec(verb, args[1], client)

        if not bare and client in _HTTP_CLIENTS:
            verb = normalize_method(callee)
            if verb is not None and verb != "ALL":
                if first_options is not None:
                    # `request.post({ url, ... })`: the verb is the method's.
                    return self._options_call_spec(first_options, resolve, client, True, verb, line, ambiguous)
                return spec(verb, args[0], client)

        if bare and client in _URL_CALLABLE_CLIENTS and first_options is None:
            return spec(self._fetch_method(args), args[0], client)

        # A member call on a known client is that client's (`axios.request({...})`
        # is axios); any other call is named by its callee (`sendRequest`).
        client_type = client if not bare and client in _HTTP_CLIENTS else callee
        if last_options is None:
            return None
        return self._options_call_spec(
            last_options, resolve, client_type, client in _HTTP_CLIENTS, None, line, ambiguous
        )

    def _options_call_spec(
        self,
        options: Node,
        resolve: Callable[[Node], str],
        client_type: str,
        known_client: bool,
        verb: str | None,
        line: int,
        ambiguous: bool = False,
    ) -> ClientCallSpec | None:
        """A call configured by an options object - ``send({ url, method })``.

        The rule: the object carries a ``url`` / ``uri``, and either the
        call is made through a known client or the object's ``method`` is an HTTP
        verb - a ``url`` alone, passed to an unknown function, is just data. An
        object with a route handler is a route table entry (fastify's
        ``route({ method, url, handler })``), never a call. A relative ``url`` is
        joined onto a ``baseURL``. A call that qualifies only through an
        ``ambiguous`` client name needs a URL-shaped ``url``.
        """
        if options.type != "object" or not client_type:
            return None
        url_node = next(
            (node for key in _OPTIONS_URL_KEYS if (node := self._object_property(options, key, shorthand=True))),
            None,
        )
        if url_node is None:
            return None
        if any(self._object_path(options, key) is not None for key in OBJECT_ROUTE_HANDLER_KEYS):
            return None
        method_node = self._object_property(options, "method")
        declared = normalize_method(self._text(method_node)) if method_node is not None else None
        if declared == "ALL":
            declared = None
        if declared is None and not known_client:
            return None
        url = resolve(url_node)
        base_node = self._object_property(options, "baseURL", shorthand=True)
        if base_node is not None and "://" not in url:
            url = f"{resolve(base_node).rstrip('/')}/{url.lstrip('/')}"
        if declared is None and ambiguous and not _url_shaped(url):
            return None
        return ClientCallSpec(
            method=declared or verb or "GET", url=url, client_type=client_type, line=line, url_node=url_node
        )

    # --- seams: queue coupling --------------------------------------------

    def topic_use_spec(self, call_node: Node, resolve: Callable[[Node], str]) -> TopicSpec | None:
        function = call_node.child_by_field_name("function")
        arguments = call_node.child_by_field_name("arguments")
        if function is None or arguments is None or function.type != "member_expression":
            return None
        method = self._text(function.child_by_field_name("property"))
        binding = _JS_TOPIC_METHODS.get(method)
        if binding is None:
            return None
        direction, key, client, hint = binding
        receiver = (self.callee_receiver(call_node) or "").lower()
        if hint and hint not in receiver:
            return None
        args = list(arguments.named_children)
        if not args or args[0].type != "object":
            return None
        value = self._object_property(args[0], key)
        if value is None:
            return None
        return TopicSpec(
            direction=direction,
            topic=resolve(value),
            client_type=client,
            line=call_node.start_point[0] + 1,
        )

    # --- seams: datasources -----------------------------------------------

    def datasource_spec(self, node: Node, resolve: Callable[[Node], str]) -> DatasourceSpec | None:
        arguments = node.child_by_field_name("arguments")
        args = list(arguments.named_children) if arguments is not None else []
        if not args:
            return None
        line = node.start_point[0] + 1
        if node.type == "new_expression":
            constructor = node.child_by_field_name("constructor")
            name = self._text(constructor).rsplit(".", 1)[-1] if constructor is not None else ""
            engine = _JS_DATASOURCE_CONSTRUCTORS.get(name)
            if engine is None:
                return None
            spec = DatasourceSpec(call=f"new {name}", line=line, engine=engine)
            options = args[0]
            if options.type == "object":
                connection = self._object_property(options, "connectionString")
                if connection is not None:
                    spec.url = resolve(connection)
                else:
                    self._datasource_fields(spec, options, resolve)
            else:
                spec.url = resolve(options)
            # `Pool` is a common name (worker pools, generic-pool): it is pg's only
            # when given something a datasource is addressed by.
            if (spec.url, spec.host, spec.port, spec.database) == (None, None, None, None):
                return None
            return spec

        function = node.child_by_field_name("function")
        if function is None:
            return None
        if self._is_knex(function):
            # knex({client: 'pg', connection: <DSN | {host, port, database}>})
            if args[0].type != "object":
                return None
            client = self._object_property(args[0], "client")
            connection = self._object_property(args[0], "connection")
            if connection is None:
                return None
            spec = DatasourceSpec(
                call="knex", line=line, engine=resolve(client) if client is not None else None
            )
            if connection.type == "object":
                self._datasource_fields(spec, connection, resolve)
            else:
                spec.url = resolve(connection)
            return spec
        if function.type != "member_expression":
            return None
        method = self._text(function.child_by_field_name("property"))
        binding = _JS_DATASOURCE_METHODS.get(method)
        receiver = (self.callee_receiver(node) or "").rsplit(".", 1)[-1]
        if binding is None or receiver not in binding[0]:
            return None
        engine = binding[1] or ("mongodb" if receiver == "mongoose" else "mysql")
        spec = DatasourceSpec(call=f"{receiver}.{method}", line=line, engine=engine)
        if args[0].type == "object":
            self._datasource_fields(spec, args[0], resolve)
        else:
            spec.url = resolve(args[0])
        return spec

    def _is_knex(self, function: Node) -> bool:
        """`knex(...)`, or the `require('knex')(...)` idiom the docs write."""
        if function.type == "identifier":
            return self._text(function) == "knex"
        if function.type == "call_expression":
            inner = function.child_by_field_name("function")
            arguments = function.child_by_field_name("arguments")
            first = next(iter(arguments.named_children), None) if arguments is not None else None
            return (
                inner is not None
                and self._text(inner) == "require"
                and first is not None
                and self.string_literal_value(first) == "knex"
            )
        return False

    def _datasource_fields(
        self, spec: DatasourceSpec, options: Node, resolve: Callable[[Node], str]
    ) -> None:
        for child in options.named_children:
            value: Node | None
            if child.type == "shorthand_property_identifier":
                # `{ host, database }`: the value is the binding of the same name.
                key, value = self._text(child), child
            elif child.type == "pair":
                key_node = child.child_by_field_name("key")
                value = child.child_by_field_name("value")
                key = self._text(key_node).strip("\"'") if key_node is not None else ""
            else:
                continue
            field = _JS_DATASOURCE_FIELDS.get(key)
            if field is not None and value is not None:
                setattr(spec, field, self.datasource_text(value, resolve))

    def _object_property(self, obj: Node, key: str, shorthand: bool = False) -> Node | None:
        """The value under ``key``; with ``shorthand``, ``{ key }`` is its own value."""
        for pair in obj.named_children:
            if shorthand and pair.type == "shorthand_property_identifier" and self._text(pair) == key:
                return pair
            if pair.type != "pair":
                continue
            name = pair.child_by_field_name("key")
            if name is not None and self._text(name).strip("\"'") == key:
                return pair.child_by_field_name("value")
        return None

    def _fetch_method(self, args: list[Node]) -> str:
        """``fetch(url, {method: 'POST'})`` - the verb lives in the options object.

        The object may be passed by name (``fetch(url, opts)``): the
        literal bound to it is read; a name holding no literal leaves ``GET``.
        """
        for written in args[1:]:
            arg = self.bound_literal(written, _OBJECT_TYPES)
            if arg is None:
                continue
            for pair in arg.named_children:
                if pair.type != "pair":
                    continue
                if self._text(pair.child_by_field_name("key")).strip("'\"") != "method":
                    continue
                verb = normalize_method(self._text(pair.child_by_field_name("value")))
                if verb:
                    return verb
        return "GET"

    # --- string-value resolution -----------------------------------------

    def string_literal_value(self, node: Node) -> str | None:
        return self._literal(node) if node.type == "string" else None

    def interpolation_parts(self, node: Node) -> list[object] | None:
        if node.type != "template_string":
            return None
        parts: list[object] = []
        for child in node.children:
            if child.type == "string_fragment":
                parts.append(self._text(child))
            elif child.type == "template_substitution":
                inner = next(iter(child.named_children), None)
                parts.append(inner if inner is not None else self._text(child))
        return parts

    def concat_operands(self, node: Node) -> list[Node] | None:
        if node.type != "binary_expression":
            return None
        operator = node.child_by_field_name("operator")
        if operator is None or self._text(operator) != "+":
            return None
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        return [n for n in (left, right) if n is not None]

    def variable_reference_name(self, node: Node) -> str | None:
        # `{ url }` reads the binding `url`, like the identifier would.
        if node.type in ("identifier", "shorthand_property_identifier"):
            return self._text(node)
        if node.type == "member_expression":
            # `this.baseUrl` / `config.baseUrl` read the property on the right.
            return self._text(node.child_by_field_name("property")) or None
        return None

    # --- seams: hosts read from configuration ------------------------------

    def config_reference(self, node: Node, symbols: SeamSymbols) -> str | None:
        if node.type == "member_expression":
            # `process.env.KEY` / `import.meta.env.KEY`.
            if self._text(node.child_by_field_name("object")) in _ENV_OBJECTS:
                return self._text(node.child_by_field_name("property")) or None
            # `Config.KEY` / `Config.A.B` off the codebase's own config
            # module - the property path after the module name is the key.
            chain = self._property_chain(node)
            if chain is not None and self._is_config_module(chain[0], symbols):
                return ".".join(chain[1])
            return None
        if node.type == "subscript_expression":
            # `process.env["KEY"]`; a computed index is no key.
            if self._text(node.child_by_field_name("object")) in _ENV_OBJECTS:
                index = node.child_by_field_name("index")
                return self._key_argument([index] if index is not None else [])
            return None
        if node.type != "call_expression":
            return None
        # node-config: `config.get("a.b")` - the receiver must be the `config`
        # module itself, since `.get` alone is every map and HTTP client: the
        # name `config`, a name bound by `require('config')`, or a name
        # bound to the codebase's own config module.
        function = node.child_by_field_name("function")
        if (
            function is None
            or function.type != "member_expression"
            or self._text(function.child_by_field_name("property")) != "get"
        ):
            return None
        receiver = function.child_by_field_name("object")
        if self._text(receiver) != "config" and not self._is_config_module(receiver, symbols):
            return None
        arguments = node.child_by_field_name("arguments")
        return self._key_argument(list(arguments.named_children) if arguments is not None else [])

    def _property_chain(self, node: Node) -> tuple[Node, list[str]] | None:
        """``(root, [p1, p2, ...])`` for ``root.p1.p2...``; None for a computed step."""
        properties: list[str] = []
        current: Node | None = node
        while current is not None and current.type == "member_expression":
            prop = current.child_by_field_name("property")
            if prop is None or prop.type != "property_identifier":
                return None
            properties.append(self._text(prop))
            current = current.child_by_field_name("object")
        if current is None or not properties:
            return None
        return current, properties[::-1]

    def _is_config_module(self, node: Node | None, symbols: SeamSymbols) -> bool:
        """Whether ``node`` is a name bound to a configuration module.

        A relative import whose module's last segment is a config module name
        (``../lib/config``, ``./settings.js``), or that is a ``config`` directory's
        ``index`` / ``default``; or the node-config package, ``require('config')``.
        """
        if node is None or node.type != "identifier":
            return False
        name = self._text(node)
        binding = self._bound_import(name, symbols)
        if binding is not None:
            return binding.rsplit(".", 1)[-1] in CONFIG_MODULE_NAMES or f".{binding}".endswith(
                (".config.index", ".config.default")
            )
        bound = symbols.assignments.get(name)
        return bound is not None and len(bound) > 0 and self._require_source(bound[-1]) == "config"

    def inlinable_call(self, node: Node) -> tuple[str, list[Node]] | None:
        if node.type != "call_expression":
            return None
        name = self.callee_name(node)
        arguments = node.child_by_field_name("arguments")
        args = list(arguments.named_children) if arguments is not None else []
        return (name, args) if name else None

    def helper_return(self, node: Node) -> tuple[str, list[str], Node] | None:
        """A named single-``return`` function, including ``const f = x => ...``."""
        name_node: Node | None = None
        callable_node: Node | None = node
        if node.type == "variable_declarator":
            value = node.child_by_field_name("value")
            if value is None or value.type not in _FUNCTION_VALUE_TYPES:
                return None
            name_node, callable_node = node.child_by_field_name("name"), value
        elif node.type == "function_declaration":
            name_node = node.child_by_field_name("name")
        else:
            return None
        if name_node is None or callable_node is None:
            return None

        body = callable_node.child_by_field_name("body")
        if body is None:
            return None
        if body.type != "statement_block":
            returned = body  # concise arrow body: `name => 'http://' + name`
        else:
            statements = [child for child in body.named_children if child.type != "comment"]
            if len(statements) != 1 or statements[0].type != "return_statement":
                return None
            returned = next(iter(statements[0].named_children), None)
        if returned is None:
            return None

        parameters = callable_node.child_by_field_name("parameters")
        params = [
            self._text(param)
            for param in (parameters.named_children if parameters is not None else [])
            if param.type == "identifier"
        ]
        if parameters is None:
            single = callable_node.child_by_field_name("parameter")
            if single is not None:
                params = [self._text(single)]
        return self._text(name_node), params, returned

    @staticmethod
    def _literal(node: Node) -> str:
        """Contents of a JS string node (the grammar keeps the quotes)."""
        return "".join(
            child.text.decode("utf-8", errors="ignore")
            for child in node.children
            if child.type == "string_fragment"
        )


def _url_shaped(url: str) -> bool:
    """Whether a resolved URL has a URL's shape - a path separator or a scheme.

    Every literal part of a template or concatenation is in the resolved text, so
    `` `${base}/orders` `` (``{base}/orders``) passes, while a bare named hole from
    a parameter (``{name}``, ``{app}``) or a header name (``X-Id``) does not.
    """
    return "/" in url


@register_language
class JavaScriptExtractor(_NodeExtractorBase):
    name = "javascript"
    extensions = (".js", ".jsx", ".mjs", ".cjs")

    @classmethod
    def _grammar(cls):
        return tree_sitter_javascript.language()


@register_language
class TypeScriptExtractor(_NodeExtractorBase):
    name = "typescript"
    # The TSX grammar is a superset that parses both .ts and .tsx cleanly.
    extensions = (".ts", ".tsx", ".d.ts")

    @classmethod
    def _grammar(cls):
        return tree_sitter_typescript.language_tsx()

    # --- seams: NestJS controller decorators -----------------------------

    def type_route_prefix(self, class_node: Node) -> str | None:
        """``/orders`` from ``@Controller('orders')``; ``None`` with no string path.

        Written before ``export``, the decorator belongs to the ``export_statement``
        rather than the class, so both are read.
        """
        decorators = self._decorators_of(class_node)
        parent = class_node.parent
        if parent is not None and parent.type == "export_statement":
            decorators += self._decorators_of(parent)
        for decorator in decorators:
            name, args = self._decorator_call(decorator)
            if name != "Controller":
                continue
            if args and args[0].type == "string":
                path = self._literal(args[0]).strip("/")
                return f"/{path}" if path else None
            return None
        return None

    def route_specs(self, func_node: Node) -> list[RouteSpec]:
        """``@Get(':id')`` on a controller method; the method is the handler.

        The grammar places a method's decorators before it as siblings in the
        ``class_body``, not as its children.
        """
        if func_node.type != "method_definition":
            return []
        specs: list[RouteSpec] = []
        for decorator in self._preceding_decorators(func_node):
            name, args = self._decorator_call(decorator)
            method = NEST_MAPPING_METHODS.get(name)
            if method is None:
                continue
            if args and args[0].type != "string":
                continue  # a computed path is not a contract this file states
            specs.append(
                RouteSpec(
                    method=method,
                    path=self._literal(args[0]) if args else "",
                    framework="nestjs",
                    line=decorator.start_point[0] + 1,
                )
            )
        return specs

    @staticmethod
    def _decorators_of(node: Node) -> list[Node]:
        return [child for child in node.children if child.type == "decorator"]

    @staticmethod
    def _preceding_decorators(node: Node) -> list[Node]:
        """The run of decorators directly before ``node``, comments skipped."""
        decorators: list[Node] = []
        sibling = node.prev_sibling
        while sibling is not None and sibling.type in ("decorator", "comment"):
            if sibling.type == "decorator":
                decorators.append(sibling)
            sibling = sibling.prev_sibling
        return decorators[::-1]

    def _decorator_call(self, decorator: Node) -> tuple[str, list[Node]]:
        """``('Get', [args])`` for ``@Get(...)``, ``('Get', [])`` for bare ``@Get``."""
        expression = next(iter(decorator.named_children), None)
        if expression is None:
            return "", []
        if expression.type == "identifier":
            return self._text(expression), []
        if expression.type != "call_expression":
            return "", []
        function = expression.child_by_field_name("function")
        if function is None or function.type != "identifier":
            return "", []
        arguments = expression.child_by_field_name("arguments")
        return self._text(function), list(arguments.named_children) if arguments is not None else []
