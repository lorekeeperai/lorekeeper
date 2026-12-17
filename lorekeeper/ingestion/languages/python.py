"""
Python language extractor (Tree-sitter).

Seam reading covers Flask/FastAPI decorators, Django ``path()``
registrations and ``requests``/``httpx`` client calls, plus aiohttp, Sanic,
Starlette, Tornado and Django REST framework routes, Blueprint prefixes, and
import-aware naming of a handler passed as an argument. The decorator vocabulary is
an allow-list of HTTP verbs (``seams.PY_ROUTE_DECORATORS``) rather than "any
``@app.X``", because ``@app.middleware("http")`` and ``@app.on_event("startup")``
are lifecycle hooks - they register no addressable endpoint and must not become
routes.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from types import MappingProxyType

import tree_sitter_python
from tree_sitter import Node

from lorekeeper.ingestion.languages.base import LanguageExtractor, SeamSymbols, register_language
from lorekeeper.ingestion.languages.seams import (
    CONFIG_MODULE_NAMES,
    DatasourceSpec,
    TopicSpec,
    PY_ROUTE_DECORATORS,
    ClientCallSpec,
    RouteSpec,
    join_route_path,
    normalize_method,
)

#: boto3 client methods that publish to or consume from a topic or queue:
#: method -> (direction, the keyword carrying the identity, client).
_BOTO3_TOPIC_METHODS = {
    "publish": ("EMITS", "TopicArn", "sns"),
    "send_message": ("EMITS", "QueueUrl", "sqs"),
    "send_message_batch": ("EMITS", "QueueUrl", "sqs"),
    "receive_message": ("SUBSCRIBES", "QueueUrl", "sqs"),
}

#: Driver calls that open a datasource -> (the engine the library
#: implies, what its first positional argument is - a whole DSN or the host - the
#: keywords a DSN is passed in, the keywords for each field). Matched on the callee
#: with its module (`psycopg2.connect`), or bare where the name is unambiguous
#: (`create_engine`, `MongoClient`): a bare `connect` is anything's. Positional
#: arguments after the first are never read - pymysql's are the user and password.
_PY_DATASOURCE_CALLS: dict[
    str, tuple[str | None, str, tuple[str, ...], dict[str, tuple[str, ...]]]
] = {
    "create_engine": (None, "dsn", ("url",), {}),
    "create_async_engine": (None, "dsn", ("url",), {}),
    "psycopg2.connect": (
        "postgresql",
        "dsn",
        ("dsn",),
        {
            "host": ("host",),
            "port": ("port",),
            "database": ("dbname", "database"),
        },
    ),
    "psycopg.connect": (
        "postgresql",
        "dsn",
        ("conninfo",),
        {
            "host": ("host",),
            "port": ("port",),
            "database": ("dbname", "database"),
        },
    ),
    "pymysql.connect": (
        "mysql",
        "host",
        (),
        {
            "host": ("host",),
            "port": ("port",),
            "database": ("database", "db"),
        },
    ),
    # A MongoClient's `host` may be a hostname or a whole `mongodb://` URI.
    "MongoClient": ("mongodb", "host", (), {"host": ("host",), "port": ("port",)}),
    "AsyncIOMotorClient": ("mongodb", "host", (), {"host": ("host",), "port": ("port",)}),
}

#: The datasource calls matched by their bare name, module or not.
_PY_BARE_DATASOURCE_CALLS = frozenset(
    {"create_engine", "create_async_engine", "MongoClient", "AsyncIOMotorClient"}
)

#: HTTP client modules whose verb attributes are outbound calls, including
#: the standard library's ``urllib.request`` (``urlopen``) and ``http.client``
#: (a connection's ``request(verb, path)``), whose shapes are read separately.
_HTTP_MODULES = frozenset({"requests", "httpx", "aiohttp", "urllib.request", "http.client"})
#: Modules whose ``request(method, url)`` takes the verb as data.
_VERB_ARGUMENT_MODULES = frozenset({"requests", "httpx"})
#: ``http.client`` connection classes -> the scheme they speak.
_HTTP_CONNECTIONS = {"HTTPConnection": "http", "HTTPSConnection": "https"}
#: Option-dict keys carrying a client call's URL, in order.
_OPTIONS_URL_KEYS = ("url", "uri")
#: Django URL-conf registration functions; the view is the second argument.
_DJANGO_REGISTRARS = frozenset({"path", "re_path", "url"})
#: Server frameworks a file's imports can name, in the order a decorator
#: route's label prefers them (a FastAPI app imports starlette pieces too).
_DECORATOR_FRAMEWORKS = ("sanic", "aiohttp", "fastapi", "flask", "starlette")
#: aiohttp ``router.add_<verb>(path, handler)`` registrars -> the verb.
_AIOHTTP_ADD_VERBS = {
    "add_get": "GET",
    "add_post": "POST",
    "add_put": "PUT",
    "add_patch": "PATCH",
    "add_delete": "DELETE",
    "add_head": "HEAD",
    "add_options": "OPTIONS",
}
#: aiohttp ``web.<verb>(path, handler)`` route definitions.
_AIOHTTP_WEB_VERBS = frozenset({"get", "post", "put", "patch", "delete", "head", "options"})
#: Calls whose list argument is a Tornado handler table of ``(pattern, Handler)``.
_TORNADO_TABLE_CALLS = frozenset({"Application", "add_handlers"})
#: Tornado's single-route constructors, ``url(pattern, Handler)``.
_TORNADO_URL_CALLS = frozenset({"url", "URLSpec"})
#: DRF router types; a name bound to one registers ViewSets.
_DRF_ROUTER_TYPES = frozenset({"DefaultRouter", "SimpleRouter"})
#: A handler expression that is a plain dotted name (no call, no subscript).
_DOTTED_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")
#: A named regex group's opening, ``(?P<name>``.
_NAMED_GROUP = re.compile(r"\?P<(\w+)>")
#: Base-list entries that name a supertype. An allow-list, so `metaclass=ABCMeta`
#: (a keyword argument) and `*bases` (a splat) can never become supertypes.
_SUPERTYPE_NODES = frozenset({"identifier", "attribute", "subscript"})

#: Receivers whose subscript or ``.get(...)`` reads the process environment.
#: The bare ``environ`` qualifies only where ``from os import environ`` makes
#: it the environment; any other ``environ`` is somebody's dict.
_OS_ENVIRON = "os.environ"
#: Django's settings object, imported or spelled in full; an attribute is a key.
_SETTINGS_OBJECTS = frozenset({"settings", "django.conf.settings"})
#: Bare calls whose first argument is a key: python-decouple's ``config`` and
#: django-environ's ``env``.
_KEY_CALLS = frozenset({"config", "env"})


#: The literal an options argument is.
_DICT_TYPES = frozenset({"dictionary"})


@register_language
class PythonExtractor(LanguageExtractor):
    name = "python"
    extensions = (".py",)
    class_node_types = frozenset({"class_definition"})
    function_node_types = frozenset({"function_definition"})
    call_node_types = frozenset({"call"})
    #: Unnamed functions scope their own locals (see the base walk).
    anonymous_function_node_types = frozenset({"lambda"})
    assignment_node_types = frozenset({"assignment"})
    datasource_node_types = frozenset({"call"})
    number_node_types = frozenset({"integer"})
    # A Tornado handler-table entry is a ``(pattern, Handler)`` tuple.
    route_table_node_types = frozenset({"tuple"})

    # Per-file state, reset in _file_symbols (the walk is per file and
    # single-threaded, like ``_import_context``).
    #: File-scope name -> the qualified name its import binds it to.
    _import_bindings: Mapping[str, str] = MappingProxyType({})
    #: The decorator-route framework the file's imports name, if any.
    _framework_hint: str | None = None
    #: Whether the file imports tornado (so a bare ``url(...)`` is Tornado's).
    _imports_tornado: bool = False
    #: File-scope Blueprint name -> its ``url_prefix``.
    _blueprint_prefixes: Mapping[str, str] = MappingProxyType({})
    #: File-scope names bound to a DRF router.
    _drf_routers: frozenset[str] = frozenset()
    #: ViewSet class name -> each prefix a router in the file registers it under.
    _viewset_prefixes: Mapping[str, tuple[str, ...]] = MappingProxyType({})

    @classmethod
    def _grammar(cls):
        return tree_sitter_python.language()

    # The module is the file, and the file is what imports.
    module_is_file_scoped = True
    imports_owned_by_module = True

    def imported_symbols(self, root: Node) -> list[str]:
        """Each import, as the qualified name it names.

        ``import a.b`` and ``import a.c as d`` name modules; ``from a.b import C``
        names ``a.b.C`` per imported name; a relative ``from ..x import Y`` is
        resolved against the file's own package, one level up per extra dot, so
        the name is the one the target module's components carry. ``from a import
        *`` is dropped: it names a module's whole exposure, and expanding it would
        claim the provider's entire surface on one consumer's behalf.
        """
        _, prefix = self._import_context
        package = prefix.rsplit(".", 1)[0] if "." in prefix else ""
        symbols: list[str] = []
        for node in root.children:
            if node.type == "import_statement":
                for child in node.named_children:
                    target = (
                        child.child_by_field_name("name")
                        if child.type == "aliased_import"
                        else child
                    )
                    if target is not None and target.type == "dotted_name":
                        symbols.append(self._text(target))
            elif node.type == "import_from_statement":
                module_node = node.child_by_field_name("module_name")
                if module_node is None:
                    continue
                base = self._import_base(module_node, package)
                if base is None:
                    continue
                # Node objects are fresh per accessor, so identity cannot tell the
                # module clause from the names; the span can.
                names = [
                    child
                    for child in node.named_children
                    if (child.start_byte, child.end_byte)
                    != (module_node.start_byte, module_node.end_byte)
                ]
                if any(child.type == "wildcard_import" for child in names):
                    continue
                for child in names:
                    target = (
                        child.child_by_field_name("name")
                        if child.type == "aliased_import"
                        else child
                    )
                    if target is not None and target.type == "dotted_name":
                        symbols.append(
                            f"{base}.{self._text(target)}" if base else self._text(target)
                        )
        return list(dict.fromkeys(symbols))

    def _import_base(self, module_node: Node, package: str) -> str | None:
        """The absolute module a ``from X import`` clause names, or None past the top."""
        if module_node.type == "dotted_name":
            return self._text(module_node)
        if module_node.type != "relative_import":
            return None
        dots = 0
        tail = ""
        for child in module_node.children:
            if child.type == "import_prefix":
                dots = len(self._text(child))
            elif child.type == "dotted_name":
                tail = self._text(child)
        segments = package.split(".") if package else []
        if dots - 1 > len(segments):
            return None  # climbs out of the repository: nothing to name
        base = ".".join(segments[: len(segments) - (dots - 1)]) if dots > 1 else package
        return ".".join(part for part in (base, tail) if part)

    def module_prefix(self, file_path: str, root: Node) -> str:
        # Python has no package declaration; the module is the file path.
        stem = file_path.removesuffix(".py")
        return stem.replace("\\", "/").strip("/").replace("/", ".")

    # --- per-file state for route reading --------------------------------

    def _file_symbols(self, root: Node) -> SeamSymbols:
        # Kept out of ``SeamSymbols.assignments``: an import or a Blueprint is not
        # a value the URL resolver should ever read.
        self._import_bindings, roots = self._file_imports(root)
        self._framework_hint = next((f for f in _DECORATOR_FRAMEWORKS if f in roots), None)
        self._imports_tornado = "tornado" in roots
        blueprints: dict[str, str] = {}
        routers: set[str] = set()
        for name, call in self._file_scope_calls(root):
            callee = self.callee_name(call)
            if callee == "Blueprint":
                url_prefix = self._keyword_args(call).get("url_prefix")
                value = self.string_literal_value(url_prefix) if url_prefix is not None else None
                if value is not None:
                    blueprints[name] = value
            elif callee in _DRF_ROUTER_TYPES:
                routers.add(name)
        self._blueprint_prefixes = MappingProxyType(blueprints)
        self._drf_routers = frozenset(routers)
        viewsets: dict[str, tuple[str, ...]] = {}
        for node in self._iter_in_order(root):
            registration = self._drf_registration(node) if node.type == "call" else None
            if registration is not None and registration[1].type == "identifier":
                viewset = self._text(registration[1])
                viewsets[viewset] = viewsets.get(viewset, ()) + (registration[0],)
        self._viewset_prefixes = MappingProxyType(viewsets)
        return super()._file_symbols(root)

    def _file_imports(self, root: Node) -> tuple[Mapping[str, str], frozenset[str]]:
        """Each file-scope name an import binds -> the qualified name it stands for,
        and the top-level packages the file imports from.

        ``import a.b`` binds ``a``; ``import a.b as c`` binds ``c`` to ``a.b``;
        ``from x import y as z`` binds ``z`` to ``x.y``, a relative ``x`` resolved as
        ``imported_symbols`` resolves it. A relative import names no package.
        """
        _, prefix = self._import_context
        package = prefix.rsplit(".", 1)[0] if "." in prefix else ""
        bindings: dict[str, str] = {}
        roots: set[str] = set()
        for node in root.children:
            if node.type == "import_statement":
                for child in node.named_children:
                    if child.type == "aliased_import":
                        target = child.child_by_field_name("name")
                        alias = child.child_by_field_name("alias")
                        if target is not None and alias is not None:
                            bindings[self._text(alias)] = self._text(target)
                            roots.add(self._text(target).split(".")[0])
                    elif child.type == "dotted_name":
                        head = self._text(child).split(".")[0]
                        bindings[head] = head
                        roots.add(head)
            elif node.type == "import_from_statement":
                module_node = node.child_by_field_name("module_name")
                if module_node is None:
                    continue
                if module_node.type == "dotted_name":
                    roots.add(self._text(module_node).split(".")[0])
                base = self._import_base(module_node, package)
                if base is None:
                    continue
                for child in node.children_by_field_name("name"):
                    if child.type == "aliased_import":
                        target = child.child_by_field_name("name")
                        local = child.child_by_field_name("alias")
                    else:
                        target = local = child
                    if target is None or local is None:
                        continue
                    name = self._text(target)
                    bindings[self._text(local)] = f"{base}.{name}" if base else name
        return MappingProxyType(bindings), frozenset(roots)

    def _file_scope_calls(self, root: Node) -> list[tuple[str, Node]]:
        """``name = Callee(...)`` statements at file scope, as (name, call)."""
        calls: list[tuple[str, Node]] = []
        for statement in root.children:
            if statement.type != "expression_statement":
                continue
            for assignment in statement.named_children:
                if assignment.type != "assignment":
                    continue
                left = assignment.child_by_field_name("left")
                right = assignment.child_by_field_name("right")
                if (
                    left is not None
                    and left.type == "identifier"
                    and right is not None
                    and right.type == "call"
                ):
                    calls.append((self._text(left), right))
        return calls

    def handler_qualified_symbol(self, node: Node, symbols: SeamSymbols) -> str | None:
        """A handler argument named after where it lives.

        An imported name is its import's qualified name, and ``m.f`` off an
        imported ``m`` is ``<m>.f``. Any other bare name is module-level: a route
        table names module functions or classes even when ``make_app()`` builds
        it. A dotted name off something not imported is ``None``, today's
        scope-qualified fallback.
        """
        text = self._text(node)
        if node.type == "identifier":
            binding = self._import_bindings.get(text)
            if binding is not None:
                return binding
            _, prefix = self._import_context
            return f"{prefix}.{text}" if prefix else text
        if node.type != "attribute" or not _DOTTED_NAME.fullmatch(text):
            return None
        head, _, rest = text.partition(".")
        binding = self._import_bindings.get(head)
        return f"{binding}.{rest}" if binding is not None else None

    # --- argument helpers ------------------------------------------------

    @staticmethod
    def _positional_args(call_node: Node) -> list[Node]:
        arguments = call_node.child_by_field_name("arguments")
        return [
            a
            for a in (arguments.named_children if arguments is not None else [])
            # `**options` is keywords, not a positional argument.
            if a.type not in ("keyword_argument", "comment", "dictionary_splat")
        ]

    def _keyword_args(self, call_node: Node) -> dict[str, Node]:
        """``name -> value`` of a call's keywords, ``**{...}`` / ``**options`` included.

        A splatted dict literal - inline, or the one bound to the name
        splatted (`bound_literal`) - contributes its string keys; a keyword written
        out at the call wins over a splatted one of the same name.
        """
        arguments = call_node.child_by_field_name("arguments")
        keywords: dict[str, Node] = {}
        splatted: dict[str, Node] = {}
        for arg in arguments.named_children if arguments is not None else []:
            value = arg.child_by_field_name("value")
            if arg.type == "keyword_argument" and value is not None:
                keywords[self._text(arg.child_by_field_name("name"))] = value
            elif arg.type == "dictionary_splat" and arg.named_child_count == 1:
                inner = arg.named_children[0]
                dictionary = self.bound_literal(inner, _DICT_TYPES) if inner is not None else None
                for pair in dictionary.named_children if dictionary is not None else []:
                    key = pair.child_by_field_name("key") if pair.type == "pair" else None
                    name = self.string_literal_value(key) if key is not None else None
                    pair_value = pair.child_by_field_name("value")
                    if name and pair_value is not None:
                        splatted.setdefault(name, pair_value)
        return {**splatted, **keywords}

    def _methods_keyword(self, args: list[Node]) -> list[str]:
        """The verbs a ``methods=[...]`` keyword among ``args`` lists, or ``[]``."""
        for arg in args:
            if arg.type != "keyword_argument":
                continue
            if self._text(arg.child_by_field_name("name")) != "methods":
                continue
            value = arg.child_by_field_name("value")
            if value is None:
                continue
            methods = [
                normalize_method(self._literal(item))
                for item in value.named_children
                if item.type == "string"
            ]
            found = [m for m in methods if m]
            if found:
                return found
        return []

    def _call_methods(self, call_node: Node) -> list[str]:
        """A registration call's ``methods=[...]``, ``GET`` when it lists none."""
        arguments = call_node.child_by_field_name("arguments")
        args = list(arguments.named_children) if arguments is not None else []
        return self._methods_keyword(args) or ["GET"]

    # --- seams: Flask / FastAPI / Sanic / aiohttp decorators, DRF actions --

    def route_specs(self, func_node: Node) -> list[RouteSpec]:
        parent = func_node.parent
        if parent is None or parent.type != "decorated_definition":
            return []
        specs: list[RouteSpec] = []
        for decorator in parent.children:
            if decorator.type != "decorator":
                continue
            call = next(
                (child for child in decorator.named_children if child.type == "call"),
                None,
            )
            if call is None:
                continue
            line = decorator.start_point[0] + 1
            if self.callee_name(call) == "action":
                specs.extend(self._drf_action_specs(func_node, call, line))
                continue
            attribute = call.child_by_field_name("function")
            if attribute is None or attribute.type != "attribute":
                continue
            verb = self._text(attribute.child_by_field_name("attribute"))
            if verb not in PY_ROUTE_DECORATORS:
                continue
            arguments = call.child_by_field_name("arguments")
            args = list(arguments.named_children) if arguments is not None else []
            path = next((self._literal(a) for a in args if a.type == "string"), None)
            if path is None:
                continue
            # A Blueprint's url_prefix is the prefix of every route on it.
            prefix = self._blueprint_prefixes.get(
                self._text(attribute.child_by_field_name("object"))
            )
            if prefix is not None:
                path = join_route_path(prefix, path)
            framework = self._framework_hint or ("flask" if verb == "route" else "fastapi")
            for method in self._decorator_methods(verb, args):
                specs.append(RouteSpec(method=method, path=path, framework=framework, line=line))
        return specs

    def _decorator_methods(self, verb: str, args: list[Node]) -> list[str]:
        """Verbs a decorator declares: its own, or Flask's ``methods=[...]``."""
        if verb != "route":
            return [verb.upper()]
        return self._methods_keyword(args) or ["GET"]

    def _drf_action_specs(self, func_node: Node, call: Node, line: int) -> list[RouteSpec]:
        """``@action`` on a ViewSet method: a route under each prefix the ViewSet is
        registered at in this file, and none when it is registered nowhere here."""
        block = func_node.parent.parent if func_node.parent is not None else None
        owner = block.parent if block is not None else None
        if owner is None or owner.type != "class_definition":
            return []
        prefixes = self._viewset_prefixes.get(self._text(owner.child_by_field_name("name")), ())
        keywords = self._keyword_args(call)
        detail = keywords.get("detail")
        url_path = keywords.get("url_path")
        segment = (
            self.string_literal_value(url_path) if url_path is not None else None
        ) or self._text(func_node.child_by_field_name("name"))
        specs: list[RouteSpec] = []
        for prefix in prefixes:
            base = join_route_path(prefix, "{pk}") if self._text(detail) == "True" else prefix
            for method in self._call_methods(call):
                specs.append(
                    RouteSpec(
                        method=method,
                        path=join_route_path(base, segment),
                        framework="drf",
                        line=line,
                    )
                )
        return specs

    # --- seams: registration calls ----------------------------------------

    def registered_route_specs(self, call_node: Node) -> list[RouteSpec]:
        function = call_node.child_by_field_name("function")
        if function is None:
            return []
        readers = (
            self._django_routes,
            self._tornado_url_routes,
            self._aiohttp_routes,
            self._sanic_routes,
            self._starlette_routes,
            self._drf_routes,
        )
        for reader in readers:
            specs = reader(call_node, function)
            if specs:
                return specs
        return []

    def _django_routes(self, call_node: Node, function: Node) -> list[RouteSpec]:
        """Django URL conf: ``path('users/', view)``; ``url`` is Tornado's in a
        file importing tornado."""
        if function.type != "identifier":
            return []
        name = self._text(function)
        if name not in _DJANGO_REGISTRARS or (name == "url" and self._imports_tornado):
            return []
        args = self._positional_args(call_node)
        if len(args) < 2 or args[0].type != "string":
            return []
        return [
            RouteSpec(
                # Django dispatches on the view, not the verb, so any verb may hit.
                method="ALL",
                path=self._literal(args[0]),
                framework="django",
                line=call_node.start_point[0] + 1,
                handler_node=args[1],
            )
        ]

    def _tornado_url_routes(self, call_node: Node, function: Node) -> list[RouteSpec]:
        """Tornado ``url(r"/x", Handler)`` / ``URLSpec(...)``."""
        if not self._imports_tornado or self.callee_name(call_node) not in _TORNADO_URL_CALLS:
            return []
        args = self._positional_args(call_node)
        if len(args) < 2:
            return []
        return self._tornado_route(args[0], args[1], call_node.start_point[0] + 1)

    def _tornado_route(self, pattern: Node, handler: Node, line: int) -> list[RouteSpec]:
        if handler.type not in ("identifier", "attribute"):
            return []
        value = self.string_literal_value(pattern)
        if value is None:
            return []
        return [
            RouteSpec(
                # A RequestHandler dispatches on its own verb methods: any verb may hit.
                method="ALL",
                path=_regex_route_path(value),
                framework="tornado",
                line=line,
                handler_node=handler,
            )
        ]

    def _aiohttp_routes(self, call_node: Node, function: Node) -> list[RouteSpec]:
        """``router.add_get('/x', h)``, ``router.add_route('GET', '/x', h)`` and
        ``web.get('/x', h)``."""
        if function.type != "attribute":
            return []
        name = self._text(function.child_by_field_name("attribute"))
        receiver = self._text(function.child_by_field_name("object")).split(".")[-1]
        args = self._positional_args(call_node)
        line = call_node.start_point[0] + 1
        method: str | None = None
        if receiver == "router" and name in _AIOHTTP_ADD_VERBS and len(args) >= 2:
            method, path, handler = _AIOHTTP_ADD_VERBS[name], args[0], args[1]
        elif receiver == "router" and name == "add_route" and len(args) >= 3:
            verb = self.string_literal_value(args[0])
            method = "ALL" if verb == "*" else normalize_method(verb or "")
            path, handler = args[1], args[2]
        elif receiver == "web" and name in _AIOHTTP_WEB_VERBS and len(args) >= 2:
            method, path, handler = name.upper(), args[0], args[1]
        if method is None:
            return []
        value = self.string_literal_value(path)
        if value is None:
            return []
        return [
            RouteSpec(
                method=method, path=value, framework="aiohttp", line=line, handler_node=handler
            )
        ]

    def _sanic_routes(self, call_node: Node, function: Node) -> list[RouteSpec]:
        """Sanic ``app.add_route(handler, '/x', methods=[...])``: the handler first.

        A ``router`` receiver is aiohttp's ``add_route(verb, path, handler)``, which
        the aiohttp reader owns - a verb it cannot read (``hdrs.METH_GET``) must not
        land here as a handler.
        """
        if function.type != "attribute":
            return []
        if self._text(function.child_by_field_name("attribute")) != "add_route":
            return []
        if self._text(function.child_by_field_name("object")).split(".")[-1] == "router":
            return []
        args = self._positional_args(call_node)
        if len(args) < 2 or args[0].type == "string":
            return []
        path = self.string_literal_value(args[1])
        if path is None:
            return []
        line = call_node.start_point[0] + 1
        return [
            RouteSpec(method=m, path=path, framework="sanic", line=line, handler_node=args[0])
            for m in self._call_methods(call_node)
        ]

    def _starlette_routes(self, call_node: Node, function: Node) -> list[RouteSpec]:
        """Starlette ``Route('/x', endpoint, methods=[...])``; a ``WebSocketRoute``
        is not an HTTP route."""
        callee = self._text(function)
        if callee != "Route" and not callee.endswith("routing.Route"):
            return []
        args = self._positional_args(call_node)
        path = self.string_literal_value(args[0]) if args else None
        endpoint = args[1] if len(args) >= 2 else self._keyword_args(call_node).get("endpoint")
        if path is None or endpoint is None:
            return []
        line = call_node.start_point[0] + 1
        return [
            RouteSpec(method=m, path=path, framework="starlette", line=line, handler_node=endpoint)
            for m in self._call_methods(call_node)
        ]

    def _drf_routes(self, call_node: Node, function: Node) -> list[RouteSpec]:
        """DRF ``router.register(r'orders', OrderViewSet)``: the list and the detail
        route, both dispatched by the ViewSet on any verb."""
        registration = self._drf_registration(call_node)
        if registration is None:
            return []
        prefix, viewset = registration
        line = call_node.start_point[0] + 1
        return [
            RouteSpec(method="ALL", path=path, framework="drf", line=line, handler_node=viewset)
            for path in (prefix, join_route_path(prefix, "{pk}"))
        ]

    def _drf_registration(self, call_node: Node) -> tuple[str, Node] | None:
        """(prefix, ViewSet node) of a DRF ``register`` call, or ``None``.

        The receiver is a router: named ``router``, or bound at file scope to a
        ``DefaultRouter()`` / ``SimpleRouter()``. The prefix is a regex fragment;
        its anchors are not part of the path.
        """
        function = call_node.child_by_field_name("function")
        if function is None or function.type != "attribute":
            return None
        if self._text(function.child_by_field_name("attribute")) != "register":
            return None
        receiver = self._text(function.child_by_field_name("object"))
        if receiver != "router" and receiver not in self._drf_routers:
            return None
        args = self._positional_args(call_node)
        prefix = self.string_literal_value(args[0]) if args else None
        if prefix is None or len(args) < 2:
            return None
        return prefix.removeprefix("^").removesuffix("$"), args[1]

    # --- seams: Tornado handler tables, Starlette mounts -------------------

    def route_table_specs(self, node: Node) -> list[RouteSpec]:
        """A ``(pattern, Handler)`` tuple in a list passed to ``Application(...)`` or
        ``add_handlers(...)``; the same tuple in any other list is just data."""
        if node.type != "tuple":
            return []
        elements = [c for c in node.named_children if c.type != "comment"]
        if len(elements) < 2 or elements[0].type != "string":
            return []
        if not self._in_tornado_table(node):
            return []
        return self._tornado_route(elements[0], elements[1], node.start_point[0] + 1)

    def _in_tornado_table(self, node: Node) -> bool:
        table = node.parent
        if table is None or table.type != "list":
            return False
        holder = table.parent
        if holder is not None and holder.type == "keyword_argument":
            # Application(handlers=[...]); any other keyword's list is not a table.
            if self._text(holder.child_by_field_name("name")) != "handlers":
                return False
            holder = holder.parent
        call = holder.parent if holder is not None and holder.type == "argument_list" else None
        return call is not None and call.type == "call" and (
            self.callee_name(call) in _TORNADO_TABLE_CALLS
        )

    def call_route_prefix(self, call_node: Node) -> str | None:
        """Starlette ``Mount('/p', routes=[...])`` mounts its routes under ``/p``."""
        if self.callee_name(call_node) != "Mount":
            return None
        args = self._positional_args(call_node)
        return self.string_literal_value(args[0]) if args else None

    # --- seams: requests / httpx client calls ---------------------------

    def client_call_spec(
        self, call_node: Node, resolve: Callable[[Node], str]
    ) -> ClientCallSpec | None:
        function = call_node.child_by_field_name("function")
        if function is None or function.type not in ("attribute", "identifier"):
            return None
        line = call_node.start_point[0] + 1
        callee = self.callee_name(call_node) or ""
        receiver = self.callee_receiver(call_node) or ""
        module = receiver if receiver in _HTTP_MODULES else receiver.split(".")[-1]
        args = self._positional_args(call_node)
        keywords = self._keyword_args(call_node)

        if callee == "urlopen" and (not receiver or module in ("urllib.request", "request")):
            return self._urlopen_spec(call_node, args, keywords, resolve, line)
        if callee == "request" and function.type == "attribute":
            connection = self._bound_call(receiver, call_node)
            if connection is not None and self.callee_name(connection) in _HTTP_CONNECTIONS:
                return self._connection_request_spec(connection, args, keywords, resolve, line)
        if function.type == "attribute" and module in _HTTP_MODULES:
            if callee == "request" and module in _VERB_ARGUMENT_MODULES:
                # `requests.request('POST', url)` / `requests.request(method=..., url=...)`.
                method_node = args[0] if args else keywords.get("method")
                url_node = args[1] if len(args) > 1 else keywords.get("url")
                verb = normalize_method(self._text(method_node)) if method_node is not None else None
                if verb is None or verb == "ALL" or url_node is None:
                    return None
                return ClientCallSpec(
                    method=verb, url=resolve(url_node), client_type=module, line=line, url_node=url_node
                )
            verb = normalize_method(callee)
            if verb is not None and verb != "ALL" and args:
                return ClientCallSpec(
                    method=verb, url=resolve(args[0]), client_type=module, line=line, url_node=args[0]
                )
        known = (module if function.type == "attribute" else callee) in _HTTP_MODULES
        # A member call on a known module is that module's; any other, its callee's.
        client_type = module if function.type == "attribute" and known else callee
        return self._options_dict_spec(args, client_type, known, resolve, line)

    def _urlopen_spec(
        self,
        call_node: Node,
        args: list[Node],
        keywords: dict[str, Node],
        resolve: Callable[[Node], str],
        line: int,
    ) -> ClientCallSpec | None:
        """``urlopen(url)`` is a GET; ``urlopen(req)`` reads ``req``'s ``Request``."""
        target = args[0] if args else keywords.get("url")
        if target is None:
            return None
        request = target if target.type == "call" else None
        if target.type == "identifier":
            request = self._bound_call(self._text(target), call_node)
        if request is not None and self.callee_name(request) == "Request":
            request_args = self._positional_args(request)
            request_keywords = self._keyword_args(request)
            url_node = request_args[0] if request_args else request_keywords.get("url")
            if url_node is None:
                return None
            method_node = request_keywords.get("method")
            verb = normalize_method(self._text(method_node)) if method_node is not None else None
            return ClientCallSpec(
                method=verb if verb and verb != "ALL" else "GET",
                url=resolve(url_node),
                client_type="urllib",
                line=line,
                url_node=url_node,
            )
        return ClientCallSpec(method="GET", url=resolve(target), client_type="urllib", line=line, url_node=target)

    def _connection_request_spec(
        self,
        connection: Node,
        args: list[Node],
        keywords: dict[str, Node],
        resolve: Callable[[Node], str],
        line: int,
    ) -> ClientCallSpec | None:
        """``conn.request('GET', path)`` on ``conn = http.client.HTTPConnection(host[, port])``."""
        method_node = args[0] if args else keywords.get("method")
        path_node = args[1] if len(args) > 1 else keywords.get("url")
        connection_args = self._positional_args(connection)
        connection_keywords = self._keyword_args(connection)
        host_node = connection_args[0] if connection_args else connection_keywords.get("host")
        port_node = connection_args[1] if len(connection_args) > 1 else connection_keywords.get("port")
        verb = normalize_method(self._text(method_node)) if method_node is not None else None
        if verb is None or verb == "ALL" or path_node is None or host_node is None:
            return None
        scheme = _HTTP_CONNECTIONS[self.callee_name(connection) or ""]
        host = resolve(host_node)
        port = ""
        if port_node is not None:
            port = ":" + (self._text(port_node) if port_node.type == "integer" else resolve(port_node))
        return ClientCallSpec(
            method=verb,
            url=f"{scheme}://{host}{port}{resolve(path_node)}",
            client_type="http.client",
            line=line,
            url_node=host_node,
        )

    def _bound_call(self, name: str, use: Node) -> Node | None:
        """The call last bound to ``name`` before ``use``, in its function or at file scope."""
        if not name.isidentifier():
            return None
        scope: Node | None = use.parent
        while scope is not None and scope.type not in self.function_node_types:
            scope = scope.parent
        root = use
        while root.parent is not None:
            root = root.parent
        for container, skip in ((scope, True), (root, True)):
            if container is None:
                continue
            found: Node | None = None
            for node in self._iter_in_order(container, skip_function_bodies=skip):
                if node.start_byte >= use.start_byte:
                    break
                if node.type != "assignment":
                    continue
                left = node.child_by_field_name("left")
                right = node.child_by_field_name("right")
                if left is not None and left.type == "identifier" and self._text(left) == name:
                    found = right if right is not None and right.type == "call" else None
            if found is not None:
                return found
        return None

    def _options_dict_spec(
        self,
        args: list[Node],
        client_type: str,
        known_client: bool,
        resolve: Callable[[Node], str],
        line: int,
    ) -> ClientCallSpec | None:
        """``send_request({'url': ..., 'method': 'POST'})`` - the options rule.

        The last positional argument is a dict literal with a ``url`` / ``uri``
        key; the call is a client call when it is made through a known client
        module or the dict's ``method`` is an HTTP verb.
        """
        if not args or not client_type:
            return None
        # The dict may be passed by name - the literal bound to it is read.
        options = self.bound_literal(args[-1], _DICT_TYPES)
        if options is None:
            return None
        url_node = next((node for key in _OPTIONS_URL_KEYS if (node := self._dict_value(options, key))), None)
        if url_node is None:
            return None
        method_node = self._dict_value(options, "method")
        verb = normalize_method(self._text(method_node)) if method_node is not None else None
        if verb == "ALL":
            verb = None
        if verb is None and not known_client:
            return None
        url = resolve(url_node)
        base_node = self._dict_value(options, "baseURL")
        if base_node is not None and "://" not in url:
            url = f"{resolve(base_node).rstrip('/')}/{url.lstrip('/')}"
        return ClientCallSpec(method=verb or "GET", url=url, client_type=client_type, line=line, url_node=url_node)

    def _dict_value(self, dictionary: Node, key: str) -> Node | None:
        """The value under the literal string ``key`` of a dict literal."""
        for pair in dictionary.named_children:
            if pair.type != "pair":
                continue
            name = pair.child_by_field_name("key")
            if name is not None and self.string_literal_value(name) == key:
                return pair.child_by_field_name("value")
        return None

    # --- seams: queue coupling --------------------------------------------

    def topic_use_spec(self, call_node: Node, resolve: Callable[[Node], str]) -> TopicSpec | None:
        function = call_node.child_by_field_name("function")
        arguments = call_node.child_by_field_name("arguments")
        if function is None or arguments is None:
            return None
        line = call_node.start_point[0] + 1
        positional = [a for a in arguments.named_children if a.type != "keyword_argument"]
        keywords = {
            self._text(a.child_by_field_name("name")): a.child_by_field_name("value")
            for a in arguments.named_children
            if a.type == "keyword_argument"
        }
        if function.type == "identifier":
            # `KafkaConsumer("billing", "audit")` subscribes to each positional topic.
            if self._text(function) == "KafkaConsumer" and positional:
                first = positional[0]
                return TopicSpec(
                    direction="SUBSCRIBES", topic=resolve(first), client_type="kafka", line=line
                )
            return None
        if function.type != "attribute":
            return None
        method = self._text(function.child_by_field_name("attribute"))
        receiver = (self.callee_receiver(call_node) or "").lower()
        boto = _BOTO3_TOPIC_METHODS.get(method)
        if boto is not None:
            direction, keyword, client = boto
            value = keywords.get(keyword)
            if value is None:
                return None
            return TopicSpec(
                direction=direction, topic=resolve(value), client_type=client, line=line
            )
        if method == "send" and "producer" in receiver and positional:
            return TopicSpec(
                direction="EMITS", topic=resolve(positional[0]), client_type="kafka", line=line
            )
        if method == "subscribe" and positional:
            target = positional[0]
            items = (
                [c for c in target.named_children if c.type == "string"]
                if target.type in ("list", "tuple")
                else [target]
            )
            if items:
                # One record per topic would need several returns; the first is the
                # seam and the rest ride `subscribe`'s siblings on the next walk. The
                # common shape is a one-element list.
                return TopicSpec(
                    direction="SUBSCRIBES", topic=resolve(items[0]), client_type="kafka", line=line
                )
        return None

    # --- seams: datasources -----------------------------------------------

    def datasource_spec(self, node: Node, resolve: Callable[[Node], str]) -> DatasourceSpec | None:
        function = node.child_by_field_name("function")
        arguments = node.child_by_field_name("arguments")
        if function is None or arguments is None:
            return None
        # `sqlalchemy.create_engine` and a bare `create_engine` are one call; a
        # module-qualified driver keeps its module, which is what names it.
        segments = self._text(function).split(".")
        callee = (
            segments[-1] if segments[-1] in _PY_BARE_DATASOURCE_CALLS else ".".join(segments[-2:])
        )
        binding = _PY_DATASOURCE_CALLS.get(callee)
        if binding is None:
            return None
        engine, first_positional, dsn_keywords, field_keywords = binding
        # A `**config` / `*args` splat is not an argument the AST can read.
        positional = [
            a
            for a in arguments.named_children
            if a.type not in ("keyword_argument", "dictionary_splat", "list_splat")
        ]
        keywords = {
            self._text(a.child_by_field_name("name")): a.child_by_field_name("value")
            for a in arguments.named_children
            if a.type == "keyword_argument" and a.child_by_field_name("value") is not None
        }
        # Recognised by its library even when nothing else is readable
        # (`pymysql.connect(**mysql_config)`): the engine alone is still declared.
        spec = DatasourceSpec(call=callee, line=node.start_point[0] + 1, engine=engine)
        dsn = next((keywords[k] for k in dsn_keywords if k in keywords), None)
        if dsn is None and positional and first_positional == "dsn":
            dsn = positional[0]
        if dsn is not None:
            spec.url = self.datasource_text(dsn, resolve)
            return spec
        # Only the named fields are read: `user` / `password` are never resolved.
        values = {
            name: next((keywords[k] for k in accepted if k in keywords), None)
            for name, accepted in field_keywords.items()
        }
        if values.get("host") is None and positional and first_positional == "host":
            values["host"] = positional[0]
            if engine == "mongodb" and values.get("port") is None and len(positional) > 1:
                values["port"] = positional[1]  # MongoClient(host, port)
        for name, value in values.items():
            if value is not None:
                setattr(spec, name, self.datasource_text(value, resolve))
        if engine == "mongodb" and spec.host is not None and "://" in spec.host:
            spec.url, spec.host, spec.port = spec.host, None, None
        return spec

    # --- string-value resolution -----------------------------------------

    def string_literal_value(self, node: Node) -> str | None:
        if node.type != "string":
            return None
        # An f-string is handled by interpolation_parts, not as a flat literal.
        if any(child.type == "interpolation" for child in node.children):
            return None
        return self._literal(node)

    def interpolation_parts(self, node: Node) -> list[object] | None:
        if node.type != "string":
            return None
        holes = [child for child in node.children if child.type == "interpolation"]
        if not holes:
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
        if node.type != "binary_operator":
            return None
        operator = node.child_by_field_name("operator")
        if operator is not None and self._text(operator) != "+":
            return None
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        return [n for n in (left, right) if n is not None]

    def variable_reference_name(self, node: Node) -> str | None:
        if node.type == "identifier":
            return self._text(node)
        if node.type == "attribute":
            # `self.base_url` reads the attribute named on the right.
            return self._text(node.child_by_field_name("attribute")) or None
        return None

    def inlinable_call(self, node: Node) -> tuple[str, list[Node]] | None:
        if node.type != "call":
            return None
        function = node.child_by_field_name("function")
        if function is None:
            return None
        name = (
            self._text(function.child_by_field_name("attribute"))
            if function.type == "attribute"
            else self._text(function)
        )
        arguments = node.child_by_field_name("arguments")
        args = [
            a
            for a in (arguments.named_children if arguments is not None else [])
            if a.type != "keyword_argument"
        ]
        return (name, args) if name else None

    # --- seams: hosts read from configuration ------------------------------

    def _config_module_key(self, node: Node, symbols: SeamSymbols) -> str | None:
        """``X.KEY`` / ``X.A.B`` with ``X`` imported as a config module.

        ``import config``, ``from app.config import settings``, ``from app import
        conf as c``: the import's last segment is a config module name, and the
        attribute path after ``X`` is the key. A name rebound in the file is not
        the import any more.
        """
        attributes: list[str] = []
        current: Node | None = node
        while current is not None and current.type == "attribute":
            attribute = current.child_by_field_name("attribute")
            if attribute is None:
                return None
            attributes.append(self._text(attribute))
            current = current.child_by_field_name("object")
        if current is None or current.type != "identifier" or not attributes:
            return None
        name = self._text(current)
        binding = self._import_bindings.get(name)
        if binding is None or symbols.assignments.get(name):
            return None
        if binding.rsplit(".", 1)[-1] not in CONFIG_MODULE_NAMES:
            return None
        return ".".join(reversed(attributes))

    def config_reference(self, node: Node, symbols: SeamSymbols) -> str | None:
        if node.type == "subscript":
            # `os.environ["KEY"]`; `environ["KEY"]` after `from os import environ`.
            if self._is_environ(node.child_by_field_name("value")):
                return self._key_argument(node.children_by_field_name("subscript"))
            return None
        if node.type == "attribute":
            # `settings.KEY` - Django settings are attributes, the name is the key.
            if self._text(node.child_by_field_name("object")) in _SETTINGS_OBJECTS:
                return self._text(node.child_by_field_name("attribute")) or None
            return self._config_module_key(node, symbols)
        if node.type != "call":
            return None
        function = node.child_by_field_name("function")
        arguments = node.child_by_field_name("arguments")
        # Positional arguments only: the key is first; a `default=` is not folded.
        args = [
            a
            for a in (arguments.named_children if arguments is not None else [])
            if a.type != "keyword_argument"
        ]
        if function is None:
            return None
        if function.type == "identifier":
            return self._key_argument(args) if self._text(function) in _KEY_CALLS else None
        if function.type != "attribute":
            return None
        receiver = function.child_by_field_name("object")
        method = self._text(function.child_by_field_name("attribute"))
        if method == "getenv" and self._text(receiver) == "os":
            return self._key_argument(args)
        if method == "get" and self._is_environ(receiver):
            return self._key_argument(args)
        return None

    def _is_environ(self, node: Node | None) -> bool:
        if node is None:
            return False
        text = self._text(node)
        if text == _OS_ENVIRON:
            return True
        return text == "environ" and self._imports_environ(node)

    def _imports_environ(self, node: Node) -> bool:
        """Whether the module holding ``node`` says ``from os import environ``."""
        root = node
        while root.parent is not None:
            root = root.parent
        for statement in root.children:
            if statement.type != "import_from_statement":
                continue
            if self._text(statement.child_by_field_name("module_name")) != "os":
                continue
            if any(
                self._text(name) == "environ" for name in statement.children_by_field_name("name")
            ):
                return True
        return False

    def helper_return(self, node: Node) -> tuple[str, list[str], Node] | None:
        if node.type != "function_definition":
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
            self._text(param)
            for param in (parameters.named_children if parameters is not None else [])
            if param.type == "identifier"
        ]
        return self._text(name), params, returned

    @staticmethod
    def _literal(node: Node) -> str:
        """Contents of a Python string node (the grammar keeps the quotes)."""
        return "".join(
            child.text.decode("utf-8", errors="ignore")
            for child in node.children
            if child.type == "string_content"
        )

    def callee_name(self, call_node: Node) -> str | None:
        func = call_node.child_by_field_name("function")
        if func is None:
            return None
        if func.type == "attribute":
            attr = func.child_by_field_name("attribute")
            return self._text(attr) if attr is not None else None
        return self._text(func)

    def callee_receiver(self, call_node: Node) -> str | None:
        func = call_node.child_by_field_name("function")
        if func is None or func.type != "attribute":
            return None
        return self._text(func.child_by_field_name("object")) or None

    def type_bindings(self, node: Node) -> list[tuple[str, str]]:
        """Annotations only - an unannotated Python name declares no type."""
        declared = node.child_by_field_name("type")
        if declared is None:
            return []
        simple = self._simple_type_name(self._text(declared))
        if node.type == "typed_parameter":
            name = next((c for c in node.children if c.type == "identifier"), None)
        elif node.type == "assignment":
            name = node.child_by_field_name("left")
        else:
            return []
        if name is None or name.type != "identifier":
            return []
        return [(self._text(name), simple)]

    def superclass_names(self, class_node: Node) -> list[str]:
        supers = class_node.child_by_field_name("superclasses")
        if supers is None:
            return []
        names: list[str] = []
        for child in supers.children:
            if child.type not in _SUPERTYPE_NODES:
                continue
            # A parameterised base names its own type, never its type arguments.
            base = child.child_by_field_name("value") if child.type == "subscript" else child
            if base is None:
                continue
            text = self._simple_type_name(self._text(base))
            if text and text != "object":
                names.append(text)
        return names


def _regex_route_path(pattern: str) -> str:
    """A route regex as a path: anchors dropped, each group a ``{parameter}``.

    ``(?P<name>...)`` is ``{name}``; any other group is ``{param}``. Groups nest,
    and a ``)`` escaped or inside a character class closes nothing.
    """
    pattern = pattern.removeprefix("^").removesuffix("$")
    out: list[str] = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\":
            out.append(pattern[i : i + 2])
            i += 2
        elif ch == "(":
            end = _group_end(pattern, i)
            named = _NAMED_GROUP.match(pattern, i + 1)
            out.append(f"{{{named.group(1)}}}" if named else "{param}")
            i = end + 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _group_end(pattern: str, start: int) -> int:
    """Index of the ``)`` closing the group opened at ``start`` (the end if none)."""
    depth = 0
    in_class = False
    i = start
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\":
            i += 2
            continue
        if in_class:
            in_class = ch != "]"
        elif ch == "[":
            in_class = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return len(pattern)
