"""
Framework-neutral seam vocabulary for the language tier.

A *seam* is a network boundary: a **route** a service exposes, or an outbound
**client call** it makes. These are the inputs the cross-repo linker joins on, so a seam is only useful if its endpoint names are the same names
the graph uses for components.

Seam detection used to live outside the language tier as line-based regex, which
meant seam names were rebuilt by string surgery (``file_path.replace('.py','')``,
a ``current_class`` that never cleared on dedent) and therefore diverged from the
AST component IDs. The specs below are what a ``LanguageExtractor`` returns from
its AST; the shared walk in ``base.py`` converts them into ``Route`` /
``ClientCall`` records using the *same* ``module_prefix``/``qualify`` code that
names components - one naming path, so a route's handler ID is byte-identical to
its handler component's ID.

The tables here are the parts genuinely shared between languages: Spring's
annotation vocabulary is identical in Java and Kotlin, and the HTTP verb set is
universal.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Optional

from tree_sitter import Node

#: HTTP methods we will accept as a route/call method. ``ALL`` means "any verb"
#: and is what the linker's ``_methods_match`` already treats as a wildcard.
HTTP_VERBS = frozenset({"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS", "TRACE", "ALL"}
)

#: Last segment of a module name that marks it as the codebase's own configuration
#: module: an attribute read off a name bound to one is a configuration key.
#: Generic module-naming conventions, not knowledge of any corpus.
CONFIG_MODULE_NAMES = frozenset({"config", "configs", "settings", "env", "environment", "conf"})

#: Spring mapping annotation -> HTTP method. ``RequestMapping`` carries no verb of
#: its own: Spring's default is *every* method, so it maps to ``ALL`` unless the
#: annotation names one via ``method = RequestMethod.X``.
SPRING_MAPPING_METHODS = {
    "GetMapping": "GET",
    "PostMapping": "POST",
    "PutMapping": "PUT",
    "DeleteMapping": "DELETE",
    "PatchMapping": "PATCH",
    "RequestMapping": "ALL",
}

#: NestJS method decorators that declare a route -> HTTP verb.
NEST_MAPPING_METHODS = {
    "Get": "GET",
    "Post": "POST",
    "Put": "PUT",
    "Delete": "DELETE",
    "Patch": "PATCH",
    "Head": "HEAD",
    "Options": "OPTIONS",
    "All": "ALL",
}

#: JAX-RS verb annotations -> HTTP verb. The path is a separate
#: ``@Path``; a method with ``@Path`` and no verb answers every verb.
JAXRS_VERB_ANNOTATIONS = {
    "GET": "GET",
    "POST": "POST",
    "PUT": "PUT",
    "DELETE": "DELETE",
    "PATCH": "PATCH",
    "HEAD": "HEAD",
    "OPTIONS": "OPTIONS",
}

#: Micronaut mapping annotations -> HTTP verb.
MICRONAUT_MAPPING_METHODS = {
    "Get": "GET",
    "Post": "POST",
    "Put": "PUT",
    "Delete": "DELETE",
    "Patch": "PATCH",
    "Head": "HEAD",
    "Options": "OPTIONS",
}

#: Type-level annotation carrying a route prefix -> the framework it belongs to,
#: for Java and Kotlin. NestJS's ``@Controller`` is read by the
#: TypeScript extractor; in Java and Kotlin ``@Controller`` is Micronaut's.
TYPE_PREFIX_ANNOTATIONS = {"RequestMapping": "spring", "Path": "jaxrs", "Controller": "micronaut"}

#: Annotation argument names that carry a route path (Spring / JAX-RS).
ROUTE_PATH_ARGUMENTS = frozenset({"path", "value"})

#: Micronaut also names the path ``uri`` (``@Get(uri = "/x")``).
MICRONAUT_PATH_ARGUMENTS = ROUTE_PATH_ARGUMENTS | {"uri"}


def route_path_arguments(framework: str) -> frozenset[str]:
    """The annotation argument names that carry a path for ``framework``."""
    return MICRONAUT_PATH_ARGUMENTS if framework == "micronaut" else ROUTE_PATH_ARGUMENTS


#: Upper-case verb methods of Spring WebFlux's functional routing
#: (``route().GET("/x", h::fn)`` and the predicate ``GET("/x")``).
WEBFLUX_ROUTE_METHODS = frozenset({"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"})

#: ``@FeignClient`` arguments naming the **target service**. ``value`` means the
#: service here, not a path, so Feign cannot reuse ``ROUTE_PATH_ARGUMENTS``.
FEIGN_SERVICE_ARGUMENTS = frozenset({"name", "value", "serviceId"})

#: ``@FeignClient`` argument carrying a path prefix for every method below it.
FEIGN_PATH_ARGUMENTS = frozenset({"path"})

#: ``RestTemplate`` methods -> HTTP method. ``None`` means the verb is a separate
#: argument (``exchange(url, HttpMethod.POST, ...)``) and must be read from it.
REST_TEMPLATE_METHODS = {
    "getForObject": "GET",
    "getForEntity": "GET",
    "postForObject": "POST",
    "postForEntity": "POST",
    "postForLocation": "POST",
    "patchForObject": "PATCH",
    "exchange": None,
}

#: ``exchange`` is a common English word, so unlike the ``*ForObject`` family it
#: is only treated as an HTTP client call when the receiver looks like a template.
REST_TEMPLATE_RECEIVER_HINTS = ("template",)

#: Router verbs that register a handler. ``use``/``set``/``listen``/``param`` are
#: deliberately absent: ``app.use('/api/v1', router)`` mounts a sub-router and
#: ``app.set('view engine', 'pug')`` sets a config value - neither is a route.
ROUTER_VERBS = frozenset({"get", "post", "put", "delete", "patch", "head", "options", "all"}
)

#: Keys of a route declared as an object literal that carry its path:
#: hapi's ``{ method, path, handler }`` and fastify's ``{ method, url, handler }``.
#: Order decides the framework a table is attributed to: ``path`` is hapi, ``url``
#: is fastify.
OBJECT_ROUTE_PATH_KEYS: tuple[str, ...] = ("path", "url")

#: Where a route object's handler lives, tried in order. A dotted entry is a
#: nested lookup: hapi accepts the handler under ``options`` (and, before v17,
#: ``config``) as well as at the top level. Without a handler an object with a
#: ``method`` and a ``path`` is just data - an HTTP client's options, say.
OBJECT_ROUTE_HANDLER_KEYS: tuple[str, ...] = ("handler", "options.handler", "config.handler")

#: Decorator attributes that declare a route. ``middleware``, ``on_event``,
#: ``exception_handler`` and ``websocket`` are absent for the same reason: they
#: register a lifecycle/interception hook, not an addressable HTTP endpoint.
PY_ROUTE_DECORATORS = frozenset({"route", "get", "post", "put", "delete", "patch", "head", "options"}
)


@dataclass
class RouteSpec:
    """One route as read off a single AST site, before naming.

    ``handler_node`` is set only for *registration-style* frameworks (Express,
    Laravel) where the handler is an argument rather than the decorated
    definition. The base walk resolves it to a qualified name; when it is an
    inline anonymous function there is no component to name, and the seam is
    reported by the ingest-time referential-integrity check.
    """

    method: str
    path: str
    framework: str
    line: int
    handler_node: Optional[Node] = None
    #: Handler symbol already known by name (e.g. PHP's ``"Controller@method"``).
    handler_symbol: Optional[str] = None
    #: The handler is a method of the type enclosing the registering method
    #: (Java's ``this::fn``): the walk names it in that type, not in the
    #: registering method's scope.
    handler_in_owner: bool = False


@dataclass
class OperationBinding:
    """One OpenAPI ``operationId`` bound to the handler that serves it.

    A connexion-style server routes from its OpenAPI document, so the document,
    not the AST, says which function answers an operation. Produced by the spec
    reader (connexion's dotted ``operationId`` and ``x-openapi-router-controller``)
    and by the AST walk (an openapi-backend style handler map); the builder joins
    them onto the spec's routes by ``operation_id``.
    """

    operation_id: str
    handler_qualified_name: str
    file_path: str
    line: int


@dataclass
class OperationBindingSpec:
    """One ``operationId -> handler`` pair as read off an AST site, before naming.

    The handler-binding counterpart of ``RouteSpec``: the language reports the
    handler expression and the base walk names it the way it names a
    registration-style route's handler.
    """

    operation_id: str
    handler_node: Node
    line: int


@dataclass
class ClientCallSpec:
    """One outbound client call as read off a single AST call site."""

    method: str
    url: str
    client_type: str
    line: int
    #: The AST node the URL was read from. Every hook sets it; the
    #: base walk derives ``url_origin`` from it, so a hook only points.
    url_node: Node | None = field(default=None, compare=False, repr=False)
    #: Where an anonymous ``{expr}`` host came from at runtime -
    #: ``"call lookupService(...)"`` - or None.
    url_origin: str | None = None


@dataclass
class TopicSpec:
    """One publish or consume site as read off the AST, before naming.

    ``direction`` is the edge type it becomes; ``topic`` is the identity as
    written (an ARN, a URL, a bare name, or the resolver's ``{placeholder}``);
    ``client_type`` names the library so evidence can say how the coupling is made.
    """

    direction: str  # "EMITS" | "SUBSCRIBES"
    topic: str
    client_type: str
    line: int


@dataclass
class DatasourceSpec:
    """One driver call that opens a datasource, as read off the AST.

    ``url`` is the DSN the call is given, or ``host`` / ``port`` / ``database`` the
    fields it is given one by one - each already rendered by the string resolver,
    so a hole is a hole of either shape (``{name}``, or ``${KEY}`` once config
    accessors render that way). Never a user or a password: a hook reads only these
    fields, and a DSN's userinfo is discarded by the parser
    (``configuration/datasources.py``). ``engine`` is what the library implies
    (``psycopg2`` is PostgreSQL); ``call`` is the evidence - the call site's name,
    never its value. ``file_path`` is filled by the walk.
    """

    call: str
    line: int
    engine: Optional[str] = None
    url: Optional[str] = None
    host: Optional[str] = None
    port: Optional[str] = None
    database: Optional[str] = None
    file_path: str = ""


#: Listener annotations (Spring for Java and Kotlin) -> the client they bind to,
#: and the argument names that carry the topic or queue. ``value`` is the
#: positional form's name in every one of them.
LISTENER_ANNOTATIONS = {
    "KafkaListener": ("kafka", frozenset({"topics", "value", "topicPattern"})),
    "SqsListener": ("sqs", frozenset({"value", "queueNames"})),
    "RabbitListener": ("rabbit", frozenset({"queues", "value"})),
    "JmsListener": ("jms", frozenset({"destination", "value"})),
    "PubSubListener": ("pubsub", frozenset({"subscription", "value"})),
}

#: Template ``send`` methods -> the client, by a hint in the receiver's name. The
#: topic is the first argument in every one of them.
TEMPLATE_SEND_METHODS = {
    "send": (("kafka",), "kafka"),
    "convertAndSend": (("rabbit", "jms"), None),
    "sendDefault": (("kafka",), "kafka"),
}


@dataclass
class ClientTarget:
    """The remote service a *declared* client addresses, read off its type.

    Some clients are declarations rather than call sites: a ``@FeignClient``
    interface names its target service outright and each annotated method is one
    outbound contract, so the identity needs no URL to parse. This is the
    type-level half, carried down to those methods - the outbound counterpart of
    a type-level route prefix.
    """

    service: str
    path_prefix: Optional[str] = None
    #: The base URL the type names instead of a service: Micronaut's
    #: ``@Client("http://host")``, MicroProfile's ``baseUri``, or a ``${key}``
    #: configuration hole. When set, ``service`` is unused.
    base_url: str | None = None
    #: The ``client_type`` its members' calls carry.
    client_type: str = "feign"


#: Type-level annotations declaring a client interface whose mapping
#: annotations address a remote service -> the ``client_type``.
MICRONAUT_CLIENT_ANNOTATION = "Client"
MP_REST_CLIENT_ANNOTATION = "RegisterRestClient"

#: ``@Client`` arguments naming the target: a URL, a service id or a ``${key}``.
MICRONAUT_CLIENT_ARGUMENTS = frozenset({"value", "id"})

#: ``@RegisterRestClient`` arguments: the base URI, else the config key naming it.
MP_BASE_URI_ARGUMENTS = frozenset({"baseUri"})
MP_CONFIG_KEY_ARGUMENTS = frozenset({"configKey"})


def declared_client_target(
    written: str, key: str | None, path_prefix: str | None, client_type: str
) -> ClientTarget:
    """The target a Micronaut or MicroProfile client type names.

    ``written`` is the annotation's value as the source spells it and ``key``
    the configuration key it is exactly a ``${key}`` hole for (``template_key``).
    A URL is the base URL; a ``${key}`` is a configuration hole in host
    position, rendered the way the resolver renders one; a value starting with
    ``/`` is a path on the caller's own host; any other value is a service
    identity, as Feign's name is.
    """
    if key is not None:
        return ClientTarget("", path_prefix, base_url=f"${{{key}}}", client_type=client_type)
    if "://" in written:
        return ClientTarget("", path_prefix, base_url=written, client_type=client_type)
    if written.startswith("/"):
        prefix = join_route_path(written, path_prefix)
        return ClientTarget("", prefix, base_url="", client_type=client_type)
    return ClientTarget(written, path_prefix, client_type=client_type)


def client_target_url(target: ClientTarget, path: str) -> str:
    """The contract a declared client's method addresses, as an addressable URL.

    Rendered as a URL because that is the form the seam record carries, so a
    declared client joins on exactly the ``{service, method, path}`` template a
    parsed one does.
    """
    joined = join_route_path(target.path_prefix, path)
    if target.base_url is not None:
        return f"{target.base_url.rstrip('/')}{joined}"
    return f"http://{target.service}{joined}"


def declared_client_route_calls(
    routes: Iterable[RouteSpec], target: ClientTarget, line: int
) -> list[ClientCallSpec]:
    """A Micronaut or MicroProfile client method's calls, from its route specs.

    The method's annotations are the vocabulary a server's are, so they are read
    by ``annotation_route_specs`` and each one of the client's framework becomes
    a call: ``micronaut`` for ``@Client``, ``jaxrs`` (``@GET`` + ``@Path``) for
    ``@RegisterRestClient``. A caller issues one verb, so a mapping answering
    every verb (a JAX-RS ``@Path`` alone, a sub-resource locator) is no call.
    """
    framework = _DECLARED_CLIENT_FRAMEWORKS.get(target.client_type)
    return [
        ClientCallSpec(
            method=route.method,
            url=client_target_url(target, route.path),
            client_type=target.client_type,
            line=line,
        )
        for route in routes
        if route.framework == framework and route.method != "ALL"
    ]


#: Declared client type -> the framework its methods' annotations belong to.
_DECLARED_CLIENT_FRAMEWORKS = {"micronaut-client": "micronaut", "mp-rest-client": "jaxrs"}


def annotation_route_prefix(
    annotations: Iterable[Node],
    name_of: Callable[[Node], str],
    paths_of: Callable[[Node, frozenset[str]], list[str]],
) -> str | None:
    """The route prefix a type's annotations declare (Java and Kotlin).

    One lookup in ``TYPE_PREFIX_ANNOTATIONS`` decides which annotation carries it:
    Spring's ``@RequestMapping``, JAX-RS's ``@Path`` or Micronaut's ``@Controller``.
    A Micronaut prefix must start with ``/``: Spring's own ``@Controller("name")``
    names a bean, never a path.
    """
    for annotation in annotations:
        framework = TYPE_PREFIX_ANNOTATIONS.get(name_of(annotation))
        if framework is None:
            continue
        paths = paths_of(annotation, route_path_arguments(framework))
        if framework == "micronaut":
            paths = [path for path in paths if path.startswith("/")]
        if paths:
            return paths[0]
    return None


def annotation_route_specs(
    annotations: Iterable[Node],
    name_of: Callable[[Node], str],
    paths_of: Callable[[Node, frozenset[str]], list[str]],
    verb_of: Callable[[Node], str | None],
    line: int,
    has_arguments: Callable[[Node], bool],
) -> list[RouteSpec]:
    """Routes a method's annotations declare (Java and Kotlin).

    Spring and Micronaut put verb and path on one annotation (``@GetMapping("/x")``,
    ``@Get("/x")``); JAX-RS splits them across a verb annotation (``@GET``) and an
    optional ``@Path``, and a ``@Path`` with no verb answers every verb. A mapping
    with no path is the type's prefix alone. A JAX-RS verb annotation takes no
    argument, so one carrying any is another library's - Retrofit's client
    ``@GET("users/{id}")`` - and declares no route.
    """
    specs: list[RouteSpec] = []
    jaxrs_verbs: list[str] = []
    jaxrs_paths: list[str] | None = None
    for annotation in annotations:
        name = name_of(annotation)
        if name in SPRING_MAPPING_METHODS:
            framework = "spring"
            method = SPRING_MAPPING_METHODS[name]
            if name == "RequestMapping":
                # Spring's own default is every verb; only an explicit
                # `method = RequestMethod.X` narrows it.
                method = verb_of(annotation) or "ALL"
        elif name in MICRONAUT_MAPPING_METHODS:
            framework = "micronaut"
            method = MICRONAUT_MAPPING_METHODS[name]
        elif name in JAXRS_VERB_ANNOTATIONS:
            if has_arguments(annotation):
                continue
            jaxrs_verbs.append(JAXRS_VERB_ANNOTATIONS[name])
            continue
        elif TYPE_PREFIX_ANNOTATIONS.get(name) == "jaxrs":  # `@Path`
            jaxrs_paths = paths_of(annotation, route_path_arguments("jaxrs"))
            continue
        else:
            continue
        for path in paths_of(annotation, route_path_arguments(framework)) or [""]:
            specs.append(RouteSpec(method=method, path=path, framework=framework, line=line))
    if jaxrs_verbs or jaxrs_paths is not None:
        for method in jaxrs_verbs or ["ALL"]:
            for path in jaxrs_paths or [""]:
                specs.append(RouteSpec(method=method, path=path, framework="jaxrs", line=line))
    return specs


def normalize_method(text: str) -> Optional[str]:
    """Return ``text`` as a known HTTP verb, or ``None``.

    Accepts the shapes a verb actually appears in: a bare word (``"POST"``), a
    qualified constant (``HttpMethod.POST``, ``RequestMethod.GET``) or a Kotlin
    ``HttpMethod.POST`` navigation expression.
    """
    if not text:
        return None
    candidate = text.strip().strip("\"'").split(".")[-1].strip().upper()
    return candidate if candidate in HTTP_VERBS else None


def join_route_path(prefix: Optional[str], path: Optional[str]) -> str:
    """Concatenate a type-level path prefix with a method-level path.

    Spring splits one endpoint across two annotations - ``@RequestMapping`` on the
    controller and ``@GetMapping`` on the method - and only their concatenation is
    the address a caller uses. Also guarantees the leading ``/`` that Django's
    ``path('users/', ...)`` omits, without which a route can never match a call
    path.
    """
    segments = [
        segment.strip("/")
        for segment in (prefix or "", path or "")
        if segment and segment.strip("/")
    ]
    joined = "/".join(segments)
    return f"/{joined}" if joined else "/"
