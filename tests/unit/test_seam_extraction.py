"""
Seam detection on the AST language tier.

Two things are under test, and they are different:

1. **Naming.** A route's ``handler_qualified_name`` and a client call's
   ``caller_qualified_name`` must be *byte-identical* to the qualified name of the
   component for that handler/caller. This is the property that makes a
   ``CALLS_REMOTE`` edge traversable; the previous line-based detectors built these
   names by string surgery and produced IDs that matched nothing. It is asserted
   as a property over a per-language fixture, not per-case, so a new framework
   cannot quietly reintroduce a second naming path.

2. **Precision.** Every false-positive shape the regex detectors produced is
   pinned as a negative: config setters, sub-router mounts, lifecycle decorators,
   middleware taken as the handler, and a Spring class-level prefix attached to a
   field initializer.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pytest

from lorekeeper.ingestion.languages import get_extractor, registered_languages
from lorekeeper.ingestion.languages.base import ExtractionResult
from lorekeeper.models.placeholders import hole_variable


def _extract(language: str, file_path: str, source: str) -> ExtractionResult:
    extractor = get_extractor(language)
    assert extractor is not None, f"no extractor registered for {language}"
    return extractor.extract_all(file_path, "sp", source.encode())


def _routes(result: ExtractionResult) -> Dict[Tuple[str, str], str]:
    return {(r.method, r.path): r.handler_qualified_name for r in result.routes}


# --- one fixture per language ---------------------------------------------
# Each fixture declares at least one route and one client call, with named
# handlers, so the naming property below is checkable for every language.

JAVA_FIXTURE = """
package com.example.api;

@RestController
@RequestMapping("/api/v1/orderservice")
public class OrderController {

    public static final Logger logger = LoggerFactory.getLogger(OrderController.class);

    @GetMapping(path = "/orders")
    public List<Order> listOrders(@RequestHeader HttpHeaders headers) {
        return service.findAll();
    }

    @PostMapping(value = "/orders")
    public Order createOrder(@RequestBody Order order) {
        String basic = getServiceUrl("ts-basic-service");
        ResponseEntity<Response<TravelResult>> re = restTemplate.exchange(
                basic + "/api/v1/basicservice/basic/travel",
                HttpMethod.POST,
                requestEntity,
                new ParameterizedTypeReference<Response<TravelResult>>() {
                });
        return order;
    }

    private String getServiceUrl(String serviceName) {
        return "http://" + serviceName;
    }
}
"""

KOTLIN_FIXTURE = """
package com.example.api

@RestController
@RequestMapping("/api/v1/userservice")
class UserController(private val restTemplate: RestTemplate) {

    @GetMapping("/users")
    fun listUsers(): List<String> {
        val base = serviceUrl("ts-order-service")
        return restTemplate.getForObject(base + "/api/v1/orderservice/orders", String::class.java)
    }

    fun serviceUrl(name: String): String = "http://" + name
}
"""

PHP_FIXTURE = """<?php
namespace App;

class OfficeController {
    private $base = "http://ts-user-service";

    #[Route("/api/v1/offices", methods: ["GET"])]
    public function index() {
        $client = new Client();
        return $client->request("GET", $this->base . "/api/v1/userservice/users");
    }
}
"""

# Slim. Appended to the PHP entry, so it opens no `<?php` tag of its own
# and lives in that entry's `App` namespace. Every handler is a named method, so
# the naming property applies to every route.
SLIM_FIXTURE = """
class OrdersController {
    public function list($request, $response) { return $response; }
    public function create($request, $response) { return $response; }
    public function show($request, $response) { return $response; }
    public function remove($request, $response) { return $response; }
}

class HealthAction {
    public function __invoke($request, $response) { return $response; }
}

$app->get('/slim/orders', [OrdersController::class, 'list']);
$app->map(['GET', 'POST'], '/slim/orders/bulk', [OrdersController::class, 'create']);
$app->group('/slim/v1', function (RouteCollectorProxy $group) {
    $group->get('/orders/{id}', [OrdersController::class, 'show']);
    $group->group('/admin', function (RouteCollectorProxy $group) {
        $group->delete('/orders/{id}', 'OrdersController:remove');
    });
});
$app->get('/slim/health', HealthAction::class);
$app->add($middleware);
$app->run();
"""

PYTHON_FIXTURE = """
BASE = "http://ts-order-service"

@app.route('/api/v1/avatar', methods=["POST"])
def upload_avatar():
    return requests.post(BASE + "/api/v1/orderservice/orders")
"""

# The Python server frameworks beyond Flask / FastAPI / Django. Each
# names its handlers in-file, so the naming property applies to every route.

AIOHTTP_FIXTURE = """
from aiohttp import web

routes = web.RouteTableDef()

@routes.get('/aio/status')
async def aio_status(request):
    return web.json_response({})

async def aio_list(request):
    return web.json_response([])

async def aio_create(request):
    return web.json_response({})

async def aio_delete(request):
    return web.json_response({})

def make_aio_app():
    app = web.Application()
    app.router.add_get('/aio/items', aio_list)
    app.router.add_route('DELETE', '/aio/items/{id}', aio_delete)
    app.add_routes([web.post('/aio/items', aio_create)])
    return app
"""

SANIC_FIXTURE = """
from sanic import Blueprint, Sanic

app = Sanic("orders")
bp = Blueprint("orders", url_prefix="/orders")

@app.get("/health")
async def sanic_health(request):
    return None

@bp.route("/", methods=["POST"])
async def sanic_create(request):
    return None

@bp.get("/<order_id>")
async def sanic_show(request, order_id):
    return None

async def sanic_report(request):
    return None

async def sanic_ping(request):
    return None

app.add_route(sanic_report, "/reports", methods=["GET", "POST"])
app.add_route(sanic_ping, "/ping")
"""

STARLETTE_FIXTURE = """
from starlette.applications import Starlette
from starlette.routing import Mount, Route, WebSocketRoute

async def star_home(request):
    return None

async def star_users(request):
    return None

async def star_user(request):
    return None

async def star_socket(websocket):
    return None

star_app = Starlette(routes=[
    Route("/", star_home),
    Mount("/users", routes=[
        Route("/", star_users, methods=["GET", "POST"]),
        Route("/{user_id}", endpoint=star_user),
    ]),
    WebSocketRoute("/ws", star_socket),
])
"""

TORNADO_FIXTURE = """
import tornado.web
from tornado.web import url

class TornadoMainHandler(tornado.web.RequestHandler):
    def get(self):
        return None

class TornadoOrderHandler(tornado.web.RequestHandler):
    def get(self, order_id):
        return None

class TornadoItemHandler(tornado.web.RequestHandler):
    def get(self, item):
        return None

class TornadoHealthHandler(tornado.web.RequestHandler):
    def get(self):
        return None

STATIC_DIRS = [("/tmp", path)]

def make_tornado_app():
    app = tornado.web.Application([
        (r"/", TornadoMainHandler),
        (r"^/orders/(?P<order_id>[0-9]+)$", TornadoOrderHandler),
        url(r"/items/([^/]+)", TornadoItemHandler, name="item"),
    ])
    app.add_handlers(r".*", [(r"/health", TornadoHealthHandler)])
    return app
"""

DRF_FIXTURE = """
from rest_framework import routers, viewsets
from rest_framework.decorators import action

class OrderViewSet(viewsets.ModelViewSet):
    @action(detail=True, methods=['post'])
    def cancel(self, request, pk=None):
        return None

    @action(detail=False, url_path='recent-orders')
    def recent(self, request):
        return None

class InvoiceViewSet(viewsets.ViewSet):
    def list(self, request):
        return None

class DraftViewSet(viewsets.ViewSet):
    @action(detail=True)
    def publish(self, request, pk=None):
        return None

router = routers.DefaultRouter()
router.register(r'orders', OrderViewSet, basename='order')
router.register(r'drafts')

api = routers.SimpleRouter()
api.register(r'^invoices$', InvoiceViewSet)
"""

JS_FIXTURE = """
const BASE = 'http://ts-order-service';

router.get('/getAll', getAll);

function getAll(req, res) {
    return axios.get(BASE + '/api/v1/orderservice/orders');
}
"""

TS_FIXTURE = """
const BASE: string = 'http://ts-order-service';

router.post('/offices', createOffice);

export async function createOffice(req: Request, res: Response) {
    return fetch(BASE + '/api/v1/orderservice/orders', {method: 'POST'});
}
"""

NESTJS_FIXTURE = """
import { Controller, Get, Post } from '@nestjs/common';
@Controller('orders')
export class OrdersController {
  @Get(':id') findOne(@Param('id') id: string) { return this.svc.find(id); }
  @Post() create(@Body() dto: CreateOrderDto) { return this.svc.create(dto); }
  @Get() list() { return []; }
}
"""

JAXRS_FIXTURE = """
package com.example.api;

@Path("/orders")
public class OrdersResource {

    @Path("/internal")
    private String notARoute;

    @GET
    @Path("/{id}")
    public Order get(@PathParam("id") String id) {
        return null;
    }

    @GET
    public List<Order> list() {
        return null;
    }

    @POST
    @Path(value = "/bulk")
    public void bulk() {
    }

    @Path("/items")
    public ItemsResource items() {
        return null;
    }
}
"""

MICRONAUT_FIXTURE = """
package com.example.api;

@Controller("/payments")
public class PaymentsController {

    @Get("/{id}")
    public Payment show(String id) {
        return null;
    }

    @Post(uri = "/refunds")
    public void refund() {
    }

    @Put(value = "/{id}")
    public void update(String id) {
    }

    @Get
    public List<Payment> all() {
        return null;
    }
}
"""

VERTX_FIXTURE = """
package com.example.api;

public class OrdersVerticle extends AbstractVerticle {

    @Override
    public void start() {
        Router router = Router.router(vertx);
        router.get("/orders/:id").handler(this::getOrder);
        router.route(HttpMethod.POST, "/orders").blockingHandler(this::createOrder);
        router.route("/health").handler(this::health);
        router.get("/unchained");
        session.handler(router);
    }

    private void getOrder(RoutingContext ctx) {
    }

    private void createOrder(RoutingContext ctx) {
    }

    private void health(RoutingContext ctx) {
    }
}
"""

WEBFLUX_FIXTURE = """
package com.example.api;

@Configuration
public class OrdersRouter {

    @Bean
    public RouterFunction<ServerResponse> routes() {
        RequestPredicate standalone = GET("/standalone");
        return route()
                .GET("/shipments/{id}", this::shipment)
                .POST("/shipments", accept(APPLICATION_JSON), this::ship)
                .build();
    }

    @Bean
    public RouterFunction<ServerResponse> legacy() {
        return route(GET("/legacy"), this::legacyShipments);
    }

    public Mono<ServerResponse> shipment(ServerRequest request) {
        return ok().build();
    }

    public Mono<ServerResponse> ship(ServerRequest request) {
        return ok().build();
    }

    public Mono<ServerResponse> legacyShipments(ServerRequest request) {
        return ok().build();
    }
}
"""

KT_JAXRS_FIXTURE = """
package com.example.api

@Path("/invoices")
class InvoicesResource {

    @GET
    @Path("/{id}")
    fun get(@PathParam("id") id: String): String = id

    @POST
    fun create(): String = ""
}
"""

#: Ktor and http4k with method-reference handlers, so the naming property covers
#: their call-style and infix routes too.
KT_CALL_ROUTES_FIXTURE = """
fun Application.api() {
    routing { route("/v2") { get("/ping", ::ping) } }
}

fun ping(): String = "pong"

val status = routes("/status" bind GET to ::ping)
"""

LANGUAGE_FIXTURES = [
    # The JAX-RS, Micronaut, Vert.x and WebFlux fixtures declare no client call of
    # their own, so they ride in the Java entry (JAX-RS, Ktor and http4k in the
    # Kotlin one) and the naming property covers their routes too.
    (
        "java",
        "src/main/java/com/example/api/OrderController.java",
        JAVA_FIXTURE + JAXRS_FIXTURE + MICRONAUT_FIXTURE + VERTX_FIXTURE + WEBFLUX_FIXTURE,
    ),
    # Kotlin admits one package header per file, so the second fixture's is
    # dropped. Order matters too: tree-sitter-kotlin parses the annotations of a
    # class carrying two or more of them as a separate expression when another
    # declaration follows, so the two-annotation controller goes last.
    (
        "kotlin",
        "src/main/kotlin/UserController.kt",
        KT_JAXRS_FIXTURE
        + KT_CALL_ROUTES_FIXTURE
        + KOTLIN_FIXTURE.replace("package com.example.api\n", "", 1),
    ),
    # Slim has no client call of its own, so it rides in the PHP entry.
    ("php", "src/OfficeController.php", PHP_FIXTURE + SLIM_FIXTURE),
    # The aiohttp, Sanic, Starlette, Tornado and DRF fixtures declare no client
    # call of their own, so they ride in the Python entry.
    (
        "python",
        "app/main.py",
        PYTHON_FIXTURE
        + AIOHTTP_FIXTURE
        + SANIC_FIXTURE
        + STARLETTE_FIXTURE
        + TORNADO_FIXTURE
        + DRF_FIXTURE,
    ),
    ("javascript", "routes/index.jsx", JS_FIXTURE),
    # NestJS has no client call of its own, so it rides in the TypeScript entry
    # and the naming property covers its decorator-declared routes too.
    ("typescript", "src/routes.ts", TS_FIXTURE + NESTJS_FIXTURE),
]


@pytest.mark.parametrize("language,path,source", LANGUAGE_FIXTURES, ids=lambda v: v)
def test_every_language_yields_a_route_and_a_client_call(language, path, source):
    """Every supported language contributes seams.

    Kotlin and PHP are the point of this one: both were fully extracted for
    components yet contributed **zero** routes and **zero** client calls,
    because the line detectors dispatched on python/js/ts/java only.
    """
    result = _extract(language, path, source)
    assert result.routes, f"{language} produced no routes"
    assert result.client_calls, f"{language} produced no client calls"


@pytest.mark.parametrize("language,path,source", LANGUAGE_FIXTURES, ids=lambda v: v)
def test_seam_endpoint_ids_are_identical_to_component_ids(language, path, source):
    """A seam's endpoint name must *be* the component's name, byte for byte.

    Not "similar", not "resolvable by a fallback": identical. ``kb_builder`` and
    ``server.py`` never check that an edge's endpoints exist, so a name that is one
    character off yields an edge that reports as resolved and traverses nowhere.
    """
    result = _extract(language, path, source)
    component_names = {c.qualified_name for c in result.components}

    for route in result.routes:
        assert route.handler_qualified_name in component_names, (
            f"{language}: route {route.method} {route.path} names handler "
            f"{route.handler_qualified_name!r}, which is not a component "
            f"({sorted(component_names)})"
        )
    for call in result.client_calls:
        assert call.caller_qualified_name in component_names, (
            f"{language}: client call to {call.url_pattern} names caller "
            f"{call.caller_qualified_name!r}, which is not a component "
            f"({sorted(component_names)})"
        )


@pytest.mark.parametrize("language,path,source", LANGUAGE_FIXTURES, ids=lambda v: v)
def test_seam_ids_are_namespaced_the_same_way_as_components(language, path, source):
    """A seam endpoint must name a real component in the same space.

    MERGE NOTE: this asserted ``f"sp::{qualified_name}" in
    {c.id}``, which stopped holding once a signature
    discriminator (``#<arity>[:<hash>]``) to callable IDs - ``sp::<qname>`` is no
    longer any callable's ID. The *property* is unchanged and is still what makes
    a ``CALLS_REMOTE`` edge traversable; only the key it is checked on moves to
    ``Component.qualified_name``, which is exactly what the production code joins
    on - ``kb_builder._check_seam_referential_integrity`` and the linker's endpoint
    index both key seams by qualified name, never by a reconstructed ID.
    Do not "restore" the ID form: it re-breaks on every overload.
    """
    result = _extract(language, path, source)
    component_names = {c.qualified_name for c in result.components}
    for route in result.routes:
        assert route.handler_qualified_name in component_names
    for call in result.client_calls:
        assert call.caller_qualified_name in component_names


# --- Spring: prefix composition and the getLogger false route -------------


def test_spring_class_prefix_composes_with_method_mapping():
    """One route per method mapping, at the concatenated path, on the real method.

    Previously the class-level ``@RequestMapping`` was attached to whatever the next
    ``public``/``private`` line named - on a real controller that is the
    ``public static final Logger`` field, so the controller emitted a route on a
    nonexistent ``getLogger`` handler and the method-level route was recorded
    *without* its prefix, i.e. at an address no caller uses.
    """
    result = _extract("java", "OrderController.java", JAVA_FIXTURE)
    routes = _routes(result)

    assert routes == {
        ("GET", "/api/v1/orderservice/orders"): "com.example.api.OrderController.listOrders",
        ("POST", "/api/v1/orderservice/orders"): "com.example.api.OrderController.createOrder",
    }
    handlers = {r.handler_qualified_name for r in result.routes}
    assert not any("getLogger" in h for h in handlers)
    # The prefix alone is not a route: nothing handles it.
    assert "/api/v1/orderservice" not in {r.path for r in result.routes}


def test_bare_request_mapping_is_all_verbs_not_get():
    """Spring's ``@RequestMapping`` default is every method, not GET.

    ``ALL`` is what the linker's ``_methods_match`` already treats as a wildcard, so
    recording GET made a POST caller miss a route that would in fact serve it.
    """
    result = _extract(
        "java",
        "C.java",
        """
package p;
@RequestMapping("/api")
class C {
    @RequestMapping("/x")
    public void anyVerb() {}
    @RequestMapping(value = "/y", method = RequestMethod.PUT)
    public void onlyPut() {}
}
""",
    )
    assert _routes(result) == {
        ("ALL", "/api/x"): "p.C.anyVerb",
        ("PUT", "/api/y"): "p.C.onlyPut",
    }


def test_spring_route_survives_a_class_with_no_prefix():
    """A controller without a type-level mapping keeps the method path as-is."""
    result = _extract(
        "java",
        "C.java",
        """
package p;
class C {
    @GetMapping("/welcome")
    public String home() { return "hi"; }
}
""",
    )
    assert _routes(result) == {("GET", "/welcome"): "p.C.home"}


# --- RestTemplate: multi-line call with a variable URL --------------------


def test_resttemplate_multiline_call_with_variable_url_resolves_the_service():
    """The shape that matched 1 of 146 real call sites.

    Three things defeat a line regex here and all three are exercised: ``.exchange(``
    and the URL are on different lines; the first argument starts with an identifier
    rather than a quote; and the callee's identity is not in the URL at all - it is
    the argument to ``getServiceUrl`` one line earlier.
    """
    result = _extract("java", "OrderController.java", JAVA_FIXTURE)
    assert len(result.client_calls) == 1
    call = result.client_calls[0]
    assert call.url_pattern == "http://ts-basic-service/api/v1/basicservice/basic/travel"
    # The verb comes from `HttpMethod.POST`, argument 2 - not from the method name.
    assert call.method == "POST"
    assert call.caller_qualified_name == "com.example.api.OrderController.createOrder"


def test_unresolvable_url_segments_become_route_style_parameters():
    """A value we cannot follow reads as ``{name}``, not as a dropped call.

    ``{name}`` is exactly the shape the route index and the linker normalize to a
    single-segment wildcard, so a partially-resolved URL still matches its route.
    """
    result = _extract(
        "java",
        "S.java",
        """
package p;
class S {
    public void get(String orderId) {
        String base = url("ts-order-service");
        restTemplate.exchange(base + "/api/v1/orders/" + orderId, HttpMethod.GET, e, r);
    }
    private String url(String n) { return "http://" + n; }
}
""",
    )
    assert len(result.client_calls) == 1
    assert (
        result.client_calls[0].url_pattern
        == "http://ts-order-service/api/v1/orders/{orderId}"
    )


def test_url_bindings_do_not_leak_between_methods():
    """A local in one method must not resolve a call in another.

    Real controllers reuse a name like ``requestUrl`` in several methods; a
    file-flat symbol table answers with another method's target, which is a *wrong*
    edge rather than a missing one.
    """
    result = _extract(
        "java",
        "S.java",
        """
package p;
class S {
    public void a() {
        String requestUrl = url("ts-travel-service") + "/api/v1/travelservice/trips";
        restTemplate.exchange(requestUrl, HttpMethod.GET, e, r);
    }
    public void b() {
        String requestUrl = url("ts-order-service") + "/api/v1/orderservice/orders";
        restTemplate.exchange(requestUrl, HttpMethod.POST, e, r);
    }
    private String url(String n) { return "http://" + n; }
}
""",
    )
    by_caller = {c.caller_qualified_name: c.url_pattern for c in result.client_calls}
    assert by_caller == {
        "p.S.a": "http://ts-travel-service/api/v1/travelservice/trips",
        "p.S.b": "http://ts-order-service/api/v1/orderservice/orders",
    }


def test_exchange_on_a_non_template_receiver_is_not_an_http_call():
    """``exchange`` is a common word; only a template-ish receiver makes it HTTP."""
    result = _extract(
        "java",
        "S.java",
        """
package p;
class S {
    public void trade() {
        stockMarket.exchange("AAPL", HttpMethod.GET, e, r);
    }
}
""",
    )
    assert result.client_calls == []


# --- Feign: the target service is declared, not parsed out of a URL -------
# Train Ticket contains **zero** ``@FeignClient`` annotations (it is RestTemplate
# throughout), so these fixtures are the only evidence the mechanism works.


FEIGN_JAVA = """
package com.example.order;

@FeignClient(name = "payment-service", path = "/api/v1")
public interface PaymentClient {

    @GetMapping("/payment/{id}")
    Payment getPayment(@PathVariable String id);

    @PostMapping(value = "/payment")
    Payment charge(@RequestBody ChargeRequest request);
}
"""

FEIGN_KOTLIN = """
package com.example.order

@FeignClient("user-service")
interface UserClient {
    @GetMapping("/api/v1/users/{id}")
    fun getUser(@PathVariable id: String): User
}
"""


def test_feign_interface_yields_client_calls_addressing_the_declared_service():
    """``@FeignClient`` names its target outright, so identity needs no URL parsing.

    The service comes from the annotation and the path from the type-level ``path``
    concatenated with the method mapping - the same composition Spring applies to a
    controller, in the outbound direction.
    """
    result = _extract("java", "src/com/example/order/PaymentClient.java", FEIGN_JAVA)

    by_caller = {
        c.caller_qualified_name: (c.method, c.url_pattern) for c in result.client_calls
    }
    assert by_caller == {
        "com.example.order.PaymentClient.getPayment": (
            "GET",
            "http://payment-service/api/v1/payment/{id}",
        ),
        "com.example.order.PaymentClient.charge": (
            "POST",
            "http://payment-service/api/v1/payment",
        ),
    }
    assert {c.client_type for c in result.client_calls} == {"feign"}


def test_feign_match_template_names_the_service_method_and_path():
    """The seam resolves as an HTTP contract, identical in shape to a parsed call."""
    result = _extract("java", "PaymentClient.java", FEIGN_JAVA)
    match = next(
        c.to_match()
        for c in result.client_calls
        if c.caller_qualified_name.endswith("getPayment")
    )

    assert (match.mechanism, match.service, match.method, match.path) == (
        "http",
        "payment-service",
        "GET",
        "/api/v1/payment/{id}",
    )


def test_feign_interface_exposes_no_routes():
    """A mapping on a Feign method is an *outbound* contract, never a served one.

    Without this the caller's own space publishes ``GET /api/v1/payment/{id}`` as a
    route it serves - a phantom endpoint, and a candidate other spaces' calls can
    then resolve against.
    """
    result = _extract("java", "PaymentClient.java", FEIGN_JAVA)
    assert result.routes == []
    assert [c for c in result.components if c.type == "route"] == []


def test_feign_positional_service_name_is_the_service_not_a_path():
    """``@FeignClient("user-service")`` - the bare value names the service.

    ``value`` means the path on a Spring mapping and the *service* on
    ``@FeignClient``, which is why the two cannot share one argument set.
    """
    result = _extract("kotlin", "UserClient.kt", FEIGN_KOTLIN)
    assert [(c.method, c.url_pattern) for c in result.client_calls] == [
        ("GET", "http://user-service/api/v1/users/{id}")
    ]
    assert result.routes == []


def test_feign_request_mapping_without_a_verb_declares_no_outbound_call():
    """A caller issues one verb, so a mapping naming none is not a contract.

    ``ALL`` is a wildcard on the *route* side only; on the call side
    ``_methods_match`` compares the caller's verb literally, so an ``ALL`` call
    would match nothing at all.
    """
    result = _extract(
        "java",
        "C.java",
        """
package p;
@FeignClient("basic-service")
interface BasicClient {
    @RequestMapping(value = "/query", method = RequestMethod.POST)
    Basic query(@RequestBody Q q);
    @RequestMapping("/noverb")
    Basic noVerb();
}
""",
    )
    assert [(c.method, c.url_pattern) for c in result.client_calls] == [
        ("POST", "http://basic-service/query")
    ]


def test_a_mapping_outside_a_feign_client_is_still_a_route():
    """The switch is the ``@FeignClient`` annotation, not the fact of an interface.

    An interface can legitimately declare a Spring MVC contract the implementing
    class serves, so suppressing routes for every interface would lose real routes.
    """
    result = _extract(
        "java",
        "C.java",
        """
package p;
@RequestMapping("/api")
interface OrderApi {
    @GetMapping("/orders")
    List<Order> list();
}
""",
    )
    assert _routes(result) == {("GET", "/api/orders"): "p.OrderApi.list"}
    assert result.client_calls == []


# --- JS/Express false positives -------------------------------------------


@pytest.mark.parametrize(
    "source,why",
    [
        ("app.set('view engine', 'pug');", "app.set is a config write"),
        ("app.use('/api/v1', router);", "app.use mounts a sub-router"),
        ("app.use(function (req, res, next) { next(); });", "app.use adds middleware"),
        ("const env = req.app.get('env');", "one-arg app.get is the settings getter"),
        ("app.listen(3000, cb);", "listen binds a port"),
    ],
)
def test_express_non_route_calls_produce_no_route(source, why):
    assert _extract("javascript", "app.js", source).routes == [], why


def test_express_handler_is_the_last_argument_never_the_middleware():
    """``app.get(path, mw1, mw2, handler)`` binds the handler, not a middleware.

    The line regex took the first identifier after the path, so a route with any
    middleware was always attributed to the middleware.
    """
    result = _extract(
        "javascript",
        "routes/index.jsx",
        """
app.get('/users', authMiddleware, rateLimit, getUsers);
function authMiddleware(req, res, next) { next(); }
function rateLimit(req, res, next) { next(); }
function getUsers(req, res) { res.json([]); }
""",
    )
    assert _routes(result) == {("GET", "/users"): "routes.index.getUsers"}


def test_jsx_module_prefix_is_not_mangled():
    """``routes/index.jsx`` is module ``routes.index``.

    A naive ``.replace('.js', '')`` turned it into ``routes.indexx``, so the handler
    ID could not match its component even when the route was right; ``.mjs``/``.cjs``
    were never stripped at all.
    """
    for path, expected in [
        ("routes/index.jsx", "routes.index"),
        ("routes/index.mjs", "routes.index"),
        ("routes/index.cjs", "routes.index"),
    ]:
        result = _extract(
            "javascript",
            path,
            "app.get('/x', getX);\nfunction getX(req, res) {}\n",
        )
        assert _routes(result) == {("GET", "/x"): f"{expected}.getX"}


def test_inline_anonymous_handler_is_named_after_its_route():
    """An inline handler has no AST identity, so the seam is flagged, not faked.

    The route is real and is emitted; the synthetic handler name is deliberately
    *not* a component, which is what makes the ingest-time integrity check count it
    instead of letting a dangling edge pass as resolved.
    """
    result = _extract(
        "javascript",
        "bin/router.js",
        "router.post('/users/:id', function (req, res) { res.end(); });",
    )
    assert len(result.routes) == 1
    route = result.routes[0]
    assert (route.method, route.path) == ("POST", "/users/:id")
    assert route.handler_qualified_name not in {c.qualified_name for c in result.components}


# --- NestJS controller decorators ------------------------------------------


def test_nestjs_decorators_declare_prefixed_routes():
    result = _extract("typescript", "src/orders/orders.controller.ts", NESTJS_FIXTURE)
    assert _routes(result) == {
        ("GET", "/orders/:id"): "src.orders.orders.controller.OrdersController.findOne",
        ("POST", "/orders"): "src.orders.orders.controller.OrdersController.create",
        ("GET", "/orders"): "src.orders.orders.controller.OrdersController.list",
    }
    assert {r.framework for r in result.routes} == {"nestjs"}


def test_nestjs_non_mapping_decorators_declare_no_route():
    """``@Injectable`` is not a controller and ``@Cron`` is a schedule, not a verb."""
    result = _extract(
        "typescript",
        "src/jobs/cleanup.service.ts",
        """
@Injectable()
export class CleanupService {
  @Cron('* * * * *') sweep() { return 1; }
}
""",
    )
    assert result.routes == []


# --- JAX-RS, Micronaut, Vert.x and WebFlux functional ----------------------


def test_jaxrs_class_path_prefixes_verb_annotated_methods():
    """``@PathParam`` on a parameter and ``@Path`` on a field are not routes."""
    result = _extract("java", "src/main/java/com/example/api/OrdersResource.java", JAXRS_FIXTURE)
    assert _routes(result) == {
        ("GET", "/orders/{id}"): "com.example.api.OrdersResource.get",
        ("GET", "/orders"): "com.example.api.OrdersResource.list",
        ("POST", "/orders/bulk"): "com.example.api.OrdersResource.bulk",
        ("ALL", "/orders/items"): "com.example.api.OrdersResource.items",
    }
    assert {r.framework for r in result.routes} == {"jaxrs"}


def test_micronaut_controller_prefixes_its_mapping_annotations():
    result = _extract(
        "java", "src/main/java/com/example/api/PaymentsController.java", MICRONAUT_FIXTURE
    )
    assert _routes(result) == {
        ("GET", "/payments/{id}"): "com.example.api.PaymentsController.show",
        ("POST", "/payments/refunds"): "com.example.api.PaymentsController.refund",
        ("PUT", "/payments/{id}"): "com.example.api.PaymentsController.update",
        ("GET", "/payments"): "com.example.api.PaymentsController.all",
    }
    assert {r.framework for r in result.routes} == {"micronaut"}


def test_vertx_router_chains_name_the_owner_method():
    """A verb call with no ``.handler(...)`` and a ``.handler`` on a non-router
    receiver declare nothing."""
    result = _extract("java", "src/main/java/com/example/api/OrdersVerticle.java", VERTX_FIXTURE)
    assert _routes(result) == {
        ("GET", "/orders/:id"): "com.example.api.OrdersVerticle.getOrder",
        ("POST", "/orders"): "com.example.api.OrdersVerticle.createOrder",
        ("ALL", "/health"): "com.example.api.OrdersVerticle.health",
    }
    assert {r.framework for r in result.routes} == {"vertx"}


def test_webflux_functional_routes_name_the_owner_method():
    """A predicate ``GET("/x")`` standing alone, or inside ``route(...)``, is not
    a route of its own."""
    result = _extract("java", "src/main/java/com/example/api/OrdersRouter.java", WEBFLUX_FIXTURE)
    assert _routes(result) == {
        ("GET", "/shipments/{id}"): "com.example.api.OrdersRouter.shipment",
        ("POST", "/shipments"): "com.example.api.OrdersRouter.ship",
        ("GET", "/legacy"): "com.example.api.OrdersRouter.legacyShipments",
    }
    assert {r.framework for r in result.routes} == {"webflux"}
    assert len(result.routes) == 3


def test_kotlin_jaxrs_resource_routes():
    result = _extract("kotlin", "src/main/kotlin/InvoicesResource.kt", KT_JAXRS_FIXTURE)
    assert _routes(result) == {
        ("GET", "/invoices/{id}"): "com.example.api.InvoicesResource.get",
        ("POST", "/invoices"): "com.example.api.InvoicesResource.create",
    }
    assert {r.framework for r in result.routes} == {"jaxrs"}


def test_kotlin_micronaut_controller_routes():
    result = _extract(
        "kotlin",
        "src/main/kotlin/PaymentsController.kt",
        """
package com.example.api

@Controller("/payments")
class PaymentsController {
    @Get(uri = "/{id}")
    fun show(id: String): String = id

    @Get
    fun all(): String = ""
}
""",
    )
    assert _routes(result) == {
        ("GET", "/payments/{id}"): "com.example.api.PaymentsController.show",
        ("GET", "/payments"): "com.example.api.PaymentsController.all",
    }
    assert {r.framework for r in result.routes} == {"micronaut"}


# --- Kotlin call-style and infix routes: Ktor, Javalin, http4k -------------

KTOR_FIXTURE = """
fun Application.module() {
    routing {
        get("/health") { call.respondText("ok") }
        route("/orders") {
            get("/{id}") { call.respond(find(call.parameters["id"])) }
            post { call.respond(create()) }
        }
    }
}
"""


def test_ktor_routing_dsl_with_nested_prefix():
    routes = _routes(_extract("kotlin", "src/main/kotlin/App.kt", KTOR_FIXTURE))
    assert set(routes) == {("GET", "/health"), ("GET", "/orders/{id}"), ("POST", "/orders")}


def test_ktor_routes_are_ktor_and_nested_route_blocks_accumulate():
    """``routing``/``authenticate`` add no prefix; ``route`` blocks nest."""
    result = _extract(
        "kotlin",
        "src/main/kotlin/App.kt",
        """
package p

fun Application.module() {
    install(ContentNegotiation) { json() }
    routing {
        authenticate {
            get("/me") { call.respond(me()) }
        }
        route("/api") {
            route("/v1") {
                delete("/orders/{id}") { call.respond(drop()) }
            }
        }
    }
}
""",
    )
    assert set(_routes(result)) == {("GET", "/me"), ("DELETE", "/api/v1/orders/{id}")}
    assert {r.framework for r in result.routes} == {"ktor"}


def test_ktor_method_reference_handler_is_named_in_the_owner():
    result = _extract(
        "kotlin",
        "src/main/kotlin/App.kt",
        """
package p

fun Application.module() {
    routing {
        get("/ping", ::ping)
    }
}

fun ping() {}
""",
    )
    assert _routes(result) == {("GET", "/ping"): "p.ping"}


def test_kotlin_calls_that_are_not_routes_yield_none():
    """A map lookup, an HTTP client call - even one with a configuring lambda -
    and a non-path first argument declare nothing."""
    result = _extract(
        "kotlin",
        "src/main/kotlin/S.kt",
        """
fun f() {
    val v = map.get("key")
    client.get("http://x")
    httpClient.get("/remote") { header("X", "1") }
    get("key") { it }
}
""",
    )
    assert result.routes == []


JAVALIN_KT_FIXTURE = """
fun main() {
    val app = Javalin.create()
    app.get("/x") { ctx -> ctx.result("ok") }
}
"""


def test_javalin_route_in_kotlin():
    result = _extract("kotlin", "src/main/kotlin/Main.kt", JAVALIN_KT_FIXTURE)
    assert set(_routes(result)) == {("GET", "/x")}
    assert {r.framework for r in result.routes} == {"javalin"}


def test_javalin_identifier_handler_in_kotlin():
    """``app.get("/x", myHandler)``: the identifier is the handler; a one-argument
    ``map.get("key")`` and an index ``list.get(0, 1)`` are not routes."""
    result = _extract(
        "kotlin",
        "src/main/kotlin/Main.kt",
        """
package p

val app = Javalin.create().get("/x", myHandler)
val v = map.get("key")
val w = list.get(0, 1)
""",
    )
    assert _routes(result) == {("GET", "/x"): "p.myHandler"}
    assert {r.framework for r in result.routes} == {"javalin"}

HTTP4K_FIXTURE = """
package com.example.api

fun app(): HttpHandler = routes(
    "/health" bind GET to health,
    "/orders" bind Method.POST to { req: Request -> Response(CREATED) },
    "/status" bind GET to ::status,
    "/static" bind assets,
)

fun status(request: Request): Response = Response(OK)
"""


def test_http4k_bind_to_routes():
    """One route per outer ``to``; a ``bind`` with no verb answers every verb;
    ``routes(...)`` adds no prefix."""
    result = _extract("kotlin", "src/main/kotlin/App.kt", HTTP4K_FIXTURE)
    assert _routes(result) == {
        ("GET", "/health"): "com.example.api.app.health",
        ("POST", "/orders"): "com.example.api.app.post_orders",
        ("GET", "/status"): "com.example.api.status",
        ("ALL", "/static"): "com.example.api.app.assets",
    }
    assert {r.framework for r in result.routes} == {"http4k"}
    assert len(result.routes) == 4


def test_http4k_nested_routes_inherit_the_bind_path():
    """``"/p" bind routes(...)`` mounts a sub-router: no route of its own, and
    the routes inside it sit under ``/p``, level by level."""
    one = _extract(
        "kotlin",
        "src/main/kotlin/App.kt",
        'package p\n\nval app = routes("/p" bind routes("/x" bind GET to h))\n',
    )
    assert _routes(one) == {("GET", "/p/x"): "p.h"}
    two = _extract(
        "kotlin",
        "src/main/kotlin/App.kt",
        'package p\n\nval app = "/a" bind routes("/b" bind routes("/c" bind GET to h))\n',
    )
    assert _routes(two) == {("GET", "/a/b/c"): "p.h"}
    assert {r.framework for r in one.routes + two.routes} == {"http4k"}

def test_a_pair_or_a_bare_bind_is_not_an_http4k_route():
    result = _extract(
        "kotlin",
        "src/main/kotlin/S.kt",
        """
val pair = "/x" to handler
val predicate = "/y" bind GET
val word = "key" bind value
""",
    )
    assert result.routes == []


@pytest.mark.xfail(
    strict=True,
    reason=(
        "tree-sitter-kotlin 1.1.0: a class carrying two or more annotations, followed"
        " by another declaration, parses as an annotated_expression over infix"
        " expressions (`class` and the name become identifiers) - no class_declaration"
        " and no ERROR node, so there is no class to read a prefix from"
    ),
)
def test_two_annotation_class_followed_by_a_declaration_keeps_its_prefix():
    result = _extract(
        "kotlin",
        "src/main/kotlin/C.kt",
        """
@RestController @RequestMapping("/orders") class C { @GetMapping("/x") fun f() {} }
data class D(val x: Int)
""",
    )
    assert set(_routes(result)) == {("GET", "/orders/x")}


# --- JAX-RS verb annotations with an argument are clients, not routes -------


def test_a_retrofit_interface_declares_no_routes():
    """Retrofit writes ``@GET("users/{id}")``; JAX-RS's ``@GET`` takes no argument."""
    kotlin = _extract(
        "kotlin",
        "src/main/kotlin/GitHubService.kt",
        """
interface GitHubService {
    @GET("users/{user}/repos")
    fun listRepos(@Path("user") user: String): Call<List<Repo>>
}
""",
    )
    java = _extract(
        "java",
        "GitHubService.java",
        """
public interface GitHubService {
    @GET("users/{user}/repos")
    Call<List<Repo>> listRepos(@Path("user") String user);
}
""",
    )
    assert kotlin.routes == []
    assert java.routes == []


def test_a_vertx_style_chain_on_a_client_is_not_a_route():
    result = _extract(
        "java",
        "C.java",
        """
class C {
    void f() {
        client.get("/remote").handler(r -> {});
        webClient.get("/other").handler(r -> {});
    }
}
""",
    )
    assert result.routes == []


def test_a_spring_controller_bean_name_is_not_a_route_prefix():
    """Spring's ``@Controller("name")`` names a bean; the prefix is still the
    ``@RequestMapping`` beside it."""
    result = _extract(
        "java",
        "C.java",
        """
package p;
@Controller("orderBean")
@RequestMapping("/orders")
class C {
    @GetMapping("/{id}") public String get() { return ""; }
}
""",
    )
    assert _routes(result) == {("GET", "/orders/{id}"): "p.C.get"}


def test_call_style_handlers_other_than_this_are_scope_qualified_or_anonymous():
    """``Type::fn`` keeps the scope qualification (it may dangle and is counted);
    a lambda is anonymous and named after its route."""
    result = _extract(
        "java",
        "V.java",
        """
package p;
class V {
    void start() {
        router.get("/a").handler(Handlers::list);
        router.post("/b").handler(ctx -> ctx.end());
        builder.PUT("/c", req -> ok().build());
    }
}
""",
    )
    assert _routes(result) == {
        ("GET", "/a"): "p.V.start.list",
        ("POST", "/b"): "p.V.start.post_b",
        ("PUT", "/c"): "p.V.start.put_c",
    }
    assert {r.framework for r in result.routes} == {"vertx", "webflux"}


# --- Python false positives ------------------------------------------------


@pytest.mark.parametrize(
    "decorator",
    ['@app.middleware("http")', '@app.on_event("startup")', '@app.exception_handler(404)'],
)
def test_fastapi_lifecycle_decorators_are_not_routes(decorator):
    """These register an interception hook; no caller can address them."""
    result = _extract(
        "python", "main.py", f"{decorator}\nasync def hook(a, b):\n    pass\n"
    )
    assert result.routes == []


def test_python_handler_after_a_class_is_not_qualified_into_it():
    """``current_class`` was never cleared on dedent.

    So every module-level handler after the first class in a file was misqualified -
    the detector emitted ``app.main.Config.get_user`` where the AST emits
    ``app.main.get_user``.
    """
    result = _extract(
        "python",
        "app/main.py",
        """
class Config:
    debug = True

@app.get('/users/{user_id}')
def get_user(user_id):
    return {}
""",
    )
    assert _routes(result) == {("GET", "/users/{user_id}"): "app.main.get_user"}


def test_flask_methods_list_yields_one_route_per_verb():
    result = _extract(
        "python",
        "app.py",
        "@app.route('/api/users', methods=['GET', 'POST'])\ndef users():\n    pass\n",
    )
    assert _routes(result) == {
        ("GET", "/api/users"): "app.users",
        ("POST", "/api/users"): "app.users",
    }


def test_django_route_binds_the_view_argument_and_gets_a_leading_slash():
    """``path()`` binds *its own* view, and Django paths omit the leading ``/``.

    The old detector only landed a route when a ``def`` followed in the same file, so
    a real ``urls.py`` yielded nothing while a mixed file bound the last ``path()``
    to an unrelated function; and a path with no leading ``/`` can never match a
    call path.

    The trailing slash is dropped for the same reason the linker's ``_normalize_path``
    drops it: ``/users/`` and ``/users`` are one endpoint, and normalizing at
    detection time means both sides of the join already agree.
    """
    result = _extract(
        "python",
        "app/urls.py",
        """
def index(request):
    return None

def detail(request, pk):
    return None

urlpatterns = [
    path('users/', index),
    path('users/<int:pk>/', detail),
]
""",
    )
    assert _routes(result) == {
        ("ALL", "/users"): "app.urls.index",
        ("ALL", "/users/<int:pk>"): "app.urls.detail",
    }


# --- aiohttp, Sanic, Starlette, Tornado and DRF -----------------------------


def test_aiohttp_router_registrations_and_route_table_decorators():
    result = _extract("python", "svc/aio.py", AIOHTTP_FIXTURE)
    assert _routes(result) == {
        ("GET", "/aio/status"): "svc.aio.aio_status",
        ("GET", "/aio/items"): "svc.aio.aio_list",
        ("DELETE", "/aio/items/{id}"): "svc.aio.aio_delete",
        ("POST", "/aio/items"): "svc.aio.aio_create",
    }
    assert {r.framework for r in result.routes} == {"aiohttp"}


def test_sanic_decorators_blueprint_prefix_and_handler_first_add_route():
    result = _extract("python", "svc/server.py", SANIC_FIXTURE)
    assert _routes(result) == {
        ("GET", "/health"): "svc.server.sanic_health",
        ("POST", "/orders"): "svc.server.sanic_create",
        ("GET", "/orders/<order_id>"): "svc.server.sanic_show",
        ("GET", "/reports"): "svc.server.sanic_report",
        ("POST", "/reports"): "svc.server.sanic_report",
        ("GET", "/ping"): "svc.server.sanic_ping",
    }
    assert {r.framework for r in result.routes} == {"sanic"}


def test_starlette_routes_under_a_mount_and_no_websocket_route():
    result = _extract("python", "svc/star.py", STARLETTE_FIXTURE)
    assert _routes(result) == {
        ("GET", "/"): "svc.star.star_home",
        ("GET", "/users"): "svc.star.star_users",
        ("POST", "/users"): "svc.star.star_users",
        ("GET", "/users/{user_id}"): "svc.star.star_user",
    }
    assert {r.framework for r in result.routes} == {"starlette"}


def test_tornado_handler_tables_and_url_specs_name_the_handler_class():
    """A table built inside ``make_app()`` still names module-level classes, and
    regex groups become path parameters."""
    result = _extract("python", "svc/tornado_app.py", TORNADO_FIXTURE)
    assert _routes(result) == {
        ("ALL", "/"): "svc.tornado_app.TornadoMainHandler",
        ("ALL", "/orders/{order_id}"): "svc.tornado_app.TornadoOrderHandler",
        ("ALL", "/items/{param}"): "svc.tornado_app.TornadoItemHandler",
        ("ALL", "/health"): "svc.tornado_app.TornadoHealthHandler",
    }
    assert {r.framework for r in result.routes} == {"tornado"}


def test_drf_router_registrations_and_actions_of_registered_viewsets():
    result = _extract("python", "svc/urls.py", DRF_FIXTURE)
    assert _routes(result) == {
        ("ALL", "/orders"): "svc.urls.OrderViewSet",
        ("ALL", "/orders/{pk}"): "svc.urls.OrderViewSet",
        ("POST", "/orders/{pk}/cancel"): "svc.urls.OrderViewSet.cancel",
        ("GET", "/orders/recent-orders"): "svc.urls.OrderViewSet.recent",
        ("ALL", "/invoices"): "svc.urls.InvoiceViewSet",
        ("ALL", "/invoices/{pk}"): "svc.urls.InvoiceViewSet",
    }
    assert {r.framework for r in result.routes} == {"drf"}


@pytest.mark.parametrize(
    "source",
    [
        # A path-like tuple in a plain list is data, not a Tornado handler table.
        'STATIC_DIRS = [("/tmp", path)]\n',
        # A registration with no ViewSet registers nothing.
        "router.register(r'drafts')\n",
        # An action on a ViewSet no router in the file registers has no prefix.
        (
            "class DraftViewSet(ViewSet):\n"
            "    @action(detail=True)\n"
            "    def publish(self, request, pk=None):\n"
            "        return None\n"
        ),
        # An aiohttp add_route whose verb is not a literal names no verb; it is not
        # Sanic's handler-first add_route either.
        "from aiohttp import hdrs\napp.router.add_route(hdrs.METH_GET, '/x', h)\n",
        "app.router.add_route(verb, '/x', h)\n",
        # Only Application's handlers= keyword is a handler table.
        (
            "import tornado.web\n"
            "tornado.web.Application(static_handler_args=[('/s', X)])\n"
        ),
        # A websocket endpoint is not an HTTP route.
        (
            "from starlette.routing import WebSocketRoute\n"
            "async def ws(websocket):\n    return None\n"
            "routes = [WebSocketRoute('/ws', ws)]\n"
        ),
    ],
)
def test_python_shapes_that_are_not_routes(source):
    assert _routes(_extract("python", "svc/a.py", source)) == {}


# --- PHP: Slim ---------------------------------------------------------------


def test_slim_routes_groups_map_and_handler_forms():
    result = _extract("php", "src/OfficeController.php", PHP_FIXTURE + SLIM_FIXTURE)
    assert _routes(result) == {
        ("GET", "/api/v1/offices"): "App.OfficeController.index",
        ("GET", "/slim/orders"): "App.OrdersController.list",
        ("GET", "/slim/orders/bulk"): "App.OrdersController.create",
        ("POST", "/slim/orders/bulk"): "App.OrdersController.create",
        ("GET", "/slim/v1/orders/{id}"): "App.OrdersController.show",
        ("DELETE", "/slim/v1/admin/orders/{id}"): "App.OrdersController.remove",
        ("GET", "/slim/health"): "App.HealthAction.__invoke",
    }
    assert {r.framework for r in result.routes if r.path.startswith("/slim")} == {"slim"}


def _php_routes(body: str) -> dict:
    return _routes(_extract("php", "routes.php", "<?php\n" + body))


def test_slim_handler_forms_keep_only_the_last_namespace_segment():
    routes = _php_routes(
        "$app->get('/a', [\\App\\Http\\OrdersController::class, 'list']);\n"
        "$app->get('/b', \\App\\Http\\HealthAction::class);\n"
        "$app->get('/c', 'OrdersController:show');\n"
        "$app->get('/d', 'OrdersController@index');\n"
    )
    assert routes == {
        ("GET", "/a"): "OrdersController.list",
        ("GET", "/b"): "HealthAction.__invoke",
        ("GET", "/c"): "OrdersController.show",
        ("GET", "/d"): "OrdersController.index",
    }


def test_slim_closure_handler_is_anonymous():
    assert _php_routes("$app->get('/x', function ($req, $res) { return $res; });\n") == {
        ("GET", "/x"): "get_x",
    }


def test_slim_route_collector_proxy_parameter_registers_slim_routes():
    result = _extract(
        "php",
        "routes.php",
        "<?php\n"
        "$app->group('/p', function (RouteCollectorProxy $r) {\n"
        "    $r->post('/y', [OrdersController::class, 'create']);\n"
        "});\n",
    )
    assert _routes(result) == {("POST", "/p/y"): "OrdersController.create"}
    assert {r.framework for r in result.routes} == {"slim"}


def test_laravel_receivers_stay_laravel():
    result = _extract(
        "php",
        "routes.php",
        "<?php\n"
        "$router->get('/a', 'UserController@index');\n"
        "Route::post('/b', 'UserController@store');\n",
    )
    assert _routes(result) == {
        ("GET", "/a"): "UserController.index",
        ("POST", "/b"): "UserController.store",
    }
    assert {r.framework for r in result.routes} == {"laravel"}


@pytest.mark.parametrize(
    "body",
    [
        "$app->add($middleware);\n",
        "$app->run();\n",
        # No handler: not a registration.
        "$app->get('/x');\n",
        # A group is a prefix, not a route of its own.
        "$app->group('/p', function (RouteCollectorProxy $group) {});\n",
        # A verb list that is not a literal names no verb.
        "$app->map($verbs, '/x', [OrdersController::class, 'list']);\n",
        "$app->map([$verb], '/x', [OrdersController::class, 'list']);\n",
    ],
)
def test_php_shapes_that_are_not_slim_routes(body):
    assert _php_routes(body) == {}


def test_flask_blueprint_url_prefix_prefixes_its_decorators():
    result = _extract(
        "python",
        "svc/users.py",
        "from flask import Blueprint\n"
        "bp = Blueprint('users', __name__, url_prefix='/users')\n"
        "@bp.route('/<user_id>')\n"
        "def get_user(user_id):\n"
        "    return None\n",
    )
    assert _routes(result) == {("GET", "/users/<user_id>"): "svc.users.get_user"}
    assert {r.framework for r in result.routes} == {"flask"}


def test_registered_python_handlers_are_named_import_aware():
    """An imported handler carries the module it was imported from; a dotted name
    off something not imported keeps today's scope-qualified fallback."""
    result = _extract(
        "python",
        "svc/app.py",
        "from .handlers import main\n"
        "from pkg import handlers\n"
        "from . import views as v\n"
        "import views\n"
        "app.router.add_get('/a', main)\n"
        "app.router.add_get('/b', handlers.list_all)\n"
        "app.router.add_get('/c', v.detail)\n"
        "app.router.add_get('/d', views.index)\n"
        "app.router.add_get('/e', other.thing)\n",
    )
    assert _routes(result) == {
        ("GET", "/a"): "svc.handlers.main",
        ("GET", "/b"): "pkg.handlers.list_all",
        ("GET", "/c"): "svc.views.detail",
        ("GET", "/d"): "views.index",
        ("GET", "/e"): "svc.app.thing",
    }


# --- backwards compatibility ------------------------------------------------


def test_extract_from_file_still_returns_components_and_edges():
    """The two-tuple contract is unchanged; seams are additive."""
    extractor = get_extractor("java")
    components, edges = extractor.extract_from_file(
        "OrderController.java", "sp", JAVA_FIXTURE.encode()
    )
    result = extractor.extract_all("OrderController.java", "sp", JAVA_FIXTURE.encode())
    assert [c.id for c in components] == [c.id for c in result.components]
    assert len(edges) == len(result.edges)


# --- a host from an unresolvable name is a seam naming its variable ---
# Same shapes as the fixtures above, with the base URL taken from a parameter the
# string resolver cannot follow - so the AST pass renders the host as `{url}`.

PLACEHOLDER_HOST_FIXTURES = {
    "java": ("S.java", """
package p;
class S {
    public void get(String url) {
        restTemplate.exchange(url + "/api/v1/orders", HttpMethod.GET, e, r);
    }
}
""", "{url}"),
    "kotlin": ("S.kt", """
package p
class S(private val restTemplate: RestTemplate) {
    fun get(url: String): String {
        return restTemplate.getForObject(url + "/api/v1/orders", String::class.java)
    }
}
""", "{url}"),
    # PHP's AST renders the variable with its sigil; the variable it names is the
    # same `url` every other language yields.
    "php": ("S.php", """<?php
namespace App;
class S {
    public function index($url) {
        $client = new Client();
        return $client->request("GET", $url . "/api/v1/orders");
    }
}
""", "{$url}"),
    "python": ("s.py", """
def get(url):
    return requests.get(url + "/api/v1/orders")
""", "{url}"),
    "javascript": ("s.js", """
function get(url) {
    return axios.get(url + '/api/v1/orders');
}
""", "{url}"),
    "typescript": ("s.ts", """
export async function get(url: string) {
    return fetch(url + '/api/v1/orders', {method: 'GET'});
}
""", "{url}"),
}

#: Registered languages that make no outbound HTTP call by construction: the
#: Terraform extractors (HCL and its JSON syntax) describe infrastructure and emit
#: no client calls, so there is no placeholder host for them to keep.
_NO_HTTP_CLIENTS = {"terraform", "terraform-json"}

#: Derived from the registry, not listed: a newly registered HTTP-capable language
#: lands in this parametrization automatically, and fails until it has a fixture.
HTTP_LANGUAGES = sorted(
    cls.name for cls in registered_languages() if cls.name not in _NO_HTTP_CLIENTS
)


@pytest.mark.parametrize("language", HTTP_LANGUAGES)
def test_every_language_keeps_a_placeholder_host_as_its_variable(language):
    """Six languages, one change: the hole is kept by the shared host rule, not
    per extractor, so every language's placeholder call names its variable."""
    assert language in PLACEHOLDER_HOST_FIXTURES, (
        f"{language} is registered but has no placeholder-host fixture here"
    )
    path, source, placeholder = PLACEHOLDER_HOST_FIXTURES[language]
    [call] = _extract(language, path, source).client_calls
    match = call.to_match()

    assert match.service is None
    assert match.placeholder == placeholder
    assert match.variable == "url"


# --- a host read from configuration names the configuration key ---
# U1 keeps an unresolvable host as a hole naming its variable, but the variable it
# named was the *code identifier* (`{url}`). Where the code reads that value from
# configuration, the hole now names the configuration key, in the `${key}` shape
# Spring writes, so U2's rows (keyed the same way) can later resolve it.


def _java(member: str, use: str = "url") -> str:
    return f"""
package p;
{member}
    public void get() {{
        restTemplate.exchange({use} + "/api/v1/orders", HttpMethod.GET, e, r);
    }}
}}
"""


def _kotlin(head: str, body: str = "", use: str = "url") -> str:
    return f"""
package p
{head} {{
{body}
    fun get(): String {{
        return restTemplate.getForObject({use} + "/api/v1/orders", String::class.java)
    }}
}}
"""


def _python(prelude: str, read: str) -> str:
    return f"""{prelude}
def get():
    base = {read}
    return requests.get(base + "/api/v1/orders")
"""


def _js(read: str) -> str:
    return f"""
function get() {{
    const base = {read};
    return axios.get(base + '/api/v1/orders');
}}
"""


def _ts(read: str) -> str:
    return f"""
export async function get() {{
    const base = {read};
    return fetch(base + '/api/v1/orders', {{method: 'GET'}});
}}
"""


def _php(read: str) -> str:
    return f"""<?php
namespace App;
class S {{
    public function index() {{
        $base = {read};
        $client = new Client();
        return $client->request("GET", $base . "/api/v1/orders");
    }}
}}
"""


#: ``(language, path, source, key)`` - every accessor shape the brief's
#: per-language table names, one row each.
CONFIG_HOST_FIXTURES = [
    (
        "java",
        "S.java",
        _java('class S {\n    @Value("${station-service.url}") private String url;'),
        "station-service.url",
    ),
    (
        "java",
        "S.java",
        """
package p;
class S {
    S(@Value("${order-service.url}") String url) {
        restTemplate.exchange(url + "/api/v1/orders", HttpMethod.GET, e, r);
    }
}
""",
        "order-service.url",
    ),
    (
        "java",
        "S.java",
        _java("class S {", 'environment.getProperty("order.url")'),
        "order.url",
    ),
    (
        "java",
        "S.java",
        _java("class S {", 'env.getRequiredProperty("order.url")'),
        "order.url",
    ),
    ("java", "S.java", _java("class S {", 'System.getenv("ORDER_URL")'), "ORDER_URL"),
    (
        "java",
        "S.java",
        _java("class S {", 'System.getProperty("order.url")'),
        "order.url",
    ),
    (
        "java",
        "S.java",
        _java(
            '@ConfigurationProperties(prefix = "clients")\nclass S {\n    private String orderUrl;',
            "orderUrl",
        ),
        "clients.orderUrl",
    ),
    (
        "java",
        "S.java",
        _java(
            '@ConfigurationProperties("clients")\nclass S {\n    private String orderUrl;',
            "orderUrl",
        ),
        "clients.orderUrl",
    ),
    (
        "java",
        "S.java",
        _java(
            '@ConfigurationProperties(value = "clients")\nclass S {\n    private String orderUrl;',
            "orderUrl",
        ),
        "clients.orderUrl",
    ),
    (
        "kotlin",
        "S.kt",
        _kotlin(
            "class S(private val restTemplate: RestTemplate)",
            '    @Value("\\${station-service.url}") lateinit var url: String',
        ),
        "station-service.url",
    ),
    (
        "kotlin",
        "S.kt",
        _kotlin('class S(@Value("\\${order-service.url}") private val url: String)'),
        "order-service.url",
    ),
    (
        "kotlin",
        "S.kt",
        _kotlin("class S", use='System.getenv("ORDER_URL")'),
        "ORDER_URL",
    ),
    (
        "kotlin",
        "S.kt",
        _kotlin("class S", use='environment.config.property("order.url").getString()'),
        "order.url",
    ),
    (
        "kotlin",
        "S.kt",
        _kotlin(
            '@ConfigurationProperties(prefix = "clients")\nclass S',
            '    var orderUrl: String = ""',
            use="orderUrl",
        ),
        "clients.orderUrl",
    ),
    (
        "kotlin",
        "S.kt",
        _kotlin(
            '@ConfigurationProperties("clients")\nclass S(val orderUrl: String)',
            use="orderUrl",
        ),
        "clients.orderUrl",
    ),
    ("python", "s.py", _python("import os", 'os.environ["ORDER_URL"]'), "ORDER_URL"),
    (
        "python",
        "s.py",
        _python("import os", 'os.environ.get("ORDER_URL", "http://x")'),
        "ORDER_URL",
    ),
    (
        "python",
        "s.py",
        _python("import os", 'os.getenv("ORDER_URL", "http://x")'),
        "ORDER_URL",
    ),
    (
        "python",
        "s.py",
        _python("from os import environ", 'environ["ORDER_URL"]'),
        "ORDER_URL",
    ),
    (
        "python",
        "s.py",
        _python("from os import environ", 'environ.get("ORDER_URL")'),
        "ORDER_URL",
    ),
    (
        "python",
        "s.py",
        _python("from django.conf import settings", "settings.ORDER_URL"),
        "ORDER_URL",
    ),
    (
        "python",
        "s.py",
        _python("import django", "django.conf.settings.ORDER_URL"),
        "ORDER_URL",
    ),
    (
        "python",
        "s.py",
        _python("from decouple import config", 'config("ORDER_URL")'),
        "ORDER_URL",
    ),
    ("python", "s.py", _python("env = environ.Env()", 'env("ORDER_URL")'), "ORDER_URL"),
    ("javascript", "s.js", _js("process.env.ORDER_URL"), "ORDER_URL"),
    ("javascript", "s.js", _js('process.env["ORDER_URL"]'), "ORDER_URL"),
    ("javascript", "s.js", _js("config.get('clients.order.url')"), "clients.order.url"),
    ("javascript", "s.js", _js("import.meta.env.VITE_ORDER_URL"), "VITE_ORDER_URL"),
    ("typescript", "s.ts", _ts("process.env.ORDER_URL"), "ORDER_URL"),
    ("typescript", "s.ts", _ts("process.env['ORDER_URL']"), "ORDER_URL"),
    ("typescript", "s.ts", _ts("config.get('clients.order.url')"), "clients.order.url"),
    ("typescript", "s.ts", _ts("import.meta.env.VITE_ORDER_URL"), "VITE_ORDER_URL"),
    ("php", "S.php", _php("env('ORDER_URL')"), "ORDER_URL"),
    ("php", "S.php", _php("env('ORDER_URL', 'http://x')"), "ORDER_URL"),
    ("php", "S.php", _php("getenv('ORDER_URL')"), "ORDER_URL"),
    ("php", "S.php", _php("$_ENV['ORDER_URL']"), "ORDER_URL"),
    ("php", "S.php", _php("$_SERVER['ORDER_URL']"), "ORDER_URL"),
    ("php", "S.php", _php("config('services.order.url')"), "services.order.url"),
]


def _only_call(language: str, path: str, source: str):
    [call] = _extract(language, path, source).client_calls
    return call


@pytest.mark.parametrize(
    "language,path,source,key",
    CONFIG_HOST_FIXTURES,
    ids=[f"{row[0]}-{row[3]}-{i}" for i, row in enumerate(CONFIG_HOST_FIXTURES)],
)
def test_a_host_read_from_configuration_names_the_configuration_key(language, path, source, key):
    call = _only_call(language, path, source)
    match = call.to_match()

    assert call.url_pattern == f"${{{key}}}/api/v1/orders"
    assert match.service is None
    assert match.placeholder == f"${{{key}}}"
    assert hole_variable(match.placeholder) == key
    assert match.variable == key


def test_every_http_language_has_a_configuration_host_fixture():
    """A newly registered HTTP-capable language fails here until it reads config."""
    assert set(HTTP_LANGUAGES) <= {row[0] for row in CONFIG_HOST_FIXTURES}


def test_a_value_default_is_not_folded_into_the_url():
    """`${key:http://x}` names `key`; the default is U12's to weigh against the
    configuration rows, and folding it here would invent a host from code."""
    source = _java(
        'class S {\n    @Value("${station-service.url:http://ts-station-service:12345}")'
        "\n    private String url;"
    )
    call = _only_call("java", "S.java", source)

    assert call.url_pattern == "${station-service.url}/api/v1/orders"
    assert "ts-station-service" not in call.url_pattern
    assert call.to_match().variable == "station-service.url"


@pytest.mark.parametrize(
    "member,key",
    [
        (
            'class S {\n    @Value("${order.url}") private String url = "http://localhost:8080";',
            "order.url",
        ),
        (
            '@ConfigurationProperties(prefix = "clients")\nclass S {\n'
            + '    private String url = "http://localhost:8080";',
            "clients.url",
        ),
    ],
    ids=["value", "configuration-properties"],
)
def test_an_annotated_field_initializer_is_not_the_host(member, key):
    """The key names where the value comes from; the initializer is a code
    default, exactly the invented identity the standing rule forbids."""
    call = _only_call("java", "S.java", _java(member))

    assert call.url_pattern == f"${{{key}}}/api/v1/orders"
    assert "localhost" not in call.url_pattern


def test_a_static_constant_of_a_configuration_properties_class_is_still_a_literal():
    """Spring binds instance fields only; a static constant is source, not config."""
    source = _java(
        '@ConfigurationProperties(prefix = "clients")\nclass S {\n'
        '    private static final String url = "http://ts-order-service:8080";'
    )
    call = _only_call("java", "S.java", source)

    assert call.to_match().service == "ts-order-service"


@pytest.mark.parametrize(
    "value",
    ["http://ts-order-service:8080", "http://${host}:${port}"],
    ids=["literal", "mixed"],
)
def test_a_value_that_is_not_exactly_one_hole_keeps_todays_rendering(value):
    """Only `${key}` / `${key:default}` names a key; anything else is not one name."""
    call = _only_call(
        "java",
        "S.java",
        _java(f'class S {{\n    @Value("{value}") private String url;'),
    )

    assert call.url_pattern == "{url}/api/v1/orders"


@pytest.mark.parametrize(
    "language,path,source",
    [
        ("java", "S.java", _java("class S {", "System.getenv(name)")),
        ("kotlin", "S.kt", _kotlin("class S", use="System.getenv(name)")),
        ("python", "s.py", _python("import os", "os.environ[name]")),
        ("javascript", "s.js", _js("process.env[name]")),
        ("typescript", "s.ts", _ts("config.get(name)")),
        ("php", "S.php", _php("env($name)")),
    ],
    ids=["java", "kotlin", "python", "javascript", "typescript", "php"],
)
def test_a_computed_configuration_key_is_an_anonymous_hole(language, path, source):
    """The hook never names a key it cannot read off the source as a literal."""
    call = _only_call(language, path, source)

    assert call.to_match().placeholder == "{expr}"
    assert call.to_match().variable is None


def test_environ_without_the_os_import_is_not_a_configuration_read():
    call = _only_call("python", "s.py", _python("", 'environ["ORDER_URL"]'))

    assert call.to_match().placeholder == "{expr}"


def test_a_literal_binding_beats_a_configuration_accessor_on_the_same_name():
    """ts-voucher-service's shape: a literal default, then an env override in a
    branch. The resolver prefers the fully resolved binding, so the call still
    matches its service - a literal in source beats a hole."""
    source = """
import os

def query(order_id):
    order_url = 'http://ts-order-service:12031'
    if os.getenv("ORDER_SERVICE_URL") is not None:
        order_url = os.getenv("ORDER_SERVICE_URL")
    return requests.get(order_url + '/api/v1/orderservice/order/' + order_id)
"""
    call = _only_call("python", "s.py", source)

    assert call.to_match().service == "ts-order-service"
    assert call.to_match().placeholder is None


def test_a_key_that_would_not_read_back_as_itself_is_not_rendered():
    """`${a}b}` would name `a`, not the key the code wrote; the hole must name the
    key exactly or not at all."""
    call = _only_call("java", "S.java", _java("class S {", 'System.getenv("a}b")'))

    assert call.to_match().placeholder == "{expr}"


# --- a URL bound in both arms of a branch is two seams ------------------------


def test_a_url_bound_in_both_arms_of_a_branch_yields_one_call_per_arm():
    """The train-ticket shape: one call site, two services, chosen on an id prefix.

    ``requestUrl`` is bound in the ``if`` arm and again in the ``else`` arm; the
    arms are alternatives, so the call addresses *both* URLs. Picking the last
    binding attributed every such site to the ``else`` service only - 18 sites in
    that corpus, and the ``if`` service lost 6 of its callers.
    """
    result = _extract(
        "java",
        "AdminTravelServiceImpl.java",
        """
package admintravel.service;
class AdminTravelServiceImpl {
    public Response addTravel(TravelInfo request, HttpHeaders headers) {
        String requestUrl;
        String travel_service_url = getServiceUrl("ts-travel-service");
        String travel2_service_url = getServiceUrl("ts-travel2-service");
        String tripId = request.getTripId();
        if (tripId.charAt(0) == 'G' || tripId.charAt(0) == 'D') {
            requestUrl = travel_service_url + "/api/v1/travelservice/trips";
        } else {
            requestUrl = travel2_service_url + "/api/v1/travel2service/trips";
        }
        HttpEntity requestEntity = new HttpEntity(request, headers);
        ResponseEntity<Response> re = restTemplate.exchange(
                requestUrl,
                HttpMethod.POST,
                requestEntity,
                Response.class);
        return re.getBody();
    }
    private String getServiceUrl(String serviceName) { return "http://" + serviceName; }
}
""",
    )
    calls = sorted((c.url_pattern, c.method, c.caller_qualified_name, c.line) for c in result.client_calls)
    assert calls == [
        ("http://ts-travel-service/api/v1/travelservice/trips", "POST",
         "admintravel.service.AdminTravelServiceImpl.addTravel", 15),
        ("http://ts-travel2-service/api/v1/travel2service/trips", "POST",
         "admintravel.service.AdminTravelServiceImpl.addTravel", 15),
    ]


def test_a_url_declared_empty_then_bound_in_both_arms_yields_no_empty_call():
    """``String url = "";`` followed by a branch: the empty declaration reaches the
    use but resolves to nothing, so it is dropped rather than emitted as a seam
    with an empty URL."""
    result = _extract(
        "java",
        "S.java",
        """
package p;
class S {
    public void get(String id) {
        String url = "";
        if (id.startsWith("G")) {
            url = base("ts-a") + "/api/v1/aservice/x";
        } else {
            url = base("ts-b") + "/api/v1/bservice/x";
        }
        restTemplate.exchange(url, HttpMethod.GET, e, r);
    }
    private String base(String n) { return "http://" + n; }
}
""",
    )
    assert sorted(c.url_pattern for c in result.client_calls) == [
        "http://ts-a/api/v1/aservice/x",
        "http://ts-b/api/v1/bservice/x",
    ]


def test_a_plain_reassignment_reaches_only_the_call_after_it():
    """Sequential rebinding is not a branch: each call sees exactly the binding
    that reaches it. Emitting both URLs at both calls would be two *wrong* edges,
    which is worse than the one missing edge this fix is about."""
    result = _extract(
        "java",
        "S.java",
        """
package p;
class S {
    public void both() {
        String url = base("ts-a") + "/api/v1/aservice/x";
        restTemplate.exchange(url, HttpMethod.GET, e, r);
        url = base("ts-b") + "/api/v1/bservice/y";
        restTemplate.exchange(url, HttpMethod.POST, e, r);
    }
    private String base(String n) { return "http://" + n; }
}
""",
    )
    assert [(c.line, c.method, c.url_pattern) for c in result.client_calls] == [
        (6, "GET", "http://ts-a/api/v1/aservice/x"),
        (8, "POST", "http://ts-b/api/v1/bservice/y"),
    ]


def test_a_binding_after_the_call_does_not_reach_it():
    """A value assigned later in the method is not something the call could have
    sent; only the binding before it counts."""
    result = _extract(
        "java",
        "S.java",
        """
package p;
class S {
    public void later() {
        String url = base("ts-a") + "/api/v1/aservice/x";
        restTemplate.exchange(url, HttpMethod.GET, e, r);
        url = base("ts-zzz") + "/api/v1/zzz/never";
    }
    private String base(String n) { return "http://" + n; }
}
""",
    )
    assert [c.url_pattern for c in result.client_calls] == ["http://ts-a/api/v1/aservice/x"]


def test_an_inline_url_is_still_exactly_one_call():
    """No alternatives, no change: the common inline shape emits one seam."""
    result = _extract("java", "OrderController.java", JAVA_FIXTURE)
    assert len(result.client_calls) == 1


# --- a binding stays inside the closure that makes it -------------------------


def test_bindings_do_not_leak_across_sibling_closures():
    # Wrapped in a named function, as central-settlement's `setup` is: a client
    # call made at file scope has no caller component and is not recorded at all.
    src = """
function suite() {
  describe('x', () => {
    it('a', async () => { const url = 'http://svc/a'; await fetch(url) })
    it('b', async () => { const url = 'http://svc/b'; await fetch(url) })
  })
}
"""
    calls = _extract("javascript", "test/a.test.js", src).client_calls
    # Previously: three records - callback b also read callback a's `url`.
    assert sorted(c.url_pattern for c in calls) == ["http://svc/a", "http://svc/b"]


def test_every_reaching_binding_within_one_function_still_yields_a_record():
    src = "async function f(flag){ let url = 'http://svc/a'; if (flag) { url = 'http://svc/b' } await fetch(url) }"
    calls = _extract("javascript", "src/a.js", src).client_calls
    assert sorted(c.url_pattern for c in calls) == ["http://svc/a", "http://svc/b"]   # unchanged


def test_a_closure_still_sees_its_parents_binding():
    src = "function f(){ const url = 'http://svc/a'; return items.map(async (i) => { await fetch(url) }) }"
    calls = _extract("javascript", "src/a.js", src).client_calls
    assert [c.url_pattern for c in calls] == ["http://svc/a"]


def test_python_lambdas_and_nested_closures_do_not_leak():
    src = (
        "def outer():\n"
        "    def a():\n        url = 'http://svc/a'\n        requests.get(url)\n"
        "    def b():\n        url = 'http://svc/b'\n        requests.get(url)\n"
    )
    calls = _extract("python", "a.py", src).client_calls
    assert sorted(c.url_pattern for c in calls) == ["http://svc/a", "http://svc/b"]


def test_a_closures_binding_does_not_reach_back_into_its_parent():
    src = "function f(){ const url='http://s/a'; run(() => { const url='http://s/b' }); fetch(url) }"
    calls = _extract("javascript", "src/a.js", src).client_calls
    assert [c.url_pattern for c in calls] == ["http://s/a"]


def test_a_closures_options_binding_does_not_reach_back_into_its_parent():
    src = (
        "function f(){ const opts = {method:'GET'}; run(() => { const opts = {method:'POST'} });"
        " fetch('http://s/a', opts) }"
    )
    calls = _extract("javascript", "src/a.js", src).client_calls
    assert [(c.method, c.url_pattern) for c in calls] == [("GET", "http://s/a")]


# One sibling-lambda case per grammar whose unnamed functions now scope.


def test_java_sibling_lambdas_do_not_share_a_binding():
    src = """class A { void f() {
  run(() -> { String url = "http://s/a"; restTemplate.getForObject(url, String.class); });
  run(() -> { String url = "http://s/b"; restTemplate.getForObject(url, String.class); });
} }"""
    calls = _extract("java", "src/A.java", src).client_calls
    # Before: three records - the second lambda also read the first one's `url`.
    assert sorted(c.url_pattern for c in calls) == ["http://s/a", "http://s/b"]


def test_kotlin_sibling_lambdas_do_not_share_a_binding():
    # Kotlin's lambda bodies are not statement blocks of their own, so before the
    # change the second `val url` read as a re-assignment and killed the first:
    # this case already gave two records and guards against a regression.
    src = """fun f() {
  run { val url = "http://s/a"; restTemplate.getForObject(url, String::class.java) }
  run { val url = "http://s/b"; restTemplate.getForObject(url, String::class.java) }
}"""
    calls = _extract("kotlin", "src/A.kt", src).client_calls
    assert sorted(c.url_pattern for c in calls) == ["http://s/a", "http://s/b"]


def test_php_sibling_closures_do_not_share_a_binding():
    src = """<?php function f($client) {
  run(function () use ($client) { $url = 'http://s/a'; $client->request('GET', $url); });
  run(function () use ($client) { $url = 'http://s/b'; $client->request('GET', $url); });
}"""
    calls = _extract("php", "src/a.php", src).client_calls
    # Before: three records.
    assert sorted(c.url_pattern for c in calls) == ["http://s/a", "http://s/b"]


def test_php_arrow_function_beside_a_closure_keeps_its_parents_binding():
    src = """<?php function f($client) {
  $url = 'http://s/a';
  run(fn () => $client->request('GET', $url));
  run(function () use ($client) { $url = 'http://s/b'; $client->request('GET', $url); });
}"""
    calls = _extract("php", "src/a.php", src).client_calls
    # Before: three records - the closure's call also read the parent's `url`.
    assert sorted(c.url_pattern for c in calls) == ["http://s/a", "http://s/b"]


def test_python_sibling_lambdas_read_only_their_parents_binding():
    # A Python lambda body is one expression and cannot bind a name, so two
    # sibling lambdas binding `url` cannot be written; what can be pinned is that
    # a lambda still reads its parent's binding, once per call.
    src = (
        "def f():\n    url = 'http://s/a'\n"
        "    run(lambda: requests.get(url))\n    run(lambda: requests.post(url))\n"
    )
    calls = _extract("python", "a.py", src).client_calls
    assert sorted((c.method, c.url_pattern) for c in calls) == [("GET", "http://s/a"), ("POST", "http://s/a")]


# --- final review: WebFlux nest(path("/p"), ...) mounts its routes under /p --------------


def _webflux_routes(body: str) -> dict[tuple[str, str], str]:
    source = (
        "package p;\nimport static org.springframework.web.reactive.function.server"
        ".RouterFunctions.*;\nclass R {\n    RouterFunction<ServerResponse> routes(H h) {\n"
        f"        return {body};\n    }}\n}}\n"
    )
    return _routes(_extract("java", "R.java", source))


def test_webflux_nest_with_a_literal_path_prefixes_a_route_call() -> None:
    assert set(_webflux_routes('nest(path("/api"), route(GET("/x"), h::fn))')) == {
        ("GET", "/api/x"),
    }
    assert set(_webflux_routes(
        'RouterFunctions.nest(RequestPredicates.path("/api"), route(GET("/x"), h::fn))'
    )) == {("GET", "/api/x")}


def test_webflux_builder_nest_prefixes_the_lambda_routes_but_not_the_receiver() -> None:
    assert set(_webflux_routes(
        'route().GET("/top", h::top).nest(path("/api"), b -> b.GET("/x", h::fn)).build()'
    )) == {("GET", "/top"), ("GET", "/api/x")}


def test_webflux_two_level_nest_joins_both_prefixes() -> None:
    assert set(_webflux_routes(
        'nest(path("/api"), nest(path("/v1"), route(GET("/x"), h::fn)))'
    )) == {("GET", "/api/v1/x")}


def test_webflux_nest_under_a_non_literal_predicate_emits_no_route() -> None:
    assert _webflux_routes('nest(path(BASE), route(GET("/x"), h::fn))') == {}
    assert _webflux_routes('nest(accept(JSON), route(GET("/x"), h::fn))') == {}
    assert set(_webflux_routes(
        'route().nest(path(BASE), b -> b.GET("/x", h::fn)).GET("/y", h::y).build()'
    )) == {("GET", "/y")}
