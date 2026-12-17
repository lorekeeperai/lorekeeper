"""Options-object client calls, additional HTTP client libraries
(Node, Python, PHP), and the runtime-call origin of an anonymous placeholder host.
"""

from __future__ import annotations

from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.linker import CrossRepoLinker
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.ingestion.languages.base import ExtractionResult
from lorekeeper.models.schema import CrossRepoEdge, HttpMatch


def _extract(language: str, file_path: str, source: str) -> ExtractionResult:
    extractor = get_extractor(language)
    assert extractor is not None, f"no extractor registered for {language}"
    return extractor.extract_all(file_path, "sp", source.encode())


def _calls(language: str, path: str, source: str) -> list[tuple[str, str, str]]:
    return [(c.method, c.url_pattern, c.client_type) for c in _extract(language, path, source).client_calls]


# --- the options-object rule -------------------------------------------------


def test_send_request_options_object_with_method_is_a_client_call() -> None:
    src = "async function f(url) { await sendRequest({ url: `${base}/participants`, method: 'POST', headers }) }"
    calls = _extract("javascript", "src/a.js", src).client_calls
    assert [(c.method, c.client_type) for c in calls] == [("POST", "sendRequest")]


def test_options_object_without_method_needs_a_known_client() -> None:
    assert not _extract("javascript", "src/a.js", "function f(){ doThing({ url: 'http://x/y' }) }").client_calls
    assert _extract("javascript", "src/a.js", "function f(){ request({ url: 'http://x/y' }) }").client_calls[0].method == "GET"


def test_options_object_shorthand_url_and_uri_key() -> None:
    src = "function f(){ const url = 'http://svc/a'; axios({ url, method: 'put' }); rp({ uri: 'http://svc/b' }) }"
    assert _calls("javascript", "src/a.js", src) == [
        ("PUT", "http://svc/a", "axios"),
        ("GET", "http://svc/b", "rp"),
    ]


def test_options_object_joins_base_url_and_relative_url() -> None:
    src = "function f(){ axios.request({ baseURL: 'http://svc/api/', url: '/users', method: 'GET' }) }"
    assert _calls("javascript", "src/a.js", src) == [("GET", "http://svc/api/users", "axios")]


def test_options_object_absolute_url_ignores_base_url() -> None:
    src = "function f(){ axios({ baseURL: 'http://a', url: 'http://b/x' }) }"
    assert _calls("javascript", "src/a.js", src) == [("GET", "http://b/x", "axios")]


def test_options_object_method_must_be_a_verb() -> None:
    assert not _extract("javascript", "src/a.js", "function f(){ doThing({ url: 'http://x/y', method: 'fast' }) }").client_calls


def test_a_verb_call_whose_body_has_a_url_key_keeps_the_positional_url() -> None:
    src = "function f(){ axios.post('http://svc/links', { url: 'http://elsewhere/x' }) }"
    assert _calls("javascript", "src/a.js", src) == [("POST", "http://svc/links", "axios")]


# --- additional Node clients -------------------------------------------------


def test_wreck_verbs_and_request_method_then_url() -> None:
    src = (
        "async function f(){ await Wreck.get('http://svc/a'); await Wreck.post('http://svc/b', { payload });"
        " await Wreck.request('PUT', 'http://svc/c') }"
    )
    assert _calls("javascript", "src/a.js", src) == [
        ("GET", "http://svc/a", "wreck"),
        ("POST", "http://svc/b", "wreck"),
        ("PUT", "http://svc/c", "wreck"),
    ]


def test_request_and_rp_shapes() -> None:
    src = (
        "function f(){ request('http://svc/a'); request.get('http://svc/b');"
        " request({ url: 'http://svc/c', method: 'DELETE' }); rp.post('http://svc/d') }"
    )
    assert _calls("javascript", "src/a.js", src) == [
        ("GET", "http://svc/a", "request"),
        ("GET", "http://svc/b", "request"),
        ("DELETE", "http://svc/c", "request"),
        ("POST", "http://svc/d", "rp"),
    ]


def test_undici_request_and_fetch_read_the_method_from_options() -> None:
    src = (
        "async function f(){ await undici.request('http://svc/a', { method: 'POST' });"
        " await undici.fetch('http://svc/b'); await fetch('http://svc/c', { method: 'PATCH' }) }"
    )
    assert _calls("javascript", "src/a.js", src) == [
        ("POST", "http://svc/a", "undici"),
        ("GET", "http://svc/b", "undici"),
        ("PATCH", "http://svc/c", "fetch"),
    ]


def test_needle_method_first_and_verb_member() -> None:
    src = "function f(){ needle('post', 'http://svc/a', data); needle.get('http://svc/b') }"
    assert _calls("javascript", "src/a.js", src) == [
        ("POST", "http://svc/a", "needle"),
        ("GET", "http://svc/b", "needle"),
    ]


def test_ky_verb_member_and_bare_call_with_options() -> None:
    src = "async function f(){ await ky.get('http://svc/a'); await ky('http://svc/b', { method: 'put' }) }"
    assert _calls("javascript", "src/a.js", src) == [
        ("GET", "http://svc/a", "ky"),
        ("PUT", "http://svc/b", "ky"),
    ]


def test_wreck_request_method_then_url() -> None:
    call = _extract("javascript", "src/a.js", "function f(url){ Wreck.request('PUT', url) }").client_calls[0]
    assert call.method == "PUT"


def test_needle_post_method_then_url() -> None:
    assert _extract("typescript", "src/a.ts", "function f(url: string){ needle('post', url) }").client_calls[0].method == "POST"


# --- Python ------------------------------------------------------------------


def test_python_urlopen_and_http_client() -> None:
    src = (
        "import urllib.request\n"
        "import http.client\n"
        "from urllib.request import urlopen, Request\n"
        "def f():\n"
        "    urllib.request.urlopen('http://svc/a')\n"
        "    urlopen('http://svc/b')\n"
        "    conn = http.client.HTTPConnection('svc', 8080)\n"
        "    conn.request('GET', '/c')\n"
        "    secure = http.client.HTTPSConnection('svc')\n"
        "    secure.request('DELETE', '/d')\n"
    )
    assert _calls("python", "app/a.py", src) == [
        ("GET", "http://svc/a", "urllib"),
        ("GET", "http://svc/b", "urllib"),
        ("GET", "http://svc:8080/c", "http.client"),
        ("DELETE", "https://svc/d", "http.client"),
    ]


def test_python_urlopen_of_a_request_reads_its_url_and_method() -> None:
    src = (
        "from urllib.request import urlopen, Request\n"
        "import urllib.request\n"
        "def f():\n"
        "    req = Request('http://svc/a', data=b'x', method='POST')\n"
        "    urlopen(req)\n"
        "    other = urllib.request.Request('http://svc/b')\n"
        "    urllib.request.urlopen(other)\n"
    )
    assert _calls("python", "app/a.py", src) == [
        ("POST", "http://svc/a", "urllib"),
        ("GET", "http://svc/b", "urllib"),
    ]


def test_python_urlopen_of_a_file_scope_request() -> None:
    src = (
        "from urllib.request import urlopen, Request\n"
        "REQ = Request('http://svc/a', method='PUT')\n"
        "def f():\n"
        "    urlopen(REQ)\n"
    )
    assert _calls("python", "app/a.py", src) == [("PUT", "http://svc/a", "urllib")]


def test_python_requests_request_keyword_and_positional_forms() -> None:
    src = (
        "import requests, httpx\n"
        "def f():\n"
        "    requests.request(method='POST', url='http://svc/a')\n"
        "    requests.request('PUT', 'http://svc/b')\n"
        "    httpx.request('DELETE', url='http://svc/c')\n"
        "    requests.get('http://svc/d')\n"
    )
    assert _calls("python", "app/a.py", src) == [
        ("POST", "http://svc/a", "requests"),
        ("PUT", "http://svc/b", "requests"),
        ("DELETE", "http://svc/c", "httpx"),
        ("GET", "http://svc/d", "requests"),
    ]


def test_python_options_dict_rule() -> None:
    src = (
        "def f():\n"
        "    send_request({'url': 'http://svc/a', 'method': 'POST'})\n"
        "    do_thing({'url': 'http://svc/b'})\n"
    )
    assert _calls("python", "app/a.py", src) == [("POST", "http://svc/a", "send_request")]


# --- PHP ---------------------------------------------------------------------


def test_php_symfony_http_client_request() -> None:
    src = (
        "<?php\nfunction f($url) {\n"
        "  $client->request('GET', 'http://svc/a');\n"
        "  HttpClient::create()->request('POST', 'http://svc/b', ['json' => []]);\n"
        "}\n"
    )
    assert [(m, u) for m, u, _ in _calls("php", "src/a.php", src)] == [
        ("GET", "http://svc/a"),
        ("POST", "http://svc/b"),
    ]


def test_php_curl_get_post_and_custom_request() -> None:
    src = (
        "<?php\n"
        "function a() { $ch = curl_init(); curl_setopt($ch, CURLOPT_URL, 'http://svc/a'); curl_exec($ch); }\n"
        "function b() { $ch = curl_init(); curl_setopt($ch, CURLOPT_URL, 'http://svc/b');"
        " curl_setopt($ch, CURLOPT_POST, true); }\n"
        "function c() { $h = curl_init(); curl_setopt($h, CURLOPT_CUSTOMREQUEST, 'PUT');"
        " curl_setopt($h, CURLOPT_URL, 'http://svc/c'); }\n"
        "function d() { $x = curl_init(); $y = curl_init(); curl_setopt($x, CURLOPT_URL, 'http://svc/d');"
        " curl_setopt($y, CURLOPT_POST, true); }\n"
    )
    assert _calls("php", "src/a.php", src) == [
        ("GET", "http://svc/a", "curl"),
        ("POST", "http://svc/b", "curl"),
        ("PUT", "http://svc/c", "curl"),
        ("GET", "http://svc/d", "curl"),
    ]


def test_php_curl_setopt_array() -> None:
    src = (
        "<?php\nfunction f() {\n"
        "  curl_setopt_array($ch, [CURLOPT_URL => 'http://svc/a', CURLOPT_CUSTOMREQUEST => 'DELETE']);\n"
        "  curl_setopt_array($ch2, [CURLOPT_URL => 'http://svc/b', CURLOPT_POST => true]);\n"
        "  curl_setopt_array($ch3, [CURLOPT_URL => 'http://svc/c']);\n"
        "}\n"
    )
    assert _calls("php", "src/a.php", src) == [
        ("DELETE", "http://svc/a", "curl"),
        ("POST", "http://svc/b", "curl"),
        ("GET", "http://svc/c", "curl"),
    ]


def test_php_options_array_rule() -> None:
    src = (
        "<?php\nclass A { function f() {\n"
        "  $this->sendRequest(['url' => 'http://svc/a', 'method' => 'PATCH']);\n"
        "  $this->doThing(['url' => 'http://svc/b']);\n"
        "} }\n"
    )
    assert _calls("php", "src/a.php", src) == [("PATCH", "http://svc/a", "sendRequest")]


# --- runtime-call evidence -----------------------------------------------------


def test_url_from_registry_call_names_the_call_in_origin() -> None:
    src = "async function f(fsp){ const url = await Endpoints.getEndpoint(fsp, 'QUOTES'); await axios.post(url, body) }"
    call = _extract("javascript", "src/a.js", src).client_calls[0]
    assert call.url_origin == "call getEndpoint(...)"


def test_origin_through_a_template_base() -> None:
    src = (
        "async function f(fsp){ const base = await Endpoints.getEndpoint(fsp);"
        " await sendRequest({ url: `${base}/participants`, method: 'POST' }) }"
    )
    call = _extract("javascript", "src/a.js", src).client_calls[0]
    assert call.url_pattern == "{expr}/participants"
    assert call.url_origin == "call getEndpoint(...)"


def test_python_origin_names_the_call() -> None:
    src = "import requests\ndef f(x):\n    url = registry.lookup(x)\n    requests.get(url)\n"
    call = _extract("python", "app/a.py", src).client_calls[0]
    assert call.url_origin == "call lookup(...)"


def test_no_origin_for_a_named_hole_a_config_key_or_a_literal_host() -> None:
    src = (
        "function f(base){ axios.get(base + '/x'); axios.get(process.env.SVC_URL + '/y');"
        " axios.get('http://svc/z'); const u = config.get('svc.url'); axios.get(u) }"
    )
    assert [c.url_origin for c in _extract("javascript", "src/a.js", src).client_calls] == [None] * 4


def test_origin_is_persisted_on_the_match_and_survives_a_relink() -> None:
    call = ClientCall("sp", "a.f", "POST", "{expr}/x", "a.js", 1, "axios", url_origin="call getEndpoint(...)")
    match = call.to_match()
    assert match.placeholder == "{expr}" and match.url_origin == "call getEndpoint(...)"
    edge = CrossRepoEdge(from_id="sp::a.f", to_id=None, edge_type="CALLS_REMOTE", match=match,
        confidence=0.0, source="ast", evidence="",
    )
    rebuilt = ClientCall.from_edge("sp", edge)
    assert rebuilt is not None and rebuilt.to_match() == match


def test_origin_is_not_set_without_a_placeholder() -> None:
    call = ClientCall("sp", "a.f", "GET", "http://svc/x", "a.js", 1, "axios", url_origin="call g(...)")
    assert call.to_match().url_origin is None


def test_http_match_without_url_origin_still_validates() -> None:
    match = HttpMatch.model_validate({"mechanism": "http", "service": None, "method": "GET",
        "path": "{expr}", "placeholder": "{expr}",
    })
    assert match.url_origin is None


def test_pending_edge_from_a_registry_url_carries_the_call_in_its_evidence() -> None:
    src = "async function f(fsp){ const url = await Endpoints.getEndpoint(fsp, 'QUOTES'); await axios.post(url, body) }"
    calls = _extract("javascript", "src/a.js", src).client_calls
    result = CrossRepoLinker([], calls, {"sp": "sp"}).link_calls_to_routes()
    [edge] = result.placeholder_edges
    assert edge.evidence is not None
    assert edge.evidence.endswith("; host from call getEndpoint(...)")
    assert edge.evidence.startswith("unresolved: POST {expr}")


def test_java_resttemplate_url_from_a_registry_call_names_it() -> None:
    src = (
        "class C { void f() { String url = registry.lookupUrl(\"x\");"
        " restTemplate.getForObject(url, String.class); } }"
    )
    call = _extract("java", "src/C.java", src).client_calls[0]
    assert call.url_origin == "call lookupUrl(...)"


def test_a_fastify_route_object_is_not_a_client_call() -> None:
    src = "fastify.route({ method: 'GET', url: '/x', handler: h })"
    assert not _extract("javascript", "src/a.js", src).client_calls


def test_a_member_options_call_on_a_known_client_is_named_by_the_receiver() -> None:
    src = "function f(){ request.post({ url: 'http://svc/a' }); this.sendRequest({ url: 'http://svc/b', method: 'PUT' }) }"
    assert _calls("javascript", "src/a.js", src) == [
        ("POST", "http://svc/a", "request"),
        ("PUT", "http://svc/b", "sendRequest"),
    ]


# --- review: ambiguous client names need a URL-shaped argument -----------------


def test_express_request_get_header_is_not_a_call() -> None:
    assert not _extract("javascript", "src/a.js", "function h(request, name){ request.get(name) }").client_calls


def test_supertest_request_app_is_not_a_call() -> None:
    src = "async function t(app, server){ await request(app).get('/x'); await request(server) }"
    assert not _extract("javascript", "src/a.test.js", src).client_calls


def test_request_with_an_options_identifier_is_not_a_call() -> None:
    assert not _extract("javascript", "src/a.js", "function f(opts){ request(opts) }").client_calls


def test_koa_ctx_request_get_is_not_a_call() -> None:
    assert not _extract("javascript", "src/a.js", "async function m(ctx){ ctx.request.get('X-Id') }").client_calls


def test_a_client_name_in_another_case_needs_a_url_shape() -> None:
    src = "function f(){ Request.get('key'); Http.get('k'); Wreck.get('http://svc/a') }"
    assert _calls("javascript", "src/a.js", src) == [("GET", "http://svc/a", "wreck")]


def test_request_with_a_slashed_template_is_a_call() -> None:
    src = "function f(base){ request(`${base}/orders`) }"
    assert _calls("javascript", "src/a.js", src) == [("GET", "{base}/orders", "request")]


def test_unambiguous_clients_keep_a_bare_named_hole() -> None:
    src = "function f(url){ axios.get(url); got.post(url); fetch(url) }"
    assert [m for m, _, _ in _calls("javascript", "src/a.js", src)] == ["GET", "POST", "GET"]


def test_origin_through_a_concatenation_after_a_bare_scheme() -> None:
    src = "function f(id){ const host = registry.lookup(id); axios.get('http://' + host + '/x') }"
    call = _extract("javascript", "src/a.js", src).client_calls[0]
    assert call.url_pattern == "http://{expr}/x"
    assert call.url_origin == "call lookup(...)"


def test_python_origin_through_a_concatenation_after_a_bare_scheme() -> None:
    src = "import requests\ndef f(i):\n    host = registry.lookup(i)\n    requests.get('http://' + host + '/x')\n"
    assert _extract("python", "app/a.py", src).client_calls[0].url_origin == "call lookup(...)"


# --- Java and Kotlin client chains ---------------------------------------------


def _java(body: str, members: str = "") -> str:
    return f"class C {{ {members} void f(Object body, String u) {{ {body} }} }}"


def _kotlin(body: str, members: str = "") -> str:
    return f"{members}\nfun f(body: Any, u: String) {{\n{body}\n}}\n"


def test_java_webclient_chain_is_one_call_at_the_uri_link() -> None:
    src = _java('webClient.get().uri("http://orders/api/orders").retrieve().bodyToMono(String.class).block();')
    assert _calls("java", "C.java", src) == [("GET", "http://orders/api/orders", "webclient")]


def test_java_webclient_method_link_and_uri_template_arguments() -> None:
    src = _java(
        'webClient.method(HttpMethod.PUT).uri("http://orders/api/orders/{id}", id).retrieve();'
        ' webClient.delete().uri("http://orders/api/orders/1").retrieve();'
    )
    assert _calls("java", "C.java", src) == [
        ("PUT", "http://orders/api/orders/{id}", "webclient"),
        ("DELETE", "http://orders/api/orders/1", "webclient"),
    ]


def test_java_webclient_joins_a_bound_base_url() -> None:
    src = (
        "class C {"
        ' private final WebClient client = WebClient.builder().baseUrl("http://orders").build();'
        ' void f() { client.post().uri("/api/orders").retrieve(); }'
        " void g() { WebClient local = WebClient.create(\"http://stock/\");"
        ' local.get().uri("/api/stock").retrieve(); } }'
    )
    assert _calls("java", "C.java", src) == [
        ("POST", "http://orders/api/orders", "webclient"),
        ("GET", "http://stock/api/stock", "webclient"),
    ]


def test_java_webclient_base_url_assigned_in_a_constructor() -> None:
    src = (
        "class C { private final WebClient webClient;"
        ' C(WebClient.Builder b) { this.webClient = b.baseUrl("http://orders").build(); }'
        ' void f() { this.webClient.get().uri("/api/orders").retrieve(); } }'
    )
    assert _calls("java", "C.java", src) == [("GET", "http://orders/api/orders", "webclient")]


def test_java_uri_without_a_verb_link_is_not_a_call() -> None:
    src = _java(
        'builder.uri("/x").build(); UriComponentsBuilder.fromHttpUrl(u).path("/y").build();'
        ' webClient.get().uri(b -> b.path("/z").build()).retrieve();'
    )
    assert _calls("java", "C.java", src) == []


def test_java_okhttp_post_and_default_get() -> None:
    src = _java(
        'Request a = new Request.Builder().url("http://pay/api/charge").post(body).build();'
        ' Request b = new okhttp3.Request.Builder().url("http://pay/api/status").build();'
    )
    assert _calls("java", "C.java", src) == [
        ("POST", "http://pay/api/charge", "okhttp"),
        ("GET", "http://pay/api/status", "okhttp"),
    ]


def test_java_http_request_post_and_patch() -> None:
    src = _java(
        'HttpRequest a = HttpRequest.newBuilder(URI.create("http://ledger/api/entries")).POST(p).build();'
        ' HttpRequest b = HttpRequest.newBuilder().uri(new URI("http://ledger/api/entries/1"))'
        '.method("PATCH", p).build();'
        ' HttpRequest c = HttpRequest.newBuilder().uri(URI.create("http://ledger/api/x")).build();'
    )
    assert _calls("java", "C.java", src) == [
        ("POST", "http://ledger/api/entries", "httpclient"),
        ("PATCH", "http://ledger/api/entries/1", "httpclient"),
        ("GET", "http://ledger/api/x", "httpclient"),
    ]


def test_java_chain_calls_carry_their_url_node() -> None:
    src = _java('String url = registry.lookup(u); webClient.get().uri(url).retrieve();')
    call = _extract("java", "C.java", src).client_calls[0]
    assert (call.url_pattern, call.url_origin) == ("{expr}", "call lookup(...)")


def test_kotlin_webclient_chain_is_one_call() -> None:
    src = _kotlin('webClient.post().uri("http://orders/api/orders").retrieve().awaitBody<String>()')
    assert _calls("kotlin", "C.kt", src) == [("POST", "http://orders/api/orders", "webclient")]


def test_kotlin_webclient_joins_a_bound_base_url() -> None:
    src = (
        "class C {\n"
        '  private val client = WebClient.builder().baseUrl("http://orders").build()\n'
        '  fun f() { client.get().uri("/api/orders").retrieve() }\n'
        "}\n"
    )
    assert _calls("kotlin", "C.kt", src) == [("GET", "http://orders/api/orders", "webclient")]


def test_kotlin_okhttp_post_and_default_get() -> None:
    src = _kotlin(
        'val a = Request.Builder().url("http://pay/api/charge").post(body).build()\n'
        'val b = Request.Builder().url("http://pay/api/status").build()'
    )
    assert _calls("kotlin", "C.kt", src) == [
        ("POST", "http://pay/api/charge", "okhttp"),
        ("GET", "http://pay/api/status", "okhttp"),
    ]


def test_kotlin_http_request_post_and_patch() -> None:
    src = _kotlin(
        'val a = HttpRequest.newBuilder(URI.create("http://ledger/api/entries")).POST(p).build()\n'
        'val b = HttpRequest.newBuilder().uri(URI("http://ledger/api/entries/1")).method("PATCH", p).build()'
    )
    assert _calls("kotlin", "C.kt", src) == [
        ("POST", "http://ledger/api/entries", "httpclient"),
        ("PATCH", "http://ledger/api/entries/1", "httpclient"),
    ]


def test_kotlin_ktor_client_shapes() -> None:
    src = _kotlin(
        'client.get("http://orders/api/orders")\n'
        'httpClient.get("http://orders/api/a") { header("X", "1") }\n'
        'client.post("http://orders/api/orders") { setBody(body) }\n'
        'client.request("http://orders/api/b") { method = HttpMethod.Post }\n'
        'client.request("http://orders/api/c") { }\n'
        'client.get { url("http://orders/api/d") }'
    )
    assert _calls("kotlin", "C.kt", src) == [
        ("GET", "http://orders/api/orders", "ktor-client"),
        ("GET", "http://orders/api/a", "ktor-client"),
        ("POST", "http://orders/api/orders", "ktor-client"),
        ("POST", "http://orders/api/b", "ktor-client"),
        ("GET", "http://orders/api/c", "ktor-client"),
        ("GET", "http://orders/api/d", "ktor-client"),
    ]


def test_kotlin_ktor_negatives() -> None:
    src = _kotlin('val v = map.get("/k")\nclient.get(key)\ncache.get("/x")')
    assert _calls("kotlin", "C.kt", src) == []


# --- declared client interfaces: Micronaut @Client, MicroProfile ----------------

MICRONAUT_CLIENT_JAVA = """
@Client("http://orders")
interface OrdersClient {
    @Get("/api/orders/{id}")
    String get(String id);
    @Post(uri = "/api/orders")
    String create(Object body);
}
@Client(id = "stock", path = "/api")
interface StockClient {
    @Get("/stock")
    String list();
}
@Client("${pricing.url}")
interface PricingClient {
    @Get("/prices")
    String list();
}
"""


def test_java_micronaut_client_interface_yields_calls_not_routes() -> None:
    result = _extract("java", "C.java", MICRONAUT_CLIENT_JAVA)
    assert result.routes == []
    assert [(c.method, c.url_pattern, c.client_type) for c in result.client_calls] == [
        ("GET", "http://orders/api/orders/{id}", "micronaut-client"),
        ("POST", "http://orders/api/orders", "micronaut-client"),
        ("GET", "http://stock/api/stock", "micronaut-client"),
        ("GET", "${pricing.url}/prices", "micronaut-client"),
    ]


MP_CLIENT_JAVA = """
@RegisterRestClient(baseUri = "http://orders")
@Path("/api/orders")
interface OrdersClient {
    @GET
    @Path("/{id}")
    String get(String id);
    @POST
    String create(Object body);
}
@RegisterRestClient(configKey = "stock")
interface StockClient {
    @GET
    @Path("/api/stock")
    String list();
}
"""


def test_java_microprofile_rest_client_yields_calls_not_routes() -> None:
    result = _extract("java", "C.java", MP_CLIENT_JAVA)
    assert result.routes == []
    assert [(c.method, c.url_pattern, c.client_type) for c in result.client_calls] == [
        ("GET", "http://orders/api/orders/{id}", "mp-rest-client"),
        ("POST", "http://orders/api/orders", "mp-rest-client"),
        ("GET", "http://stock/api/stock", "mp-rest-client"),
    ]


def test_kotlin_micronaut_client_interface_yields_calls_not_routes() -> None:
    src = """
@Client("orders")
interface OrdersClient {
    @Get("/api/orders/{id}")
    fun get(id: String): String
}
"""
    result = _extract("kotlin", "C.kt", src)
    assert result.routes == []
    assert [(c.method, c.url_pattern, c.client_type) for c in result.client_calls] == [
        ("GET", "http://orders/api/orders/{id}", "micronaut-client"),
    ]


def test_kotlin_micronaut_client_config_template() -> None:
    src = """
@Client("\\${orders.url}")
interface OrdersClient {
    @Get("/api/orders")
    fun list(): String
}
"""
    result = _extract("kotlin", "C.kt", src)
    assert [(c.method, c.url_pattern) for c in result.client_calls] == [("GET", "${orders.url}/api/orders")]


def test_kotlin_microprofile_rest_client_yields_calls_not_routes() -> None:
    src = """
@RegisterRestClient(baseUri = "http://orders")
interface OrdersClient {
    @GET
    @Path("/api/orders")
    fun list(): String
}
"""
    result = _extract("kotlin", "C.kt", src)
    assert result.routes == []
    assert [(c.method, c.url_pattern, c.client_type) for c in result.client_calls] == [
        ("GET", "http://orders/api/orders", "mp-rest-client"),
    ]


def test_a_micronaut_controller_is_never_a_client_target() -> None:
    src = '@Controller("/api")\nclass OrdersController {\n    @Get("/orders")\n    String list() { return ""; }\n}\n'
    result = _extract("java", "C.java", src)
    assert [(r.method, r.path) for r in result.routes] == [("GET", "/api/orders")]
    assert result.client_calls == []


# --- review fixes: base scope, bare declared clients, WebClient root guard -------


def test_java_webclient_base_is_read_from_the_enclosing_class_only() -> None:
    src = (
        'class A { private final WebClient client = WebClient.create("http://alpha");'
        ' void f() { client.get().uri("/a").retrieve(); } }\n'
        'class B { private final WebClient client = WebClient.create("http://beta");'
        ' void f() { client.get().uri("/b").retrieve(); } }\n'
    )
    assert _calls("java", "C.java", src) == [
        ("GET", "http://alpha/a", "webclient"),
        ("GET", "http://beta/b", "webclient"),
    ]


def test_kotlin_webclient_base_is_read_from_the_enclosing_class_only() -> None:
    src = (
        'class A {\n  private val client = WebClient.create("http://alpha")\n'
        '  fun f() { client.get().uri("/a").retrieve() }\n}\n'
        'class B {\n  private val client = WebClient.create("http://beta")\n'
        '  fun f() { client.get().uri("/b").retrieve() }\n}\n'
    )
    assert _calls("kotlin", "C.kt", src) == [
        ("GET", "http://alpha/a", "webclient"),
        ("GET", "http://beta/b", "webclient"),
    ]


def test_a_webclient_parameter_shadowing_a_field_joins_no_base() -> None:
    java = (
        'class A { private final WebClient client = WebClient.create("http://alpha");'
        ' void f(WebClient client) { client.get().uri("/a").retrieve(); } }'
    )
    kotlin = (
        'class A {\n  private val client = WebClient.create("http://alpha")\n'
        '  fun f(client: WebClient) { client.get().uri("/a").retrieve() }\n}\n'
    )
    assert _calls("java", "A.java", java) == [("GET", "/a", "webclient")]
    assert _calls("kotlin", "A.kt", kotlin) == [("GET", "/a", "webclient")]


def test_bare_declared_client_annotations_are_client_targets_named_by_the_interface() -> None:
    java = (
        '@RegisterRestClient\n@Path("/api")\ninterface OrdersApi {\n    @GET\n    @Path("/x")\n    String x();\n}\n'
        '@Client\ninterface StockApi {\n    @Get("/y")\n    String y();\n}\n'
    )
    result = _extract("java", "C.java", java)
    assert result.routes == []
    assert [(c.method, c.url_pattern, c.client_type) for c in result.client_calls] == [
        ("GET", "${OrdersApi}/api/x", "mp-rest-client"),
        ("GET", "${StockApi}/y", "micronaut-client"),
    ]
    for src, expected in (
        ('@RegisterRestClient\ninterface OrdersApi {\n    @GET\n    @Path("/x")\n    fun x(): String\n}\n',
         ("GET", "${OrdersApi}/x", "mp-rest-client")),
        ('@Client\ninterface StockApi {\n    @Get("/y")\n    fun y(): String\n}\n',
         ("GET", "${StockApi}/y", "micronaut-client")),
    ):
        result = _extract("kotlin", "C.kt", src)
        assert result.routes == []
        assert [(c.method, c.url_pattern, c.client_type) for c in result.client_calls] == [expected]


def test_a_webclient_chain_must_start_at_a_client() -> None:
    src = _java(
        'supplier.get().uri("http://h/x");'
        ' webClient.get().uri("http://h/y").retrieve();'
        ' WebClient.create(base).get().uri("/z").retrieve();'
    )
    assert _calls("java", "C.java", src) == [
        ("GET", "http://h/y", "webclient"),
        ("GET", "{base}/z", "webclient"),
    ]


# --- an options argument bound to an object/dict literal ----------------------


def test_fetch_options_bound_to_a_variable_carry_the_method() -> None:
    src = "async function f(){ const opts = { method: 'POST', body }; await fetch(`${base}/participants`, opts) }"
    assert [c.method for c in _extract("javascript", "src/a.js", src).client_calls] == ["POST"]


def test_request_options_object_bound_to_a_variable_is_read() -> None:
    src = "async function f(){ const o = { url: 'http://svc/x', method: 'PUT' }; await request(o) }"
    calls = _extract("javascript", "src/a.js", src).client_calls
    assert [(c.method, c.url_pattern) for c in calls] == [("PUT", "http://svc/x")]


def test_python_requests_options_dict_bound_to_a_variable_is_read() -> None:
    src = "def f():\n    o = {'url': 'http://svc/x', 'method': 'DELETE'}\n    requests.request(**o)\n"
    # keyword-splat form: method and url from the bound dict
    calls = _extract("python", "a.py", src).client_calls
    assert [(c.method, c.url_pattern) for c in calls] == [("DELETE", "http://svc/x")]


def test_python_options_dict_bound_to_a_variable_is_read() -> None:
    src = "def f():\n    o = {'url': 'http://svc/x', 'method': 'PATCH'}\n    send_request(o)\n"
    calls = _extract("python", "a.py", src).client_calls
    assert [(c.method, c.url_pattern) for c in calls] == [("PATCH", "http://svc/x")]


def test_options_read_from_the_binding_that_reaches_the_call() -> None:
    # Two `opts` in one function: each call reads the one bound before it.
    src = (
        "async function f(){ const opts = { method: 'GET' }; await fetch('http://svc/a', opts);"
        " if (x) { const opts = { method: 'POST' }; await fetch('http://svc/b', opts) } }"
    )
    calls = _extract("javascript", "src/a.js", src).client_calls
    assert [(c.method, c.url_pattern) for c in calls] == [("GET", "http://svc/a"), ("POST", "http://svc/b")]


def test_options_name_without_a_literal_binding_keeps_the_default() -> None:
    src = "async function f(opts){ await fetch('http://svc/a', opts); const o = build(); await fetch('http://svc/b', o) }"
    assert [c.method for c in _extract("javascript", "src/a.js", src).client_calls] == ["GET", "GET"]
    assert not _extract("javascript", "src/a.js", "function f(){ const o = make(); doThing(o) }").client_calls
