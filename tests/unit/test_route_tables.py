"""
Routes declared as object literals.

hapi declares routes as a table of ``{ method, path, handler }`` objects, often a
module export that is registered elsewhere; fastify's ``route({ method, url,
handler })`` is the same shape with ``url`` for the path. Both are read off the
object literal itself, wherever it sits, and every one of them goes through the
same ``_emit_route`` naming path the decorator and registration styles use.

The negatives pin what the object-literal hook must not swallow: an HTTP client
options object, an object with no handler, a relative path, and a computed verb.
"""

from __future__ import annotations

import pytest

from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.ingestion.languages.base import ExtractionResult, LanguageExtractor, SeamSymbols


def _extract(language: str, file_path: str, source: str) -> ExtractionResult:
    extractor = get_extractor(language)
    assert extractor is not None, f"no extractor registered for {language}"
    return extractor.extract_all(file_path, "sp", source.encode())


def _routes(result: ExtractionResult) -> dict[tuple[str, str], str]:
    return {(r.method, r.path): r.handler_qualified_name for r in result.routes}


HAPI_TABLE = """
const Handler = require('./handler')
module.exports = [
  { method: 'GET', path: '/participants', handler: Handler.getAll, options: { tags: ['api'] } },
  { method: ['POST', 'PUT'], path: '/participants/{name}', handler: Handler.upsert },
  { method: '*', path: '/echo', handler: (req, h) => h.response() },
  { method: ['GET', '*'], path: '/mixed', handler: Handler.mixed },
]
"""


def test_hapi_object_table_yields_one_route_per_verb() -> None:
    result = _extract("javascript", "src/api/participants/routes.js", HAPI_TABLE)
    routes = _routes(result)
    assert ("GET", "/participants") in routes
    assert ("POST", "/participants/{name}") in routes and ("PUT", "/participants/{name}") in routes
    assert ("ALL", "/echo") in routes
    assert [k for k in routes if k[1] == "/mixed"] == [("ALL", "/mixed")]  # review focus 1
    assert all(r.framework == "hapi" for r in result.routes)


def test_server_route_inline_object_is_a_route() -> None:
    src = "server.route({ method: 'GET', path: '/health', handler: health })"
    assert ("GET", "/health") in _routes(_extract("javascript", "src/server.js", src))


def test_fastify_route_object_uses_url_key() -> None:
    src = "fastify.route({ method: 'POST', url: '/items', handler: createItem })"
    result = _extract("javascript", "src/app.js", src)
    assert _routes(result) == {("POST", "/items"): "src.app.createItem"}
    assert result.routes[0].framework == "fastify"


@pytest.mark.parametrize(
    "src",
    [
        "axios({ method: 'GET', url: 'http://x/y' })",  # review focus 2
        "const o = { method: 'GET', path: '/x' }",  # no handler
        "const o = { method: 'GET', path: 'relative', handler: h }",  # no leading slash
        "const o = { method: verb, path: '/x', handler: h }",  # computed verb
        "router.get('users', '/users/:id', h)",  # koa-router named route: first arg is a name
    ],
)
def test_object_literals_that_are_not_route_tables(src: str) -> None:
    assert _routes(_extract("javascript", "src/a.js", src)) == {}


def test_same_contract_from_table_and_registration_is_one_component() -> None:
    src = "const t = { method: 'GET', path: '/x', handler: h }; server.route(t); app.get('/x', h)"
    result = _extract("javascript", "src/a.js", src)
    assert sum(1 for c in result.components if c.type == "route") == 1


def test_call_route_prefix_default_is_none_and_hook_defaults_are_empty() -> None:
    # The base-class defaults, called on a Python parse: Python overrides all three
    # now, so the defaults are asked of LanguageExtractor directly.
    ex = get_extractor("python")
    assert ex is not None
    assert LanguageExtractor.route_table_node_types == frozenset()
    root = ex._parser().parse(b"app.get('/x', handler)").root_node
    call = root.named_children[0].named_children[0]
    assert call.type == "call"
    handler = call.child_by_field_name("arguments").named_children[1]
    assert LanguageExtractor.call_route_prefix(ex, call) is None
    assert LanguageExtractor.handler_qualified_symbol(ex, handler, SeamSymbols()) is None


@pytest.mark.parametrize(
    ("path", "src", "route", "handler"),
    [
        (
            "src/a.js",
            "module.exports = [{ method: 'GET', path: '/a', options: { handler: A.b } }]",
            ("GET", "/a"),
            "src.a.b",
        ),
        (
            "src/a.js",
            "module.exports = [{ method: 'GET', path: '/b', config: { handler: c } }]",
            ("GET", "/b"),
            "src.a.c",
        ),
        # A nested handler through an imported receiver is named after its module.
        (
            "src/api/routes.js",
            (
                "const H = require('./handler')\n"
                "module.exports = [{ method: 'GET', path: '/a', options: { handler: H.b } }]"
            ),
            ("GET", "/a"),
            "src.api.handler.b",
        ),
    ],
)
def test_nested_handler_keys_yield_a_hapi_route(
    path: str, src: str, route: tuple[str, str], handler: str
) -> None:
    result = _extract("javascript", path, src)
    assert _routes(result) == {route: handler}
    assert [r.framework for r in result.routes] == ["hapi"]


def test_shorthand_handler_property_is_a_route() -> None:
    src = "const handler = () => {}\nmodule.exports = [{ method: 'GET', path: '/x', handler }]"
    assert _routes(_extract("javascript", "src/a.js", src)) == {("GET", "/x"): "src.a.handler"}


def test_shorthand_handler_imported_by_name_is_named_after_its_module() -> None:
    src = (
        "const { handler } = require('./handlers/health')\n"
        "module.exports = [{ method: 'GET', path: '/x', handler }]"
    )
    assert _routes(_extract("javascript", "src/a.js", src)) == {
        ("GET", "/x"): "src.handlers.health.handler"
    }
