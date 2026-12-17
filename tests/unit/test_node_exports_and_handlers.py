"""
CommonJS export components and import-aware handler names.

A CommonJS module names its functions by assigning them to ``exports`` - there
is no declaration to carry the name - so ``exports.f = () => {}`` and
``module.exports = { f: () => {} }`` are the component ``<module>.f``. A route
registered with a handler from another module (``Handler.getAll`` after
``const Handler = require('./handler')``) is named after that module, so the
route's HANDLED_BY lands on the component the sibling file declares.
"""

from __future__ import annotations

import pytest

from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.ingestion.languages.base import ExtractionResult


def _extract(language: str, file_path: str, source: str) -> ExtractionResult:
    extractor = get_extractor(language)
    assert extractor is not None, f"no extractor registered for {language}"
    return extractor.extract_all(file_path, "sp", source.encode())


def _function_names(result: ExtractionResult) -> set[str]:
    return {c.qualified_name for c in result.components if c.type == "function"}


def test_exports_assignment_is_a_function_component():
    src = "exports.getAll = async (req, h) => { return [] }"
    names = {c.qualified_name for c in _extract("javascript", "src/api/handler.js", src).components if c.type == "function"}
    assert "src.api.handler.getAll" in names


def test_module_exports_object_functions_are_components():
    src = "module.exports = { getAll: async () => [], getByName: function () {} }"
    names = {c.qualified_name for c in _extract("javascript", "src/h.js", src).components if c.type == "function"}
    assert names >= {"src.h.getAll", "src.h.getByName"}


def test_module_exports_object_with_member_values_adds_no_components():
    src = "const health = require('./health'); module.exports = { HealthGet: health.get }"
    assert not [c for c in _extract("javascript", "src/api/index.js", src).components if c.type == "function"]


def test_registered_handler_through_require_is_qualified_to_the_sibling_module():
    src = "const Handler = require('./handler')\nmodule.exports = [{ method: 'GET', path: '/p', handler: Handler.getAll }]"
    result = _extract("javascript", "src/api/participants/routes.js", src)
    assert result.routes[0].handler_qualified_name == "src.api.participants.handler.getAll"


def test_registered_handler_through_named_import_is_qualified():
    src = "import { list } from '../handlers/orders'\napp.get('/orders', list)"
    result = _extract("typescript", "src/routes/orders.ts", src)
    assert result.routes[0].handler_qualified_name == "src.handlers.orders.list"


def test_unknown_receiver_falls_back_to_current_scope():
    src = "app.get('/x', Thing.handle)"
    result = _extract("javascript", "src/a.js", src)
    assert result.routes[0].handler_qualified_name == "src.a.handle"


# --- beyond the brief: the other export and import shapes it names ----------


def test_module_exports_member_assignment_is_a_function_component():
    src = "module.exports.getAll = function (req, h) { return [] }"
    result = _extract("javascript", "src/api/handler.js", src)
    assert "src.api.handler.getAll" in _function_names(result)
    component = next(c for c in result.components if c.qualified_name == "src.api.handler.getAll")
    assert component.arity == 2


def test_exports_object_assignment_functions_are_components():
    src = "exports = { ping: () => 'pong' }"
    assert "src.h.ping" in _function_names(_extract("javascript", "src/h.js", src))


def test_module_exports_shorthand_of_declared_functions_adds_nothing_new():
    src = "function getAll() {}\nconst getByName = () => {}\nmodule.exports = { getAll, getByName }"
    assert _function_names(_extract("javascript", "src/h.js", src)) == {"src.h.getAll", "src.h.getByName"}


@pytest.mark.parametrize(
    "src",
    [
        # An inline handler in a route object is anonymous, as before.
        "module.exports = [{ method: 'GET', path: '/a', handler: (req, h) => h.response() }]",
        # An object that is not the module's export names nothing.
        "const table = { getAll: () => [] }",
        "server.route({ method: 'GET', path: '/a', handler: function (req, h) {} })",
    ],
)
def test_function_values_outside_the_export_object_stay_unnamed(src: str):
    assert _function_names(_extract("javascript", "src/a.js", src)) == set()


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        ("import Handler from './handler'\napp.get('/p', Handler.getAll)", "src.api.handler.getAll"),
        ("import * as Handler from './handler'\napp.get('/p', Handler.getAll)", "src.api.handler.getAll"),
        ("import { getAll as all } from './handler'\napp.get('/p', all)", "src.api.handler.getAll"),
        ("const { getAll } = require('./handler')\napp.get('/p', getAll)", "src.api.handler.getAll"),
        ("const { getAll: all } = require('./handler')\napp.get('/p', all)", "src.api.handler.getAll"),
        ("const Handler = require('../lib/handler.js')\napp.get('/p', Handler.getAll)", "src.lib.handler.getAll"),
        # A package import is not a module in the space: the current scope names it.
        ("const Handler = require('handler')\napp.get('/p', Handler.getAll)", "src.api.routes.getAll"),
        ("import { getAll } from 'handler'\napp.get('/p', getAll)", "src.api.routes.getAll"),
    ],
)
def test_handler_names_follow_each_import_shape(src: str, expected: str):
    result = _extract("javascript", "src/api/routes.js", src)
    assert [r.handler_qualified_name for r in result.routes] == [expected]


def test_a_local_rebinding_shadows_the_import():
    src = (
        "const Handler = require('./handler')\n"
        "function mount(app) { const Handler = makeHandler(); app.get('/p', Handler.getAll) }"
    )
    result = _extract("javascript", "src/api/routes.js", src)
    assert [r.handler_qualified_name for r in result.routes] == ["src.api.routes.mount.getAll"]
