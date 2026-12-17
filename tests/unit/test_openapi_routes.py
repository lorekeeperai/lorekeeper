"""OpenAPI / Swagger documents as route components.

A service that publishes its contract as an OpenAPI 3 or Swagger 2 document
declares routes no AST walk can see - a connexion or code-generated server routes
from the document itself. The reader turns each ``(method, path)`` of such a
document into the same route node the language walk emits, so the linker needs
nothing new; the builder pass dedupes it onto an AST route of the same contract.
"""

import logging
from pathlib import Path

import pytest

from lorekeeper.cross_repo.route_detector import route_qualified_name
from lorekeeper.ingestion import openapi_routes
from lorekeeper.ingestion.connectors.base import ChangedFile
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.ingestion.languages.base import ExtractionResult
from lorekeeper.ingestion.openapi_routes import (
    SpecRoutes,
    discover_openapi_documents,
    is_openapi_document,
    read_openapi_routes,
)
from lorekeeper.models.schema import KnowledgeBase

SWAGGER2 = (
    b'swagger: "2.0"\nbasePath: /api\npaths:\n  /oracles:\n    get:\n      operationId: OraclesGet\n'
    b"    post:\n      operationId: OraclesPost\n  /oracles/{ID}:\n    put:\n"
    b"      operationId: OraclesByIdPut\n"
)


def test_swagger2_routes_carry_base_path_and_operation_ids():
    spec = read_openapi_routes("src/interface/admin-swagger.yaml", SWAGGER2, "sp")
    assert {(r.method, r.path) for r in spec.routes} == {
        ("GET", "/api/oracles"),
        ("POST", "/api/oracles"),
        ("PUT", "/api/oracles/{ID}"),
    }
    comp = next(c for c in spec.components if c.name == "GET /api/oracles")
    assert (comp.framework, comp.operation_id, comp.file_path) == (
        "openapi",
        "OraclesGet",
        "src/interface/admin-swagger.yaml",
    )
    assert spec.operation_ids[comp.id] == "OraclesGet"


def test_a_spec_route_component_has_the_ast_route_component_shape():
    spec = read_openapi_routes("api.yaml", SWAGGER2, "sp")
    comp = next(c for c in spec.components if c.name == "PUT /api/oracles/{ID}")
    qn = route_qualified_name("PUT", "/api/oracles/{ID}")
    assert comp.id == f"sp::{qn}"
    assert (comp.type, comp.qualified_name, comp.stable_key) == ("route", qn, qn)
    assert (comp.language, comp.space_id) == ("openapi", "sp")
    # The line the operation's method key is written on.
    assert comp.start_line == comp.end_line == 10
    route = next(r for r in spec.routes if r.method == "PUT")
    assert route.handler_qualified_name == ""
    assert route.framework == "openapi"
    assert route.route_component_id == comp.id
    assert route.line == 10
    assert spec.bindings == [] and spec.skipped_refs == 0


def test_openapi3_servers_prefix_only_when_all_agree():
    agree = (
        b"openapi: 3.0.1\nservers:\n  - url: https://a.example.com/v1\n  - url: /v1/\n"
        b"paths:\n  /orders:\n    get:\n      operationId: OrdersGet\n"
    )
    spec = read_openapi_routes("api.yaml", agree, "sp")
    assert [(r.method, r.path) for r in spec.routes] == [("GET", "/v1/orders")]
    assert spec.notes == []

    disagree = agree.replace(b"url: /v1/", b"url: /v2")
    spec = read_openapi_routes("api.yaml", disagree, "sp")
    assert [(r.method, r.path) for r in spec.routes] == [("GET", "/orders")]
    assert len(spec.notes) == 1 and "servers" in spec.notes[0]

    templated = (
        b"openapi: 3.0.1\nservers:\n  - url: https://a.example.com/{basePath}\n"
        b"paths:\n  /orders:\n    get: {}\n"
    )
    spec = read_openapi_routes("api.yaml", templated, "sp")
    assert [(r.method, r.path) for r in spec.routes] == [("GET", "/orders")]
    assert len(spec.notes) == 1 and "servers templated; no prefix applied" in spec.notes[0]


@pytest.mark.parametrize("server", [
    "'{protocol}://{host}/switch'",       # templated host, literal path
    "https://{host}/switch/",
    "'protocol://hostname:<port>/switch/'",  # a placeholder written without braces
    "https://gw.example.com/switch\n    variables:\n      env:\n        default: prod",
])
def test_a_templated_server_contributes_no_prefix(server):
    # A server URL with a template variable is a deployment's view of
    # the service (a gateway path); a sibling calls the service at its own path.
    doc = (
        f"openapi: 3.0.1\nservers:\n  - url: {server}\n"
        "paths:\n  /transfers:\n    post: {}\n"
    ).encode()
    spec = read_openapi_routes("api.yaml", doc, "sp")
    assert [(r.method, r.path) for r in spec.routes] == [("POST", "/transfers")]
    assert len(spec.notes) == 1 and "servers templated; no prefix applied" in spec.notes[0]


def test_literal_servers_still_prefix_beside_a_templated_one():
    doc = (
        b"openapi: 3.0.1\nservers:\n  - url: https://a.example.com/v1\n  - url: '{scheme}://b/v9'\n"
        b"paths:\n  /orders:\n    get: {}\n"
    )
    spec = read_openapi_routes("api.yaml", doc, "sp")
    assert [(r.method, r.path) for r in spec.routes] == [("GET", "/v1/orders")]
    assert len(spec.notes) == 1 and "servers templated" in spec.notes[0]


def test_only_operation_keys_of_a_path_item_are_routes():
    data = (
        b"openapi: 3.1.0\npaths:\n  /orders:\n    summary: s\n    parameters: []\n"
        b"    x-internal: true\n    servers: []\n    delete:\n      operationId: Del\n"
        b"    trace: {}\n  x-ext: {}\n"
    )
    spec = read_openapi_routes("api.yaml", data, "sp")
    assert sorted((r.method, r.path) for r in spec.routes) == [
        ("DELETE", "/orders"),
        ("TRACE", "/orders"),
    ]
    trace = next(c for c in spec.components if c.name == "TRACE /orders")
    assert trace.operation_id is None
    assert list(spec.operation_ids.values()) == ["Del"]


def test_json_document_is_read_too():
    data = (
        b'{\n  "swagger": "2.0",\n  "basePath": "/api",\n  "paths": {\n'
        b'    "/orders/{id}": {\n      "get": {"operationId": "OrderGet"},\n'
        b'      "parameters": []\n    }\n  }\n}\n'
    )
    assert is_openapi_document(data)
    spec = read_openapi_routes("api.json", data, "sp")
    assert [(r.method, r.path) for r in spec.routes] == [("GET", "/api/orders/{id}")]
    comp = spec.components[0]
    assert (comp.operation_id, comp.start_line) == ("OrderGet", 6)


def test_paths_ref_outside_repo_is_skipped_not_raised():
    data = b'openapi: 3.0.0\npaths:\n  $ref: "../../other-repo/paths.yaml"\n'
    spec = read_openapi_routes("api.yaml", data, "sp")
    assert (spec.routes, spec.skipped_refs) == ([], 1)


def test_a_path_item_ref_inside_the_repo_is_followed_one_hop(tmp_path: Path):
    (tmp_path / "spec").mkdir()
    (tmp_path / "spec" / "paths").mkdir()
    (tmp_path / "spec" / "paths" / "orders.yaml").write_text(
        "get:\n  operationId: OrdersGet\n"
    )
    (tmp_path / "spec" / "paths" / "items.yaml").write_text(
        "items:\n  post:\n    operationId: ItemsPost\n  hop:\n    $ref: './orders.yaml'\n"
    )
    data = (
        b"openapi: 3.0.0\npaths:\n"
        b"  /orders:\n    $ref: './paths/orders.yaml'\n"
        b"  /items:\n    $ref: './paths/items.yaml#/items'\n"
        b"  /twice:\n    $ref: './paths/items.yaml#/hop'\n"
        b"  /missing:\n    $ref: './paths/none.yaml'\n"
        b"  /local:\n    $ref: '#/components/pathItems/Local'\n"
        b"components:\n  pathItems:\n    Local:\n      head: {}\n"
    )
    spec = read_openapi_routes("spec/api.yaml", data, "sp", repo_root=tmp_path)
    assert sorted((r.method, r.path) for r in spec.routes) == [
        ("GET", "/orders"),
        ("HEAD", "/local"),
        ("POST", "/items"),
    ]
    # /twice is a second hop, /missing resolves to nothing.
    assert spec.skipped_refs == 2
    orders = next(c for c in spec.components if c.name == "GET /orders")
    assert orders.operation_id == "OrdersGet"


def test_a_paths_ref_inside_the_repo_is_followed(tmp_path: Path):
    (tmp_path / "paths.json").write_text(
        '{"/a/b~1c": {"/x": {"get": {"operationId": "X"}}}}'
    )
    # "~1" is "/", "~0" is "~": the pointer selects the key "/a/b~1c".
    data = b'openapi: 3.0.0\npaths:\n  $ref: "paths.json#/~1a~1b~01c"\n'
    spec = read_openapi_routes("api.yaml", data, "sp", repo_root=tmp_path)
    assert [(r.method, r.path) for r in spec.routes] == [("GET", "/x")]
    assert spec.skipped_refs == 0


def test_a_malformed_document_yields_an_empty_result_and_a_note():
    spec = read_openapi_routes("api.yaml", b"openapi: 3.0.0\npaths: [\n", "sp")
    assert (spec.components, spec.routes, spec.skipped_refs) == ([], [], 0)
    assert len(spec.notes) == 1
    spec = read_openapi_routes("api.json", b'{"openapi": "3.0.0", "paths": {', "sp")
    assert (spec.components, spec.routes) == ([], [])
    assert len(spec.notes) == 1


def test_is_openapi_document_rejects_compose_and_k8s():
    compose = b"services:\n  docs:\n    image: swaggerapi/swagger-ui\n    environment:\n      openapi: x\n"
    k8s = (
        b"apiVersion: apps/v1\nkind: Deployment\nmetadata:\n  name: swagger\n"
        b"spec:\n  template:\n    metadata:\n      labels:\n        openapi: '3'\n"
    )
    assert not is_openapi_document(compose)
    assert not is_openapi_document(k8s)
    assert not is_openapi_document(b'swagger: "1.2"\n')
    assert not is_openapi_document(b"openapi: 2.0\n")
    assert not is_openapi_document(b"name: plain\n")
    assert not is_openapi_document(b"\xff\xfe not text openapi")
    assert is_openapi_document(b"openapi: 3.0.0\npaths: {}\n")
    assert is_openapi_document(SWAGGER2)


def test_discovery_keeps_only_openapi_documents_and_honours_excludes(tmp_path: Path):
    (tmp_path / "api.yaml").write_bytes(SWAGGER2)
    (tmp_path / "compose.yml").write_text("services:\n  web:\n    image: swagger\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "spec.json").write_text('{"openapi": "3.0.0"}')
    (tmp_path / "big.yaml").write_bytes(b"openapi: 3.0.0\n" + b"#" * (600 * 1024))
    notes: list = []
    found = discover_openapi_documents(tmp_path, ["node_modules"], notes=notes)
    assert found == [tmp_path / "api.yaml"]
    assert len(notes) == 1 and "big.yaml" in notes[0]


def _repo_with_spec_and_express_route(tmp_path: Path) -> None:
    (tmp_path / "routes.js").write_text(
        "const app = require('express')();\n"
        "function health(req, res) { res.send('ok'); }\n"
        "app.get('/health', health);\n"
    )
    (tmp_path / "api.yaml").write_text(
        "openapi: 3.0.0\npaths:\n  /health:\n    get:\n      operationId: HealthGet\n"
        "  /orders:\n    post:\n      operationId: OrdersPost\n"
    )


def test_builder_dedupes_spec_route_onto_ast_route(tmp_path: Path):
    _repo_with_spec_and_express_route(tmp_path)
    builder = KnowledgeBaseBuilder("sp", "https://example.com/sp.git", "sha1")
    kb = builder.process_repository(tmp_path, [])
    routes = [c for c in kb.components if c.type == "route" and c.name == "GET /health"]
    assert len(routes) == 1
    assert routes[0].framework == "express" and routes[0].operation_id == "HealthGet"
    assert len(kb.components) == len({c.id for c in kb.components})

    orders = next(c for c in kb.components if c.name == "POST /orders")
    assert (orders.framework, orders.operation_id) == ("openapi", "OrdersPost")
    # An AST route already produced its Route record; only the new one is added.
    assert sorted((r.method, r.path, r.framework) for r in builder.routes) == [
        ("GET", "/health", "express"),
        ("POST", "/orders", "openapi"),
    ]
    assert builder.spec_operation_ids == {
        "sp::route:GET:/health": "HealthGet",
        "sp::route:POST:/orders": "OrdersPost",
    }
    assert kb.metadata["openapi_documents"] == 1
    assert kb.metadata["openapi_routes"] == 2
    assert kb.metadata["openapi_skipped_refs"] == 0
    # A spec route has no handler, and that is not a dangling seam.
    assert kb.metadata["unresolved_seam_endpoints"]["route_handlers"] == 0


def test_builder_metadata_counts_skipped_refs(tmp_path: Path):
    (tmp_path / "api.yaml").write_text(
        "openapi: 3.0.0\npaths:\n  /a:\n    $ref: '../outside.yaml'\n  /b:\n    get: {}\n"
    )
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    assert kb.metadata["openapi_documents"] == 1
    assert kb.metadata["openapi_routes"] == 1
    assert kb.metadata["openapi_skipped_refs"] == 1
    assert [c.name for c in kb.components if c.type == "route"] == ["GET /b"]


def test_a_repo_without_a_spec_reports_zero(tmp_path: Path):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    assert (
        kb.metadata["openapi_documents"],
        kb.metadata["openapi_routes"],
        kb.metadata["openapi_skipped_refs"],
    ) == (0, 0, 0)


def test_the_incremental_build_reads_every_spec_and_keeps_the_ast_route(tmp_path: Path):
    _repo_with_spec_and_express_route(tmp_path)
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    (tmp_path / "other.js").write_text("function other() { return 1; }\n")
    (tmp_path / "api.yaml").write_text(
        "openapi: 3.0.0\npaths:\n  /health:\n    get:\n      operationId: HealthCheck\n"
        "  /orders:\n    post:\n      operationId: OrdersPost\n"
    )
    builder = KnowledgeBaseBuilder("sp", "u", "sha2")
    rebuilt = builder.process_incremental(
        tmp_path, kb, [ChangedFile("other.js", "added"), ChangedFile("api.yaml", "modified")], []
    )
    assert len(rebuilt.components) == len({c.id for c in rebuilt.components})
    health = [c for c in rebuilt.components if c.name == "GET /health"]
    assert len(health) == 1
    assert (health[0].framework, health[0].operation_id) == ("express", "HealthCheck")
    orders = [c for c in rebuilt.components if c.name == "POST /orders"]
    assert len(orders) == 1 and orders[0].framework == "openapi"
    assert rebuilt.metadata["openapi_documents"] == 1
    assert rebuilt.metadata["openapi_routes"] == 2
    # The prior KB's components were not mutated by the rebuild.
    prior = next(c for c in kb.components if c.name == "GET /health")
    assert prior.operation_id == "HealthGet"


def test_a_yaml_flow_mapping_and_nested_aliases_are_read():
    flow = b"{openapi: 3.0.0, paths: {/a: {get: {operationId: A}}}}\n"
    assert [(r.method, r.path) for r in read_openapi_routes("api.yaml", flow, "sp").routes] == [
        ("GET", "/a")
    ]
    # Ten levels of ten aliases: converted once per node, not once per expansion.
    lines = ["openapi: 3.0.0", "x0: &x0 [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]"]
    for i in range(1, 10):
        lines.append(f"x{i}: &x{i} [" + ", ".join([f"*x{i - 1}"] * 10) + "]")
    lines += ["paths:", "  /b:", "    get: {}"]
    spec = read_openapi_routes("api.yaml", "\n".join(lines).encode(), "sp")
    assert [(r.method, r.path) for r in spec.routes] == [("GET", "/b")]


# --- Task 9: operationId -> handler bindings -----------------------------------


def _extract(language: str, file_path: str, source: str) -> ExtractionResult:
    extractor = get_extractor(language)
    assert extractor is not None, f"no extractor registered for {language}"
    return extractor.extract_all(file_path, "sp", source.encode())


def _bindings(result: ExtractionResult) -> set[tuple[str, str]]:
    return {(b.operation_id, b.handler_qualified_name) for b in result.operation_bindings}


def test_module_exports_handler_map_yields_bindings() -> None:
    src = (
        "const health = require('./health')\nconst quotesById = require('./quotes/{id}')\n"
        "module.exports = { HealthGet: health.get, QuotesByIdGet: quotesById.get }"
    )
    result = _extract("javascript", "src/api/index.js", src)
    assert _bindings(result) == {
        ("HealthGet", "src.api.health.get"),
        ("QuotesByIdGet", "src.api.quotes.{id}.get"),
    }
    binding = next(b for b in result.operation_bindings if b.operation_id == "HealthGet")
    assert (binding.file_path, binding.line) == ("src/api/index.js", 3)


def test_register_call_yields_bindings() -> None:
    src = (
        "import quotes from './quotes'\n"
        "import { listPets } from './pets'\n"
        "function getHealth(c, req, res) { return res.json({}) }\n"
        "api.register({ HealthGet: getHealth, 'QuotesGet': quotes.list, PetsGet, listPets })\n"
    )
    result = _extract("typescript", "src/server.ts", src)
    assert _bindings(result) == {
        ("HealthGet", "src.server.getHealth"),
        ("QuotesGet", "src.quotes.list"),
        ("PetsGet", "src.server.PetsGet"),
        ("listPets", "src.pets.listPets"),
    }


def test_openapi_backend_handlers_and_a_spec_path_beside_a_handler_map_yield_bindings() -> None:
    src = (
        "const h = require('./handlers')\n"
        "const api = new OpenAPIBackend({ definition: './api.yaml', handlers: { A: h.a } })\n"
        "setup('./api.yaml', { B: h.b })\n"
        "Lib.server.start({ C: h.c }, 'spec/API.JSON')\n"
    )
    assert _bindings(_extract("javascript", "src/index.js", src)) == {
        ("A", "src.handlers.a"),
        ("B", "src.handlers.b"),
        ("C", "src.handlers.c"),
    }


def test_handler_maps_out_of_context_or_with_non_symbol_values_yield_nothing() -> None:
    src = (
        "const h = require('./handlers')\n"
        "api.register('HealthGet', h.health)\n"  # the two-argument form is out of scope
        "api.register({ A: h.a, B: () => 1 })\n"  # a function value disqualifies the map
        "api.register({ A: h.a, B: 'x' })\n"  # so does a literal
        "other({ A: h.a })\n"  # not a handler-map context
        "const m = { A: h.a }\n"
        "init.initialise(cfg, { A: h.a })\n"  # no spec-path string beside the map
        "setup('./api.yaml', { A: h.a, B: function () {} })\n"  # a function value
        "setup('./notes.txt', { A: h.a })\n"  # a string that is not a spec path
        "new Other({ handlers: { A: h.a } })\n"
        "module.exports = { run: function () {} }\n"
    )
    assert _bindings(_extract("javascript", "src/index.js", src)) == set()


def test_connexion_dotted_operation_id_is_the_handler() -> None:
    data = (
        b"openapi: 3.0.0\npaths:\n"
        b"  /pets:\n    get:\n      operationId: app.api.pets.list\n"
        b"  /pets/{id}:\n    x-openapi-router-controller: app.api.pet\n"
        b"    get:\n      operationId: get\n"
        b"    delete:\n      x-openapi-router-controller: app.api.admin\n      operationId: remove\n"
        b"  /plain:\n    get:\n      operationId: PlainGet\n"
    )
    spec = read_openapi_routes("spec/api.yaml", data, "sp")
    assert {(b.operation_id, b.handler_qualified_name) for b in spec.bindings} == {
        ("app.api.pets.list", "app.api.pets.list"),
        ("get", "app.api.pet.get"),
        ("remove", "app.api.admin.remove"),
    }
    listing = next(b for b in spec.bindings if b.operation_id == "app.api.pets.list")
    assert (listing.file_path, listing.line) == ("spec/api.yaml", 4)


def _repo_with_handler_map(tmp_path: Path) -> None:
    (tmp_path / "src" / "api").mkdir(parents=True)
    (tmp_path / "src" / "api" / "health.js").write_text(
        "exports.get = function (req, res) { res.send('ok') }\n"
    )
    (tmp_path / "src" / "api" / "index.js").write_text(
        "const health = require('./health')\n"
        "module.exports = { HealthGet: health.get, Unknown: health.get }\n"
    )
    (tmp_path / "api.yaml").write_text(
        "openapi: 3.0.0\npaths:\n  /health:\n    get:\n      operationId: HealthGet\n"
    )


def test_builder_binds_spec_route_to_handler_via_binding(tmp_path: Path) -> None:
    _repo_with_handler_map(tmp_path)
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    route_id = "sp::" + route_qualified_name("GET", "/health")
    handler = next(c for c in kb.components if c.qualified_name == "src.api.health.get")
    assert kb.handled_by[route_id] == [handler.id]
    assert kb.metadata["openapi_bindings"] == 1
    assert kb.metadata["openapi_bindings_unmatched"] == 1  # `Unknown` names no spec route
    assert kb.metadata["routes_without_handler"] == 0
    # The unmatched binding is not persisted as an edge.
    assert [e.to_name for e in kb.extracted_edges if e.edge_type == "HANDLED_BY"] == [
        "src.api.health.get"
    ]


def test_builder_binds_connexion_handler(tmp_path: Path) -> None:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "pets.py").write_text("def list_pets():\n    return []\n")
    (tmp_path / "api.yaml").write_text(
        "openapi: 3.0.0\npaths:\n  /pets:\n    get:\n      operationId: app.pets.list_pets\n"
    )
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    handler = next(c for c in kb.components if c.qualified_name == "app.pets.list_pets")
    assert kb.handled_by["sp::" + route_qualified_name("GET", "/pets")] == [handler.id]


JAVA_API = (
    "package com.example.api;\n"
    "public interface PetsApi {\n"
    "    String {name}();\n"
    "}\n"
)


def _spec_with_pets_get(tmp_path: Path) -> None:
    (tmp_path / "api.yaml").write_text(
        "openapi: 3.0.0\npaths:\n  /pets:\n    get:\n      operationId: listPets\n"
    )


def test_builder_binds_java_method_named_as_operation_id_when_unique(tmp_path: Path) -> None:
    _spec_with_pets_get(tmp_path)
    (tmp_path / "PetsApi.java").write_text(JAVA_API.replace("{name}", "listPets"))
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    method = next(c for c in kb.components if c.type == "method" and c.name == "listPets")
    assert kb.handled_by["sp::" + route_qualified_name("GET", "/pets")] == [method.id]
    assert kb.metadata["openapi_bindings"] == 1


def test_two_methods_named_as_operation_id_bind_nothing(tmp_path: Path) -> None:
    _spec_with_pets_get(tmp_path)
    (tmp_path / "PetsApi.java").write_text(JAVA_API.replace("{name}", "listPets"))
    (tmp_path / "OtherApi.java").write_text(
        JAVA_API.replace("PetsApi", "OtherApi").replace("{name}", "listPets")
    )
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    assert "sp::" + route_qualified_name("GET", "/pets") not in kb.handled_by
    assert kb.metadata["openapi_bindings"] == 0
    assert kb.metadata["routes_without_handler"] == 1


def test_incremental_build_keeps_a_spec_route_binding_from_an_untouched_file(tmp_path: Path) -> None:
    _repo_with_handler_map(tmp_path)
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    route_id = "sp::" + route_qualified_name("GET", "/health")
    (tmp_path / "other.js").write_text("function other() { return 1; }\n")
    rebuilt = KnowledgeBaseBuilder("sp", "u", "sha2").process_incremental(
        tmp_path, kb, [ChangedFile("other.js", "added")], []
    )
    assert rebuilt.handled_by[route_id] == kb.handled_by[route_id]
    # Re-running the pass does not pile up copies of the binding edge.
    handled = [e for e in rebuilt.extracted_edges if e.edge_type == "HANDLED_BY"]
    assert len(handled) == 1
    # Touching the handler-map file re-reads its bindings.
    again = KnowledgeBaseBuilder("sp", "u", "sha3").process_incremental(
        tmp_path, rebuilt, [ChangedFile("src/api/index.js", "modified")], []
    )
    assert again.handled_by[route_id] == kb.handled_by[route_id]
    assert len([e for e in again.extracted_edges if e.edge_type == "HANDLED_BY"]) == 1


# --- carried from the Task 8 review ----------------------------------------------


def test_one_bad_ref_is_skipped_not_the_whole_document(tmp_path: Path) -> None:
    (tmp_path / "dir.yaml").mkdir()  # a directory where a file is expected
    data = (
        b"openapi: 3.0.0\npaths:\n"
        b'  /nul:\n    $ref: "./a\\0.yaml"\n'
        b"  /dir:\n    $ref: './dir.yaml'\n"
        b"  /b:\n    get: {}\n"
    )
    spec = read_openapi_routes("api.yaml", data, "sp", repo_root=tmp_path)
    assert [(r.method, r.path) for r in spec.routes] == [("GET", "/b")]
    assert spec.skipped_refs == 2
    assert spec.notes == []


def test_an_unexpected_reader_error_is_logged_and_noted(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(*_args: object, **_kwargs: object) -> SpecRoutes:
        raise RuntimeError("bug")

    monkeypatch.setattr(openapi_routes, "_read", boom)
    with caplog.at_level(logging.WARNING, logger=openapi_routes.__name__):
        spec = read_openapi_routes("api.yaml", SWAGGER2, "sp")
    assert len(spec.notes) == 1 and "RuntimeError" in spec.notes[0]
    assert any("RuntimeError" in r.getMessage() for r in caplog.records)


def test_an_expected_parse_error_is_noted_without_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=openapi_routes.__name__):
        spec = read_openapi_routes("api.yaml", b"openapi: 3.0.0\npaths: [\n", "sp")
    assert len(spec.notes) == 1
    assert caplog.records == []


def test_is_openapi_document_logs_an_unexpected_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def boom(_data: bytes) -> object:
        raise RuntimeError("bug")

    monkeypatch.setattr(openapi_routes, "_load", boom)
    with caplog.at_level(logging.WARNING, logger=openapi_routes.__name__):
        assert not is_openapi_document(SWAGGER2)
    assert any("RuntimeError" in r.getMessage() for r in caplog.records)


def test_incremental_build_with_only_the_ast_file_changed_keeps_the_operation_id(tmp_path: Path) -> None:
    _repo_with_spec_and_express_route(tmp_path)
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    (tmp_path / "routes.js").write_text(
        "const app = require('express')();\n"
        "function health(req, res) { res.send('fine'); }\n"
        "app.get('/health', health);\n"
    )
    rebuilt = KnowledgeBaseBuilder("sp", "u", "sha2").process_incremental(
        tmp_path, kb, [ChangedFile("routes.js", "modified")], []
    )
    health = [c for c in rebuilt.components if c.name == "GET /health"]
    assert len(health) == 1
    assert (health[0].framework, health[0].operation_id) == ("express", "HealthGet")


def _handlers_by_name(kb: KnowledgeBase, route_id: str) -> set[str]:
    by_id = {c.id: c.qualified_name for c in kb.components}
    return {by_id[h] for h in kb.handled_by.get(route_id, [])}


def _incremental_after_unrelated_file(tmp_path: Path) -> tuple[KnowledgeBase, KnowledgeBase]:
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    (tmp_path / "other.js").write_text("function other() { return 1; }\n")
    rebuilt = KnowledgeBaseBuilder("sp", "u", "sha2").process_incremental(
        tmp_path, kb, [ChangedFile("other.js", "added")], []
    )
    return kb, rebuilt


def test_incremental_build_keeps_the_ast_handler_beside_the_spec_handler(tmp_path: Path) -> None:
    (tmp_path / "routes.js").write_text(
        "const app = require('express')();\n"
        "function health(req, res) { res.send('ok'); }\n"
        "app.get('/health', health);\n"
    )
    (tmp_path / "ops.js").write_text("function HealthGet() { return 1; }\n")
    (tmp_path / "api.yaml").write_text(
        "openapi: 3.0.0\npaths:\n  /health:\n    get:\n      operationId: HealthGet\n"
    )
    route_id = "sp::" + route_qualified_name("GET", "/health")
    kb, rebuilt = _incremental_after_unrelated_file(tmp_path)
    assert _handlers_by_name(kb, route_id) == {"ops.HealthGet", "routes.health"}
    assert _handlers_by_name(rebuilt, route_id) == {"ops.HealthGet", "routes.health"}


def test_incremental_build_with_spec_handler_equal_to_ast_handler_keeps_one(tmp_path: Path) -> None:
    (tmp_path / "routes.js").write_text(
        "const app = require('express')();\n"
        "function HealthGet(req, res) { res.send('ok'); }\n"
        "app.get('/health', HealthGet);\n"
    )
    (tmp_path / "api.yaml").write_text(
        "openapi: 3.0.0\npaths:\n  /health:\n    get:\n      operationId: HealthGet\n"
    )
    route_id = "sp::" + route_qualified_name("GET", "/health")
    kb, rebuilt = _incremental_after_unrelated_file(tmp_path)
    assert len(kb.handled_by[route_id]) == 1
    assert rebuilt.handled_by[route_id] == kb.handled_by[route_id]


def test_discovery_skips_documents_under_fixture_paths(tmp_path: Path):
    # A spec in test/ describes a mock, not the service's contract.
    for rel in ("api.yaml", "test/spec/api.yaml", "docker/mock/api.yaml", "src/interface/api.yaml"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(SWAGGER2)
    # `spec/` and `specs/` are where API specs live, not test trees, for discovery.
    for rel in ("specs/api.yaml", "spec/v2/api.yaml", "test/fixtures/api.yaml"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(SWAGGER2)
    skipped: list[Path] = []
    found = discover_openapi_documents(tmp_path, [], fixtures=skipped)
    assert found == [
        tmp_path / "api.yaml",
        tmp_path / "spec/v2/api.yaml",
        tmp_path / "specs/api.yaml",
        tmp_path / "src/interface/api.yaml",
    ]
    assert skipped == [
        tmp_path / "docker/mock/api.yaml",
        tmp_path / "test/fixtures/api.yaml",
        tmp_path / "test/spec/api.yaml",
    ]
    assert discover_openapi_documents(tmp_path, []) == found


# --- final review: an AST route and a spec route of one wire contract are one node ------


_ORDERS_SPEC = (
    "openapi: 3.0.0\npaths:\n  /orders/{id}:\n    get:\n      operationId: OrderGet\n"
)


def _orders_route_nodes(kb: KnowledgeBase) -> list:
    return [c for c in kb.components if c.type == "route"]


def test_an_express_colon_param_and_a_spec_brace_param_are_one_route(tmp_path: Path) -> None:
    (tmp_path / "routes.js").write_text(
        "const app = require('express')();\n"
        "function getOrder(req, res) { res.send('ok'); }\n"
        "app.get('/orders/:id', getOrder);\n"
    )
    (tmp_path / "api.yaml").write_text(_ORDERS_SPEC)
    builder = KnowledgeBaseBuilder("sp", "u", "sha1")
    kb = builder.process_repository(tmp_path, [])
    routes = _orders_route_nodes(kb)
    assert len(routes) == 1
    assert (routes[0].framework, routes[0].operation_id) == ("express", "OrderGet")
    assert kb.metadata["routes_detected"] == 1
    assert [(r.framework, r.path) for r in builder.routes] == [("express", "/orders/:id")]
    assert builder.spec_operation_ids == {routes[0].id: "OrderGet"}

    from lorekeeper.cross_repo.client_detector import ClientCall
    from lorekeeper.cross_repo.linker import CrossRepoLinker

    call = ClientCall(space_id="caller", caller_qualified_name="c.f", method="GET",
        url_pattern="http://sp/orders/123", file_path="c.py", line=1, client_type="requests",
    )
    result = CrossRepoLinker(builder.routes, [call], components=kb.components).link_calls_to_routes()
    assert len(result.matched_edges) == 1 and result.ambiguous_calls == []
    assert result.matched_edges[0].to_id == routes[0].id
    assert "ambiguous" not in (result.matched_edges[0].evidence or "")


def test_a_flask_converter_param_and_a_spec_brace_param_are_one_route(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text(
        "from flask import Flask\napp = Flask(__name__)\n\n"
        "@app.route('/orders/<int:id>', methods=['GET'])\n"
        "def get_order(id):\n    return 'ok'\n"
    )
    (tmp_path / "api.yaml").write_text(_ORDERS_SPEC)
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    routes = _orders_route_nodes(kb)
    assert len(routes) == 1
    assert (routes[0].framework, routes[0].operation_id) == ("flask", "OrderGet")
    assert kb.metadata["routes_detected"] == 1


def test_the_incremental_build_dedupes_a_spec_route_onto_a_differently_spelled_ast_route(
    tmp_path: Path,
) -> None:
    (tmp_path / "routes.js").write_text(
        "const app = require('express')();\n"
        "function getOrder(req, res) { res.send('ok'); }\n"
        "app.get('/orders/:id', getOrder);\n"
    )
    (tmp_path / "api.yaml").write_text(_ORDERS_SPEC)
    kb = KnowledgeBaseBuilder("sp", "u", "sha1").process_repository(tmp_path, [])
    (tmp_path / "other.js").write_text("function other() { return 1; }\n")
    rebuilt = KnowledgeBaseBuilder("sp", "u", "sha2").process_incremental(
        tmp_path, kb, [ChangedFile("other.js", "added"), ChangedFile("api.yaml", "modified")], []
    )
    routes = _orders_route_nodes(rebuilt)
    assert len(routes) == 1
    assert (routes[0].framework, routes[0].operation_id) == ("express", "OrderGet")
