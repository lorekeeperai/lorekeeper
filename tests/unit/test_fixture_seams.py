"""A route declared under a fixture path is not the service's contract.

A mock server in ``test/`` stands a service up for a run; its routes describe what
the test needs, not what the repository serves. The builder drops the route
components, ``Route`` records and route ``HANDLED_BY`` edges of fixture paths, and
skips OpenAPI documents there. A client call from a fixture path is kept - a test
is still a caller - and the test's own functions are still components.
"""

from __future__ import annotations

from pathlib import Path

from lorekeeper.ingestion.connectors.base import ChangedFile
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.models.schema import KnowledgeBase

_SPEC_X = "openapi: 3.0.0\npaths:\n  /x:\n    get:\n      operationId: XGet\n"


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _repo(tmp_path: Path) -> None:
    _write(tmp_path, "src/routes.js",
        "const app = require('express')();\n"
        "function health(req, res) { res.send('ok'); }\n"
        "app.get('/health', health);\n")
    _write(tmp_path, "test/mock/server.js",
        "const app = require('express')();\n"
        "function mockTransfers(req, res) { res.send('ok'); }\n"
        "app.post('/transfers', mockTransfers);\n")
    _write(tmp_path, "test/spec/api.yaml", _SPEC_X)
    _write(tmp_path, "test/helpers/api.js",
        "const axios = require('axios');\n"
        "async function createTransfer(body) { return axios.post('http://ml-api-adapter/transfers', body); }\n")


def build(tmp_path: Path) -> tuple[KnowledgeBaseBuilder, KnowledgeBase]:
    builder = KnowledgeBaseBuilder("sp", "u", "sha1")
    return builder, builder.process_repository(tmp_path, [])


def test_routes_declared_in_fixture_paths_are_not_contracts(tmp_path: Path) -> None:
    _repo(tmp_path)
    builder, kb = build(tmp_path)
    names = {c.name for c in kb.components if c.type == "route"}
    assert names == {"GET /health"}
    assert [(r.method, r.path) for r in builder.routes] == [("GET", "/health")]
    assert kb.metadata["routes_in_fixtures_skipped"] == 2   # the express mock route and the spec route
    assert kb.metadata["openapi_documents"] == 0
    assert kb.metadata["routes_detected"] == 1
    route_ids = {c.id for c in kb.components if c.type == "route"}
    assert set(kb.handled_by) <= route_ids
    assert all(
        e.from_id in route_ids for e in kb.extracted_edges if e.edge_type == "HANDLED_BY"
    )


def test_client_calls_in_fixture_paths_are_kept(tmp_path: Path) -> None:
    _repo(tmp_path)
    builder, _ = build(tmp_path)
    calls = [(c.method, c.url_pattern, c.file_path) for c in builder.client_calls]
    assert calls == [("POST", "http://ml-api-adapter/transfers", "test/helpers/api.js")]


def test_fixture_components_are_still_extracted(tmp_path: Path) -> None:
    _repo(tmp_path)
    _, kb = build(tmp_path)
    names = {c.name for c in kb.components if c.type == "function"}
    assert {"health", "mockTransfers", "createTransfer"} <= names


def test_a_fixture_route_never_wins_the_id_from_a_spec_route(tmp_path: Path) -> None:
    _write(tmp_path, "src/interface/api.yaml",
        "openapi: 3.0.0\npaths:\n  /transfers:\n    post:\n      operationId: TransfersPost\n")
    _write(tmp_path, "test/unit/plugins.test.js",
        "const server = require('@hapi/hapi').server();\n"
        "server.route({ method: 'POST', path: '/transfers', handler: (req, h) => h.response() });\n")
    _, kb = build(tmp_path)
    routes = [c for c in kb.components if c.type == "route"]
    assert [(c.name, c.file_path, c.framework) for c in routes] == [
        ("POST /transfers", "src/interface/api.yaml", "openapi")
    ]
    assert kb.metadata["routes_in_fixtures_skipped"] == 1
    assert kb.metadata["openapi_documents"] == 1


def test_the_incremental_build_drops_fixture_routes_too(tmp_path: Path) -> None:
    _repo(tmp_path)
    _, kb = build(tmp_path)
    # A KB built before the rule carried a fixture route: the rebuild sheds it.
    stale = next(c for c in kb.components if c.name == "GET /health").model_copy(
        update={"id": "sp::route:POST:/transfers", "name": "POST /transfers",
                "qualified_name": "route:POST:/transfers", "file_path": "test/mock/server.js"}
    )
    kb.components.append(stale)
    _write(tmp_path, "test/mock/server.js",
        "const app = require('express')();\n"
        "function mockTransfers(req, res) { res.send('ok'); }\n"
        "app.post('/transfers', mockTransfers);\napp.put('/transfers', mockTransfers);\n")
    builder = KnowledgeBaseBuilder("sp", "u", "sha2")
    rebuilt = builder.process_incremental(tmp_path, kb, [ChangedFile("src/other.js", "added")], [])
    assert {c.name for c in rebuilt.components if c.type == "route"} == {"GET /health"}
    builder = KnowledgeBaseBuilder("sp", "u", "sha3")
    rebuilt = builder.process_incremental(
        tmp_path, rebuilt, [ChangedFile("test/mock/server.js", "modified")], []
    )
    assert {c.name for c in rebuilt.components if c.type == "route"} == {"GET /health"}
    assert rebuilt.metadata["routes_in_fixtures_skipped"] == 3   # two mock routes + the spec route
    assert "mockTransfers" in {c.name for c in rebuilt.components}


def test_a_spec_under_spec_is_not_a_fixture_route_on_either_build(tmp_path: Path) -> None:
    # `spec/` is a fixture directory for code but the home of API documents.
    _write(tmp_path, "spec/api.yaml", _SPEC_X)
    _write(tmp_path, "src/a.js", "function a() { return 1; }\n")
    _, kb = build(tmp_path)
    assert kb.metadata["routes_in_fixtures_skipped"] == 0
    assert [c.name for c in kb.components if c.type == "route"] == ["GET /x"]
    builder = KnowledgeBaseBuilder("sp", "u", "sha2")
    rebuilt = builder.process_incremental(tmp_path, kb, [ChangedFile("src/a.js", "modified")], [])
    assert rebuilt.metadata["routes_in_fixtures_skipped"] == 0
    assert [c.name for c in rebuilt.components if c.type == "route"] == ["GET /x"]
