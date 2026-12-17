"""
The streamable-HTTP transport, exercised over real HTTP with a real ``mcp`` client.

Everything here is hermetic: the knowledge base is the ``kb_dir`` fixture store, the server runs
under uvicorn in a background thread on ``127.0.0.1:<free port>``, and no AWS client is ever
built. The tests mirror ``tests/integration/test_mcp_protocol.py`` on purpose - the tool
surface reached over HTTP must be the one agents already reach over stdio.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent

from extensions.agentcore.gateway import server as agw_server
from lorekeeper.mcp_server.server import TOOL_NAMES, LorekeeperMCPServer, build_backend
from lorekeeper.models.config import CONFIG_PATH_ENV, LorekeeperConfig

# The fixture graph written by conftest.write_fixture_store (kept literal here: the tests
# directory is a namespace package, so the conftest is a pytest plugin, not an import).
WEB_FETCH = "web-api::api.handlers.fetch_bids"
WEB_FETCH_FILE = "api/handlers.py"
FIXTURE_SPACES = {"web-api", "bid-service"}

MCP_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


# --- fixtures ----------------------------------------------------------------


@pytest.fixture(scope="module")
def clean_lorekeeper_env() -> Iterator[None]:
    """``LorekeeperConfig()`` must not see this host's buckets, ``.env`` or ``lorekeeper.toml``.

    The root ``tests/conftest.py`` autouse fixture does not reach this directory, so the same
    three leaks are closed here: the TOML path, exported ``LOREKEEPER_<field>`` variables, and
    (below, via ``_env_file=None``) the repo-root dotenv.
    """
    patcher = pytest.MonkeyPatch()
    patcher.setenv(CONFIG_PATH_ENV, "/nonexistent/lorekeeper-agw-absent.toml")
    for field in LorekeeperConfig.model_fields:
        patcher.delenv(f"LOREKEEPER_{field.upper()}", raising=False)
    try:
        yield
    finally:
        patcher.undo()


@pytest.fixture(scope="module")
def backend(kb_dir: Path, clean_lorekeeper_env: None) -> LorekeeperMCPServer:
    """The backend the stdio server would build for ``serve --local-dir kb_dir``."""
    config = LorekeeperConfig(_env_file=None)
    assert config.s3_kb_bucket is None and config.s3_vector_bucket is None
    return asyncio.run(build_backend(config=config, local_dir=kb_dir))


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LiveServer:
    """``build_app(backend)`` under uvicorn, in a daemon thread, on a free loopback port."""

    def __init__(self, backend: LorekeeperMCPServer) -> None:
        self.port = _free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.mcp_url = f"{self.base_url}{agw_server.MCP_PATH}"
        config = uvicorn.Config(
            agw_server.build_app(backend),
            host="127.0.0.1",
            port=self.port,
            log_config=None,
            log_level="warning",
            lifespan="on",
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, name="agw-uvicorn", daemon=True)

    def start(self, timeout: float = 20.0) -> None:
        self.thread.start()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.thread.is_alive():
                raise RuntimeError("uvicorn exited before answering /ping")
            try:
                if httpx.get(f"{self.base_url}/ping", timeout=1.0).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.05)
        raise RuntimeError(f"server on {self.base_url} did not answer /ping within {timeout}s")

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)
        assert not self.thread.is_alive(), "uvicorn did not stop after should_exit"


@pytest.fixture(scope="module")
def live(backend: LorekeeperMCPServer) -> Iterator[LiveServer]:
    server = LiveServer(backend)
    server.start()
    try:
        yield server
    finally:
        server.stop()


# --- helpers -----------------------------------------------------------------


@asynccontextmanager
async def mcp_session(url: str) -> AsyncIterator[ClientSession]:
    """A real, initialized MCP client session over streamable HTTP."""
    async with (
        streamable_http_client(url) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()
        yield session


def _text(result: Any) -> str:
    assert isinstance(result, CallToolResult), type(result)
    assert result.content, "empty tool result"
    first = result.content[0]
    assert isinstance(first, TextContent), type(first)
    return first.text


def call_tool_raw(url: str, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Call one tool over HTTP, returning isError and the raw text."""
    outcome: dict[str, Any] = {}

    async def run() -> None:
        async with mcp_session(url) as session:
            result = await session.call_tool(name, arguments or {})
            assert isinstance(result, CallToolResult)
            outcome["is_error"] = bool(result.is_error)
            outcome["text"] = _text(result)

    asyncio.run(run())
    return outcome


def call_tool_json(url: str, name: str, arguments: dict[str, Any] | None = None) -> Any:
    outcome = call_tool_raw(url, name, arguments)
    assert outcome["is_error"] is False, f"{name} returned an error: {outcome['text']}"
    return json.loads(outcome["text"])


# --- the app itself ----------------------------------------------------------


def test_ping_answers_healthy_over_asgi(backend: LorekeeperMCPServer) -> None:
    """The HTTP-protocol health path, reachable without a running session manager."""
    app = agw_server.build_app(backend)

    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://agw") as client:
            return await client.get("/ping")

    response = asyncio.run(run())
    assert response.status_code == 200
    assert response.json() == {"status": "Healthy"}


def test_build_app_configures_a_stateless_manager(backend: LorekeeperMCPServer) -> None:
    """The Runtime contract: no state between requests, JSON bodies unless asked otherwise."""
    default = agw_server.build_app(backend).state.session_manager
    assert default.stateless is True
    assert default.json_response is True

    streaming = agw_server.build_app(backend, json_response=False).state.session_manager
    assert streaming.stateless is True
    assert streaming.json_response is False


def test_ping_and_every_mcp_method_reach_the_server_over_http(live: LiveServer) -> None:
    """POST, GET and DELETE on /mcp are answered by the MCP transport, not by the router.

    The transport answers a malformed GET/DELETE with a JSON-RPC error body; Starlette's own
    405/404 is plain text. A GET that asks for text/event-stream would open a stream and block,
    so the GET here deliberately does not.
    """
    ping = httpx.get(f"{live.base_url}/ping", timeout=5.0)
    assert ping.status_code == 200 and ping.json() == {"status": "Healthy"}

    get = httpx.get(live.mcp_url, headers={"Accept": "application/json"}, timeout=5.0)
    assert get.status_code == 406, get.text
    assert get.headers["content-type"].startswith("application/json")
    assert get.json()["jsonrpc"] == "2.0"

    delete = httpx.delete(live.mcp_url, timeout=5.0)
    assert delete.status_code == 405, delete.text
    assert delete.headers["content-type"].startswith("application/json")
    assert delete.json()["jsonrpc"] == "2.0"

    put = httpx.put(live.mcp_url, headers=MCP_HEADERS, content=b"{}", timeout=5.0)
    assert put.status_code == 405


# --- a real client over real HTTP -------------------------------------------


def test_real_client_lists_exactly_the_advertised_tools_in_order(live: LiveServer) -> None:
    listed: dict[str, Any] = {}

    async def run() -> None:
        async with mcp_session(live.mcp_url) as session:
            assert session.server_info is not None
            listed["server"] = session.server_info.name
            tools = await session.list_tools()
            listed["names"] = [tool.name for tool in tools.tools]
            listed["schemas"] = {tool.name: tool.input_schema for tool in tools.tools}

    asyncio.run(run())

    assert listed["server"] == "lorekeeper"
    assert listed["names"] == list(TOOL_NAMES)
    for name, schema in listed["schemas"].items():
        assert schema.get("type") == "object", name


def test_list_repositories_names_both_fixture_spaces(live: LiveServer) -> None:
    payload = call_tool_json(live.mcp_url, "list_repositories", {})
    assert {space["space_id"] for space in payload} == FIXTURE_SPACES
    assert all(space["repo_url"] for space in payload)


def test_get_component_returns_the_fixture_file_path(live: LiveServer) -> None:
    payload = call_tool_json(live.mcp_url, "get_component", {"component_id": WEB_FETCH})
    assert payload["id"] == WEB_FETCH
    assert payload["file_path"] == WEB_FETCH_FILE


def test_unknown_tool_is_an_error_and_the_session_stays_usable(live: LiveServer) -> None:
    outcome: dict[str, Any] = {}

    async def run() -> None:
        async with mcp_session(live.mcp_url) as session:
            result = await session.call_tool("no_such_tool", {})
            assert isinstance(result, CallToolResult)
            outcome["is_error"] = bool(result.is_error)
            outcome["text"] = _text(result)
            tools = await session.list_tools()
            outcome["names"] = [tool.name for tool in tools.tools]

    asyncio.run(run())

    assert outcome["is_error"] is True
    assert "no_such_tool" in outcome["text"]
    assert json.loads(outcome["text"])["error"]["code"] == "unknown_tool"
    assert outcome["names"] == list(TOOL_NAMES)


# --- statelessness -----------------------------------------------------------


def test_a_second_fresh_session_works_on_the_same_server(live: LiveServer) -> None:
    """Two clients, two handshakes, one server: nothing from the first is needed by the second."""
    seen: list[list[str]] = []

    async def one_session() -> None:
        async with mcp_session(live.mcp_url) as session:
            tools = await session.list_tools()
            seen.append([tool.name for tool in tools.tools])
            result = await session.call_tool("list_repositories", {})
            assert isinstance(result, CallToolResult) and result.is_error is False

    asyncio.run(one_session())
    asyncio.run(one_session())

    assert seen == [list(TOOL_NAMES), list(TOOL_NAMES)]


def test_raw_tools_list_without_initialize_is_answered(live: LiveServer) -> None:
    """What the Runtime's per-request routing relies on: a bare tools/list POST is served.

    No initialize on this connection, no Mcp-Session-Id; one JSON-RPC request in, one JSON
    response out, and no session header handed back.
    """
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    response = httpx.post(live.mcp_url, headers=MCP_HEADERS, json=request, timeout=10.0)

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("application/json")
    assert "mcp-session-id" not in response.headers
    body = response.json()
    assert body["id"] == 1
    assert [tool["name"] for tool in body["result"]["tools"]] == list(TOOL_NAMES)


def test_raw_tools_call_without_initialize_is_answered(live: LiveServer) -> None:
    """The same for a tool call: the data path needs nothing from a previous request either."""
    request = {
        "jsonrpc": "2.0",
        "id": "call-1",
        "method": "tools/call",
        "params": {"name": "get_component", "arguments": {"component_id": WEB_FETCH}},
    }
    response = httpx.post(live.mcp_url, headers=MCP_HEADERS, json=request, timeout=10.0)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["id"] == "call-1"
    assert body["result"].get("isError", False) is False
    payload = json.loads(body["result"]["content"][0]["text"])
    assert payload["file_path"] == WEB_FETCH_FILE


# --- serve() / main() plumbing ----------------------------------------------


def test_serve_logs_the_boot_line_and_binds_uvicorn_to_host_and_port(
    backend: LorekeeperMCPServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One boot line naming host, port, tool count and spaces queryable, as serve_stdio does."""
    captured: dict[str, Any] = {}

    async def fake_build_backend(*args: Any, **kwargs: Any) -> LorekeeperMCPServer:
        return backend

    def fake_run(self: uvicorn.Server, sockets: Any = None) -> None:
        captured["host"] = self.config.host
        captured["port"] = self.config.port
        captured["app"] = self.config.app

    monkeypatch.setattr(agw_server, "build_backend", fake_build_backend)
    monkeypatch.setattr(uvicorn.Server, "run", fake_run)

    with caplog.at_level(logging.INFO, logger=agw_server.__name__):
        agw_server.serve("127.0.0.1", 8123)

    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8123
    assert captured["app"].state.session_manager.stateless is True

    boot = [r.getMessage() for r in caplog.records if "Serving MCP" in r.getMessage()]
    assert len(boot) == 1, caplog.text
    assert "127.0.0.1" in boot[0] and "8123" in boot[0]
    assert f"{len(TOOL_NAMES)} tools" in boot[0]
    assert f"{len(backend.available_spaces())} spaces queryable" in boot[0]
    assert len(backend.available_spaces()) == 2


def test_main_reads_host_and_port_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    called: dict[str, Any] = {}

    monkeypatch.setattr(agw_server, "configure_logging", lambda: logging.INFO)
    monkeypatch.setattr(
        agw_server, "serve", lambda host, port: called.update(host=host, port=port)
    )

    monkeypatch.delenv(agw_server.HOST_ENV, raising=False)
    monkeypatch.delenv(agw_server.PORT_ENV, raising=False)
    agw_server.main()
    assert called == {"host": "127.0.0.1", "port": 8000}

    monkeypatch.setenv(agw_server.HOST_ENV, "192.0.2.10")
    monkeypatch.setenv(agw_server.PORT_ENV, "8765")
    agw_server.main()
    assert called == {"host": "192.0.2.10", "port": 8765}

    monkeypatch.setenv(agw_server.PORT_ENV, "not-a-port")
    with pytest.raises(SystemExit):
        agw_server.main()


def test_log_level_comes_from_the_environment_and_defaults_to_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(agw_server.LOG_LEVEL_ENV, raising=False)
    assert agw_server.resolve_log_level() == logging.INFO
    monkeypatch.setenv(agw_server.LOG_LEVEL_ENV, "debug")
    assert agw_server.resolve_log_level() == logging.DEBUG
    monkeypatch.setenv(agw_server.LOG_LEVEL_ENV, "WARNING")
    assert agw_server.resolve_log_level() == logging.WARNING
    monkeypatch.setenv(agw_server.LOG_LEVEL_ENV, "loud")
    assert agw_server.resolve_log_level() == logging.INFO
