"""
The Lorekeeper MCP server over stateless streamable HTTP, for AgentCore Runtime.

``lorekeeper serve`` speaks stdio, which is what a co-located agent host wants and exactly what
Amazon Bedrock AgentCore Runtime cannot use: its MCP contract is a container listening on
``0.0.0.0:8000`` that answers JSON-RPC on ``POST /mcp`` with **nothing living between requests**
(the platform injects ``Mcp-Session-Id`` itself and may route two requests of one client to two
microVMs). This module adds that transport and nothing else - the backend, the tool list, the
dispatch and the error shape are ``lorekeeper.mcp_server.server``'s, reused unchanged.

The server binds loopback (``127.0.0.1:8000``) by default; the container image sets
``LOREKEEPER_AGENTCORE_HOST=0.0.0.0`` so the Runtime reaches it on all interfaces.

Routes:

- ``POST | GET | DELETE /mcp`` -> ``StreamableHTTPSessionManager(stateless=True)``. Declared as a
  ``Route`` with an ASGI endpoint rather than a ``Mount``: under Starlette 1.x a ``Mount("/mcp")``
  answers the bare path with a 307 to ``/mcp/``, and the Runtime posts to ``/mcp`` exactly.
- ``GET /ping`` -> ``200 {"status": "Healthy"}``, the HTTP-protocol health path; harmless under
  MCP and handy for ``docker run`` checks.

DNS-rebinding protection stays at the SDK default (off): the Host header the Runtime forwards is
its own, not this container's.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import uvicorn
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp, StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from lorekeeper.mcp_server.server import (
    TOOL_NAMES,
    LorekeeperMCPServer,
    build_backend,
    build_mcp_server,
)

__all__ = ["MCP_PATH", "PING_PATH", "build_app", "main", "serve"]

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
MCP_PATH = "/mcp"
PING_PATH = "/ping"

HOST_ENV = "LOREKEEPER_AGENTCORE_HOST"
PORT_ENV = "LOREKEEPER_AGENTCORE_PORT"
LOG_LEVEL_ENV = "LOREKEEPER_LOG_LEVEL"
DEFAULT_LOG_LEVEL = logging.INFO


async def ping(_request: Request) -> JSONResponse:
    """The AgentCore HTTP-protocol health check body."""
    return JSONResponse({"status": "Healthy"})


def build_app(backend: LorekeeperMCPServer, *, json_response: bool = True) -> Starlette:
    """
    The ASGI application: the MCP server on ``/mcp``, the health check on ``/ping``.

    Args:
        backend: The tool backend, as ``lorekeeper.mcp_server.server.build_backend`` returns it.
        json_response: Answer each POST with one JSON body rather than an SSE stream. The
            Runtime's request/response routing wants JSON; SSE stays available for callers
            that stream.

    The session manager is created per app and started by the app's lifespan, so an app must
    be served under a lifespan-aware host (uvicorn does this) before ``/mcp`` answers.
    """
    mcp_server = build_mcp_server(backend)
    manager = StreamableHTTPSessionManager(
        app=mcp_server,
        stateless=True,
        json_response=json_response,
    )

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        async with manager.run():
            yield

    app = Starlette(
        routes=[
            Route(MCP_PATH, StreamableHTTPASGIApp(manager), methods=["POST", "GET", "DELETE"]),
            Route(PING_PATH, ping, methods=["GET"]),
        ],
        lifespan=lifespan,
    )
    app.state.session_manager = manager
    app.state.backend = backend
    return app


def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    """
    Build the backend, then serve it over streamable HTTP until the process is signalled.

    The backend is built on its own event loop before uvicorn starts (it holds no loop-bound
    resource: tool calls run on worker threads with loops of their own). Logging is left to
    the caller; uvicorn's own loggers propagate to the root logger so everything lands in one
    place (``main`` points that at stderr).
    """
    backend = asyncio.run(build_backend())
    app = build_app(backend)
    logger.info(
        f"Serving MCP over streamable HTTP on http://{host}:{port}{MCP_PATH} "
        f"(stateless, JSON responses): {len(TOOL_NAMES)} tools, "
        f"{len(backend.available_spaces())} spaces queryable "
        f"(read per request, nothing preloaded); health at {PING_PATH}"
    )
    config = uvicorn.Config(app, host=host, port=port, log_config=None, lifespan="on")
    uvicorn.Server(config).run()
    logger.info("Server stopped, shutting down")


def resolve_log_level() -> int:
    """The level named by ``LOREKEEPER_LOG_LEVEL``; INFO when absent or unrecognised."""
    name = os.environ.get(LOG_LEVEL_ENV, "").strip().upper()
    if not name:
        return DEFAULT_LOG_LEVEL
    level = logging.getLevelName(name)
    return level if isinstance(level, int) else DEFAULT_LOG_LEVEL


def configure_logging() -> int:
    """Everything to stderr at the configured level; returns the level applied."""
    level = resolve_log_level()
    logging.basicConfig(
        level=level,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    return level


def _port_from_env() -> int:
    raw = os.environ.get(PORT_ENV, "").strip()
    if not raw:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError:
        raise SystemExit(f"{PORT_ENV} must be a TCP port number, got {raw!r}") from None
    if not 0 < port < 65536:
        raise SystemExit(f"{PORT_ENV} must be between 1 and 65535, got {port}")
    return port


def main() -> None:
    """Entry point: ``python -m extensions.agentcore.gateway.server``."""
    configure_logging()
    host = os.environ.get(HOST_ENV, "").strip() or DEFAULT_HOST
    serve(host, _port_from_env())


if __name__ == "__main__":
    main()
