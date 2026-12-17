"""The admin UI's HTTP surface: a read-only JSON API plus the static frontend.

Its **own** API, not the MCP surface. MCP is the agent contract - a tool
schema agents depend on - so serving a browser off it would couple that schema to
a UI's pagination and shape needs. What the two share is the storage layer and the
stored keyspace, which is the right place to share.

Search is the exception: the search endpoints call the MCP tools
`search_code`, `search_spaces` and `search_docs` in-process, through the path an
agent's call takes (`dispatch_tool` on a worker thread, inside one
request scope), and return their results as they are, each with the time the
call took, so the UI and an agent answer the same query through the same code.

**Every route is a GET.** There is no POST, PUT, PATCH or DELETE anywhere in this
module, and neither `AdminReader` nor the search tools call anything but
`read_*`/`list_*` on the store - all editing, ingest and triggering stay in the
CLI. That is what lets the UI run
without auth escalation and with no path to the reconciliation triggers.
`ADMIN_ROUTES` is the whole surface, and `test_admin_api.py` asserts against it
that no mutating method is reachable.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from lorekeeper.admin.reader import DEFAULT_READ_AHEAD, AdminError, AdminReader
from lorekeeper.mcp_server.server import (TOOL_METHODS, LorekeeperMCPServer, ToolError,
    run_tool_offloaded,
)

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"

#: The only HTTP methods this app serves. Asserted in the tests: a route added
#: with anything else is a mutation path, which this surface does not have.
ALLOWED_METHODS = frozenset({"GET", "HEAD"})

#: Hard ceilings, so a hand-written URL cannot ask the server to assemble an
#: unbounded page out of every space in the corpus.
MAX_LIMIT = 1000
DEFAULT_PAGE = 100

#: HTTP status for each MCP `ToolError` code a search tool can raise.
_TOOL_ERROR_STATUS: Dict[str, int] = {
    "unknown_space": 404,
    "no_knowledge_base": 404,
    "invalid_argument": 400,
}


def _int_param(request: Request, name: str, default: int, maximum: int) -> int:
    """One non-negative integer from the query string, clamped."""
    raw = request.query_params.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise AdminError(f"{name} must be an integer, got {raw!r}")
    if value < 0:
        raise AdminError(f"{name} must not be negative, got {value}")
    return min(value, maximum)


class _ToolJSONResponse(JSONResponse):
    """JSON encoded as the MCP server encodes a tool result (`default=str`)."""

    def render(self, content: Any) -> bytes:
        return json.dumps(content, default=str).encode("utf-8")


def _limit_param(request: Request) -> Optional[int]:
    """`limit` from the query string, or None so the tool takes its configured default."""
    if not request.query_params.get("limit"):
        return None
    return _int_param(request, "limit", 0, MAX_LIMIT)


def _search_backend(reader: AdminReader) -> LorekeeperMCPServer:
    """The MCP server the search endpoints call, over the reader's own store,
    config, vector index and query embedder - so the UI and an agent query the
    same data through the same code."""
    backend = LorekeeperMCPServer(reader.config, storage=reader.store)
    backend.vector_index = reader.vector_index
    if reader.embedder is not None:
        backend._embedder = reader.embedder
    return backend


def _list_param(request: Request, name: str) -> Optional[List[str]]:
    """Repeatable or comma-separated query parameter, e.g. `?space_id=a&space_id=b`."""
    values: List[str] = []
    for raw in request.query_params.getlist(name):
        values.extend(part for part in (p.strip() for p in raw.split(",")) if part)
    return list(dict.fromkeys(values)) or None


def build_admin_app(
    reader: AdminReader, static_dir: Optional[Path] = None
) -> Starlette:
    """Wire the reader to routes and serve the frontend beside them.

    Args:
        reader: The read model. Holds the store; nothing here touches storage
            directly.
        static_dir: Where the frontend lives. Defaults to this package's
            `static/`, which holds the single-file UI.
    """
    static_root = Path(static_dir) if static_dir else STATIC_DIR
    index_file = static_root / "index.html"

    async def summary(request: Request) -> Response:
        """Headline counts, and whether the semantic pane can light up."""
        return JSONResponse(reader.summary())

    async def hyperspaces(request: Request) -> Response:
        """(i) The hyperspace list. Reads `hyperspaces/<id>.json`."""
        return JSONResponse(reader.hyperspaces())

    async def hyperspace_graph(request: Request) -> Response:
        """(ii) The network map: member spaces, and `CALLS_REMOTE` between them.

        Reads each member's `spaces/<id>/cross_repo_edges.json` plus its
        `status.json`; opens no knowledge base.
        """
        return JSONResponse(
            reader.hyperspace_graph(request.path_params["hyperspace_id"])
        )

    async def spaces(request: Request) -> Response:
        """The space list. A LIST plus one `status.json` per space."""
        return JSONResponse(reader.spaces())

    async def space_detail(request: Request) -> Response:
        """(iii) One space: components and its INHERITS/CALLS/HANDLED_BY edges.

        Reads that space's `knowledge_base.json`, `overview.md`, `status.json`
        and edge shard.
        """
        return JSONResponse(
            reader.space_detail(
                request.path_params["space_id"],
                component_limit=_int_param(request, "limit", 500, MAX_LIMIT),
            )
        )

    async def components(request: Request) -> Response:
        """(iv) The flat inventory across every space, paged."""
        return JSONResponse(
            reader.components(
                space_ids=_list_param(request, "space_id"),
                component_type=request.query_params.get("type") or None,
                language=request.query_params.get("language") or None,
                offset=_int_param(request, "offset", 0, 10_000_000),
                limit=_int_param(request, "limit", DEFAULT_PAGE, MAX_LIMIT),
            )
        )

    async def component_detail(request: Request) -> Response:
        """(vii) One component: who calls it, what it calls.

        The `:path` converter is required, not cosmetic - a component id is
        `<space_id>::<qualified_name>` and a route id carries slashes
        (`route:GET:/api/v1/basic`), which the default converter would split.
        """
        return JSONResponse(
            reader.component_detail(request.path_params["component_id"])
        )

    # --- search: the MCP tools, called in-process --------------------------
    #
    # The one place this surface uses the MCP surface. Each search endpoint calls
    # exactly one tool on `backend` and returns its result verbatim - same items,
    # same order, same scores - beside the wall-clock time of that call, so the
    # UI answers a query with the code agents run rather than a copy of it. The
    # call takes the agents' path too: `run_tool_offloaded`, i.e.
    # `dispatch_tool` on a worker thread inside one request scope, so the store's
    # validated object cache serves it and the UI's concurrent requests overlap
    # instead of queueing on this event loop.

    backend = _search_backend(reader)

    async def call_tool(name: str, **arguments: Any) -> Response:
        """Time one tool call and return its result, or its error, with the time.

        `name` is the advertised tool name, dispatched as an agent's call is; the
        envelope's `tool` stays the method that answers it, as before. The clock
        brackets the dispatch alone - not argument parsing, not serialization - so
        `duration_s` is what the tool cost. The body is encoded the way the MCP
        server encodes a tool result for the wire, so nothing the tool returns is
        dropped or reshaped (`default=str`).
        """
        tool = TOOL_METHODS[name]
        started = time.perf_counter()
        try:
            result = await run_tool_offloaded(backend, name, arguments)
        except ToolError as exc:
            elapsed = time.perf_counter() - started
            return _ToolJSONResponse(
                {"tool": tool, "duration_s": elapsed, **exc.as_dict()},
                status_code=_TOOL_ERROR_STATUS.get(exc.code, 400),
            )
        elapsed = time.perf_counter() - started
        return _ToolJSONResponse(
            {"tool": tool, "duration_s": elapsed, "result": result}
        )

    async def search_components(request: Request) -> Response:
        """(v) Components: one `search_code` call."""
        return await call_tool(
            "search_code",
            query=request.query_params.get("q", ""),
            space_ids=_list_param(request, "space_id"),
            component_type=request.query_params.get("type") or None,
            limit=_limit_param(request),
        )

    async def search_spaces(request: Request) -> Response:
        """(v) Repositories: one `search_spaces` call."""
        return await call_tool(
            "search_spaces",
            query=request.query_params.get("q", ""),
            limit=_limit_param(request),
        )

    async def search_docs(request: Request) -> Response:
        """(v-b) Documentation: one `search_docs` call, label filter passed through."""
        return await call_tool(
            "search_docs",
            query=request.query_params.get("q", ""),
            space_ids=_list_param(request, "space_id"),
            genre=request.query_params.get("genre") or None,
            label=request.query_params.get("label") or None,
            limit=_limit_param(request),
        )

    async def index(request: Request) -> Response:
        """The frontend: one static HTML document, no build step."""
        if not index_file.is_file():
            return JSONResponse(
                {"error": {
                    "code": "no_frontend",
                    "message": f"No frontend at {index_file}",
                }},
                status_code=404,
            )
        return FileResponse(index_file)

    routes: List[Route | Mount] = [
        Route("/api/summary", summary, methods=["GET"], name="summary"),
        Route("/api/hyperspaces", hyperspaces, methods=["GET"], name="hyperspaces"),
        Route(
            "/api/hyperspaces/{hyperspace_id}/graph",
            hyperspace_graph, methods=["GET"], name="hyperspace_graph",
        ),
        Route("/api/spaces", spaces, methods=["GET"], name="spaces"),
        Route(
            "/api/spaces/{space_id}", space_detail, methods=["GET"], name="space_detail"
        ),
        Route("/api/components", components, methods=["GET"], name="components"),
        Route(
            "/api/components/{component_id:path}",
            component_detail, methods=["GET"], name="component_detail",
        ),
        Route(
            "/api/search/components",
            search_components, methods=["GET"], name="search_components",
        ),
        Route(
            "/api/search/spaces", search_spaces, methods=["GET"], name="search_spaces"
        ),
        Route("/api/search/docs", search_docs, methods=["GET"], name="search_docs"),
        Route("/", index, methods=["GET"], name="index"),
    ]
    if static_root.is_dir():
        routes.append(
            Mount("/static", app=StaticFiles(directory=static_root), name="static")
        )

    async def on_admin_error(request: Request, exc: Exception) -> Response:
        """One error shape for the whole API, on the right status code.

        An unknown hyperspace is a 404, not an empty graph: "this system has no
        cross-repo edges" and "you typed the wrong id" are different answers, and
        collapsing them is the failure the MCP server's `ToolError` avoids for
        agents. Same reasoning, human client.
        """
        assert isinstance(exc, AdminError)
        return JSONResponse(exc.as_dict(), status_code=exc.status)

    return Starlette(
        routes=routes,
        exception_handlers={AdminError: on_admin_error},
    )


def route_methods(app: Starlette) -> Dict[str, Any]:
    """Every routed path and the methods it accepts.

    Exists so "this surface is read-only" is a checkable property rather than a
    claim in a docstring - `test_admin_api.py` asserts every entry is a subset of
    `ALLOWED_METHODS`. Starlette adds HEAD to any GET route itself, which is why
    HEAD is allowed; it is not a mutation.
    """
    surface: Dict[str, Any] = {}
    for route in app.routes:
        path = getattr(route, "path", None)
        if path is None:
            continue
        methods = getattr(route, "methods", None)
        # A Mount has no methods of its own; StaticFiles serves GET/HEAD only.
        surface[path] = sorted(methods) if methods else ["GET", "HEAD"]
    return surface


def build_app_from_config(
    local_dir: Optional[Path] = None,
    config: Optional[Any] = None,
) -> Starlette:
    """Build the app from configuration: a local directory, or the S3 bucket.

    Raises:
        AdminError: neither a local directory nor a knowledge-base bucket is
            configured, so the UI would render an empty corpus and look broken.
    """
    from lorekeeper.models.config import LorekeeperConfig

    config = config or LorekeeperConfig()
    root = local_dir or (Path(config.local_kb_dir) if config.local_kb_dir else None)

    if root:
        from lorekeeper.storage.local_storage import LocalStorage

        store: Any = LocalStorage(root)
        logger.info(f"Admin UI reading the knowledge base from {root}")
    elif config.s3_kb_bucket:
        from lorekeeper.storage.s3_storage import S3Storage

        # The pool has to admit the reader's window or the fan-out queues on a
        # connection instead of running; headroom above it for the odd extra read.
        # The MCP server's cache settings too: the search endpoints run
        # the tools inside a request scope, which the object cache needs to serve.
        store = S3Storage(bucket_name=config.s3_kb_bucket, region=config.aws_region,
            profile=config.aws_profile,
            max_concurrent_reads=DEFAULT_READ_AHEAD * 2,
            cache_bytes=config.kb_cache_bytes,
            list_reuse_seconds=config.kb_list_reuse_seconds,
        )
        logger.info(f"Admin UI reading s3://{config.s3_kb_bucket}/")
    else:
        raise AdminError(
            "No knowledge store configured: name s3_kb_bucket (and aws_region) in "
            "lorekeeper.toml, set LOREKEEPER_S3_KB_BUCKET, or pass a local "
            "directory holding the knowledge-base keyspace"
        )

    return build_admin_app(AdminReader(store, config=config))
