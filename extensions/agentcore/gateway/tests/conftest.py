"""
Shared fixtures for the AgentCore Gateway extension tests.

Everything here is hermetic: no AWS, no Docker, no network. ``kb_dir`` mirrors the fixture store
of ``tests/integration/test_mcp_protocol.py`` - two spaces joined by one CALLS_REMOTE edge - so
the streamable-HTTP transport is proven against the same graph the stdio transport is.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from lorekeeper.models.schema import (
    Component,
    CrossRepoEdge,
    CrossRepoEdges,
    HttpMatch,
    IngestionStatus,
    KnowledgeBase,
)
from lorekeeper.storage.local_storage import LocalStorage

#   web-api::api.handlers.get_bids  (route)
#     -> web-api::api.handlers.fetch_bids
#       -> web-api::api.client.call_bid_service
#         =CALLS_REMOTE=> bid-service::bids.routes.list_bids  (route)
#           -> bid-service::bids.store.load_bids
WEB_ROUTE = "web-api::api.handlers.get_bids"
WEB_FETCH = "web-api::api.handlers.fetch_bids"
WEB_CLIENT = "web-api::api.client.call_bid_service"
BID_ROUTE = "bid-service::bids.routes.list_bids"
BID_STORE = "bid-service::bids.store.load_bids"
FIXTURE_SPACES = ("web-api", "bid-service")


def _component(component_id: str, ctype: str, file_path: str, line: int, doc: str) -> Component:
    space_id, qualified_name = component_id.split("::", 1)
    return Component(id=component_id,
        type=ctype,
        name=qualified_name.rsplit(".", 1)[-1],
        qualified_name=qualified_name,
        file_path=file_path,
        start_line=line,
        end_line=line + 5,
        signature=f"def {qualified_name.rsplit('.', 1)[-1]}()",
        docstring=doc,
        language="python",
        space_id=space_id,
    )


def write_fixture_store(root: Path) -> Path:
    """Write the two-space fixture graph into ``root`` in the production keyspace layout."""
    store = LocalStorage(root)
    store.write_knowledge_base(KnowledgeBase(space_id="web-api",
        repo_url="https://example.com/web-api.git",
        commit_sha="a" * 40,
        components=[
            _component(WEB_ROUTE, "route", "api/handlers.py", 10, "GET /api/bids"),
            _component(WEB_FETCH, "function", "api/handlers.py", 30, "Fetch bids"),
            _component(WEB_CLIENT, "function", "api/client.py", 5, "Call the bid service"),
        ],
        call_graph={WEB_ROUTE: [WEB_FETCH], WEB_FETCH: [WEB_CLIENT]},
    ))
    store.write_knowledge_base(KnowledgeBase(space_id="bid-service",
        repo_url="https://example.com/bid-service.git",
        commit_sha="b" * 40,
        components=[
            _component(BID_ROUTE, "route", "bids/routes.py", 12, "GET /bids"),
            _component(BID_STORE, "function", "bids/store.py", 8, "Load bids from store"),
        ],
        call_graph={BID_ROUTE: [BID_STORE]},
    ))
    store.write_cross_repo_edges(CrossRepoEdges(space_id="web-api", edges=[
        CrossRepoEdge(from_id=WEB_CLIENT,
            to_id=BID_ROUTE,
            edge_type="CALLS_REMOTE",
            match=HttpMatch(service="bid-service", method="GET", path="/bids"),
            confidence=0.9,
            source="heuristic",
            evidence="GET http://bid-service/bids",
        )
    ]))
    for space_id, url in (("web-api", "https://example.com/web-api.git"),
        ("bid-service", "https://example.com/bid-service.git"),
    ):
        store.write_status(IngestionStatus(space_id=space_id,
            repo_url=url,
            last_commit_sha="a" * 40,
            last_ingested_at=datetime.now(timezone.utc),
            status="completed",
            stats={"components": 3},
        ))
    return root


@pytest.fixture(scope="session")
def kb_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A LocalStorage tree in the production layout, shared by the extension tests."""
    return write_fixture_store(tmp_path_factory.mktemp("lorekeeper-agw-kb"))
