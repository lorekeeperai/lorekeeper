"""Tool calls leave the transport's event loop; independent reads fan out.

The server's handlers are synchronous work inside ``async def``. Awaited on the
loop that also runs the transport, one call blocked the next; eight concurrent
light traces took as long as eight sequential ones. The tests here assert the two
properties that fix that - the call runs on another thread, and two calls
overlap - plus the fan-out of a space's inbound fragment reads, and the compact
wire encoding that rode along (R2).
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
import time
from pathlib import Path
from typing import List, Optional

from lorekeeper.mcp_server.server import (LorekeeperMCPServer, render_tool_payload,
    run_tool_offloaded,
)
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.query.lazy_graph import RequestGraph
from tests.unit.test_lazy_reads import HUB, HUB_CALLERS, CountingStore, _build_store


def _server(tmp_path: Path) -> LorekeeperMCPServer:
    return LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=CountingStore(_build_store(tmp_path)))


# --- off the loop ---------------------------------------------------------------


def test_an_offloaded_call_runs_on_another_thread_and_returns_the_same_answer(tmp_path):
    server = _server(tmp_path)
    threads: List[int] = []
    inner = server.get_component

    async def recording(**kwargs):
        threads.append(threading.get_ident())
        return await inner(**kwargs)

    server.get_component = recording  # type: ignore[method-assign]
    args = {"component_id": "svc-00::app.handler"}

    async def main():
        direct = await inner(**args)
        offloaded = await run_tool_offloaded(server, "get_component", args)
        return direct, offloaded

    direct, offloaded = asyncio.run(main())
    assert offloaded == direct
    assert threads and threads[0] != threading.get_ident()


def test_two_offloaded_calls_overlap_instead_of_queueing(tmp_path):
    """The measurement behind offloading: gather() on one loop gave no overlap. Two
    handlers that each block for 0.25 s must finish together, not in sequence."""
    server = _server(tmp_path)

    async def slow(**kwargs):
        time.sleep(0.25)  # blocking, as botocore is
        return []

    server.list_spaces = slow  # type: ignore[method-assign]

    async def main():
        started = time.perf_counter()
        await asyncio.gather(run_tool_offloaded(server, "list_repositories", {}),
            run_tool_offloaded(server, "list_repositories", {}),
        )
        return time.perf_counter() - started

    assert asyncio.run(main()) < 0.45


def test_a_tool_error_still_surfaces_from_the_worker_thread(tmp_path):
    from lorekeeper.mcp_server.server import UnknownComponentError
    server = _server(tmp_path)

    async def main():
        try:
            await run_tool_offloaded(server, "get_component", {"component_id": "svc-00::nope"})
        except UnknownComponentError as exc:
            return exc.code
        return None

    assert asyncio.run(main()) == "unknown_component"


# --- fan-out of fragment reads -------------------------------------------------


class _SlowFragmentStore:
    """Wraps a store; every fragment read sleeps, records its thread and the
    caller's context, and reports how many it can serve at once."""

    def __init__(self, inner, max_concurrent_reads: int):
        self.inner = inner
        self.max_concurrent_reads = max_concurrent_reads
        self.threads: List[int] = []
        self.seen_context: List[Optional[str]] = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def read_inbound_edges(self, callee_space, caller_space):
        time.sleep(0.1)
        self.threads.append(threading.get_ident())
        self.seen_context.append(_MARK.get())
        return self.inner.read_inbound_edges(callee_space, caller_space)


_MARK: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("mark", default=None)


def test_fragment_reads_fan_out_when_the_store_allows_it(tmp_path):
    store = _SlowFragmentStore(_build_store(tmp_path), max_concurrent_reads=8)
    graph = RequestGraph(store)
    token = _MARK.set("request-7")
    try:
        started = time.perf_counter()
        graph.ensure_reverse(HUB)
        elapsed = time.perf_counter() - started
    finally:
        _MARK.reset(token)

    assert sorted(graph.traverser.get_callers(f"{HUB}::app.handler")) == sorted(f"{c}::app.service" for c in HUB_CALLERS)
    assert elapsed < 0.25                      # three 0.1 s reads, together
    assert len(set(store.threads)) > 1
    assert store.seen_context == ["request-7"] * len(HUB_CALLERS)   # the caller's context travelled


def test_a_store_that_does_not_declare_concurrency_reads_one_at_a_time(tmp_path):
    store = _SlowFragmentStore(_build_store(tmp_path), max_concurrent_reads=1)
    graph = RequestGraph(store)
    graph.ensure_reverse(HUB)
    assert len(set(store.threads)) == 1
    assert sorted(graph.traverser.get_callers(f"{HUB}::app.handler")) == sorted(f"{c}::app.service" for c in HUB_CALLERS)


# --- compact wire encoding (R2) -------------------------------------------------


def test_tool_payloads_are_rendered_without_whitespace_and_round_trip():
    payload = {"root": "a::b", "tree": {"id": "a::b", "children": [{"id": "c::d", "line": 3}]}, "when": Path("x")}
    text = render_tool_payload(payload)
    assert "\n" not in text and ": " not in text and ", " not in text
    assert json.loads(text)["tree"]["children"][0]["line"] == 3
    assert json.loads(text)["when"] == "x"


# --- neighbour spaces are read together -----------------------------------------


class _SlowSpaceStore:
    """Every knowledge-base read sleeps and records its thread."""

    def __init__(self, inner, max_concurrent_reads: int):
        self.inner = inner
        self.max_concurrent_reads = max_concurrent_reads
        self.threads: List[int] = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def read_knowledge_base(self, space_id):
        time.sleep(0.1)
        self.threads.append(threading.get_ident())
        return self.inner.read_knowledge_base(space_id)


def test_the_spaces_a_level_crosses_into_are_read_together(tmp_path):
    """Upstream from the hub: its three callers live in three spaces. Before, the
    walk opened them one round trip at a time; now one fan-out - and it opens
    exactly the same spaces, in the same order, as the serial walk did."""
    store = _SlowSpaceStore(_build_store(tmp_path), max_concurrent_reads=8)
    graph = RequestGraph(store)
    started = time.perf_counter()
    graph.ensure_space(HUB)                     # what every tool handler does before it walks
    result = graph.traverser.traverse_backward([f"{HUB}::app.handler"], max_depth=1)
    elapsed = time.perf_counter() - started

    assert sorted(result.visited_nodes) == sorted([f"{HUB}::app.handler", *(f"{c}::app.service" for c in HUB_CALLERS)])
    assert graph.space_reads == [HUB, *HUB_CALLERS]
    assert elapsed < 0.32                       # hub (0.1 s) + three callers together (0.1 s), not 0.4 s
    assert len(set(store.threads)) > 1


def test_a_serial_store_walks_exactly_as_before(tmp_path):
    store = _SlowSpaceStore(_build_store(tmp_path), max_concurrent_reads=1)
    graph = RequestGraph(store)
    graph.ensure_space(HUB)
    result = graph.traverser.traverse_backward([f"{HUB}::app.handler"], max_depth=1)
    assert graph.space_reads == [HUB, *HUB_CALLERS]
    assert len(result.visited_nodes) == 4
    assert len(set(store.threads)) == 1
