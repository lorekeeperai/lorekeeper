"""The query embedder is built once, at boot when search is configured, and
the same query is not embedded twice."""

from __future__ import annotations

from pathlib import Path
from typing import List

from lorekeeper.mcp_server import server as server_module
from lorekeeper.mcp_server.server import LorekeeperMCPServer
from lorekeeper.models.config import LorekeeperConfig
from tests.unit.test_lazy_reads import CountingStore, _build_store


class _CountingEmbedder:
    built = 0
    calls: List[str] = []

    def __init__(self, **kwargs):
        type(self).built += 1

    def generate_embedding(self, text: str, input_type: str):
        type(self).calls.append(text)
        return [1.0, 2.0, 3.0]


def _server(tmp_path: Path, monkeypatch, **config) -> LorekeeperMCPServer:
    _CountingEmbedder.built = 0
    _CountingEmbedder.calls = []
    monkeypatch.setattr(server_module, "EmbeddingGenerator", _CountingEmbedder)
    return LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None, **config), storage=CountingStore(_build_store(tmp_path)))


def test_the_same_query_is_embedded_once_and_the_cached_vector_is_a_copy(tmp_path, monkeypatch):
    server = _server(tmp_path, monkeypatch)
    first = server._embed_query("trips left")
    second = server._embed_query("trips left")
    assert first == second == [1.0, 2.0, 3.0]
    assert _CountingEmbedder.calls == ["trips left"]
    first.append(99.0)                         # a caller mutating its copy...
    assert server._embed_query("trips left") == [1.0, 2.0, 3.0]   # ...does not poison the cache


def test_warm_embedder_builds_the_client_once(tmp_path, monkeypatch):
    server = _server(tmp_path, monkeypatch)
    a = server.warm_embedder()
    b = server.warm_embedder()
    server._embed_query("x")
    assert a is b and _CountingEmbedder.built == 1


def test_a_zero_size_disables_the_query_cache(tmp_path, monkeypatch):
    server = _server(tmp_path, monkeypatch, query_embedding_cache_size=0)
    server._embed_query("q"); server._embed_query("q")
    assert _CountingEmbedder.calls == ["q", "q"]


def test_the_cache_is_bounded(tmp_path, monkeypatch):
    server = _server(tmp_path, monkeypatch, query_embedding_cache_size=2)
    for q in ("a", "b", "c"):
        server._embed_query(q)
    server._embed_query("a")                   # evicted (oldest), embedded again
    assert _CountingEmbedder.calls == ["a", "b", "c", "a"]
