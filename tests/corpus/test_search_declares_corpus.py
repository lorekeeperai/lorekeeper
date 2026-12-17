"""Against the real estate: ``ts-infra`` and ``ts-order-service``
built through ``KnowledgeBaseBuilder`` into a ``LocalStorage`` and asked through the
production server class, the way an agent asks ``search_code``.

The proving query: ``kubernetes_deployment.ts_order_service`` is
labelled with an underscore and declares ``ts-order-service`` with hyphens, so before
U13 the hyphenated name found nothing. ``ORDER_MYSQL_HOST`` is the other half: the
Deployment's U4 contract names it, and so does ts-order-service's
``spring.datasource.url`` hole - which lives in that space's ``configuration.json``, on
no component, because no unit yet binds a configuration read to a code component (U9 /
U10). Substring mode only: there is no vector index here, and the semantic input is
pinned by reading the Deployment's embedding text. Skips without
``LOREKEEPER_CORPUS_DIR``.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.mcp_server.server import LorekeeperMCPServer
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.storage.embeddings import embedding_text
from lorekeeper.storage.local_storage import LocalStorage

from .corpora import Corpus

pytestmark = [pytest.mark.corpus]

INFRA = "ts-infra@main"
ORDER = "ts-order-service@master"
DEPLOYMENT = f"{INFRA}::kubernetes_deployment.ts_order_service"
SERVICE = f"{INFRA}::kubernetes_service.ts_order_service"


@pytest.fixture(scope="module")
def store(
    train_ticket: Corpus, train_ticket_spaces: dict[str, Path], tmp_path_factory
) -> LocalStorage:
    storage = LocalStorage(tmp_path_factory.mktemp("u13-store"))
    exclude = list(train_ticket.exclude)
    for space_id in (INFRA, ORDER):
        path = train_ticket_spaces[space_id]
        builder = KnowledgeBaseBuilder(space_id, f"file://{path}", train_ticket.pinned_sha)
        kb = builder.process_repository(path, exclude_patterns=exclude)
        storage.write_knowledge_base(kb)
        storage.write_configuration(
            read_configuration(path, exclude, space_id=space_id, commit_sha=kb.commit_sha)
        )
    return storage


@pytest.fixture(scope="module")
def server(store: LocalStorage) -> LorekeeperMCPServer:
    # Substring mode, by construction. This module-scoped fixture is built before the
    # function-scoped autouse config neutralizer runs, so a developer's lorekeeper.toml
    # or exported LOREKEEPER_* variables are live here: left to them, the config wires
    # the live S3 Vectors index and the semantic pass answers from vectors embedded off
    # the live store - not this build. Init arguments outrank both sources, so naming
    # both buckets as None means no live client is ever built.
    config = LorekeeperConfig(s3_kb_bucket=None, s3_vector_bucket=None)
    server = LorekeeperMCPServer(config, storage=store)
    assert server.vector_index is None
    return server


def _search(server: LorekeeperMCPServer, query: str, space_id: str) -> dict:
    return asyncio.run(server.search_components(query, space_ids=[space_id], limit=50))


def _ranks(server: LorekeeperMCPServer, store: LocalStorage, query: str, space_id: str):
    kb = store.read_knowledge_base(space_id)
    assert kb is not None
    return {c.id: rank for rank, _, c in server._substring_search(kb.components, query)}


def test_the_hyphenated_name_finds_the_deployment_and_the_service(server, store):
    found = _search(server, "ts-order-service", INFRA)
    ids = [r["id"] for r in found["results"]]
    assert DEPLOYMENT in ids and SERVICE in ids
    ranks = _ranks(server, store, "ts-order-service", INFRA)
    assert ranks[DEPLOYMENT] >= 2 and ranks[SERVICE] >= 2
    # Both declare the name exactly, so both rank like an exact name, first.
    assert ids[:2] == sorted([DEPLOYMENT, SERVICE], key=lambda i: i.split("::", 1)[1])
    # The infra space is never the service it provisions: each hit is shown as the
    # Terraform resource it is, in the infra space.
    for row in found["results"][:2]:
        assert (row["type"], row["space_id"], row["language"]) == ("resource", INFRA, "terraform")


def test_the_variable_finds_the_workload_its_contract_hands_it_to(server):
    ids = [r["id"] for r in _search(server, "ORDER_MYSQL_HOST", INFRA)["results"]]
    assert DEPLOYMENT in ids


def test_the_code_side_has_no_component_carrying_the_variable_yet(server, store):
    """Recorded, not invented: no component of ts-order-service carries
    ``ORDER_MYSQL_HOST`` until a unit binds a configuration read to the code that does
    it, so search answers empty - not an error - and ``configuration.json`` is the
    record of where the space reads it."""
    found = _search(server, "ORDER_MYSQL_HOST", ORDER)
    assert found["results"] == []
    configuration = store.read_configuration(ORDER)
    assert configuration is not None
    assert any(
        "ORDER_MYSQL_HOST" in row.placeholders and row.key == "spring.datasource.url"
        for row in configuration.rows
    )


def test_the_deployment_is_embedded_with_the_name_it_declares(store):
    kb = store.read_knowledge_base(INFRA)
    assert kb is not None
    (deployment,) = [c for c in kb.components if c.id == DEPLOYMENT]
    lines = embedding_text(deployment).split("\n")
    assert "declares service: ts-order-service" in lines
    (uses,) = [line for line in lines if line.startswith("uses variables: ")]
    assert "ORDER_MYSQL_HOST" in uses.removeprefix("uses variables: ").split(", ")
