"""Against the real estate: train-ticket's 47 services and the
``ts-infra`` member, built and linked through the production path into a ``LocalStorage``.

Every space goes through ``KnowledgeBaseBuilder``, ``read_configuration`` and the
builder's own environment contracts, is written the way ``_run_ingest`` writes it, and
is linked with ``_link_for_space`` + ``_publish_cross_repo_artifacts`` once every member
is in place; ``get_space_overview`` is then asked about ``ts-order-service`` the way an
agent would ask it. The proving row is the brief's: ``ORDER_MYSQL_HOST`` - the hole in
``spring.datasource.url`` - reaches ``helm_release.service_mysql["order"]`` through the
Deployment, with ``helm_release.tsdb`` recorded as the arm ``var.independent_db`` did not
take. The port and the database name end at the Secret, which is where their chains end;
the password joins by name to that Secret with no value anywhere in the store. No
``CALLS_REMOTE`` lands on the infra space. Skips without ``LOREKEEPER_CORPUS_DIR``.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import pytest

from lorekeeper.cli import _link_for_space, _publish_cross_repo_artifacts
from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder, build_reverse_index
from lorekeeper.ingestion.summarizer import deterministic_overview
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import Hyperspace, IngestionStatus, SpaceEnvContracts
from lorekeeper.storage.local_storage import LocalStorage

from .corpora import Corpus

pytestmark = [pytest.mark.corpus]

INFRA = "ts-infra@main"
ORDER = "ts-order-service@master"
DEPLOYMENT = f"{INFRA}::kubernetes_deployment.ts_order_service"
SECRET = f"{INFRA}::kubernetes_secret.service_mysql"
#: The Spring fallback 18 services write for `spring.datasource.password` (U2's probe).
CREDENTIAL = "Abcd1234#"


@pytest.fixture(scope="module")
def store(
    train_ticket: Corpus, train_ticket_spaces: dict[str, Path], tmp_path_factory
) -> LocalStorage:
    root = tmp_path_factory.mktemp("u12-store")
    storage = LocalStorage(root)
    storage.write_hyperspace(
        Hyperspace(id="estate", name="estate", space_ids=sorted(train_ticket_spaces))
    )
    exclude = list(train_ticket.exclude)
    builders: dict[str, KnowledgeBaseBuilder] = {}
    for space_id, path in sorted(train_ticket_spaces.items()):
        builder = KnowledgeBaseBuilder(space_id, f"file://{path}", train_ticket.pinned_sha)
        kb = builder.process_repository(path, exclude_patterns=exclude)
        storage.write_knowledge_base(kb)
        storage.write_configuration(
            read_configuration(path, exclude, space_id=space_id, commit_sha=kb.commit_sha)
        )
        storage.write_env_contracts(
            builder.env_contracts or SpaceEnvContracts(space_id=space_id, commit_sha=kb.commit_sha)
        )
        storage.write_reverse_index(build_reverse_index(kb))
        storage.write_overview(deterministic_overview(kb))
        storage.write_status(
            IngestionStatus(
                space_id=space_id,
                repo_url=kb.repo_url,
                last_commit_sha=kb.commit_sha,
                last_ingested_at=datetime.now(timezone.utc),
                status="completed",
            )
        )
        builders[space_id] = builder
    # Linked once every member is in place, as `scripts/local_store.py build` does: a
    # caller's routes must exist to be found, and the infra pass's siblings likewise.
    for space_id, builder in builders.items():
        outcome = _link_for_space(
            storage,
            space_id,
            client_calls=builder.client_calls,
            symbol_imports=builder.symbol_imports,
            module_sources=builder.module_sources,
            remote_states=builder.remote_states,
            topic_uses=builder.topic_uses,
        )
        _publish_cross_repo_artifacts(
            storage,
            outcome.edges,
            caller_spaces=[space_id],
            documented_by=outcome.documented_by,
            provisioned_by=outcome.provisioned_by,
            connects_to=outcome.connects_to,
        )
    return storage


@pytest.fixture(scope="module")
def order_overview(store: LocalStorage) -> dict:
    from lorekeeper.mcp_server.server import LorekeeperMCPServer

    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    overview = asyncio.run(server.get_space_overview(ORDER))
    assert overview is not None
    return overview


def _rows(overview: dict, variable: str) -> list[dict]:
    return [r for r in overview["connects_to"] if r["variable"] == variable]


def test_the_order_mysql_host_connects_to_its_release(order_overview):
    (host,) = _rows(order_overview, "ORDER_MYSQL_HOST")
    assert host["via"] == DEPLOYMENT
    assert host["resource_id"] == f"{INFRA}::helm_release.service_mysql"
    assert host["instance"] == "order"
    assert (host["kind"], host["source"], host["from_space"]) == ("database", "inferred", INFRA)
    assert host["alternatives"] == [f"{INFRA}::helm_release.tsdb"]
    assert "spring.datasource.url" in host["evidence"]
    assert "var.independent_db" in host["evidence"]


def test_the_port_and_database_name_join_where_their_chains_end(order_overview):
    """Both are values the Secret holds (R29): the chain ends at the Secret, so that is
    the resource named - nothing beyond it is guessed."""
    for variable in ("ORDER_MYSQL_PORT", "ORDER_MYSQL_DATABASE"):
        (row,) = _rows(order_overview, variable)
        assert (row["via"], row["resource_id"], row["instance"]) == (DEPLOYMENT, SECRET, "order")
        assert row["kind"] == "unknown" and row["source"] == "inferred"


def test_the_password_joins_by_name_and_no_value_is_stored(order_overview, store):
    (password,) = _rows(order_overview, "ORDER_MYSQL_PASSWORD")
    assert (password["resource_id"], password["kind"]) == (SECRET, "unknown")
    for path in Path(store.root).rglob("*.json"):
        assert CREDENTIAL not in path.read_text(errors="replace"), path


def test_provisioned_by_sits_beside_it(order_overview):
    assert {r["resource_id"] for r in order_overview["provisioned_by"]} == {
        DEPLOYMENT,
        f"{INFRA}::kubernetes_service.ts_order_service",
    }


def test_no_http_edge_targets_the_infra_space_and_the_literal_edges_hold(store):
    resolved = inferred = 0
    for space_id in store.list_spaces():
        shard = store.read_cross_repo_edges(space_id)
        for edge in shard.edges if shard else []:
            if edge.edge_type != "CALLS_REMOTE":
                continue
            assert not (edge.to_id or "").startswith(f"{INFRA}::"), edge
            if edge.to_id is not None:
                resolved += 1
                inferred += edge.source == "inferred"
    # The literal population the baseline gates on (`crossrepo.matched_edges`), through
    # the production per-space path; the resolver may only add to it.
    # 233 -> 244 on 2026-10-10 with the client-call fix (one call per reaching URL binding).
    assert resolved - inferred == 246
    assert inferred == 0


def test_every_configured_database_host_connects_to_a_database(store):
    """25 of the 27 database services: the two others read their host in code, not in
    configuration - `process.env.TICKET_OFFICE_MYSQL_HOST` (ts-ticket-office-service,
    `bin/db.js`) and `os.getenv("VOUCHER_MYSQL_HOST")` (ts-voucher-service,
    `server.py`) - so no configuration row names the hole. A code-side read (U9/U10)
    supplies it; the join takes it from `databases[*].host_var` when one does."""
    databases = 0
    for space_id in store.list_spaces():
        fragment = store.read_inbound_edges(space_id, INFRA)
        databases += sum(
            1 for join in (fragment.connects_to if fragment else []) if join.kind == "database"
        )
    assert databases == 25
