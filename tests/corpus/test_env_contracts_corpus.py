"""Against the real estate: the environment `ts-infra` hands
`ts-order-service`'s Deployment, resolved by the code the ingest runs.

The proving chain is the brief's: `ORDER_MYSQL_HOST` reaches the Deployment through
`env_from` the per-service Secret `kubernetes_secret.service_mysql["order"]`, whose
templated key is evaluated for the instance `"order"`, whose value is `local.mysql_host`
indexed by that key, a for-expression local forking on `var.independent_db` between the
service's own release and the shared `tsdb` - recorded as `chain` and `alternatives`,
never picked. Beside it: every value the Secret holds as a name and a chain, never a
literal (R29), the `field_ref` NODE_IP, the nacos `config_map_ref` through its local, and
the skywalking agent's five variables under `local.skywalking`. Never a resolved
hostname, never a password value anywhere in the object. Skips without
``LOREKEEPER_CORPUS_DIR`` like the rest of this directory.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.models.schema import EnvContract, SpaceEnvContracts

from .corpora import Corpus

pytestmark = [pytest.mark.corpus]

SPACE = "ts-infra@main"
ORDER = f"{SPACE}::kubernetes_deployment.ts_order_service"
MYSQL_CREDENTIALS = 'kubernetes_secret.service_mysql["order"]'


@pytest.fixture(scope="module")
def contracts(train_ticket: Corpus, ts_infra_root: Path) -> SpaceEnvContracts:
    (member,) = train_ticket.members
    builder = KnowledgeBaseBuilder(member.space_id, member.clone_url, member.pinned_sha)
    builder.process_repository(ts_infra_root, exclude_patterns=list(train_ticket.exclude))
    assert builder.env_contracts is not None
    return builder.env_contracts


def _order(contracts: SpaceEnvContracts, **match) -> list[EnvContract]:
    return [
        r
        for r in contracts.rows
        if r.workload_id == ORDER and all(getattr(r, k) == v for k, v in match.items())
    ]


def test_the_order_mysql_host_chain(contracts):
    (host,) = _order(contracts, variable="ORDER_MYSQL_HOST")
    assert (host.kind, host.instance, host.source, host.literal, host.denied) == (
        "env",
        "order",
        "inferred",
        None,
        True,
    )
    assert host.chain == [
        MYSQL_CREDENTIALS,
        "local.mysql_host",
        'helm_release.service_mysql["order"]',
    ]
    assert host.alternatives == [[MYSQL_CREDENTIALS, "local.mysql_host", "helm_release.tsdb"]]
    assert host.conditional == "var.independent_db"


def test_every_secret_sourced_row_is_a_name_and_a_chain(contracts):
    """R29: the Secret's values reach the Deployment as names - the port included."""
    rows = {
        r.variable: r for r in _order(contracts, kind="env") if r.chain[:1] == [MYSQL_CREDENTIALS]
    }
    assert sorted(rows) == [
        "ORDER_MYSQL_DATABASE",
        "ORDER_MYSQL_HOST",
        "ORDER_MYSQL_PASSWORD",
        "ORDER_MYSQL_PORT",
        "ORDER_MYSQL_USER",
    ]
    assert all(r.denied and r.literal is None for r in rows.values())
    assert rows["ORDER_MYSQL_PORT"].chain == [MYSQL_CREDENTIALS]
    assert rows["ORDER_MYSQL_PASSWORD"].chain == [MYSQL_CREDENTIALS, "var.mysql_password"]
    assert "3306" not in contracts.model_dump_json()


def test_node_ip_is_a_field_ref(contracts):
    (node_ip,) = _order(contracts, variable="NODE_IP")
    assert (node_ip.kind, node_ip.source_key) == ("field", "status.hostIP")


def test_both_env_from_sources_are_kept_and_the_nacos_one_resolves(contracts):
    sources = {tuple(r.chain) for r in _order(contracts, kind="env_from")}
    assert sources == {(MYSQL_CREDENTIALS,), ("local.nacos_config_map", "helm_release.nacos")}
    # The chain ends at a resource this space declares, so nothing is unresolved.
    assert contracts.unresolved_chains == 0


def test_the_skywalking_agent_variables_are_guarded(contracts):
    guarded = {r.variable: r for r in _order(contracts, conditional="local.skywalking")}
    assert sorted(guarded) == [
        "JAVA_TOOL_OPTIONS",
        "SW_AGENT_COLLECTOR_BACKEND_SERVICES",
        "SW_AGENT_NAME",
        "SW_GRPC_LOG_SERVER_HOST",
        "SW_GRPC_LOG_SERVER_PORT",
    ]
    assert guarded["SW_AGENT_NAME"].literal == "ts-order-service"


def test_no_hostname_is_resolved_and_no_password_stored(contracts, ts_infra_root: Path):
    dump = contracts.model_dump_json()
    # The host a helm release name would make is never composed here: U4 resolves no
    # identity, it records the chain that leads to one.
    assert "ts-order-mysql-leader" not in dump
    assert "-mysql-leader" not in dump
    # Every literal password-shaped value the repository writes stays out: its
    # passwords are variables, so a denied row's chain names them and nothing more.
    for row in contracts.rows:
        if row.denied:
            assert row.literal is None and row.expression is None
    assert all(
        not r.literal for r in contracts.rows if r.variable and "PASSWORD" in r.variable.upper()
    )
