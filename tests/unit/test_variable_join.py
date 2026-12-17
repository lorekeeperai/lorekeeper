"""The variable-name join - `connects_to` annotations and placeholder hosts.

The two ends of one wire meet here. A code space's configuration names a hole
(`spring.datasource.url` -> `ORDER_MYSQL_HOST`, U2); the infra space says what it hands
the workload that runs that code (`kubernetes_deployment.ts_order_service` receives
`ORDER_MYSQL_HOST` from `kubernetes_secret.service_mysql["order"]` <- `local.mysql_host`
<- `helm_release.service_mysql["order"]`, U4). Two things follow, both at link time:

- **`connects_to`** - a space-level annotation on the code space, the `provisioned_by`
  shape, written by the infra space alone into the `(code, infra)` inbound fragment:
  which resource at the end of the chain the variable reaches, through which workload,
  with an arm a conditional did not take recorded as an alternative, never picked.
- **placeholder hosts** - a U1 seam `http://${ORDER_SERVICE_URL}/api/...` whose variable
  a literal on either side (or, only when neither has one, a value provider) resolves
  becomes a `CALLS_REMOTE` to the CODE space that declares the host - the infra space is
  evidence, never the target; two literals that disagree are a tie, recorded unresolved.

Three invariants run through every test: no identity invented, no secret value read or
stored (a denied row joins by NAME only), the infra space never an HTTP target for a name
it provisions.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from pydantic import Field

from lorekeeper.cli import (
    LinkOutcome,
    _link_for_space,
    _link_spaces,
    _publish_cross_repo_artifacts,
    _reconcile_space,
    connects_to_annotations,
    provisioned_by_annotations,
)
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.models.config import LorekeeperConfig, SeamsConfig
from lorekeeper.models.schema import (
    Component,
    ConfigRow,
    ConnectsTo,
    CrossRepoEdges,
    EnvContract,
    Hyperspace,
    InboundEdges,
    KnowledgeBase,
    ProseProvenance,
    SpaceConfiguration,
    SpaceDeclarations,
    SpaceEnvContracts,
    SpaceOverview,
)
from lorekeeper.seams.join import (
    CodeSibling,
    InfraEnvironment,
    end_kind,
    resolve_placeholder_host,
)
from lorekeeper.seams.providers.base import ValueResolver
from lorekeeper.storage.local_storage import LocalStorage

INFRA = "ts-infra@main"
ORDER = "ts-order-service@master"
TRAVEL = "ts-travel-service@master"
HYPERSPACE = "estate"

DEPLOYMENT = f"{INFRA}::kubernetes_deployment.ts_order_service"
TRAVEL_DEPLOYMENT = f"{INFRA}::kubernetes_deployment.ts_travel_service"
MYSQL_CREDENTIALS = 'kubernetes_secret.service_mysql["order"]'
RELEASE = 'helm_release.service_mysql["order"]'

#: Values a denied row withheld at the source. None of them may appear in any object.
WITHHELD_VALUE = "Abcd1234#"
ORDER_ROUTE = f"{ORDER}::route:GET:/api/v1/orders"
ORDER_URL = "http://ts-order-service:12031"


# --- fixtures ---------------------------------------------------------------------------


def _resource(qn: str, *, declares=None, signature=None, ctype="resource") -> Component:
    return Component(
        id=f"{INFRA}::{qn}",
        type=ctype,
        name=qn.rsplit(".", 1)[-1],
        qualified_name=qn,
        file_path="services-order.tf",
        start_line=1,
        language="terraform",
        space_id=INFRA,
        declares=declares,
        signature=signature,
    )


def _infra_kb() -> KnowledgeBase:
    return KnowledgeBase(
        space_id=INFRA,
        repo_url="https://github.com/example/ts-infra.git",
        commit_sha="b" * 40,
        service_name="ts-infra",
        kind="infra",
        provisions=["ts-order-service", "ts-travel-service", "tsdb"],
        components=[
            _resource(
                "kubernetes_deployment.ts_order_service", declares={"service": ["ts-order-service"]}
            ),
            _resource(
                "kubernetes_service.ts_order_service", declares={"service": ["ts-order-service"]}
            ),
            _resource(
                "kubernetes_deployment.ts_travel_service",
                declares={"service": ["ts-travel-service"]},
            ),
            _resource(
                "kubernetes_secret.service_mysql",
                signature='resource "kubernetes_secret" "service_mysql" { for_each = x }',
            ),
            _resource(
                "helm_release.service_mysql",
                signature='resource "helm_release" "service_mysql" { for_each = x, '
                'name = "ts-${each.key}", chart = "${path.module}/charts/mysql" }',
            ),
            _resource(
                "helm_release.tsdb",
                declares={"service": ["tsdb"]},
                signature='resource "helm_release" "tsdb" { count = 1, name = "tsdb", '
                'chart = "${path.module}/charts/mysql" }',
            ),
            _resource("var.mysql_password", ctype="variable"),
            _resource("var.mysql_database", ctype="variable"),
        ],
    )


def _env(variable: str, chain: list[str], *, workload: str = DEPLOYMENT, **extra) -> EnvContract:
    fields = {"kind": "env", "instance": "order", "source": "inferred", "denied": True}
    fields.update(extra)
    return EnvContract(
        workload_id=workload,
        variable=variable,
        chain=chain,
        file="services-order.tf",
        line=40,
        **fields,
    )


def _contracts(*extra: EnvContract) -> SpaceEnvContracts:
    rows = [
        _env(
            "ORDER_MYSQL_HOST",
            [MYSQL_CREDENTIALS, "local.mysql_host", RELEASE],
            alternatives=[[MYSQL_CREDENTIALS, "local.mysql_host", "helm_release.tsdb"]],
            conditional="var.independent_db",
        ),
        _env("ORDER_MYSQL_PORT", [MYSQL_CREDENTIALS]),
        _env("ORDER_MYSQL_DATABASE", [MYSQL_CREDENTIALS, "var.mysql_database"]),
        _env("ORDER_MYSQL_PASSWORD", [MYSQL_CREDENTIALS, "var.mysql_password"]),
        # A literal row names no resource: a value for the HTTP half, nothing to connect to.
        _env(
            "SW_AGENT_NAME",
            [],
            literal="ts-order-service",
            denied=False,
            instance=None,
            conditional="local.skywalking",
        ),
        *extra,
    ]
    return SpaceEnvContracts(space_id=INFRA, commit_sha="b" * 40, rows=rows)


def _order_configuration() -> SpaceConfiguration:
    return SpaceConfiguration(
        space_id=ORDER,
        commit_sha="c" * 40,
        rows=[
            ConfigRow(
                key="spring.datasource.url",
                raw="jdbc:mysql://${ORDER_MYSQL_HOST:10.176.122.1}:${ORDER_MYSQL_PORT:3306}/"
                "${ORDER_MYSQL_DATABASE:ts}",
                placeholders=["ORDER_MYSQL_HOST", "ORDER_MYSQL_PORT", "ORDER_MYSQL_DATABASE"],
                fallbacks={
                    "ORDER_MYSQL_HOST": "10.176.122.1",
                    "ORDER_MYSQL_PORT": "3306",
                    "ORDER_MYSQL_DATABASE": "ts",
                },
                file="src/main/resources/application.yml",
                line=13,
                format="spring-yaml",
            ),
            # Denied at the source: no raw, no fallback - the NAME is all that is kept.
            ConfigRow(
                key="spring.datasource.password",
                placeholders=["ORDER_MYSQL_PASSWORD"],
                file="src/main/resources/application.yml",
                line=15,
                format="spring-yaml",
                denied=True,
            ),
            # A hole the infra space does not set: no annotation, nothing guessed.
            ConfigRow(
                key="spring.cloud.nacos.discovery.server-addr",
                raw="${NACOS_ADDRS:x}",
                placeholders=["NACOS_ADDRS"],
                fallbacks={"NACOS_ADDRS": "127.0.0.1:8848"},
                file="src/main/resources/application.yml",
                line=9,
                format="spring-yaml",
            ),
        ],
    )


def _code_kb(space_id: str, service_name: str, *, route: str | None = None) -> KnowledgeBase:
    components = [
        Component(
            id=f"{space_id}::app.Client.call",
            type="method",
            name="call",
            qualified_name="app.Client.call",
            file_path="Client.java",
            start_line=1,
            language="java",
            space_id=space_id,
        )
    ]
    if route:
        qn = f"route:GET:{route}"
        components.append(
            Component(
                id=f"{space_id}::{qn}",
                type="route",
                name=f"GET {route}",
                qualified_name=qn,
                file_path="Controller.java",
                start_line=5,
                language="java",
                space_id=space_id,
                framework="spring",
            )
        )
    return KnowledgeBase(
        space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="c" * 40,
        service_name=service_name,
        components=components,
    )


def _placeholder_call(url: str = "http://${ORDER_SERVICE_URL}/api/v1/orders") -> ClientCall:
    return ClientCall(
        space_id=TRAVEL,
        caller_qualified_name="app.Client.call",
        method="GET",
        url_pattern=url,
        file_path="Client.java",
        line=7,
        client_type="resttemplate",
        caller_component_id=f"{TRAVEL}::app.Client.call",
    )


def _travel_configuration(*rows: ConfigRow) -> SpaceConfiguration:
    return SpaceConfiguration(space_id=TRAVEL, commit_sha="c" * 40, rows=list(rows))


def _travel_contract(value: str = ORDER_URL) -> EnvContract:
    return _env(
        "ORDER_SERVICE_URL",
        [],
        workload=TRAVEL_DEPLOYMENT,
        literal=value,
        denied=False,
        instance=None,
        source="ast",
    )


def _declared(kb: KnowledgeBase) -> SpaceDeclarations:
    return SpaceDeclarations.of(kb)


def _no_provider() -> ValueResolver:
    return ValueResolver(SeamsConfig())


# --- the annotation's shape ------------------------------------------------------------


def test_connects_to_is_the_provisioned_by_shape_and_old_fragments_still_parse():
    note = ConnectsTo(
        from_id=f"{INFRA}::helm_release.service_mysql",
        instance="order",
        to_space=ORDER,
        variable="ORDER_MYSQL_HOST",
        via=DEPLOYMENT,
        kind="database",
        source="inferred",
        alternatives=[f"{INFRA}::helm_release.tsdb"],
        evidence="e",
    )
    assert note.model_dump()["alternatives"] == [f"{INFRA}::helm_release.tsdb"]
    # A fragment written before the field existed deserializes with none.
    old = InboundEdges.model_validate({"callee_space": ORDER, "caller_space": INFRA})
    assert old.connects_to == [] and old.provisioned_by == []
    with pytest.raises(ValueError):
        ConnectsTo(
            from_id="x",
            to_space=ORDER,
            variable="V",
            via="w",
            kind="queue",
            source="ast",
            evidence="e",
        )


# --- end kind ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("qn", "declares", "signature", "kind"),
    [
        ("aws_db_instance.orders", None, None, "database"),
        ("aws_rds_cluster.orders", None, None, "database"),
        ("google_sql_database_instance.orders", None, None, "database"),
        ("helm_release.service_mysql", None, 'chart = "${path.module}/charts/mysql"', "database"),
        ("helm_release.cache", None, 'chart = "bitnami/redis"', "database"),
        # A Helm release of anything else that names a service is a service.
        ("helm_release.nacos", {"service": ["nacos"]}, 'chart = "./charts/nacos"', "service"),
        ("aws_sqs_queue.orders", {"topic": ["orders"]}, None, "topic"),
        ("aws_sns_topic.orders", None, None, "topic"),
        ("aws_apigatewayv2_api.orders", {"gateway": ["orders-api"]}, None, "gateway"),
        ("kubernetes_service.ts_order_service", {"service": ["ts-order-service"]}, None, "service"),
        # A Secret or ConfigMap holds values; what they are for is not knowable from it.
        ("kubernetes_secret.service_mysql", None, None, "unknown"),
        ("kubernetes_config_map.nacos", None, None, "unknown"),
        # A database another unit declares (`declares["database"]`) is a database.
        (
            "kubernetes_service.mysql_leader",
            {"database": ["ts-order-mysql-leader"]},
            None,
            "database",
        ),
    ],
)
def test_the_end_kind_comes_from_the_end_resource(qn, declares, signature, kind):
    assert end_kind(_resource(qn, declares=declares, signature=signature)) == kind


# --- connects_to_annotations (the infra pass) -------------------------------------------


def _annotations(contracts=None, configuration=None, declared=None):
    infra = _infra_kb()
    order = _code_kb(ORDER, "ts-order-service")
    siblings = {ORDER: declared or _declared(order)}
    provisioned = provisioned_by_annotations(infra, siblings)
    code = {
        ORDER: CodeSibling(
            configuration=configuration or _order_configuration(), declared=siblings[ORDER]
        )
    }
    return connects_to_annotations(infra, contracts or _contracts(), provisioned, code)


def test_a_configuration_hole_meets_the_contract_and_names_the_chain_end():
    notes = {n.variable: n for n in _annotations()}
    host = notes["ORDER_MYSQL_HOST"]
    assert (host.from_id, host.instance, host.to_space, host.via, host.kind, host.source) == (
        f"{INFRA}::helm_release.service_mysql",
        "order",
        ORDER,
        DEPLOYMENT,
        "database",
        "inferred",
    )
    # The arm `var.independent_db` did not take: recorded, never picked.
    assert host.alternatives == [f"{INFRA}::helm_release.tsdb"]
    assert "spring.datasource.url" in host.evidence
    assert "src/main/resources/application.yml:13" in host.evidence
    assert RELEASE in host.evidence and "var.independent_db" in host.evidence
    # The Secret is where the port and the database name end: that is what is known.
    port = notes["ORDER_MYSQL_PORT"]
    assert (port.from_id, port.instance, port.via, port.kind) == (
        f"{INFRA}::kubernetes_secret.service_mysql",
        "order",
        DEPLOYMENT,
        "unknown",
    )
    assert notes["ORDER_MYSQL_DATABASE"].from_id == f"{INFRA}::kubernetes_secret.service_mysql"
    # NACOS_ADDRS is a hole the infra space does not set, SW_AGENT_NAME a contract no
    # configuration names: neither is joined.
    assert set(notes) == {
        "ORDER_MYSQL_HOST",
        "ORDER_MYSQL_PORT",
        "ORDER_MYSQL_DATABASE",
        "ORDER_MYSQL_PASSWORD",
    }


def test_a_password_joins_by_name_to_its_secret_and_no_value_crosses():
    notes = _annotations()
    (password,) = [n for n in notes if n.variable == "ORDER_MYSQL_PASSWORD"]
    assert (password.from_id, password.kind) == (
        f"{INFRA}::kubernetes_secret.service_mysql",
        "unknown",
    )
    dumped = "".join(n.model_dump_json() for n in notes)
    for value in (WITHHELD_VALUE, "10.176.122.1", "3306", "jdbc:mysql"):
        assert value not in dumped


def test_only_the_provisioned_workloads_contracts_are_read():
    other = _env(
        "ORDER_MYSQL_HOST",
        ["helm_release.tsdb"],
        workload=f"{INFRA}::kubernetes_deployment.ts_other_service",
    )
    notes = _annotations(contracts=_contracts(other))
    assert {n.via for n in notes} == {DEPLOYMENT}


def test_two_containers_reaching_two_ends_are_two_rows_and_duplicates_collapse():
    twin = _env("ORDER_MYSQL_HOST", ["helm_release.tsdb"], container="sidecar")
    dup = _env(
        "ORDER_MYSQL_HOST", [MYSQL_CREDENTIALS, "local.mysql_host", RELEASE], container="again"
    )
    notes = [
        n for n in _annotations(contracts=_contracts(twin, dup)) if n.variable == "ORDER_MYSQL_HOST"
    ]
    assert sorted(n.from_id for n in notes) == [
        f"{INFRA}::helm_release.service_mysql",
        f"{INFRA}::helm_release.tsdb",
    ]


def test_a_chain_end_the_infra_space_does_not_declare_is_never_invented():
    ghost = _env("ORDER_MYSQL_HOST", ["kubernetes_config_map.made_by_a_chart"], container="x")
    notes = [
        n
        for n in _annotations(
            contracts=SpaceEnvContracts(space_id=INFRA, commit_sha="b", rows=[ghost])
        )
    ]
    assert notes == []


def test_a_datasource_host_var_joins_when_the_declarations_carry_it():
    """U9's `databases` (when present) adds holes; the join reads it getattr-tolerantly."""

    class _Use:
        engine, host_var, source = "mysql", "ORDER_MYSQL_HOST", "ast"

    class _WithDatabases(SpaceDeclarations):
        databases: list = Field(default_factory=list)

    declared = _WithDatabases(space_id=ORDER, service_name="ts-order-service")
    declared.databases = [_Use()]
    notes = _annotations(
        configuration=SpaceConfiguration(space_id=ORDER, commit_sha="c"), declared=declared
    )
    assert [(n.variable, n.kind) for n in notes] == [("ORDER_MYSQL_HOST", "database")]
    assert "databases" in notes[0].evidence


def test_the_weakest_provenance_along_the_chain_is_the_annotations():
    as_written = _env("ORDER_MYSQL_HOST", [RELEASE], source="ast")
    notes = _annotations(
        contracts=SpaceEnvContracts(space_id=INFRA, commit_sha="b", rows=[as_written])
    )
    assert [n.source for n in notes] == ["ast"]
    planned = _env("ORDER_MYSQL_HOST", [RELEASE], source="tool")
    notes = _annotations(
        contracts=SpaceEnvContracts(space_id=INFRA, commit_sha="b", rows=[planned])
    )
    assert [n.source for n in notes] == ["tool"]


# --- resolve_placeholder_host (the HTTP half, pure) ------------------------------------


def _match(url="http://${ORDER_SERVICE_URL}/api/v1/orders"):
    return _placeholder_call(url).to_match()


def _infra_env(*rows: EnvContract) -> InfraEnvironment:
    return InfraEnvironment(
        space_id=INFRA,
        workload_ids=frozenset({TRAVEL_DEPLOYMENT}),
        contracts=SpaceEnvContracts(space_id=INFRA, commit_sha="b", rows=list(rows)),
    )


class _RecordingResolver(ValueResolver):
    def __init__(self, values=None):
        super().__init__(SeamsConfig(values=values or {}))
        self.asked: list[str] = []

    def resolve(self, name):
        self.asked.append(name)
        return super().resolve(name)


def test_the_callers_own_configuration_literal_resolves_the_host():
    configuration = _travel_configuration(
        ConfigRow(
            key="env.ORDER_SERVICE_URL",
            raw=ORDER_URL,
            literal=ORDER_URL,
            file="Dockerfile",
            line=4,
            format="dockerfile",
        )
    )
    resolver = _RecordingResolver()
    got = resolve_placeholder_host(
        _match(), configuration=configuration, infra=[], resolver=resolver
    )
    assert got is not None and got.match is not None
    assert (got.match.service, got.match.path) == ("ts-order-service", "/api/v1/orders")
    assert "config" in got.evidence and "Dockerfile:4" in got.evidence
    assert resolver.asked == []  # a literal on either side: providers are not consulted


def test_the_infra_contract_literal_resolves_the_host_with_infra_as_evidence():
    got = resolve_placeholder_host(
        _match(),
        configuration=_travel_configuration(),
        infra=[_infra_env(_travel_contract())],
        resolver=_RecordingResolver(),
    )
    assert got is not None and got.match is not None
    assert got.match.service == "ts-order-service"
    assert INFRA in got.evidence and "kubernetes_deployment.ts_travel_service" in got.evidence


def test_providers_are_consulted_only_when_neither_side_has_a_literal():
    resolver = _RecordingResolver({"ORDER_SERVICE_URL": ORDER_URL})
    got = resolve_placeholder_host(
        _match(), configuration=_travel_configuration(), infra=[], resolver=resolver
    )
    assert resolver.asked == ["ORDER_SERVICE_URL"]
    assert got is not None and got.match is not None and got.match.service == "ts-order-service"
    assert "provider:toml" in got.evidence


def test_two_literals_that_disagree_are_a_tie_recorded_never_picked():
    configuration = _travel_configuration(
        ConfigRow(
            key="ORDER_SERVICE_URL",
            raw="http://ts-other-service:1",
            literal="http://ts-other-service:1",
            file=".env",
            line=2,
            format="dotenv",
        )
    )
    resolver = _RecordingResolver({"ORDER_SERVICE_URL": ORDER_URL})
    got = resolve_placeholder_host(
        _match(),
        configuration=configuration,
        infra=[_infra_env(_travel_contract())],
        resolver=resolver,
    )
    # A tie is noted, never picked, and no longer ends the chain.
    assert got is not None and got.match is not None and got.rung == "provider:toml"
    assert "tie" in got.evidence
    assert "ts-other-service" in got.evidence and "ts-order-service" in got.evidence
    assert resolver.asked == ["ORDER_SERVICE_URL"]


def test_two_literals_that_agree_are_not_a_tie():
    configuration = _travel_configuration(
        ConfigRow(
            key="ORDER_SERVICE_URL",
            raw="ts-order-service:12031",
            literal="ts-order-service:12031",
            file=".env",
            line=2,
            format="dotenv",
        )
    )
    got = resolve_placeholder_host(
        _match(),
        configuration=configuration,
        infra=[_infra_env(_travel_contract())],
        resolver=_no_provider(),
    )
    assert got is not None and got.match is not None
    assert got.match.service == "ts-order-service"


def test_a_denied_row_is_never_read_for_a_value():
    # A denied contract carries no literal by construction; one forged with a literal
    # is still never read, and a denied configuration row likewise.
    forged = _travel_contract().model_copy(update={"denied": True})
    configuration = _travel_configuration(
        ConfigRow(
            key="ORDER_SERVICE_URL",
            literal="http://ts-other-service",
            file=".env",
            line=1,
            format="dotenv",
            denied=True,
        )
    )
    got = resolve_placeholder_host(
        _match(), configuration=configuration, infra=[_infra_env(forged)], resolver=_no_provider()
    )
    assert got is not None and got.match is None
    assert "tried: config, infra, provider:toml" in got.evidence


def test_an_unresolved_seam_records_the_chain_it_tried():
    got = resolve_placeholder_host(_match(), configuration=None, infra=[], resolver=_no_provider())
    assert got is not None and got.match is None
    assert got.evidence.startswith("unresolved:")
    # No infra sibling provisions the caller, and the chain says so.
    assert "tried: config, infra (no provisioning sibling), provider:toml" in got.evidence


def test_a_hole_naming_no_variable_is_not_attempted():
    assert (
        resolve_placeholder_host(
            _match("{expr}"), configuration=None, infra=[], resolver=_no_provider()
        )
        is None
    )
    assert (
        resolve_placeholder_host(
            _match("http://ts-order-service/x"),
            configuration=None,
            infra=[],
            resolver=_no_provider(),
        )
        is None
    )


def test_a_literal_that_names_no_service_falls_through_to_providers():
    configuration = _travel_configuration(
        ConfigRow(
            key="ORDER_SERVICE_URL",
            literal="http://10.0.0.7:8080",
            raw="http://10.0.0.7:8080",
            file=".env",
            line=1,
            format="dotenv",
        )
    )
    resolver = _RecordingResolver({"ORDER_SERVICE_URL": ORDER_URL})
    got = resolve_placeholder_host(
        _match(), configuration=configuration, infra=[], resolver=resolver
    )
    # An address names no service, so it is noted and the chain goes on.
    assert resolver.asked == ["ORDER_SERVICE_URL"]
    assert got is not None and got.match is not None and got.rung == "provider:toml"
    assert ".env:1 ORDER_SERVICE_URL = http://10.0.0.7:8080 names no service" in got.evidence


# --- the production link path, LocalStorage --------------------------------------------


def _store(tmp_path: Path) -> LocalStorage:
    store = LocalStorage(tmp_path)
    store.write_hyperspace(Hyperspace(id=HYPERSPACE, name=HYPERSPACE, space_ids=[]))
    return store


def _join(store: LocalStorage, space_id: str) -> None:
    record = store.read_hyperspace(HYPERSPACE)
    assert record is not None
    record.space_ids = sorted({*record.space_ids, space_id})
    store.write_hyperspace(record)


def _write(store, kb, configuration=None, contracts=None) -> None:
    store.write_knowledge_base(kb)
    store.write_configuration(
        configuration or SpaceConfiguration(space_id=kb.space_id, commit_sha=kb.commit_sha)
    )
    store.write_env_contracts(
        contracts or SpaceEnvContracts(space_id=kb.space_id, commit_sha=kb.commit_sha)
    )
    store.write_overview(
        SpaceOverview(
            space_id=kb.space_id,
            content=f"# {kb.space_id}\n",
            provenance=ProseProvenance(source="llm", commit_sha=kb.commit_sha, confidence=0.5),
        )
    )
    _join(store, kb.space_id)


def _ingest_infra(store, contracts=None) -> LinkOutcome:
    _write(store, _infra_kb(), contracts=contracts or _contracts(_travel_contract()))
    return _reconcile_space(store, INFRA)


def _ingest_order(store) -> LinkOutcome:
    _write(
        store,
        _code_kb(ORDER, "ts-order-service", route="/api/v1/orders"),
        configuration=_order_configuration(),
    )
    return _reconcile_space(store, ORDER)


def _ingest_travel(store, configuration=None) -> LinkOutcome:
    _write(store, _code_kb(TRAVEL, "ts-travel-service"), configuration=configuration)
    outcome = _link_for_space(store, TRAVEL, client_calls=[_placeholder_call()], symbol_imports=[])
    _publish_cross_repo_artifacts(
        store,
        outcome.edges,
        caller_spaces=[TRAVEL],
        provisioned_by=outcome.provisioned_by,
        connects_to=outcome.connects_to,
    )
    return outcome


def _settle(store) -> None:
    """The reconcile order that lets a later member be seen: the infra space writes its
    `provisioned_by` rows for the caller (R51: the caller reads its workloads off them),
    then the caller re-links off its own shard."""
    _reconcile_space(store, INFRA)
    _reconcile_space(store, TRAVEL)


def _calls(store, space_id):
    shard = store.read_cross_repo_edges(space_id)
    return [e for e in (shard.edges if shard else []) if e.edge_type == "CALLS_REMOTE"]


def _overview(store, space_id):
    from lorekeeper.mcp_server.server import LorekeeperMCPServer

    server = LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)
    return asyncio.run(server.get_space_overview(space_id))


def test_the_infra_pass_publishes_connects_to_into_the_code_spaces_fragment(tmp_path):
    store = _store(tmp_path)
    _ingest_order(store)
    outcome = _ingest_infra(store)
    assert {n.variable for n in outcome.connects_to} == {
        "ORDER_MYSQL_HOST",
        "ORDER_MYSQL_PORT",
        "ORDER_MYSQL_DATABASE",
        "ORDER_MYSQL_PASSWORD",
    }
    assert outcome.as_stats()["connects_to_annotations"] == 4
    fragment = store.read_inbound_edges(ORDER, INFRA)
    assert fragment is not None and len(fragment.connects_to) == 4
    rows = _overview(store, ORDER)["connects_to"]
    (host,) = [r for r in rows if r["variable"] == "ORDER_MYSQL_HOST"]
    assert host == {
        "resource_id": f"{INFRA}::helm_release.service_mysql",
        "instance": "order",
        "from_space": INFRA,
        "variable": "ORDER_MYSQL_HOST",
        "via": DEPLOYMENT,
        "kind": "database",
        "source": "inferred",
        "alternatives": [f"{INFRA}::helm_release.tsdb"],
        "evidence": host["evidence"],
    }
    # Beside, never instead of, the provisioning rows - from the same fragment read.
    assert {r["resource_id"] for r in _overview(store, ORDER)["provisioned_by"]} == {
        DEPLOYMENT,
        f"{INFRA}::kubernetes_service.ts_order_service",
    }
    assert (
        WITHHELD_VALUE
        not in (tmp_path / "inbound").joinpath(ORDER, f"from_{INFRA}.json").read_text()
    )


def test_the_overview_reads_each_fragment_once_for_both_annotation_kinds(tmp_path):
    store = _store(tmp_path)
    _ingest_order(store)
    _ingest_infra(store)
    reads: list = []
    inner = store.read_inbound_edges

    def counting(callee, caller):
        reads.append((callee, caller))
        return inner(callee, caller)

    store.read_inbound_edges = counting  # type: ignore[method-assign]
    overview = _overview(store, ORDER)
    assert overview["connects_to"] and overview["provisioned_by"]
    assert reads == [(ORDER, INFRA)]


def test_a_code_space_with_no_infra_sibling_has_empty_connects_to(tmp_path):
    store = _store(tmp_path)
    _ingest_order(store)
    assert _overview(store, ORDER)["connects_to"] == []


def test_connects_to_alone_justifies_a_fragment_and_its_retraction(tmp_path):
    store = _store(tmp_path)
    note = ConnectsTo(
        from_id=f"{INFRA}::helm_release.service_mysql",
        instance="order",
        to_space=ORDER,
        variable="ORDER_MYSQL_HOST",
        via=DEPLOYMENT,
        kind="database",
        source="inferred",
        evidence="e",
    )
    assert _publish_cross_repo_artifacts(
        store, CrossRepoEdges(edges=[]), caller_spaces=[INFRA], connects_to=[note]
    ) == (1, 0)
    assert store.read_inbound_edges(ORDER, INFRA).connects_to == [note]
    assert _publish_cross_repo_artifacts(
        store, CrossRepoEdges(edges=[]), caller_spaces=[INFRA], connects_to=[]
    ) == (0, 1)


def test_a_placeholder_host_resolves_to_the_code_space_never_the_infra_space(tmp_path):
    """The hazard: the infra space provisions `ts-order-service` and hands the caller the
    URL. The call must land on ts-order-service@master's route; ts-infra@main only in the
    evidence."""
    store = _store(tmp_path)
    _ingest_order(store)
    _ingest_infra(store)
    _ingest_travel(store)
    _settle(store)
    (edge,) = _calls(store, TRAVEL)
    assert edge.to_id == ORDER_ROUTE
    assert edge.source == "inferred"
    assert INFRA in (edge.evidence or "")
    # The contract as the call wrote it is what the shard keeps - the re-link input.
    assert edge.match.placeholder == "${ORDER_SERVICE_URL}" and edge.match.service is None
    for space in (TRAVEL, ORDER, INFRA):
        assert not any((e.to_id or "").startswith(f"{INFRA}::") for e in _calls(store, space))
    # The reverse direction sees the caller, off the fragment the caller wrote.
    fragment = store.read_inbound_edges(ORDER, TRAVEL)
    assert fragment is not None and [e.to_id for e in fragment.edges] == [ORDER_ROUTE]


def test_the_callers_configuration_literal_resolves_without_infra(tmp_path):
    store = _store(tmp_path)
    _ingest_order(store)
    configuration = _travel_configuration(
        ConfigRow(
            key="env.ORDER_SERVICE_URL",
            raw=ORDER_URL,
            literal=ORDER_URL,
            file="Dockerfile",
            line=4,
            format="dockerfile",
        )
    )
    _ingest_travel(store, configuration=configuration)
    (edge,) = _calls(store, TRAVEL)
    assert (edge.to_id, edge.source) == (ORDER_ROUTE, "inferred")
    assert "Dockerfile:4" in (edge.evidence or "")


def test_a_provider_resolves_through_the_link_path(tmp_path, monkeypatch):
    from lorekeeper import cli

    monkeypatch.setattr(
        cli,
        "_seams_value_resolver",
        lambda: ValueResolver(SeamsConfig(values={"ORDER_SERVICE_URL": ORDER_URL})),
    )
    store = _store(tmp_path)
    _ingest_order(store)
    _ingest_travel(store)
    (edge,) = _calls(store, TRAVEL)
    assert (edge.to_id, edge.source) == (ORDER_ROUTE, "inferred")
    assert "provider:toml" in (edge.evidence or "")


def test_a_resolved_host_with_no_route_goes_pending_and_unknown_hosts_stay_unresolved(tmp_path):
    store = _store(tmp_path)
    _write(store, _code_kb(ORDER, "ts-order-service"))  # no such route
    _ingest_infra(store)
    _ingest_travel(store)
    _settle(store)
    (edge,) = _calls(store, TRAVEL)
    assert edge.to_id is None and "ts-order-service" in (edge.evidence or "")
    assert edge.evidence.startswith("pending:")
    assert "tried: config, infra" in edge.evidence
    # A host no sibling declares: unresolved, with the chain tried named.
    store2 = _store(tmp_path / "other")
    _ingest_travel(store2)
    (edge,) = _calls(store2, TRAVEL)
    assert edge.to_id is None and (  # no provisioning sibling here
        "tried: config, infra (no provisioning sibling), provider:toml" in (edge.evidence or "")
    )


def test_a_tie_between_config_and_infra_is_recorded_unresolved(tmp_path):
    store = _store(tmp_path)
    _ingest_order(store)
    _ingest_infra(store)
    configuration = _travel_configuration(
        ConfigRow(
            key="ORDER_SERVICE_URL",
            literal="http://ts-other-service:1",
            raw="http://ts-other-service:1",
            file=".env",
            line=2,
            format="dotenv",
        )
    )
    _ingest_travel(store, configuration=configuration)
    _settle(store)
    (edge,) = _calls(store, TRAVEL)
    assert edge.to_id is None and "tie" in (edge.evidence or "")


def test_infra_first_then_code_resolves_and_annotates_on_reconcile(tmp_path):
    store = _store(tmp_path)
    _ingest_infra(store)
    assert store.read_inbound_edges(ORDER, INFRA) is None  # nothing to annotate yet
    _ingest_order(store)
    _ingest_travel(store)
    # R51: the caller takes its workloads from the provisioned_by rows the infra space
    # wrote for it, and the infra space has not seen the caller yet - so the seam
    # stays a placeholder, never resolved off the infra space's KB.
    (edge,) = _calls(store, TRAVEL)
    assert edge.to_id is None and edge.match.placeholder == "${ORDER_SERVICE_URL}"
    # The infra space's next pass writes both annotations; the caller's next resolves.
    _reconcile_space(store, INFRA)
    assert len(store.read_inbound_edges(ORDER, INFRA).connects_to) == 4
    assert store.read_inbound_edges(TRAVEL, INFRA).provisioned_by
    _reconcile_space(store, TRAVEL)
    assert [e.to_id for e in _calls(store, TRAVEL)] == [ORDER_ROUTE]


def test_code_first_then_infra_resolves_the_shards_placeholder_on_reconcile(tmp_path):
    store = _store(tmp_path)
    _ingest_order(store)
    _ingest_travel(store)
    (edge,) = _calls(store, TRAVEL)
    assert edge.to_id is None and edge.match.placeholder == "${ORDER_SERVICE_URL}"
    _ingest_infra(store)
    assert len(store.read_inbound_edges(ORDER, INFRA).connects_to) == 4
    # A reconcile reads the placeholder back off the shard (U1's round trip) and the
    # infra sibling that arrived since resolves it.
    _reconcile_space(store, TRAVEL)
    (edge,) = _calls(store, TRAVEL)
    assert (edge.to_id, edge.source) == (ORDER_ROUTE, "inferred")
    # And it is idempotent: the resolved edge keeps the contract as written.
    _reconcile_space(store, TRAVEL)
    assert [e.to_id for e in _calls(store, TRAVEL)] == [ORDER_ROUTE]


def test_a_code_spaces_own_pass_writes_no_connects_to(tmp_path):
    store = _store(tmp_path)
    _ingest_infra(store)
    outcome = _ingest_order(store)
    assert outcome.connects_to == [] and outcome.as_stats()["connects_to_annotations"] == 0


def test_link_spaces_takes_an_injected_resolver_and_reads_nothing_without_a_variable(tmp_path):
    store = _store(tmp_path)
    _ingest_order(store)
    _write(store, _code_kb(TRAVEL, "ts-travel-service"))
    edges, _, _ = _link_spaces(
        store,
        [ORDER, TRAVEL],
        caller_space_id=TRAVEL,
        client_calls=[_placeholder_call()],
        symbol_imports=[],
        value_resolver=ValueResolver(SeamsConfig(values={"ORDER_SERVICE_URL": ORDER_URL})),
    )
    assert [e.to_id for e in edges.edges] == [ORDER_ROUTE]

    reads: list = []
    store.read_configuration = lambda sid: reads.append(sid)  # type: ignore[method-assign]
    _link_spaces(
        store,
        [ORDER, TRAVEL],
        caller_space_id=TRAVEL,
        client_calls=[
            _placeholder_call("{expr}"),
            _placeholder_call("http://ts-order-service/api/v1/orders"),
        ],
        symbol_imports=[],
    )
    assert reads == []


# --- fix round 1 ------------------------------------------------------------------------


def test_a_rebuilt_host_naming_no_sibling_stays_an_unresolved_seam(tmp_path):
    """Ruling 3: a rebuilt host no in-scope space declares is not a pending edge - its
    identity is a value read from somewhere, not a service this hyperspace has."""
    store = _store(tmp_path)
    _ingest_order(store)
    _ingest_infra(store, contracts=_contracts(_travel_contract("http://ts-nobody-service:80")))
    _ingest_travel(store)
    _settle(store)
    (edge,) = _calls(store, TRAVEL)
    assert (edge.to_id, edge.source) == (None, "ast")
    assert edge.match.placeholder == "${ORDER_SERVICE_URL}" and edge.match.service is None
    assert edge.evidence.startswith("unresolved:")
    assert "rebuilt host 'ts-nobody-service' names no sibling" in edge.evidence
    assert "tried: config, infra" in edge.evidence


def test_the_caller_reads_no_infra_kb_and_its_declarations_once(tmp_path):
    """R51: workloads come off the materialized provisioned_by fragment, and the caller's
    declarations `_link_for_space` already read are reused."""
    store = _store(tmp_path)
    _ingest_order(store)
    _ingest_infra(store)
    _ingest_travel(store)
    _reconcile_space(store, INFRA)
    kb_reads: list = []
    declaration_reads: list = []
    read_kb, read_declarations = store.read_knowledge_base, store.read_declarations

    def counting_kb(space_id):
        kb_reads.append(space_id)
        return read_kb(space_id)

    def counting_declarations(space_id):
        declaration_reads.append(space_id)
        return read_declarations(space_id)

    store.read_knowledge_base = counting_kb  # type: ignore[method-assign]
    store.read_declarations = counting_declarations  # type: ignore[method-assign]
    outcome = _link_for_space(store, TRAVEL)
    assert [e.to_id for e in outcome.edges.edges] == [ORDER_ROUTE]
    assert INFRA not in kb_reads
    assert declaration_reads.count(TRAVEL) == 1


def test_a_skipped_provider_is_named_as_skipped():
    resolver = ValueResolver(SeamsConfig(providers=["toml", "ssm"]))
    got = resolve_placeholder_host(_match(), configuration=None, infra=[], resolver=resolver)
    assert got is not None and got.match is None
    assert (  # no provisioning sibling here
        "tried: config, infra (no provisioning sibling), provider:toml, provider:ssm (skipped)"
        in got.evidence
    )


def test_a_credential_bearing_literal_is_refused_and_says_so_without_the_value():
    configuration = _travel_configuration(
        ConfigRow(
            key="ORDER_SERVICE_URL",
            literal="http://svc:hunter22@ts-order-service:12031",
            file=".env",
            line=3,
            format="dotenv",
        )
    )
    got = resolve_placeholder_host(
        _match(), configuration=configuration, infra=[], resolver=_no_provider()
    )
    assert got is not None and got.match is None
    assert "refused as credential-bearing" in got.evidence
    assert "hunter22" not in got.evidence


def test_an_infra_sibling_with_no_contracts_is_named_in_the_chain():
    missing = InfraEnvironment(
        space_id=INFRA, workload_ids=frozenset({TRAVEL_DEPLOYMENT}), contracts=None
    )
    got = resolve_placeholder_host(
        _match(), configuration=None, infra=[missing], resolver=_no_provider()
    )
    assert got is not None and got.match is None
    assert f"infra: no contracts for {INFRA}" in got.evidence


def test_a_second_contract_reaching_the_same_end_merges_its_alternatives():
    first = _env("ORDER_MYSQL_HOST", [RELEASE], alternatives=[["helm_release.tsdb"]])
    second = _env(
        "ORDER_MYSQL_HOST",
        [RELEASE],
        container="b",
        alternatives=[["kubernetes_secret.service_mysql"]],
    )
    notes = _annotations(
        contracts=SpaceEnvContracts(space_id=INFRA, commit_sha="b", rows=[first, second])
    )
    (host,) = notes
    assert host.alternatives == [
        f"{INFRA}::helm_release.tsdb",
        f"{INFRA}::kubernetes_secret.service_mysql",
    ]


# Visible gaps. U12 put the chain a placeholder host's resolution walked into the edge's
# `evidence` text; an agent reading `seams` had to parse prose to learn what was tried.
# U14 stores the chain beside the evidence as a list, once, at link time - the query
# path reads it, never re-derives it - and the overview counts what is still open.

CALLER = f"{TRAVEL}::app.Client.call"
#: The travel caller alone has no infra sibling provisioning it.
NO_SIBLING = "infra (no provisioning sibling)"


def _server(store):
    from lorekeeper.mcp_server.server import LorekeeperMCPServer

    return LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)


def _seams_of(store, component_id=CALLER):
    return asyncio.run(_server(store).get_component(component_id))["seams"]


def test_an_unresolved_seam_carries_the_chain_tried_as_a_field(tmp_path):
    store = _store(tmp_path)
    _ingest_travel(store)
    (edge,) = _calls(store, TRAVEL)
    assert edge.tried == ["config", NO_SIBLING, "provider:toml", "name-heuristic"]
    # The evidence text keeps its meaning: existing fragments and tests read it.
    assert f"tried: config, {NO_SIBLING}, provider:toml" in (edge.evidence or "")
    (seam,) = _seams_of(store)
    assert seam["status"] == "unresolved"
    assert seam["variable"] == "ORDER_SERVICE_URL"
    assert seam["tried"] == ["config", NO_SIBLING, "provider:toml", "name-heuristic"]


def test_the_chain_tried_survives_the_shard_round_trip(tmp_path):
    store = _store(tmp_path)
    _ingest_travel(store)
    raw = (tmp_path / "spaces" / TRAVEL / "cross_repo_edges.json").read_text()
    assert '"tried"' in raw and '"provider:toml"' in raw
    # A reconcile re-links off the shard and stamps the chain afresh, never doubled.
    _reconcile_space(store, TRAVEL)
    (edge,) = _calls(store, TRAVEL)
    assert edge.tried == ["config", NO_SIBLING, "provider:toml", "name-heuristic"]


def test_a_skipped_provider_is_named_in_the_field_as_in_the_text(tmp_path, monkeypatch):
    from lorekeeper import cli

    monkeypatch.setattr(
        cli,
        "_seams_value_resolver",
        lambda: ValueResolver(SeamsConfig(providers=["toml", "ssm"])),
    )
    store = _store(tmp_path)
    _ingest_travel(store)
    (seam,) = _seams_of(store)
    assert seam["tried"] == [
        "config", NO_SIBLING, "provider:toml", "provider:ssm (skipped)", "name-heuristic",
    ]


def test_a_tie_records_the_chain_though_its_evidence_names_only_the_literals(tmp_path):
    store = _store(tmp_path)
    _ingest_order(store)
    _ingest_infra(store)
    configuration = _travel_configuration(
        ConfigRow(
            key="ORDER_SERVICE_URL",
            literal="http://ts-other-service:1",
            raw="http://ts-other-service:1",
            file=".env",
            line=2,
            format="dotenv",
        )
    )
    _ingest_travel(store, configuration=configuration)
    _settle(store)
    (seam,) = _seams_of(store)
    assert seam["status"] == "unresolved" and "tie" in seam["evidence"]
    # A tie no longer ends the chain - the providers may break it (with no
    # value for the variable they answer nothing); the name heuristic never does.
    assert seam["tried"] == ["config", "infra", "provider:toml"]


def test_a_rebuilt_host_with_no_route_shows_pending_not_unresolved(tmp_path):
    """U12's open item (4): the rebuilt-but-pending edge kept the hole as its match, so
    `seams` read it as unresolved while its evidence said `pending:`. The edge's own
    `source: inferred` is what tells them apart - stored, not inferred here."""
    store = _store(tmp_path)
    _write(store, _code_kb(ORDER, "ts-order-service"))  # no such route
    _ingest_infra(store)
    _ingest_travel(store)
    _settle(store)
    (seam,) = _seams_of(store)
    assert seam["status"] == "pending"
    assert seam["evidence"].startswith("pending:")
    assert seam["tried"] == ["config", "infra"]
    assert seam["variable"] == "ORDER_SERVICE_URL"


def test_a_placeholder_never_attempted_says_nothing_was_tried(tmp_path):
    """`{expr}` names no variable, so no resolution ran: an empty chain, never a guess."""
    store = _store(tmp_path)
    _write(store, _code_kb(TRAVEL, "ts-travel-service"))
    outcome = _link_for_space(
        store, TRAVEL, client_calls=[_placeholder_call("{expr}/api/v1/orders")], symbol_imports=[]
    )
    _publish_cross_repo_artifacts(store, outcome.edges, caller_spaces=[TRAVEL])
    (edge,) = _calls(store, TRAVEL)
    assert edge.tried is None
    (seam,) = _seams_of(store)
    assert (seam["status"], seam["variable"], seam["tried"]) == ("unresolved", None, [])


def test_the_overview_counts_unresolved_seams_off_the_spaces_own_shard(tmp_path):
    store = _store(tmp_path)
    _ingest_order(store)
    _ingest_travel(store)
    reads: list = []
    inner = store.read_space_cross_repo_edges

    def counting(space_id):
        reads.append(space_id)
        return inner(space_id)

    store.read_space_cross_repo_edges = counting  # type: ignore[method-assign]
    overview = _overview(store, TRAVEL)
    assert overview["unresolved_seams"] == 1
    assert reads == [TRAVEL]
    # Beside the infra annotations, never instead of them.
    assert overview["connects_to"] == [] and "provisioned_by" in overview
    assert _overview(store, ORDER)["unresolved_seams"] == 0


def test_a_rebuilt_pending_seam_is_not_counted_unresolved(tmp_path):
    store = _store(tmp_path)
    _write(store, _code_kb(ORDER, "ts-order-service"))  # no such route
    _ingest_infra(store)
    _ingest_travel(store)
    _settle(store)
    assert _overview(store, TRAVEL)["unresolved_seams"] == 0


def test_a_space_with_no_shard_has_no_unresolved_seams(tmp_path):
    store = _store(tmp_path)
    _write(store, _code_kb(ORDER, "ts-order-service"))
    assert store.read_space_cross_repo_edges(ORDER) is None
    assert _overview(store, ORDER)["unresolved_seams"] == 0




# U1 persisted a skipped `${...}` service name in the declaration prefix so later work had
# something to resolve, and no tool showed it. The overview names it beside the count.


def test_the_overview_shows_a_skipped_service_name_placeholder(tmp_path):
    store = _store(tmp_path)
    kb = _code_kb(TRAVEL, "ts-travel-service")
    kb.service_name_placeholder = "${SERVICE_NAME}"
    _write(store, kb)
    assert _overview(store, TRAVEL)["service_name_placeholder"] == "${SERVICE_NAME}"


def test_a_literal_service_name_shows_a_null_placeholder(tmp_path):
    store = _store(tmp_path)
    _write(store, _code_kb(ORDER, "ts-order-service"))
    assert _overview(store, ORDER)["service_name_placeholder"] is None


