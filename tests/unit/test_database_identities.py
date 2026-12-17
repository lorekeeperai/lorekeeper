"""The databases an infra space provisions, as `declares["database"]`.

Three ways a repository says it provisions a database, each read off the literal it
wrote and nothing else:

- **the table** - a managed database type's identifier attribute
  (`aws_db_instance.identifier`, `aws_rds_cluster.cluster_identifier`, ...);
- **the chart rule** - a `helm_release` whose `chart` ends in a database chart's name
  (`${path.module}/charts/mysql` -> `mysql`, R35) declares its literal `name` as a
  database *in addition to* the `service` every release already declares: one name,
  two kinds, so `provisions` (and `infra.provisioned_*`) never moves;
- **the Service rule** - a Kubernetes Service whose literal name says it fronts a
  database (`-mysql`, `-db`, ...) or which exposes a database port.

A plan's evaluated names fold in through the same helper, for EVERY instance of a
`for_each` declaration (R34) - the 27 per-service MySQL releases of `ts-infra` are 27
database names, not the first one. `databases_provisioned` is the space-level union,
in the declaration prefix; it is never summed with the code side's `databases`.
"""

from __future__ import annotations

from pathlib import Path

from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.ingestion.languages.terraform import (
    DATABASE_RESOURCE_TYPES,
    DECLARED_IDENTITIES,
    declared_identities_of,
)
from lorekeeper.ingestion.plan_overlay import apply_plan_overlay, load_plan
from lorekeeper.models.schema import KnowledgeBase, SpaceDeclarations
from lorekeeper.storage.s3_storage import declarations_from_prefix

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "terraform-databases"
INFRA = "infra@main"
SHA = "b" * 40

#: What source alone declares as a database, across both syntaxes.
SOURCE_DATABASES = [
    "analytics",
    "analytics-1",
    "billing-sql",
    "cache",
    "json-cache",
    "json-orders",
    "json-pg",
    "ledger",
    "ledger-pg",
    "orders-db",
    "orders-mysql",
    "search",
    "sessions",
    "tsdb",
]


def _infra() -> KnowledgeBase:
    return KnowledgeBaseBuilder(INFRA, "https://github.com/acme/infra.git", SHA).process_repository(
        FIXTURES, exclude_patterns=[]
    )


def _declares(kb: KnowledgeBase) -> dict[str, dict[str, list[str]]]:
    return {c.qualified_name: dict(c.declares or {}) for c in kb.components if c.declares}


# --- the table ---------------------------------------------------------------------------


def test_the_database_table_is_folded_into_the_declared_identities():
    assert DATABASE_RESOURCE_TYPES["aws_db_instance"] == "identifier"
    assert DATABASE_RESOURCE_TYPES["aws_rds_cluster"] == "cluster_identifier"
    assert DATABASE_RESOURCE_TYPES["aws_elasticache_cluster"] == "cluster_id"
    assert DATABASE_RESOURCE_TYPES["mongodbatlas_cluster"] == "name"
    assert len(DATABASE_RESOURCE_TYPES) == 13
    for rtype, attribute in DATABASE_RESOURCE_TYPES.items():
        assert DECLARED_IDENTITIES[rtype] == ("database", attribute)
    # The shape U5 reads at run time is unchanged: one (kind, attribute) per type.
    assert DECLARED_IDENTITIES["helm_release"] == ("service", "name")


def test_a_managed_database_declares_its_literal_identifier():
    declares = _declares(_infra())
    assert declares["aws_db_instance.orders"] == {"database": ["orders-db"]}
    assert declares["aws_rds_cluster.analytics"] == {"database": ["analytics"]}
    assert declares["aws_rds_cluster_instance.analytics_1"] == {"database": ["analytics-1"]}
    assert declares["aws_elasticache_replication_group.sessions"] == {"database": ["sessions"]}
    assert declares["google_sql_database_instance.billing"] == {"database": ["billing-sql"]}
    assert declares["azurerm_postgresql_flexible_server.ledger"] == {"database": ["ledger-pg"]}
    # An interpolated identifier is evaluated, not declared.
    assert "aws_db_instance.interpolated" not in declares


# --- the chart rule ----------------------------------------------------------------------


def test_a_database_chart_release_declares_its_name_as_both_kinds():
    declares = _declares(_infra())
    # `${path.module}/charts/mysql`: the text after the final `/` is literal (R35).
    assert declares["helm_release.tsdb"] == {"service": ["tsdb"], "database": ["tsdb"]}
    # `repository` + a bare chart name, and an OCI reference.
    assert declares["helm_release.cache"] == {"service": ["cache"], "database": ["cache"]}
    assert declares["helm_release.search"] == {"service": ["search"], "database": ["search"]}


def test_a_broker_chart_or_an_expression_chart_declares_no_database():
    declares = _declares(_infra())
    assert declares["helm_release.queue"] == {"service": ["queue"]}  # rabbitmq: a service only
    assert declares["helm_release.whole"] == {"service": ["whole"]}  # chart = var.chart
    # A database chart whose name is `ts-${each.key}` declares nothing until a plan.
    assert "helm_release.service_mysql" not in declares


def test_the_chart_rule_reads_only_the_final_path_segment():
    assert declared_identities_of("helm_release", {"name": "a", "chart": "bitnami/MySQL"}) == {
        "service": ["a"],
        "database": ["a"],
    }
    for chart in ("${var.chart}", "charts/${var.db}", "${var.prefix}mysql", "mysql-operator"):
        assert declared_identities_of("helm_release", {"name": "a", "chart": chart}) == {
            "service": ["a"]
        }, chart


# --- the Service rule --------------------------------------------------------------------


def test_a_service_fronting_a_database_declares_it_by_name_or_port():
    declares = _declares(_infra())
    assert declares["kubernetes_service.orders_mysql"] == {
        "service": ["orders-mysql"],
        "database": ["orders-mysql"],
    }
    # `_v1` is no SERVICE_RESOURCE_TYPES entry, so it is a database only - by its port.
    assert declares["kubernetes_service_v1.ledger"] == {"database": ["ledger"]}
    assert declares["kubernetes_service.web"] == {"service": ["web-service"]}
    # A templated name declares nothing, whatever its port.
    assert "kubernetes_service.pay_mysql" not in declares


# --- the JSON syntax (TD20 parity) --------------------------------------------------------


def test_the_json_twin_declares_databases_by_the_same_rules():
    result = get_extractor("terraform-json").extract_all(
        "extra.tf.json", INFRA, (FIXTURES / "extra.tf.json").read_bytes()
    )
    declares = {c.qualified_name: c.declares for c in result.components if c.declares}
    assert declares["aws_db_instance.json_orders"] == {"database": ["json-orders"]}
    assert declares["helm_release.json_pg"] == {"service": ["json-pg"], "database": ["json-pg"]}
    assert declares["kubernetes_service.json_redis"] == {
        "service": ["json-cache"],
        "database": ["json-cache"],
    }
    # `json-${var.env}` is a template: no database. (The `service` the JSON reader
    # already records for it is that reader's behaviour, not this rule's.)
    assert "database" not in (declares.get("helm_release.json_templated") or {})


# --- the space level ---------------------------------------------------------------------


def test_the_space_lists_its_databases_in_the_prefix_apart_from_its_services():
    kb = _infra()
    assert kb.databases_provisioned == SOURCE_DATABASES
    # One name, two kinds: a Helm database release is still exactly one provisioned name.
    assert "tsdb" in kb.provisions and kb.provisions.count("tsdb") == 1
    assert "ledger" not in kb.provisions  # kubernetes_service_v1 provisions no service
    declared = declarations_from_prefix(INFRA, kb.model_dump_json(exclude_none=True)[:4096])
    assert declared is not None
    assert declared.databases_provisioned == kb.databases_provisioned
    assert SpaceDeclarations.of(kb).databases_provisioned == kb.databases_provisioned


def test_a_code_space_and_an_old_object_provision_no_database():
    old = KnowledgeBase(space_id="svc@main", repo_url="r", commit_sha=SHA).model_dump_json()
    assert '"databases_provisioned":[]' in old
    stripped = old.replace('"databases_provisioned":[],', "")
    declared = declarations_from_prefix("svc@main", stripped)
    assert declared is not None and declared.databases_provisioned == []


# --- the plan (R34) ----------------------------------------------------------------------


def test_every_planned_instance_declares_its_database():
    kb = _infra()
    stats = apply_plan_overlay(kb, load_plan(FIXTURES / "plan.json"), plan_root="", commit_sha=SHA)
    declares = _declares(kb)
    mysql = declares["helm_release.service_mysql"]
    # Every instance, not `rows[0]`: the evaluated overlay declared only `ts-order` here.
    assert mysql == {"service": ["ts-order", "ts-travel"], "database": ["ts-order", "ts-travel"]}
    component = next(c for c in kb.components if c.qualified_name == "helm_release.service_mysql")
    assert component.evaluated is not None
    assert component.evaluated.declared_identities == ["ts-order", "ts-travel"]
    assert component.evaluated.instances == ["order", "travel"]
    # A source literal the plan repeats is not declared twice.
    assert declares["helm_release.tsdb"] == {"service": ["tsdb"], "database": ["tsdb"]}
    assert declares["aws_db_instance.interpolated"] == {"database": ["prod-orders"]}
    assert declares["kubernetes_service.pay_mysql"] == {
        "service": ["ts-prod-mysql"],
        "database": ["ts-prod-mysql"],
    }
    assert {"ts-order", "ts-travel", "tsdb"} <= set(kb.databases_provisioned)
    assert kb.databases_provisioned == sorted(
        SOURCE_DATABASES + ["prod-orders", "ts-order", "ts-prod-mysql", "ts-travel"]
    )
    assert {"ts-order", "ts-travel", "ts-prod-mysql"} <= set(kb.provisions)
    # 2 + 2 instance names, 1 identifier, 2 for the Service: the repeated tsdb adds none.
    assert stats.declared == 7


# --- never raise (fix round 1) -----------------------------------------------------------


def test_a_non_ascii_digit_port_is_no_port_and_never_raises():
    """`"³".isdigit()` is True and `int("³")` raises: extraction and the overlay read
    such a value as no port, never as a lost file."""
    values = {"metadata": [{"name": "odd"}], "spec": [{"port": [{"port": "³"}]}]}
    assert declared_identities_of("kubernetes_service", values) == {"service": ["odd"]}
    hcl = get_extractor("terraform").extract_all(
        "odd.tf",
        INFRA,
        'resource "kubernetes_service" "odd" {\n  metadata {\n    name = "odd"\n  }\n'
        '  spec {\n    port {\n      port = "³"\n    }\n  }\n}\n'.encode(),
    )
    assert [c.declares for c in hcl.components if c.declares] == [{"service": ["odd"]}]
    js = get_extractor("terraform-json").extract_all(
        "odd.tf.json",
        INFRA,
        '{"resource": {"kubernetes_service": {"odd": {"metadata": [{"name": "odd"}],'
        ' "spec": [{"port": [{"port": "³"}]}]}}}}'.encode(),
    )
    assert [c.declares for c in js.components if c.declares] == [{"service": ["odd"]}]
