"""The environment contracts an infra space hands its workloads.

The fixture (``tests/fixtures/terraform-env/``) holds every form the reader takes -
Kubernetes ``env`` / ``value_from`` / ``env_from`` / ``dynamic "env"`` on a Deployment,
StatefulSet, DaemonSet, CronJob and a ``for_each`` Job; Secret and ConfigMap ``data``;
Helm ``set`` / ``set_sensitive`` / ``values``; an ECS task definition's
``environment`` / ``secrets`` and an opaque one; a Lambda ``environment``; and a child
module - in its own directory, so the counts other tests pin on
``tests/fixtures/terraform`` do not move. It is built through
``KnowledgeBaseBuilder.process_repository``: the extraction stays in the language tier
and the resolution happens in the builder, so the test drives the code ``ingest`` runs.
Every value in it is fixture text; the no-leak assertions check none of the denied
ones reaches the persisted object.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.languages.terraform import TerraformExtractor
from lorekeeper.models.schema import EnvContract, SpaceEnvContracts

pytestmark = pytest.mark.unit

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "terraform-env"
SPACE = "infra@main"
DB_CREDENTIALS = 'kubernetes_secret.db["order"]'


@pytest.fixture(scope="module")
def built() -> tuple[KnowledgeBaseBuilder, SpaceEnvContracts]:
    builder = KnowledgeBaseBuilder(SPACE, "file:///infra", "c" * 40)
    builder.process_repository(FIXTURE, exclude_patterns=[])
    assert builder.env_contracts is not None
    return builder, builder.env_contracts


@pytest.fixture(scope="module")
def contracts(built) -> SpaceEnvContracts:
    return built[1]


def _rows(contracts: SpaceEnvContracts, workload: str, **match) -> list[EnvContract]:
    return [
        r
        for r in contracts.rows
        if r.workload_id == f"{SPACE}::{workload}"
        and all(getattr(r, k) == v for k, v in match.items())
    ]


def _one(contracts: SpaceEnvContracts, workload: str, **match) -> EnvContract:
    rows = _rows(contracts, workload, **match)
    assert len(rows) == 1, rows
    return rows[0]


API = "kubernetes_deployment.api"


# --- extraction: the language tier records bindings as written -------------------


def test_the_extractor_records_bindings_without_resolving_across_files():
    source = (FIXTURE / "workloads.tf").read_bytes()
    result = TerraformExtractor().extract_all("workloads.tf", SPACE, source)
    facts = result.env_facts
    assert facts is not None
    kinds = sorted({b.kind for b in facts.bindings})
    assert kinds == ["dynamic", "env", "env_from", "field"]
    secret_ref = next(
        b for b in facts.bindings if b.kind == "env_from" and b.source_type == "secret"
    )
    # The index-aware chain: the instance key survives, the attribute path does not
    # become an instance.
    assert secret_ref.value.address == "kubernetes_secret.db"
    assert secret_ref.value.instance.value == "order"
    # Nothing from another file is known here: no locals, no sensitive variables.
    assert facts.locals == {} and facts.sensitive == set()


def test_locals_carry_their_value_and_still_emit_their_definition_edges():
    source = (FIXTURE / "locals.tf").read_bytes()
    result = TerraformExtractor().extract_all("locals.tf", SPACE, source)
    assert set(result.env_facts.locals) == {
        "local.db_services",
        "local.app_config_map",
        "local.db_host",
        "local.tracing",
        "local.tracing_env",
    }
    definitions = {(e.from_name, e.to_name) for e in result.edges if e.from_id is None}
    assert ("local.app_config_map", "kubernetes_config_map.app") in definitions
    assert ("local.db_host", "helm_release.db") in definitions


def test_a_sensitive_variable_is_recorded_by_its_qualified_name():
    source = (FIXTURE / "variables.tf").read_bytes()
    result = TerraformExtractor().extract_all("variables.tf", SPACE, source)
    assert result.env_facts.sensitive == {"var.db_password"}


def test_a_non_terraform_file_has_no_env_facts():
    from lorekeeper.ingestion.ast_extractor import ASTExtractor

    result = ASTExtractor("python").extract_all("a.py", SPACE, b"def f():\n    return 1\n")
    assert result.env_facts is None


# --- Kubernetes workloads ----------------------------------------------------------


def test_a_literal_env_is_a_row_with_its_container(contracts):
    row = _one(contracts, API, variable="PLAIN")
    assert (row.kind, row.container, row.literal, row.chain, row.source) == (
        "env",
        "api",
        "literal-value",
        [],
        "ast",
    )
    assert row.file == "workloads.tf" and row.line > 0
    init = _one(contracts, API, variable="MIGRATE_MODE")
    assert (init.container, init.literal) == ("migrate", "up")


def test_a_reference_env_carries_its_chain_and_no_literal(contracts):
    row = _one(contracts, API, variable="LEVEL")
    assert (row.literal, row.chain, row.denied) == (None, ["var.log_level"], False)


def test_field_refs_are_kind_field_with_the_path(contracts):
    node_ip = _one(contracts, API, variable="NODE_IP")
    assert (node_ip.kind, node_ip.source_key, node_ip.literal) == ("field", "status.hostIP", None)
    cpu = _one(contracts, API, variable="CPU_LIMIT")
    assert (cpu.kind, cpu.source_key) == ("field", "limits.cpu")


def test_a_secret_key_ref_follows_into_the_secret_data_entry(contracts):
    row = _one(contracts, API, variable="ORDER_PORT")
    assert row.kind == "env" and row.source_key == "ORDER_DB_PORT"
    assert row.chain == [DB_CREDENTIALS] and row.instance == "order" and row.source == "inferred"
    # R29: a value a Secret holds is never stored, whatever its key is named.
    assert row.denied and row.literal is None


def test_a_config_map_key_ref_reads_the_literal(contracts):
    row = _one(contracts, API, variable="LEVEL_FROM_MAP")
    assert (row.chain, row.source_key, row.literal) == (
        ["kubernetes_config_map.app"],
        "LOG_LEVEL",
        "debug",
    )


def test_a_dynamic_env_over_a_guarded_merge_expands_per_key(contracts):
    rows = {r.variable: r for r in _rows(contracts, API, conditional="local.tracing")}
    assert sorted(rows) == ["SW_BACKEND", "SW_LOG", "SW_NAME"]
    assert rows["SW_BACKEND"].literal == "collector:11800"
    assert rows["SW_NAME"].literal == "api"
    assert {r.source for r in rows.values()} == {"inferred"}


def test_a_dynamic_env_over_an_unreadable_collection_is_one_opaque_row(contracts):
    row = _one(contracts, API, kind="opaque")
    assert (row.variable, row.expression, row.container) == (None, "var.extra_env", "api")


def test_env_from_a_secret_is_kept_and_expanded_per_data_key(contracts):
    source = _one(contracts, API, kind="env_from", chain=[DB_CREDENTIALS])
    assert (source.instance, source.variable) == ("order", None)
    host = _one(contracts, API, variable="ORDER_DB_HOST")
    assert host.chain == [DB_CREDENTIALS, "local.db_host", 'helm_release.db["order"]']
    assert host.alternatives == [[DB_CREDENTIALS, "local.db_host", "helm_release.shared"]]
    assert host.conditional == "var.independent_db"
    assert (host.instance, host.source, host.literal, host.kind) == (
        "order",
        "inferred",
        None,
        "env",
    )
    # R29: every row expanded from a Secret is denied - names and chains kept.
    assert host.denied
    port = _one(contracts, API, variable="ORDER_DB_PORT", kind="env")
    assert (port.denied, port.literal, port.chain) == (True, None, [DB_CREDENTIALS])
    user = _one(contracts, API, variable="ORDER_DB_USER")
    assert (user.chain, user.literal, user.denied) == ([DB_CREDENTIALS, "var.db_user"], None, True)
    password = _one(contracts, API, variable="ORDER_DB_PASSWORD")
    assert password.denied and password.literal is None
    assert password.chain == [DB_CREDENTIALS, "var.db_password"]


def test_env_from_a_config_map_through_a_local_applies_its_prefix(contracts):
    chain = ["local.app_config_map", "kubernetes_config_map.app"]
    _one(contracts, API, kind="env_from", chain=chain)
    expanded = {r.variable: r for r in _rows(contracts, API, kind="env") if r.chain[:2] == chain}
    assert sorted(expanded) == ["APP_API_URL", "APP_CACHE_TOKEN", "APP_FEATURE_X", "APP_LOG_LEVEL"]
    assert expanded["APP_LOG_LEVEL"].literal == "debug"
    assert expanded["APP_FEATURE_X"].chain == chain + ["var.log_level"]
    # A URL carrying userinfo and a token-named key are both denied - names kept.
    assert expanded["APP_API_URL"].denied and expanded["APP_API_URL"].literal is None
    assert expanded["APP_CACHE_TOKEN"].denied


def test_env_from_an_undeclared_config_map_is_kept_and_counted_unresolved(contracts):
    row = _one(contracts, API, kind="env_from", chain=["kubernetes_config_map.chart_made"])
    assert row.variable is None
    assert contracts.unresolved_chains == 1


@pytest.mark.parametrize(
    ("workload", "variable", "literal", "container"),
    [
        ("kubernetes_stateful_set.store", "ROLE", "primary", "store"),
        ("kubernetes_daemon_set_v1.agent", "AGENT_MODE", "node", "agent"),
        ("kubernetes_cron_job_v1.nightly", "SCHEDULE_KIND", "nightly", "job"),
    ],
)
def test_every_workload_kind_is_read(contracts, workload, variable, literal, container):
    row = _one(contracts, workload, variable=variable)
    assert (row.literal, row.container) == (literal, container)


def test_a_for_each_workload_expands_its_templated_env_per_instance(contracts):
    rows = {r.instance: r for r in _rows(contracts, "kubernetes_job.per_service")}
    assert sorted(rows) == ["food-delivery", "order"]
    assert (rows["order"].variable, rows["order"].literal) == ("ORDER_SEED", "seed-order")
    assert rows["food-delivery"].variable == "FOOD_DELIVERY_SEED"
    assert {r.source for r in rows.values()} == {"inferred"}


def test_a_child_module_resolves_inside_its_own_directory(contracts):
    worker = "modules.app.kubernetes_deployment_v1.worker"
    _one(contracts, worker, kind="env_from", chain=["kubernetes_config_map.settings"])
    mode = _one(contracts, worker, variable="MODE")
    assert (mode.literal, mode.chain) == ("child", ["kubernetes_config_map.settings"])


# --- Secret / ConfigMap data ---------------------------------------------------------


def test_secret_data_is_expanded_per_instance_and_every_value_denied(contracts):
    rows = _rows(contracts, "kubernetes_secret.db", kind="data")
    assert len(rows) == 8
    assert all(r.denied and r.literal is None for r in rows)
    host = _one(contracts, "kubernetes_secret.db", variable="FOOD_DELIVERY_DB_HOST")
    assert host.instance == "food-delivery"
    assert host.chain == ["local.db_host", 'helm_release.db["food-delivery"]']


def test_config_map_literals_are_kept_unless_the_rule_denies_them(contracts):
    rows = {r.variable: r for r in _rows(contracts, "kubernetes_config_map.app")}
    assert rows["LOG_LEVEL"].literal == "debug" and not rows["LOG_LEVEL"].denied
    assert rows["API_URL"].denied and rows["CACHE_TOKEN"].denied
    assert rows["FEATURE_X"].chain == ["var.log_level"]


# --- Helm ----------------------------------------------------------------------------


def test_helm_set_rows_are_keyed_set_and_sensitive_ones_denied(contracts):
    shared = "helm_release.shared"
    user = _one(contracts, shared, variable="set:mysql.user")
    assert (user.kind, user.chain, user.conditional) == (
        "set",
        ["var.db_user"],
        "!var.independent_db",
    )
    root = _one(contracts, shared, variable="set:mysql.rootPassword")
    assert root.denied and root.literal is None and root.chain == ["var.db_password"]
    values = _one(contracts, shared, kind="opaque")
    assert values.expression == '[file("${path.module}/values/mysql.yaml")]'


def test_an_unreadable_for_each_keeps_one_row_under_its_guard(contracts):
    database = _one(contracts, "helm_release.db", variable="set:mysql.database")
    assert (database.literal, database.instance, database.conditional) == (
        "ts",
        None,
        "var.independent_db",
    )
    dynamic = _one(contracts, "helm_release.db", kind="opaque")
    assert dynamic.expression == "var.extra_env"


# --- ECS and Lambda -------------------------------------------------------------------


def test_ecs_environment_and_secrets(contracts):
    web = "aws_ecs_task_definition.web"
    port = _one(contracts, web, variable="WEB_PORT")
    assert (port.container, port.literal) == ("web", "8080")
    assert _one(contracts, web, variable="WEB_LEVEL").chain == ["var.log_level"]
    db = _one(contracts, web, variable="WEB_DB_PASSWORD")
    assert db.denied and db.chain == ["aws_ssm_parameter.db_password"]
    # A literal `valueFrom` names where the secret lives: kept in `source_key`, which
    # the name rule and the scrub read - never in `chain`, which holds addresses.
    api = _one(contracts, web, variable="WEB_API_KEY")
    assert api.denied and api.chain == [] and api.source_key == "/web/api"


def test_an_opaque_row_keeps_the_shape_never_an_objects_values(tmp_path: Path):
    (tmp_path / "main.tf").write_text(
        'resource "helm_release" "h" {\n'
        '  values = [yamlencode({ region = "fixture-region", rootPasswd = "fixture-pw" })]\n'
        "}\n"
    )
    builder = KnowledgeBaseBuilder(SPACE, "file:///infra", "e" * 40)
    builder.process_repository(tmp_path, exclude_patterns=[])
    (row,) = builder.env_contracts.rows
    assert (row.kind, row.expression, row.denied) == ("opaque", "[yamlencode({…})]", False)
    dump = builder.env_contracts.model_dump_json()
    assert "fixture-region" not in dump and "fixture-pw" not in dump


def test_a_scrub_cut_locator_is_denied_and_dropped(tmp_path: Path):
    (tmp_path / "main.tf").write_text(
        'resource "aws_ecs_task_definition" "t" {\n'
        '  container_definitions = jsonencode([{ name = "c", secrets = [\n'
        '    { name = "DSN", valueFrom = "https://u:fixture-pw@vault.internal/x" }] }])\n'
        "}\n"
    )
    builder = KnowledgeBaseBuilder(SPACE, "file:///infra", "e" * 40)
    builder.process_repository(tmp_path, exclude_patterns=[])
    (row,) = builder.env_contracts.rows
    assert row.denied and row.source_key is None and row.chain == []
    assert "fixture-pw" not in builder.env_contracts.model_dump_json()


def test_an_empty_value_from_yields_no_row(tmp_path: Path):
    (tmp_path / "main.tf").write_text(
        'resource "kubernetes_deployment" "d" {\n  spec {\n    template {\n      spec {\n'
        '        container {\n          name = "c"\n'
        '          env {\n            name = "EMPTY"\n            value_from {}\n          }\n'
        '          env {\n            name = "KEPT"\n            value = "x"\n          }\n'
        "        }\n      }\n    }\n  }\n}\n"
    )
    builder = KnowledgeBaseBuilder(SPACE, "file:///infra", "e" * 40)
    builder.process_repository(tmp_path, exclude_patterns=[])
    assert [r.variable for r in builder.env_contracts.rows] == ["KEPT"]


@pytest.mark.parametrize(
    "source",
    [
        'secret_key_ref {\n              name = "s"\n              key = "k"\n            }',
        'config_map_key_ref {\n              name = "m"\n              key = "k"\n            }',
        'field_ref {\n              field_path = "status.hostIP"\n            }',
    ],
)
def test_a_nameless_env_with_a_value_source_yields_no_row(tmp_path: Path, source: str):
    """No `name`: the row would carry neither a variable nor a pattern - nothing to join."""
    (tmp_path / "main.tf").write_text(
        'resource "kubernetes_deployment" "d" {\n  spec {\n    template {\n      spec {\n'
        '        container {\n          name = "c"\n'
        "          env {\n            value_from {\n            " + source + "\n"
        "            }\n          }\n"
        '          env {\n            name = "KEPT"\n            value = "x"\n          }\n'
        "        }\n      }\n    }\n  }\n}\n"
    )
    builder = KnowledgeBaseBuilder(SPACE, "file:///infra", "e" * 40)
    builder.process_repository(tmp_path, exclude_patterns=[])
    assert [r.variable for r in builder.env_contracts.rows] == ["KEPT"]




def test_a_symbolic_index_into_a_gated_secret_invents_nothing(tmp_path: Path):
    """Fix round 1: `[each.key]` on a Deployment whose own for_each is a variable never
    folds, so no instance, no variable and no literal may be made out of its text."""
    (tmp_path / "main.tf").write_text(
        'variable "svcs" {\n  type = set(string)\n}\n'
        'resource "kubernetes_secret" "s" {\n'
        "  for_each = var.svcs\n"
        '  data = { "${upper(each.key)}_PORT" = "1", PLAIN = each.key }\n'
        "}\n"
        'resource "kubernetes_deployment" "d" {\n  for_each = var.svcs\n'
        "  spec {\n    template {\n      spec {\n"
        '        container {\n          name = "c"\n'
        "          env_from {\n            secret_ref {\n"
        "              name = kubernetes_secret.s[each.key].metadata[0].name\n"
        "            }\n          }\n"
        "        }\n      }\n    }\n  }\n}\n"
    )
    builder = KnowledgeBaseBuilder(SPACE, "file:///infra", "e" * 40)
    builder.process_repository(tmp_path, exclude_patterns=[])
    deployment = _rows(builder.env_contracts, "kubernetes_deployment.d")
    # Only the source row: no expansion without a key the source gives.
    assert [(r.kind, r.instance, r.chain) for r in deployment] == [
        ("env_from", None, ["kubernetes_secret.s[each.key]"])
    ]
    dump = builder.env_contracts.model_dump_json()
    assert "EACH.KEY" not in dump and '"instance":"each.key"' not in dump
    secret = _rows(builder.env_contracts, "kubernetes_secret.s")
    assert sorted((r.variable or "", r.pattern or "") for r in secret) == [
        ("", "*_PORT"),
        ("PLAIN", ""),
    ]
    assert all(r.literal is None and r.instance is None for r in secret)


def test_a_literal_index_into_an_unreadable_for_each_binds_no_key(tmp_path: Path):
    """The key names the instance, but `each.value` is not knowable for a map: the
    expansion keeps its templates as patterns rather than folding half a binding."""
    (tmp_path / "main.tf").write_text(
        'variable "svcs" {\n  type = map(string)\n}\n'
        'resource "kubernetes_config_map" "c" {\n  for_each = var.svcs\n'
        '  data = { "${upper(each.key)}_HOST" = each.value }\n}\n'
        'resource "aws_lambda_function" "unused" {}\n'
        'resource "kubernetes_deployment" "d" {\n'
        "  spec {\n    template {\n      spec {\n"
        '        container {\n          name = "c"\n'
        "          env_from {\n            config_map_ref {\n"
        '              name = kubernetes_config_map.c["order"].metadata[0].name\n'
        "            }\n          }\n"
        "        }\n      }\n    }\n  }\n}\n"
    )
    builder = KnowledgeBaseBuilder(SPACE, "file:///infra", "e" * 40)
    builder.process_repository(tmp_path, exclude_patterns=[])
    (expanded,) = _rows(builder.env_contracts, "kubernetes_deployment.d", kind="env")
    assert (expanded.variable, expanded.pattern, expanded.literal, expanded.instance) == (
        None,
        "*_HOST",
        None,
        "order",
    )


def test_a_raising_reader_is_counted_and_the_components_kept(tmp_path: Path, monkeypatch):
    from lorekeeper.ingestion.languages import terraform

    def boom(*args, **kwargs):
        raise RuntimeError("reader bug")

    monkeypatch.setattr(terraform, "env_bindings_of", boom)
    (tmp_path / "main.tf").write_text(
        'resource "aws_lambda_function" "f" {\n  function_name = "f"\n}\n'
    )
    builder = KnowledgeBaseBuilder(SPACE, "file:///infra", "e" * 40)
    kb = builder.process_repository(tmp_path, exclude_patterns=[])
    assert any(c.qualified_name == "aws_lambda_function.f" for c in kb.components)
    assert builder.env_contracts.read_failures == 1 and builder.env_contracts.rows == []


def test_a_raising_resolver_is_counted_and_never_fails_the_build(tmp_path: Path, monkeypatch):
    from lorekeeper.ingestion import env_contracts

    def boom(*args, **kwargs):
        raise RuntimeError("resolver bug")

    monkeypatch.setattr(env_contracts, "resolve_env_contracts", boom)
    (tmp_path / "main.tf").write_text('resource "aws_lambda_function" "f" {}\n')
    builder = KnowledgeBaseBuilder(SPACE, "file:///infra", "e" * 40)
    kb = builder.process_repository(tmp_path, exclude_patterns=[])
    assert kb.components and builder.env_contracts.read_failures == 1


def test_an_ecs_definition_read_from_a_file_is_opaque(contracts):
    row = _one(contracts, "aws_ecs_task_definition.batch")
    assert (row.kind, row.expression) == ("opaque", 'file("${path.module}/batch.json")')


def test_lambda_environment_variables(contracts):
    handler = "aws_lambda_function.handler"
    assert _one(contracts, handler, variable="TABLE_NAME").literal == "orders"
    assert _one(contracts, handler, variable="STAGE").chain == ["var.log_level"]
    # Denied by the chain ending in a `sensitive = true` variable, not by its name.
    passed = _one(contracts, handler, variable="DB_PASS")
    assert passed.denied and passed.container is None


# --- the object as a whole ----------------------------------------------------------


def test_no_denied_fixture_value_reaches_the_persisted_object(contracts):
    text = contracts.model_dump_json()
    assert "fixture-not-a-secret" not in text
    assert "fixture-user" not in text


def test_rows_are_sorted_and_two_builds_are_byte_identical(contracts):
    keys = [
        (r.workload_id, r.container or "", r.kind, r.variable or r.pattern or "", r.instance or "")
        for r in contracts.rows
    ]
    assert keys == sorted(keys)
    again = KnowledgeBaseBuilder(SPACE, "file:///infra", "c" * 40)
    again.process_repository(FIXTURE, exclude_patterns=[])
    assert again.env_contracts.model_dump_json() == contracts.model_dump_json()
    assert (contracts.space_id, contracts.commit_sha) == (SPACE, "c" * 40)


def test_a_code_only_space_has_an_empty_object(tmp_path: Path):
    (tmp_path / "a.py").write_text("def f():\n    return 1\n")
    builder = KnowledgeBaseBuilder("svc@main", "file:///svc", "d" * 40)
    builder.process_repository(tmp_path, exclude_patterns=[])
    assert builder.env_contracts == SpaceEnvContracts(space_id="svc@main", commit_sha="d" * 40)


def test_an_incremental_build_resolves_over_every_file_not_just_the_diff(tmp_path: Path):
    """The diff names one file; the chains it starts run through three others."""
    import shutil

    from lorekeeper.ingestion.connectors.base import ChangedFile

    repo = tmp_path / "repo"
    shutil.copytree(FIXTURE, repo)
    first = KnowledgeBaseBuilder(SPACE, "file:///infra", "a" * 40)
    kb = first.process_repository(repo, exclude_patterns=[])

    workloads = repo / "workloads.tf"
    workloads.write_text(workloads.read_text().replace('"literal-value"', '"changed-value"'))
    again = KnowledgeBaseBuilder(SPACE, "file:///infra", "b" * 40)
    again.process_incremental(repo, kb, [ChangedFile("workloads.tf", "modified")], [])
    full = KnowledgeBaseBuilder(SPACE, "file:///infra", "b" * 40)
    full.process_repository(repo, exclude_patterns=[])

    assert again.env_contracts == full.env_contracts
    assert _one(again.env_contracts, API, variable="PLAIN").literal == "changed-value"
    host = _one(again.env_contracts, API, variable="ORDER_DB_HOST")
    assert host.chain == [DB_CREDENTIALS, "local.db_host", 'helm_release.db["order"]']


def _lambda(tmp_path: Path, variables: str, extra: str = "") -> SpaceEnvContracts:
    (tmp_path / "main.tf").write_text(
        extra + 'resource "aws_lambda_function" "f" {\n  environment {\n'
        f"    variables = {{ {variables} }}\n  }}\n}}\n"
    )
    builder = KnowledgeBaseBuilder(SPACE, "file:///infra", "e" * 40)
    builder.process_repository(tmp_path, exclude_patterns=[])
    return builder.env_contracts


def test_a_conditional_between_two_literals_is_never_picked(tmp_path: Path):
    (row,) = _lambda(tmp_path, 'MODE = var.blue ? "blue" : "green"').rows
    assert (row.literal, row.conditional) == (None, "var.blue")


def test_a_self_referencing_local_stops_at_the_bound(tmp_path: Path):
    contracts = _lambda(
        tmp_path, "LOOP = local.a", extra="locals {\n  a = local.b\n  b = local.a\n}\n"
    )
    (row,) = contracts.rows
    assert row.chain[:2] == ["local.a", "local.b"] and row.literal is None
