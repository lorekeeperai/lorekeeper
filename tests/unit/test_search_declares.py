"""Search reads the identities a component declares and the variables it uses.

`search_code("ts-order-service", space_ids=["ts-infra@main"])` used to return nothing
although `kubernetes_deployment.ts_order_service` declares exactly that name: the
component is *named* by its Terraform label, and neither the embedding text nor the
substring haystack read `declares`. The same held for a variable: `ORDER_MYSQL_HOST`
lives in U4's `env_contracts.json` rows, on no component, so nothing found either end of
the contract. These tests pin the fold on both search paths - and that every component
with nothing to fold keeps a byte-identical embedding text, which is what keeps a
re-ingest from re-embedding (and paying for) the whole store.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.summarizer import deterministic_overview
from lorekeeper.mcp_server.server import LorekeeperMCPServer
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import (Component,
    EnvContract,
    EvaluatedOverlay,
    KnowledgeBase,
    ProseProvenance,
    SpaceEnvContracts,
)
from lorekeeper.storage.embeddings import components_to_embed, embedding_text
from lorekeeper.storage.local_storage import LocalStorage

pytestmark = pytest.mark.unit

INFRA = "ts-infra@main"
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "terraform-env"


def _resource(
    label: str,
    declares=None,
    variables=None,
    rtype="kubernetes_deployment",
    space_id: str = INFRA,
) -> Component:
    return Component(
        id=f"{space_id}::{rtype}.{label}",
        type="resource",
        name=label,
        qualified_name=f"{rtype}.{label}",
        file_path="services.tf",
        start_line=1,
        language="terraform",
        space_id=space_id,
        declares=declares,
        variables=variables,
    )


def _function(name: str, space_id: str = "svc@main", **fields) -> Component:
    return Component(
        id=f"{space_id}::mod.{name}",
        type="function",
        name=name,
        qualified_name=f"mod.{name}",
        file_path="mod.py",
        start_line=1,
        language="python",
        space_id=space_id,
        **fields,
    )


def _kb(space_id: str, components) -> KnowledgeBase:
    return KnowledgeBase(
        space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="abc123",
        components=list(components),
    )


# --- embedding text: ruling 1 / 2 -------------------------------------------------


def test_a_component_with_nothing_to_fold_keeps_its_exact_text():
    """Frozen: the text every pre-U13 component was embedded from. A byte here moving
    re-embeds every component of every space on the next ingest."""
    component = _function("handle", signature="def handle(req)", docstring="Handle it.")
    assert embedding_text(component, "body") == (
        "Handle it.\ndef handle(req)\nmod.handle\nfunction in python at mod.py\nbody"
    )
    component.declares = {}
    component.variables = []
    assert embedding_text(component, "body") == (
        "Handle it.\ndef handle(req)\nmod.handle\nfunction in python at mod.py\nbody"
    ), "an empty fold is no fold"


def test_declared_identities_are_one_line_per_kind_after_the_type_line():
    deployment = _resource(
        "ts_order_service",
        declares={"topic": ["b-events", "a-events", "a-events"], "service": ["ts-order-service"]},
    )
    assert embedding_text(deployment) == (
        "kubernetes_deployment.ts_order_service\n"
        "resource in terraform at services.tf\n"
        "declares service: ts-order-service\n"
        "declares topic: a-events, b-events"
    )


def test_a_kind_with_no_values_writes_no_line():
    deployment = _resource("x", declares={"service": [], "topic": ["t"]})
    assert "declares service" not in embedding_text(deployment)
    assert "declares topic: t" in embedding_text(deployment)


def test_variables_follow_the_declares_lines_and_precede_evaluated():
    deployment = _resource(
        "ts_order_service",
        declares={"service": ["ts-order-service"]},
        variables=["ORDER_MYSQL_HOST", "NODE_IP"],
    )
    deployment.evaluated = EvaluatedOverlay(
        values={"replicas": "1"},
        provenance=ProseProvenance(source="tool", commit_sha="abc123"),
    )
    lines = embedding_text(deployment).split("\n")
    assert lines[2:] == [
        "declares service: ts-order-service",
        "uses variables: NODE_IP, ORDER_MYSQL_HOST",
        "evaluated: replicas=1",
    ]


def test_components_to_embed_re_embeds_exactly_the_components_that_gained_a_line():
    """The live upgrade path: the stored KB predates U13, the new build folds. Only the
    declaring / variable-using components are Bedrock calls; everything else holds."""
    prior = _kb(
        INFRA,
        [
            _resource("ts_order_service"),
            _resource("ts_order_service", rtype="kubernetes_service"),
            _resource("plain", rtype="kubernetes_namespace"),
            _resource("ts_user_service"),
        ],
    )
    current = _kb(
        INFRA,
        [
            _resource(
                "ts_order_service",
                declares={"service": ["ts-order-service"]},
                variables=["ORDER_MYSQL_HOST"],
            ),
            _resource(
                "ts_order_service",
                rtype="kubernetes_service",
                declares={"service": ["ts-order-service"]},
            ),
            _resource("plain", rtype="kubernetes_namespace"),
            _resource("ts_user_service", variables=["USER_MYSQL_HOST"]),
        ],
    )
    targets = components_to_embed(current, prior_kb=prior)
    assert [c.id for c in targets] == [
        f"{INFRA}::kubernetes_deployment.ts_order_service",
        f"{INFRA}::kubernetes_service.ts_order_service",
        f"{INFRA}::kubernetes_deployment.ts_user_service",
    ]
    assert components_to_embed(current, prior_kb=current) == []


# --- the field: absent unless set -------------------------------------------------


def test_variables_are_absent_from_a_stored_kb_that_has_none(tmp_path):
    """`exclude_none`: a KB with no variable-using component stores no new byte, and a
    KB written before the field reads back with it None."""
    store = LocalStorage(tmp_path)
    store.write_knowledge_base(_kb("svc@main", [_function("handle")]))
    raw = json.loads((tmp_path / "spaces" / "svc@main" / "knowledge_base.json").read_text())
    assert "variables" not in raw["components"][0]
    assert store.read_knowledge_base("svc@main").components[0].variables is None


# --- the builder: infra side from U4's rows ---------------------------------------


@pytest.fixture(scope="module")
def built_env() -> tuple[KnowledgeBaseBuilder, KnowledgeBase]:
    builder = KnowledgeBaseBuilder("infra@main", "file:///infra", "c" * 40)
    kb = builder.process_repository(FIXTURE, exclude_patterns=[])
    return builder, kb


def _by_id(kb: KnowledgeBase, qualified_name: str) -> Component:
    (component,) = [c for c in kb.components if c.qualified_name == qualified_name]
    return component


def test_a_workload_carries_the_names_of_every_variable_its_contracts_name(built_env):
    builder, kb = built_env
    api = _by_id(kb, "kubernetes_deployment.api")
    assert builder.env_contracts is not None
    expected = sorted(
        {r.variable for r in builder.env_contracts.rows if r.workload_id == api.id and r.variable}
    )
    assert api.variables == expected
    # A denied row's name is a name, and names are what the field holds.
    assert "ORDER_DB_PASSWORD" in api.variables and "PLAIN" in api.variables
    # Rows with no concrete name (`env_from`, `opaque`) contribute nothing.
    assert None not in api.variables


def test_no_value_ever_reaches_the_field(built_env):
    """The field holds the names U4 recorded and never a literal - not even a plain one."""
    builder, kb = built_env
    assert builder.env_contracts is not None
    literals = {r.literal for r in builder.env_contracts.rows if r.literal}
    assert "literal-value" in literals
    for component in kb.components:
        assert not literals & set(component.variables or []), component.id


def test_a_component_no_contract_names_has_no_field(built_env):
    _, kb = built_env
    assert _by_id(kb, "aws_ecs_task_definition.batch").variables is None  # opaque only
    assert all(c.variables is None for c in kb.components if c.type != "resource")


def test_a_workload_variable_is_searchable_in_its_embedding_text(built_env):
    _, kb = built_env
    text = embedding_text(_by_id(kb, "kubernetes_deployment.api"))
    assert "declares service: api" in text
    assert "uses variables: " in text and "ORDER_DB_HOST" in text


def test_the_fold_never_mutates_a_component_another_kb_holds():
    """An incremental build retains the stored KB's component objects, and that stored
    KB is the embedding-diff base. Writing the field onto the shared object would make
    the prior text gain the line too - and the component would never be re-embedded."""
    stored = _resource("api")
    prior = _kb("infra@main", [stored])
    builder = KnowledgeBaseBuilder("infra@main", "file:///infra", "c" * 40)
    builder.components = list(prior.components)
    builder.env_contracts = SpaceEnvContracts(
        space_id="infra@main",
        commit_sha="c" * 40,
        rows=[
            EnvContract(workload_id=stored.id, kind="env", variable="HOST", file="a.tf", line=1),
        ],
    )
    builder._fold_component_variables()
    assert stored.variables is None
    (folded,) = builder.components
    assert folded.variables == ["HOST"]
    assert [c.id for c in components_to_embed(_kb("infra@main", [folded]), prior)] == [stored.id]


def test_a_rerun_after_the_contracts_change_replaces_the_names():
    """Infra names are recomputed in full on every pass: the rows are the whole truth."""
    workload = _resource("api", variables=["GONE"])
    builder = KnowledgeBaseBuilder("infra@main", "file:///infra", "c" * 40)
    builder.components = [workload]
    builder.env_contracts = SpaceEnvContracts(space_id="infra@main", commit_sha="c" * 40)
    builder._fold_component_variables()
    assert builder.components[0].variables is None


# --- the builder: code side from a configuration hole on a client call ------------


def _call(caller: Component, url: str) -> ClientCall:
    return ClientCall(
        space_id=caller.space_id,
        caller_qualified_name=caller.qualified_name,
        method="GET",
        url_pattern=url,
        file_path=caller.file_path,
        line=3,
        client_type="requests",
        caller_component_id=caller.id,
    )


def test_a_call_through_a_configuration_hole_names_its_variable_on_the_caller():
    templated, shell, parameter, anonymous = (
        _function("templated"),
        _function("shell"),
        _function("parameter"),
        _function("anon"),
    )
    builder = KnowledgeBaseBuilder("svc@main", "file:///svc", "c" * 40)
    builder.components = [templated, shell, parameter, anonymous]
    builder.client_calls = [
        _call(templated, "http://${ORDER_SERVICE_URL}/api/v1/orders"),
        _call(templated, "http://${ORDER_SERVICE_URL:localhost}/api/v1/x"),
        _call(shell, "http://$PRICE_HOST/api/v1/price"),
        # `{url}` is the AST resolver's own hole for a binding it could not follow -
        # a method parameter, not configuration; `{expr}` names nothing at all.
        _call(parameter, "{url}/api/v1/contactservice/preserve"),
        _call(anonymous, "{expr}/api/v1/x"),
    ]
    builder.env_contracts = None
    builder._fold_component_variables()
    by_name = {c.name: c.variables for c in builder.components}
    assert by_name == {
        "templated": ["ORDER_SERVICE_URL"],
        "shell": ["PRICE_HOST"],
        "parameter": None,
        "anon": None,
    }


def test_a_retained_code_component_keeps_the_names_its_untouched_calls_gave_it():
    """An incremental run holds only the touched files' calls; a caller in an untouched
    file is carried with its field, which is still true because its file did not move."""
    carried = _function("carried", variables=["ORDER_SERVICE_URL"])
    builder = KnowledgeBaseBuilder("svc@main", "file:///svc", "c" * 40)
    builder.components = [carried]
    builder.client_calls = []
    builder._fold_component_variables()
    assert builder.components[0].variables == ["ORDER_SERVICE_URL"]


# --- the substring haystack: ruling 3 ---------------------------------------------


def _server(components, root: Path) -> LorekeeperMCPServer:
    store = LocalStorage(root)
    by_space: dict[str, list[Component]] = {}
    for component in components:
        by_space.setdefault(component.space_id, []).append(component)
    for space_id, members in by_space.items():
        store.write_knowledge_base(_kb(space_id, members))
    return LorekeeperMCPServer(LorekeeperConfig(s3_kb_bucket=None), storage=store)


def _search(server, query, **kwargs) -> list[dict]:
    return asyncio.run(server.search_components(query, **kwargs))["results"]


def _ranked(components, query, root: Path) -> list[tuple[int, str]]:
    server = _server(components[:1], root)
    return [(rank, qn) for rank, qn, _ in server._substring_search(components, query)]


def test_a_hyphenated_declared_name_finds_the_deployment_and_the_service(tmp_path):
    """The label is `ts_order_service`, the name is
    `ts-order-service`, and only `declares` holds the latter."""
    deployment = _resource("ts_order_service", declares={"service": ["ts-order-service"]})
    service = _resource(
        "ts_order_service", rtype="kubernetes_service", declares={"service": ["ts-order-service"]}
    )
    unrelated = _resource("ts_user_service", declares={"service": ["ts-user-service"]})
    results = _search(
        _server([deployment, service, unrelated], tmp_path), "ts-order-service", space_ids=[INFRA]
    )
    assert [r["id"] for r in results] == [deployment.id, service.id]
    # The infra space is never the service it provisions: the hit is shown as what it
    # is - a Terraform resource in the infra space - not as the code service.
    assert {(r["type"], r["space_id"], r["language"]) for r in results} == {
        ("resource", INFRA, "terraform")
    }


# Five ranks - exact (4) > name (3) > qualified (2) >
# docstring/signature (1) > summary (0); declared identities ride the first two, variables the third.
def test_an_exact_declared_name_ranks_like_an_exact_name_and_a_substring_like_a_name(tmp_path):
    exact = _resource("a", declares={"service": ["ts-order-service"]})
    partial = _resource("b", declares={"service": ["ts-order-service-v2"]})
    named = _resource("ts-order-service-x")
    assert _ranked([partial, named, exact], "ts-order-service", tmp_path) == [
        (4, exact.qualified_name),
        (3, partial.qualified_name),
        (3, named.qualified_name),
    ]
    assert _ranked([exact], "TS-ORDER-SERVICE", tmp_path) == [(4, exact.qualified_name)]


def test_a_variable_name_ranks_with_the_qualified_name(tmp_path):
    workload = _resource("ts_order_service", variables=["ORDER_MYSQL_HOST", "ORDER_MYSQL_PORT"])
    docstring_only = _function("helper", docstring="reads ORDER_MYSQL_HOST", space_id=INFRA)
    assert _ranked([docstring_only, workload], "ORDER_MYSQL_HOST", tmp_path) == [
        (2, workload.qualified_name),
        (1, docstring_only.qualified_name),
    ]
    assert _ranked([workload], "mysql_port", tmp_path) == [(2, workload.qualified_name)]


def test_a_component_with_nothing_to_fold_ranks_as_it_did(tmp_path):
    plain = _function("alpha")
    buried = _function("unrelated", docstring="calls the alpha helper")
    assert _ranked([buried, plain], "alpha", tmp_path) == [(4, "mod.alpha"), (1, "mod.unrelated")]


# --- the overview inventory: ruling 4 ---------------------------------------------


def test_the_inventory_lists_what_a_sampled_component_declares_and_uses():
    deployment = _resource(
        "ts_order_service",
        declares={"service": ["ts-order-service"]},
        variables=["ORDER_MYSQL_HOST"],
    )
    content = deterministic_overview(_kb(INFRA, [deployment])).content
    lines = content.split("\n")
    at = lines.index("  [resource] kubernetes_deployment.ts_order_service (services.tf)")
    assert lines[at + 1 : at + 3] == [
        "      declares service: ts-order-service",
        "      uses variables: ORDER_MYSQL_HOST",
    ]


def test_the_inventory_of_a_space_with_nothing_to_fold_is_unchanged():
    content = deterministic_overview(_kb("svc@main", [_function("alpha")])).content
    assert "declares " not in content and "uses variables" not in content
    assert "  [function] mod.alpha (mod.py)\n```" in content
