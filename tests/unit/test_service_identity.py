"""Space addressing, and resolving a service's network name from declared evidence.

A repo directory name is not a DNS name. These pin the two halves kept separate:
the space ID (an address, carrying the branch) and the service name (a declared
fact, read from configuration in a fixed order of authority).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lorekeeper.ingestion.service_identity import (EVIDENCE_ORDER,
    branch_of,
    repo_name_of,
    resolve_service_name,
    space_id_for,
)


# --- space addressing ------------------------------------------------------


@pytest.mark.parametrize('source,branch', [
    ('payment', 'main'),
    ('train-ticket', 'master'),
    ('ts-config', 'release-2'),
])
def test_a_space_id_round_trips_into_source_and_branch(source, branch):
    space_id = space_id_for(source, branch)
    assert repo_name_of(space_id) == source
    assert branch_of(space_id) == branch


def test_an_unqualified_space_id_is_its_own_source_and_names_no_branch():
    """Operator-named spaces predate the branch in the address and still resolve."""
    assert repo_name_of('payment') == 'payment'
    assert branch_of('payment') is None


def test_the_source_half_stops_at_the_first_separator():
    """Same convention as the first-``::`` split in a component ID.

    A branch containing '@' therefore stays wholly in the branch half rather than
    truncating the source name, which is the half that addresses storage.
    """
    assert repo_name_of('payment@release@2') == 'payment'
    assert branch_of('payment@release@2') == 'release@2'


# --- service name evidence -------------------------------------------------


def _repo(tmp_path: Path, files: dict) -> Path:
    for relative, content in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return tmp_path


SPRING_YAML = """\
server:
  port: 12031  # HTTP (Tomcat) port

spring:
  cloud:
    nacos:
      discovery:
        server-addr: ${NACOS_ADDRS:127.0.0.1:8848}
  application:
    name: orders
  datasource:
    password: Abcd1234#
"""


def test_spring_application_name_is_read_through_its_nesting(tmp_path: Path):
    """The name sits three levels down, past a sibling with a colon in its value."""
    repo = _repo(tmp_path, {'src/main/resources/application.yml': SPRING_YAML})

    identity = resolve_service_name(repo, fallback='ignored')

    assert (identity.name, identity.evidence) == ('orders', 'spring')


def test_spring_properties_are_read_too(tmp_path: Path):
    repo = _repo(tmp_path, {
        'src/main/resources/application.properties': ('server.port=8080\nspring.application.name=orders\n'
        ),
    })

    assert resolve_service_name(repo, fallback='ignored').name == 'orders'


def test_a_kubernetes_service_outranks_a_deployment(tmp_path: Path):
    """A Service's name *is* the in-cluster DNS name; a Deployment's need not be."""
    repo = _repo(tmp_path, {
        'deploy/manifest.yaml': (
            'apiVersion: apps/v1\n'
            'kind: Deployment\n'
            'metadata:\n'
            '  name: orders-deploy\n'
            '---\n'
            'apiVersion: v1\n'
            'kind: Service\n'
            'metadata:\n'
            '  name: orders\n'
        ),
    })

    identity = resolve_service_name(repo, fallback='ignored')

    assert (identity.name, identity.evidence) == ('orders', 'kubernetes')


def test_a_sole_compose_service_key_names_the_repo(tmp_path: Path):
    repo = _repo(tmp_path, {
        'docker-compose.yml': 'version: "3"\nservices:\n  orders:\n    build: .\n',
    })

    identity = resolve_service_name(repo, fallback='ignored')

    assert (identity.name, identity.evidence) == ('orders', 'compose')


def test_several_compose_services_name_the_one_built_from_this_repo(tmp_path: Path):
    """With no build context to single one out there is no evidence, only a guess."""
    ambiguous = 'services:\n  orders:\n    image: acme/orders\n  redis:\n    image: redis\n'
    assert resolve_service_name(_repo(tmp_path / 'a', {'docker-compose.yml': ambiguous}),
        fallback='fallback',
    ).evidence == 'repo-name'

    resolved = 'services:\n  orders:\n    build:\n      context: .\n  redis:\n    image: redis\n'
    assert resolve_service_name(_repo(tmp_path / 'b', {'docker-compose.yml': resolved}),
        fallback='fallback',
    ).name == 'orders'


def test_helm_values_supply_a_release_name(tmp_path: Path):
    repo = _repo(tmp_path, {'chart/values.yaml': 'replicaCount: 2\nfullnameOverride: orders\n'})

    identity = resolve_service_name(repo, fallback='ignored')

    assert (identity.name, identity.evidence) == ('orders', 'helm')


def test_a_dockerfile_declares_a_name_only_through_its_image_title(tmp_path: Path):
    """``FROM`` names the *base* image, which is not this service's identity."""
    base_only = _repo(tmp_path / 'a', {'Dockerfile': 'FROM python:3\nEXPOSE 17001\n'})
    unnamed = resolve_service_name(base_only, fallback='ts-avatar-service')
    assert (unnamed.name, unnamed.evidence) == ('ts-avatar-service', 'repo-name')

    labelled = _repo(tmp_path / 'b', {
        'Dockerfile': 'FROM python:3\nLABEL org.opencontainers.image.title="orders"\n',
    })
    identity = resolve_service_name(labelled, fallback='ignored')
    assert (identity.name, identity.evidence) == ('orders', 'dockerfile')


def test_evidence_is_taken_in_order_of_authority(tmp_path: Path):
    """All five kinds present: the most authoritative wins, and only it is used."""
    repo = _repo(tmp_path, {
        'src/main/resources/application.yml': SPRING_YAML,
        'deploy/svc.yaml': 'kind: Service\nmetadata:\n  name: from-k8s\n',
        'docker-compose.yml': 'services:\n  from-compose:\n    build: .\n',
        'values.yaml': 'fullnameOverride: from-helm\n',
        'Dockerfile': 'LABEL org.opencontainers.image.title="from-docker"\n',
    })

    assert resolve_service_name(repo, fallback='from-repo').name == 'orders'
    assert EVIDENCE_ORDER[0] == 'spring'
    assert EVIDENCE_ORDER[-1] == 'repo-name'


def test_nothing_declared_falls_back_to_the_repo_name(tmp_path: Path):
    repo = _repo(tmp_path, {'app.py': "print('hi')\n"})

    identity = resolve_service_name(repo, fallback='ts-voucher-service')

    assert (identity.name, identity.evidence) == ('ts-voucher-service', 'repo-name')


def test_an_unexpanded_placeholder_is_not_a_name(tmp_path: Path):
    """``name: ${SERVICE_NAME}`` says where the name comes from, not what it is."""
    repo = _repo(tmp_path, {
        'src/main/resources/application.yml': 'spring:\n  application:\n    name: ${SVC_NAME}\n',
    })

    assert resolve_service_name(repo, fallback='orders').evidence == 'repo-name'


def test_a_skipped_placeholder_name_is_kept_as_the_hole_it_is(tmp_path: Path):
    """Still not *the name* - the ladder falls through to the fallback - but
    no longer forgotten: the hole is the seam a later unit resolves through."""
    repo = _repo(tmp_path, {
        'src/main/resources/application.yml': 'spring:\n  application:\n    name: ${SVC_NAME}\n',
    })

    identity = resolve_service_name(repo, fallback='orders')

    assert (identity.name, identity.evidence) == ('orders', 'repo-name')
    assert identity.placeholder == '${SVC_NAME}'


def test_the_ladder_keeps_the_first_skipped_hole_and_still_returns_the_next_rung(tmp_path: Path):
    """The hole is recorded *while* continuing down the ladder, not instead of it."""
    repo = _repo(tmp_path, {
        'src/main/resources/application.yml': 'spring:\n  application:\n    name: ${SVC_NAME}\n',
        'docker-compose.yml': 'services:\n  ${COMPOSE_NAME}:\n    build: .\n',
        'Dockerfile': 'FROM x\nLABEL org.opencontainers.image.title="ts-orders"\n',
    })

    identity = resolve_service_name(repo, fallback='ignored')

    assert (identity.name, identity.evidence) == ('ts-orders', 'dockerfile')
    assert identity.placeholder == '${SVC_NAME}'


def test_a_literal_name_carries_no_placeholder(tmp_path: Path):
    repo = _repo(tmp_path, {
        'src/main/resources/application.yml': 'spring:\n  application:\n    name: orders\n',
    })

    assert resolve_service_name(repo, fallback='x').placeholder is None


def test_an_excluded_build_output_is_not_read_as_a_declaration(tmp_path: Path):
    """``target/classes/application.yml`` is a stale copy of a source file."""
    repo = _repo(tmp_path, {
        'target/classes/application.yml': 'spring:\n  application:\n    name: stale\n',
    })

    assert resolve_service_name(repo,
        fallback='orders',
        exclude_patterns=('target',),
    ).evidence == 'repo-name'
    assert resolve_service_name(repo, fallback='orders').name == 'stale'


# --- the rungs the other ecosystems declare a name through ------------------


def test_the_ladder_runs_declared_first_and_repository_name_last():
    """A deployment-facing name beats a package name, which beats an image title."""
    assert EVIDENCE_ORDER == (
        'spring', 'kubernetes', 'compose', 'helm', 'chart', 'ktor',
        'package-json', 'pyproject', 'composer', 'dockerfile', 'repo-name',
    )


def test_a_helm_chart_names_the_service_when_its_values_do_not(tmp_path: Path):
    repo = _repo(tmp_path, {
        'chart/Chart.yaml': 'apiVersion: v2\nname: orders\nversion: 0.1.0\n',
        'chart/values.yaml': 'replicaCount: 2\n',
    })

    identity = resolve_service_name(repo, fallback='ignored')

    assert (identity.name, identity.evidence) == ('orders', 'chart')


def test_a_values_override_outranks_the_chart_name(tmp_path: Path):
    """``fullnameOverride`` is what the release is actually deployed as."""
    repo = _repo(tmp_path, {
        'chart/Chart.yaml': 'apiVersion: v2\nname: orders-chart\n',
        'chart/values.yaml': 'fullnameOverride: orders\n',
    })

    assert resolve_service_name(repo, fallback='ignored').evidence == 'helm'


@pytest.mark.parametrize('conf', [
    (
        'ktor {\n  deployment {\n    port = 8080\n  }\n  application {\n'
        '    id = "orders"\n    modules = [ com.acme.ApplicationKt.module ]\n  }\n}\n'
    ),
    'ktor.application.id = orders\n',
    'ktor {\n  application.id: "orders"\n}\n',
])
def test_a_ktor_application_id_is_read_dotted_or_nested_quoted_or_bare(
    tmp_path: Path, conf
):
    repo = _repo(tmp_path, {'src/main/resources/application.conf': conf})

    identity = resolve_service_name(repo, fallback='ignored')

    assert (identity.name, identity.evidence) == ('orders', 'ktor')


def test_a_profiled_ktor_config_is_read_too(tmp_path: Path):
    repo = _repo(tmp_path, {
        'src/main/resources/application-prod.conf': 'ktor.application.id = orders\n',
    })

    assert resolve_service_name(repo, fallback='ignored').evidence == 'ktor'


def test_a_ktor_config_without_an_application_id_declares_nothing(tmp_path: Path):
    repo = _repo(tmp_path, {
        'src/main/resources/application.conf': 'ktor {\n  deployment {\n    port = 8080\n  }\n}\n',
    })

    assert resolve_service_name(repo, fallback='orders').evidence == 'repo-name'


def test_a_package_json_name_is_a_rung(tmp_path: Path):
    repo = _repo(tmp_path, {'package.json': '{"name": "orders", "version": "1.0.0"}\n'})

    identity = resolve_service_name(repo, fallback='ignored')

    assert (identity.name, identity.evidence) == ('orders', 'package-json')


def test_a_scoped_package_name_drops_its_scope(tmp_path: Path):
    """``@acme/orders`` is published under a scope; the service is ``orders``."""
    repo = _repo(tmp_path, {'package.json': '{"name": "@acme/orders"}\n'})

    assert resolve_service_name(repo, fallback='ignored').name == 'orders'


def test_a_placeholder_package_name_is_kept_as_the_hole_like_a_spring_one(tmp_path: Path):
    """Every new rung hands ``_declared`` the raw string, so U1's record applies to it."""
    repo = _repo(tmp_path, {'package.json': '{"name": "${APP_NAME}"}\n'})

    identity = resolve_service_name(repo, fallback='orders')

    assert (identity.name, identity.evidence) == ('orders', 'repo-name')
    assert identity.placeholder == '${APP_NAME}'


def test_a_malformed_package_json_declares_nothing(tmp_path: Path):
    repo = _repo(tmp_path, {'package.json': '{"name": "orders",,}\n'})

    assert resolve_service_name(repo, fallback='fallback').evidence == 'repo-name'


def test_a_pyproject_project_name_is_a_rung(tmp_path: Path):
    repo = _repo(tmp_path, {
        'pyproject.toml': '[project]\nname = "orders"\n\n[tool.poetry]\nname = "not-this"\n',
    })

    identity = resolve_service_name(repo, fallback='ignored')

    assert (identity.name, identity.evidence) == ('orders', 'pyproject')


def test_a_poetry_name_is_read_when_there_is_no_project_table(tmp_path: Path):
    repo = _repo(tmp_path, {'pyproject.toml': '[tool.poetry]\nname = "orders"\n'})

    assert resolve_service_name(repo, fallback='ignored').name == 'orders'


def test_a_composer_name_is_its_package_part(tmp_path: Path):
    """``vendor/package``: ``_declared`` rejects a ``/``, so the rung takes the package."""
    repo = _repo(tmp_path, {'composer.json': '{"name": "acme/orders", "type": "project"}\n'})

    identity = resolve_service_name(repo, fallback='ignored')

    assert (identity.name, identity.evidence) == ('orders', 'composer')


def test_a_package_name_outranks_an_image_title(tmp_path: Path):
    repo = _repo(tmp_path, {
        'package.json': '{"name": "orders"}\n',
        'Dockerfile': 'FROM node\nLABEL org.opencontainers.image.title="from-docker"\n',
    })

    assert resolve_service_name(repo, fallback='ignored').evidence == 'package-json'


def test_a_deployment_name_outranks_a_package_name(tmp_path: Path):
    repo = _repo(tmp_path, {
        'package.json': '{"name": "orders-ui"}\n',
        'deploy/svc.yaml': 'kind: Service\nmetadata:\n  name: orders\n',
    })

    assert resolve_service_name(repo, fallback='ignored').name == 'orders'


@pytest.mark.parametrize('manifest,content', [
    ('package.json', '{"name": "member"}\n'),
    ('pyproject.toml', '[project]\nname = "member"\n'),
    ('composer.json', '{"name": "acme/member"}\n'),
])
def test_a_package_manifest_deeper_than_one_directory_is_a_workspace_member(
    tmp_path: Path, manifest, content
):
    """A monorepo's ``packages/<x>/package.json`` names a member, not the service."""
    deep = _repo(tmp_path / 'deep', {f'packages/member/{manifest}': content})
    assert resolve_service_name(deep, fallback='fallback').evidence == 'repo-name'

    shallow = _repo(tmp_path / 'shallow', {f'app/{manifest}': content})
    assert resolve_service_name(shallow, fallback='fallback').name == 'member'


def test_a_root_package_manifest_wins_over_one_a_directory_down(tmp_path: Path):
    repo = _repo(tmp_path, {
        'package.json': '{"name": "orders"}\n',
        'client/package.json': '{"name": "orders-client"}\n',
    })

    assert resolve_service_name(repo, fallback='ignored').name == 'orders'


@pytest.mark.parametrize('directory', [
    'node_modules', 'vendor', '.venv', 'site-packages', 'dist', 'build',
])
def test_a_dependency_or_build_tree_is_never_read_for_a_package_name(tmp_path: Path, directory):
    """Guarded even when the ingest's exclude patterns miss the directory."""
    repo = _repo(tmp_path, {
        f'{directory}/package.json': '{"name": "dependency"}\n',
        f'{directory}/pyproject.toml': '[project]\nname = "dependency"\n',
        f'{directory}/composer.json': '{"name": "acme/dependency"}\n',
    })

    assert resolve_service_name(repo, fallback='orders').evidence == 'repo-name'


def test_a_ktor_id_overridden_from_the_environment_is_a_hole(tmp_path: Path):
    """HOCON's ``id = orders`` then ``id = ${?APP_ID}`` is Spring's ``${APP_ID:orders}``."""
    repo = _repo(tmp_path, {
        'src/main/resources/application.conf': (
            'ktor {\n  application {\n    id = orders\n    id = ${?APP_ID}\n  }\n}\n'
        ),
    })

    identity = resolve_service_name(repo, fallback='fallback')

    assert (identity.name, identity.evidence) == ('fallback', 'repo-name')
    assert identity.placeholder == '${?APP_ID}'


def test_a_chart_under_charts_is_a_dependency_not_this_repository(tmp_path: Path):
    """``charts/<name>/Chart.yaml`` is vendored or a subchart - ts-infra holds three."""
    repo = _repo(tmp_path, {'charts/mysql/Chart.yaml': 'apiVersion: v2\nname: mysql\n'})

    assert resolve_service_name(repo, fallback='ts-infra').evidence == 'repo-name'


def test_sibling_charts_naming_different_services_are_a_tie_and_no_evidence(tmp_path: Path):
    """A tie is recorded, never picked: sorting by path is not a reason to choose one."""
    repo = _repo(tmp_path, {
        'chart/Chart.yaml': 'name: orders\n',
        'helm/Chart.yaml': 'name: payments\n',
        'Dockerfile': 'FROM x\nLABEL org.opencontainers.image.title="from-docker"\n',
    })

    identity = resolve_service_name(repo, fallback='ignored')

    assert (identity.name, identity.evidence) == ('from-docker', 'dockerfile')


def test_sibling_charts_agreeing_on_a_name_are_no_tie(tmp_path: Path):
    repo = _repo(tmp_path, {
        'chart/Chart.yaml': 'name: orders\n',
        'helm/Chart.yaml': 'name: orders\n',
    })

    assert resolve_service_name(repo, fallback='ignored').evidence == 'chart'


def test_a_root_chart_is_not_tied_with_one_a_directory_down(tmp_path: Path):
    """The tie is only among the shallowest charts; a root file still wins."""
    repo = _repo(tmp_path, {
        'Chart.yaml': 'name: orders\n',
        'chart/Chart.yaml': 'name: orders-sub\n',
    })

    assert resolve_service_name(repo, fallback='ignored').name == 'orders'


@pytest.mark.parametrize('root', ['name: ${N}\n', 'apiVersion: v2\n'])
def test_a_chart_tie_is_judged_where_the_name_would_come_from(tmp_path: Path, root):
    """A root chart declaring nothing usable must not hand the win to a picked sibling."""
    repo = _repo(tmp_path, {
        'Chart.yaml': root,
        'a/Chart.yaml': 'name: x\n',
        'b/Chart.yaml': 'name: y\n',
    })

    assert resolve_service_name(repo, fallback='fallback').evidence == 'repo-name'


@pytest.mark.parametrize('manifest,first,second', [
    ('package.json', '{"name": "x"}\n', '{"name": "y"}\n'),
    ('pyproject.toml', '[project]\nname = "x"\n', '[project]\nname = "y"\n'),
    ('composer.json', '{"name": "acme/x"}\n', '{"name": "acme/y"}\n'),
])
def test_sibling_package_manifests_naming_different_packages_are_a_tie(
    tmp_path: Path, manifest, first, second
):
    """``client/`` + ``server/`` with no root manifest: neither is *the* service."""
    repo = _repo(tmp_path, {f'client/{manifest}': first, f'server/{manifest}': second})

    assert resolve_service_name(repo, fallback='fallback').evidence == 'repo-name'


@pytest.mark.parametrize('manifest,content', [
    ('package.json', '[' * 100_000),
    ('composer.json', '[' * 100_000),
    ('pyproject.toml', 'a=' + '[' * 2_000 + ']' * 2_000 + '\n'),
    ('application.conf', 'ktor {\n' * 5_000),
], ids=['package.json', 'composer.json', 'pyproject.toml', 'application.conf'])
def test_a_pathologically_nested_manifest_never_aborts_the_ladder(
    tmp_path: Path, manifest, content
):
    repo = _repo(tmp_path, {
        manifest: content,
        'Dockerfile': 'FROM x\nLABEL org.opencontainers.image.title="orders"\n',
    })

    assert resolve_service_name(repo, fallback='fallback').name == 'orders'


def test_a_vendored_chart_values_override_never_names_the_repository(tmp_path: Path):
    """ts-infra's layout: three vendored charts under ``charts/``, one root values file."""
    repo = _repo(tmp_path, {
        'charts/mysql/values.yaml': 'fullnameOverride: mysql\n',
        'charts/nacos/values.yaml': 'fullnameOverride: nacos\n',
        'charts/rabbitmq/values.yaml': 'nameOverride: rabbitmq\n',
        'values.yaml': 'replicaCount: 1\n',
    })

    assert resolve_service_name(repo, fallback='ts-infra').evidence == 'repo-name'

    (repo / 'values.yaml').write_text('fullnameOverride: orders\n')
    assert resolve_service_name(repo, fallback='ts-infra').name == 'orders'


# --- canonical compose only, fixture directories excluded ------------------


def test_profile_compose_is_not_identity_evidence(tmp_path: Path):
    """``docker-compose.<profile>.yml`` is an override, not the service's declaration."""
    repo = _repo(tmp_path, {
        'docker-compose.integration.yml': 'services:\n  svc-int:\n    build: .\n',
        'package.json': '{"name": "@org/svc"}',
    })

    identity = resolve_service_name(repo, fallback='repo')

    assert (identity.name, identity.evidence) == ('svc', 'package-json')


def test_root_compose_single_service_building_a_subdir_is_not_evidence(tmp_path: Path):
    """A lone service built from ``./services/x`` is a monorepo wrapper, not this repo."""
    repo = _repo(tmp_path, {
        'docker-compose.yml': 'services:\n  wrapper:\n    build: ./services/x\n',
        'package.json': '{"name": "real-name"}',
    })

    assert resolve_service_name(repo, fallback='repo').name == 'real-name'


def test_root_compose_single_service_with_a_subdir_context_is_not_evidence(tmp_path: Path):
    repo = _repo(tmp_path, {
        'docker-compose.yml': 'services:\n  wrapper:\n    build:\n      context: ./services/x\n',
        'package.json': '{"name": "real-name"}',
    })

    assert resolve_service_name(repo, fallback='repo').name == 'real-name'


@pytest.mark.parametrize('build', ['build: .', 'build: ./', 'build:\n      context: .',
    'image: acme/orders',
], ids=['dot', 'dot-slash', 'context', 'no-build'])
def test_root_canonical_compose_single_service_built_from_root_is_evidence(
    tmp_path: Path, build,
):
    repo = _repo(tmp_path, {
        'compose.yaml': f'services:\n  orders:\n    {build}\n',
        'package.json': '{"name": "real-name"}',
    })

    identity = resolve_service_name(repo, fallback='repo')

    assert (identity.name, identity.evidence) == ('orders', 'compose')


def test_canonical_compose_below_the_root_is_not_evidence(tmp_path: Path):
    repo = _repo(tmp_path, {
        'deploy/docker-compose.yml': 'services:\n  orders:\n    build: .\n',
    })

    assert resolve_service_name(repo, fallback='repo').evidence == 'repo-name'


def test_a_compose_file_under_docker_is_not_evidence(tmp_path: Path):
    repo = _repo(tmp_path, {
        'docker/docker-compose.yml': 'services:\n  mock:\n    build: .\n',
        'package.json': '{"name": "real-name"}',
    })

    assert resolve_service_name(repo, fallback='repo').name == 'real-name'


K8S_SERVICE = 'apiVersion: v1\nkind: Service\nmetadata:\n  name: {name}\n'


def test_kubernetes_service_under_test_dir_is_not_evidence(tmp_path: Path):
    repo = _repo(tmp_path, {
        'test/integration/k8s/service.yaml': K8S_SERVICE.format(name='svc-int'),
        'package.json': '{"name": "real-name"}',
    })

    identity = resolve_service_name(repo, fallback='repo')

    assert (identity.name, identity.evidence) == ('real-name', 'package-json')


def test_a_kubernetes_service_outside_fixture_dirs_still_names_the_repo(tmp_path: Path):
    repo = _repo(tmp_path, {
        'test/service.yaml': K8S_SERVICE.format(name='svc-int'),
        'deploy/k8s/service.yaml': K8S_SERVICE.format(name='orders'),
    })

    identity = resolve_service_name(repo, fallback='repo')

    assert (identity.name, identity.evidence) == ('orders', 'kubernetes')


def test_a_vendored_subchart_service_is_not_kubernetes_evidence(tmp_path: Path):
    repo = _repo(tmp_path, {
        'Chart.yaml': 'name: orders-chart\n',
        'charts/mysql/templates/service.yaml': K8S_SERVICE.format(name='mysql'),
    })

    identity = resolve_service_name(repo, fallback='repo')

    assert (identity.name, identity.evidence) == ('orders-chart', 'chart')


def test_a_sole_compose_service_with_a_context_less_build_mapping_is_evidence(tmp_path: Path):
    """Compose defaults ``build.context`` to the project root, so this builds from it."""
    repo = _repo(tmp_path, {
        'docker-compose.yml': 'services:\n  orders:\n    build:\n      dockerfile: Dockerfile.prod\n',
        'package.json': '{"name": "real-name"}',
    })

    identity = resolve_service_name(repo, fallback='repo')

    assert (identity.name, identity.evidence) == ('orders', 'compose')


def test_the_one_service_with_a_context_less_build_mapping_wins_among_several(tmp_path: Path):
    repo = _repo(tmp_path, {
        'docker-compose.yml': (
            'services:\n'
            '  orders:\n    build:\n      dockerfile: Dockerfile.prod\n'
            '  worker:\n    build:\n      context: ./worker\n'
            '  redis:\n    image: redis\n'
        ),
    })

    identity = resolve_service_name(repo, fallback='repo')

    assert (identity.name, identity.evidence) == ('orders', 'compose')
