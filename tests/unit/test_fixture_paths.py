"""Which repository paths are test, CI or vendored fixtures rather than deployments."""

from __future__ import annotations

import pytest

from lorekeeper.ingestion.fixture_paths import FIXTURE_DIR_NAMES, is_fixture_path


@pytest.mark.parametrize("path,expected", [
    ("docker-compose.yml", False),
    ("test/integration/docker-compose.yml", True),
    ("docker/mock/server.ts", True),
    ("deploy/k8s/svc.yaml", False),
    ("charts/app/templates/deployment.yaml", False),
    ("charts/app/charts/mysql/values.yaml", True),
])
def test_is_fixture_path(path, expected):
    assert is_fixture_path(path) is expected


def test_only_directory_segments_count_not_the_file_name():
    """A file *named* like a fixture directory is still at the root."""
    assert is_fixture_path("test") is False
    assert is_fixture_path("docker") is False
    assert is_fixture_path("src/vendor") is False


@pytest.mark.parametrize("name", sorted(FIXTURE_DIR_NAMES))
def test_every_fixture_directory_name_marks_the_path(name):
    assert is_fixture_path(f"{name}/manifest.yaml") is True
    assert is_fixture_path(f"src/{name}/manifest.yaml") is True


def test_the_repositorys_own_chart_is_not_vendored_with_a_tree():
    tree = frozenset({"charts/app/Chart.yaml", "charts/app/templates/deployment.yaml"})
    assert is_fixture_path("charts/app/templates/deployment.yaml", tree) is False


@pytest.mark.parametrize("tree", [None, frozenset({"charts/app/Chart.yaml"})])
def test_a_nested_subchart_is_vendored_with_or_without_a_tree(tree):
    assert is_fixture_path("charts/app/charts/mysql/values.yaml", tree) is True


def test_a_charts_directory_beside_a_chart_yaml_is_vendored_given_the_tree():
    """Only the tree can tell a root chart's ``charts/`` dependencies apart."""
    tree = frozenset({"Chart.yaml", "charts/mysql/Chart.yaml", "charts/mysql/values.yaml"})
    assert is_fixture_path("charts/mysql/values.yaml", tree) is True
    assert is_fixture_path("charts/mysql/values.yaml") is False
    helm = frozenset({"helm/svc/Chart.yaml", "helm/svc/charts/redis/templates/svc.yaml"})
    assert is_fixture_path("helm/svc/charts/redis/templates/svc.yaml", helm) is True


# --- a narrower set for where API specs live ---------------------------------


def test_spec_directories_are_fixtures_by_default_but_not_test_dirs():
    from lorekeeper.ingestion.fixture_paths import FIXTURE_DIR_NAMES, TEST_DIR_NAMES

    assert TEST_DIR_NAMES == FIXTURE_DIR_NAMES - {"spec", "specs"}
    assert is_fixture_path("spec/x.rb")
    assert is_fixture_path("specs/api.yaml")
    assert not is_fixture_path("specs/api.yaml", names=TEST_DIR_NAMES)
    assert not is_fixture_path("spec/api.yaml", names=TEST_DIR_NAMES)
    assert is_fixture_path("test/fixtures/api.yaml", names=TEST_DIR_NAMES)
    assert is_fixture_path("charts/a/charts/b/api.yaml", names=TEST_DIR_NAMES)
