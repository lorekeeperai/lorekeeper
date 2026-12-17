"""No corpus test reaches the live store unless it opts in.

The root conftest's neutralizer is function-scoped, so a module-scoped corpus fixture
runs BEFORE it: there, the repository's own ``lorekeeper.toml`` (a symlink to a file
carrying the live bucket names) and any exported ``LOREKEEPER_*`` variable are live, and
a fixture that built ``LorekeeperConfig(s3_kb_bucket=None)`` still wired the live S3
Vectors index (the U13 review found exactly that). The corpus package's own guard runs
first at package scope; these tests pin it from the scope that leaked. They need no
corpus checkout, so they run in the bare suite too.
"""

from __future__ import annotations

import boto3
import pytest

from lorekeeper.models.config import LorekeeperConfig

pytestmark = [pytest.mark.corpus]


@pytest.fixture(scope="module")
def module_config() -> LorekeeperConfig:
    # Built at module scope, before any function-scoped fixture - the leaking scope.
    return LorekeeperConfig()


@pytest.fixture(scope="session")
def session_probe() -> dict:
    # Session scope is set up before any package-scoped fixture - the guard's autouse
    # fixture included - so only the fixture-setup hook covers it (fix round 1).
    config = LorekeeperConfig()
    try:
        boto3.client("s3", region_name="us-east-1")
        client_refused = False
    except RuntimeError:
        client_refused = True
    return {
        "buckets": (config.s3_kb_bucket, config.s3_vector_bucket),
        "client_refused": client_refused,
    }


def test_a_session_scoped_fixture_sees_no_live_bucket_and_builds_no_client(session_probe):
    assert session_probe["buckets"] == (None, None)
    assert session_probe["client_refused"] is True


def test_a_module_scoped_config_names_no_live_bucket(module_config):
    assert module_config.s3_kb_bucket is None
    assert module_config.s3_vector_bucket is None


@pytest.mark.parametrize("service", ["s3", "s3vectors", "bedrock-runtime"])
def test_no_aws_client_can_be_built_without_opting_in(service):
    with pytest.raises(RuntimeError, match="allow_live_store"):
        boto3.client(service, region_name="us-east-1")
    with pytest.raises(RuntimeError, match="allow_live_store"):
        boto3.Session().client(service, region_name="us-east-1")


def test_a_test_that_opts_in_can_build_a_client(allow_live_store):
    # Building a client is offline (no request is made); the opt-in lifts the refusal.
    assert boto3.client("s3", region_name="us-east-1") is not None
