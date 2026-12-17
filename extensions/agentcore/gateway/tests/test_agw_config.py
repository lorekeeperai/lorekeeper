"""
GatewayDeploymentConfig: env resolution, LorekeeperConfig defaults, template parameters.

Hermetic. The root ``tests/conftest.py`` does not apply under ``extensions/``, so the same
isolation is replicated here: config discovery points at a file that does not exist and every
``LOREKEEPER_*`` variable the developer exported is cleared, so ``LorekeeperConfig()`` yields
its defaults unless a test sets something.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from extensions.agentcore.gateway.config import (
    ConfigError,
    GatewayDeploymentConfig,
)
from lorekeeper.models.config import CONFIG_PATH_ENV, LorekeeperConfig

EXPECTED_PARAMETERS = {
    "RuntimeName",
    "GatewayName",
    "TargetName",
    "KbBucket",
    "VectorBucket",
    "VectorIndexName",
    "EmbeddingModelId",
    "EmbeddingDimension",
    "InboundAuthMode",
    "JwtDiscoveryUrl",
    "JwtAllowedClients",
    "JwtAllowedAudience",
    "SearchType",
    "LogLevel",
}


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(CONFIG_PATH_ENV, str(tmp_path / "absent.toml"))
    for field in LorekeeperConfig.model_fields:
        monkeypatch.delenv(f"LOREKEEPER_{field.upper()}", raising=False)
    for name in list(os.environ):
        if name.startswith(("LOREKEEPER_AGENTCORE_", "LOREKEEPER_MODELS__")):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(LorekeeperConfig.model_config, "env_file", str(tmp_path / "absent.env"))


# --- defaults and env -------------------------------------------------------------------------


def test_defaults_match_the_ll00_contract() -> None:
    config = GatewayDeploymentConfig()
    assert config.region == "us-east-1"
    assert config.aws_profile is None
    assert config.account is None
    assert config.stack_name == "lorekeeper-agentcore-gateway"
    assert config.ecr_repository == "lorekeeper-agentcore-gateway"
    assert config.image_tag is None
    assert config.runtime_name == "lorekeeper_mcp"
    assert config.gateway_name == "lorekeeper-gateway"
    assert config.target_name == "lorekeeper-mcp"
    assert config.inbound_auth == "iam"
    assert config.jwt_discovery_url is None
    assert config.jwt_allowed_clients == []
    assert config.jwt_allowed_audience == []
    assert config.search_type == "semantic"
    assert config.log_level == "INFO"
    for store_field in ("kb_bucket", "vector_bucket", "vector_index_name",
                        "embedding_model_id", "embedding_dimension"):
        assert getattr(config, store_field) is None, store_field


def test_env_prefix_is_lorekeeper_agentcore(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_KB_BUCKET", "env-kb")
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_REGION", "eu-west-1")
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_INBOUND_AUTH", "none")
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_EMBEDDING_DIMENSION", "1024")
    config = GatewayDeploymentConfig()
    assert config.kb_bucket == "env-kb"
    assert config.region == "eu-west-1"
    assert config.inbound_auth == "none"
    assert config.embedding_dimension == 1024


def test_unknown_prefixed_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_NOT_A_FIELD", "whatever")
    GatewayDeploymentConfig()  # must not raise


def test_dotenv_is_not_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("LOREKEEPER_AGENTCORE_KB_BUCKET=from-dotenv\n")
    monkeypatch.chdir(tmp_path)
    assert GatewayDeploymentConfig().kb_bucket is None


def test_jwt_lists_accept_comma_separated_and_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_JWT_ALLOWED_CLIENTS", "client-a, client-b ,")
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_JWT_ALLOWED_AUDIENCE", '["aud-1", "aud-2"]')
    config = GatewayDeploymentConfig()
    assert config.jwt_allowed_clients == ["client-a", "client-b"]
    assert config.jwt_allowed_audience == ["aud-1", "aud-2"]


def test_invalid_inbound_auth_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_INBOUND_AUTH", "cognito")
    with pytest.raises(ValueError):
        GatewayDeploymentConfig()


# --- with_lorekeeper_defaults -----------------------------------------------------------------


def test_store_settings_default_to_the_hosts_lorekeeper_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "eu-central-1")
    monkeypatch.setenv("LOREKEEPER_AWS_PROFILE", "lore")
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "host-kb")
    monkeypatch.setenv("LOREKEEPER_S3_VECTOR_BUCKET", "host-vectors")

    config = GatewayDeploymentConfig().with_lorekeeper_defaults()

    assert config.kb_bucket == "host-kb"
    assert config.vector_bucket == "host-vectors"
    assert config.region == "eu-central-1"
    assert config.aws_profile == "lore"
    # The core defaults travel too, so the deployed server embeds with the same model.
    host = LorekeeperConfig()
    assert config.vector_index_name == host.vector_index_name == "components"
    assert config.embedding_model_id == host.models.embedding.id
    assert config.embedding_dimension == host.models.embedding.dimension


def test_with_lorekeeper_defaults_returns_a_copy() -> None:
    original = GatewayDeploymentConfig()
    filled = original.with_lorekeeper_defaults()
    assert filled is not original
    assert original.embedding_model_id is None
    assert filled.embedding_model_id == LorekeeperConfig().models.embedding.id


def test_agentcore_env_overrides_the_host_bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "eu-central-1")
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "host-kb")
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_KB_BUCKET", "gateway-kb")
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_REGION", "us-west-2")

    config = GatewayDeploymentConfig().with_lorekeeper_defaults()

    assert config.kb_bucket == "gateway-kb"
    assert config.region == "us-west-2"


def test_an_explicit_region_argument_beats_the_host_region(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "eu-central-1")
    config = GatewayDeploymentConfig(region="ap-southeast-2").with_lorekeeper_defaults()
    assert config.region == "ap-southeast-2"


def test_host_defaults_can_be_passed_explicitly() -> None:
    host = LorekeeperConfig(aws_region="eu-west-3", s3_kb_bucket="explicit-kb")
    config = GatewayDeploymentConfig().with_lorekeeper_defaults(host)
    assert config.kb_bucket == "explicit-kb"
    assert config.region == "eu-west-3"
    assert config.vector_bucket is None


def test_the_default_region_stands_when_the_host_names_none() -> None:
    config = GatewayDeploymentConfig().with_lorekeeper_defaults(LorekeeperConfig())
    assert config.region == "us-east-1"


# --- to_parameters ----------------------------------------------------------------------------


def test_to_parameters_maps_onto_the_template_parameter_names() -> None:
    config = GatewayDeploymentConfig(kb_bucket="kb").with_lorekeeper_defaults(LorekeeperConfig())
    parameters = config.to_parameters()

    assert set(parameters) == EXPECTED_PARAMETERS
    assert all(isinstance(value, str) for value in parameters.values())
    assert parameters["InboundAuthMode"] == "AWS_IAM"
    assert parameters["VectorBucket"] == ""
    assert parameters["KbBucket"] == "kb"
    assert parameters["VectorIndexName"] == "components"
    assert parameters["EmbeddingModelId"] == "global.cohere.embed-v4:0"
    assert parameters["EmbeddingDimension"] == "1536"
    assert parameters["SearchType"] == "SEMANTIC"
    assert parameters["LogLevel"] == "INFO"
    assert parameters["JwtDiscoveryUrl"] == ""
    assert parameters["JwtAllowedClients"] == ""
    assert parameters["JwtAllowedAudience"] == ""
    assert parameters["RuntimeName"] == "lorekeeper_mcp"
    assert parameters["GatewayName"] == "lorekeeper-gateway"
    assert parameters["TargetName"] == "lorekeeper-mcp"


def test_to_parameters_matches_the_template_module_when_present() -> None:
    template = pytest.importorskip("extensions.agentcore.gateway.template")
    parameters = GatewayDeploymentConfig(kb_bucket="kb").to_parameters()
    assert set(parameters) | {"ImageUri"} == set(template.PARAMETERS)


def test_to_parameters_falls_back_to_core_defaults_without_with_lorekeeper_defaults() -> None:
    parameters = GatewayDeploymentConfig(kb_bucket="kb").to_parameters()
    assert parameters["VectorIndexName"] == "components"
    assert parameters["EmbeddingModelId"] == "global.cohere.embed-v4:0"
    assert parameters["EmbeddingDimension"] == "1536"


def test_to_parameters_jwt_mode() -> None:
    config = GatewayDeploymentConfig(
        kb_bucket="kb",
        inbound_auth="jwt",
        jwt_discovery_url="https://idp.example.com/.well-known/openid-configuration",
        jwt_allowed_clients=["a", "b"],
        jwt_allowed_audience=["aud"],
        search_type="none",
        vector_bucket="vec",
        embedding_dimension=1024,
    )
    parameters = config.to_parameters()
    assert parameters["InboundAuthMode"] == "CUSTOM_JWT"
    assert parameters["JwtDiscoveryUrl"].startswith("https://idp.example.com/")
    assert parameters["JwtAllowedClients"] == "a,b"
    assert parameters["JwtAllowedAudience"] == "aud"
    assert parameters["SearchType"] == "NONE"
    assert parameters["VectorBucket"] == "vec"
    assert parameters["EmbeddingDimension"] == "1024"


def test_to_parameters_none_auth() -> None:
    parameters = GatewayDeploymentConfig(kb_bucket="kb", inbound_auth="none").to_parameters()
    assert parameters["InboundAuthMode"] == "NONE"


def test_missing_kb_bucket_is_a_config_error_with_a_one_line_fix() -> None:
    with pytest.raises(ConfigError) as excinfo:
        GatewayDeploymentConfig().to_parameters()
    message = str(excinfo.value)
    assert "LOREKEEPER_AGENTCORE_KB_BUCKET" in message
    assert "LOREKEEPER_S3_KB_BUCKET" in message
    assert "s3_kb_bucket" in message
    assert "\n" not in message.strip()


def test_jwt_without_discovery_url_is_a_config_error() -> None:
    with pytest.raises(ConfigError) as excinfo:
        GatewayDeploymentConfig(kb_bucket="kb", inbound_auth="jwt").to_parameters()
    assert "LOREKEEPER_AGENTCORE_JWT_DISCOVERY_URL" in str(excinfo.value)


def test_config_error_is_a_value_error() -> None:
    assert issubclass(ConfigError, ValueError)


# --- describe ---------------------------------------------------------------------------------


def test_describe_lists_the_deployment_settings() -> None:
    config = GatewayDeploymentConfig(kb_bucket="kb", region="eu-west-1", aws_profile="lore")
    text = config.describe()
    assert "eu-west-1" in text
    assert "lore" in text
    assert "lorekeeper-agentcore-gateway" in text
    assert "kb_bucket" in text and "kb" in text
    assert "inbound_auth" in text and "iam" in text
    # Unset values are shown as such rather than as the Python literal None.
    assert "None" not in text
