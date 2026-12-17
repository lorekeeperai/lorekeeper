"""
Deployment settings for the AgentCore Gateway extension.

``GatewayDeploymentConfig`` is what ``python -m extensions.agentcore.gateway.cli`` deploys from.
It reads ``LOREKEEPER_AGENTCORE_*`` environment variables only - no ``.env``, no TOML - and the
store settings (buckets, index, embedding model) default to the host's own ``LorekeeperConfig()``
through ``with_lorekeeper_defaults()``, so the deployed server reads the same store the host's
``lorekeeper serve`` reads. ``to_parameters()`` renders the CloudFormation parameters the
template in ``cloudformation/template.yaml`` declares (all but ``ImageUri``, which the CLI adds
once the image is pushed).
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from lorekeeper.models.config import EmbeddingModel, LorekeeperConfig

#: Environment prefix; ``LOREKEEPER_AGENTCORE_KB_BUCKET`` sets ``kb_bucket``.
ENV_PREFIX = "LOREKEEPER_AGENTCORE_"

#: ``inbound_auth`` value -> template ``InboundAuthMode`` allowed value.
INBOUND_AUTH_MODES: dict[str, str] = {"iam": "AWS_IAM", "none": "NONE", "jwt": "CUSTOM_JWT"}

#: ``search_type`` value -> template ``SearchType`` allowed value.
SEARCH_TYPES: dict[str, str] = {"semantic": "SEMANTIC", "none": "NONE"}

#: Core defaults reused when a store field is still unset at render time, so ``to_parameters``
#: never sends an empty index name or model id. Read from the field definitions rather than
#: re-typed, so a change to the core default cannot drift from this extension.
_CORE_VECTOR_INDEX_NAME: str = LorekeeperConfig.model_fields["vector_index_name"].default
_CORE_EMBEDDING_MODEL_ID: str = EmbeddingModel.model_fields["id"].default
_CORE_EMBEDDING_DIMENSION: int = EmbeddingModel.model_fields["dimension"].default


class ConfigError(ValueError):
    """A deployment setting is missing or inconsistent; the message carries the one-line fix."""


def _split_list(value: Any) -> Any:
    """Accept ``a,b`` as well as ``["a", "b"]`` for a list-valued environment variable."""
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [item.strip() for item in text.split(",") if item.strip()]


class GatewayDeploymentConfig(BaseSettings):
    """Everything ``deploy`` needs; see the module docstring for where the values come from."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file=None,
        extra="ignore",
        case_sensitive=False,
    )

    # Where and under what name the stack is deployed.
    region: str = Field(default="us-east-1", description="Region for the stack, ECR and STS")
    aws_profile: str | None = Field(default=None, description="Named AWS profile; default chain when unset")
    account: str | None = Field(default=None, description="Account id; resolved from STS when unset")
    stack_name: str = Field(default="lorekeeper-agentcore-gateway", description="CloudFormation stack name")
    ecr_repository: str = Field(default="lorekeeper-agentcore-gateway", description="ECR repository the image is pushed to")
    image_tag: str | None = Field(default=None, description="Image tag; derived from git when unset")

    # Template parameters that name the AgentCore resources.
    runtime_name: str = Field(default="lorekeeper_mcp", description="AgentCore Runtime name")
    gateway_name: str = Field(default="lorekeeper-gateway", description="AgentCore Gateway name")
    target_name: str = Field(default="lorekeeper-mcp", description="Gateway target name")
    inbound_auth: Literal["iam", "none", "jwt"] = Field(default="iam", description="Who may call the gateway: iam (SigV4), none, or jwt")
    jwt_discovery_url: str | None = Field(default=None, description="OIDC discovery URL; required when inbound_auth is jwt")
    jwt_allowed_clients: Annotated[list[str], NoDecode] = Field(default_factory=list, description="JWT client ids accepted (comma-separated in the environment)")
    jwt_allowed_audience: Annotated[list[str], NoDecode] = Field(default_factory=list, description="JWT audiences accepted (comma-separated in the environment)")
    search_type: Literal["semantic", "none"] = Field(default="semantic", description="Gateway tool search: semantic or none")
    log_level: str = Field(default="INFO", description="Log level of the deployed server")

    # The store the deployed server reads; each defaults to the host's LorekeeperConfig.
    kb_bucket: str | None = Field(default=None, description="Knowledge base bucket (LorekeeperConfig.s3_kb_bucket)")
    vector_bucket: str | None = Field(default=None, description="Vector bucket (LorekeeperConfig.s3_vector_bucket); empty disables semantic search")
    vector_index_name: str | None = Field(default=None, description="Vector index name (LorekeeperConfig.vector_index_name)")
    embedding_model_id: str | None = Field(default=None, description="Embedding model (LorekeeperConfig.models.embedding.id)")
    embedding_dimension: int | None = Field(default=None, description="Embedding width (LorekeeperConfig.models.embedding.dimension)")

    @field_validator("jwt_allowed_clients", "jwt_allowed_audience", mode="before")
    @classmethod
    def _lists_from_the_environment(cls, value: Any) -> Any:
        return _split_list(value)

    def with_lorekeeper_defaults(
        self, lorekeeper: LorekeeperConfig | None = None
    ) -> GatewayDeploymentConfig:
        """A copy with every unset store field filled from the host's ``LorekeeperConfig``.

        ``region`` and ``aws_profile`` follow the host too, but only when neither the
        environment nor the caller set them - an explicit ``--region`` must stand.
        """
        host = lorekeeper if lorekeeper is not None else LorekeeperConfig()  # type: ignore[call-arg]
        updates: dict[str, Any] = {}
        if "region" not in self.model_fields_set and host.aws_region:
            updates["region"] = host.aws_region
        if "aws_profile" not in self.model_fields_set and host.aws_profile:
            updates["aws_profile"] = host.aws_profile
        from_host: tuple[tuple[str, Any], ...] = (
            ("kb_bucket", host.s3_kb_bucket),
            ("vector_bucket", host.s3_vector_bucket),
            ("vector_index_name", host.vector_index_name),
            ("embedding_model_id", host.models.embedding.id),
            ("embedding_dimension", host.models.embedding.dimension),
        )
        for name, value in from_host:
            if getattr(self, name) is None and value is not None:
                updates[name] = value
        return self.model_copy(update=updates)

    def to_parameters(self) -> dict[str, str]:
        """The template parameters, minus ``ImageUri`` which is known only after the push."""
        if not self.kb_bucket:
            raise ConfigError(
                "kb_bucket is not configured: set LOREKEEPER_AGENTCORE_KB_BUCKET, "
                "or LOREKEEPER_S3_KB_BUCKET / lorekeeper.toml s3_kb_bucket"
            )
        if self.inbound_auth == "jwt" and not self.jwt_discovery_url:
            raise ConfigError(
                "inbound_auth is 'jwt' but no discovery URL is configured: "
                "set LOREKEEPER_AGENTCORE_JWT_DISCOVERY_URL"
            )
        dimension = self.embedding_dimension or _CORE_EMBEDDING_DIMENSION
        return {
            "RuntimeName": self.runtime_name,
            "GatewayName": self.gateway_name,
            "TargetName": self.target_name,
            "KbBucket": self.kb_bucket,
            "VectorBucket": self.vector_bucket or "",
            "VectorIndexName": self.vector_index_name or _CORE_VECTOR_INDEX_NAME,
            "EmbeddingModelId": self.embedding_model_id or _CORE_EMBEDDING_MODEL_ID,
            "EmbeddingDimension": str(dimension),
            "InboundAuthMode": INBOUND_AUTH_MODES[self.inbound_auth],
            "JwtDiscoveryUrl": self.jwt_discovery_url or "",
            "JwtAllowedClients": ",".join(self.jwt_allowed_clients),
            "JwtAllowedAudience": ",".join(self.jwt_allowed_audience),
            "SearchType": SEARCH_TYPES[self.search_type],
            "LogLevel": self.log_level,
        }

    def describe(self) -> str:
        """One ``name = value`` line per setting, for the dry-run listing."""
        lines = []
        for name in type(self).model_fields:
            value = getattr(self, name)
            if value is None:
                rendered = "(unset)"
            elif isinstance(value, list):
                rendered = ",".join(value) if value else "(empty)"
            else:
                rendered = str(value)
            lines.append(f"  {name:<20} = {rendered}")
        return "\n".join(lines)
