"""Configuration models for Lorekeeper."""

from __future__ import annotations

import os
from typing import Any, List, Optional, Tuple, Type

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

#: Names the config file when neither `--config` nor this variable is set. A
#: missing file is not an error - environment alone is a complete configuration.
DEFAULT_CONFIG_FILE = "lorekeeper.toml"

#: `--config` writes here, so every `LorekeeperConfig()` in the process sees it.
CONFIG_PATH_ENV = "LOREKEEPER_CONFIG"


def config_file_path() -> str:
    """The config file this process reads."""
    return os.environ.get(CONFIG_PATH_ENV) or DEFAULT_CONFIG_FILE


def _is_secret(field: FieldInfo) -> bool:
    """True for a field that must never be written to a file on disk."""
    extra = field.json_schema_extra or {}
    return bool(isinstance(extra, dict) and extra.get("secret"))


def _is_unrendered(field: FieldInfo) -> bool:
    """True for a field `lorekeeper init` deliberately leaves out of the file it writes.

    `[seams]` is accepted from the file but `init` does not learn it - teaching it
    is a CLI-output change, deferred. The renderer
    also could not walk it: `[seams.values]` is a free-form map with no
    `model_fields`. Distinct from `_is_secret`: a secret is kept out of every file;
    an unrendered field is kept out of the generated one only.
    """
    extra = field.json_schema_extra or {}
    return bool(isinstance(extra, dict) and extra.get("render") is False)


#: Bare Claude IDs are refused for on-demand throughput, so the prefix is load
#: bearing: it selects an inference profile rather than a raw model.
_MODEL_ID = "Bedrock model ID; a global. inference profile where the model has one"

#: One class per role rather than one shared shape, so overriding a role's `id`
#: alone leaves that role's own budget standing instead of resetting it.

#: Cohere documents 96 texts per embedding request; a larger value is rejected on the wire.
MAX_EMBEDDING_BATCH = 96

#: Requests in flight, per role. `ThreadPoolExecutor` spawns a thread per queued item
#: up to this, and the botocore pool is sized from it, so a typo here is a thread storm.
MAX_CONCURRENCY = 64


def is_cohere_embedding(model_id: str) -> bool:
    """True for the array-input Cohere wire format - the only one that batches."""
    return "cohere" in model_id.lower()


class EmbeddingModel(BaseModel):
    """The embedding role: one call per component, plus one per space overview."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default="global.cohere.embed-v4:0", description=_MODEL_ID)
    dimension: int = Field(default=1536,
        description="Vector width this model returns (Cohere Embed v4 1536, Titan V2 1024)"
    )
    # A provider that cannot batch declares 1 and the same code path runs unchanged.
    batch_size: int = Field(default=96, ge=1, le=MAX_EMBEDDING_BATCH,
        description="Texts per request (Cohere Embed v4 accepts 96; Titan V2 accepts 1)"
    )
    concurrency: int = Field(default=4, ge=1, le=MAX_CONCURRENCY,
        description="Requests in flight. Embedding models throttle on requests per minute, "
                    "so the ceiling is per-account and per-region"
    )

    @model_validator(mode="after")
    def _batch_size_must_fit_the_model(self) -> "EmbeddingModel":
        # Caught here rather than per-request: the runtime guard degrades every batch
        # to individual calls, so the batching win is silently zero for a whole run.
        if self.batch_size > 1 and not is_cohere_embedding(self.id):
            raise ValueError(f"{self.id} accepts one text per request; "
                f"set models.embedding.batch_size = 1 (got {self.batch_size})"
            )
        return self


class OverviewModel(BaseModel):
    """The overview role: one call per space, so it can afford a long answer."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default="global.anthropic.claude-sonnet-5", description=_MODEL_ID)
    max_tokens: int = Field(default=1500, description="Output token ceiling for this role")
    # Unset means the parameter is not sent. Sonnet 5 and Opus 5 reject it outright.
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.0,
        description="Sent only when set; modern Claude models reject it"
    )


class ComponentSummaryModel(BaseModel):
    """The summary role: one call per component, thousands per repo."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default="global.anthropic.claude-haiku-4-5-20251001-v1:0",
        description=_MODEL_ID
    )
    max_tokens: int = Field(default=200, description="Output token ceiling for this role")
    concurrency: int = Field(default=8, ge=1, le=MAX_CONCURRENCY,
        description="Summary calls in flight. Converse takes one message set per call, so "
                    "concurrency is the only lever on this path"
    )
    temperature: Optional[float] = Field(default=None, ge=0.0, le=1.0,
        description="Sent only when set; modern Claude models reject it"
    )


class ModelRoles(BaseModel):
    """The three Bedrock roles, each with its own model and budget.

    Separate because their call counts differ by orders of magnitude: one overview
    per space, one embedding and one summary per component.
    """

    model_config = ConfigDict(extra="forbid")

    embedding: EmbeddingModel = Field(default_factory=EmbeddingModel,
        description="Vector model for semantic search"
    )
    overview: OverviewModel = Field(default_factory=OverviewModel,
        description="Writes a space's overview.md (one call per space)"
    )
    component_summary: ComponentSummaryModel = Field(default_factory=ComponentSummaryModel,
        description="Writes per-component summaries (one call per component, --enrich)"
    )


# --- value providers (`[seams]`) ---------------------------------------------------


class SeamsSecretRefused(Exception):
    """A secret was put where only identities and locators may go (`[seams.values]`).

    Deliberately NOT a `ValueError`: pydantic wraps a validator's `ValueError` in a
    `ValidationError` whose text prints the validator's input - the whole
    `[seams]` table, the very value being refused. This propagates out of
    `LorekeeperConfig()` unwrapped instead, carrying the key and never the value,
    so the startup failure that reports a leaked credential does not repeat it.
    """


def _secret_key_refusal(key: str) -> str:
    return (f"[seams.values] {key}: a secret-shaped key is refused - values here are "
        "identities only; list a secret's name under [seams.secret_names] allow instead"
    )


class SecretNames(BaseModel):
    """`[seams.secret_names]`: secret names a seam may cite as evidence (D1).

    A name listed here is never looked up in any provider - its value is never
    fetched, never stored. Listing it only lets a seam say "this service reads
    ORDER_MYSQL_PASSWORD", which is evidence; without the listing a secret-shaped
    name resolves to nothing at all.
    """

    model_config = ConfigDict(extra="forbid")

    allow: list[str] = Field(default_factory=list,
        description="Secret names a seam may cite; their values are never fetched"
    )


class SeamsConfig(BaseModel):
    """`[seams]`: how a placeholder's variable is resolved to an identity.

    `values` holds identities and locators only - a hostname, a URL, a name - never
    credentials: a secret-shaped key (D2's deny list plus `deny_keys`) and a value
    carrying URL userinfo or a secret-named query parameter both refuse to load,
    with an error naming the key. `providers` is the resolution order; every entry
    must name a registered value provider, so a typo fails at startup rather than
    resolving nothing at ingest. `deny_keys` adds to D2's list and cannot remove
    from it.

    Case: the environment override `LOREKEEPER_SEAMS__VALUES__<NAME>` arrives with
    `<NAME>` LOWER-cased (`case_sensitive=False` lowercases nested dict keys), and
    pydantic-settings merges it beside the file's spelling rather than over it -
    measured with pydantic-settings 2.15. So `[seams.values]` keys are
    case-insensitive: the toml provider matches a variable case-insensitively and,
    of two spellings of one name, answers with the later - the environment's, which
    is merged after the file's. Two spellings of one name inside the file itself
    are therefore last-wins too; write each name once.
    """

    model_config = ConfigDict(extra="forbid")

    values: dict[str, str] = Field(default_factory=dict,
        description="Identity values by variable name; never credentials"
    )
    secret_names: SecretNames = Field(default_factory=SecretNames,
        description="Secret names a seam may cite as evidence"
    )
    providers: list[str] = Field(default_factory=lambda: ["toml"],
        description="Value providers, in resolution order"
    )
    deny_keys: list[str] = Field(default_factory=list,
        description="Extra secret-key substrings; adds to the built-in list, never removes"
    )

    @model_validator(mode="before")
    @classmethod
    def _refuse_by_name_before_pydantic_echoes(cls, data: Any) -> Any:
        """The raw `[seams]` table checked before pydantic's own validation runs.

        Pydantic's type and extra-key checks run
        before an after-validator, and their error text prints the input - so
        `DB_PASSWORD = 98765432`, `X_HOST = ["..."]` or `[seams] db_password = "..."`
        was echoed at startup by an `int_type` / `string_type` / `extra_forbidden`
        error the secret rule never got to see. Here every key is judged whatever
        its value's type, and each refusal names a key, never what it held.
        """
        if not isinstance(data, dict):
            return data  # an instance, or a shape pydantic itself reports by type
        unknown = sorted(str(key) for key in data if key not in cls.model_fields)
        if unknown:
            raise SeamsSecretRefused(f"[seams] unknown key(s) {unknown} are refused")
        names = data.get("secret_names")
        # The `values` rule, for `secret_names`: a non-table (`secret_names = "PW=..."`)
        # or an `allow` that is not a list of strings fell through to pydantic, whose
        # type error printed the input. Refused by key, never by what it held.
        if names is not None and not isinstance(names, (dict, SecretNames)):
            raise SeamsSecretRefused("[seams] secret_names must be a table with an allow list")
        if isinstance(names, dict):
            allow = names.get("allow")
            if allow is not None and (
                not isinstance(allow, list) or not all(isinstance(a, str) for a in allow)
            ):
                raise SeamsSecretRefused("[seams.secret_names] allow must be a list of names")
        if isinstance(names, dict):
            extra = sorted(str(key) for key in names if key not in SecretNames.model_fields)
            if extra:
                raise SeamsSecretRefused(f"[seams.secret_names] unknown key(s) {extra} are refused")
        values = data.get("values")
        if values is None:
            return data
        if not isinstance(values, dict):
            raise SeamsSecretRefused("[seams] values must be a table of name = \"value\" strings")
        deny = data.get("deny_keys") or []
        if not isinstance(deny, list) or not all(isinstance(d, str) for d in deny):
            raise SeamsSecretRefused("[seams] deny_keys must be a list of strings")
        from lorekeeper.ingestion.configuration.secrets import is_secret_key

        for key, value in values.items():
            if is_secret_key(str(key), deny):
                raise SeamsSecretRefused(_secret_key_refusal(str(key)))
            if not isinstance(value, str):
                raise SeamsSecretRefused(f"[seams.values] {key}: the value must be a string "
                    "(an identity or locator)"
                )
        return data

    @field_validator("providers")
    @classmethod
    def _providers_must_be_registered(cls, providers: list[str]) -> list[str]:
        # Imported here: the registry imports this module for `SeamsConfig`, and
        # importing the providers package registers every provider.
        from lorekeeper.seams.providers import registered_value_providers

        registered = [provider.name for provider in registered_value_providers()]
        unknown = [name for name in providers if name not in registered]
        if unknown:
            raise ValueError(f"unknown value provider(s) {unknown} in [seams] providers; "
                f"registered: {registered}"
            )
        repeated = sorted({name for name in providers if providers.count(name) > 1})
        if repeated:
            raise ValueError(f"value provider(s) {repeated} named more than once "
                "in [seams] providers"
            )
        return providers

    @model_validator(mode="after")
    def _no_secret_in_values(self) -> SeamsConfig:
        if not self.values:
            return self
        # Imported here, and only when there are values: the secret rule lives in
        # the configuration tier (one rule, U2), whose package import is heavy.
        from lorekeeper.ingestion.configuration.secrets import is_secret_key
        from lorekeeper.seams.providers.base import credential_in_value

        for key, value in self.values.items():
            if is_secret_key(key, self.deny_keys):
                # A backstop: the before-validator judges only a raw dict input.
                raise SeamsSecretRefused(_secret_key_refusal(key))
            if credential_in_value(value, self.deny_keys):
                raise SeamsSecretRefused(f"[seams.values] {key}: the value carries a credential "
                    "(URL userinfo or a secret-named parameter) and is refused"
                )
        return self


class LorekeeperConfig(BaseSettings):
    """Main configuration for Lorekeeper.

    Resolved highest-wins: explicit argument (a CLI flag) > environment variable >
    `.env` > the TOML config file > the defaults below.
    """

    model_config = SettingsConfigDict(env_file=".env",
        env_prefix="LOREKEEPER_",
        env_nested_delimiter="__",
        case_sensitive=False,
        # Prefixed dotenv keys only - without this the source ignores env_prefix and
        # every key of an unrelated .env reaches validation as an extra field.
        dotenv_filtering="match_prefix",
    )

    @classmethod
    def settings_customise_sources(cls,
        settings_cls: Type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> Tuple[PydanticBaseSettingsSource, ...]:
        # Highest priority first. The TOML file sits below both env layers, so an
        # environment variable overrides a checked-in file rather than the reverse.
        return (init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls, toml_file=config_file_path()),
        )

    # AWS Configuration
    aws_region: Optional[str] = Field(None,
        description="AWS region the buckets live in; required once either bucket is named"
    )
    aws_profile: Optional[str] = Field(None,
        description="Named AWS profile for every client; omit to use the default credential chain"
    )
    s3_kb_bucket: Optional[str] = Field(None, description="S3 bucket for knowledge base storage")
    kb_cache_bytes: int = Field(default=256 * 1024 * 1024, ge=0,
        description="Byte budget of the MCP server's ETag-validated S3 object cache; 0 disables it")
    kb_list_reuse_seconds: float = Field(default=2.0, ge=0.0,
        description="Seconds a prefix listing may validate later requests' reads; "
                    "bounded staleness, 0 re-lists every request")
    query_embedding_cache_size: int = Field(default=256, ge=0,
        description="Query strings whose embedding the MCP server remembers; 0 disables it")
    s3_vector_bucket: Optional[str] = Field(None, description="S3 bucket for vector index")
    vector_index_name: str = Field(default="components",
        description="Vector index within the vector bucket"
    )

    # Bedrock Configuration
    models: ModelRoles = Field(default_factory=ModelRoles,
        description="One Bedrock model per role"
    )
    enable_llm_enrichment: bool = Field(default=False,
        description="Enable LLM summaries for components"
    )
    enable_alias_proposals: bool = Field(default=False,
        description="Run the LLM alias-proposal rung at doc link time. "
                    "Proposals are written for operator review, never applied automatically; "
                    "disabled by default and no live adapter ships in this slice.",
    )

    # Ingestion Configuration
    clone_cache_dir: str = Field(default="./cache/repos", description="Local cache for cloned repos")
    supported_languages: List[str] = Field(default=["java", "kotlin", "php", "python", "javascript", "typescript",
            "terraform", "terraform-json"],
        description="Grammar-driven languages via the registry; Go de-scoped"
    )
    incremental_sync: bool = Field(default=True, description="Enable incremental syncing")

    # Git host connector credentials. Tokens auto-inject into API calls
    # and git-over-https clone URLs. App passwords are NOT supported for Bitbucket.
    # Secrets: environment only, so `init` never writes one to a file that could
    # be committed.
    github_token: Optional[str] = Field(None, description="GitHub PAT / fine-grained / installation token",
        json_schema_extra={"secret": True}
    )
    github_api_url: Optional[str] = Field(None, description="GitHub Enterprise API base (e.g. https://ghe.example.com/api/v3)")
    gitlab_token: Optional[str] = Field(None, description="GitLab personal/project/group access token",
        json_schema_extra={"secret": True}
    )
    gitlab_url: Optional[str] = Field(None, description="Self-hosted GitLab base URL (e.g. https://gitlab.example.com)")
    bitbucket_token: Optional[str] = Field(None, description="Bitbucket Cloud API token / OAuth (not app password)",
        json_schema_extra={"secret": True}
    )

    # Confluence Cloud. Same posture as the git hosts: the site and the
    # account live in the file, the token is environment-only.
    confluence_url: Optional[str] = Field(None, description="Confluence Cloud site base (e.g. https://acme.atlassian.net/wiki)")
    confluence_email: Optional[str] = Field(None, description="Account the Confluence token belongs to; composed into Basic auth. "
                    "Omit it to use the token verbatim as a pre-encoded Basic value"
    )
    confluence_token: Optional[str] = Field(None, description="Confluence API token, or a pre-encoded Basic value when no email is set",
        json_schema_extra={"secret": True}
    )

    # Query Configuration
    max_traverse_depth: int = Field(default=5, description="Max depth for graph traversal")
    vector_search_top_k: int = Field(default=10, description="Top K results for vector search")
    # Each MCP search tool's default result count. A caller's `limit`
    # still overrides it; the tool schemas advertise the configured value.
    search_code_default_limit: int = Field(default=10, ge=1,
        description="Default result count for the MCP search_code tool when the caller passes no limit"
    )
    search_spaces_default_limit: int = Field(default=5, ge=1,
        description="Default result count for the MCP search_spaces tool when the caller passes no limit"
    )
    search_docs_default_limit: int = Field(default=10, ge=1,
        description="Default result count for the MCP search_docs tool when the caller passes no limit"
    )

    # Reconciliation transport. Unset keeps the in-process queue, where the
    # ingesting process drains the pass itself; set, every event fans out one FIFO
    # message per member and the queue's consumer runs the link steps.
    reconcile_queue_url: Optional[str] = Field(None,
        description="SQS FIFO queue URL for per-space link steps; omit to reconcile in-process"
    )

    # Accepted from the file and the environment, never rendered
    # by `init` - see `_is_unrendered`.
    seams: SeamsConfig = Field(default_factory=SeamsConfig,
        json_schema_extra={"render": False},
        description="Placeholder resolution: [seams.values], [seams.secret_names], providers",
    )

    local_kb_dir: Optional[str] = Field(None,
        description="Serve the MCP knowledge base from this local directory (mirroring "
                    "the S3 keyspace) instead of S3 - lets `lorekeeper serve` run offline"
    )

    @model_validator(mode="after")
    def _a_named_bucket_needs_its_region(self) -> "LorekeeperConfig":
        # No invented region: naming a bucket means naming the region it lives in.
        if not self.aws_region and (self.s3_kb_bucket or self.s3_vector_bucket):
            raise ValueError("aws_region must be configured whenever s3_kb_bucket or s3_vector_bucket is")
        return self


def _toml_value(value: Any) -> str:
    """Render a scalar or list of scalars as TOML."""
    if isinstance(value, bool):  # before int - bool is an int subclass
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _render_key(name: str, value: Any, field: FieldInfo) -> List[str]:
    """One documented key. An unset Optional is commented out - TOML has no null."""
    lines = [f"# {field.description}"] if field.description else []
    if value is None:
        lines.append(f"# {name} =")
    else:
        lines.append(f"{name} = {_toml_value(value)}")
    return lines


def render_config_toml(config: LorekeeperConfig) -> str:
    """Render `config` as the TOML file `lorekeeper init` writes.

    Generated from the field definitions rather than a literal, so a field added
    to the config cannot go missing from the file the tool tells users to edit.
    """
    scalars: List[str] = []
    tables: List[str] = []

    for name, field in LorekeeperConfig.model_fields.items():
        if _is_secret(field) or _is_unrendered(field):
            continue
        value = getattr(config, name)
        if isinstance(value, BaseModel):
            for sub_name, sub_field in type(value).model_fields.items():
                sub = getattr(value, sub_name)
                tables.append("")
                if sub_field.description:
                    tables.append(f"# {sub_field.description}")
                tables.append(f"[{name}.{sub_name}]")
                for leaf, leaf_field in type(sub).model_fields.items():
                    tables.extend(_render_key(leaf, getattr(sub, leaf), leaf_field))
            continue
        scalars.extend(_render_key(name, value, field))

    header = [
        "# Lorekeeper configuration - generated by `lorekeeper init`.",
        "#",
        "# Every key below can be overridden by an environment variable, which wins:",
        "#   top-level   LOREKEEPER_<KEY>                 e.g. LOREKEEPER_AWS_REGION",
        "#   nested      LOREKEEPER_<TABLE>__<KEY>__<F>   e.g. LOREKEEPER_MODELS__OVERVIEW__ID",
        "#",
        "# Credentials are deliberately absent - see the end of this file.",
        "",
    ]
    secret_envs = ', '.join('LOREKEEPER_' + n.upper()
        for n, f in LorekeeperConfig.model_fields.items() if _is_secret(f)
    )
    footer = [
        "",
        "# Credentials are never stored here, because this file is meant to be readable",
        "# and is easy to commit by accident. Supply them out of band instead:",
        "#   AWS      - set aws_profile above, or use the standard credential chain",
        f"#   Git hosts - environment only: {secret_envs}",
        "",
    ]
    return "\n".join(header + scalars + tables + footer)


class RepoConfig(BaseSettings):
    """Configuration for a single repository to ingest."""

    repo_url: str = Field(..., description="Git repository URL")
    space_id: str = Field(..., description="Unique space ID for this repo")
    branch: str = Field(default="main", description="Git branch to process")
    language: Optional[str] = Field(None, description="Primary language (auto-detect if None)")
    exclude_patterns: List[str] = Field(default_factory=lambda: ["node_modules", "venv", ".git", "dist", "build"],
        description="Patterns to exclude from parsing"
    )
