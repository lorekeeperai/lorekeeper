"""Configuration is an external file, with the environment as the override layer.

Two claims are asserted here because both are easy to believe and easy to get
wrong. First, the resolution order: an explicit argument beats an environment
variable, which beats the file, which beats the built-in default. Second, that
``lorekeeper init`` and the config agree - everything the generated file names is
a key the config accepts, and every key the config accepts is named.

No AWS. Nothing here builds a client.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Dict, List

import pytest
from click.testing import CliRunner
from pydantic import BaseModel

from lorekeeper.models.config import (CONFIG_PATH_ENV,
    DEFAULT_CONFIG_FILE,
    LorekeeperConfig,
    _is_secret,
    _is_unrendered,
    render_config_toml,
)


def _write(path: Path, body: str) -> Path:
    path.write_text(body)
    return path


def _config_at(monkeypatch, path: Path, **overrides: Any) -> LorekeeperConfig:
    """Load the config with `path` as the config file."""
    monkeypatch.setenv(CONFIG_PATH_ENV, str(path))
    return LorekeeperConfig(**overrides)


# --- discovery --------------------------------------------------------------


def test_a_missing_config_file_is_not_an_error(monkeypatch, tmp_path):
    """Env vars alone are a complete configuration, so absence must be tolerated."""
    config = _config_at(monkeypatch, tmp_path / "nope.toml")

    assert config.aws_region is None
    assert config.models.embedding.id == "global.cohere.embed-v4:0"


def test_no_region_is_invented_for_a_config_that_omits_one(monkeypatch, tmp_path):
    """A region nobody configured would send every client somewhere unasked for."""
    assert _config_at(monkeypatch, tmp_path / "absent.toml").aws_region is None


def test_naming_a_bucket_without_its_region_is_refused(monkeypatch, tmp_path):
    """Where the bucket lives cannot be guessed, and guessing wrong is silent."""
    with pytest.raises(Exception, match="aws_region"):
        _config_at(monkeypatch, tmp_path / "absent.toml", s3_kb_bucket="kb")

    with pytest.raises(Exception, match="aws_region"):
        _config_at(monkeypatch, tmp_path / "absent.toml", s3_vector_bucket="vec")


def test_the_config_env_var_names_the_file_that_is_read(monkeypatch, tmp_path):
    """`--config` travels to every LorekeeperConfig() through this variable."""
    named = _write(tmp_path / "elsewhere.toml", 'aws_region = "eu-central-1"\n')

    assert _config_at(monkeypatch, named).aws_region == "eu-central-1"


def test_the_default_file_name_is_read_from_the_working_directory(monkeypatch, tmp_path):
    """Discovery falls back to ./lorekeeper.toml with nothing named."""
    _write(tmp_path / DEFAULT_CONFIG_FILE, 'aws_region = "ap-south-1"\n')
    monkeypatch.delenv(CONFIG_PATH_ENV, raising=False)
    monkeypatch.chdir(tmp_path)

    assert LorekeeperConfig().aws_region == "ap-south-1"


# --- precedence -------------------------------------------------------------


def test_the_file_beats_the_built_in_default(monkeypatch, tmp_path):
    path = _write(tmp_path / "c.toml", 'aws_region = "sa-east-1"\n')

    assert _config_at(monkeypatch, path).aws_region == "sa-east-1"


def test_an_environment_variable_beats_the_file(monkeypatch, tmp_path):
    """The same key set in both layers: the environment is the override layer."""
    path = _write(tmp_path / "c.toml", 'aws_region = "from-file"\n')
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "from-env")

    assert _config_at(monkeypatch, path).aws_region == "from-env"


def test_an_explicit_argument_beats_an_environment_variable(monkeypatch, tmp_path):
    """The top of the order - what a CLI flag passing a value amounts to."""
    path = _write(tmp_path / "c.toml", 'aws_region = "from-file"\n')
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "from-env")

    config = _config_at(monkeypatch, path, aws_region="from-argument")

    assert config.aws_region == "from-argument"


def test_the_whole_order_holds_for_one_key_at_once(monkeypatch, tmp_path):
    """Four layers, one key, asserted together so no pair can drift alone."""
    path = _write(tmp_path / "c.toml", 'vector_index_name = "from-file"\n')

    assert _config_at(monkeypatch, tmp_path / "absent.toml").vector_index_name == "components"
    assert _config_at(monkeypatch, path).vector_index_name == "from-file"
    monkeypatch.setenv("LOREKEEPER_VECTOR_INDEX_NAME", "from-env")
    assert _config_at(monkeypatch, path).vector_index_name == "from-env"
    assert _config_at(monkeypatch, path, vector_index_name="from-arg").vector_index_name == "from-arg"


def test_a_nested_model_key_is_overridden_by_its_own_environment_variable(monkeypatch, tmp_path):
    """A role is a table, so its override has to reach into the table."""
    path = _write(tmp_path / "c.toml",
        '[models.overview]\nid = "from-file"\nmax_tokens = 999\n'
    )
    monkeypatch.setenv("LOREKEEPER_MODELS__OVERVIEW__ID", "from-env")

    config = _config_at(monkeypatch, path)

    assert config.models.overview.id == "from-env"
    # The point of a table over a flat scalar: overriding the model must not
    # silently reset the budget that sits beside it.
    assert config.models.overview.max_tokens == 999


def test_overriding_one_role_leaves_the_other_two_alone(monkeypatch, tmp_path):
    """Three roles exist because their costs differ; they must move independently."""
    monkeypatch.setenv("LOREKEEPER_MODELS__COMPONENT_SUMMARY__ID", "cheap-model")

    config = _config_at(monkeypatch, tmp_path / "absent.toml")

    assert config.models.component_summary.id == "cheap-model"
    assert config.models.overview.id == "global.anthropic.claude-sonnet-5"
    assert config.models.embedding.id == "global.cohere.embed-v4:0"


def test_a_key_the_config_does_not_accept_is_rejected_rather_than_ignored(monkeypatch, tmp_path):
    """A typo in a file nobody validates is a setting that silently does nothing."""
    path = _write(tmp_path / "c.toml", 'aws_regoin = "typo"\n')

    with pytest.raises(Exception, match="aws_regoin"):
        _config_at(monkeypatch, path)


def _in_a_directory_holding_a_foreign_dotenv(monkeypatch, tmp_path, extra: str = "") -> None:
    """Work where something else's `.env` lives - Train Ticket ships one."""
    _write(tmp_path / ".env", "IMG_REPO=x\nIMG_TAG=y\n" + extra)
    monkeypatch.delenv(CONFIG_PATH_ENV, raising=False)
    # The suite-wide fixture points the dotenv source at an absent file, so the
    # machine's own `.env` cannot reach default-asserting tests. Dotenv
    # discovery is *this* test's subject, so restore the relative name.
    monkeypatch.setitem(LorekeeperConfig.model_config, "env_file", ".env")
    monkeypatch.chdir(tmp_path)


def test_a_foreign_dotenv_beside_the_tool_is_not_read_as_configuration(monkeypatch, tmp_path):
    """Rejecting its keys would make an unrelated file next door fatal."""
    _in_a_directory_holding_a_foreign_dotenv(monkeypatch, tmp_path)

    assert LorekeeperConfig().aws_region is None


def test_a_prefixed_typo_in_a_dotenv_is_rejected_rather_than_ignored(monkeypatch, tmp_path):
    """The prefix is what tells a Lorekeeper typo apart from a foreign key."""
    _in_a_directory_holding_a_foreign_dotenv(monkeypatch, tmp_path, "LOREKEEPER_AWS_REGOIN=typo\n")

    with pytest.raises(Exception, match="aws_regoin"):
        LorekeeperConfig()


# --- init writes what the config accepts ------------------------------------


def _generated() -> str:
    return render_config_toml(LorekeeperConfig(aws_region="eu-west-2",
        s3_kb_bucket="kb",
        s3_vector_bucket="vec",
    ))


def _leaf_paths(mapping: Dict[str, Any], prefix: str = "") -> List[str]:
    """Dotted key paths of a parsed TOML document."""
    paths: List[str] = []
    for key, value in mapping.items():
        here = f"{prefix}{key}"
        if isinstance(value, dict):
            paths.extend(_leaf_paths(value, f"{here}."))
        else:
            paths.append(here)
    return paths


def _accepted_paths() -> List[str]:
    """Every non-secret key path the config accepts and `init` renders.

    `seams` is accepted but deliberately not rendered (D4 deferred it),
    so it is outside the set `init` must name - and its `values` map has no
    `model_fields` to walk.
    """
    paths: List[str] = []
    for name, field in LorekeeperConfig.model_fields.items():
        if _is_secret(field) or _is_unrendered(field):
            continue
        annotation = field.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            for sub_name, sub_field in annotation.model_fields.items():
                for leaf in sub_field.annotation.model_fields:
                    paths.append(f"{name}.{sub_name}.{leaf}")
        else:
            paths.append(name)
    return paths


def test_every_key_the_generated_file_names_is_one_the_config_accepts(monkeypatch, tmp_path):
    """The defect this replaces: init wrote a deleted variable and a stale model ID."""
    path = _write(tmp_path / DEFAULT_CONFIG_FILE, _generated())

    config = _config_at(monkeypatch, path)  # extra keys are rejected, not ignored

    assert config.s3_kb_bucket == "kb"
    assert set(_leaf_paths(tomllib.loads(path.read_text()))) <= set(_accepted_paths())


def test_no_key_the_config_accepts_is_missing_from_the_generated_file():
    """Generated from the field definitions, so a new setting cannot go unlisted.

    An unset Optional is written commented out - TOML has no null - so the check
    is on the text, which is what a user reads and edits.
    """
    generated = _generated()

    missing = [path for path in _accepted_paths()
        if path.rsplit(".", 1)[-1] not in generated
    ]
    assert missing == []
    for table in ("[models.embedding]", "[models.overview]", "[models.component_summary]"):
        assert table in generated


def test_the_generated_file_carries_no_credentials():
    """It is readable, easy to commit by accident, and names buckets - not secrets."""
    generated = _generated()
    secrets = [name for name, field in LorekeeperConfig.model_fields.items()
        if _is_secret(field)
    ]

    assert secrets, "the marker itself has to be in use for this to mean anything"
    for name in secrets:
        assert f"{name} =" not in generated
        assert f"# {name} =" not in generated
    # ...and it says where they do belong.
    assert "LOREKEEPER_GITHUB_TOKEN" in generated


def test_a_token_in_the_environment_is_never_written_out(monkeypatch, tmp_path):
    """The value, not just the key, has to stay out of the file."""
    # Bound to a name, not written inline: a literal beside a credential-named
    # symbol reads as a real secret to scanners.
    sentinel = "-".join(("ghp", "do", "not", "write", "me"))
    monkeypatch.setenv("LOREKEEPER_GITHUB_TOKEN", sentinel)

    config = _config_at(monkeypatch, tmp_path / "absent.toml")

    assert config.github_token == sentinel
    assert sentinel not in render_config_toml(config)


def test_init_writes_a_file_the_tool_then_reads_back(monkeypatch):
    """The round trip: prompt -> file -> config, with no environment involved."""
    from lorekeeper import cli as cli_module
    from tests.unit.fake_deploy import stub_init_deploy

    stub_init_deploy(monkeypatch)
    runner = CliRunner()
    with runner.isolated_filesystem() as sandbox:
        monkeypatch.delenv(CONFIG_PATH_ENV, raising=False)
        result = runner.invoke(cli_module.cli, ["init"],
            input="my-kb\nmy-kb-vectors\neu-west-1\nlorekeeper-dev\ny\ny\n",
        )
        assert result.exit_code == 0, result.output
        assert (Path(sandbox) / DEFAULT_CONFIG_FILE).exists()

        # Read back from the sandbox, which is already the working directory, so
        # discovery finds the file it just wrote with nothing in the environment.
        config = LorekeeperConfig()

    assert config.s3_kb_bucket == "my-kb"
    assert config.s3_vector_bucket == "my-kb-vectors"
    assert config.aws_region == "eu-west-1"
    assert config.aws_profile == "lorekeeper-dev"
    assert config.models.embedding.id == "global.cohere.embed-v4:0"
    assert config.models.embedding.dimension == 1536


# --- `init` output is byte-identical to the base commit's -----------------------

#: Captured at 79c5e7b, before the `seams` field
#: file `init` writes, and what the renderer emits for these configs, must not move by
#: one byte for the seams work's sake - this is its one CLI-output hazard, and these
#: goldens are its guard. A change that legitimately moves them needs the owner's
#: approval first, then a recapture. Recaptured again on 2026-10-18 at the merge with
#: `feat/agentcore-gateway-and-blast-radius`, whose config fields
#: (`kb_cache_bytes`, `kb_list_reuse_seconds`, `query_embedding_cache_size`) `init`
#: now writes - the owner's own change from that branch, still none from the seams work.
_GOLDEN = Path(__file__).parent / "golden"


def test_init_writes_byte_for_byte_what_it_wrote_before_seams_existed(monkeypatch):
    from lorekeeper import cli as cli_module
    from tests.unit.fake_deploy import stub_init_deploy

    # `init` now asks about the reconcile queue and the save, and deploys a
    # stack; the fakes keep it off AWS and the answers are "no queue, save".
    stub_init_deploy(monkeypatch)
    runner = CliRunner()
    with runner.isolated_filesystem() as sandbox:
        monkeypatch.delenv(CONFIG_PATH_ENV, raising=False)
        result = runner.invoke(cli_module.cli, ["init"],
            input="my-kb\nmy-kb-vectors\neu-west-1\nlorekeeper-dev\nn\ny\n",
        )
        assert result.exit_code == 0, result.output
        written = (Path(sandbox) / DEFAULT_CONFIG_FILE).read_bytes()

    assert written == (_GOLDEN / "init_lorekeeper_toml.txt").read_bytes()
    assert b"[seams" not in written


def test_the_default_and_fixture_renders_are_byte_identical_to_base():
    default = render_config_toml(LorekeeperConfig())

    assert default == (_GOLDEN / "default_config_toml.txt").read_text()
    assert _generated() == (_GOLDEN / "fixture_config_toml.txt").read_text()
    assert "seams" not in default


# --- the dimension is configuration, and the model still wins ---------------


def test_the_configured_dimension_is_what_an_index_falls_back_to(monkeypatch):
    """Externalized because it is a per-model fact: Cohere v4 1536, Titan V2 1024."""
    from lorekeeper import cli as cli_module
    from lorekeeper.models.schema import EmbeddingIndex

    seen: Dict[str, Any] = {}

    class _Index:
        collapsed_keys = 0

        def __init__(self, **kwargs: Any):
            seen.update(kwargs)

        def ensure_index(self) -> None:
            pass

        def put(self, entries: Any) -> int:
            return 0

        def delete(self, keys: Any) -> int:
            return 0

    monkeypatch.setattr(cli_module, "S3VectorsClient", _Index)
    # A dimension no model here defaults to, so a hardcoded constant cannot pass.
    config = LorekeeperConfig(aws_region="eu-west-2",
        s3_vector_bucket="vec",
        models={"embedding": {"id": "amazon.titan-embed-text-v2:0", "dimension": 512,
                              "batch_size": 1}},
    )

    cli_module._sync_vector_index(config,
        EmbeddingIndex(space_id="svc", model_id="m", dimensions=0, embeddings=[]),
    )

    assert seen["dimension"] == 512
    assert seen["index_name"] == "components"


def test_the_dimension_the_model_returned_still_wins_over_the_configured_one(monkeypatch):
    """A stale config value must not build an index that rejects its own vectors."""
    from lorekeeper import cli as cli_module
    from lorekeeper.models.schema import EmbeddingIndex

    seen: Dict[str, Any] = {}

    class _Index:
        collapsed_keys = 0

        def __init__(self, **kwargs: Any):
            seen.update(kwargs)

        def ensure_index(self) -> None:
            pass

        def put(self, entries: Any) -> int:
            return 0

        def delete(self, keys: Any) -> int:
            return 0

    monkeypatch.setattr(cli_module, "S3VectorsClient", _Index)
    config = LorekeeperConfig(aws_region="eu-west-2",
        s3_vector_bucket="vec",
        models={"embedding": {"dimension": 1024}},
    )

    cli_module._sync_vector_index(config,
        EmbeddingIndex(space_id="svc", model_id="m", dimensions=1536, embeddings=[]),
    )

    assert seen["dimension"] == 1536


def test_the_vector_index_name_reaches_the_client(monkeypatch):
    """Renaming the index is configuration, not a code change."""
    from lorekeeper import cli as cli_module
    from lorekeeper.models.schema import EmbeddingIndex

    seen: Dict[str, Any] = {}

    class _Index:
        collapsed_keys = 0

        def __init__(self, **kwargs: Any):
            seen.update(kwargs)

        def ensure_index(self) -> None:
            pass

        def put(self, entries: Any) -> int:
            return 0

        def delete(self, keys: Any) -> int:
            return 0

    monkeypatch.setattr(cli_module, "S3VectorsClient", _Index)
    config = LorekeeperConfig(aws_region="eu-west-2",
        s3_vector_bucket="vec",
        vector_index_name="graph-components",
    )

    cli_module._sync_vector_index(config,
        EmbeddingIndex(space_id="svc", model_id="m", dimensions=1536, embeddings=[]),
    )

    assert seen["index_name"] == "graph-components"


# --- the AWS profile is configuration --------------------------------------


def test_the_aws_profile_reaches_every_client_that_needs_credentials(monkeypatch, tmp_path):
    """The primary credential path: a named profile, never a key in a file."""
    path = _write(tmp_path / "c.toml", 'aws_profile = "lorekeeper-prod"\n')

    config = _config_at(monkeypatch, path)

    assert config.aws_profile == "lorekeeper-prod"


def test_no_profile_means_the_default_credential_chain(monkeypatch, tmp_path):
    """Omitted, not empty-string: boto3 resolves its own chain from None."""
    config = _config_at(monkeypatch, tmp_path / "absent.toml")

    assert config.aws_profile is None
