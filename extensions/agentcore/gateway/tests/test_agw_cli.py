"""
cli.py through ``click.testing.CliRunner``, with a fake session and fake siblings.

Hermetic: the module-level ``SESSION_FACTORY`` is replaced by one that hands out a session whose
``client(name)`` returns small in-memory fakes, and the sibling modules the commands import lazily
(``image``, ``template``, ``client_config``, ``smoke`` - written in parallel) are
injected into ``sys.modules`` so these tests neither need them nor touch Docker or the network.
``stack.py`` runs for real against the fake CloudFormation client, so the wiring between the CLI
and the create-or-update logic is what is tested.
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from botocore.exceptions import ClientError
from click.testing import CliRunner

from extensions.agentcore.gateway import cli as cli_mod
from lorekeeper.models.config import CONFIG_PATH_ENV, LorekeeperConfig

STACK = "lorekeeper-agentcore-gateway"
ACCOUNT = "123456789012"
IMAGE_URI = f"{ACCOUNT}.dkr.ecr.us-east-1.amazonaws.com/lorekeeper-agentcore-gateway:abc1234"
CHANGE_SET_ID = f"arn:aws:cloudformation:us-east-1:{ACCOUNT}:changeSet/lorekeeper-x/1a1a"
OUTPUTS = {
    "GatewayUrl": "https://gw-1.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp",
    "GatewayArn": f"arn:aws:bedrock-agentcore:us-east-1:{ACCOUNT}:gateway/gw-1",
    "GatewayId": "gw-1",
    "RuntimeArn": f"arn:aws:bedrock-agentcore:us-east-1:{ACCOUNT}:runtime/rt-1",
    "RuntimeId": "rt-1",
    "RuntimeMcpUrl": "https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/x/invocations",
    "RuntimeExecutionRoleArn": f"arn:aws:iam::{ACCOUNT}:role/lorekeeper-runtime",
    "GatewayServiceRoleArn": f"arn:aws:iam::{ACCOUNT}:role/lorekeeper-gateway",
    "InboundAuthMode": "AWS_IAM",
}
ALL_PARAMETERS = (
    "ImageUri", "RuntimeName", "GatewayName", "TargetName", "KbBucket", "VectorBucket",
    "VectorIndexName", "EmbeddingModelId", "EmbeddingDimension", "InboundAuthMode",
    "JwtDiscoveryUrl", "JwtAllowedClients", "JwtAllowedAudience", "SearchType", "LogLevel",
)
COMMANDS = ("deploy", "build", "push", "status", "outputs", "client-config", "smoke", "sync",
            "destroy")
TEMPLATE = "AWSTemplateFormatVersion: '2010-09-09'\n"


# --- fakes ------------------------------------------------------------------------------------


class _Waiter:
    def wait(self, **kwargs: Any) -> None:
        return None


class FakeCloudFormation:
    """Enough of the CloudFormation API for stack.py; records every call by name."""

    def __init__(self, status: str | None = None, outputs: dict[str, str] | None = None,
                 change_set_status: str = "CREATE_COMPLETE", reason: str | None = None) -> None:
        self.status = status
        self.outputs = dict(outputs or {})
        self.change_set_status = change_set_status
        self.reason = reason
        self.calls: list[str] = []
        self.create_change_set_kwargs: dict[str, Any] = {}

    def describe_stacks(self, StackName: str) -> dict[str, Any]:
        self.calls.append("describe_stacks")
        if self.status is None:
            raise ClientError({"Error": {"Code": "ValidationError",
                                         "Message": f"Stack with id {StackName} does not exist"}},
                              "DescribeStacks")
        return {"Stacks": [{
            "StackName": StackName,
            "StackStatus": self.status,
            "Outputs": [{"OutputKey": k, "OutputValue": v} for k, v in self.outputs.items()],
        }]}

    def create_change_set(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append("create_change_set")
        self.create_change_set_kwargs = kwargs
        return {"Id": CHANGE_SET_ID, "StackId": f"arn:aws:cloudformation:us-east-1:{ACCOUNT}:stack/x/1"}

    def describe_change_set(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append("describe_change_set")
        response: dict[str, Any] = {"Status": self.change_set_status}
        if self.reason:
            response["StatusReason"] = self.reason
        return response

    def delete_change_set(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append("delete_change_set")
        return {}

    def execute_change_set(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append("execute_change_set")
        self.status = "CREATE_COMPLETE" if self.status is None else "UPDATE_COMPLETE"
        self.outputs = dict(OUTPUTS)
        return {}

    def delete_stack(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append("delete_stack")
        return {}

    def get_waiter(self, name: str) -> _Waiter:
        self.calls.append(f"waiter:{name}")
        return _Waiter()

    def describe_stack_events(self, **kwargs: Any) -> dict[str, Any]:
        return {"StackEvents": []}


class FakeSts:
    def __init__(self) -> None:
        self.calls = 0

    def get_caller_identity(self) -> dict[str, str]:
        self.calls += 1
        return {"Account": ACCOUNT, "Arn": f"arn:aws:iam::{ACCOUNT}:user/operator"}


class FakeEcr:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def describe_repositories(self, repositoryNames: list[str]) -> dict[str, Any]:
        self.calls.append("describe_repositories")
        return {"repositories": [{
            "repositoryName": repositoryNames[0],
            "repositoryUri": f"{ACCOUNT}.dkr.ecr.us-east-1.amazonaws.com/{repositoryNames[0]}",
        }]}


class FakeControl:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[str] = []
        # Target synchronization: statuses are consumed per poll, the last one sticks.
        self.target_statuses: list[str] = ["READY"]

    def _maybe_fail(self, operation: str) -> None:
        if self.fail:
            raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "no control"}},
                              operation)

    def get_agent_runtime(self, agentRuntimeId: str) -> dict[str, Any]:
        self.calls.append(f"get_agent_runtime:{agentRuntimeId}")
        self._maybe_fail("GetAgentRuntime")
        return {"agentRuntimeId": agentRuntimeId, "status": "READY"}

    def get_gateway(self, gatewayIdentifier: str) -> dict[str, Any]:
        self.calls.append(f"get_gateway:{gatewayIdentifier}")
        self._maybe_fail("GetGateway")
        return {"gatewayId": gatewayIdentifier, "status": "READY"}

    def list_gateway_targets(self, gatewayIdentifier: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(f"list_gateway_targets:{gatewayIdentifier}")
        self._maybe_fail("ListGatewayTargets")
        return {"items": [{"targetId": "t-1", "name": "lorekeeper-mcp", "status": "READY"}]}

    def synchronize_gateway_targets(self, gatewayIdentifier: str, targetIdList: list[str]
                                    ) -> dict[str, Any]:
        self.calls.append(f"synchronize_gateway_targets:{gatewayIdentifier}:{','.join(targetIdList)}")
        self._maybe_fail("SynchronizeGatewayTargets")
        return {"targets": [{"targetId": t, "status": "SYNCHRONIZING"} for t in targetIdList]}

    def get_gateway_target(self, gatewayIdentifier: str, targetId: str) -> dict[str, Any]:
        self.calls.append(f"get_gateway_target:{targetId}")
        self._maybe_fail("GetGatewayTarget")
        queue = self.target_statuses
        status = queue.pop(0) if len(queue) > 1 else queue[0]
        return {"targetId": targetId, "name": "lorekeeper-mcp", "status": status}


class FakeSession:
    def __init__(self, clients: dict[str, Any], region_name: str | None = None,
                 profile_name: str | None = None) -> None:
        self.clients = clients
        self.region_name = region_name
        self.profile_name = profile_name
        self.requested: list[str] = []

    def client(self, name: str, **kwargs: Any) -> Any:
        self.requested.append(name)
        return self.clients[name]


# --- fixtures ---------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(CONFIG_PATH_ENV, str(tmp_path / "absent.toml"))
    for field in LorekeeperConfig.model_fields:
        monkeypatch.delenv(f"LOREKEEPER_{field.upper()}", raising=False)
    for name in list(os.environ):
        if name.startswith(("LOREKEEPER_AGENTCORE_", "LOREKEEPER_MODELS__")):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(LorekeeperConfig.model_config, "env_file", str(tmp_path / "absent.env"))
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_KB_BUCKET", "demo-kb")


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    cfn = FakeCloudFormation()
    clients: dict[str, Any] = {
        "cloudformation": cfn,
        "sts": FakeSts(),
        "ecr": FakeEcr(),
        "bedrock-agentcore-control": FakeControl(),
    }
    sessions: list[FakeSession] = []

    def factory(**kwargs: Any) -> FakeSession:
        session = FakeSession(clients, **kwargs)
        sessions.append(session)
        return session

    monkeypatch.setattr(cli_mod, "SESSION_FACTORY", factory)
    return SimpleNamespace(cfn=cfn, clients=clients, sessions=sessions)


def _install(monkeypatch: pytest.MonkeyPatch, name: str, **attributes: Any) -> types.ModuleType:
    module = types.ModuleType(f"extensions.agentcore.gateway.{name}")
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


@pytest.fixture
def fake_image(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    calls: list[tuple[str, Any]] = []

    class DockerError(RuntimeError):
        pass

    def resolve_image_tag(repo_root: Path, **kwargs: Any) -> str:
        calls.append(("resolve_image_tag", repo_root))
        return "abc1234"

    def image_uri(account: str, region: str, repository: str, tag: str) -> str:
        return f"{account}.dkr.ecr.{region}.amazonaws.com/{repository}:{tag}"

    def ecr_login(ecr_client: Any, registry: str, **kwargs: Any) -> None:
        calls.append(("ecr_login", registry))

    def build_image(repo_root: Path, uri: str, **kwargs: Any) -> None:
        calls.append(("build_image", uri))

    def push_image(uri: str, **kwargs: Any) -> None:
        calls.append(("push_image", uri))

    return _install(monkeypatch, "image", calls=calls, DockerError=DockerError,
                    resolve_image_tag=resolve_image_tag, image_uri=image_uri, ecr_login=ecr_login,
                    build_image=build_image, push_image=push_image)


@pytest.fixture
def fake_template(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    return _install(monkeypatch, "template", template_body=lambda: TEMPLATE,
                    PARAMETERS=ALL_PARAMETERS)


@pytest.fixture
def fake_client_config(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    def render_mcp_json(gateway_url: str, region: str, *, server_name: str = "lorekeeper",
                        profile: str | None = None) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "command": "uvx",
            "args": ["mcp-proxy-for-aws@latest", gateway_url, "--service", "bedrock-agentcore",
                     "--region", region],
        }
        if profile:
            entry["env"] = {"AWS_PROFILE": profile}
        return {"mcpServers": {server_name: entry}}

    def render_claude_mcp_add(gateway_url: str, region: str, *, server_name: str,
                              scope: str = "project", profile: str | None = None) -> str:
        prefix = f"AWS_PROFILE={profile} " if profile else ""
        return (f"{prefix}claude mcp add --transport stdio --scope {scope} {server_name} -- "
                f"uvx mcp-proxy-for-aws@latest {gateway_url} --service bedrock-agentcore "
                f"--region {region}")

    def render_caller_policy(gateway_arn: str) -> dict[str, Any]:
        return {"Version": "2012-10-17", "Statement": [{
            "Effect": "Allow", "Action": "bedrock-agentcore:InvokeGateway", "Resource": gateway_arn,
        }]}

    return _install(monkeypatch, "client_config", render_mcp_json=render_mcp_json,
                    render_claude_mcp_add=render_claude_mcp_add,
                    render_caller_policy=render_caller_policy)


@pytest.fixture
def fake_smoke(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    calls: list[dict[str, Any]] = []
    missing: list[str] = []

    def check(gateway_url: str, region: str, expected: set[str], **kwargs: Any) -> list[str]:
        calls.append({"gateway_url": gateway_url, "region": region, "expected": set(expected),
                      **kwargs})
        return list(missing)

    return _install(monkeypatch, "smoke", check=check, calls=calls, missing=missing)


def _run(*args: str) -> Any:
    return CliRunner().invoke(cli_mod.cli, list(args))


def _deployed(fakes: SimpleNamespace, inbound: str = "AWS_IAM") -> None:
    fakes.cfn.status = "CREATE_COMPLETE"
    fakes.cfn.outputs = {**OUTPUTS, "InboundAuthMode": inbound}


# --- group ------------------------------------------------------------------------------------


def test_help_lists_every_command() -> None:
    result = _run("--help")
    assert result.exit_code == 0, result.output
    for command in COMMANDS:
        assert f"  {command}" in result.output, command
    assert "--region" in result.output and "--profile" in result.output


def test_deploy_help_works_through_the_group_callback(fakes: SimpleNamespace) -> None:
    result = _run("deploy", "--help")
    assert result.exit_code == 0, result.output
    for flag in ("--skip-build", "--image-uri", "--image-tag", "--dry-run", "--no-wait"):
        assert flag in result.output, flag


def test_region_and_profile_options_reach_the_session(fakes: SimpleNamespace) -> None:
    result = _run("--region", "eu-west-1", "--profile", "lore", "status")
    assert result.exit_code == 0, result.output
    session = fakes.sessions[0]
    assert (session.region_name, session.profile_name) == ("eu-west-1", "lore")


def test_region_comes_from_the_environment_when_not_given(
    fakes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_REGION", "ap-south-1")
    result = _run("status")
    assert result.exit_code == 0, result.output
    assert fakes.sessions[0].region_name == "ap-south-1"
    assert fakes.sessions[0].profile_name is None


def test_the_hosts_lorekeeper_region_is_the_fallback(
    fakes: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "eu-central-1")
    result = _run("status")
    assert result.exit_code == 0, result.output
    assert fakes.sessions[0].region_name == "eu-central-1"


# --- deploy -----------------------------------------------------------------------------------


def test_dry_run_prints_every_parameter_and_never_executes(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    result = _run("deploy", "--dry-run", "--skip-build", "--image-uri", IMAGE_URI)

    assert result.exit_code == 0, result.output
    for name in ALL_PARAMETERS:
        assert name in result.output, name
    assert IMAGE_URI in result.output
    assert "demo-kb" in result.output
    assert "AWS_IAM" in result.output
    assert CHANGE_SET_ID in result.output
    assert "describe-change-set" in result.output
    assert "create_change_set" in fakes.cfn.calls
    assert "execute_change_set" not in fakes.cfn.calls
    assert fake_image.calls == []  # --skip-build: no login, build or push
    sent = {p["ParameterKey"]: p["ParameterValue"]
            for p in fakes.cfn.create_change_set_kwargs["Parameters"]}
    assert sent["ImageUri"] == IMAGE_URI
    assert sent["KbBucket"] == "demo-kb"
    assert set(sent) == set(ALL_PARAMETERS)
    assert fakes.cfn.create_change_set_kwargs["TemplateBody"] == TEMPLATE


def test_dry_run_reports_when_nothing_would_change(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    _deployed(fakes)
    fakes.cfn.change_set_status = "FAILED"
    fakes.cfn.reason = "The submitted information didn't contain changes."

    result = _run("deploy", "--dry-run", "--skip-build", "--image-uri", IMAGE_URI)

    assert result.exit_code == 0, result.output
    assert "No changes" in result.output
    assert "delete_change_set" in fakes.cfn.calls
    assert "execute_change_set" not in fakes.cfn.calls


def test_deploy_builds_pushes_and_creates_the_stack(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    result = _run("deploy")

    assert result.exit_code == 0, result.output
    assert [name for name, _ in fake_image.calls] == [
        "resolve_image_tag", "ecr_login", "build_image", "push_image",
    ]
    assert fake_image.calls[1][1] == f"{ACCOUNT}.dkr.ecr.us-east-1.amazonaws.com"
    assert fake_image.calls[2][1] == IMAGE_URI
    assert fakes.clients["ecr"].calls == ["describe_repositories"]
    assert "execute_change_set" in fakes.cfn.calls
    assert "waiter:stack_create_complete" in fakes.cfn.calls
    assert "created" in result.output
    assert OUTPUTS["GatewayUrl"] in result.output
    assert "client-config" in result.output and "smoke" in result.output


def test_deploy_updates_an_existing_stack(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    _deployed(fakes)
    result = _run("deploy", "--skip-build")
    assert result.exit_code == 0, result.output
    assert fakes.cfn.create_change_set_kwargs["ChangeSetType"] == "UPDATE"
    assert "waiter:stack_update_complete" in fakes.cfn.calls
    assert "updated" in result.output


def test_skip_build_deploys_the_current_tag_without_touching_docker_or_ecr(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    result = _run("deploy", "--skip-build")
    assert result.exit_code == 0, result.output
    assert [name for name, _ in fake_image.calls] == ["resolve_image_tag"]
    assert fakes.clients["ecr"].calls == []
    sent = {p["ParameterKey"]: p["ParameterValue"]
            for p in fakes.cfn.create_change_set_kwargs["Parameters"]}
    assert sent["ImageUri"] == IMAGE_URI


def test_image_tag_flag_wins_over_the_derived_tag(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    result = _run("deploy", "--skip-build", "--image-tag", "v2")
    assert result.exit_code == 0, result.output
    sent = {p["ParameterKey"]: p["ParameterValue"]
            for p in fakes.cfn.create_change_set_kwargs["Parameters"]}
    assert sent["ImageUri"].endswith(":v2")
    assert fake_image.calls == []  # nothing to derive


def test_image_tag_env_is_used_when_no_flag(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOREKEEPER_AGENTCORE_IMAGE_TAG", "pinned")
    result = _run("deploy", "--skip-build")
    assert result.exit_code == 0, result.output
    sent = {p["ParameterKey"]: p["ParameterValue"]
            for p in fakes.cfn.create_change_set_kwargs["Parameters"]}
    assert sent["ImageUri"].endswith(":pinned")


def test_no_wait_returns_after_execute(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    result = _run("deploy", "--skip-build", "--no-wait")
    assert result.exit_code == 0, result.output
    assert "execute_change_set" in fakes.cfn.calls
    assert not any(call.startswith("waiter:") for call in fakes.cfn.calls)
    assert "status" in result.output


def test_a_failed_change_set_exits_1_with_the_reason_on_stderr(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    fakes.cfn.change_set_status = "FAILED"
    fakes.cfn.reason = "Parameter 'ImageUri' must be an ECR image in this account"

    result = _run("deploy", "--skip-build", "--image-uri", IMAGE_URI)

    assert result.exit_code == 1
    assert "must be an ECR image" in result.stderr
    assert "must be an ECR image" not in result.stdout
    assert "execute_change_set" not in fakes.cfn.calls


def test_a_missing_kb_bucket_fails_before_any_aws_call(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LOREKEEPER_AGENTCORE_KB_BUCKET")

    result = _run("deploy", "--skip-build", "--image-uri", IMAGE_URI)

    assert result.exit_code == 1
    assert "LOREKEEPER_AGENTCORE_KB_BUCKET" in result.stderr
    assert "LOREKEEPER_S3_KB_BUCKET" in result.stderr
    assert fakes.cfn.calls == []
    assert fakes.clients["sts"].calls == 0
    assert fake_image.calls == []


def test_a_docker_failure_exits_1_with_its_message(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    def failing_build(repo_root: Path, uri: str, **kwargs: Any) -> None:
        raise fake_image.DockerError("docker build exited with status 1: no space left")

    fake_image.build_image = failing_build

    result = _run("deploy")

    assert result.exit_code == 1
    assert "no space left" in result.stderr
    assert fakes.cfn.calls == []  # nothing reached CloudFormation


def test_a_missing_sibling_module_is_a_clean_error(
    fakes: SimpleNamespace, fake_template: types.ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "extensions.agentcore.gateway.image", None)
    result = _run("deploy", "--skip-build")
    assert result.exit_code == 1
    assert "image" in result.stderr


# --- build / push -----------------------------------------------------------------------------


def test_build_prints_the_uri_and_does_not_push(
    fakes: SimpleNamespace, fake_image: types.ModuleType,
) -> None:
    result = _run("build")
    assert result.exit_code == 0, result.output
    assert [name for name, _ in fake_image.calls] == ["resolve_image_tag", "build_image"]
    assert result.output.strip().endswith(IMAGE_URI)
    assert fakes.clients["ecr"].calls == []


def test_push_ensures_the_repository_logs_in_and_pushes(
    fakes: SimpleNamespace, fake_image: types.ModuleType,
) -> None:
    result = _run("push", "--image-tag", "v3")
    assert result.exit_code == 0, result.output
    assert [name for name, _ in fake_image.calls] == ["ecr_login", "push_image"]
    assert fake_image.calls[1][1].endswith(":v3")
    assert fakes.clients["ecr"].calls == ["describe_repositories"]
    assert ":v3" in result.output


# --- status / outputs -------------------------------------------------------------------------


def test_status_reports_stack_runtime_and_gateway(fakes: SimpleNamespace) -> None:
    _deployed(fakes)
    result = _run("status")
    assert result.exit_code == 0, result.output
    assert "CREATE_COMPLETE" in result.output
    assert OUTPUTS["GatewayUrl"] in result.output
    assert result.output.count("READY") == 2
    control = fakes.clients["bedrock-agentcore-control"]
    assert control.calls == ["get_agent_runtime:rt-1", "get_gateway:gw-1"]


def test_status_tolerates_control_plane_errors(fakes: SimpleNamespace) -> None:
    _deployed(fakes)
    fakes.clients["bedrock-agentcore-control"] = FakeControl(fail=True)
    result = _run("status")
    assert result.exit_code == 0, result.output
    assert "CREATE_COMPLETE" in result.output
    assert "no control" in result.output


def test_status_when_not_deployed(fakes: SimpleNamespace) -> None:
    result = _run("status")
    assert result.exit_code == 0, result.output
    assert "not deployed" in result.output
    assert fakes.clients["bedrock-agentcore-control"].calls == []


def test_outputs_json_is_valid_json(fakes: SimpleNamespace) -> None:
    _deployed(fakes)
    result = _run("outputs", "--json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == OUTPUTS


def test_outputs_plain_lists_every_key_and_value(fakes: SimpleNamespace) -> None:
    _deployed(fakes)
    result = _run("outputs")
    assert result.exit_code == 0, result.output
    for key, value in OUTPUTS.items():
        assert key in result.output and value in result.output


def test_outputs_exits_1_when_the_stack_is_missing(fakes: SimpleNamespace) -> None:
    result = _run("outputs", "--json")
    assert result.exit_code == 1
    assert "does not exist" in result.stderr


# --- client-config ----------------------------------------------------------------------------


def test_client_config_prints_mcp_json_the_claude_line_and_the_policy(
    fakes: SimpleNamespace, fake_client_config: types.ModuleType,
) -> None:
    _deployed(fakes)
    result = _run("--profile", "lore", "client-config")
    assert result.exit_code == 0, result.output
    assert '"mcpServers"' in result.output
    assert '"lorekeeper"' in result.output
    assert OUTPUTS["GatewayUrl"] in result.output
    assert '"AWS_PROFILE": "lore"' in result.output
    assert "AWS_PROFILE=lore claude mcp add" in result.output  # the profile reaches both renderings
    assert "bedrock-agentcore:InvokeGateway" in result.output
    assert OUTPUTS["GatewayArn"] in result.output


def test_client_config_write_merges_into_an_existing_mcp_json(
    fakes: SimpleNamespace, fake_client_config: types.ModuleType, tmp_path: Path,
) -> None:
    _deployed(fakes)
    target = tmp_path / ".mcp.json"
    target.write_text(json.dumps({"mcpServers": {"other": {"command": "other"}}, "keep": 1}))

    result = _run("client-config", "--write", str(target), "--server-name", "lore-gw")

    assert result.exit_code == 0, result.output
    written = json.loads(target.read_text())
    assert written["keep"] == 1
    assert set(written["mcpServers"]) == {"other", "lore-gw"}
    assert OUTPUTS["GatewayUrl"] in written["mcpServers"]["lore-gw"]["args"]
    assert str(target) in result.output
    assert "claude mcp add" in result.output and "lore-gw" in result.output


def test_client_config_write_creates_a_new_file(
    fakes: SimpleNamespace, fake_client_config: types.ModuleType, tmp_path: Path,
) -> None:
    _deployed(fakes)
    target = tmp_path / "new" / ".mcp.json"
    target.parent.mkdir()
    result = _run("client-config", "--write", str(target))
    assert result.exit_code == 0, result.output
    assert set(json.loads(target.read_text())["mcpServers"]) == {"lorekeeper"}


def test_client_config_refuses_to_clobber_a_non_json_file(
    fakes: SimpleNamespace, fake_client_config: types.ModuleType, tmp_path: Path,
) -> None:
    _deployed(fakes)
    target = tmp_path / ".mcp.json"
    target.write_text("not json")
    result = _run("client-config", "--write", str(target))
    assert result.exit_code == 1
    assert "not valid JSON" in result.stderr
    assert target.read_text() == "not json"


# --- smoke ------------------------------------------------------------------------------------


def test_smoke_passes_when_every_tool_is_present(
    fakes: SimpleNamespace, fake_smoke: types.ModuleType,
) -> None:
    from lorekeeper.mcp_server.server import TOOL_NAMES

    _deployed(fakes)
    result = _run("smoke")
    assert result.exit_code == 0, result.output
    call = fake_smoke.calls[0]
    assert call["gateway_url"] == OUTPUTS["GatewayUrl"]
    assert call["region"] == "us-east-1"
    assert call["expected"] == set(TOOL_NAMES)
    assert call.get("sign", True) is True
    assert str(len(TOOL_NAMES)) in result.output


def test_smoke_lists_missing_tools_and_exits_1(
    fakes: SimpleNamespace, fake_smoke: types.ModuleType,
) -> None:
    _deployed(fakes)
    fake_smoke.missing.extend(["search_code", "trace_dependencies"])
    result = _run("smoke")
    assert result.exit_code == 1
    assert "search_code" in result.stderr and "trace_dependencies" in result.stderr


def test_smoke_does_not_sign_when_inbound_auth_is_none(
    fakes: SimpleNamespace, fake_smoke: types.ModuleType,
) -> None:
    _deployed(fakes, inbound="NONE")
    result = _run("smoke")
    assert result.exit_code == 0, result.output
    assert fake_smoke.calls[0]["sign"] is False


# --- destroy ----------------------------------------------------------------------------------


def test_destroy_without_yes_refuses_and_deletes_nothing(fakes: SimpleNamespace) -> None:
    _deployed(fakes)
    result = _run("destroy")
    assert result.exit_code == 1
    assert "delete_stack" not in fakes.cfn.calls
    assert "--yes" in result.stderr
    assert STACK in result.stderr
    assert "rt-1" in result.stderr and "gw-1" in result.stderr
    assert "lorekeeper-agentcore-gateway" in result.stderr  # the ECR repository, kept


def test_destroy_yes_deletes_the_stack_and_keeps_the_repository(fakes: SimpleNamespace) -> None:
    _deployed(fakes)
    result = _run("destroy", "--yes")
    assert result.exit_code == 0, result.output
    assert "delete_stack" in fakes.cfn.calls
    assert "waiter:stack_delete_complete" in fakes.cfn.calls
    assert "kept" in result.output
    assert "aws ecr delete-repository" in result.output
    assert "--repository-name lorekeeper-agentcore-gateway" in result.output


def test_destroy_when_the_stack_is_missing(fakes: SimpleNamespace) -> None:
    result = _run("destroy", "--yes")
    assert result.exit_code == 0, result.output
    assert "nothing to delete" in result.output
    assert "delete_stack" not in fakes.cfn.calls


# --- sync (the gateway caches a target's tool schema) ---------------------------------------------


def test_deploy_update_resynchronizes_the_gateway_target(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    _deployed(fakes)
    control = fakes.clients["bedrock-agentcore-control"]
    control.target_statuses = ["SYNCHRONIZING", "READY"]
    result = _run("deploy", "--skip-build")
    assert result.exit_code == 0, result.output
    assert "synchronize_gateway_targets:gw-1:t-1" in control.calls
    assert control.calls.count("get_gateway_target:t-1") == 2
    assert "Gateway target lorekeeper-mcp re-synchronized: READY" in result.output


def test_deploy_create_does_not_touch_the_gateway_target(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    result = _run("deploy", "--skip-build")
    assert result.exit_code == 0, result.output
    assert fakes.cfn.create_change_set_kwargs["ChangeSetType"] == "CREATE"
    assert fakes.clients["bedrock-agentcore-control"].calls == []


def test_deploy_no_wait_skips_the_sync_and_says_how_to_run_it(
    fakes: SimpleNamespace, fake_image: types.ModuleType, fake_template: types.ModuleType,
) -> None:
    _deployed(fakes)
    result = _run("deploy", "--skip-build", "--no-wait")
    assert result.exit_code == 0, result.output
    assert fakes.clients["bedrock-agentcore-control"].calls == []
    assert "sync" in result.output


def test_sync_command_resynchronizes_and_reports(fakes: SimpleNamespace) -> None:
    _deployed(fakes)
    result = _run("sync")
    assert result.exit_code == 0, result.output
    assert "Gateway target lorekeeper-mcp re-synchronized: READY" in result.output


def test_sync_failure_exits_1_and_names_the_rerun(fakes: SimpleNamespace) -> None:
    _deployed(fakes)
    fakes.clients["bedrock-agentcore-control"] = FakeControl(fail=True)
    result = _run("sync")
    assert result.exit_code == 1
    assert "no control" in result.output and "sync" in result.output


def test_sync_when_not_deployed_exits_1(fakes: SimpleNamespace) -> None:
    result = _run("sync")
    assert result.exit_code == 1
    assert fakes.clients["bedrock-agentcore-control"].calls == []
