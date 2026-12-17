"""
Deploy CLI for the AgentCore Gateway extension.

    python -m extensions.agentcore.gateway.cli [--region R] [--profile P] <command>

``deploy`` is the one command an operator needs: it takes a fresh account to a working gateway
and an existing deployment to the current code, with no flag saying which. Every AWS client
comes from the one ``boto3.Session`` the group callback builds and stores on ``ctx.obj``, so
tests replace ``SESSION_FACTORY`` and never reach the network. The sibling modules written in
parallel (``image``, ``template``, ``client_config``, ``smoke``) are imported inside the commands
that use them, so this module imports - and ``--help`` works - whichever of them are present.

Every failure ends with the reason on stderr and exit code 1.
"""

from __future__ import annotations

import importlib
import inspect
import json
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import boto3  # type: ignore[import-untyped]
import click
from botocore.exceptions import BotoCoreError, ClientError  # type: ignore[import-untyped]

from extensions.agentcore.gateway import stack as stack_mod
from extensions.agentcore.gateway.config import ConfigError, GatewayDeploymentConfig
from extensions.agentcore.gateway.stack import DeployOutcome

#: The repository root: the Docker build context and where the git tag is read from.
REPO_ROOT = Path(__file__).resolve().parents[3]

#: How the next-step hints name this program.
PROGRAM = "python -m extensions.agentcore.gateway.cli"

#: Builds the one session every command's clients come from; tests replace it.
SESSION_FACTORY: Callable[..., Any] = boto3.Session


@dataclass
class Context:
    """What the group callback hands to every command through ``ctx.obj``."""

    config: GatewayDeploymentConfig
    session: Any
    session_factory: Callable[..., Any]


# --- helpers ----------------------------------------------------------------------------------


def _sibling(name: str) -> ModuleType:
    """Import a sibling module now, not at import time; ``sys.modules`` wins, so tests inject."""
    return importlib.import_module(f"extensions.agentcore.gateway.{name}")


def _known_failures() -> tuple[type[BaseException], ...]:
    """Exception types that are operator-facing failures rather than bugs."""
    kinds: list[type[BaseException]] = [
        stack_mod.StackError, ConfigError, ClientError, BotoCoreError, OSError,
        subprocess.CalledProcessError, ImportError,
    ]
    try:
        kinds.append(_sibling("image").DockerError)
    except (ImportError, AttributeError):
        pass
    return tuple(kinds)


@contextmanager
def _failures_exit_1() -> Iterator[None]:
    """Turn a known failure into ``Error: <reason>`` on stderr and exit code 1."""
    try:
        yield
    except (click.ClickException, click.exceptions.Exit, click.Abort):
        raise
    except _known_failures() as exc:
        raise click.ClickException(str(exc)) from exc


def _echo_table(rows: dict[str, str], indent: str = "  ") -> None:
    width = max((len(key) for key in rows), default=0)
    for key, value in rows.items():
        click.echo(f"{indent}{key:<{width}}  {value}")


def _account(obj: Context) -> str:
    if obj.config.account:
        return obj.config.account
    identity = obj.session.client("sts").get_caller_identity()
    return str(identity["Account"])


def _resolve_image(obj: Context, image_tag: str | None, image_uri: str | None
                   ) -> tuple[str, str]:
    """``(account, uri)``: the explicit URI, else account/region/repository and the tag."""
    account = _account(obj)
    if image_uri:
        return account, image_uri
    image = _sibling("image")
    config = obj.config
    tag = image_tag or config.image_tag or str(image.resolve_image_tag(REPO_ROOT))
    return account, str(image.image_uri(account, config.region, config.ecr_repository, tag))


def _registry(uri: str) -> str:
    """The registry host of an image URI (``<account>.dkr.ecr.<region>.amazonaws.com``)."""
    return uri.split("/", 1)[0]


def _login_and_push(obj: Context, uri: str, *, build: bool) -> None:
    image = _sibling("image")
    ecr = obj.session.client("ecr")
    stack_mod.ensure_ecr_repository(ecr, obj.config.ecr_repository)
    image.ecr_login(ecr, _registry(uri))
    if build:
        image.build_image(REPO_ROOT, uri)
    image.push_image(uri)


def _require_outputs(obj: Context, *keys: str) -> dict[str, str]:
    outputs = stack_mod.stack_outputs(obj.session.client("cloudformation"), obj.config.stack_name)
    missing = [key for key in keys if not outputs.get(key)]
    if missing:
        raise click.ClickException(
            f"stack {obj.config.stack_name} has no output {', '.join(missing)}; is the deployment "
            f"complete? Check with `{PROGRAM} status`"
        )
    return outputs


def _accepted_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """The subset of ``candidates`` that ``fn``'s signature accepts (all, with ``**kwargs``)."""
    try:
        parameters = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return dict(candidates)
    return {key: value for key, value in candidates.items() if key in parameters}


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        loaded = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise click.ClickException(f"{path} is not valid JSON ({exc}); not overwriting it") from exc
    if not isinstance(loaded, dict):
        raise click.ClickException(f"{path} is not a JSON object; not overwriting it")
    return loaded


def _synchronize_gateway(obj: Context, outputs: dict[str, str]) -> None:
    """Re-synchronize the gateway's targets so the advertised tools follow the running server.

    The gateway caches a target's tool schema when the target is created or synchronized. A
    Runtime update alone leaves that cache stale: a new tool or a new argument is missing from
    `tools/list` although calls pass through. So every stack update ends with a sync.
    """
    gateway_id = outputs.get("GatewayId")
    if not gateway_id:
        click.echo("No GatewayId output; skipping the gateway target sync.")
        return
    control = obj.session.client("bedrock-agentcore-control")
    try:
        targets = stack_mod.synchronize_gateway_targets(control, gateway_id)
    except (stack_mod.StackError, BotoCoreError, ClientError) as exc:
        raise click.ClickException(
            f"the stack is updated, but the gateway target did not re-synchronize, so agents "
            f"still see the previous tool schema: {exc}. Re-run `{PROGRAM} sync`."
        ) from exc
    for target in targets:
        click.echo(f"Gateway target {target['name']} re-synchronized: {target['status']}")


def _echo_next_steps() -> None:
    click.echo("")
    click.echo("Next steps:")
    click.echo(f"  {PROGRAM} client-config   # .mcp.json entry, `claude mcp add` line, caller policy")
    click.echo(f"  {PROGRAM} smoke           # list the gateway's tools and compare with the server's")


def _destroy_plan(config: GatewayDeploymentConfig, status: str, outputs: dict[str, str]
                  ) -> list[str]:
    plan = [f"CloudFormation stack {config.stack_name} ({status}) in {config.region}"]
    if outputs.get("RuntimeId"):
        plan.append(f"AgentCore Runtime {outputs['RuntimeId']}")
    if outputs.get("GatewayId"):
        plan.append(f"AgentCore Gateway {outputs['GatewayId']} and its target")
    roles = [outputs[k] for k in ("RuntimeExecutionRoleArn", "GatewayServiceRoleArn")
             if outputs.get(k)]
    if roles:
        plan.append("IAM roles " + ", ".join(roles))
    return plan


# --- group ------------------------------------------------------------------------------------


@click.group()
@click.option(
    "--region", default=None, metavar="REGION", envvar="LOREKEEPER_AGENTCORE_REGION",
    help="AWS region (default: LOREKEEPER_AGENTCORE_REGION, then the host's LorekeeperConfig "
         "aws_region, then us-east-1).",
)
@click.option(
    "--profile", default=None, metavar="NAME", envvar="LOREKEEPER_AGENTCORE_AWS_PROFILE",
    help="Named AWS profile (default: LOREKEEPER_AGENTCORE_AWS_PROFILE, then the host's "
         "LorekeeperConfig aws_profile, then the default credential chain).",
)
@click.pass_context
def cli(ctx: click.Context, region: str | None, profile: str | None) -> None:
    """Run the Lorekeeper MCP server on Bedrock AgentCore Runtime behind an AgentCore Gateway.

    Settings come from LOREKEEPER_AGENTCORE_* environment variables; the store settings (buckets,
    index, embedding model) default to the host's own LorekeeperConfig so the deployed server
    reads the same knowledge base `lorekeeper serve` reads.
    """
    overrides: dict[str, Any] = {}
    if region:
        overrides["region"] = region
    if profile:
        overrides["aws_profile"] = profile
    try:
        config = GatewayDeploymentConfig(**overrides).with_lorekeeper_defaults()
    except ValueError as exc:  # pydantic's ValidationError and SettingsError are ValueErrors
        raise click.ClickException(f"configuration error: {exc}") from exc
    try:
        session = SESSION_FACTORY(region_name=config.region, profile_name=config.aws_profile)
    except (BotoCoreError, ClientError) as exc:  # e.g. ProfileNotFound
        raise click.ClickException(f"could not create an AWS session: {exc}") from exc
    ctx.obj = Context(config=config, session=session, session_factory=SESSION_FACTORY)


# --- deploy -----------------------------------------------------------------------------------


@cli.command()
@click.option("--skip-build", is_flag=True,
              help="Do not build or push; deploy --image-uri, or the image already in ECR under "
                   "the current tag.")
@click.option("--image-uri", default=None, metavar="URI",
              help="Deploy exactly this image URI (it must already be pushed).")
@click.option("--image-tag", default=None, metavar="TAG",
              help="Tag to build, push and deploy (default: LOREKEEPER_AGENTCORE_IMAGE_TAG, "
                   "then the git short SHA, '-dirty' when the tree has changes).")
@click.option("--dry-run", is_flag=True,
              help="Print the settings and stack parameters, create the change set for review "
                   "and do not execute it.")
@click.option("--no-wait", is_flag=True,
              help="Return once the change set is executing instead of waiting for the stack.")
@click.pass_obj
def deploy(obj: Context, skip_build: bool, image_uri: str | None, image_tag: str | None,
           dry_run: bool, no_wait: bool) -> None:
    """Create or update the whole deployment: image, ECR repository, stack. Re-runnable."""
    with _failures_exit_1():
        config = obj.config
        parameters_tail = config.to_parameters()  # a missing bucket fails here, not in CFN
        account, uri = _resolve_image(obj, image_tag, image_uri)
        if not skip_build:
            _login_and_push(obj, uri, build=True)
        parameters = {"ImageUri": uri, **parameters_tail}
        cfn = obj.session.client("cloudformation")
        template_body = str(_sibling("template").template_body())

        if dry_run:
            click.echo(f"Dry run: account {account}, region {config.region}, "
                       f"stack {config.stack_name}. Nothing is executed.")
            click.echo("")
            click.echo("Settings")
            click.echo(config.describe())
            click.echo("")
            click.echo("Stack parameters")
            _echo_table(parameters)
            click.echo("")
            result = stack_mod.deploy_stack(
                cfn, stack_name=config.stack_name, template_body=template_body,
                parameters=parameters, execute=False,
            )
            if result.outcome is DeployOutcome.UNCHANGED:
                click.echo("No changes: the stack already matches these parameters.")
                return
            click.echo(f"Change set created for review, not executed: {result.change_set_id}")
            click.echo(f"  inspect: aws cloudformation describe-change-set "
                       f"--change-set-name {result.change_set_id} --region {config.region}")
            click.echo(f"  discard: aws cloudformation delete-change-set "
                       f"--change-set-name {result.change_set_id} --region {config.region}")
            click.echo(f"  apply:   {PROGRAM} deploy{' --skip-build' if skip_build else ''}"
                       f"{' --image-uri ' + image_uri if image_uri else ''}")
            return

        click.echo(f"Deploying {uri}")
        click.echo(f"  account {account}, region {config.region}, stack {config.stack_name}")
        result = stack_mod.deploy_stack(
            cfn, stack_name=config.stack_name, template_body=template_body,
            parameters=parameters, execute=True, wait=not no_wait,
        )
        click.echo(f"Stack {config.stack_name}: {result.outcome.value}")
        if no_wait and result.outcome in (DeployOutcome.CREATED, DeployOutcome.UPDATED):
            click.echo(f"The change set is executing; follow it with `{PROGRAM} status`, then "
                       f"`{PROGRAM} sync` if it was an update.")
        elif result.outputs:
            click.echo("Outputs")
            _echo_table(result.outputs)
        if result.outcome is DeployOutcome.UPDATED and not no_wait:
            _synchronize_gateway(obj, result.outputs)
        _echo_next_steps()


# --- build / push -----------------------------------------------------------------------------


@cli.command()
@click.option("--image-tag", default=None, metavar="TAG",
              help="Tag to build (default: LOREKEEPER_AGENTCORE_IMAGE_TAG, then the git short SHA).")
@click.pass_obj
def build(obj: Context, image_tag: str | None) -> None:
    """Build the linux/arm64 image for the current tag and print its URI (no push)."""
    with _failures_exit_1():
        _, uri = _resolve_image(obj, image_tag, None)
        _sibling("image").build_image(REPO_ROOT, uri)
        click.echo(uri)


@cli.command()
@click.option("--image-tag", default=None, metavar="TAG",
              help="Tag to push (default: LOREKEEPER_AGENTCORE_IMAGE_TAG, then the git short SHA).")
@click.pass_obj
def push(obj: Context, image_tag: str | None) -> None:
    """Log in to ECR (creating the repository when needed) and push the current tag."""
    with _failures_exit_1():
        _, uri = _resolve_image(obj, image_tag, None)
        _login_and_push(obj, uri, build=False)
        click.echo(uri)


# --- status / outputs -------------------------------------------------------------------------


def _echo_resource_status(kind: str, identifier: str, fetch: Callable[[], dict[str, Any]]) -> None:
    try:
        described = fetch()
    except (ClientError, BotoCoreError) as exc:
        click.echo(f"{kind} {identifier}: status unavailable ({exc})")
        return
    line = f"{kind} {identifier}: {described.get('status', 'unknown')}"
    reasons = described.get("statusReasons") or []
    if reasons:
        line += " - " + "; ".join(str(reason) for reason in reasons)
    click.echo(line)


@cli.command()
@click.pass_obj
def status(obj: Context) -> None:
    """Stack status and outputs, plus the Runtime and Gateway status from AgentCore."""
    with _failures_exit_1():
        config = obj.config
        cfn = obj.session.client("cloudformation")
        stack_state = stack_mod.stack_status(cfn, config.stack_name)
        if stack_state is None:
            click.echo(f"Stack {config.stack_name} ({config.region}): not deployed. "
                       f"Run `{PROGRAM} deploy`.")
            return
        click.echo(f"Stack {config.stack_name} ({config.region}): {stack_state}")
        outputs = stack_mod.stack_outputs(cfn, config.stack_name)
        if outputs:
            click.echo("Outputs")
            _echo_table(outputs)
        if not (outputs.get("RuntimeId") or outputs.get("GatewayId")):
            return
        try:
            control = obj.session.client("bedrock-agentcore-control")
        except (BotoCoreError, ClientError) as exc:
            click.echo(f"AgentCore status unavailable ({exc})")
            return
        if outputs.get("RuntimeId"):
            runtime_id = outputs["RuntimeId"]
            _echo_resource_status("Runtime", runtime_id,
                                  lambda: control.get_agent_runtime(agentRuntimeId=runtime_id))
        if outputs.get("GatewayId"):
            gateway_id = outputs["GatewayId"]
            _echo_resource_status("Gateway", gateway_id,
                                  lambda: control.get_gateway(gatewayIdentifier=gateway_id))


@cli.command()
@click.option("--json", "as_json", is_flag=True, help="Print the outputs as a JSON object.")
@click.pass_obj
def outputs(obj: Context, as_json: bool) -> None:
    """Print the stack outputs (GatewayUrl, GatewayArn, RuntimeArn, ...)."""
    with _failures_exit_1():
        values = stack_mod.stack_outputs(obj.session.client("cloudformation"),
                                         obj.config.stack_name)
        if as_json:
            click.echo(json.dumps(values, indent=2, sort_keys=True))
        else:
            _echo_table(values, indent="")


# --- client-config / smoke --------------------------------------------------------------------


@cli.command("client-config")
@click.option("--write", "write_path", default=None, metavar="PATH",
              type=click.Path(dir_okay=False, path_type=Path),
              help="Merge the server into this .mcp.json (created when absent) instead of only "
                   "printing it; other entries in the file are kept.")
@click.option("--server-name", default="lorekeeper", show_default=True, metavar="NAME",
              help="Name of the MCP server entry.")
@click.pass_obj
def client_config(obj: Context, write_path: Path | None, server_name: str) -> None:
    """Render the host-side client configuration for the deployed gateway."""
    with _failures_exit_1():
        renderers = _sibling("client_config")
        found = _require_outputs(obj, "GatewayUrl", "GatewayArn")
        url, region = found["GatewayUrl"], obj.config.region
        rendered = renderers.render_mcp_json(url, region, server_name=server_name,
                                             profile=obj.config.aws_profile)
        document: dict[str, Any] = (rendered if "mcpServers" in rendered
                                    else {"mcpServers": {server_name: rendered}})
        if write_path is not None:
            existing = _read_json_object(write_path)
            servers = existing.setdefault("mcpServers", {})
            servers.update(document["mcpServers"])
            write_path.write_text(json.dumps(existing, indent=2) + "\n")
            click.echo(f"Wrote MCP server '{server_name}' to {write_path}")
        else:
            click.echo(".mcp.json (merge into the project's, or pass --write PATH):")
            click.echo(json.dumps(document, indent=2))
        click.echo("")
        click.echo("Or register it with Claude Code:")
        # Same profile as the .mcp.json entry, when the renderer takes one (outside the contract).
        extra = _accepted_kwargs(renderers.render_claude_mcp_add,
                                 {"profile": obj.config.aws_profile})
        click.echo(f"  {renderers.render_claude_mcp_add(url, region, server_name=server_name, **extra)}")
        click.echo("")
        click.echo("IAM policy for every principal that calls the gateway:")
        click.echo(json.dumps(renderers.render_caller_policy(found["GatewayArn"]), indent=2))


@cli.command()
@click.pass_obj
def smoke(obj: Context) -> None:
    """List the gateway's tools over HTTPS and compare them with the server's TOOL_NAMES."""
    with _failures_exit_1():
        smoke_mod = _sibling("smoke")
        from lorekeeper.mcp_server.server import TOOL_NAMES

        found = _require_outputs(obj, "GatewayUrl")
        url = found["GatewayUrl"]
        expected = set(TOOL_NAMES)
        sign = found.get("InboundAuthMode", "AWS_IAM") != "NONE"
        extra = _accepted_kwargs(smoke_mod.check, {"session": obj.session, "sign": sign})
        missing = sorted(smoke_mod.check(url, obj.config.region, expected=expected, **extra))
        if missing:
            raise click.ClickException(
                f"gateway {url} is missing {len(missing)} of {len(expected)} tools: "
                + ", ".join(missing)
            )
        note = "" if sign else " (unsigned: inbound auth is NONE)"
        click.echo(f"Gateway {url}: all {len(expected)} tools present{note}")


# --- sync -------------------------------------------------------------------------------------


@cli.command()
@click.pass_obj
def sync(obj: Context) -> None:
    """Re-synchronize the gateway's targets so tools/list reflects the running server.

    `deploy` does this after every update; run it by hand when the gateway advertises a stale
    tool schema (a new tool or argument missing although calls work).
    """
    with _failures_exit_1():
        outputs = _require_outputs(obj, "GatewayId")
        _synchronize_gateway(obj, outputs)


# --- destroy ----------------------------------------------------------------------------------


@cli.command()
@click.option("--yes", is_flag=True,
              help="Actually delete. Without it the command lists what would go and exits 1.")
@click.pass_context
def destroy(ctx: click.Context, yes: bool) -> None:
    """Delete the stack (Runtime, Gateway, target, roles). The ECR repository is kept."""
    obj: Context = ctx.obj
    with _failures_exit_1():
        config = obj.config
        cfn = obj.session.client("cloudformation")
        stack_state = stack_mod.stack_status(cfn, config.stack_name)
        if stack_state is None:
            click.echo(f"Stack {config.stack_name} ({config.region}) does not exist; "
                       "nothing to delete.")
            return
        plan = _destroy_plan(config, stack_state, stack_mod.stack_outputs(cfn, config.stack_name))
        if not yes:
            click.echo("Refusing to delete without --yes. This would delete:", err=True)
            for line in plan:
                click.echo(f"  {line}", err=True)
            click.echo(f"The ECR repository {config.ecr_repository} and its images would be kept.",
                       err=True)
            ctx.exit(1)
        click.echo("Deleting:")
        for line in plan:
            click.echo(f"  {line}")
        stack_mod.delete_stack(cfn, config.stack_name, wait=True)
        click.echo(f"Stack {config.stack_name} deleted.")
        click.echo(f"The ECR repository {config.ecr_repository} and its images were kept. "
                   "To remove them too:")
        click.echo(f"  aws ecr delete-repository --repository-name {config.ecr_repository} "
                   f"--force --region {config.region}")


if __name__ == "__main__":
    cli()
