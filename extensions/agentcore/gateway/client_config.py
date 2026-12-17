"""
Host-side client configuration for the Lorekeeper AgentCore Gateway.

"Without authentication" means without a *step*, not without a boundary. The gateway's default
inbound mode is ``AWS_IAM``: every request carries a SigV4 signature and the identity behind it
needs ``bedrock-agentcore:InvokeGateway`` on the gateway. On this host that identity is the
instance's own role or profile - the credentials ``lorekeeper serve`` already uses to read S3 -
so an agent never sees a token, a login or a secret. The piece that turns "agent speaks stdio
MCP" into "signed HTTPS to the gateway" is AWS's ``mcp-proxy-for-aws``, run with ``uvx``.

These renderers produce the pasteable artefacts: the ``.mcp.json`` entry, the ``claude mcp add``
one-liner, the minimal caller policy for any *other* IAM principal, and a Python snippet for
agents that are not Claude. Pure functions - no AWS calls, no file I/O - so ``cli.py``
and the docs can render them anywhere.
"""

from __future__ import annotations

import copy
import shlex
import textwrap
from typing import Any

PROXY_COMMAND = "uvx"
PROXY_PACKAGE = "mcp-proxy-for-aws@latest"
SIGNING_SERVICE = "bedrock-agentcore"
INVOKE_GATEWAY_ACTION = "bedrock-agentcore:InvokeGateway"
CALLER_POLICY_SID = "AllowLorekeeperGatewayInvocation"
DEFAULT_SERVER_NAME = "lorekeeper"
DEFAULT_SCOPE = "project"


def _require_text(value: Any, name: str) -> str:
    """A non-blank string, stripped; anything else is a caller error named after the parameter."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_gateway_arn(value: Any) -> str:
    """Exactly a gateway ARN; a Runtime ARN pasted by mistake would render a policy that grants
    nothing useful, so the resource type is checked, not just the shape."""
    parts = value.split(":", 5) if isinstance(value, str) else []
    resource = parts[5] if len(parts) == 6 else ""
    well_formed = (
        len(parts) == 6
        and parts[0] == "arn"
        and parts[2] == SIGNING_SERVICE
        and resource.startswith("gateway/")
        and resource != "gateway/"
    )
    if not isinstance(value, str) or not well_formed:
        raise ValueError(
            "expected a gateway ARN "
            f"(arn:<partition>:{SIGNING_SERVICE}:<region>:<account>:gateway/<gateway-id>), "
            f"got {value!r}"
        )
    return value


def proxy_argv(gateway_url: str, region: str, *, read_only: bool = False) -> list[str]:
    """The ``uvx mcp-proxy-for-aws@latest ...`` argv, command first, that reaches the gateway.

    The proxy speaks stdio MCP to the agent and signs HTTPS to ``gateway_url`` with the default
    AWS credential chain; ``--read-only`` makes it refuse tools not annotated read-only.
    """
    argv = [
        PROXY_COMMAND,
        PROXY_PACKAGE,
        _require_text(gateway_url, "gateway_url"),
        "--service",
        SIGNING_SERVICE,
        "--region",
        _require_text(region, "region"),
    ]
    if read_only:
        argv.append("--read-only")
    return argv


def render_mcp_json(
    gateway_url: str,
    region: str,
    *,
    server_name: str = DEFAULT_SERVER_NAME,
    profile: str | None = None,
    read_only: bool = False,
) -> dict[str, Any]:
    """The ``.mcp.json`` document (``{"mcpServers": {server_name: {...}}}``) for the gateway.

    ``env.AWS_PROFILE`` appears only when ``profile`` is given: the default credential chain is
    the point, and an ``env`` key would shadow it. JSON-serialisable as returned.
    """
    command, *args = proxy_argv(gateway_url, region, read_only=read_only)
    entry: dict[str, Any] = {"command": command, "args": args}
    if profile:
        entry["env"] = {"AWS_PROFILE": profile}
    return {"mcpServers": {_require_text(server_name, "server_name"): entry}}


def render_claude_mcp_add(
    gateway_url: str,
    region: str,
    *,
    server_name: str = DEFAULT_SERVER_NAME,
    scope: str = DEFAULT_SCOPE,
    profile: str | None = None,
    read_only: bool = False,
) -> str:
    """The ``claude mcp add`` one-liner equivalent to :func:`render_mcp_json`, ``shlex``-quoted.

    ``claude mcp add --transport stdio --scope <scope> [--env AWS_PROFILE=<profile>] <server_name>
    -- uvx mcp-proxy-for-aws@latest <url> --service bedrock-agentcore --region <region>``
    """
    argv = ["claude", "mcp", "add", "--transport", "stdio", "--scope", _require_text(scope, "scope")]
    if profile:
        argv += ["--env", f"AWS_PROFILE={profile}"]
    argv += [_require_text(server_name, "server_name"), "--"]
    argv += proxy_argv(gateway_url, region, read_only=read_only)
    return shlex.join(argv)


def render_caller_policy(gateway_arn: str) -> dict[str, Any]:
    """The minimal identity policy for a principal that is *not* this host: one action
    (``bedrock-agentcore:InvokeGateway``) on exactly ``gateway_arn``."""
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": CALLER_POLICY_SID,
                "Effect": "Allow",
                "Action": [INVOKE_GATEWAY_ACTION],
                "Resource": [_require_gateway_arn(gateway_arn)],
            }
        ],
    }


def merge_mcp_json(existing: dict[str, Any], addition: dict[str, Any]) -> dict[str, Any]:
    """A new document: ``existing`` plus ``addition``'s ``mcpServers`` entries, addition winning on
    the same name. Other top-level keys of ``existing`` are kept; neither input is mutated."""
    merged = copy.deepcopy(existing)
    servers = merged.setdefault("mcpServers", {})
    added = addition.get("mcpServers", {})
    for label, table in (("existing", servers), ("addition", added)):
        if not isinstance(table, dict):
            raise TypeError(
                f"{label} mcpServers must be a table of server entries, "
                f"got {type(table).__name__}"
            )
    servers.update(copy.deepcopy(added))
    return merged


def render_python_snippet(gateway_url: str, region: str) -> str:
    """A short, runnable Python example for agents that are not Claude: host credentials, SigV4
    via :class:`smoke.SigV4Auth`, the ``mcp`` 2.x streamable-HTTP client (which drives ``httpx2``).
    """
    url = _require_text(gateway_url, "gateway_url")
    reg = _require_text(region, "region")
    return textwrap.dedent(
        f'''\
        """Reach the Lorekeeper gateway from any Python agent: host credentials sign, no token."""

        import asyncio

        import httpx2
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        from extensions.agentcore.gateway.smoke import SigV4Auth, credentials_from_session

        GATEWAY_URL = {url!r}
        REGION = {reg!r}


        async def main() -> None:
            # The default credential chain (env, AWS_PROFILE, instance role) signs every request.
            auth = SigV4Auth(credentials_from_session(region=REGION), REGION)
            async with httpx2.AsyncClient(auth=auth, timeout=60.0) as http:
                transport = streamable_http_client(GATEWAY_URL, http_client=http,
                                                   terminate_on_close=False)
                async with transport as (read_stream, write_stream):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        tools = await session.list_tools()
                        print(sorted(tool.name for tool in tools.tools))
                        # session.call_tool(name, arguments) drives any tool the same way.


        asyncio.run(main())
        '''
    )
