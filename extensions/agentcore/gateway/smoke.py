"""
SigV4-signed access to the Lorekeeper AgentCore Gateway and the tools/list smoke check.

The gateway's default inbound mode is ``AWS_IAM``: a request is accepted when it carries a SigV4
signature for service ``bedrock-agentcore`` from a principal allowed
``bedrock-agentcore:InvokeGateway``. :class:`SigV4Auth` is an httpx auth hook that signs each
outgoing request with botocore, body included, from the host's own credential chain - so an
agent needs no token, login or secret. The ``mcp`` 2.x client drives an ``httpx2.AsyncClient``
(``httpx2`` is a separate package from ``httpx``, with a separate ``Auth`` base class), so the
hook is a valid auth object for both libraries.

:func:`list_tools` opens one MCP session against the gateway URL and returns the advertised
tool names; :func:`check` compares them with what the local build advertises. Nothing here
deploys or mutates anything - the smoke check is a read.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Generator, Iterable
from typing import Any

import boto3  # type: ignore[import-untyped]
import httpx
import httpx2
import mcp.types as mcp_types
from botocore.auth import SigV4Auth as _BotocoreSigV4Auth  # type: ignore[import-untyped]
from botocore.awsrequest import AWSRequest  # type: ignore[import-untyped]
from botocore.credentials import Credentials, ReadOnlyCredentials  # type: ignore[import-untyped]
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

SIGNING_SERVICE = "bedrock-agentcore"
DEFAULT_TIMEOUT = 60.0

AnyRequest = httpx.Request | httpx2.Request

# Hop-by-hop headers an intermediary may rewrite: never part of the canonical request. botocore
# skips them too (``SIGNED_HEADERS_BLACKLIST``); leaving them out of the copy keeps that explicit.
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
# What botocore adds; copied back onto the outgoing request after signing.
_SIGNATURE_HEADERS = ("Authorization", "X-Amz-Date", "X-Amz-Security-Token")


class MissingCredentialsError(RuntimeError):
    """The AWS credential chain resolved nothing, so no request can be signed."""


def _is_signature_header(name: str) -> bool:
    lowered = name.lower()
    return lowered == "authorization" or lowered.startswith("x-amz-")


def _signable_headers(headers: Iterable[tuple[str, str]]) -> dict[str, str]:
    """The outgoing headers that belong in the canonical request: no stale signature material
    (a retry carries the previous Authorization/X-Amz-*), no hop-by-hop headers."""
    return {
        name: value
        for name, value in headers
        if not _is_signature_header(name) and name.lower() not in _HOP_BY_HOP_HEADERS
    }


class SigV4Auth(httpx.Auth, httpx2.Auth):
    """Sign every request with SigV4 for ``service`` (default ``bedrock-agentcore``) in ``region``.

    ``credentials`` is a botocore ``Credentials`` (refreshable ones are re-frozen per request, so a
    long-running agent survives a role rotation) or an already frozen ``ReadOnlyCredentials``.
    The body is read before signing (``requires_request_body``) because its SHA-256 is part of the
    canonical request; ``X-Amz-Security-Token`` rides along when the credentials are temporary.

    Both ``httpx.Auth`` and ``httpx2.Auth`` are bases: the two libraries define the same
    ``auth_flow`` protocol but check ``isinstance`` against their own class, and the mcp 2.x
    client uses ``httpx2`` while the extension's contract (and plenty of agents) use ``httpx``.
    """

    requires_request_body = True
    requires_response_body = False

    def __init__(
        self,
        credentials: Credentials | ReadOnlyCredentials | None,
        region: str,
        service: str = SIGNING_SERVICE,
    ) -> None:
        if credentials is None:
            raise MissingCredentialsError(
                "SigV4Auth needs credentials and the chain resolved none; "
                "see credentials_from_session()."
            )
        if not region:
            raise ValueError("region must be a non-empty string")
        self._credentials = credentials
        self.region = region
        self.service = service

    def _frozen_credentials(self) -> Any:
        freeze = getattr(self._credentials, "get_frozen_credentials", None)
        return freeze() if callable(freeze) else self._credentials

    def sign(self, request: AnyRequest) -> AnyRequest:
        """Sign ``request`` in place (its body must already be read) and return it."""
        for name in {name for name in request.headers if _is_signature_header(name)}:
            del request.headers[name]
        aws_request = AWSRequest(
            method=request.method,
            url=str(request.url),
            data=request.content,
            headers=_signable_headers(request.headers.items()),
        )
        _BotocoreSigV4Auth(self._frozen_credentials(), self.service, self.region).add_auth(
            aws_request
        )
        for name in _SIGNATURE_HEADERS:
            value = aws_request.headers.get(name)
            if value is not None:
                request.headers[name] = value
        return request

    def auth_flow(self, request: AnyRequest) -> Generator[Any, Any, None]:
        yield self.sign(request)

    def sync_auth_flow(self, request: AnyRequest) -> Generator[Any, Any, None]:
        request.read()
        yield self.sign(request)

    async def async_auth_flow(self, request: AnyRequest) -> AsyncGenerator[Any, Any]:
        await request.aread()
        yield self.sign(request)


def credentials_from_session(
    session: boto3.Session | None = None, region: str | None = None
) -> ReadOnlyCredentials:
    """Frozen credentials from ``session`` (default: a new ``boto3.Session`` for ``region``).

    Raises :class:`MissingCredentialsError`, naming the fix, when the chain resolves nothing.
    """
    if session is None:
        session = boto3.Session(region_name=region)
    credentials = session.get_credentials()
    if credentials is None:
        raise MissingCredentialsError(
            "No AWS credentials found: the default chain (environment variables, AWS_PROFILE / the "
            "shared config and credentials files, an instance or container role) resolved nothing. "
            "Configure credentials or export AWS_PROFILE=<profile>, then retry."
        )
    return credentials.get_frozen_credentials()


def _page_params(cursor: str | None) -> mcp_types.PaginatedRequestParams | None:
    return mcp_types.PaginatedRequestParams(cursor=cursor) if cursor else None


async def list_tools_async(
    gateway_url: str,
    region: str,
    *,
    session: boto3.Session | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    sign: bool = True,
) -> list[str]:
    """Open one MCP session against ``gateway_url`` and return every advertised tool name.

    ``sign=True`` (inbound mode ``AWS_IAM``) signs with :func:`credentials_from_session`;
    ``sign=False`` is for a gateway deployed with inbound auth ``NONE``. The server is stateless,
    so ``terminate_on_close=False``: there is no session to DELETE.
    """
    auth: SigV4Auth | None = None
    if sign:
        auth = SigV4Auth(credentials_from_session(session, region), region)
    names: list[str] = []
    async with httpx2.AsyncClient(auth=auth, timeout=httpx2.Timeout(timeout)) as http_client:
        transport = streamable_http_client(
            gateway_url, http_client=http_client, terminate_on_close=False
        )
        async with transport as (read_stream, write_stream):
            mcp_session = ClientSession(read_stream, write_stream, read_timeout_seconds=timeout)
            async with mcp_session:
                await mcp_session.initialize()
                cursor: str | None = None
                while True:
                    result = await mcp_session.list_tools(params=_page_params(cursor))
                    names.extend(tool.name for tool in result.tools)
                    cursor = result.next_cursor
                    if not cursor:
                        break
    return names


def list_tools(
    gateway_url: str,
    region: str,
    *,
    session: boto3.Session | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    sign: bool = True,
) -> list[str]:
    """Synchronous :func:`list_tools_async`."""
    return asyncio.run(
        list_tools_async(gateway_url, region, session=session, timeout=timeout, sign=sign)
    )


GATEWAY_PREFIX_SEPARATOR = "___"


def bare_tool_name(name: str) -> str:
    """The tool's own name, without the gateway's target prefix.

    AgentCore Gateway advertises an MCP-server target's tools as ``<target>___<tool>``
    (``lorekeeper-mcp___list_repositories``), so a comparison with the server's
    ``TOOL_NAMES`` has to strip the prefix first. A name without the separator is returned as is.
    """
    return name.rsplit(GATEWAY_PREFIX_SEPARATOR, 1)[-1]


def check(
    gateway_url: str,
    region: str,
    expected: Iterable[str],
    *,
    session: boto3.Session | None = None,
    sign: bool = True,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[str]:
    """The names in ``expected`` that the gateway does not advertise, sorted. Empty is a pass;
    extra tools on the gateway (its own search tool, other targets) are not a failure, and the
    gateway's ``<target>___`` prefix is stripped before comparing. The local build's names are
    ``lorekeeper.mcp_server.server.TOOL_NAMES`` (not imported here: this module stays light)."""
    wanted = set(expected)
    found = list_tools(gateway_url, region, session=session, sign=sign, timeout=timeout)
    return sorted(wanted - {bare_tool_name(name) for name in found})
