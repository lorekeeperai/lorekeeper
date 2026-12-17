"""
SigV4 signing for the gateway and the tools/list smoke check (hermetic; no network, no AWS).

``SigV4Auth`` is driven the way an httpx client drives it (``auth_flow`` by hand, then through
real ``httpx``/``httpx2`` clients over a ``MockTransport``); the transport wiring of
``list_tools_async`` is proven against fakes standing in for ``streamable_http_client`` and
``ClientSession``. The server tests prove the transport itself.
"""

from __future__ import annotations

import asyncio
import datetime
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import botocore.auth
import httpx
import httpx2
import pytest
from botocore.credentials import Credentials, ReadOnlyCredentials

from extensions.agentcore.gateway import smoke

GATEWAY_URL = "https://gw.example/mcp"
REGION = "us-east-1"
FAKE_SESSION = "tok"
BODY = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}


def _static_credentials(token: str | None = None) -> Credentials:
    return Credentials("AKIAFAKE", "secret", token=token)


def _sign(auth: smoke.SigV4Auth, request: Any) -> Any:
    """Drive ``auth_flow`` exactly as httpx does: one request out, one response back in."""
    gen = auth.auth_flow(request)
    signed = next(gen)
    with pytest.raises(StopIteration):
        gen.send(None)  # single-shot: the response ends the flow
    return signed


def _signed_headers(request: Any) -> set[str]:
    match = re.search(r"SignedHeaders=([^,]+)", request.headers["Authorization"])
    assert match is not None
    return set(match.group(1).split(";"))


@pytest.fixture
def frozen_clock(monkeypatch: pytest.MonkeyPatch) -> datetime.datetime:
    fixed = datetime.datetime(2026, 9, 28, 12, 0, 0, tzinfo=datetime.timezone.utc)
    monkeypatch.setattr(botocore.auth, "get_current_datetime", lambda: fixed)
    return fixed


# ---------------------------------------------------------------- SigV4Auth


def test_sigv4_auth_signs_for_bedrock_agentcore_in_the_region() -> None:
    auth = smoke.SigV4Auth(_static_credentials(), REGION)
    request = httpx.Request("POST", GATEWAY_URL, json=BODY)
    signed = _sign(auth, request)

    assert signed is request
    authorization = signed.headers["Authorization"]
    assert authorization.startswith("AWS4-HMAC-SHA256 ")
    assert "/us-east-1/bedrock-agentcore/aws4_request" in authorization
    assert "Credential=AKIAFAKE/" in authorization
    assert re.fullmatch(r"\d{8}T\d{6}Z", signed.headers["X-Amz-Date"])
    assert "X-Amz-Security-Token" not in signed.headers
    assert {"host", "content-type", "content-length", "x-amz-date"} <= _signed_headers(signed)


def test_sigv4_auth_adds_the_security_token_for_temporary_credentials() -> None:
    auth = smoke.SigV4Auth(_static_credentials(token=FAKE_SESSION), REGION)
    signed = _sign(auth, httpx.Request("POST", GATEWAY_URL, json=BODY))
    assert signed.headers["X-Amz-Security-Token"] == FAKE_SESSION
    assert "x-amz-security-token" in _signed_headers(signed)


def test_sigv4_auth_accepts_already_frozen_credentials() -> None:
    frozen = ReadOnlyCredentials("AKIAFAKE", "secret", "tok")
    signed = _sign(smoke.SigV4Auth(frozen, REGION), httpx.Request("POST", GATEWAY_URL, json=BODY))
    assert signed.headers["X-Amz-Security-Token"] == "tok"
    assert "Credential=AKIAFAKE/" in signed.headers["Authorization"]


def test_sigv4_auth_signs_the_body(frozen_clock: datetime.datetime) -> None:
    auth = smoke.SigV4Auth(_static_credentials(), REGION)
    first = _sign(auth, httpx.Request("POST", GATEWAY_URL, json=BODY))
    other_body = _sign(auth, httpx.Request("POST", GATEWAY_URL, json={**BODY, "id": 2}))
    same_again = _sign(auth, httpx.Request("POST", GATEWAY_URL, json=BODY))

    # Same clock, same headers (the two bodies even have the same Content-Length): only the
    # payload hash can differ, so a different signature proves the body is signed.
    assert first.headers["X-Amz-Date"] == other_body.headers["X-Amz-Date"] == "20260928T120000Z"
    assert first.headers["Content-Length"] == other_body.headers["Content-Length"]
    assert first.headers["Authorization"] != other_body.headers["Authorization"]
    assert first.headers["Authorization"] == same_again.headers["Authorization"]


def test_sigv4_auth_leaves_hop_by_hop_headers_unsigned_but_sent() -> None:
    request = httpx.Request(
        "POST", GATEWAY_URL, json=BODY,
        headers={"Connection": "keep-alive", "User-Agent": "agent/1", "Mcp-Session-Id": "s1"},
    )
    _sign(smoke.SigV4Auth(_static_credentials(), REGION), request)
    signed = _signed_headers(request)
    assert "connection" not in signed
    assert "user-agent" not in signed
    assert "mcp-session-id" in signed
    assert request.headers["Connection"] == "keep-alive"
    assert request.headers["User-Agent"] == "agent/1"


def test_sigv4_auth_resigning_replaces_a_stale_signature(frozen_clock: datetime.datetime) -> None:
    """A retried request carries the previous Authorization/X-Amz-* headers; they must not leak
    into the new canonical request, and a token header from a previous chain must go away."""
    request = httpx.Request("POST", GATEWAY_URL, json=BODY)
    _sign(smoke.SigV4Auth(_static_credentials(token=FAKE_SESSION), REGION), request)
    assert request.headers["X-Amz-Security-Token"] == FAKE_SESSION

    plain = smoke.SigV4Auth(_static_credentials(), REGION)
    _sign(plain, request)
    fresh = _sign(plain, httpx.Request("POST", GATEWAY_URL, json=BODY))

    assert "X-Amz-Security-Token" not in request.headers
    assert request.headers["Authorization"].count("AWS4-HMAC-SHA256") == 1
    assert request.headers["Authorization"] == fresh.headers["Authorization"]
    assert request.headers.get_list("Authorization") == [fresh.headers["Authorization"]]


def test_sigv4_auth_serves_httpx2_and_httpx_clients_sync_and_async() -> None:
    """mcp 2.x drives an ``httpx2.AsyncClient``; the same object must also be a valid ``httpx``
    auth so non-Claude agents on httpx 0.x can reuse it."""
    seen: dict[str, dict[str, str]] = {}
    auth = smoke.SigV4Auth(_static_credentials(token=FAKE_SESSION), REGION)
    assert isinstance(auth, httpx2.Auth) and isinstance(auth, httpx.Auth)
    assert auth.requires_request_body is True

    def handler2(request: httpx2.Request) -> httpx2.Response:
        seen[request.headers["x-test-path"]] = dict(request.headers)
        return httpx2.Response(200, json={})

    def handler(request: httpx.Request) -> httpx.Response:
        seen[request.headers["x-test-path"]] = dict(request.headers)
        return httpx.Response(200, json={})

    async def run_async() -> None:
        async with httpx2.AsyncClient(auth=auth, transport=httpx2.MockTransport(handler2)) as c2:
            await c2.post(GATEWAY_URL, json=BODY, headers={"x-test-path": "httpx2-async"})
        async with httpx.AsyncClient(auth=auth, transport=httpx.MockTransport(handler)) as c1:
            await c1.post(GATEWAY_URL, json=BODY, headers={"x-test-path": "httpx-async"})

    asyncio.run(run_async())
    with httpx2.Client(auth=auth, transport=httpx2.MockTransport(handler2)) as sync2:
        sync2.post(GATEWAY_URL, json=BODY, headers={"x-test-path": "httpx2-sync"})
    with httpx.Client(auth=auth, transport=httpx.MockTransport(handler)) as sync1:
        sync1.post(GATEWAY_URL, json=BODY, headers={"x-test-path": "httpx-sync"})

    assert set(seen) == {"httpx2-async", "httpx-async", "httpx2-sync", "httpx-sync"}
    for path, headers in seen.items():
        assert headers["authorization"].startswith("AWS4-HMAC-SHA256 "), path
        assert "/bedrock-agentcore/aws4_request" in headers["authorization"], path
        assert headers["x-amz-security-token"] == FAKE_SESSION, path
        assert "x-test-path" in headers["authorization"], path  # custom headers are signed


def test_sigv4_auth_refuses_missing_credentials_up_front() -> None:
    with pytest.raises(smoke.MissingCredentialsError):
        smoke.SigV4Auth(None, REGION)


# ---------------------------------------------------------------- credentials_from_session


class _FakeSession:
    def __init__(self, credentials: Credentials | None) -> None:
        self._credentials = credentials
        self.region_name = REGION

    def get_credentials(self) -> Credentials | None:
        return self._credentials


def test_credentials_from_session_freezes_the_chain() -> None:
    frozen = smoke.credentials_from_session(_FakeSession(_static_credentials(token=FAKE_SESSION)))
    assert isinstance(frozen, ReadOnlyCredentials)
    assert (frozen.access_key, frozen.secret_key, frozen.token) == (
        "AKIAFAKE",
        "secret",
        FAKE_SESSION,
    )


def test_credentials_from_session_explains_an_empty_chain() -> None:
    with pytest.raises(smoke.MissingCredentialsError, match="AWS_PROFILE"):
        smoke.credentials_from_session(_FakeSession(None))


# ---------------------------------------------------------------- check


def test_check_reports_the_missing_names_sorted(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, ...]] = []

    def fake_list_tools(gateway_url: str, region: str, *, session: Any = None,
                        timeout: float = 60.0, sign: bool = True) -> list[str]:
        calls.append((gateway_url, region, session, timeout, sign))
        return ["search_code", "get_component", "list_repositories"]

    monkeypatch.setattr(smoke, "list_tools", fake_list_tools)
    expected = {"search_code", "trace_dependencies", "find_call_chain", "get_component"}
    missing = smoke.check(GATEWAY_URL, REGION, expected, sign=False, timeout=5.0)
    assert missing == ["find_call_chain", "trace_dependencies"]
    assert calls == [(GATEWAY_URL, REGION, None, 5.0, False)]


def test_check_is_empty_when_everything_is_advertised(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(smoke, "list_tools", lambda *a, **k: ["a", "b", "extra_is_fine"])
    assert smoke.check(GATEWAY_URL, REGION, {"a", "b"}) == []


def test_check_accepts_any_iterable_and_the_local_tool_names_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lorekeeper.mcp_server.server import TOOL_NAMES

    monkeypatch.setattr(smoke, "list_tools", lambda *a, **k: list(TOOL_NAMES)[:-1])
    assert smoke.check(GATEWAY_URL, REGION, TOOL_NAMES) == [TOOL_NAMES[-1]]


# ---------------------------------------------------------------- list_tools_async wiring


class _FakeResult:
    def __init__(self, names: list[str], next_cursor: str | None = None) -> None:
        self.tools = [SimpleNamespace(name=name) for name in names]
        self.next_cursor = next_cursor


def _install_transport_fakes(monkeypatch: pytest.MonkeyPatch, seen: dict[str, Any]) -> None:
    @asynccontextmanager
    async def fake_transport(url: str, *, http_client: Any = None,
                             terminate_on_close: bool = True) -> AsyncIterator[Any]:
        seen["url"] = url
        seen["http_client"] = http_client
        seen["terminate_on_close"] = terminate_on_close
        yield ("read-stream", "write-stream")

    class FakeClientSession:
        def __init__(self, read_stream: Any, write_stream: Any,
                     read_timeout_seconds: float | None = None) -> None:
            seen["streams"] = (read_stream, write_stream)
            seen["read_timeout_seconds"] = read_timeout_seconds
            seen["cursors"] = []
            self.pages = {
                None: _FakeResult(["search_code", "get_component"], next_cursor="page-2"),
                "page-2": _FakeResult(["trace_dependencies"]),
            }

        async def __aenter__(self) -> Any:
            return self

        async def __aexit__(self, *exc: object) -> None:
            seen["session_closed"] = True

        async def initialize(self) -> None:
            seen["initialized"] = True

        async def list_tools(self, *, params: Any = None) -> _FakeResult:
            cursor = None if params is None else params.cursor
            seen["cursors"].append(cursor)
            return self.pages[cursor]

    monkeypatch.setattr(smoke, "streamable_http_client", fake_transport)
    monkeypatch.setattr(smoke, "ClientSession", FakeClientSession)


def test_list_tools_wires_sigv4_into_an_httpx2_client_and_walks_every_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}
    _install_transport_fakes(monkeypatch, seen)
    monkeypatch.setattr(
        smoke, "credentials_from_session",
        lambda session=None, region=None: ReadOnlyCredentials("AKIAFAKE", "secret", None),
    )

    names = smoke.list_tools(GATEWAY_URL, REGION, timeout=7.0)

    assert names == ["search_code", "get_component", "trace_dependencies"]
    assert seen["cursors"] == [None, "page-2"]
    assert seen["url"] == GATEWAY_URL
    assert seen["terminate_on_close"] is False  # stateless server: nothing to DELETE
    client = seen["http_client"]
    assert isinstance(client, httpx2.AsyncClient)
    assert isinstance(client.auth, smoke.SigV4Auth)
    assert client.auth.region == REGION and client.auth.service == "bedrock-agentcore"
    assert client.timeout == httpx2.Timeout(7.0)
    assert seen["streams"] == ("read-stream", "write-stream")
    assert seen["read_timeout_seconds"] == 7.0
    assert seen["initialized"] is True and seen["session_closed"] is True


def test_list_tools_sign_false_sends_unsigned_and_never_touches_the_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}
    _install_transport_fakes(monkeypatch, seen)

    def explode(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("credential chain consulted with sign=False")

    monkeypatch.setattr(smoke, "credentials_from_session", explode)
    names = smoke.list_tools(GATEWAY_URL, REGION, sign=False)
    assert names == ["search_code", "get_component", "trace_dependencies"]
    assert seen["http_client"].auth is None


# ---------------------------------------------------------------- the gateway's target prefix


def test_bare_tool_name_strips_the_gateway_target_prefix() -> None:
    # AgentCore Gateway advertises an MCP-server target's tools as <target>___<tool>.
    assert smoke.bare_tool_name("lorekeeper-mcp___list_repositories") == "list_repositories"
    assert smoke.bare_tool_name("plain_name") == "plain_name"
    assert smoke.bare_tool_name("a___b___c") == "c"


def test_check_compares_on_the_bare_names_the_gateway_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(smoke, "list_tools", lambda *a, **k: [
        "lorekeeper-mcp___search_code", "lorekeeper-mcp___get_component",
        "x_amz_bedrock_agentcore_search",
    ])
    assert smoke.check(GATEWAY_URL, REGION, {"search_code", "get_component"}) == []
    assert smoke.check(GATEWAY_URL, REGION, {"search_code", "trace_dependencies"}) == [
        "trace_dependencies"
    ]
