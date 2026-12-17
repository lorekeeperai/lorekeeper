"""The per-hyperspace link config and the alias rung's plumbing.

`hyperspaces/<id>/link_config.json` is the operator's alias table for placeholder
hosts - its own single-writer object, like the doc config beside it. Absent means no
aliases: the alias rung is then not consulted at all, so `alias` is absent from
`tried`; an empty table is consulted and named.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import boto3
import pytest

from lorekeeper.cli import _link_for_space, _link_spaces
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.models.config import SeamsConfig
from lorekeeper.models.schema import (
    Component,
    CrossRepoEdge,
    Hyperspace,
    HyperspaceLinkConfig,
    KnowledgeBase,
)
from lorekeeper.seams.providers.base import ValueResolver
from lorekeeper.storage.local_storage import LocalStorage
from lorekeeper.storage.s3_storage import MalformedLinkConfig, S3Storage
from tests.unit.test_read_cache import ClientError, _FakeS3

CALLER = "web@main"
CALLEE = "orders@main"
HYPERSPACE = "h"
ROUTE = f"{CALLEE}::route:GET:/api/orders"
LINK_CONFIG_KEY = f"hyperspaces/{HYPERSPACE}/link_config.json"


# --- the model ---------------------------------------------------------------------------


def test_the_model_round_trips_and_defaults_to_no_hosts() -> None:
    config = HyperspaceLinkConfig(hyperspace_id=HYPERSPACE, hosts={"ORDER_URL": "order-service"})
    assert HyperspaceLinkConfig.model_validate(config.model_dump()) == config
    empty = HyperspaceLinkConfig(hyperspace_id=HYPERSPACE)
    assert (empty.version, empty.hosts) == ("1.0", {})


def test_a_dict_written_without_a_version_still_validates() -> None:
    config = HyperspaceLinkConfig.model_validate(
        {"hyperspace_id": HYPERSPACE, "hosts": {"ORDER_URL": "http://order-service:8080"}}
    )
    assert config.version == "1.0" and config.hosts == {"ORDER_URL": "http://order-service:8080"}


# --- LocalStorage --------------------------------------------------------------------------


def test_local_storage_round_trips_the_link_config(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path)
    config = HyperspaceLinkConfig(hyperspace_id=HYPERSPACE, hosts={"ORDER_URL": "order-service"})
    key = store.write_link_config(config)
    assert key == LINK_CONFIG_KEY
    assert store.key_path(LINK_CONFIG_KEY).is_file()
    assert store.read_link_config(HYPERSPACE) == config


def test_local_storage_reads_an_absent_link_config_as_none(tmp_path: Path) -> None:
    assert LocalStorage(tmp_path).read_link_config(HYPERSPACE) is None


def test_a_link_config_is_not_listed_as_a_hyperspace(tmp_path: Path) -> None:
    store = LocalStorage(tmp_path)
    store.write_hyperspace(Hyperspace(id=HYPERSPACE, name=HYPERSPACE, space_ids=[]))
    store.write_link_config(HyperspaceLinkConfig(hyperspace_id=HYPERSPACE))
    assert store.list_hyperspaces() == [HYPERSPACE]


# --- S3Storage -----------------------------------------------------------------------------


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> _FakeS3:
    fake = _FakeS3()
    monkeypatch.setattr(boto3, "client", lambda *a, **k: fake)
    return fake


def test_s3_storage_round_trips_the_link_config(api: _FakeS3) -> None:
    store = S3Storage(bucket_name="kb")
    config = HyperspaceLinkConfig(hyperspace_id=HYPERSPACE, hosts={"ORDER_URL": "order-service"})
    assert store.write_link_config(config) == LINK_CONFIG_KEY
    assert LINK_CONFIG_KEY in api.objects
    assert store.read_link_config(HYPERSPACE) == config
    assert store.read_link_config("other") is None


def test_s3_storage_lists_a_link_config_as_no_hyperspace(api: _FakeS3) -> None:
    store = S3Storage(bucket_name="kb")
    store.write_hyperspace(Hyperspace(id=HYPERSPACE, name=HYPERSPACE, space_ids=[]))
    store.write_link_config(HyperspaceLinkConfig(hyperspace_id=HYPERSPACE))
    assert store.list_hyperspaces() == [HYPERSPACE]


def test_a_link_config_read_twice_in_one_request_costs_one_get(api: _FakeS3) -> None:
    store = S3Storage(bucket_name="kb")
    store.write_link_config(HyperspaceLinkConfig(hyperspace_id=HYPERSPACE, hosts={"A": "b"}))
    api.gets.clear(); api.lists.clear()
    with store.request_scope():
        first = store.read_link_config(HYPERSPACE)
        second = store.read_link_config(HYPERSPACE)
    assert first is not None and second is not None and second.hosts == {"A": "b"}
    assert api.lists == [f"hyperspaces/{HYPERSPACE}/"]
    assert api.gets == [LINK_CONFIG_KEY]


def test_an_absent_link_config_under_a_listed_prefix_costs_no_get(api: _FakeS3) -> None:
    store = S3Storage(bucket_name="kb")
    with store.request_scope():
        assert store.read_link_config(HYPERSPACE) is None
    assert api.lists == [f"hyperspaces/{HYPERSPACE}/"]
    assert api.gets == []


# --- the link pass -------------------------------------------------------------------------


def _component(space_id: str, qn: str, ctype: Any, **extra: Any) -> Component:
    return Component(id=f"{space_id}::{qn}", type=ctype, name=qn, qualified_name=qn,
        file_path="app.py", start_line=1, language="python", space_id=space_id, **extra,
    )


def _store(tmp_path: Path) -> LocalStorage:
    store = LocalStorage(tmp_path)
    store.write_knowledge_base(KnowledgeBase(space_id=CALLER, repo_url="https://example.com/web.git",
        commit_sha="a" * 40, service_name="web",
        components=[_component(CALLER, "app.client.call", "function")],
    ))
    store.write_knowledge_base(KnowledgeBase(space_id=CALLEE,
        repo_url="https://example.com/orders.git", commit_sha="b" * 40,
        service_name="order-service",
        components=[_component(CALLEE, "route:GET:/api/orders", "route", framework="flask")],
    ))
    store.write_hyperspace(Hyperspace(id=HYPERSPACE, name=HYPERSPACE, space_ids=[CALLER, CALLEE]))
    return store


def _call() -> ClientCall:
    return ClientCall(space_id=CALLER, caller_qualified_name="app.client.call", method="GET",
        url_pattern="http://${ORDER_URL}/api/orders", file_path="app.py", line=3,
        client_type="requests", caller_component_id=f"{CALLER}::app.client.call",
    )


def _link(store: LocalStorage, link_config: HyperspaceLinkConfig | None) -> CrossRepoEdge:
    edges, _, _ = _link_spaces(store, [CALLER, CALLEE], caller_space_id=CALLER,  # type: ignore[arg-type]
        client_calls=[_call()], symbol_imports=[],
        value_resolver=ValueResolver(SeamsConfig()),
        link_config=link_config,
    )
    (edge,) = [e for e in edges.edges if e.edge_type == "CALLS_REMOTE"]
    return edge


def test_an_alias_in_the_link_config_resolves_the_placeholder_host(tmp_path: Path) -> None:
    edge = _link(_store(tmp_path),
        HyperspaceLinkConfig(hyperspace_id=HYPERSPACE, hosts={"ORDER_URL": "order-service"}),
    )
    assert edge.to_id == ROUTE
    assert edge.resolved_by == "alias"
    assert LINK_CONFIG_KEY in (edge.evidence or "")


def test_without_a_link_config_the_seam_stays_pending_and_alias_is_not_tried(tmp_path: Path) -> None:
    edge = _link(_store(tmp_path), None)
    assert edge.to_id is None and edge.resolved_by is None
    assert edge.tried is not None and "alias" not in edge.tried


def test_an_empty_hosts_table_is_tried_and_leaves_the_seam_pending(tmp_path: Path) -> None:
    edge = _link(_store(tmp_path), HyperspaceLinkConfig(hyperspace_id=HYPERSPACE, hosts={}))
    assert edge.to_id is None
    assert edge.tried is not None and "alias" in edge.tried


def test_link_for_space_reads_the_hyperspaces_link_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lorekeeper import cli
    monkeypatch.setattr(cli, "_seams_value_resolver", lambda: ValueResolver(SeamsConfig()))
    store = _store(tmp_path)
    store.write_link_config(
        HyperspaceLinkConfig(hyperspace_id=HYPERSPACE, hosts={"ORDER_URL": "order-service"})
    )
    outcome = _link_for_space(store, CALLER, client_calls=[_call()], symbol_imports=[])  # type: ignore[arg-type]
    assert outcome.edges is not None
    (edge,) = [e for e in outcome.edges.edges if e.edge_type == "CALLS_REMOTE"]
    assert (edge.to_id, edge.resolved_by) == (ROUTE, "alias")


# --- a malformed object reads as absent (the table is optional) ----------------------------


@pytest.mark.parametrize("body", ["{not json", '{"hyperspace_id": "h", "hosts": ["a"]}'])
def test_local_storage_reads_a_malformed_link_config_as_none_and_warns(
    tmp_path: Path, body: str, caplog: pytest.LogCaptureFixture,
) -> None:
    store = LocalStorage(tmp_path)
    path = store.key_path(LINK_CONFIG_KEY)
    path.parent.mkdir(parents=True)
    path.write_text(body)
    with caplog.at_level("WARNING"):
        assert store.read_link_config(HYPERSPACE) is None
    assert any(r.levelname == "WARNING" and LINK_CONFIG_KEY in r.getMessage()
        for r in caplog.records)


@pytest.mark.parametrize("body", [b"{not json", b'{"hyperspace_id": "h", "hosts": ["a"]}'])
def test_s3_storage_reads_a_malformed_link_config_as_none_and_warns(
    api: _FakeS3, body: bytes, caplog: pytest.LogCaptureFixture,
) -> None:
    api.objects[LINK_CONFIG_KEY] = body
    store = S3Storage(bucket_name="kb")
    with caplog.at_level("WARNING"):
        assert store.read_link_config(HYPERSPACE) is None
    assert any(r.levelname == "WARNING" and LINK_CONFIG_KEY in r.getMessage()
        for r in caplog.records)


# --- strict reads: the CLI's, so a broken table is reported rather than replaced ----------


@pytest.mark.parametrize("body", [b"{not json", b'{"hyperspace_id": "h", "hosts": ["a"]}',
    b"\xff\xfe not utf-8"])
def test_local_storage_strict_read_raises_on_a_malformed_link_config(
    tmp_path: Path, body: bytes,
) -> None:
    store = LocalStorage(tmp_path)
    path = store.key_path(LINK_CONFIG_KEY)
    path.parent.mkdir(parents=True)
    path.write_bytes(body)
    with pytest.raises(MalformedLinkConfig) as caught:
        store.read_link_config(HYPERSPACE, strict=True)
    assert caught.value.key == LINK_CONFIG_KEY
    assert path.read_bytes() == body


@pytest.mark.parametrize("body", [b"{not json", b'{"hyperspace_id": "h", "hosts": ["a"]}'])
def test_s3_storage_strict_read_raises_on_a_malformed_link_config(
    api: _FakeS3, body: bytes,
) -> None:
    api.objects[LINK_CONFIG_KEY] = body
    with pytest.raises(MalformedLinkConfig) as caught:
        S3Storage(bucket_name="kb").read_link_config(HYPERSPACE, strict=True)
    assert caught.value.key == LINK_CONFIG_KEY


def test_strict_reads_of_a_well_formed_or_absent_table_behave_as_lenient(
    tmp_path: Path, api: _FakeS3,
) -> None:
    config = HyperspaceLinkConfig(hyperspace_id=HYPERSPACE, hosts={"A": "b"})
    for store in (LocalStorage(tmp_path), S3Storage(bucket_name="kb")):
        assert store.read_link_config(HYPERSPACE, strict=True) is None
        store.write_link_config(config)
        assert store.read_link_config(HYPERSPACE, strict=True) == config


@pytest.mark.parametrize("strict", [False, True])
def test_an_s3_access_error_is_raised_not_read_as_absent(
    api: _FakeS3, monkeypatch: pytest.MonkeyPatch, strict: bool,
) -> None:
    def denied(**_k: Any) -> None:
        raise ClientError({"Error": {"Code": "AccessDenied", "Message": "x"}}, "GetObject")
    monkeypatch.setattr(api, "get_object", denied)
    with pytest.raises(ClientError):
        S3Storage(bucket_name="kb").read_link_config(HYPERSPACE, strict=strict)


@pytest.mark.parametrize("strict", [False, True])
def test_a_local_permission_error_is_raised_not_read_as_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict: bool,
) -> None:
    store = LocalStorage(tmp_path)
    store.write_link_config(HyperspaceLinkConfig(hyperspace_id=HYPERSPACE))

    def denied(self: Path, *_a: Any, **_k: Any) -> str:
        raise PermissionError("denied")
    monkeypatch.setattr(Path, "read_bytes", denied)
    with pytest.raises(PermissionError):
        store.read_link_config(HYPERSPACE, strict=strict)


def test_the_link_pass_reads_a_malformed_table_leniently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 17's end-to-end shape: a broken table is no table - the seam stays pending."""
    from lorekeeper import cli
    monkeypatch.setattr(cli, "_seams_value_resolver", lambda: ValueResolver(SeamsConfig()))
    store = _store(tmp_path)
    path = store.key_path(LINK_CONFIG_KEY)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    outcome = _link_for_space(store, CALLER, client_calls=[_call()], symbol_imports=[])  # type: ignore[arg-type]
    assert outcome.edges is not None
    (edge,) = [e for e in outcome.edges.edges if e.edge_type == "CALLS_REMOTE"]
    assert edge.to_id is None and edge.resolved_by is None
    assert edge.tried is not None and "alias" not in edge.tried
    assert path.read_text() == "{not json"
