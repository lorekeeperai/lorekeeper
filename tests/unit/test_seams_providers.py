"""Value providers and the resolution chain (D1/D2/D6).

The registry is the connector pattern; the chain applies the secret rule before
any provider is asked; the toml provider is the one real provider; the twelve
others are stubs held to one contract, so a follow-up that makes one real starts
from a shape the resolver already handles. No network, no SDK, no client.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import ClassVar

import pytest

from lorekeeper.models.config import LorekeeperConfig, SeamsConfig
from lorekeeper.seams.providers import (ProviderUnavailable,
    Resolution,
    ValueProvider,
    ValueResolver,
    get_value_provider,
    register_value_provider,
    registered_value_providers,
)
from lorekeeper.seams.providers import base as providers_base
from lorekeeper.seams.providers.toml import TomlValueProvider

#: D6: the twelve stubs, by registered name.
STUBS = {"ssm", "secretsmanager", "vault", "azure-keyvault", "gcp-secretmanager", "nacos",
    "spring-cloud-config", "consul", "kubernetes", "route53", "terraform-outputs",
    "ci-variables",
}
_STUB_CLASSES = [cls for cls in registered_value_providers() if cls.name in STUBS]


def _seams(**fields) -> SeamsConfig:
    """A SeamsConfig as `LorekeeperConfig` validates it - the startup path."""
    return LorekeeperConfig(seams=fields).seams


# --- the registry ---------------------------------------------------------------


def test_the_registry_holds_toml_and_exactly_the_twelve_stubs():
    assert {cls.name for cls in registered_value_providers()} == STUBS | {"toml"}
    assert registered_value_providers()[0] is TomlValueProvider  # first registered


def test_get_value_provider_is_the_registry_not_a_string_match():
    assert get_value_provider("toml") is TomlValueProvider
    assert get_value_provider("etcd") is None


def test_a_second_provider_under_a_taken_name_is_refused(monkeypatch):
    monkeypatch.setattr(providers_base, "_REGISTRY", dict(providers_base._REGISTRY))

    class _Impostor(ValueProvider):
        name: ClassVar[str] = "ssm"

        def can_handle(self, name: str) -> bool:
            return True

        def lookup(self, name: str) -> Resolution | None:
            return None

    with pytest.raises(ValueError, match="ssm"):
        register_value_provider(_Impostor)


# --- the stub contract, one parametrized test over the registry --------------------


@pytest.mark.parametrize("cls", _STUB_CLASSES, ids=lambda cls: cls.name)
def test_every_stub_holds_the_provider_contract(cls):
    names = [c.name for c in registered_value_providers()]
    assert names.count(cls.name) == 1

    provider = cls(SeamsConfig())
    assert provider.configured is False
    assert provider.can_handle("X") is False
    assert provider.can_handle("ORDER_SERVICE_URL") is False
    with pytest.raises(ProviderUnavailable) as caught:
        provider.lookup("ORDER_SERVICE_URL")
    assert caught.value.provider == cls.name
    # Its docstring states the invariant every provider is held to.
    assert cls.__doc__ and "never" in cls.__doc__ and "secret" in cls.__doc__.lower()

    # Naming it passes startup validation...
    seams = _seams(values={"ORDER_SERVICE_URL": "http://ts-order-service:12031"},
        providers=[cls.name, "toml"],
    )
    # ...and the resolver skips it, records the skip, and falls through to toml.
    resolver = ValueResolver(seams)
    resolution = resolver.resolve("ORDER_SERVICE_URL")
    assert resolution is not None and resolution.provider == "toml"
    assert resolver.tried == [cls.name, "toml"]
    assert resolver.skipped == [cls.name]


def test_a_stub_alone_resolves_nothing_and_says_it_was_skipped():
    resolver = ValueResolver(_seams(providers=["ssm"]))

    assert resolver.resolve("ORDER_SERVICE_URL") is None
    assert resolver.skipped == ["ssm"]


def test_the_toml_provider_is_configured_and_holds_its_own_contract():
    provider = TomlValueProvider(_seams(values={"A_URL": "http://a"}))

    assert provider.configured is True
    assert provider.can_handle("X") is False
    assert provider.lookup("X") is None


_STUB_DIR = Path(providers_base.__file__).parent
#: What a stub module may import: its own package, typing helpers, nothing that
#: could reach a network. A real provider in a follow-up imports its SDK inside
#: the method that needs it, never at module level.
_ALLOWED_IMPORTS = ("__future__", "typing", "lorekeeper.seams")


@pytest.mark.parametrize("cls", _STUB_CLASSES, ids=lambda cls: cls.name)
def test_a_stub_module_imports_no_sdk(cls):
    module = sys.modules[cls.__module__]
    tree = ast.parse(Path(module.__file__).read_text())

    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert imported, "the scan must have seen the stub's own imports"
    assert [m for m in imported if not m.startswith(_ALLOWED_IMPORTS)] == []
    assert Path(module.__file__).parent == _STUB_DIR


def test_importing_the_providers_package_loads_no_cloud_sdk():
    """Checked in a fresh interpreter: this process has boto3 loaded by other tests."""
    import multiprocessing

    from tests.unit import _providers_probe

    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    child = context.Process(target=_providers_probe.probe, args=(queue,))
    child.start()
    try:
        state, loaded = queue.get(timeout=60)
    finally:
        child.join(timeout=10)
        if child.is_alive():
            child.kill()

    # Clean before the import, or an empty list after it would prove nothing.
    assert state == "ok", f"the child had {loaded} loaded before importing the providers"
    assert loaded == []
    assert child.exitcode == 0


@pytest.mark.parametrize("cls", _STUB_CLASSES, ids=lambda cls: cls.name)
def test_exercising_a_stub_builds_no_client(cls, monkeypatch):
    """A stub that reached for boto3 would raise here instead of ProviderUnavailable."""
    import boto3

    def _no_client(*args, **kwargs):
        raise AssertionError("a value provider stub built an AWS client")

    monkeypatch.setattr(boto3, "client", _no_client)
    monkeypatch.setattr(boto3, "Session", _no_client)

    provider = cls(SeamsConfig())
    provider.can_handle("X")
    with pytest.raises(ProviderUnavailable):
        provider.lookup("X")


# --- the chain ------------------------------------------------------------------


class _Spy(ValueProvider):
    """Answers every name, and remembers every name it was asked."""

    name: ClassVar[str] = "spy"
    asked: ClassVar[list[str]] = []
    answer: ClassVar[str] = "http://spied:1"

    @property
    def configured(self) -> bool:
        return True

    def can_handle(self, name: str) -> bool:
        return True

    def lookup(self, name: str) -> Resolution | None:
        type(self).asked.append(name)
        return Resolution(name=name, value=self.answer, provider=self.name,
            source="whatever-the-provider-said", evidence="spy", kind="identity",
        )


@pytest.fixture
def spy(monkeypatch):
    monkeypatch.setattr(providers_base, "_REGISTRY", dict(providers_base._REGISTRY))
    monkeypatch.setattr(_Spy, "asked", [])
    register_value_provider(_Spy)
    return _Spy


def test_a_secret_name_is_never_looked_up(spy):
    resolver = ValueResolver(_seams(providers=["spy"]))

    assert resolver.resolve("ORDER_MYSQL_PASSWORD") is None
    assert spy.asked == []
    assert resolver.tried == []


def test_a_deny_key_extra_keeps_a_name_from_every_provider(spy):
    resolver = ValueResolver(_seams(providers=["spy"], deny_keys=["MYSQL_HOST"]))

    assert resolver.resolve("ORDER_MYSQL_HOST") is None
    assert spy.asked == []


def test_an_allowed_secret_name_is_cited_without_a_value(spy):
    resolver = ValueResolver(_seams(providers=["spy"],
        secret_names={"allow": ["ORDER_MYSQL_PASSWORD"]},
    ))

    resolution = resolver.resolve("ORDER_MYSQL_PASSWORD")

    assert resolution == Resolution(name="ORDER_MYSQL_PASSWORD", value=None, provider="config",
        source="config", evidence="[seams.secret_names] allow "
        "(lorekeeper.toml or LOREKEEPER_SEAMS__SECRET_NAMES__ALLOW)",
        kind="secret-name",
    )
    assert spy.asked == []


def test_the_allow_list_matches_a_name_case_insensitively(spy):
    resolver = ValueResolver(_seams(providers=["spy"],
        secret_names={"allow": ["ORDER_MYSQL_PASSWORD"]},
    ))

    resolution = resolver.resolve("order_mysql_password")
    assert resolution is not None and resolution.kind == "secret-name"


def test_the_first_provider_to_answer_wins_and_is_stamped_as_the_source(spy):
    resolver = ValueResolver(_seams(values={"ORDER_SERVICE_URL": "http://from-toml:1"},
        providers=["spy", "toml"],
    ))

    resolution = resolver.resolve("ORDER_SERVICE_URL")

    assert resolution is not None
    assert (resolution.value, resolution.provider, resolution.source) == ("http://spied:1",
        "spy", "provider:spy")
    assert resolver.tried == ["spy"]


def test_order_is_the_configured_order(spy):
    resolver = ValueResolver(_seams(values={"ORDER_SERVICE_URL": "http://from-toml:1"},
        providers=["toml", "spy"],
    ))

    resolution = resolver.resolve("ORDER_SERVICE_URL")

    assert resolution is not None and resolution.source == "provider:toml"
    assert spy.asked == []


def test_a_provider_answer_carrying_a_credential_is_dropped(spy, monkeypatch):
    """The rule binds providers too: identities and locators, never secrets."""
    monkeypatch.setattr(_Spy, "answer", "http://admin:" + "x" * 6 + "@ts-order-service:1")
    resolver = ValueResolver(_seams(values={"ORDER_SERVICE_URL": "http://from-toml:1"},
        providers=["spy", "toml"],
    ))

    resolution = resolver.resolve("ORDER_SERVICE_URL")

    assert resolution is not None and resolution.source == "provider:toml"
    assert resolver.tried == ["spy", "toml"]


def test_nothing_configured_resolves_nothing():
    resolver = ValueResolver(_seams())

    assert resolver.resolve("ORDER_SERVICE_URL") is None
    assert resolver.tried == ["toml"]
    assert resolver.skipped == []


def test_tried_is_per_resolution(spy):
    resolver = ValueResolver(_seams(values={"A": "a"}, providers=["toml", "spy"]))

    resolver.resolve("A")
    assert resolver.tried == ["toml"]
    resolver.resolve("B")
    assert resolver.tried == ["toml", "spy"]


# --- the toml provider ------------------------------------------------------------


def test_toml_lookup_carries_its_evidence():
    provider = TomlValueProvider(
        _seams(values={"ORDER_SERVICE_URL": "http://ts-order-service:12031"})
    )

    assert provider.lookup("ORDER_SERVICE_URL") == Resolution(name="ORDER_SERVICE_URL",
        value="http://ts-order-service:12031", provider="toml", source="provider:toml",
        evidence="[seams.values] ORDER_SERVICE_URL "
        "(lorekeeper.toml or LOREKEEPER_SEAMS__VALUES__ORDER_SERVICE_URL)",
        kind="identity",
    )


def test_toml_matches_case_insensitively_and_cites_the_key_as_written():
    provider = TomlValueProvider(_seams(values={"Order_Service_Url": "http://a:1"}))

    assert provider.can_handle("ORDER_SERVICE_URL")
    resolution = provider.lookup("order_service_url")
    assert resolution is not None
    assert resolution.name == "order_service_url"
    assert resolution.evidence == ("[seams.values] Order_Service_Url "
        "(lorekeeper.toml or LOREKEEPER_SEAMS__VALUES__ORDER_SERVICE_URL)")


def test_an_env_override_wins_over_the_file_through_the_provider(monkeypatch, tmp_path):
    """The two spellings sit side by side (see test_seams_config); the later one - the
    environment's - is the one the provider answers with."""
    path = tmp_path / "c.toml"
    path.write_text('[seams.values]\nORDER_SERVICE_URL = "http://from-file:1"\n')
    monkeypatch.setenv("LOREKEEPER_CONFIG", str(path))
    monkeypatch.setenv("LOREKEEPER_SEAMS__VALUES__ORDER_SERVICE_URL", "http://from-env:1")

    resolution = ValueResolver(LorekeeperConfig().seams).resolve("ORDER_SERVICE_URL")

    assert resolution is not None and resolution.value == "http://from-env:1"


def test_an_env_value_is_not_credited_to_the_file(monkeypatch, tmp_path):
    """U14 shows the evidence; it must not claim a file the value never came from."""
    monkeypatch.setenv("LOREKEEPER_SEAMS__VALUES__API_DOMAIN", "api.example")

    resolution = ValueResolver(LorekeeperConfig().seams).resolve("API_DOMAIN")

    assert resolution is not None
    assert resolution.evidence == ("[seams.values] api_domain "
        "(lorekeeper.toml or LOREKEEPER_SEAMS__VALUES__API_DOMAIN)")


def test_two_spellings_with_different_values_warn_naming_keys_only(caplog):
    with caplog.at_level("WARNING", logger="lorekeeper.seams.providers.toml"):
        provider = TomlValueProvider(_seams(values={"Order_Url": "http://first:1",
            "ORDER_URL": "http://second:1",
        }))

    resolution = provider.lookup("order_url")
    assert resolution is not None and resolution.value == "http://second:1"
    warning = " ".join(record.getMessage() for record in caplog.records)
    assert "Order_Url" in warning and "ORDER_URL" in warning
    assert "first" not in warning and "second" not in warning


def test_two_spellings_with_one_value_do_not_warn(caplog):
    with caplog.at_level("WARNING", logger="lorekeeper.seams.providers.toml"):
        TomlValueProvider(_seams(values={"Order_Url": "http://a:1", "ORDER_URL": "http://a:1"}))

    assert caplog.records == []
