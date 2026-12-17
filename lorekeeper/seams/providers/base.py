"""Value providers: the registry and the resolution chain.

A *value provider* answers "what does variable X hold?" for a placeholder seam
that neither side's source or configuration resolved. The rule every provider is
held to: it returns **identities and locators** - a hostname, a URL, a name -
**never a secret value**. A secret's *name* may be cited as evidence; that is the
resolver's business, not a provider's, and no provider is ever asked for one.

The shape is the connector registry's (``ingestion/connectors/base.py``):
``@register_value_provider`` on a class, registration as an import side effect of
the package ``__init__``, a lookup by name. The order providers are asked in is
configuration (``[seams] providers``), validated against this registry at
startup, so a typo fails ``LorekeeperConfig()`` rather than resolving nothing.

Every resolved value is stamped with where it came from - ``source`` is
``provider:<name>`` for a provider's answer and ``config`` for a cited secret
name - so a seam resolved this way says so wherever it is shown.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    from lorekeeper.models.config import SeamsConfig


class Resolution(BaseModel):
    """One variable's answer, with its provenance."""

    name: str
    #: None only for ``kind="secret-name"``: a secret's value is never fetched.
    value: str | None
    provider: str
    #: ``provider:<name>`` or ``config`` - the provenance a seam carries.
    source: str
    #: Human-readable pointer to where the value is written.
    evidence: str
    kind: Literal["identity", "secret-name"]


class ProviderUnavailable(Exception):
    """A provider that cannot answer at all - a stub, or one with no configuration.

    A plain exception, not a ``ToolError``: providers run at ingest, never inside
    an MCP tool call, so there is no protocol error to shape.
    """

    def __init__(self, provider: str) -> None:
        super().__init__(f"value provider {provider!r} is not available")
        self.provider = provider


class ValueProvider(ABC):
    """One source of values. Subclass, set ``name``, decorate ``@register_value_provider``."""

    #: The name ``[seams] providers`` uses, and the ``provider:<name>`` provenance.
    name: ClassVar[str]

    def __init__(self, config: SeamsConfig) -> None:
        # Construction does no I/O: the resolver builds every configured provider
        # up front, and building one must never reach a network or an SDK.
        self.config = config

    @property
    def configured(self) -> bool:
        """Whether this provider has what it needs to answer; an unconfigured one is skipped."""
        return True

    @abstractmethod
    def can_handle(self, name: str) -> bool:
        """Whether this provider holds a value for ``name`` - cheap, no lookup."""

    @abstractmethod
    def lookup(self, name: str) -> Resolution | None:
        """The value for ``name``, or None. Never a secret value."""


class UnconfiguredProvider(ValueProvider):
    """The shared shape of a stub (D6): registered, never configured, never answering.

    A stub exists so ``[seams] providers`` can name it, the resolver can skip it and
    say so, and a follow-up that makes it real changes one class rather than the
    chain. It must not import its SDK - a real implementation imports it inside
    ``lookup``, so a bare ``import lorekeeper.seams.providers`` stays offline.
    """

    @property
    def configured(self) -> bool:
        return False

    def can_handle(self, name: str) -> bool:
        return False

    def lookup(self, name: str) -> Resolution | None:
        raise ProviderUnavailable(self.name)


_REGISTRY: dict[str, type[ValueProvider]] = {}


def register_value_provider(cls: type[ValueProvider]) -> type[ValueProvider]:
    """Class decorator: register a value provider under its ``name``.

    A second class under a taken name is refused rather than replacing the first:
    the name is what the config and every stored provenance refer to, so two
    classes behind it would make a resolved value's ``source`` ambiguous.
    """
    if cls.name in _REGISTRY and _REGISTRY[cls.name] is not cls:
        raise ValueError(f"value provider {cls.name!r} is already registered")
    _REGISTRY[cls.name] = cls
    return cls


def registered_value_providers() -> list[type[ValueProvider]]:
    """Registered provider classes, in registration order."""
    return list(_REGISTRY.values())


def get_value_provider(name: str) -> type[ValueProvider] | None:
    """The provider class registered as ``name``, or None.

    A class, not an instance: a provider is built from the ``SeamsConfig`` it
    serves, which only the caller has.
    """
    return _REGISTRY.get(name)


def credential_in_value(value: str, extra: Iterable[str] = ()) -> bool:
    """Whether ``value`` carries a credential: URL userinfo, a secret-named parameter
    or key material (a PEM armor line).

    U2's scrub decides (``configuration/secrets.py``, one rule): anything it would
    remove, or a value it cannot clean with confidence, is a credential here. Where
    the configuration tier *scrubs* such a value, this layer *refuses* it - an
    operator's file and a provider's answer are both meant to hold identities
    only, so a credential in either is an error, not something to clean up.
    """
    # Imported here: the configuration tier's package import is heavy, and
    # `import lorekeeper.seams.providers` must stay light and offline.
    from lorekeeper.ingestion.configuration.secrets import (
        UnscrubbableValue,
        is_key_material,
        scrub_text,
    )

    if is_key_material(value):
        return True
    if "://" not in value and "@" in value:
        # U2's accepted limit: a scheme-less connection string (`u:pw@h:5432/db`,
        # Oracle's `scott/tiger@host`) is not URL-shaped and its scrub keeps it. A
        # hostname or a name never holds an `@`, so outside a URL one is refused.
        return True
    try:
        _, removed = scrub_text(value, extra)
    except UnscrubbableValue:
        return True
    return bool(removed)


def _is_secret_name(name: str, extra: Iterable[str]) -> bool:
    """D2's key rule (U2's ``is_secret_key``), applied to a variable name; imported lazily."""
    from lorekeeper.ingestion.configuration.secrets import is_secret_key

    return is_secret_key(name, extra)


class ValueResolver:
    """The chain: the secret rule first, then the configured providers in order.

    ``tried`` and ``skipped`` describe the most recent ``resolve`` call - every
    provider the chain walked, and those of them that were registered but not
    configured - so a seam left unresolved can show which providers were asked
    (U14). They are reset on every call; the resolver holds no other state, and
    no cache: each answer is the providers' answer at that moment. Being instance
    state, they are overwritten by the next call - a caller resolving many seams
    (U12) copies them per seam before resolving the next.
    """

    def __init__(self, config: SeamsConfig) -> None:
        self.config = config
        self._providers: list[ValueProvider] = []
        for name in config.providers:
            cls = get_value_provider(name)
            if cls is None:
                # `SeamsConfig` validates this at startup; a config built around
                # that validation (`model_construct`) still must not resolve
                # through a provider nobody registered.
                raise ValueError(f"unknown value provider {name!r}")
            self._providers.append(cls(config))
        self._allowed = {allowed.upper() for allowed in config.secret_names.allow}
        self.tried: list[str] = []
        self.skipped: list[str] = []

    def resolve(self, name: str) -> Resolution | None:
        """``name``'s value with its provenance, a citable secret name, or None."""
        self.tried, self.skipped = [], []
        # The secret rule runs before any provider is consulted, so no provider -
        # however it is implemented - is ever asked for a secret's value.
        if _is_secret_name(name, self.config.deny_keys):
            if name.upper() in self._allowed:
                return Resolution(name=name, value=None, provider="config", source="config",
                    evidence="[seams.secret_names] allow "
                    "(lorekeeper.toml or LOREKEEPER_SEAMS__SECRET_NAMES__ALLOW)",
                    kind="secret-name",
                )
            return None
        for provider in self._providers:
            self.tried.append(provider.name)
            if not provider.configured:
                self.skipped.append(provider.name)
                continue
            if not provider.can_handle(name):
                continue
            try:
                answer = provider.lookup(name)
            except ProviderUnavailable:
                self.skipped.append(provider.name)
                continue
            if answer is None or answer.kind != "identity" or answer.value is None:
                continue
            if credential_in_value(answer.value, self.config.deny_keys):
                # The rule binds every provider, not only the toml one validated
                # at startup: an answer carrying a credential is not an answer.
                continue
            return answer.model_copy(update={"provider": provider.name,
                "source": f"provider:{provider.name}",
            })
        return None
