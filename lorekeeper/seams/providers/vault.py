"""The ``vault`` value provider stub: HashiCorp Vault."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class VaultProvider(UnconfiguredProvider):
    """HashiCorp Vault - a stub: registered, never configured, never answering.

    Would read KV v2 *metadata* and the allow-listed keys of a path that hold
    identities (a hostname, a service URL). Secret values are never read; a path
    or key name may be cited as evidence.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "vault"
