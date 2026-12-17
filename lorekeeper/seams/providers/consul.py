"""The ``consul`` value provider stub: Consul KV and catalog."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class ConsulProvider(UnconfiguredProvider):
    """Consul KV and catalog - a stub: registered, never configured, never answering.

    Would read a KV key the variable maps to and the catalog's service names.
    Identities and locators only; a key the D2 rule calls secret is never read, and
    an ACL token is never stored.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "consul"
