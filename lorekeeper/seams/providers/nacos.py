"""The ``nacos`` value provider stub: Nacos config and naming."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class NacosProvider(UnconfiguredProvider):
    """Nacos config and naming - a stub: registered, never configured, never answering.

    Would read a Nacos config's identity keys (data id and group from the space's
    ``bootstrap*``) and the naming service's registered service names - this corpus's
    registry, and one of the two follow-ups D6 orders first. Identities and
    locators only; a config key the D2 rule calls secret is never read.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "nacos"
