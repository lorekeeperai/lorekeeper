"""The ``route53`` value provider stub: Route 53 / DNS."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class Route53Provider(UnconfiguredProvider):
    """Route 53 / DNS - a stub: registered, never configured, never answering.

    Would map a record name to its target and back - the only sanctioned way an IP
    becomes an identity. Records are identities and locators; nothing here is a
    secret, and no credential is ever stored.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "route53"
