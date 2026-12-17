"""The ``spring-cloud-config`` value provider stub: Spring Cloud Config."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class SpringCloudConfigProvider(UnconfiguredProvider):
    """Spring Cloud Config - a stub: registered, never configured, never answering.

    Would read ``/{application}/{profile}`` property sources for the variable's key.
    Identities and locators only: a property the D2 rule calls secret, and any
    ``{cipher}`` value, is never read.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "spring-cloud-config"
