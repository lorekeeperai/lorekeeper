"""The ``azure-keyvault`` value provider stub: Azure Key Vault."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class AzureKeyVaultProvider(UnconfiguredProvider):
    """Azure Key Vault - a stub: registered, never configured, never answering.

    Would read secret *names* and their tags, and only an allow-listed secret whose
    content is an identity (an endpoint hostname). A secret value is never fetched
    otherwise, and never stored.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "azure-keyvault"
