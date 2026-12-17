"""The ``gcp-secretmanager`` value provider stub: GCP Secret Manager."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class GcpSecretManagerProvider(UnconfiguredProvider):
    """GCP Secret Manager - a stub: registered, never configured, never answering.

    Would read secret *names* and labels, and only an allow-listed secret whose
    payload is an identity. Secret payloads are never fetched otherwise, never stored.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "gcp-secretmanager"
