"""The ``secretsmanager`` value provider stub: AWS Secrets Manager."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class SecretsManagerProvider(UnconfiguredProvider):
    """AWS Secrets Manager - a stub: registered, never configured, never answering.

    Names and non-secret JSON keys only. Would list secret *names* and, for a JSON
    secret, the keys an operator allow-lists as identities (``host``, ``dbname``) - never
    ``password``, never the secret string itself. A secret's value is never fetched
    into the index; at most a seam cites the secret's name as evidence.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "secretsmanager"
