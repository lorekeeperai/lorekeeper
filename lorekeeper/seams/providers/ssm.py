"""The ``ssm`` value provider stub: AWS SSM Parameter Store."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class SsmParameterProvider(UnconfiguredProvider):
    """AWS SSM Parameter Store - a stub: registered, never configured, never answering.

    Would read a ``String`` / ``StringList`` parameter whose name the variable maps to
    (``/train-ticket/ORDER_SERVICE_URL``). A ``SecureString`` is a secret by type and is
    never decrypted or read; its parameter *name* is all a seam may cite.
    One of the two follow-ups D6 orders first.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "ssm"
