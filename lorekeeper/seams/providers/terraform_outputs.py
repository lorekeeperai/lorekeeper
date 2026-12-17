"""The ``terraform-outputs`` value provider stub: Terraform state outputs."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class TerraformOutputsProvider(UnconfiguredProvider):
    """Terraform state outputs - a stub: registered, never configured, never answering.

    Would read a state's ``outputs`` block the way remote state is read. An
    output marked ``sensitive`` is a secret by the author's own rule and is never
    read; only its name may be cited.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "terraform-outputs"
