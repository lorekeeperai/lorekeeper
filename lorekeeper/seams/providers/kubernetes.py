"""The ``kubernetes`` value provider stub: the Kubernetes API of a live cluster."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class KubernetesProvider(UnconfiguredProvider):
    """the Kubernetes API of a live cluster - a stub: registered, never configured, never answering.

    Would read ConfigMap data, Service names and Ingress hosts. A Secret's ``data``
    is never read - only a Secret's name and keys may be cited as evidence, the
    same rule U4 applies to Secrets written in Terraform.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "kubernetes"
