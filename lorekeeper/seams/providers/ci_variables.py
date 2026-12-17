"""The ``ci-variables`` value provider stub: GitHub Actions / GitLab CI variables."""

from __future__ import annotations

from typing import ClassVar

from lorekeeper.seams.providers.base import UnconfiguredProvider, register_value_provider


@register_value_provider
class CiVariablesProvider(UnconfiguredProvider):
    """GitHub Actions / GitLab CI variables - a stub: registered, never configured, never answering.

    Would read repository and environment *variables* (GitHub Actions ``vars``,
    GitLab CI unmasked variables). CI *secrets* and masked or protected variables are
    never read - their names alone may be cited.

    The invariant every provider holds: identities and locators, never secret
    values. No SDK is imported and no client built until this is implemented.
    """

    name: ClassVar[str] = "ci-variables"
