"""The ``toml`` value provider: ``[seams.values]`` in ``lorekeeper.toml``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from lorekeeper.seams.providers.base import Resolution, ValueProvider, register_value_provider

if TYPE_CHECKING:
    from lorekeeper.models.config import SeamsConfig

logger = logging.getLogger(__name__)


@register_value_provider
class TomlValueProvider(ValueProvider):
    """Values an operator wrote under ``[seams.values]`` - the first provider to ship.

    The one place an operator already configures Lorekeeper per environment, and
    machine-specific and gitignored like the rest of the file. It holds identities
    and locators only, never secret values: ``SeamsConfig`` refuses a secret-shaped
    key and a credentialed value before this provider is ever built.

    Matching is case-insensitive (``SeamsConfig``'s docstring says why: the
    environment override arrives lower-cased, beside the file's spelling). Of two
    spellings of one name the later wins - the environment's - and the evidence
    cites the key as it was written. Two spellings holding different values are
    logged as a warning naming both keys (never the values): after pydantic-settings'
    merge, a file's ``Foo`` + ``FOO`` cannot be told apart from a file key plus its
    environment override, so it is reported rather than refused.

    The evidence names the table and both places a value can come from -
    ``[seams.values] KEY (lorekeeper.toml or LOREKEEPER_SEAMS__VALUES__KEY)`` - because
    by the time the config is merged nothing records which one it was, and U14
    shows this string: crediting the file for an environment value would be wrong.
    """

    name: ClassVar[str] = "toml"

    def __init__(self, config: SeamsConfig) -> None:
        super().__init__(config)
        self._by_name: dict[str, tuple[str, str]] = {}
        for key, value in config.values.items():
            earlier = self._by_name.get(key.upper())
            if earlier is not None and earlier[1] != value:
                logger.warning("[seams.values] %r and %r name one variable with different values; "
                    "the later, %r, is used", earlier[0], key, key,
                )
            self._by_name[key.upper()] = (key, value)

    def can_handle(self, name: str) -> bool:
        return name.upper() in self._by_name

    def lookup(self, name: str) -> Resolution | None:
        found = self._by_name.get(name.upper())
        if found is None:
            return None
        key, value = found
        return Resolution(name=name, value=value, provider=self.name,
            source=f"provider:{self.name}",
            evidence=f"[seams.values] {key} "
            f"(lorekeeper.toml or LOREKEEPER_SEAMS__VALUES__{key.upper()})",
            kind="identity",
        )
