"""The records the language tier hands the environment-contract pass.

Their own module, apart from the resolver in ``env_contracts.py``, because the
language tier imports them and the resolver imports the configuration tier's secret
rule - which imports the builder, which imports the language tier. A record module
with no dependencies beyond the expression model is what keeps that a line, not a
cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lorekeeper.ingestion.hcl_eval import Expr

#: Resource types whose ``data`` entries are a source ``env_from`` can expand, by the
#: ``source_type`` an ``EnvBinding`` names them with.
DATA_SOURCE_TYPES: dict[str, str] = {
    "kubernetes_secret": "secret",
    "kubernetes_secret_v1": "secret",
    "kubernetes_config_map": "config_map",
    "kubernetes_config_map_v1": "config_map",
}


@dataclass
class EnvBinding:
    """One environment binding, as one file writes it (the language tier's output).

    ``kind`` is the raw form: ``env``, ``env_from``, ``field``, ``set``, ``data``,
    ``dynamic`` (a ``dynamic "env"`` block, expanded by the resolver when its
    ``for_each`` is readable) or ``opaque``. ``value`` is the value as written - for
    ``env_from`` and a ``*_key_ref``, the expression naming the Secret / ConfigMap.
    """

    workload: str
    kind: str
    line: int
    container: str | None = None
    key: Expr | None = None
    value: Expr | None = None
    #: ``secret`` / ``config_map`` for ``env_from`` and ``value_from`` key refs.
    source_type: str | None = None
    #: The key a ``*_key_ref`` reads, or the path a ``field_ref`` reads.
    source_key: str | None = None
    #: ``env_from``'s ``prefix``, when literal.
    prefix: str | None = None
    #: A ``dynamic`` block's ``for_each`` and iterator name.
    for_each: Expr | None = None
    iterator: str | None = None
    #: Denied at the source: ``set_sensitive``, ECS ``secrets``, a Secret's ``data``.
    denied: bool = False
    #: The value says WHERE a secret lives, never what it is - ECS ``valueFrom`` (an
    #: SSM / Secrets Manager ARN or name): a literal one is kept as the chain. Never set
    #: for ``set_sensitive``, whose literal value would be the secret itself.
    locator: bool = False
    #: An ``opaque`` binding's expression text, bounded.
    expression: str | None = None
    #: Filled by ``_emit``, which alone knows the file and its directory.
    file: str = ""
    module_prefix: str = ""


@dataclass
class TerraformEnvFacts:
    """Everything one file (or, merged, one space) offers the resolver.

    ``locals``, ``instances`` and ``sensitive`` are keyed by directory-qualified name
    (``local.x``, ``modules.app.local.x``), because that is the only name that is
    unique across a space's modules.
    """

    bindings: list[EnvBinding] = field(default_factory=list)
    locals: dict[str, Expr] = field(default_factory=dict)
    #: resource -> ("for_each" | "count", expression).
    instances: dict[str, tuple[str, Expr]] = field(default_factory=dict)
    sensitive: set[str] = field(default_factory=set)
    #: Resource blocks whose bindings could not be read (the reader raised). Counted
    #: and logged, never fatal: the file's components are kept regardless.
    failures: int = 0

    def merge(self, other: TerraformEnvFacts) -> None:
        self.bindings.extend(other.bindings)
        for name, value in other.locals.items():
            self.locals.setdefault(name, value)
        for name, instance in other.instances.items():
            self.instances.setdefault(name, instance)
        self.sensitive |= other.sensitive
        self.failures += other.failures
