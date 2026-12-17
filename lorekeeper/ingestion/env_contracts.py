"""Environment contracts, infra side: what Terraform hands a workload.

Two halves, split the way the HTTP seams are:

* the **language tier** (``languages/terraform.py``) reads each file's workloads into
  ``EnvBinding`` records (``env_bindings.py``) *as written* - a key text or template, a value literal or an
  index-aware reference (``hcl_eval.Ref``) - plus the file's locals, ``for_each`` /
  ``count`` expressions and ``sensitive`` variables, as one ``TerraformEnvFacts``. It
  never sees another file, so it resolves nothing;
* the **builder** merges every file's facts and calls ``resolve_env_contracts``, which
  follows the chains across the space and produces the ``SpaceEnvContracts`` that
  ``_run_ingest`` persists as ``env_contracts.json``.

What resolution does, and why each rule is bounded the way it is:

* **exact names only.** An address is looked up by its directory-qualified name, as
  ``_resolve_references`` does: a simple-name fallback would let ``var.x`` in one
  module bind to ``var.x`` in another. An address the space does not declare leaves
  the row as written and counts once in ``unresolved_chains`` - in the corpus, the
  nacos ConfigMap a Helm chart creates would be one, if anything addressed it.
* **env_from expands, and is kept.** A ``secret_ref`` / ``config_map_ref`` whose
  target is a Secret / ConfigMap *of this space* becomes one ``env`` row per data key
  (prefix applied), each chain the source's chain plus the key's own value chain; the
  ``env_from`` row stays, so the number of sources a workload reads is auditable.
* **instances from source, never invented.** A literal index (``["order"]``), a
  ``for_each`` that is a literal list / set / map or a literal local, or - when a plan
  was applied - ``Component.evaluated.instances`` (``source: tool``). A ``for_each``
  none of those reads keeps the template as a ``*`` pattern.
* **for-expression locals and conditionals.** ``{ for s in <literal> : s => <expr> }``
  indexed with a known key substitutes it and continues; ``c ? A : B`` puts A in
  ``chain`` and B in ``alternatives`` with ``conditional = c`` - recorded, never
  picked; ``one(x)`` reads through to ``x``; any other shape stops the chain at the
  local, which stays visible as an address.
* **denial, one rule.** A Secret's own ``data``, ``set_sensitive``, ECS ``secrets``,
  a variable / key / ``source_key`` name matching U2's ``is_secret_key``, a chain
  ending in a ``sensitive = true`` variable, an opaque expression naming a secret,
  and a literal or opaque expression U2's scrub would have to cut (URL userinfo, a
  secret-named parameter) are all denied: no literal, no expression, names and chain
  kept. U2's deny list and scrub are reused, never re-implemented; every row passes
  through ``_secure`` last, so no form can skip it.
* **a fork is never picked.** When the arms of a conditional land on different
  literals, ``literal`` is None - stating one arm's value would be choosing it.

A value a Kubernetes Secret holds is never stored as a literal, whatever its key is
named (ruling R29, fix round 1): the Secret's own ``data`` rows, every row an
``env_from`` expands from a Secret and every ``secret_key_ref`` are denied, their
names and chains kept. ``ORDER_MYSQL_PORT`` reaches the Deployment as a name and the
chain to the Secret, not as ``3306``: what makes a value secret is where its author
put it, and a key-name rule cannot see that.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from lorekeeper.ingestion.configuration.secrets import is_secret_key, scrub_text
from lorekeeper.ingestion.env_bindings import DATA_SOURCE_TYPES, EnvBinding, TerraformEnvFacts
from lorekeeper.ingestion.hcl_eval import (
    Call,
    Cond,
    Expr,
    ForExpr,
    ListExpr,
    Lit,
    MapExpr,
    Ref,
    Scope,
    Template,
    evaluate,
    map_get,
    pattern,
    render_address,
    scope_lookup,
    static_collection,
)
from lorekeeper.models.schema import Component, EnvContract, SpaceEnvContracts

#: Stamps a row's fields with what every row of one binding instance shares (its
#: instance, gate and provenance); the bool says whether evaluation was needed.
Stamp = Callable[[dict[str, object], bool], dict[str, object]]
#: A materialised row and whether its chains named an address the space lacks.
_Made = list[tuple[EnvContract, bool]]

#: Branches a value may fork into before the rest are dropped: a chain of nested
#: conditionals this wide is not a contract anyone reads, and the bound keeps a
#: template of several forked parts from multiplying without limit.
MAX_BRANCHES = 8


@dataclass
class _Branch:
    """One way a value can come out: the addresses it passes, and what it lands on."""

    chain: list[str] = field(default_factory=list)
    literal: str | None = None
    inferred: bool = False
    guard: str | None = None
    sensitive: bool = False
    unresolved: bool = False
    #: ``(bare address, instance key, instance unknown)`` per resource hop, in chain
    #: order. The instance is set only when the index FOLDED to a literal; an index
    #: that did not (``[each.key]`` with no key bound) is flagged unknown and carries
    #: no key - fix round 1: recovering it by parsing the rendered chain text read
    #: ``each.key`` back as an instance and invented ``EACH.KEY_PORT`` from it.
    hops: list[tuple[str, str | None, bool]] = field(default_factory=list)


def _qualify(prefix: str, address: str) -> str:
    return f"{prefix}.{address}" if prefix else address


def _and(*guards: str | None) -> str | None:
    present = [g for g in guards if g]
    return " && ".join(dict.fromkeys(present)) if present else None


def _negate(text: str) -> str:
    return f"!{text}" if text.replace(".", "").replace("_", "").isalnum() else f"!({text})"


def _is_empty(expr: Expr) -> bool:
    """``0``, ``{}``, ``[]`` and ``toset([])`` - what a gate's closed arm looks like."""
    if isinstance(expr, Lit):
        return expr.kind == "number" and expr.value == "0"
    if isinstance(expr, MapExpr):
        return not expr.entries
    if isinstance(expr, ListExpr):
        return not expr.items
    if isinstance(expr, Call) and len(expr.args) == 1 and expr.name in ("toset", "tolist", "tomap"):
        return _is_empty(expr.args[0])
    return False


def gate_of(expr: Expr | None) -> tuple[str | None, Expr | None]:
    """``(guard text, the open arm)`` of ``c ? X : <empty>`` / ``c ? <empty> : X``."""
    if isinstance(expr, Cond):
        if _is_empty(expr.otherwise):
            return expr.text, expr.then
        if _is_empty(expr.then):
            return _negate(expr.text), expr.otherwise
    return None, expr


class _Resolver:
    def __init__(
        self,
        facts: TerraformEnvFacts,
        components: Sequence[Component],
        space_id: str,
        max_depth: int,
        deny_extra: Sequence[str],
    ) -> None:
        self.facts = facts
        self.space_id = space_id
        self.max_depth = max_depth
        self.deny_extra = tuple(deny_extra)
        self.by_qualified: dict[str, Component] = {}
        for component in sorted(components, key=lambda c: c.id):
            self.by_qualified.setdefault(component.qualified_name, component)
        self.data_bindings: dict[str, list[EnvBinding]] = {}
        for binding in facts.bindings:
            if binding.kind == "data":
                qualified = _qualify(binding.module_prefix, binding.workload)
                self.data_bindings.setdefault(qualified, []).append(binding)

    # --- instances ----------------------------------------------------------------

    def instances_of(self, qualified: str) -> tuple[list[tuple[str, Expr]] | None, str | None, str]:
        """``(instances or None, gate, source)`` for a declaration.

        None means a singleton, or a ``for_each`` no rule reads (the gate is still
        returned, so its rows say what they exist under). ``count`` is a gate, never
        an expansion: a count's instances differ by ``count.index`` alone, which no
        environment key in a real estate is templated on.
        """
        declared = self.facts.instances.get(qualified)
        if declared is None:
            return None, None, "ast"
        meta, expr = declared
        gate, _open_arm = gate_of(expr)
        if meta == "count":
            return None, gate, "ast"
        prefix = qualified[: -len(self._address_tail(qualified))].rstrip(".")
        if gate is None:
            found = static_collection(expr, {}, self._locals_for(prefix))
            if found is not None:
                return found, None, "inferred"
        component = self.by_qualified.get(qualified)
        evaluated = component.evaluated if component is not None else None
        if evaluated is not None and evaluated.instances:
            return [(key, Lit(key)) for key in evaluated.instances], None, "tool"
        return None, gate, "ast"

    @staticmethod
    def _address_tail(qualified: str) -> str:
        parts = qualified.split(".")
        for size in (3, 2):
            if len(parts) >= size and parts[-size] in ("data", "ephemeral"):
                return ".".join(parts[-size:])
        return ".".join(parts[-2:])

    def _locals_for(self, prefix: str) -> dict[str, Expr]:
        """The locals of one module, under their unqualified ``local.x`` names."""
        head = f"{prefix}." if prefix else ""
        out: dict[str, Expr] = {}
        for name, value in self.facts.locals.items():
            if not name.startswith(head):
                continue
            rest = name[len(head) :]
            if rest.startswith("local.") and rest.count(".") == 1:
                out[rest] = value
        return out

    # --- following a value --------------------------------------------------------

    def follow(self, expr: Expr | None, scope: Scope, prefix: str, depth: int = 0) -> list[_Branch]:
        if expr is None or depth > self.max_depth:
            return [_Branch()]
        if isinstance(expr, Lit):
            return [_Branch(literal=None if expr.kind == "null" else expr.value)]
        if isinstance(expr, Template):
            folded = evaluate(expr, scope)
            if folded is not None:
                return [_Branch(literal=folded, inferred=True)]
            branches = [_Branch()]
            for part in expr.parts:
                if isinstance(part, Lit):
                    continue
                if evaluate(part, scope) is not None:
                    for branch in branches:
                        branch.inferred = True
                    continue
                branches = self._product(branches, self.follow(part, scope, prefix, depth + 1))
            return branches
        if isinstance(expr, Ref):
            return self._follow_ref(expr, scope, prefix, depth)
        if isinstance(expr, Cond):
            taken = self.follow(expr.then, scope, prefix, depth + 1)
            other = self.follow(expr.otherwise, scope, prefix, depth + 1)
            for branch in taken:
                branch.guard = _and(expr.text, branch.guard)
            for branch in other:
                branch.guard = _and(_negate(expr.text), branch.guard)
            return (taken + other)[:MAX_BRANCHES]
        if isinstance(expr, Call):
            if expr.name == "one" and len(expr.args) == 1:
                return self.follow(expr.args[0], scope, prefix, depth + 1)
            folded = evaluate(expr, scope)
            if folded is not None:
                return [_Branch(literal=folded, inferred=True)]
            branches = [_Branch()]
            for arg in expr.args:
                if isinstance(arg, Lit):
                    continue
                branches = self._product(branches, self.follow(arg, scope, prefix, depth + 1))
            return branches
        return [_Branch()]

    @staticmethod
    def _product(left: list[_Branch], right: list[_Branch]) -> list[_Branch]:
        out: list[_Branch] = []
        for a in left:
            for b in right:
                out.append(
                    _Branch(
                        chain=a.chain + [x for x in b.chain if x not in a.chain],
                        literal=None,
                        inferred=a.inferred or b.inferred,
                        guard=_and(a.guard, b.guard),
                        sensitive=a.sensitive or b.sensitive,
                        unresolved=a.unresolved or b.unresolved,
                        hops=a.hops + b.hops,
                    )
                )
        return out[:MAX_BRANCHES]

    def _follow_ref(self, ref: Ref, scope: Scope, prefix: str, depth: int) -> list[_Branch]:
        bound = scope_lookup(ref.segments, scope)
        if bound is not None:
            return self.follow(bound, scope, prefix, depth + 1)
        if ref.address is None:
            return [_Branch()]  # each.value unbound, count.index: nothing to name
        qualified = _qualify(prefix, ref.address)
        instance = evaluate(ref.instance, scope) if ref.instance is not None else None
        if ref.address.startswith("local."):
            value = self.facts.locals.get(qualified)
            if value is None:
                return [_Branch(chain=[ref.address], unresolved=True)]
            inferred = False
            inner_scope = dict(scope)
            if ref.instance is not None:
                if instance is None:
                    return [_Branch(chain=[ref.address])]
                selected = self._select(value, instance, scope, prefix)
                if selected is None:
                    return [_Branch(chain=[ref.address])]
                value, bindings = selected
                inner_scope.update(bindings)
                inferred = bool(bindings)
            elif isinstance(value, (MapExpr, ListExpr, ForExpr)):
                return [_Branch(chain=[ref.address])]  # a collection: nothing one names
            branches = self.follow(value, inner_scope, prefix, depth + 1)
            for branch in branches:
                branch.chain = [ref.address] + [a for a in branch.chain if a != ref.address]
                branch.inferred = branch.inferred or inferred
            return branches
        numeric = isinstance(ref.instance, Lit) and ref.instance.kind == "number"
        if ref.instance is not None and instance is None:
            rendered = f"{ref.address}[{_instance_text(ref.instance)}]"
        else:
            rendered = render_address(ref.address, instance, numeric=numeric)
        declared = qualified in self.by_qualified
        sensitive = ref.address.startswith("var.") and qualified in self.facts.sensitive
        unknown = ref.instance is not None and instance is None
        return [
            _Branch(
                chain=[rendered],
                sensitive=sensitive,
                unresolved=not declared,
                hops=[(ref.address, instance, unknown)],
            )
        ]

    def _select(
        self, value: Expr, key: str, scope: Scope, prefix: str
    ) -> tuple[Expr, dict[str, Expr]] | None:
        """The element ``value[key]`` names, and the iterator bindings it was made under."""
        if isinstance(value, MapExpr):
            found = map_get(value, key, scope)
            return (found, {}) if found is not None else None
        if isinstance(value, ForExpr) and value.is_object and value.key is not None:
            collection = static_collection(value.collection, scope, self._locals_for(prefix))
            if collection is None:
                return None
            for element_key, element in collection:
                bound: dict[str, Expr] = {value.value_var: element}
                if value.key_var is not None:
                    bound = {value.key_var: Lit(element_key), value.value_var: element}
                if evaluate(value.key, {**scope, **bound}) == key:
                    return value.value, bound
        return None

    # --- rows -----------------------------------------------------------------------

    def rows(self) -> tuple[list[EnvContract], int]:
        out: _Made = []
        for binding in self.facts.bindings:
            qualified = _qualify(binding.module_prefix, binding.workload)
            instances, gate, source = self.instances_of(qualified)
            for key, value in instances if instances is not None else [(None, None)]:
                scope: dict[str, Expr] = {}
                if key is not None and value is not None:
                    scope = {"each.key": Lit(key), "each.value": value}
                out.extend(self._materialize(binding, scope, key, gate, source))
        unresolved = sum(1 for row, flag in out if flag)
        rows = [self._secure(row) for row, _ in out]
        rows.sort(key=_sort_key)
        return rows, unresolved

    def _row(self, binding: EnvBinding, **fields: object) -> EnvContract:
        workload = self.by_qualified.get(_qualify(binding.module_prefix, binding.workload))
        workload_id = (
            workload.id
            if workload is not None
            else f"{self.space_id}::{_qualify(binding.module_prefix, binding.workload)}"
        )
        return EnvContract(
            workload_id=workload_id,
            container=binding.container,
            file=binding.file,
            line=binding.line,
            **fields,  # type: ignore[arg-type]
        )

    def _named(self, key: Expr | None, scope: Scope, prefix: str = "") -> dict[str, object]:
        if key is None:
            return {}
        folded = evaluate(key, scope)
        if folded is not None:
            return {"variable": prefix + folded}
        return {"pattern": prefix + pattern(key, scope)}

    def _value_fields(self, branches: list[_Branch]) -> tuple[dict[str, object], bool]:
        primary = branches[0]
        alternatives = [b.chain for b in branches[1:] if b.chain != primary.chain]
        forked_literal = any(b.literal != primary.literal for b in branches[1:])
        fields: dict[str, object] = {
            "chain": primary.chain,
            "alternatives": alternatives,
            "literal": None if forked_literal else primary.literal,
            "denied": any(b.sensitive for b in branches),
        }
        if primary.guard:
            fields["conditional"] = primary.guard
        return fields, any(b.unresolved for b in branches)

    def _materialize(
        self,
        binding: EnvBinding,
        scope: dict[str, Expr],
        instance: str | None,
        gate: str | None,
        source: str,
    ) -> _Made:
        prefix = binding.module_prefix
        expanded = "inferred" if source == "ast" and instance is not None else source

        def stamp(fields: dict[str, object], inferred: bool) -> dict[str, object]:
            fields["instance"] = fields.get("instance", instance)
            fields["conditional"] = _and(gate, fields.get("conditional"))  # type: ignore[arg-type]
            chosen = expanded if expanded != "ast" else ("inferred" if inferred else "ast")
            fields["source"] = fields.get("source", chosen)
            return fields

        if binding.kind == "opaque":
            fields = stamp({"kind": "opaque", "expression": binding.expression}, False)
            return [(self._row(binding, denied=binding.denied, **fields), False)]

        if binding.kind == "field":
            named = self._named(binding.key, scope)
            fields = stamp({"kind": "field", "source_key": binding.source_key, **named}, False)
            return [(self._row(binding, **fields), False)]

        if binding.kind == "dynamic":
            return self._dynamic(binding, scope, stamp)

        if binding.kind == "env_from":
            return self._env_from(binding, scope, stamp)

        if binding.kind == "env" and binding.source_type is not None:
            return self._key_ref(binding, scope, stamp)

        named = self._named(binding.key, scope, "set:" if binding.kind == "set" else "")
        branches = self.follow(binding.value, scope, prefix)
        value, unresolved = self._value_fields(branches)
        inferred = _key_inferred(binding.key, scope) or any(b.inferred for b in branches)
        if binding.denied:
            value["denied"] = True
        if binding.locator and not value["chain"] and branches[0].literal:
            # Fix round 1: in `source_key`, not `chain`, so `_secure`'s name rule and
            # scrub see it - `chain` holds addresses and is never scrubbed.
            value["source_key"] = branches[0].literal
        fields = stamp({"kind": binding.kind, **named, **value}, inferred)
        return [(self._row(binding, **fields), unresolved)]

    def _dynamic(self, binding: EnvBinding, scope: dict[str, Expr], stamp: Stamp) -> _Made:
        guard, open_arm = gate_of(binding.for_each)
        entries = static_collection(open_arm, scope, self._locals_for(binding.module_prefix))
        if entries is None:
            text = binding.expression
            fields = stamp({"kind": "opaque", "expression": text}, False)
            return [(self._row(binding, **fields), False)]
        iterator = binding.iterator or "env"
        out: _Made = []
        for key, value in entries:
            inner = {**scope, f"{iterator}.key": Lit(key), f"{iterator}.value": value}
            named = self._named(binding.key, inner)
            branches = self.follow(binding.value, inner, binding.module_prefix)
            fields, unresolved = self._value_fields(branches)
            fields["conditional"] = _and(guard, fields.get("conditional"))  # type: ignore[arg-type]
            out.append(
                (self._row(binding, **stamp({"kind": "env", **named, **fields}, True)), unresolved)
            )
        return out

    def _source(
        self, binding: EnvBinding, scope: Scope
    ) -> tuple[list[_Branch], str | None, str | None, bool]:
        """The Secret / ConfigMap an ``env_from`` or key ref reads, if this space has it.

        Returns ``(branches of the name expression, target qualified name or None,
        target instance key or None, whether the target is a Secret)``; the target is
        the first hop on the primary chain that is a data source of this space. A hop
        whose index did not fold names no instance and no target: expanding it would
        need a key the source does not give, so the ``env_from`` row stays as written.
        """
        prefix = binding.module_prefix
        branches = self.follow(binding.value, scope, prefix)
        for bare, instance, unknown in branches[0].hops:
            kind = DATA_SOURCE_TYPES.get(bare.split(".", 1)[0])
            qualified = _qualify(prefix, bare)
            if kind is None or qualified not in self.by_qualified:
                continue
            if unknown:
                return branches, None, None, kind == "secret"
            return branches, qualified, instance, kind == "secret"
        return branches, None, None, binding.source_type == "secret"

    def _data_scope(self, target: str, instance: str | None) -> dict[str, Expr] | None:
        instances, _, _ = self.instances_of(target)
        if instance is None:
            return {} if instances is None else None
        if instances is None:
            # Indexed, but the target's for_each is unreadable: bind nothing. The key
            # alone is not `each.value` for a map, so a template over either stays a
            # `*` pattern rather than being folded from half the binding.
            return {}
        for key, value in instances:
            if key == instance:
                return {"each.key": Lit(key), "each.value": value}
        return None

    def _env_from(self, binding: EnvBinding, scope: dict[str, Expr], stamp: Stamp) -> _Made:
        branches, target, target_instance, secret = self._source(binding, scope)
        source_fields, unresolved = self._value_fields(branches)
        source_fields.pop("literal", None)
        literal = branches[0].literal if not branches[0].chain else None
        out = [
            (
                self._row(
                    binding,
                    **stamp(
                        {
                            "kind": "env_from",
                            **source_fields,
                            "literal": literal,
                            "instance": target_instance or scope_instance(scope),
                        },
                        False,
                    ),
                ),
                unresolved,
            )
        ]
        if target is None:
            return out
        data_scope = self._data_scope(target, target_instance)
        if data_scope is None:
            return out
        head = branches[0].chain
        for data in self.data_bindings.get(target, []):
            named = self._named(data.key, data_scope, binding.prefix or "")
            value_branches = self.follow(data.value, data_scope, data.module_prefix)
            for branch in value_branches:
                branch.chain = head + [a for a in branch.chain if a not in head]
            fields, data_unresolved = self._value_fields(value_branches)
            if secret or data.denied:
                # R29: a value a Secret holds is never stored, whatever its key says.
                fields["denied"] = True
            inferred = _key_inferred(data.key, data_scope) or bool(target_instance)
            fields["instance"] = target_instance or scope_instance(scope)
            row = self._row(binding, **stamp({"kind": "env", **named, **fields}, inferred))
            row.line = binding.line
            out.append((row, data_unresolved))
        return out

    def _key_ref(self, binding: EnvBinding, scope: dict[str, Expr], stamp: Stamp) -> _Made:
        branches, target, target_instance, secret = self._source(binding, scope)
        named = self._named(binding.key, scope)
        head = branches[0].chain
        fields, unresolved = self._value_fields(branches)
        fields["literal"] = None
        inferred = False
        if target is not None and binding.source_key is not None:
            data_scope = self._data_scope(target, target_instance)
            for data in self.data_bindings.get(target, []) if data_scope is not None else []:
                if evaluate(data.key, data_scope or {}) != binding.source_key:
                    continue
                value_branches = self.follow(data.value, data_scope or {}, data.module_prefix)
                for branch in value_branches:
                    branch.chain = head + [a for a in branch.chain if a not in head]
                fields, unresolved = self._value_fields(value_branches)
                inferred = _key_inferred(data.key, data_scope or {}) or bool(target_instance)
                break
        if secret:
            # R29: a `secret_key_ref` reads a Secret's value - never stored as a literal,
            # in-space or not, whatever the referenced key is named.
            fields["denied"] = True
        fields["instance"] = target_instance or scope_instance(scope)
        fields["source_key"] = binding.source_key
        return [
            (self._row(binding, **stamp({"kind": "env", **named, **fields}, inferred)), unresolved)
        ]

    # --- the secret rule ------------------------------------------------------------

    def _secure(self, row: EnvContract) -> EnvContract:
        names = [n for n in (row.variable, row.pattern, row.source_key) if n]
        if any(is_secret_key(name, self.deny_extra) for name in names):
            row.denied = True
        if row.expression is not None and is_secret_key(row.expression, self.deny_extra):
            row.denied = True
        for text in (row.literal, row.expression):
            if text is None or row.denied:
                continue
            scrubbed, removed = scrub_text(text, self.deny_extra)
            if removed or scrubbed != text:
                row.denied = True  # never store a value the scrub had to cut
        if row.source_key is not None:
            scrubbed, removed = scrub_text(row.source_key, self.deny_extra)
            if removed or scrubbed != row.source_key:
                row.denied = True
                row.source_key = None
        if row.denied:
            row.literal = None
            row.expression = None
        return row


def scope_instance(scope: Mapping[str, Expr]) -> str | None:
    key = scope.get("each.key")
    return key.value if isinstance(key, Lit) else None


def _instance_text(expr: Expr) -> str:
    return expr.text if not isinstance(expr, Lit) else f'"{expr.value}"'


def _key_inferred(key: Expr | None, scope: Scope) -> bool:
    """A key that had to be evaluated (a template, a bound iterator) is inferred."""
    return key is not None and not isinstance(key, Lit) and evaluate(key, scope) is not None


def _sort_key(row: EnvContract) -> tuple[str, str, str, str, str, str, int]:
    return (
        row.workload_id,
        row.container or "",
        row.kind,
        row.variable or row.pattern or "",
        row.instance or "",
        row.file,
        row.line,
    )


def resolve_env_contracts(
    facts: TerraformEnvFacts,
    components: Iterable[Component],
    *,
    space_id: str,
    commit_sha: str,
    max_depth: int,
    deny_extra: Sequence[str] = (),
) -> SpaceEnvContracts:
    """Follow every binding of a space across its components and locals (see module doc)."""
    resolver = _Resolver(facts, list(components), space_id, max_depth, deny_extra)
    rows, unresolved = resolver.rows()
    return SpaceEnvContracts(
        space_id=space_id,
        commit_sha=commit_sha,
        rows=rows,
        unresolved_chains=unresolved,
        read_failures=facts.failures,
    )


def env_contract_stats(contracts: SpaceEnvContracts) -> dict[str, int]:
    """The per-run counts ``status.json`` carries: rows, denied rows, unresolved chains."""
    return {
        "env_contracts": len(contracts.rows),
        "env_contracts_denied": sum(1 for row in contracts.rows if row.denied),
        "env_sources_unresolved": contracts.unresolved_chains,
    }
