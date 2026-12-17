"""The variable-name join: where a code space's hole meets an infra space's contract.

Two halves, both run at link time and never at query time, both pure over objects the
store already holds - a code space's ``configuration.json`` (U2), an infra space's
``env_contracts.json`` (U4) and its knowledge base - so the linker in ``cli.py`` does the
reads and this module does the joining.

* ``connects_to_annotations`` - the infra pass. For each code space the infra space
  provisions (the ``provisioned_by`` match, handed in rather than re-derived), each
  variable the code space's configuration names is looked up among the contracts of the
  workloads that provision it; a match becomes a ``ConnectsTo`` naming the resource at
  the END of the chain, the workload it reaches the code through, and the ends a
  conditional's other arms lead to. Joined on the NAME alone: neither side's value is
  read, so a denied row (a Secret's key, a password) joins like any other and no value
  crosses.
* ``resolve_placeholder_host`` - the HTTP half. A U1 seam whose host is
  ``${ORDER_SERVICE_URL}`` is rebuilt from a literal the caller's own configuration or
  an infra contract for the caller's workload holds; when no literal names a service
  (none, a localhost or an address, a tie) the chain goes on to the operator's alias
  table, the value providers (U3) and the name heuristic. Two literals that
  disagree are a tie - recorded with both named, never picked - and the rebuilt host goes
  through the same
  ``extract_service_from_url`` floor every literal host does. The infra space that held a
  literal is EVIDENCE: the target is whichever code space declares the rebuilt host, and
  the linker never offers the infra space for a name it provisions (TD26, TD27).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from lorekeeper.cross_repo.client_detector import render_http_target
from lorekeeper.ingestion.configuration.secrets import is_secret_key
from lorekeeper.ingestion.languages.terraform import (GATEWAY_RESOURCE_TYPES,
    SERVICE_RESOURCE_TYPES,
    TOPIC_RESOURCE_TYPES,
)
from lorekeeper.models.schema import (Component,
    ConnectsTo,
    EnvContract,
    HttpMatch,
    KnowledgeBase,
    ProvisionedBy,
    SpaceConfiguration,
    SpaceDeclarations,
    SpaceEnvContracts,
)
from lorekeeper.seams.name_heuristic import match_service
from lorekeeper.seams.providers.base import ValueResolver, credential_in_value
from lorekeeper.seams.resolve import rebuild_match, resolve_placeholder_match

#: Chain roots that are a value read, not a resource connected to: a chain ending in
#: `var.mysql_password` reaches the Secret before it, which is the resource. `data.` is
#: NOT here - a data source reads something that exists, and that is a resource.
_NON_RESOURCE_ROOTS = frozenset(
    {"var", "local", "module", "each", "count", "path", "self", "terraform"}
)

#: Resource types that ARE a database, whatever they are named. The plan-free half of a
#: database identity table; U6 owns the full one (`declares["database"]`), which is read
#: first when present so the two cannot disagree.
_DATABASE_RESOURCE_TYPES = frozenset(
    {
        "aws_db_instance",
        "aws_rds_cluster",
        "aws_rds_cluster_instance",
        "aws_docdb_cluster",
        "aws_dynamodb_table",
        "aws_elasticache_cluster",
        "aws_elasticache_replication_group",
        "aws_neptune_cluster",
        "aws_redshift_cluster",
        "google_sql_database_instance",
        "google_sql_database",
        "google_spanner_instance",
        "google_bigtable_instance",
        "azurerm_mssql_server",
        "azurerm_mssql_database",
        "azurerm_postgresql_server",
        "azurerm_postgresql_flexible_server",
        "azurerm_mysql_server",
        "azurerm_mysql_flexible_server",
        "azurerm_cosmosdb_account",
        "azurerm_redis_cache",
    }
)

#: A Helm chart whose name (the last path segment, before any `-variant`) is a database
#: engine releases a database: `./charts/mysql`, `bitnami/postgresql-ha`.
_DATABASE_CHARTS = frozenset(
    {
        "mysql",
        "mariadb",
        "postgres",
        "postgresql",
        "mongodb",
        "redis",
        "cassandra",
        "mssql",
        "cockroachdb",
        "clickhouse",
        "couchdb",
    }
)

_CHART = re.compile(r'\bchart\s*=\s*"([^"]+)"')
_INSTANCE = re.compile(r"^(?P<bare>[^\[]+)(?P<bracket>\[(?P<key>[^\]]*)\])?$")

EndKind = Literal["database", "service", "topic", "gateway", "unknown"]
Provenance = Literal["ast", "inferred", "tool"]

#: Weakest last: a chain is only as well-founded as its least-read link.
_PROVENANCE_RANK: dict[Provenance, int] = {"ast": 0, "tool": 1, "inferred": 2}


@dataclass(frozen=True)
class CodeSibling:
    """What the infra pass reads of one code space it provisions."""

    configuration: SpaceConfiguration | None
    declared: SpaceDeclarations | None


@dataclass(frozen=True)
class InfraEnvironment:
    """One infra sibling's contracts for the caller's own workloads (the HTTP half)."""

    space_id: str
    workload_ids: frozenset[str]
    #: None when the sibling has no `env_contracts.json` (ingested before U4): named in
    #: the evidence rather than silently counted as "infra was tried".
    contracts: SpaceEnvContracts | None


@dataclass(frozen=True)
class HostResolution:
    """What resolving one placeholder host came to.

    ``match`` is the rebuilt contract - the identity the linker matches routes on - or
    None when the seam stays unresolved (no value, a tie, a value naming no service).
    ``evidence`` says which, with the sources named; ``tried`` is the chain walked,
    copied per seam because the resolver's own record is overwritten by the next call.

    ``rung`` is the step of the chain that produced ``match`` - ``config``,
    ``infra``, ``alias``, ``provider:<name>``, ``name-heuristic`` - or ``unresolved``;
    the linker stamps it as the edge's ``resolved_by``. ``confidence_cap`` bounds the
    edge's confidence when the rung is weaker than a value the repositories wrote
    (None: no cap).
    """

    variable: str
    match: HttpMatch | None
    evidence: str
    tried: tuple[str, ...]
    rung: str = "unresolved"
    confidence_cap: float | None = None

    @property
    def tried_text(self) -> str:
        """``tried: config, infra, provider:toml`` - the suffix every outcome can cite."""
        return "tried: " + ", ".join(self.tried)


@dataclass(frozen=True)
class _Hole:
    """One place a code space names a variable: a configuration row or a datasource."""

    evidence: str
    source: Provenance


# --- addresses --------------------------------------------------------------------------


def _split_instance(address: str) -> tuple[str, str, str | None]:
    """``helm_release.x["order"]`` -> (``helm_release.x``, ``["order"]``, ``order``)."""
    found = _INSTANCE.match(address)
    if found is None:
        return address, "", None
    key = found.group("key")
    if key is not None:
        key = key.strip().strip('"')
    return found.group("bare"), found.group("bracket") or "", key


def _module_prefix(qualified_name: str) -> str:
    """The module directory a declaration sits in, as its qualified name writes it.

    A chain address is relative to the workload's module (U4); the declaration's
    qualified name is that address under the module's dotted directory. The address
    tail is two segments, three for a data source - the rule U4's resolver uses.
    """
    parts = qualified_name.split(".")
    tail = 3 if len(parts) >= 3 and parts[-3] in ("data", "ephemeral") else 2
    return ".".join(parts[:-tail])


def _chain_end(
    chain: Sequence[str], prefix: str, by_qualified: Mapping[str, Component]
) -> tuple[Component, str, str | None] | None:
    """The last resource along ``chain`` that the infra space declares, or None.

    Walked from the far end: a value read (`var.`, `local.`) is skipped for the resource
    before it, and an address no component declares (a ConfigMap a chart creates) is
    skipped too rather than given an id - the join never invents an identity.
    """
    for address in reversed(chain):
        bare, bracket, key = _split_instance(address)
        if bare.split(".", 1)[0] in _NON_RESOURCE_ROOTS or "." not in bare:
            continue
        component = by_qualified.get(f"{prefix}.{bare}" if prefix else bare)
        if component is not None:
            return component, bracket, key
    return None


def _is_database_chart(signature: str | None) -> bool:
    """Whether a Helm release's `chart` names a database engine.

    Read off the declaration's signature, where the language tier renders the
    attribute as written: the chart's last path segment, before any `-variant`
    (`./charts/mysql`, `bitnami/postgresql-ha`), is the engine.
    """
    found = _CHART.search(signature or "")
    if found is None:
        return False
    segment = found.group(1).rstrip("/").rsplit("/", 1)[-1].lower()
    return segment.split("-", 1)[0] in _DATABASE_CHARTS


def end_kind(component: Component) -> EndKind:
    """What the resource at a chain's end is: database, topic, gateway, service or unknown.

    Declared identities first (another unit's `declares["database"]` included), then the
    resource type, then - for a Helm release, which releases anything - the chart it
    installs. A Secret or ConfigMap is `unknown`: it holds values, and what they are
    for is not knowable from the holder.
    """
    declares = component.declares or {}
    parts = component.qualified_name.split(".")
    rtype = parts[-2] if len(parts) >= 2 else ""
    if declares.get("database") or rtype in _DATABASE_RESOURCE_TYPES:
        return "database"
    if rtype == "helm_release" and _is_database_chart(component.signature):
        return "database"
    if declares.get("topic") or rtype in TOPIC_RESOURCE_TYPES:
        return "topic"
    if declares.get("gateway") or rtype in GATEWAY_RESOURCE_TYPES:
        return "gateway"
    if declares.get("service") or rtype in SERVICE_RESOURCE_TYPES:
        return "service"
    return "unknown"


def _weakest(sources: Iterable[Provenance]) -> Provenance:
    return max(sources, key=lambda s: _PROVENANCE_RANK.get(s, 0), default="ast")


# --- connects_to (the infra pass) -------------------------------------------------------


def _holes(sibling: CodeSibling) -> dict[str, list[_Hole]]:
    """Every variable a code space names, with where - NAMES only, never a value.

    Configuration rows give their placeholders, denied rows included (their names are
    what U2 keeps). A datasource another unit extracted (`databases[*].host_var`, U9)
    adds its host variable when the declarations carry it; read getattr-tolerantly so
    the join works with or without that unit.
    """
    holes: dict[str, list[_Hole]] = {}
    configuration = sibling.configuration
    rows = (
        sorted(configuration.rows, key=lambda r: (r.file, r.line, r.key)) if configuration else []
    )
    for row in rows:
        for name in row.placeholders:
            holes.setdefault(name, []).append(_Hole(f"{row.key} ({row.file}:{row.line})", "ast"))
    for use in getattr(sibling.declared, "databases", None) or []:
        variable = getattr(use, "host_var", None)
        if not variable:
            continue
        source = getattr(use, "source", "ast")
        provenance: Provenance = source if source in _PROVENANCE_RANK else "ast"
        holes.setdefault(variable, []).append(
            _Hole(f"databases[{getattr(use, 'engine', None) or '?'}].host_var", provenance)
        )
    return holes


def _render(chain: Sequence[str]) -> str:
    return " <- ".join(chain)


def connects_to_annotations(
    infra: KnowledgeBase,
    contracts: SpaceEnvContracts | None,
    provisioned: Sequence[ProvisionedBy],
    siblings: Mapping[str, CodeSibling],
) -> list[ConnectsTo]:
    """The variables each provisioned code space names, joined to where the infra chain ends.

    Bounded by ``provisioned`` - the infra space's own ``provisioned_by`` rows - so only
    the workloads that provision a code space are consulted for it, and only the code
    spaces handed in (the ones those rows name) are read. One row per (code space,
    variable, workload, end resource, instance); a second contract reaching the same end
    collapses into it, a contract reaching a different end is its own row.
    """
    if contracts is None or not contracts.rows:
        return []
    by_qualified = {c.qualified_name: c for c in infra.components}
    workloads: dict[str, set[str]] = {}
    for note in provisioned:
        if note.from_id.split("::", 1)[0] == infra.space_id:
            workloads.setdefault(note.to_space, set()).add(note.from_id)
    rows: dict[tuple[str, str], list[EnvContract]] = {}
    for row in contracts.rows:
        if row.variable:
            rows.setdefault((row.workload_id, row.variable), []).append(row)

    notes: dict[tuple[str, str, str, str, str], ConnectsTo] = {}
    for space_id in sorted(siblings):
        holes = _holes(siblings[space_id])
        for variable in sorted(holes):
            named = holes[variable]
            where = named[0].evidence + (f" (+{len(named) - 1} more)" if len(named) > 1 else "")
            for workload in sorted(workloads.get(space_id, ())):
                for row in rows.get((workload, variable), []):
                    prefix = _module_prefix(workload.split("::", 1)[-1])
                    end = _chain_end(row.chain, prefix, by_qualified)
                    if end is None:
                        continue
                    component, bracket, instance = end
                    primary = component.id + bracket
                    alternatives: list[str] = []
                    for arm in row.alternatives:
                        other = _chain_end(arm, prefix, by_qualified)
                        if other is None:
                            continue
                        address = other[0].id + other[1]
                        if address != primary and address not in alternatives:
                            alternatives.append(address)
                    key = (space_id, variable, workload, component.id, instance or "")
                    if key in notes:
                        # Same end through another contract (a second container): one
                        # row, but the arms ITS conditional did not take are recorded
                        # too, never dropped with the duplicate.
                        merged = notes[key].alternatives
                        merged.extend(a for a in alternatives if a not in merged)
                        continue
                    evidence = (
                        f"{where} names {variable}; "
                        f"{workload.split('::', 1)[-1]} receives it <- {_render(row.chain)}"
                    )
                    if row.conditional:
                        evidence += f" (under {row.conditional}"
                        if row.alternatives:
                            evidence += "; else " + "; ".join(_render(a) for a in row.alternatives)
                        evidence += ")"
                    notes[key] = ConnectsTo(
                        from_id=component.id,
                        instance=instance,
                        to_space=space_id,
                        variable=variable,
                        via=workload,
                        kind=end_kind(component),
                        source=_weakest([row.source, *(h.source for h in named)]),
                        alternatives=alternatives,
                        evidence=evidence,
                    )
    return [notes[key] for key in sorted(notes)]


# --- placeholder hosts (the HTTP half) --------------------------------------------------


def _config_literals(
    configuration: SpaceConfiguration | None, variable: str
) -> list[tuple[str, str]]:
    """The caller's own literal for ``variable``: (value, where), never from a denied row.

    The row keyed by the name itself (`.env`) or as a process environment
    (`env.<NAME>`: a Dockerfile `ENV`, compose, a manifest). Within the base layer the
    format's own precedence decides (a tfvars over a default is the rule, not a tie);
    every profile row is an alternative (D5) and stays in, so two profiles that
    disagree are a tie rather than a pick.
    """
    if configuration is None:
        return []
    keys = {variable, f"env.{variable}"}
    rows = [
        r for r in configuration.rows if r.key in keys and not r.denied and r.literal is not None
    ]
    base = [r for r in rows if r.profile is None]
    top = max((r.precedence for r in base), default=None)
    chosen = [r for r in base if r.precedence == top] + [r for r in rows if r.profile is not None]
    return [
        (r.literal or "", f"config {r.file}:{r.line} {r.key}")
        for r in sorted(chosen, key=lambda r: (r.file, r.line))
    ]


def _infra_literals(infra: Sequence[InfraEnvironment], variable: str) -> list[tuple[str, str]]:
    """What each infra sibling hands the caller's workloads for ``variable`` as a literal."""
    found: list[tuple[str, str]] = []
    for environment in sorted(infra, key=lambda e: e.space_id):
        if environment.contracts is None:
            continue
        for row in environment.contracts.rows:
            if (
                row.workload_id in environment.workload_ids
                and row.variable == variable
                and not row.denied
                and row.literal is not None
            ):
                workload = row.workload_id.split("::", 1)[-1]
                where = (
                    f"infra {environment.space_id}: {workload} env {variable} "
                    f"({row.file}:{row.line})"
                )
                found.append((row.literal, where))
    return found


def _literal_rung(
    match: HttpMatch, variable: str, literals: Sequence[tuple[str, str, str]]
) -> tuple[HostResolution | None, list[str], bool]:
    """Rung 1: the repositories' own literals, ``(value, where, rung)`` each.

    Returns ``(resolution, notes, tied)``. A literal that rebuilds to no service
    (localhost, an address, empty) is dropped first, each with its own note: it never
    disagrees with one that does name a service. Among the literals left, one outcome
    ends the chain (``rung`` ``config`` or ``infra``, whichever side wrote the winning
    literal - the caller's configuration listed first); two or more are a tie, noted
    with every literal named, never picked, and the chain goes on.
    """
    notes: list[str] = []
    naming: list[tuple[HttpMatch, str, str, str]] = []
    for value, where, rung in literals:
        rebuilt = rebuild_match(match, value)
        if rebuilt is None:
            notes.append(f"{where} = {value} names no service")
        else:
            naming.append((rebuilt, value, where, rung))
    if not naming:
        return None, notes, False
    named = "; ".join(f"{where} = {value}" for _, value, where, _ in naming)
    if len({(m.service, m.path) for m, _, _, _ in naming}) > 1:
        return None, [*notes, f"tie between literals for {variable}, not picked: {named}"], True
    resolved, _, _, rung = naming[0]
    evidence = f"inferred: {match.placeholder} from {named}"
    return HostResolution(variable, resolved, evidence, (), rung=rung), notes, False


def _alias_rung(
    match: HttpMatch,
    variable: str,
    aliases: Mapping[str, str],
    alias_source: str,
    deny: Sequence[str] = (),
) -> tuple[HostResolution | None, str | None]:
    """Rung 2: the operator's alias table - the variable exactly, else case-insensitively.

    Two keys that fold to the same name are a tie: not picked, noted, the chain goes on.
    The table is a plain stored model a hand edit can reach, so its value is re-checked
    here by the literal filter's rule: a credential-bearing value, or a secret-shaped
    variable, is refused with its value withheld, and the chain goes on.
    """
    value = aliases.get(variable)
    if value is None:
        folded = variable.lower()
        keys = sorted(k for k in aliases if k.lower() == folded)
        if len(keys) > 1:
            return None, f"alias: ambiguous keys {', '.join(keys)}"
        value = aliases[keys[0]] if keys else None
    if value is None:
        return None, None
    if credential_in_value(value, deny) or is_secret_key(variable, deny):
        return None, f"alias for {variable} refused as credential-bearing (value withheld)"
    where = f"alias {variable} = {value}" + (f" ({alias_source})" if alias_source else "")
    resolved = rebuild_match(match, value)
    if resolved is None:
        return None, f"{where} names no service"
    return HostResolution(variable, resolved, f"inferred: {where}", (), rung="alias"), None


#: The ceiling on an edge the name heuristic found: below every value read from source,
#: so a guess from a variable's name never outranks a reading (spec section 8.3).
_NAME_HEURISTIC_CAP = 0.5


def _name_heuristic(
    match: HttpMatch, variable: str, service_names: Collection[str]
) -> tuple[HostResolution | None, str | None]:
    """Rung 4: a service named by the variable itself (``seams.name_heuristic``).

    Returns ``(resolution, note)``: the host rebuilt as the one declared service the
    variable's name fits, capped at ``_NAME_HEURISTIC_CAP``; or a note naming a tie,
    never picked; or neither when no declared service fits.
    """
    if not service_names:
        return None, None
    found = match_service(variable, service_names)
    if found is None:
        return None, None
    if found.service is None:
        return None, f"name-heuristic: {variable} ties between {', '.join(found.tied)}"
    resolved = rebuild_match(match, found.service)
    if resolved is None:
        return None, None
    return HostResolution(variable, resolved,
        f"name-heuristic: {variable} names {found.service} by key name ({found.rule})",
        (),
        rung="name-heuristic",
        confidence_cap=_NAME_HEURISTIC_CAP,
    ), None


def resolve_placeholder_host(
    match: HttpMatch,
    *,
    configuration: SpaceConfiguration | None,
    infra: Sequence[InfraEnvironment],
    resolver: ValueResolver | None,
    aliases: Mapping[str, str] | None = None,
    alias_source: str = "",
    service_names: Collection[str] = (),
) -> HostResolution | None:
    """Resolve a placeholder host through the chain.

    In order: a repository literal (the caller's configuration, then an infra
    sibling's contract) that names a service; the operator's alias table; the value
    providers; the name heuristic. A literal naming no service, or two literals that
    disagree, does not end the chain - it is noted in the evidence and the next rung is
    asked. Each rung consulted is appended to ``tried``; an absent alias table (None)
    is not a rung consulted.

    None when there is nothing to attempt: a literal host, or a hole naming no variable
    (`{expr}`, a partly templated host). Otherwise a ``HostResolution`` - rebuilt, with
    the rung that did it, or unresolved with the reasons and the chain tried.
    """
    if match.service or not match.placeholder:
        return None
    variable = match.variable
    if variable is None:
        return None
    # A caller no infra sibling provisions had no contract to read: said so, not counted
    # as an infra lookup that found nothing.
    infra_step = "infra" if infra else "infra (no provisioning sibling)"
    tried = ["config", infra_step]
    target = f"{match.method} {render_http_target(match)}"
    deny = resolver.config.deny_keys if resolver is not None else []
    # What the chain could not use, said rather than silently skipped: an infra sibling
    # with no contracts object, a literal refused as credential-bearing (never its value),
    # a literal or alias naming no service, a tie.
    notes = [f"infra: no contracts for {e.space_id}" for e in infra if e.contracts is None]
    # A literal carrying a credential is not an identity, whichever side wrote it - the
    # rule U3 holds every provider's answer to.
    literals: list[tuple[str, str, str]] = []
    for value, where, rung in [(v, w, "config") for v, w in _config_literals(configuration, variable)] + [
        (v, w, "infra") for v, w in _infra_literals(infra, variable)
    ]:
        if credential_in_value(value, deny):
            notes.append(f"a literal for {variable} was refused as credential-bearing ({where})")
        else:
            literals.append((value, where, rung))

    def outcome(found: HostResolution) -> HostResolution:
        suffix = "".join(f"; {note}" for note in notes)
        return HostResolution(variable, found.match, found.evidence + suffix, tuple(tried),
            rung=found.rung, confidence_cap=found.confidence_cap,
        )

    found, skipped_literals, tied = _literal_rung(match, variable, literals)
    notes.extend(skipped_literals)
    if found is not None:
        return outcome(found)
    if aliases is not None:
        tried.append("alias")
        found, note = _alias_rung(match, variable, aliases, alias_source, deny)
        if found is not None:
            return outcome(found)
        if note is not None:
            notes.append(note)
    # Providers after every repository literal and the operator's alias. A single
    # service-naming literal is never overridden - it ended the chain above; a tie
    # between service-naming repository literals may be broken by an operator's alias
    # or a provider. Both lists are the resolver's record of THIS call, copied before
    # the next seam overwrites them; a provider the chain walked but could not ask is
    # named as skipped, not as tried.
    if resolver is not None:
        answer = resolve_placeholder_match(match, resolver)
        skipped = set(resolver.skipped)
        tried.extend(
            f"provider:{name} (skipped)" if name in skipped else f"provider:{name}"
            for name in resolver.tried
        )
        if answer is not None:
            resolved, resolution = answer
            return outcome(HostResolution(variable, resolved,
                f"inferred: {match.placeholder} = {resolution.value} from {resolution.source} "
                f"({resolution.evidence})",
                (),
                rung=f"provider:{resolution.provider}",
            ))
    # A guess never overrides two concrete literals: after a service-naming tie the
    # name heuristic is not a rung consulted.
    if tied:
        notes.append("name-heuristic skipped: tie between repository literals")
    else:
        tried.append("name-heuristic")
        found, note = _name_heuristic(match, variable, service_names)
        if found is not None:
            return outcome(found)
        if note is not None:
            notes.append(note)
    reason = (f"tie between literals for {variable}" if tied
        else f"host is the placeholder {match.placeholder}, no literal identity"
    )
    return outcome(HostResolution(variable, None,
        f"unresolved: {target} - {reason}; tried: {', '.join(tried)}",
        (),
    ))
