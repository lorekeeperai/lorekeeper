"""
The evaluated-output overlay: `terraform show -json` as enrichment.

Source tells you the shape; only evaluation tells you the values. `name =
"${local.name_prefix}-orders"` is what the extractor embeds; `prod-payments-orders`
is what an operator searches for in a log. `terraform show -json`, on a plan or a
state, carries the evaluated attribute and the expanded `count` / `for_each`
instance addresses. The design keeps all of that OUT of the ingest primary:
it needs the binary, `init` with provider downloads, a backend
and cloud credentials, and its output varies with workspace and live state, so one
commit would yield different graphs. So this module is an **overlay**:

* **an operator-supplied artefact, never a run.** The operator produces the JSON
  with their own credentials and hands Lorekeeper the file. Nothing here executes
  `terraform`, ever;
* **overlay, not graph.** Values attach to components the extractor already
  emitted, stamped with a provenance whose ``source`` is ``tool`` - a
  deterministic external tool's evaluated output is neither parsed structure
  (``ast``) nor inference (``heuristic``) nor prose (``llm`` / ``human``). No node
  and no edge is created; an address that names nothing in the space is counted,
  and a ``count`` / ``for_each`` instance is recorded on its declaration's
  overlay, never as a node (TD11);
* **byte-identical without it.** A knowledge base built with no artefact is what
  the extractor wrote: ``Component.evaluated`` is absent, not empty.

Two things the overlay does change, on purpose: the embedding input (an
evaluated value joins ``embedding_text``, so ``components_to_embed`` re-embeds
exactly the components whose values arrived) and the declared identities - a
topic, gateway or service whose name was interpolated in source declared nothing
until now (TD24's deferral), and declares its evaluated name once the overlay
supplies it.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lorekeeper.models.schema import (
    Component,
    EvaluatedOverlay,
    KnowledgeBase,
    ProseProvenance,
)

logger = logging.getLogger(__name__)

#: How many evaluated attributes one component keeps, and how long each may be.
#: The overlay is what an operator greps for - a name, an id, an ARN, a URL - not a
#: copy of the state file.
MAX_EVALUATED_ATTRIBUTES = 16
MAX_EVALUATED_VALUE_CHARS = 200

#: ``aws_subnet.private["eu-west-1a"]`` / ``aws_instance.web[0]`` -> the index part.
_INSTANCE_INDEX = re.compile(r'^(.*?)\[(?:"((?:[^"\\]|\\.)*)"|([^\]]*))\]$')

#: The evaluated names a resource declares - the same table and rules the extractor
#: reads literal names with (`declared_identities_of`), so the overlay
#: declares exactly what source would have declared had it been literal.
from lorekeeper.ingestion.languages.terraform import declared_identities_of


@dataclass(frozen=True)
class PlanResource:
    """One resource row of the plan, with the module path that reaches it."""

    address: str
    module_path: list[str]
    mode: str
    type: str
    name: str
    index: str | None
    values: Mapping[str, Any]

    @property
    def local_address(self) -> str:
        """The address inside its module: ``module.vpc.aws_vpc.main`` -> ``aws_vpc.main``."""
        text = self.address
        for name in self.module_path:
            prefix = f"module.{name}."
            text = text.removeprefix(prefix)
        return text


@dataclass
class OverlayStats:
    """What one overlay pass attached, and what it could not place."""

    matched: int = 0
    instances: int = 0
    declared: int = 0
    unmatched_addresses: list[str] = field(default_factory=list)

    def as_stats(self) -> dict[str, Any]:
        return {
            "plan_overlay_matched": self.matched,
            "plan_overlay_instances": self.instances,
            "plan_overlay_declared": self.declared,
            "plan_overlay_unmatched": len(self.unmatched_addresses),
        }


def load_plan(path: Path) -> dict[str, Any]:
    """Read a ``terraform show -json`` file - a state or a plan - as a dict."""
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"{path}: not a terraform show -json document")
    return data


def _root_module(plan: Mapping[str, Any]) -> Mapping[str, Any]:
    """A state has ``values.root_module``; a plan has ``planned_values.root_module``."""
    for key in ("values", "planned_values"):
        section = plan.get(key)
        if isinstance(section, dict):
            root = section.get("root_module")
            if isinstance(root, dict):
                return root
    return {}


def split_instance_index(address: str) -> tuple[str, str | None]:
    """``aws_subnet.private["eu-west-1a"]`` -> ``("aws_subnet.private", "eu-west-1a")``."""
    match = _INSTANCE_INDEX.match(address)
    if match is None:
        return address, None
    quoted, bare = match.group(2), match.group(3)
    index = quoted if quoted is not None else bare
    return match.group(1), index


def iter_plan_resources(plan: Mapping[str, Any]) -> Iterator[PlanResource]:
    """Every resource in the document, root module first, then each child module."""

    def walk(module: Mapping[str, Any], path: list[str]) -> Iterator[PlanResource]:
        for row in module.get("resources") or []:
            if not isinstance(row, dict) or "address" not in row:
                continue
            index = row.get("index")
            raw_values = row.get("values")
            values: Mapping[str, Any] = raw_values if isinstance(raw_values, dict) else {}
            yield PlanResource(
                address=str(row["address"]),
                module_path=list(path),
                mode=str(row.get("mode") or "managed"),
                type=str(row.get("type") or ""),
                name=str(row.get("name") or ""),
                index=None if index is None else str(index),
                values=values,
            )
        for child in module.get("child_modules") or []:
            if not isinstance(child, dict):
                continue
            address = str(child.get("address") or "")
            name, _ = split_instance_index(address.rsplit(".", 1)[-1])
            yield from walk(child, path + [name])

    yield from walk(_root_module(plan), [])


def _scalar_values(values: Mapping[str, Any]) -> dict[str, str]:
    """The short scalar attributes, in the document's order, bounded."""
    kept: dict[str, str] = {}
    for key, value in values.items():
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif isinstance(value, (int, float)):
            text = str(value)
        elif isinstance(value, str):
            text = value
        else:
            continue  # a list, an object, null: not a value an operator greps for
        if not text or len(text) > MAX_EVALUATED_VALUE_CHARS:
            continue
        kept[key] = text
        if len(kept) >= MAX_EVALUATED_ATTRIBUTES:
            break
    return kept


def _dotted(directory: str) -> str:
    cleaned = directory.strip("/")
    return cleaned.replace("/", ".") if cleaned and cleaned != "." else ""


def apply_plan_overlay(
    kb: KnowledgeBase,
    plan: Mapping[str, Any],
    *,
    plan_root: str,
    commit_sha: str,
) -> OverlayStats:
    """Attach the evaluated values in ``plan`` to the components of ``kb``.

    ``plan_root`` is the repository directory the plan was made in - the root
    module - because a plan addresses resources relative to it and a repository
    may hold several root modules. A child module's resources are placed by
    following the module call from the root (``module.vpc`` -> the ``module_call``
    component -> its ``REFERENCES`` to the local module directory node). A call
    whose source is another space places nothing here: its resources belong to
    that space's overlay.
    """
    # Imported here because inferred_overlay imports this module's bounds.
    from lorekeeper.ingestion.inferred_overlay import refresh_declared, retract_inferred

    stats = OverlayStats()
    retracted = False
    by_qualified: dict[str, Component] = {c.qualified_name: c for c in kb.components}
    by_id: dict[str, Component] = {c.id: c for c in kb.components}
    provenance = ProseProvenance(
        source="tool", commit_sha=commit_sha, confidence=1.0, model_id=None
    )

    def module_prefix(path: list[str]) -> str | None:
        prefix = _dotted(plan_root)
        for name in path:
            call = by_qualified.get(f"{prefix}.module.{name}" if prefix else f"module.{name}")
            if call is None:
                return None
            directory = next(
                (
                    by_id[t]
                    for t in kb.references.get(call.id, [])
                    if t in by_id and by_id[t].type == "module"
                ),
                None,
            )
            if directory is None:
                return None
            prefix = "" if directory.qualified_name == "[root]" else directory.qualified_name
        return prefix

    grouped: dict[str, list[PlanResource]] = {}
    order: list[str] = []
    for row in iter_plan_resources(plan):
        prefix = module_prefix(row.module_path)
        if prefix is None:
            stats.unmatched_addresses.append(row.address)
            continue
        declaration, _ = split_instance_index(row.local_address)
        qualified = f"{prefix}.{declaration}" if prefix else declaration
        if qualified not in by_qualified:
            stats.unmatched_addresses.append(row.address)
            continue
        if qualified not in grouped:
            order.append(qualified)
        grouped.setdefault(qualified, []).append(row)

    for qualified in order:
        rows = grouped[qualified]
        component = by_qualified[qualified]
        first = rows[0]
        instances = [row.index for row in rows if row.index is not None]
        stats.instances += max(0, len(rows) - 1)
        # A plan replaces an inferred overlay - its values AND the identity
        # it declared - so an inferred name is never left beside the evaluated one.
        retracted = retract_inferred(component) or retracted
        declared: list[str] = []
        # EVERY instance row, not `rows[0]`: reading only the first meant a for_each
        # declaration's instances declared only their first name - ts-infra's 27
        # per-service MySQL releases declared `ts-<first key>` and dropped 26, for
        # every kind. Each instance's evaluated identity is an identity of the
        # declaration. `declared_identities_of` applies the table and the content
        # rules (a database chart, a Service fronting a database), so one evaluated
        # name may declare two kinds.
        for row in rows if first.mode == "managed" else []:
            for kind, names in declared_identities_of(row.type, row.values).items():
                for evaluated_name in names:
                    current = (component.declares or {}).get(kind, [])
                    if evaluated_name in current:
                        continue
                    declares = dict(component.declares or {})
                    declares[kind] = current + [evaluated_name]
                    component.declares = declares
                    if evaluated_name not in declared:
                        declared.append(evaluated_name)
                    # Counts (kind, name) additions, not names: a database release
                    # declares `ts-order` as `service` AND `database`, so it adds 2.
                    stats.declared += 1
        component.evaluated = EvaluatedOverlay(
            values=_scalar_values(first.values),
            instances=instances,
            declared_identities=declared,
            provenance=provenance,
            alternatives=None,  # the plan settles every alternative
            inferred_from=None,
        )
        stats.matched += 1

    if stats.declared or retracted:
        refresh_declared(kb)

    logger.info(
        "Plan overlay: %d component(s) valued, %d instance(s), %d identit(ies) declared, "
        "%d address(es) unmatched",
        stats.matched,
        stats.instances,
        stats.declared,
        len(stats.unmatched_addresses),
    )
    return stats
