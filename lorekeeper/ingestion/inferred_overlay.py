"""Terraform's own configuration applied to its expressions.

U2 reads the configuration layer an infra repository is configured through -
``variables.tf`` defaults, ``terraform.tfvars``, ``*.auto.tfvars``, profile var files,
literal ``locals``, ``TF_VAR_*`` - into ``ConfigRow``s, and U4 built a bounded
whitelist evaluator (``hcl_eval``). This pass applies the one to the other for the
identity and value expressions of the infra components themselves:
``"${var.image_registry}/ts-order-service:${var.image_tags["ts-order-service"]}"``
becomes ``codewisdom/ts-order-service:1.0.1`` on the Deployment's
``Component.evaluated``, stamped ``source: inferred``. It is the plan overlay's
sibling (``plan_overlay.py``) and holds to the same shape - values on the component,
no node, no edge, applied before embeddings - with four rules of its own:

* **a partial fold is no fold.** Every hole of an expression must come from the
  layer; one that does not - a variable with no value, a map without the key, a
  ``data.`` or resource attribute, ``each.key``, ``count.index``, ``path.module``, a
  function outside the whitelist, a conditional - and nothing is written. Writing
  ``codewisdom/ts-order-service:${...}`` would be an identity nobody declared;
* **a profile is an alternative, never a winner (D5).** Which ``-var-file`` a run
  passed is not in the repository. A variable a non-profile row sets resolves with
  Terraform's documented precedence (default < ``TF_VAR_*`` < ``terraform.tfvars`` <
  ``terraform.tfvars.json`` < ``*.auto.tfvars`` in lexical order - R49, which corrected
  U2's ranks); one only profile files set yields one value per
  profile in ``alternatives``, never in ``values`` and never as an identity. An
  instance gate (``for_each`` / ``count``) on an identity-bearing resource records the
  profile rows of the variables it reads the same way, whether or not a default
  exists, because the gate is what decides which identities exist at all;
* **a secret never enters the scope.** A ``sensitive = true`` variable, a denied row
  (U2's D2 rule), a secret-named variable or local, and a scrubbed row are absent -
  the fold stops on them - and a folded value the URL scrub would cut is withheld;
* **the plan replaces it.** The pass runs before ``apply_plan_overlay``; a plan that
  speaks about the same component replaces the inferred overlay and retracts the
  identity it declared (``retract_inferred``), and a ``tool`` overlay already on a
  component is never overwritten by an inference.

Why this pass re-parses the ``.tf`` files rather than reading the knowledge base
(ruling R37): the KB keeps no attribute expressions - a signature holds only the
top-level literal attributes, and the two this unit exists for (a container's
``image``, ``metadata { name }``) are nested. Carrying expressions through the
language tier would mean a shared mutable structure in ``_declaration`` / ``_emit``
that three units were editing at once; a second read-only parse of a space's ~20
files, through the tier's own public helpers (the grammar, ``iter_top_level_blocks``,
``block_header``, ``block_body``, ``attribute_parts``, ``expression_of``), costs
milliseconds. The same precedent as U2's ``terraform_vars`` reader: a tier that reads
values on its own walk. The for_each / count gate is read off the same parse, so the
pass needs nothing from the builder but the components.

Child modules: a variable of a module some local ``module`` block calls takes the
caller's argument, which this pass does not evaluate - so its default is used only
when no caller passes it, and the root's tfvars and ``TF_VAR_*`` never reach it.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import tree_sitter_hcl
from tree_sitter import Language, Node, Parser

from lorekeeper.ingestion.configuration.secrets import (is_secret_key,
    scrub_text,
)
from lorekeeper.ingestion.configuration.terraform_vars import (PRECEDENCE_AUTO,
    PRECEDENCE_DEFAULT,
    PRECEDENCE_TF_VAR,
)
from lorekeeper.ingestion.hcl_eval import (MAX_EVAL_DEPTH,
    STRING_FUNCTIONS,
    Call,
    Cond,
    Expr,
    ForExpr,
    ListExpr,
    Lit,
    MapExpr,
    Ref,
    Template,
    evaluate,
)
from lorekeeper.ingestion.kb_builder import should_exclude
from lorekeeper.ingestion.languages.terraform import (DECLARED_IDENTITIES,
    TOP_LEVEL_BLOCK_TYPES,
    TerraformExtractor,
    TerraformJsonExtractor,
    attribute_parts,
    block_body,
    block_header,
    expression_of,
    iter_top_level_blocks,
    module_directory,
    owned_identities,
    parse_expression,
    relative_module_directory,
)
from lorekeeper.ingestion.plan_overlay import (MAX_EVALUATED_ATTRIBUTES,
    MAX_EVALUATED_VALUE_CHARS,
)
from lorekeeper.models.schema import (Component,
    ConfigRow,
    EvaluatedOverlay,
    KnowledgeBase,
    ProseProvenance,
    SpaceConfiguration,
)

logger = logging.getLogger(__name__)

#: The value attributes folded besides a type's identity attribute: names a caller or
#: an operator addresses. Ids, ARNs and zone ids are deliberately absent - they are
#: assigned by the provider, so no configuration layer holds them.
VALUE_ATTRIBUTES = (
    "image",
    "host",
    "hostname",
    "domain_name",
    "endpoint",
    "url",
    "address",
    "bucket",
)

#: Blocks whose ``image`` is a container image, at whatever depth a spec nests them.
CONTAINER_BLOCKS = ("container", "init_container")

#: ``module`` block arguments that are meta-arguments, not input variables.
_MODULE_META = frozenset({"source", "version", "providers", "count", "for_each", "depends_on"})

#: How sure an inference is: the repository's own layer, read exactly - but a run
#: may still override it (``-var``, a profile), which is the plan's to say.
INFERRED_CONFIDENCE = 0.8

_HCL_SUFFIXES = (".tf", ".tofu")
_JSON_SUFFIXES = (".tf.json", ".tofu.json")


@dataclass
class InferredOverlayStats:
    """What one inferred pass wrote, and what it could not read."""

    #: Components given an inferred overlay.
    components: int = 0
    #: Values written into ``evaluated.values``.
    values: int = 0
    #: Identities added to ``declares`` by this pass.
    identities: int = 0
    #: Components with an ``alternatives`` entry.
    alternatives: int = 0
    #: Folded values (and alternatives) withheld because the scrub would cut them.
    withheld: int = 0
    #: Attribute folds that met a top-rank tie; the candidates are in `alternatives`.
    ties: int = 0
    #: Files or components the pass could not read - counted, never raised.
    failures: int = 0

    def as_stats(self) -> dict[str, Any]:
        return {
            "inferred_overlay_components": self.components,
            "inferred_overlay_values": self.values,
            "inferred_overlay_identities": self.identities,
            "inferred_overlay_alternatives": self.alternatives,
            "inferred_overlay_withheld": self.withheld,
            "inferred_overlay_ties": self.ties,
            "inferred_overlay_failures": self.failures,
        }


# --- the parse: both syntaxes into one small block model ------------------------------


@dataclass
class _Body:
    """A block body as data: its attributes as expressions and its nested blocks."""

    attributes: dict[str, Expr] = field(default_factory=dict)
    blocks: list[tuple[str, _Body]] = field(default_factory=list)


@dataclass
class _Block:
    block_type: str
    labels: list[str]
    body: _Body
    file: str


_PARSER: Parser | None = None


def _hcl_parser() -> Parser:
    global _PARSER
    if _PARSER is None:
        _PARSER = Parser(Language(tree_sitter_hcl.language()))
    return _PARSER


def _hcl_body(node: Node | None) -> _Body:
    body = _Body()
    for child in node.children if node is not None else ():
        if child.type == "attribute":
            name, value = attribute_parts(child)
            if name and value is not None:
                body.attributes.setdefault(name, expression_of(value))
        elif child.type == "block":
            block_type, _ = block_header(child)
            if block_type in TOP_LEVEL_BLOCK_TYPES:
                continue  # recovery mis-nested a top-level block (TD9)
            body.blocks.append((block_type, _hcl_body(block_body(child))))
    return body


def _hcl_blocks(rel_path: str, data: bytes) -> list[_Block]:
    root = _hcl_parser().parse(data).root_node
    return [
        _Block(block_type, labels, _hcl_body(block_body(block)), rel_path)
        for block in iter_top_level_blocks(root)
        for block_type, labels in [block_header(block)]
    ]


def _json_expr(value: Any) -> Expr:
    """A JSON value as the expression Terraform's JSON syntax reads it as: a string
    is a template (``"${var.x}"``), read with the HCL grammar - the JSON twin's trick."""
    if isinstance(value, bool):
        return Lit("true" if value else "false", kind="bool")
    if isinstance(value, (int, float)):
        return Lit(str(value), kind="number")
    if value is None:
        return Lit("", kind="null")
    if isinstance(value, str):
        return parse_expression(json.dumps(value))
    if isinstance(value, list):
        return ListExpr(tuple(_json_expr(item) for item in value), json.dumps(value))
    if isinstance(value, dict):
        return MapExpr(
            tuple((Lit(str(k)), _json_expr(v), 0) for k, v in value.items()), json.dumps(value)
        )
    return Lit("", kind="null")


def _json_body(value: Mapping[str, Any]) -> _Body:
    body = _Body()
    for key, item in value.items():
        body.attributes[key] = _json_expr(item)
        # JSON cannot tell a nested block from an object attribute without the
        # provider schema; both readings are kept and the lookup decides.
        if isinstance(item, dict):
            body.blocks.append((key, _json_body(item)))
        elif isinstance(item, list) and item and all(isinstance(i, dict) for i in item):
            body.blocks.extend((key, _json_body(i)) for i in item)
    return body


def _json_bodies(value: Any) -> Iterator[Mapping[str, Any]]:
    for item in value if isinstance(value, list) else [value]:
        if isinstance(item, dict):
            yield item


def _json_blocks(rel_path: str, data: bytes) -> list[_Block]:
    top = json.loads(data)
    if not isinstance(top, dict):
        raise TypeError(f"{rel_path}: not a Terraform JSON document")
    blocks: list[_Block] = []
    for block_type, value in top.items():
        if block_type == "locals":
            for item in _json_bodies(value):
                blocks.append(_Block("locals", [], _json_body(item), rel_path))
            continue
        if not isinstance(value, dict):
            continue
        if block_type in ("resource", "data", "ephemeral"):
            for type_label, by_name in value.items():
                for name, body in (by_name.items() if isinstance(by_name, dict) else ()):
                    for item in _json_bodies(body):
                        blocks.append(
                            _Block(block_type, [type_label, name], _json_body(item), rel_path)
                        )
        elif block_type in ("variable", "module", "output"):
            for name, body in value.items():
                for item in _json_bodies(body):
                    blocks.append(_Block(block_type, [name], _json_body(item), rel_path))
    return blocks


def _terraform_files(repo_path: Path, exclude_patterns: Iterable[str]) -> list[Path]:
    """The space's Terraform files, with the builder's excludes and OpenTofu's shadow rule."""
    patterns = list(exclude_patterns)
    hcl: list[Path] = []
    as_json: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(repo_path):
        rel_dir = Path(dirpath).relative_to(repo_path)
        dirnames[:] = sorted(d for d in dirnames if not should_exclude(str(rel_dir / d), patterns))
        for filename in sorted(filenames):
            if should_exclude(str(rel_dir / filename), patterns):
                continue
            if filename.endswith(_JSON_SUFFIXES):
                as_json.append(Path(dirpath) / filename)
            elif filename.endswith(_HCL_SUFFIXES):
                hcl.append(Path(dirpath) / filename)
    return TerraformExtractor().filter_files(hcl) + TerraformJsonExtractor().filter_files(as_json)


def _read_blocks(repo_path: Path, exclude_patterns: Iterable[str]) -> tuple[list[_Block], int]:
    blocks: list[_Block] = []
    failures = 0
    for path in _terraform_files(repo_path, exclude_patterns):
        rel_path = path.relative_to(repo_path).as_posix()
        try:
            data = path.read_bytes()
            reader = _json_blocks if rel_path.endswith(_JSON_SUFFIXES) else _hcl_blocks
            blocks.extend(reader(rel_path, data))
        except Exception as exc:  # noqa: BLE001 - one unreadable file must not stop the pass
            logger.warning("Inferred overlay: %s not read: %s", rel_path, exc)
            failures += 1
    return blocks, failures


# --- the scope: U2's rows, per module directory ---------------------------------------


@dataclass(frozen=True)
class _Value:
    """One usable configuration value: its expression, its text, and where it came from."""

    expr: Expr
    text: str
    file: str
    precedence: int


@dataclass
class _Var:
    #: The non-profile winner, or None (no row, a tie, or a top row with no usable value).
    winner: _Value | None = None
    #: The disagreeing candidates of a top-rank tie: recorded, never picked.
    tied: list[_Value] = field(default_factory=list)
    #: True when only profile files set the variable: the case that forks.
    profile_only: bool = False
    #: profile -> the value that profile's var file writes; None when it writes one
    #: that is not a usable value (an example's `<stand-in>`): unknown in that profile,
    #: never the base value instead.
    profiles: dict[str, _Value | None] = field(default_factory=dict)


@dataclass
class _Module:
    directory: str
    is_root: bool
    variables: dict[str, _Var] = field(default_factory=dict)
    #: name -> (expression, file) for the non-secret locals of the directory.
    locals: dict[str, tuple[Expr, str]] = field(default_factory=dict)
    #: The profile names the directory's var files define.
    profiles: list[str] = field(default_factory=list)


def _is_literal(expr: Expr) -> bool:
    if isinstance(expr, Lit):
        return True
    if isinstance(expr, ListExpr):
        return all(_is_literal(item) for item in expr.items)
    if isinstance(expr, MapExpr):
        return all(isinstance(k, Lit) and _is_literal(v) for k, v, _ in expr.entries)
    return False


def _row_value(row: ConfigRow) -> _Value | None:
    """The value a row offers the scope, or None - denied, scrubbed, a stand-in, a hole."""
    if row.denied or row.scrubbed:
        return None
    if row.literal is not None:
        expr: Expr = Lit(row.literal)
        text = row.literal
    elif row.raw and row.raw[:1] in "{[":
        # A collection is canonical HCL text (U2's renderer); only a fully literal
        # one is a value - a redacted member renders as `<denied>` and fails here.
        expr = parse_expression(row.raw)
        if not _is_literal(expr):
            return None
        text = row.raw
    else:
        return None
    return _Value(expr, text, row.file, row.precedence)


def _winner(rows: list[ConfigRow]) -> tuple[_Value | None, list[_Value]]:
    """Terraform's precedence over the non-profile rows: ``(winner, [])``, or
    ``(None, tied candidates)`` on a tie, or ``(None, [])`` on an unusable top."""
    if not rows:
        return None, []
    top = max(row.precedence for row in rows)
    candidates = [row for row in rows if row.precedence == top]
    if len(candidates) > 1 and top == PRECEDENCE_AUTO:
        # *.auto.tfvars load in lexical order of file name: the last one loaded wins.
        candidates = [max(candidates, key=lambda r: (PurePosixPath(r.file).name, r.line))]
    values = [_row_value(row) for row in candidates]
    usable = [value for value in values if value is not None]
    if len(usable) != len(values):
        return None, []  # the value that wins is unknown: never fall back to a weaker one
    if len({value.text for value in usable}) != 1:
        # Two sources of one rank disagree (two `.env` files' TF_VAR_x): a tie, never
        # picked - the candidates are kept so the fold can record each one.
        distinct: dict[str, _Value] = {}
        for value in usable:
            distinct.setdefault(value.text, value)
        return None, list(distinct.values())
    return usable[0], []


def _modules(blocks: list[_Block], configuration: SpaceConfiguration) -> dict[str, _Module]:
    directories = {module_directory(block.file) for block in blocks}
    called: set[str] = set()
    passed: dict[str, set[str]] = {}
    sensitive: set[str] = set()
    for block in blocks:
        directory = module_directory(block.file)
        if block.block_type == "module":
            source = block.body.attributes.get("source")
            if isinstance(source, Lit):
                target = relative_module_directory(directory, source.value)
                if target is not None:
                    called.add(target)
                    passed.setdefault(target, set()).update(
                        set(block.body.attributes) - _MODULE_META
                    )
        elif block.block_type == "variable" and block.labels:
            flag = block.body.attributes.get("sensitive")
            # A computed `sensitive` is read as set: the flag's only job is to withhold.
            if flag is not None and not (isinstance(flag, Lit) and flag.value == "false"):
                sensitive.add(block.labels[0])

    rows_by_key: dict[str, list[ConfigRow]] = {}
    denied_keys: set[str] = set()
    for row in configuration.rows:
        if row.key.startswith(("var.", "local.")):
            rows_by_key.setdefault(row.key, []).append(row)
            # A scrubbed row is withheld too: the locals are read off this pass's own
            # parse, and the value U2 had to cut must not come back through it.
            if row.denied or row.scrubbed:
                denied_keys.add(row.key)

    modules: dict[str, _Module] = {}
    for directory in sorted(directories):
        module = _Module(directory=directory, is_root=directory not in called)
        profiles: set[str] = set()
        for key, rows in rows_by_key.items():
            if not key.startswith("var."):
                continue
            name = key[len("var.") :]
            if key in denied_keys or name in sensitive or is_secret_key(key):
                continue  # never in the scope: the fold stops on it
            here = [r for r in rows if module_directory(r.file) == directory]
            if module.is_root:
                base = [r for r in here if r.profile is None] + [
                    r
                    for r in rows
                    if r.profile is None
                    and r.precedence == PRECEDENCE_TF_VAR
                    and module_directory(r.file) != directory
                ]
            else:
                base = [r for r in here if r.profile is None and r.precedence == PRECEDENCE_DEFAULT]
                if name in passed.get(directory, set()):
                    base = []  # the caller's argument decides; it is not evaluated here
            winner, tied = _winner(base)
            variable = _Var(winner=winner, tied=tied)
            if module.is_root:
                for row in sorted(here, key=lambda r: r.line):
                    if row.profile is not None:
                        variable.profiles[row.profile] = _row_value(row)
                        profiles.add(row.profile)
            variable.profile_only = not base and any(
                value is not None for value in variable.profiles.values()
            )
            if variable.winner is not None or variable.profile_only or variable.tied:
                module.variables[name] = variable
        module.profiles = sorted(profiles)
        modules[directory] = module

    for block in blocks:
        if block.block_type != "locals":
            continue
        module = modules[module_directory(block.file)]
        for name, expr in block.body.attributes.items():
            key = f"local.{name}"
            if key in denied_keys or is_secret_key(key):
                continue
            module.locals.setdefault(name, (expr, block.file))
    return modules


# --- the fold ------------------------------------------------------------------------


class _Stop(Exception):
    """The expression has a hole the layer cannot fill: no fold."""


class _NeedsProfile(Exception):
    """The expression reaches a variable only profile files set: fold per profile."""


class _Tie(Exception):
    """The expression reaches a variable whose top rank is a tie: fold per candidate."""

    def __init__(self, name: str, candidates: list[_Value]) -> None:
        super().__init__(name)
        self.name = name
        self.candidates = candidates


def _ref_is_plain(ref: Ref) -> bool:
    """True when ``ref.segments`` and ``ref.instance`` are the WHOLE traversal.

    The model keeps the index written straight after the address and drops any
    other index and anything after a splat; ``var.m["a"]["b"]`` would read as
    ``var.m["a"]``, a plausible wrong value. Those shapes stop the fold instead.
    """
    out: list[str] = []
    depth = 0
    quoted = False
    escaped = False
    indexes = 0
    for char in ref.text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"' and depth:
            quoted = True
            continue
        if char == "[":
            if depth == 0:
                indexes += 1
            depth += 1
            continue
        if char == "]":
            depth -= 1
            continue
        if depth == 0 and not char.isspace():
            out.append(char)
    if indexes > (1 if ref.instance is not None else 0):
        return False
    return "".join(out) == ".".join(ref.segments)


class _Folder:
    """One fold of one expression, in one world: the base layer, one profile, or one
    candidate of a tie (``forced``)."""

    def __init__(
        self,
        module: _Module,
        profile: str | None,
        forced: tuple[str, _Value] | None = None,
    ) -> None:
        self.module = module
        self.profile = profile
        self.forced = forced
        self.used: list[dict[str, str]] = []
        self.profile_files: list[str] = []

    def value(self, expr: Expr) -> str | None:
        try:
            folded = evaluate(self._sub(expr, 0), {})
        except _Stop:
            return None
        return folded

    def _use(self, entry: dict[str, str]) -> None:
        if entry not in self.used:
            self.used.append(entry)

    def _sub(self, expr: Expr, depth: int) -> Expr:
        if depth > MAX_EVAL_DEPTH:
            raise _Stop
        if isinstance(expr, Lit):
            return expr
        if isinstance(expr, Ref):
            return self._ref(expr, depth + 1)
        if isinstance(expr, Template):
            return Template(tuple(self._sub(p, depth + 1) for p in expr.parts), expr.text)
        if isinstance(expr, Call):
            if expr.name not in STRING_FUNCTIONS:
                raise _Stop
            return Call(expr.name, tuple(self._sub(a, depth + 1) for a in expr.args), expr.text)
        if isinstance(expr, ListExpr):
            return ListExpr(tuple(self._sub(i, depth + 1) for i in expr.items), expr.text)
        if isinstance(expr, MapExpr):
            return MapExpr(
                tuple(
                    (self._sub(k, depth + 1), self._sub(v, depth + 1), line)
                    for k, v, line in expr.entries
                ),
                expr.text,
            )
        raise _Stop  # a conditional, a for-expression, an operation: the plan's

    def _ref(self, ref: Ref, depth: int) -> Expr:
        if depth > MAX_EVAL_DEPTH:
            raise _Stop
        address = ref.address
        if address is None or not address.startswith(("var.", "local.")):
            raise _Stop  # each., count., path., data., a resource, a module output
        if not _ref_is_plain(ref):
            raise _Stop
        root, name = address.split(".", 1)
        base = self._variable(name) if root == "var" else self._local(name)
        keys: list[str] = []
        if ref.instance is not None:
            key = evaluate(self._sub(ref.instance, depth + 1), {})
            if key is None:
                raise _Stop
            keys.append(key)
        keys.extend(ref.segments[2:])
        for key in keys:
            base = self._select(base, key, depth + 1)
        return self._sub(base, depth + 1)

    def _select(self, base: Expr, key: str, depth: int) -> Expr:
        if isinstance(base, Ref):
            base = self._ref(base, depth + 1)
        if isinstance(base, MapExpr):
            found: Expr | None = None
            for entry_key, value, _ in base.entries:
                folded = evaluate(self._sub(entry_key, depth + 1), {})
                if folded is None:
                    raise _Stop  # an unknown key might be the one asked for
                if folded == key:
                    found = value  # a later duplicate wins, as in Terraform
            if found is None:
                raise _Stop
            return found
        if isinstance(base, ListExpr) and key.isdigit() and int(key) < len(base.items):
            return base.items[int(key)]
        raise _Stop

    def _variable(self, name: str) -> Expr:
        variable = self.module.variables.get(name)
        if variable is None:
            raise _Stop
        if self.forced is not None and self.forced[0] == name:
            candidate = self.forced[1]
            self._use(
                {
                    "variable": f"var.{name}",
                    "file": candidate.file,
                    "precedence": str(candidate.precedence),
                }
            )
            return candidate.expr
        winner = variable.winner
        if self.profile is not None:
            if self.profile in variable.profiles and variable.profiles[self.profile] is None:
                raise _Stop  # the profile writes a value nobody can read: unknown there
            chosen = variable.profiles.get(self.profile)
            if chosen is not None and (winner is None or chosen.precedence >= winner.precedence):
                self.profile_files.append(chosen.file)
                self._use(
                    {
                        "variable": f"var.{name}",
                        "file": chosen.file,
                        "precedence": str(chosen.precedence),
                        "profile": self.profile,
                    }
                )
                return chosen.expr
        if winner is not None:
            self._use(
                {
                    "variable": f"var.{name}",
                    "file": winner.file,
                    "precedence": str(winner.precedence),
                }
            )
            return winner.expr
        if self.profile is None and self.forced is None:
            if variable.tied:
                raise _Tie(name, variable.tied)
            if variable.profile_only:
                raise _NeedsProfile
        raise _Stop

    def _local(self, name: str) -> Expr:
        found = self.module.locals.get(name)
        if found is None:
            raise _Stop
        expr, file = found
        self._use({"variable": f"local.{name}", "file": file, "precedence": "0"})
        return expr


@dataclass
class _Fold:
    """What one component's fold produced, applied only once it is complete."""

    values: dict[str, str] = field(default_factory=dict)
    inferred_from: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    alternatives: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    identity: tuple[str, str] | None = None  # (kind, name)
    withheld: int = 0
    ties: int = 0


def _first_block(body: _Body, block_type: str) -> _Body | None:
    return next((inner for kind, inner in body.blocks if kind == block_type), None)


def _containers(body: _Body) -> Iterator[tuple[str, _Body]]:
    """``(block type, body)`` for every container under ``body``, in source order."""
    for kind, inner in body.blocks:
        if kind in CONTAINER_BLOCKS:
            yield kind, inner
        elif kind != "dynamic":  # a dynamic container's name is an iterator's
            yield from _containers(inner)


def _candidates(rtype: str, body: _Body) -> Iterator[tuple[str, Expr, bool]]:
    """``(key, expression, is the identity)`` for every attribute the pass folds."""
    identity = DECLARED_IDENTITIES.get(rtype)
    identity_attribute = identity[1] if identity else None
    top_level = (*VALUE_ATTRIBUTES, *([identity_attribute] if identity_attribute else []))
    for name in dict.fromkeys(top_level):
        if "." not in name and name in body.attributes:
            yield name, body.attributes[name], name == identity_attribute
    if identity_attribute and "." in identity_attribute:
        *path, last = identity_attribute.split(".")
        current: _Body | None = body
        for part in path:
            current = _first_block(current, part) if current is not None else None
        if current is not None and last in current.attributes:
            yield identity_attribute, current.attributes[last], True
    for index, (kind, container) in enumerate(_containers(body)):
        if "image" not in container.attributes:
            continue
        named = container.attributes.get("name")
        label = named.value if isinstance(named, Lit) and named.value else str(index)
        yield f"{kind}[{label}].image", container.attributes["image"], False


def _gate_variables(expr: Expr) -> Iterator[str]:
    """The ``var.`` names an instance gate reads, in order."""
    if isinstance(expr, Ref):
        if expr.address and expr.address.startswith("var."):
            yield expr.address[len("var.") :]
        if expr.instance is not None:
            yield from _gate_variables(expr.instance)
    elif isinstance(expr, Template):
        for part in expr.parts:
            yield from _gate_variables(part)
    elif isinstance(expr, Call):
        for arg in expr.args:
            yield from _gate_variables(arg)
    elif isinstance(expr, Cond):
        for inner in (expr.predicate, expr.then, expr.otherwise):
            yield from _gate_variables(inner)
    elif isinstance(expr, ListExpr):
        for item in expr.items:
            yield from _gate_variables(item)
    elif isinstance(expr, MapExpr):
        for key, value, _ in expr.entries:
            yield from _gate_variables(key)
            yield from _gate_variables(value)
    elif isinstance(expr, ForExpr):
        yield from _gate_variables(expr.collection)


def _gated(body: _Body) -> str | None:
    """``for_each`` or ``count`` when the block has an instance gate, else None."""
    return next((meta for meta in ("for_each", "count") if meta in body.attributes), None)


def _fold_component(component: Component, block: _Block, module: _Module) -> _Fold:
    """Fold one resource block's identity and value attributes. Never mutates."""
    rtype = block.labels[0]
    fold = _Fold()
    identity = DECLARED_IDENTITIES.get(rtype)
    gate = _gated(block.body)
    for key, expr, is_identity in _candidates(rtype, block.body):
        if isinstance(expr, Lit):
            continue  # read as written: `ast`, the extractor's - nothing to infer
        if is_identity and gate is not None:
            # R48: a gated resource may have zero instances in the very world the
            # layer describes (`count = var.on ? 1 : 0`, `on` false by default), so
            # its folded name would be an identity nothing provisions. Neither valued
            # nor declared; the gate's alternatives below say what decides it. A
            # non-identity value (a container image) still folds: it names nothing.
            continue
        folder = _Folder(module, None)
        try:
            value = folder.value(expr)
        except _NeedsProfile:
            entries = []
            for profile in module.profiles:
                alternative = _Folder(module, profile)
                folded = alternative.value(expr)
                if folded is None or not alternative.profile_files:
                    continue
                if not _clean(folded):
                    fold.withheld += 1
                    continue
                entries.append(
                    {"value": folded, "profile": profile, "file": alternative.profile_files[0]}
                )
            if entries:
                fold.alternatives[key] = entries
            continue
        except _Tie as tie:
            # A tie is recorded, never picked: one entry per candidate, `{value, file,
            # variable}` - no `profile` key, which is what tells it from an alternative.
            fold.ties += 1
            entries = []
            for candidate in tie.candidates:
                folded = _Folder(module, None, forced=(tie.name, candidate)).value(expr)
                if folded is None:
                    continue
                if not _clean(folded):
                    fold.withheld += 1
                    continue
                entries.append(
                    {"value": folded, "file": candidate.file, "variable": f"var.{tie.name}"}
                )
            if entries:
                fold.alternatives[key] = entries
            continue
        if value is None or not value or len(value) > MAX_EVALUATED_VALUE_CHARS:
            continue
        if not _clean(value):
            fold.withheld += 1
            continue
        if len(fold.values) >= MAX_EVALUATED_ATTRIBUTES:
            break
        fold.values[key] = value
        fold.inferred_from[key] = folder.used
        if is_identity and identity is not None:
            fold.identity = (identity[0], value)
    if identity is not None and gate is not None:
        entries = []
        for name in dict.fromkeys(_gate_variables(block.body.attributes[gate])):
            variable = module.variables.get(name)
            for profile, row in sorted((variable.profiles if variable else {}).items()):
                if row is None:
                    continue  # a stand-in: no value to record
                entries.append(
                    {
                        "value": row.text,
                        "profile": profile,
                        "file": row.file,
                        "variable": f"var.{name}",
                    }
                )
        if entries:
            fold.alternatives[gate] = entries
    return fold


def _clean(value: str) -> bool:
    """False when U2's scrub would cut the value: userinfo, a secret-named parameter."""
    _, removed = scrub_text(value)
    return not removed


# --- applying it ---------------------------------------------------------------------


def _identity_kind(component: Component) -> str | None:
    identity = DECLARED_IDENTITIES.get(component.name.split(".", 1)[0])
    return identity[0] if identity else None


def retract_inferred(component: Component) -> bool:
    """Drop an inferred overlay and the identities it added; True when one was removed.

    Called before this pass re-runs (an incremental ingest carries components with
    last run's overlay) and by the plan overlay before it replaces one, so an
    inferred identity is never left beside the plan's.
    """
    evaluated = component.evaluated
    if evaluated is None or evaluated.provenance.source != "inferred":
        return False
    removed = False
    if evaluated.declared_identities and component.declares:
        kind = _identity_kind(component)
        declares: dict[str, list[str]] = {}
        for name_kind, names in component.declares.items():
            kept = [
                n
                for n in names
                if not (n in evaluated.declared_identities and kind in (None, name_kind))
            ]
            removed = removed or len(kept) != len(names)
            if kept:
                declares[name_kind] = kept
        component.declares = declares or None
    component.evaluated = None
    return removed


def refresh_declared(kb: KnowledgeBase) -> None:
    """The KB-level identity lists, recomputed from the components' ``declares``."""

    def declared(kind: str) -> list[str]:
        return sorted({n for c in kb.components for n in (c.declares or {}).get(kind, [])})

    kb.topics = declared("topic")
    # A gateway or hostname equal to a service this same
    # space provisions is that service's name, not the space's; `owned_identities` is
    # the builder's rule, applied here so both overlays refresh the lists the same way.
    kb.gateways = owned_identities(kb.components, "gateway")
    kb.hostnames = owned_identities(kb.components, "hostname")
    kb.provisions = declared("service")
    kb.namespaces = declared("namespace")  # read off the prefix
    # Databases are declared beside services (a database chart release is
    # both); the list rides the declaration prefix like `provisions`, so it is refreshed
    # here, by the one helper both overlays call.
    kb.databases_provisioned = declared("database")


def apply_inferred_overlay(
    kb: KnowledgeBase,
    configuration: SpaceConfiguration,
    commit_sha: str,
    *,
    repo_path: Path,
    exclude_patterns: Iterable[str] = (),
) -> InferredOverlayStats:
    """Fold the infra components of ``kb`` through the space's configuration layer.

    ``repo_path`` is the checkout the KB was built from and ``exclude_patterns`` the
    build's excludes, so the files read are the files the extractor read. Never
    raises: an unreadable file or a component the fold trips on is counted on
    ``failures`` and the rest proceed.
    """
    stats = InferredOverlayStats()
    changed = False
    for carried in kb.components:
        changed = retract_inferred(carried) or changed
    try:
        blocks, stats.failures = _read_blocks(Path(repo_path), exclude_patterns)
        modules = _modules(blocks, configuration)
    except Exception as exc:  # noqa: BLE001 - the KB is complete without the overlay
        logger.warning("Inferred overlay for %s not applied: %s", kb.space_id, exc)
        stats.failures += 1
        blocks, modules = [], {}

    provenance = ProseProvenance(
        source="inferred", commit_sha=commit_sha, confidence=INFERRED_CONFIDENCE, model_id=None
    )
    by_qualified = {c.qualified_name: c for c in kb.components if c.type == "resource"}
    for block in blocks:
        if block.block_type != "resource" or len(block.labels) < 2:
            continue
        directory = module_directory(block.file)
        # The same rule as `_TerraformBase.module_prefix` and `_emit`'s `prefix` in
        # languages/terraform.py, which named the component: change one, change both.
        prefix = directory.replace("/", ".")
        address = f"{block.labels[0]}.{block.labels[1]}"
        component = by_qualified.get(f"{prefix}.{address}" if prefix else address)
        if component is None or component.evaluated is not None:
            continue  # unknown here, or a plan already valued it: `tool` is never replaced
        try:
            fold = _fold_component(component, block, modules[directory])
        except Exception as exc:  # noqa: BLE001 - one component must not stop the pass
            logger.warning("Inferred overlay: %s not folded: %s", component.id, exc)
            stats.failures += 1
            continue
        stats.withheld += fold.withheld
        stats.ties += fold.ties
        if not fold.values and not fold.alternatives:
            continue
        declared: list[str] = []
        if fold.identity is not None:
            kind, name = fold.identity
            names = (component.declares or {}).get(kind, [])
            if name not in names:
                component.declares = {**(component.declares or {}), kind: names + [name]}
                declared.append(name)
                stats.identities += 1
                changed = True
        component.evaluated = EvaluatedOverlay(
            values=fold.values,
            instances=[],
            declared_identities=declared,
            provenance=provenance,
            alternatives=fold.alternatives or None,
            inferred_from=fold.inferred_from or None,
        )
        stats.components += 1
        stats.values += len(fold.values)
        stats.alternatives += 1 if fold.alternatives else 0

    if changed:
        refresh_declared(kb)
    logger.info(
        "Inferred overlay: %d component(s) valued, %d value(s), %d identit(ies) declared, "
        "%d with alternatives, %d failure(s)",
        stats.components,
        stats.values,
        stats.identities,
        stats.alternatives,
        stats.failures,
    )
    return stats
