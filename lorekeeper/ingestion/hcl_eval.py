"""A bounded model of HCL expressions and a whitelist evaluator over it.

The environment-contract pass needs to read what Terraform *would* compute for a
handful of shapes - ``"${upper(replace(each.key, "-", "_"))}_MYSQL_HOST"`` for the
instance ``"order"``, the keys of ``merge(local.skywalking_env, {...})`` - without
ever running Terraform and without guessing. Two halves, kept apart on purpose:

* **the expression model** - small frozen dataclasses (``Lit``, ``Ref``,
  ``Template``, ``Call``, ``Cond``, ``MapExpr``, ``ListExpr``, ``ForExpr``,
  ``Opaque``) that the language tier builds per file from the tree-sitter AST
  (``languages/terraform.py::expression_of``). The extractor never sees another
  file, so what crosses from the language tier to the builder has to be data, not
  AST nodes; this is that data. ``Ref`` is the index-aware chain: the declaration
  address, the instance key written straight after it (``["order"]``,
  ``[each.key]``) and the attribute names, where ``iter_reference_chains`` - whose
  output existing callers depend on - stops at the first index and loses the key.
* **the evaluator** - ``evaluate`` folds a string only when every hole is a scope
  entry the caller bound (``each.key`` for a known instance, a for-expression's
  iterator, a ``dynamic`` block's iterator), a string literal, or one of
  ``upper``, ``lower``, ``replace``, ``format``, ``join``, ``trimprefix``,
  ``trimsuffix``, ``title`` over those. Everything else is None, and the caller
  keeps the template as a ``*`` pattern (``pattern``). A ``var.`` or resource
  attribute is never evaluated here: a variable's value is the configuration
  layer's (U2) and a resource attribute's is the plan's.

Three Terraform semantics are honoured rather than approximated, because an
approximation would produce a plausible wrong name: ``replace`` with a
``/regex/`` pattern is not folded (Go's RE2 is not Python's ``re``); ``format``
reads ``%s``, ``%d`` and ``%%`` only; ``title`` capitalises after every
non-letter-or-digit, as Go's ``strings.Title`` does, not as ``str.title`` does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

#: How deep ``evaluate`` / ``static_collection`` recurse before giving up. An
#: expression nested this far is not a name anyone wrote to be read, and the bound
#: is what keeps a self-referencing local from costing real time.
MAX_EVAL_DEPTH = 16


@dataclass(frozen=True)
class Lit:
    """A literal. ``kind`` keeps a number apart from a string: ``[0]`` is a count
    index rendered bare, ``["0"]`` a for_each key rendered quoted."""

    value: str
    kind: str = "string"  # string | number | bool | null


@dataclass(frozen=True)
class Ref:
    """A traversal as written: ``kubernetes_secret.service_mysql["order"].metadata[0].name``.

    ``segments`` are the attribute names in order with every index skipped;
    ``address`` is the declaration the traversal names (None for ``each.key``, a
    for-iterator, a ``dynamic`` iterator); ``instance`` is the index written
    straight after the address, the only index that selects an instance - a later
    ``metadata[0]`` is attribute path.
    """

    text: str
    segments: tuple[str, ...]
    address: str | None = None
    instance: Expr | None = None


@dataclass(frozen=True)
class Template:
    """A quoted template with at least one interpolation; literal parts are ``Lit``."""

    parts: tuple[Expr, ...]
    text: str


@dataclass(frozen=True)
class Call:
    """A function call. Attribute access after the call (``one(x).name``) is dropped:
    the resolver reads through ``one`` to ``x``, and nothing evaluates the rest."""

    name: str
    args: tuple[Expr, ...]
    text: str


@dataclass(frozen=True)
class Cond:
    """``predicate ? then : otherwise``; ``text`` is the predicate as written."""

    predicate: Expr
    then: Expr
    otherwise: Expr
    text: str


@dataclass(frozen=True)
class MapExpr:
    """An object constructor: ``(key, value, 1-based source line)`` per entry."""

    entries: tuple[tuple[Expr, Expr, int], ...]
    text: str


@dataclass(frozen=True)
class ListExpr:
    items: tuple[Expr, ...]
    text: str


@dataclass(frozen=True)
class ForExpr:
    """``{ for k, v in coll : key => value }`` (``is_object``) or ``[ for v in coll : value ]``."""

    key_var: str | None
    value_var: str
    collection: Expr
    key: Expr | None
    value: Expr
    is_object: bool
    text: str


@dataclass(frozen=True)
class Opaque:
    """Anything the model does not read (an operation, a directive, a splat, a heredoc)."""

    text: str


Expr = Lit | Ref | Template | Call | Cond | MapExpr | ListExpr | ForExpr | Opaque

#: Name -> expression bound for the evaluation: ``each.key``, ``each.value``, a
#: for-iterator ``s``, a dynamic iterator's ``env.key`` / ``env.value``.
Scope = Mapping[str, Expr]

#: The string functions folded, with the arity each takes (None: variadic).
STRING_FUNCTIONS: dict[str, int | None] = {
    "upper": 1,
    "lower": 1,
    "title": 1,
    "replace": 3,
    "trimprefix": 2,
    "trimsuffix": 2,
    "format": None,
    "join": 2,
}

#: Functions whose result is their (only) argument's collection, for keys.
_SET_FUNCTIONS = frozenset({"toset", "tolist", "tomap"})


def text_of(expr: Expr) -> str:
    """The source text an expression was read from (a literal's value for ``Lit``)."""
    if isinstance(expr, Lit):
        return expr.value
    return expr.text


def shape_of(expr: Expr | None) -> str:
    """An expression's SHAPE for an opaque row: calls, references and templates as
    written, every object constructor as ``{…}``.

    Fix round 1: an opaque row used to keep up to 160 characters of source, so
    ``values = [yamlencode({ region = "x", rootPassword = "y" })]`` stored the object's
    values - and a value whose key the rule does not recognise is stored for good.
    A string argument to a call stays (``file("values/mysql.yaml")`` is the point of
    the row); an object never does, whatever its members are named.
    """
    if expr is None:
        return "…"
    if isinstance(expr, Lit):
        return f'"{expr.value}"' if expr.kind == "string" else (expr.value or "null")
    if isinstance(expr, (Ref, Template)):
        return expr.text
    if isinstance(expr, Call):
        return f"{expr.name}({', '.join(shape_of(arg) for arg in expr.args)})"
    if isinstance(expr, MapExpr):
        return "{…}"
    if isinstance(expr, ListExpr):
        return f"[{', '.join(shape_of(item) for item in expr.items)}]"
    if isinstance(expr, Cond):
        return f"{expr.text} ? {shape_of(expr.then)} : {shape_of(expr.otherwise)}"
    if isinstance(expr, ForExpr):
        return "{for …}" if expr.is_object else "[for …]"
    return "…"


def render_address(address: str, instance: str | None, *, numeric: bool = False) -> str:
    """``helm_release.service_mysql`` + ``order`` -> ``helm_release.service_mysql["order"]``.

    The way Terraform itself writes an instance address: a for_each key quoted, a
    count index bare.
    """
    if instance is None:
        return address
    return f"{address}[{instance}]" if numeric else f'{address}["{instance}"]'


def scope_lookup(segments: Sequence[str], scope: Scope) -> Expr | None:
    """The bound expression a traversal names, read through any attributes after it.

    ``env.value.name`` with ``env.value`` bound to ``{ name = "A" }`` -> ``Lit("A")``.
    The longest bound prefix wins, so ``each.key`` is found before ``each``.
    """
    for cut in range(len(segments), 0, -1):
        name = ".".join(segments[:cut])
        if name in scope:
            found: Expr | None = scope[name]
            for attribute in segments[cut:]:
                found = map_get(found, attribute) if found is not None else None
            return found
    return None


def map_get(expr: Expr | None, key: str, scope: Scope | None = None) -> Expr | None:
    """The value of the ``MapExpr`` entry whose key evaluates to ``key``, else None."""
    if not isinstance(expr, MapExpr):
        return None
    found: Expr | None = None
    for entry_key, value, _ in expr.entries:
        if evaluate(entry_key, scope or {}) == key:
            found = value  # a later duplicate key wins, as in Terraform
    return found


def evaluate(expr: Expr | None, scope: Scope, _depth: int = 0) -> str | None:
    """The string ``expr`` folds to under ``scope``, or None when it cannot be known."""
    if expr is None or _depth > MAX_EVAL_DEPTH:
        return None
    if isinstance(expr, Lit):
        return None if expr.kind == "null" else expr.value
    if isinstance(expr, Ref):
        bound = scope_lookup(expr.segments, scope)
        return evaluate(bound, scope, _depth + 1) if bound is not None else None
    if isinstance(expr, Template):
        pieces = [evaluate(part, scope, _depth + 1) for part in expr.parts]
        if any(piece is None for piece in pieces):
            return None
        return "".join(piece for piece in pieces if piece is not None)
    if isinstance(expr, Call):
        return _call(expr, scope, _depth + 1)
    return None


def pattern(expr: Expr, scope: Scope) -> str:
    """A key template with ``*`` for each hole ``evaluate`` could not fill."""
    folded = evaluate(expr, scope)
    if folded is not None:
        return folded
    if isinstance(expr, Template):
        return "".join(evaluate(part, scope) or "*" for part in expr.parts)
    return "*"


def _call(call: Call, scope: Scope, depth: int) -> str | None:
    arity = STRING_FUNCTIONS.get(call.name, -1)
    if arity == -1 or (arity is not None and len(call.args) != arity):
        return None
    if call.name == "join":
        separator = evaluate(call.args[0], scope, depth)
        items = _string_list(call.args[1], scope, depth)
        return None if separator is None or items is None else separator.join(items)
    args = [evaluate(arg, scope, depth) for arg in call.args]
    if any(arg is None for arg in args):
        return None
    values = [arg for arg in args if arg is not None]
    if call.name == "upper":
        return values[0].upper()
    if call.name == "lower":
        return values[0].lower()
    if call.name == "title":
        return _title(values[0])
    if call.name == "replace":
        text, old, new = values
        if len(old) >= 2 and old.startswith("/") and old.endswith("/"):
            return None  # an RE2 pattern: not folded, never approximated
        return text.replace(old, new)
    if call.name == "trimprefix":
        return values[0].removeprefix(values[1])
    if call.name == "trimsuffix":
        text, suffix = values
        return text[: -len(suffix)] if suffix and text.endswith(suffix) else text
    if call.name == "format":
        return _format(values[0], values[1:]) if values else None
    return None


def _title(text: str) -> str:
    out: list[str] = []
    previous_is_word = False
    for char in text:
        out.append(char.upper() if not previous_is_word else char)
        # Go's strings.Title: letters, digits AND `_` continue a word, so
        # `foo_bar` -> `Foo_bar`, not str.title's `Foo_Bar` (fix round 1).
        previous_is_word = char.isalnum() or char == "_"
    return "".join(out)


def _format(spec: str, args: Sequence[str]) -> str | None:
    out: list[str] = []
    remaining = list(args)
    index = 0
    while index < len(spec):
        char = spec[index]
        if char != "%":
            out.append(char)
            index += 1
            continue
        verb = spec[index + 1] if index + 1 < len(spec) else ""
        if verb == "%":
            out.append("%")
        elif verb in ("s", "d") and remaining:
            value = remaining.pop(0)
            if verb == "d" and not value.lstrip("-").isdigit():
                return None
            out.append(value)
        else:
            return None
        index += 2
    return None if remaining else "".join(out)


def _string_list(expr: Expr, scope: Scope, depth: int) -> list[str] | None:
    if isinstance(expr, ListExpr):
        items = [evaluate(item, scope, depth + 1) for item in expr.items]
        return None if any(i is None for i in items) else [i for i in items if i is not None]
    return None


def static_collection(
    expr: Expr | None,
    scope: Scope,
    locals_: Mapping[str, Expr] | None = None,
    _depth: int = 0,
) -> list[tuple[str, Expr]] | None:
    """``(key, value expression)`` per element of a collection known from source alone.

    Read: a literal list (keys ``"0"``, ``"1"``...), ``toset``/``tolist`` of one
    (deduped, key = the element, as Terraform keys a set), a literal map, a
    ``merge`` of literal maps (a later key wins), and a ``local.`` that is one of
    those, looked up in ``locals_`` under its address as written. None for
    anything else - a variable, a conditional, a for-expression - so the caller
    keeps the instance unknown rather than inventing one. A map's keys come back in
    lexical order, which is the order Terraform iterates a map in - so a ``dynamic``
    block expands in the order a plan would show.
    """
    if expr is None or _depth > MAX_EVAL_DEPTH:
        return None
    if isinstance(expr, ListExpr):
        values = [evaluate(item, scope) for item in expr.items]
        if any(value is None for value in values):
            return None
        return [(str(i), item) for i, item in enumerate(expr.items)]
    if isinstance(expr, MapExpr):
        merged: dict[str, Expr] = {}
        for key, value, _ in expr.entries:
            folded = evaluate(key, scope)
            if folded is None:
                return None
            merged[folded] = value
        return sorted(merged.items(), key=lambda item: item[0])
    if isinstance(expr, Ref):
        if expr.address is None or not expr.address.startswith("local.") or expr.instance:
            return None
        if locals_ is None or expr.address not in locals_:
            return None
        return static_collection(locals_[expr.address], scope, locals_, _depth + 1)
    if isinstance(expr, Call):
        if expr.name in _SET_FUNCTIONS and len(expr.args) == 1:
            inner = static_collection(expr.args[0], scope, locals_, _depth + 1)
            if inner is None or expr.name == "tomap":
                return inner
            if isinstance(_unwrap_local(expr.args[0], locals_), MapExpr):
                return None  # toset of a map is a type error, not a set of keys
            seen: dict[str, Expr] = {}
            for _, value in inner:
                folded = evaluate(value, scope)
                if folded is None:
                    return None
                seen.setdefault(folded, Lit(folded))
            return list(seen.items())
        if expr.name == "merge":
            merged = {}
            for arg in expr.args:
                if not isinstance(_unwrap_local(arg, locals_), MapExpr):
                    return None
                part = static_collection(arg, scope, locals_, _depth + 1)
                if part is None:
                    return None
                merged.update(part)
            return sorted(merged.items(), key=lambda item: item[0])
    return None


def _unwrap_local(expr: Expr, locals_: Mapping[str, Expr] | None) -> Expr | None:
    if isinstance(expr, Ref) and expr.address and expr.address.startswith("local."):
        return (locals_ or {}).get(expr.address)
    return expr
