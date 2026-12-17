"""The var-file reader behind ``link-config set-host --var-file``.

A ``.env`` or a tfvars file (HCL or JSON) read as candidate host aliases: each
``KEY = value`` pair is accepted - the key a placeholder variable name, the value
a plain string that names a host - or skipped with exactly one reason. The
parsing is the configuration tier's own (``DotenvReader``, ``_values``); this
module only decides, in a fixed order, which pairs the alias table may hold.

Pure: bytes in, ``VarFilePairs`` out. Nothing here prints or logs a value, and a
``SkippedPair`` carries the key and the reason only - a refused value never
leaves this module.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from lorekeeper.ingestion.configuration import _values
from lorekeeper.ingestion.configuration.base import is_template_marker
from lorekeeper.ingestion.configuration.dotenv import DotenvReader
from lorekeeper.ingestion.configuration.secrets import is_secret_key
from lorekeeper.models.placeholders import contains_hole, is_hole_variable_name
from lorekeeper.seams.providers.base import credential_in_value

VarFileFormat = Literal["dotenv", "hcl", "json"]

NOT_A_NAME = "not a placeholder variable name"
CREDENTIAL_SHAPED = "secret-shaped variable"
NOT_A_STRING = "not a string literal"
#: A host alias is a hostname, URL or service name: no whitespace, at least one
#: letter or digit.
NOT_A_HOST = "not a hostname or URL"
UNRESOLVED_HOLE = "unresolved hole"
TEMPLATE_STAND_IN = "template stand-in"
CREDENTIAL_BEARING = "credential-bearing value (withheld)"
DUPLICATE_KEY = "duplicate key, later line wins"
NOT_A_PAIR = "not a KEY=value pair"

#: Every skip reason, in the order the rules run; ``NOT_A_PAIR`` is a ``.env`` line
#: the reader did not take as a pair, reported as ``line <n>`` - its text may be
#: anything, a credential included, so none of it is ever repeated.
REASONS = (NOT_A_NAME, CREDENTIAL_SHAPED, NOT_A_STRING, NOT_A_HOST, UNRESOLVED_HOLE,
    TEMPLATE_STAND_IN, CREDENTIAL_BEARING, DUPLICATE_KEY, NOT_A_PAIR)

#: A ``.env`` value that is a bare number or boolean names no host.
_DOTENV_SCALAR = re.compile(r"-?\d+(\.\d+)?")


@dataclass(frozen=True)
class SkippedPair:
    key: str
    reason: str  # one of REASONS, verbatim


@dataclass(frozen=True)
class VarFilePairs:
    format: VarFileFormat
    accepted: dict[str, str]  # key -> value, file order; a later duplicate replaces an earlier one
    skipped: list[SkippedPair]  # file order


def _hcl_body(data: bytes) -> Any:
    root = _values.parse("hcl", data)
    return next((c for c in root.children if c.type == "body"), None)


def var_file_format(name: str, data: bytes) -> VarFileFormat:
    """The file's format: by its basename ``name``, else by its content."""
    if name == ".env" or name.startswith(".env.") or name.endswith(".env"):
        return "dotenv"
    if name.endswith(".tfvars.json"):
        return "json"
    if name.endswith(".tfvars"):
        return "hcl"
    if data.lstrip()[:1] == b"{":
        return "json"
    try:
        if next(_values.hcl_attributes(_hcl_body(data)), None) is not None:
            return "hcl"
    except ValueError:
        pass
    return "dotenv"


# One candidate: the key, its value when it has a plain string one, the reason a
# rule already decided for it (None when the remaining rules decide), and whether
# the reader found a hole in the value.
_Candidate = tuple[str, str, str | None, bool]


def _value_reason(value: str, deny: tuple[str, ...], unresolved: bool) -> str | None:
    """The rules that read the value text, in order.

    A host alias is a hostname, URL or service name: no whitespace, at least one
    letter or digit (an empty value is left to the stand-in rule). Then it holds
    no hole, is no template stand-in and carries no credential.
    """
    if any(ch.isspace() for ch in value) or (value and not any(ch.isalnum() for ch in value)):
        return NOT_A_HOST
    if unresolved or contains_hole(value) or "{{" in value:
        return UNRESOLVED_HOLE
    if is_template_marker(value):
        return TEMPLATE_STAND_IN
    if credential_in_value(value, deny):
        return CREDENTIAL_BEARING
    return None


def _key_reason(key: str, deny: tuple[str, ...]) -> str | None:
    """Rules 1-2, which read the key alone."""
    if not is_hole_variable_name(key):
        return NOT_A_NAME
    if is_secret_key(key, deny):
        return CREDENTIAL_SHAPED
    return None


def _dotenv_candidates(name: str, data: bytes, deny: tuple[str, ...]) -> list[_Candidate]:
    reader = DotenvReader()
    rows = reader.read(name, data)
    out: list[tuple[int, _Candidate]] = []
    for number in reader.unread_lines:
        # Not a pair: reported by line number only, never by its text.
        out.append((number, (f"line {number}", "", NOT_A_PAIR, False)))
    for row in rows:
        reason = _key_reason(row.key, deny)
        if reason is None and row.denied:
            reason = CREDENTIAL_SHAPED
        value = row.raw or ""
        if reason is None and (_DOTENV_SCALAR.fullmatch(value)
                or value.lower() in ("true", "false")):
            reason = NOT_A_STRING
        unresolved = row.literal is None and bool(row.placeholders)
        out.append((row.line, (row.key, value, reason, unresolved)))
    return [candidate for _number, candidate in sorted(out, key=lambda item: item[0])]


def _structured_candidates(pairs: Iterable[tuple[str, Any]], deny: tuple[str, ...]
) -> list[_Candidate]:
    out: list[_Candidate] = []
    for key, value in pairs:
        reason = _key_reason(key, deny)
        # A `Number` is a `str` holding the source text; it names no host.
        if reason is None and (not isinstance(value, str) or isinstance(value, _values.Number)):
            reason = NOT_A_STRING
        out.append((key, value if isinstance(value, str) else "", reason, False))
    return out


def _hcl_pairs(data: bytes) -> Iterable[tuple[str, Any]]:
    for name, _attribute, expr in _values.hcl_attributes(_hcl_body(data)):
        try:
            yield name, _values.hcl_value(expr)
        except _values.NotLiteral:
            yield name, None  # an expression: not a string literal


def _json_pairs(data: bytes) -> list[tuple[str, Any]]:
    obj = _values.json_root_object(_values.parse("json", data))
    if obj is None:
        raise ValueError("a JSON var file is one object")
    return [(key, _values.json_value(node)) for key, _pair, node in _values.json_pairs(obj)]


def read_var_file_pairs(name: str, data: bytes, deny: Iterable[str] = ()) -> VarFilePairs:
    """The host aliases a var file offers, and each pair it does not, with the reason.

    Raises ``ValueError`` (``UnicodeDecodeError`` included) for a file its format
    cannot read; the message never quotes the content.
    """
    extra = tuple(deny)
    fmt = var_file_format(name, data)
    if fmt == "dotenv":
        candidates = _dotenv_candidates(name, data, extra)
    elif fmt == "hcl":
        candidates = _structured_candidates(list(_hcl_pairs(data)), extra)
    else:
        # A JSON key is arbitrary text (a URL, a credential, terminal escapes); one
        # that is not a variable name is reported by its position, never its text.
        candidates = [
            (key if is_hole_variable_name(key) else f"pair {position}", value, reason, hole)
            for position, (key, value, reason, hole)
            in enumerate(_structured_candidates(_json_pairs(data), extra), start=1)
        ]

    decided = [(key, value,
        reason if reason is not None else _value_reason(value, extra, unresolved))
        for key, value, reason, unresolved in candidates]
    last = {key: index for index, (key, _value, _reason) in enumerate(decided)}
    accepted: dict[str, str] = {}
    skipped: list[SkippedPair] = []
    for index, (key, value, reason) in enumerate(decided):
        if reason is not None:
            skipped.append(SkippedPair(key, reason))
        elif last[key] != index:
            skipped.append(SkippedPair(key, DUPLICATE_KEY))
        else:
            accepted[key] = value
    return VarFilePairs(format=fmt, accepted=accepted, skipped=skipped)
