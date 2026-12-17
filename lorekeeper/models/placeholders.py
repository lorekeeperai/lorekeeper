"""The placeholder rule: when text is a hole, and which variable the hole names.

A *hole* is a value the source does not hold literally. Three populations used to
decide on their own what one looks like - the HTTP host rule
(``cross_repo/client_detector.py``), the topic rule (``cross_repo/topic_linker.py``)
and the declared service name (``ingestion/service_identity.py``). The topic rule
already kept its hole as a pending edge; the other two dropped theirs. A
hole is now kept as an unresolved seam that **names its variable** everywhere, so
later work has something to resolve; that only holds if all three agree on the
shape, which is why the rule lives here, once, in a module that imports nothing
from the rest of the package (the schema, the linkers and the ingestion tier all
read it).

The forms, and the variable each names:

* ``${NAME}`` - a template (Spring, shell, Terraform, a JS template literal written
  into a string). A ``:default`` / ``:-default`` suffix is the template's fallback,
  not part of the name: ``${ORDER_MYSQL_HOST:10.176.122.1}`` names
  ``ORDER_MYSQL_HOST``. A dotted name is one name: ``${order.service.url}``.
* ``{name}`` - the AST string resolver's own rendering of a binding it could not
  follow (``LanguageExtractor._placeholder``). PHP's resolver keeps the sigil,
  ``{$url}``; the variable is still ``url``.
* ``$NAME`` - shell style, ``$`` followed by an identifier.
* ``{expr}`` - the resolver's *anonymous* hole for a non-simple expression. Still a
  hole (the seam is recorded), but it names no variable, and inventing one from the
  expression text would be a guess.

What a hole is never turned into is a value: naming the variable is the whole of
what this module does.
"""

from __future__ import annotations

import re

#: The braced forms, ``${...}`` and ``{...}``, one level deep - the only depth the
#: AST pass renders and the only one a template language writes in a host.
_BRACED = r"\$\{[^{}]*\}|\{[^{}]*\}"
#: The shell form: ``$`` and an identifier. A lone ``$`` is a character, not a hole.
_SHELL = r"\$[A-Za-z_][A-Za-z0-9_]*"

#: One hole, any form.
HOLE = re.compile(f"{_BRACED}|{_SHELL}")

#: The topic rule, exactly as the topic linker wrote it: a braced hole, or a
#: ``${`` even unterminated. Narrower than ``HOLE`` on purpose - it does not take
#: the shell form, because a topic or queue literal may legitimately carry a ``$``
#: (``$share``-style names) and U1 must not move a single topic edge.
_UNRESOLVED = re.compile(r"\{[^{}]*\}|\$\{")

#: A variable name: an identifier, dotted or hyphenated (Spring's relaxed binding).
_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_.\-]*"
#: The name inside a hole: an identifier, optionally followed by a template default
#: that is not part of it.
_NAME = re.compile(f"({_IDENTIFIER})(?::-?.*)?", re.DOTALL)
#: The anonymous hole: a value computed by an expression the resolver cannot name.
ANONYMOUS_HOLE = "{expr}"
_ANONYMOUS = ANONYMOUS_HOLE


def is_placeholder(value: str | None) -> bool:
    """True when the value still contains an unresolved hole (the topic rule).

    Shared verbatim with the topic linker and the declared-name rule, so a value is
    a hole in one population exactly when it is in the other.
    """
    return bool(_UNRESOLVED.search(value or ""))


def contains_hole(text: str | None) -> bool:
    """True when the text contains a hole of any form, the shell form included."""
    return bool(HOLE.search(text or ""))


def leading_hole(text: str | None) -> str | None:
    """The hole the text *begins* with, as written, or None.

    ``{url}/api/x`` begins with ``{url}``: the URL was built from a base the
    resolver could not follow, so the base - scheme and host - is that hole.
    """
    match = HOLE.match(text or "")
    return match.group(0) if match else None


def hole_variable(text: str | None) -> str | None:
    """The variable a hole names, or None.

    None for the anonymous ``{expr}``, for a hole whose content is not a name, and
    for text that is not *exactly* one hole: in ``ts-{name}-service`` the variable
    holds only part of the value, so it is not the variable the value could be
    resolved through, and naming it as though it were would invite exactly that.
    """
    if not text or text == _ANONYMOUS or not HOLE.fullmatch(text):
        return None
    if text.startswith("${"):
        inner = text[2:-1]
    elif text.startswith("{"):
        # PHP's resolver renders `$url` as `{$url}`; the sigil is not the name.
        inner = text[1:-1].removeprefix("$")
    else:
        inner = text[1:]
    name = _NAME.fullmatch(inner.strip())
    return name.group(1) if name else None


def is_hole_variable_name(text: str) -> bool:
    """True when ``text`` is a name a hole can carry - what ``hole_variable`` returns.

    ``ORDER_SERVICE_URL``, ``this.apiBaseUrl`` and ``__ENV.API_URL`` are names;
    anything with ``=``, a space, a brace or a ``/`` is not. A ``:default`` suffix
    is refused too: ``hole_variable`` never returns one, so a key carrying it could
    never be looked up (the operator alias table is keyed by these names).
    """
    return re.fullmatch(_IDENTIFIER, text) is not None
