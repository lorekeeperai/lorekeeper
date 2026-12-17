"""The secret rule for configuration rows, in one place.

Every reader's rows pass through ``secure_row`` in the walk, so no reader can
forget it and no reader can apply a weaker one. A secret's *name* may be kept -
it is the evidence a later seam cites ("this service reads ORDER_MYSQL_PASSWORD")
- but its value is never stored: not as ``raw``, not as ``literal``, not as a
fallback. The deny list is configurable only by adding to it (``extra``); there is
no way to empty it, because a rule an operator can switch off is a rule one
mis-typed config switches off.

Why the scrub of a value is two passes (fix round 4). Rounds 1-3 scrubbed one URL
at a time: find a ``scheme://``, decide where that URL ends, then strip its userinfo
and its secret query parameters together. Every way of deciding where a URL ends
leaked through a URL embedded in another one, three times in review: a second URL
in a parameter value hid the rest of the first URL's query, and stopping each URL
at the next ``scheme://`` left ``h2/&password=...`` with no ``?`` to start a query.
So the two concerns are now separate passes over the WHOLE text, neither of which
needs to know where a URL ends:

1. **secret parameter drop, URL-agnostic** - every ``name=value`` after ``?``, ``&``
   or ``;`` whose name the key rule calls secret goes, whichever URL (if any) it
   belongs to; a value must end cleanly or the row is denied; separators are
   normalised and a hole's ``}`` / a call's ``)`` / a quote is never consumed;
2. **userinfo scrub per ``scheme://``** - the authority runs to the first ``/``,
   ``?`` or ``#`` (a bracketed IPv6 host skipped whole) and its last ``@`` ends the
   userinfo; a second look over the text up to whitespace / a quote / a comma
   catches the RFC-invalid passwords that hold ``/;?#@`` but never removes a
   bracketed host or anything after the last ``@``.

A collection written as a string (``TF_VAR_db={...}``) is redacted member by member
only when the HCL grammar reads it as a pure literal; otherwise any secret-named
member denies the row whole (``redact_collection_text``).

Known limits of the URL scrub, accepted at review:

* A password of digits followed by ``/`` (``postgres://admin:1234/x@h/db``) has the
  shape ``host:port/path@...`` and is kept: the rule never drops what may be the
  host, and that password shape is not RFC 3986-valid userinfo anyway.
* Scheme-less connection strings (``u:pw@h:5432/db``) and Oracle thin
  (``scott/tiger@host:1521/orcl``) are not URL-shaped and are not scrubbed; a key
  rule still denies them when the KEY is secret-shaped.
* Pass 1 runs first, as ruled, so a password that itself holds ``?<secret
  name>=`` (``postgres://u:p?token=x@h``) loses its tail to pass 1 and leaves
  ``u:p`` - a fragment, not the whole password - with no ``@`` for pass 2 to find.
* A path ``@`` after a credentialed authority (``http://u:p@h/x?mail=a@c``,
  ``https://u:p@api/users/@me``, npm's ``/@scope%2fpkg``, an e-mail address as a
  path segment) makes the strict and the second-look readings disagree, and so
  does a password holding ``@`` and ``/`` (``u:p@ss/w@db.internal``): no text rule
  tells them apart, so since fix round 6 every disagreement DENIES the row - no
  secret stored, no host invented, the real host lost with it.
* A pass-1 value that does not end cleanly denies the row (fix rounds 6-7): one
  stopped by a quote, ``}``, ``)`` or whitespace with more text after it
  (``password=ab"x&...``, ``;password=ab x;``, ``?password=ab\tx``).
* A secret-named parameter with an empty value (``?token=&a=1``) denies the row:
  the parser cannot tell an empty value from one written in a shape it does not
  delimit.
* A secret-named parameter whose value opens with ``{``, ``"`` or ``'`` denies the
  row (fix round 7), so a JDBC brace-escaped password (``;password={a;b};``) loses
  its row - the key stays in ``secrets_denied``. Three review rounds found a new
  leak path in the wrapped-value parser each time; there is no parser now.
* A value inside a nested hole (``${A:${B:http://h?pwd=ab}}``) ends at ``}``
  followed by another ``}`` and is denied: over-denied, nothing leaks, pinned by
  the no-leak table.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from lorekeeper.ingestion.configuration import _values
from lorekeeper.models.schema import ConfigRow

#: D2, verbatim: case-insensitive substrings of a key that mark it a secret.
DEFAULT_SECRET_KEY_SUBSTRINGS = (
    "PASSWORD",
    "PASSWD",
    "SECRET",
    "TOKEN",
    "API_KEY",
    "PRIVATE_KEY",
    "CREDENTIAL",
    # `pwd` is how a JDBC / ODBC query string spells
    # its password (`?pwd=...`, `;PWD=...`), and none of D2's substrings contains it.
    # It also catches a key literally named PWD (the shell's working directory) -
    # over-denying a path is the cheap direction.
    "PWD",
)

#: A camelCase boundary (``mysqlRootPassword``, ``APIKey``): Helm and JSON configs
#: spell keys that way, and ``APIKEY`` would slip past ``API_KEY`` without it.
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

#: Where a URL starts: ``scheme://`` (``jdbc:mysql://`` matches at ``mysql://``).
_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*://")
#: ``host:port/`` - what text before an ``@`` in a PATH looks like
#: (``http://api:8080/users/@me``), which is not userinfo and must not be cut.
_HOST_PORT_PATH = re.compile(r"^[^:/@]*:\d+/")
#: Pass 1: the head of one ``name=value`` pair after ``?``, ``&`` or ``;`` (JDBC),
#: anywhere in the text - whitespace allowed after the separator and around ``=``,
#: the way ODBC / JDBC strings are written (``; password = x;``). Where the value
#: ends is ``_value_end``'s business, not a regex's: fix round 5 found a value
#: group that could not START with ``{`` or a quote matching empty and leaving
#: ``password={...}`` / ``password="..."`` in place.
_PAIR_HEAD = re.compile(r"""(?P<sep>[?&;])[ \t]*(?P<name>[^\s=&;?#"'{}()<>]+)[ \t]*=[ \t]*""")
#: What ends an unwrapped pass-1 value; none of it is consumed, so a hole's ``}``,
#: a call's ``)`` or a quote stays. ``#`` is deliberately absent: it is common in
#: passwords and is not a fragment in a JDBC string (fix round 5) - a fragment after
#: a secret value is lost with it, which errs toward removal.
_VALUE_END = frozenset("&; \t\r\n\"'})")
#: Where a value has ended cleanly: a separator (or the end of the text).
_SEPARATORS = frozenset("&;")
#: A value that opens with one of these is denied without being parsed (fix round 7).
_WRAPPED_OPENINGS = frozenset("{\"'")
#: Pass 2: what ends a URL's strict authority (RFC 3986: the first ``/``, ``?`` or
#: ``#``), plus the characters that end a value written inside other text.
_AUTHORITY_END = frozenset("/?#}\"' \t\r\n<>")
#: Pass 2's second look runs to whitespace, a quote or a comma (a list of URLs).
_SPAN_END = frozenset(" \t\r\n\"',")
#: A name followed by ``=`` or ``:`` - a member of a collection written as text.
_MEMBER_NAME = re.compile(r"""(["']?)([A-Za-z_][\w.\-]*)\1\s*[=:]\s*""")
_REDACTED_TEXT = "<denied>"
#: A value that opens like a collection, or like an HCL function call wrapping one.
_COLLECTION_START = re.compile(r"^\s*(?:[{\[]|[A-Za-z_]\w*\()")


def _normalise(key: str) -> str:
    """Upper-case with ``-``, ``.`` and camelCase boundaries read as ``_``."""
    return _CAMEL.sub("_", key).upper().replace("-", "_").replace(".", "_")


def is_secret_key(key: str, extra: Iterable[str] = ()) -> bool:
    """Whether ``key`` looks like it holds a secret.

    Matched against the whole normalised key, which contains its last segment:
    ``spring.datasource.password`` and ``ORDER_MYSQL_PASSWORD`` both match, and so
    does a secret-shaped segment higher up (``secrets.db.host``) - over-denying an
    identity costs one resolvable value, under-denying a secret costs the secret.
    """
    normalised = _normalise(key)
    needles = [*DEFAULT_SECRET_KEY_SUBSTRINGS, *(_normalise(e) for e in extra if e)]
    return any(needle in normalised for needle in needles)


#: An RFC 7468 armor line: what opens a PEM private key, certificate or public key.
_PEM_ARMOR = re.compile(r"-----BEGIN [A-Z0-9 ]+-----")


def is_key_material(value: str | None) -> bool:
    """Whether ``value`` holds key material: a PEM armor line (``-----BEGIN ...-----``).

    A value rule, not a key rule: ``SSL_KEY``, ``TLS_KEY`` and ``SIGNING_KEY`` are
    not secret-shaped names, but a PEM body under any name is the secret itself
    (a multi-line ``.env`` value is read whole).
    """
    return bool(value) and _PEM_ARMOR.search(value or "") is not None


def denied(row: ConfigRow) -> ConfigRow:
    """``row`` with every value dropped; key, placeholder names and provenance kept."""
    return row.model_copy(update={"raw": None, "literal": None, "fallbacks": {}, "denied": True})


class UnscrubbableValue(Exception):
    """A value the scrub cannot clean with confidence; ``secure_row`` denies its row.

    Raised where the two readings of a value disagree (pass 2) or a secret-named
    parameter has no value the parser can delimit (pass 1). Denying stores no
    secret and invents no host; guessing did both in review.
    """


def _clean_after_whitespace(text: str, index: int) -> int:
    """End of the whitespace run at ``index`` when a separator or the end follows it.

    Raises ``UnscrubbableValue`` otherwise: ``;password=ab LEAK;`` and
    ``?password=ab\tLEAK`` hold more value after the space.
    """
    while index < len(text) and text[index].isspace():
        index += 1
    if index < len(text) and text[index] not in _SEPARATORS:
        raise UnscrubbableValue("text after whitespace in a value")
    return index


def _value_end(text: str, start: int) -> int:
    """Where a secret pass-1 value starting at ``start`` ends (exclusive).

    The value runs to a ``_VALUE_END`` character, a whole ``${...}`` hole inside it
    counting as part of it (``?pwd=${DB_P:x}``), and must END CLEANLY (fix round
    7) or ``UnscrubbableValue`` denies the row:

    * at ``&``, ``;`` or the end of the text;
    * at whitespace (any - a tab, a newline) whose run is followed by a separator
      or the end; the run is removed with the value (``;password=ab  ;db=x``);
    * at a quote, ``}`` or ``)`` - a hole's, a call's or a string's own close
      (``${X:http://h?pwd=ab}&ssl=1``) - followed by a separator, the end, or such
      a whitespace run. Anything else after it (``ab"x``, ``ab}x``, a second ``}``
      of a nested hole) is likely more of the secret.

    A value that OPENS with ``{``, ``"`` or ``'`` is denied outright, unparsed. Fix
    rounds 5 and 6 parsed wrapped values (JDBC's ``{...}`` escape with its ``}}``,
    quotes) and each round of nuance - empty matches, text after the close, ``}}``
    read as close-plus-hole-brace - opened a new leak path in review.
    """
    if start < len(text) and text[start] in _WRAPPED_OPENINGS:
        raise UnscrubbableValue("wrapped value")
    index = start
    while index < len(text):
        if text.startswith("${", index):
            close_at = text.find("}", index)
            if close_at < 0:
                return len(text)
            index = close_at + 1
            continue
        if text[index] in _VALUE_END:
            break
        index += 1
    if index >= len(text) or text[index] in _SEPARATORS:
        return index
    if text[index].isspace():
        return _clean_after_whitespace(text, index)
    # A quote, `}` or `)`: the value ends here, the closer is kept for its owner.
    following = index + 1
    if following < len(text) and text[following] not in _SEPARATORS:
        if not text[following].isspace():
            raise UnscrubbableValue("text after a value's terminator")
        _clean_after_whitespace(text, following)
    return index


def _drop_secret_parameters(text: str, extra: tuple[str, ...], removed: list[str]) -> str:
    """Pass 1: every secret-named ``name=value`` pair dropped, wherever it is.

    URL-agnostic on purpose: a pair after ``?``, ``&`` or ``;`` is a parameter of
    whatever URL - or none - it sits in, so a pair after an embedded URL
    (``?redirect_uri=https://app/cb&client_secret=...``) is seen like any other. The
    separator a dropped pair leaves behind is normalised: ``?pwd=x&ssl=1`` keeps
    ``?ssl=1``, and a ``?`` left with nothing after it goes too - before a hole's
    ``}`` (``${A:http://h?pwd=x}&ssl=1`` -> ``${A:http://h}&ssl=1``) or at the end.
    A secret-named parameter whose value is empty raises ``UnscrubbableValue``:
    either it is genuinely empty or the value is written in a shape this parser
    does not delimit, and the second must never be stored.
    """
    position = 0
    while True:
        match = _PAIR_HEAD.search(text, position)
        if match is None:
            return text
        if not is_secret_key(match.group("name"), extra):
            # Rescan INSIDE a kept value: `?redirect=http://x/?token=t` holds a pair
            # of its own, which skipping to the end of `redirect`'s value would miss.
            position = match.end()
            continue
        start, end = match.start(), _value_end(text, match.end())
        if end == match.end():
            raise UnscrubbableValue(match.group("name"))
        removed.append(text[start + 1 : end])
        if match.group("sep") == "?" and text[end : end + 1] == "&":
            # The `?` belongs to what follows when anything does: `?pwd=x&ssl=1`.
            text = text[: start + 1] + text[end + 1 :]
        else:
            text = text[:start] + text[end:]
        position = start


def _authority_end(text: str, start: int, limit: int) -> int:
    """Where the strict authority after ``start`` ends; a ``[...]`` host is skipped whole."""
    index = start
    while index < limit and text[index] not in _AUTHORITY_END:
        if text[index] == "[":
            close = text.find("]", index, limit)
            if close >= 0:
                index = close + 1
                continue
        index += 1
    return index


def _last_at(authority: str) -> int:
    """The last ``@`` outside a bracketed IPv6 host, or -1."""
    depth, last = 0, -1
    for index, char in enumerate(authority):
        if char == "[":
            depth += 1
        elif char == "]":
            depth = max(0, depth - 1)
        elif char == "@" and depth == 0:
            last = index
    return last


def _loose_userinfo_end(span: str) -> int:
    """The second look: the ``@`` ending a ``user:password`` that RFC 3986 would split.

    A password may hold ``@``, ``/``, ``;``, ``?`` or ``#`` (``u:p@ss/w@h``,
    ``u:p;x@h``) though the RFC says it may not, so the strict authority stops short
    of it; this takes the LAST ``@`` that leaves a ``user:password`` shape in front.
    Text in front of an ``@`` is not userinfo when its user part holds ``/``, ``?``
    or ``#`` (the ``@`` is in a path or a query: ``http://h/x?email=a:b@c``), when it
    reads ``host:port/`` (``http://api:8080/users/@me``), or when it holds a
    bracketed host (``http://[::1]:8080/path@x``) - removing any of those would drop
    the host. Nothing after the chosen ``@`` is ever removed.
    """
    at = span.rfind("@")
    while at > 0:
        userinfo = span[:at]
        user = userinfo.split(":", 1)[0]
        if (
            ":" in userinfo
            and not any(ch in user for ch in "/?#")
            and not _HOST_PORT_PATH.match(userinfo)
            and not userinfo.startswith("[")
            and "@[" not in userinfo
        ):
            return at
        at = span.rfind("@", 0, at)
    return -1


def _remove_userinfo(text: str, removed: list[str]) -> str:
    """Pass 2: the userinfo of every ``scheme://`` occurrence removed.

    The strict reading: the authority runs from ``://`` to the first ``/``, ``?`` or
    ``#`` (a bracketed IPv6 host skipped whole), and its last ``@`` splits userinfo
    from host; the whole userinfo goes - a bare user too, since a token is often
    written as one (``https://<token>@git.example/org/repo``). The second look
    (``_loose_userinfo_end``) runs over the text up to whitespace, a quote, a comma
    or the next URL, for the passwords that hold an authority delimiter. When the
    strict reading found no ``@`` the second look decides; when both found one and
    disagree, the value is denied.
    """
    matches = list(_SCHEME.finditer(text))
    cuts: list[tuple[int, int]] = []
    for index, match in enumerate(matches):
        start = match.end()
        if cuts and start < cuts[-1][1]:
            continue
        limit = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        authority_end = _authority_end(text, start, limit)
        strict = _last_at(text[start:authority_end])
        span_end = start
        while span_end < limit and text[span_end] not in _SPAN_END:
            span_end += 1
        loose = _loose_userinfo_end(text[start:span_end])
        if strict >= 0 and loose > strict:
            # Fix rounds 5-6: the strict reading found userinfo and the second look
            # a LATER `@` past it. Taking the later one invents a host
            # (`https://u:p@api/users/@me` -> `https://me`, `.../alice@corp.com` ->
            # `https://corp.com`, a host the linker could join on); taking the
            # earlier one leaks a password holding `@` and `/`. No textual rule
            # separates the two (round 5 tried one and it still invented hosts),
            # so every disagreement denies the row.
            raise UnscrubbableValue("ambiguous userinfo")
        at = max(strict, loose)
        if at >= 0:
            cuts.append((start, start + at + 1))
    for start, end in reversed(cuts):
        removed.append(text[start : end - 1])
        text = text[:start] + text[end:]
    return text


def scrub_text(text: str | None, extra: Iterable[str] = ()) -> tuple[str | None, list[str]]:
    """``text`` without secret-named parameters or URL userinfo, and the pieces removed.

    Two independent passes over the whole text, each simple enough to reason about
    on its own (the module docstring says why it is not one): pass 1 drops every
    secret-named ``name=value`` pair, pass 2 removes the userinfo of every
    ``scheme://`` occurrence.
    """
    removed: list[str] = []
    if not text:
        return text, removed
    extra = tuple(extra)
    text = _drop_secret_parameters(text, extra, removed)
    if "://" in text:
        text = _remove_userinfo(text, removed)
    return text, removed


def _already_redacted(after: str) -> bool:
    return re.match(rf"{re.escape(_REDACTED_TEXT)}\s*(?:[,}}\]]|$)", after) is not None


def redact_collection_text(text: str | None, extra: Iterable[str] = ()) -> tuple[str | None, bool]:
    """A value written as an HCL / JSON collection, its secret-keyed members withheld.

    Returns ``(text, changed)``; a None text with ``changed`` means the row must be
    denied whole. A ``TF_VAR_db={password = "..."}`` in a ``.env`` is a Terraform map
    written as a string - the key rule sees ``TF_VAR_db`` and nothing inside it - so
    a collection the HCL grammar reads as a pure literal (JSON parses as HCL) gets
    the member-by-member redaction a ``variables.tf`` default gets.

    Anything else that opens like a collection (or like a function call wrapping
    one) - it does not parse, or it references something: ``{host = var.h, db =
    {password = "..."}}``, ``{password = format("%s", "...")}`` - is denied WHOLE as
    soon as any member name in it is secret-shaped. Fix round 4 removed the regex
    that redacted such text member by member: its value group stopped at the first
    ``,``/``}``/``]``/space, so a nested map, a list or a call kept its secret. A
    conservative rule is the requirement; an exact one needs an evaluator this tier
    does not have.
    """
    if text is None or not _COLLECTION_START.match(text):
        return text, False
    extra = tuple(extra)

    def secret(key: str) -> bool:
        return is_secret_key(key, extra)

    stripped = text.strip()
    try:
        value = _values.literal_expression(stripped)
    except (ValueError, _values.NotLiteral):
        value = None
    if _values.is_collection(value):
        redacted, changed = _values.redact(value, secret)
        if not changed:
            return text, False
        if isinstance(redacted, dict) and all(v is _values.REDACTED for v in redacted.values()):
            return None, True
        return _values.render(redacted), True
    members = [m for m in _MEMBER_NAME.finditer(stripped) if secret(m.group(2))]
    # The Terraform reader's own rendering (`{password = <denied>, host = "h"}`) has
    # already withheld every secret member; it passes through as it is.
    if all(_already_redacted(stripped[m.end() :]) for m in members):
        return text, False
    return None, True


def secure_row(row: ConfigRow, extra: Iterable[str] = ()) -> ConfigRow:
    """Apply the secret rule to one row: deny it, scrub it, or pass it through.

    A row is denied when a reader already marked it (Terraform ``sensitive``, a
    Kubernetes ``Secret``), when its key is secret-shaped, or when a secret-named
    placeholder carries an inline fallback - the key may be innocent
    (``spring.rabbitmq.url``) but ``raw`` would then carry the fallback that the
    variable's own name says is a secret.

    Otherwise every value the row stores - ``raw``, ``literal`` AND each fallback -
    is scrubbed of URL userinfo and secret-named query parameters. Fallbacks are
    values too: ``${DB_URL:postgres://u:pw@h/db}`` scrubbed only in ``raw`` used to
    keep the whole credentialed URL as ``DB_URL``'s fallback.
    """
    extra = tuple(extra)
    if (
        row.denied
        or is_secret_key(row.key, extra)
        or any(is_secret_key(name, extra) for name in row.fallbacks)
        or is_key_material(row.raw)
        or is_key_material(row.literal)
        or any(is_key_material(value) for value in row.fallbacks.values())
    ):
        return denied(row)
    # Collections first (fix round 2): a value written as a map is redacted member
    # by member, wherever it is stored - raw, literal or a fallback.
    collected: dict[str, str | None] = {}
    for field, value in (("raw", row.raw), ("literal", row.literal)):
        collected[field], changed = redact_collection_text(value, extra)
        if changed and collected[field] is None:
            return denied(row)
    try:
        raw, removed = scrub_text(collected["raw"], extra)
        literal, _ = scrub_text(collected["literal"], extra)
        fallbacks: dict[str, str] = {}
        for name, value in row.fallbacks.items():
            # A fallback written inside removed userinfo or a dropped parameter is
            # (part of) the credential itself.
            if any(f"${{{name}" in piece or f"${name}" in piece for piece in removed):
                continue
            redacted, changed = redact_collection_text(value, extra)
            if changed and redacted is None:
                return denied(row)
            fallbacks[name] = scrub_text(redacted, extra)[0] or ""
    except UnscrubbableValue:
        # Fix round 5: a value the scrub cannot clean with confidence is not stored.
        return denied(row)
    if (raw, literal, fallbacks) == (row.raw, row.literal, row.fallbacks):
        return row
    return row.model_copy(
        update={"raw": raw, "literal": literal, "fallbacks": fallbacks, "scrubbed": True}
    )
