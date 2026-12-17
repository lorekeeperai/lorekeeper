"""Datasources, read off configuration rows and driver calls.

"Which database does ts-order-service use?" had no answer because nothing read a
datasource. U2's rows carry the raw text - ``spring.datasource.url`` is
``jdbc:mysql://${ORDER_MYSQL_HOST:10.176.122.1}:${ORDER_MYSQL_PORT:3306}/...`` - and
this module turns rows (and the language tier's ``DatasourceSpec`` seams) into
``DatabaseUse`` declarations: the engine, and for each of host, port and database
the literal the source writes or the variable it comes from.

Three things this module will not do, each a rule the rest of the package keeps:

* **Take a host from a default.** A Spring ``${X:fallback}``, a shell
  ``${X:-fallback}`` or a ``getenv("X", "fallback")`` default is what runs when
  nothing is deployed; the fallback is recorded nowhere here - not as the host, not
  as anything. Neither is a literal IP (it names a machine, not a space) or a
  loopback name (it names whichever machine reads it).
* **Read a credential.** Userinfo is discarded by the parser, ``user`` / ``password``
  DSN parameters are dropped unread, a denied row is skipped, and ``is_secret_key``
  is applied to every key read, so a username or a password can never reach a
  ``DatabaseUse``; ``evidence`` says ``credentials stripped`` when one was there.
* **Resolve.** A hole stays a variable name (``models/placeholders.py`` is the one
  rule for what a hole is); joining it to the infra side is U12's.

``parse_dsn`` is the one parser - configuration rows and code seams both go through
it, so a URL means the same thing wherever it is written.
"""

from __future__ import annotations

import ipaddress
import logging
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Literal

from lorekeeper.ingestion.configuration.secrets import (UnscrubbableValue,
    is_secret_key,
    scrub_text,
)
from lorekeeper.models.placeholders import HOLE, hole_variable
from lorekeeper.models.schema import ConfigRow, DatabaseUse

if TYPE_CHECKING:
    from lorekeeper.ingestion.languages.seams import DatasourceSpec

logger = logging.getLogger(__name__)

#: One configuration use, built when called - so a row the parser chokes on is
#: caught, counted and skipped on its own rather than taking its group with it.
_Thunk = Callable[[], "DatabaseUse | None"]

#: Appended to ``evidence`` when the source carried userinfo or a credential
#: parameter that was discarded unread.
CREDENTIALS_STRIPPED = "credentials stripped"

# --- the engine table -------------------------------------------------------------

#: Tokens (split on anything not alphanumeric) that name an engine: URL schemes,
#: JDBC subprotocols, driver class names, Django ENGINE paths, Laravel drivers,
#: Prisma providers, PDO prefixes. One table, because the same engine is spelled a
#: dozen ways and a reader that guessed on its own would disagree with the others.
_ENGINE_TOKENS: dict[str, str] = {
    "mariadb": "mariadb",
    "mysql": "mysql",
    "mysql2": "mysql",
    "pymysql": "mysql",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "postgresql_psycopg2": "postgresql",
    "pgsql": "postgresql",
    "psycopg": "postgresql",
    "psycopg2": "postgresql",
    "pg": "postgresql",
    "mongodb": "mongodb",
    "mongo": "mongodb",
    "djongo": "mongodb",
    "mongoose": "mongodb",
    "redis": "redis",
    "rediss": "redis",
    "sqlite": "sqlite",
    "sqlite3": "sqlite",
    "oracle": "oracle",
    "oci": "oracle",
    "sqlserver": "mssql",
    "sqlsrv": "mssql",
    "mssql": "mssql",
}
#: mariadb first: ``org.mariadb.jdbc.Driver`` must not read as MySQL, and a MariaDB
#: connector that names both is MariaDB.
_ENGINE_PRECEDENCE = (
    "mariadb",
    "mysql",
    "postgresql",
    "mongodb",
    "redis",
    "sqlite",
    "oracle",
    "mssql",
)


def engine_of(text: str | None) -> str | None:
    """The engine ``text`` names (a scheme, driver, ENGINE path, provider), or None."""
    found = {
        _ENGINE_TOKENS[token]
        for token in re.split(r"[^a-z0-9_]+", (text or "").lower())
        if token in _ENGINE_TOKENS
    }
    return next((engine for engine in _ENGINE_PRECEDENCE if engine in found), None)


# --- the DSN parser -----------------------------------------------------------------


@dataclass(frozen=True)
class ParsedDsn:
    """A DSN's fields: each a literal or a variable, never a value taken from a default."""

    engine: str = "unknown"
    host: str | None = None
    host_var: str | None = None
    port: str | None = None
    port_var: str | None = None
    database: str | None = None
    database_var: str | None = None
    credentials_stripped: bool = False


#: A hole is swapped for a sentinel before the DSN is split, so the ``:`` and ``@``
#: of a hole's fallback (``${H:u@10.0.0.1}``) are never read as a port or userinfo.
_SENTINEL = re.compile("\x00(\\d+)\x00")
#: DSN parameters that may name a field; everything else is dropped unread.
_HOST_KEYS = frozenset({"host", "server", "hostname", "data source", "address", "addr"})
_PORT_KEYS = frozenset({"port"})
_DATABASE_KEYS = frozenset({"dbname", "database", "databasename", "db", "initial catalog"})
#: Parameters that name a principal - never read, but their presence is said.
_PRINCIPAL_KEYS = frozenset({"user", "username", "uid", "user id", "login"})
_LOOPBACK = frozenset({"localhost", "localhost.localdomain", "ip6-localhost"})
_SCHEME = re.compile(r"^([A-Za-z][A-Za-z0-9+.\-]*):")


class _Holes:
    """The holes of one DSN, swapped out for sentinels and mapped back per field."""

    def __init__(self, text: str) -> None:
        self.originals: list[str] = []

        def swap(match: re.Match[str]) -> str:
            self.originals.append(match.group(0))
            return f"\x00{len(self.originals) - 1}\x00"

        self.text = HOLE.sub(swap, text)

    def field(self, fragment: str | None) -> tuple[str | None, str | None]:
        """``(literal, variable)`` for one field: a literal, exactly one hole, or neither.

        A fragment that mixes text and a hole (``ts-${ENV}-db``) is neither: the
        variable holds only part of the value, so it is not the variable the field
        could be resolved through (U1's rule for a partly templated host).
        """
        fragment = (fragment or "").strip()
        if not fragment:
            return None, None
        whole = _SENTINEL.fullmatch(fragment)
        if whole is not None:
            return None, hole_variable(self.originals[int(whole.group(1))])
        if _SENTINEL.search(fragment):
            return None, None
        return fragment, None


#: One DNS label: letters, digits, `-` and `_` (Kubernetes / compose names), never
#: starting or ending with `-`.
_LABEL = re.compile(r"^[A-Za-z0-9_](?:[A-Za-z0-9_-]{0,61}[A-Za-z0-9_])?$")


def is_host_literal(text: str | None) -> bool:
    """Whether ``text`` is a hostname the source names - not an IP, not loopback.

    Shaped like a hostname, label by label (fix round 2): what U2's scrub leaves of
    a hole whose fallback holds an ``@`` (``${H:u@10.0.0.1}`` -> ``10.0.0.1}``) is
    debris, not a name, and a dotted run of numbers is an address even when it is
    not a valid one.
    """
    candidate = (text or "").strip().strip("[]").lower()
    if not candidate:
        return False
    try:
        ipaddress.ip_address(candidate)
        return False
    except ValueError:
        pass
    labels = candidate.removesuffix(".").split(".")
    if len(candidate) > 253 or not all(_LABEL.match(label) for label in labels):
        return False
    if all(label.isdigit() for label in labels):
        return False
    return candidate not in _LOOPBACK and not candidate.endswith(".localhost")


def _split_host_port(authority: str) -> tuple[str, str | None]:
    if authority.startswith("["):  # IPv6 literal: [::1]:5432
        end = authority.find("]")
        rest = authority[end + 1 :]
        return authority[: end + 1], rest[1:] if rest.startswith(":") else None
    host, sep, port = authority.rpartition(":")
    return (host, port) if sep else (authority, None)


def _parameters(text: str, separators: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for part in re.split(f"[{re.escape(separators)}]", text):
        key, sep, value = part.partition("=")
        if sep:
            pairs.append((key.strip().lower(), value.strip()))
    return pairs


class _Fields:
    """Accumulates one DSN's fields, enforcing the host rule as each is set."""

    def __init__(self, holes: _Holes, engine: str | None) -> None:
        self.holes = holes
        self.engine = engine
        self.values: dict[str, tuple[str | None, str | None]] = {}
        self.stripped = False

    def set(self, name: str, fragment: str | None) -> None:
        literal, variable = self.holes.field(fragment)
        if name == "host" and literal is not None and not is_host_literal(literal):
            literal = None
        if literal is not None or variable is not None:
            self.values[name] = (literal, variable)

    def parameters(self, pairs: Iterable[tuple[str, str]]) -> None:
        for key, value in pairs:
            if key in _HOST_KEYS:
                # SQL Server writes `Server=host,1433` / `host\\instance`.
                host, _, port = value.partition(",")
                self.set("host", host.split("\\")[0])
                if port:
                    self.set("port", port)
            elif key in _PORT_KEYS:
                self.set("port", value)
            elif key in _DATABASE_KEYS:
                self.set("database", value)
            elif key in _PRINCIPAL_KEYS or is_secret_key(key):
                self.stripped = True

    def result(self) -> ParsedDsn:
        def get(name: str) -> tuple[str | None, str | None]:
            return self.values.get(name, (None, None))

        (host, host_var), (port, port_var) = get("host"), get("port")
        database, database_var = get("database")
        return ParsedDsn(
            engine=self.engine or "unknown",
            host=host,
            host_var=host_var,
            port=port,
            port_var=port_var,
            database=database,
            database_var=database_var,
            credentials_stripped=self.stripped,
        )


def _authority_dsn(fields: _Fields, rest: str, *, sqlite: bool) -> None:
    """``//[userinfo@]authority[/path][?query]`` (also ``;k=v`` JDBC parameters)."""
    body = rest[2:]
    cut = min((i for i in (body.find(c) for c in "/?;") if i >= 0), default=len(body))
    authority, tail = body[:cut], body[cut:]
    if "@" in authority:
        # Userinfo is discarded unread; only its presence survives, as evidence.
        authority = authority.rpartition("@")[2]
        fields.stripped = True
    if "," not in authority:  # a host list names no single host
        host, port = _split_host_port(authority)
        fields.set("host", host)
        fields.set("port", port)
    path, _, query = tail.partition("?")
    params = ""
    if path.startswith(";"):
        path, params = "", path
    elif ";" in path:
        path, _, params = path.partition(";")
    if path.startswith("/"):
        # A sqlite path is the database; any other URL's first segment is.
        fields.set("database", path[1:] if sqlite else path[1:].split("/")[0])
    fields.parameters(_parameters(params, ";"))
    fields.parameters(_parameters(query, "&;"))


def _oracle_dsn(fields: _Fields, rest: str) -> None:
    """``thin:@//host:port/service`` or ``thin:@host:port:SID``.

    Oracle writes its userinfo between the driver and the ``@``
    (``thin:scott/tiger@host``): discarded unread, its presence said.
    """
    principal, _, address = rest.partition("@")
    if principal.split(":", 1)[-1].strip():
        fields.stripped = True
    if address.startswith("//"):
        authority, _, service = address[2:].partition("/")
        host, port = _split_host_port(authority)
        fields.set("database", service.split("?")[0])
    else:
        host, _, tail = address.partition(":")
        port, _, sid = tail.partition(":")
        fields.set("database", sid)
    fields.set("host", host)
    fields.set("port", port)


def parse_dsn(text: str | None, *, engine_hint: str | None = None) -> ParsedDsn | None:
    """``text`` - a URL, a JDBC URL, a PDO DSN or a libpq ``k=v`` string - as fields.

    None when the text is no DSN at all. ``engine_hint`` (a driver class, a
    Prisma provider, the library the call is made through) names the engine when
    the text does not; a scheme that names one wins over the hint.

    **The parser scrubs its own input** (fix round 2): U2's ``scrub_text`` runs
    first, so URL userinfo and secret-named parameters are gone before a field is
    split - whoever calls it (a configuration row, a driver call, U12). A DSN the
    scrub cannot clean with confidence is no DSN: None, as ``secure_row`` denies a
    row. Anything removed sets ``credentials_stripped``. Re-scrubbing an already
    secured configuration row removes nothing.
    """
    text = (text or "").strip()
    # A NUL is never part of a DSN, and it is the parser's own sentinel delimiter:
    # input already holding one would map to a hole that does not exist.
    if not text or "\x00" in text:
        return None
    try:
        scrubbed, removed = scrub_text(text)
    except UnscrubbableValue:
        return None
    text = (scrubbed or "").strip()
    if not text:
        return None
    if removed:
        parsed = _parse_scrubbed(text, engine_hint)
        return None if parsed is None else replace(parsed, credentials_stripped=True)
    return _parse_scrubbed(text, engine_hint)


def _parse_scrubbed(text: str, engine_hint: str | None) -> ParsedDsn | None:
    """``parse_dsn`` past the scrub: ``text`` holds no userinfo U2's rule could find."""
    if HOLE.fullmatch(text):
        # The whole DSN is one variable (`DATABASE_URL`): host, port and database
        # all come from it, so each names it.
        variable = hole_variable(text)
        return ParsedDsn(
            engine=engine_of(engine_hint) or "unknown",
            host_var=variable,
            port_var=variable,
            database_var=variable,
        )
    holes = _Holes(text)
    body = holes.text
    for prefix in ("jdbc:", "r2dbc:"):
        if body.lower().startswith(prefix):
            body = body[len(prefix) :]
    scheme_match = _SCHEME.match(body)
    if scheme_match is None:
        pairs = _parameters(body, " ;")
        if not any(key in _HOST_KEYS | _DATABASE_KEYS for key, _ in pairs):
            return None
        fields = _Fields(holes, engine_of(engine_hint))
        fields.parameters(pairs)
        return fields.result()

    scheme = scheme_match.group(1)
    rest = body[scheme_match.end() :]
    engine = engine_of(scheme.split("+")[0]) or engine_of(engine_hint)
    fields = _Fields(holes, engine)
    if engine == "oracle" and "@" in rest and not rest.startswith("//"):
        _oracle_dsn(fields, rest)
    elif rest.startswith("//"):
        _authority_dsn(fields, rest, sqlite=engine == "sqlite")
    elif "=" in rest:  # PDO: mysql:host=...;dbname=...
        fields.parameters(_parameters(rest, ";"))
    elif engine == "sqlite" or scheme.lower() == "file":
        fields.set("database", rest)  # sqlite:/path, Prisma's file:./dev.db
    elif engine is None:
        return None
    return fields.result()


# --- DatabaseUse construction ----------------------------------------------------


def _evidence(file: str, line: int, what: str, stripped: bool) -> str:
    return f"{file}:{line} {what}" + (f"; {CREDENTIALS_STRIPPED}" if stripped else "")


def _use(
    parsed: ParsedDsn, *, source: Literal["config", "code"], file: str, line: int, what: str
) -> DatabaseUse | None:
    """A ``DatabaseUse`` from parsed fields; None when it would declare nothing."""
    informative = (
        parsed.host,
        parsed.host_var,
        parsed.port,
        parsed.port_var,
        parsed.database,
        parsed.database_var,
    )
    if parsed.engine == "unknown" and not any(informative):
        return None
    return DatabaseUse(
        engine=parsed.engine,
        host=parsed.host,
        host_var=parsed.host_var,
        port=parsed.port,
        port_var=parsed.port_var,
        database=parsed.database,
        database_var=parsed.database_var,
        source=source,
        evidence=_evidence(file, line, what, parsed.credentials_stripped),
    )


def _dedupe_key(use: DatabaseUse) -> tuple[str, str, str, str, str]:
    return (
        use.engine,
        use.host or "",
        use.host_var or "",
        use.database or "",
        use.database_var or "",
    )


def _sort_key(use: DatabaseUse) -> tuple[str, ...]:
    return (*_dedupe_key(use), use.port or "", use.port_var or "", use.source, use.evidence)


def fold_databases(uses: Iterable[DatabaseUse]) -> list[DatabaseUse]:
    """Sorted and deduped on ``(engine, host, host_var, database, database_var)``.

    On a duplicate the configuration's declaration is kept over the code's (``config``
    sorts first): the key path is the evidence an operator edits; the driver call
    usually only reads it.
    """
    kept: dict[tuple[str, str, str, str, str], DatabaseUse] = {}
    for use in sorted(uses, key=_sort_key):
        kept.setdefault(_dedupe_key(use), use)
    return sorted(kept.values(), key=_sort_key)


# --- configuration-side interpretation ---------------------------------------


#: Formats Spring's own keys are read from: a `spring.datasource.url` in any other
#: YAML is not a Spring application's datasource.
_SPRING_FORMATS = frozenset({"spring-yaml", "spring-properties"})
_SPRING_URL = re.compile(r"^(spring\.(?:datasource|r2dbc)(?:\.[\w-]+)?)\.(?:url|jdbc-url|jdbcUrl)$")
_SPRING_DRIVER_KEYS = ("driver-class-name", "driverClassName")
#: Spring Data's field-wise stores. `spring.redis` is Boot 2's spelling of Boot 3's
#: `spring.data.redis` - the corpus is Boot 2, so both are read.
_SPRING_FIELD_PREFIXES = {
    "spring.data.mongodb": "mongodb",
    "spring.data.redis": "redis",
    "spring.redis": "redis",
}
_SPRING_FIELD_URL_KEYS = ("uri", "url")
_DJANGO = re.compile(r"^DATABASES\.([^.]+)\.(ENGINE|HOST|PORT|NAME)$")
_LARAVEL = re.compile(r"^database\.connections\.([^.]+)\.(driver|host|port|database|url)$")
#: A process environment's URL variables, and the engine each implies when the
#: value is itself a hole. Bare (`.env`) or `env.` (compose, Dockerfile, manifests).
_ENV_URL_KEYS = {"DATABASE_URL": None, "MONGODB_URI": "mongodb", "REDIS_URL": "redis"}
_HOCON = re.compile(r"^((?:ktor\.)?(?:database|db))\.(url|jdbcUrl|driver|driverClassName)$")
_PRISMA = re.compile(r"^datasource\.([^.]+)\.(url|provider)$")


def _row_text(row: ConfigRow) -> str | None:
    """A row's value as DSN text: in-string holes kept, a structural hole as ``${X}``.

    A Python ``os.getenv("DATABASE_URL")`` or Prisma ``env("DATABASE_URL")`` has no
    in-string hole to find; the row names it in ``placeholders``, and the value is
    exactly that variable.
    """
    if row.raw is None:
        return None
    if row.placeholders and not HOLE.search(row.raw):
        return "${" + row.placeholders[0] + "}" if len(row.placeholders) == 1 else None
    return row.raw


def _row_field(row: ConfigRow | None) -> str | None:
    """One field's DSN fragment from its own row (Django HOST, Laravel host...)."""
    return None if row is None else _row_text(row)


def _readable(row: ConfigRow, deny_extra: Sequence[str]) -> bool:
    return not row.denied and row.raw is not None and not is_secret_key(row.key, deny_extra)


def _from_fields(
    rows: dict[str, ConfigRow], engine: str | None, *, what: str, field_keys: dict[str, str]
) -> DatabaseUse | None:
    """A use assembled field by field; evidence is the group's first row."""
    present = [rows[k] for k in field_keys.values() if k in rows]
    if not present:
        return None
    holes = _Holes("")
    fields = _Fields(holes, engine)
    for name, key in field_keys.items():
        if name not in ("host", "port", "database"):
            continue  # the engine row anchors the evidence; its value is read by the caller
        fragment = _row_field(rows.get(key))
        if fragment is not None:
            # Each field is its own DSN fragment; reuse the parser's field rule.
            local = _Holes(fragment)
            fields.holes = local
            fields.set(name, local.text)
    anchor = min(present, key=lambda r: r.line)
    fields.stripped = any(r.scrubbed for r in present)
    return _use(fields.result(), source="config", file=anchor.file, line=anchor.line, what=what)


def _from_url(
    row: ConfigRow, *, engine_hint: str | None, what: str | None = None
) -> DatabaseUse | None:
    parsed = parse_dsn(_row_text(row), engine_hint=engine_hint)
    if parsed is None:
        return None
    if row.scrubbed and not parsed.credentials_stripped:
        parsed = replace(parsed, credentials_stripped=True)
    return _use(parsed, source="config", file=row.file, line=row.line, what=what or row.key)


def databases_from_configuration(
    rows: Iterable[ConfigRow],
    deny_extra: Sequence[str] = (),
    *,
    failures: Counter[str] | None = None,
) -> list[DatabaseUse]:
    """Every datasource a space's configuration rows declare, folded.

    Rows are grouped per file and profile: a profile is an alternative (D5), so a
    `application-dev.yml` datasource is a use of its own, never merged into the
    base file's. A use the parser cannot build is counted under ``config`` in
    ``failures`` and skipped - configuration is read beside the code, and one
    malformed value must not abort an ingest (the tier's rule for a bad file).
    """
    groups: dict[tuple[str, str | None], dict[str, ConfigRow]] = defaultdict(dict)
    for row in rows:
        if _readable(row, deny_extra):
            groups[(row.file, row.profile)].setdefault(row.key, row)

    failures = Counter() if failures is None else failures
    uses: list[DatabaseUse] = []
    for by_key in groups.values():
        for interpret in (_spring, _django, _laravel, _environment, _hocon, _prisma):
            try:
                thunks = interpret(by_key)
            except Exception as err:  # noqa: BLE001 - counted, never fatal
                logger.debug("datasource interpretation failed (%s): %s", interpret.__name__, err)
                failures["config"] += 1
                continue
            for thunk in thunks:
                try:
                    use = thunk()
                except Exception as err:  # noqa: BLE001 - counted, never fatal
                    logger.debug("datasource row could not be parsed: %s", err)
                    failures["config"] += 1
                    continue
                if use is not None:
                    uses.append(use)
    return fold_databases(uses)


def _spring(by_key: dict[str, ConfigRow]) -> list[_Thunk]:
    spring = {k: r for k, r in by_key.items() if r.format in _SPRING_FORMATS}
    out: list[_Thunk] = []
    for key, row in spring.items():
        match = _SPRING_URL.match(key)
        if match is None:
            continue
        prefix = match.group(1)
        driver = next(
            (spring[f"{prefix}.{k}"].raw for k in _SPRING_DRIVER_KEYS if f"{prefix}.{k}" in spring),
            None,
        )
        out.append(partial(_from_url, row, engine_hint=driver))
    for prefix, engine in _SPRING_FIELD_PREFIXES.items():
        url = next(
            (spring[f"{prefix}.{k}"] for k in _SPRING_FIELD_URL_KEYS if f"{prefix}.{k}" in spring),
            None,
        )
        if url is not None:
            out.append(partial(_from_url, url, engine_hint=engine))
            continue
        out.append(
            partial(
                _from_fields,
                spring,
                engine,
                what=prefix,
                field_keys={
                    "host": f"{prefix}.host",
                    "port": f"{prefix}.port",
                    "database": f"{prefix}.database",
                },
            )
        )
    return out


def _django(by_key: dict[str, ConfigRow]) -> list[_Thunk]:
    aliases = {
        m.group(1)
        for k, r in by_key.items()
        if r.format == "python-settings" and (m := _DJANGO.match(k))
    }
    out: list[_Thunk] = []
    for alias in sorted(aliases):
        prefix = f"DATABASES.{alias}"
        engine_row = by_key.get(f"{prefix}.ENGINE")
        out.append(
            partial(
                _from_fields,
                by_key,
                engine_of(engine_row.literal) if engine_row is not None else None,
                what=prefix,
                field_keys={
                    "engine": f"{prefix}.ENGINE",
                    "host": f"{prefix}.HOST",
                    "port": f"{prefix}.PORT",
                    "database": f"{prefix}.NAME",
                },
            )
        )
    return out


def _laravel(by_key: dict[str, ConfigRow]) -> list[_Thunk]:
    names = {
        m.group(1)
        for k, r in by_key.items()
        if r.format == "php-config" and (m := _LARAVEL.match(k))
    }
    default = by_key.get("database.default")
    if default is not None and default.literal in names:
        # The configuration names its connection; the others are declared but unused.
        # A placeholder default (`env('DB_CONNECTION', 'mysql')`) selects nothing
        # knowable - its fallback is a default - so every connection is recorded.
        names = {default.literal}
    out: list[_Thunk] = []
    for name in sorted(names):
        prefix = f"database.connections.{name}"
        driver = by_key.get(f"{prefix}.driver")
        engine = engine_of(driver.literal) if driver is not None else None
        if f"{prefix}.host" not in by_key and f"{prefix}.url" in by_key:
            out.append(partial(_from_url, by_key[f"{prefix}.url"], engine_hint=engine, what=prefix))
            continue
        out.append(
            partial(
                _from_fields,
                by_key,
                engine,
                what=prefix,
                field_keys={
                    "engine": f"{prefix}.driver",
                    "host": f"{prefix}.host",
                    "port": f"{prefix}.port",
                    "database": f"{prefix}.database",
                },
            )
        )
    return out


def _environment(by_key: dict[str, ConfigRow]) -> list[_Thunk]:
    out: list[_Thunk] = []
    for key, row in by_key.items():
        name = key.removeprefix("env.")
        if name in _ENV_URL_KEYS:
            out.append(partial(_from_url, row, engine_hint=_ENV_URL_KEYS[name]))
    return out


def _hocon(by_key: dict[str, ConfigRow]) -> list[_Thunk]:
    hocon = {k: r for k, r in by_key.items() if r.format == "hocon"}
    out: list[_Thunk] = []
    for key, row in hocon.items():
        match = _HOCON.match(key)
        if match is None or match.group(2) not in ("url", "jdbcUrl"):
            continue
        prefix = match.group(1)
        driver = hocon.get(f"{prefix}.driver") or hocon.get(f"{prefix}.driverClassName")
        out.append(
            partial(_from_url, row, engine_hint=driver.literal if driver is not None else None)
        )
    return out


def _prisma(by_key: dict[str, ConfigRow]) -> list[_Thunk]:
    out: list[_Thunk] = []
    for key, row in by_key.items():
        match = _PRISMA.match(key)
        if row.format != "prisma-schema" or match is None or match.group(2) != "url":
            continue
        provider = by_key.get(f"datasource.{match.group(1)}.provider")
        out.append(
            partial(_from_url, row, engine_hint=provider.literal if provider is not None else None)
        )
    return out


# --- code-side seams ---------------------------------------------------------------


def _scrubbed(text: str | None) -> tuple[str | None, bool]:
    """``text`` through U2's secret rule (``scrub_text``), and whether it removed any.

    Fix round 1: a configuration row reaches the parser already scrubbed by
    ``secure_row``; a driver call's DSN is resolved from source and never was. The
    parser's own userinfo cut stopped at the first ``/``, ``?`` or ``;``, so a
    password holding one stored a username and password fragments as host, port and
    database. One rule, U2's, now runs on both sides; ``UnscrubbableValue``
    propagates and the caller denies the seam whole, as ``secure_row`` denies a row.
    """
    if text is None:
        return None, False
    clean, removed = scrub_text(text)
    return clean, bool(removed)


def _code_use(spec: DatasourceSpec) -> DatabaseUse | None:
    stripped = False
    if spec.url is not None:
        url, stripped = _scrubbed(spec.url)
        parsed = parse_dsn(url, engine_hint=spec.engine)
    else:
        fields = _Fields(_Holes(""), engine_of(spec.engine))
        for name, raw in (("host", spec.host), ("port", spec.port), ("database", spec.database)):
            text, removed = _scrubbed(raw)
            stripped = stripped or removed
            if text is not None:
                fields.holes = _Holes(text)
                fields.set(name, fields.holes.text)
        parsed = fields.result()
    if parsed is None:
        return None
    if stripped and not parsed.credentials_stripped:
        parsed = replace(parsed, credentials_stripped=True)
    return _use(parsed, source="code", file=spec.file_path, line=spec.line, what=spec.call)


def databases_from_code(
    specs: Iterable[DatasourceSpec], *, failures: Counter[str] | None = None
) -> list[DatabaseUse]:
    """The language tier's driver-call seams as ``DatabaseUse``s, folded.

    A seam carries either a whole DSN (``create_engine(url)``) or fields
    (``psycopg2.connect(host=..., dbname=...)``) already rendered by the string
    resolver. Each text goes through U2's scrub first, then the parser's field
    rule, so a code literal hostname is a host and a literal IP is not, exactly as
    in configuration. A seam the scrub cannot clean is denied whole (counted under
    ``code_denied``); one the parser chokes on is counted under ``code`` and skipped.
    """
    failures = Counter() if failures is None else failures
    uses: list[DatabaseUse] = []
    for spec in specs:
        try:
            use = _code_use(spec)
        except UnscrubbableValue:
            failures["code_denied"] += 1
            continue
        except Exception as err:  # noqa: BLE001 - counted, never fatal
            logger.debug("datasource seam could not be parsed: %s", err)
            failures["code"] += 1
            continue
        if use is not None:
            uses.append(use)
    return fold_databases(uses)
