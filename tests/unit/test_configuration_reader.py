"""The configuration tier's shared rules - the walk, the secret rule, the row.

The tier reads; it never resolves. What every reader shares lives in one place and
is tested here once: which files are walked (the ingest's own exclusion matcher,
a size cap, a count cap), how a hole and its fallback are read off a value, and the
secret rule - applied by the walk to every row of every reader, so no reader can
forget it.

No fixture here stores a credential-looking value as something a row may keep: a
denied row is asserted by the *absence* of its value.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest

from lorekeeper.ingestion import configuration
from lorekeeper.ingestion.configuration import (ConfigurationReader,
    read_configuration,
    registered_configuration_readers,
)
from lorekeeper.ingestion.configuration import base as config_base
from lorekeeper.ingestion.configuration.base import scan_holes
from lorekeeper.ingestion.configuration.secrets import (DEFAULT_SECRET_KEY_SUBSTRINGS,
    is_key_material,
    is_secret_key,
    secure_row,
)
from lorekeeper.seams.providers.base import credential_in_value
from lorekeeper.models.schema import ConfigRow, SpaceConfiguration


def _row(key: str, raw: str | None, **kw) -> ConfigRow:
    placeholders, fallbacks = scan_holes(raw or "", style="spring")
    return ConfigRow(
        key=key,
        raw=raw,
        literal=None if placeholders else raw,
        placeholders=placeholders,
        fallbacks=fallbacks,
        file=kw.pop("file", "application.yml"),
        line=kw.pop("line", 1),
        format=kw.pop("format", "spring-yaml"),
        **kw,
    )


# --- the secret rule (D2) ---------------------------------------------------------


def test_the_default_deny_list_is_d2_plus_pwd():
    # D2 verbatim, plus `PWD` (fix round 1): the abbreviation a JDBC/ODBC query
    # string spells its password with, which none of D2's substrings contains.
    assert DEFAULT_SECRET_KEY_SUBSTRINGS == (
        "PASSWORD",
        "PASSWD",
        "SECRET",
        "TOKEN",
        "API_KEY",
        "PRIVATE_KEY",
        "CREDENTIAL",
        "PWD",
    )


@pytest.mark.parametrize(
    "key",
    [
        "spring.datasource.password",
        "ORDER_MYSQL_PASSWORD",
        "env.RABBITMQ_PASSWD",
        "client-secret",
        "github.token",
        # `-` and `.` read like `_`, so the hyphenated and dotted spellings match.
        "stripe.api-key",
        "tls.private.key",
        "aws_credentials_file",
        # camelCase splits like `_`, so Helm's spellings match too.
        "mysql.mysqlRootPassword",
        "service.apiKey",
        # Case-insensitive.
        "Db_Password",
    ],
)
def test_a_secret_shaped_key_is_denied(key: str):
    assert is_secret_key(key)


@pytest.mark.parametrize(
    "key",
    ["spring.datasource.url", "ORDER_MYSQL_HOST", "var.image_registry", "keystore.type"],
)
def test_an_identity_shaped_key_is_not(key: str):
    assert not is_secret_key(key)


def test_extra_substrings_only_ever_add():
    assert is_secret_key("vault.unseal", extra=("UNSEAL",))
    # An empty extra list does not empty the defaults.
    assert is_secret_key("db.password", extra=())


def test_a_denied_row_keeps_names_and_drops_every_value():
    row = secure_row(_row("spring.datasource.password", "${ORDER_MYSQL_PASSWORD:fixture-fallback}"))
    assert row.denied
    assert row.raw is None and row.literal is None and row.fallbacks == {}
    assert row.placeholders == ["ORDER_MYSQL_PASSWORD"]
    assert row.key == "spring.datasource.password" and row.line == 1


def test_a_secret_named_placeholder_with_a_fallback_denies_the_row():
    # The key is innocent, but `raw` would carry the fallback the secret's own name
    # says is a secret.
    row = secure_row(_row("spring.rabbitmq.url", "amqp://${MQ_HOST}/${MQ_PASSWORD:fixture-fb}"))
    assert row.denied and row.raw is None
    assert row.placeholders == ["MQ_HOST", "MQ_PASSWORD"]


def test_a_secret_named_placeholder_without_a_fallback_is_only_a_name():
    row = secure_row(_row("spring.datasource.password-ref", "${DB_PASSWORD}"))
    # The key itself matches here; the point is the hole is recorded by name.
    assert row.placeholders == ["DB_PASSWORD"]
    plain = secure_row(_row("app.url", "x://${DB_PASSWORD}"))
    assert not plain.denied and plain.raw == "x://${DB_PASSWORD}"


def test_userinfo_is_scrubbed_from_a_url_value():
    row = secure_row(
        _row("spring.data.mongodb.uri", "mongodb://reader:fixture-pw@db.example:27017/x")
    )
    assert row.scrubbed and not row.denied
    assert row.raw == "mongodb://db.example:27017/x" and row.literal == row.raw
    assert "fixture-pw" not in row.model_dump_json()


def test_userinfo_fallbacks_go_with_the_userinfo():
    row = secure_row(_row("app.amqp", "amqp://${MQ_USER:guest}:${MQ_PASS:fixture}@mq:5672"))
    assert row.scrubbed
    assert row.raw == "amqp://mq:5672"
    assert row.placeholders == ["MQ_USER", "MQ_PASS"]
    assert row.fallbacks == {}


def test_a_fallback_that_is_a_whole_url_is_scrubbed_too():
    row = secure_row(_row("app.url", "${DB_URL:postgres://u:fixture-pw@h/db}"))
    assert row.scrubbed and not row.denied
    assert row.fallbacks == {"DB_URL": "postgres://h/db"}
    assert "fixture-pw" not in row.model_dump_json()


def test_a_password_holding_at_and_slash_denies_the_row():
    # Fix round 6: `u:p@ss/w@db` is a strict/second-look disagreement like
    # `u:p@h/users/@me`, and no text rule tells them apart - the row is denied.
    row = secure_row(_row("app.url", "postgres://u:p@ss/w@db.example:5432/x"))
    assert row.denied and row.raw is None
    assert "ss/w" not in row.model_dump_json()


def test_a_host_port_path_with_an_at_is_not_mistaken_for_userinfo():
    row = secure_row(_row("app.url", "http://api.example:8080/users/@me"))
    assert row.raw == "http://api.example:8080/users/@me" and not row.scrubbed


@pytest.mark.parametrize(
    "raw, kept",
    [
        ("jdbc:mysql://h/db?user=root&password=fixture-pw", "jdbc:mysql://h/db?user=root"),
        ("mysql://h/db?pwd=fixture-pw", "mysql://h/db"),
        ("mysql://h/db?pwd=fixture-pw&useSSL=false", "mysql://h/db?useSSL=false"),
        ("jdbc:sqlserver://h;user=sa;password=fixture-pw;db=x", "jdbc:sqlserver://h;user=sa;db=x"),
    ],
)
def test_secret_query_parameters_are_dropped(raw: str, kept: str):
    row = secure_row(_row("app.url", raw))
    assert (row.raw, row.literal, row.scrubbed) == (kept, kept, True)
    assert "fixture-pw" not in row.model_dump_json()


@pytest.mark.parametrize(
    "raw, kept",
    [
        # Every URL in a value is scrubbed, not only the first.
        ("mysql://h1/db?ssl=1,mysql://u:fixpw@h2/db", "mysql://h1/db?ssl=1,mysql://h2/db"),
        ("http://h:8080/cb?next=https://u:fixpw@h2/", "http://h:8080/cb?next=https://h2/"),
        # A password may hold `;`, `?` or `#`; userinfo runs to the last `@`.
        ("postgres://u:p;fixpw@h/db", "postgres://h/db"),
        ("postgres://u:p?fixpw@h/db", "postgres://h/db"),
        ("postgres://u:p#fixpw@h/db", "postgres://h/db"),
        # An `@` after a path is not userinfo; the host is never dropped.
        ("http://h/x?email=a:b@c", "http://h/x?email=a:b@c"),
        # Fix round 4 (A): a secret parameter AFTER an embedded URL is still dropped.
        ("http://h/cb?next=https://h2/&password=fixpw", "http://h/cb?next=https://h2/"),
        (
            "https://a/x?redirect_uri=https://app/cb&client_secret=fixpw",
            "https://a/x?redirect_uri=https://app/cb",
        ),
        # (D) a bracketed IPv6 host is never read as userinfo, with or without one.
        ("http://[::1]:8080/path@x", "http://[::1]:8080/path@x"),
        ("http://u:fixpw@[::1]:8080/path@x", "http://[::1]:8080/path@x"),
        ("http://u@[::1]:80/p@x", "http://[::1]:80/p@x"),
        # (E) a dropped parameter closing a hole keeps the hole's brace.
        ("${A:http://h?pwd=fixpw}&ssl=1", "${A:http://h}&ssl=1"),
        ("file:///srv/cfg?token=fixpw", "file:///srv/cfg"),
        # Fix round 5: `#` is not a terminator (H), and
        # whitespace around `=` / after the separator is allowed (I).
        ("mysql://h/db?password=a#fixpw&ssl=1", "mysql://h/db?ssl=1"),
        ("jdbc:sqlserver://h;password = fixpw;db=x", "jdbc:sqlserver://h;db=x"),
        ("jdbc:sqlserver://h; password=fixpw;db=x", "jdbc:sqlserver://h;db=x"),
        ("jdbc:sqlserver://h;password =fixpw;db=x", "jdbc:sqlserver://h;db=x"),
        ("${X:http://h?pwd=fixpw}", "${X:http://h}"),
        # Fix round 7 (O): whitespace before a separator ends a value cleanly.
        ("jdbc:sqlserver://h;password=fixpw  ;db=x", "jdbc:sqlserver://h;db=x"),
        # A pair inside a kept parameter's value is a pair too.
        ("http://h?next=http://x/?token=fixpw&ok=1", "http://h?next=http://x/?ok=1"),
    ],
)
def test_every_url_and_every_userinfo_shape(raw: str, kept: str):
    row = secure_row(_row("app.url", raw))
    assert (row.raw, row.scrubbed) == (kept, kept != raw)
    assert "fixpw" not in row.model_dump_json()


def test_a_dropped_parameter_keeps_the_holes_closing_brace():
    row = secure_row(_row("app.url", "${X:mysql://h/db?ssl=1&pwd=fixture-pw}"))
    assert row.raw == "${X:mysql://h/db?ssl=1}"
    assert row.fallbacks == {"X": "mysql://h/db?ssl=1"}
    alone = secure_row(_row("app.url", "${X:mysql://h/db?pwd=fixture-pw}"))
    assert alone.raw == "${X:mysql://h/db}"


def test_known_limit_a_digit_password_before_a_slash_reads_as_a_port():
    # Recorded in the secrets module: `admin:1234/...@h` is the shape of
    # `host:port/path@...`, which is kept so a host is never dropped.
    row = secure_row(_row("app.url", "postgres://admin:1234/fixpw@h/db"))
    assert row.raw == "postgres://admin:1234/fixpw@h/db"


def test_a_fallback_behind_a_dropped_parameter_goes_with_it():
    row = secure_row(_row("app.url", "mysql://h/db?pwd=${DBP:fixture-pw}&ssl=1"))
    assert row.raw == "mysql://h/db?ssl=1" and row.fallbacks == {}


@pytest.mark.parametrize(
    "raw",
    [
        # Fix round 5 (G): the strict reading found userinfo and the second look a
        # later `@` past it - believing either stores a secret or invents a host.
        "http://u:fixpw@h/x?mail=a@c",
        "https://u:fixpw@api.internal/users/@me",
        "https://u:fixpw@registry.internal/@scope%2fpkg",
        "https://u:fixpw@api/alice@corp.com",
        "http://u:fixpw@h:8080/x@c.example",
        # Fix round 6 (K, M): a value's end that cannot be placed with confidence.
        "jdbc:sqlserver://h;password={ab}fixpw;db=x",
        "jdbc:sqlserver://h;password={a{b}fixpw}",
        'http://h/x?password="ab"fixpw&x=1',
        'http://h/x?password=ab"fixpw&x=1',
        "http://h/x?password=ab)fixpw",
        "http://h/x?password=ab}fixpw",
        "jdbc:sqlserver://h;password=ab fixpw;",
        # Fix round 7 (N): a wrapped value is denied unparsed - JDBC's brace escape too.
        "jdbc:sqlserver://h;user=sa;password={fixpw};db=x",
        "jdbc:sqlserver://h;password={ab}};fixpw};db=x",
        "jdbc:sqlserver://h;password={ab}}&fixpw}",
        "jdbc:sqlserver://h;password={ab}} fixpw}",
        'http://h/x?password="fixpw"&a=1',
        "http://h/x?password='fixpw'&a=1",
        "${URL:http://h?pwd={fixpw}}&ssl=1",
        # (O) any whitespace with more value after it; (P) a nested hole.
        "http://h/x?password=ab\tfixpw",
        "${A:${B:http://h?pwd=fixpw}}",
        # A secret-named parameter with an empty value.
        "http://h/x?token=&a=1",
    ],
)
def test_an_unscrubbable_value_denies_the_row(raw: str):
    row = secure_row(_row("app.url", raw))
    assert row.denied and (row.raw, row.literal) == (None, None)


def test_a_bare_user_is_userinfo_too():
    # Fix round 4: the whole userinfo goes. A bare user is often a token
    # (`https://<token>@git.example/org/repo`); losing `git@` costs nothing.
    row = secure_row(_row("git.remote", "ssh://git@github.example/org/repo"))
    assert row.scrubbed and row.raw == "ssh://github.example/org/repo"


# --- holes ------------------------------------------------------------------------


def test_spring_holes_carry_a_colon_fallback():
    assert scan_holes(
        "jdbc:mysql://${ORDER_MYSQL_HOST:10.176.122.1}:${ORDER_MYSQL_PORT:3306}/${DB:ts}?x=1",
        style="spring",
    ) == (
        ["ORDER_MYSQL_HOST", "ORDER_MYSQL_PORT", "DB"],
        {"ORDER_MYSQL_HOST": "10.176.122.1", "ORDER_MYSQL_PORT": "3306", "DB": "ts"},
    )


def test_shell_holes_carry_a_colon_dash_fallback_and_take_the_bare_form():
    assert scan_holes("${HOST:-localhost}:$PORT/${DB}", style="shell") == (
        ["HOST", "PORT", "DB"],
        {"HOST": "localhost"},
    )


def test_spring_does_not_expand_the_bare_shell_form():
    assert scan_holes("pa$word", style="spring") == ([], {})


def test_a_hocon_optional_substitution_names_its_variable():
    assert scan_holes("${?PORT}", style="braced") == (["PORT"], {})


def test_a_brace_pair_is_not_a_hole_in_configuration():
    # `{name}` is the AST resolver's rendering, not something a config format writes.
    assert scan_holes("/api/{id}", style="spring") == ([], {})


def test_holes_are_deduped_in_order():
    assert scan_holes("${A}${B}${A:x}", style="spring") == (["A", "B"], {"A": "x"})


# --- the walk ---------------------------------------------------------------------


class _Probe(ConfigurationReader):
    """A reader that records what it was handed; one row per file."""

    name: ClassVar[str] = "probe"
    seen: ClassVar[list[str]] = []

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        return rel_path.endswith(".probe")

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        type(self).seen.append(rel_path)
        return [self.row(key=data.decode().strip(), raw="v", file=rel_path, line=1)]


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.setitem(config_base._REGISTRY, "probe", _Probe)
    _Probe.seen = []
    return _Probe


def test_every_reader_is_registered_by_importing_the_tier():
    names = {cls.name for cls in registered_configuration_readers()}
    assert {
        "spring-yaml",
        "spring-properties",
        "hocon",
        "dotenv",
        "dockerfile",
        "compose",
        "helm-values",
        "k8s-manifest",
        "json-config",
        "toml-config",
        "python-settings",
        "php-config",
        "terraform-vars",
        "yaml-config",
    } <= names
    assert configuration.read_configuration is read_configuration


def test_the_walk_reuses_the_ingest_exclusion_and_sorts(tmp_path: Path, probe):
    (tmp_path / "b").mkdir()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "b" / "two.probe").write_text("k2")
    (tmp_path / "a.probe").write_text("k1")
    (tmp_path / "node_modules" / "x.probe").write_text("never")
    cfg = read_configuration(tmp_path, ["node_modules"], space_id="s@main", commit_sha="c")
    assert isinstance(cfg, SpaceConfiguration)
    assert probe.seen == ["a.probe", "b/two.probe"]
    assert [r.key for r in cfg.rows] == ["k1", "k2"]
    assert cfg.files_read == 2 and not cfg.files_capped
    assert (cfg.space_id, cfg.commit_sha) == ("s@main", "c")


def test_an_oversized_file_is_not_read(tmp_path: Path, probe, monkeypatch):
    monkeypatch.setattr(config_base, "MAX_FILE_BYTES", 8)
    (tmp_path / "big.probe").write_text("k" * 9)
    (tmp_path / "ok.probe").write_text("k")
    read_configuration(tmp_path, [], space_id="s", commit_sha="c")
    assert probe.seen == ["ok.probe"]


def test_an_oversized_file_is_recorded_by_path_and_counted(tmp_path: Path, probe, monkeypatch):
    """Skipped with a debug log only, a too-big file left no trace a stat could show."""
    monkeypatch.setattr(config_base, "MAX_FILE_BYTES", 8)
    (tmp_path / "big.probe").write_text("k" * 9)
    (tmp_path / "ok.probe").write_text("k")
    cfg = read_configuration(tmp_path, [], space_id="s", commit_sha="c")
    assert cfg.files_too_large == ["big.probe"]
    assert cfg.files_read == 1
    assert config_base.configuration_stats(cfg)["config_files_too_large"] == 1




def test_the_file_cap_is_recorded(tmp_path: Path, probe, monkeypatch):
    monkeypatch.setattr(config_base, "MAX_FILES_PER_SPACE", 2)
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.probe").write_text(name)
    cfg = read_configuration(tmp_path, [], space_id="s", commit_sha="c")
    assert cfg.files_read == 2 and cfg.files_capped


def test_the_walk_applies_the_secret_rule_to_every_reader(tmp_path: Path, probe):
    (tmp_path / "a.probe").write_text("API_TOKEN")
    (tmp_path / "b.probe").write_text("UNSEAL_ME")
    cfg = read_configuration(tmp_path, [], space_id="s", commit_sha="c", deny_extra=("UNSEAL",))
    assert [(r.key, r.denied, r.raw) for r in cfg.rows] == [
        ("API_TOKEN", True, None),
        ("UNSEAL_ME", True, None),
    ]
    assert cfg.secrets_denied == ["API_TOKEN", "UNSEAL_ME"]


def test_a_reader_that_raises_is_counted_not_fatal(tmp_path: Path, probe, monkeypatch):
    def boom(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        raise ValueError("not this format")

    monkeypatch.setattr(_Probe, "read", boom)
    (tmp_path / "a.probe").write_text("x")
    cfg = read_configuration(tmp_path, [], space_id="s", commit_sha="c")
    assert cfg.rows == [] and cfg.unparsed == {"probe": 1}


def test_a_finish_pass_that_raises_is_counted_not_fatal(tmp_path: Path, probe, monkeypatch):
    def boom(self, rows: list[ConfigRow]) -> list[ConfigRow]:
        raise RuntimeError("a bug in a space-level pass")

    monkeypatch.setattr(_Probe, "finish", boom)
    (tmp_path / "a.probe").write_text("k")
    cfg = read_configuration(tmp_path, [], space_id="s", commit_sha="c")
    # The rows read so far survive; the failed pass is counted under its reader.
    assert [r.key for r in cfg.rows] == ["k"] and cfg.unparsed == {"probe": 1}


def test_a_non_utf8_file_is_counted_unparsed(tmp_path: Path, probe):
    (tmp_path / "a.probe").write_bytes(b"\xff\xfe\x00")
    cfg = read_configuration(tmp_path, [], space_id="s", commit_sha="c")
    assert cfg.rows == [] and cfg.unparsed == {"probe": 1}


# --- key material is a value rule --------------------------------------------------


@pytest.mark.parametrize("value", [
    "-----BEGIN PRIVATE KEY-----\nMIIE\n-----END PRIVATE KEY-----",
    "-----BEGIN RSA PRIVATE KEY-----",
    "x\n-----BEGIN CERTIFICATE-----\nMIIC\n",
])
def test_a_pem_armor_line_is_key_material(value: str):
    assert is_key_material(value)


@pytest.mark.parametrize("value", [None, "", "https://order-service:8080/x",
    "order-service", "BEGIN", "-----BEGIN-----", "begin private key"])
def test_anything_else_is_not_key_material(value: str | None):
    assert not is_key_material(value)


def test_a_row_holding_key_material_is_denied_whatever_its_key():
    for row in (
        _row("ssl.key", "-----BEGIN PRIVATE KEY-----\nMIIE\n-----END PRIVATE KEY-----"),
        _row("ssl.key", "${SSL:-----BEGIN EC PRIVATE KEY-----}"),
    ):
        secured = secure_row(row)
        assert secured.denied
        assert "BEGIN" not in secured.model_dump_json()


def test_credential_in_value_refuses_key_material():
    assert credential_in_value("-----BEGIN RSA PRIVATE KEY-----\nMIIE...")
    assert not credential_in_value("http://order-service:8080")
