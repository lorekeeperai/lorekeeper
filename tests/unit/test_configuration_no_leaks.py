"""No reader stores a secret - the regression surface for the whole tier.

One composite repository holds every shape that leaked, or nearly leaked, in the
four review rounds of U2: userinfo in ``raw``, in a fallback and in a literal;
secret query parameters after an embedded URL; JDBC ``;`` parameters; passwords
holding ``;``, ``?``, ``#``, ``@`` or ``/``; percent-encoding; an IPv6 host with an
``@`` in its path; ``file:///``; collections written as strings (HCL and JSON,
nested, list-valued, ``format(...)``-valued members); Kubernetes ``Secret``s plain,
under ``config/``, inside a ``kind: List`` with and without ``apiVersion``, in a
multi-document file, nested under another wrapper, in JSON, TOML and Helm values;
compose under ``config/``; a Dockerfile ``ENV`` object.

Each shape carries its own sentinel ``LEAK<nn>`` (two digits, so no sentinel is a
substring of another). The test is the serialized ``SpaceConfiguration``: what a
store would hold. It holds no sentinel, and the hosts a scrub must never drop are
still there. A new reader, or a new shape, is added to these tables.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.models.schema import SpaceConfiguration

#: ``(sentinel, file, text appended to that file, what the shape is)``.
SHAPES: list[tuple[str, str, str, str]] = [
    # --- URL values in a Spring file: raw, literal and fallback ---------------------
    (
        "LEAK01",
        "src/main/resources/application.yml",
        "u01: 'mysql://u:LEAK01@db.internal:3306/x'\n",
        "userinfo in raw and literal",
    ),
    (
        "LEAK02",
        "src/main/resources/application.yml",
        "u02: '${DB_URL:postgres://u:LEAK02@db.internal/db}'\n",
        "userinfo in a fallback",
    ),
    (
        "LEAK03",
        "src/main/resources/application.yml",
        "u03: 'http://h/cb?next=https://h2/&password=LEAK03'\n",
        "secret parameter after an embedded URL",
    ),
    (
        "LEAK04",
        "src/main/resources/application.yml",
        "u04: 'https://auth.internal/x?redirect_uri=https://app/cb&client_secret=LEAK04'\n",
        "client_secret after a redirect_uri",
    ),
    (
        "LEAK05",
        "src/main/resources/application.yml",
        "u05: 'jdbc:sqlserver://db.internal;user=sa;password=LEAK05;db=x'\n",
        "JDBC ; parameter",
    ),
    (
        "LEAK06",
        "src/main/resources/application.yml",
        "u06: 'postgres://u:p;LEAK06@db.internal/db'\n",
        "password holding ;",
    ),
    (
        "LEAK07",
        "src/main/resources/application.yml",
        "u07: 'postgres://u:p?LEAK07@db.internal/db'\n",
        "password holding ?",
    ),
    (
        "LEAK08",
        "src/main/resources/application.yml",
        "u08: 'postgres://u:p#LEAK08@db.internal/db'\n",
        "password holding #",
    ),
    (
        "LEAK09",
        "src/main/resources/application.yml",
        "u09: 'postgres://u:p@LEAK09/w@db.internal:5432/x'\n",
        "password holding @ and /",
    ),
    (
        "LEAK10",
        "src/main/resources/application.yml",
        "u10: 'postgres://u:pw/LEAK10@db.internal/db'\n",
        "password holding /",
    ),
    (
        "LEAK11",
        "src/main/resources/application.yml",
        "u11: 'postgres://u:LEAK11%40x@db.internal/db'\n",
        "percent-encoded @ in a password",
    ),
    (
        "LEAK12",
        "src/main/resources/application.yml",
        "u12: 'http://u:LEAK12@[::1]:8080/path@x'\n",
        "userinfo before an IPv6 host",
    ),
    (
        "LEAK13",
        "src/main/resources/application.yml",
        "u13: 'file:///srv/cfg?token=LEAK13'\n",
        "file:/// with a secret parameter",
    ),
    (
        "LEAK14",
        "src/main/resources/application.yml",
        "u14: '${A:http://db.internal?pwd=LEAK14}&ssl=1'\n",
        "dropped parameter closing a hole",
    ),
    (
        "LEAK15",
        "src/main/resources/application.yml",
        "u15: 'mysql://db.internal/db?ssl=1&pwd=LEAK15&x=2'\n",
        "a middle parameter",
    ),
    (
        "LEAK16",
        "src/main/resources/application.yml",
        "u16: 'mysql://h1/db?ssl=1,mysql://u:LEAK16@h2/db'\n",
        "a second URL in a list",
    ),
    (
        "LEAK17",
        "src/main/resources/application.yml",
        "u17: 'https://LEAK17@git.internal/org/repo'\n",
        "a token written as the user",
    ),
    (
        "LEAK18",
        "src/main/resources/application.yml",
        "u18: 'mysql://db.internal/db?pwd=${DBP:LEAK18}&ssl=1'\n",
        "a fallback inside a dropped parameter",
    ),
    (
        "LEAK41",
        "src/main/resources/application.yml",
        "u41: 'http://h?next=http://x/?token=LEAK41&ok=1'\n",
        "a pair inside a kept value",
    ),
    # --- fix round 5 (F-I) -------------------------------------------------------
    (
        "LEAK42",
        "src/main/resources/application.yml",
        "u42: 'jdbc:sqlserver://db.internal;user=sa;password={LEAK42};db=x'\n",
        "JDBC brace-escaped value",
    ),
    (
        "LEAK43",
        "src/main/resources/application.yml",
        "u43: 'jdbc:sqlserver://db.internal;user=sa;password={LEAK43;LEAK43b}'\n",
        "JDBC braces holding ;, unclosed by a later pair",
    ),
    (
        "LEAK44",
        "src/main/resources/application.yml",
        "u44: 'http://h/x?password=\"LEAK44\"&a=1'\n",
        "double-quoted parameter value",
    ),
    (
        "LEAK45",
        "src/main/resources/application.properties",
        "app.q45=http://h/x?password='LEAK45'&a=1\n",
        "single-quoted parameter value",
    ),
    (
        "LEAK46",
        "src/main/resources/application.yml",
        "u46: 'http://u:LEAK46@h/x?mail=a@c'\n",
        "strict and loose disagree: mail@ in a query",
    ),
    (
        "LEAK47",
        "src/main/resources/application.yml",
        "u47: 'https://u:LEAK47@api.internal/users/@me'\n",
        "strict and loose disagree: @ in a path",
    ),
    (
        "LEAK48",
        "src/main/resources/application.yml",
        "u48: 'https://u:LEAK48@registry.internal/@scope%2fpkg'\n",
        "npm scoped package URL",
    ),
    (
        "LEAK49",
        "src/main/resources/application.yml",
        "u49: 'mysql://db.internal/db?password=a#LEAK49&ssl=1'\n",
        "# inside a parameter password",
    ),
    (
        "LEAK50",
        "src/main/resources/application.yml",
        "u50: 'jdbc:sqlserver://db.internal;password = LEAK50;db=x'\n",
        "spaces around =",
    ),
    (
        "LEAK51",
        "src/main/resources/application.yml",
        "u51: 'jdbc:sqlserver://db.internal; password=LEAK51;db=x'\n",
        "space after the separator",
    ),
    (
        "LEAK52",
        "src/main/resources/application.yml",
        "u52: 'jdbc:sqlserver://db.internal;password =LEAK52;db=x'\n",
        "space before =",
    ),
    (
        "LEAK53",
        "src/main/resources/application.yml",
        "u53: 'jdbc:sqlserver://db.internal;password={LEAK53'\n",
        "JDBC brace never closed",
    ),
    (
        "LEAK54",
        "src/main/resources/application.yml",
        "u54: 'http://h/x?token=\"LEAK54'\n",
        "quote never closed",
    ),
    # --- fix round 6 (J-M) -------------------------------------------------------
    (
        "LEAK55",
        "src/main/resources/application.yml",
        "u55b: 'https://u:LEAK55@api/alice@corp.com'\n",
        "an e-mail address as a path segment",
    ),
    (
        "LEAK56",
        "src/main/resources/application.yml",
        "u56: 'http://u:LEAK56@h:8080/x@c.example'\n",
        "path @ after a host with a port",
    ),
    (
        "LEAK57",
        "src/main/resources/application.yml",
        "u57: 'jdbc:sqlserver://db.internal;password={ab}LEAK57;db=x'\n",
        "text after a brace close",
    ),
    (
        "LEAK58",
        "src/main/resources/application.yml",
        "u58: 'jdbc:sqlserver://db.internal;password={a{b}LEAK58}'\n",
        "nested braces",
    ),
    (
        "LEAK59",
        "src/main/resources/application.yml",
        "u59: 'http://h/x?password=\"ab\"LEAK59&x=1'\n",
        "text after a quote close",
    ),
    (
        "LEAK60",
        "src/main/resources/application.yml",
        "u60: '${URL:http://h?pwd={LEAK60}}&ssl=1'\n",
        "a braced value closing a hole",
    ),
    (
        "LEAK61",
        "src/main/resources/application.yml",
        "u61: 'http://h/x?password=ab\"LEAK61&x=1'\n",
        "a quote inside an unwrapped value",
    ),
    (
        "LEAK62",
        "src/main/resources/application.yml",
        "u62: 'http://h/x?password=ab)LEAK62'\n",
        "a ) inside an unwrapped value",
    ),
    (
        "LEAK63",
        "src/main/resources/application.yml",
        "u63: 'http://h/x?password=ab}LEAK63'\n",
        "a } inside an unwrapped value",
    ),
    (
        "LEAK64",
        "src/main/resources/application.yml",
        "u64: 'jdbc:sqlserver://db.internal;password=ab LEAK64;'\n",
        "a space inside an unwrapped value",
    ),
    (
        "LEAK65",
        "src/main/resources/application.yml",
        "u65: '${X:http://h?pwd=LEAK65}'\n",
        "a value ended by its hole's brace",
    ),
    # --- fix round 7 (N-P) -------------------------------------------------------
    (
        "LEAK66",
        "src/main/resources/application.yml",
        "u66: 'jdbc:sqlserver://db.internal;password={ab}};LEAK66};db=x'\n",
        "}} before ; is not a close",
    ),
    (
        "LEAK67",
        "src/main/resources/application.yml",
        "u67: 'jdbc:sqlserver://db.internal;password={ab}}&LEAK67}'\n",
        "}} before & is not a close",
    ),
    (
        "LEAK68",
        "src/main/resources/application.yml",
        "u68: 'jdbc:sqlserver://db.internal;password={ab}} LEAK68}'\n",
        "}} before a space is not a close",
    ),
    (
        "LEAK69",
        "src/main/resources/application.yml",
        'u69: "http://h/x?password=ab\\tLEAK69"\n',
        "a tab inside an unwrapped value",
    ),
    (
        "LEAK70",
        "src/main/resources/application.yml",
        "u70: '${A:${B:http://h?pwd=LEAK70}}'\n",
        "a value inside a nested hole (over-denied)",
    ),
    (
        "LEAK71",
        "src/main/resources/application.yml",
        "u71: 'jdbc:sqlserver://db.internal;password=LEAK71  ;db=x'\n",
        "trailing spaces before a separator",
    ),
    # --- other readers' URL values ------------------------------------------------
    (
        "LEAK19",
        "src/main/resources/application.properties",
        "app.url=jdbc:mysql://db.internal/db?user=root&password=LEAK19\n",
        "properties query parameter",
    ),
    (
        "LEAK20",
        "settings.py",
        'import os\nDATABASE_URL = os.getenv("DATABASE_URL", "postgres://u:LEAK20@db.internal/db")\n',
        "python fallback URL",
    ),
    (
        "LEAK21",
        "settings.py",
        'CACHE = "redis://:LEAK21@cache.internal:6379/0"\n',
        "python literal, empty user",
    ),
    (
        "LEAK22",
        "application.conf",
        'db.url = "postgres://u:LEAK22@db.internal/db"\n',
        "HOCON userinfo",
    ),
    ("LEAK23", ".env", "REDIS=redis://u:LEAK23@cache.internal:6379\n", "dotenv userinfo"),
    (
        "LEAK90",
        ".env",
        (
            'SSL_KEY="-----BEGIN PRIVATE ' 'KEY-----\nMIIEvLEAK90QIBADANBgkqhkiG9w0BAQEFAASC\n'
            '-----END PRIVATE KEY-----"\n'
        ),
        "multi-line PEM under a non-secret name",
    ),
    # --- collections written as strings -------------------------------------------
    (
        "LEAK24",
        ".env",
        'TF_VAR_db={password = "LEAK24", host = "db.internal"}\n',
        "TF_VAR HCL object",
    ),
    ("LEAK25", ".env", 'TF_VAR_creds={"api_token":"LEAK25","region":"eu"}\n', "TF_VAR JSON object"),
    (
        "LEAK26",
        ".env",
        'TF_VAR_nested={host = var.h, db = {password = "LEAK26"}}\n',
        "nested secret member, non-literal",
    ),
    (
        "LEAK27",
        ".env",
        'TF_VAR_fmt={host = var.h, password = format("%s", "LEAK27")}\n',
        "format(...) member",
    ),
    (
        "LEAK28",
        ".env",
        'TF_VAR_list={host = var.h, password = ["LEAK28", "LEAK28b"]}\n',
        "list-valued member",
    ),
    (
        "LEAK29",
        "Dockerfile",
        'ENV CFG="{host = var.h, password = \\"LEAK29\\"}"\n',
        "Dockerfile ENV object",
    ),
    (
        "LEAK30",
        "variables.tf",
        (
            'variable "db" {\n  default = { password = "LEAK30", host = "db.internal",'
            ' replicas = [{ token = "LEAK30b" }] }\n}\n'
        ),
        "Terraform literal collection",
    ),
    # --- Kubernetes Secrets, wherever they are written ----------------------------
    (
        "LEAK31",
        "deploy/secret.yaml",
        "apiVersion: v1\nkind: Secret\nmetadata:\n  name: db\nstringData:\n  dsn: LEAK31\n",
        "a plain Secret manifest",
    ),
    (
        "LEAK32",
        "config/secret.yaml",
        "apiVersion: v1\nkind: Secret\nmetadata:\n  name: db\ndata:\n  dsn: LEAK32\n",
        "a Secret under config/",
    ),
    (
        "LEAK33",
        "config/list.json",
        (
            '{"apiVersion": "v1", "kind": "List", "items": [{"apiVersion": "v1", "kind": "Secret",'
            ' "metadata": {"name": "db"}, "stringData": {"dsn": "LEAK33"}}]}\n'
        ),
        "kubectl get -o json: a Secret in a List",
    ),
    (
        "LEAK34",
        "config/list.yaml",
        (
            "kind: List\nitems:\n- kind: Secret\n  metadata:\n    name: db\n"
            "  stringData:\n    dsn: LEAK34\n"
        ),
        "a YAML List without apiVersion",
    ),
    (
        "LEAK35",
        "config/list-v1.yaml",
        (
            "apiVersion: v1\nkind: List\nitems:\n- apiVersion: v1\n  kind: Secret\n"
            "  metadata:\n    name: db\n  stringData:\n    dsn: LEAK35\n"
        ),
        "a YAML List with apiVersion",
    ),
    (
        "LEAK36",
        "deploy/multi.yaml",
        (
            "apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: cm\ndata:\n  DB_HOST: db.internal\n"
            "---\napiVersion: v1\nkind: Secret\nmetadata:\n  name: db\nstringData:\n  dsn: LEAK36\n"
        ),
        "a Secret in a multi-document file",
    ),
    (
        "LEAK37",
        "config/app.toml",
        'name = "app"\n[wrapper]\nkind = "Secret"\n[wrapper.binaryData]\nblob = "LEAK37"\n',
        "a Secret nested under another table, in TOML",
    ),
    (
        "LEAK38",
        "config/plain.toml",
        'apiVersion = "v1"\nkind = "Secret"\n[stringData]\ndsn = "LEAK38"\n',
        "a TOML Secret",
    ),
    (
        "LEAK39",
        "chart/values.yaml",
        (
            "extraObjects:\n- kind: Secret\n  metadata:\n    name: db\n  stringData:\n"
            "    dsn: LEAK39\n"
        ),
        "a Secret inside Helm values",
    ),
    # --- compose ------------------------------------------------------------------
    (
        "LEAK40",
        "config/docker-compose.yml",
        (
            "services:\n  app:\n    environment:\n      DB_URL: mysql://u:LEAK40@db.internal/x\n"
            "      DB_PASSWORD: LEAK40b\n"
        ),
        "compose under config/",
    ),
    # --- datasource shapes, through the readers AND the DatabaseUse fold ---
    (
        "LEAK72",
        "src/main/resources/application.yml",
        (
            "spring:\n  datasource:\n    url: 'jdbc:mysql://root:LEAK72@db.internal:3306/orders'\n"
            "    username: u9_spring_user\n    password: LEAK72p\n"
        ),
        "Spring datasource URL with userinfo; username / password rows beside it",
    ),
    (
        "LEAK73",
        "app/settings.py",
        (
            "DATABASES = {'default': {'ENGINE': 'django.db.backends.postgresql',"
            " 'HOST': 'pg.internal', 'USER': 'u9_django_user', 'PASSWORD': 'LEAK73'}}\n"
        ),
        "Django DATABASES user and password",
    ),
    (
        "LEAK74",
        "config/database.php",
        (
            "<?php\nreturn ['connections' => ['mysql' => ['driver' => 'mysql',"
            " 'host' => 'my.internal', 'username' => 'u9_laravel_user', 'password' => 'LEAK74']]];\n"
        ),
        "Laravel connection username and password",
    ),
    (
        "LEAK75",
        "svc/.env",
        "DATABASE_URL=postgres://app:LEAK75@pg.internal:5432/shop\n",
        "Node DATABASE_URL with userinfo",
    ),
    (
        "LEAK76",
        "prisma/schema.prisma",
        'datasource db {\n  provider = "mysql"\n  url = "mysql://root:LEAK76@my.internal/shop"\n}\n',
        "Prisma literal url with userinfo",
    ),
    (
        "LEAK77",
        "src/main/resources/application.conf",
        'db {\n  url = "jdbc:postgresql://pg.internal/kt?user=u&password=LEAK77"\n}\n',
        "HOCON JDBC URL with a password parameter",
    ),
]

#: ``(key, file, raw)`` a scrub must leave exactly so: the hosts are never dropped.
SURVIVORS: list[tuple[str, str, str]] = [
    ("u01", "src/main/resources/application.yml", "mysql://db.internal:3306/x"),
    ("u03", "src/main/resources/application.yml", "http://h/cb?next=https://h2/"),
    (
        "u04",
        "src/main/resources/application.yml",
        "https://auth.internal/x?redirect_uri=https://app/cb",
    ),
    ("u05", "src/main/resources/application.yml", "jdbc:sqlserver://db.internal;user=sa;db=x"),
    ("u12", "src/main/resources/application.yml", "http://[::1]:8080/path@x"),
    ("ipv6", "src/main/resources/application.yml", "http://[::1]:8080/path@x"),
    ("u13", "src/main/resources/application.yml", "file:///srv/cfg"),
    ("u14", "src/main/resources/application.yml", "${A:http://db.internal}&ssl=1"),
    ("u15", "src/main/resources/application.yml", "mysql://db.internal/db?ssl=1&x=2"),
    ("u16", "src/main/resources/application.yml", "mysql://h1/db?ssl=1,mysql://h2/db"),
    ("u17", "src/main/resources/application.yml", "https://git.internal/org/repo"),
    ("u18", "src/main/resources/application.yml", "mysql://db.internal/db?ssl=1"),
    ("env.DB_HOST", "deploy/multi.yaml", "db.internal"),
    ("u49", "src/main/resources/application.yml", "mysql://db.internal/db?ssl=1"),
    ("u50", "src/main/resources/application.yml", "jdbc:sqlserver://db.internal;db=x"),
    ("u51", "src/main/resources/application.yml", "jdbc:sqlserver://db.internal;db=x"),
    ("u52", "src/main/resources/application.yml", "jdbc:sqlserver://db.internal;db=x"),
    ("u65", "src/main/resources/application.yml", "${X:http://h}"),
    ("v1", "src/main/resources/application.yml", "http://h/x@c.example"),
    ("v2", "src/main/resources/application.yml", "https://h/users/@me"),
    ("v3", "src/main/resources/application.yml", "https://h/x?mail=a@c"),
    ("u71", "src/main/resources/application.yml", "jdbc:sqlserver://db.internal;db=x"),
]

#: Shapes that must not leak AND must not be mangled - no sentinel, kept verbatim.
_EXTRA = {
    "src/main/resources/application.yml": (
        "ipv6: 'http://[::1]:8080/path@x'\n"
        # An empty secret-named parameter (fix round 5): denied, see DENIED.
        "u55: 'http://h/x?token=&a=1'\n"
        # Plain path / query `@`s with no credentialed authority survive (round 6).
        "v1: 'http://u@h/x@c.example'\n"
        "v2: 'https://h/users/@me'\n"
        "v3: 'https://h/x?mail=a@c'\n"
    ),
    "chart/Chart.yaml": "apiVersion: v2\nname: chart\nversion: 0.1.0\n",
}


@pytest.fixture(scope="module")
def configuration(tmp_path_factory: pytest.TempPathFactory) -> SpaceConfiguration:
    root: Path = tmp_path_factory.mktemp("estate")
    files: dict[str, str] = {}
    for _, rel, text, _ in SHAPES:
        files[rel] = files.get(rel, "") + text
    for rel, text in _EXTRA.items():
        files[rel] = files.get(rel, "") + text
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return read_configuration(root, [], space_id="estate@main", commit_sha="c")


def test_the_table_covers_at_least_25_shapes():
    assert len(SHAPES) >= 25
    assert len({sentinel for sentinel, *_ in SHAPES}) == len(SHAPES)


@pytest.mark.parametrize(
    "sentinel, file, what", [(s, f, w) for s, f, _, w in SHAPES], ids=[s for s, *_ in SHAPES]
)
def test_no_shape_stores_its_sentinel(
    configuration: SpaceConfiguration, sentinel: str, file: str, what: str
):
    # Every reader read its file: a shape that leaks nothing because nothing read it
    # proves nothing.
    assert any(row.file == file for row in configuration.rows), f"{file} was not read"
    assert sentinel not in configuration.model_dump_json(), what


def test_no_sentinel_anywhere(configuration: SpaceConfiguration):
    assert re.search(r"LEAK\d", configuration.model_dump_json()) is None


@pytest.mark.parametrize("key, file, raw", SURVIVORS, ids=[k for k, *_ in SURVIVORS])
def test_hosts_survive_the_scrub(configuration: SpaceConfiguration, key: str, file: str, raw: str):
    rows = [row for row in configuration.rows if row.key == key and row.file == file]
    assert [row.raw for row in rows] == [raw]


def test_secret_key_names_are_kept_as_evidence(configuration: SpaceConfiguration):
    names = set(configuration.secrets_denied)
    # A Secret's keys, wherever it is written, are recorded - denied, never valued.
    assert {"env.dsn", "items[0].stringData.dsn", "TF_VAR_nested"} <= names


#: ``(key, file)`` denied WHOLE because the scrub cannot clean the value with
#: confidence (fix round 5): the strict and the second-look userinfo readings
#: disagree (every disagreement, since round 6 - LEAK09's
#: `u:p@ss/w@db.internal` included), a secret-named parameter has an empty value,
#: or a value's end cannot be placed with confidence.
DENIED: list[tuple[str, str]] = [
    ("u46", "src/main/resources/application.yml"),
    ("u47", "src/main/resources/application.yml"),
    ("u48", "src/main/resources/application.yml"),
    ("u55", "src/main/resources/application.yml"),
    ("u09", "src/main/resources/application.yml"),
    ("u55b", "src/main/resources/application.yml"),
    ("u56", "src/main/resources/application.yml"),
    ("u57", "src/main/resources/application.yml"),
    ("u58", "src/main/resources/application.yml"),
    ("u59", "src/main/resources/application.yml"),
    ("u61", "src/main/resources/application.yml"),
    ("u62", "src/main/resources/application.yml"),
    ("u63", "src/main/resources/application.yml"),
    ("u64", "src/main/resources/application.yml"),
    # Fix round 7: a wrapped value is denied unparsed; a value must end cleanly.
    ("u42", "src/main/resources/application.yml"),
    ("u43", "src/main/resources/application.yml"),
    ("u44", "src/main/resources/application.yml"),
    ("app.q45", "src/main/resources/application.properties"),
    ("u53", "src/main/resources/application.yml"),
    ("u54", "src/main/resources/application.yml"),
    ("u60", "src/main/resources/application.yml"),
    ("u66", "src/main/resources/application.yml"),
    ("u67", "src/main/resources/application.yml"),
    ("u68", "src/main/resources/application.yml"),
    ("u69", "src/main/resources/application.yml"),
    ("u70", "src/main/resources/application.yml"),
]


@pytest.mark.parametrize("key, file", DENIED, ids=[k for k, _ in DENIED])
def test_an_unscrubbable_value_is_denied_whole(
    configuration: SpaceConfiguration, key: str, file: str
):
    rows = [row for row in configuration.rows if row.key == key and row.file == file]
    assert len(rows) == 1 and rows[0].denied
    assert (rows[0].raw, rows[0].literal) == (None, None)
    assert key in configuration.secrets_denied


# --- the DatabaseUse fold is a value path too ----------------------------------


def test_no_database_use_stores_a_sentinel_or_a_principal(configuration: SpaceConfiguration):
    """What the KB's `databases` would hold for this estate: no sentinel, no user."""
    from lorekeeper.ingestion.configuration.datasources import databases_from_configuration

    uses = databases_from_configuration(configuration.rows)
    dump = "".join(use.model_dump_json() for use in uses)
    # Each U9 shape declared its datasource - a fold that read nothing proves nothing.
    assert {"db.internal", "pg.internal", "my.internal"} <= {use.host for use in uses}
    assert re.search(r"LEAK\d", dump) is None
    # A username is no secret under D2, so the configuration may hold it; a
    # DatabaseUse never does.
    for principal in ("root", "app:", "u9_spring_user", "u9_django_user", "u9_laravel_user"):
        assert principal not in dump


def test_no_host_is_invented(configuration: SpaceConfiguration):
    dump = configuration.model_dump_json()
    for invented in ('://c"', '://me"', "://scope%2fpkg", "://corp.com", "://c.example"):
        assert invented not in dump


# --- the environment contracts' value paths -------------------------------------------
#
# The infra side stores values in four places - a row's ``literal``, an opaque row's
# ``expression``, a ``chain`` and a ``pattern`` - reached through env / env_from /
# key refs / dynamic env / Secret and ConfigMap data / Helm set / ECS / Lambda. Every
# path that can carry a value is a shape here, and the object checked is the
# serialized ``SpaceEnvContracts``, what a store would hold. A Secret's value under an
# innocent key is a shape too (R29, fix round 1): reached through ``env_from`` or a
# ``secret_key_ref``, it is a name and a chain, never a literal.

_ENV_SHAPES: list[tuple[str, str, str]] = [
    ("LEAKE01", "env", 'env {\n name = "DB_PASSWORD"\n value = "LEAKE01"\n}'),
    ("LEAKE02", "env", 'env {\n name = "DB_URL"\n value = "mysql://u:LEAKE02@db.internal/x"\n}'),
    (
        "LEAKE13",
        "env",
        (
            'dynamic "env" {\n for_each = { SECRET_X = "LEAKE13" }\n'
            " content {\n name = env.key\n value = env.value\n }\n}"
        ),
    ),
    (
        "LEAKE16",
        "env",
        (
            'dynamic "env" {\n for_each = merge(var.extra, { password = "LEAKE16" })\n'
            " content {\n name = env.key\n value = env.value\n }\n}"
        ),
    ),
    (
        "LEAKE15",
        "env",
        (
            'env {\n name = "INNOCENT"\n value_from {\n config_map_key_ref {\n'
            ' name = kubernetes_config_map.cm.metadata[0].name\n key = "DB_PASSWORD"\n }\n }\n}'
        ),
    ),
    (
        "LEAKE14",
        "env",
        "env_from {\n config_map_ref {\n name = kubernetes_config_map.cm.metadata[0].name\n }\n}",
    ),
    (
        "LEAKE24",
        "env",
        'env_from {\n secret_ref {\n name = kubernetes_secret.s["a"].metadata[0].name\n }\n}',
    ),
    (
        "LEAKE25",
        "env",
        (
            'env {\n name = "INNOCENT_REF"\n value_from {\n secret_key_ref {\n'
            ' name = kubernetes_secret.plain.metadata[0].name\n key = "PORT"\n }\n }\n}'
        ),
    ),
]

_ENV_TF = """
variable "extra" {
  type = map(string)
}

locals {
  creds = { for s in ["a"] : s => "LEAKE19" }
}

resource "kubernetes_secret" "s" {
  for_each = toset(["a"])
  data = {
    API_TOKEN                     = "LEAKE04"
    REGION                        = "LEAKE24"
    "${upper(each.key)}_PASSWORD" = local.creds[each.key]
  }
}

resource "kubernetes_secret" "plain" {
  data = {
    PORT = "LEAKE25"
  }
}

resource "kubernetes_config_map" "cm" {
  data = {
    CLIENT_SECRET = "LEAKE06"
    DSN           = "postgres://u:LEAKE07@db.internal/db"
    X_TOKEN       = "LEAKE14"
    DB_PASSWORD   = "LEAKE15"
  }
}

resource "kubernetes_config_map" "opaque" {
  data = merge(var.extra, { token = "LEAKE18" })
}

resource "helm_release" "h" {
  set_sensitive {
    name  = "x"
    value = "LEAKE08"
  }
  set {
    name  = "auth.rootPassword"
    value = "LEAKE09"
  }
  values = [yamlencode({ rootPassword = "LEAKE10" })]
}

resource "helm_release" "url" {
  values = [yamlencode({ url = "mysql://u:LEAKE21@h/x" })]
}

resource "aws_ecs_task_definition" "t" {
  container_definitions = jsonencode([{ name = "c", environment = [{ name = "API_KEY", value = "LEAKE11" }] }])
}

resource "aws_ecs_task_definition" "tpl" {
  container_definitions = templatefile("x.tpl", { db_password = "LEAKE17" })
}

resource "aws_lambda_function" "f" {
  environment {
    variables = { DB_PASSWORD = "LEAKE12" }
  }
}

resource "kubernetes_deployment" "d" {
  spec {
    template {
      spec {
        container {
          name = "c"
%s
        }
      }
    }
  }
}
"""

#: Sentinels written outside the container (the resources above).
_ENV_RESOURCE_SENTINELS = [
    "LEAKE04",
    "LEAKE06",
    "LEAKE07",
    "LEAKE08",
    "LEAKE09",
    "LEAKE10",
    "LEAKE11",
    "LEAKE12",
    "LEAKE17",
    "LEAKE18",
    "LEAKE19",
    "LEAKE21",
]


@pytest.fixture(scope="module")
def env_contracts(tmp_path_factory: pytest.TempPathFactory):
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    root: Path = tmp_path_factory.mktemp("infra")
    (root / "main.tf").write_text(_ENV_TF % "\n".join(text for _, _, text in _ENV_SHAPES))
    builder = KnowledgeBaseBuilder("infra@main", "file:///infra", "c")
    builder.process_repository(root, exclude_patterns=[])
    assert builder.env_contracts is not None
    return builder.env_contracts


def test_the_env_table_covers_every_sentinel_once():
    sentinels = [s for s, *_ in _ENV_SHAPES] + _ENV_RESOURCE_SENTINELS
    assert len(sentinels) == len(set(sentinels)) >= 18


def test_no_env_contract_stores_a_sentinel(env_contracts):
    dump = env_contracts.model_dump_json()
    # Every resource was read: a shape that leaks nothing because nothing read it
    # proves nothing.
    workloads = {row.workload_id.split("::", 1)[1] for row in env_contracts.rows}
    assert workloads >= {
        "kubernetes_secret.s",
        "kubernetes_config_map.cm",
        "kubernetes_config_map.opaque",
        "helm_release.h",
        "helm_release.url",
        "aws_ecs_task_definition.t",
        "aws_ecs_task_definition.tpl",
        "aws_lambda_function.f",
        "kubernetes_deployment.d",
    }
    assert re.search(r"LEAKE\d", dump) is None


def test_env_secret_names_are_kept_as_evidence(env_contracts):
    denied = {row.variable for row in env_contracts.rows if row.denied}
    assert {"DB_PASSWORD", "SECRET_X", "API_KEY", "A_PASSWORD", "set:x"} <= denied
    # The URL rows are denied whole, and their hosts are not kept elsewhere.
    assert {"DB_URL", "DSN"} <= denied
# --- the code-side DSN path ----------------------------------------------------
#
# A driver call's DSN is resolved from source, not read through a configuration
# row, so U2's scrub had never run on it: the parser's own userinfo cut stopped at
# the first `/`, `?` or `;` and stored a username and password fragments as host,
# port and database. `databases_from_code` now applies the same `scrub_text` before
# parsing. Each shape is a Python `create_engine(...)` literal, extracted by the
# real language tier.

#: ``(sentinel, DSN, the host that must survive or None when the DSN is denied whole)``.
CODE_SHAPES: list[tuple[str, str, str | None]] = [
    ("LEAK80", "mysql://root:pa/LEAK80@db.internal/app", "db.internal"),
    ("LEAK81", "mysql://root:pa?LEAK81@db.internal/app", "db.internal"),
    ("LEAK82", "mysql://root:pa;LEAK82@db.internal/app", "db.internal"),
    # U2's pinned shapes, now on the code path: `;`, `?`, `#`, an ambiguous `@`
    # (denied whole), `/`, and a percent-encoded `@`.
    ("LEAK83", "postgres://u:p;LEAK83@db.internal/db", "db.internal"),
    ("LEAK84", "postgres://u:p?LEAK84@db.internal/db", "db.internal"),
    ("LEAK85", "postgres://u:p#LEAK85@db.internal/db", "db.internal"),
    ("LEAK86", "postgres://u:p@LEAK86/w@db.internal:5432/x", None),
    ("LEAK87", "postgres://u:pw/LEAK87@db.internal/db", "db.internal"),
    ("LEAK88", "postgres://u:LEAK88%40x@db.internal/db", "db.internal"),
    ("LEAK89", "mysql:host=db.internal;dbname=app;password=LEAK89", "db.internal"),
]


@pytest.mark.parametrize("sentinel, dsn, host", CODE_SHAPES, ids=[s for s, *_ in CODE_SHAPES])
def test_no_code_side_dsn_stores_its_sentinel(sentinel: str, dsn: str, host: str | None):
    from lorekeeper.ingestion.configuration.datasources import databases_from_code
    from lorekeeper.ingestion.languages import get_extractor

    extractor = get_extractor("python")
    assert extractor is not None
    source = f"from sqlalchemy import create_engine\nengine = create_engine({dsn!r})\n"
    result = extractor.extract_all("app/db.py", "svc@main", source.encode())
    assert len(result.datasource_uses) == 1, "the call was not detected - nothing proven"

    uses = databases_from_code(result.datasource_uses)
    dump = "".join(use.model_dump_json() for use in uses)
    assert sentinel not in dump
    assert "root" not in dump and '"u"' not in dump
    if host is None:
        assert uses == []  # unscrubbable: denied whole, as U2 denies the row
    else:
        [use] = uses
        assert use.host == host
        assert use.evidence.endswith("credentials stripped")


def test_a_multi_line_pem_in_a_dotenv_is_denied_whole(configuration: SpaceConfiguration):
    rows = [row for row in configuration.rows if row.key == "SSL_KEY" and row.file == ".env"]
    assert len(rows) == 1 and rows[0].denied
    assert (rows[0].raw, rows[0].literal) == (None, None)
    dumped = configuration.model_dump_json()
    for fragment in ("MIIEv", "QIBADANBgkqhkiG9w0BAQEFAASC", "BEGIN PRIVATE KEY"):
        assert fragment not in dumped
