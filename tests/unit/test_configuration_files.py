"""Application config files by ecosystem - JSON, TOML, HOCON, Python, PHP.

Each is read by the parser its format already has (``tree-sitter-json``, ``tomllib``,
``tree-sitter-python``, ``tree-sitter-php``) except HOCON, which no dependency
parses: its reader is a deliberately small subset, and what it does not read it
counts rather than guesses at. In Python and PHP a hole is a call
(``os.getenv("X", "fb")``, ``env('X', 'fb')``), recognised by its shape in the tree.
"""

from __future__ import annotations

from pathlib import Path

from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.ingestion.configuration.code_settings import PythonSettingsReader
from lorekeeper.ingestion.configuration.files import JsonConfigReader, TomlConfigReader


def _tree(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _rows(root: Path):
    cfg = read_configuration(root, [], space_id="s@main", commit_sha="c")
    return cfg, {(r.key, r.file): r for r in cfg.rows}


# --- JSON ------------------------------------------------------------------------


def test_package_json_reads_name_and_config_only(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "package.json": (
                '{\n  "name": "ts-ticket-office-service",\n  "version": "0.0.0",\n'
                '  "config": {\n    "port": 16108,\n    "api": {"host": "ts-x"}\n  },\n'
                '  "dependencies": {"express": "~4"}\n}\n'
            ),
        },
    )
    _, rows = _rows(tmp_path)
    name = rows[("package.name", "package.json")]
    assert (name.literal, name.line, name.format) == ("ts-ticket-office-service", 2, "json-config")
    assert rows[("package.config.port", "package.json")].literal == "16108"
    assert rows[("package.config.api.host", "package.json")].line == 6
    assert not any(key.startswith("package.dependencies") for key, _ in rows)
    assert not any(key.startswith("package.version") for key, _ in rows)


def test_composer_json_reads_name_and_extra(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "composer.json": (
                '{"name": "acme/billing", "require": {"php": ">=8"},\n'
                ' "extra": {"laravel": {"providers": ["A\\\\B"]}}}\n'
            ),
        },
    )
    _, rows = _rows(tmp_path)
    assert rows[("composer.name", "composer.json")].literal == "acme/billing"
    assert rows[("composer.extra.laravel.providers[0]", "composer.json")].literal == "A\\B"
    assert not any(key.startswith("composer.require") for key, _ in rows)


def test_config_dir_json_flattens(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "config/default.json": (
                '{\n  "db": {"host": "${DB_HOST}", "secretKey": "fixture"},\n  "ports": [1, 2]\n}\n'
            ),
            "src/other.json": '{"a": 1}\n',
        },
    )
    cfg, rows = _rows(tmp_path)
    host = rows[("db.host", "config/default.json")]
    # JSON has no in-string hole syntax of its own; `${...}` written into one is a
    # template a loader expands, and it is read as one.
    assert host.placeholders == ["DB_HOST"] and host.literal is None
    assert rows[("ports[1]", "config/default.json")].literal == "2"
    assert rows[("db.secretKey", "config/default.json")].denied
    assert not any(file == "src/other.json" for _, file in rows)
    assert "fixture" not in cfg.model_dump_json()


def test_json_matcher():
    reader = JsonConfigReader()
    assert reader.matches("config/production.json", frozenset())
    assert reader.matches("svc/package.json", frozenset())
    assert not reader.matches("node_modules/x/package-lock.json", frozenset())


# --- TOML ------------------------------------------------------------------------


def test_pyproject_reads_project_name_and_tool_tables(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "pyproject.toml": (
                '[project]\nname = "billing"\nversion = "1.0"\n\n'
                '[tool.billing]\napi_url = "http://${API_HOST}/v1"\nretries = 3\n'
                'nested = { region = "eu" }\n\n[tool.billing.db]\nhost = "db"\n'
                'password = "fixture"\n'
            ),
        },
    )
    cfg, rows = _rows(tmp_path)
    name = rows[("project.name", "pyproject.toml")]
    assert (name.literal, name.line, name.format) == ("billing", 2, "toml-config")
    assert ("project.version", "pyproject.toml") not in rows
    assert rows[("tool.billing.api_url", "pyproject.toml")].placeholders == ["API_HOST"]
    assert rows[("tool.billing.retries", "pyproject.toml")].literal == "3"
    assert rows[("tool.billing.nested.region", "pyproject.toml")].line == 8
    assert rows[("tool.billing.db.host", "pyproject.toml")].line == 11
    assert rows[("tool.billing.db.password", "pyproject.toml")].denied
    assert "fixture" not in cfg.model_dump_json()


def test_config_dir_toml_flattens(tmp_path: Path):
    _tree(tmp_path, {"config/app.toml": '[server]\nhost = "10.0.0.1"\nflag = true\n'})
    _, rows = _rows(tmp_path)
    assert rows[("server.host", "config/app.toml")].literal == "10.0.0.1"
    assert rows[("server.flag", "config/app.toml")].literal == "true"


def test_toml_matcher():
    reader = TomlConfigReader()
    assert reader.matches("pyproject.toml", frozenset())
    assert not reader.matches("Cargo.toml", frozenset())


# --- HOCON -----------------------------------------------------------------------


def test_hocon_subset(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "src/main/resources/application.conf": (
                "// Ktor\n"
                'include "base.conf"\n'
                "ktor {\n"
                "  deployment {\n"
                "    port = 8080\n"
                "    port = ${?PORT}\n"
                "  }\n"
                '  application.id: "billing" # trailing\n'
                "}\n"
                'db.url = "jdbc:postgresql://"${DB_HOST}"/x"\n'
                "db.password = ${DB_PASSWORD}\n"
                "list = [a, b]\n"
                "weird <<< syntax\n"
            ),
        },
    )
    cfg, rows = _rows(tmp_path)
    ports = [r for r in cfg.rows if r.key == "ktor.deployment.port"]
    assert [(r.literal, r.placeholders, r.line) for r in ports] == [
        ("8080", [], 5),
        (None, ["PORT"], 6),
    ]
    # HOCON's fallback idiom: an earlier assignment of the key the `${?X}` overrides.
    assert ports[1].fallbacks == {"PORT": "8080"}
    assert rows[("ktor.application.id", "src/main/resources/application.conf")].literal == (
        "billing"
    )
    url = rows[("db.url", "src/main/resources/application.conf")]
    assert url.placeholders == ["DB_HOST"]
    password = rows[("db.password", "src/main/resources/application.conf")]
    assert password.denied and password.placeholders == ["DB_PASSWORD"]
    assert rows[("list", "src/main/resources/application.conf")].raw == "[a, b]"
    assert cfg.unparsed == {"hocon": 1}
    assert url.format == "hocon"


# --- Python ----------------------------------------------------------------------

SETTINGS_PY = """\
import os
import environ

env = environ.Env()

SERVICE_NAME = "billing"
DEBUG = os.environ.get("DEBUG", "false")
API_HOST = os.getenv("API_HOST", "localhost")
QUEUE = os.environ["QUEUE_URL"]
CACHE = env("CACHE_URL", default="redis://cache:6379")
SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "fixture")
COMPUTED = compute()
DATABASES = {
    "default": {
        "HOST": os.environ.get("DB_HOST", "db"),
        "NAME": "billing",
    }
}

def f():
    INSIDE = "not module level"
"""


def test_python_settings(tmp_path: Path):
    _tree(tmp_path, {"billing/settings.py": SETTINGS_PY})
    cfg, rows = _rows(tmp_path)
    f = "billing/settings.py"
    assert (rows[("SERVICE_NAME", f)].literal, rows[("SERVICE_NAME", f)].line) == ("billing", 6)
    host = rows[("API_HOST", f)]
    assert (host.placeholders, host.fallbacks, host.literal) == (
        ["API_HOST"],
        {"API_HOST": "localhost"},
        None,
    )
    assert rows[("QUEUE", f)].placeholders == ["QUEUE_URL"]
    assert rows[("QUEUE", f)].fallbacks == {}
    assert rows[("CACHE", f)].fallbacks == {"CACHE_URL": "redis://cache:6379"}
    assert rows[("SECRET_KEY", f)].denied
    assert rows[("DATABASES.default.HOST", f)].placeholders == ["DB_HOST"]
    assert rows[("DATABASES.default.NAME", f)].literal == "billing"
    assert ("COMPUTED", f) not in rows and ("INSIDE", f) not in rows
    assert rows[("API_HOST", f)].format == "python-settings"
    assert "fixture" not in cfg.model_dump_json()


def test_python_matcher():
    reader = PythonSettingsReader()
    tree = frozenset({"app/__init__.py", "app/config.py", "scripts/config.py"})
    assert reader.matches("app/config.py", tree)
    assert not reader.matches("scripts/config.py", tree)
    assert reader.matches("proj/settings/production.py", tree)
    assert reader.matches("settings.py", tree)


# --- PHP -------------------------------------------------------------------------

DATABASE_PHP = """\
<?php

return [
    'default' => env('DB_CONNECTION', 'mysql'),
    'connections' => [
        'mysql' => [
            'host' => env('DB_HOST', '127.0.0.1'),
            'database' => 'forge',
            'password' => env('DB_PASSWORD', 'fixture'),
            'port' => 3306,
        ],
    ],
    'computed' => base_path('x'),
];
"""


def test_php_config_arrays(tmp_path: Path):
    _tree(tmp_path, {"config/database.php": DATABASE_PHP})
    cfg, rows = _rows(tmp_path)
    f = "config/database.php"
    default = rows[("database.default", f)]
    assert (default.placeholders, default.fallbacks, default.line) == (
        ["DB_CONNECTION"],
        {"DB_CONNECTION": "mysql"},
        4,
    )
    assert rows[("database.connections.mysql.host", f)].fallbacks == {"DB_HOST": "127.0.0.1"}
    assert rows[("database.connections.mysql.database", f)].literal == "forge"
    assert rows[("database.connections.mysql.port", f)].literal == "3306"
    assert rows[("database.connections.mysql.password", f)].denied
    assert ("database.computed", f) not in rows
    assert rows[("database.default", f)].format == "php-config"
    assert "fixture" not in cfg.model_dump_json()


def test_python_url_fallback_is_scrubbed(tmp_path: Path):
    _tree(
        tmp_path,
        {"app/settings.py": 'DB = os.getenv("DATABASE_URL", "postgres://u:fixture-pw@h/db")\n'},
    )
    cfg, rows = _rows(tmp_path)
    db = rows[("DB", "app/settings.py")]
    assert db.placeholders == ["DATABASE_URL"] and db.scrubbed
    assert db.fallbacks == {"DATABASE_URL": "postgres://h/db"}
    assert "fixture-pw" not in cfg.model_dump_json()


def test_hocon_earlier_literal_fallback_is_scrubbed(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "application.conf": (
                'db.url = "postgres://u:fixture-pw@h/db"\ndb.url = ${?DATABASE_URL}\n'
            )
        },
    )
    cfg, _ = _rows(tmp_path)
    second = [r for r in cfg.rows if r.key == "db.url"][1]
    assert second.fallbacks == {"DATABASE_URL": "postgres://h/db"}
    assert "fixture-pw" not in cfg.model_dump_json()


def test_config_dir_yaml_flattens(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "config/settings.yaml": "db:\n  host: ${DB_HOST}\n  ports: [1, 2]\n  token: fixture\n",
            "config/extra.yml": "name: billing\n",
            "config/application.yml": "server:\n  port: 1\n",
            "src/other.yaml": "a: 1\n",
        },
    )
    cfg, rows = _rows(tmp_path)
    host = rows[("db.host", "config/settings.yaml")]
    assert (host.placeholders, host.line, host.format) == (["DB_HOST"], 2, "yaml-config")
    assert rows[("db.ports[1]", "config/settings.yaml")].literal == "2"
    assert rows[("db.token", "config/settings.yaml")].denied
    assert rows[("name", "config/extra.yml")].literal == "billing"
    # Spring owns config/application*.yml; it is not read twice.
    assert rows[("server.port", "config/application.yml")].format == "spring-yaml"
    assert not any(file == "src/other.yaml" for _, file in rows)
    assert "fixture" not in cfg.model_dump_json()


def test_a_secret_manifest_under_config_stores_names_only(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "config/secret.yaml": (
                "apiVersion: v1\nkind: Secret\nmetadata:\n  name: db\n"
                "data:\n  conn: Zml4dHVyZS1sZWFr\nstringData:\n  dsn: fixture-leak\n"
            ),
            "config/docker-compose.yml": (
                "services:\n  api:\n    environment:\n      - API_HOST=api.local\n"
            ),
            "config/stack.yaml": "services:\n  api:\n    environment:\n      HOST: h\n",
        },
    )
    cfg, _ = _rows(tmp_path)
    secret = [r for r in cfg.rows if r.file == "config/secret.yaml"]
    assert sorted(r.key for r in secret) == ["env.conn", "env.dsn"]
    assert all(r.denied and r.format == "k8s-manifest" for r in secret)
    assert "fixture-leak" not in cfg.model_dump_json()
    assert "Zml4dHVyZS1sZWFr" not in cfg.model_dump_json()
    compose = [r for r in cfg.rows if r.file == "config/docker-compose.yml"]
    assert [(r.key, r.format) for r in compose] == [("env.API_HOST", "compose")]
    # A compose-shaped document under any name belongs to the compose shape, not to
    # the flattener: no `services.api...` rows.
    assert not any(r.key.startswith("services.") for r in cfg.rows)


def test_a_secret_manifest_written_as_json_or_toml_is_denied(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "config/secret.json": (
                '{"apiVersion": "v1", "kind": "Secret", "metadata": {"name": "db"},'
                ' "stringData": {"dsn": "fixture-leak"}, "data": {"x": "Zml4"}}\n'
            ),
            "config/secret.toml": (
                'apiVersion = "v1"\nkind = "Secret"\n[stringData]\ndsn = "fixture-leak"\n'
            ),
        },
    )
    cfg, _ = _rows(tmp_path)
    payload = [r for r in cfg.rows if r.key.split(".")[0] in ("data", "stringData")]
    assert len(payload) == 3 and all(r.denied for r in payload)
    assert "fixture-leak" not in cfg.model_dump_json()
    assert any(r.key == "metadata.name" and r.literal == "db" for r in cfg.rows)


def test_the_secret_backstop_reads_the_tree_not_the_key():
    # Fix round 4: a Secret inside `kind: List` (what `kubectl get secret -o json`
    # writes), with or without apiVersion, or nested under any wrapper, has its
    # payload denied; the root's `kind` alone used to decide.
    from lorekeeper.ingestion.configuration.base import (in_secret_payload,
        secret_payload_paths,
    )

    document = {
        "kind": "List",
        "items": [{"kind": "Secret", "metadata": {"name": "db"}, "stringData": {"dsn": "x"}}],
        "wrapper": {"extra": [{"kind": "Secret", "binaryData": {"b": "x"}}]},
        "data": {"plain": "kept"},
    }
    paths = secret_payload_paths(document)
    assert paths == {"items[0].stringData", "wrapper.extra[0].binaryData"}
    assert in_secret_payload("items[0].stringData.dsn", paths)
    assert in_secret_payload("wrapper.extra[0].binaryData.b", paths)
    assert not in_secret_payload("items[0].metadata.name", paths)
    assert not in_secret_payload("data.plain", paths)
    assert not in_secret_payload("items[0].stringDataX", paths)
