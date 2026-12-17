"""A space's datasources, as a typed declaration - never a host from a default.

Three layers, each pinned here: the one DSN parser (``parse_dsn``), the
configuration-side interpretation over U2's rows (``databases_from_configuration``)
and the fold the builder puts on the knowledge base (``fold_databases``). The rule
every test leans on is the identity rule: a host is recorded only when the source
writes a hostname literally; an IP, a loopback name and a Spring ``${X:fallback}``
default are never hosts - the variable the host comes from is what is kept.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.ingestion.configuration.datasources import (ParsedDsn,
    databases_from_configuration,
    engine_of,
    fold_databases,
    parse_dsn,
)
from lorekeeper.models.schema import ConfigRow, DatabaseUse


def _row(key: str, raw: str | None, **kw) -> ConfigRow:
    """A row the way the readers build one: ``placeholders`` read off ``raw``."""
    from lorekeeper.ingestion.configuration.base import scan_holes

    style = kw.pop("style", "spring")
    names, fallbacks = scan_holes(raw or "", style=style)
    defaults = {
        "key": key,
        "raw": raw,
        "literal": None if names else raw,
        "placeholders": names,
        "fallbacks": fallbacks,
        "file": "src/main/resources/application.yml",
        "line": kw.pop("line", 1),
        "format": "spring-yaml",
    }
    defaults.update(kw)
    return ConfigRow(**defaults)


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def _uses(root: Path) -> list[DatabaseUse]:
    configuration = read_configuration(root, [], space_id="s@main", commit_sha="c")
    return databases_from_configuration(configuration.rows)


# --- the engine table ------------------------------------------------------------


@pytest.mark.parametrize(
    "text, engine",
    [
        ("mysql", "mysql"),
        ("com.mysql.cj.jdbc.Driver", "mysql"),
        ("org.mariadb.jdbc.Driver", "mariadb"),
        ("org.postgresql.Driver", "postgresql"),
        ("postgresql+psycopg2", "postgresql"),
        ("postgres", "postgresql"),
        ("pgsql", "postgresql"),
        ("django.db.backends.postgresql_psycopg2", "postgresql"),
        ("django.db.backends.sqlite3", "sqlite"),
        ("mongodb+srv", "mongodb"),
        ("djongo", "mongodb"),
        ("rediss", "redis"),
        ("oracle.jdbc.OracleDriver", "oracle"),
        ("oci", "oracle"),
        ("com.microsoft.sqlserver.jdbc.SQLServerDriver", "mssql"),
        ("sqlsrv", "mssql"),
        ("h2", None),
        ("", None),
    ],
)
def test_the_engine_is_read_off_a_scheme_a_driver_or_an_engine_name(text, engine):
    assert engine_of(text) == engine


# --- the DSN parser ----------------------------------------------------------------


def test_the_corpus_shape_names_three_variables_and_no_host():
    """ts-order-service, verbatim: every field a hole, every fallback ignored."""
    parsed = parse_dsn(
        "jdbc:mysql://${ORDER_MYSQL_HOST:10.176.122.1}:${ORDER_MYSQL_PORT:3306}"
        "/${ORDER_MYSQL_DATABASE:ts}?useSSL=false"
    )
    assert parsed == ParsedDsn(
        engine="mysql",
        host_var="ORDER_MYSQL_HOST",
        port_var="ORDER_MYSQL_PORT",
        database_var="ORDER_MYSQL_DATABASE",
    )


def test_a_hostname_fallback_is_no_more_a_host_than_an_ip_fallback():
    parsed = parse_dsn("jdbc:mysql://${FOOD_MYSQL_HOST:ts-food-mysql}:3306/${DB:ts-food-mysql}")
    assert parsed is not None
    assert (parsed.host, parsed.host_var, parsed.port) == (None, "FOOD_MYSQL_HOST", "3306")
    assert (parsed.database, parsed.database_var) == (None, "DB")


@pytest.mark.parametrize(
    "dsn, host",
    [
        ("postgresql://db.internal:5432/app", "db.internal"),
        ("postgresql://10.0.0.5:5432/app", None),
        ("postgresql://[::1]:5432/app", None),
        ("postgresql://localhost:5432/app", None),
        ("mysql://127.0.0.1/app", None),
    ],
)
def test_only_a_literal_hostname_is_a_host(dsn, host):
    parsed = parse_dsn(dsn)
    assert parsed is not None
    assert parsed.host == host
    assert parsed.database == "app"


def test_userinfo_is_discarded_and_said_so():
    parsed = parse_dsn("postgresql+psycopg2://admin:s3cr3t@db.internal:5432/app?sslmode=require")
    assert parsed == ParsedDsn(
        engine="postgresql",
        host="db.internal",
        port="5432",
        database="app",
        credentials_stripped=True,
    )
    assert "s3cr3t" not in repr(parsed) and "admin" not in repr(parsed)


def test_a_dsn_that_is_one_hole_names_its_variable_for_every_field():
    """`DATABASE_URL` holds host, port and database at once: each comes from it."""
    parsed = parse_dsn("${DATABASE_URL}", engine_hint="postgresql")
    assert parsed == ParsedDsn(
        engine="postgresql",
        host_var="DATABASE_URL",
        port_var="DATABASE_URL",
        database_var="DATABASE_URL",
    )


def test_the_resolvers_hole_shapes_name_their_variable_too():
    """U10 may render a config accessor as `${KEY}`; today's resolver writes `{name}`."""
    assert parse_dsn("mysql://{dbHost}:3306/{dbName}") == ParsedDsn(
        engine="mysql", host_var="dbHost", port="3306", database_var="dbName"
    )
    anonymous = parse_dsn("mysql://{expr}/orders")
    assert anonymous is not None
    assert (anonymous.host, anonymous.host_var, anonymous.database) == (None, None, "orders")


def test_a_partly_templated_host_is_neither_a_host_nor_a_variable():
    parsed = parse_dsn("jdbc:postgresql://ts-${ENV}-db:5432/orders")
    assert parsed is not None
    assert (parsed.host, parsed.host_var, parsed.database) == (None, None, "orders")


def test_a_host_list_names_no_single_host():
    parsed = parse_dsn("mongodb://m1.internal:27017,m2.internal:27017/orders?replicaSet=rs0")
    assert parsed == ParsedDsn(engine="mongodb", database="orders")


@pytest.mark.parametrize(
    "dsn, expected",
    [
        (
            "jdbc:sqlserver://sql.internal:1433;databaseName=orders;user=sa;password=x",
            ParsedDsn(
                engine="mssql",
                host="sql.internal",
                port="1433",
                database="orders",
                credentials_stripped=True,
            ),
        ),
        (
            "jdbc:oracle:thin:@//ora.internal:1521/ORCL",
            ParsedDsn(engine="oracle", host="ora.internal", port="1521", database="ORCL"),
        ),
        (
            "jdbc:oracle:thin:@ora.internal:1521:XE",
            ParsedDsn(engine="oracle", host="ora.internal", port="1521", database="XE"),
        ),
        (
            "mysql:host={$host};port=3306;dbname=shop",
            ParsedDsn(engine="mysql", host_var="host", port="3306", database="shop"),
        ),
        (
            "pgsql:host=pg.internal;dbname=shop;user=u;password=p",
            ParsedDsn(
                engine="postgresql",
                host="pg.internal",
                database="shop",
                credentials_stripped=True,
            ),
        ),
        (
            "host=pg.internal port=5432 dbname=orders password=p",
            ParsedDsn(
                engine="postgresql",
                host="pg.internal",
                port="5432",
                database="orders",
                credentials_stripped=True,
            ),
        ),
        (
            "r2dbc:postgresql://pg.internal:5432/orders",
            ParsedDsn(engine="postgresql", host="pg.internal", port="5432", database="orders"),
        ),
        ("sqlite:///var/db/app.db", ParsedDsn(engine="sqlite", database="var/db/app.db")),
        (
            "redis://:${REDIS_PASSWORD}@cache.internal:6379/0",
            ParsedDsn(
                engine="redis",
                host="cache.internal",
                port="6379",
                database="0",
                credentials_stripped=True,
            ),
        ),
    ],
)
def test_each_dsn_family_parses_into_fields(dsn, expected):
    assert parse_dsn(dsn, engine_hint="postgresql" if dsn.startswith("host=") else None) == expected


def test_a_fallback_holding_an_at_sign_never_yields_its_ip_as_a_host():
    """U2's scrub reads the `u@` inside `${H:u@10.0.0.1}` as userinfo (one rule, both
    sides), which leaves `10.0.0.1}`: not a hostname, so not a host. The hole is
    lost with the userinfo - conservative, and the same text a configuration row
    stores after `secure_row`."""
    for dsn in ("mysql://${H:u@10.0.0.1}:3306/db", "mysql://10.0.0.1}:3306/db"):
        parsed = parse_dsn(dsn)
        assert parsed is not None
        assert parsed.host is None
        assert "10.0.0.1" not in repr(parsed)


@pytest.mark.parametrize(
    "text, ok",
    [
        ("db.internal", True),
        ("ts-order-mysql", True),
        ("db.internal}", False),
        ("10.0.0.1}", False),
        ("999.1.1.1", False),
        ("db internal", False),
        ("-db", False),
        ("", False),
    ],
)
def test_a_host_must_be_shaped_like_a_hostname(text, ok):
    from lorekeeper.ingestion.configuration.datasources import is_host_literal

    assert is_host_literal(text) is ok


def test_text_that_is_no_dsn_parses_to_nothing():
    assert parse_dsn("") is None
    assert parse_dsn("not a url") is None


# --- configuration-side interpretation -----------------------------------------


def test_the_spring_datasource_url_row_becomes_one_database_use():
    rows = [
        _row(
            "spring.datasource.url",
            "jdbc:mysql://${ORDER_MYSQL_HOST:10.176.122.1}:${ORDER_MYSQL_PORT:3306}"
            "/${ORDER_MYSQL_DATABASE:ts}?useSSL=false",
            line=13,
        ),
        _row("spring.datasource.username", "${ORDER_MYSQL_USER:root}", line=14),
        _row("spring.datasource.password", None, line=15, denied=True),
        _row("spring.datasource.driver-class-name", "com.mysql.cj.jdbc.Driver", line=16),
    ]
    assert databases_from_configuration(rows) == [
        DatabaseUse(
            engine="mysql",
            host=None,
            host_var="ORDER_MYSQL_HOST",
            port=None,
            port_var="ORDER_MYSQL_PORT",
            database=None,
            database_var="ORDER_MYSQL_DATABASE",
            source="config",
            evidence="src/main/resources/application.yml:13 spring.datasource.url",
        )
    ]


def test_the_driver_class_is_the_engine_when_the_url_does_not_say():
    rows = [
        _row("spring.datasource.url", "${JDBC_URL}", line=3),
        _row("spring.datasource.driver-class-name", "org.postgresql.Driver", line=4),
    ]
    [use] = databases_from_configuration(rows)
    assert (use.engine, use.host_var) == ("postgresql", "JDBC_URL")


def test_named_and_reactive_spring_datasources_are_each_a_use():
    rows = [
        _row("spring.datasource.orders.url", "jdbc:postgresql://pg.internal/orders", line=2),
        _row("spring.datasource.audit.jdbc-url", "jdbc:mysql://${AUDIT_HOST}/audit", line=5),
        _row("spring.r2dbc.url", "r2dbc:postgresql://${R2_HOST}:5432/r2", line=8),
    ]
    uses = databases_from_configuration(rows)
    assert {(u.engine, u.host, u.host_var, u.database) for u in uses} == {
        ("postgresql", "pg.internal", None, "orders"),
        ("mysql", None, "AUDIT_HOST", "audit"),
        ("postgresql", None, "R2_HOST", "r2"),
    }


def test_spring_data_mongodb_and_redis_fields():
    rows = [
        _row("spring.data.mongodb.host", "${MONGO_HOST:10.0.0.1}", line=2),
        _row("spring.data.mongodb.port", "27017", line=3),
        _row("spring.data.mongodb.database", "orders", line=4),
        _row("spring.data.redis.host", "cache.internal", line=6),
        _row("spring.data.redis.port", "${REDIS_PORT}", line=7),
        _row(
            "spring.data.mongodb.uri",
            "mongodb://${MONGO_URI_HOST}/events",
            line=9,
            file="src/main/resources/application-alt.yml",
            profile="alt",
        ),
    ]
    uses = databases_from_configuration(rows)
    assert [
        (u.engine, u.host, u.host_var, u.port, u.port_var, u.database, u.evidence) for u in uses
    ] == [
        (
            "mongodb",
            None,
            "MONGO_HOST",
            "27017",
            None,
            "orders",
            "src/main/resources/application.yml:2 spring.data.mongodb",
        ),
        (
            "mongodb",
            None,
            "MONGO_URI_HOST",
            None,
            None,
            "events",
            "src/main/resources/application-alt.yml:9 spring.data.mongodb.uri",
        ),
        (
            "redis",
            "cache.internal",
            None,
            None,
            "REDIS_PORT",
            None,
            "src/main/resources/application.yml:6 spring.data.redis",
        ),
    ]


def test_a_scrubbed_row_says_its_credentials_were_stripped():
    rows = [_row("spring.datasource.url", "jdbc:mysql://db.internal/x", line=7, scrubbed=True)]
    [use] = databases_from_configuration(rows)
    assert use.host == "db.internal"
    assert use.evidence.endswith("credentials stripped")


def test_a_denied_url_row_declares_nothing():
    rows = [_row("spring.datasource.url", None, denied=True)]
    assert databases_from_configuration(rows) == []


def test_a_spring_key_from_a_non_spring_file_is_not_a_spring_datasource():
    rows = [_row("spring.datasource.url", "jdbc:mysql://db.internal/x", format="yaml-config")]
    assert databases_from_configuration(rows) == []


def test_django_databases_through_the_settings_reader(tmp_path):
    root = _write(
        tmp_path,
        {
            "app/settings.py": (
                "import os\n"
                "DATABASES = {\n"
                "    'default': {\n"
                "        'ENGINE': 'django.db.backends.postgresql',\n"
                "        'NAME': os.getenv('DB_NAME', 'app'),\n"
                "        'USER': os.getenv('DB_USER'),\n"
                "        'PASSWORD': os.getenv('DB_PASSWORD', 'hunter2'),\n"
                "        'HOST': os.environ.get('DB_HOST', '10.1.2.3'),\n"
                "        'PORT': '5432',\n"
                "    },\n"
                "    'replica': {\n"
                "        'ENGINE': 'django.db.backends.mysql',\n"
                "        'HOST': 'replica.internal',\n"
                "        'NAME': 'app',\n"
                "    },\n"
                "}\n"
            )
        },
    )
    uses = _uses(root)
    assert [(u.engine, u.host, u.host_var, u.port, u.database, u.database_var) for u in uses] == [
        ("mysql", "replica.internal", None, None, "app", None),
        ("postgresql", None, "DB_HOST", "5432", None, "DB_NAME"),
    ]
    assert uses[1].evidence == "app/settings.py:4 DATABASES.default"
    assert "hunter2" not in repr(uses)


def test_laravel_takes_the_connection_its_default_names(tmp_path):
    root = _write(
        tmp_path,
        {
            "config/database.php": (
                "<?php\n"
                "return [\n"
                "    'default' => 'pgsql',\n"
                "    'connections' => [\n"
                "        'mysql' => [\n"
                "            'driver' => 'mysql',\n"
                "            'host' => env('DB_HOST', '127.0.0.1'),\n"
                "            'database' => env('DB_DATABASE', 'forge'),\n"
                "        ],\n"
                "        'pgsql' => [\n"
                "            'driver' => 'pgsql',\n"
                "            'host' => env('DB_HOST', '127.0.0.1'),\n"
                "            'port' => env('DB_PORT', '5432'),\n"
                "            'database' => env('DB_DATABASE', 'forge'),\n"
                "            'password' => env('DB_PASSWORD', 'secret'),\n"
                "        ],\n"
                "    ],\n"
                "];\n"
            )
        },
    )
    assert [
        (u.engine, u.host, u.host_var, u.port_var, u.database_var, u.evidence) for u in _uses(root)
    ] == [
        (
            "postgresql",
            None,
            "DB_HOST",
            "DB_PORT",
            "DB_DATABASE",
            "config/database.php:11 database.connections.pgsql",
        )
    ]


def test_laravel_with_a_placeholder_default_records_every_connection(tmp_path):
    """Which connection `env('DB_CONNECTION', ...)` selects is not knowable: a tie, recorded."""
    root = _write(
        tmp_path,
        {
            "config/database.php": (
                "<?php\n"
                "return [\n"
                "    'default' => env('DB_CONNECTION', 'mysql'),\n"
                "    'connections' => [\n"
                "        'mysql' => ['driver' => 'mysql', 'host' => env('DB_HOST')],\n"
                "        'sqlite' => ['driver' => 'sqlite', 'database' => 'db.sqlite'],\n"
                "    ],\n"
                "];\n"
            )
        },
    )
    assert {(u.engine, u.host_var, u.database) for u in _uses(root)} == {
        ("mysql", "DB_HOST", None),
        ("sqlite", None, "db.sqlite"),
    }


def test_node_style_urls_in_dotenv_and_compose(tmp_path):
    root = _write(
        tmp_path,
        {
            ".env": "DATABASE_URL=postgres://app:pw@pg.internal:5432/shop\nREDIS_URL=${REDIS_URL}\n",
            "docker-compose.yml": (
                "services:\n"
                "  api:\n"
                "    environment:\n"
                "      MONGODB_URI: mongodb://mongo:27017/events\n"
            ),
        },
    )
    uses = _uses(root)
    assert {(u.engine, u.host, u.host_var, u.database) for u in uses} == {
        ("postgresql", "pg.internal", None, "shop"),
        ("redis", None, "REDIS_URL", None),
        ("mongodb", "mongo", None, "events"),
    }
    shop = next(u for u in uses if u.database == "shop")
    assert shop.evidence == ".env:1 DATABASE_URL; credentials stripped"
    assert "pw" not in shop.model_dump_json().replace("pg.internal", "")


def test_ktor_hocon_database_url_and_driver(tmp_path):
    root = _write(
        tmp_path,
        {
            "src/main/resources/application.conf": (
                "ktor {\n"
                "  database {\n"
                "    url = ${DB_URL}\n"
                '    driver = "org.postgresql.Driver"\n'
                "  }\n"
                "}\n"
                "db {\n"
                '  url = "jdbc:mysql://mysql.internal:3306/kt"\n'
                "}\n"
            )
        },
    )
    assert {(u.engine, u.host, u.host_var, u.database) for u in _uses(root)} == {
        ("postgresql", None, "DB_URL", None),
        ("mysql", "mysql.internal", None, "kt"),
    }


def test_prisma_datasource_block(tmp_path):
    root = _write(
        tmp_path,
        {
            "prisma/schema.prisma": (
                'generator client {\n  provider = "prisma-client-js"\n}\n\n'
                "datasource db {\n"
                '  provider = "postgresql"\n'
                '  url      = env("DATABASE_URL")\n'
                "}\n"
            )
        },
    )
    assert [
        (u.engine, u.host_var, u.port_var, u.database_var, u.evidence) for u in _uses(root)
    ] == [
        (
            "postgresql",
            "DATABASE_URL",
            "DATABASE_URL",
            "DATABASE_URL",
            "prisma/schema.prisma:7 datasource.db.url",
        )
    ]


def test_the_prisma_reader_writes_rows_and_a_literal_url_loses_its_userinfo(tmp_path):
    root = _write(
        tmp_path,
        {
            "schema.prisma": (
                "datasource db {\n"
                '  provider = "mysql"\n'
                '  url = "mysql://root:hunter2@my.internal:3306/shop"\n'
                "}\n"
            )
        },
    )
    configuration = read_configuration(root, [], space_id="s@main", commit_sha="c")
    rows = {row.key: row for row in configuration.rows}
    assert rows["datasource.db.provider"].literal == "mysql"
    assert rows["datasource.db.url"].format == "prisma-schema"
    assert "hunter2" not in configuration.model_dump_json()
    [use] = databases_from_configuration(configuration.rows)
    assert (use.engine, use.host, use.database) == ("mysql", "my.internal", "shop")


# --- the fold -------------------------------------------------------------------


def _use(**kw) -> DatabaseUse:
    base = {
        "engine": "mysql",
        "host": None,
        "host_var": None,
        "port": None,
        "port_var": None,
        "database": None,
        "database_var": None,
        "source": "config",
        "evidence": "a.yml:1 k",
    }
    base.update(kw)
    return DatabaseUse(**base)


def test_the_fold_dedupes_on_engine_host_and_database_and_prefers_configuration():
    config = _use(host_var="H", database_var="D", evidence="b.yml:2 spring.datasource.url")
    code = _use(host_var="H", database_var="D", port="3306", source="code", evidence="a.py:1 x")
    other = _use(engine="redis", host="cache.internal", evidence="c.yml:3 spring.data.redis")
    assert fold_databases([code, other, config]) == [config, other]


def test_the_fold_is_sorted_and_idempotent():
    uses = [_use(engine="redis", host="r.internal"), _use(host_var="H")]
    folded = fold_databases(uses)
    assert folded == fold_databases(list(reversed(uses))) == fold_databases(folded)
    assert [u.engine for u in folded] == ["mysql", "redis"]


# --- the builder puts the fold on the knowledge base -------------------------


_SPRING_YML = (
    "spring:\n"
    "  datasource:\n"
    "    url: jdbc:mysql://${ORDER_MYSQL_HOST:10.176.122.1}:${ORDER_MYSQL_PORT:3306}"
    "/${ORDER_MYSQL_DATABASE:ts}?useSSL=false\n"
    "    password: ${ORDER_MYSQL_PASSWORD:Abcd1234#}\n"
)
_PY_ENGINE = (
    "from sqlalchemy import create_engine\n"
    "engine = create_engine('postgresql://pg.internal:5432/reports')\n"
)


def _repo(root: Path) -> Path:
    return _write(
        root,
        {"src/main/resources/application.yml": _SPRING_YML, "app/db.py": _PY_ENGINE},
    )


def _builder(sha: str = "sha1"):
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    return KnowledgeBaseBuilder("svc@main", "https://example.invalid/svc.git", sha)


def test_a_full_build_declares_both_sources_on_the_knowledge_base(tmp_path):
    from lorekeeper.models.schema import SpaceDeclarations

    kb = _builder().process_repository(_repo(tmp_path), exclude_patterns=[])

    assert [(u.engine, u.host, u.host_var, u.database, u.source) for u in kb.databases] == [
        ("mysql", None, "ORDER_MYSQL_HOST", None, "config"),
        ("postgresql", "pg.internal", None, "reports", "code"),
    ]
    assert SpaceDeclarations.of(kb).databases == kb.databases
    dump = kb.model_dump_json()
    assert "Abcd1234#" not in dump and "10.176.122.1" not in dump


def test_a_configuration_handed_in_is_read_once_not_twice(tmp_path, monkeypatch):
    """`_run_ingest` reads the rows once and hands them to the builder."""
    root = _repo(tmp_path)
    configuration = read_configuration(root, [], space_id="svc@main", commit_sha="sha1")

    def _refuse(*args, **kwargs):
        raise AssertionError("the builder must not re-read a configuration it was given")

    monkeypatch.setattr("lorekeeper.ingestion.configuration.read_configuration", _refuse)

    kb = _builder().process_repository(root, exclude_patterns=[], configuration=configuration)
    assert {u.engine for u in kb.databases} == {"mysql", "postgresql"}


def test_an_excluded_directory_declares_no_datasource(tmp_path):
    root = _repo(tmp_path)
    kb = _builder().process_repository(root, exclude_patterns=["app", "src"])
    assert kb.databases == []


def test_an_incremental_build_keeps_untouched_code_uses_and_rereads_configuration(tmp_path):
    from lorekeeper.ingestion.connectors.base import ChangedFile

    root = _repo(tmp_path)
    (root / "app" / "other.py").write_text(
        "import pymysql\nc = pymysql.connect(host='my.internal')\n"
    )
    first = _builder().process_repository(root, exclude_patterns=[])
    assert {u.host for u in first.databases} == {None, "pg.internal", "my.internal"}

    # Touch other.py (its datasource moves) and the Spring file (its host variable
    # is renamed); db.py is untouched, so its use is carried, not re-extracted.
    (root / "app" / "other.py").write_text(
        "import pymysql\nc = pymysql.connect(host='my2.internal')\n"
    )
    (root / "src/main/resources/application.yml").write_text(
        _SPRING_YML.replace("ORDER_MYSQL_HOST", "ORDER_DB_HOST")
    )
    kb = _builder("sha2").process_incremental(
        root,
        first,
        [
            ChangedFile("app/other.py", "modified"),
            ChangedFile("src/main/resources/application.yml", "modified"),
        ],
        exclude_patterns=[],
    )
    assert {(u.host, u.host_var) for u in kb.databases} == {
        (None, "ORDER_DB_HOST"),
        ("pg.internal", None),
        ("my2.internal", None),
    }


def test_an_incremental_build_drops_the_use_of_a_deleted_file(tmp_path):
    from lorekeeper.ingestion.connectors.base import ChangedFile

    root = _repo(tmp_path)
    first = _builder().process_repository(root, exclude_patterns=[])
    (root / "app" / "db.py").unlink()
    kb = _builder("sha2").process_incremental(
        root, first, [ChangedFile("app/db.py", "deleted")], exclude_patterns=[]
    )
    assert [u.source for u in kb.databases] == ["config"]


# --- fix round 1: a malformed DSN never aborts an ingest ------------------------


def test_a_sentinel_shaped_input_parses_to_nothing_rather_than_raising():
    assert parse_dsn("mysql://\x009\x00/db") is None


def test_a_row_or_spec_the_parser_chokes_on_is_counted_and_skipped(monkeypatch):
    from collections import Counter

    from lorekeeper.ingestion.configuration import datasources
    from lorekeeper.ingestion.configuration.datasources import databases_from_code
    from lorekeeper.ingestion.languages.seams import DatasourceSpec

    real = datasources.parse_dsn

    def _explodes(text, **kw):
        if text and "boom" in text:
            raise ValueError("parser bug")
        return real(text, **kw)

    monkeypatch.setattr(datasources, "parse_dsn", _explodes)
    failures: Counter[str] = Counter()
    rows = [
        _row("spring.datasource.url", "jdbc:mysql://boom.internal/x", line=1),
        _row("spring.datasource.audit.url", "jdbc:mysql://audit.internal/x", line=2),
    ]
    assert [u.host for u in databases_from_configuration(rows, failures=failures)] == [
        "audit.internal"
    ]
    specs = [
        DatasourceSpec(call="create_engine", line=1, url="mysql://boom.internal/x", file_path="a.py"),
        DatasourceSpec(call="create_engine", line=2, url="mysql://ok.internal/x", file_path="a.py"),
    ]
    assert [u.host for u in databases_from_code(specs, failures=failures)] == ["ok.internal"]
    assert failures == Counter({"config": 1, "code": 1})


def test_the_builder_records_unparsed_datasources_and_finishes(tmp_path, monkeypatch):
    from lorekeeper.ingestion.configuration import datasources

    def _explodes(text, **kw):
        raise ValueError("parser bug")

    monkeypatch.setattr(datasources, "parse_dsn", _explodes)
    kb = _builder().process_repository(_repo(tmp_path), exclude_patterns=[])
    assert kb.databases == []
    assert kb.metadata["datasources_unparsed"] == {"code": 1, "config": 1}


# --- fix round 2: the parser scrubs its own input -------------------------------


@pytest.mark.parametrize(
    "dsn, host, database",
    [
        ("mysql://root:pa/ss@db.internal/app", "db.internal", "app"),
        ("postgres://u:p;x@h.internal/db", "h.internal", "db"),
    ],
)
def test_parse_dsn_scrubs_userinfo_itself(dsn, host, database):
    """U12 calls the parser directly: it must not depend on a caller having scrubbed."""
    parsed = parse_dsn(dsn)
    assert parsed is not None
    assert (parsed.host, parsed.database, parsed.credentials_stripped) == (host, database, True)
    assert parsed.port is None
    for fragment in ("root", "pa", "ss", '"u"', "p;x"):
        assert fragment not in repr(parsed).replace("parsed", "")


def test_parse_dsn_denies_an_unscrubbable_dsn():
    assert parse_dsn("postgres://u:p@ss/w@db.internal:5432/x") is None


@pytest.mark.parametrize(
    "dsn",
    [
        "postgresql://h.internal:5432/db",
        "mysql+pymysql://db.internal:3306/app?charset=utf8",
        "mysql://${DB_HOST}:${DB_PORT}/app",
        "sqlite:///tmp/x.db",
    ],
)
def test_a_clean_dsn_parses_unchanged_and_unstripped(dsn):
    parsed = parse_dsn(dsn)
    assert parsed is not None and parsed.credentials_stripped is False
