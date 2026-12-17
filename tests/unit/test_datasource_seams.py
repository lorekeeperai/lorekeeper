"""Driver calls that open a datasource, read off the AST (code side).

The language tier emits a ``datasource_uses`` seam list beside ``topic_uses``; the
DSN or the fields a call is given are rendered by the same string resolver client
calls use, then parsed by the one parser the configuration side uses. The corpus
holds none of these (train-ticket's datasources are all Spring configuration), so
every detector is proven here, one hermetic fixture each.
"""

from __future__ import annotations

import pytest

from lorekeeper.ingestion.configuration.datasources import databases_from_code
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.models.schema import DatabaseUse

SPACE = "svc@main"


def _uses(language: str, path: str, source: str) -> list[DatabaseUse]:
    extractor = get_extractor(language)
    assert extractor is not None
    result = extractor.extract_all(path, SPACE, source.encode())
    assert all(spec.file_path == path for spec in result.datasource_uses)
    return databases_from_code(result.datasource_uses)


def _fields(uses: list[DatabaseUse]) -> list[tuple]:
    return [
        (u.engine, u.host, u.host_var, u.port, u.port_var, u.database, u.database_var) for u in uses
    ]


# --- Python ----------------------------------------------------------------------


def test_sqlalchemy_create_engine_at_module_scope_through_a_constant():
    """Module scope matters: `engine = create_engine(URL)` is rarely inside a function."""
    uses = _uses(
        "python",
        "app/db.py",
        "from sqlalchemy import create_engine\n"
        'DATABASE_URL = "postgresql+psycopg2://app:hunter2@pg.internal:5432/orders"\n'
        "engine = create_engine(DATABASE_URL)\n",
    )
    assert _fields(uses) == [("postgresql", "pg.internal", None, "5432", None, "orders", None)]
    assert uses[0].source == "code"
    assert uses[0].evidence == "app/db.py:3 create_engine; credentials stripped"
    assert "hunter2" not in uses[0].model_dump_json()


def test_psycopg2_connect_reads_host_and_dbname_never_the_password():
    uses = _uses(
        "python",
        "app/db.py",
        "import psycopg2\n"
        "def connect(db_host):\n"
        "    return psycopg2.connect(host=db_host, port=5432, dbname='orders',\n"
        "                            user='app', password='hunter2')\n",
    )
    assert _fields(uses) == [("postgresql", None, "db_host", "5432", None, "orders", None)]
    assert uses[0].evidence == "app/db.py:3 psycopg2.connect"
    assert "hunter2" not in uses[0].model_dump_json()


def test_pymysql_connect_with_a_literal_ip_names_no_host():
    uses = _uses(
        "python",
        "app/db.py",
        "import pymysql\nconn = pymysql.connect(host='10.0.0.7', database='shop')\n",
    )
    assert _fields(uses) == [("mysql", None, None, None, None, "shop", None)]


def test_pymysql_positional_arguments_are_host_then_credentials():
    """pymysql's first positional is the host, not a DSN; the next two are never read."""
    uses = _uses(
        "python",
        "app/db.py",
        "import pymysql\nconn = pymysql.connect('my.internal', 'app', 'hunter2')\n",
    )
    assert _fields(uses) == [("mysql", "my.internal", None, None, None, None, None)]
    assert "hunter2" not in uses[0].model_dump_json()


def test_a_driver_call_through_a_splat_still_names_its_engine():
    """ts-voucher-service: `pymysql.connect(**mysql_config)` - nothing readable but
    the library, and the library is MySQL. The splat is not a DSN."""
    uses = _uses(
        "python",
        "server.py",
        "import pymysql\nmysql_config = {}\nconn = pymysql.connect(**mysql_config)\n",
    )
    assert _fields(uses) == [("mysql", None, None, None, None, None, None)]
    assert uses[0].evidence == "server.py:3 pymysql.connect"


def test_mongo_client_with_a_uri():
    uses = _uses(
        "python",
        "app/db.py",
        "from pymongo import MongoClient\nclient = MongoClient('mongodb://mongo.internal:27017/events')\n",
    )
    assert _fields(uses) == [("mongodb", "mongo.internal", None, "27017", None, "events", None)]


def test_mongo_client_with_a_host_and_a_port():
    uses = _uses(
        "python", "app/db.py", "import pymongo\nc = pymongo.MongoClient('mongo.internal', 27017)\n"
    )
    assert _fields(uses) == [("mongodb", "mongo.internal", None, "27017", None, None, None)]


def test_an_unrelated_connect_is_not_a_datasource():
    assert _uses("python", "app/x.py", "import socket\ns = socket.connect(('h', 1))\n") == []


# --- Node ------------------------------------------------------------------------


def test_pg_pool_connection_string():
    uses = _uses(
        "javascript",
        "src/db.js",
        "const { Pool } = require('pg');\n"
        "const url = 'postgres://pg.internal:5432/shop';\n"
        "const pool = new Pool({ connectionString: url });\n",
    )
    assert _fields(uses) == [("postgresql", "pg.internal", None, "5432", None, "shop", None)]
    assert uses[0].evidence == "src/db.js:3 new Pool"


def test_a_pool_with_no_datasource_field_is_not_a_datasource():
    """`Pool` is a common name (worker pools, generic-pool): only pg's fields make it pg's."""
    assert (
        _uses("javascript", "src/w.js", "const p = new Pool({ max: 4, idleTimeoutMillis: 10 });\n")
        == []
    )


def test_knex_with_a_connection_object_takes_its_engine_from_client():
    uses = _uses(
        "javascript",
        "src/db.js",
        "const knex = require('knex')({\n"
        "  client: 'mysql2',\n"
        "  connection: { host: 'mysql.internal', port: 3306, user: 'u', password: 'p',"
        " database: 'shop' },\n"
        "});\n",
    )
    assert _fields(uses) == [("mysql", "mysql.internal", None, "3306", None, "shop", None)]


def test_knex_called_by_name_with_a_connection_string():
    uses = _uses(
        "javascript",
        "src/db.js",
        "const db = knex({ client: 'pg', connection: 'postgres://pg.internal/shop' });\n",
    )
    assert _fields(uses) == [("postgresql", "pg.internal", None, None, None, "shop", None)]


def test_mysql_create_connection_with_shorthand_fields():
    uses = _uses(
        "javascript",
        "src/db.js",
        "const mysql = require('mysql2');\n"
        "function open(host, database) {\n"
        "  return mysql.createConnection({ host, database, password: 'p' });\n"
        "}\n",
    )
    assert _fields(uses) == [("mysql", None, "host", None, None, None, "database")]


def test_mongoose_connect_typescript():
    uses = _uses(
        "typescript",
        "src/db.ts",
        "import mongoose from 'mongoose';\n"
        "mongoose.connect('mongodb://mongo.internal/events');\n",
    )
    assert _fields(uses) == [("mongodb", "mongo.internal", None, None, None, "events", None)]


# --- PHP -------------------------------------------------------------------------


def test_pdo_dsn_with_interpolated_variables():
    uses = _uses(
        "php",
        "src/Db.php",
        "<?php\n"
        "function open($host, $user, $pass) {\n"
        '    return new PDO("mysql:host=$host;port=3306;dbname=shop", $user, $pass);\n'
        "}\n",
    )
    assert _fields(uses) == [("mysql", None, "host", "3306", None, "shop", None)]
    assert uses[0].evidence == "src/Db.php:3 new PDO"


def test_pdo_dsn_literal_host():
    uses = _uses(
        "php", "src/Db.php", "<?php\n$pdo = new \\PDO('pgsql:host=pg.internal;dbname=app');\n"
    )
    assert _fields(uses) == [("postgresql", "pg.internal", None, None, None, "app", None)]


# --- Kotlin ----------------------------------------------------------------------


def test_exposed_database_connect_with_named_arguments():
    uses = _uses(
        "kotlin",
        "src/main/kotlin/Db.kt",
        "import org.jetbrains.exposed.sql.Database\n"
        "fun init() {\n"
        '    Database.connect(url = "jdbc:postgresql://pg.internal:5432/kt",'
        ' driver = "org.postgresql.Driver", user = "u", password = "p")\n'
        "}\n",
    )
    assert _fields(uses) == [("postgresql", "pg.internal", None, "5432", None, "kt", None)]
    assert uses[0].evidence == "src/main/kotlin/Db.kt:3 Database.connect"


def test_exposed_database_connect_positional_url_driver_names_the_engine():
    uses = _uses(
        "kotlin",
        "src/main/kotlin/Db.kt",
        "fun init(dbUrl: String) {\n"
        '    Database.connect(dbUrl, driver = "com.mysql.cj.jdbc.Driver")\n'
        "}\n",
    )
    assert _fields(uses) == [("mysql", None, "dbUrl", None, "dbUrl", None, "dbUrl")]


@pytest.mark.parametrize(
    "body",
    [
        'val config = HikariConfig()\n    config.jdbcUrl = "jdbc:mysql://mysql.internal:3306/kt"',
        'val config = HikariConfig().apply {\n        jdbcUrl = "jdbc:mysql://mysql.internal:3306/kt"\n    }',
    ],
    ids=["property", "apply"],
)
def test_hikari_jdbc_url_assignment(body):
    uses = _uses("kotlin", "src/main/kotlin/Db.kt", f"fun init() {{\n    {body}\n}}\n")
    assert _fields(uses) == [("mysql", "mysql.internal", None, "3306", None, "kt", None)]
    assert uses[0].evidence.endswith(" jdbcUrl")


# --- the seam rides the builder ------------------------------------------------


def test_a_resolved_hole_of_the_config_accessor_shape_names_its_key():
    """U10 renders `@Value`/`process.env` reads as `${KEY}`; the parser takes it as is."""
    from lorekeeper.ingestion.languages.seams import DatasourceSpec

    [use] = databases_from_code(
        [
            DatasourceSpec(
                call="create_engine",
                line=4,
                url="${DATABASE_URL}",
                engine="sqlalchemy",
                file_path="a.py",
            )
        ]
    )
    assert (use.host_var, use.port_var, use.database_var) == ("DATABASE_URL",) * 3
