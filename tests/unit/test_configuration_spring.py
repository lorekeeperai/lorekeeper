"""Spring configuration - ``application*.yml`` / ``.properties``, ``bootstrap*``.

The proving case is ``ts-order-service``'s ``application.yml``, reproduced here with
its credential fallback replaced by a fixture word: the datasource URL names three
variables with their fallbacks, and the password row keeps its variable's name and
nothing else.
"""

from __future__ import annotations

from pathlib import Path

from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.ingestion.configuration.spring import SpringPropertiesReader, SpringYamlReader

ORDER_SERVICE_YML = """\
spring:
  cloud:
    nacos:
      discovery:
        server-addr: ${NACOS_ADDRS:127.0.0.1:8848}
  application:
    name: ts-order-service
  datasource:
    url: jdbc:mysql://${ORDER_MYSQL_HOST:10.176.122.1}:${ORDER_MYSQL_PORT:3306}/${ORDER_MYSQL_DATABASE:ts}?useSSL=false
    username: ${ORDER_MYSQL_USER:root}
    password: ${ORDER_MYSQL_PASSWORD:fixture-not-a-secret}
"""


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _rows(root: Path):
    cfg = read_configuration(root, [], space_id="s@main", commit_sha="c")
    return cfg, {(r.key, r.profile): r for r in cfg.rows}


def test_the_order_service_datasource_names_its_three_variables(tmp_path: Path):
    _write(tmp_path, "src/main/resources/application.yml", ORDER_SERVICE_YML)
    _cfg, rows = _rows(tmp_path)
    url = rows[("spring.datasource.url", None)]
    assert url.placeholders == ["ORDER_MYSQL_HOST", "ORDER_MYSQL_PORT", "ORDER_MYSQL_DATABASE"]
    assert url.fallbacks == {
        "ORDER_MYSQL_HOST": "10.176.122.1",
        "ORDER_MYSQL_PORT": "3306",
        "ORDER_MYSQL_DATABASE": "ts",
    }
    assert url.literal is None and url.line == 9
    assert (url.file, url.format, url.precedence) == (
        "src/main/resources/application.yml",
        "spring-yaml",
        0,
    )
    name = rows[("spring.application.name", None)]
    assert name.literal == "ts-order-service" and name.placeholders == []
    nacos = rows[("spring.cloud.nacos.discovery.server-addr", None)]
    assert nacos.fallbacks == {"NACOS_ADDRS": "127.0.0.1:8848"}


def test_the_order_service_password_is_a_name_and_nothing_else(tmp_path: Path):
    _write(tmp_path, "src/main/resources/application.yml", ORDER_SERVICE_YML)
    cfg, rows = _rows(tmp_path)
    password = rows[("spring.datasource.password", None)]
    assert password.denied
    assert password.placeholders == ["ORDER_MYSQL_PASSWORD"]
    assert password.raw is None and password.literal is None and password.fallbacks == {}
    assert cfg.secrets_denied == ["spring.datasource.password"]
    assert "fixture-not-a-secret" not in cfg.model_dump_json()


def test_a_profile_file_is_an_alternative(tmp_path: Path):
    _write(tmp_path, "src/main/resources/application.yml", "server:\n  port: 8080\n")
    _write(tmp_path, "src/main/resources/application-prod.yaml", "server:\n  port: 80\n")
    _, rows = _rows(tmp_path)
    assert rows[("server.port", None)].precedence == 0
    prod = rows[("server.port", "prod")]
    assert (prod.literal, prod.precedence) == ("80", 1)


def test_a_profile_document_is_an_alternative(tmp_path: Path):
    _write(
        tmp_path,
        "application.yml",
        "server:\n  port: 8080\n---\nspring:\n  config:\n    activate:\n"
        "      on-profile: docker\nserver:\n  port: 9000\n---\nspring:\n  profiles: k8s\n"
        "server:\n  port: 7000\n",
    )
    _, rows = _rows(tmp_path)
    assert rows[("server.port", None)].literal == "8080"
    assert rows[("server.port", "docker")].literal == "9000"
    assert rows[("server.port", "k8s")].literal == "7000"


def test_lists_index_and_bootstrap_is_read(tmp_path: Path):
    _write(
        tmp_path,
        "config/bootstrap.yml",
        "eureka:\n  urls:\n    - http://a:8761\n    - ${EUREKA_B}\n",
    )
    _, rows = _rows(tmp_path)
    assert rows[("eureka.urls[0]", None)].literal == "http://a:8761"
    assert rows[("eureka.urls[1]", None)].placeholders == ["EUREKA_B"]


def test_only_spring_locations_are_read():
    reader = SpringYamlReader()
    tree: frozenset[str] = frozenset()
    assert reader.matches("application.yml", tree)
    assert reader.matches("svc/src/main/resources/application-dev.yml", tree)
    assert reader.matches("src/main/resources/config/application.yaml", tree)
    assert reader.matches("config/bootstrap.yaml", tree)
    # Test resources configure tests, not the service.
    assert not reader.matches("src/test/resources/application.yml", tree)
    assert not reader.matches("docs/application.yml", tree)
    assert not reader.matches("static/css/bootstrap.min.css", tree)


def test_properties_forms(tmp_path: Path):
    _write(
        tmp_path,
        "src/main/resources/application.properties",
        "# comment\n! also a comment\nserver.port=8080\nspring.application.name: ts-x\n"
        "app.hosts = a,\\\n    b\nspring.datasource.url=jdbc:mysql://${DB_HOST:localhost}/x\n"
        "spring.datasource.password=fixture\nempty=\n",
    )
    _write(tmp_path, "src/main/resources/application-dev.properties", "server.port 9090\n")
    cfg, rows = _rows(tmp_path)
    assert rows[("server.port", None)].literal == "8080"
    assert rows[("server.port", None)].format == "spring-properties"
    assert rows[("spring.application.name", None)].literal == "ts-x"
    hosts = rows[("app.hosts", None)]
    assert (hosts.literal, hosts.line) == ("a,b", 5)
    assert rows[("spring.datasource.url", None)].fallbacks == {"DB_HOST": "localhost"}
    assert rows[("spring.datasource.password", None)].denied
    assert rows[("empty", None)].literal == ""
    dev = rows[("server.port", "dev")]
    assert (dev.literal, dev.precedence) == ("9090", 1)
    assert "fixture" not in cfg.model_dump_json()


def test_properties_matcher():
    reader = SpringPropertiesReader()
    assert reader.matches("src/main/resources/bootstrap.properties", frozenset())
    assert not reader.matches(".mvn/wrapper/maven-wrapper.properties", frozenset())


def test_a_whole_url_fallback_is_stored_without_its_credential(tmp_path: Path):
    _write(
        tmp_path,
        "application.yml",
        "app:\n  db: ${DB_URL:postgres://reader:fixture-pw@db.example/x}\n"
        "  jdbc: jdbc:mysql://h/x?user=root&password=fixture-pw\n",
    )
    cfg, rows = _rows(tmp_path)
    db = rows[("app.db", None)]
    assert db.fallbacks == {"DB_URL": "postgres://db.example/x"} and db.scrubbed
    assert rows[("app.jdbc", None)].literal == "jdbc:mysql://h/x?user=root"
    assert "fixture-pw" not in cfg.model_dump_json()
