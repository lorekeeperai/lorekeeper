"""Process environments as repositories write them.

``.env`` files, Dockerfile ``ENV``/``ARG``, compose ``environment`` and Kubernetes
manifests all set a process's environment, so all of them key a variable as the
process sees it - ``env.<NAME>`` (``.env`` keys bare, as the file writes them) -
which is what lets a later unit line ``ORDER_MYSQL_HOST`` up across the four. A
compose service and a Kubernetes workload are alternatives of each other (a
variable set for one is not set for another), so each row names its owner as
``profile``. A Kubernetes ``Secret`` is never read past its key names.
"""

from __future__ import annotations

from pathlib import Path

from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.ingestion.configuration.containers import (ComposeReader,
    DockerfileReader,
    HelmValuesReader,
    KubernetesManifestReader,
)
from lorekeeper.ingestion.configuration.dotenv import DotenvReader


def _tree(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _rows(root: Path):
    cfg = read_configuration(root, [], space_id="s@main", commit_sha="c")
    return cfg, {(r.key, r.profile, r.file): r for r in cfg.rows}


# --- .env ------------------------------------------------------------------------


def test_dotenv_forms(tmp_path: Path):
    _tree(
        tmp_path,
        {
            ".env": (
                "# comment\n"
                "ORDER_MYSQL_HOST=ts-order-mysql\n"
                "export NACOS_ADDRS=nacos:8848\n"
                'QUOTED="a b" # trailing comment\n'
                "SINGLE='${NOT_EXPANDED}'\n"
                "URL=http://${HOST:-localhost}:$PORT\n"
                "DB_PASSWORD=fixture\n"
                "EMPTY=\n"
                "not a line\n"
            ),
        },
    )
    cfg, rows = _rows(tmp_path)
    get = lambda k: rows[(k, None, ".env")]
    assert (get("ORDER_MYSQL_HOST").literal, get("ORDER_MYSQL_HOST").line) == ("ts-order-mysql", 2)
    assert get("NACOS_ADDRS").literal == "nacos:8848"
    assert get("QUOTED").literal == "a b"
    # Single quotes are literal in dotenv, as in the shell.
    assert get("SINGLE").literal == "${NOT_EXPANDED}" and get("SINGLE").placeholders == []
    assert get("URL").placeholders == ["HOST", "PORT"]
    assert get("URL").fallbacks == {"HOST": "localhost"}
    assert get("DB_PASSWORD").denied and "fixture" not in cfg.model_dump_json()
    assert get("EMPTY").literal == ""
    assert cfg.unparsed == {"dotenv": 1}
    assert get("URL").format == "dotenv"


def test_dotenv_variants_are_profiles_and_examples_hold_no_markers(tmp_path: Path):
    _tree(
        tmp_path,
        {
            ".env.production": "API_HOST=api.example\n",
            ".env.example": "API_HOST=api.local\nAPI_USER=<user>\nAPI_REGION=\n",
        },
    )
    _, rows = _rows(tmp_path)
    prod = rows[("API_HOST", "production", ".env.production")]
    assert (prod.literal, prod.precedence) == ("api.example", 1)
    assert rows[("API_HOST", "example", ".env.example")].literal == "api.local"
    assert rows[("API_USER", "example", ".env.example")].literal is None
    assert rows[("API_REGION", "example", ".env.example")].literal is None


def _dotenv_rows(text: str):
    return DotenvReader().read(".env", text.encode())


def test_dotenv_a_multi_line_double_quoted_value_is_one_row():
    rows = _dotenv_rows('CERT="line1\nMIIE==\nend"\nAFTER=x\n')
    assert [(r.key, r.raw, r.line) for r in rows] == [
        ("CERT", "line1\nMIIE==\nend", 1), ("AFTER", "x", 4)]
    # The continuation line `MIIE==` is not read as a key.
    assert all(not r.key.startswith("MIIE") for r in rows)


def test_dotenv_a_multi_line_value_honours_an_escaped_quote():
    rows = _dotenv_rows('MSG="a \\" b\nc"\nNEXT=n\n')
    assert [(r.key, r.raw) for r in rows] == [("MSG", 'a " b\nc'), ("NEXT", "n")]


def test_dotenv_a_multi_line_single_quoted_value_is_one_row():
    rows = _dotenv_rows("S='one\ntwo'\n")
    assert [(r.key, r.raw, r.line) for r in rows] == [("S", "one\ntwo", 1)]


def test_dotenv_a_single_line_quoted_value_is_unchanged():
    rows = _dotenv_rows('Q="a b" # c\nR=\'x\'\n')
    assert [(r.key, r.raw, r.line) for r in rows] == [("Q", "a b", 1), ("R", "x", 2)]


def test_dotenv_an_unterminated_quote_runs_to_the_end_of_the_file():
    rows = _dotenv_rows('A=1\nOPEN="start\nNOT_A_KEY=v\n')
    assert [(r.key, r.raw, r.line) for r in rows] == [("A", "1", 1),
        ("OPEN", "start\nNOT_A_KEY=v", 2)]


def test_dotenv_records_the_lines_it_did_not_read():
    reader = DotenvReader()
    reader.read(".env", b"# c\n\nbad key=1\nOK=1\nstray\n")
    assert reader.unread_lines == [3, 5]
    assert reader.skipped == 2


def test_dotenv_matcher():
    reader = DotenvReader()
    assert reader.matches(".env", frozenset()) and reader.matches("svc/.env.local", frozenset())
    assert not reader.matches(".envrc", frozenset())


# --- Dockerfile ------------------------------------------------------------------


def test_dockerfile_env_and_arg(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "Dockerfile": (
                "FROM java:8\n"
                "ARG VERSION=1.0\n"
                "ARG BUILD_REF\n"
                "ENV PYTHONUNBUFFERED=TRUE\n"
                'ENV A=1 B="two words" \\\n'
                "    C=${VERSION}\n"
                "ENV LEGACY some value\n"
                "ENV API_TOKEN=fixture\n"
            ),
        },
    )
    cfg, rows = _rows(tmp_path)
    get = lambda k: rows[(k, None, "Dockerfile")]
    assert get("env.PYTHONUNBUFFERED").literal == "TRUE"
    assert (get("env.A").literal, get("env.A").line) == ("1", 5)
    assert get("env.B").literal == "two words"
    assert get("env.C").placeholders == ["VERSION"]
    assert get("env.LEGACY").literal == "some value"
    version = get("arg.VERSION")
    assert (version.placeholders, version.fallbacks, version.literal) == (
        ["VERSION"],
        {"VERSION": "1.0"},
        None,
    )
    assert get("arg.BUILD_REF").placeholders == ["BUILD_REF"]
    assert get("env.API_TOKEN").denied and "fixture" not in cfg.model_dump_json()
    assert get("env.A").format == "dockerfile"


def test_dockerfile_matcher():
    reader = DockerfileReader()
    for rel in ("Dockerfile", "svc/Dockerfile.dev", "build/api.Dockerfile"):
        assert reader.matches(rel, frozenset()), rel
    assert not reader.matches("docs/dockerfiles.txt", frozenset())


# --- compose ---------------------------------------------------------------------


def test_compose_environment_list_and_map(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "docker-compose.yml": (
                "version: '3'\n"
                "services:\n"
                "  ts-order-service:\n"
                "    image: x\n"
                "    environment:\n"
                "      - ORDER_MYSQL_HOST=ts-order-mysql\n"
                "      - NACOS_ADDRS=${NACOS:-nacos:8848}\n"
                "      - PASSTHROUGH\n"
                "  mysql:\n"
                "    environment:\n"
                "      MYSQL_DATABASE: ts\n"
                "      MYSQL_ROOT_PASSWORD: fixture\n"
                "      UNSET:\n"
            ),
        },
    )
    cfg, rows = _rows(tmp_path)
    host = rows[("env.ORDER_MYSQL_HOST", "ts-order-service", "docker-compose.yml")]
    assert (host.literal, host.line, host.format) == ("ts-order-mysql", 6, "compose")
    nacos = rows[("env.NACOS_ADDRS", "ts-order-service", "docker-compose.yml")]
    assert nacos.fallbacks == {"NACOS": "nacos:8848"}
    passthrough = rows[("env.PASSTHROUGH", "ts-order-service", "docker-compose.yml")]
    assert (passthrough.placeholders, passthrough.literal) == (["PASSTHROUGH"], None)
    assert rows[("env.MYSQL_DATABASE", "mysql", "docker-compose.yml")].literal == "ts"
    assert rows[("env.MYSQL_ROOT_PASSWORD", "mysql", "docker-compose.yml")].denied
    assert rows[("env.UNSET", "mysql", "docker-compose.yml")].placeholders == ["UNSET"]
    assert "fixture" not in cfg.model_dump_json()


def test_compose_matcher():
    reader = ComposeReader()
    for rel in ("docker-compose.yml", "deploy/docker-compose-with-jaeger.yml", "compose.yaml"):
        assert reader.matches(rel, frozenset()), rel
    assert not reader.matches("src/main/resources/application.yml", frozenset())


# --- Helm values -----------------------------------------------------------------


def test_helm_values_flatten_beside_a_chart(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "charts/mysql/Chart.yaml": "name: mysql\n",
            "charts/mysql/values.yaml": (
                "mysql:\n  image: radondb/percona\n  mysqlUser: radondb\n"
                "  # mysqlPassword:\n  mysqlRootPassword: fixture\n"
                "service:\n  port: 3306\npersistence:\n  accessModes:\n  - ReadWriteOnce\n"
                "resources: {}\n"
            ),
            "charts/mysql/values-prod.yaml": "service:\n  port: 3307\n",
            "notachart/values.yaml": "a: 1\n",
        },
    )
    cfg, rows = _rows(tmp_path)
    image = rows[("mysql.image", None, "charts/mysql/values.yaml")]
    assert (image.literal, image.line, image.format) == ("radondb/percona", 2, "helm-values")
    assert rows[("persistence.accessModes[0]", None, "charts/mysql/values.yaml")].literal == (
        "ReadWriteOnce"
    )
    prod = rows[("service.port", "prod", "charts/mysql/values-prod.yaml")]
    assert (prod.literal, prod.precedence) == ("3307", 1)
    assert rows[("mysql.mysqlRootPassword", None, "charts/mysql/values.yaml")].denied
    assert not any(file == "notachart/values.yaml" for _, _, file in rows)
    assert "fixture" not in cfg.model_dump_json()


def test_helm_matcher_needs_a_chart():
    reader = HelmValuesReader()
    tree = frozenset({"c/Chart.yaml", "c/values.yaml", "d/values.yaml"})
    assert reader.matches("c/values.yaml", tree) and not reader.matches("d/values.yaml", tree)


# --- Kubernetes manifests --------------------------------------------------------

DEPLOYMENT = """\
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ts-order-service
spec:
  template:
    spec:
      containers:
        - name: ts-order-service
          env:
            - name: NACOS_ADDRS
              value: nacos:8848
            - name: ORDER_MYSQL_HOST
              valueFrom:
                secretKeyRef:
                  name: ts-order-mysql
                  key: ORDER_MYSQL_HOST
            - name: LOG_LEVEL
              valueFrom:
                configMapKeyRef:
                  name: ts-config
                  key: level
            - name: POD_IP
              valueFrom:
                fieldRef:
                  fieldPath: status.podIP
            - name: EMPTY
            - name: NACOS_URL
              value: http://$(NACOS_ADDRS)/nacos
            - name: ESCAPED
              value: $$(NOT_A_REF)
          envFrom:
            - secretRef:
                name: ts-order-mysql
            - configMapRef:
                name: nacos
---
apiVersion: v1
kind: ConfigMap
metadata:
  name: ts-config
data:
  level: info
---
apiVersion: v1
kind: Secret
metadata:
  name: ts-order-mysql
stringData:
  ORDER_MYSQL_HOST: fixture-host
  ORDER_MYSQL_PASSWORD: fixture-pw
---
apiVersion: v1
kind: Service
metadata:
  name: ignored
"""


def test_kubernetes_env_contracts(tmp_path: Path):
    _tree(tmp_path, {"deploy/order.yaml": DEPLOYMENT})
    cfg, rows = _rows(tmp_path)
    owner = "Deployment/ts-order-service"
    nacos = rows[("env.NACOS_ADDRS", owner, "deploy/order.yaml")]
    assert (nacos.literal, nacos.line, nacos.format) == ("nacos:8848", 11, "k8s-manifest")
    host = rows[("env.ORDER_MYSQL_HOST", owner, "deploy/order.yaml")]
    assert (host.literal, host.placeholders) == (None, ["Secret:ts-order-mysql/ORDER_MYSQL_HOST"])
    level = rows[("env.LOG_LEVEL", owner, "deploy/order.yaml")]
    assert level.placeholders == ["ConfigMap:ts-config/level"]
    # A field reference is the platform's, not configuration; it is not read.
    assert ("env.POD_IP", owner, "deploy/order.yaml") not in rows
    env_from = sorted(r.placeholders[0] for r in cfg.rows if r.key == "envFrom")
    assert env_from == ["ConfigMap:nacos", "Secret:ts-order-mysql"]
    assert rows[("env.level", "ConfigMap/ts-config", "deploy/order.yaml")].literal == "info"
    # No `value` is not the empty string; it is no value.
    empty = rows[("env.EMPTY", owner, "deploy/order.yaml")]
    assert (empty.raw, empty.literal) == (None, None)
    # `$(VAR)` is Kubernetes' dependent-variable reference - a hole in a manifest only.
    url = rows[("env.NACOS_URL", owner, "deploy/order.yaml")]
    assert (url.placeholders, url.literal) == (["NACOS_ADDRS"], None)
    escaped = rows[("env.ESCAPED", owner, "deploy/order.yaml")]
    assert (escaped.placeholders, escaped.literal) == ([], "$$(NOT_A_REF)")


def test_a_kubernetes_secret_is_names_only(tmp_path: Path):
    _tree(tmp_path, {"deploy/order.yaml": DEPLOYMENT})
    cfg, _ = _rows(tmp_path)
    secret_rows = [r for r in cfg.rows if r.profile == "Secret/ts-order-mysql"]
    assert sorted(r.key for r in secret_rows) == [
        "env.ORDER_MYSQL_HOST",
        "env.ORDER_MYSQL_PASSWORD",
    ]
    assert all(r.denied and r.raw is None for r in secret_rows)
    assert "fixture-host" not in cfg.model_dump_json()
    assert "fixture-pw" not in cfg.model_dump_json()


def test_kubernetes_matcher_skips_chart_templates_and_non_workloads(tmp_path: Path):
    reader = KubernetesManifestReader()
    tree = frozenset({"c/Chart.yaml", "c/templates/deploy.yaml"})
    assert not reader.matches("c/templates/deploy.yaml", tree)
    assert reader.matches("k8s/deploy.yml", tree)
    _tree(tmp_path, {"k8s/svc.yaml": "apiVersion: v1\nkind: Service\nmetadata:\n  name: x\n"})
    cfg, _ = _rows(tmp_path)
    assert cfg.rows == []


# --- a collection written as an environment value (fix round 2) -------------------


def test_an_hcl_object_in_a_tf_var_is_redacted_in_both_rows(tmp_path: Path):
    _tree(tmp_path, {".env": 'TF_VAR_db={password = "fixture-leak", host = "h"}\n'})
    cfg, _ = _rows(tmp_path)
    rows = [r for r in cfg.rows if r.key in ("TF_VAR_db", "var.db")]
    assert len(rows) == 2
    for row in rows:
        assert row.raw == '{password = <denied>, host = "h"}' and row.scrubbed
        assert row.literal == row.raw and not row.denied
    assert "fixture-leak" not in cfg.model_dump_json()


def test_a_json_object_in_a_tf_var_is_redacted(tmp_path: Path):
    _tree(tmp_path, {".env": 'TF_VAR_creds={"api_token":"fixture-leak","region":"eu"}\n'})
    cfg, _ = _rows(tmp_path)
    for row in (r for r in cfg.rows if r.key in ("TF_VAR_creds", "var.creds")):
        assert row.raw == '{api_token = <denied>, region = "eu"}' and row.scrubbed
    assert "fixture-leak" not in cfg.model_dump_json()


def test_a_collection_of_only_secrets_is_denied_whole(tmp_path: Path):
    _tree(tmp_path, {".env": 'TF_VAR_only={"token": "fixture-leak"}\n'})
    cfg, _ = _rows(tmp_path)
    assert all(r.denied and r.raw is None for r in cfg.rows)
    assert "fixture-leak" not in cfg.model_dump_json()


def test_a_compose_map_value_holding_a_collection_is_redacted(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "docker-compose.yml": (
                "services:\n  tf:\n    environment:\n"
                '      TF_VAR_db: \'{password = "fixture-leak", host = "h"}\'\n'
                '      CONFIG_JSON: \'{"apiKey": "fixture-leak", "region": "eu"}\'\n'
            ),
        },
    )
    cfg, rows = _rows(tmp_path)
    assert rows[("env.TF_VAR_db", "tf", "docker-compose.yml")].raw == (
        '{password = <denied>, host = "h"}'
    )
    assert rows[("env.CONFIG_JSON", "tf", "docker-compose.yml")].raw == (
        '{apiKey = <denied>, region = "eu"}'
    )
    assert "fixture-leak" not in cfg.model_dump_json()


def test_a_collection_the_grammar_cannot_evaluate_is_denied_whole(tmp_path: Path):
    # A reference makes it non-literal. Fix round 4: such a collection is denied
    # whole once any member name is secret-shaped - the member-by-member regex it
    # replaced kept nested, list-valued and call-valued secrets.
    _tree(
        tmp_path,
        {
            "Dockerfile": 'ENV CFG="{host = var.h, password = \\"fixture-leak\\"}"\n',
            ".env": (
                'TF_VAR_n={host = var.h, db = {password = "fixture-leak"}}\n'
                'TF_VAR_f={host = var.h, password = format("%s", "fixture-leak")}\n'
                'TF_VAR_l={host = var.h, password = ["fixture-leak", "fixture-leak"]}\n'
                "TF_VAR_ok={host = var.h, port = 5432}\n"
            ),
        },
    )
    cfg, rows = _rows(tmp_path)
    cfg_row = rows[("env.CFG", None, "Dockerfile")]
    assert cfg_row.denied and cfg_row.raw is None and "env.CFG" in cfg.secrets_denied
    for name in ("n", "f", "l"):
        assert rows[(f"TF_VAR_{name}", None, ".env")].denied
        assert rows[(f"var.{name}", None, ".env")].denied
    assert rows[("TF_VAR_ok", None, ".env")].raw == "{host = var.h, port = 5432}"
    assert "fixture-leak" not in cfg.model_dump_json()
