"""Kubernetes manifests, Helm templates and compose files as an infra space.

A Helm chart repository, a GitOps manifest repository or a compose deployment
repository holds no language file, so before this unit it was an empty space the
placeholder-host resolver could not read. The workload reader turns its manifests
into ``resource`` components that declare the services they provision, and into
``EnvContract`` rows the resolver reads exactly like Terraform's.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lorekeeper.ingestion.connectors.base import ChangedFile
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.workloads import WORKLOAD_LANGUAGES, read_workloads
from lorekeeper.models.schema import EnvContract

SPACE = "deploy@main"

MANIFESTS = """\
apiVersion: v1
kind: ConfigMap
metadata:
  name: orders-config
data:
  ORDER_URL: http://orders:8080
  ORDER_TIMEOUT: "30"
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
  namespace: shop
spec:
  template:
    spec:
      containers:
        - name: web
          image: registry.local:5000/acme/web-frontend:1.2
          env:
            - name: MODE
              value: production
            - name: ORDER_URL
              valueFrom:
                configMapKeyRef:
                  name: orders-config
                  key: ORDER_URL
            - name: DB_HOST
              valueFrom:
                secretKeyRef:
                  name: db
                  key: host
            - name: ELSEWHERE
              valueFrom:
                configMapKeyRef:
                  name: not-here
                  key: X
            - name: POD_IP
              valueFrom:
                fieldRef:
                  fieldPath: status.podIP
            - name: SELF_URL
              value: "http://$(POD_IP):80"
            - name: API_TOKEN
              value: abc123
            - name: UPSTREAM
              value: "http://user:hunter2@upstream:80"
          envFrom:
            - configMapRef:
                name: orders-config
              prefix: CFG_
            - secretRef:
                name: db
---
apiVersion: v1
kind: Service
metadata:
  name: web
  namespace: shop
---
apiVersion: v1
kind: Secret
metadata:
  name: db
data:
  password: aHVudGVyMg==
"""


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _rows(contracts: list[EnvContract], variable: str) -> list[EnvContract]:
    return [r for r in contracts if r.variable == variable]


def _one(contracts: list[EnvContract], variable: str) -> EnvContract:
    rows = _rows(contracts, variable)
    assert len(rows) == 1, rows
    return rows[0]


def test_deployment_env_rows_and_service_declares(tmp_path: Path) -> None:
    _write(tmp_path, "apps/web.yaml", MANIFESTS)
    facts = read_workloads(tmp_path, SPACE, [])
    by_qn = {c.qualified_name: c for c in facts.components}
    assert set(by_qn) == {
        "k8s.ConfigMap.orders-config", "k8s.Deployment.web", "k8s.Service.web", "k8s.Secret.db",
    }
    deployment = by_qn["k8s.Deployment.web"]
    assert deployment.id == f"{SPACE}::k8s.Deployment.web"
    assert (deployment.type, deployment.language, deployment.name) == (
        "resource", "kubernetes", "web",
    )
    assert (deployment.file_path, deployment.start_line) == ("apps/web.yaml", 9)
    assert deployment.declares == {"service": ["web", "web-frontend"], "namespace": ["shop"]}
    assert by_qn["k8s.Service.web"].declares == {"service": ["web"], "namespace": ["shop"]}
    assert by_qn["k8s.Secret.db"].declares is None

    rows = [r for r in facts.contracts if r.workload_id == deployment.id]
    assert all(r.container == "web" and r.file == "apps/web.yaml" for r in rows)
    mode = _one(rows, "MODE")
    assert (mode.kind, mode.literal, mode.source, mode.denied, mode.line) == (
        "env", "production", "ast", False, 21,
    )
    order = _one(rows, "ORDER_URL")
    assert (order.literal, order.source, order.chain, order.source_key) == (
        "http://orders:8080", "inferred", ["ConfigMap/orders-config"], "ORDER_URL",
    )
    secret = _one(rows, "DB_HOST")
    assert (secret.denied, secret.literal, secret.chain, secret.source_key) == (
        True, None, ["Secret/db"], "host",
    )
    elsewhere = _one(rows, "ELSEWHERE")
    assert (elsewhere.literal, elsewhere.chain) == (None, ["ConfigMap/not-here"])
    field = _one(rows, "POD_IP")
    assert (field.kind, field.source_key, field.literal) == ("field", "status.podIP", None)
    dependent = _one(rows, "SELF_URL")
    assert (dependent.kind, dependent.literal, dependent.expression) == (
        "env", None, "http://$(POD_IP):80",
    )
    # The deny step: a secret-shaped name, a credential-bearing literal.
    for name in ("API_TOKEN", "UPSTREAM"):
        denied = _one(rows, name)
        assert (denied.denied, denied.literal, denied.expression) == (True, None, None)

    sources = [r for r in rows if r.kind == "env_from"]
    assert [(r.chain, r.denied) for r in sources] == [
        (["ConfigMap/orders-config"], False), (["Secret/db"], True),
    ]
    expanded = _one(rows, "CFG_ORDER_TIMEOUT")
    assert (expanded.kind, expanded.literal, expanded.source, expanded.chain) == (
        "env", "30", "inferred", ["ConfigMap/orders-config"],
    )
    # One configMapKeyRef to a ConfigMap this space does not hold.
    assert facts.unresolved_chains == 1
    assert facts.read_failures == 0

    secret_data = [r for r in facts.contracts if r.workload_id.endswith("k8s.Secret.db")]
    assert [(r.kind, r.variable, r.literal, r.denied) for r in secret_data] == [
        ("data", "password", None, True),
    ]
    assert "aHVudGVyMg==" not in repr(facts)


def test_ingress_hosts_are_declared_hostnames(tmp_path: Path) -> None:
    _write(tmp_path, "ingress.yml", """\
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: edge
spec:
  rules:
    - host: shop.example.com
    - host: api.example.com
    - http: {}
""")
    facts = read_workloads(tmp_path, SPACE, [])
    [ingress] = facts.components
    assert ingress.qualified_name == "k8s.Ingress.edge"
    assert ingress.declares == {"hostname": ["shop.example.com", "api.example.com"]}


def test_compose_services_declare_key_and_image_basename(tmp_path: Path) -> None:
    _write(tmp_path, "docker-compose.yml", """\
services:
  orders:
    image: acme/ts-order-service:1.0
    environment:
      - PAYMENT_URL=http://payments:8080
      - PASSTHROUGH
  payments:
    image: payments
    container_name: pay
    environment:
      DB_PASSWORD: secret
      REGION: eu-west-1
""")
    facts = read_workloads(tmp_path, SPACE, [])
    by_qn = {c.qualified_name: c for c in facts.components}
    assert by_qn["compose.orders"].declares == {"service": ["orders", "ts-order-service"]}
    assert by_qn["compose.payments"].declares == {"service": ["payments"]}
    assert {c.language for c in facts.components} == {"compose"}
    payment = _one(facts.contracts, "PAYMENT_URL")
    assert (payment.workload_id, payment.kind, payment.literal, payment.source, payment.line) == (
        f"{SPACE}::compose.orders", "env", "http://payments:8080", "ast", 5,
    )
    passthrough = _one(facts.contracts, "PASSTHROUGH")
    assert (passthrough.literal, passthrough.expression) == (None, "${PASSTHROUGH}")
    region = _one(facts.contracts, "REGION")
    assert (region.container, region.literal) == ("pay", "eu-west-1")
    password = _one(facts.contracts, "DB_PASSWORD")
    assert (password.denied, password.literal) == (True, None)


CHART_TEMPLATE = """\
{{- if .Values.enabled }}
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ include "orders.fullname" . }}
  labels:
    {{- include "orders.labels" . | nindent 4 }}
spec:
  template:
    spec:
      containers:
        - name: app
          image: "{{ .Values.image.repository }}:{{ .Values.image.tag }}"
          env:
            - name: ORDERS_URL
              value: {{ .Values.orders.url | quote }}
            - name: RELEASE
              value: "{{ include "x" . }}"
            - name: MISSING
              value: "{{ .Values.not.there }}"
{{- end }}
"""


def test_helm_template_values_resolve_from_values_yaml(tmp_path: Path) -> None:
    _write(tmp_path, "charts-repo/orders/Chart.yaml", "apiVersion: v2\nname: orders\nversion: 0.1.0\n")
    _write(tmp_path, "charts-repo/orders/values.yaml", """\
enabled: true
image:
  repository: acme/ts-order-service
  tag: "1.4"
orders:
  url: http://orders.shop:8080
""")
    _write(tmp_path, "charts-repo/orders/templates/deployment.yaml", CHART_TEMPLATE)
    _write(tmp_path, "charts-repo/orders/templates/broken.yaml", "a: [\n{{ .Values.x }}: :\n")
    facts = read_workloads(tmp_path, SPACE, [])

    by_qn = {c.qualified_name: c for c in facts.components}
    assert by_qn["helm.orders"].language == "helm"
    assert by_qn["helm.orders"].file_path == "charts-repo/orders/Chart.yaml"
    [deployment] = [
        c for c in facts.components if c.qualified_name.startswith("helm.orders.Deployment.")
    ]
    assert deployment.language == "helm"
    assert deployment.file_path == "charts-repo/orders/templates/deployment.yaml"
    assert deployment.start_line == 2  # control-flow lines blanked, not removed
    assert deployment.declares == {"service": ["ts-order-service"]}

    url = _one(facts.contracts, "ORDERS_URL")
    assert (url.kind, url.literal, url.source, url.chain, url.line) == (
        "env", "http://orders.shop:8080", "inferred", ["values.orders.url"], 15,
    )
    release = _one(facts.contracts, "RELEASE")
    assert (release.kind, release.literal, release.expression) == (
        "opaque", None, '{{ include "x" . }}',
    )
    missing = _one(facts.contracts, "MISSING")
    assert (missing.literal, missing.expression, missing.chain) == (
        None, "${values.not.there}", ["values.not.there"],
    )
    assert facts.read_failures == 1
    assert facts.unresolved_chains == 1


def test_fixture_paths_are_skipped(tmp_path: Path) -> None:
    _write(tmp_path, "tests/k8s/web.yaml", MANIFESTS)
    _write(tmp_path, "docker/docker-compose.yml", "services:\n  mock:\n    image: mock\n")
    _write(tmp_path, "skipme/web.yaml", MANIFESTS)
    facts = read_workloads(tmp_path, SPACE, ["skipme"])
    assert facts.components == [] and facts.contracts == []


def test_builder_runs_workload_pass_only_without_code(tmp_path: Path) -> None:
    infra_repo = tmp_path / "infra"
    _write(infra_repo, "apps/web.yaml", MANIFESTS)
    builder = KnowledgeBaseBuilder(SPACE, "https://github.com/acme/deploy.git", "a" * 40)
    kb = builder.process_repository(infra_repo, exclude_patterns=[])
    assert kb.kind == "infra"
    assert {c.language for c in kb.components} <= WORKLOAD_LANGUAGES
    assert f"{SPACE}::k8s.Deployment.web" in {c.id for c in kb.components}
    assert kb.provisions == ["web", "web-frontend"]
    assert kb.namespaces == ["shop"]
    assert builder.env_contracts is not None
    assert _one(builder.env_contracts.rows, "MODE").literal == "production"
    assert builder.env_contracts.unresolved_chains == 1
    assert (kb.metadata["workload_components"], kb.metadata["workload_read_failures"]) == (4, 0)
    assert kb.metadata["workload_contracts"] == len(builder.env_contracts.rows)

    # Incremental: the pass re-runs in full, nothing is duplicated.
    again = KnowledgeBaseBuilder(SPACE, "https://github.com/acme/deploy.git", "b" * 40)
    rebuilt = again.process_incremental(
        infra_repo, kb, [ChangedFile(path="apps/web.yaml", change_type="modified")], []
    )
    assert rebuilt.kind == "infra"
    assert sorted(c.id for c in rebuilt.components) == sorted(c.id for c in kb.components)
    assert again.env_contracts is not None
    assert len(again.env_contracts.rows) == len(builder.env_contracts.rows)

    code_repo = tmp_path / "code"
    _write(code_repo, "apps/web.yaml", MANIFESTS)
    _write(code_repo, "app.js", "function main() { return 1; }\n")
    builder = KnowledgeBaseBuilder("web@main", "https://github.com/acme/web.git", "a" * 40)
    kb = builder.process_repository(code_repo, exclude_patterns=[])
    assert kb.kind == "code"
    assert not [c for c in kb.components if c.type == "resource"]
    assert kb.metadata["workload_components"] == 0


def test_opentofu_files_stay_covered_by_the_hcl_extractor() -> None:
    from lorekeeper.ingestion.languages import language_extensions

    assert {".tf", ".tofu"} <= set(language_extensions()["terraform"])  # the spec's only OpenTofu deliverable


def test_a_config_map_key_ref_to_a_secret_shaped_key_is_denied(tmp_path: Path) -> None:
    _write(tmp_path, "app.yaml", """\
apiVersion: v1
kind: ConfigMap
metadata:
  name: cm
data:
  db_password: s3cr3tValue
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
spec:
  template:
    spec:
      containers:
        - name: web
          image: web
          env:
            - name: DB_CONN
              valueFrom:
                configMapKeyRef:
                  name: cm
                  key: db_password
""")
    facts = read_workloads(tmp_path, SPACE, [])
    row = _one(facts.contracts, "DB_CONN")
    assert (row.literal, row.denied, row.chain, row.source_key) == (
        None, True, ["ConfigMap/cm"], "db_password",
    )
    assert "s3cr3tValue" not in repr(facts)


def _chart(root: Path, chart: str, values: str, template: str) -> None:
    _write(root, f"{chart}/Chart.yaml", f"apiVersion: v2\nname: {chart}\n")
    _write(root, f"{chart}/values.yaml", values)
    _write(root, f"{chart}/templates/all.yaml", template)


def test_helm_pipes_substitute_only_when_they_keep_the_value(tmp_path: Path) -> None:
    _chart(tmp_path, "app", "name: Orders\nport: 8080\n", """\
apiVersion: v1
kind: Pod
metadata:
  name: app
spec:
  containers:
    - name: app
      env:
        - name: QUOTED
          value: {{ .Values.name | quote }}
        - name: UPPER
          value: {{ .Values.name | upper }}
        - name: ADDED
          value: "{{ .Values.port | add 1 }}"
        - name: DEFAULTED
          value: {{ .Values.name | default "y" }}
        - name: ABSENT
          value: {{ .Values.x | default "y" }}
""")
    facts = read_workloads(tmp_path, SPACE, [])
    quoted = _one(facts.contracts, "QUOTED")
    assert (quoted.kind, quoted.literal, quoted.source) == ("env", "Orders", "inferred")
    for name in ("UPPER", "ADDED"):
        opaque = _one(facts.contracts, name)
        assert (opaque.kind, opaque.literal) == ("opaque", None)
    assert _one(facts.contracts, "DEFAULTED").literal == "Orders"
    absent = _one(facts.contracts, "ABSENT")
    assert (absent.literal, absent.expression) == (None, "${values.x}")


TWO_CHART_TEMPLATE = """\
apiVersion: v1
kind: ConfigMap
metadata:
  name: {{ include "fullname" . }}
data:
  TARGET: {{ .Values.target }}
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: {{ include "fullname" . }}
spec:
  template:
    spec:
      containers:
        - name: app
          env:
            - name: TARGET
              valueFrom:
                configMapKeyRef:
                  name: {{ include "fullname" . }}
                  key: TARGET
"""


def test_two_charts_with_templated_names_neither_collide_nor_cross_resolve(tmp_path: Path) -> None:
    _chart(tmp_path, "a", "target: http://a:80\n", TWO_CHART_TEMPLATE)
    _chart(tmp_path, "b", "target: http://b:80\n", TWO_CHART_TEMPLATE)
    facts = read_workloads(tmp_path, SPACE, [])
    ids = [c.id for c in facts.components]
    assert len(ids) == len(set(ids)) == 6
    assert f"{SPACE}::helm.a.Deployment.{{expr}}" in ids
    assert f"{SPACE}::helm.b.Deployment.{{expr}}" in ids
    targets = [r for r in facts.contracts if r.variable == "TARGET" and r.kind == "env"]
    assert len(targets) == 2
    assert all(r.literal is None for r in targets)
    assert facts.unresolved_chains == 2
    assert facts.duplicates == 0


def test_a_workload_declares_its_name_and_its_image(tmp_path: Path) -> None:
    _write(tmp_path, "web.yaml", """\
apiVersion: apps/v1
kind: StatefulSet
metadata:
  name: web
spec:
  template:
    spec:
      containers:
        - name: web
          image: registry/web-img:1
""")
    [workload] = read_workloads(tmp_path, SPACE, []).components
    assert workload.declares is not None
    assert sorted(workload.declares["service"]) == ["web", "web-img"]


def test_duplicate_workload_ids_are_counted_apart(tmp_path: Path) -> None:
    _write(tmp_path, "base/web.yaml", MANIFESTS)
    _write(tmp_path, "overlay/web.yaml", MANIFESTS)
    builder = KnowledgeBaseBuilder(SPACE, "https://github.com/acme/deploy.git", "a" * 40)
    kb = builder.process_repository(tmp_path, exclude_patterns=[])
    assert kb.metadata["workload_duplicates"] == 4
    assert kb.metadata["duplicate_declarations"] == 0
    assert len({c.id for c in kb.components}) == len(kb.components) == 4


def test_a_repository_whose_code_fails_to_parse_stays_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lorekeeper.ingestion import kb_builder

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("unparseable")

    monkeypatch.setattr(kb_builder.ASTExtractor, "extract_all", fail)
    _write(tmp_path, "apps/web.yaml", MANIFESTS)
    _write(tmp_path, "app.js", "function (\n")
    builder = KnowledgeBaseBuilder("web@main", "https://github.com/acme/web.git", "a" * 40)
    kb = builder.process_repository(tmp_path, exclude_patterns=[])
    assert kb.metadata["parse_failures"] == 1
    assert kb.kind == "code"
    assert not [c for c in kb.components if c.type == "resource"]
    rebuilt = KnowledgeBaseBuilder("web@main", "https://github.com/acme/web.git", "b" * 40
    ).process_incremental(
        tmp_path, kb, [ChangedFile(path="apps/web.yaml", change_type="modified")], []
    )
    assert rebuilt.kind == "code" and not rebuilt.components


# --- final review: the workload gate ignores Terraform, fixtures and tooling ------------


def _chart_repo(root: Path) -> None:
    _chart(root, "app", "name: web\n", MANIFESTS)


def test_a_terraform_and_helm_repo_gets_its_workloads(tmp_path: Path) -> None:
    _chart_repo(tmp_path)
    _write(tmp_path, "tf/main.tf", 'resource "aws_s3_bucket" "b" {\n  bucket = "b"\n}\n')
    kb = KnowledgeBaseBuilder(SPACE, "https://github.com/acme/deploy.git", "a" * 40
    ).process_repository(tmp_path, exclude_patterns=[])
    assert kb.metadata["workload_components"] > 0
    assert kb.metadata["workload_pass_skipped"] is None
    assert kb.kind == "infra"


def test_a_chart_repo_with_a_tooling_script_gets_its_workloads(tmp_path: Path) -> None:
    _chart_repo(tmp_path)
    _write(tmp_path, "scripts/bump.py", "def bump():\n    return 1\n")
    kb = KnowledgeBaseBuilder(SPACE, "https://github.com/acme/deploy.git", "a" * 40
    ).process_repository(tmp_path, exclude_patterns=[])
    assert kb.metadata["workload_components"] > 0
    assert kb.metadata["workload_pass_skipped"] is None
    # The script's function is a non-infra component, so the space is `code`: the
    # kind rule is unchanged, and that is the honest answer for a repo with code.
    assert kb.kind == "code"


def test_a_chart_beside_application_code_skips_the_pass_and_says_why(tmp_path: Path) -> None:
    _chart_repo(tmp_path)
    _write(tmp_path, "src/app.js", "function main() { return 1; }\n")
    _write(tmp_path, "tests/app.test.js", "function t() { return 1; }\n")
    kb = KnowledgeBaseBuilder(SPACE, "https://github.com/acme/web.git", "a" * 40
    ).process_repository(tmp_path, exclude_patterns=[])
    assert kb.metadata["workload_components"] == 0
    assert kb.metadata["workload_pass_skipped"] == "1 code files, e.g. src/app.js"
    assert kb.kind == "code"
    rebuilt = KnowledgeBaseBuilder(SPACE, "https://github.com/acme/web.git", "b" * 40
    ).process_incremental(
        tmp_path, kb, [ChangedFile(path="app/values.yaml", change_type="modified")], []
    )
    assert rebuilt.metadata["workload_pass_skipped"] == "1 code files, e.g. src/app.js"
