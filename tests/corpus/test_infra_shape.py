"""The infra ↔ code corpus: the `ts-infra` repository builds as an infra space.

`tests/fixtures/terraform/` is a constructed fixture; `ts-infra` (example/ts-infra, the
estate's 48th member) is a rendering of a real deployment topology (train-ticket @ 313886e9,
`make deploy DeployArgs="--all"`). This pins the shape the benchmark probe measures - the 46
against it with synthetic code spaces, including the design's first hazard: a Deployment
named `ts-order-service` must never make the infra space an HTTP target for that name.

This was the hermetic twin over the `terraform/` rendering tracked in this repo until
2026-10-08; the rendering left the repo when the repository became the member, so the file
moved here and reads the member checkout (`ts_infra_root`), skipping without
``LOREKEEPER_CORPUS_DIR`` like the rest of this directory. `test_infra_corpus.py` beside it is
the cross-check against the monorepo's own `ts-*` directories and manifests.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from lorekeeper.cli import _link_spaces, provisioned_by_annotations
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.models.schema import Component, KnowledgeBase, SpaceDeclarations

pytestmark = [pytest.mark.corpus]

# The member's space: its own default branch, not the estate's `master` (see corpora.Member).
INFRA = "ts-infra@main"

# repos.txt of the multirepo estate minus ts-common (a library, deployed nowhere).
SERVICES = (
    "ts-admin-basic-info-service",
    "ts-admin-order-service",
    "ts-admin-route-service",
    "ts-admin-travel-service",
    "ts-admin-user-service",
    "ts-assurance-service",
    "ts-auth-service",
    "ts-avatar-service",
    "ts-basic-service",
    "ts-cancel-service",
    "ts-config-service",
    "ts-consign-price-service",
    "ts-consign-service",
    "ts-contacts-service",
    "ts-delivery-service",
    "ts-execute-service",
    "ts-food-delivery-service",
    "ts-food-service",
    "ts-gateway-service",
    "ts-inside-payment-service",
    "ts-news-service",
    "ts-notification-service",
    "ts-order-other-service",
    "ts-order-service",
    "ts-payment-service",
    "ts-preserve-other-service",
    "ts-preserve-service",
    "ts-price-service",
    "ts-rebook-service",
    "ts-route-plan-service",
    "ts-route-service",
    "ts-seat-service",
    "ts-security-service",
    "ts-station-food-service",
    "ts-station-service",
    "ts-ticket-office-service",
    "ts-train-food-service",
    "ts-train-service",
    "ts-travel-plan-service",
    "ts-travel-service",
    "ts-travel2-service",
    "ts-ui-dashboard",
    "ts-user-service",
    "ts-verification-code-service",
    "ts-voucher-service",
    "ts-wait-order-service",
)


def _tf(name: str) -> str:
    return name.replace("-", "_")


@pytest.fixture(scope="module")
def builder() -> KnowledgeBaseBuilder:
    return KnowledgeBaseBuilder(INFRA, "https://github.com/example/ts-infra.git", "0" * 40)


@pytest.fixture(scope="module")
def infra(builder: KnowledgeBaseBuilder, ts_infra_root: Path) -> KnowledgeBase:
    return builder.process_repository(ts_infra_root, exclude_patterns=[".terraform", ".git"])


def _code_space(space_id: str, service_name: str | None, path: str) -> KnowledgeBase:
    qn = f"route:GET:{path}"
    return KnowledgeBase(
        space_id=space_id,
        repo_url=f"https://github.com/FudanSELab/{space_id.split('@')[0]}.git",
        commit_sha="d" * 40,
        service_name=service_name,
        components=[
            Component(
                id=f"{space_id}::{qn}",
                type="route",
                name=f"GET {path}",
                qualified_name=qn,
                file_path="Controller.java",
                start_line=1,
                language="java",
                space_id=space_id,
                framework="spring",
            )
        ],
    )


# --- the space ---------------------------------------------------------------------------


def test_the_corpus_is_an_infra_space_and_every_file_parses(
    builder: KnowledgeBaseBuilder, infra: KnowledgeBase, ts_infra_root: Path
):
    assert infra.kind == "infra"
    assert builder.degraded_files == 0
    # Source files only: a `terraform init` in the checkout leaves provider and module
    # copies under .terraform/, which the builder excludes and this count must too.
    tf_files = [p for p in ts_infra_root.rglob("*.tf") if ".terraform" not in p.parts]
    assert len(tf_files) == 27
    by_type: dict[str, int] = {}
    for component in infra.components:
        by_type[component.type] = by_type.get(component.type, 0) + 1
    # 27 variables, one more than the terraform/ rendering: mysql_replication_password.
    # 154 -> 171 resources: the workload gate no longer counts .tf
    # files as code, so the 17 workloads of the three local charts the Terraform installs
    # (charts/mysql, charts/nacos, charts/rabbitmq) are read too.
    assert by_type == {"module": 5, "resource": 171, "variable": 27, "output": 8, "module_call": 4}


def test_every_service_is_provisioned_by_one_literal_deployment_and_one_service(
    infra: KnowledgeBase,
):
    ts_names = {p for p in infra.provisions if p.startswith("ts-")}
    # The fault-injection revision is the only other ts-* name, and it is not a code space.
    assert ts_names == set(SERVICES) | {"ts-voucher-service-v2"}
    by_qn = {c.qualified_name: c for c in infra.components}
    for service in SERVICES:
        deployment = by_qn[f"kubernetes_deployment.{_tf(service)}"]
        exposed = by_qn[f"kubernetes_service.{_tf(service)}"]
        assert deployment.declares == {"service": [service]}, service
        assert exposed.declares == {"service": [service]}, service
        assert (
            deployment.file_path.startswith("services-")
            and deployment.file_path == exposed.file_path
        )


def test_the_non_service_provisions_are_the_platform_and_observability_names(
    infra: KnowledgeBase,
):
    """The negative population the probe counts apart: names no code space declares."""
    others = sorted(set(infra.provisions) - set(SERVICES) - {"ts-voucher-service-v2"})
    assert others == [
        "alertmanager",
        "alertsnitch",
        "alertsnitch-mysql",
        "elasticsearch",
        "elasticsearch-logging",
        "grafana",
        "grafana-core",
        "jaeger",
        "jaeger-collector",
        "jaeger-query",
        "kibana-logging",
        "kube-state-metrics",
        "nacos",
        "nacos-headless",  # the local nacos chart's own Services
        "nacos-server",
        "nacosdb",
        "node-exporter",
        "prometheus",
        "rabbitmq",
        "skywalking",
        "skywalking-ui",
        "tsdb",
        "zipkin",
    ]


def test_the_queues_are_topics_and_nothing_is_a_gateway(infra: KnowledgeBase):
    assert infra.topics == ["email", "food_delivery"]
    assert infra.gateways == []
    by_qn = {c.qualified_name: c for c in infra.components}
    assert by_qn["rabbitmq_queue.email"].declares == {"topic": ["email"]}
    assert by_qn["rabbitmq_queue.food_delivery"].declares == {"topic": ["food_delivery"]}


def test_for_each_declarations_declare_nothing(infra: KnowledgeBase):
    """TD30: the shell-loop-rendered releases and Secrets are `for_each`, so their computed
    names are not provisions - the population the evaluated overlay exists to evaluate."""
    by_qn = {c.qualified_name: c for c in infra.components}
    assert by_qn["helm_release.service_mysql"].declares is None
    assert by_qn["kubernetes_secret.service_mysql"].declares is None
    assert not any(p.startswith("ts-") and p.endswith("-mysql") for p in infra.provisions)


def test_the_optional_stacks_are_local_modules(infra: KnowledgeBase):
    modules = sorted(c.qualified_name for c in infra.components if c.type == "module")
    assert modules == [
        "[root]",
        "modules.efk",
        "modules.jaeger",
        "modules.prometheus",
        "modules.skywalking",
    ]
    for name in ("prometheus", "skywalking", "jaeger", "efk"):
        targets = {t.split("::", 1)[1] for t in infra.references.get(f"{INFRA}::module.{name}", [])}
        assert f"modules.{name}" in targets, name  # TD15: the call REFERENCES the directory


def test_service_ports_match_the_manifests(ts_infra_root: Path):
    """The container port is nested too deep for the extractor to read; pin it textually so a
    regenerated file cannot silently move a port the code answers on."""
    expected = {
        "ts-order-service": 12031,
        "ts-gateway-service": 18888,
        "ts-ui-dashboard": 8080,
        "ts-auth-service": 12340,
        "ts-food-delivery-service": 18957,
        "ts-wait-order-service": 17525,
        "ts-avatar-service": 17001,
        "ts-voucher-service": 16101,
        "ts-train-food-service": 19999,
    }
    text = "\n".join(p.read_text() for p in sorted(ts_infra_root.glob("services-*.tf")))
    for service, port in expected.items():
        block = re.search(
            rf'resource "kubernetes_deployment" "{_tf(service)}" \{{.*?container_port = (\d+)',
            text,
            re.DOTALL,
        )
        assert block and int(block.group(1)) == port, service


# --- the join (TD27) against the real corpus ------------------------------------------------


def test_a_code_space_receives_its_deployment_and_service_as_annotations(infra: KnowledgeBase):
    order = _code_space("ts-order-service@master", "ts-order-service", "/api/v1/orderservice/order")
    common = _code_space("ts-common@master", None, "/none")
    news = _code_space("ts-news-service@master", "TS-News-Service", "/news-service/news")
    notes = provisioned_by_annotations(
        infra, {kb.space_id: SpaceDeclarations.of(kb) for kb in (order, common, news)}
    )
    assert {(n.from_id, n.to_space) for n in notes} == {
        (f"{INFRA}::kubernetes_deployment.ts_order_service", "ts-order-service@master"),
        (f"{INFRA}::kubernetes_service.ts_order_service", "ts-order-service@master"),
        (f"{INFRA}::kubernetes_deployment.ts_news_service", "ts-news-service@master"),
        (f"{INFRA}::kubernetes_service.ts_news_service", "ts-news-service@master"),
    }


class _CountingStorage:
    def __init__(self, kbs: dict[str, KnowledgeBase]):
        self._kbs = kbs
        self.kb_reads: list[str] = []

    def read_knowledge_base(self, space_id: str) -> KnowledgeBase | None:
        self.kb_reads.append(space_id)
        return self._kbs.get(space_id)

    def read_declarations(self, space_id: str) -> SpaceDeclarations | None:
        kb = self._kbs.get(space_id)
        return None if kb is None else SpaceDeclarations.of(kb)

    def read_cross_repo_edges(self, space_id: str) -> None:
        return None


def test_a_call_to_a_provisioned_name_resolves_to_the_code_space_not_the_infra_space(
    infra: KnowledgeBase,
):
    """The design's first hazard, on the real corpus: ts-infra provisions `ts-order-service`
    and a code space IS `ts-order-service`. The HTTP join must land on the code space and
    must not even open the infra space for it."""
    order = _code_space("ts-order-service@master", "ts-order-service", "/api/v1/orderservice/order")
    storage = _CountingStorage({INFRA: infra, order.space_id: order})
    call = ClientCall(
        space_id="ts-preserve-service@master",
        caller_qualified_name="preserve.service.PreserveServiceImpl.createOrder",
        method="GET",
        url_pattern="http://ts-order-service:12031/api/v1/orderservice/order",
        file_path="PreserveServiceImpl.java",
        line=1,
        client_type="RestTemplate",
        caller_component_id="ts-preserve-service@master::preserve.service.PreserveServiceImpl.createOrder",
    )
    edges, _, _ = _link_spaces(
        storage,
        ["ts-preserve-service@master", order.space_id, INFRA],
        caller_space_id="ts-preserve-service@master",
        client_calls=[call],
        symbol_imports=[],
    )
    assert edges is not None
    assert [e.to_id for e in edges.edges if e.edge_type == "CALLS_REMOTE"] == [
        "ts-order-service@master::route:GET:/api/v1/orderservice/order"
    ]
    assert INFRA not in storage.kb_reads
