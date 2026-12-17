"""Against the real estate: the databases `ts-infra` provisions
without a plan, read by the code the ingest runs.

Two by the chart rule (R35: `${path.module}/charts/mysql` read by its final segment) -
the shared `tsdb` and Nacos's own `nacosdb` - and three by the Service rule in the
observability modules. The 46 Services in front of the train-ticket workloads declare
none: their names end in `-service` and their ports are application ports. The 27
per-service releases name themselves `ts-${each.key}`, so they wait for a plan. Skips
without ``LOREKEEPER_CORPUS_DIR`` like the rest of this directory.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.models.schema import KnowledgeBase

from .corpora import Corpus

pytestmark = [pytest.mark.corpus]


@pytest.fixture(scope="module")
def kb(train_ticket: Corpus, ts_infra_root: Path) -> KnowledgeBase:
    (member,) = train_ticket.members
    builder = KnowledgeBaseBuilder(member.space_id, member.clone_url, member.pinned_sha)
    return builder.process_repository(ts_infra_root, exclude_patterns=list(train_ticket.exclude))


def _databases(kb: KnowledgeBase) -> dict[str, list[str]]:
    return {
        c.qualified_name: c.declares["database"]
        for c in kb.components
        if c.declares and "database" in c.declares
    }


def test_ts_infra_declares_exactly_the_measured_databases(kb):
    assert kb.databases_provisioned == [
        "alertsnitch-mysql",
        "elasticsearch",
        "elasticsearch-logging",
        "nacosdb",
        "tsdb",
    ]
    assert _databases(kb) == {
        "helm_release.tsdb": ["tsdb"],
        "helm_release.nacosdb": ["nacosdb"],
        "modules.prometheus.kubernetes_service.alertsnitch_mysql": ["alertsnitch-mysql"],
        "modules.efk.kubernetes_service.elasticsearch_logging": ["elasticsearch-logging"],
        "modules.skywalking.kubernetes_service.elasticsearch": ["elasticsearch"],
    }


def test_no_workload_service_and_no_unplanned_release_declares_a_database(kb):
    databases = _databases(kb)
    # The root module's Services are the 46 in front of the workloads (TD30).
    workload_services = [
        c for c in kb.components if c.qualified_name.startswith("kubernetes_service.")
    ]
    assert len(workload_services) == 46
    assert not [c.qualified_name for c in workload_services if c.qualified_name in databases]
    assert "helm_release.service_mysql" not in databases
    assert "helm_release.rabbitmq" not in databases  # a broker, a service only


def test_a_database_release_is_still_one_provisioned_name(kb):
    # Two kinds, one name: `infra.provisioned_names` holds at 70 (68 + the local nacos
    # chart's nacos-headless / nacos-server).
    assert len(kb.provisions) == 70
    assert {"tsdb", "nacosdb"} <= set(kb.provisions)
