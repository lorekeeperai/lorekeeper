"""Against the real estate: `ts-infra`'s own configuration layer
folded into its components by the code the ingest runs - the production builder,
`read_configuration` and `apply_inferred_overlay`, in that order.

Every templated Deployment image folds to `codewisdom/<svc>:<tag>` from the
`image_registry` default and the literal `image_tags` map; the namespace folds from
`var.namespace` and is declared (kind `namespace`); `ts-${each.key}` is not folded; the
`var.independent_db` gate is recorded as profile alternatives, never as a value; and no
sensitive variable's value is anywhere in any overlay. Skips without
``LOREKEEPER_CORPUS_DIR`` like the rest of this directory.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.ingestion.inferred_overlay import (InferredOverlayStats,
    apply_inferred_overlay,
)
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.models.schema import Component, KnowledgeBase, SpaceConfiguration

from .corpora import Corpus

pytestmark = [pytest.mark.corpus]


@pytest.fixture(scope="module")
def folded(
    train_ticket: Corpus, ts_infra_root: Path
) -> tuple[KnowledgeBase, SpaceConfiguration, InferredOverlayStats, list[str]]:
    (member,) = train_ticket.members
    excludes = list(train_ticket.exclude)
    builder = KnowledgeBaseBuilder(member.space_id, member.clone_url, member.pinned_sha)
    kb = builder.process_repository(ts_infra_root, exclude_patterns=excludes)
    provisioned_before = list(kb.provisions)
    configuration = read_configuration(
        ts_infra_root, excludes, space_id=member.space_id, commit_sha=member.pinned_sha
    )
    stats = apply_inferred_overlay(
        kb,
        configuration,
        member.pinned_sha,
        repo_path=ts_infra_root,
        exclude_patterns=excludes,
    )
    return kb, configuration, stats, provisioned_before


def _qn(kb: KnowledgeBase, qualified: str) -> Component:
    return next(c for c in kb.components if c.qualified_name == qualified)


def test_every_templated_deployment_image_folds(folded, ts_infra_root):
    kb, _, _, _ = folded
    tags = dict(
        re.findall(r'"(ts-[a-z0-9-]+)"\s*=\s*"([^"]+)"', (ts_infra_root / "images.tf").read_text())
    )
    deployments = [
        c for c in kb.components if c.qualified_name.startswith("kubernetes_deployment.ts_")
    ]
    templated = [
        c for c in deployments if c.qualified_name != "kubernetes_deployment.ts_voucher_service_v2"
    ]
    assert len(templated) == 46  # the 46 hand-written Deployments (TD30)
    for deployment in templated:
        assert deployment.evaluated is not None, deployment.qualified_name
        assert deployment.evaluated.provenance.source == "inferred"
        ((key, image),) = deployment.evaluated.values.items()
        service = re.fullmatch(r"container\[(ts-[a-z0-9-]+)\]\.image", key).group(1)
        assert image == f"codewisdom/{service}:{tags[service]}"
    order = _qn(kb, "kubernetes_deployment.ts_order_service").evaluated
    assert order is not None
    assert order.values == {
        "container[ts-order-service].image": "codewisdom/ts-order-service:1.0.1"
    }
    # The fault-injection variant pins a literal image: `ast`, nothing to infer.
    assert _qn(kb, "kubernetes_deployment.ts_voucher_service_v2").evaluated.values == {}


def test_the_namespace_folds_and_is_declared(folded):
    kb, _, _, _ = folded
    namespace = _qn(kb, "kubernetes_namespace.train_ticket")
    assert namespace.declares == {"namespace": ["train-ticket"]}
    assert namespace.evaluated is not None
    assert namespace.evaluated.values == {"metadata.name": "train-ticket"}
    assert namespace.evaluated.declared_identities == ["train-ticket"]
    assert namespace.evaluated.inferred_from == {
        "metadata.name": [{"variable": "var.namespace", "file": "variables.tf", "precedence": "0"}]
    }


def test_each_key_is_left_to_the_plan_and_the_gate_is_an_alternative(folded):
    kb, _, _, _ = folded
    per_service = _qn(kb, "helm_release.service_mysql")
    assert per_service.declares is None  # `ts-${each.key}`: no identity invented
    assert per_service.evaluated is not None and per_service.evaluated.values == {}
    gates = {
        (e["value"], e["profile"], e["variable"])
        for e in per_service.evaluated.alternatives["for_each"]
    }
    assert {
        ("true", "all", "var.independent_db"),
        ("false", "quickstart", "var.independent_db"),
    } <= gates
    tsdb = _qn(kb, "helm_release.tsdb")
    # literal, the extractor's; U6 declares the database-chart release as a
    # database beside its service.
    assert tsdb.declares == {"service": ["tsdb"], "database": ["tsdb"]}
    assert tsdb.evaluated is not None and tsdb.evaluated.values == {}
    assert {("true", "all"), ("false", "quickstart")} <= {
        (e["value"], e["profile"]) for e in tsdb.evaluated.alternatives["count"]
    }
    secret = _qn(kb, "kubernetes_secret.service_mysql")
    assert secret.evaluated is None


def test_the_provisioned_names_do_not_move(folded):
    kb, _, stats, before = folded
    # 68 -> 70: the local nacos chart's two Services.
    assert kb.provisions == before and len(before) == 70
    assert (stats.identities, stats.failures) == (1, 0)


def _withheld_variables(root: Path) -> list[str]:
    """Every ts-infra variable D2 names a secret or that is `sensitive = true`, read off the
    checkout itself - independent of U2's rows and of the pass under test."""
    from lorekeeper.ingestion.configuration.secrets import is_secret_key

    found: set[str] = set()
    for path in root.rglob("*.tf"):
        if ".terraform" in path.parts:
            continue
        text = path.read_text()
        for match in re.finditer(r'variable\s+"([^"]+)"\s*\{(.*?)\n\}', text, re.DOTALL):
            name, body = match.group(1), match.group(2)
            if re.search(r"\bsensitive\s*=\s*true\b", body) or is_secret_key(f"var.{name}"):
                found.add(name)
    return sorted(found)


def test_no_withheld_variable_reaches_any_overlay(folded, ts_infra_root):
    """Non-vacuous: the withheld variables exist (the four passwords at least), and none of
    them is a reference any overlay resolved - not in `values`, `alternatives` or
    `inferred_from`."""
    kb, configuration, _, _ = folded
    withheld = _withheld_variables(ts_infra_root)
    assert {"mysql_password", "mysql_replication_password", "nacos_db_password"} <= set(withheld)
    overlays = [c.evaluated for c in kb.components if c.evaluated is not None]
    resolved = {
        entry["variable"]
        for o in overlays
        for table in (o.inferred_from or {}, o.alternatives or {})
        for entries in table.values()
        for entry in entries
        if "variable" in entry
    }
    assert "var.namespace" in resolved and "var.image_registry" in resolved  # the probe sees
    for name in withheld:
        assert f"var.{name}" not in resolved, name
    # Nor is any withheld variable's name inside a value written.
    values = json.dumps([o.values for o in overlays] + [o.alternatives for o in overlays])
    for name in withheld:
        assert name not in values, name
    # U2 denied every one of them, which is why the scope never held them.
    denied = {r.key for r in configuration.rows if r.denied}
    assert {f"var.{name}" for name in withheld} <= denied
