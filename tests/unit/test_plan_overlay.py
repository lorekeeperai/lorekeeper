"""The evaluated-output overlay - `terraform show -json` as enrichment, never as graph.

Source tells you the shape; only evaluation tells you the values. The overlay
attaches what a plan or state file evaluated to the components the extractor
already emitted, stamped with a provenance whose `source` is `tool` (neither
`ast`, `heuristic`, `llm` nor `human`), and it is held to three rules the design
record's §3.10 states:

- **an operator-supplied artefact, never a run.** Lorekeeper reads the JSON the
  operator produced with their own credentials; it never executes `terraform`;
- **overlay, not graph.** No node and no edge is created: an unmatched address is
  counted, and a `count` / `for_each` instance is recorded on its declaration's
  overlay, never as a node (TD11);
- **byte-identical without it.** A knowledge base built with no artefact is
  exactly what the extractor wrote.

What the overlay does change: the embedding input (so `components_to_embed`
re-embeds exactly the components whose values arrived) and the declared
identities - a topic, gateway or service whose name was interpolated in source
declares its evaluated name (TD24's deferral, closed here).
"""

from __future__ import annotations

import json
from pathlib import Path

from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.plan_overlay import (
    OverlayStats,
    apply_plan_overlay,
    iter_plan_resources,
    load_plan,
    split_instance_index,
)
from lorekeeper.models.schema import KnowledgeBase
from lorekeeper.storage.embeddings import embedding_text

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
INFRA = "infra@main"
SHA = "a" * 40


def _infra() -> KnowledgeBase:
    return KnowledgeBaseBuilder(INFRA, "https://github.com/acme/infra.git", SHA).process_repository(
        FIXTURES / "terraform", exclude_patterns=[]
    )


def _plan() -> dict:
    return load_plan(FIXTURES / "terraform" / "plan.json")


def _by_qn(kb: KnowledgeBase):
    return {c.qualified_name: c for c in kb.components}


# --- reading the artefact --------------------------------------------------------------


def test_the_plan_walk_yields_every_resource_with_its_module_path():
    rows = list(iter_plan_resources(_plan()))
    by_address = {r.address: r for r in rows}
    assert by_address["aws_route53_record.payments"].module_path == []
    assert by_address["module.vpc.aws_vpc.main"].module_path == ["vpc"]
    assert by_address["module.vpc.data.aws_ami.al2023"].mode == "data"
    assert by_address['module.vpc.aws_subnet.private["eu-west-1a"]'].index == "eu-west-1a"
    assert len(rows) == 9


def test_an_instance_address_splits_into_its_declaration_and_index():
    assert split_instance_index('aws_subnet.private["eu-west-1a"]') == (
        "aws_subnet.private",
        "eu-west-1a",
    )
    assert split_instance_index("aws_instance.web[0]") == ("aws_instance.web", "0")
    assert split_instance_index("aws_vpc.main") == ("aws_vpc.main", None)


# --- attaching values --------------------------------------------------------------------


def test_root_and_child_module_resources_receive_their_evaluated_values():
    kb = _infra()
    stats = apply_plan_overlay(kb, _plan(), plan_root="envs/prod", commit_sha=SHA)
    assert isinstance(stats, OverlayStats)
    comps = _by_qn(kb)
    record = comps["envs.prod.aws_route53_record.payments"].evaluated
    assert record is not None
    assert record.values["name"] == "payments.acme.internal"
    assert record.provenance.source == "tool" and record.provenance.commit_sha == SHA
    # module.vpc follows the local module call to modules/vpc.
    vpc = comps["modules.vpc.aws_vpc.main"].evaluated
    assert (
        vpc is not None
        and vpc.values["id"] == "vpc-0123"
        and vpc.values["cidr_block"] == "10.0.0.0/16"
    )
    ami = comps["modules.vpc.data.aws_ami.al2023"].evaluated
    assert ami is not None and ami.values["id"] == "ami-0fedcba"
    assert stats.matched == 7 and stats.unmatched_addresses == ["module.shared_vpc.aws_vpc.this"]


def test_instances_are_recorded_on_the_declaration_never_as_nodes():
    kb = _infra()
    before = len(kb.components)
    edges_before = (dict(kb.references), dict(kb.contains))
    apply_plan_overlay(kb, _plan(), plan_root="envs/prod", commit_sha=SHA)
    subnet = _by_qn(kb)["modules.vpc.aws_subnet.private"].evaluated
    assert subnet is not None and subnet.instances == ["eu-west-1a", "eu-west-1b"]
    # The first instance's scalar values stand for the declaration; the rest are named.
    assert subnet.values["id"] == "subnet-a"
    assert len(kb.components) == before
    assert (dict(kb.references), dict(kb.contains)) == edges_before


def test_only_short_scalar_values_are_kept():
    kb = _infra()
    apply_plan_overlay(kb, _plan(), plan_root="envs/prod", commit_sha=SHA)
    record = _by_qn(kb)["envs.prod.aws_route53_record.payments"].evaluated
    assert "records" not in record.values, "a list is not a value an operator greps for"
    remote = _by_qn(kb)["envs.prod.data.terraform_remote_state.dns"].evaluated
    assert (
        remote is not None and "outputs" not in remote.values and remote.values["backend"] == "s3"
    )


# --- the declared identities gain evaluated names ------------------------------------------


def test_an_interpolated_topic_name_declares_its_evaluated_value():
    kb = _infra()
    assert kb.topics == ["order-events"]
    apply_plan_overlay(kb, _plan(), plan_root="envs/prod", commit_sha=SHA)
    queue = _by_qn(kb)["modules.vpc.aws_sqs_queue.orders"]
    assert queue.declares == {"topic": ["prod-payments-orders"]}
    assert queue.evaluated is not None and queue.evaluated.declared_identities == [
        "prod-payments-orders"
    ]
    assert kb.topics == ["order-events", "prod-payments-orders"]
    # A literal name already declared is not declared twice.
    assert _by_qn(kb)["modules.vpc.aws_sns_topic.order_events"].declares == {
        "topic": ["order-events"]
    }


# --- what the overlay touches and what it does not ----------------------------------------


def test_the_embedding_input_changes_only_for_components_with_values():
    kb = _infra()
    before = {c.id: embedding_text(c) for c in kb.components}
    apply_plan_overlay(kb, _plan(), plan_root="envs/prod", commit_sha=SHA)
    after = {c.id: embedding_text(c) for c in kb.components}
    changed = {cid for cid in before if before[cid] != after[cid]}
    assert f"{INFRA}::modules.vpc.aws_vpc.main" in changed
    assert f"{INFRA}::modules.vpc.aws_sns_topic.order_events" not in changed
    assert "vpc-0123" in after[f"{INFRA}::modules.vpc.aws_vpc.main"]


def test_without_an_artefact_the_knowledge_base_is_byte_identical():
    kb = _infra()
    baseline = kb.model_dump_json(exclude_none=True)
    stats = apply_plan_overlay(
        kb, {"values": {"root_module": {}}}, plan_root="envs/prod", commit_sha=SHA
    )
    assert stats.matched == 0
    assert kb.model_dump_json(exclude_none=True) == baseline
    assert '"evaluated"' not in baseline


def test_a_plan_file_uses_planned_values_and_a_bad_root_matches_nothing(tmp_path: Path):
    plan = _plan()
    planned = {"format_version": "1.2", "planned_values": plan["values"]}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(planned))
    kb = _infra()
    stats = apply_plan_overlay(kb, load_plan(path), plan_root="envs/prod", commit_sha=SHA)
    assert stats.matched == 7
    kb = _infra()
    stats = apply_plan_overlay(kb, load_plan(path), plan_root="envs/staging", commit_sha=SHA)
    assert stats.matched == 0 and len(stats.unmatched_addresses) == 9
