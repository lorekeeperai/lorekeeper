"""Terraform's own configuration applied to its expressions.

U2 reads the configuration layer (defaults, tfvars, profile var files, literal
locals) into rows; this pass folds the identity and value expressions of the infra
components through it - ``"${var.image_registry}/ts-order-service"`` becomes
``codewisdom/ts-order-service`` stamped ``source: inferred``. The rules under test:

- a partial fold is no fold: one hole the layer cannot fill and nothing is written;
- a profile-only variable yields one value per alternative, never a value or an
  identity;
- ``each.key``, ``count.index``, ``data.`` / resource attributes, functions outside
  the whitelist and ``sensitive`` variables stop the fold - they are the plan's;
- a plan's ``tool`` value replaces an inferred one; without a plan the inferred one
  stands.
"""

from __future__ import annotations

from pathlib import Path
from typing import get_args

from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.ingestion.inferred_overlay import (InferredOverlayStats,
    apply_inferred_overlay,
)
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.plan_overlay import apply_plan_overlay
from lorekeeper.models.schema import Component, KnowledgeBase, ProvenanceSource
from lorekeeper.storage.embeddings import embedding_text

SPACE = "infra@main"
SHA = "f" * 40


def _build(root: Path, files: dict[str, str]) -> tuple[KnowledgeBase, InferredOverlayStats]:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    kb = KnowledgeBaseBuilder(SPACE, "file:///infra", SHA).process_repository(
        root, exclude_patterns=[]
    )
    configuration = read_configuration(root, [], space_id=SPACE, commit_sha=SHA)
    stats = apply_inferred_overlay(kb, configuration, SHA, repo_path=root)
    return kb, stats


def _qn(kb: KnowledgeBase, qualified: str) -> Component:
    return next(c for c in kb.components if c.qualified_name == qualified)


DEPLOYMENT = """
variable "image_registry" {
  default = "codewisdom"
}
variable "image_tags" {
  type = map(string)
  default = {
    "ts-order-service" = "1.0.1"
  }
}
resource "kubernetes_deployment" "ts_order_service" {
  metadata {
    name = "ts-order-service"
  }
  spec {
    template {
      spec {
        container {
          name  = "ts-order-service"
          image = "${var.image_registry}/ts-order-service:${var.image_tags["ts-order-service"]}"
        }
      }
    }
  }
}
"""


def test_the_vocabulary_names_inferred():
    assert "inferred" in get_args(ProvenanceSource)


def test_an_image_folds_from_the_default_and_a_literal_map(tmp_path):
    kb, stats = _build(tmp_path, {"main.tf": DEPLOYMENT})
    evaluated = _qn(kb, "kubernetes_deployment.ts_order_service").evaluated
    assert evaluated is not None
    assert evaluated.values == {
        "container[ts-order-service].image": "codewisdom/ts-order-service:1.0.1"
    }
    assert evaluated.provenance.source == "inferred"
    assert evaluated.provenance.commit_sha == SHA
    assert evaluated.instances == []
    # The literal name declared by the extractor is not re-declared by the pass.
    assert evaluated.declared_identities == []
    used = evaluated.inferred_from["container[ts-order-service].image"]
    assert {(u["variable"], u["file"], u["precedence"]) for u in used} == {
        ("var.image_registry", "main.tf", "0"),
        ("var.image_tags", "main.tf", "0"),
    }
    assert (stats.values, stats.identities, stats.alternatives) == (1, 0, 0)
    # The folded value joins the embedding input through the existing evaluated: line.
    assert "evaluated: container[ts-order-service].image=codewisdom/ts-order-service:1.0.1" in (
        embedding_text(_qn(kb, "kubernetes_deployment.ts_order_service"))
    )


def test_a_partial_fold_is_no_fold(tmp_path):
    """The map has no entry for the key: `codewisdom/ts-order-service:${...}` is never written."""
    text = DEPLOYMENT.replace('"ts-order-service" = "1.0.1"', '"ts-other" = "2.0.0"')
    kb, stats = _build(tmp_path, {"main.tf": text})
    assert _qn(kb, "kubernetes_deployment.ts_order_service").evaluated is None
    assert stats.values == 0
    assert "codewisdom/ts-order-service" not in kb.model_dump_json()


def test_a_variable_without_any_value_stops_the_fold(tmp_path):
    text = DEPLOYMENT.replace(
        'variable "image_registry" {\n  default = "codewisdom"\n}', ('variable "image_registry" {}')
    )
    kb, _ = _build(tmp_path, {"main.tf": text})
    assert _qn(kb, "kubernetes_deployment.ts_order_service").evaluated is None


NAMESPACE = """
variable "namespace" {
  default = "train-ticket"
}
resource "kubernetes_namespace" "train_ticket" {
  metadata {
    name = var.namespace
  }
}
"""


def test_a_namespace_name_folds_and_is_declared(tmp_path):
    kb, stats = _build(tmp_path, {"main.tf": NAMESPACE})
    namespace = _qn(kb, "kubernetes_namespace.train_ticket")
    assert namespace.declares == {"namespace": ["train-ticket"]}
    assert namespace.evaluated is not None
    assert namespace.evaluated.values == {"metadata.name": "train-ticket"}
    assert namespace.evaluated.declared_identities == ["train-ticket"]
    assert stats.identities == 1


def test_a_literal_namespace_is_declared_by_the_extractor(tmp_path):
    kb, stats = _build(
        tmp_path,
        {
            "main.tf": 'resource "kubernetes_namespace_v1" "ns" {\n'
            '  metadata {\n    name = "ops"\n  }\n}\n'
        },
    )
    namespace = _qn(kb, "kubernetes_namespace_v1.ns")
    assert namespace.declares == {"namespace": ["ops"]}
    assert namespace.evaluated is None  # a literal is `ast`; nothing to infer
    assert stats.values == 0


def test_a_folded_service_name_is_provisioned(tmp_path):
    kb, stats = _build(
        tmp_path,
        {
            "main.tf": 'variable "prefix" {\n  default = "ts"\n}\n'
            'resource "helm_release" "nacos" {\n  name = "${var.prefix}-nacos"\n'
            '  chart = "nacos"\n}\n'
        },
    )
    release = _qn(kb, "helm_release.nacos")
    assert release.declares == {"service": ["ts-nacos"]}
    assert release.evaluated is not None and release.evaluated.values == {"name": "ts-nacos"}
    assert kb.provisions == ["ts-nacos"]
    assert stats.identities == 1


STOPS = """
variable "prefix" {
  default = "ts"
}
locals {
  services = ["order", "route"]
}
data "aws_caller_identity" "me" {}
resource "helm_release" "per_service" {
  for_each = toset(local.services)
  name     = "${var.prefix}-${each.key}"
  chart    = "mysql"
}
resource "helm_release" "counted" {
  count = 2
  name  = "${var.prefix}-${count.index}"
  chart = "mysql"
}
resource "aws_s3_bucket" "logs" {
  bucket = "${var.prefix}-${data.aws_caller_identity.me.account_id}"
}
resource "aws_sqs_queue" "q" {
  name = "${var.prefix}-${helm_release.counted[0].name}"
}
resource "aws_sns_topic" "t" {
  name = "${var.prefix}-${md5(var.prefix)}"
}
resource "aws_sns_topic" "p" {
  name = "${path.module}/x"
}
"""


def test_each_key_count_index_references_and_unknown_functions_stop_the_fold(tmp_path):
    kb, stats = _build(tmp_path, {"main.tf": STOPS})
    for qualified in (
        "helm_release.per_service",
        "helm_release.counted",
        "aws_s3_bucket.logs",
        "aws_sqs_queue.q",
        "aws_sns_topic.t",
        "aws_sns_topic.p",
    ):
        assert _qn(kb, qualified).evaluated is None, qualified
    assert stats.values == 0 and stats.identities == 0
    assert kb.topics == []


SENSITIVE = """
variable "db_name" {
  default   = "Abcd1234"
  sensitive = true
}
resource "aws_sqs_queue" "q" {
  name = "${var.db_name}-queue"
}
resource "aws_s3_bucket" "b" {
  bucket = var.db_name
}
"""


def test_a_sensitive_variable_never_enters_any_overlay(tmp_path):
    kb, stats = _build(tmp_path, {"main.tf": SENSITIVE})
    assert _qn(kb, "aws_sqs_queue.q").evaluated is None
    assert _qn(kb, "aws_s3_bucket.b").evaluated is None
    assert (stats.values, stats.components) == (0, 0)
    # The variable's own signature is the extractor's (it renders `default`); what this
    # pass writes is the overlay, and no overlay exists anywhere in the stored KB.
    dumped = kb.model_dump_json(exclude_none=True)
    assert "Abcd1234-queue" not in dumped
    assert '"evaluated"' not in dumped


def test_a_value_carrying_userinfo_is_not_written(tmp_path):
    kb, _ = _build(
        tmp_path,
        {
            "main.tf": 'variable "base" {\n  default = "https://admin:hunter22@db.example"\n}\n'
            'resource "aws_lambda_function" "f" {\n  url = "${var.base}/x"\n}\n'
        },
    )
    assert _qn(kb, "aws_lambda_function.f").evaluated is None
    assert '"evaluated"' not in kb.model_dump_json(exclude_none=True)


def test_a_folded_value_the_scrub_would_cut_is_withheld(tmp_path):
    kb, stats = _build(
        tmp_path,
        {
            "main.tf": 'locals {\n  word = "hunter22"\n  base = "https://u:p@db.example"\n}\n'
            'resource "aws_lambda_function" "f" {\n'
            '  url = "https://admin:${local.word}@db.example"\n}\n'
            'resource "aws_lambda_function" "g" {\n  url = "${local.base}/x"\n}\n'
        },
    )
    assert _qn(kb, "aws_lambda_function.f").evaluated is None
    assert _qn(kb, "aws_lambda_function.g").evaluated is None  # U2 scrubbed the local
    assert stats.withheld == 1


PROFILES = """
variable "registry" {}
variable "independent_db" {
  default = true
}
resource "kubernetes_deployment" "app" {
  metadata {
    name = "app"
  }
  spec {
    template {
      spec {
        container {
          name  = "app"
          image = "${var.registry}/app:1"
        }
      }
    }
  }
}
resource "helm_release" "tsdb" {
  count = var.independent_db ? 0 : 1
  name  = "tsdb"
  chart = "mysql"
}
resource "helm_release" "service_mysql" {
  for_each = var.independent_db ? toset(["order"]) : toset([])
  name     = "ts-${each.key}"
  chart    = "mysql"
}
"""


def test_a_profile_only_variable_yields_one_value_per_alternative(tmp_path):
    kb, stats = _build(
        tmp_path,
        {
            "main.tf": PROFILES,
            "all.tfvars": 'registry = "codewisdom"\nindependent_db = true\n',
            "quickstart.tfvars": 'registry = "mirror.local"\nindependent_db = false\n',
        },
    )
    app = _qn(kb, "kubernetes_deployment.app")
    assert app.evaluated is not None
    assert app.evaluated.values == {}  # never the single value
    assert app.evaluated.declared_identities == []
    assert app.evaluated.alternatives == {
        "container[app].image": [
            {"value": "codewisdom/app:1", "profile": "all", "file": "all.tfvars"},
            {"value": "mirror.local/app:1", "profile": "quickstart", "file": "quickstart.tfvars"},
        ]
    }
    assert app.declares == {"service": ["app"]}  # unchanged: no identity from an alternative
    assert "codewisdom/app:1" not in embedding_text(app)
    assert (stats.values, stats.alternatives) == (0, 3)  # app, and the two gates


def test_an_instance_gate_records_its_profile_alternatives(tmp_path):
    kb, stats = _build(
        tmp_path,
        {
            "main.tf": PROFILES,
            "all.tfvars": "independent_db = true\n",
            "quickstart.tfvars": "independent_db = false\n",
        },
    )
    gate = [
        {"value": "true", "profile": "all", "file": "all.tfvars", "variable": "var.independent_db"},
        {
            "value": "false",
            "profile": "quickstart",
            "file": "quickstart.tfvars",
            "variable": "var.independent_db",
        },
    ]
    tsdb = _qn(kb, "helm_release.tsdb")
    assert tsdb.evaluated is not None and tsdb.evaluated.alternatives == {"count": gate}
    # U6 declares a database-chart release as a database beside its service.
    assert tsdb.declares == {"service": ["tsdb"], "database": ["tsdb"]}
    per_service = _qn(kb, "helm_release.service_mysql")
    assert per_service.evaluated is not None
    assert per_service.evaluated.alternatives == {"for_each": gate}
    assert per_service.evaluated.values == {}  # `ts-${each.key}` stays the plan's
    assert per_service.declares is None
    assert stats.alternatives == 2  # tsdb, service_mysql: `registry` has no row here


PRECEDENCE = """
variable "env" {
  default = "dev"
}
resource "aws_sqs_queue" "q" {
  name = "orders-${var.env}"
}
"""


def test_precedence_is_terraforms_and_a_profile_never_wins(tmp_path):
    kb, _ = _build(
        tmp_path,
        {
            "main.tf": PRECEDENCE,
            "terraform.tfvars": 'env = "staging"\n',
            "b.auto.tfvars": 'env = "prod"\n',
            "a.auto.tfvars": 'env = "qa"\n',
            "all.tfvars": 'env = "all"\n',
            "terraform.tfvars.example": 'env = "example"\n',
        },
    )
    queue = _qn(kb, "aws_sqs_queue.q")
    # *.auto.tfvars in lexical order: b.auto.tfvars is loaded last and wins.
    assert queue.declares == {"topic": ["orders-prod"]}
    assert queue.evaluated is not None and queue.evaluated.values == {"name": "orders-prod"}
    assert queue.evaluated.alternatives is None  # the variable is not profile-only
    assert kb.topics == ["orders-prod"]


def test_a_tfvars_file_overrides_the_environment(tmp_path):
    """R49 (probe B3): Terraform reads `TF_VAR_*` first; `terraform.tfvars` overrides it."""
    kb, _ = _build(
        tmp_path,
        {
            "main.tf": PRECEDENCE,
            "terraform.tfvars": 'env = "tfvars"\n',
            ".env": "TF_VAR_env=fromenv\n",
        },
    )
    assert _qn(kb, "aws_sqs_queue.q").declares == {"topic": ["orders-tfvars"]}


def test_the_environment_overrides_a_default(tmp_path):
    kb, _ = _build(tmp_path, {"main.tf": PRECEDENCE, ".env": "TF_VAR_env=fromenv\n"})
    assert _qn(kb, "aws_sqs_queue.q").declares == {"topic": ["orders-fromenv"]}


def test_a_local_template_folds_through_the_layer(tmp_path):
    kb, _ = _build(
        tmp_path,
        {
            "main.tf": 'variable "ns" {\n  default = "train-ticket"\n}\n'
            'locals {\n  queue = "${var.ns}-events"\n  topics = { a = "alpha" }\n}\n'
            'resource "aws_sqs_queue" "q" {\n  name = upper(local.queue)\n}\n'
            'resource "aws_sns_topic" "t" {\n  name = local.topics["a"]\n}\n'
        },
    )
    assert _qn(kb, "aws_sqs_queue.q").declares == {"topic": ["TRAIN-TICKET-EVENTS"]}
    assert _qn(kb, "aws_sns_topic.t").declares == {"topic": ["alpha"]}


CHILD = """
variable "name" {
  default = "from-default"
}
resource "aws_sqs_queue" "q" {
  name = var.name
}
"""


def test_a_child_module_default_folds_only_when_no_caller_passes_it(tmp_path):
    kb, _ = _build(
        tmp_path,
        {
            "main.tf": 'module "a" {\n  source = "./modules/a"\n}\n'
            'module "b" {\n  source = "./modules/b"\n  name = "passed"\n}\n',
            "modules/a/main.tf": CHILD,
            "modules/b/main.tf": CHILD,
            # A root tfvars never reaches a child module's variable.
            "terraform.tfvars": 'name = "root-value"\n',
        },
    )
    assert _qn(kb, "modules.a.aws_sqs_queue.q").declares == {"topic": ["from-default"]}
    assert _qn(kb, "modules.b.aws_sqs_queue.q").evaluated is None


def test_the_json_syntax_folds_the_same_way(tmp_path):
    kb, _ = _build(
        tmp_path,
        {
            "variables.tf": 'variable "env" {\n  default = "dev"\n}\n',
            "main.tf.json": '{"resource": {"aws_sqs_queue": {"q": {"name": "orders-${var.env}"}}}}',
        },
    )
    queue = _qn(kb, "aws_sqs_queue.q")
    assert queue.evaluated is not None and queue.evaluated.values == {"name": "orders-dev"}
    # The JSON extractor declares the template as written (`orders-${var.env}`) - a
    # language-tier defect outside this unit; the fold adds the evaluated name beside it.
    assert "orders-dev" in (queue.declares or {})["topic"]


def test_a_second_pass_replaces_the_first(tmp_path):
    """Incremental ingest: carried components keep their overlay; a re-run must not duplicate."""
    kb, _ = _build(tmp_path, {"main.tf": NAMESPACE})
    configuration = read_configuration(tmp_path, [], space_id=SPACE, commit_sha=SHA)
    apply_inferred_overlay(kb, configuration, SHA, repo_path=tmp_path)
    namespace = _qn(kb, "kubernetes_namespace.train_ticket")
    assert namespace.declares == {"namespace": ["train-ticket"]}
    assert namespace.evaluated is not None
    assert namespace.evaluated.declared_identities == ["train-ticket"]


def test_the_pass_never_raises(tmp_path, monkeypatch):
    import lorekeeper.ingestion.inferred_overlay as module

    def boom(*args, **kwargs):
        raise RuntimeError("reader bug")

    monkeypatch.setattr(module, "_fold_component", boom)
    kb, stats = _build(tmp_path, {"main.tf": NAMESPACE})
    assert stats.failures == 1
    assert _qn(kb, "kubernetes_namespace.train_ticket").evaluated is None


def test_an_unreadable_file_is_counted(tmp_path):
    kb, stats = _build(tmp_path, {"main.tf": NAMESPACE, "broken.tf.json": "{not json"})
    assert stats.failures == 1
    assert _qn(kb, "kubernetes_namespace.train_ticket").declares == {"namespace": ["train-ticket"]}


# --- the plan replaces an inferred value ------------------------------------------------


def _namespace_plan(name: str) -> dict:
    return {
        "values": {
            "root_module": {
                "resources": [
                    {
                        "address": "kubernetes_namespace.train_ticket",
                        "mode": "managed",
                        "type": "kubernetes_namespace",
                        "name": "train_ticket",
                        "values": {"id": name, "metadata": [{"name": name}]},
                    }
                ]
            }
        }
    }


def test_a_plan_replaces_the_inferred_value(tmp_path):
    kb, _ = _build(tmp_path, {"main.tf": NAMESPACE})
    apply_plan_overlay(kb, _namespace_plan("prod-tt"), plan_root="", commit_sha="b" * 40)
    namespace = _qn(kb, "kubernetes_namespace.train_ticket")
    assert namespace.evaluated is not None
    assert namespace.evaluated.provenance.source == "tool"
    assert namespace.evaluated.values == {"id": "prod-tt"}
    assert namespace.evaluated.alternatives is None
    # The inferred identity is retracted, never left beside the plan's.
    assert namespace.declares == {"namespace": ["prod-tt"]}
    assert namespace.evaluated.declared_identities == ["prod-tt"]


def test_a_plan_agreeing_with_the_inference_declares_it_once(tmp_path):
    kb, _ = _build(tmp_path, {"main.tf": NAMESPACE})
    apply_plan_overlay(kb, _namespace_plan("train-ticket"), plan_root="", commit_sha="b" * 40)
    namespace = _qn(kb, "kubernetes_namespace.train_ticket")
    assert namespace.declares == {"namespace": ["train-ticket"]}
    assert namespace.evaluated is not None
    assert namespace.evaluated.provenance.source == "tool"
    assert namespace.evaluated.declared_identities == ["train-ticket"]


def test_without_a_plan_the_inferred_value_stands(tmp_path):
    kb, _ = _build(tmp_path, {"main.tf": NAMESPACE})
    namespace = _qn(kb, "kubernetes_namespace.train_ticket")
    assert namespace.evaluated is not None
    assert namespace.evaluated.provenance.source == "inferred"


def test_a_plan_overlay_is_never_replaced_by_an_inference(tmp_path):
    kb, _ = _build(tmp_path, {"main.tf": NAMESPACE})
    apply_plan_overlay(kb, _namespace_plan("prod-tt"), plan_root="", commit_sha="b" * 40)
    configuration = read_configuration(tmp_path, [], space_id=SPACE, commit_sha=SHA)
    apply_inferred_overlay(kb, configuration, SHA, repo_path=tmp_path)
    namespace = _qn(kb, "kubernetes_namespace.train_ticket")
    assert namespace.evaluated is not None and namespace.evaluated.provenance.source == "tool"
    assert namespace.declares == {"namespace": ["prod-tt"]}


def test_a_profile_stand_in_is_unknown_in_that_profile(tmp_path):
    """`terraform.tfvars.example` writes `<registry>`: the example world has no value."""
    kb, _ = _build(
        tmp_path,
        {
            "main.tf": PROFILES,
            "all.tfvars": 'registry = "codewisdom"\n',
            "terraform.tfvars.example": 'registry = "<registry>"\n',
        },
    )
    app = _qn(kb, "kubernetes_deployment.app")
    assert app.evaluated is not None and app.evaluated.alternatives is not None
    assert app.evaluated.alternatives["container[app].image"] == [
        {"value": "codewisdom/app:1", "profile": "all", "file": "all.tfvars"}
    ]


# --- fix round 1 ------------------------------------------------------------------------

GATED = """
variable "env" {
  default = "d"
}
variable "on" {
  default = false
}
resource "aws_sqs_queue" "q" {
  count = var.on ? 1 : 0
  name  = "orders-${var.env}"
}
resource "kubernetes_deployment" "app" {
  count = var.on ? 1 : 0
  metadata {
    name = "app-${var.env}"
  }
  spec {
    template {
      spec {
        container {
          name  = "app"
          image = "registry/app:${var.env}"
        }
      }
    }
  }
}
"""


def test_a_gated_resource_gets_no_folded_identity(tmp_path):
    """R48 (probe D3): the default world has zero instances; no identity is invented."""
    kb, stats = _build(tmp_path, {"main.tf": GATED})
    queue = _qn(kb, "aws_sqs_queue.q")
    assert queue.declares is None and queue.evaluated is None
    assert kb.topics == []
    assert stats.identities == 0


def test_a_gated_deployment_still_folds_its_image(tmp_path):
    kb, _ = _build(tmp_path, {"main.tf": GATED})
    app = _qn(kb, "kubernetes_deployment.app")
    assert app.evaluated is not None
    assert app.evaluated.values == {"container[app].image": "registry/app:d"}
    assert app.declares is None and app.evaluated.declared_identities == []


def test_the_gate_alternatives_survive_on_a_gated_identity(tmp_path):
    kb, _ = _build(tmp_path, {"main.tf": GATED, "all.tfvars": "on = true\n"})
    queue = _qn(kb, "aws_sqs_queue.q")
    assert queue.declares is None
    assert queue.evaluated is not None and queue.evaluated.values == {}
    assert queue.evaluated.alternatives == {
        "count": [{"value": "true", "profile": "all", "file": "all.tfvars", "variable": "var.on"}]
    }


def test_a_tie_is_recorded_with_its_candidates(tmp_path):
    kb, stats = _build(
        tmp_path,
        {"main.tf": PRECEDENCE, ".env": "TF_VAR_env=one\n", "deploy/.env": "TF_VAR_env=two\n"},
    )
    queue = _qn(kb, "aws_sqs_queue.q")
    assert queue.declares is None
    assert queue.evaluated is not None and queue.evaluated.values == {}
    assert queue.evaluated.alternatives == {
        "name": [
            {"value": "orders-one", "file": ".env", "variable": "var.env"},
            {"value": "orders-two", "file": "deploy/.env", "variable": "var.env"},
        ]
    }
    assert stats.ties == 1 and stats.as_stats()["inferred_overlay_ties"] == 1


def test_a_withheld_alternative_is_counted(tmp_path):
    kb, stats = _build(
        tmp_path,
        {
            "main.tf": 'variable "user" {}\n'
            'resource "aws_lambda_function" "f" {\n  url = "https://${var.user}:x@db.example"\n}\n',
            "all.tfvars": 'user = "admin"\n',
        },
    )
    assert _qn(kb, "aws_lambda_function.f").evaluated is None
    assert stats.withheld == 1 and stats.as_stats()["inferred_overlay_withheld"] == 1
