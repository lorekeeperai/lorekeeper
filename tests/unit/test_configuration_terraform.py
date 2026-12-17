"""Terraform's own configuration layer, read with Terraform's precedence.

``default`` < ``terraform.tfvars`` < ``*.auto.tfvars`` < a ``-var-file`` < ``TF_VAR_*``.
Which ``-var-file`` a run used is not in the repository, so every other ``*.tfvars``
is a profile alternative named after its file (D5) - ``all`` and ``quickstart`` in
the corpus - and nothing here picks one. ``sensitive = true`` is the deny list the
author already wrote: it denies that variable wherever its value is written.

The fixture mirrors ts-infra's shapes; no credential-looking value is stored.
"""

from __future__ import annotations

from pathlib import Path

from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.ingestion.configuration.terraform_vars import TerraformVarsReader

VARIABLES_TF = """\
variable "image_registry" {
  type        = string
  description = "Registry/org the service images are pulled from"
  default     = "codewisdom"
}

variable "independent_db" {
  type    = bool
  default = true
}

variable "replicas" {
  type    = number
  default = 1
}

variable "kube_context" {
  type    = string
  default = null
}

variable "zones" {
  default = ["a", "b"]
}

variable "db_secret_ref" {
  type      = string
  sensitive = true
  default   = "fixture-sensitive-default"
}

variable "no_default" {
  type = string
}
"""

LOCALS_TF = """\
locals {
  labels = {
    "app.kubernetes.io/part-of" = "train-ticket"
    managed = "terraform"
  }
  namespace = "train-ticket"
  nacos_config_map = helm_release.nacos.name
  templated = "${var.namespace}-x"
  negative = -1
}
"""


def _tree(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _rows(root: Path):
    cfg = read_configuration(root, [], space_id="ts-infra@main", commit_sha="c")
    return cfg, cfg.rows


def _by(rows, key):
    return sorted(
        ((r.file, r.precedence, r.profile, r.literal) for r in rows if r.key == key),
        key=lambda t: (t[1], t[0]),
    )


def test_a_literal_default_is_the_weakest_value(tmp_path: Path):
    _tree(tmp_path, {"variables.tf": VARIABLES_TF})
    _, rows = _rows(tmp_path)
    registry = next(r for r in rows if r.key == "var.image_registry")
    assert (registry.literal, registry.raw, registry.precedence, registry.file, registry.line) == (
        "codewisdom",
        "codewisdom",
        0,
        "variables.tf",
        1,
    )
    assert registry.format == "terraform-vars"
    assert next(r for r in rows if r.key == "var.independent_db").literal == "true"
    assert next(r for r in rows if r.key == "var.replicas").literal == "1"
    zones = next(r for r in rows if r.key == "var.zones")
    assert (zones.raw, zones.literal) == ('["a", "b"]', None)
    # A null default and no default are both "no value": no row.
    assert not [r for r in rows if r.key in ("var.kube_context", "var.no_default")]


def test_sensitive_denies_the_variable_and_keeps_its_name(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "variables.tf": VARIABLES_TF,
            "terraform.tfvars.example": 'db_secret_ref = "fixture-in-template"\n',
            ".env": "TF_VAR_db_secret_ref=fixture-in-env\n",
        },
    )
    cfg, rows = _rows(tmp_path)
    denied = [r for r in rows if r.key in ("var.db_secret_ref", "TF_VAR_db_secret_ref")]
    assert len(denied) == 4  # default, template, the .env row and its Terraform reading
    assert all(r.denied and r.raw is None and r.literal is None for r in denied)
    assert "var.db_secret_ref" in cfg.secrets_denied
    assert "fixture" not in cfg.model_dump_json()


def test_tfvars_precedence_and_profile_alternatives(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "variables.tf": VARIABLES_TF,
            "terraform.tfvars": "replicas = 2\n",
            "terraform.tfvars.json": '{"replicas": 5}',
            "b.auto.tfvars": "replicas = 4\n",
            "a.auto.tfvars.json": '{\n  "replicas": 3\n}\n',
            "all.tfvars": "# --all\nindependent_db  = true\n",
            "quickstart.tfvars": "independent_db  = false\n",
        },
    )
    _, rows = _rows(tmp_path)
    assert _by(rows, "var.replicas") == [
        ("variables.tf", 0, None, "1"),
        ("terraform.tfvars", 2, None, "2"),
        ("terraform.tfvars.json", 3, None, "5"),
        ("a.auto.tfvars.json", 4, None, "3"),
        ("b.auto.tfvars", 4, None, "4"),
    ]
    assert _by(rows, "var.independent_db") == [
        ("variables.tf", 0, None, "true"),
        ("all.tfvars", 5, "all", "true"),
        ("quickstart.tfvars", 5, "quickstart", "false"),
    ]
    all_row = next(r for r in rows if r.key == "var.independent_db" and r.profile == "all")
    assert all_row.line == 2


def test_an_example_file_counts_its_literals_and_not_its_markers(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "terraform.tfvars.example": (
                "# copy me\n"
                'image_registry = "codewisdom"\n'
                "independent_db       = true         # --independent-db\n"
                'rabbitmq_username = "<rabbitmq-username>"\n'
                'owner = "changeme"\n'
            ),
        },
    )
    _, rows = _rows(tmp_path)
    by_key = {r.key: r for r in rows}
    registry = by_key["var.image_registry"]
    assert (registry.literal, registry.profile, registry.precedence, registry.line) == (
        "codewisdom",
        "example",
        2,
        2,
    )
    assert by_key["var.independent_db"].literal == "true"
    marker = by_key["var.rabbitmq_username"]
    assert (marker.raw, marker.literal, marker.placeholders) == ("<rabbitmq-username>", None, [])
    assert by_key["var.owner"].literal is None


def test_literal_locals_only(tmp_path: Path):
    _tree(tmp_path, {"locals.tf": LOCALS_TF})
    _, rows = _rows(tmp_path)
    by_key = {r.key: r for r in rows}
    assert by_key["local.namespace"].literal == "train-ticket"
    assert by_key["local.labels"].raw == (
        '{"app.kubernetes.io/part-of" = "train-ticket", managed = "terraform"}'
    )
    assert by_key["local.negative"].literal == "-1"
    # A reference or a template is not a literal; it is the plan's to evaluate.
    assert "local.nacos_config_map" not in by_key and "local.templated" not in by_key


def test_tf_var_in_dotenv_and_compose_is_the_environment_rank(tmp_path: Path):
    """R49 (2026-10-09): Terraform reads ``TF_VAR_*`` first and every definitions file
    overrides it - above a default, below ``terraform.tfvars``."""
    _tree(
        tmp_path,
        {
            "variables.tf": VARIABLES_TF,
            ".env": "TF_VAR_image_registry=mirror.example\n",
            "docker-compose.yml": (
                "services:\n  tf:\n    environment:\n      - TF_VAR_replicas=5\n"
            ),
        },
    )
    _, rows = _rows(tmp_path)
    registry = [r for r in rows if r.key == "var.image_registry"]
    assert [(r.file, r.precedence, r.literal) for r in registry] == [
        (".env", 1, "mirror.example"),
        ("variables.tf", 0, "codewisdom"),
    ]
    replicas = next(r for r in rows if r.key == "var.replicas" and r.precedence == 1)
    assert (replicas.file, replicas.profile, replicas.literal) == ("docker-compose.yml", "tf", "5")
    # The environment row is kept as what it also is.
    assert any(r.key == "TF_VAR_image_registry" and r.format == "dotenv" for r in rows)


def test_matcher():
    reader = TerraformVarsReader()
    tree: frozenset[str] = frozenset()
    for rel in (
        "variables.tf",
        "modules/x/main.tf",
        "terraform.tfvars",
        "terraform.tfvars.json",
        "x.auto.tfvars",
        "all.tfvars",
        "terraform.tfvars.example",
    ):
        assert reader.matches(rel, tree), rel
    assert not reader.matches("backend.hcl.example", tree)
    assert not reader.matches("main.tf.json", tree)


def test_an_unparseable_tf_file_is_counted(tmp_path: Path):
    _tree(tmp_path, {"broken.tf": 'variable "x" {\n  default = \n'})
    cfg, rows = _rows(tmp_path)
    assert rows == [] and cfg.unparsed == {"terraform-vars": 1}


def test_secret_members_of_a_collection_are_redacted(tmp_path: Path):
    _tree(
        tmp_path,
        {
            "variables.tf": (
                'variable "db" {\n  default = { password = "fixture-a", host = "h" }\n}\n'
            ),
            "prod.tfvars": (
                'db = { host = "h2", nested = { apiKey = "fixture-b" }, '
                'list = [{ token = "fixture-c" }] }\n'
            ),
            "locals.tf": 'locals {\n  creds = { api_token = "fixture-d" }\n}\n',
        },
    )
    cfg, rows = _rows(tmp_path)
    by = {(r.key, r.file): r for r in rows}
    default = by[("var.db", "variables.tf")]
    assert default.raw == '{password = <denied>, host = "h"}' and default.scrubbed
    profile = by[("var.db", "prod.tfvars")]
    assert profile.raw == (
        '{host = "h2", nested = {apiKey = <denied>}, list = [{token = <denied>}]}'
    )
    assert profile.scrubbed and not profile.denied
    # A map whose every member is a secret is nothing but the secret: denied whole.
    creds = by[("local.creds", "locals.tf")]
    assert creds.denied and creds.raw is None
    assert "fixture" not in cfg.model_dump_json()
