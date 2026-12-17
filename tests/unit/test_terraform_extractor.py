"""The Terraform / OpenTofu extractors on the language tier.

What is pinned here is the *shape* the design fixes:
the five infra node types plus the directory `module` node, TD2's naming (dotted
module directory + Terraform address, no discriminator), the edges a block asserts
(CONTAINS from its directory, REFERENCES from its expressions and `depends_on`),
what is deliberately NOT a node (locals, provider, terraform, moved, instances),
TD9's error-recovery rule and TD8's suffix handling. Extraction runs over the
committed fixture corpus so a line number here is a line number in a file a
reader can open.
"""

from pathlib import Path

from lorekeeper.ingestion.languages import (
    get_extractor,
    language_extensions,
    language_of_path,
)

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "terraform"


def _extract(rel_path: str, language: str = "terraform", space_id: str = "infra"):
    extractor = get_extractor(language)
    assert extractor is not None, f"no extractor registered for {language}"
    return extractor.extract_all(rel_path, space_id, (FIXTURES / rel_path).read_bytes())


def _by_qn(result):
    return {c.qualified_name: c for c in result.components}


def _edges(result, edge_type):
    return {(e.from_name, e.to_name) for e in result.edges if e.edge_type == edge_type}


def _targets(result, from_name, edge_type="REFERENCES"):
    return {
        e.to_name for e in result.edges if e.edge_type == edge_type and e.from_name == from_name
    }


# --- registry and suffixes (TD8) -------------------------------------------


def test_the_terraform_family_is_registered_by_suffix():
    assert language_of_path(Path("main.tf")) == "terraform"
    assert language_of_path(Path("main.tofu")) == "terraform"
    assert language_of_path(Path("x/main.tf.json")) == "terraform-json"
    assert language_of_path(Path("main.tofu.json")) == "terraform-json"
    # Inputs, not declarations: no node can come out of them.
    assert language_of_path(Path("prod.tfvars")) is None
    # A plain JSON file belongs to no language; the compound suffix is what claims it.
    assert language_of_path(Path("package.json")) is None
    assert language_of_path(Path(".terraform.lock.hcl")) is None
    assert language_extensions()["terraform"] == [".tf", ".tofu"]


def test_a_tofu_file_shadows_its_tf_twin_but_not_its_siblings():
    extractor = get_extractor("terraform")
    files = [
        FIXTURES / "tofu" / "main.tf",
        FIXTURES / "tofu" / "main.tofu",
        FIXTURES / "tofu" / "other.tf",
    ]
    kept = extractor.filter_files(files)
    assert kept == [FIXTURES / "tofu" / "main.tofu", FIXTURES / "tofu" / "other.tf"]


# --- nodes (TD1, TD2, TD18, TD19) ------------------------------------------


def test_every_top_level_block_is_a_component_named_by_directory_and_address():
    result = _extract("modules/vpc/main.tf")
    comps = _by_qn(result)
    vpc = comps["modules.vpc.aws_vpc.main"]
    assert vpc.id == "infra::modules.vpc.aws_vpc.main"
    assert (vpc.type, vpc.name, vpc.stable_key) == ("resource", "aws_vpc.main", "aws_vpc.main")
    assert (vpc.file_path, vpc.start_line, vpc.end_line) == ("modules/vpc/main.tf", 25, 28)
    assert vpc.language == "terraform"
    assert vpc.arity is None and "#" not in vpc.id

    assert comps["modules.vpc.data.aws_ami.al2023"].type == "data_source"
    assert comps["modules.vpc.data.aws_ami.al2023"].name == "data.aws_ami.al2023"
    assert comps["modules.vpc.var.region"].type == "variable"
    assert comps["modules.vpc.var.region"].name == "var.region"
    assert comps["modules.vpc.output.vpc_id"].type == "output"
    assert comps["modules.vpc.output.vpc_id"].name == "output.vpc_id"
    assert comps["modules.vpc.aws_instance.web"].start_line == 45


def test_the_directory_is_a_module_node_emitted_line_neutral():
    module = _by_qn(_extract("modules/vpc/main.tf"))["modules.vpc"]
    assert module.id == "infra::modules.vpc"
    assert (module.type, module.name, module.file_path) == ("module", "vpc", "modules/vpc")
    assert (module.start_line, module.end_line) == (1, None)
    # A directory rename is a new module; there is no path-independent identity to carry.
    assert module.stable_key is None


def test_a_root_directory_file_qualifies_without_a_prefix_and_owns_the_root_module():
    extractor = get_extractor("terraform")
    source = b'resource "aws_vpc" "main" {\n  cidr_block = var.cidr\n}\n'
    result = extractor.extract_all("main.tf", "infra", source)
    comps = _by_qn(result)
    assert comps["aws_vpc.main"].id == "infra::aws_vpc.main"
    root = comps["[root]"]
    assert (root.type, root.name, root.file_path) == ("module", "[root]", ".")
    assert ("[root]", "aws_vpc.main") in _edges(result, "CONTAINS")
    assert _targets(result, "aws_vpc.main") == {"var.cidr"}


def test_locals_provider_terraform_and_moved_are_not_nodes():
    names = set(_by_qn(_extract("modules/vpc/main.tf")))
    assert not any(
        ".local." in n
        or n.endswith("provider.aws")
        or "terraform" in n
        or "moved" in n
        or "required_providers" in n
        or "backend" in n
        for n in names
    )
    # Nested blocks (filter, dynamic, content) are attributes of their owner, never nodes.
    assert not any("filter" in n or "ebs_block_device" in n or "content" in n for n in names)


def test_docstring_comes_from_description_or_the_comment_above_the_block():
    comps = _by_qn(_extract("modules/vpc/main.tf"))
    assert comps["modules.vpc.var.region"].docstring == "AWS region"
    assert comps["modules.vpc.output.vpc_id"].docstring == "The VPC id"
    assert comps["modules.vpc.aws_vpc.main"].docstring == "The main VPC"
    assert comps["modules.vpc.aws_subnet.private"].docstring is None


def test_signature_is_the_header_plus_literal_attributes():
    comps = _by_qn(_extract("modules/vpc/main.tf"))
    queue = comps["modules.vpc.aws_sqs_queue.orders"].signature
    assert queue.startswith('resource "aws_sqs_queue" "orders"')
    assert 'name = "${local.name_prefix}-orders"' in queue
    region = comps["modules.vpc.var.region"].signature
    assert "type = string" in region and 'default = "us-east-1"' in region
    call = _by_qn(_extract("envs/prod/main.tf"))["envs.prod.module.shared_vpc"].signature
    assert 'source = "git::https://github.com/acme/terraform-modules.git//vpc?ref=v1.4.0"' in call
    assert 'version = "1.4.0"' in call


def test_a_module_block_is_a_module_call():
    comps = _by_qn(_extract("envs/prod/main.tf"))
    call = comps["envs.prod.module.vpc"]
    assert (call.type, call.name, call.id) == (
        "module_call",
        "module.vpc",
        "infra::envs.prod.module.vpc",
    )


def test_ephemeral_is_a_resource_and_a_check_scoped_data_block_is_a_data_source():
    comps = _by_qn(_extract("edge/edge.tf"))
    assert comps["edge.ephemeral.random_password.p"].type == "resource"
    assert comps["edge.ephemeral.random_password.p"].name == "ephemeral.random_password.p"
    assert comps["edge.data.http.h"].type == "data_source"
    assert not any(
        "import" in n
        or "removed" in n
        or "check" in n
        or "cloud" in n
        or "encryption" in n
        or "key_provider" in n
        for n in comps
    )


# --- edges -----------------------------------------------------------------


def test_the_module_node_contains_every_block_the_file_declares():
    result = _extract("modules/vpc/main.tf")
    contains = _edges(result, "CONTAINS")
    members = {qn for qn in _by_qn(result) if qn != "modules.vpc"}
    assert contains == {("modules.vpc", qn) for qn in members}
    module_id = _by_qn(result)["modules.vpc"].id
    assert all(e.from_id == module_id for e in result.edges if e.edge_type == "CONTAINS")


def test_references_are_read_off_traversal_chains_and_depends_on():
    result = _extract("modules/vpc/main.tf")
    # aws_vpc.main.id, aws_vpc.main.cidr_block and depends_on = [aws_vpc.main] are ONE target.
    assert _targets(result, "modules.vpc.aws_subnet.private") == {
        "modules.vpc.aws_vpc.main",
        "modules.vpc.var.azs",
    }
    web = _targets(result, "modules.vpc.aws_instance.web")
    assert {
        "modules.vpc.data.aws_ami.al2023",
        "modules.vpc.aws_subnet.private",
        "modules.vpc.var.disks",
        "modules.vpc.local.name_prefix",
    } <= web
    assert _targets(result, "modules.vpc.aws_sns_topic_subscription.orders_sub") == {
        "modules.vpc.aws_sns_topic.order_events",
        "modules.vpc.aws_sqs_queue.orders",
    }
    assert _targets(result, "modules.vpc.output.vpc_id") == {"modules.vpc.aws_vpc.main"}
    edge = next(
        e
        for e in result.edges
        if e.edge_type == "REFERENCES" and e.from_name == "modules.vpc.output.vpc_id"
    )
    assert edge.from_id == "infra::modules.vpc.output.vpc_id"


def test_iteration_and_meta_roots_are_never_references():
    result = _extract("modules/vpc/main.tf")
    roots = {
        t.split(".")[2] for _, t in _edges(result, "REFERENCES") if t.startswith("modules.vpc.")
    }
    assert not roots & {"each", "count", "self", "path", "terraform"}


def test_an_object_key_and_a_type_keyword_are_not_references():
    result = _extract("modules/vpc/main.tf")
    targets = {t for _, t in _edges(result, "REFERENCES")}
    assert not any(t.endswith((".Component", ".string")) for t in targets)
    result = _extract("envs/prod/broken.tf")
    assert not any(t.endswith(".Team") for _, t in _edges(result, "REFERENCES"))


def test_a_locals_block_emits_definition_edges_with_no_source_component():
    result = _extract("modules/vpc/main.tf")
    defs = [
        e
        for e in result.edges
        if e.edge_type == "REFERENCES" and e.from_name.startswith("modules.vpc.local.")
    ]
    assert {(e.from_name, e.to_name) for e in defs} == {
        ("modules.vpc.local.name_prefix", "modules.vpc.var.env"),
        ("modules.vpc.local.tags", "modules.vpc.var.tags"),
    }
    assert all(e.from_id is None for e in defs)


def test_a_relative_module_source_references_the_directory_it_names():
    result = _extract("envs/prod/main.tf")
    assert _targets(result, "envs.prod.module.vpc") == {"modules.vpc"}
    # git:: and registry sources name no directory in this space (the graph makes them pending).
    assert _targets(result, "envs.prod.module.shared_vpc") == set()
    assert _targets(result, "envs.prod.module.registry_vpc") == set()
    assert _targets(result, "envs.prod.aws_route53_record.payments") == {
        "envs.prod.module.vpc",
        "envs.prod.data.terraform_remote_state.dns",
    }


# --- error recovery (TD9) --------------------------------------------------


def test_a_missing_brace_keeps_both_resources_top_level_and_marks_the_file_degraded():
    result = _extract("envs/prod/broken.tf")
    assert result.parse_degraded is True and result.parse_failed is False
    comps = _by_qn(result)
    assert comps["envs.prod.aws_s3_bucket.logs"].type == "resource"
    assert comps["envs.prod.aws_s3_bucket.ok_after_error"].type == "resource"
    assert comps["envs.prod.aws_s3_bucket.ok_after_error"].start_line == 6
    assert ("envs.prod", "envs.prod.aws_s3_bucket.ok_after_error") in _edges(result, "CONTAINS")


def test_a_clean_file_is_not_degraded():
    assert _extract("modules/vpc/main.tf").parse_degraded is False


# --- the JSON variant (TD20) -----------------------------------------------


def test_the_json_variant_yields_the_same_shape_as_its_hcl_twin():
    hcl = get_extractor("terraform")
    js = get_extractor("terraform-json")
    hcl_result = hcl.extract_all(
        "a/main.tf",
        "infra",
        b"""
variable "x" {
  description = "d"
}
data "aws_ami" "a" {}
resource "aws_subnet" "a" {
  vpc_id     = aws_vpc.main.id
  depends_on = [aws_vpc.main, data.aws_ami.a]
}
output "o" {
  value = aws_subnet.a.id
}
module "m" {
  source = "../mod"
}
""",
    )
    json_result = js.extract_all(
        "a/main.tf.json",
        "infra",
        b"""{
  "variable": {"x": {"description": "d"}},
  "data": {"aws_ami": {"a": {}}},
  "resource": {"aws_subnet": {"a": {"vpc_id": "${aws_vpc.main.id}",
                                    "depends_on": ["aws_vpc.main", "data.aws_ami.a"]}}},
  "output": {"o": {"value": "${aws_subnet.a.id}"}},
  "module": {"m": {"source": "../mod"}}
}""",
    )
    strip = lambda c: (
        c.id,
        c.type,
        c.name,
        c.qualified_name,
        c.stable_key,
        c.language,
        c.docstring,
    )
    assert sorted(map(strip, hcl_result.components)) == sorted(map(strip, json_result.components))
    assert _edges(hcl_result, "REFERENCES") == _edges(json_result, "REFERENCES")
    assert _edges(hcl_result, "CONTAINS") == _edges(json_result, "CONTAINS")
    assert _targets(json_result, "a.aws_subnet.a") == {"a.aws_vpc.main", "a.data.aws_ami.a"}
    assert _targets(json_result, "a.module.m") == {"mod"}
    assert all(c.language == "terraform" for c in json_result.components)


def test_the_fixture_json_file_declares_its_bucket():
    comps = _by_qn(_extract("envs/prod/extra.tf.json", language="terraform-json"))
    bucket = comps["envs.prod.aws_s3_bucket.json_bucket"]
    assert (bucket.type, bucket.file_path) == ("resource", "envs/prod/extra.tf.json")
    assert 'bucket = "from-json"' in bucket.signature
