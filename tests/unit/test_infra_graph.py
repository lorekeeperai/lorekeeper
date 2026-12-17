"""The infra graph from the builder to the query path.

The extractor's output is pinned in `test_terraform_extractor.py`; this module
pins what the rest of the pipeline does with it - the part the design calls the
intra-space infra graph (TD3, TD4, TD12,
TD14, TD19):

- the builder resolves REFERENCES / CONTAINS by exact directory-qualified name
  into the KB's existing `references` / `contains` maps, contracts locals, counts
  what did not resolve, keeps one module node per directory and declares
  `kind = infra` for a pure Terraform repository;
- the traversal folds those maps for a non-doc space WITHOUT the docs flag, while
  a doc space stays behind it (the byte-identity `test_include_docs_gate.py` pins);
- the reverse fold answers "what references X" from the materialized index;
- the linker never offers an infra space as an HTTP or import target, so a
  provisioned service name can never capture a code caller's edge.

Extraction runs over the committed fixture corpus, as the extractor tests do.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from lorekeeper.cli import DEFAULT_EXCLUDES, _link_spaces
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.ingestion.connectors.base import ChangedFile
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder, build_reverse_index
from lorekeeper.models.schema import (
    CODE_COMPONENT_TYPES,
    INFRA_COMPONENT_TYPES,
    Component,
    KnowledgeBase,
    SpaceDeclarations,
)
from lorekeeper.query.graph_traversal import GraphTraversal
from lorekeeper.query.lazy_graph import RequestGraph
from lorekeeper.storage.local_storage import LocalStorage

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "terraform"
SPACE = "infra@main"


def _build(root: Path = FIXTURES, space_id: str = SPACE) -> KnowledgeBase:
    builder = KnowledgeBaseBuilder(space_id, "https://example.com/infra.git", "a" * 40)
    return builder.process_repository(root, exclude_patterns=[])


def _id(qualified_name: str, space_id: str = SPACE) -> str:
    return f"{space_id}::{qualified_name}"


# --- schema (TD1, TD4) -------------------------------------------------------


def test_infra_types_are_code_side_by_construction():
    assert INFRA_COMPONENT_TYPES == {"resource", "data_source", "module_call", "variable", "output"}
    assert INFRA_COMPONENT_TYPES <= CODE_COMPONENT_TYPES
    assert "module" in CODE_COMPONENT_TYPES and "module" not in INFRA_COMPONENT_TYPES


def test_infra_is_a_legal_space_kind_on_both_declared_shapes():
    kb = KnowledgeBase(space_id=SPACE, repo_url="x", commit_sha="a" * 40, kind="infra")
    assert SpaceDeclarations.of(kb).kind == "infra"
    assert SpaceDeclarations(space_id=SPACE, kind="infra").kind == "infra"


def test_the_terraform_cache_is_excluded_by_default():
    assert ".terraform" in DEFAULT_EXCLUDES


# --- the builder -------------------------------------------------------------


def test_a_pure_terraform_repository_is_an_infra_space():
    kb = _build()
    assert kb.kind == "infra"
    assert kb.components and all(c.language == "terraform" for c in kb.components)
    assert kb.call_graph == {}, "a reference is not a call"


def test_a_mixed_repository_stays_a_code_space(tmp_path: Path):
    (tmp_path / "app.py").write_text("def handler():\n    return 1\n")
    (tmp_path / "main.tf").write_text('resource "aws_vpc" "main" {}\n')
    kb = _build(tmp_path, "svc@main")
    assert kb.kind == "code"
    types = {c.type for c in kb.components}
    assert {"function", "resource", "module"} <= types
    assert _id("[root]", "svc@main") in {c.id for c in kb.components}


def test_one_module_node_per_directory_however_many_files_declare_it():
    kb = _build()
    module_ids = [c.id for c in kb.components if c.type == "module"]
    assert sorted(module_ids) == sorted(
        {
            _id("modules.vpc"),
            _id("envs.prod"),
            _id("edge"),
            _id("tofu"),
        }
    )
    assert len(module_ids) == len(set(module_ids))
    # No file sits at the fixture root, so there is no root module node.
    assert _id("[root]") not in module_ids


def test_the_tofu_shadow_rule_reaches_the_build():
    ids = {c.id for c in _build().components}
    assert _id("tofu.aws_s3_bucket.winner") in ids
    assert _id("tofu.aws_s3_bucket.extra") in ids
    assert _id("tofu.aws_s3_bucket.shadowed") not in ids


def test_contains_spans_every_file_of_the_directory():
    kb = _build()
    members = set(kb.contains[_id("modules.vpc")])
    # main.tf and variables.tf both feed the one directory node.
    assert {
        _id("modules.vpc.aws_vpc.main"),
        _id("modules.vpc.var.region"),
        _id("modules.vpc.var.env"),
        _id("modules.vpc.output.vpc_id"),
    } <= members
    assert members == {c.id for c in kb.components if c.file_path.startswith("modules/vpc/")}


def test_references_resolve_by_exact_directory_qualified_name_and_nothing_else():
    kb = _build()
    refs = {k: set(v) for k, v in kb.references.items()}
    # aws_vpc.main.id, .cidr_block and depends_on collapse to one target; var.azs
    # is declared nowhere, so it is counted, never guessed.
    assert refs[_id("modules.vpc.aws_subnet.private")] == {_id("modules.vpc.aws_vpc.main")}
    assert refs[_id("modules.vpc.output.vpc_id")] == {_id("modules.vpc.aws_vpc.main")}
    assert refs[_id("modules.vpc.aws_sns_topic_subscription.orders_sub")] == {
        _id("modules.vpc.aws_sns_topic.order_events"),
        _id("modules.vpc.aws_sqs_queue.orders"),
    }
    # A reference into a sibling FILE resolves: var.cidr is declared in variables.tf.
    assert _id("modules.vpc.var.cidr") in refs[_id("modules.vpc.aws_vpc.main")]
    assert kb.metadata["unresolved_references"] >= 1
    assert kb.metadata["references_edges"] == sum(len(v) for v in kb.references.values())
    assert kb.metadata["contains_edges"] == sum(len(v) for v in kb.contains.values())


def test_a_reference_through_a_local_lands_on_what_the_local_names():
    kb = _build()
    refs = {k: set(v) for k, v in kb.references.items()}
    # local.name_prefix = "${var.env}-payments"; local.tags = merge(var.tags, {...})
    assert _id("modules.vpc.var.env") in refs[_id("modules.vpc.aws_instance.web")]
    assert _id("modules.vpc.var.env") in refs[_id("modules.vpc.aws_sqs_queue.orders")]
    assert _id("modules.vpc.var.tags") in refs[_id("modules.vpc.aws_vpc.main")]
    # Nothing named `local.` is a node or a resolved target.
    assert not any(".local." in c.qualified_name for c in kb.components)
    assert not any(".local." in t for targets in refs.values() for t in targets)
    # The raw definition edge survives, so the contraction is auditable after the fact.
    raw = [e for e in kb.extracted_edges if e.from_name == "modules.vpc.local.name_prefix"]
    assert raw and raw[0].from_id is None and raw[0].to_name == "modules.vpc.var.env"


def test_a_module_call_references_the_directory_it_instantiates():
    kb = _build()
    refs = {k: set(v) for k, v in kb.references.items()}
    assert refs[_id("envs.prod.module.vpc")] == {_id("modules.vpc")}
    assert _id("envs.prod.module.shared_vpc") not in refs  # git:: source: pending
    assert refs[_id("envs.prod.aws_route53_record.payments")] == {
        _id("envs.prod.module.vpc"),
        _id("envs.prod.data.terraform_remote_state.dns"),
        _id("modules.vpc.output.vpc_id"),
    }


def test_a_degraded_file_is_counted_and_its_blocks_are_kept():
    kb = _build()
    assert kb.metadata["degraded_files"] == 1
    ids = {c.id for c in kb.components}
    assert _id("envs.prod.aws_s3_bucket.logs") in ids
    assert _id("envs.prod.aws_s3_bucket.ok_after_error") in ids


def test_a_duplicate_declaration_in_one_directory_is_one_component(tmp_path: Path):
    (tmp_path / "a.tf").write_text('resource "aws_vpc" "main" {\n  cidr_block = "10.0.0.0/16"\n}\n')
    (tmp_path / "b.tf").write_text('resource "aws_vpc" "main" {\n  cidr_block = "10.1.0.0/16"\n}\n')
    kb = _build(tmp_path, "dup@main")
    ids = [c.id for c in kb.components]
    assert ids.count(_id("aws_vpc.main", "dup@main")) == 1
    assert kb.metadata["duplicate_declarations"] == 1


def test_the_reverse_index_inverts_both_infra_maps():
    kb = _build()
    index = build_reverse_index(kb)
    vpc = _id("modules.vpc.aws_vpc.main")
    assert {_id("modules.vpc.aws_subnet.private"), _id("modules.vpc.output.vpc_id")} <= set(
        index.referenced_by[vpc]
    )
    assert index.contained_by[vpc] == [_id("modules.vpc")]


def test_incremental_carries_untouched_maps_and_prunes_deleted_blocks(tmp_path: Path):
    shutil.copytree(FIXTURES, tmp_path / "repo")
    repo = tmp_path / "repo"
    existing = _build(repo)

    (repo / "envs" / "prod" / "broken.tf").unlink()
    with (repo / "modules" / "vpc" / "variables.tf").open("a") as handle:
        handle.write('\nvariable "azs" {\n  type = list(string)\n}\n')
    builder = KnowledgeBaseBuilder(SPACE, "https://example.com/infra.git", "b" * 40)
    kb = builder.process_incremental(
        repo_path=repo,
        existing_kb=existing,
        changed_files=[
            ChangedFile("envs/prod/broken.tf", "removed"),
            ChangedFile("modules/vpc/variables.tf", "modified"),
        ],
        exclude_patterns=[],
    )
    ids = {c.id for c in kb.components}
    assert _id("envs.prod.aws_s3_bucket.logs") not in ids
    assert _id("modules.vpc.var.azs") in ids
    assert kb.kind == "infra"
    # The new variable joins its directory; the deleted blocks leave theirs.
    assert _id("modules.vpc.var.azs") in kb.contains[_id("modules.vpc")]
    assert _id("envs.prod.aws_s3_bucket.logs") not in kb.contains[_id("envs.prod")]
    # Edges from untouched files are carried verbatim.
    assert set(kb.references[_id("envs.prod.aws_route53_record.payments")]) == set(
        existing.references[_id("envs.prod.aws_route53_record.payments")]
    )


# --- the query path (TD3) -----------------------------------------------------


def _traverse(kb: KnowledgeBase, include_documents: bool = False) -> GraphTraversal:
    graph = GraphTraversal(include_documents=include_documents)
    graph.load_knowledge_base(kb)
    return graph


def test_a_flagless_forward_trace_follows_infra_contains_and_references():
    kb = _build()
    graph = _traverse(kb)
    assert _id("modules.vpc.aws_vpc.main") in graph.get_callees(_id("modules.vpc"))
    assert graph.get_callees(_id("modules.vpc.aws_subnet.private")) == [
        _id("modules.vpc.aws_vpc.main")
    ]
    assert _id("modules.vpc") in graph.get_callees(_id("envs.prod.module.vpc"))


def test_a_doc_space_keeps_its_maps_behind_the_flag():
    doc = KnowledgeBase(
        space_id="wiki@confluence",
        repo_url="x",
        commit_sha="c" * 40,
        kind="docs",
        components=[
            Component(
                id="wiki@confluence::collection.ENG",
                type="collection",
                name="ENG",
                qualified_name="collection.ENG",
                file_path="/wiki",
                start_line=1,
                language="confluence",
                space_id="wiki@confluence",
            ),
            Component(
                id="wiki@confluence::page.1",
                type="document",
                name="p",
                qualified_name="page.1",
                file_path="/wiki/1",
                start_line=1,
                language="confluence",
                space_id="wiki@confluence",
            ),
        ],
        contains={"wiki@confluence::collection.ENG": ["wiki@confluence::page.1"]},
    )
    assert _traverse(doc).get_callees("wiki@confluence::collection.ENG") == []
    assert _traverse(doc, include_documents=True).get_callees(
        "wiki@confluence::collection.ENG"
    ) == ["wiki@confluence::page.1"]


def test_a_flagless_reverse_answer_comes_from_the_materialized_index(tmp_path: Path):
    kb = _build()
    store = LocalStorage(tmp_path)
    store.write_knowledge_base(kb)
    store.write_reverse_index(build_reverse_index(kb))
    graph = RequestGraph(store, include_docs=False)
    vpc = _id("modules.vpc.aws_vpc.main")
    assert graph.ensure_space(SPACE)
    graph.ensure_reverse(SPACE)
    callers = set(graph.traverser.get_callers(vpc))
    assert {
        _id("modules.vpc.aws_subnet.private"),
        _id("modules.vpc.output.vpc_id"),
        _id("modules.vpc"),
    } <= callers


# --- linking (TD4) ---------------------------------------------------------------


class _CountingStorage:
    def __init__(self, kbs):
        self._kbs = kbs
        self.kb_reads = []

    def read_knowledge_base(self, space_id):
        self.kb_reads.append(space_id)
        return self._kbs.get(space_id)

    def read_declarations(self, space_id):
        kb = self._kbs.get(space_id)
        return None if kb is None else SpaceDeclarations.of(kb)

    def read_cross_repo_edges(self, space_id):
        return None


def _route_kb(space_id: str, service_name: str, path: str) -> KnowledgeBase:
    qn = f"route:GET:{path}"
    return KnowledgeBase(
        space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="d" * 40,
        service_name=service_name,
        components=[
            Component(
                id=f"{space_id}::{qn}",
                type="route",
                name=f"GET {path}",
                qualified_name=qn,
                file_path="api.py",
                start_line=1,
                language="python",
                space_id=space_id,
                framework="flask",
            )
        ],
    )


def test_an_infra_space_provisioning_a_service_never_captures_its_calls():
    """The design's first hazard: an infra space whose declared service name equals
    the addressed service must not be the space the route is looked for in."""
    provider = _route_kb("order-service@main", "order-service", "/api/orders/{id}")
    infra = _build().model_copy(update={"service_name": "order-service"})
    assert infra.kind == "infra"
    storage = _CountingStorage({"order-service@main": provider, SPACE: infra})
    calls = [
        ClientCall(
            space_id="checkout@main",
            caller_qualified_name="app.checkout.place",
            method="GET",
            url_pattern="http://order-service/api/orders/42",
            file_path="app.py",
            line=3,
            client_type="requests",
            caller_component_id="checkout@main::app.checkout.place",
        )
    ]

    edges, _, _ = _link_spaces(
        storage,
        ["checkout@main", "order-service@main", SPACE],
        caller_space_id="checkout@main",
        client_calls=calls,
        symbol_imports=[],
    )

    assert SPACE not in storage.kb_reads
    assert edges is not None
    assert [e.to_id for e in edges.edges] == ["order-service@main::route:GET:/api/orders/{id}"]

    # Control: the same space declared `code` IS read - the exclusion is what the
    # test measures, not the fixture's shape.
    control = _CountingStorage(
        {"order-service@main": provider, SPACE: infra.model_copy(update={"kind": "code"})}
    )
    _link_spaces(
        control,
        ["checkout@main", "order-service@main", SPACE],
        caller_space_id="checkout@main",
        client_calls=calls,
        symbol_imports=[],
    )
    assert SPACE in control.kb_reads
