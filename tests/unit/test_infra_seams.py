"""The cross-space infra seams - module sources and remote state.

An infra space's graph once stopped at its own repository. This module pins
what crosses it (TD5, TD6, TD21):

- a `module` block whose `source` is a git or registry address is a seam record
  carrying a match template, resolved to the module directory node of the sibling
  space whose `repo_url` names the same repository - pending when none does, and
  pending as its own population when the source is a registry address;
- a `terraform_remote_state` data source is a seam record resolved through the
  backend key a sibling *declares* in its `terraform { backend {} }` block, which
  rides the declaration prefix like `service_name` does;
- `module.x.out` reaches through to the called module's output inside one space,
  and the outputs read through a cross-space module ride the edge's evidence;
- both records round-trip through the shard so a reconcile re-links with no
  re-parse, exactly as client calls and imports do.
"""

from __future__ import annotations

from pathlib import Path

from lorekeeper.cli import LinkOutcome, _link_spaces
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.infra_linker import (
    MODULE_EDGE_TYPE,
    STATE_EDGE_TYPE,
    InfraLinker,
    ModuleSource,
    RemoteState,
    normalize_repository,
    parse_module_source,
)
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.models.schema import (
    INFRA_EDGE_TYPES,
    KnowledgeBase,
    ModuleSourceMatch,
    RemoteStateMatch,
    SpaceDeclarations,
)
from lorekeeper.query.graph_traversal import GraphTraversal
from lorekeeper.storage.s3_storage import declarations_from_prefix

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
INFRA = "infra@main"
MODULES = "terraform-modules@main"
DNS = "dns@main"


def _build(root: Path, space_id: str, repo_url: str) -> KnowledgeBase:
    return KnowledgeBaseBuilder(space_id, repo_url, "a" * 40).process_repository(
        root, exclude_patterns=[]
    )


def _infra() -> KnowledgeBase:
    return _build(FIXTURES / "terraform", INFRA, "https://github.com/acme/infra.git")


def _modules() -> KnowledgeBase:
    return _build(
        FIXTURES / "terraform-modules", MODULES, "https://github.com/acme/terraform-modules.git"
    )


def _dns() -> KnowledgeBase:
    return _build(FIXTURES / "terraform-dns", DNS, "https://github.com/acme/dns.git")


# --- source addresses (TD5) ---------------------------------------------------


def test_a_module_source_parses_into_repository_subdirectory_and_ref():
    parsed = parse_module_source(
        "git::https://github.com/acme/terraform-modules.git//vpc?ref=v1.4.0"
    )
    assert (parsed.repository, parsed.subdir, parsed.ref) == (
        "github.com/acme/terraform-modules",
        "vpc",
        "v1.4.0",
    )
    assert parse_module_source("git@github.com:acme/terraform-modules.git//vpc").repository == (
        "github.com/acme/terraform-modules"
    )
    assert (
        parse_module_source("github.com/acme/terraform-modules//modules/vpc").subdir
        == "modules/vpc"
    )
    assert parse_module_source("git::ssh://git@gitlab.acme.internal/platform/tf.git").subdir == ""
    registry = parse_module_source("terraform-aws-modules/vpc/aws")
    assert registry.repository is None and registry.registry is True
    assert parse_module_source("s3::https://s3.amazonaws.com/b/vpc.zip").repository is None
    assert parse_module_source("../../modules/vpc").local is True


def test_every_spelling_of_one_repository_normalises_to_the_same_identity():
    spellings = [
        "https://github.com/acme/terraform-modules.git",
        "https://github.com/acme/terraform-modules",
        "git::https://github.com/acme/terraform-modules.git",
        "git@github.com:acme/terraform-modules.git",
        "ssh://git@github.com/acme/terraform-modules.git",
        "HTTPS://GitHub.com/acme/terraform-modules/",
    ]
    assert {normalize_repository(s) for s in spellings} == {"github.com/acme/terraform-modules"}
    assert normalize_repository("/home/me/checkout") is None


# --- the extractor's seam records ----------------------------------------------


def test_a_non_local_module_source_is_a_seam_record_carrying_the_outputs_it_serves():
    extractor = get_extractor("terraform")
    main = extractor.extract_all(
        "envs/prod/main.tf", INFRA, (FIXTURES / "terraform/envs/prod/main.tf").read_bytes()
    )
    by_call = {r.caller_qualified_name: r for r in main.module_sources}
    assert set(by_call) == {"envs.prod.module.shared_vpc", "envs.prod.module.registry_vpc"}
    shared = by_call["envs.prod.module.shared_vpc"]
    assert shared.caller_component_id == f"{INFRA}::envs.prod.module.shared_vpc"
    assert shared.source == "git::https://github.com/acme/terraform-modules.git//vpc?ref=v1.4.0"
    match = shared.to_match()
    assert isinstance(match, ModuleSourceMatch)
    assert (match.repository, match.subdir, match.ref) == (
        "github.com/acme/terraform-modules",
        "vpc",
        "v1.4.0",
    )
    # A local source is an intra-space REFERENCES edge, never a seam record.
    assert "envs.prod.module.vpc" not in by_call
    # The outputs read through the call are collected where the read happens.
    shared_file = extractor.extract_all(
        "envs/prod/shared.tf", INFRA, (FIXTURES / "terraform/envs/prod/shared.tf").read_bytes()
    )
    assert shared_file.module_outputs == {"envs.prod.module.shared_vpc": ["vpc_id"]}


def test_a_remote_state_data_source_is_a_seam_record_and_a_backend_block_is_a_declaration():
    extractor = get_extractor("terraform")
    consumer = extractor.extract_all(
        "envs/prod/main.tf", INFRA, (FIXTURES / "terraform/envs/prod/main.tf").read_bytes()
    )
    [state] = consumer.remote_states
    assert state.caller_component_id == f"{INFRA}::envs.prod.data.terraform_remote_state.dns"
    assert (state.backend, state.key) == ("s3", "dns/terraform.tfstate")
    assert state.to_match() == RemoteStateMatch(backend="s3", key="dns/terraform.tfstate")
    provider = extractor.extract_all(
        "main.tf", DNS, (FIXTURES / "terraform-dns/main.tf").read_bytes()
    )
    assert provider.state_keys == ["s3:dns/terraform.tfstate"]
    # `backend "s3" {}` with no key declares nothing: partial configuration is a
    # runtime input, and a guessed key would resolve to the wrong state.
    vpc = extractor.extract_all(
        "modules/vpc/main.tf", INFRA, (FIXTURES / "terraform/modules/vpc/main.tf").read_bytes()
    )
    assert vpc.state_keys == []


def test_the_json_variant_yields_the_same_seam_records():
    js = get_extractor("terraform-json")
    result = js.extract_all(
        "envs/prod/x.tf.json",
        INFRA,
        b"""{
      "terraform": {"backend": {"s3": {"bucket": "b", "key": "net/terraform.tfstate"}}},
      "module": {"net": {"source": "git::https://github.com/acme/net.git//base?ref=v2"}},
      "data": {"terraform_remote_state": {"dns": {"backend": "s3",
                "config": {"bucket": "acme-tfstate", "key": "dns/terraform.tfstate"}}}},
      "resource": {"aws_ssm_parameter": {"p": {"value": "${module.net.vpc_id}"}}}
    }""",
    )
    assert result.state_keys == ["s3:net/terraform.tfstate"]
    [source] = result.module_sources
    assert source.to_match().repository == "github.com/acme/net" and source.to_match().ref == "v2"
    [state] = result.remote_states
    assert (state.backend, state.key) == ("s3", "dns/terraform.tfstate")
    assert result.module_outputs == {"envs.prod.module.net": ["vpc_id"]}


# --- the builder ------------------------------------------------------------------


def test_the_builder_declares_state_keys_and_collects_the_seam_records():
    dns = _dns()
    assert dns.state_keys == ["s3:dns/terraform.tfstate"]
    assert SpaceDeclarations.of(dns).state_keys == ["s3:dns/terraform.tfstate"]
    assert SpaceDeclarations.of(dns).repo_url == "https://github.com/acme/dns.git"
    builder = KnowledgeBaseBuilder(INFRA, "https://github.com/acme/infra.git", "a" * 40)
    builder.process_repository(FIXTURES / "terraform", exclude_patterns=[])
    assert {r.caller_qualified_name for r in builder.module_sources} == {
        "envs.prod.module.shared_vpc",
        "envs.prod.module.registry_vpc",
    }
    [shared] = [r for r in builder.module_sources if r.caller_qualified_name.endswith("shared_vpc")]
    # Outputs are attached to the record whatever file read them.
    assert shared.outputs == ["vpc_id"]
    assert [r.key for r in builder.remote_states] == ["dns/terraform.tfstate"]


def test_state_keys_and_repo_url_ride_the_declaration_prefix():
    kb = _dns()
    prefix = kb.model_dump_json(exclude_none=True)[:4096]
    declared = declarations_from_prefix(DNS, prefix)
    assert declared is not None
    assert declared.state_keys == ["s3:dns/terraform.tfstate"]
    assert declared.repo_url == "https://github.com/acme/dns.git"
    assert declared.kind == "infra"


def test_a_module_output_read_through_a_local_call_reaches_the_output_node():
    kb = _infra()
    refs = {k: set(v) for k, v in kb.references.items()}
    record = refs[f"{INFRA}::envs.prod.aws_route53_record.payments"]
    # The reference lands on the module call, and on the output it names.
    assert f"{INFRA}::envs.prod.module.vpc" in record
    assert f"{INFRA}::modules.vpc.output.vpc_id" in record
    # A read through a cross-space module adds nothing here: that is the seam's job.
    ssm = refs[f"{INFRA}::envs.prod.aws_ssm_parameter.shared_vpc_id"]
    assert ssm == {f"{INFRA}::envs.prod.module.shared_vpc"}


# --- the linker ---------------------------------------------------------------------


def _declared(kb: KnowledgeBase) -> SpaceDeclarations:
    return SpaceDeclarations.of(kb)


def _linker(caller: KnowledgeBase, siblings, module_sources, remote_states, reads=None):
    kbs = {kb.space_id: kb for kb in siblings}
    reads = [] if reads is None else reads

    def load(space_id):
        reads.append(space_id)
        return kbs[space_id].components if space_id in kbs else []

    return InfraLinker(
        module_sources,
        remote_states,
        {kb.space_id: _declared(kb) for kb in siblings},
        load,
        owner_space_id=caller.space_id,
    )


def _records(kb_root: Path):
    builder = KnowledgeBaseBuilder(INFRA, "https://github.com/acme/infra.git", "a" * 40)
    builder.process_repository(kb_root, exclude_patterns=[])
    return builder.module_sources, builder.remote_states


def test_a_git_source_resolves_to_the_sibling_module_node_and_a_registry_source_stays_pending():
    infra, modules = _infra(), _modules()
    sources, _ = _records(FIXTURES / "terraform")
    reads: list = []
    result = _linker(infra, [modules], sources, [], reads).link()
    by_from = {e.from_id: e for e in result.edges}
    shared = by_from[f"{INFRA}::envs.prod.module.shared_vpc"]
    assert shared.to_id == f"{MODULES}::vpc"
    assert shared.edge_type == MODULE_EDGE_TYPE and shared.edge_type in INFRA_EDGE_TYPES
    assert shared.source == "ast" and shared.confidence == 1.0
    # The pin is a tag and the space is a branch: visible, never papered over.
    assert "ref v1.4.0" in shared.evidence and "branch main" in shared.evidence
    assert "differs" in shared.evidence
    assert "vpc_id" in shared.evidence
    registry = by_from[f"{INFRA}::envs.prod.module.registry_vpc"]
    assert registry.pending and "registry" in registry.evidence
    assert isinstance(registry.match, ModuleSourceMatch) and registry.match.repository is None
    assert result.statistics["module_edges_resolved"] == 1
    assert result.statistics["module_sources_registry"] == 1
    assert result.statistics["module_edges_pending"] == 1
    assert reads == [MODULES], "only the matched repository's components are opened"


def test_a_repository_nobody_in_scope_is_leaves_the_source_pending_with_its_template():
    infra = _infra()
    sources, _ = _records(FIXTURES / "terraform")
    result = _linker(infra, [], sources, [], []).link()
    shared = next(e for e in result.edges if e.from_id.endswith("shared_vpc"))
    assert shared.pending and "no space in scope" in shared.evidence
    assert shared.match.repository == "github.com/acme/terraform-modules"


def test_a_matched_repository_without_the_subdirectory_is_pending_and_says_so():
    infra, modules = _infra(), _modules()
    sources, _ = _records(FIXTURES / "terraform")
    renamed = [
        ModuleSource(
            space_id=INFRA,
            caller_qualified_name=s.caller_qualified_name,
            caller_component_id=s.caller_component_id,
            source=s.source.replace("//vpc", "//network"),
            outputs=s.outputs,
        )
        for s in sources
        if s.caller_qualified_name.endswith("shared_vpc")
    ]
    result = _linker(infra, [modules], renamed, [], []).link()
    [edge] = result.edges
    assert edge.pending and "no module directory network" in edge.evidence


def test_remote_state_resolves_through_the_declared_backend_key():
    infra, dns = _infra(), _dns()
    _, states = _records(FIXTURES / "terraform")
    reads: list = []
    result = _linker(infra, [dns], [], states, reads).link()
    [edge] = result.edges
    assert edge.edge_type == STATE_EDGE_TYPE
    assert edge.from_id == f"{INFRA}::envs.prod.data.terraform_remote_state.dns"
    assert edge.to_id == f"{DNS}::[root]"
    assert isinstance(edge.match, RemoteStateMatch)
    assert reads == [DNS]
    # Nobody declares the key: pending, self-describing.
    alone = _linker(infra, [], [], states, []).link()
    [pending] = alone.edges
    assert pending.pending and "s3:dns/terraform.tfstate" in pending.evidence


def test_seam_records_round_trip_through_the_shard():
    infra, modules, dns = _infra(), _modules(), _dns()
    sources, states = _records(FIXTURES / "terraform")
    edges = _linker(infra, [modules, dns], sources, states, []).link().edges
    back_sources = [r for r in (ModuleSource.from_edge(INFRA, e) for e in edges) if r]
    back_states = [r for r in (RemoteState.from_edge(INFRA, e) for e in edges) if r]
    assert {r.caller_component_id for r in back_sources} == {r.caller_component_id for r in sources}
    assert {r.source for r in back_sources} == {r.source for r in sources}
    assert [r.key for r in back_states] == ["dns/terraform.tfstate"]
    # And the other mechanisms' readers ignore them, as they ignore each other's.
    assert all(ClientCall.from_edge(INFRA, e) is None for e in edges)
    # A pending edge round-trips too: it is what a reconcile retries.
    assert any(r.source.startswith("terraform-aws-modules") for r in back_sources)


# --- through _link_spaces ------------------------------------------------------------


class _CountingStorage:
    def __init__(self, kbs):
        self._kbs = kbs
        self.kb_reads: list = []
        self.declaration_reads: list = []

    def read_knowledge_base(self, space_id):
        self.kb_reads.append(space_id)
        return self._kbs.get(space_id)

    def read_declarations(self, space_id):
        self.declaration_reads.append(space_id)
        kb = self._kbs.get(space_id)
        return None if kb is None else SpaceDeclarations.of(kb)

    def read_cross_repo_edges(self, space_id):
        return None


def test_link_spaces_resolves_the_infra_seams_reading_only_the_matched_siblings():
    infra, modules, dns = _infra(), _modules(), _dns()
    sources, states = _records(FIXTURES / "terraform")
    docs = KnowledgeBase(
        space_id="wiki@confluence",
        repo_url="https://acme.atlassian.net/wiki",
        commit_sha="c" * 40,
        kind="docs",
    )
    storage = _CountingStorage({INFRA: infra, MODULES: modules, DNS: dns, "wiki@confluence": docs})
    edges, _, _ = _link_spaces(
        storage,
        [INFRA, MODULES, DNS, "wiki@confluence"],
        caller_space_id=INFRA,
        client_calls=[],
        symbol_imports=[],
        module_sources=sources,
        remote_states=states,
    )
    assert edges is not None
    by_type = {}
    for e in edges.edges:
        by_type.setdefault(e.edge_type, []).append(e)
    assert {e.to_id for e in by_type[MODULE_EDGE_TYPE]} == {f"{MODULES}::vpc", None}
    assert [e.to_id for e in by_type[STATE_EDGE_TYPE]] == [f"{DNS}::[root]"]
    assert set(storage.kb_reads) == {MODULES, DNS}
    assert "wiki@confluence" in storage.declaration_reads
    outcome = LinkOutcome(hyperspace_id="h", scope=[INFRA], edges=edges)
    assert outcome.infra_count == 2
    assert outcome.as_stats()["cross_repo_infra_edges"] == 2
    assert outcome.symbol_count == 0


def test_a_flagless_trace_crosses_a_resolved_module_source_edge():
    infra, modules = _infra(), _modules()
    graph = GraphTraversal(include_documents=False)
    graph.load_knowledge_base(infra)
    graph.load_knowledge_base(modules)
    sources, _ = _records(FIXTURES / "terraform")
    edges = _linker(infra, [modules], sources, [], []).link().edges
    graph.add_cross_repo_edges(edges)
    call = f"{INFRA}::envs.prod.module.shared_vpc"
    assert f"{MODULES}::vpc" in graph.get_callees(call)
    # And on into the called module's outputs by the sibling's own CONTAINS.
    assert f"{MODULES}::vpc.output.vpc_id" in graph.get_callees(f"{MODULES}::vpc")
