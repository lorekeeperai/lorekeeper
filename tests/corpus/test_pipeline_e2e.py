"""End-to-end pipeline assertions over a real corpus.

Deliberately scoped to behaviour that **works today**, so this suite is
meaningfully green and can gate CI. Capabilities that do not exist yet
(the MCP protocol, cross-repo edge production) are *measured* by
``benchmarks.baseline`` rather than asserted here - a red suite gates nothing.

Both of this suite's absence tripwires have now fired and been replaced by tests
that assert the working behaviour, which is what a fired tripwire is *for*:
``test_mcp_protocol_absent`` -> ``test_mcp_protocol_is_served`` (plus
``test_ab_arm_b_is_unblocked`` and ``test_tools_use_the_real_traverser_api``) when
the MCP surface landed, and ``test_llm_summaries_absent`` ->
``test_prose_layer_is_produced_for_every_space`` when the prose layer landed.
No test now pins an absence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import pytest
from click.testing import CliRunner

from lorekeeper.cli import cli
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.linker import CrossRepoLinker, pending_edge
from lorekeeper.cross_repo.route_detector import Route, route_qualified_name
from lorekeeper.ingestion.service_identity import space_id_for
from lorekeeper.ingestion.summarizer import ProseGenerator, deterministic_overview
from lorekeeper.models.schema import (Component,
    CrossRepoEdges,
    # Hyperspace is still used by FsStorage below. EmbeddingIndex is
    Hyperspace,
    IngestionStatus,
    KnowledgeBase,
    SpaceConfiguration,
    SpaceOverview,
)
from lorekeeper.storage.s3_storage import declarations_from_prefix

from .corpora import CLI_DEFAULT_EXCLUDES, TRAIN_TICKET, Corpus

pytestmark = [pytest.mark.corpus, pytest.mark.slow]

# One mid-sized service used for the single-space CLI tests. It has real
# RestTemplate call sites and real Spring routes, so it exercises both detectors.
# The service name is what a URL addresses; the space ID is the branch-qualified
# address the store keys on, and the two are deliberately different strings.
SAMPLE_SERVICE = "ts-preserve-service"
SAMPLE_SPACE = space_id_for(SAMPLE_SERVICE, TRAIN_TICKET.branch)


class FsStorage:
    """Filesystem-backed stand-in for ``S3Storage``, mirroring the real keyspace.

    Key templates are copied verbatim from ``s3_storage.py`` so a test can assert
    the layout DESIGN's "Storage & query" defines. Every storage-touching test in
    the existing suite injects a fake covering only two methods and asserts
    nothing about keys; this covers the artifacts ``ingest`` and
    ``_link_spaces`` produce.
    """

    def __init__(self, root: Path):
        self.root = root
        self.keys: List[str] = []
        self.kb_reads: List[str] = []
        self.declaration_reads: List[str] = []

    def _put(self, key: str, payload: str) -> str:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload)
        self.keys.append(key)
        return key

    def _get(self, key: str) -> Optional[str]:
        path = self.root / key
        return path.read_text() if path.exists() else None

    # --- knowledge base ---
    def write_knowledge_base(self, kb: KnowledgeBase) -> str:
        return self._put(f"spaces/{kb.space_id}/knowledge_base.json", kb.model_dump_json(indent=2)
        )

    def read_knowledge_base(self, space_id: str) -> Optional[KnowledgeBase]:
        self.kb_reads.append(space_id)
        raw = self._get(f"spaces/{space_id}/knowledge_base.json")
        return KnowledgeBase.model_validate_json(raw) if raw else None

    def read_declarations(self, space_id: str):
        raw = self._get(f"spaces/{space_id}/knowledge_base.json")
        if raw is None:
            return None
        self.declaration_reads.append(space_id)
        return declarations_from_prefix(space_id, raw)

    # --- configuration rows ---
    def write_configuration(self, configuration: SpaceConfiguration) -> str:
        return self._put(
            f"spaces/{configuration.space_id}/configuration.json",
            configuration.model_dump_json(indent=2, exclude_none=True),
        )

    # --- prose overview (markdown, not JSON) ---
    def write_overview(self, overview: SpaceOverview) -> str:
        return self._put(f"spaces/{overview.space_id}/overview.md", overview.to_markdown()
        )

    def read_overview(self, space_id: str) -> Optional[SpaceOverview]:
        raw = self._get(f"spaces/{space_id}/overview.md")
        return SpaceOverview.from_markdown(raw, space_id=space_id) if raw else None

    # --- seam shard (the join the cross-repo linker reads) ---
    # --- cross-repo edges (one shard per owning space) ---
    def write_cross_repo_edges(self, edges: CrossRepoEdges) -> str:
        # Same refusal as S3Storage: an unowned document has no shard key.
        assert edges.space_id, "cross-repo edges must name their owning space"
        return self._put(f"spaces/{edges.space_id}/cross_repo_edges.json",
            edges.model_dump_json(indent=2),
        )

    def read_cross_repo_edges(self, space_id: str) -> Optional[CrossRepoEdges]:
        raw = self._get(f"spaces/{space_id}/cross_repo_edges.json")
        return CrossRepoEdges.model_validate_json(raw) if raw else None

    # --- hyperspaces (bucket root; the linking boundary) ---
    def write_hyperspace(self, hyperspace: Hyperspace) -> str:
        return self._put(f"hyperspaces/{hyperspace.id}.json", hyperspace.model_dump_json(indent=2)
        )

    def read_hyperspace(self, hyperspace_id: str) -> Optional[Hyperspace]:
        raw = self._get(f"hyperspaces/{hyperspace_id}.json")
        return Hyperspace.model_validate_json(raw) if raw else None

    def list_hyperspaces(self) -> List[str]:
        base = self.root / "hyperspaces"
        if not base.exists():
            return []
        return sorted(p.stem for p in base.iterdir() if p.suffix == ".json")

    # The link step reads the hyperspace's optional alias table; none here.
    def read_link_config(self, hyperspace_id: str, *, strict: bool = False):
        return None

    # --- status ---
    def write_status(self, status: IngestionStatus) -> str:
        return self._put(f"spaces/{status.space_id}/status.json", status.model_dump_json(indent=2)
        )

    def read_status(self, space_id: str) -> Optional[IngestionStatus]:
        raw = self._get(f"spaces/{space_id}/status.json")
        return IngestionStatus.model_validate_json(raw) if raw else None

    def list_spaces(self) -> List[str]:
        base = self.root / "spaces"
        return sorted(p.name for p in base.iterdir() if p.is_dir()) if base.exists() else []


# --- fixtures --------------------------------------------------------------


@pytest.fixture(scope="module")
def ingested_kb(train_ticket: Corpus, train_ticket_spaces: Dict[str, Path], tmp_path_factory
) -> KnowledgeBase:
    """Ingest one real service via the CLI and return the parsed KB.

    Uses ``--local-only --no-embeddings`` so the run is offline and free.
    """
    out = tmp_path_factory.mktemp("kb") / f"{SAMPLE_SPACE}_kb.json"
    args = [
        "ingest",
        str(train_ticket_spaces[SAMPLE_SPACE]),
        "--space-id",
        SAMPLE_SPACE,
        # Every ingest names one; --local-only records no membership, so it is inert.
        "--hyperspace",
        "train-ticket",
        "--local-only",
        "--no-embeddings",
        "-o",
        str(out),
    ]
    # --exclude REPLACES the CLI defaults, so the full set must be restated.
    for pattern in train_ticket.exclude:
        args += ["--exclude", pattern]

    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, f"ingest failed:\n{result.output}"
    assert out.exists(), f"no KB written to {out}\n{result.output}"
    return KnowledgeBase.model_validate_json(out.read_text())


# --- corpus integrity ------------------------------------------------------


def test_excludes_only_node_modules():
    """What to exclude is the operator's decision per ingest, not this harness's.

    So the corpus carries no exclude of its own: only ``node_modules``, and only
    because the CLI defaults already hold it. This repo commits 1,693 files under
    ``node_modules`` despite shipping 9 ``.gitignore`` files, which is what earns
    that one pattern its place - re-admitting it alone took the corpus from 1,957
    components to 12,818 and ID collisions from 0 to 208, i.e. the numbers would
    describe npm packages and angular.js rather than train-ticket.

    Two patterns previously added here were measurement bugs, not hygiene:

    * ``src/test`` hid 78 first-party Java test files from the index while leaving
      them on disk. The A/B task requires existing unit tests still compile and
      pass, so they are in scope of the work - and the control arm greps them off
      disk freely while the treatment arm could not see them at all. That is a bias
      against the treatment, and it was present in every prior run.
    * ``static/assets`` / ``static/js`` dropped 97 tracked files to avoid the
      vendored bundles among them, taking first-party JavaScript with them.

    Neither belongs in a persisted exclude set anywhere: an operator who chooses to
    skip vendored code passes ``--exclude`` for that ingest.
    """
    assert TRAIN_TICKET.exclude == CLI_DEFAULT_EXCLUDES
    assert "node_modules" in TRAIN_TICKET.exclude
    # Named individually so a re-added pattern fails here rather than in a number.
    for readmitted in ("src/test", "static", "static/assets", "static/js", "old-docs"):
        assert readmitted not in TRAIN_TICKET.exclude


def test_corpus_is_at_pinned_sha(train_ticket: Corpus, train_ticket_root: Path):
    """Measurements are only comparable if the corpus is pinned."""
    import subprocess

    head = subprocess.run(["git", "rev-parse", "HEAD"],
        cwd=train_ticket_root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert head == train_ticket.pinned_sha


def test_every_service_maps_to_its_own_space(train_ticket_spaces: Dict[str, Path]):
    """A monorepo must split per service or cross-repo linking is meaningless.

    The linker matches a call's host against each space's declared service name,
    so collapsing 47 services into one space leaves nothing to discriminate on.
    Each space is addressed by source *and* branch, so one repo on two branches
    would be two of these rather than one overwriting the other. The 48th is the
    estate's infra member, `ts-infra`: a repository of its own, so it
    is addressed at its own default branch and is the one space not `@master`.
    """
    assert len(train_ticket_spaces) == 48
    assert "ts-infra@main" in train_ticket_spaces
    assert SAMPLE_SPACE in train_ticket_spaces
    assert all(name.startswith("ts-") for name in train_ticket_spaces)
    members = {member.space_id for member in TRAIN_TICKET.members}
    assert members == {"ts-infra@main"}
    assert all(
        name.endswith(f"@{TRAIN_TICKET.branch}")
        for name in train_ticket_spaces
        if name not in members
    )


def test_service_names_come_from_declared_evidence(train_ticket: Corpus, train_ticket_spaces: Dict[str, Path]
):
    """42 of 48 spaces declare their own name; for 6 the repo name is all there is.

    `ts-infra` is one of the six: an infra space declares what it *provisions*, never a
    service name of its own, so the repo-name fallback is correct for it (TD26/TD27).
    Its three vendored charts `charts/{mysql,nacos,rabbitmq}/Chart.yaml` sit below
    the depth the `chart` rung reads, and would be a tie even if they did not.

    The ladder was widened past Spring and containers. One space moved:
    `ts-ticket-office-service`, a Node service, from `repo-name` to `package-json` -
    its `package.json` declares `ts-ticket-office-service`, identical to the repo
    name, so no edge can move. The rule this pins: `spring` holds at 41, new kinds
    may appear, `repo-name` only falls or holds (<= 7), and the exact Counter is
    asserted so a format silently dropping out is caught.

    Resolving `http://ts-basic-service/...` used to work only because the directory
    happened to be named that - the authoritative name was sitting unread in
    `application.yml`. The counts are asserted rather than assumed: a drop means
    evidence extraction quietly stopped reading a format.
    """
    from collections import Counter

    from lorekeeper.ingestion.service_identity import repo_name_of, resolve_service_name

    identities = {
        space_id: resolve_service_name(space_root,
            fallback=repo_name_of(space_id),
            exclude_patterns=train_ticket.exclude,
        )
        for space_id, space_root in train_ticket_spaces.items()
    }

    evidence = Counter(i.evidence for i in identities.values())
    assert evidence["spring"] == 41
    assert evidence["repo-name"] <= 7
    assert evidence == {"spring": 41, "repo-name": 6, "package-json": 1}
    assert {
        repo_name_of(space_id)
        for space_id, identity in identities.items()
        if identity.evidence == "repo-name"
    } == {
        "ts-avatar-service",
        "ts-common",
        "ts-infra",
        "ts-news-service",
        "ts-ui-dashboard",
        "ts-voucher-service",
    }
    # The index the linker keys on is no longer an identity map: no space is
    # addressed by the name a URL uses for it.
    assert not any(space_id == identity.name for space_id, identity in identities.items())


# --- knowledge base --------------------------------------------------------


def test_ingest_produces_components_and_call_graph(ingested_kb: KnowledgeBase):
    """The real CLI on a real Spring service yields a non-trivial KB.

    ts-preserve-service has 7 first-party Java files yielding ~31 components; the
    floor is set below that so normal upstream drift does not trip it.
    """
    assert ingested_kb.space_id == SAMPLE_SPACE
    # The two identities the ingest resolves separately: the address it was given,
    # and the network name it read out of the repo's own application.yml.
    assert ingested_kb.service_name == SAMPLE_SERVICE
    assert len(ingested_kb.components) >= 25
    assert ingested_kb.call_graph, "no resolved call edges at all"


def test_language_breakdown_sums_to_component_count(ingested_kb: KnowledgeBase):
    """metadata.language_breakdown must account for every component."""
    breakdown = ingested_kb.metadata.get("language_breakdown") or {}
    assert breakdown, "no language_breakdown in metadata"
    assert sum(breakdown.values()) == len(ingested_kb.components)


def test_component_ids_are_namespaced_by_space(ingested_kb: KnowledgeBase):
    """The ID prefix identifies the owning repo."""
    assert all(c.id.startswith(f"{SAMPLE_SPACE}::") for c in ingested_kb.components)


def test_call_graph_endpoints_exist_as_components(ingested_kb: KnowledgeBase):
    """A resolved call edge must point at a component that is actually present."""
    known = {c.id for c in ingested_kb.components}
    dangling = {
        callee
        for callers in ingested_kb.call_graph.values()
        for callee in callers
        if callee not in known
    }
    assert not dangling, f"call graph references absent components: {sorted(dangling)[:5]}"


# --- keyspace --------------------------------------------------------------


def test_keyspace_matches_design(ingested_kb: KnowledgeBase, tmp_path: Path):
    """Assert the exact S3 keys the pipeline writes."""
    storage = FsStorage(tmp_path)
    storage.write_knowledge_base(ingested_kb)
    # overview.md joined the keyspace with the prose layer.
    storage.write_overview(deterministic_overview(ingested_kb))
    storage.write_status(IngestionStatus(space_id=SAMPLE_SPACE,
            repo_url="https://github.com/FudanSELab/train-ticket.git",
            status="completed",
            last_commit_sha="deadbeef",
        )
    )
    storage.write_cross_repo_edges(CrossRepoEdges(space_id=SAMPLE_SPACE, edges=[]))
    # The space's configuration rows, its own object beside the KB.
    storage.write_configuration(SpaceConfiguration(space_id=SAMPLE_SPACE, commit_sha="deadbeef"))
    # Hyperspace authoring added this key: `ingest --hyperspace` and the `hyperspace` commands
    # write it, and it is what bounds cross-repo linking.
    storage.write_hyperspace(Hyperspace(id="train-ticket", name="Train Ticket", space_ids=[SAMPLE_SPACE])
    )

    assert set(storage.keys) == {
        f"spaces/{SAMPLE_SPACE}/knowledge_base.json",
        f"spaces/{SAMPLE_SPACE}/overview.md",
        f"spaces/{SAMPLE_SPACE}/status.json",
        # This moved under the owning space's prefix. At bucket root it was
        # a single object every ingest read-modify-wrote, so two concurrent
        # ingests silently discarded each other's edges; per space it has exactly
        # one writer.
        f"spaces/{SAMPLE_SPACE}/cross_repo_edges.json",
        f"spaces/{SAMPLE_SPACE}/configuration.json",
        "hyperspaces/train-ticket.json",
    }
    # `embeddings.json` left this keyspace with the S3 Vectors index and there is nothing to
    # replace it with here: vectors live in a separate S3 Vectors bucket, so the
    # KB bucket holds no vector object at all.
    assert not any("embedding" in k or "vector" in k for k in storage.keys)
    assert not hasattr(FsStorage, "write_embeddings")
    # cross_repo_edges.json is a per-space shard, so nothing but the
    # hyperspace definition sits at the bucket root any more.
    assert [k for k in storage.keys if "/" not in k] == []
    assert storage.list_spaces() == [SAMPLE_SPACE]
    assert storage.list_hyperspaces() == ["train-ticket"]


def test_knowledge_base_round_trips(ingested_kb: KnowledgeBase, tmp_path: Path):
    """Write then read must preserve components and the call graph."""
    storage = FsStorage(tmp_path)
    storage.write_knowledge_base(ingested_kb)
    reloaded = storage.read_knowledge_base(SAMPLE_SPACE)

    assert reloaded is not None
    assert len(reloaded.components) == len(ingested_kb.components)
    assert reloaded.call_graph == ingested_kb.call_graph
    assert {c.id for c in reloaded.components} == {c.id for c in ingested_kb.components}


# --- cross-repo ------------------------------------------------------------


def _serving_kb(space_id: str, service_name: str, handler: str, path: str
) -> KnowledgeBase:
    """A space's graph as an ingest leaves it: one route contract and its handler.

    ``service_name`` is passed separately because it is a separate fact - the name
    a caller's URL addresses, not the space's storage address.
    """
    route = Component(id=f"{space_id}::{route_qualified_name('POST', path)}",
        type="route",
        name=f"POST {path}",
        qualified_name=route_qualified_name("POST", path),
        file_path=f"{space_id}/src/main/java/Controller.java",
        start_line=36,
        language="java",
        space_id=space_id,
        framework="spring",
    )
    handler_component = Component(id=f"{space_id}::{handler}",
        type="method",
        name=handler.rsplit(".", 1)[-1],
        qualified_name=handler,
        file_path=f"{space_id}/src/main/java/Controller.java",
        start_line=37,
        language="java",
        space_id=space_id,
    )
    return KnowledgeBase(space_id=space_id,
        repo_url=f"https://github.com/FudanSELab/{service_name}.git",
        commit_sha="deadbeef",
        service_name=service_name,
        components=[route, handler_component],
        handled_by={route.id: [handler_component.id]},
    )


def test_linker_resolves_a_real_seam():
    """The linker is correct when handed correct seam records.

    This matters because the corpus currently yields **zero** edges end to end.
    That deficit is detection, not matching - and this test is what keeps the two
    apart, so fixing the detectors cannot be confused with fixing the
    linker. Both records below describe a genuine Train Ticket call:
    ts-preserve-service -> ts-basic-service.
    """
    routes = [
        Route(space_id="ts-basic-service",
            handler_qualified_name="fdse.microservice.controller.BasicController.queryForTravel",
            method="POST",
            path="/api/v1/basicservice/basic/travel",
            file_path="ts-basic-service/src/main/java/fdse/microservice/controller/BasicController.java",
            line=36,
            framework="spring",
        )
    ]
    calls = [
        ClientCall(space_id="ts-preserve-service",
            caller_qualified_name="preserve.service.PreserveServiceImpl.preserve",
            method="POST",
            url_pattern="http://ts-basic-service/api/v1/basicservice/basic/travel",
            file_path="ts-preserve-service/src/main/java/preserve/service/PreserveServiceImpl.java",
            line=129,
            client_type="resttemplate",
        )
    ]
    result = CrossRepoLinker(routes=routes,
        client_calls=calls,
        space_id_to_service_name={
            "ts-basic-service": "ts-basic-service",
            "ts-preserve-service": "ts-preserve-service",
        },
    ).link_calls_to_routes()

    assert len(result.matched_edges) == 1
    edge = result.matched_edges[0]
    assert edge.from_id.startswith("ts-preserve-service::")
    assert edge.to_id.startswith("ts-basic-service::")
    assert edge.confidence == pytest.approx(1.0)
    assert not result.unmatched_calls


def test_hyperspace_bounds_linking_across_real_spaces(train_ticket_spaces: Dict[str, Path], tmp_path: Path
):
    """A hyperspace of two real services must not resolve into a third.

    Seam records are constructed rather than detected, for the same reason as
    ``test_linker_resolves_a_real_seam``: the corpus yields zero edges end to end
    today, so relying on detection would make this vacuous. The space IDs,
    handler names and URL form are all real Train Ticket ones, and the store is
    the same filesystem mirror of the S3 keyspace used above.

    ``ts-food-service`` stands in for the "identical route in a third space"
    case: at 47 services in one corpus - let alone several hundred repos across an
    estate - a shared path is the norm, which is why the hyperspace is the
    boundary rather than an optimisation.
    """
    from lorekeeper.cli import _link_for_space

    caller = space_id_for("ts-preserve-service", TRAIN_TICKET.branch)
    callee = space_id_for("ts-basic-service", TRAIN_TICKET.branch)
    decoy = space_id_for("ts-food-service", TRAIN_TICKET.branch)
    for space_id in (caller, callee, decoy):
        assert space_id in train_ticket_spaces, f"{space_id} missing from corpus"

    shared_path = "/api/v1/basicservice/basic/travel"

    storage = FsStorage(tmp_path)
    storage.write_cross_repo_edges(CrossRepoEdges(space_id=caller,
            edges=[
                pending_edge(ClientCall(space_id=caller,
                    caller_qualified_name="preserve.service.PreserveServiceImpl.preserve",
                    method="POST",
                    # MERGE NOTE: was
                    # `http://ts_basic_service:12345`, an underscore host naming no
                    # space, chosen so matching fell through to the store-wide
                    # path-only lookup the hyperspace boundary was meant to guard. The linker
                    # deleted that fallback as a defect, so the host now names the
                    # target service - the form the sibling test below already uses.
                    # The boundary still decides the outcome: ts-food-service serves
                    # a byte-identical path and must not be reached.
                    url_pattern=f"http://ts-basic-service{shared_path}",
                    file_path="ts-preserve-service/src/main/java/PreserveServiceImpl.java",
                    line=129,
                    client_type="resttemplate",
                ))
            ],
        )
    )
    storage.write_knowledge_base(_serving_kb(callee,
        "ts-basic-service",
        "fdse.microservice.controller.BasicController.queryForTravel",
        shared_path,
    ))
    storage.write_knowledge_base(_serving_kb(decoy,
        "ts-food-service",
        "food.controller.FoodController.queryForTravel",
        shared_path,
    ))
    storage.write_hyperspace(Hyperspace(id="train-ticket-core",
            name="Train Ticket (core)",
            space_ids=[caller, callee],
        )
    )

    outcome = _link_for_space(storage, caller)

    assert outcome.resolved_count == 1
    resolved = [e for e in outcome.edges.edges if e.to_id is not None]
    edge = resolved[0]
    assert edge.from_id.startswith(f"{caller}::")
    assert edge.to_id.startswith(f"{callee}::"), "resolved outside the hyperspace"

    # The edge lands in the caller's own shard and names no third space.
    shard = storage.read_cross_repo_edges(caller)
    assert shard is not None and shard.space_id == caller
    assert "ts-food-service" not in shard.model_dump_json()
    # ts-basic-service was only a candidate, so its own shard was never written.
    assert storage.read_cross_repo_edges(callee) is None


def test_a_lone_real_space_still_records_its_seam_as_pending(tmp_path: Path):
    """Linking is unconditional, so a hyperspace of one gets a shard, not a skip.

    The recorded pending edge is what lets the seam resolve when the target
    service is ingested; a run that wrote nothing would need a full re-ingest.
    """
    from lorekeeper.cli import _link_for_space

    storage = FsStorage(tmp_path)
    storage.write_hyperspace(Hyperspace(id="train-ticket-core",
            name="Train Ticket (core)",
            space_ids=["ts-preserve-service"],
        )
    )
    call = ClientCall(space_id="ts-preserve-service",
        caller_qualified_name="preserve.service.PreserveServiceImpl.preserve",
        method="POST",
        url_pattern="http://ts-basic-service/api/v1/basicservice/basic/travel",
        file_path="ts-preserve-service/src/main/java/PreserveServiceImpl.java",
        line=129,
        client_type="resttemplate",
    )

    outcome = _link_for_space(storage, "ts-preserve-service", client_calls=[call])

    assert (outcome.resolved_count, outcome.pending_count) == (0, 1)
    assert outcome.as_stats()["cross_repo_link"] == "linked"
    assert "spaces/ts-preserve-service/cross_repo_edges.json" in storage.keys


def test_linking_is_deterministic_over_the_real_corpus(train_ticket: Corpus, train_ticket_root: Path
):
    """Reversing the route list must produce a byte-identical edge set.

    The old linker returned ``routes[0]`` with an ordering inherited from
    ``storage.list_spaces()``, so the same corpus produced different edge
    *targets* depending on S3 key or ingest order: measured over Train Ticket, one
    call's target flipped between two ``ts-order-other-service`` handlers. An
    ambiguity that should be flagged instead became a confident single edge whose
    identity depended on the weather.
    """
    from tests.corpus.seams import collect_seams, link_collected

    def dumps(result) -> List[str]:
        return [
            json.dumps(e.model_dump(mode="json"), sort_keys=True)
            for e in result.matched_edges
        ]

    seams = collect_seams(train_ticket, train_ticket_root)
    forward = link_collected(seams)
    assert forward.matched_edges, "no edges to compare - detection has regressed"

    # Routes reversed, calls untouched: the edge list must be byte-identical,
    # element for element. This is the exact hazard - candidate ordering coming
    # from the store rather than from the match.
    seams.routes.reverse()
    routes_reversed = link_collected(seams)
    assert dumps(forward) == dumps(routes_reversed)

    # Calls reversed too: the emission order follows the call list by design, so
    # here the *set* is what must be preserved - no edge gained, lost or retargeted.
    seams.calls.reverse()
    both_reversed = link_collected(seams)
    assert sorted(dumps(forward)) == sorted(dumps(both_reversed))
    assert forward.statistics == both_reversed.statistics


def test_no_edge_endpoint_dangles_over_the_real_corpus(train_ticket: Corpus, train_ticket_root: Path
):
    """Every edge endpoint must name a component that exists.

    This is the merge-safety property. The linker used to build endpoints as
    ``f"{space_id}::{qualified_name}"``; once IDs get a signature
    discriminator that string names nothing, every one of these edges dangles and
    the traversal drops each cross-repo hop without error. Endpoints are now
    resolved against the component set, keyed on the ``space_id``/
    ``qualified_name`` fields, so the property holds under either ID scheme.
    """
    from tests.corpus.seams import collect_seams, link_collected

    seams = collect_seams(train_ticket, train_ticket_root)
    result = link_collected(seams)
    component_ids = {c.id for c in seams.components}

    assert result.matched_edges, "no edges to check - detection has regressed"
    dangling = [
        e for e in result.matched_edges
        if e.from_id not in component_ids or e.to_id not in component_ids
    ]
    assert not dangling, (f"{len(dangling)}/{len(result.matched_edges)} edges have an endpoint that is "
        f"not a component ID; first: {dangling[0].from_id} -> {dangling[0].to_id}"
    )
    assert result.statistics["unresolved_endpoints"] == 0

    # A pending edge deliberately has no target; its source must still be real.
    for edge in result.pending_edges:
        assert edge.to_id is None
        assert edge.from_id in component_ids


def test_endpoints_survive_a_suffixed_id_scheme_over_the_real_corpus(train_ticket: Corpus, train_ticket_root: Path
):
    """The 144 edges must survive component IDs gaining a discriminator.

    IDs are built as ``f"{space_id}::{qualified_name}{discriminator}"`` where the
    old linker would have made every edge dangle, because it built ``to_id`` by
    concatenating a name that no longer matches any ID. Rather than depend on the
    merge to find that out, this rewrites the corpus's component IDs into the same
    shape and asserts nothing changes: same edge count, still zero dangling.

    The linker is not told the format. Resolution is keyed on ``Component.space_id``
    and ``Component.qualified_name``, so any scheme works.
    """
    from tests.corpus.seams import collect_seams, link_collected

    seams = collect_seams(train_ticket, train_ticket_root)
    plain = link_collected(seams)

    for index, component in enumerate(seams.components):
        arity = component.qualified_name.count(".")
        component.id = f"{component.space_id}::{component.qualified_name}#{arity}:{index:06x}"
    # MERGE NOTE: the walk stamps `route_component_id` on each route record
    # as it creates that route's node, so rewriting component IDs must drop the
    # stamps too - otherwise the records carry pre-rewrite IDs and this would
    # measure a stale cache rather than resolution. Cleared rather than re-stamped
    # deliberately: with nothing carried, `to_id` *must* come from the field-keyed
    # lookup, which is the property under test.
    for route in seams.routes:
        route.route_component_id = None
        route.handler_component_id = None
    suffixed_ids = {c.id for c in seams.components}
    # Every ID now carries a suffix, so the old synthesized form matches none.
    assert not any(f"{c.space_id}::{c.qualified_name}" in suffixed_ids for c in seams.components
    )

    suffixed = link_collected(seams)

    assert len(suffixed.matched_edges) == len(plain.matched_edges)
    assert suffixed.statistics["unresolved_endpoints"] == 0
    dangling = [
        e for e in suffixed.matched_edges
        if e.from_id not in suffixed_ids or e.to_id not in suffixed_ids
    ]
    assert not dangling, (f"{len(dangling)}/{len(suffixed.matched_edges)} edges dangle under a suffixed "
        f"ID scheme; first: {dangling[0].from_id} -> {dangling[0].to_id}"
    )
    # And the edges are the same edges, not merely the same count.
    assert [e.evidence for e in suffixed.matched_edges] == [
        e.evidence for e in plain.matched_edges
    ]


def test_ingest_then_link_resolves_endpoints_to_persisted_components(train_ticket: Corpus, train_ticket_spaces: Dict[str, Path], tmp_path: Path
):
    """The production path: ingest two real services, link, check the endpoints.

    Everything above drives the linker directly. This drives ``kb_builder`` ->
    ``_link_spaces``, which is how ``ingest`` reaches it, and asserts the resulting
    edge lands on component IDs that are actually in the persisted knowledge bases.

    ts-preserve-service -> ts-basic-service is a genuine Train Ticket call.
    """
    from lorekeeper.cli import _link_spaces
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    caller_space = space_id_for("ts-preserve-service", TRAIN_TICKET.branch)
    callee_space = space_id_for("ts-basic-service", TRAIN_TICKET.branch)
    storage = FsStorage(tmp_path)
    known: Dict[str, set] = {}

    for space_id in (caller_space, callee_space):
        builder = KnowledgeBaseBuilder(space_id=space_id,
            repo_url="https://github.com/FudanSELab/train-ticket.git",
            commit_sha=train_ticket.pinned_sha,
        )
        kb = builder.process_repository(train_ticket_spaces[space_id], exclude_patterns=list(train_ticket.exclude)
        )
        storage.write_knowledge_base(kb)
        known[space_id] = {c.id for c in kb.components}
        if space_id == caller_space:
            caller_calls = list(builder.client_calls)

    storage.kb_reads.clear()
    edges, routes_count, calls_count = _link_spaces(storage,
        [caller_space, callee_space],
        caller_space_id=caller_space,
        client_calls=caller_calls,
    )

    assert routes_count and calls_count
    assert edges is not None
    resolved = [e for e in edges.edges if e.to_id is not None]
    assert resolved, "no resolved cross-repo edge between two services that do call"

    all_ids = known[caller_space] | known[callee_space]
    for edge in resolved:
        assert edge.from_id in all_ids, f"dangling source: {edge.from_id}"
        assert edge.to_id in all_ids, f"dangling target: {edge.to_id}"
    assert any(e.from_id in known[caller_space] and e.to_id in known[callee_space]
        for e in resolved
    )

    # The cost bound, on real objects: the pass reads the targets the caller names
    # and nothing else - its own graph included, since it was handed its calls.
    assert storage.kb_reads == [callee_space], (f"read {storage.kb_reads} - a caller-driven join reads one KB per referenced "
        f"service, so linking cost must not scale with the hyperspace"
    )


def test_no_edge_crosses_into_the_callers_own_space_over_the_real_corpus(train_ticket: Corpus, train_ticket_root: Path
):
    """Candidates come from *other* spaces, and the URL names which.

    An intra-space ``CALLS_REMOTE`` would contradict the intra-repo ``CALLS``
    graph; an edge into a space the URL does not name is simply the wrong edge.
    Both were reachable earlier because there was no same-space guard and a
    resolved identity could be overridden by a store-wide path lookup.
    """
    from tests.corpus.seams import collect_seams, link_collected
    from lorekeeper.cross_repo.client_detector import extract_service_from_url

    seams = collect_seams(train_ticket, train_ticket_root)
    result = link_collected(seams)
    space_of = {c.id: c.space_id for c in seams.components}

    assert result.matched_edges
    for edge in result.matched_edges:
        from_space = space_of.get(edge.from_id)
        to_space = space_of.get(edge.to_id)
        assert from_space and to_space
        assert from_space != to_space, f"intra-space CALLS_REMOTE: {edge.evidence}"
        # The evidence carries the URL the match was made on; the service it names
        # must be the *declared name* of the space the edge lands in - not that
        # space's ID, which is an address and carries a branch.
        url = edge.evidence.split(" ", 1)[1].split(" -> ")[0]
        assert extract_service_from_url(url) == seams.service_names[to_space].lower()


# --- cross-space symbol coupling --------------------------------------------
# The corpus's non-HTTP coupling: `ts-common` serves no route and no caller names it
# in a URL, so the HTTP join resolves nothing of it. The three discriminating cases
# are asserted in tests/unit/test_symbol_linker.py; these pin the real estate.


def test_the_shared_library_resolves_symbol_edges_across_the_real_corpus(train_ticket: Corpus, train_ticket_root: Path
):
    """40 of 47 services import from ``ts-common``, and every edge lands on a component.

    The provider declares 52 types of which 33 are referenced - the caller-driven
    property on real data: what it exports and nobody imports produces nothing.

    395 rather than 264 since the corpus stopped excluding ``src/test``: the test
    sources import the same shared types their production code does, and one type is
    referenced only from a test. Still one provider and still 40 consumers - the extra
    references run along coupling that already existed rather than finding new.
    """
    from tests.corpus.seams import collect_seams, link_symbols

    seams = collect_seams(train_ticket, train_ticket_root)
    result = link_symbols(seams)
    provider = space_id_for("ts-common", train_ticket.branch)
    component_ids = {c.id for c in seams.components}

    assert len(result.matched_edges) == 395
    assert {e.to_id.split("::", 1)[0] for e in result.matched_edges} == {provider}
    assert len({e.from_id.split("::", 1)[0] for e in result.matched_edges}) == 40
    assert len({e.to_id for e in result.matched_edges}) == 33
    for edge in result.matched_edges:
        assert edge.from_id in component_ids and edge.to_id in component_ids
        assert edge.edge_type == "IMPORTS"
        assert edge.match.mechanism == "symbol"

    declared = {
        c.qualified_name
        for c in seams.components
        if c.space_id == provider and c.type == "class"
    }
    referenced = {e.match.qualified_name for e in result.matched_edges}
    assert referenced < declared, "a referenced symbol is not one the provider declares"


def test_the_providers_source_is_what_is_read_not_its_compiled_copy(train_ticket_spaces: Dict[str, Path]
):
    """``ts-common`` may ship a built ``target/`` alongside its sources.

    Asserted rather than assumed: ``target`` is in the default excludes, and it holds
    no ``.java`` at all, so the symbols resolved above come from ``src/main/java``. A
    ``git clone`` carries no build output, so when no built copy is there the test
    plants a throwaway ``target/classes/*.class`` for the duration of the check and
    removes it again - the property under test is the exclude rule, not how the
    corpus was obtained (it failed on every clean clone before this).
    """
    from lorekeeper.ingestion.kb_builder import should_exclude

    provider_root = train_ticket_spaces[space_id_for("ts-common", TRAIN_TICKET.branch)]
    planted: Optional[Path] = None
    if not list(provider_root.glob("target/**/*.class")):
        planted = provider_root / "target" / "classes" / "edu" / "fudan" / "common" / "Dummy.class"
        planted.parent.mkdir(parents=True)
        planted.write_bytes(b"\xca\xfe\xba\xbe")  # a class file's magic number, nothing else
    try:
        [built] = list(provider_root.glob("target/**/*.class"))[:1]
        assert list(provider_root.glob("src/main/java/edu/fudan/common/**/*.java"))
        assert list(provider_root.glob("target/**/*.java")) == []
        rel = built.relative_to(provider_root).as_posix()
        assert should_exclude(rel, CLI_DEFAULT_EXCLUDES), f"{rel} is not excluded by default"
        source = "src/main/java/edu/fudan/common/entity/Order.java"
        assert not should_exclude(source, CLI_DEFAULT_EXCLUDES)
    finally:
        if planted is not None:
            planted.unlink()
            for parent in [planted.parent, *planted.parents[1:]]:
                if parent == provider_root or parent.name == "":
                    break
                try:
                    parent.rmdir()
                except OSError:
                    break


def test_symbol_linking_adds_edges_without_disturbing_the_http_join(train_ticket: Corpus, train_ticket_spaces: Dict[str, Path], tmp_path: Path
):
    """Through the production link pass: two populations in one shard, told apart.

    A symbol edge resolves against a space the caller's URLs never name, so reading
    that space must not feed its routes into the path join - the HTTP edges have to
    be exactly the ones the same scope produced before symbols existed.
    """
    from lorekeeper.cli import _link_spaces
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    caller_space = space_id_for("ts-preserve-service", train_ticket.branch)
    callee_space = space_id_for("ts-basic-service", train_ticket.branch)
    provider = space_id_for("ts-common", train_ticket.branch)
    storage = FsStorage(tmp_path)
    scope = [caller_space, callee_space, provider]

    caller_calls: List[ClientCall] = []
    caller_imports: List = []
    for space_id in scope:
        builder = KnowledgeBaseBuilder(space_id=space_id,
            repo_url="https://github.com/FudanSELab/train-ticket.git",
            commit_sha=train_ticket.pinned_sha,
        )
        storage.write_knowledge_base(builder.process_repository(train_ticket_spaces[space_id], exclude_patterns=list(train_ticket.exclude)
            )
        )
        if space_id == caller_space:
            caller_calls = list(builder.client_calls)
            caller_imports = builder.symbol_imports

    edges, _routes, _calls = _link_spaces(storage,
        scope,
        caller_space_id=caller_space,
        client_calls=caller_calls,
        symbol_imports=caller_imports,
    )
    without, _r, _c = _link_spaces(storage,
        scope,
        caller_space_id=caller_space,
        client_calls=caller_calls,
        symbol_imports=[],
    )

    symbol_edges = [e for e in edges.edges if e.edge_type == "IMPORTS"]
    http_edges = [e for e in edges.edges if e.edge_type == "CALLS_REMOTE"]
    # `IMPORTS` spans both populations, so a target is only readable once the
    # pending ones are separated out.
    resolved = [e for e in symbol_edges if not e.pending]
    pending = [e for e in symbol_edges if e.pending]
    assert resolved, "ts-preserve-service imports edu.fudan.common and resolved none"
    assert all(e.to_id.split("::", 1)[0] == provider for e in resolved)
    assert pending, "every import resolved - the pending population is unexercised"
    assert all(e.to_id is None and e.match is not None for e in pending)
    assert [(e.from_id, e.to_id) for e in http_edges] == [
        (e.from_id, e.to_id) for e in without.edges
    ]


# --- prose layer ------------------------------------------------------------
# Was ``test_llm_summaries_absent``, a tripwire on the prose layer not existing.
# The prose layer landed, so these assert the behaviour instead. No Bedrock: the overview
# comes from the deterministic path and summaries from an injected stub, which is
# what keeps a real-corpus test free.


def test_prose_layer_is_produced_for_every_space(ingested_kb: KnowledgeBase, train_ticket_spaces: Dict[str, Path]
):
    """*Every* space has a non-empty overview - it is required.

    Asserted over all 47 real services, not just the sample, because "required"
    is a property of the corpus and not of one convenient repo.
    """
    overview = deterministic_overview(ingested_kb)
    assert overview.content.strip()
    assert overview.space_id == SAMPLE_SPACE
    # The stamp is what makes staleness detectable, so it must name a commit.
    assert overview.provenance.commit_sha == ingested_kb.commit_sha
    assert overview.provenance.source in ("llm", "heuristic")

    # Every space, including the ones with barely any code, still yields one.
    for space_id in train_ticket_spaces:
        empty_space = KnowledgeBase(space_id=space_id, repo_url="x", commit_sha=ingested_kb.commit_sha
        )
        assert deterministic_overview(empty_space).content.strip()


def test_overview_survives_a_write_read_cycle(ingested_kb: KnowledgeBase, tmp_path: Path
):
    """Prose and its provenance must both come back out of the keyspace."""
    storage = FsStorage(tmp_path)
    storage.write_overview(deterministic_overview(ingested_kb))
    reloaded = storage.read_overview(SAMPLE_SPACE)

    assert reloaded is not None
    assert reloaded.content.strip()
    assert reloaded.provenance.commit_sha == ingested_kb.commit_sha
    assert reloaded.provenance.source == "heuristic"


def test_summaries_are_absent_unless_enrich_is_requested(ingested_kb: KnowledgeBase):
    """Omitting --enrich must still leave the space fully represented.

    The cost asymmetry: per-component summaries are one call *per
    component*, so they are opt-in. Skipping them degrades ranking - it must not
    cost the space its components, call graph or overview.
    """
    assert not [c.id for c in ingested_kb.components if c.summary is not None]
    assert not [c.id for c in ingested_kb.components if c.summary_provenance]
    # ...and the space is nonetheless complete.
    assert len(ingested_kb.components) >= 25
    assert ingested_kb.call_graph
    assert deterministic_overview(ingested_kb).content.strip()


def test_enrichment_populates_summaries_on_real_components(ingested_kb: KnowledgeBase,
):
    """--enrich writes Component.summary, stamped, for real corpus components.

    The model is stubbed - what is under test is that the summarizer reaches every
    component of a genuinely extracted KB and that the cost is exactly one call
    each, which is the number that makes this branch expensive.
    """
    kb = ingested_kb.model_copy(deep=True)
    calls: List[str] = []

    class _Stub:
        def converse(self, **kwargs):
            calls.append(kwargs["messages"][0]["content"][0]["text"])
            return {
                "output": {"message": {"content": [{"text": "Summarized."}]}},
                "usage": {"inputTokens": 1, "outputTokens": 1},
            }

    written = ProseGenerator("stub-overview-model", "stub-summary-model", client=_Stub()
    ).summarize_knowledge_base(kb)

    assert written == len(kb.components)
    assert len(calls) == len(kb.components), "one Bedrock call per component"
    assert all(c.summary == "Summarized." for c in kb.components)
    assert all(c.summary_provenance
        and c.summary_provenance.source == "llm"
        and c.summary_provenance.commit_sha == kb.commit_sha
        for c in kb.components
    )


def test_mcp_protocol_is_served():
    """The MCP surface is real and reachable: it landed 2026-08-02.

    Was ``test_mcp_protocol_absent``. It asserted the ``mcp`` SDK was not even
    installed; the server now registers ``MCP_TOOLS`` through it and serves them
    over stdio, so this guards the replacement invariants instead. The protocol
    itself is exercised end-to-end - real client, real handshake, every tool
    called - in ``tests/integration/test_mcp_protocol.py``.
    """
    import importlib.util
    from pathlib import Path

    from lorekeeper.mcp_server import server as srv
    from lorekeeper.mcp_server.server import MCP_TOOLS, TOOL_METHODS, TOOL_NAMES

    assert importlib.util.find_spec("mcp") is not None, "the mcp SDK is required"

    source = Path(srv.__file__).read_text()
    assert "stdio_server" in source, "no transport is bound"
    assert all("inputSchema" in tool for tool in MCP_TOOLS), ("MCP requires 'inputSchema'; the old surface used 'parameters'"
    )
    # Every advertised name dispatches; a method-only fix is what let the tool
    # surface stay non-functional through two earlier fixes.
    assert sorted(TOOL_METHODS) == sorted(TOOL_NAMES)
    for name, method in TOOL_METHODS.items():
        assert callable(getattr(srv.LorekeeperMCPServer, method, None)), name


def test_tools_use_the_real_traverser_api(tmp_path):
    """``trace_dependencies`` and ``find_call_chain`` now hit methods that exist.

    Was ``test_broken_traverser_calls_are_still_broken``: ``server.py:307,309,355``
    called ``get_call_tree`` / ``get_caller_tree`` / ``find_path``, none of which
    the traverser has, so both tools raised ``AttributeError`` on every call. The fix
    re-pointed them at ``traverse_forward`` / ``traverse_backward`` / ``find_paths``
    rather than inventing the missing methods, so the traverser is unchanged - and
    this asserts the two consequences a bare rename would have got wrong:
    ``find_paths`` returns ``List[List[str]]`` (so the chain is ``paths[0]``), and
    ``traverse_*`` returns a flat ``TraversalResult`` (so the tree is reconstructed
    from ``edges``/``depth_map``, not read off a nested dict).
    """
    import asyncio

    from lorekeeper.models.config import LorekeeperConfig
    from lorekeeper.mcp_server.server import LorekeeperMCPServer
    from lorekeeper.query.graph_traversal import GraphTraversal
    from lorekeeper.storage.local_storage import LocalStorage

    # The traverser API the tools bind to, and the shapes it actually returns.
    for name in ("traverse_forward", "traverse_backward", "find_paths"):
        assert hasattr(GraphTraversal, name), name

    kb = KnowledgeBase(space_id="s",
        repo_url="https://example.com/s.git",
        commit_sha="c" * 40,
        components=[
            _make_component("s::a", "a.py", 1),
            _make_component("s::b", "b.py", 1),
            _make_component("s::c", "c.py", 1),
        ],
        call_graph={"s::a": ["s::b"], "s::b": ["s::c"]},
    )
    # The server reads per request, so the KB goes into a store
    # rather than a cache.
    store = LocalStorage(tmp_path)
    store.write_knowledge_base(kb)
    server = LorekeeperMCPServer(LorekeeperConfig(), storage=store)

    down = asyncio.run(server.trace_dependencies(["s::a"], "downstream", 5))
    assert "error" not in down
    assert down["tree"]["children"][0]["id"] == "s::b"
    assert down["tree"]["children"][0]["children"][0]["id"] == "s::c"

    up = asyncio.run(server.trace_dependencies(["s::c"], "upstream", 5))
    assert up["tree"]["children"][0]["id"] == "s::b"

    chain = asyncio.run(server.get_call_chain("s::a", "s::c"))
    # A flat list of names - not a list of paths, which is what iterating
    # find_paths() directly would have produced.
    assert chain == ["a", "b", "c"]
    assert all(isinstance(entry, str) for entry in chain)


def _make_component(component_id: str, file_path: str, line: int):
    """Minimal component for the traverser assertions above."""
    from lorekeeper.models.schema import Component

    space_id, qualified_name = component_id.split("::", 1)
    return Component(id=component_id,
        type="function",
        name=qualified_name,
        qualified_name=qualified_name,
        file_path=file_path,
        start_line=line,
        language="python",
        space_id=space_id,
    )


# --- admin UI over the real corpus -----------------------------------------


def test_admin_map_renders_the_corpus_cross_repo_edges_without_a_dangling_node(
    train_ticket: Corpus, train_ticket_root: Path, tmp_path: Path
):
    """The admin UI's acceptance test, on the real corpus rather than a fixture.

    The map endpoint must render every one of the corpus's cross-repo edges with
    no node it does not draw. Built from the same ``collect_seams`` /
    ``link_collected`` pair the harness measures with, so the count asserted here
    and ``crossrepo.matched_edges`` in ``benchmarks.baseline`` cannot drift apart:
    both come from one linker run over one pinned corpus.

    The store is written in the keyspace layout - one ``knowledge_base.json``
    and one ``cross_repo_edges.json`` per space, plus the hyperspace that bounds
    them - because the keyspace is what the API reads. The interesting part is
    the *sharding*: the linker returns one flat edge list, and every edge must
    end up under the prefix of the space it originates in, which is the shape the
    map endpoint reads back.
    """
    from collections import defaultdict

    from tests.corpus.seams import collect_seams, link_collected
    from lorekeeper.admin.app import build_admin_app
    from lorekeeper.admin.reader import AdminReader
    from lorekeeper.models.config import LorekeeperConfig
    from lorekeeper.storage.local_storage import LocalStorage
    from starlette.testclient import TestClient

    seams = collect_seams(train_ticket, train_ticket_root)
    result = link_collected(seams)
    assert result.matched_edges, "no edges to render - detection has regressed"

    store = LocalStorage(tmp_path)

    components_by_space: Dict[str, list] = defaultdict(list)
    for component in seams.components:
        components_by_space[component.space_id].append(component)

    for space_id in seams.space_ids:
        components = components_by_space.get(space_id, [])
        store.write_knowledge_base(KnowledgeBase(
            space_id=space_id,
            repo_url=train_ticket.clone_url,
            commit_sha=train_ticket.pinned_sha,
            components=components,
        ))
        store.write_status(IngestionStatus(
            space_id=space_id,
            repo_url=train_ticket.clone_url,
            last_commit_sha=train_ticket.pinned_sha,
            status="completed",
            stats={"components": len(components)},
        ))

    # One shard per owning space (the single-writer invariant): the
    # linker's flat list is split by the space each edge originates in.
    edges_by_space: Dict[str, list] = defaultdict(list)
    for edge in result.matched_edges + result.pending_edges:
        owner = edge.from_id.split("::", 1)[0]
        edges_by_space[owner].append(edge)
    for space_id, edges in edges_by_space.items():
        store.write_cross_repo_edges(
            CrossRepoEdges(space_id=space_id, edges=edges)
        )

    store.write_hyperspace(Hyperspace(
        id="train-ticket", name="Train Ticket", space_ids=list(seams.space_ids)
    ))

    reader = AdminReader(
        store, config=LorekeeperConfig(s3_vector_bucket=None)
    )
    with TestClient(build_admin_app(reader)) as client:
        body = client.get("/api/hyperspaces/train-ticket/graph").json()

    drawn = {node["space_id"] for node in body["nodes"]}
    assert drawn == set(seams.space_ids)

    # Every resolved edge is rendered, and every endpoint is a node on the map.
    assert body["stats"]["resolved_edges"] == len(result.matched_edges)
    assert sum(edge["weight"] for edge in body["edges"]) == len(result.matched_edges)
    assert body["stats"]["dangling_endpoints"] == 0
    assert body["stats"]["edges_out_of_scope"] == 0
    for edge in body["edges"]:
        assert edge["from_space"] in drawn, edge
        assert edge["to_space"] in drawn, edge

    # Pending edges are counted, never drawn: a
    # `to_id` of None "is not a node".
    assert body["stats"]["pending_edges"] == len(result.pending_edges)

    # The measured sparsity is what makes the map readable rather than a
    # hairball. Asserted as bounds, not equalities, so this fails on a change in
    # kind rather than on corpus drift - the exact figures live in
    # ``benchmarks.baseline``.
    stats = body["stats"]
    assert stats["spaces_with_outbound"] < stats["spaces"], (
        "every space calls out - the map would be a hairball, and that is not "
        "what this corpus looks like"
    )
    assert stats["fan_out_max"] <= 15, stats["fan_out_max"]
    assert stats["fan_out_median"] <= 6, stats["fan_out_median"]
    # Built from edge shards and status markers; no knowledge base opened.
    assert stats["space_reads"] == 0


def test_admin_space_detail_and_search_over_a_real_service(
    train_ticket: Corpus, train_ticket_spaces: Dict[str, Path], tmp_path: Path
):
    """Space detail and search against a real ingested service.

    The single-space views on real data: components with their edge types, and a
    search hit found without being told which repo to look in - answered by the
    MCP search tools the admin search endpoints call.
    """
    from lorekeeper.admin.app import build_admin_app
    from lorekeeper.admin.reader import AdminReader
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
    from lorekeeper.models.config import LorekeeperConfig
    from lorekeeper.storage.local_storage import LocalStorage
    from starlette.testclient import TestClient

    builder = KnowledgeBaseBuilder(
        space_id=SAMPLE_SPACE,
        repo_url=train_ticket.clone_url,
        commit_sha=train_ticket.pinned_sha,
    )
    kb = builder.process_repository(
        train_ticket_spaces[SAMPLE_SPACE],
        exclude_patterns=list(train_ticket.exclude),
    )
    store = LocalStorage(tmp_path)
    store.write_knowledge_base(kb)
    store.write_overview(deterministic_overview(kb))

    reader = AdminReader(store, config=LorekeeperConfig(s3_vector_bucket=None))
    with TestClient(build_admin_app(reader)) as client:
        detail = client.get(f"/api/spaces/{SAMPLE_SPACE}").json()
        found_spaces = client.get("/api/search/spaces?q=preserve").json()
        found_components = client.get("/api/search/components?q=preserve").json()

    assert detail["counts"]["components"] == len(kb.components)
    assert detail["counts"]["by_type"].get("route"), "no routes on a Spring service"
    assert detail["counts"]["edges"]["CALLS"] == sum(
        len(v) for v in kb.call_graph.values()
    )
    assert detail["counts"]["edges"]["HANDLED_BY"] == sum(
        len(v) for v in kb.handled_by.values()
    )
    # Real INHERITS edges exist and are reported, even though the keyspace
    # persists them only as raw extracted edges (see AdminReader._inherits_edges).
    assert detail["counts"]["edges"]["INHERITS"] == sum(
        1 for e in kb.extracted_edges if e.edge_type == "INHERITS"
    )
    assert detail["space_reads"] == 1

    # A component reachable by name across the whole store, plus the repo itself.
    assert [s["space_id"] for s in found_spaces["result"]] == [SAMPLE_SPACE]
    assert found_components["result"]["results"], (
        "search found no component named 'preserve'")
