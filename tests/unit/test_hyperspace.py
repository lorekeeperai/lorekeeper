"""Hyperspace authoring and hyperspace-scoped cross-repo linking.

The hyperspace is both the query scoping unit and the cross-repo
linking boundary, and *"A space that belongs to no hyperspace gets no
cross-repo edges"*. Previously nothing could create one: ``write_hyperspace`` /
``read_hyperspace`` had zero callers, so scoping the linker to a hyperspace would
have silenced cross-repo linking for every space in the store.

Three things are pinned here:

1. a hyperspace can be created and populated from the CLI and round-trips
   through the real ``S3Storage`` keyspace (``hyperspaces/<id>.json``);
2. a space in a two-space hyperspace resolves an edge to its **sibling** and not
   to an identical route in a third space **outside** the hyperspace - the
   negative half is the discriminating one, since an implementation that links
   everything also satisfies the positive half;
3. a space in no hyperspace produces zero cross-repo edges **and records that it
   was skipped**, so an empty edge set is never mistaken for a successful link.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, List, Optional

import pytest
from botocore.exceptions import ClientError
from click.testing import CliRunner

from lorekeeper import cli as cli_module
from lorekeeper.cli import (_hyperspace_for_space,
    _link_for_space,
    _link_spaces,
    _load_hyperspaces,
    _record_membership,
    _resolve_ingest_hyperspace,
    cli,
)
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.cross_repo.linker import pending_edge
from lorekeeper.cross_repo.route_detector import route_qualified_name
from lorekeeper.models.schema import (Component,
    CrossRepoEdges,
    Hyperspace,
    HyperspaceLinkConfig,
    IngestionStatus,
    KnowledgeBase,
    SpaceOverview,
    embedding_pin_conflict,
)
from lorekeeper.storage.s3_storage import S3Storage, declarations_from_prefix


# --- stubs -----------------------------------------------------------------


class _StubPaginator:
    def __init__(self, objects: Dict[str, bytes]):
        self.objects = objects

    def paginate(self, Bucket: str, Prefix: str = "", Delimiter: Optional[str] = None):
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        if Delimiter:
            prefixes = sorted({
                    Prefix + k[len(Prefix):].split(Delimiter, 1)[0] + Delimiter
                    for k in keys
                    if Delimiter in k[len(Prefix):]
                }
            )
            return [{"CommonPrefixes": [{"Prefix": p} for p in prefixes]}]
        return [{"Contents": [{"Key": k} for k in keys]}]


class _StubS3Client:
    """In-memory stand-in for the boto3 S3 client.

    Deliberately stubbed at the *client* boundary rather than replacing
    ``S3Storage``, so these tests exercise the real key templates and the real
    pydantic (de)serialisation - which is what "round-trips through S3" means.
    """

    def __init__(self) -> None:
        self.objects: Dict[str, bytes] = {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs):
        self.objects[Key] = Body
        return {}

    def get_object(self, Bucket: str, Key: str, Range: Optional[str] = None, **kwargs):
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject"
            )
        body = self.objects[Key]
        if Range is not None:
            first, last = Range.removeprefix("bytes=").split("-")
            body = body[int(first):int(last) + 1]
        return {"Body": io.BytesIO(body)}

    def get_paginator(self, name: str):
        assert name == "list_objects_v2", name
        return _StubPaginator(self.objects)


def _dump(model) -> object:
    """Doubles store either raw JSON or the model; match what the class already does."""
    return model


def _load(cls, raw):
    if raw is None:
        return None
    if isinstance(raw, str):
        return cls.model_validate_json(raw)
    return raw


class FakeStore:
    """In-memory storage keyed by the real S3 keyspace, for CLI-level tests."""

    def __init__(self) -> None:
        self.objects: Dict[str, str] = {}
        self.writes: List[str] = []
        self.declaration_reads: List[str] = []

    def _put(self, key: str, payload: str) -> str:
        self.objects[key] = payload
        self.writes.append(key)
        return key

    # --- hyperspaces ---
    def write_hyperspace(self, hyperspace: Hyperspace) -> str:
        return self._put(f"hyperspaces/{hyperspace.id}.json", hyperspace.model_dump_json(indent=2)
        )

    def read_hyperspace(self, hyperspace_id: str) -> Optional[Hyperspace]:
        raw = self.objects.get(f"hyperspaces/{hyperspace_id}.json")
        return Hyperspace.model_validate_json(raw) if raw else None

    def list_hyperspaces(self) -> List[str]:
        # The real listers' rule: only a top-level `<id>.json` is a hyperspace, so
        # `hyperspaces/<id>/link_config.json` never lists as one.
        return sorted(k[len("hyperspaces/"):-len(".json")]
            for k in self.objects
            if k.startswith("hyperspaces/") and k.endswith(".json")
            and "/" not in k[len("hyperspaces/"):]
        )

    # The operator's alias table, which the link pass reads per hyperspace.
    def read_link_config(self, hyperspace_id: str) -> HyperspaceLinkConfig | None:
        raw = self.objects.get(f"hyperspaces/{hyperspace_id}/link_config.json")
        return HyperspaceLinkConfig.model_validate_json(raw) if raw else None

    # --- edges ---
    def write_cross_repo_edges(self, edges: CrossRepoEdges) -> str:
        # Same refusal as S3Storage: an unowned document has no shard key.
        assert edges.space_id, "cross-repo edges must name their owning space"
        return self._put(f"spaces/{edges.space_id}/cross_repo_edges.json",
            edges.model_dump_json(indent=2),
        )

    def read_cross_repo_edges(self, space_id: str) -> Optional[CrossRepoEdges]:
        raw = self.objects.get(f"spaces/{space_id}/cross_repo_edges.json")
        return CrossRepoEdges.model_validate_json(raw) if raw else None

    # --- ingest lease ---
    # --- kb / status ---
    def write_knowledge_base(self, kb: KnowledgeBase) -> str:
        return self._put(f"spaces/{kb.space_id}/knowledge_base.json", kb.model_dump_json(indent=2)
        )

    def read_knowledge_base(self, space_id: str) -> Optional[KnowledgeBase]:
        raw = self.objects.get(f"spaces/{space_id}/knowledge_base.json")
        return KnowledgeBase.model_validate_json(raw) if raw else None

    def read_declarations(self, space_id: str):
        raw = self.objects.get(f"spaces/{space_id}/knowledge_base.json")
        if raw is None:
            return None
        self.declaration_reads.append(space_id)
        return declarations_from_prefix(space_id, raw)

    def write_status(self, status: IngestionStatus) -> str:
        return self._put(f"spaces/{status.space_id}/status.json", status.model_dump_json(indent=2)
        )

    # Ingest writes the space's configuration rows beside the KB.
    def write_configuration(self, configuration) -> str:
        return self._put(
            f"spaces/{configuration.space_id}/configuration.json",
            configuration.model_dump_json(indent=2, exclude_none=True),
        )

    # And its environment contracts.
    def write_env_contracts(self, contracts) -> str:
        return self._put(
            f"spaces/{contracts.space_id}/env_contracts.json",
            contracts.model_dump_json(indent=2, exclude_none=True),
        )

    def read_status(self, space_id: str) -> Optional[IngestionStatus]:
        raw = self.objects.get(f"spaces/{space_id}/status.json")
        return IngestionStatus.model_validate_json(raw) if raw else None

    # --- reverse index + inbound fragments ---
    # MERGE NOTE: these doubles predate the reverse artifacts, so `ingest`
    # raised AttributeError partway through. They are what make a reverse
    # cross-repo query answerable under lazy reads, so the doubles have to model
    # them rather than the tests skipping the writes.
    def write_reverse_index(self, index) -> str:
        return self._put(f"spaces/{index.space_id}/reverse_index.json", _dump(index)
        )

    def read_reverse_index(self, space_id: str):
        from lorekeeper.models.schema import ReverseIndex

        raw = self.objects.get(f"spaces/{space_id}/reverse_index.json")
        return _load(ReverseIndex, raw)

    def write_inbound_edges(self, fragment) -> str:
        return self._put(f"inbound/{fragment.callee_space}/from_{fragment.caller_space}.json",
            _dump(fragment),
        )

    def read_inbound_edges(self, callee_space: str, caller_space: str):
        from lorekeeper.models.schema import InboundEdges

        raw = self.objects.get(f"inbound/{callee_space}/from_{caller_space}.json")
        return _load(InboundEdges, raw)

    def list_inbound_callers(self, callee_space: str):
        prefix = f"inbound/{callee_space}/from_"
        return sorted(k[len(prefix):-len(".json")]
            for k in self.objects
            if k.startswith(prefix) and k.endswith(".json")
        )

    def list_inbound_fragments(self):
        out = []
        for key in self.objects:
            parts = key.split("/")
            if len(parts) == 3 and parts[0] == "inbound" and parts[2].startswith("from_"):
                out.append((parts[1], parts[2][len("from_"):-len(".json")]))
        return sorted(out)

    def delete_inbound_edges(self, callee_space: str, caller_space: str) -> None:
        self.objects.pop(f"inbound/{callee_space}/from_{caller_space}.json", None)

    # --- prose ---
    # MERGE NOTE: this double predates the required
    # overview.md, so `ingest` raised AttributeError here. Stored as rendered
    # markdown like the real stores, so the front-matter provenance is exercised.
    def write_overview(self, overview: SpaceOverview) -> str:
        return self._put(f"spaces/{overview.space_id}/overview.md", overview.to_markdown()
        )

    def read_overview(self, space_id: str) -> Optional[SpaceOverview]:
        raw = self.objects.get(f"spaces/{space_id}/overview.md")
        return SpaceOverview.from_markdown(raw, space_id=space_id) if raw else None

    def list_spaces(self) -> List[str]:
        return sorted({k.split("/")[1] for k in self.objects if k.startswith("spaces/")}
        )


@pytest.fixture
def store(monkeypatch) -> FakeStore:
    """A FakeStore that ``lorekeeper.cli`` will construct instead of S3Storage."""
    fake = FakeStore()
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "test-bucket")
    monkeypatch.setattr(cli_module, "S3Storage", lambda **_kwargs: fake)
    return fake


def test_the_fake_lists_a_link_config_as_no_hyperspace(store: FakeStore) -> None:
    """The double keeps the real listers' rule: `<id>/...` is not an id."""
    store.write_hyperspace(Hyperspace.model_validate({"id": "shop", "name": "shop"}))
    store._put("hyperspaces/shop/link_config.json",
        HyperspaceLinkConfig(hyperspace_id="shop").model_dump_json())
    assert store.list_hyperspaces() == ["shop"]


# --- seam fixtures ---------------------------------------------------------

# A path with no route parameters, so a match is an exact normalized-path lookup
# rather than a wildcard fit: '/api/users/{id}' would never match a concrete
# '/api/users/123'. Using a literal path is what makes scope, not luck, decide.
SHARED_PATH = "/api/v1/userservice/users/check"

# MERGE NOTE: this was UNRESOLVABLE_URL, whose host
# (``ts_user_service``) deliberately named no space so the match had to go through
# the linker's store-wide *path-only* fallback - the code path once used to prove
# ("a match must come from the service index, never from a path-only lookup"),
# because path-identity across spaces produced confidently wrong edges. The host
# therefore now names the target service, and the boundary is exercised the way it
# is exercised in production: by deciding whether the space the URL names is in
# scope at all. This is precisely the rebuild
# ``test_store_wide_linking_would_have_matched_the_third_space`` asks for in its
# own failure message. Both properties survive - scoping still withholds an edge
# that a store-wide pass produces (that test), and matches are still service-keyed.
USER_SERVICE_URL = f"http://user-service:8080{SHARED_PATH}"


def _route_id(space_id: str, path: str = SHARED_PATH) -> str:
    """The route node's ID - the target CALLS_REMOTE lands on."""
    return f"{space_id}::{route_qualified_name('POST', path)}"


def _route_component(space_id: str, path: str = SHARED_PATH) -> Component:
    """The route node the AST walk emits - the published contract a caller joins on."""
    return Component(id=_route_id(space_id, path),
        type="route",
        name=f"POST {path}",
        qualified_name=route_qualified_name("POST", path),
        file_path=f"{space_id}/src/api.py",
        start_line=10,
        language="java",
        space_id=space_id,
        framework="spring",
    )


def _serving_kb(space_id: str,
    handler: str,
    path: str = SHARED_PATH,
    service_name: Optional[str] = None,
) -> KnowledgeBase:
    """A space's knowledge base: one route contract and the handler it points at.

    ``service_name`` defaults to the space ID because most of these fixtures do not
    care which it is; it is passed where the two must differ.
    """
    route = _route_component(space_id, path)
    handler_component = Component(id=f"{space_id}::{handler}",
        type="method",
        name=handler.rsplit(".", 1)[-1],
        qualified_name=handler,
        file_path=f"{space_id}/src/api.py",
        start_line=11,
        language="java",
        space_id=space_id,
    )
    return KnowledgeBase(space_id=space_id,
        repo_url=f"https://example.com/{space_id}.git",
        commit_sha="abc123",
        service_name=service_name or space_id,
        components=[route, handler_component],
        handled_by={route.id: [handler_component.id]},
    )


def _call(space_id: str, caller: str, url: str = USER_SERVICE_URL) -> ClientCall:
    return ClientCall(space_id=space_id,
        caller_qualified_name=caller,
        method="POST",
        url_pattern=url,
        file_path=f"{space_id}/src/client.py",
        line=25,
        client_type="resttemplate",
        caller_component_id=f"{space_id}::{caller}",
    )


def _call_shard(space_id: str, caller: str, url: str = USER_SERVICE_URL) -> CrossRepoEdges:
    """A space's shard as a previous pass left it - the only record of its calls."""
    return CrossRepoEdges(space_id=space_id, edges=[pending_edge(_call(space_id, caller, url))]
    )


def _three_space_store() -> FakeStore:
    """order-service calls a path served by BOTH user-service and a third space.

    ``user-service`` is order-service's sibling inside the hyperspace;
    ``legacy-user-service`` is outside every hyperspace and exposes an *identical*
    route. Only scoping can tell them apart.
    """
    store = FakeStore()
    store.write_cross_repo_edges(_call_shard("order-service", "orders.service.check_user")
    )
    store.write_knowledge_base(_serving_kb("user-service", "users.api.check"))
    store.write_knowledge_base(_serving_kb("legacy-user-service", "legacy.users.api.check")
    )
    return store


# --- (1) authoring + round-trip -------------------------------------------


def test_hyperspace_round_trips_through_the_s3_keyspace(monkeypatch):
    """Key ``hyperspaces/<id>.json``, written and read by S3Storage."""
    stub = _StubS3Client()
    monkeypatch.setattr("lorekeeper.storage.s3_storage.boto3.client", lambda *a, **kw: stub
    )
    storage = S3Storage(bucket_name="kb-bucket", region="us-east-1")

    key = storage.write_hyperspace(Hyperspace(id="checkout",
            name="Checkout",
            description="cart + orders",
            space_ids=["cart", "orders"],
        )
    )

    assert key == "hyperspaces/checkout.json"
    assert set(stub.objects) == {"hyperspaces/checkout.json"}
    # The stored document really is the hyperspace, not a wrapper.
    assert json.loads(stub.objects[key])["space_ids"] == ["cart", "orders"]

    reloaded = storage.read_hyperspace("checkout")
    assert reloaded is not None
    assert reloaded.id == "checkout"
    assert reloaded.name == "Checkout"
    assert reloaded.description == "cart + orders"
    assert reloaded.space_ids == ["cart", "orders"]

    assert storage.read_hyperspace("nope") is None
    assert storage.list_hyperspaces() == ["checkout"]


# --- (1b) the embedding pin ------------------------------------------------


def test_a_prepin_record_parses_with_no_pin():
    """The embedding pin's stated legacy rule starts here: a hyperspace written before the
    pin fields existed is not a crash - both fields read back None, which every
    enforcement site treats as warn-and-proceed, never as a refusal."""
    raw = json.dumps({"id": "old", "name": "Old", "space_ids": ["a"]})
    record = Hyperspace.model_validate_json(raw)
    assert record.embedding_model_id is None
    assert record.embedding_dimension is None


def test_embedding_pin_conflict_truth_table():
    """The discriminating case is the same-width swap: a dimension check passes
    it, the id check refuses it - which is why the design pins the id."""
    pinned = Hyperspace(id="hs", name="hs",
        embedding_model_id="global.cohere.embed-v4:0", embedding_dimension=1536)

    assert embedding_pin_conflict(pinned, "global.cohere.embed-v4:0", 1536) is None

    same_width = embedding_pin_conflict(pinned, "amazon.titan-embed-text-v2:0", 1536)
    assert same_width is not None
    assert "global.cohere.embed-v4:0" in same_width
    assert "amazon.titan-embed-text-v2:0" in same_width
    assert "re-creat" in same_width  # the remedy is named, not implied

    assert embedding_pin_conflict(pinned, "global.cohere.embed-v4:0", 1024) is not None

    unpinned = Hyperspace(id="hs2", name="hs2")
    assert embedding_pin_conflict(unpinned, "anything.at-all:0", 4096) is None


def test_list_hyperspaces_ignores_other_prefixes(monkeypatch):
    """``hyperspaces/`` must not pick up spaces/ or the root edges document."""
    stub = _StubS3Client()
    monkeypatch.setattr("lorekeeper.storage.s3_storage.boto3.client", lambda *a, **kw: stub
    )
    storage = S3Storage(bucket_name="kb-bucket")

    storage.write_hyperspace(Hyperspace(id="b", name="b"))
    storage.write_hyperspace(Hyperspace(id="a", name="a"))
    storage.write_cross_repo_edges(CrossRepoEdges(space_id="svc", edges=[]))
    storage.write_status(IngestionStatus(space_id="svc", repo_url="https://x/svc.git"))

    assert storage.list_hyperspaces() == ["a", "b"]
    assert storage.list_spaces() == ["svc"]


def test_cli_creates_populates_and_lists_a_hyperspace(store: FakeStore):
    """Create + populate + list, all from the CLI."""
    runner = CliRunner()

    created = runner.invoke(cli,
        [
            "hyperspace", "create", "checkout",
            "--name", "Checkout",
            "--description", "the checkout system",
            "--space", "cart",
            "--space", "orders",
        ],
    )
    assert created.exit_code == 0, created.output
    assert "hyperspaces/checkout.json" in created.output

    record = store.read_hyperspace("checkout")
    assert record is not None
    assert record.name == "Checkout"
    assert record.space_ids == ["cart", "orders"]

    added = runner.invoke(cli, ["hyperspace", "add-space", "checkout", "payments"])
    assert added.exit_code == 0, added.output
    assert store.read_hyperspace("checkout").space_ids == ["cart", "orders", "payments"]

    renamed = runner.invoke(cli, ["hyperspace", "update", "checkout", "--name", "Checkout v2"]
    )
    assert renamed.exit_code == 0, renamed.output
    assert store.read_hyperspace("checkout").name == "Checkout v2"

    listed = runner.invoke(cli, ["hyperspace", "list"])
    assert listed.exit_code == 0, listed.output
    assert "checkout" in listed.output
    assert "Checkout v2" in listed.output


def test_cli_create_refuses_to_clobber_an_existing_hyperspace(store: FakeStore):
    """Membership is the linking boundary, so an accidental overwrite loses edges."""
    runner = CliRunner()
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout", space_ids=["cart"]))

    clash = runner.invoke(cli, ["hyperspace", "create", "checkout", "--space", "other"])
    assert clash.exit_code == 1
    assert "already exists" in clash.output
    assert store.read_hyperspace("checkout").space_ids == ["cart"], "membership clobbered"

    forced = runner.invoke(cli, ["hyperspace", "create", "checkout", "--space", "other", "--force"]
    )
    assert forced.exit_code == 0, forced.output
    assert store.read_hyperspace("checkout").space_ids == ["other"]


def test_create_stamps_the_embedding_pin_from_config(store: FakeStore):
    """Creation is the one place the pin is written."""
    result = CliRunner().invoke(cli, ["hyperspace", "create", "pinned", "--space", "cart"])
    assert result.exit_code == 0, result.output

    record = store.read_hyperspace("pinned")
    expected = LorekeeperConfig().models.embedding
    assert record.embedding_model_id == expected.id
    assert record.embedding_dimension == expected.dimension


def test_update_preserves_a_pin_it_knows_nothing_about(store: FakeStore):
    """`update` mutates the READ record, so the pin survives a rename - pinned
    here so a future rewrite into construct-and-replace cannot regress it."""
    CliRunner().invoke(cli, ["hyperspace", "create", "pinned", "--space", "cart"])
    stored = store.read_hyperspace("pinned")
    stored.embedding_model_id = "test.other-model:0"
    stored.embedding_dimension = 1536
    store.write_hyperspace(stored)

    renamed = CliRunner().invoke(cli, ["hyperspace", "update", "pinned", "--name", "P2"])
    assert renamed.exit_code == 0, renamed.output

    record = store.read_hyperspace("pinned")
    assert record.name == "P2"
    assert record.embedding_model_id == "test.other-model:0"


def test_force_recreate_is_the_sanctioned_pin_change(store: FakeStore):
    """Done-when: changing the pin is only possible by re-creating - so a
    --force re-create stamps the CURRENT config over whatever was pinned."""
    CliRunner().invoke(cli, ["hyperspace", "create", "pinned", "--space", "cart"])
    stored = store.read_hyperspace("pinned")
    stored.embedding_model_id = "test.legacy-model:0"
    store.write_hyperspace(stored)

    forced = CliRunner().invoke(cli,
        ["hyperspace", "create", "pinned", "--space", "cart", "--force"])
    assert forced.exit_code == 0, forced.output

    record = store.read_hyperspace("pinned")
    assert record.embedding_model_id == LorekeeperConfig().models.embedding.id


def test_cli_add_space_requires_an_existing_hyperspace(store: FakeStore):
    """Typing a wrong ID must fail, not silently mint an unrelated hyperspace."""
    result = CliRunner().invoke(cli, ["hyperspace", "add-space", "typo", "cart"])

    assert result.exit_code == 1
    assert "no hyperspace 'typo'" in result.output
    assert store.list_hyperspaces() == []


def test_record_membership_refuses_a_missing_hyperspace_and_is_idempotent():
    """Ingestion records membership in an existing hyperspace; it never mints one."""
    store = FakeStore()

    with pytest.raises(ValueError, match="no longer exists"):
        _record_membership(store, "checkout", "cart")
    assert store.list_hyperspaces() == [], "ingestion created a hyperspace"

    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout"))
    _record_membership(store, "checkout", "cart")
    assert store.read_hyperspace("checkout").space_ids == ["cart"]

    _record_membership(store, "checkout", "cart")
    assert store.read_hyperspace("checkout").space_ids == ["cart"]

    _record_membership(store, "checkout", "orders")
    assert store.read_hyperspace("checkout").space_ids == ["cart", "orders"]


def test_resolve_ingest_hyperspace_is_the_one_rule_for_new_and_existing_spaces():
    """The named hyperspace must exist, and a first ingest is not a special case.

    The unnamed case is the trigger's: it resolves membership, and a space with
    none cannot be created by one.
    """
    store = FakeStore()
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout"))
    store.write_hyperspace(Hyperspace(id="basket", name="Basket", space_ids=["cart"]))

    # A space with no membership yet: named and existing is the only way in.
    assert _resolve_ingest_hyperspace(store, "orders", "checkout") == "checkout"
    with pytest.raises(ValueError, match="no hyperspace 'typo'"):
        _resolve_ingest_hyperspace(store, "orders", "typo")
    with pytest.raises(ValueError, match="a trigger cannot create a space"):
        _resolve_ingest_hyperspace(store, "orders", None)

    # An existing member: the same rule, not a relaxed one.
    assert _resolve_ingest_hyperspace(store, "cart", "basket") == "basket"
    assert _resolve_ingest_hyperspace(store, "cart", None) == "basket"
    with pytest.raises(ValueError, match="no hyperspace 'typo'"):
        _resolve_ingest_hyperspace(store, "cart", "typo")
    with pytest.raises(ValueError, match="already belongs to hyperspace 'basket'"):
        _resolve_ingest_hyperspace(store, "cart", "checkout")


def test_membership_lookup_returns_exactly_one_hyperspace():
    """A space belongs to one hyperspace, so the lookup is not a list.

    The stored second membership is a state the CLI refuses to create (see
    ``test_add_space_refuses_a_second_membership``); it is here to pin that the
    lookup collapses deterministically rather than varying with listing order.
    """
    store = FakeStore()
    store.write_hyperspace(Hyperspace(id="b", name="b", space_ids=["shared", "y"]))
    store.write_hyperspace(Hyperspace(id="a", name="a", space_ids=["shared", "x"]))
    store.write_hyperspace(Hyperspace(id="c", name="c", space_ids=["z"]))

    hyperspaces = _load_hyperspaces(store)

    one = _hyperspace_for_space(hyperspaces, "shared")
    assert isinstance(one, Hyperspace) and one.id == "a"
    assert _hyperspace_for_space(hyperspaces, "z").id == "c"
    assert _hyperspace_for_space(hyperspaces, "unknown") is None
    # Reversed input, same answer - so this is not "whichever came first".
    assert _hyperspace_for_space(list(reversed(hyperspaces)), "shared").id == "a"


def test_add_space_refuses_a_second_membership(store: FakeStore):
    """Two memberships would leak edges across the boundary, so adding is refused."""
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout", space_ids=["cart"]))
    store.write_hyperspace(Hyperspace(id="basket", name="Basket", space_ids=[]))

    result = CliRunner().invoke(cli, ["hyperspace", "add-space", "basket", "cart"])

    assert result.exit_code == 1, result.output
    assert "already belongs to hyperspace 'checkout'" in result.output
    assert "move-space cart --from checkout" in result.output
    assert store.read_hyperspace("basket").space_ids == [], "membership added anyway"
    assert store.read_hyperspace("checkout").space_ids == ["cart"]

    # A space in no hyperspace yet is the legitimate case and still works.
    ok = CliRunner().invoke(cli, ["hyperspace", "add-space", "basket", "wishlist"])
    assert ok.exit_code == 0, ok.output
    assert store.read_hyperspace("basket").space_ids == ["wishlist"]


def test_move_space_refuses_a_target_that_already_holds_that_space(store: FakeStore):
    """Moving onto an occupied id would leave two spaces of one id, so it is refused.

    Refused before either write, so the source keeps the member rather than the
    move half-applying and dropping it.
    """
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout", space_ids=["cart"])
    )
    store.write_hyperspace(Hyperspace(id="basket", name="Basket", space_ids=["cart"]))

    result = CliRunner().invoke(cli, ["hyperspace", "move-space", "cart", "--from", "checkout", "--to", "basket"]
    )

    assert result.exit_code == 1, result.output
    assert "'basket' already holds a space 'cart'" in result.output
    assert store.read_hyperspace("checkout").space_ids == ["cart"], "source lost it"
    assert store.read_hyperspace("basket").space_ids == ["cart"]


# --- (2) the linking boundary ---------------------------------------------


def test_link_resolves_to_sibling_not_to_identical_route_outside_hyperspace():
    """Positive AND negative halves.

    order-service and user-service form one hyperspace; legacy-user-service sits
    outside it exposing a byte-identical route. The call must resolve to the
    sibling and must not touch the third space.
    """
    store = _three_space_store()
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout", space_ids=["order-service", "user-service"]
        )
    )

    outcome = _link_for_space(store, "order-service")

    assert outcome.hyperspace_id == "checkout"
    assert outcome.scope == ["order-service", "user-service"]
    assert outcome.edge_count == 1

    edge = outcome.edges.edges[0]
    assert edge.from_id == "order-service::orders.service.check_user"
    # The route node, not the handler.
    assert edge.to_id == _route_id("user-service")
    assert edge.edge_type == "CALLS_REMOTE"

    # The negative half: nothing anywhere references the out-of-hyperspace space.
    shard = store.read_cross_repo_edges("order-service")
    assert "legacy-user-service" not in shard.model_dump_json()


def test_store_wide_linking_would_have_matched_an_out_of_hyperspace_space():
    """Control for the test above: without scoping, the edge really does happen.

    ``cli.py`` used to link across ``storage.list_spaces()``. Without this control
    the scoped tests could pass vacuously - e.g. if the call simply never matched
    anything, "no edge" would prove nothing about the boundary.

    MERGE NOTE: was
    ``test_store_wide_linking_would_have_matched_the_third_space``, where the
    store-wide pass resolved to *legacy-user-service* via the path-only fallback
    since deleted. Under service-keyed matching a URL names exactly one service, so
    path-identity in a third space can no longer create a candidate at all - and the
    genuine out-of-hyperspace candidate is the named service itself. Restructured
    per that test's own failure message. The property under test is unchanged: a
    store-wide pass produces an edge that the hyperspace-scoped pass withholds.
    """
    store = _three_space_store()
    # The service the URL names is real and serves the route, but the ingested
    # space's hyperspace excludes it.
    store.write_hyperspace(Hyperspace(id="checkout",
            name="Checkout",
            space_ids=["order-service", "legacy-user-service"],
        )
    )

    store_wide, _routes, _calls = _link_spaces(store, store.list_spaces())
    assert store_wide is not None
    resolved_store_wide = [e for e in store_wide.edges if e.to_id is not None]
    assert len(resolved_store_wide) == 1
    assert resolved_store_wide[0].to_id == _route_id("user-service"), ("the store-wide pass no longer produces the out-of-scope edge, so the "
        "hyperspace-scoped tests are no longer discriminating - rebuild the "
        "fixture so an out-of-hyperspace route is a genuine candidate."
    )

    # Scoped, the same store yields nothing: the difference is only the boundary.
    outcome = _link_for_space(store, "order-service")
    assert outcome.resolved_count == 0
    shard = store.read_cross_repo_edges("order-service")
    assert _route_id("user-service") not in (shard.model_dump_json() if shard else ""
    )


def test_link_yields_nothing_when_only_an_outside_space_serves_the_route():
    """The purest form of the boundary: the only candidate is out of scope.

    Here the sibling exposes no matching route at all, so a correctly scoped run
    resolves zero edges even though the store contains a route that matches.
    """
    store = _three_space_store()
    # Replace the sibling's route with an unrelated one.
    store.write_knowledge_base(_serving_kb("user-service", "users.api.other", path="/api/v1/other")
    )
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout", space_ids=["order-service", "user-service"]
        )
    )

    outcome = _link_for_space(store, "order-service")

    # resolved_count, not edge_count: the linker persists a *pending* edge (to_id None)
    # to record a seam whose target is not in scope, so the total is 1 while the
    # number of traversable edges - the property under test - is 0.
    assert outcome.resolved_count == 0
    assert outcome.calls == 1, "the call was considered, it just had no in-scope route"
    # The unresolved call is not discarded: it is carried as a pending edge with
    # its evidence and no target, which is what lets it resolve later.
    assert outcome.pending_count == 1
    pending = outcome.edges.edges[0]
    assert pending.to_id is None and pending.pending
    # MERGE NOTE: this asserted the bare "POST <url>" evidence the
    # own pending_edge() emits. Here the service identity *does* resolve and only the
    # route is missing, so this is the linker's pending edge, whose evidence names the
    # reason. Both pending kinds survive the merge; this is the more specific one.
    # The template holds service+method+path, so the evidence names the contract
    # rather than the deployment port the call site happened to carry.
    assert SHARED_PATH in pending.evidence
    assert pending.match.service == "user-service"
    assert pending.evidence.startswith("pending: POST ")
    assert "no matching route in scope" in pending.evidence


def test_linking_one_hyperspace_does_not_touch_another_hyperspaces_shard():
    """Each ingest writes exactly one object: its own space's shard.

    Previously the edge document was a single bucket-root object, so an ingest
    in one system had to re-link *every* hyperspace in the store just to avoid
    dropping another system's edges (that union loop is what this test replaced).
    With per-space shards the property is structural: the finance system's shards
    are simply never written, so they cannot be lost.
    """
    store = _three_space_store()
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout", space_ids=["order-service", "user-service"]
        )
    )
    # A second, entirely separate system that resolves its own edge.
    store.write_cross_repo_edges(_call_shard("billing-api",
            "billing.client.charge",
            # Host names the target space: matches are service-keyed.
            url="http://ledger:8080/api/v1/ledger/charge",
        )
    )
    store.write_knowledge_base(_serving_kb("ledger", "ledger.api.charge", path="/api/v1/ledger/charge")
    )
    store.write_hyperspace(Hyperspace(id="finance", name="Finance", space_ids=["billing-api", "ledger"])
    )

    # billing-api's own ingest resolved its edge earlier.
    _link_for_space(store, "billing-api")
    store.writes.clear()

    outcome = _link_for_space(store, "order-service")

    assert outcome.hyperspace_id == "checkout", "membership is the ingested space's"
    # MERGE NOTE: this asserted that one combined
    # `cross_repo_edges.json` still held the other hyperspace's edges after this
    # ingest. The document is now sharded per space, so there is no shared object to
    # anticipated. The assertion therefore becomes the stronger one: an ingest
    # writes ONLY the shard it owns, and the other system's shard is untouched.
    assert store.writes == ["spaces/order-service/cross_repo_edges.json"], ("an ingest must write only the shard it owns"
    )

    own = {
        (e.from_id, e.to_id)
        for e in store.read_cross_repo_edges("order-service").edges
        if e.to_id is not None
    }
    assert own == {
        ("order-service::orders.service.check_user", _route_id("user-service"))
    }
    # The other system's shard survived untouched, without being recomputed.
    other = {(e.from_id, e.to_id) for e in store.read_cross_repo_edges("billing-api").edges}
    assert other == {
        ("billing-api::billing.client.charge", _route_id("ledger", "/api/v1/ledger/charge"))
    }


def test_a_service_on_two_branches_resolves_inside_the_callers_hyperspace():
    """Two branches of one service are two spaces, and membership decides which.

    Both declare the *same* network name and serve the same path, so the URL cannot
    tell them apart - only the caller's hyperspace can. That is what makes a
    branch-collision guard unnecessary: the address distinguishes the two spaces,
    and the boundary picks one.
    """
    store = FakeStore()
    for branch, handler in (("main", "users.api.check"), ("refactor", "users.v2.check")):
        # One service name, two addresses: the branch is in the ID, not in the URL.
        store.write_knowledge_base(_serving_kb(f"user-service@{branch}",
            handler,
            service_name="user-service",
        ))
        store.write_cross_repo_edges(_call_shard(f"order-service@{branch}", "orders.service.check_user")
        )
        store.write_hyperspace(Hyperspace(id=branch,
                name=f"Checkout ({branch})",
                space_ids=[f"order-service@{branch}", f"user-service@{branch}"],
            )
        )

    for branch in ("main", "refactor"):
        outcome = _link_for_space(store, f"order-service@{branch}")
        assert outcome.hyperspace_id == branch
        assert outcome.edge_count == 1
        edge = outcome.edges.edges[0]
        assert edge.from_id == f"order-service@{branch}::orders.service.check_user"
        assert edge.to_id == _route_id(f"user-service@{branch}"), ("resolved to the other branch's space"
        )


def test_the_service_name_index_is_not_the_space_ids():
    """The linker matches a URL host against declared names, not against addresses.

    Handing it ``{space_id: space_id}`` worked only while a space's ID happened to
    equal its DNS name; with the branch in the ID it matches nothing at all.
    """
    store = FakeStore()
    store.write_knowledge_base(_serving_kb("user-service@main", "users.api.check", service_name="user-service")
    )
    store.write_cross_repo_edges(_call_shard("order-service@main", "orders.service.check_user")
    )
    store.write_hyperspace(Hyperspace(id="checkout",
            name="Checkout",
            space_ids=["order-service@main", "user-service@main"],
        )
    )

    outcome = _link_for_space(store, "order-service@main")

    assert outcome.edge_count == 1
    assert store.read_knowledge_base("user-service@main").service_name == "user-service"


# --- (3) linking is unconditional ------------------------------------------


def test_a_lone_member_still_gets_a_shard_holding_every_edge_pending():
    """Linking is unconditional, so a hyperspace of one produces a shard, not a skip.

    This is the case the deleted skip used to answer with no object at all. A lone
    member has no sibling to resolve against, but its outbound call is still
    recorded - which is what lets it resolve when a sibling arrives.
    """
    store = _three_space_store()
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout", space_ids=["order-service"])
    )
    store.writes.clear()

    outcome = _link_for_space(store, "order-service")

    assert outcome.hyperspace_id == "checkout"
    assert outcome.scope == ["order-service"], "a lone member's only candidate is itself"
    assert (outcome.resolved_count, outcome.pending_count) == (0, 1)
    assert store.writes == ["spaces/order-service/cross_repo_edges.json"]
    assert outcome.as_stats()["cross_repo_link"] == "linked"


def test_linking_a_space_with_no_membership_is_refused_not_skipped():
    """The store cannot hold a space outside a hyperspace, so this is corruption."""
    store = _three_space_store()  # no hyperspace written at all
    before = store.objects["spaces/order-service/cross_repo_edges.json"]
    store.writes.clear()

    with pytest.raises(ValueError, match="belongs to no hyperspace"):
        _link_for_space(store, "order-service")

    assert store.writes == [], "a refusal must not rewrite the shard"
    assert store.objects["spaces/order-service/cross_repo_edges.json"] == before


# --- ingest wiring ---------------------------------------------------------


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "svc"
    repo.mkdir()
    (repo / "api.py").write_text("import requests\n\n"
        "def fetch_user(user_id):\n"
        "    return requests.get('http://user-service/api/users/1').json()\n"
    )
    return repo


def test_ingest_with_hyperspace_records_membership_and_links(store: FakeStore, sample_repo: Path
):
    """``ingest --hyperspace`` records membership in it and links in scope."""
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout"))
    result = CliRunner().invoke(cli,
        [
            "ingest", str(sample_repo),
            "--space-id", "order-service",
            "--hyperspace", "checkout",
            "--no-embeddings",
        ],
    )

    assert result.exit_code == 0, result.output
    assert store.read_hyperspace("checkout").space_ids == ["order-service"]

    status = store.read_status("order-service")
    assert status is not None
    assert status.stats["cross_repo_link"] == "linked"
    assert status.stats["cross_repo_link_hyperspace"] == "checkout"


def test_ingest_without_a_hyperspace_is_refused(store: FakeStore, sample_repo: Path):
    """Naming the hyperspace is a property of the operator interface, always."""
    result = CliRunner().invoke(cli,
        ["ingest", str(sample_repo), "--space-id", "orphan-service", "--no-embeddings"],
    )

    assert result.exit_code == 2, result.output
    assert "--hyperspace" in result.output
    assert store.objects == {}, "a refused ingest wrote objects"


def test_ingest_into_a_hyperspace_that_does_not_exist_is_refused(store: FakeStore, sample_repo: Path
):
    """A mistyped name fails rather than minting a hyperspace of one.

    Refused before anything is written, so a rejected run leaves no half-made space
    - and before any Bedrock call, so it costs nothing.
    """
    result = CliRunner().invoke(cli,
        [
            "ingest", str(sample_repo),
            "--space-id", "orphan-service",
            "--hyperspace", "chekout",
            "--no-embeddings",
        ],
    )

    assert result.exit_code == 1, result.output
    assert "no hyperspace 'chekout'" in result.output
    assert "hyperspace create chekout" in result.output
    assert store.objects == {}, "a refused ingest wrote objects"
    assert store.list_hyperspaces() == [], "ingestion created the hyperspace"


def test_one_repo_on_two_branches_is_two_spaces(store: FakeStore, sample_repo: Path):
    """Neither branch's graph overwrites the other's.

    They used to share a derived ID; dedup is on `space_id:commit_sha`, so two
    differing SHAs were not caught and the full-replace write silently destroyed
    whichever was ingested first. The branch is in the address now, so the two
    spaces cannot collide - and nothing has to detect that they might.
    """
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout"))
    runner = CliRunner()
    for branch in ("main", "release-2"):
        result = runner.invoke(cli,
            [
                "ingest", str(sample_repo),
                "--hyperspace", "checkout",
                "--branch", branch,
                "--no-embeddings",
            ],
        )
        assert result.exit_code == 0, result.output

    assert store.read_hyperspace("checkout").space_ids == ["svc@main", "svc@release-2"]
    for branch in ("main", "release-2"):
        kb = store.read_knowledge_base(f"svc@{branch}")
        assert kb is not None, f"svc@{branch} was overwritten"
        assert kb.components, "a space with no graph is a lost ingest"
        # The address carries the branch; the network name does not.
        assert kb.service_name == "svc"


def test_a_re_ingest_names_the_same_hyperspace_and_cannot_name_another(store: FakeStore, sample_repo: Path
):
    """Every ingest names it, so a re-ingest is not a relaxed case.

    The negative half discriminates: naming a *different* hyperspace is refused
    rather than treated as a move, since two spaces of one source is unsupported.
    """
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout"))
    store.write_hyperspace(Hyperspace(id="basket", name="Basket"))
    runner = CliRunner()
    first = runner.invoke(cli,
        [
            "ingest", str(sample_repo),
            "--space-id", "order-service",
            "--hyperspace", "checkout",
            "--no-embeddings",
        ],
    )
    assert first.exit_code == 0, first.output

    again = runner.invoke(cli,
        ["ingest", str(sample_repo), "--space-id", "order-service",
         "--hyperspace", "checkout", "--no-embeddings", "--force"],
    )
    assert again.exit_code == 0, again.output
    assert store.read_status("order-service").stats[
        "cross_repo_link_hyperspace"
    ] == "checkout"

    # Membership is not a licence to omit it the second time.
    unnamed = runner.invoke(cli,
        ["ingest", str(sample_repo), "--space-id", "order-service",
         "--no-embeddings", "--force"],
    )
    assert unnamed.exit_code == 2, unnamed.output
    assert "--hyperspace" in unnamed.output

    elsewhere = runner.invoke(cli,
        ["ingest", str(sample_repo), "--space-id", "order-service",
         "--hyperspace", "basket", "--no-embeddings", "--force"],
    )
    assert elsewhere.exit_code == 1, elsewhere.output
    assert "already belongs to hyperspace 'checkout'" in elsewhere.output
    assert "not supported yet" in elsewhere.output
    assert "move-space order-service --from checkout" in elsewhere.output
    assert store.read_hyperspace("basket").space_ids == [], ("a second membership was minted"
    )


def test_every_successful_ingest_leaves_an_edge_shard(store: FakeStore, sample_repo: Path
):
    """Linking is unconditional, so the shard exists even with nothing to resolve."""
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout"))
    result = CliRunner().invoke(cli,
        [
            "ingest", str(sample_repo),
            "--space-id", "order-service",
            "--hyperspace", "checkout",
            "--no-embeddings",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "spaces/order-service/cross_repo_edges.json" in store.objects, ("a successful ingest left the space with no edge shard"
    )
    assert store.read_status("order-service").stats["cross_repo_link"] == "linked"


def test_status_is_written_after_the_edges_it_summarises(store: FakeStore, sample_repo: Path
):
    """status.json is the commit marker, so it is written last."""
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout"))
    result = CliRunner().invoke(cli,
        [
            "ingest", str(sample_repo),
            "--space-id", "order-service",
            "--hyperspace", "checkout",
            "--no-embeddings",
        ],
    )

    assert result.exit_code == 0, result.output
    assert store.writes[-1] == "spaces/order-service/status.json"


def test_search_scopes_to_a_hyperspace(store: FakeStore):
    """The hyperspace is the query scoping unit too."""
    store.write_hyperspace(Hyperspace(id="checkout", name="Checkout", space_ids=["cart", "orders"])
    )
    for space_id in ("cart", "orders", "unrelated"):
        store.write_knowledge_base(KnowledgeBase(space_id=space_id,
                repo_url=f"https://example.com/{space_id}.git",
                commit_sha="abc123",
                components=[],
            )
        )

    scoped = CliRunner().invoke(cli, ["search", "pay", "--hyperspace", "checkout"])
    assert scoped.exit_code == 0, scoped.output
    assert "cart, orders" in scoped.output
    assert "unrelated" not in scoped.output

    missing = CliRunner().invoke(cli, ["search", "pay", "--hyperspace", "nope"])
    assert missing.exit_code == 1
    assert "no hyperspace 'nope'" in missing.output
