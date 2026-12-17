"""The Confluence connector: expansion, digest, diff, prepare.

`_FakeConfluenceAPI` mimics the **REST API**, not the connector - the same
choice `FakeS3VectorsAPI`'s docstring records - so the connector's own
pagination, selector expansion and digest stay the code under test. Fixture data
comes from `tests/fixtures/confluence/`, so the unit suite and the benchmark
probe measure the same bytes.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Set

import httpx
import pytest

from lorekeeper.ingestion.connectors import get_connector
from lorekeeper.ingestion.connectors.confluence import (ConfluenceConnector,
    Selector,
    _description_sha,
    parse_selector,
)
from lorekeeper.models.config import LorekeeperConfig
from tests.corpus import doc_fixture

SITE = "https://acme.atlassian.net"
FAKE_CREDENTIAL = "tok"
PRE_ENCODED_BASIC = "QWxyZWFkeUJhc2ic"

_VALID_STATUSES = ("current", "archived", "draft", "trashed")


class _FakeConfluenceAPI:
    """The Confluence Cloud v2 surface, paginated a few results at a time.

    Two extras over a canned-response map, both copied from `_FakeS3API`: pages
    small enough that a listing must actually paginate, and injectable per-path
    failures. `fetched` records every path requested, so a test can prove the
    freshness check made no body call.

    Where the live API's behaviour is **measured**, this fake reproduces it: the
    space listing validates and honours `status`, `descendants` silently ignores
    it, CQL has no status field. Where it is **unverified** - whether the
    bulk-by-id endpoint filters an explicitly-named archived id - the fake takes
    the adversarial reading and returns the page, because the connector's D13
    guarantee is its own drop-and-count, not an endpoint default.
    """

    PAGE_SIZE = 3

    def __init__(self) -> None:
        self.spaces: Dict[str, dict] = {}         # key -> listing entry
        self.space_details: Dict[str, dict] = {}  # key -> description + homepage
        self.pages: Dict[str, dict] = {}          # page_id -> metadata + adf body
        self.labels: Dict[str, List[str]] = {}
        self.fetched: List[str] = []
        #: page ids whose ADF body was served since `start_run()`. `fetched`
        #: is cumulative and holds metadata paths too; L1 needs the body calls
        #: of ONE run, because a body call is what re-extracts and re-embeds.
        self.body_fetches: List[str] = []
        #: path substring -> HTTP status to return instead of the usual response.
        self.fail: Dict[str, int] = {}

    @classmethod
    def from_fixture(cls) -> "_FakeConfluenceAPI":
        fake = cls()
        fake.spaces = {s["key"]: s for s in doc_fixture.load_spaces()}
        fake.space_details = doc_fixture.load_space_details()
        fake.pages = doc_fixture.load_pages()
        fake.labels = doc_fixture.load_labels()
        return fake

    # --- mutation between runs ---------------------------------------------

    def retitle(self, page_id: str, title: str) -> None:
        """Rename one page, bumping ITS version and nothing else.

        The shape of a real Confluence retitle, and the whole of L1's problem: a
        renamed page's own version moves, so an incremental fetch picks it up,
        while every descendant - whose embedded breadcrumb quotes that title -
        stays at the version it had.
        """
        page = self.pages[page_id]
        page["title"] = title
        page["version"]["number"] = int(page["version"]["number"]) + 1

    def start_run(self) -> None:
        """Mark a run boundary for `fetched_since_last_run`.

        Explicit, in the idiom of the counters a test already clears between two
        ingests (`vectors.clear()`, `deleted.clear()`): one fake serves several
        runs of one space, so "did THIS run re-fetch page X" is not answerable
        from a cumulative log.
        """
        self.body_fetches = []

    @property
    def fetched_since_last_run(self) -> Set[str]:
        """Page ids whose ADF body this fake served since `start_run()`."""
        return set(self.body_fetches)

    # --- request handling -------------------------------------------------

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        query = request.url.query.decode()
        self.fetched.append(path + (f"?{query}" if query else ""))
        body_call = re.fullmatch(r"/wiki/api/v2/pages/(\d+)", path)
        if body_call and "body-format" in query:
            self.body_fetches.append(body_call.group(1))
        for fragment, status in self.fail.items():
            if fragment in path:
                return httpx.Response(status, json={"error": fragment})
        params = request.url.params

        if path == "/wiki/api/v2/spaces":
            listing = sorted(self.spaces.values(), key=lambda s: s["key"])
            return self._paged(listing, params, path)

        matched = re.fullmatch(r"/wiki/api/v2/spaces/(\d+)/pages", path)
        if matched:
            bad = self._validate_status(params)
            if bad is not None:
                return bad
            members = [
                self._meta(p) for p in self._sorted_pages()
                if str(p["spaceId"]) == matched.group(1)
            ]
            status = params.get("status")
            if status is not None:
                members = [p for p in members if p["status"] == status]
            return self._paged(members, params, path)

        matched = re.fullmatch(r"/wiki/api/v2/spaces/(\d+)", path)
        if matched:
            for detail in self.space_details.values():
                if str(detail["id"]) == matched.group(1):
                    return httpx.Response(200, json=detail)
            return httpx.Response(404, json={"error": "no such space"})

        if path == "/wiki/api/v2/pages":
            bad = self._validate_status(params)
            if bad is not None:
                return bad
            # Validated but NOT filtered for explicitly-named ids: unverified on
            # the live API, and the adversarial reading is the one the D13
            # assertion exists for.
            wanted = set(params.get_list("id"))
            members = [self._meta(p) for p in self._sorted_pages() if p["id"] in wanted]
            return self._paged(members, params, path)

        matched = re.fullmatch(r"/wiki/api/v2/pages/(\d+)/descendants", path)
        if matched:
            # `status` is SILENTLY IGNORED here - measured on the live site.
            members = []
            for page in self._sorted_pages():
                depth = self._depth_below(page, matched.group(1))
                if depth is not None:
                    entry = self._meta(page)
                    entry["depth"] = depth
                    members.append(entry)
            return self._paged(members, params, path)

        matched = re.fullmatch(r"/wiki/api/v2/pages/(\d+)/labels", path)
        if matched:
            names = [{"name": n} for n in self.labels.get(matched.group(1), [])]
            return self._paged(names, params, path)

        matched = re.fullmatch(r"/wiki/api/v2/pages/(\d+)", path)
        if matched:
            page = self.pages.get(matched.group(1))
            if page is None:
                return httpx.Response(404, json={"error": "no such page"})
            return httpx.Response(200, json=page)

        if path == "/wiki/rest/api/search":
            return self._search(params, path)

        return httpx.Response(404, json={"error": f"no route for {path}"})

    # --- endpoint helpers ---------------------------------------------------

    def _validate_status(self, params: httpx.QueryParams) -> Optional[httpx.Response]:
        status = params.get("status")
        if status is not None and status not in _VALID_STATUSES:
            return httpx.Response(400, json={"errors": [{"title": "status is not the correct type"}]}
            )
        return None

    def _search(self, params: httpx.QueryParams, path: str) -> httpx.Response:
        cql = params.get("cql") or ""
        if "status" in cql:
            # CQL has no `status` field at all - measured.
            return httpx.Response(400, json={"errors": [{"title": "No field exists with the name: 'status'"}]}
            )
        expand = params.get("expand") or ""
        label = re.search(r'label="([^"]+)"', cql)
        space = re.search(r'space="?([A-Za-z0-9~]+)"?', cql)
        members = self._sorted_pages()
        if space:
            key_by_id = {str(s["id"]): s["key"] for s in self.spaces.values()}
            members = [
                p for p in members
                if key_by_id.get(str(p["spaceId"])) == space.group(1)
            ]
        if label:
            members = [
                p for p in members if label.group(1) in self.labels.get(p["id"], [])
            ]
        results = []
        for page in members:
            content: Dict[str, Any] = {
                "id": page["id"], "type": "page",
                "status": page["status"], "title": page["title"],
            }
            if "metadata.labels" in expand:
                content["metadata"] = {
                    "labels": {
                        "results": [{"name": n} for n in self.labels.get(page["id"], [])]
                    }
                }
            results.append({"content": content})
        return self._paged(results, params, path)

    def _sorted_pages(self) -> List[dict]:
        return [self.pages[k] for k in sorted(self.pages)]

    @staticmethod
    def _meta(page: dict) -> dict:
        """A listing entry: the page object without its body."""
        return {k: v for k, v in page.items() if k != "body"}

    def _depth_below(self, page: dict, root_id: str) -> Optional[int]:
        depth = 0
        current: Optional[dict] = page
        while current is not None:
            parent = current.get("parentId")
            if parent is None:
                return None
            depth += 1
            if str(parent) == root_id:
                return depth
            current = self.pages.get(str(parent))
        return None

    def _paged(self, items: List[Any], params: httpx.QueryParams, path: str
    ) -> httpx.Response:
        start = int(params.get("start") or 0)
        page = items[start:start + self.PAGE_SIZE]
        payload: Dict[str, Any] = {"results": page}
        if start + self.PAGE_SIZE < len(items):
            next_params = params.set("start", str(start + self.PAGE_SIZE))
            payload["_links"] = {"next": f"{path}?{next_params}"}
        return httpx.Response(200, json=payload)


def _config(**overrides: Any) -> LorekeeperConfig:
    values = {"confluence_email": "you@acme.com",
        "confluence_token": FAKE_CREDENTIAL,
    }
    values.update(overrides)
    return LorekeeperConfig(**values)


def _connector(fake: _FakeConfluenceAPI,
    selectors: Optional[List[str]] = None,
    config: Optional[LorekeeperConfig] = None,
    prior_source: Optional[dict] = None,
) -> ConfluenceConnector:
    connector = ConfluenceConnector(f"{SITE}/wiki", config or _config(),
        selectors=[parse_selector(s) for s in (selectors if selectors is not None
            else doc_fixture.SELECTORS
        )],
        client=httpx.Client(base_url=SITE, transport=httpx.MockTransport(fake.handler)),
    )
    connector.prior_source = prior_source
    return connector


# --- dispatch and identity ----------------------------------------------------


def test_can_handle_matches_the_site_not_git_hosts():
    config = _config()
    assert ConfluenceConnector.can_handle(f"{SITE}/wiki", config)
    assert not ConfluenceConnector.can_handle("https://github.com/acme/payments", config)
    assert not ConfluenceConnector.can_handle("https://acme.atlassian.net", config
    ), "an atlassian.net URL without /wiki is Jira's, not Confluence's"

    configured = _config(confluence_url="https://wiki.mycorp.example/wiki")
    assert ConfluenceConnector.can_handle("https://wiki.mycorp.example/wiki", configured)


def test_the_factory_returns_the_confluence_connector_for_a_site_url():
    connector = get_connector(f"{SITE}/wiki", _config())
    assert isinstance(connector, ConfluenceConnector)
    assert connector.name == "confluence"
    assert connector.version_line_label == "confluence"


def test_derived_source_name_is_the_key_only_for_one_whole_space(fake_confluence):
    assert _connector(fake_confluence, ["space:ENG"]).derived_source_name() == "ENG"
    # Anything else fails closed: the site base would derive `wiki` for every
    # doc corpus on the site, and a shared address is a full replacement.
    assert _connector(fake_confluence, ["space:ENG", "space:ARCH"]).derived_source_name() is None
    assert _connector(fake_confluence, ["page:786433"]).derived_source_name() is None
    assert _connector(fake_confluence,
        ["space:ENG", "exclude:label:meeting-notes"]).derived_source_name() is None


def test_credentials_compose_basic_auth_or_pass_a_pre_encoded_value_through():
    composed = ConfluenceConnector(f"{SITE}/wiki", _config())
    # base64("you@acme.com:tok") - pinned as a literal so a broken composition
    # cannot hide behind the same broken encoder on both sides.
    assert composed._auth_headers() == {
        "Authorization": "Basic eW91QGFjbWUuY29tOnRvaw=="
    }
    pre_encoded = ConfluenceConnector(f"{SITE}/wiki",
        _config(confluence_email=None, confluence_token=PRE_ENCODED_BASIC),
    )
    assert pre_encoded._auth_headers() == {"Authorization": f"Basic {PRE_ENCODED_BASIC}"}


# --- selector parsing -----------------------------------------------------------


def test_selectors_parse_and_round_trip_through_canonical():
    for text in ("space:ENG", "page:786433", "tree:786433", "tree:786433:2",
        "label:runbook", "label:runbook@ENG", "exclude:label:meeting-notes",
        "exclude:space:ARCH",
    ):
        assert parse_selector(text).canonical() == text

    assert parse_selector("  space: ENG ") == Selector(op="space", value="ENG")
    with pytest.raises(ValueError):
        parse_selector("pages:123")
    with pytest.raises(ValueError):
        parse_selector("space:")


# --- expansion -------------------------------------------------------------------


def _resolved_ids(connector: ConfluenceConnector) -> List[str]:
    return sorted(connector._resolve().pages)


def test_the_fixture_selectors_resolve_to_the_committed_page_set(fake_confluence):
    connector = _connector(fake_confluence)
    assert set(_resolved_ids(connector)) == doc_fixture.EXPECTED_PAGE_IDS
    assert tuple(sorted(connector._resolve().collections)) == doc_fixture.EXPECTED_COLLECTIONS


def test_a_space_selector_paginates_the_flat_listing(fake_confluence):
    connector = _connector(fake_confluence, ["space:ENG"])
    ids = _resolved_ids(connector)
    # fixture gained 810001/810002
    assert ids == ["491712", "655565", "700001", "786433",
        "800001", "800002", "800003", "800004",
        "810001", "810002",
    ]
    listing_calls = [f for f in fake_confluence.fetched
        if "/spaces/491536/pages" in f
    ]
    assert len(listing_calls) > 1, "8 current pages at page size 3 must paginate"
    assert all("status=current" in f for f in listing_calls)


def test_a_tree_selector_honours_its_depth_and_includes_the_root(fake_confluence):
    # fixture gained 810001/810002; 810001 is a direct child of 491712
    # (depth 1). 810002's parent is 700001 which is depth 1, so 810002 is
    # depth 2 - it does NOT appear at tree:491712:1.
    assert _resolved_ids(_connector(fake_confluence, ["tree:491712:1"])) == [
        "491712", "655565", "700001", "786433",
        "800001", "800002", "800003", "800004",
        "810001",
    ]
    # Depth 2 reaches 329999 (archived, dropped D13) and 810002 (via 700001).
    deeper = _connector(fake_confluence, ["tree:491712:2"])
    assert _resolved_ids(deeper) == ["491712", "655565", "700001", "786433",
        "800001", "800002", "800003", "800004",
        "810001", "810002",
    ]
    assert deeper._resolve().dropped_non_current == {"329999": "archived"}


def test_excludes_subtract_after_includes_resolve(fake_confluence):
    # fixture gained 810001/810002
    ids = _resolved_ids(_connector(fake_confluence, ["space:ENG", "exclude:page:655565"]))
    assert ids == ["491712", "700001", "786433",
        "800001", "800002", "800003", "800004",
        "810001", "810002",
    ]


def test_a_page_named_twice_is_one_page(fake_confluence):
    ids = _resolved_ids(_connector(fake_confluence, ["space:ENG", "page:786433"]))
    assert ids.count("786433") == 1


def test_an_exclude_naming_nothing_is_not_an_error(fake_confluence):
    ids = _resolved_ids(_connector(fake_confluence, ["space:ARCH", "exclude:label:nope"]))
    assert ids == ["557059"]


def test_a_label_selector_goes_through_cql_with_no_status_clause(fake_confluence):
    ids = _resolved_ids(_connector(fake_confluence, ["label:runbook@ENG"]))
    assert ids == ["786433"]
    search_calls = [f for f in fake_confluence.fetched if "/rest/api/search" in f]
    assert search_calls and all("status" not in f for f in search_calls)


# --- the D13 exclusion -----------------------------------------------------------


def test_an_archived_page_reachable_only_via_descendants_is_dropped_and_counted(
    fake_confluence, caplog
):
    """The assertion is the guarantee; the two status=current params are the
    cheap half. 329999 arrives through `descendants` - which ignores `status` -
    and through a bulk endpoint whose by-id filtering is unverified, so the
    drop-and-count is the only thing standing between it and the corpus."""
    connector = _connector(fake_confluence, ["tree:786433"])
    with caplog.at_level(logging.WARNING):
        resolution = connector._resolve()

    assert sorted(resolution.pages) == ["786433"]
    assert resolution.dropped_non_current == {"329999": "archived"}
    assert resolution.removal_reason("329999") == "archived"
    assert any("1 non-current" in r.getMessage() for r in caplog.records)


# --- the digest ------------------------------------------------------------------


def _digest_of(fake: _FakeConfluenceAPI, selectors: Optional[List[str]] = None) -> str:
    return _connector(fake, selectors).resolve_head("confluence")


def test_the_digest_is_stable_under_selector_reordering(fake_confluence):
    forward = _digest_of(fake_confluence,
        ["space:ENG", "space:ARCH", "exclude:label:meeting-notes"])
    reordered = _digest_of(_FakeConfluenceAPI.from_fixture(),
        ["space:ARCH", "exclude:label:meeting-notes", "space:ENG"])
    assert forward == reordered
    assert len(forward) == 64 and set(forward) <= set("0123456789abcdef")


def test_the_digest_moves_on_a_version_change_a_removal_and_a_description_change():
    base = _digest_of(_FakeConfluenceAPI.from_fixture())

    bumped = _FakeConfluenceAPI.from_fixture()
    bumped.pages["786433"]["version"]["number"] = 8
    assert _digest_of(bumped) != base

    removed = _FakeConfluenceAPI.from_fixture()
    del removed.pages["557059"]
    assert _digest_of(removed) != base, "deletion must move the digest - its whole reason"

    described = _FakeConfluenceAPI.from_fixture()
    described.space_details["ENG"]["description"]["plain"]["value"] = "Reworded."
    assert _digest_of(described) != base


def test_the_digest_ignores_edited_at_and_owns_a_scheme_tag(monkeypatch):
    base = _digest_of(_FakeConfluenceAPI.from_fixture())

    redated = _FakeConfluenceAPI.from_fixture()
    redated.pages["786433"]["version"]["createdAt"] = "2001-01-01T00:00:00.000Z"
    assert _digest_of(redated) == base, "a clock is not content"

    monkeypatch.setattr(ConfluenceConnector, "DIGEST_SCHEME", "lk-doc-digest-v0-test")
    assert _digest_of(_FakeConfluenceAPI.from_fixture()) != base, \
        "a scheme change must force one visible full rebuild"


def test_the_freshness_check_makes_no_body_call(fake_confluence):
    """The cost model's central claim, checkable only here."""
    _connector(fake_confluence).resolve_head("confluence")

    assert fake_confluence.fetched, "the freshness check must have read metadata"
    assert not [f for f in fake_confluence.fetched if "body-format" in f]


def test_a_connector_with_no_selectors_answers_can_handle_but_nothing_else(
    fake_confluence,
):
    connector = _connector(fake_confluence, [])
    with pytest.raises(ValueError, match="selector"):
        connector.resolve_head("confluence")
    with pytest.raises(ValueError, match="selector"):
        connector.prepare("confluence")


# --- changed_files ----------------------------------------------------------------


def _prior_source(fake: _FakeConfluenceAPI) -> dict:
    eng = fake.space_details["ENG"]["description"]["plain"]["value"]
    arch = fake.space_details["ARCH"]["description"]["plain"]["value"]
    return {
        "resolved": {"491712": 3, "655565": 10, "999999": 2},
        "collections": {
            "ENG": {"description_sha": _description_sha(eng)},
            "ARCH": {"description_sha": _description_sha(arch)},
        },
    }


def test_changed_files_diffs_against_the_prior_resolved_map(fake_confluence):
    connector = _connector(fake_confluence, prior_source=_prior_source(fake_confluence))

    by_path = {c.path: c.change_type for c in connector.changed_files("base", "head")}

    assert by_path == {
        "557059": "added",
        "786433": "added",
        # The ladder pages, absent from this prior map like the two above.
        "800001": "added",
        "800002": "added",
        "800003": "added",
        "800004": "added",
        # fixture gained 810001/810002
        "810001": "added",
        "810002": "added",
        "655565": "modified",   # 10 -> 11
        "999999": "removed",
    }


def test_a_changed_space_description_is_a_modified_synthetic_path(fake_confluence):
    prior = _prior_source(fake_confluence)
    # The whole fixture at its current versions, so the description sha below is
    # the only thing that moved - which is what this test is about.
    # fixture gained 810001/810002
    prior["resolved"] = {"491712": 3, "655565": 11, "786433": 7, "557059": 2,
        "800001": 1, "800002": 1, "800003": 1, "800004": 1,
        "810001": 1, "810002": 1,
    }
    prior["collections"]["ENG"]["description_sha"] = "0" * 16
    connector = _connector(fake_confluence, prior_source=prior)

    changes = connector.changed_files("base", "head")

    assert [(c.path, c.change_type) for c in changes] == [("collection.ENG", "modified")]


def test_changed_files_with_no_prior_source_raises(fake_confluence):
    connector = _connector(fake_confluence)
    with pytest.raises(ValueError, match="full build"):
        connector.changed_files("base", "head")


# --- prepare ----------------------------------------------------------------------


def test_a_full_prepare_fetches_every_resolved_body_and_writes_the_manifest(
    fake_confluence,
):
    connector = _connector(fake_confluence)
    prepared = connector.prepare("confluence")
    try:
        assert prepared.is_temp
        assert prepared.branch == "confluence"
        assert prepared.commit_sha == connector.resolve_head("confluence")

        manifest = json.loads((prepared.path / "manifest.json").read_text())
        assert manifest["digest"] == prepared.commit_sha
        assert sorted(manifest["resolved"]) == sorted(doc_fixture.EXPECTED_PAGE_IDS)
        assert manifest["resolved"]["786433"] == 7
        assert manifest["edited_at"]["786433"].startswith("2026-08-19")
        # fixture gained 810001/810002; 810002 is an orphan so absent here
        assert manifest["parents"] == {"655565": "491712", "786433": "491712",
            "800001": "491712", "800002": "491712",
            "800003": "491712", "800004": "491712",
            "810001": "491712",
        }
        assert manifest["labels"]["786433"] == ["runbook", "payments"]
        assert manifest["labels"]["491712"] == []
        assert manifest["collections"]["ENG"]["homepage_id"] == "491712"
        assert manifest["dropped_non_current"] == {"329999": "archived"}
        assert manifest["site_spaces"] == ["ARCH", "ENG", "OPS", "PROD"]

        # fixture gained 810001/810002
        written = sorted(p.name for p in (prepared.path / "pages").glob("*.json"))
        assert written == ["491712.adf.json", "491712.json", "557059.adf.json", "557059.json",
            "655565.adf.json", "655565.json", "786433.adf.json", "786433.json",
            "800001.adf.json", "800001.json", "800002.adf.json", "800002.json",
            "800003.adf.json", "800003.json", "800004.adf.json", "800004.json",
            "810001.adf.json", "810001.json", "810002.adf.json", "810002.json",
        ]
        page = json.loads((prepared.path / "pages" / "786433.json").read_text())
        assert json.loads(page["body"]["atlas_doc_format"]["value"])["type"] == "doc"
        assert sorted(p.name for p in (prepared.path / "collections").glob("*.json")) == [
            "ARCH.json", "ENG.json",
        ]
    finally:
        prepared.cleanup()
    assert not prepared.path.exists()


def test_an_incremental_prepare_fetches_only_what_moved(fake_confluence):
    prior = {
        # Every fixture page at its current version except 786433 (6 -> 7), so
        # exactly one page moved. The ladder pages are version 1.
        # fixture gained 810001/810002
        "resolved": {"491712": 3, "655565": 11, "786433": 6, "557059": 2,
            "800001": 1, "800002": 1, "800003": 1, "800004": 1,
            "810001": 1, "810002": 1,
        },
    }
    connector = _connector(fake_confluence, prior_source=prior)
    prepared = connector.prepare("confluence", full=False)
    try:
        body_calls = [f for f in fake_confluence.fetched if "body-format" in f]
        assert body_calls == ["/wiki/api/v2/pages/786433?body-format=atlas_doc_format"]
        written = sorted(p.name for p in (prepared.path / "pages").glob("*.json"))
        assert written == ["786433.adf.json", "786433.json"]
        # The manifest still describes the WHOLE resolved set - it is the
        # manifest of record, not a delta.
        manifest = json.loads((prepared.path / "manifest.json").read_text())
        assert sorted(manifest["resolved"]) == sorted(doc_fixture.EXPECTED_PAGE_IDS)
    finally:
        prepared.cleanup()


def test_an_archived_page_body_is_never_fetched(fake_confluence):
    connector = _connector(fake_confluence)
    connector.prepare("confluence").cleanup()

    archived_fetches = [
        f for f in fake_confluence.fetched
        if f"/pages/{doc_fixture.ARCHIVED_PAGE_ID}?" in f and "body-format" in f
    ]
    assert archived_fetches == []


def test_prepare_writes_the_adf_value_as_its_own_artifact(fake_confluence):
    """R2: `pages/<id>.adf.json` is the value string's own bytes, UTF-8 - the
    syntactic layer's parse input. The ADF body arrives as a JSON string
    INSIDE the envelope, so without this artifact there are no real ADF bytes
    for a parser or a byte offset to anchor to."""
    connector = _connector(fake_confluence)
    prepared = connector.prepare("confluence")
    try:
        for page_id in sorted(doc_fixture.EXPECTED_PAGE_IDS):
            envelope = json.loads((prepared.path / "pages" / f"{page_id}.json").read_text())
            value = (((envelope.get("body") or {}).get("atlas_doc_format") or {}).get("value")
                or "")
            artifact = (prepared.path / "pages" / f"{page_id}.adf.json").read_bytes()
            assert artifact == value.encode("utf-8"), page_id
            assert artifact, "every fixture page has a body"
    finally:
        prepared.cleanup()


def test_prepare_writes_an_empty_artifact_for_an_empty_or_absent_value(fake_confluence):
    """The R5 carve-out's carrier: an empty file keeps "absent value" and
    "unfetched page" distinguishable, so a body-less page stays a zero-block
    page and never reads as a parse failure."""
    fake_confluence.pages["557059"]["body"]["atlas_doc_format"]["value"] = ""
    del fake_confluence.pages["491712"]["body"]
    connector = _connector(fake_confluence)
    prepared = connector.prepare("confluence")
    try:
        assert (prepared.path / "pages" / "557059.adf.json").read_bytes() == b""
        assert (prepared.path / "pages" / "491712.adf.json").read_bytes() == b""
    finally:
        prepared.cleanup()


def test_an_incremental_prepare_writes_no_artifact_for_an_unchanged_page(fake_confluence):
    """Incremental parity is automatic (R2): an unchanged page has NEITHER
    file, so the fetched-presence check keeps carrying its component verbatim."""
    # fixture gained 810001/810002
    prior = {"resolved": {"491712": 3, "655565": 11, "786433": 6, "557059": 2,
        "800001": 1, "800002": 1, "800003": 1, "800004": 1,
        "810001": 1, "810002": 1,
    }}
    connector = _connector(fake_confluence, prior_source=prior)
    prepared = connector.prepare("confluence", full=False)
    try:
        written = sorted(p.name for p in (prepared.path / "pages").glob("*"))
        assert written == ["786433.adf.json", "786433.json"]
    finally:
        prepared.cleanup()


# --- the L1 title cascade -----------------------------------------------------------


def _prior_at_fixture_state() -> dict:
    """A prior manifest agreeing with the fixture on every version AND title.

    So the only thing a test moves is what it moves: with the versions equal, a
    selective fetch is empty until a title change puts something in it.
    """
    # fixture gained 810001/810002
    return {
        "resolved": {"491712": 3, "655565": 11, "786433": 7, "557059": 2,
            "800001": 1, "800002": 1, "800003": 1, "800004": 1,
            "810001": 1, "810002": 1,
        },
        "titles": {"491712": "Engineering homepage",
            "655565": "Standards - Python services",
            "786433": "Implementation Plan - Product Reviews",
            "557059": "Architecture principles",
            "800001": "Integrating with pay-svc",
            "800002": "Payments runbook",
            "800003": "Billing standards",
            "800004": "Architecture map",
            "810001": "Operations handover",
            "810002": "Orphaned retro notes",
        },
    }


#: 491712's children in the resolved set - the ladder pages hang off the
#: ENG homepage too, so retitling it now cascades to seven pages, not two. (700001
#: is also its child but the meeting-notes exclude subtracts it.)
#: 810001 added: it is a direct child of 491712. 810002 is NOT here:
#: its parent is 700001 (excluded), so the cascade terminates before reaching it.
_ENG_HOMEPAGE_DESCENDANTS = {"655565", "786433",
    "800001", "800002", "800003", "800004",
    "810001",
}


def test_a_retitled_ancestor_names_its_descendants_and_not_itself(fake_confluence):
    """The retitled page rides its own version bump; the helper's job is the
    descendants, whose versions did not move at all."""
    prior = _prior_at_fixture_state()
    prior["titles"]["491712"] = "Engineering home"
    connector = _connector(fake_confluence, prior_source=prior)

    assert connector._title_changed_descendants() == _ENG_HOMEPAGE_DESCENDANTS


def test_a_retitled_leaf_cascades_to_nothing(fake_confluence):
    prior = _prior_at_fixture_state()
    prior["titles"]["557059"] = "Architecture tenets"
    connector = _connector(fake_confluence, prior_source=prior)

    assert connector._title_changed_descendants() == set()


def test_a_store_written_before_titles_existed_detects_nothing(fake_confluence):
    """No migration: an empty `titles` map is an empty cascade, and the corpus
    self-heals at its next full build."""
    prior = _prior_at_fixture_state()
    del prior["titles"]
    assert _connector(fake_confluence, prior_source=prior)._title_changed_descendants() \
        == set()
    assert _connector(fake_confluence, prior_source=None)._title_changed_descendants() \
        == set()


def test_the_ancestor_walk_terminates_on_a_parent_cycle(fake_confluence):
    """A cycle is upstream data, not a crash and not a hang: the walk stops at
    the first repeat, and the pages below the changed one are still named."""
    fake_confluence.pages["491712"]["parentId"] = "786433"   # 786433's own parent
    prior = _prior_at_fixture_state()
    prior["titles"]["491712"] = "Engineering home"
    connector = _connector(fake_confluence, prior_source=prior)

    assert connector._title_changed_descendants() == _ENG_HOMEPAGE_DESCENDANTS


def test_an_incremental_prepare_fetches_the_title_cascade_too(fake_confluence):
    """Both halves of the real event: 491712's own version moved, so the diff
    fetches it - and its descendants arrive only through the cascade."""
    fake_confluence.retitle("491712", "Engineering home")
    connector = _connector(fake_confluence, prior_source=_prior_at_fixture_state())
    fake_confluence.start_run()
    prepared = connector.prepare("confluence", full=False)
    try:
        assert fake_confluence.fetched_since_last_run == (
            {"491712"} | _ENG_HOMEPAGE_DESCENDANTS
        )
        assert "557059" not in fake_confluence.fetched_since_last_run
        manifest = json.loads((prepared.path / "manifest.json").read_text())
        assert manifest["titles"]["491712"] == "Engineering home"
    finally:
        prepared.cleanup()


def test_changed_files_marks_the_cascade_modified_exactly_once(fake_confluence):
    """The same set through the same helper, so the fetch and the diff cannot
    disagree - and a page the version diff already listed is not listed twice."""
    fake_confluence.retitle("491712", "Engineering home")
    connector = _connector(fake_confluence, prior_source=_prior_at_fixture_state())

    changes = connector.changed_files("base", "head")

    # fixture gained 810001/810002; 810001 is in the cascade (child of
    # 491712), 810002 is not (parent 700001 excluded).
    assert sorted((c.path, c.change_type) for c in changes) == [
        ("491712", "modified"),   # its own version moved
        # The cascade: the breadcrumb moved, the version did not - every child of
        # the retitled homepage, which the ladder pages joined.
        *sorted((pid, "modified") for pid in _ENG_HOMEPAGE_DESCENDANTS),
    ]


# --- digest v2, positions/orphans, reparent cascade ----------------------------


def test_the_digest_scheme_is_v2_and_a_reparent_moves_it(fake_confluence):
    """Hierarchy is a digest input now: a pure reparent must not read as
    'Up to date' while contains - and the descendants' breadcrumbs - are stale."""
    prepared = _connector(fake_confluence).prepare("confluence")
    before = json.loads((prepared.path / "manifest.json").read_text())["digest"]
    prepared.cleanup()

    fake_confluence.pages["800001"]["parentId"] = "655565"   # same version, new parent
    prepared = _connector(fake_confluence).prepare("confluence")
    after = json.loads((prepared.path / "manifest.json").read_text())["digest"]
    prepared.cleanup()

    assert before != after


def test_a_position_only_change_moves_the_digest_but_refetches_nothing(fake_confluence):
    prepared = _connector(fake_confluence).prepare("confluence")
    first = json.loads((prepared.path / "manifest.json").read_text())
    prepared.cleanup()
    prior = {"resolved": first["resolved"], "titles": first["titles"],
        "parents": first["parents"],
    }

    fake_confluence.pages["800003"]["position"] = 42
    fake_confluence.start_run()
    moved = _connector(fake_confluence, prior_source=prior)
    prepared = moved.prepare("confluence", full=False)
    second = json.loads((prepared.path / "manifest.json").read_text())
    prepared.cleanup()

    assert first["digest"] != second["digest"]
    assert fake_confluence.fetched_since_last_run == set()  # no page body re-fetched
    assert moved.changed_files("base", "head") == []


def test_a_reparent_refetches_the_moved_page_and_its_descendants(fake_confluence):
    """The L1 cascade's sibling: the moved pages' versions did not change, but
    their breadcrumbs - embedded text - did."""
    fake_confluence.pages["800002"]["parentId"] = "800001"   # build a chain first
    prepared = _connector(fake_confluence).prepare("confluence")
    first = json.loads((prepared.path / "manifest.json").read_text())
    prepared.cleanup()
    prior = {"resolved": first["resolved"], "titles": first["titles"],
        "parents": first["parents"],
    }

    fake_confluence.pages["800001"]["parentId"] = "655565"   # reparent the chain's root
    fake_confluence.start_run()
    moved = _connector(fake_confluence, prior_source=prior)
    moved.prepare("confluence", full=False).cleanup()

    assert {"800001", "800002"} <= fake_confluence.fetched_since_last_run
    changes = moved.changed_files("base", "head")
    assert {c.path for c in changes if c.change_type == "modified"} >= {"800001", "800002"}


def test_the_manifest_carries_positions_and_orphans(fake_confluence):
    fake_confluence.pages["800004"]["parentId"] = "999999"   # a parent no selector reaches
    prepared = _connector(fake_confluence).prepare("confluence")
    manifest = json.loads((prepared.path / "manifest.json").read_text())
    prepared.cleanup()

    assert manifest["positions"]["786433"] == 2
    assert "700001" not in manifest["positions"]             # excluded pages carry nothing
    # fixture gained 810001/810002; 810002's parent is 700001 (excluded),
    # so it is also an orphan - both orphans sorted.
    assert manifest["orphans"] == ["800004", "810002"]
    assert "800004" not in manifest["parents"]               # parents stays in-set-filtered
