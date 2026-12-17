"""Confluence Cloud connector.

Freshness and the incremental diff are metadata-only:
- ``resolve_head``  -> selector expansion + one bulk-metadata GET per 250 ids,
  digested over ``(page_id, version.number)`` plus one line per collection
- ``changed_files`` -> the digest is not invertible, so the diff base is
  ``source.json``'s ``resolved`` map, handed in by the ingest
- ``prepare``       -> one ADF body GET per page, into a temp dir

Archived and draft pages are never ingested (D13). ``status=current`` is passed
on the two endpoints that validate it, and the guarantee is the drop-and-count
over every resolved page: ``descendants`` ignores the parameter (measured), CQL
has no ``status`` field at all, and the bulk endpoint's behaviour for an
explicitly-named archived id is a default this code does not depend on.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import (Any,
    ClassVar,
    Dict,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
)
from urllib.parse import urlsplit

import httpx

from lorekeeper.ingestion.connectors.base import (ChangedFile,
    PreparedRepo,
    PushEvent,
    SourceConnector,
    register_connector,
)
from lorekeeper.ingestion.documents.base import (CollectionSourceMeta,
    DocumentSourceMeta,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Selector:
    """One line of the ordered selector list, parsed."""

    op: Literal["space", "page", "tree", "label"]
    value: str
    scope: Optional[str] = None  # label:<L>@<KEY> - the KEY
    depth: Optional[int] = None  # tree:<ID>:<depth>
    exclude: bool = False

    def canonical(self) -> str:
        """What ``source.json`` persists, and what F5 diffs.

        Whitespace never survives parsing, so two spellings of one selector
        canonicalise equal; case is preserved, because Confluence keys are
        case-sensitive and folding it would make ``space:ENG`` == ``space:eng``.
        """
        body = f"{self.op}:{self.value}"
        if self.depth is not None:
            body += f":{self.depth}"
        if self.scope is not None:
            body += f"@{self.scope}"
        return f"exclude:{body}" if self.exclude else body


def parse_selector(text: str) -> Selector:
    """Parse one canonical selector line (the inverse of ``Selector.canonical``)."""
    raw = text.strip()
    exclude = False
    if raw.startswith("exclude:"):
        exclude = True
        raw = raw[len("exclude:"):]
    op, sep, rest = raw.partition(":")
    rest = rest.strip()
    if not sep or not rest or op not in ("space", "page", "tree", "label"):
        raise ValueError(f"unparseable selector {text!r}")
    scope: Optional[str] = None
    depth: Optional[int] = None
    if op == "label" and "@" in rest:
        rest, _, scope = rest.rpartition("@")
    if op == "tree" and ":" in rest:
        rest, _, depth_text = rest.partition(":")
        depth = int(depth_text)
    return Selector(op=op, value=rest.strip(), scope=scope, depth=depth, exclude=exclude)  # type: ignore[arg-type]


@dataclass
class _Resolution:
    """One selector expansion: the resolved set and everything derived from it."""

    pages: Dict[str, DocumentSourceMeta] = field(default_factory=dict)
    versions: Dict[str, int] = field(default_factory=dict)
    collections: Dict[str, CollectionSourceMeta] = field(default_factory=dict)
    #: page_id -> status, for pages a listing named and the drop assertion caught.
    dropped_non_current: Dict[str, str] = field(default_factory=dict)
    excluded_ids: Set[str] = field(default_factory=set)
    site_space_keys: List[str] = field(default_factory=list)
    #: raw page objects, for `prepare` to persist verbatim
    raw_pages: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    raw_collections: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    digest: str = ""

    def removal_reason(self, page_id: str) -> str:
        """Why a page that was in the base set is not in this one.

        `deselected` cannot be decided here - only the caller knows whether the
        selector set changed - so it overrides this answer when it did.
        """
        if page_id in self.dropped_non_current:
            return "archived"
        if page_id in self.excluded_ids:
            return "excluded"
        return "deleted_upstream"


@register_connector
class ConfluenceConnector(SourceConnector):
    """Confluence Cloud as a Lorekeeper source.

    Subclasses ``SourceConnector`` directly, not ``ApiGitConnector``: that class
    composes ``LocalGitConnector`` in its ``__init__`` and delegates ``prepare``
    to it, so it assumes a working tree and a git history. There is neither here.

    ``prepare`` still returns a real directory of files, because that is the
    contract the rest of the pipeline is written against - one ADF JSON per page,
    which the extraction tier reads as bytes exactly as a language extractor
    reads a source file.
    """

    name: ClassVar[str] = "confluence"
    supports_remote_diff: ClassVar[bool] = True
    version_line_label: ClassVar[Optional[str]] = "confluence"

    #: Digest scheme tag. It is the first line of the digest input, so changing
    #: the scheme changes every digest and forces one full rebuild -
    #: deliberately, and visibly, rather than silently comparing two
    #: incomparable values. v2 exists because v1 was blind to reparents and
    #: reorders.
    DIGEST_SCHEME: ClassVar[str] = "lk-doc-digest-v2"
    PAGE_PAGE_SIZE: ClassVar[int] = 250  # verified flat-over-space limit
    BULK_ID_LIMIT: ClassVar[int] = 250   # ids per /pages?id=&id=... request

    def __init__(self, repo_url: str, config: Any, *,
        token: Optional[str] = None,
        selectors: Optional[Sequence[Selector]] = None,
        client: Optional[httpx.Client] = None,
    ) -> None:
        super().__init__(repo_url, config,
            token=token or getattr(config, "confluence_token", None),
        )
        # `can_handle` runs on the URL alone and the CLI parses the
        # --confluence-* flags after it, so the selector list is attached by
        # `_run_ingest` right after construction. A connector with no selectors
        # can answer `can_handle`; it raises on `prepare` and `resolve_head`.
        self.selectors: List[Selector] = list(selectors or [])
        #: The prior `source.json` as a dict, handed in by the ingest alongside
        #: the selectors - the connector makes no storage call of its own.
        self.prior_source: Optional[Dict[str, Any]] = None
        self._client = client
        self._resolution: Optional[_Resolution] = None
        self._site_spaces: Optional[List[Dict[str, Any]]] = None

    # --- dispatch -------------------------------------------------------

    @classmethod
    def can_handle(cls, repo_url: str, config: Any) -> bool:
        """`*.atlassian.net` with `/wiki` in the path, or the configured site."""
        parts = urlsplit(repo_url)
        host = (parts.hostname or "").lower()
        if host.endswith(".atlassian.net") and "/wiki" in parts.path:
            return True
        configured = getattr(config, "confluence_url", None)
        if configured:
            return bool(host) and host == (urlsplit(configured).hostname or "").lower()
        return False

    def derived_source_name(self) -> Optional[str]:
        """`<KEY>` when the set is exactly one whole Confluence space, else None.

        D2's rule, expressed where the selectors are. It cannot be a classvar or
        a URL parse: `repo_url` is the *site base*, so the generic derivation
        would yield `wiki` - one shared storage address for every doc corpus on
        the site, and a shared address is a full replacement, not a conflict.
        """
        if len(self.selectors) == 1 and self.selectors[0].op == "space" \
                and not self.selectors[0].exclude:
            return self.selectors[0].value
        return None

    # --- fetch / freshness ----------------------------------------------

    def resolve_head(self, branch: str) -> str:
        """The digest over the resolved set - metadata only, no body fetch."""
        return self._resolve().digest

    def prepare(self, branch: str, *, cache_dir: Optional[Path] = None,
        full: bool = True,
    ) -> PreparedRepo:
        """Fetch ADF bodies into a temp dir, one ``pages/<id>.json`` per page.

        ``full=False`` fetches only pages the prior ``resolved`` map does not
        already hold at this version. The caller decides that *before* this
        call: whenever the run is not provably incremental - no prior
        `source.json`, an unreadable one, a changed selector set - it must pass
        ``full=True``, because a selective fetch cannot be promoted to a full
        build after the fact.
        """
        resolution = self._resolve()
        labels = self._labels(sorted(resolution.pages), sorted(resolution.collections))

        prior_resolved: Dict[str, int] = {}
        if not full:
            prior_resolved = {
                str(k): int(v)
                for k, v in ((self.prior_source or {}).get("resolved") or {}).items()
            }
        # L1: an unmoved version is not enough to skip a page whose breadcrumb -
        # embedded text - quotes a retitled ancestor. Empty on a full fetch,
        # which already reads everything.
        cascade = (self._title_changed_descendants() | self._hierarchy_changed_descendants()) if not full else set()

        tmp = Path(tempfile.mkdtemp(prefix="lorekeeper-confluence-"))
        pages_dir = tmp / "pages"
        collections_dir = tmp / "collections"
        pages_dir.mkdir()
        collections_dir.mkdir()

        fetched: List[str] = []
        for page_id in sorted(resolution.pages):
            if (not full and prior_resolved.get(page_id) == resolution.versions[page_id]
                    and page_id not in cascade):
                continue
            body = self._body(page_id)
            (pages_dir / f"{page_id}.json").write_text(json.dumps(body, indent=2),
                encoding="utf-8",
            )
            # R2: the ADF value's own bytes, the syntactic layer's
            # parse input. An empty file when the value is empty or absent -
            # the R5 carve-out's carrier, keeping "absent value" and
            # "unfetched page" distinguishable. The envelope above stays: R2
            # is additive, and it is the fetched-page audit trail.
            value = (((body.get("body") or {}).get("atlas_doc_format") or {}).get("value")
                or "")
            (pages_dir / f"{page_id}.adf.json").write_bytes(value.encode("utf-8"))
            fetched.append(page_id)
        for key in sorted(resolution.collections):
            (collections_dir / f"{key}.json").write_text(json.dumps(resolution.raw_collections[key], indent=2),
                encoding="utf-8",
            )

        parents = {
            page_id: meta.parent_id
            for page_id, meta in resolution.pages.items()
            if meta.parent_id and meta.parent_id in resolution.pages
        }
        manifest = {
            "digest": resolution.digest,
            "site": self.repo_url,
            "connector": self.name,
            # The access posture's one honest sentence rides on this: the corpus
            # reflects what this account can read.
            "ingested_by": getattr(self.config, "confluence_email", None) or "",
            "selectors": [s.canonical() for s in self.selectors],
            "resolved": {pid: resolution.versions[pid] for pid in sorted(resolution.pages)},
            # Every resolved page's title, fetched or not: breadcrumbs walk
            # ancestors that an incremental run did not re-fetch.
            "titles": {pid: meta.title for pid, meta in sorted(resolution.pages.items())},
            "collection_of": {
                pid: meta.collection_key
                for pid, meta in sorted(resolution.pages.items())
            },
            # Verbatim as the source wrote it (Q5's page-side timestamp) - a
            # datetime round trip would rewrite `.000Z` as `+00:00`.
            "edited_at": {
                pid: str((resolution.raw_pages[pid].get("version") or {}).get("createdAt"))
                for pid in sorted(resolution.pages)
                if (resolution.raw_pages[pid].get("version") or {}).get("createdAt")
            },
            "parents": dict(sorted(parents.items())),
            # Position's carrier - fetched since 12a, persisted nowhere
            # until now. Sparse: a page the API gave no position simply has no
            # entry, and the contains builder sorts absentees last.
            "positions": {
                pid: meta.position
                for pid, meta in sorted(resolution.pages.items())
                if meta.position is not None
            },
            # The root-vs-orphan discriminator. `parents` is
            # in-set-filtered (compose_breadcrumb and tree: scoping depend on
            # that), so the raw fact "parented outside the set" needs its own
            # carrier or the builder cannot count orphans.
            "orphans": sorted(pid for pid, meta in resolution.pages.items()
                if meta.parent_id and meta.parent_id not in resolution.pages
            ),
            "collections": {
                key: {
                    "title": meta.title,
                    "homepage_id": meta.homepage_id,
                    "description_sha": _description_sha(meta.description),
                }
                for key, meta in sorted(resolution.collections.items())
            },
            "labels": {pid: labels.get(pid, []) for pid in sorted(resolution.pages)},
            "dropped_non_current": dict(sorted(resolution.dropped_non_current.items())),
            "site_spaces": resolution.site_space_keys,
            "full": full,
            "fetched": fetched,
        }
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        return PreparedRepo(path=tmp,
            commit_sha=resolution.digest,
            branch="confluence",
            is_temp=True,
            _cleanup=lambda: shutil.rmtree(tmp, ignore_errors=True),
        )

    def changed_files(self, base_sha: str, head_sha: str, *,
        prepared: Optional[PreparedRepo] = None,
    ) -> List[ChangedFile]:
        """Added / modified / removed pages, diffed against `source.json`'s map.

        The base is not the digest - a digest is not invertible. A base with no
        `source.json` raises, which the ingest treats as not-provably-incremental;
        by then `prepare` was already `full=True` (the ordering the caller owns,
        not something this method can repair after the fetch).
        """
        if self.prior_source is None:
            raise ValueError("no prior source.json: a doc diff's base is the resolved map, "
                "and there is none - this run must be a full build"
            )
        resolution = self._resolve()
        base_resolved = {
            str(k): int(v)
            for k, v in (self.prior_source.get("resolved") or {}).items()
        }
        base_collections = self.prior_source.get("collections") or {}

        changes: List[ChangedFile] = []
        for page_id in sorted(resolution.pages):
            version = resolution.versions[page_id]
            if page_id not in base_resolved:
                changes.append(ChangedFile(path=page_id, change_type="added"))
            elif base_resolved[page_id] != version:
                changes.append(ChangedFile(path=page_id, change_type="modified"))
        listed = {c.path for c in changes}
        for page_id in sorted(self._title_changed_descendants() | self._hierarchy_changed_descendants()):
            if page_id not in listed:
                # L1: the descendant's own version did not move, but
                # its breadcrumb - embedded text - did (retitle upstream, or
                # reparent here).
                changes.append(ChangedFile(path=page_id, change_type="modified"))
        for page_id in sorted(base_resolved):
            if page_id not in resolution.pages:
                changes.append(ChangedFile(path=page_id, change_type="removed"))
        for key, meta in sorted(resolution.collections.items()):
            recorded = (base_collections.get(key) or {}).get("description_sha")
            if recorded is not None and recorded != _description_sha(meta.description):
                changes.append(ChangedFile(path=f"collection.{key}", change_type="modified"))
        return changes

    def removal_reason(self, page_id: str) -> str:
        """Why a base page is not in the current set: the tombstone's `reason`.

        `deselected` is the caller's to decide - only it knows whether the
        selector set changed - so this answers `archived`, `excluded` or
        `deleted_upstream` and the caller overrides the last when it did.
        """
        return self._resolve().removal_reason(page_id)

    def _title_changed_descendants(self) -> Set[str]:
        """L1: resolved pages whose ancestor chain contains a
        title-changed page. Detection is free - titles already ride the
        metadata listing and the prior source.json (a store written before
        `titles` existed detects nothing and self-heals at its next full
        build). Computed ONCE and used by both prepare's fetch predicate and
        changed_files, through this one helper, so the two cannot disagree."""
        prior_titles = {str(k): str(v)
            for k, v in ((self.prior_source or {}).get("titles") or {}).items()
        }
        if not prior_titles:
            return set()
        resolution = self._resolve()
        changed = {pid for pid, meta in resolution.pages.items()
            if pid in prior_titles and prior_titles[pid] != meta.title
        }
        if not changed:
            return set()
        affected: Set[str] = set()
        for pid in resolution.pages:
            current: Optional[str] = resolution.pages[pid].parent_id
            seen: Set[str] = {pid}
            while current is not None and current not in seen:
                if current in changed:
                    affected.add(pid)
                    break
                seen.add(current)
                meta = resolution.pages.get(current)
                current = meta.parent_id if meta else None
        return affected

    def _hierarchy_changed_descendants(self) -> Set[str]:
        """L1's sibling for reparents: resolved pages whose own in-set
        parent entry - or any ancestor's - moved against the prior source.json
        `parents`. Their versions did not move, but their breadcrumbs (embedded
        text) and the contains adjacency did. Computed ONCE and used by both
        prepare's fetch predicate and changed_files, through this one helper,
        so the two cannot disagree (ruling 19). Position is deliberately NOT an
        input: no breadcrumb byte depends on sibling order, so a pure reorder
        re-fetches nothing. A prior source.json without a `parents` key (a
        pre-12a-era store) detects nothing and self-heals at its next full
        build - which the v2 scheme bump forces anyway."""
        prior = self.prior_source or {}
        if "parents" not in prior:
            return set()
        prior_parents = {str(k): str(v) for k, v in (prior.get("parents") or {}).items()}
        resolution = self._resolve()
        current_parents = {pid: meta.parent_id
            for pid, meta in resolution.pages.items()
            if meta.parent_id and meta.parent_id in resolution.pages
        }
        changed = {pid for pid in resolution.pages
            if prior_parents.get(pid) != current_parents.get(pid)
        }
        if not changed:
            return set()
        affected = set(changed)
        for pid in resolution.pages:
            current: Optional[str] = current_parents.get(pid)
            seen: Set[str] = {pid}
            while current is not None and current not in seen:
                if current in changed:
                    affected.add(pid)
                    break
                seen.add(current)
                current = current_parents.get(current)
        return affected

    @classmethod
    def parse_push_event(cls, headers: Mapping[str, str], payload: dict
    ) -> Optional[PushEvent]:
        """Always None, and that is a decision rather than an omission.

        A Confluence webhook names a *page*, and mapping a page id to a space_id
        means reading every candidate doc space's `source.json` - a fan-out over
        spaces, from a connector that holds no storage handle. A doc space is
        refreshed by a scheduled `ingest` instead, which is cheap because
        `resolve_head` is metadata-only. A page-id -> doc-space reverse index is
        worth building when there is a second reason to want it.
        """
        return None

    def cleanup(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    # --- internals --------------------------------------------------------

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(base_url=self._site_base(),
                headers=self._auth_headers(),
                timeout=30.0,
            )
        return self._client

    def _site_base(self) -> str:
        parts = urlsplit(self.repo_url)
        return f"{parts.scheme or 'https'}://{parts.netloc}"

    def _auth_headers(self) -> Dict[str, str]:
        if not self.token:
            return {}
        email = getattr(self.config, "confluence_email", None)
        if email:
            raw = f"{email}:{self.token}".encode("utf-8")
            value = base64.b64encode(raw).decode("ascii")
        else:
            # No email configured: the token is a pre-encoded Basic value.
            value = self.token
        return {"Authorization": f"Basic {value}"}

    def _paginated(self, path: str, params: Optional[Dict[str, Any]] = None
    ) -> Iterator[Dict[str, Any]]:
        """Yield `results` items, following `_links.next` until absent."""
        response = self._http().get(path, params=params)
        response.raise_for_status()
        payload = response.json()
        while True:
            for item in payload.get("results", []):
                yield item
            next_path = (payload.get("_links") or {}).get("next")
            if not next_path:
                return
            response = self._http().get(next_path)
            response.raise_for_status()
            payload = response.json()

    def _spaces(self) -> List[Dict[str, Any]]:
        """The whole site's space listing - one call, cached on the instance.

        Also the input to the coverage block's "N other spaces on this site are
        not ingested" (Q10), so it is not an extra call.
        """
        if self._site_spaces is None:
            self._site_spaces = list(self._paginated("/wiki/api/v2/spaces", {"limit": 100}))
        return self._site_spaces

    def _resolve(self) -> _Resolution:
        """Selector expansion + bulk metadata + the D13 drop, memoised."""
        if self._resolution is not None:
            return self._resolution
        if not self.selectors:
            raise ValueError("a Confluence ingest needs at least one selector "
                "(--confluence-space/-page/-tree/-label or --source-file)"
            )

        spaces_by_key = {s["key"]: s for s in self._spaces()}
        spaces_by_id = {str(s["id"]): s for s in self._spaces()}
        page_objects: Dict[str, Dict[str, Any]] = {}

        included: Set[str] = set()
        excluded: Set[str] = set()
        for selector in self.selectors:
            expanded = self._expand(selector, spaces_by_key, page_objects)
            if selector.exclude:
                excluded |= expanded
            else:
                included |= expanded

        # Dedupe by construction (sets), then sort by page id as a *string* -
        # the same sort source.json persists, so the two cannot disagree.
        ids = sorted(included - excluded)

        missing = [pid for pid in ids if pid not in page_objects]
        for start in range(0, len(missing), self.BULK_ID_LIMIT):
            chunk = missing[start:start + self.BULK_ID_LIMIT]
            for page in self._paginated("/wiki/api/v2/pages",
                {"id": chunk, "status": "current", "limit": self.PAGE_PAGE_SIZE},
            ):
                page_objects[str(page["id"])] = page

        # The D13 assertion - the half that cannot be wrong. The two
        # status=current parameters cover every selector shape only if the
        # endpoints honour them, and `descendants` is measured to ignore it.
        resolution = _Resolution(excluded_ids=excluded,
            site_space_keys=sorted(spaces_by_key),
        )
        for pid in ids:
            resolved = page_objects.get(pid)
            if resolved is None:
                continue  # gone upstream between listing and bulk fetch
            status = str(resolved.get("status") or "")
            if status != "current":
                resolution.dropped_non_current[pid] = status
                continue
            space = spaces_by_id.get(str(resolved.get("spaceId")))
            key = space["key"] if space else ""
            version = resolved.get("version") or {}
            edited_at = _parse_timestamp(version.get("createdAt"))
            resolution.pages[pid] = DocumentSourceMeta(doc_id=pid,
                title=str(resolved.get("title") or ""),
                collection_key=key,
                parent_id=(str(resolved["parentId"]) if resolved.get("parentId") else None),
                position=resolved.get("position"),
                version=str(version.get("number", 0)),
                edited_at=edited_at,
                url_path=f"/wiki/spaces/{key}/pages/{pid}",
            )
            resolution.versions[pid] = int(version.get("number", 0))
            resolution.raw_pages[pid] = resolved
        if resolution.dropped_non_current:
            logger.warning("%s: dropped %d non-current page(s) from the resolved set (D13): %s",
                self.repo_url,
                len(resolution.dropped_non_current),
                ", ".join(f"{pid} ({status})"
                    for pid, status in sorted(resolution.dropped_non_current.items())
                ),
            )

        for key in sorted({meta.collection_key for meta in resolution.pages.values()}):
            space = spaces_by_key.get(key)
            if space is None:
                continue
            detail = self._collection_detail(str(space["id"]))
            description = (((detail.get("description") or {}).get("plain") or {}).get("value") or ""
            )
            resolution.collections[key] = CollectionSourceMeta(key=key,
                title=str(detail.get("name") or key),
                description=description,
                homepage_id=(str(detail["homepageId"]) if detail.get("homepageId") else None),
            )
            resolution.raw_collections[key] = detail

        resolution.digest = self._digest(resolution.pages, resolution.collections,
            resolution.versions,
        )
        self._resolution = resolution
        return resolution

    def _expand(self, selector: Selector, spaces_by_key: Dict[str, Dict[str, Any]],
        page_objects: Dict[str, Dict[str, Any]],
    ) -> Set[str]:
        """One selector to page ids. `space:` also fills the metadata cache."""
        if selector.op == "space":
            space = spaces_by_key.get(selector.value)
            if space is None:
                logger.warning("Confluence space %r does not exist on %s; selector matches nothing",
                    selector.value, self.repo_url,
                )
                return set()
            ids: Set[str] = set()
            # Flat over the whole space and already carrying parentId/position/
            # version, so the bulk-metadata step is free for this shape and must
            # not be repeated.
            for page in self._paginated(f"/wiki/api/v2/spaces/{space['id']}/pages",
                {"limit": self.PAGE_PAGE_SIZE, "status": "current"},
            ):
                pid = str(page["id"])
                ids.add(pid)
                page_objects.setdefault(pid, page)
            return ids
        if selector.op == "page":
            return {selector.value}
        if selector.op == "tree":
            # No `status` parameter: the endpoint accepts one and ignores it
            # (measured), so passing it would read as a guarantee it does not
            # give. The D13 drop in `_resolve` is what excludes what this names.
            ids = {selector.value}
            for page in self._paginated(f"/wiki/api/v2/pages/{selector.value}/descendants",
                {"limit": 100},
            ):
                if selector.depth is not None and int(page.get("depth", 1)) > selector.depth:
                    continue
                ids.add(str(page["id"]))
            return ids
        # label: CQL - and no status clause, because CQL has no `status` field.
        cql = f'label="{selector.value}" and type=page'
        if selector.scope:
            cql += f' and space="{selector.scope}"'
        return {
            str((item.get("content") or {}).get("id"))
            for item in self._paginated("/wiki/rest/api/search",
                {"cql": cql, "limit": 100},
            )
            if (item.get("content") or {}).get("id") is not None
        }

    def _collection_detail(self, space_id: str) -> Dict[str, Any]:
        response = self._http().get(f"/wiki/api/v2/spaces/{space_id}",
            params={"description-format": "plain"},
        )
        response.raise_for_status()
        return dict(response.json())

    def _labels(self, page_ids: Sequence[str], keys: Sequence[str]
    ) -> Dict[str, List[str]]:
        """Labels for every resolved page, `[]` for an unlabelled one (O4).

        Bulk per collection - one paginated CQL pass per Confluence space, so a
        300-page space costs 3 calls rather than 300 - with the per-page endpoint
        as the fallback for pages reached by `page:`/`tree:` selectors outside
        any selected space. Those selectors are explicit and small by nature.
        """
        wanted = set(page_ids)
        labels: Dict[str, List[str]] = {}
        for key in keys:
            cql = f'type=page and space="{key}"'
            for item in self._paginated("/wiki/rest/api/search",
                {"cql": cql, "expand": "metadata.labels,version", "limit": 100},
            ):
                content = item.get("content") or {}
                pid = str(content.get("id"))
                if pid not in wanted:
                    continue
                results = (((content.get("metadata") or {}).get("labels") or {}).get("results") or []
                )
                labels[pid] = [str(label["name"]) for label in results]
        for pid in sorted(wanted - set(labels)):
            labels[pid] = [
                str(label["name"])
                for label in self._paginated(f"/wiki/api/v2/pages/{pid}/labels", {"limit": 100})
            ]
        return labels

    def _body(self, page_id: str) -> Dict[str, Any]:
        response = self._http().get(f"/wiki/api/v2/pages/{page_id}",
            params={"body-format": "atlas_doc_format"},
        )
        response.raise_for_status()
        return dict(response.json())

    def _digest(self, pages: Mapping[str, DocumentSourceMeta],
        collections: Mapping[str, CollectionSourceMeta],
        versions: Mapping[str, int],
    ) -> str:
        """The `commit_sha` analogue: a content digest over the resolved set.

        Chosen over max-`lastmodified` because it also moves on **deletion**,
        which is the whole reason for it: a page dropped from the set must not
        read as "nothing changed" while its components and vectors stand. The
        collection lines exist because Confluence exposes no version for a space
        description while that description is the collection node's docstring -
        without them a changed description would be invisible to
        skip-if-unchanged. `version.createdAt` is deliberately NOT an input: it
        moves with `version.number`, and adding it would make the digest
        sensitive to a clock. v2 adds the raw parent and position: a reparent
        or reorder must move the digest, or `contains` and the descendants'
        breadcrumbs go stale under --incremental.
        """
        lines = [self.DIGEST_SCHEME]
        for key in sorted(collections):
            lines.append(f"collection {key} {_description_sha(collections[key].description)}"
            )
        for pid in sorted(pages):  # sorted as strings, the sort source.json uses
            meta = pages[pid]
            parent = meta.parent_id or "-"
            position = "-" if meta.position is None else str(meta.position)
            lines.append(f"page {pid} {versions[pid]} {parent} {position}")
        blob = "\n".join(lines) + "\n"
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _description_sha(description: str) -> str:
    """First 16 hex chars of the description's sha256 - the digest's input."""
    return hashlib.sha256(description.encode("utf-8")).hexdigest()[:16]


def _parse_timestamp(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None
