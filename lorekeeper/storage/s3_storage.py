"""
S3 storage layer for Option B (JSON-in-S3).
Manages the keyspace: spaces/<space_id>/knowledge_base.json,
spaces/<space_id>/cross_repo_edges.json, hyperspaces/<id>.json, etc.

Every per-space object is owned by exactly one writer - the space itself - so
concurrent ingests of different spaces touch disjoint keys and need no locking.
Serializing two ingests of the *same* space is the trigger tier's job - a queue
ordered by ``space_id``. This module deliberately holds no lock.

The one shared object is ``hyperspaces/<id>.json``: every member's ingest may
mutate its membership, so it is written conditionally (``IfMatch`` on the ETag the
writer read) and a writer that lost the race gets ``HyperspaceConflict`` rather
than silently erasing the winner's update.
"""

import json
import logging
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator, Optional, List, Dict, Tuple
from datetime import datetime
import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from lorekeeper.models.schema import (KnowledgeBase,
    CrossRepoEdges,
    DocumentPage,
    Hyperspace,
    HyperspaceDocConfig,
    HyperspaceLinkConfig,
    InboundEdges,
    IngestionStatus,
    ReverseIndex,
    SpaceConfiguration,
    SpaceDeclarations,
    SpaceEnvContracts,
    SpaceOverview,
)
from lorekeeper.models.schema import DatabaseUse

logger = logging.getLogger(__name__)

#: Bytes of ``knowledge_base.json`` a declaration read fetches. The declared
#: identities serialize ahead of ``components``, so this prefix holds them.
DECLARATION_PREFIX_BYTES = 4096

#: Connection pool size, and so the reads one instance can truly run at once.
#: Kept at botocore's own default: a serial caller loses nothing by it, and a
#: concurrent one (the admin UI's corpus-wide views) raises it explicitly.
DEFAULT_MAX_CONCURRENT_READS = 10

#: Byte budget of the cross-request object cache. Zero disables it.
DEFAULT_CACHE_BYTES = 256 * 1024 * 1024

#: The per-request validation scope: ``prefix -> {key: etag}`` for every prefix a
#: request has listed. Set by `S3Storage.request_scope`; ``None`` outside one, and
#: then every read is a plain GET. A ContextVar so concurrent requests - on one
#: event loop or on worker threads - never see each other's listings.
_READ_SCOPE: ContextVar[Optional[Dict[str, Dict[str, Optional[str]]]]] = ContextVar(
    "lorekeeper_read_scope", default=None
)


class ObjectCache:
    """
    Bounded LRU of object bodies, keyed by S3 key and validated by ETag.

    Correctness never depends on a hit: a body is served only when the caller
    presents the ETag the bucket currently reports for that key, so a stale entry
    is a miss, not an answer. What the cache saves is the round trip and the
    transfer - in one blast-radius question 350 of 418 GETs re-fetched an object
    read seconds earlier (the KB 17 times, the edge shard 21 times).

    Bounded in bytes (oldest-used out first); a body larger than the whole budget
    is not kept. Thread-safe: one lock around the map, held for dict operations
    only, never across I/O.
    """

    def __init__(self, max_bytes: int):
        self.max_bytes = max_bytes
        self._items: "OrderedDict[str, Tuple[str, bytes]]" = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str, etag: str) -> Optional[bytes]:
        """The cached body for ``key`` if it was stored under exactly ``etag``."""
        with self._lock:
            item = self._items.get(key)
            if item is None or item[0] != etag:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return item[1]

    def put(self, key: str, etag: str, body: bytes) -> None:
        if len(body) > self.max_bytes:
            return
        with self._lock:
            previous = self._items.pop(key, None)
            if previous is not None:
                self._bytes -= len(previous[1])
            self._items[key] = (etag, body)
            self._bytes += len(body)
            while self._bytes > self.max_bytes and self._items:
                _, (_, evicted) = self._items.popitem(last=False)
                self._bytes -= len(evicted)

    def invalidate(self, key: str) -> None:
        with self._lock:
            previous = self._items.pop(key, None)
            if previous is not None:
                self._bytes -= len(previous[1])

    def invalidate_prefix(self, prefix: str) -> None:
        with self._lock:
            for key in [k for k in self._items if k.startswith(prefix)]:
                self._bytes -= len(self._items.pop(key)[1])

    def __len__(self) -> int:
        return len(self._items)

    @property
    def bytes(self) -> int:
        return self._bytes



def declarations_from_prefix(space_id: str, prefix: str) -> Optional[SpaceDeclarations]:
    """Parse the declared identities out of a truncated ``knowledge_base.json``.

    Reaching the ``components`` key is the only proof that every field ahead of it
    arrived whole; None means the caller must fall back to a full read.
    """
    cut = prefix.find('"components"')
    if cut < 0:
        return None
    try:
        declared = json.loads(prefix[:cut].rstrip().rstrip(",") + "}")
    except json.JSONDecodeError:
        return None
    # `or "code"` / `or []` rather than a bare `.get` default: a `null` written
    # by some other tool reads as the default instead of failing validation.
    return SpaceDeclarations(space_id=space_id,
        service_name=declared.get("service_name"),
        # Declared beside `service_name`, so equally whole in the prefix.
        service_name_placeholder=declared.get("service_name_placeholder"),
        package_namespaces=declared.get("package_namespaces") or [],
        kind=declared.get("kind") or "code",
        owners=declared.get("owners") or [],
        # Both sit ahead of `components` in the object, so a prefix that
        # reached `components` has them whole.
        repo_url=declared.get("repo_url"),
        state_keys=declared.get("state_keys") or [],
        topics=declared.get("topics") or [],
        gateways=declared.get("gateways") or [],
        hostnames=declared.get("hostnames") or [],
        provisions=declared.get("provisions") or [],
        # Declared beside `provisions`, ahead of `components`, so whole
        # in any prefix that reached it; a store written before U9 reads as none.
        databases=[DatabaseUse.model_validate(use) for use in declared.get("databases") or []],
        # Ahead of `components` like `provisions`; absent on an older object.
        databases_provisioned=declared.get("databases_provisioned") or [],
        # Ahead of `components` too.
        namespaces=declared.get("namespaces") or [],
    )


class MissingResource(RuntimeError):
    """A bucket or index the config names is absent; only `lorekeeper init` creates one."""


class HyperspaceConflict(Exception):
    """The hyperspace record changed since the writer read it; re-read and retry."""


class MalformedLinkConfig(Exception):
    """A stored ``link_config.json`` does not parse; raised by strict reads only.

    The link pass reads leniently - the table is optional, so a broken one reads as
    absent. The ``link-config`` commands read strictly, so a broken table is reported
    to the operator rather than silently replaced by a write. Carries the key and the
    error class, never the content: a hand-edited table may hold a refused value.
    """

    def __init__(self, key: str, error: str) -> None:
        super().__init__(f"{key} is malformed ({error})")
        self.key = key
        self.error = error


def reverse_index_key(space_id: str) -> str:
    """`spaces/<space_id>/reverse_index.json`."""
    return f"spaces/{space_id}/reverse_index.json"


def configuration_key(space_id: str) -> str:
    """`spaces/<space_id>/configuration.json`."""
    return f"spaces/{space_id}/configuration.json"


def env_contracts_key(space_id: str) -> str:
    """`spaces/<space_id>/env_contracts.json`."""
    return f"spaces/{space_id}/env_contracts.json"


def inbound_key(callee_space: str, caller_space: str) -> str:
    """`inbound/<callee_space>/from_<caller_space>.json`."""
    return f"inbound/{callee_space}/from_{caller_space}.json"


def caller_space_of_inbound_key(key: str) -> Optional[str]:
    """Recover `<caller_space>` from an inbound fragment key, or None."""
    name = key.rsplit("/", 1)[-1]
    if not name.startswith("from_") or not name.endswith(".json"):
        return None
    return name[len("from_"):-len(".json")] or None


class S3Storage:
    """S3 storage interface for knowledge bases."""

    def __init__(self, bucket_name: str, region: str = "us-east-1", profile: Optional[str] = None,
        max_concurrent_reads: int = DEFAULT_MAX_CONCURRENT_READS,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
        list_reuse_seconds: float = 0.0,
    ):
        """
        Initialize S3 storage.

        Args:
            bucket_name: S3 bucket for knowledge base storage
            region: AWS region
            profile: Named AWS profile; None uses the default credential chain
            max_concurrent_reads: Reads a caller may have in flight. Sizes the
                connection pool; botocore's default of 10 otherwise silently
                serializes anything above it.
            cache_bytes: Budget of the ETag-validated object cache;
                0 disables it. Only reads made inside `request_scope` consult
                it, so ingest and CLI paths are unaffected either way.
            list_reuse_seconds: How long a prefix listing taken by one request
                may validate the next request's reads. 0 - the default
                here - re-lists every request. Bounded staleness: a space
                rewritten inside the window is seen at most that many seconds
                late, which is within the window an ingest's own non-atomic
                writes already open. The MCP server sets it from
                LOREKEEPER_KB_LIST_REUSE_SECONDS; a batch of tool calls from
                one agent turn otherwise re-lists the same prefixes dozens of
                times inside a few seconds.
        """
        self._cache: Optional[ObjectCache] = ObjectCache(cache_bytes) if cache_bytes > 0 else None
        self.list_reuse_seconds = max(0.0, float(list_reuse_seconds))
        self._recent_listings: Dict[str, Tuple[float, Dict[str, Optional[str]]]] = {}
        self._listings_lock = threading.Lock()
        self.bucket_name = bucket_name
        self.region = region
        #: Reads this store can serve at once - what a reader may fan out to.
        self.max_concurrent_reads = max(1, max_concurrent_reads)
        # Sized from the caller's concurrency for the same reason EmbeddingGenerator
        # does it: a reader fanning out past the pool blocks on a connection rather
        # than on S3, so the parallelism is real only if the pool allows it.
        cfg = BotoConfig(max_pool_connections=max(10, max_concurrent_reads))
        # Only a named profile builds a Session; without one the default client
        # keeps the default credential chain (and the injection seam) unchanged.
        self.s3_client = (boto3.Session(profile_name=profile).client('s3', region_name=region, config=cfg)
            if profile else boto3.client('s3', region_name=region, config=cfg)
        )

    # --- validated reads -------------------------------------------------------
    # Every reader goes through `_read_object` but two: `read_declarations` makes a
    # Range GET of the KB head when nothing cached answers (the cache keeps whole
    # bodies), and `read_hyperspace_versioned` needs the response ETag for a
    # conditional write. Outside a `request_scope` `_read_object` is the GET it
    # always was. Inside one, the first read under a prefix LISTs that prefix
    # once (one round trip, ETags included) and from then on every object
    # under it is served from the cache when its ETag matches the listing, fetched
    # when it does not, and answered "absent" without a GET when the listing has
    # no such key. The listing is what makes a hit safe: S3 listings are strongly
    # consistent, so the ETag it reports is the object's current version.

    @contextmanager
    def request_scope(self) -> Iterator[None]:
        """
        Bound one request's validation: listings taken inside are reused inside.

        A tool call opens one, so the ~10 objects a trace re-reads cost one LIST
        per space touched instead of a GET each. Nested scopes share the outer
        one. Nothing here survives the block: the next request re-validates.
        """
        if _READ_SCOPE.get() is not None:
            yield
            return
        token = _READ_SCOPE.set({})
        try:
            yield
        finally:
            _READ_SCOPE.reset(token)

    @property
    def cache(self) -> Optional[ObjectCache]:
        """The object cache, for inspection; None when disabled."""
        return self._cache

    @staticmethod
    def _prefix_of(key: str) -> str:
        return key.rsplit('/', 1)[0] + '/'

    def _listed_etags(self, prefix: str) -> Optional[Dict[str, Optional[str]]]:
        """``{key: etag}`` under ``prefix`` (one level), or None outside a scope."""
        scope = _READ_SCOPE.get()
        if scope is None or self._cache is None:
            return None
        etags = scope.get(prefix)
        if etags is not None:
            return etags
        etags = self._recent_listing(prefix)
        if etags is None:
            etags = {}
            paginator = self.s3_client.get_paginator('list_objects_v2')
            for page in paginator.paginate(Bucket=self.bucket_name, Prefix=prefix, Delimiter='/'):
                for obj in page.get('Contents', []):
                    etags[obj['Key']] = obj.get('ETag')
            if self.list_reuse_seconds > 0:
                with self._listings_lock:
                    self._recent_listings[prefix] = (time.monotonic(), etags)
        scope[prefix] = etags
        return etags

    def _recent_listing(self, prefix: str) -> Optional[Dict[str, Optional[str]]]:
        """A listing of ``prefix`` younger than the reuse window, if any."""
        if self.list_reuse_seconds <= 0:
            return None
        with self._listings_lock:
            entry = self._recent_listings.get(prefix)
            if entry is None:
                return None
            taken, etags = entry
            if time.monotonic() - taken >= self.list_reuse_seconds:
                del self._recent_listings[prefix]
                return None
            return etags

    def _read_object(self, key: str) -> Optional[bytes]:
        """
        One object's body, or None when the bucket has no such key.

        Any `ClientError` other than `NoSuchKey` is raised: an `AccessDenied` or a
        throttle reported as "absent" would make an unreadable store look empty.
        """
        etags = self._listed_etags(self._prefix_of(key))
        if etags is not None:
            if key not in etags:
                return None
            etag = etags[key]
            if etag is not None:
                cached = self._cache.get(key, etag)  # type: ignore[union-attr]
                if cached is not None:
                    return cached
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                return None
            raise
        body = response['Body'].read()
        etag = response.get('ETag')
        if self._cache is not None and etag is not None:
            self._cache.put(key, etag, body)
        return body

    def _forget(self, key: str) -> None:
        """A write or delete makes the cached body and the listing stale."""
        if self._cache is not None:
            self._cache.invalidate(key)
        prefix = self._prefix_of(key)
        with self._listings_lock:
            self._recent_listings.pop(prefix, None)
        scope = _READ_SCOPE.get()
        if scope:
            scope.pop(prefix, None)

    def _put_object(self, **kwargs: Any) -> Any:
        response = self.s3_client.put_object(**kwargs)
        self._forget(kwargs["Key"])
        return response

    def _delete_object(self, **kwargs: Any) -> Any:
        response = self.s3_client.delete_object(**kwargs)
        self._forget(kwargs["Key"])
        return response

    def write_knowledge_base(self, kb: KnowledgeBase) -> str:
        """
        Write knowledge base to S3.

        Args:
            kb: KnowledgeBase to store

        Returns:
            S3 key where KB was stored
        """
        key = f"spaces/{kb.space_id}/knowledge_base.json"

        # Serialize to JSON
        kb_json = kb.model_dump_json(indent=2, exclude_none=True)

        # Upload to S3
        self._put_object(Bucket=self.bucket_name,
            Key=key,
            Body=kb_json.encode('utf-8'),
            ContentType='application/json',
            Metadata={
                'space_id': kb.space_id,
                'commit_sha': kb.commit_sha,
                'created_at': kb.created_at.isoformat()
            }
        )

        logger.info(f"Wrote KB to s3://{self.bucket_name}/{key}")
        return key

    def read_knowledge_base(self, space_id: str) -> Optional[KnowledgeBase]:
        """
        Read knowledge base from S3.

        Args:
            space_id: Space ID to load

        Returns:
            KnowledgeBase or None if not found
        """
        key = f"spaces/{space_id}/knowledge_base.json"
        body = self._read_object(key)
        if body is None:
            logger.warning(f"KB not found: {key}")
            return None
        kb = KnowledgeBase.model_validate_json(body.decode('utf-8'))
        logger.info(f"Loaded KB from s3://{self.bucket_name}/{key}")
        return kb

    def read_declarations(self, space_id: str) -> Optional[SpaceDeclarations]:
        """A space's declared identities, without paying for its components.

        Discovery reads one of these per hyperspace member, so it fetches only the
        prefix the declarations live in - and falls back to the whole object when
        that prefix does not reach them. Inside a request scope a cached, still-
        current knowledge base answers without any GET at all.
        """
        key = f"spaces/{space_id}/knowledge_base.json"

        etags = self._listed_etags(self._prefix_of(key))
        if etags is not None:
            if key not in etags:
                logger.warning(f"KB not found: {key}")
                return None
            etag = etags[key]
            cached = self._cache.get(key, etag) if etag is not None else None  # type: ignore[union-attr]
            if cached is not None:
                declared = declarations_from_prefix(space_id, cached[:DECLARATION_PREFIX_BYTES].decode('utf-8', 'ignore'))
                if declared is not None:
                    return declared
                return SpaceDeclarations.of(KnowledgeBase.model_validate_json(cached.decode('utf-8')))

        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name,
                Key=key,
                Range=f"bytes=0-{DECLARATION_PREFIX_BYTES - 1}",
            )
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                logger.warning(f"KB not found: {key}")
                return None
            raise

        prefix = response['Body'].read().decode('utf-8', 'ignore')
        declared = declarations_from_prefix(space_id, prefix)
        if declared is not None:
            return declared
        kb = self.read_knowledge_base(space_id)
        return None if kb is None else SpaceDeclarations.of(kb)

    def write_reverse_index(self, index: ReverseIndex) -> str:
        """
        Write a space's intra-space reverse index to S3.

        Kept as its own object next to `knowledge_base.json` so a forward-only
        query never pays to parse it.

        Returns:
            S3 key where the index was stored
        """
        key = reverse_index_key(index.space_id)

        self._put_object(Bucket=self.bucket_name,
            Key=key,
            Body=index.model_dump_json(indent=2).encode('utf-8'),
            ContentType='application/json',
            Metadata={
                'space_id': index.space_id,
                'callees': str(len(index.callers)),
            }
        )
        logger.info(f"Wrote reverse index to s3://{self.bucket_name}/{key}")
        return key

    def read_reverse_index(self, space_id: str) -> Optional[ReverseIndex]:
        """
        Read a space's intra-space reverse index from S3.

        Returns:
            ReverseIndex, or None when the space was ingested before this object
            existed (the caller then derives intra-space callers from the loaded
            call graph, which is complete for that scope).
        """
        body = self._read_object(reverse_index_key(space_id))
        if body is None:
            logger.debug(f"No reverse index for {space_id}")
            return None
        return ReverseIndex.model_validate_json(body.decode('utf-8'))

    def write_configuration(self, configuration: SpaceConfiguration) -> str:
        """
        Write a space's configuration rows to S3.

        Its own object, never a field of `knowledge_base.json`: the rows would
        grow every KB, and the declaration read ranges over the KB's head. Under
        the space's prefix, so `delete_space_objects` removes it with the rest.
        Written `exclude_none` - a denied row has no value fields to write.

        Returns:
            S3 key where the configuration was stored
        """
        key = configuration_key(configuration.space_id)
        self._put_object(
            Bucket=self.bucket_name,
            Key=key,
            Body=configuration.model_dump_json(indent=2, exclude_none=True).encode("utf-8"),
            ContentType="application/json",
            Metadata={
                "space_id": configuration.space_id,
                "commit_sha": configuration.commit_sha,
                "rows": str(len(configuration.rows)),
                "secrets_denied": str(len(configuration.secrets_denied)),
            },
        )
        logger.info(f"Wrote configuration to s3://{self.bucket_name}/{key}")
        return key

    def read_configuration(self, space_id: str) -> SpaceConfiguration | None:
        """
        Read a space's configuration rows from S3.

        Returns:
            SpaceConfiguration, or None when the space has none - ingested before
            the object existed, or a document space, which has no configuration.
        """
        key = configuration_key(space_id)
        body = self._read_object(key)
        if body is None:
            logger.debug(f"No configuration for {space_id}")
            return None
        return SpaceConfiguration.model_validate_json(body.decode("utf-8"))

    def write_env_contracts(self, contracts: SpaceEnvContracts) -> str:
        """
        Write a space's environment contracts to S3.

        Its own object beside `configuration.json`, for the same reason: never a
        field of `knowledge_base.json`, whose head the declaration read ranges over.
        Under the space's prefix, so `delete_space_objects` removes it with the rest.
        Written `exclude_none` - a denied row has no value fields to write.

        Returns:
            S3 key where the contracts were stored
        """
        key = env_contracts_key(contracts.space_id)
        self._put_object(
            Bucket=self.bucket_name,
            Key=key,
            Body=contracts.model_dump_json(indent=2, exclude_none=True).encode("utf-8"),
            ContentType="application/json",
            Metadata={
                "space_id": contracts.space_id,
                "commit_sha": contracts.commit_sha,
                "rows": str(len(contracts.rows)),
                "denied": str(sum(1 for row in contracts.rows if row.denied)),
                "unresolved_chains": str(contracts.unresolved_chains),
            },
        )
        logger.info(f"Wrote environment contracts to s3://{self.bucket_name}/{key}")
        return key

    def read_env_contracts(self, space_id: str) -> SpaceEnvContracts | None:
        """
        Read a space's environment contracts from S3.

        Returns:
            SpaceEnvContracts, or None when the space has none - ingested before the
            object existed, or a document space, which hands no workload anything.
        """
        key = env_contracts_key(space_id)
        body = self._read_object(key)
        if body is None:
            logger.debug(f"No environment contracts for {space_id}")
            return None
        return SpaceEnvContracts.model_validate_json(body.decode("utf-8"))

    def write_inbound_edges(self, fragment: InboundEdges) -> str:
        """
        Write one cross-space inbound fragment to S3.

        The caller space is the only writer of `from_<caller_space>.json`, so
        concurrent ingests of different spaces write disjoint objects and need no
        locking or conditional write.

        Returns:
            S3 key where the fragment was stored
        """
        key = inbound_key(fragment.callee_space, fragment.caller_space)

        self._put_object(Bucket=self.bucket_name,
            Key=key,
            Body=fragment.model_dump_json(indent=2).encode('utf-8'),
            ContentType='application/json',
            Metadata={
                'callee_space': fragment.callee_space,
                'caller_space': fragment.caller_space,
                'edges': str(len(fragment.edges)),
            }
        )
        logger.debug(f"Wrote inbound fragment to s3://{self.bucket_name}/{key}")
        return key

    def read_inbound_edges(self, callee_space: str, caller_space: str
    ) -> Optional[InboundEdges]:
        """Read one inbound fragment, or None if that pair has none."""
        body = self._read_object(inbound_key(callee_space, caller_space))
        if body is None:
            return None
        return InboundEdges.model_validate_json(body.decode('utf-8'))

    def list_inbound_callers(self, callee_space: str) -> List[str]:
        """
        List the spaces that call into `callee_space`.

        This is the `LIST inbound/<callee_space>/` read: it yields exactly
        the handful of spaces holding cross-space callers, so a reverse query reads
        K fragments rather than N knowledge bases. Inside a request scope the same
        listing also validates the fragments read next, so they cost no LIST of
        their own.
        """
        prefix = f"inbound/{callee_space}/"
        etags = self._listed_etags(prefix)
        if etags is not None:
            keys = etags.keys()
        else:
            paginator = self.s3_client.get_paginator('list_objects_v2')
            pages = paginator.paginate(Bucket=self.bucket_name, Prefix=prefix)
            keys = [obj['Key'] for page in pages for obj in page.get('Contents', [])]

        callers: List[str] = []
        for key in keys:
            caller = caller_space_of_inbound_key(key)
            if caller:
                callers.append(caller)
        return sorted(callers)

    def list_inbound_fragments(self) -> List[Tuple[str, str]]:
        """
        Every inbound fragment in the bucket as `(callee_space, caller_space)`.

        Used by the writer to retract fragments it no longer justifies: only the
        caller space writes `from_<caller_space>.json`, so it is also the only
        thing that can say the edge is gone.
        """
        paginator = self.s3_client.get_paginator('list_objects_v2')
        pages = paginator.paginate(Bucket=self.bucket_name, Prefix="inbound/")

        fragments: List[Tuple[str, str]] = []
        for page in pages:
            for obj in page.get('Contents', []):
                parts = obj['Key'].split('/')
                caller = caller_space_of_inbound_key(obj['Key'])
                if len(parts) == 3 and caller:
                    fragments.append((parts[1], caller))
        return sorted(fragments)

    def delete_inbound_edges(self, callee_space: str, caller_space: str) -> None:
        """
        Remove one inbound fragment.

        Used for retraction: when a space stops calling into another, its own
        previous fragment is what says the edge existed, so the writer clears it.
        """
        self._delete_object(Bucket=self.bucket_name,
            Key=inbound_key(callee_space, caller_space)
        )

    def write_overview(self, overview: SpaceOverview) -> str:
        """
        Write a space's prose overview to S3 (required per space).

        Persisted as markdown, provenance carried in the file's front matter so
        the stamp cannot be separated from the prose. The same values are mirrored
        into S3 object metadata so `HeadObject` can answer "which commit is this
        prose from?" without a GET.

        Args:
            overview: SpaceOverview to store

        Returns:
            S3 key where the overview was stored
        """
        key = f"spaces/{overview.space_id}/overview.md"

        self._put_object(Bucket=self.bucket_name,
            Key=key,
            Body=overview.to_markdown().encode('utf-8'),
            ContentType='text/markdown; charset=utf-8',
            Metadata={
                'space_id': overview.space_id,
                'source': overview.provenance.source,
                'commit_sha': overview.provenance.commit_sha,
                'generated_at': overview.provenance.generated_at.isoformat()
            }
        )

        logger.info(f"Wrote overview to s3://{self.bucket_name}/{key}")
        return key

    def read_overview(self, space_id: str) -> Optional[SpaceOverview]:
        """
        Read a space's prose overview from S3.

        Args:
            space_id: Space ID to load

        Returns:
            SpaceOverview or None if not found
        """
        key = f"spaces/{space_id}/overview.md"
        body = self._read_object(key)
        if body is None:
            logger.warning(f"Overview not found: {key}")
            return None
        return SpaceOverview.from_markdown(body.decode('utf-8'), space_id=space_id)

    # --- doc-space objects -----------------------------------------------
    # `source.json` is a doc space's manifest of record; `documents/<id>.md`
    # its bodies. `delete_document` + `list_document_keys` are what retract a
    # page's body when it leaves the set - `get_document` reads the object
    # directly, so a KB tombstone alone would keep serving a deleted page
    # forever. `delete_space_objects` already covers both for delete-space,
    # since it removes everything under `spaces/<space_id>/`.

    def write_source(self, space_id: str, source: Dict[str, Any]) -> str:
        """Write a doc space's `source.json` (site, selectors, resolved map...)."""
        key = f"spaces/{space_id}/source.json"
        self._put_object(Bucket=self.bucket_name,
            Key=key,
            Body=json.dumps(source, indent=2).encode('utf-8'),
            ContentType='application/json',
        )
        logger.info(f"Wrote source manifest to s3://{self.bucket_name}/{key}")
        return key

    def read_source(self, space_id: str) -> Optional[Dict[str, Any]]:
        key = f"spaces/{space_id}/source.json"
        body = self._read_object(key)
        if body is None:
            return None
        try:
            return dict(json.loads(body.decode('utf-8')))
        except ValueError:
            # An unreadable manifest is "no diffable base", not a crash: the
            # caller promotes to a full build.
            logger.warning(f"Unreadable source manifest at {key}")
            return None

    def write_document(self, page: DocumentPage) -> str:
        key = f"spaces/{page.space_id}/documents/{page.page_id}.md"
        self._put_object(Bucket=self.bucket_name,
            Key=key,
            Body=page.to_markdown().encode('utf-8'),
            ContentType='text/markdown; charset=utf-8',
            Metadata={
                'space_id': page.space_id,
                'page_id': page.page_id,
                'commit_sha': page.commit_sha,
            },
        )
        return key

    def read_document(self, space_id: str, page_id: str) -> Optional[DocumentPage]:
        body = self._read_object(f"spaces/{space_id}/documents/{page_id}.md")
        if body is None:
            return None
        return DocumentPage.from_markdown(body.decode('utf-8'), space_id=space_id, page_id=page_id)

    def list_document_keys(self, space_id: str) -> List[str]:
        """Page ids with a stored body - what a full run reconciles against."""
        prefix = f"spaces/{space_id}/documents/"
        paginator = self.s3_client.get_paginator('list_objects_v2')
        page_ids: List[str] = []
        for page in paginator.paginate(Bucket=self.bucket_name, Prefix=prefix):
            for obj in page.get('Contents', []):
                name = obj['Key'].rsplit('/', 1)[-1]
                if name.endswith('.md'):
                    page_ids.append(name[:-len('.md')])
        return sorted(page_ids)

    def delete_document(self, space_id: str, page_id: str) -> None:
        key = f"spaces/{space_id}/documents/{page_id}.md"
        self._delete_object(Bucket=self.bucket_name, Key=key)
        logger.info(f"Deleted document s3://{self.bucket_name}/{key}")

    def write_doc_config(self, config: HyperspaceDocConfig) -> str:
        """Operator-authored, single-writer: never touched by an ingest."""
        key = f"hyperspaces/{config.hyperspace_id}/doc_config.json"
        self._put_object(Bucket=self.bucket_name,
            Key=key,
            Body=config.model_dump_json(indent=2).encode('utf-8'),
            ContentType='application/json',
        )
        return key

    def read_doc_config(self, hyperspace_id: str) -> Optional[HyperspaceDocConfig]:
        body = self._read_object(f"hyperspaces/{hyperspace_id}/doc_config.json")
        if body is None:
            return None
        return HyperspaceDocConfig.model_validate_json(body.decode('utf-8'))

    def write_link_config(self, config: HyperspaceLinkConfig) -> str:
        """Operator-authored, single-writer: never touched by an ingest."""
        key = f"hyperspaces/{config.hyperspace_id}/link_config.json"
        self._put_object(Bucket=self.bucket_name,
            Key=key,
            Body=config.model_dump_json(indent=2).encode('utf-8'),
            ContentType='application/json',
        )
        return key

    def read_link_config(self, hyperspace_id: str, *, strict: bool = False
    ) -> HyperspaceLinkConfig | None:
        """The operator alias table, or None when absent.

        A malformed object: lenient (the link pass) reads it as absent with a
        WARNING; ``strict`` (the link-config commands) raises MalformedLinkConfig.
        A read failure (``ClientError``) is raised either way - it is not a
        ValueError, so the parse guard cannot swallow it.
        """
        key = f"hyperspaces/{hyperspace_id}/link_config.json"
        body = self._read_object(key)
        if body is None:
            return None
        try:
            return HyperspaceLinkConfig.model_validate_json(body.decode('utf-8'))
        except ValueError as e:  # pydantic's ValidationError, a JSON or decode error
            if strict:
                raise MalformedLinkConfig(key, type(e).__name__) from None
            # The table is optional, so a broken one must never stop a link pass:
            # it reads as absent - the alias rung is skipped - and says so.
            # Only the error class: pydantic echoes input values, and a hand-edited
            # table may hold what set-host would have refused.
            logger.warning(f"Ignoring malformed link config {key} ({type(e).__name__})")
            return None

    def write_alias_proposals(self, hyperspace_id: str, proposals: Dict[str, Any]) -> str:
        """Rung 4's review queue: proposals, never edges.

        A plain dict rather than a model: it is a hyperspace-level operator
        artifact whose shape belongs to whichever proposer wrote it, and it is
        read only to avoid re-proposing a name someone already ruled on. Nothing
        on the query path reads it, and accepting an entry means editing the doc
        config's alias map by hand - so this is never applied automatically.
        """
        key = f"hyperspaces/{hyperspace_id}/alias_proposals.json"
        self._put_object(Bucket=self.bucket_name,
            Key=key,
            Body=json.dumps(proposals, indent=2, sort_keys=True).encode('utf-8'),
            ContentType='application/json',
        )
        return key

    def read_alias_proposals(self, hyperspace_id: str) -> Optional[Dict[str, Any]]:
        body = self._read_object(f"hyperspaces/{hyperspace_id}/alias_proposals.json")
        if body is None:
            return None
        loaded = json.loads(body.decode('utf-8'))
        return loaded if isinstance(loaded, dict) else None

    def write_cross_repo_edges(self, edges: CrossRepoEdges) -> str:
        """
        Write one space's cross-repo edge shard to S3.

        The shard lives under the owning space's prefix
        (``spaces/<space_id>/cross_repo_edges.json``) and holds the edges that
        *originate* in that space, so the space is its only writer. That is what
        makes the single-writer invariant hold without locking: two
        concurrent ingests of different spaces touch disjoint objects, where
        against the old bucket-root object they raced and the slower PUT silently
        dropped the other's edges.

        It is a full replacement, not a merge: last-write-wins can
        only retract a call the space no longer makes if each run publishes the
        space's complete current outbound view.

        Args:
            edges: CrossRepoEdges to store. ``edges.space_id`` must be set - a
                document with no owner has no key.

        Returns:
            S3 key where the shard was stored

        Raises:
            ValueError: if ``edges.space_id`` is unset.
        """
        if not edges.space_id:
            raise ValueError("cross-repo edges must name their owning space before they can be "
                "persisted: the shard key is spaces/<space_id>/cross_repo_edges.json "
                "and a document spanning several spaces would have no single writer "
                "."
            )

        key = f"spaces/{edges.space_id}/cross_repo_edges.json"

        edges_json = edges.model_dump_json(indent=2)

        self._put_object(Bucket=self.bucket_name,
            Key=key,
            Body=edges_json.encode('utf-8'),
            ContentType='application/json',
            Metadata={
                'space_id': edges.space_id,
                'edges': str(len(edges.edges)),
                'pending': str(sum(1 for e in edges.edges if e.pending)),
            }
        )

        logger.info(f"Wrote cross-repo edge shard to s3://{self.bucket_name}/{key}")
        return key

    def read_cross_repo_edges(self, space_id: str) -> Optional[CrossRepoEdges]:
        """
        Read one space's cross-repo edge shard from S3.

        Args:
            space_id: the space whose outbound edges to read

        Returns:
            CrossRepoEdges or None if that space has no shard
        """
        body = self._read_object(f"spaces/{space_id}/cross_repo_edges.json")
        if body is None:
            logger.debug(f"No cross-repo edge shard for {space_id}")
            return None
        edges = CrossRepoEdges.model_validate_json(body.decode('utf-8'))
        logger.debug(f"Loaded {len(edges.edges)} cross-repo edges for {space_id}")
        return edges

    def delete_cross_repo_edges(self, space_id: str) -> bool:
        """
        Remove a space's cross-repo edge shard.

        A departing space must end up with **no shard object**, not an empty one,
        or the store keeps an object asserting a scope the space no longer has. The
        space owns the shard, so it is also the only writer allowed to delete it.

        Returns:
            True if a shard existed and was removed.
        """
        key = f"spaces/{space_id}/cross_repo_edges.json"
        try:
            self._delete_object(Bucket=self.bucket_name, Key=key)
            logger.info(f"Retracted cross-repo edge shard s3://{self.bucket_name}/{key}"
            )
            return True
        except ClientError as e:
            if e.response['Error']['Code'] in ('NoSuchKey', '404'):
                return False
            raise

    def write_space_cross_repo_edges(self, space_id: str, edges: CrossRepoEdges
    ) -> str:
        """Alias of ``write_cross_repo_edges``."""
        if edges.space_id and edges.space_id != space_id:
            raise ValueError(f"shard for '{space_id}' cannot hold a document owned by "
                f"'{edges.space_id}'"
            )
        if not edges.space_id:
            edges = edges.model_copy(update={"space_id": space_id})
        return self.write_cross_repo_edges(edges)

    def read_space_cross_repo_edges(self, space_id: str) -> Optional[CrossRepoEdges]:
        """Alias of ``read_cross_repo_edges``."""
        return self.read_cross_repo_edges(space_id)

    def write_hyperspace(self, hyperspace: Hyperspace, *, expected_version: Optional[str] = None) -> str:
        """
        Write hyperspace definition to S3.

        Args:
            hyperspace: Hyperspace to store
            expected_version: ETag from ``read_hyperspace_versioned``. When set, the
                put only lands if the stored object still has that ETag; None writes
                unconditionally (creation, and callers that own the record outright).

        Returns:
            S3 key where hyperspace was stored

        Raises:
            HyperspaceConflict: expected_version was set and the object changed
                (412), a concurrent conditional write won (409), or it was deleted.
        """
        key = f"hyperspaces/{hyperspace.id}.json"

        hs_json = hyperspace.model_dump_json(indent=2)

        # IfMatch is passed only when set: an unconditional put stays byte-for-byte
        # the call it always was.
        condition = {} if expected_version is None else {'IfMatch': expected_version}
        try:
            self._put_object(Bucket=self.bucket_name,
                Key=key,
                Body=hs_json.encode('utf-8'),
                ContentType='application/json',
                **condition
            )
        except ClientError as e:
            # A conditional put on a key that no longer exists answers NoSuchKey;
            # for the writer that is the same lost race as a changed ETag.
            if condition and e.response['Error']['Code'] in (
                    'PreconditionFailed', 'ConditionalRequestConflict', 'NoSuchKey'):
                raise HyperspaceConflict(f"hyperspace {hyperspace.id} changed since version {expected_version}"
                ) from e
            raise

        logger.info(f"Wrote hyperspace to s3://{self.bucket_name}/{key}")
        return key

    def read_hyperspace(self, hyperspace_id: str) -> Optional[Hyperspace]:
        """
        Read hyperspace definition from S3.

        Args:
            hyperspace_id: Hyperspace ID

        Returns:
            Hyperspace or None if not found
        """
        body = self._read_object(f"hyperspaces/{hyperspace_id}.json")
        if body is None:
            logger.warning(f"Hyperspace not found: {hyperspace_id}")
            return None
        hyperspace = Hyperspace.model_validate_json(body.decode('utf-8'))
        logger.info(f"Loaded hyperspace {hyperspace.name} with {len(hyperspace.space_ids)} spaces")
        return hyperspace

    def read_hyperspace_versioned(self, hyperspace_id: str) -> Tuple[Optional[Hyperspace], Optional[str]]:
        """
        Read a hyperspace with the ETag a conditional ``write_hyperspace`` needs.

        Returns:
            (hyperspace, etag), or (None, None) if not found
        """
        key = f"hyperspaces/{hyperspace_id}.json"
        try:
            response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
        except ClientError as e:
            if e.response['Error']['Code'] == 'NoSuchKey':
                return None, None
            raise
        hyperspace = Hyperspace.model_validate_json(response['Body'].read().decode('utf-8'))
        return hyperspace, response['ETag']

    def list_hyperspaces(self) -> List[str]:
        """
        List all hyperspace IDs in the bucket.

        Returns:
            List of hyperspace IDs (the ``<id>`` in hyperspaces/<id>.json)
        """
        paginator = self.s3_client.get_paginator('list_objects_v2')
        pages = paginator.paginate(Bucket=self.bucket_name,
            Prefix='hyperspaces/'
        )

        hyperspace_ids = []
        for page in pages:
            for obj in page.get('Contents', []):
                key = obj['Key']
                name = key[len('hyperspaces/'):]
                # Only the top-level `<id>.json` records ARE hyperspaces:
                # `hyperspaces/<id>/doc_config.json` lives under the
                # same prefix and must not read as a hyperspace named
                # `<id>/doc_config` - LocalStorage's directory listing already
                # skips it, and the two backends must agree.
                if name.endswith('.json') and '/' not in name:
                    hyperspace_ids.append(name[:-len('.json')])

        logger.debug(f"Found {len(hyperspace_ids)} hyperspaces")
        return sorted(hyperspace_ids)

    def list_spaces(self) -> List[str]:
        """
        List all space IDs in the bucket.

        Returns:
            List of space IDs
        """
        paginator = self.s3_client.get_paginator('list_objects_v2')
        pages = paginator.paginate(Bucket=self.bucket_name,
            Prefix='spaces/',
            Delimiter='/'
        )

        space_ids = []
        for page in pages:
            if 'CommonPrefixes' in page:
                for prefix in page['CommonPrefixes']:
                    # Extract space_id from spaces/<space_id>/
                    space_id = prefix['Prefix'].split('/')[1]
                    space_ids.append(space_id)

        logger.info(f"Found {len(space_ids)} spaces")
        return space_ids

    def delete_space_objects(self, space_id: str) -> List[str]:
        """
        Delete everything under `spaces/<space_id>/`, returning the keys removed.

        Only the space's own prefix: its outbound fragments live under other
        spaces' prefixes and its vectors in the vector index, and the caller
        retracts those too - a space's removal spans all three or reverse queries
        keep returning callers from a repo that no longer exists.
        """
        prefix = f"spaces/{space_id}/"
        paginator = self.s3_client.get_paginator('list_objects_v2')
        pages = paginator.paginate(Bucket=self.bucket_name, Prefix=prefix)

        removed: List[str] = []
        for page in pages:
            for obj in page.get('Contents', []):
                self._delete_object(Bucket=self.bucket_name, Key=obj['Key']
                )
                removed.append(obj['Key'])

        logger.info(f"Deleted {len(removed)} object(s) under {prefix}")
        return sorted(removed)

    def write_status(self, status: IngestionStatus) -> str:
        """
        Write ingestion status for a space.

        Args:
            status: IngestionStatus to store

        Returns:
            S3 key where status was stored
        """
        key = f"spaces/{status.space_id}/status.json"

        status_json = status.model_dump_json(indent=2)

        self._put_object(Bucket=self.bucket_name,
            Key=key,
            Body=status_json.encode('utf-8'),
            ContentType='application/json'
        )

        logger.debug(f"Wrote status to s3://{self.bucket_name}/{key}")
        return key

    def read_status(self, space_id: str) -> Optional[IngestionStatus]:
        """
        Read ingestion status for a space.

        Args:
            space_id: Space ID

        Returns:
            IngestionStatus or None if not found
        """
        body = self._read_object(f"spaces/{space_id}/status.json")
        if body is None:
            return None
        return IngestionStatus.model_validate_json(body.decode('utf-8'))

    def ensure_bucket_exists(self) -> bool:
        """Verify the knowledge-base bucket exists; never create it.

        Every bucket is a resource of the `lorekeeper` CloudFormation stack, so a
        missing one means `lorekeeper init` has not been run for this config.

        Returns:
            True when the bucket exists.

        Raises:
            MissingResource: the bucket is absent or cannot be inspected.
        """
        try:
            self.s3_client.head_bucket(Bucket=self.bucket_name)
            logger.info(f"Bucket {self.bucket_name} exists")
            return True
        except ClientError as e:
            error_code = e.response['Error']['Code']
            if error_code in ('404', 'NoSuchBucket', 'NotFound'):
                raise MissingResource(f"S3 bucket {self.bucket_name!r} does not exist. Buckets are created only "
                    f"by the `lorekeeper` stack - run `lorekeeper init`."
                ) from e
            raise MissingResource(f"cannot inspect S3 bucket {self.bucket_name!r} ({error_code}); if it does "
                f"not exist yet, run `lorekeeper init`."
            ) from e
