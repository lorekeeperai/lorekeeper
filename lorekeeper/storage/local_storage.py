"""
Filesystem-backed knowledge-base store mirroring the S3 keyspace.

Exists so the MCP server can be started, tested and demoed without an S3
bucket: `LorekeeperMCPServer` only calls read methods, so any object exposing the
same reads is a valid backing store. Keys are the same relative paths
`S3Storage` uses under the bucket root, so a local tree can be synced to S3
(and back) with a plain copy.
"""

import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from lorekeeper.models.schema import (CrossRepoEdges,
    DocumentPage,
    HyperspaceDocConfig,
    HyperspaceLinkConfig,
    InboundEdges,
    IngestionStatus,
    KnowledgeBase,
    ReverseIndex,
    SpaceConfiguration,
    SpaceDeclarations,
    SpaceEnvContracts,
    SpaceOverview,
)
from lorekeeper.storage.s3_storage import (DECLARATION_PREFIX_BYTES,
    HyperspaceConflict,
    MalformedLinkConfig,
    caller_space_of_inbound_key,
    configuration_key,
    declarations_from_prefix,
    env_contracts_key,
    inbound_key,
    reverse_index_key,
)

logger = logging.getLogger(__name__)

#: Makes the hyperspace compare-and-write atomic in-process. Module-level, not
#: per-instance, so two LocalStorage objects over the same root still serialize.
_HYPERSPACE_LOCK = threading.Lock()


class LocalStorage:
    """Read/write the Option B keyspace on local disk instead of S3."""

    def __init__(self, root: Path):
        self.root = Path(root)

    # --- key layout (mirrors s3_storage.py) --------------------------------

    def _space_dir(self, space_id: str) -> Path:
        return self.root / "spaces" / space_id

    def key_path(self, key: str) -> Path:
        return self.root / key

    # --- reads (the MCP server's entire surface) ---------------------------

    def list_spaces(self) -> List[str]:
        spaces_root = self.root / "spaces"
        if not spaces_root.is_dir():
            return []
        return sorted(p.name for p in spaces_root.iterdir() if p.is_dir())

    def read_knowledge_base(self, space_id: str) -> Optional[KnowledgeBase]:
        path = self._space_dir(space_id) / "knowledge_base.json"
        if not path.is_file():
            logger.warning(f"KB not found: {path}")
            return None
        return KnowledgeBase.model_validate_json(path.read_text())

    def read_declarations(self, space_id: str) -> Optional[SpaceDeclarations]:
        """The declared identities alone, reading the same prefix S3 ranges over."""
        path = self._space_dir(space_id) / "knowledge_base.json"
        if not path.is_file():
            logger.warning(f"KB not found: {path}")
            return None
        with path.open("rb") as handle:
            prefix = handle.read(DECLARATION_PREFIX_BYTES).decode("utf-8", "ignore")
        declared = declarations_from_prefix(space_id, prefix)
        if declared is not None:
            return declared
        kb = self.read_knowledge_base(space_id)
        return None if kb is None else SpaceDeclarations.of(kb)

    def read_space_cross_repo_edges(self, space_id: str) -> Optional[CrossRepoEdges]:
        """Alias of ``read_cross_repo_edges``."""
        return self.read_cross_repo_edges(space_id)

    def read_reverse_index(self, space_id: str) -> Optional[ReverseIndex]:
        path = self.key_path(reverse_index_key(space_id))
        if not path.is_file():
            return None
        return ReverseIndex.model_validate_json(path.read_text())

    def read_inbound_edges(self, callee_space: str, caller_space: str
    ) -> Optional[InboundEdges]:
        path = self.key_path(inbound_key(callee_space, caller_space))
        if not path.is_file():
            return None
        return InboundEdges.model_validate_json(path.read_text())

    def list_inbound_callers(self, callee_space: str) -> List[str]:
        """The spaces that call into `callee_space` (the `LIST inbound/B/` read)."""
        directory = self.root / "inbound" / callee_space
        if not directory.is_dir():
            return []
        callers = [
            caller
            for path in directory.iterdir()
            if path.is_file()
            for caller in [caller_space_of_inbound_key(path.name)]
            if caller
        ]
        return sorted(callers)

    def list_inbound_fragments(self) -> List[Tuple[str, str]]:
        """Every inbound fragment as `(callee_space, caller_space)`."""
        inbound_root = self.root / "inbound"
        if not inbound_root.is_dir():
            return []
        return sorted((callee_dir.name, caller)
            for callee_dir in inbound_root.iterdir()
            if callee_dir.is_dir()
            for path in callee_dir.iterdir()
            if path.is_file()
            for caller in [caller_space_of_inbound_key(path.name)]
            if caller
        )

    # MERGE NOTE: this used to read the bucket-root cross_repo_edges.json
    # here and put the shard behind read_space_cross_repo_edges; the shard is now
    # THE document. There is no root object any more, so the canonical name
    # reads the shard and the other name is kept as an alias for lazy_graph and the
    # KnowledgeStore protocol.
    def read_cross_repo_edges(self, space_id: str) -> Optional[CrossRepoEdges]:
        path = self._space_dir(space_id) / "cross_repo_edges.json"
        if not path.is_file():
            return None
        return CrossRepoEdges.model_validate_json(path.read_text())

    def read_status(self, space_id: str) -> Optional[IngestionStatus]:
        path = self._space_dir(space_id) / "status.json"
        if not path.is_file():
            return None
        return IngestionStatus.model_validate_json(path.read_text())

    # MERGE NOTE: LocalStorage and overview.md were built separately,
    # and the two never met - so the local store had no prose methods and
    # `lorekeeper serve --local-dir` raised AttributeError on get_space_overview
    # while ingest to a local tree could not write the required artifact at all.
    # Kept byte-compatible with S3Storage (markdown + front-matter provenance) so a
    # local tree still copies to a bucket, which is the point of this class.
    def read_overview(self, space_id: str) -> Optional[SpaceOverview]:
        path = self._space_dir(space_id) / "overview.md"
        if not path.is_file():
            return None
        return SpaceOverview.from_markdown(path.read_text(), space_id=space_id)

    # --- writes (fixtures and offline ingest) ------------------------------

    def _write(self, key: str, body: str) -> str:
        path = self.key_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        return key

    def write_knowledge_base(self, kb: KnowledgeBase) -> str:
        return self._write(f"spaces/{kb.space_id}/knowledge_base.json",
            kb.model_dump_json(indent=2, exclude_none=True),
        )

    # No vector writer: S3 Vectors is the only place a vector is stored, so this
    # keyspace has no embeddings object for either backend to write.

    def write_cross_repo_edges(self, edges: CrossRepoEdges) -> str:
        # Same refusal as S3Storage: an unowned document has no shard key.
        if not edges.space_id:
            raise ValueError("cross-repo edges must name their owning space")
        return self._write(f"spaces/{edges.space_id}/cross_repo_edges.json",
            edges.model_dump_json(indent=2),
        )

    def write_status(self, status: IngestionStatus) -> str:
        return self._write(f"spaces/{status.space_id}/status.json", status.model_dump_json(indent=2)
        )

    def write_space_cross_repo_edges(self, space_id: str, edges: CrossRepoEdges
    ) -> str:
        """Alias of ``write_cross_repo_edges``.

        Delegates so the owning-space check applies here too: a shard that does not
        name its owner cannot be attributed, and only the owner may replace it.
        """
        if edges.space_id and edges.space_id != space_id:
            raise ValueError(f"shard for '{space_id}' cannot hold a document owned by "
                f"'{edges.space_id}'"
            )
        if not edges.space_id:
            edges = edges.model_copy(update={"space_id": space_id})
        return self.write_cross_repo_edges(edges)

    def write_reverse_index(self, index: ReverseIndex) -> str:
        return self._write(reverse_index_key(index.space_id), index.model_dump_json(indent=2)
        )

    # Same key, same bytes and the same signatures as S3Storage - the
    # query tier is handed whichever backend, and a tree is synced to a bucket.
    def write_configuration(self, configuration: SpaceConfiguration) -> str:
        return self._write(
            configuration_key(configuration.space_id),
            configuration.model_dump_json(indent=2, exclude_none=True),
        )

    def read_configuration(self, space_id: str) -> SpaceConfiguration | None:
        path = self.key_path(configuration_key(space_id))
        if not path.is_file():
            return None
        return SpaceConfiguration.model_validate_json(path.read_text())

    # Likewise for the environment contracts.
    def write_env_contracts(self, contracts: SpaceEnvContracts) -> str:
        return self._write(
            env_contracts_key(contracts.space_id),
            contracts.model_dump_json(indent=2, exclude_none=True),
        )

    def read_env_contracts(self, space_id: str) -> SpaceEnvContracts | None:
        path = self.key_path(env_contracts_key(space_id))
        if not path.is_file():
            return None
        return SpaceEnvContracts.model_validate_json(path.read_text())

    def write_inbound_edges(self, fragment: InboundEdges) -> str:
        return self._write(inbound_key(fragment.callee_space, fragment.caller_space),
            fragment.model_dump_json(indent=2),
        )

    def delete_inbound_edges(self, callee_space: str, caller_space: str) -> None:
        path = self.key_path(inbound_key(callee_space, caller_space))
        if path.is_file():
            path.unlink()

    # MERGE NOTE: hyperspaces are the linking boundary, and
    # `ingest` reads them on every run - so a local tree needs them too or linking
    # fails with AttributeError and every local ingest silently produces no edges.
    def write_hyperspace(self, hyperspace, *, expected_version: Optional[str] = None) -> str:
        """Emulates S3's ``IfMatch`` put: the version token is a hash of the bytes."""
        key = f"hyperspaces/{hyperspace.id}.json"
        with _HYPERSPACE_LOCK:
            if expected_version is not None:
                path = self.key_path(key)
                current = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
                if current != expected_version:
                    raise HyperspaceConflict(f"hyperspace {hyperspace.id} changed since version {expected_version}"
                    )
            return self._write(key, hyperspace.model_dump_json(indent=2))

    def read_hyperspace(self, hyperspace_id: str):
        from lorekeeper.models.schema import Hyperspace

        path = self.key_path(f"hyperspaces/{hyperspace_id}.json")
        if not path.is_file():
            return None
        return Hyperspace.model_validate_json(path.read_text())

    def read_hyperspace_versioned(self, hyperspace_id: str):
        from lorekeeper.models.schema import Hyperspace

        path = self.key_path(f"hyperspaces/{hyperspace_id}.json")
        with _HYPERSPACE_LOCK:
            if not path.is_file():
                return None, None
            raw = path.read_bytes()
        return Hyperspace.model_validate_json(raw), hashlib.sha256(raw).hexdigest()

    def list_hyperspaces(self) -> List[str]:
        base = self.root / "hyperspaces"
        if not base.is_dir():
            return []
        return sorted(p.stem for p in base.iterdir() if p.suffix == ".json")

    def write_overview(self, overview: SpaceOverview) -> str:
        # Markdown, not JSON: provenance lives in the front matter so the stamp
        # cannot be separated from the prose (see S3Storage.write_overview).
        return self._write(f"spaces/{overview.space_id}/overview.md", overview.to_markdown()
        )

    # --- doc-space objects (see S3Storage for the why) ----------------------

    def write_source(self, space_id: str, source: Dict[str, Any]) -> str:
        return self._write(f"spaces/{space_id}/source.json", json.dumps(source, indent=2)
        )

    def read_source(self, space_id: str) -> Optional[Dict[str, Any]]:
        path = self._space_dir(space_id) / "source.json"
        if not path.is_file():
            return None
        try:
            return dict(json.loads(path.read_text()))
        except ValueError:
            logger.warning(f"Unreadable source manifest at {path}")
            return None

    def write_document(self, page: DocumentPage) -> str:
        return self._write(f"spaces/{page.space_id}/documents/{page.page_id}.md",
            page.to_markdown(),
        )

    def read_document(self, space_id: str, page_id: str) -> Optional[DocumentPage]:
        path = self._space_dir(space_id) / "documents" / f"{page_id}.md"
        if not path.is_file():
            return None
        return DocumentPage.from_markdown(path.read_text(), space_id=space_id,
            page_id=page_id,
        )

    def list_document_keys(self, space_id: str) -> List[str]:
        directory = self._space_dir(space_id) / "documents"
        if not directory.is_dir():
            return []
        return sorted(p.stem for p in directory.iterdir() if p.suffix == ".md")

    def delete_document(self, space_id: str, page_id: str) -> None:
        path = self._space_dir(space_id) / "documents" / f"{page_id}.md"
        if path.is_file():
            path.unlink()

    def write_doc_config(self, config: HyperspaceDocConfig) -> str:
        return self._write(f"hyperspaces/{config.hyperspace_id}/doc_config.json",
            config.model_dump_json(indent=2),
        )

    def read_doc_config(self, hyperspace_id: str) -> Optional[HyperspaceDocConfig]:
        path = self.key_path(f"hyperspaces/{hyperspace_id}/doc_config.json")
        if not path.is_file():
            return None
        return HyperspaceDocConfig.model_validate_json(path.read_text())

    def write_link_config(self, config: HyperspaceLinkConfig) -> str:
        return self._write(f"hyperspaces/{config.hyperspace_id}/link_config.json",
            config.model_dump_json(indent=2),
        )

    def read_link_config(self, hyperspace_id: str, *, strict: bool = False
    ) -> HyperspaceLinkConfig | None:
        key = f"hyperspaces/{hyperspace_id}/link_config.json"
        path = self.key_path(key)
        if not path.is_file():
            return None
        # Read outside the guard: an OSError (PermissionError) is raised, not "absent".
        body = path.read_bytes()
        try:
            return HyperspaceLinkConfig.model_validate_json(body.decode('utf-8'))
        except ValueError as e:  # pydantic's ValidationError, a JSON or decode error
            if strict:
                raise MalformedLinkConfig(key, type(e).__name__) from None
            # Optional table (see S3Storage.read_link_config): a broken one reads as absent.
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
        return self._write(f"hyperspaces/{hyperspace_id}/alias_proposals.json",
            json.dumps(proposals, indent=2, sort_keys=True),
        )

    def read_alias_proposals(self, hyperspace_id: str) -> Optional[Dict[str, Any]]:
        path = self.key_path(f"hyperspaces/{hyperspace_id}/alias_proposals.json")
        if not path.is_file():
            return None
        loaded = json.loads(path.read_text())
        return loaded if isinstance(loaded, dict) else None
