"""
Knowledge Base builder - constructs knowledge_base.json from extracted components.
Implements Option B serialization with globally namespaced IDs.
"""

import fnmatch
import json
import logging
import os
from pathlib import Path
from typing import (TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Literal, Mapping,
    NamedTuple, Sequence, Set, Optional, Tuple,
)
from datetime import datetime

from lorekeeper.models.schema import (Component,
    CrossRepoEdge,
    INFRA_COMPONENT_TYPES,
    KnowledgeBase,
    RawEdge,
    ReverseIndex,
    SpaceEnvContracts,
)
from lorekeeper.ingestion.documents.base import (Block,
    CollectionSourceMeta,
    DocumentSourceMeta,
    ExtractedDocument,
    get_document_extractor,
    map_genres,
)
from lorekeeper.ingestion.documents.chunker import (DocumentChunk,
    chunk_blocks,
    chunk_document,
)
from lorekeeper.ingestion.ast_extractor import ASTExtractor, ExtractedEdge, ExtractionResult
from lorekeeper.ingestion.languages import (SELF_RECEIVERS,
    language_extensions,
    language_of_path,
)
from lorekeeper.ingestion.languages.terraform import TERRAFORM_LANGUAGE, owned_identities
from lorekeeper.ingestion.env_bindings import TerraformEnvFacts
from lorekeeper.ingestion.fixture_paths import (FIXTURE_DIR_NAMES, TOOLING_DIR_NAMES,
    is_fixture_path)
from lorekeeper.ingestion.variable_names import fold_variables
from lorekeeper.ingestion.service_identity import (ServiceIdentity,
    repo_name_of,
    resolve_service_name,
)
from lorekeeper.query.graph_traversal import space_of
from lorekeeper.cross_repo.route_detector import Route, normalize_path
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.infra_linker import ModuleSource, RemoteState
from lorekeeper.cross_repo.topic_linker import TopicUse
from lorekeeper.cross_repo.symbol_linker import (SymbolImport, imports_from_edges,
    package_of,
)

if TYPE_CHECKING:
    from lorekeeper.ingestion.connectors.base import ChangedFile
    from lorekeeper.ingestion.workloads import WorkloadFacts

import re
from collections import Counter

from lorekeeper.ingestion.languages.seams import DatasourceSpec, OperationBinding
from lorekeeper.models.schema import DatabaseUse, SpaceConfiguration

#: Where a `DatabaseUse`'s evidence says it is written: `<file>:<line> <what>`.
_EVIDENCE_FILE = re.compile(r"^(.*?):\d+ ")

logger = logging.getLogger(__name__)


#: The component types a CALLS edge can land on. A module, a route, a document or
#: an infra block has no body to call, so none of them is ever a callee - however
#: its simple name reads. Found by a benchmark run (2026-09-23): a minified
#: JS file `x.min.js` is a module named `min`, and `min(...)` resolved to it.
CALLEE_TYPES = frozenset({"function", "method", "class", "interface"})

#: How far a reference is followed through locals before it is dropped.
#: A chain this long is not a dependency anyone reasons about, and the
#: bound is what stops a definition cycle from costing real time.
MAX_LOCAL_CONTRACTION_DEPTH = 8


def should_exclude(rel_path: str, exclude_patterns: Iterable[str]) -> bool:
    """Whether a repo-relative path is excluded from parsing.

    One matcher for the full and the incremental path: the incremental
    one matched by substring only, so ``--exclude 'test_*'`` was honoured on a full
    ingest and silently ignored on an incremental one - the same commit then
    yielded different component sets depending on the mode.

    Patterns are globs against both the basename and the relative path, with a
    plain-substring fallback so directory excludes like ``node_modules`` work.
    """
    name = Path(rel_path).name
    return any(fnmatch.fnmatch(name, pattern)
        or fnmatch.fnmatch(rel_path, pattern)
        or pattern in rel_path
        for pattern in exclude_patterns
    )


def _calls_itself(receiver: str, caller: Component) -> bool:
    """Whether ``receiver`` denotes the object whose method is doing the calling.

    ``super``/``parent`` are not self-receivers: they address an ancestor's
    declaration, never the caller's own.
    """
    token = receiver.strip().lstrip("$")
    if token in SELF_RECEIVERS:
        return True
    segments = caller.qualified_name.split(".")
    return caller.type == "method" and len(segments) > 1 and token == segments[-2]


def _declaring_type(component: Component) -> Optional[str]:
    """The type a component is declared on, or None for a top-level callable."""
    segments = component.qualified_name.split(".")
    return segments[-2] if len(segments) > 1 else None


def _to_raw_edge(edge: ExtractedEdge) -> RawEdge:
    """Serializable form of an extractor edge (see schema.RawEdge)."""
    return RawEdge(from_name=edge.from_name,
        to_name=edge.to_name,
        edge_type=edge.edge_type,
        from_id=edge.from_id,
        to_arity=edge.to_arity,
        to_receiver=edge.to_receiver,
        to_receiver_type=edge.to_receiver_type,
    )


def _route_shape(name: str) -> tuple[str, str] | None:
    """``(METHOD, normalised path)`` of a route component's ``"METHOD /path"`` name."""
    method, _, path = name.partition(" ")
    if not path:
        return None
    return method.upper(), normalize_path(path)


class KnowledgeBaseBuilder:
    """Builds a knowledge base from a code repository."""

    def __init__(self, space_id: str, repo_url: str, commit_sha: str):
        """
        Initialize KB builder.

        Args:
            space_id: Unique space identifier
            repo_url: Git repository URL
            commit_sha: Git commit SHA being processed
        """
        self.space_id = space_id
        self.repo_url = repo_url
        self.commit_sha = commit_sha
        self.components: List[Component] = []
        self.edges: List[ExtractedEdge] = []
        self.language_stats: Dict[str, int] = {}

        # Cross-repo service seams: routes this repo exposes and outbound
        # client calls it makes, produced by the language tier from the same AST
        # walk that produces components, so their endpoint names are the
        # component names. The cross-repo linker joins these across spaces later.
        self.routes: List[Route] = []
        self.client_calls: List[ClientCall] = []
        # Resolved HANDLED_BY adjacency: route component ID -> [handler IDs].
        self.handled_by: Dict[str, List[str]] = {}
        # Route node IDs already accepted, so one HTTP contract declared in two files
        # is one node (see _accept_components). Tracked rather than rescanned per
        # file, which would be quadratic in a repo with many routes.
        self._route_ids: Set[str] = set()
        # Routes whose handler is not a component of this space - in practice an
        # inline anonymous Express callback, which has no AST identity to name.
        # This is a *fact about the framework*, not a defect: the route
        # itself is a node, so the CALLS_REMOTE edge into it is traversable and only
        # the second hop is missing. It is counted separately from
        # `unresolved_seam_endpoints` for exactly that reason.
        self.routes_without_handler: int = 0
        # Routes declared under a fixture path (`is_fixture_path`) - a
        # mock server in `test/`, a spec in `docker/` - dropped rather than made
        # contracts of this service. Counted, so the drop is visible per space.
        self.routes_in_fixtures_skipped: int = 0
        # Seams whose endpoint does not resolve to a component in this space.
        # Counted rather than dropped: a seam pointing at a nonexistent symbol
        # yields an edge with no traversable endpoint, and silence there is how
        # "N edges resolved" coexisted with zero usable hops.
        self.unresolved_seam_endpoints: Dict[str, int] = {
            "route_handlers": 0,
            "call_callers": 0,
        }
        # A doc build's extracted prose, for the write step: composing
        # `documents/<id>.md` needs the blocks, not just the components. The
        # per-document genre/labels maps feed the vector metadata and the front
        # matter from ONE mapping, so the two cannot disagree.
        self.extracted_documents: List[ExtractedDocument] = []
        self.document_genres: Dict[str, List[str]] = {}
        self.document_labels: Dict[str, List[str]] = {}
        # The doc link pass's whole input, per PAGE id (not component id -
        # `source.json` is keyed by page id and the linker reads it from there,
        # at reconcile as well as at ingest).
        self.document_references: Dict[str, Dict[str, Any]] = {}
        # Files offered to an extractor, and the ones it could not parse.
        # Counted rather than only logged: a KB whose every file failed to parse
        # otherwise reported the discovered file count, 0 components and success.
        self.files_parsed: int = 0
        self.parse_failures: int = 0
        # Repo-relative paths whose components this run dropped and re-extracted.
        # Empty on a full build, where every path is re-extracted.
        self.touched_paths: Set[str] = set()
        # The infra tier's intra-space maps, resolved by exact name in
        # `_resolve_references`. The SAME fields the doc tier writes, because the
        # edge types are identical and the maps carry nothing doc-specific; a code
        # build leaves them empty, which is what it wrote before.
        self.contains: Dict[str, List[str]] = {}
        self.references: Dict[str, List[str]] = {}
        # In-space IMPORTS, resolved by exact name. The raw edges stay the
        # cross-space join's input; this map is the intra-space hop.
        self.imports: Dict[str, List[str]] = {}
        # References whose target named nothing in this space - an undeclared
        # variable, a for-iterator read as an address. Counted, never guessed.
        self.unresolved_references: int = 0
        # Files the grammar recovered from a syntax error in (TD9): their content
        # was extracted and their shape is not to be trusted silently.
        self.degraded_files: int = 0
        # Module directory nodes already accepted (TD19): keyed on the directory and
        # emitted by every file in it, so one node - the route precedent. And infra
        # declarations already accepted: a second `resource "aws_vpc" "main"` in one
        # directory is a Terraform error, kept as one node and counted rather than
        # left to overwrite itself in every id-keyed map downstream.
        self._module_ids: Set[str] = set()
        self._infra_ids: Set[str] = set()
        self.duplicate_declarations: int = 0
        # The infra tier's seams, the way `routes` / `client_calls` are the
        # HTTP tier's. Module sources and remote-state reads are persisted only
        # through the edge shard (their match templates are the re-link input);
        # the backend keys this space declares go into the declaration prefix.
        self.module_sources: List[ModuleSource] = []
        self.remote_states: List[RemoteState] = []
        self.state_keys: Set[str] = set()
        # Publish / consume sites, bound to their calling component with the
        # client calls and persisted only through the shard's match templates.
        self.topic_uses: List[TopicUse] = []
        # Driver calls that open a datasource, folded with the
        # configuration's datasources into the KB's declared `databases`.
        self.datasource_uses: List[DatasourceSpec] = []
        # Datasource rows / seams the parser could not build (fix round 1): counted
        # into `metadata["datasources_unparsed"]`, never fatal to the build.
        self.datasources_unparsed: Counter[str] = Counter()
        # Outputs read through each module call, by the call's qualified name, from
        # every file of the calling directory - attached to the records at the end.
        self._module_outputs: Dict[str, List[str]] = {}
        # Every Terraform file's environment facts, merged, and the
        # contracts resolved from them - persisted by the ingest as
        # `env_contracts.json`, never inside the KB. The facts are the env pass's
        # whole input, the way `routes` / `client_calls` are the linker's.
        self.env_facts = TerraformEnvFacts()
        self.env_contracts: Optional[SpaceEnvContracts] = None
        # What the OpenAPI / Swagger pass contributed. The operationId of
        # every route a spec declares (route component id -> operationId), whether
        # the spec contributed the node or an AST route already had it - Task 9's
        # handler-binding input - and the three counts `metadata` reports.
        self.spec_operation_ids: dict[str, str] = {}
        self.openapi_documents: int = 0
        self.openapi_routes: int = 0
        self.openapi_skipped_refs: int = 0
        # `operationId -> handler` bindings, from the files this
        # run extracted and from every spec read, joined onto `spec_operation_ids`
        # by `_bind_spec_operations`. Never persisted: what joins becomes a
        # HANDLED_BY edge, what does not is only counted.
        self.operation_bindings: list[OperationBinding] = []
        self.openapi_bindings: int = 0
        self.openapi_bindings_unmatched: int = 0
        # The (route id, handler name) edges the join added, so the incremental carry
        # can tell a spec-join entry from a re-extracted AST one.
        self._spec_join_edges: set[tuple[str | None, str]] = set()
        # What the workload pass (Kubernetes, Helm, compose) read, when it
        # ran - only for a space with no code file (`_workload_gate`). Its contracts are merged into
        # `env_contracts` by every `_resolve_env_contracts`, so a re-run keeps them.
        # Why the workload pass did not run (`"<n> code files, e.g. <path>"`), or
        # None when it ran: a skipped pass is recorded, never silent.
        self.workload_pass_skipped: str | None = None
        self.workload_facts: WorkloadFacts | None = None
        self.workload_components: int = 0

    def process_repository(self, repo_path: Path, exclude_patterns: List[str],
        owners: Sequence[str] = (),
        configuration: Optional[SpaceConfiguration] = None,
    ) -> KnowledgeBase:
        """
        Process all files in a repository and build the knowledge base.

        Args:
            repo_path: Path to cloned repository
            exclude_patterns: Directory/file patterns to exclude
            owners: Operator-declared owners for this space (--owner). Re-derived
                on every ingest rather than carried forward, so the declaration
                is only ever what the operator last said.
            configuration: The space's configuration rows, when the caller has
                already read them (`_run_ingest` reads them once and
                writes them itself); read here when omitted.

        Returns:
            Complete KnowledgeBase
        """
        logger.info(f"Processing repository at {repo_path} for space {self.space_id}")

        # Detect languages and process files
        language_files = self._discover_files(repo_path, exclude_patterns)

        for language, files in language_files.items():
            logger.info(f"Processing {len(files)} {language} files")
            self._process_language_files(language, files, repo_path)
        self._process_openapi_documents(repo_path, exclude_patterns)
        # Discovered, not parsed - a repository whose every language
        # file failed to parse is still a code repository.
        self.workload_pass_skipped = self._workload_gate(language_files, repo_path)
        if self.workload_pass_skipped is None:
            self._process_workloads(repo_path, exclude_patterns)
        self._bind_spec_operations()

        # Build call graph from edges
        call_graph = self._build_call_graph()
        self._check_seam_referential_integrity()
        self._resolve_handled_by()
        self._resolve_references()
        self._attach_module_outputs()
        self._resolve_env_contracts()

        databases = self._declared_databases(repo_path, exclude_patterns, configuration)

        # Calculate stats
        discovered = sum(len(files) for files in language_files.values())
        metadata = {
            "total_components": len(self.components),
            # Edges, not callers: len(call_graph) is the number of distinct
            # callers, which understated every edge count downstream.
            "total_edges": sum(len(callees) for callees in call_graph.values()),
            "language_breakdown": self.language_stats,
            # Parsed, not discovered - and both, so a parse-failure run is visible
            # rather than reporting the file count of a KB it could not build.
            "file_count": self.files_parsed,
            "discovered_file_count": discovered,
            "parse_failures": self.parse_failures,
            "routes_detected": len(self.routes),
            "route_components": sum(1 for c in self.components if c.type == "route"),
            "client_calls_detected": len(self.client_calls),
            "handled_by_edges": sum(len(v) for v in self.handled_by.values()),
            "routes_without_handler": self.routes_without_handler,
            "routes_in_fixtures_skipped": self.routes_in_fixtures_skipped,
            "unresolved_seam_endpoints": dict(self.unresolved_seam_endpoints),
            **self._infra_metadata(),
            "datasources_unparsed": dict(sorted(self.datasources_unparsed.items())),
            **self._openapi_metadata(),
            **self._workload_metadata(),
        }

        identity = self._resolve_service_name(repo_path, exclude_patterns)
        kb = KnowledgeBase(space_id=self.space_id,
            repo_url=self.repo_url,
            commit_sha=self.commit_sha,
            service_name=identity.name,
            service_name_placeholder=identity.placeholder,
            package_namespaces=self._declared_package_namespaces(),
            kind=self._space_kind(),
            owners=list(owners),
            state_keys=sorted(self.state_keys),
            topics=self._declared_topics(),
            gateways=self._declared_identities("gateway"),
            hostnames=self._declared_identities("hostname"),
            provisions=self._declared_identities("service"),
            databases=databases,
            databases_provisioned=self._declared_identities("database"),
            namespaces=self._declared_identities("namespace"),
            components=self.components,
            call_graph=call_graph,
            extracted_edges=[_to_raw_edge(e) for e in self.edges],
            handled_by=self.handled_by,
            contains=self.contains,
            references=self.references,
            imports=self.imports,
            metadata=metadata,
            created_at=datetime.utcnow()
        )

        logger.info("Built KB with %d components and %d edges from %d/%d file(s)",
            len(kb.components),
            metadata["total_edges"],
            self.files_parsed,
            discovered,
        )
        return kb

    def _declared_package_namespaces(self) -> List[str]:
        """The distinct packages this space's own components live in."""
        return sorted({
            package_of(c.qualified_name)
            for c in self.components
            if package_of(c.qualified_name)
        })

    def _space_kind(self) -> Literal["code", "docs", "infra"]:
        """`infra` when every component is Terraform or a workload
        manifest (Kubernetes, Helm, compose); a mixed repository - a
        service with an `infra/` directory - stays `code`, because it *is* the
        service its declared name says, and its infra blocks are just more of its
        components. A chart repository whose only other components come from a
        tooling script (``scripts/bump.py``) is `code` too: the workload gate lets
        its workloads in, but the script *is* code, and saying so is the honest
        answer."""
        from lorekeeper.ingestion.workloads import WORKLOAD_LANGUAGES  # imports this module

        if self.components and all(
            c.language == TERRAFORM_LANGUAGE or c.language in WORKLOAD_LANGUAGES
            for c in self.components
        ):
            return "infra"
        return "code"

    def _declared_topics(self) -> List[str]:
        """The topics and queues this space provisions: the union of its
        components' `declares["topic"]`, sorted, for the declaration prefix."""
        return self._declared_identities("topic")

    def _declared_identities(self, kind: str) -> List[str]:
        """The union of the components' `declares[kind]`, sorted."""
        if kind in ("gateway", "hostname"):
            # R41: less the hostnames this space provisions as a service name.
            return owned_identities(self.components, kind)
        return sorted({
            name
            for component in self.components
            for name in (component.declares or {}).get(kind, [])
        })

    def _declared_databases(self,
        repo_path: Path,
        exclude_patterns: List[str],
        configuration: Optional[SpaceConfiguration],
        prior: Optional[KnowledgeBase] = None,
    ) -> List[DatabaseUse]:
        """The datasources this space declares: configuration rows and driver calls.

        The configuration is read in full on every build, incremental included - it
        is one walk over config files, the same rule `_run_ingest` applies to the
        rows it writes. Code uses follow the components' retain/re-extract split: on
        an incremental build a use whose file this run did not touch is carried
        from `prior`, one from a touched file is whatever was just re-extracted. A
        boundary, as for `state_keys`: a code use the fold shadowed with an
        identical configuration declaration is not in `prior`, so a commit that
        removes only the configuration's leaves it absent until the next full build.
        """
        # Imported here: the configuration tier imports `should_exclude` from this
        # module, so a module-level import would be circular.
        from lorekeeper.ingestion import configuration as configuration_tier
        from lorekeeper.ingestion.configuration.datasources import (databases_from_code,
            databases_from_configuration,
            fold_databases,
        )

        if configuration is None:
            configuration = configuration_tier.read_configuration(repo_path,
                exclude_patterns,
                space_id=self.space_id,
                commit_sha=self.commit_sha,
            )
        uses = databases_from_configuration(configuration.rows, failures=self.datasources_unparsed
        ) + databases_from_code(self.datasource_uses, failures=self.datasources_unparsed)
        if prior is not None:
            for use in prior.databases:
                written = _EVIDENCE_FILE.match(use.evidence)
                if use.source == "code" and written and written.group(1) not in self.touched_paths:
                    uses.append(use)
        return fold_databases(uses)

    def _infra_metadata(self) -> Dict[str, Any]:
        """The infra tier's counts, on both the full and the incremental path."""
        return {
            "degraded_files": self.degraded_files,
            "duplicate_declarations": self.duplicate_declarations,
            "contains_edges": sum(len(v) for v in self.contains.values()),
            "references_edges": sum(len(v) for v in self.references.values()),
            "imports_edges": sum(len(v) for v in self.imports.values()),
            "unresolved_references": self.unresolved_references,
        }

    def process_documents(self, prepared_path: Path, *,
        owners: Sequence[str] = (),
        existing_kb: Optional[KnowledgeBase] = None,
        changed: Optional[List["ChangedFile"]] = None,
        genre_map: Optional[Dict[str, str]] = None,
        prior_references: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[KnowledgeBase, List[DocumentChunk]]:
        """Build a doc space's knowledge base from a prepared document tree.

        A third entry point rather than a new module, because one place
        assembles a `KnowledgeBase` and the doc space's identity has to be set
        at that place:

        - `package_namespaces=[]` - `_declared_package_namespaces` is NOT
          called. It maps `package_of(qualified_name)` over components, and
          `package_of` splits on the last dot, so it would declare
          `["collection", "page"]` and put this space in the symbol linker's
          candidate set.
        - `kind="docs"`, `service_name=None` - a doc space declares no network
          identity; it only emits edges.
        - `call_graph={}`, `handled_by={}`, `extracted_edges=[]` - `call_graph`
          is CALLS-only by contract, and a doc edge in it would render as an
          in-process call.

        Incremental: components for unchanged pages are carried from
        `existing_kb` verbatim and their chunks are not recomputed - only pages
        the connector fetched (present under `pages/`) are re-extracted. The
        extracted documents survive on `self.extracted_documents` for the write
        step, which needs their prose to compose `documents/<id>.md`.
        """
        manifest = json.loads((prepared_path / "manifest.json").read_text())
        resolved: Dict[str, int] = {
            str(k): int(v) for k, v in (manifest.get("resolved") or {}).items()
        }
        titles: Dict[str, str] = dict(manifest.get("titles") or {})
        parents: Dict[str, str] = dict(manifest.get("parents") or {})
        labels: Dict[str, List[str]] = dict(manifest.get("labels") or {})
        positions = {str(k): int(v) for k, v in (manifest.get("positions") or {}).items()}
        orphan_ids = [str(p) for p in (manifest.get("orphans") or [])]
        extractor = get_document_extractor(str(manifest.get("connector") or ""))
        if extractor is None:
            raise ValueError(f"no document extractor registered for connector "
                f"{manifest.get('connector')!r}"
            )

        collections: Dict[str, CollectionSourceMeta] = {}
        for key, entry in sorted((manifest.get("collections") or {}).items()):
            raw = json.loads((prepared_path / "collections" / f"{key}.json").read_text())
            description = (((raw.get("description") or {}).get("plain") or {}).get("value") or ""
            )
            collections[key] = CollectionSourceMeta(key=key,
                title=str(entry.get("title") or key),
                description=description,
                homepage_id=entry.get("homepage_id"),
            )

        hierarchy = derive_hierarchy(resolved, parents, positions, orphan_ids)

        self.extracted_documents = []
        self.document_genres = {}
        self.document_labels = {}
        self.document_references = {}
        chunks: List[DocumentChunk] = []
        components: List[Component] = []
        unknown_nodes: Dict[str, int] = {}
        unmapped_labels: Set[str] = set()
        parse_failures = 0

        # Collections first: one component per key, and the
        # description is its OWN component and owns the chunk. The
        # chunk is produced by the same chunk_blocks call as before with the
        # same breadcrumb (the collection TITLE), so its text bytes are
        # byte-identical; only the key moved, the slice's one sanctioned byte
        # event. The old collection-keyed vector is retracted by the F1
        # prior-minus-current diff because the collection's chunk_count drops
        # to 0.
        for key, collection in collections.items():
            collection_id = f"{self.space_id}::{extractor.qualify_collection(key)}"
            description_name = extractor.qualify_description(key)
            description_id = f"{self.space_id}::{description_name}"
            description_chunks = chunk_blocks([Block(kind="paragraph", level=None, text=collection.description)]
                    if collection.description else [],
                component_id=description_id,
                breadcrumb=collection.title,
                min_chars=0,
            )
            chunks.extend(description_chunks)
            components.append(Component(id=collection_id,
                type="collection",
                name=collection.title,
                qualified_name=extractor.qualify_collection(key),
                file_path=f"/wiki/spaces/{key}",
                start_line=1,
                docstring=None,
                language=extractor.name,
                space_id=self.space_id,
                stable_key=extractor.qualify_collection(key),
                chunk_count=0,
            ))
            # An EMPTY description gets no component: an absent edge, not an
            # edge to an empty node.
            if collection.description:
                components.append(Component(id=description_id,
                    type="document",
                    name=f"{collection.title} description",
                    qualified_name=description_name,
                    file_path=f"/wiki/spaces/{key}",
                    start_line=1,
                    docstring=collection.description,
                    language=extractor.name,
                    space_id=self.space_id,
                    stable_key=description_name,
                    chunk_count=len(description_chunks),
                ))

        carried_by_page: Dict[str, Component] = {}
        if existing_kb is not None:
            carried_by_page = {
                c.qualified_name.split(".", 1)[1]: c
                for c in existing_kb.components
                # description components are type "document" too, and this map is page-keyed
                if c.type == "document" and c.qualified_name.startswith("page.")
            }

        edited_at_raw: Dict[str, str] = dict(manifest.get("edited_at") or {})
        for page_id in sorted(resolved):
            # Both the fetched-presence check and the bytes
            # handed to the extractor ride the ADF value's own artifact. The
            # envelope stays in the tree as the fetched-page audit trail, but
            # nothing here reads it.
            body_path = prepared_path / "pages" / f"{page_id}.adf.json"
            if not body_path.is_file():
                # Not fetched: this run is incremental and the page is
                # unchanged, so its component is carried verbatim. A carried
                # `chunk_count` of None (impossible for a doc space written by
                # this code, possible for a hand-edited object) reads as 0 and
                # logs - never as "unknown", which would leak vectors again.
                carried = carried_by_page.get(page_id)
                if carried is None:
                    logger.warning("%s: page %s has no body and no prior component; skipping",
                        self.space_id, page_id,
                    )
                    continue
                if carried.chunk_count is None:
                    logger.warning("%s: carried component %s has no chunk_count; reading it as 0",
                        self.space_id, carried.id,
                    )
                    carried = carried.model_copy(update={"chunk_count": 0})
                components.append(carried)
                continue

            key = str((manifest.get("collection_of") or {}).get(page_id) or "")
            edited_raw = edited_at_raw.get(page_id)
            meta = DocumentSourceMeta(doc_id=page_id,
                title=titles.get(page_id, page_id),
                collection_key=key,
                parent_id=parents.get(page_id),
                position=positions.get(page_id),
                version=str(resolved[page_id]),
                edited_at=(datetime.fromisoformat(edited_raw) if edited_raw else None),
                url_path=f"/wiki/spaces/{key}/pages/{page_id}",
            )
            result = extractor.extract_all(str(body_path), self.space_id,
                body_path.read_bytes(),
                meta=meta,
                parents=hierarchy.parents,
                titles=titles,
                collections=collections,
                labels=labels.get(page_id, []),
            )
            if result.parse_failed or not result.documents:
                parse_failures += 1
                continue
            (document,) = result.documents
            self.extracted_documents.append(document)
            self.document_references[page_id] = {
                "tokens": list(document.tokens),
                "candidates": [
                    {"name": c.name, "position": c.position}
                    for c in document.service_candidates
                ],
                "endpoints": [
                    {"method": r.method, "path": r.path} for r in document.endpoint_refs
                ],
                "symbols": [r.qualified_name for r in document.symbol_refs],
                "jira_keys": list(document.jira_keys),
                "links": [
                    {"href": r.href, "page_id": r.page_id} for r in document.references
                ],
            }
            for node_type, count in result.unknown_nodes.items():
                unknown_nodes[node_type] = unknown_nodes.get(node_type, 0) + count

            component_id = f"{self.space_id}::{extractor.qualify(page_id)}"
            # One genre mapping per DOCUMENT, reused for each of its chunks -
            # mapping per chunk would let two chunks of one page disagree.
            genres, unmapped = map_genres(document.labels, genre_map)
            self.document_genres[component_id] = genres
            self.document_labels[component_id] = list(document.labels)
            unmapped_labels.update(unmapped)
            page_chunks = chunk_document(document, component_id=component_id)
            chunks.extend(page_chunks)
            components.append(Component(id=component_id,
                type="document",
                name=document.title,
                qualified_name=extractor.qualify(page_id),
                file_path=document.url_path,
                start_line=1,
                language=extractor.name,
                space_id=self.space_id,
                stable_key=extractor.qualify(page_id),
                chunk_count=len(page_chunks),
            ))

        # --- the three typed populations (D1), rebuilt fresh each run ----------
        # `collection_of` has no local today - the page loop reads the manifest
        # map inline (kb_builder.py:370); bind it once here.
        collection_of = {str(k): str(v)
            for k, v in (manifest.get("collection_of") or {}).items()
        }
        contains: Dict[str, List[str]] = {}
        for ckey in sorted(collections):
            attached = [pid for pid in hierarchy.top_level
                if collection_of.get(pid) == ckey
            ]
            if attached:
                contains[f"{self.space_id}::{extractor.qualify_collection(ckey)}"] = [
                    f"{self.space_id}::{extractor.qualify(pid)}" for pid in attached
                ]
        for parent in sorted(hierarchy.children):
            contains[f"{self.space_id}::{extractor.qualify(parent)}"] = [
                f"{self.space_id}::{extractor.qualify(child)}"
                for child in hierarchy.children[parent]
            ]

        described_by = {
            f"{self.space_id}::{extractor.qualify_collection(ckey)}": [
                f"{self.space_id}::{extractor.qualify_description(ckey)}"
            ]
            for ckey in sorted(collections)
            if collections[ckey].description
        }

        merged_blocks = merge_reference_blocks(self.document_references,
            prior_references or {}, resolved,
        )
        references: Dict[str, List[str]] = {}
        for page_id in sorted(resolved):
            block = merged_blocks.get(page_id) or {}
            targets = sorted({
                f"{self.space_id}::{extractor.qualify(str(linked))}"
                for link in (block.get("links") or [])
                for linked in [link.get("page_id")]
                if linked and str(linked) in resolved and str(linked) != page_id
            })
            if targets:
                references[f"{self.space_id}::{extractor.qualify(page_id)}"] = targets

        self.components = components
        if unmapped_labels:
            logger.warning("%s: %d label(s) map to no genre (%s) - still in `labels` "
                "verbatim; the report is how the genre map gets maintained",
                self.space_id,
                len(unmapped_labels),
                ", ".join(sorted(unmapped_labels)),
            )
        unlabelled = sum(1 for pid in resolved if not labels.get(pid))
        metadata = {
            "total_components": len(components),
            "total_edges": 0,
            "language_breakdown": {extractor.name: len(components)},
            "collections": len(collections),
            # description components are type "document" too; this census means PAGES
            "documents": sum(1 for c in components
                if c.type == "document" and c.qualified_name.startswith("page.")
            ),
            "selectors": list(manifest.get("selectors") or []),
            "unlabelled_pages": unlabelled,
            "unmapped_labels": sorted(unmapped_labels),
            "adf_unknown_nodes": unknown_nodes,
            "parse_failures": parse_failures,
            "dropped_non_current": len(manifest.get("dropped_non_current") or {}),
            "ingested_by": manifest.get("ingested_by") or "",
            "contains_edges": sum(len(v) for v in contains.values()),
            "described_by_edges": sum(len(v) for v in described_by.values()),
            "references_edges": sum(len(v) for v in references.values()),
            "max_tree_depth": hierarchy.max_depth,
            "orphan_pages": len(hierarchy.orphans),
        }

        kb = KnowledgeBase(space_id=self.space_id,
            repo_url=self.repo_url,
            commit_sha=self.commit_sha,
            service_name=None,
            package_namespaces=[],
            kind="docs",
            owners=list(owners),
            components=components,
            call_graph={},
            extracted_edges=[],
            handled_by={},
            contains=contains,
            references=references,
            described_by=described_by,
            metadata=metadata,
            created_at=datetime.utcnow(),
        )
        logger.info("Built doc KB for %s: %d collection(s), %d document(s), %d chunk(s)",
            self.space_id,
            metadata["collections"],
            metadata["documents"],
            len(chunks),
        )
        return kb, chunks

    def _resolve_service_name(self, repo_path: Path, exclude_patterns: List[str]
    ) -> ServiceIdentity:
        """The name a caller's URL addresses this space by, from declared evidence.

        Resolved on an incremental run too: a config change can rename a service,
        and a stale name silently stops resolving that space's inbound calls.

        Returns the whole identity rather than the name: the hole
        the ladder skipped (``${SERVICE_NAME}``) is persisted beside the name.
        """
        identity = resolve_service_name(repo_path,
            fallback=repo_name_of(self.space_id),
            exclude_patterns=exclude_patterns,
        )
        logger.info("Service name for %s: %s (evidence: %s)",
            self.space_id,
            identity.name,
            identity.evidence,
        )
        if identity.placeholder:
            logger.info("Service name for %s skipped the placeholder %s (unresolved, kept)",
                self.space_id,
                identity.placeholder,
            )
        return identity

    @classmethod
    def _language_of(cls, path: Path) -> Optional[str]:
        """Return the language for a file path, or None if unsupported.

        Backed by the pluggable language registry, so the set of
        supported languages/extensions tracks whatever extractors are
        registered - no extension map to maintain here.
        """
        return language_of_path(path)

    def _discover_files(self, repo_path: Path, exclude_patterns: List[str]
    ) -> Dict[str, List[Path]]:
        """
        Discover source files by language.

        Args:
            repo_path: Repository root path
            exclude_patterns: Patterns to exclude

        An excluded directory is pruned rather than walked and filtered per file,
        so `node_modules` costs one comparison instead of one per file inside it.
        Names are sorted so discovery order is the repo's, not the
        filesystem's - which is what decides who wins a duplicate route contract.

        Returns:
            Dict mapping language -> list of file paths
        """
        language_files: Dict[str, List[Path]] = {
            lang: [] for lang in language_extensions()
        }

        for dirpath, dirnames, filenames in os.walk(repo_path):
            rel_dir = Path(dirpath).relative_to(repo_path)
            dirnames[:] = sorted(d for d in dirnames
                if not should_exclude(str(rel_dir / d), exclude_patterns)
            )
            for filename in sorted(filenames):
                if should_exclude(str(rel_dir / filename), exclude_patterns):
                    continue
                language = self._language_of(Path(filename))
                if language:
                    language_files[language].append(Path(dirpath) / filename)

        return {k: v for k, v in language_files.items() if v}  # Remove empty languages

    def process_incremental(self,
        repo_path: Path,
        existing_kb: KnowledgeBase,
        changed_files: List["ChangedFile"],
        exclude_patterns: List[str],
        owners: Sequence[str] = (),
        configuration: Optional[SpaceConfiguration] = None,
    ) -> KnowledgeBase:
        """
        Rebuild the knowledge base after an incremental sync.

        Only files reported changed by the connector are re-parsed. Components
        from unchanged files are retained verbatim; components from changed or
        deleted files are dropped and (for changed files) re-extracted. The call
        graph keeps untouched callers' edges as-is, refreshes changed files'
        edges, and prunes any callee that no longer exists.

        Args:
            repo_path: Local working copy at the new commit.
            existing_kb: The previously built KnowledgeBase for this space.
            changed_files: ChangedFile records (need .path, .change_type,
                .old_path, .is_deleted) from the connector's diff.
            exclude_patterns: Directory/file patterns to exclude.
            configuration: The space's configuration rows at the new commit, as
                for `process_repository`.

        Returns:
            The updated KnowledgeBase at self.commit_sha.
        """
        changed_paths: Set[str] = set()
        deleted_paths: Set[str] = set()
        renames: List[tuple[str, str]] = []
        for cf in changed_files:
            # ChangedFile.is_deleted is a property.
            if cf.is_deleted:  # nosemgrep: is-function-without-parentheses
                deleted_paths.add(cf.path)
            else:
                changed_paths.add(cf.path)
            if cf.change_type == "renamed" and cf.old_path:
                deleted_paths.add(cf.old_path)
                renames.append((cf.old_path, cf.path))
        touched = changed_paths | deleted_paths
        self.touched_paths = set(touched)

        id_to_path = {c.id: c.file_path for c in existing_kb.components}
        # A KB built before fixture routes were dropped still carries
        # them; an untouched fixture file's route nodes are shed here, with their
        # HANDLED_BY edges (below), exactly as a fresh parse of the file would.
        # A spec route is left to the OpenAPI pass, which sheds every retained one,
        # re-reads the specs and applies discovery's own fixture rule (`spec/` is
        # where specs live) - judging it here by the code rule miscounted it.
        from lorekeeper.ingestion.openapi_routes import OPENAPI  # imports this module
        fixture_route_ids = {
            c.id for c in existing_kb.components
            if c.type == "route"
            and c.language != OPENAPI
            and c.file_path not in touched
            and is_fixture_path(c.file_path)
        }
        self.routes_in_fixtures_skipped += len(fixture_route_ids)
        retained = [
            c for c in existing_kb.components if c.file_path not in touched and c.id not in fixture_route_ids
        ]

        # Re-extract only the changed files that still exist and are supported.
        self.components = []
        self.edges = []
        self.language_stats = {}
        self._route_ids = set()
        to_reextract: Dict[str, List[Path]] = {}
        for rel_path in changed_paths:
            abs_path = repo_path / rel_path
            if not abs_path.is_file():
                continue
            if should_exclude(rel_path, exclude_patterns):
                continue
            language = self._language_of(abs_path)
            if language:
                to_reextract.setdefault(language, []).append(abs_path)

        for language, files in to_reextract.items():
            self._process_language_files(language, files, repo_path)
        reextracted = list(self.components)

        # Expose the full merged component set so re-extracted callers can
        # resolve callees defined in retained files. A route node is keyed on its
        # HTTP contract rather than on a declaration site, so the same contract can
        # legitimately arrive from both halves (retained from one file, re-extracted
        # from another); keep the fresh one, since it was just parsed.
        # A module directory node has the same property as a route: keyed on
        # the directory, re-emitted by whichever file in it was re-extracted.
        fresh_ids = {c.id for c in reextracted}
        self.components = [
            c for c in retained if not (c.type in ("route", "module") and c.id in fresh_ids)
        ] + reextracted
        # The OpenAPI pass runs in full, as on a full build - a spec's
        # routes are re-read from every document of the checkout, so the retained
        # half sheds what the last pass contributed: its spec route nodes, and the
        # operationIds it stamped on AST routes (copied, never mutated: those are
        # the prior KB's objects). The pass then dedupes against the merged set.
        self.components = [
            c.model_copy(update={"operation_id": None}) if c.operation_id is not None else c
            for c in self.components
            if c.language != OPENAPI
        ]
        self._route_ids = {c.id for c in self.components if c.type == "route"}
        self._process_openapi_documents(repo_path, exclude_patterns)
        # The workload pass, under the full build's condition - no
        # code file in the checkout (the diff alone cannot say). An infra-only repository has nothing to
        # carry, so the prior pass's components are dropped and it runs in full.
        from lorekeeper.ingestion.workloads import WORKLOAD_LANGUAGES
        self.components = [c for c in self.components if c.language not in WORKLOAD_LANGUAGES]
        self.workload_pass_skipped = self._workload_gate(
            self._discover_files(repo_path, exclude_patterns), repo_path
        )
        if self.workload_pass_skipped is None:
            self._process_workloads(repo_path, exclude_patterns)
        # Bindings come from the specs (all re-read) and the re-extracted files
        # only; a spec route bound from an untouched file keeps its resolved
        # handler through the `handled_by` carry below, like any retained route.
        self._bind_spec_operations()

        # Raw edges follow the same retain/re-extract split as components, so both a
        # later re-resolution and the abstraction index below see the whole repo's.
        # A local definition edge has no source component and so no
        # file to split on; it is carried unless this run re-defined the same local,
        # in which case the fresh definition wins.
        fresh_local_definitions = {e.from_name for e in self.edges if e.from_id is None}
        merged_raw_edges = [
            e
            for e in existing_kb.extracted_edges
            if (
                (e.from_id in id_to_path and id_to_path[e.from_id] not in touched)
                or (e.from_id is None and e.from_name not in fresh_local_definitions)
            )
            and e.from_id not in fixture_route_ids
        ]
        # A spec route's binding edge is re-derived by every run (the spec pass runs
        # in full) while the prior one is carried with the spec file - so a HANDLED_BY
        # edge already carried is not added twice, or copies would pile up per run.
        carried_handled_by = {(e.from_id, e.to_name) for e in merged_raw_edges if e.edge_type == "HANDLED_BY"}
        merged_raw_edges += [
            _to_raw_edge(e)
            for e in self.edges
            if not (e.edge_type == "HANDLED_BY" and (e.from_id, e.to_name) in carried_handled_by)
        ]

        fresh_call_graph = self._build_call_graph(merged_raw_edges)
        valid_ids = {c.id for c in self.components}

        # A rename changes every ID in the moved file whenever the language
        # derives its namespace from the path. Without this map those IDs look
        # deleted and every inbound edge from an *unchanged* file is pruned as
        # dangling - unrecoverably, since only the resolved graph is persisted.
        id_remap = self._rename_id_map(existing_kb.components, reextracted, renames)

        merged_call_graph: Dict[str, List[str]] = {}
        # Keep edges from files we did not touch (still trustworthy).
        for caller_id, callees in existing_kb.call_graph.items():
            if id_to_path.get(caller_id) in touched:
                continue
            kept: List[str] = []
            for cid in callees:
                cid = id_remap.get(cid, cid)
                if cid in valid_ids and cid not in kept:
                    kept.append(cid)
            if kept:
                merged_call_graph[caller_id] = kept
        # Add freshly-resolved edges from re-extracted files.
        for caller_id, callees in fresh_call_graph.items():
            bucket = merged_call_graph.setdefault(caller_id, [])
            for cid in callees:
                if cid not in bucket:
                    bucket.append(cid)

        # Recompute language breakdown over the merged component set.
        language_breakdown: Dict[str, int] = {}
        for component in self.components:
            language_breakdown[component.language] = (language_breakdown.get(component.language, 0) + 1
            )

        self._check_seam_referential_integrity()
        # HANDLED_BY follows the same retain/re-extract split as the call graph: a
        # route declared in an untouched file keeps its resolved handler, or the hop
        # would silently vanish on the next unrelated commit. Resolution runs over
        # `self.edges` (this delta only), so the retained half has to be carried.
        self._resolve_handled_by()
        # The spec join re-binds every route with an operationId on every
        # run, retained AST routes included, while those routes' own HANDLED_BY edges
        # are not in this delta. A fresh entry made ONLY of spec-join handlers is
        # therefore unioned with the carried one; a fresh entry with a re-extracted
        # AST edge replaces it, as before.
        ast_fresh = {
            e.from_id
            for e in self.edges
            if e.edge_type == "HANDLED_BY" and (e.from_id, e.to_name) not in self._spec_join_edges
        }
        merged_handled_by: Dict[str, List[str]] = {}
        for route_id, handlers in existing_kb.handled_by.items():
            if route_id in ast_fresh or id_to_path.get(route_id) in touched:
                continue
            kept = [
                id_remap.get(h, h)
                for h in handlers
                if id_remap.get(h, h) in valid_ids
            ]
            if kept and route_id in valid_ids:
                merged_handled_by[route_id] = kept
        for route_id, handlers in self.handled_by.items():
            bucket = merged_handled_by.setdefault(route_id, [])
            bucket.extend(h for h in handlers if h not in bucket)
        self.handled_by = merged_handled_by
        route_ids = {c.id for c in self.components if c.type == "route"}
        self.routes_without_handler = sum(1 for route_id in route_ids if route_id not in self.handled_by
        )
        # CONTAINS / REFERENCES are re-resolved over the merged raw edges rather than
        # carried: exact-name resolution is cheap and deterministic, and a target
        # declared by this commit resolves a reference an untouched file has been
        # making all along (see _resolve_references).
        self._resolve_references(merged_raw_edges)
        self._attach_module_outputs()
        # The env pass follows chains across every file of the space, and a
        # diff names only the changed ones - so the facts are re-read from every
        # Terraform file of the checkout, as the configuration layer is re-read in
        # full: a partial set would read as contracts that went away.
        self.env_facts = self._read_env_facts(repo_path, exclude_patterns)
        self._resolve_env_contracts()
        # A backend key is declared by a `terraform` block that the diff may not
        # have touched, so the prior declaration is carried; a key removed by this
        # commit stays declared until a full build (the incremental path cannot
        # attribute a declaration to a file). Recorded in the design as a boundary.
        self.state_keys |= set(existing_kb.state_keys)
        databases = self._declared_databases(repo_path, exclude_patterns, configuration, prior=existing_kb
        )

        metadata = {
            "total_components": len(self.components),
            "total_edges": sum(len(callees) for callees in merged_call_graph.values()),
            "language_breakdown": language_breakdown,
            "incremental": True,
            "changed_files": len(changed_paths),
            "deleted_files": len(deleted_paths),
            # Both count what THIS run parsed, so on an incremental build they
            # describe the delta - `incremental` above says which.
            "file_count": self.files_parsed,
            "discovered_file_count": sum(len(f) for f in to_reextract.values()),
            "parse_failures": self.parse_failures,
            "renamed_components": len(id_remap),
            "route_components": len(route_ids),
            "handled_by_edges": sum(len(v) for v in self.handled_by.values()),
            "routes_without_handler": self.routes_without_handler,
            "routes_in_fixtures_skipped": self.routes_in_fixtures_skipped,
            "unresolved_seam_endpoints": dict(self.unresolved_seam_endpoints),
            **self._infra_metadata(),
            "datasources_unparsed": dict(sorted(self.datasources_unparsed.items())),
            **self._openapi_metadata(),
            **self._workload_metadata(),
        }

        identity = self._resolve_service_name(repo_path, exclude_patterns)
        kb = KnowledgeBase(space_id=self.space_id,
            repo_url=self.repo_url,
            commit_sha=self.commit_sha,
            service_name=identity.name,
            service_name_placeholder=identity.placeholder,
            package_namespaces=self._declared_package_namespaces(),
            kind=self._space_kind(),
            owners=list(owners),
            state_keys=sorted(self.state_keys),
            topics=self._declared_topics(),
            gateways=self._declared_identities("gateway"),
            hostnames=self._declared_identities("hostname"),
            provisions=self._declared_identities("service"),
            databases=databases,
            databases_provisioned=self._declared_identities("database"),
            namespaces=self._declared_identities("namespace"),
            components=self.components,
            call_graph=merged_call_graph,
            extracted_edges=merged_raw_edges,
            handled_by=self.handled_by,
            contains=self.contains,
            references=self.references,
            imports=self.imports,
            metadata=metadata,
            created_at=datetime.utcnow(),
        )

        logger.info("Incremental rebuild for %s: %d changed, %d deleted -> %d components, %d call edges",
            self.space_id,
            len(changed_paths),
            len(deleted_paths),
            len(kb.components),
            len(merged_call_graph),
        )
        return kb

    def merge_client_calls(self, prior_calls: Iterable[ClientCall], existing_kb: KnowledgeBase
    ) -> List[ClientCall]:
        """This space's **complete** outbound call set after an incremental rebuild.

        Same retain/re-extract split as the components and the call graph: a call
        whose caller lives in an untouched file is still made, and one from a
        touched file is whatever this run just parsed. Without the split an
        incremental run re-linked from the previous build's calls and resurrected
        edges for calls the commit had deleted.

        `prior_calls` are read back off this space's own edge shard, which is the
        only persisted record of the calls it makes.
        """
        id_to_path = {c.id: c.file_path for c in existing_kb.components}
        retained = [
            call for call in prior_calls
            if id_to_path.get(call.caller_component_id or "") not in self.touched_paths
        ]
        return retained + list(self.client_calls)

    def merge_module_sources(self, prior: Iterable[ModuleSource], existing_kb: KnowledgeBase
    ) -> List[ModuleSource]:
        """This space's complete module-source set after an incremental rebuild.

        Same retain/re-extract split as `merge_client_calls`: a record whose calling
        block lives in an untouched file is still made; one from a touched file is
        whatever this run re-extracted.
        """
        id_to_path = {c.id: c.file_path for c in existing_kb.components}
        fresh = {r.caller_component_id for r in self.module_sources}
        kept = [r for r in prior
                if r.caller_component_id not in fresh
                and id_to_path.get(r.caller_component_id or "") not in self.touched_paths]
        return kept + list(self.module_sources)

    def merge_remote_states(self, prior: Iterable[RemoteState], existing_kb: KnowledgeBase
    ) -> List[RemoteState]:
        """This space's complete remote-state read set after an incremental rebuild."""
        id_to_path = {c.id: c.file_path for c in existing_kb.components}
        fresh = {r.caller_component_id for r in self.remote_states}
        kept = [r for r in prior
                if r.caller_component_id not in fresh
                and id_to_path.get(r.caller_component_id or "") not in self.touched_paths]
        return kept + list(self.remote_states)

    def merge_topic_uses(self, prior: Iterable[TopicUse], existing_kb: KnowledgeBase
    ) -> List[TopicUse]:
        """This space's complete publish / consume set after an incremental rebuild."""
        id_to_path = {c.id: c.file_path for c in existing_kb.components}
        fresh = {u.caller_component_id for u in self.topic_uses}
        kept = [u for u in prior
                if u.caller_component_id not in fresh
                and id_to_path.get(u.caller_component_id or "") not in self.touched_paths]
        return kept + list(self.topic_uses)

    def _attach_module_outputs(self) -> None:
        """Give each module-source record the outputs read through its call (TD21).

        Collected per file during extraction and attached here, because the reads
        can sit in any file of the calling directory while the record comes from the
        one that declares the call.
        """
        for record in self.module_sources:
            record.outputs = list(self._module_outputs.get(record.caller_qualified_name, []))

    @property
    def symbol_imports(self) -> List[SymbolImport]:
        """What this space imports, as the cross-space resolver's input."""
        return imports_from_edges(self.space_id, self.edges, self.components)

    def merge_symbol_imports(self, prior_imports: Iterable[SymbolImport], existing_kb: KnowledgeBase
    ) -> List[SymbolImport]:
        """This space's **complete** import set after an incremental rebuild.

        Same retain/re-extract split as ``merge_client_calls``: an import in an
        untouched file is still made, and one from a touched file is whatever this
        run parsed - so a deleted import stops producing an edge.
        """
        id_to_path = {c.id: c.file_path for c in existing_kb.components}
        retained = [
            record for record in prior_imports
            if id_to_path.get(record.importer_component_id or "") not in self.touched_paths
        ]
        return retained + self.symbol_imports

    @staticmethod
    def _rename_id_map(old_components: List[Component],
        new_components: List[Component],
        renames: List[tuple[str, str]],
    ) -> Dict[str, str]:
        """
        Map each pre-rename component ID to its post-rename ID.

        Matching is on ``stable_key``, which excludes the file
        path and so is unchanged by the move; the match is scoped to the one
        (old_path, new_path) pair the connector reported, and only accepted when
        the key is unambiguous on both sides.
        """
        remap: Dict[str, str] = {}
        for old_path, new_path in renames:
            old_by_key: Dict[str, List[Component]] = {}
            for comp in old_components:
                if comp.file_path == old_path and comp.stable_key:
                    old_by_key.setdefault(comp.stable_key, []).append(comp)
            new_by_key: Dict[str, List[Component]] = {}
            for comp in new_components:
                if comp.file_path == new_path and comp.stable_key:
                    new_by_key.setdefault(comp.stable_key, []).append(comp)
            for key, olds in old_by_key.items():
                news = new_by_key.get(key, [])
                if len(olds) == 1 and len(news) == 1 and olds[0].id != news[0].id:
                    remap[olds[0].id] = news[0].id
        return remap

    def _process_language_files(self, language: str, files: List[Path], repo_root: Path
    ) -> None:
        """
        Process all files for a given language.

        Args:
            language: Programming language
            files: List of file paths
            repo_root: Repository root for relative path calculation
        """
        extractor = ASTExtractor(language)
        self.language_stats[language] = 0

        # The language may veto files its own rules silence - OpenTofu's `main.tofu`
        # beside `main.tf`. Applied here, per language, rather than in
        # discovery, so the rule lives with the grammar that has it.
        for file_path in extractor.filter_files(files):
            try:
                # Read file content
                with open(file_path, 'rb') as f:
                    source_code = f.read()

                # Get relative path
                rel_path = str(file_path.relative_to(repo_root))

                # One AST walk yields components, call edges *and* service seams;
                # the KB builder resolves CALLS targets in
                # _build_call_graph and the cross-repo linker joins the seams.
                result = extractor.extract_all(rel_path, self.space_id, source_code
                )
                if result.parse_failed:
                    self.parse_failures += 1
                    continue
                if result.parse_degraded:
                    self.degraded_files += 1
                if is_fixture_path(rel_path):
                    self._drop_fixture_routes(result)

                accepted = self._accept_components(result.components)
                self.components.extend(accepted)
                self.edges.extend(result.edges)
                self.language_stats[language] += len(accepted)
                self.routes.extend(result.routes)
                self.client_calls.extend(result.client_calls)
                self.module_sources.extend(result.module_sources)
                self.remote_states.extend(result.remote_states)
                self.topic_uses.extend(result.topic_uses)
                if result.env_facts is not None:
                    self.env_facts.merge(result.env_facts)
                self.datasource_uses.extend(result.datasource_uses)
                self.operation_bindings.extend(result.operation_bindings)
                self.state_keys.update(result.state_keys)
                for call_qn, outputs in result.module_outputs.items():
                    known = self._module_outputs.setdefault(call_qn, [])
                    known.extend(o for o in outputs if o not in known)
                self.files_parsed += 1

            except Exception as e:
                self.parse_failures += 1
                logger.warning(f"Failed to process {file_path}: {e}")

    def _drop_fixture_routes(self, result: ExtractionResult) -> None:
        """Strip the HTTP contract seams from one fixture file's result.

        A route a mock server in ``test/`` registers is what the test needs, not what
        the service serves - and as a route node it took the contract's id from the
        real declaration (an AST route beats a spec route on dedupe). So the file's
        route components, ``Route`` records and route ``HANDLED_BY`` edges go, as do
        its operation bindings (a mock handler bound to the spec's operationId is
        the same claim). Everything else stays: the test's functions and classes are
        still components, and its client calls are still calls - a test is a caller.
        """
        route_ids = {c.id for c in result.components if c.type == "route"}
        self.routes_in_fixtures_skipped += len(result.routes)
        result.components = [c for c in result.components if c.type != "route"]
        result.routes = []
        result.edges = [
            e for e in result.edges if not (e.edge_type == "HANDLED_BY" and e.from_id in route_ids)
        ]
        result.operation_bindings = []

    def _process_openapi_documents(self, repo_path: Path, exclude_patterns: list[str]) -> None:
        """Add the routes the repository's OpenAPI / Swagger documents declare.

        Runs after the language walk, so an AST route of the same contract is already
        accepted and **wins**: the spec's node is dropped - by ``_accept_components``
        when the declared paths agree, and by ``(method, normalize_path(path))`` when
        only the parameter syntax differs (``:id`` / ``<int:id>`` / ``{id}``) - and the
        AST node gains the spec's ``operation_id`` (when it has none), which the
        spec-join then binds through the AST node's id. Only a
        newly accepted node adds a ``Route`` record - an AST route already produced
        its own. A spec route has no handler (``handler_qualified_name=""``), which
        the linker's ``Route.from_component`` already accepts.
        """
        # Imported here: the reader imports `should_exclude` from this module.
        from lorekeeper.ingestion.openapi_routes import (
            OPENAPI,
            discover_openapi_documents,
            read_openapi_routes,
        )

        notes: list[str] = []
        fixtures: list[Path] = []
        documents = discover_openapi_documents(repo_path, exclude_patterns, notes=notes, fixtures=fixtures)
        # A spec under a fixture path is a mock's, not this service's
        # contract - not read into the KB, only counted.
        for path in fixtures:
            rel_path = path.relative_to(repo_path).as_posix()
            try:
                skipped = read_openapi_routes(rel_path, path.read_bytes(), self.space_id, repo_root=repo_path)
            except OSError:
                continue
            self.routes_in_fixtures_skipped += len(skipped.routes)
        position = {c.id: i for i, c in enumerate(self.components) if c.type == "route"}
        # One node per wire contract: an AST route and a spec route that spell the
        # parameter differently (`/orders/:id`, `/orders/<int:id>`, `/orders/{id}`)
        # have different ids but one normalised shape, and two nodes made every
        # inbound edge an indistinguishable-route tie. The AST route wins.
        ast_by_shape: dict[tuple[str, str], str] = {}
        for c in self.components:
            if c.type == "route" and c.language != OPENAPI:
                shape = _route_shape(c.name)
                if shape is not None:
                    ast_by_shape.setdefault(shape, c.id)
        for path in documents:
            rel_path = path.relative_to(repo_path).as_posix()
            try:
                data = path.read_bytes()
            except OSError as err:
                notes.append(f"{rel_path}: unreadable ({err})")
                continue
            spec = read_openapi_routes(rel_path, data, self.space_id, repo_root=repo_path)
            self.openapi_documents += 1
            self.openapi_skipped_refs += spec.skipped_refs
            notes.extend(spec.notes)
            # A spec operation whose shape an AST route already has binds through
            # the AST route's id; its own node and Route record are dropped below.
            onto_ast: dict[str, str] = {}
            for component in spec.components:
                shape = _route_shape(component.name)
                target = ast_by_shape.get(shape) if shape is not None else None
                if target is not None and target != component.id and target in position:
                    onto_ast[component.id] = target
            for route_id, operation_id in spec.operation_ids.items():
                self.spec_operation_ids.setdefault(onto_ast.get(route_id, route_id), operation_id)
            self.operation_bindings.extend(spec.bindings)

            accepted = self._accept_components(
                [c for c in spec.components if c.id not in onto_ast]
            )
            accepted_ids = {c.id for c in accepted}
            for component in spec.components:
                if component.id in accepted_ids:
                    continue
                index = position.get(onto_ast.get(component.id, component.id))
                if index is None or component.operation_id is None:
                    continue
                existing = self.components[index]
                if existing.operation_id is None:
                    self.components[index] = existing.model_copy(
                        update={"operation_id": component.operation_id}
                    )
                    self.openapi_routes += 1
            for component in accepted:
                position[component.id] = len(self.components)
                self.components.append(component)
            self.openapi_routes += len(accepted)
            if accepted:
                self.language_stats[OPENAPI] = self.language_stats.get(OPENAPI, 0) + len(accepted)
            self.routes.extend(r for r in spec.routes if r.route_component_id in accepted_ids)
        for note in notes:
            logger.info("%s: OpenAPI: %s", self.space_id, note)

    def _workload_gate(self, language_files: dict[str, list[Path]], repo_path: Path
    ) -> str | None:
        """Why the workload pass is skipped, or None when it runs (final review).

        It runs for a space with no *code* file: a discovered language file that is
        not Terraform and not under a fixture path or a tooling directory
        (``scripts/``, ``bin/``, ``hack/``, ``tools/``). A Terraform + Helm repository,
        or a chart repository with a release script, is still a deployment repository.
        """
        code = sorted(
            rel
            for language, files in language_files.items()
            if language != TERRAFORM_LANGUAGE
            for rel in (f.relative_to(repo_path).as_posix() for f in files)
            if not is_fixture_path(rel, names=FIXTURE_DIR_NAMES | TOOLING_DIR_NAMES)
        )
        if not code:
            return None
        return f"{len(code)} code files, e.g. {code[0]}"

    def _process_workloads(self, repo_path: Path, exclude_patterns: list[str]) -> None:
        """Add the resources a repository's Kubernetes manifests, Helm charts and
        compose files declare.

        Run only for a space with no code file (``_workload_gate``), where they are
        the whole of what the space provisions; a code repository's own manifests already resolve its
        holes through its configuration rows. Components go through
        ``_accept_components`` like every other; the contracts wait for
        ``_resolve_env_contracts``, which merges them into the space's.
        """
        # Imported here: the reader imports `should_exclude` from this module.
        from lorekeeper.ingestion.workloads import WorkloadFacts, read_workloads

        try:
            facts = read_workloads(repo_path, self.space_id, exclude_patterns)
        except Exception as e:  # noqa: BLE001 - the reader is pure; a bug costs the pass only
            logger.warning(f"Workloads for {self.space_id} not read: {e}")
            facts = WorkloadFacts(read_failures=1)
        accepted = self._accept_components(facts.components)
        self.components.extend(accepted)
        for component in accepted:
            self.language_stats[component.language] = (
                self.language_stats.get(component.language, 0) + 1
            )
        self.workload_components = len(accepted)
        self.workload_facts = facts

    def _workload_metadata(self) -> dict[str, int | str | None]:
        facts = self.workload_facts
        return {
            "workload_pass_skipped": self.workload_pass_skipped,
            "workload_components": self.workload_components,
            "workload_contracts": len(facts.contracts) if facts is not None else 0,
            "workload_read_failures": facts.read_failures if facts is not None else 0,
            "workload_duplicates": facts.duplicates if facts is not None else 0,
        }

    def _openapi_metadata(self) -> dict[str, int]:
        return {
            "openapi_documents": self.openapi_documents,
            "openapi_routes": self.openapi_routes,
            "openapi_skipped_refs": self.openapi_skipped_refs,
            "openapi_bindings": self.openapi_bindings,
            "openapi_bindings_unmatched": self.openapi_bindings_unmatched,
        }

    def _bind_spec_operations(self) -> None:
        """A ``HANDLED_BY`` edge from each spec-declared route to its handler.

        Runs after the OpenAPI pass and before ``_resolve_handled_by``, which resolves
        these edges exactly as it resolves the language walk's. For each route with
        an operationId (``spec_operation_ids``):

        * every ``OperationBinding`` for that operationId - a handler map in code, a
          connexion ``operationId`` / router controller - is an edge to its handler;
        * with none, the one ``method`` / ``function`` component whose simple name
          *is* the operationId (a generated interface's method) is; two or more are
          a tie, and a tie binds nothing - a wrong handler is worse than none.

        A binding whose operationId no spec route declares is dropped and counted in
        ``openapi_bindings_unmatched``; edges added are counted in
        ``openapi_bindings``.
        """
        by_operation: dict[str, list[str]] = {}
        for binding in self.operation_bindings:
            handlers = by_operation.setdefault(binding.operation_id, [])
            if binding.handler_qualified_name not in handlers:
                handlers.append(binding.handler_qualified_name)
        declared = set(self.spec_operation_ids.values())
        self.openapi_bindings_unmatched = sum(
            1 for binding in self.operation_bindings if binding.operation_id not in declared
        )
        if not self.spec_operation_ids:
            return

        named: dict[str, set[str]] = {}
        route_names: dict[str, str] = {}
        for component in self.components:
            if component.type in ("method", "function"):
                named.setdefault(component.name, set()).add(component.qualified_name)
            elif component.type == "route":
                route_names[component.id] = component.qualified_name
        existing = {(e.from_id, e.to_name) for e in self.edges if e.edge_type == "HANDLED_BY"}

        for route_id, operation_id in sorted(self.spec_operation_ids.items()):
            route_name = route_names.get(route_id)
            if route_name is None:
                continue
            bound = by_operation.get(operation_id)
            if bound is not None:
                handlers = bound
            else:
                candidates = named.get(operation_id, set())
                handlers = sorted(candidates) if len(candidates) == 1 else []
            for handler in handlers:
                if (route_id, handler) in existing:
                    continue
                existing.add((route_id, handler))
                self._spec_join_edges.add((route_id, handler))
                self.edges.append(ExtractedEdge(route_name, handler, "HANDLED_BY", from_id=route_id))
                self.openapi_bindings += 1

    def _accept_components(self, components: List[Component]) -> List[Component]:
        """Drop a route node already contributed by another file.

        A route component is keyed on its HTTP contract, not on a declaration site,
        so two files in one space that register the same method+path describe **one**
        endpoint. Appending both would put a duplicate ID in the component set -
        which is a silent overwrite in every ID-keyed map downstream, the failure
        mode unique IDs prevent for overloads. Both routes' ``HANDLED_BY`` edges are
        still emitted, so a contract served by two handlers shows up as a node with
        two handlers rather than as a lost declaration.

        Infra adds two more site-neutral shapes. A ``module`` directory node is keyed
        on its directory and emitted by every file in it (TD19): one node, exactly as
        a route. An infra declaration (``resource "aws_vpc" "main"`` twice in one
        directory) is a Terraform error the source will not apply; it is kept as one
        node and **counted** in ``duplicate_declarations``, because a duplicate id
        silently overwrites itself in every id-keyed map downstream.

        Callables are still not checked: a duplicate *callable* ID would be a bug in
        the discriminator and must stay visible rather than being quietly swallowed.
        """
        accepted: List[Component] = []
        for component in components:
            if component.type == "route":
                if component.id in self._route_ids:
                    continue
                self._route_ids.add(component.id)
            elif component.type == "module":
                if component.id in self._module_ids:
                    continue
                self._module_ids.add(component.id)
            elif component.type in INFRA_COMPONENT_TYPES:
                if component.id in self._infra_ids:
                    self.duplicate_declarations += 1
                    logger.warning("%s: %s is declared more than once in its module directory; "
                        "keeping the first declaration",
                        self.space_id, component.qualified_name,
                    )
                    continue
                self._infra_ids.add(component.id)
            accepted.append(component)
        return accepted

    def _resolve_references(self, edges: Optional[Iterable[Any]] = None) -> None:
        """Resolve CONTAINS and REFERENCES edges into the KB's typed maps.

        Exact qualified-name match only, like ``_resolve_handled_by`` and for the
        same reason: the target name was produced by the same code that named the
        component (the directory-qualified Terraform address), so an exact match is
        guaranteed when the target exists - and a simple-name fallback would let
        ``var.name`` in one module bind to ``var.name`` in another. What resolves
        to nothing is counted in ``unresolved_references``, never guessed.

        A reference through a local is contracted (TD14): a ``locals`` block emits
        one definition edge per local with no source component, and a reference to
        ``<dir>.local.X`` is replaced by X's own targets, transitively and bounded
        by ``MAX_LOCAL_CONTRACTION_DEPTH``. Locals are constants, constants are not
        nodes, and the dependency they carry still lands where it belongs. The raw
        edges keep the local visible, so the contraction is auditable after the fact.

        ``edges`` defaults to this build's own; the incremental path passes the
        merged raw list, because an exact-match resolution over the whole space is
        cheap and deterministic - re-resolving is both affordable and more correct
        than carrying a map whose targets may have arrived since.
        """
        edge_list = list(self.edges if edges is None else edges)
        by_qualified: Dict[str, str] = {}
        for component in sorted(self.components, key=lambda c: c.id):
            by_qualified.setdefault(component.qualified_name, component.id)

        local_definitions: Dict[str, List[str]] = {}
        for edge in edge_list:
            if edge.edge_type == "REFERENCES" and edge.from_id is None:
                local_definitions.setdefault(edge.from_name, []).append(edge.to_name)

        def expand(name: str, depth: int, seen: Set[str]) -> Iterator[str]:
            if name not in local_definitions:
                yield name
                return
            if depth >= MAX_LOCAL_CONTRACTION_DEPTH or name in seen:
                return
            seen.add(name)
            for target in local_definitions[name]:
                yield from expand(target, depth + 1, seen)

        contains: Dict[str, List[str]] = {}
        references: Dict[str, List[str]] = {}
        imports: Dict[str, List[str]] = {}
        unresolved = 0
        for edge in edge_list:
            if edge.from_id is None or edge.edge_type not in ("CONTAINS", "REFERENCES", "IMPORTS"):
                continue
            if edge.edge_type == "IMPORTS":
                # Most imports name platform symbols that will never be components
                # here, so a miss is the norm, not an unresolved reference.
                to_id = by_qualified.get(edge.to_name)
                if to_id is not None and to_id != edge.from_id:
                    ids = imports.setdefault(edge.from_id, [])
                    if to_id not in ids:
                        ids.append(to_id)
                continue
            if edge.edge_type == "CONTAINS":
                bucket, targets = contains, [edge.to_name]
            else:
                bucket, targets = references, list(expand(edge.to_name, 0, set()))
            for target in targets:
                to_id = by_qualified.get(target)
                if to_id is None:
                    unresolved += 1
                    continue
                if to_id == edge.from_id:
                    continue
                ids = bucket.setdefault(edge.from_id, [])
                if to_id not in ids:
                    ids.append(to_id)

        # `module.x.<out>` reaches through a LOCAL call to the called
        # module's output node. Second pass, because it needs the call's own
        # REFERENCES edge to the directory node from the first. A call whose source
        # is another space resolves nothing here - the linker carries its outputs as
        # evidence - so a miss is not counted as an unresolved reference.
        comp_by_id = {c.id: c for c in self.components}
        for edge in edge_list:
            if edge.edge_type != "REFERENCES_OUTPUT" or edge.from_id is None:
                continue
            call_qn, _, output_name = edge.to_name.rpartition(".")
            call_id = by_qualified.get(call_qn)
            if call_id is None:
                continue
            directories = [
                comp_by_id[t] for t in references.get(call_id, []) if comp_by_id.get(t) is not None
            ]
            for directory in directories:
                if directory.type != "module":
                    continue
                prefix = "" if directory.qualified_name == "[root]" else directory.qualified_name + "."
                output_id = by_qualified.get(f"{prefix}output.{output_name}")
                if output_id is None or output_id == edge.from_id:
                    continue
                ids = references.setdefault(edge.from_id, [])
                if output_id not in ids:
                    ids.append(output_id)

        self.contains = contains
        # Sorted, as the doc tier writes its references: two runs, one byte sequence.
        self.references = {key: sorted(ids) for key, ids in references.items()}
        self.imports = {key: sorted(ids) for key, ids in imports.items()}
        self.unresolved_references = unresolved

    def _resolve_env_contracts(self) -> None:
        """Resolve the environment contracts from the merged facts.

        The sibling of ``_resolve_references`` and run after it, with the same
        exact-name rule and the same depth bound through locals (TD14). Re-run by the
        ingest after a plan overlay lands, because the overlay's instance keys
        are one of the three places an instance may come from; the components carry
        the overlay, so a re-run is all it takes.
        """
        # Imported here, not at the top: the resolver uses the configuration tier's
        # secret rule (U2), and that tier imports this module's `should_exclude`.
        from lorekeeper.ingestion.env_contracts import resolve_env_contracts

        try:
            self.env_contracts = resolve_env_contracts(
                self.env_facts,
                self.components,
                space_id=self.space_id,
                commit_sha=self.commit_sha,
                max_depth=MAX_LOCAL_CONTRACTION_DEPTH,
            )
        except Exception as e:  # noqa: BLE001 - a resolver bug must not fail the build
            # Fix round 1: the KB is complete without the contracts; an empty object
            # with the failure counted says so, instead of a failed ingest.
            logger.warning(f"Environment contracts for {self.space_id} not resolved: {e}")
            self.env_contracts = SpaceEnvContracts(
                space_id=self.space_id,
                commit_sha=self.commit_sha,
                read_failures=self.env_facts.failures + 1,
            )
        if self.workload_facts is not None:
            facts = self.workload_facts
            self.env_contracts = self.env_contracts.model_copy(update={
                "rows": [*self.env_contracts.rows, *facts.contracts],
                "unresolved_chains": self.env_contracts.unresolved_chains
                + facts.unresolved_chains,
                "read_failures": self.env_contracts.read_failures + facts.read_failures,
            })
        # Here, not in each caller: every pass that re-resolves the contracts - the
        # full build, the incremental one and the re-run after a plan overlay - must
        # refresh the names search reads off the components, or the two would drift.
        self._fold_component_variables()

    def _fold_component_variables(self, components: Optional[List[Component]] = None) -> int:
        """Write the variable names each component uses onto it.

        ``components`` defaults to the builder's own list; the ingest passes the
        knowledge base's after a plan overlay, because the KB holds its own list and
        the fold replaces (copy-on-write) rather than mutates - see ``fold_variables``.
        """
        target = self.components if components is None else components
        return fold_variables(target, self.env_contracts, self.client_calls)

    def _read_env_facts(self, repo_path: Path, exclude_patterns: List[str]) -> TerraformEnvFacts:
        """Every Terraform file's environment facts, read off the checkout."""
        facts = TerraformEnvFacts()
        for language, files in self._discover_files(repo_path, exclude_patterns).items():
            if language != TERRAFORM_LANGUAGE:
                continue
            extractor = ASTExtractor(language)
            for file_path in extractor.filter_files(files):
                try:
                    result = extractor.extract_all(
                        str(file_path.relative_to(repo_path)),
                        self.space_id,
                        file_path.read_bytes(),
                    )
                except Exception as e:  # noqa: BLE001 - one bad file must not abort the pass
                    logger.warning(f"Failed to read environment facts from {file_path}: {e}")
                    continue
                if result.env_facts is not None:
                    facts.merge(result.env_facts)
        return facts

    def _resolve_handled_by(self) -> None:
        """Resolve each route's HANDLED_BY edge to its handler component.

        Matching is on the **exact qualified name**, with no simple-name fallback of
        the kind ``_resolve_callee`` needs for call sites. That is deliberate: a
        route's handler name is produced by the same ``qualify()`` call that named
        the handler component, so an exact match is guaranteed when the
        handler exists - and a fallback would let an inline anonymous handler, named
        after its own route (``get_root``), bind to some unrelated ``get_root``
        elsewhere in the repo. A wrong handler is worse than a missing one.

        A route whose handler does not resolve gets **no** ``HANDLED_BY`` entry.
        That is the honest answer for an inline anonymous Express callback: the
        endpoint exists and is addressable, and there simply is no component to
        point at. It is counted in ``routes_without_handler`` so the gap is
        reported rather than inferred from an absence.
        """
        by_qualified: Dict[str, List[str]] = {}
        for component in self.components:
            by_qualified.setdefault(component.qualified_name, []).append(component.id)
        # Sorted so an overloaded handler binds to the same component every run.
        for ids in by_qualified.values():
            ids.sort()

        self.handled_by = {}
        for edge in self.edges:
            if edge.edge_type != "HANDLED_BY" or not edge.from_id:
                continue
            handlers = by_qualified.get(edge.to_name)
            if not handlers:
                continue
            bucket = self.handled_by.setdefault(edge.from_id, [])
            if handlers[0] not in bucket:
                bucket.append(handlers[0])

        route_ids = {c.id for c in self.components if c.type == "route"}
        self.routes_without_handler = sum(1 for route_id in route_ids if route_id not in self.handled_by
        )
        if self.routes_without_handler:
            logger.info("%s: %d/%d route(s) have no named handler component (inline "
                "anonymous callbacks). The route node and any CALLS_REMOTE edge "
                "into it are still traversable; only the HANDLED_BY hop is absent.",
                self.space_id,
                self.routes_without_handler,
                len(route_ids),
            )

    def _check_seam_referential_integrity(self) -> None:
        """Bind each seam endpoint to a component ID, and count the ones that miss.

        A route's handler and a client call's caller are both meant to *be*
        components - that is what makes ``CALLS_REMOTE`` traversable. When one is
        absent the edge dangles, and neither the linker nor the MCP server checks,
        so the count has to be produced here or the failure is silent.

        This space is also the only place the binding can be done cheaply and
        correctly. The linker used to build its edge endpoints as
        ``f"{space_id}::{qualified_name}"``, which is not a component ID as soon as
        the extractor appends anything - a signature discriminator is added so
        overloads do not collide, and every synthesized endpoint then dangles.
        Resolving here binds the real ``Component.id`` while the components are
        still in memory, keyed on the ``qualified_name`` *field* rather than on the
        shape of the ID, so it holds under any ID scheme.

        MERGE NOTE: ``route_handlers`` no longer counts routes whose
        *handler* is missing. Since routes are first-class nodes, a route seam's
        ``CALLS_REMOTE`` endpoint is the **route** component, not the handler - so
        what would dangle is a route with no route component, which is checked here
        as a live invariant (and is structurally impossible: the same walk that
        emitted the record emitted the node and stamped its ID). The
        inline-anonymous-handler case that used to land here - 7 of them in
        train-ticket's ``ts-ticket-office-service/bin/router.js`` - has moved to
        ``routes_without_handler``, because an absent second hop is not a dangling
        edge and counting it as one made a framework idiom look like data loss.
        """
        ids_by_name: Dict[str, List[str]] = {}
        for component in self.components:
            ids_by_name.setdefault(component.qualified_name, []).append(component.id)
        # Sorted so an overloaded name binds to the same component on every run.
        for ids in ids_by_name.values():
            ids.sort()

        for route in self.routes:
            bound = ids_by_name.get(route.handler_qualified_name)
            route.handler_component_id = bound[0] if bound else None
        for call in self.client_calls:
            bound = ids_by_name.get(call.caller_qualified_name)
            call.caller_component_id = bound[0] if bound else None
        for use in self.topic_uses:
            bound = ids_by_name.get(use.caller_qualified_name)
            use.caller_component_id = bound[0] if bound else None

        known = set(ids_by_name)
        component_ids = {c.id for c in self.components}
        # The route seam's edge endpoint is its own node, so this is what would
        # dangle - not the handler (see the MERGE NOTE above).
        unresolved_routes = [
            r
            for r in self.routes
            if not r.route_component_id or r.route_component_id not in component_ids
        ]
        unresolved_calls = [
            c for c in self.client_calls if c.caller_qualified_name not in known
        ]
        self.unresolved_seam_endpoints = {
            "route_handlers": len(unresolved_routes),
            "call_callers": len(unresolved_calls),
        }
        if unresolved_routes or unresolved_calls:
            logger.warning("%s: %d/%d routes and %d/%d client-call callers do not "
                "resolve to a component; those seams would produce dangling edges. "
                "First unresolved route: %s",
                self.space_id,
                len(unresolved_routes),
                len(self.routes),
                len(unresolved_calls),
                len(self.client_calls),
                unresolved_routes[0].qualified_name if unresolved_routes else "-",
            )

    @staticmethod
    def build_resolution_index(components: List[Component],
    ) -> tuple[Dict[str, List[Component]], Dict[str, List[Component]]]:
        """
        Build the ``(by_qualified, by_simple)`` indexes ``_resolve_callee`` needs.

        Both are list-valued: a qualified name identifies an *overload set*, not
        a component, so a dict keyed by qualified name silently keeps only the
        last definition.

        Only ``CALLEE_TYPES`` are indexed: every namespace is a
        ``module`` node whose simple name is its last segment, and a call to
        ``min(...)`` must not land on the module ``x.min`` by the unique-simple-name
        rung. The index is what makes that impossible rather than a per-rung check.
        """
        by_qualified: Dict[str, List[Component]] = {}
        by_simple: Dict[str, List[Component]] = {}
        for comp in components:
            if comp.type not in CALLEE_TYPES:
                continue
            by_qualified.setdefault(comp.qualified_name, []).append(comp)
            by_simple.setdefault(comp.name, []).append(comp)
        return by_qualified, by_simple

    def _build_call_graph(self, abstraction_edges: Optional[Iterable] = None
    ) -> Dict[str, List[str]]:
        """
        Build call graph from extracted edges with globally namespaced IDs.

        Callers are identified by the ``from_id`` the extractor stamped on the
        edge (their qualified name is not unique across overloads). Callees are
        emitted as bare, last-segment symbols (``add``, ``makeSound``), so
        resolution is centralized and language-agnostic in ``_resolve_callee``.

        ``abstraction_edges`` is where the ``IMPLEMENTS`` edges are read from. It
        defaults to this run's own edges; the incremental path passes the *merged*
        list, or a re-extracted caller would lose the hop whenever the abstraction
        it calls through was declared in a file this commit did not touch.

        Returns:
            Adjacency list: {caller_id -> [callee_ids]}
        """
        call_graph: Dict[str, List[str]] = {}

        comp_by_id: Dict[str, Component] = {c.id: c for c in self.components}
        by_qualified, by_simple = self.build_resolution_index(self.components)
        implementors = self.build_implementor_index(self.edges if abstraction_edges is None else abstraction_edges
        )

        for edge in self.edges:
            if edge.edge_type != "CALLS":
                continue

            caller = comp_by_id.get(edge.from_id) if edge.from_id else None
            if caller is None:
                # Edge from a caller this build does not know about.
                continue

            to_id = self._resolve_callee(edge.to_name,
                caller,
                by_qualified,
                by_simple,
                edge.to_arity,
                edge.to_receiver,
                edge.to_receiver_type,
                implementors,
            )
            if not to_id:
                logger.debug("Unresolved call from %s to %s", edge.from_name, edge.to_name)
                continue

            call_graph.setdefault(caller.id, [])
            if to_id not in call_graph[caller.id]:
                call_graph[caller.id].append(to_id)

        return call_graph

    @staticmethod
    def build_implementor_index(edges: Iterable) -> Dict[str, List[str]]:
        """``abstraction simple name -> [implementor qualified names]``: ``extends*`` then
        ``IMPLEMENTS``, so a call landing on a supertype reaches the subtype's implementors.

        Keyed on the simple name because that is what an extractor writes on the
        edge and what a candidate's declaring type is. Two same-named abstractions
        in one space therefore share a key - and resolution reads a key with more
        than one implementor as undecided, so the collision costs a hop rather than
        producing a wrong one.
        """
        direct: Dict[str, List[str]] = {}
        subtypes: Dict[str, List[str]] = {}
        for edge in edges:
            target = edge.to_name.split(".")[-1]
            if edge.edge_type == "IMPLEMENTS":
                bucket = direct.setdefault(target, [])
                if edge.from_name not in bucket:
                    bucket.append(edge.from_name)
            elif edge.edge_type == "INHERITS":
                subtypes.setdefault(target, []).append(edge.from_name.split(".")[-1])

        index: Dict[str, List[str]] = {}
        for abstraction in sorted(set(direct) | set(subtypes)):
            found: List[str] = []
            # A malformed parse can make `extends` cyclic, so descend on a visited set.
            seen, pending = {abstraction}, [abstraction]
            while pending:
                current = pending.pop()
                for implementor in direct.get(current, []):
                    if implementor not in found:
                        found.append(implementor)
                for subtype in subtypes.get(current, []):
                    if subtype not in seen:
                        seen.add(subtype)
                        pending.append(subtype)
            if found:
                index[abstraction] = found
        return index

    @staticmethod
    def _resolve_callee(callee: str,
        caller: Component,
        by_qualified: Dict[str, List[Component]],
        by_simple: Dict[str, List[Component]],
        callee_arity: Optional[int] = None,
        callee_receiver: Optional[str] = None,
        callee_receiver_type: Optional[str] = None,
        implementors: Optional[Dict[str, List[str]]] = None,
    ) -> Optional[str]:
        """
        Resolve a callee symbol to a component ID.

        1. The receiver's declared type, where the extractor supplied one: a
           candidate declared on that type beats any bare-name match.
        2. Exact qualified-name match (should the callee already be qualified).
        3. Unique component with that simple name anywhere in the space.
        4. Ambiguous simple name -> keep the ones whose arity matches the call site.
           Overloads are only distinguishable by arity, so without this the whole
           overload set is dropped.
        5. Still ambiguous -> prefer the one in the caller's file.
        6. Otherwise unresolved (the cross-repo linker's job).

        Then, whatever rung answered: a member of an abstraction with exactly one
        implementor resolves to the implementor's member instead. One implementor is
        exhaustion, not a guess; several leave the edge on the abstraction, and the
        alternatives stay readable off the persisted ``IMPLEMENTS`` edges.

        Every rule here is stated over edges and fields, never over which language
        produced them: a language declaring no types and no abstractions supplies
        neither input, so rungs 1 and the hop cannot fire and the rest are unchanged.

        Arity narrows only when at least one candidate matches, so varargs and
        default arguments cost a resolution rather than mis-directing one.

        A call made through a receiver that is not the calling object cannot land
        on the calling method, so the caller is struck from the candidates. An
        absent receiver is no evidence and strikes nothing, which is what keeps
        real recursion - a bare or ``this``-qualified self-call - resolving.
        """
        strike_caller = bool(callee_receiver) and not _calls_itself(callee_receiver, caller
        )
        simple = callee.split(".")[-1]

        def _admit(candidates: List[Component]) -> List[Component]:
            if not strike_caller:
                return candidates
            # The caller's sibling overloads go with it: they differ from it only by
            # signature, so once arity has failed to separate them, preferring one
            # for sitting in the caller's file is a guess.
            return [c for c in candidates if c.qualified_name != caller.qualified_name]

        def _pick(candidates: List[Component]) -> Optional[Component]:
            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) > 1 and callee_arity is not None:
                by_arity = [c for c in candidates if c.arity == callee_arity]
                if len(by_arity) == 1:
                    return by_arity[0]
            return None

        def _implementation(found: Optional[Component]) -> Optional[Component]:
            if found is None or not implementors:
                return found
            sources = implementors.get(_declaring_type(found) or "") or []
            if len(sources) != 1:
                return found
            members = _admit(by_qualified.get(f"{sources[0]}.{found.name}", []))
            return _pick(members) or found

        # 1. The receiver's declared type, where one was declared.
        if callee_receiver_type:
            declared = _pick([
                c
                for c in _admit(by_simple.get(simple, []))
                if _declaring_type(c) == callee_receiver_type
            ])
            if declared is not None:
                return _implementation(declared).id

        # 2. Already a qualified name that matches a component.
        qualified = _admit(by_qualified.get(callee, []))
        if qualified:
            resolved = _pick(qualified)
            if resolved is not None:
                return _implementation(resolved).id

        # 3/4/5. Match on the simple (last) segment.
        candidates = _admit(by_simple.get(simple, []))
        if len(candidates) > 1 and callee_arity is not None:
            # Arity narrows before locality: a candidate whose arity contradicts the
            # call site is not the callee, however near the caller it sits.
            by_arity = [c for c in candidates if c.arity == callee_arity]
            if by_arity:
                candidates = by_arity
        found: Optional[Component] = None
        if len(candidates) == 1:
            found = candidates[0]
        elif len(candidates) > 1:
            same_file = [c for c in candidates if c.file_path == caller.file_path]
            if len(same_file) == 1:
                found = same_file[0]
            else:
                found = _pick(same_file if same_file else candidates)
        found = _implementation(found)
        return found.id if found is not None else None

    def add_component(self, component: Component) -> None:
        """Add a component to the knowledge base."""
        self.components.append(component)

    def add_edge(self, edge: ExtractedEdge) -> None:
        """Add an edge to be processed."""
        self.edges.append(edge)


class DocHierarchy(NamedTuple):
    """One derivation of the page tree: the SAME object feeds
    compose_breadcrumb's parents map and the contains adjacency, which is the
    letter of chunker.py's agreement - two derivations could disagree by a
    byte and re-embed the corpus."""

    parents: Dict[str, str]        # in-set child -> parent, the manifest map verbatim
    children: Dict[str, List[str]] # in-set parent -> children in sibling order
    top_level: List[str]           # roots AND orphans, sibling order - contains' collection children
    orphans: List[str]             # top-level pages whose raw parent is out-of-set (Ruling J)
    max_depth: int                 # root page at depth 1, document->document chains


def derive_hierarchy(resolved: Mapping[str, Any], parents: Mapping[str, str],
    positions: Mapping[str, int], orphans: Sequence[str],
) -> DocHierarchy:
    """Sibling order is (position, page_id-as-string), a missing position last -
    how "carrying position" satisfies "no new Component fields".
    A page in a parent cycle is unreachable from any top-level page and adds no
    depth; compose_breadcrumb has its own cycle guard for the same input."""
    in_set = {str(c): str(p) for c, p in (parents or {}).items()
        if str(c) in resolved and str(p) in resolved
    }

    def order(pid: str) -> Any:
        return (positions.get(pid, 2**31), pid)

    children: Dict[str, List[str]] = {}
    for child in sorted(in_set, key=order):
        children.setdefault(in_set[child], []).append(child)
    orphan_ids = [pid for pid in sorted(orphans or [], key=order) if pid in resolved]
    roots = [pid for pid in resolved if pid not in in_set and pid not in set(orphan_ids)]
    top_level = sorted(roots + orphan_ids, key=order)
    max_depth = 0
    stack = [(pid, 1) for pid in top_level]
    seen: Set[str] = set()
    while stack:
        pid, depth = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        max_depth = max(max_depth, depth)
        stack.extend((child, depth + 1) for child in children.get(pid, []))
    return DocHierarchy(parents=in_set, children=children, top_level=top_level,
        orphans=orphan_ids, max_depth=max_depth,
    )


def merge_reference_blocks(fresh: Mapping[str, Any], prior: Mapping[str, Any],
    resolved: Mapping[str, Any],
) -> Dict[str, Any]:
    """Fresh for extracted pages, the prior block verbatim for unfetched pages,
    dropped for pages that left. Moved here from cli._merged_references (Ruling
    L) so source.json's writer and the KB references field consume ONE rule and
    can never disagree; the incremental carry-verbatim test pins the bytes."""
    merged: Dict[str, Any] = {}
    for page_id in sorted(resolved):
        block = fresh.get(page_id) or (prior or {}).get(page_id)
        if block:
            merged[page_id] = block
    return merged


def build_reverse_index(kb: KnowledgeBase) -> ReverseIndex:
    """
    Materialize a space's intra-space reverse adjacency at ingest.

    Only pairs where *both* endpoints are components of this space are recorded.
    Cross-space callers cannot be known here - the calling space is the only place
    that knows it calls in - so they are published separately as inbound fragments
    (see `group_inbound_edges`).

    Also populates the three doc reverse maps (contained_by, referenced_by,
    describes) by inverting the forward KB fields. For code spaces these fields are
    empty so the maps are empty too, which is free.

    Args:
        kb: The knowledge base just built for this space.

    Returns:
        ReverseIndex to store at `spaces/<space_id>/reverse_index.json`.
    """
    def _reversed(forward: Mapping[str, List[str]]) -> Dict[str, List[str]]:
        reverse: Dict[str, List[str]] = {}
        for source_id, target_ids in forward.items():
            for target_id in target_ids:
                reverse.setdefault(target_id, []).append(source_id)
        return {key: sorted(ids) for key, ids in sorted(reverse.items())}

    own_ids = {component.id for component in kb.components}
    callers: Dict[str, List[str]] = {}

    for caller_id, callee_ids in kb.call_graph.items():
        if caller_id not in own_ids:
            continue
        for callee_id in callee_ids:
            if callee_id not in own_ids:
                continue
            bucket = callers.setdefault(callee_id, [])
            if caller_id not in bucket:
                bucket.append(caller_id)

    return ReverseIndex(space_id=kb.space_id, callers=callers,
        contained_by=_reversed(kb.contains),
        referenced_by=_reversed(kb.references),
        describes=_reversed(kb.described_by),
        imported_by=_reversed(kb.imports),
    )


def group_inbound_edges(edges: Iterable[CrossRepoEdge],
) -> Dict[Tuple[str, str], List[CrossRepoEdge]]:
    """
    Group resolved cross-repo edges by `(callee_space, caller_space)`.

    Each group becomes one `inbound/<callee_space>/from_<caller_space>.json`
    fragment. Edges that stay inside one space are skipped: those are already in
    that space's own reverse index. The whole `CrossRepoEdge` is kept so
    provenance survives into a reverse answer assembled from fragments alone.

    MERGE NOTE: **pending** edges (`to_id is None`) are skipped.
    They were introduced after this function was written, and an inbound fragment
    is addressed by its callee space - a pending edge has no callee yet, so there is
    no fragment to file it under. Without the guard `space_of(None)` raised and the
    whole link step failed, which is how a pending edge could take out the reverse
    index for a space that had perfectly good resolved edges too.

    Returns:
        {(callee_space, caller_space): [edges]}
    """
    grouped: Dict[Tuple[str, str], List[CrossRepoEdge]] = {}

    for edge in edges:
        if edge.to_id is None:
            continue
        callee_space = space_of(edge.to_id)
        caller_space = space_of(edge.from_id)
        if not callee_space or not caller_space or callee_space == caller_space:
            continue
        grouped.setdefault((callee_space, caller_space), []).append(edge)

    return grouped


class KnowledgeBaseLoader:
    """Loads and merges knowledge bases for querying."""

    @staticmethod
    def merge_knowledge_bases(kbs: List[KnowledgeBase], cross_repo_edges: Optional[Dict[str, List[str]]] = None
    ) -> tuple[Dict[str, Component], Dict[str, List[str]]]:
        """
        Merge multiple knowledge bases into a unified graph.

        Args:
            kbs: List of KnowledgeBase objects
            cross_repo_edges: Optional cross-repo edges to add

        Returns:
            Tuple of (component_map, merged_call_graph)
        """
        component_map: Dict[str, Component] = {}
        merged_call_graph: Dict[str, List[str]] = {}

        # Merge components
        for kb in kbs:
            for component in kb.components:
                component_map[component.id] = component

        # Merge call graphs
        for kb in kbs:
            for caller_id, callee_ids in kb.call_graph.items():
                if caller_id not in merged_call_graph:
                    merged_call_graph[caller_id] = []
                merged_call_graph[caller_id].extend(callee_ids)

        # Add cross-repo edges
        if cross_repo_edges:
            for caller_id, callee_ids in cross_repo_edges.items():
                if caller_id not in merged_call_graph:
                    merged_call_graph[caller_id] = []
                merged_call_graph[caller_id].extend(callee_ids)

        # Deduplicate edges
        for caller_id in merged_call_graph:
            merged_call_graph[caller_id] = list(set(merged_call_graph[caller_id]))

        logger.info(f"Merged {len(kbs)} KBs: {len(component_map)} components, "
            f"{sum(len(v) for v in merged_call_graph.values())} edges"
        )

        return component_map, merged_call_graph
