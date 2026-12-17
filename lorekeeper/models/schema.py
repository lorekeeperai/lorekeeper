"""
Core data models for Lorekeeper knowledge base.
Following the JSON-in-S3 storage design.
"""

from typing import Annotated, Dict, FrozenSet, List, Optional, Any, Literal, Tuple, Union, get_args
from pydantic import BaseModel, Field
from datetime import datetime

from lorekeeper.models.placeholders import hole_variable

#: How a piece of information entered the graph. Structure is parsed (``ast``) or
#: inferred (``heuristic``); prose is generated (``llm``) or written (``human``);
#: an evaluated value read off a deterministic external tool's output is ``tool``
#: (`terraform show -json`) - neither parsed, guessed nor authored.
#: A value folded from the repository's OWN configuration layer (variable
#: defaults, tfvars, literal locals) is ``inferred`` - below ``ast``'s "read as
#: written", above a bare expression, and replaced by a plan's ``tool`` value for the
#: same component, because which overrides a real run passed is not in the repository.
ProvenanceSource = Literal["ast", "heuristic", "llm", "human", "tool", "inferred"]


class ProseProvenance(BaseModel):
    """
    Where a piece of prose came from. Provenance is mandatory.

    Prose is LLM-*generated* while the rest of the graph is *parsed*, so a
    consumer must be able to weight it below deterministic structure - hence
    ``source``. And because "stale prose is worse than no prose", it carries the
    ``commit_sha`` it was generated from: that stamp is what makes staleness
    detectable once the code it describes moves on.

    Provenance attaches to the prose, not to the component. A component parsed
    from an AST whose ``summary`` an LLM wrote is structurally ``ast`` and has a
    ``ProseProvenance(source="llm")`` for that one field.
    """

    source: ProvenanceSource = Field(default="llm", description="How this prose was produced"
    )
    commit_sha: str = Field(..., description="Commit the prose was generated from")
    confidence: float = Field(default=0.5, ge=0, le=1, description="Confidence in this prose"
    )
    model_id: Optional[str] = Field(None, description="Model that generated it (None for non-LLM sources)"
    )
    generated_at: datetime = Field(default_factory=datetime.utcnow)


#: The component type vocabulary. `Component.type` is annotated from this alias
#: and every consumer derives its set from it, because a hand-copied list of
#: these values goes stale silently: a type absent from a consumer's set is not
#: an error there, just a component that never appears in its answers.
# `file` left this vocabulary: the design's rule is that a node type exists
# because an edge requires it as an endpoint, and no edge reaches a file. `module`
# stays and is emitted by every language - one per namespace declared.
ComponentType = Literal["function", "class", "interface", "module", "method", "route",
    "collection", "document",
    "resource", "data_source", "module_call", "variable", "output"]

#: The infra tier's node types: a Terraform block that an edge reaches.
#: `module` is shared with the code tier - a directory of `.tf` files is the first
#: thing to emit it - so it is deliberately not in this set. Code-side by
#: construction: `CODE_COMPONENT_TYPES` below is the complement of the doc types,
#: which is what makes `search_code` see these the day they land.
INFRA_COMPONENT_TYPES: FrozenSet[str] = frozenset({"resource", "data_source", "module_call", "variable", "output"}
)

#: The doc tier's node types - the enumerated half of the split, because the doc
#: tier emits exactly these two and nothing infers membership.
DOC_COMPONENT_TYPES: FrozenSet[str] = frozenset({"collection", "document"})

#: The code tier's node types, as the complement rather than a second list. A new
#: member of `ComponentType` joins this set by construction, so it is searchable
#: the day it lands instead of being dropped until someone remembers to add it.
CODE_COMPONENT_TYPES: FrozenSet[str] = frozenset(get_args(ComponentType)) - DOC_COMPONENT_TYPES


class EvaluatedOverlay(BaseModel):
    """What a plan or state file evaluated a component to, or what the
    repository's own configuration layer folds it to (``source: inferred``).

    An overlay, not structure: the values a Terraform block's attributes took
    once evaluated (`name`, `id`, `arn`, ...), the `count` / `for_each` instance
    keys that exist for the declaration, and the identities the evaluation let
    the component declare that source could not (an interpolated topic name).
    Absent - not empty - on every component no artefact spoke about.
    """

    values: Dict[str, str] = Field(default_factory=dict, description="Short scalar attributes, evaluated"
    )
    instances: List[str] = Field(default_factory=list, description="count / for_each instance keys"
    )
    declared_identities: List[str] = Field(default_factory=list,
        description="Identities added to `declares` from the evaluated values"
    )
    provenance: ProseProvenance = Field(..., description="source=tool, with the commit it was applied at"
    )
    # --- the inferred overlay (inferred_overlay.py) ------------------------------
    #: attribute -> one entry per profile alternative, ``{value, profile, file}``, for
    #: an expression that reaches a variable only a profile var file sets (D5: never
    #: the single value, never an identity); and ``for_each`` / ``count`` -> the gate
    #: variable's profile rows, ``{value, profile, file, variable}``. None - absent
    #: from the stored KB - on every overlay without one, so a plan overlay serialises
    #: exactly as it did before the field existed.
    alternatives: Optional[Dict[str, List[Dict[str, str]]]] = Field(None,
        description="Per-profile alternatives (inferred overlays only)"
    )
    #: attribute -> the configuration values the fold used, ``{variable, file,
    #: precedence}`` each - the provenance of an inferred value. Names, files and
    #: ranks only: the value itself is in ``values``.
    inferred_from: Optional[Dict[str, List[Dict[str, str]]]] = Field(None,
        description="Configuration rows each inferred value was folded from"
    )


class Component(BaseModel):
    """A code component: function, class, module, or route."""

    id: str = Field(...,
        description=("Globally namespaced ID: <space_id>::<qualified_name>[#<arity>[:<type-hash>]]. "
            "The discriminator is present on callables so overloads do not collide. "
            "A route's qualified_name is its HTTP contract, 'route:<METHOD>:<path>' "
            "(see route_detector.route_qualified_name), and carries no discriminator."
        ),
    )
    type: ComponentType = Field(..., description="Component type")
    name: str = Field(..., description="Simple name")
    qualified_name: str = Field(..., description="Fully qualified name within the repo")
    file_path: str = Field(..., description="Relative path within repo")
    start_line: int = Field(..., description="Start line in file")
    end_line: Optional[int] = Field(None, description="End line in file")

    # Optional enrichment fields
    signature: Optional[str] = Field(None, description="Function/method signature")
    docstring: Optional[str] = Field(None, description="Extracted documentation")
    summary: Optional[str] = Field(None, description="LLM-generated summary (optional)")
    summary_provenance: Optional[ProseProvenance] = Field(None,
        description="Provenance of `summary` (source + generating commit_sha). "
                    "Set whenever `summary` is; absent when there is no summary."
    )

    # Metadata
    language: str = Field(..., description="Programming language")
    space_id: str = Field(..., description="Owning space/repo ID")

    # Identity that survives a file/directory rename. The in-file
    # scope chain plus the signature discriminator, with no path or package in
    # it, so the incremental rebuild can match a moved component to its former
    # self and keep inbound edges instead of pruning them as dangling.
    stable_key: Optional[str] = Field(None, description="Path-independent identity: <in-file scope chain><discriminator>"
    )
    arity: Optional[int] = Field(None, description="Declared parameter count (callables only); used to pick between overloads"
    )
    # Set on route components only. The framework is what makes a route
    # node interpretable: '/getAll' means something different served by Express
    # than by Spring, and it is the one thing about the endpoint that is neither in
    # the path nor recoverable from the handler. Kept as its own typed field rather
    # than folded into `signature`, which is a *callable's* parameter list and is
    # rendered as such by the overview and the search ranker.
    framework: Optional[str] = Field(None, description="Serving framework (route components only): spring, express, flask, ..."
    )
    # The OpenAPI operationId of the operation a route component is,
    # when an OpenAPI / Swagger document declares it - on a route the document
    # contributed and on an AST route the document also declares. Absent for every
    # other component, so no stored byte moves for them.
    operation_id: str | None = Field(default=None,
        description="OpenAPI operationId (route components a spec declares only)",
    )
    # Set on document/collection components only. A chunk's vector key
    # (`<component_id>#c<N>`) is not a component id, and both vector-retraction
    # paths derive "what exists" from the KB - this count is what keeps chunk
    # keys derivable from it, so a page that loses a section (or leaves the
    # selector set) does not keep live vectors forever.
    chunk_count: Optional[int] = Field(None, description="Number of embedded chunks (document/collection components only)"
    )
    # Identities this component declares for cross-space discovery, keyed by
    # kind - `{"topic": ["order-events"]}` on the resource that provisions a topic
    # or queue. Optional and absent for every other component so no stored byte
    # moves for them; the space-level union rides the declaration prefix.
    declares: Optional[Dict[str, List[str]]] = Field(None,
        description="Identities this component declares, by kind: topic, service, ..."
    )
    # The evaluated overlay. Optional and absent unless an operator supplied
    # a plan or state file, so a build without one is byte-identical to one built before it existed.
    evaluated: Optional[EvaluatedOverlay] = Field(None,
        description="Evaluated values from terraform show -json (source=tool); absent without an artefact"
    )
    # The variable NAMES this component uses, so search can reach both ends of a
    # contract without a second object read: on an infra workload, every name U4's
    # `env_contracts.json` rows hand it (denied rows' names included - a name is not
    # a secret, its value is, and no value is ever held here); on a code component,
    # the variable a configuration hole on its client call names. Written by the
    # builder after the env contracts resolve. Absent - not empty - on every other
    # component, so under `exclude_none` no stored byte moves for them and their
    # embedding text, hence their vector, is unchanged.
    variables: Optional[List[str]] = Field(
        default=None,
        description="Variable names this component uses (sorted; names only, never a value)",
    )

    # Legacy CodeKB compatibility (optional, can be omitted)
    business_relevance_score: Optional[float] = Field(None, ge=0, le=1)
    complexity_score: Optional[float] = Field(None, ge=0, le=1)


class RawEdge(BaseModel):
    """
    An extracted edge exactly as the AST walk emitted it, before resolution.

    Persisted alongside the resolved ``call_graph`` because the resolved form is
    lossy in two ways: it keeps only ``CALLS`` (INHERITS is discarded), and it
    keeps only edges whose callee resolved. Without the raw list, re-resolving
    after a rename or after a previously-missing space is ingested requires a
    full re-parse of the repo.
    """

    from_name: str = Field(..., description="Qualified name of the source component")
    to_name: str = Field(..., description="Unresolved callee / superclass / handler symbol")
    edge_type: str = Field(..., description="CALLS | INHERITS | IMPLEMENTS | IMPORTS | HANDLED_BY")
    from_id: Optional[str] = Field(None, description="Source component ID")
    to_arity: Optional[int] = Field(None, description="Argument count at the call site")
    # Absent means "not captured", never "the call has no receiver", so resolution
    # must read None as no evidence rather than as a self-call.
    to_receiver: Optional[str] = Field(None, description="Receiver expression the call is made through, as written"
    )
    # Absent means the language declared no type for the receiver, so resolution
    # falls through to the name-based rungs rather than narrowing on nothing.
    to_receiver_type: Optional[str] = Field(None, description="Simple name of the receiver's declared type, where one is declared"
    )



class DatabaseUse(BaseModel):
    """One datasource a space declares it connects to.

    A *declaration*, read off configuration rows or a driver call: the engine, and
    for each of host, port and database either the literal the source writes or
    the variable (the hole) it comes from - never both guessed into one. The
    identity rule is the one the HTTP and service-name populations keep: a host is
    recorded only when the source writes a hostname literally. A literal IP names a
    machine, not a space, and a template's inline default (Spring's
    ``${ORDER_MYSQL_HOST:10.176.122.1}``, a code ``getenv("H", "db")`` fallback) is
    what runs when nothing is deployed - neither is a host. Never a username, a
    password or any userinfo: a DSN carrying ``user:pw@`` is parsed with it
    discarded, and ``evidence`` says ``credentials stripped``.
    """

    engine: str = Field(..., description="mysql | postgresql | mariadb | mongodb | redis | sqlite | oracle | mssql | unknown"
    )
    host: Optional[str] = Field(None, description="Literal hostname the source writes; never an IP or a default")
    host_var: Optional[str] = Field(None, description="The variable the host comes from")
    port: Optional[str] = None
    port_var: Optional[str] = None
    database: Optional[str] = None
    database_var: Optional[str] = None
    source: Literal["config", "code"]
    #: ``<file>:<line> <key or call>`` - where the declaration is written, by key
    #: path or call, never by value.
    evidence: str



class KnowledgeBase(BaseModel):
    """
    The serialized knowledge base for one repo/space.
    Stored as knowledge_base.json in S3.
    """

    version: str = Field(default="1.0", description="Schema version")
    space_id: str = Field(..., description="Storage address for this repo on one branch, <source>@<branch>"
    )
    repo_url: str = Field(..., description="Git repository URL")
    commit_sha: str = Field(..., description="Git commit SHA this KB was built from")
    # The name a caller's URL addresses this space by, resolved from what the repo
    # declares (spring.application.name, k8s metadata, ...) and falling back to the
    # repo name. Persisted here because the cross-repo join already reads this
    # object for the target's route nodes, so the identity costs no extra read.
    service_name: Optional[str] = Field(None, description="Network identity; falls back to space_id when unset"
    )
    # The first declared name the service-name ladder skipped because it
    # was a hole (`spring.application.name: ${SERVICE_NAME}`), as written. Never the
    # name - `service_name` is still the next rung or the repo name - but the seam
    # that says where the name comes from. A declared field, so it sits ahead of
    # `components` inside the declaration prefix; None (and, under `exclude_none`,
    # absent) for every space whose ladder skipped no hole.
    service_name_placeholder: Optional[str] = Field(default=None, description="Unexpanded declared service name the ladder skipped, as written"
    )
    # The other declared identity: what an IMPORTS edge resolves against. Stored
    # per space and read at link time - there is no reverse index.
    package_namespaces: List[str] = Field(default_factory=list,
        description="Package namespaces this space declares"
    )
    # The declared space kind. A doc space cannot opt out of symbol-resolution
    # candidacy by declaring nothing - an empty `package_namespaces` reads as
    # "may declare any", deliberately, for stores written before that field
    # existed - so the linker exclusion needs its own field. Must serialize
    # ahead of `components`: the 4 KB declaration prefix is what discovery reads.
    # `infra`: a space whose every component is Terraform. It exists so
    # the linker can refuse to offer the space as an HTTP or import target - an
    # infra space *provisions* services and never *is* one, and a declared
    # `service_name` equal to a service it provisions would otherwise capture every
    # call to that service and turn the real target's resolved edges pending.
    kind: Literal["code", "docs", "infra"] = Field(default="code", description="What this space holds: parsed code, prose documentation, or infrastructure"
    )
    # An operator claim, authored at ingest and re-derived on every ingest, so
    # its shape changes with no migration. Never inferred: a page's last editor
    # is not a service's owner. An empty list means "no owner declared", which
    # is the honest answer, not a guess.
    owners: List[str] = Field(default_factory=list,
        description="Who answers for this space; an operator claim, not an extraction"
    )
    # The state keys this space's `terraform { backend {} }` blocks
    # declare, as `<backend>:<key>`. A declared identity like `service_name` - it is
    # what a sibling's `terraform_remote_state` resolves against - so it lives in
    # the declaration prefix, ahead of `components`. Empty for every non-infra space.
    state_keys: List[str] = Field(default_factory=list,
        description="Backend state keys this space declares, as <backend>:<key>"
    )
    # The topics and queues this space provisions (the union of its
    # components' `declares["topic"]`), so a sibling's publish or consume site
    # resolves off the prefix read alone. Empty for every non-infra space.
    topics: List[str] = Field(default_factory=list,
        description="Topic / queue names this space provisions, sorted"
    )
    # The gateway hostnames this space fronts - the ONLY HTTP
    # identities an infra space may answer for - and the service names it provisions,
    # which become annotations on the matching code space and never an HTTP identity.
    gateways: List[str] = Field(default_factory=list,
        description="API gateway names and custom domains this space provisions, sorted"
    )
    # The other hostnames the space owns - Ingress and Gateway API
    # hosts, ALB host conditions, Route 53 records, CloudFront aliases. An HTTP
    # identity like `gateways`, but one that fronts no route the space declares, so
    # a call to it is offered none and stays pending.
    hostnames: List[str] = Field(default_factory=list,
        description="Hostnames this space owns that front no declared route, sorted"
    )
    provisions: List[str] = Field(default_factory=list,
        description="Service names this space provisions (ECS, Kubernetes, Cloud Run, Helm), sorted"
    )
    # The datasources this space declares it connects to, from its configuration
    # rows and its driver calls, sorted and deduped (`DatabaseUse`). A declared
    # identity like `topics`: U12 joins it to the infra space's environment
    # contracts off the prefix read alone, so it sits ahead of `components`.
    databases: List[DatabaseUse] = Field(default_factory=list,
        description="Datasources this space declares, sorted and deduped"
    )
    # The databases this space provisions (the union of `declares["database"]`), in the
    # prefix like `provisions`. Distinct from the code side's `databases` (U9's
    # `DatabaseUse`): one is what infra provisions, the other what code connects to -
    # two populations that are joined, never summed.
    databases_provisioned: List[str] = Field(default_factory=list,
        description="Database identifiers this space provisions (RDS, Cloud SQL, Helm, Services), sorted"
    )
    # The Kubernetes namespaces this space declares (`declares["namespace"]` on a
    # `kubernetes_namespace(_v1)`), so a sibling's `<svc>.<ns>.svc` host may be
    # stripped to `<svc>` - and ONLY for a namespace some infra space declares: the
    # linker never strips a label it was not told is a namespace. A declared identity,
    # so ahead of `components` inside the declaration prefix. Empty for non-infra.
    namespaces: List[str] = Field(default_factory=list,
        description="Kubernetes namespaces this space declares, sorted"
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)

    components: List[Component] = Field(default_factory=list,
        description="All extracted components (functions, classes, modules, etc.)"
    )

    call_graph: Dict[str, List[str]] = Field(default_factory=dict,
        description="Adjacency list: caller_id -> [callee_id, ...]. Forward direction only."
    )

    extracted_edges: List[RawEdge] = Field(default_factory=list,
        description="Raw, unresolved edges (all types) so re-resolution needs no re-parse."
    )

    # Its own field rather than a fold into `call_graph` for two reasons:
    #   * `call_graph` is CALLS-only by contract (see above), and every edge loaded
    #     from it is labelled `source: "ast", edge_type: "CALLS"` by
    #     GraphTraversal.load_knowledge_base - so folding route->handler in there
    #     would render it as an in-process call, the exact conflation this field avoids;
    #   * it must survive a round-trip *resolved*. The raw HANDLED_BY edge is in
    #     `extracted_edges` too (so re-resolution after a rename needs no re-parse,
    #     which is that list's whole purpose), but a reader of the persisted KB has
    #     to be able to take the hop without re-running name resolution.
    # A route with no named handler (an inline anonymous Express callback) simply
    # has no entry: an absent edge, not an edge to a non-component.
    handled_by: Dict[str, List[str]] = Field(default_factory=dict,
        description="Resolved HANDLED_BY adjacency: route_component_id -> [handler_component_id]."
    )

    # The doc tier's intra-space populations, on the handled_by
    # precedent - resolved component ids, absent entry means absent edge, never
    # folded into call_graph. Declared after `components` so the 4 KB
    # declaration prefix (what discovery range-reads) is untouched. Values are
    # rebuilt fresh every ingest from the manifest; a code space carries the
    # empty maps ({} survives exclude_none), which is a stored-byte change but
    # not an embedded-bytes one.
    contains: Dict[str, List[str]] = Field(default_factory=dict,
        description="CONTAINS adjacency: collection/document id -> [child document ids], sibling order"
    )
    references: Dict[str, List[str]] = Field(default_factory=dict,
        description="Same-space REFERENCES adjacency: page id -> [page ids], sorted, deduped"
    )
    # An IMPORTS edge whose target is declared in this space, resolved to the
    # component's id - the in-space half of the coupling the cross-space symbol
    # linker resolves from the raw edges. Same shape and fold as the maps above; a
    # third-party import (`json`, `org.springframework...`) resolves to nothing
    # here and stays a raw edge only.
    imports: Dict[str, List[str]] = Field(default_factory=dict,
        description="Same-space IMPORTS adjacency: importer id -> [imported component ids], sorted"
    )
    described_by: Dict[str, List[str]] = Field(default_factory=dict,
        description="DESCRIBED_BY adjacency: collection id -> [description component id]"
    )

    metadata: Dict[str, Any] = Field(default_factory=dict,
        description="Additional metadata (language breakdown, stats, etc.)"
    )


class SpaceDeclarations(BaseModel):
    """What a space declares itself to be, without any of its components.

    Never persisted on its own - it is the front of ``knowledge_base.json``,
    parsed from a ranged read so discovery pays for the identity and not the bulk.
    """

    space_id: str
    service_name: Optional[str] = None
    # See `KnowledgeBase.service_name_placeholder`.
    service_name_placeholder: Optional[str] = None
    package_namespaces: List[str] = Field(default_factory=list)
    kind: Literal["code", "docs", "infra"] = "code"
    owners: List[str] = Field(default_factory=list)
    # The repository this space was ingested from, so a module source
    # (`git::https://.../repo.git//dir`) resolves to a sibling off the prefix read
    # alone; and the backend state keys it declares, for remote-state reads.
    repo_url: Optional[str] = None
    state_keys: List[str] = Field(default_factory=list)
    topics: List[str] = Field(default_factory=list)
    gateways: List[str] = Field(default_factory=list)
    hostnames: List[str] = Field(default_factory=list)
    provisions: List[str] = Field(default_factory=list)
    # See `KnowledgeBase.databases`.
    databases: List[DatabaseUse] = Field(default_factory=list)
    # See `KnowledgeBase.databases_provisioned`.
    databases_provisioned: List[str] = Field(default_factory=list)
    # See `KnowledgeBase.namespaces`.
    namespaces: List[str] = Field(default_factory=list)

    @classmethod
    def of(cls, kb: KnowledgeBase) -> "SpaceDeclarations":
        """The declared half of a knowledge base already in hand."""
        return cls(space_id=kb.space_id,
            service_name=kb.service_name,
            service_name_placeholder=kb.service_name_placeholder,
            package_namespaces=list(kb.package_namespaces),
            kind=kb.kind,
            owners=list(kb.owners),
            repo_url=kb.repo_url,
            state_keys=list(kb.state_keys),
            topics=list(kb.topics),
            gateways=list(kb.gateways),
            hostnames=list(kb.hostnames),
            provisions=list(kb.provisions),
            databases=list(kb.databases),
            databases_provisioned=list(kb.databases_provisioned),
            namespaces=list(kb.namespaces),
        )


#: Delimiter around the provenance block at the top of an ``overview.md``.
_FRONT_MATTER_FENCE = "---"


class SpaceOverview(BaseModel):
    """
    A space's prose overview. Stored as ``spaces/<space_id>/overview.md``.

    *"`overview.md` is required - every space has one"*. It is the
    graph's only coarse-grained entry point - the structural graph answers *what*
    and *how connected* but has no answer to "what does this service do?" - and it
    is a single LLM call per repo, so it is negligible even across hundreds of
    repos.

    Persisted as markdown with a provenance front matter block, so the stamp
    travels inside the artifact and cannot be separated from the prose it
    describes (or lost by a copy that moves only the ``.md``).
    """

    space_id: str = Field(..., description="Owning space ID")
    content: str = Field(..., description="Markdown body (no front matter)")
    provenance: ProseProvenance = Field(..., description="How this overview was produced, and from which commit"
    )

    def to_markdown(self) -> str:
        """Render as markdown with a provenance front matter block."""
        front: List[Tuple[str, str]] = [
            ("space_id", self.space_id),
            ("source", self.provenance.source),
            ("commit_sha", self.provenance.commit_sha),
            ("confidence", str(self.provenance.confidence)),
            ("generated_at", self.provenance.generated_at.isoformat()),
        ]
        if self.provenance.model_id:
            front.append(("model_id", self.provenance.model_id))

        lines = [_FRONT_MATTER_FENCE]
        lines += [f"{k}: {v}" for k, v in front]
        lines += [_FRONT_MATTER_FENCE, ""]
        return "\n".join(lines) + self.content.lstrip("\n")

    @classmethod
    def from_markdown(cls, raw: str, space_id: Optional[str] = None) -> "SpaceOverview":
        """Parse back what ``to_markdown`` wrote.

        A file without front matter is still readable - it is treated as prose of
        unknown origin (``source="human"``, no commit stamp), which is the honest
        reading of an overview somebody hand-wrote or edited in place.
        """
        lines = raw.splitlines()
        fields: Dict[str, str] = {}
        body_start = 0

        if lines and lines[0].strip() == _FRONT_MATTER_FENCE:
            for i, line in enumerate(lines[1:], start=1):
                if line.strip() == _FRONT_MATTER_FENCE:
                    body_start = i + 1
                    break
                key, sep, value = line.partition(":")
                if sep:
                    fields[key.strip()] = value.strip()

        # splitlines() drops the final newline, so restore it - otherwise a
        # write/read cycle silently rewrites the prose it was given.
        body = "\n".join(lines[body_start:]).lstrip("\n")
        if body and raw.endswith("\n"):
            body += "\n"
        resolved_space = fields.get("space_id") or space_id
        if not resolved_space:
            raise ValueError("overview has no space_id in front matter and none was given")

        provenance = ProseProvenance(# No front matter => not machine-generated as far as we can tell.
            source=fields.get("source", "human"),  # type: ignore[arg-type]
            commit_sha=fields.get("commit_sha", ""),
            confidence=float(fields.get("confidence", 0.0)),
            model_id=fields.get("model_id"),
            **({"generated_at": datetime.fromisoformat(fields["generated_at"])}
                if "generated_at" in fields
                else {}
            ),
        )
        return cls(space_id=resolved_space, content=body, provenance=provenance)


#: Marks where one chunk's span begins in a ``documents/<page_id>.md`` body. A
#: comment marker rather than a byte offset because the file stays readable and
#: an editor cannot invalidate it silently.
_CHUNK_MARKER_PREFIX = "<!-- lk:chunk c"


def chunk_marker(index: int) -> str:
    """The marker line ahead of chunk ``c<index>``'s span."""
    return f"{_CHUNK_MARKER_PREFIX}{index} -->"


class DocumentPage(BaseModel):
    """One ingested document's body. Stored as ``spaces/<space_id>/documents/<page_id>.md``.

    The only object in this design a caller reads *directly* - ``get_document``
    serves it from S3 without consulting the KB - so retraction has to delete
    it, or a page that left the set keeps answering forever.

    Front matter mirrors ``SpaceOverview.to_markdown`` - ``---`` fenced,
    ``key: value``, one per line - so the parser is the same shape and a
    hand-edited file is still readable. It must travel inside the artifact for
    the same reason the overview's does. ``edited_at`` is the page's own
    last-edit time, kept verbatim as the source system wrote it (Q5's page-side
    half; the ingest half is ``generated_at`` + ``commit_sha`` - a digest is not
    a timestamp and an ingest time is not an edit time, so all three are here).

    The body is the chunks' exact embedded spans, each ahead of its
    ``<!-- lk:chunk cN -->`` marker - which is what lets a doc hit return its
    excerpt with no non-filterable metadata key in the index (V1). ``chunks``
    must equal the component's ``chunk_count``: it is the one field whose
    untruth silently leaks vectors.
    """

    space_id: str = Field(..., description="Owning space ID")
    page_id: str = Field(..., description="Source system page id")
    component_id: str = Field(..., description="The document component this body belongs to")
    title: str = Field(..., description="Page title at ingest time")
    space_key: str = Field(..., description="Collection (Confluence space) key")
    breadcrumb: str = Field(..., description="The page's breadcrumb, as embedded")
    url_path: str = Field(..., description="The page's URL path on the site")
    version: str = Field(..., description="Source system version at ingest")
    edited_at: Optional[str] = Field(None, description="The page's own last-edit time, verbatim from the source"
    )
    labels: List[str] = Field(default_factory=list, description="Page labels, verbatim")
    genre: List[str] = Field(default_factory=list, description="Mapped closed-vocabulary genre")
    # Q9/A9: Jira issue keys from page links - metadata, never pending
    # edges (a pending edge means "resolves when the target arrives", and with
    # no Jira connector that would be false). Promotion waits for one.
    jira_keys: List[str] = Field(default_factory=list,
        description="Jira issue keys found in page links, verbatim"
    )
    chunks: int = Field(..., description="Chunk count; must equal the component's chunk_count")
    source: ProvenanceSource = Field(default="human", description="The prose is a human's")
    commit_sha: str = Field(..., description="Digest of the ingest that wrote this")
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    content: str = Field(..., description="Body: chunk spans behind their markers")

    def to_markdown(self) -> str:
        """Render as markdown with the front matter block."""
        front: List[Tuple[str, str]] = [
            ("space_id", self.space_id),
            ("component_id", self.component_id),
            ("page_id", self.page_id),
            ("title", self.title),
            ("space_key", self.space_key),
            ("breadcrumb", self.breadcrumb),
            ("url_path", self.url_path),
            ("version", self.version),
        ]
        if self.edited_at:
            front.append(("edited_at", self.edited_at))
        front += [
            ("labels", ", ".join(self.labels)),
            ("genre", ", ".join(self.genre)),
        ]
        # Emitted ONLY when non-empty: every page written before Jira keys were read has no
        # Jira link, so the conditional is what keeps their bytes identical.
        if self.jira_keys:
            front.append(("jira_keys", ", ".join(self.jira_keys)))
        front += [
            ("chunks", str(self.chunks)),
            ("source", self.source),
            ("commit_sha", self.commit_sha),
            ("generated_at", self.generated_at.isoformat()),
        ]
        lines = [_FRONT_MATTER_FENCE]
        lines += [f"{k}: {v}" for k, v in front]
        lines += [_FRONT_MATTER_FENCE, ""]
        return "\n".join(lines) + self.content.lstrip("\n")

    @classmethod
    def from_markdown(cls, raw: str, space_id: Optional[str] = None,
        page_id: Optional[str] = None,
    ) -> "DocumentPage":
        """Parse back what ``to_markdown`` wrote."""
        lines = raw.splitlines()
        fields: Dict[str, str] = {}
        body_start = 0
        if lines and lines[0].strip() == _FRONT_MATTER_FENCE:
            for i, line in enumerate(lines[1:], start=1):
                if line.strip() == _FRONT_MATTER_FENCE:
                    body_start = i + 1
                    break
                key, sep, value = line.partition(":")
                if sep:
                    fields[key.strip()] = value.strip()
        body = "\n".join(lines[body_start:]).lstrip("\n")
        if body and raw.endswith("\n"):
            body += "\n"

        resolved_space = fields.get("space_id") or space_id
        resolved_page = fields.get("page_id") or page_id
        if not resolved_space or not resolved_page:
            raise ValueError("document has no space_id/page_id in front matter and none was given")

        def _listed(name: str) -> List[str]:
            value = fields.get(name, "")
            return [item.strip() for item in value.split(",") if item.strip()]

        return cls(space_id=resolved_space,
            page_id=resolved_page,
            component_id=fields.get("component_id", f"{resolved_space}::page.{resolved_page}"),
            title=fields.get("title", ""),
            space_key=fields.get("space_key", ""),
            breadcrumb=fields.get("breadcrumb", ""),
            url_path=fields.get("url_path", ""),
            version=fields.get("version", "0"),
            edited_at=fields.get("edited_at"),
            labels=_listed("labels"),
            genre=_listed("genre"),
            jira_keys=_listed("jira_keys"),
            chunks=int(fields.get("chunks", 0)),
            source=fields.get("source", "human"),  # type: ignore[arg-type]
            commit_sha=fields.get("commit_sha", ""),
            **({"generated_at": datetime.fromisoformat(fields["generated_at"])}
                if "generated_at" in fields
                else {}
            ),
            content=body,
        )

    def chunk_excerpt(self, index: int) -> Optional[str]:
        """The exact span embedded as chunk ``c<index>``, or None.

        Sliced at the markers, so what a doc hit returns is what the vector was
        computed over - V1's whole justification for declaring no non-filterable
        metadata key.
        """
        marker = chunk_marker(index)
        start = self.content.find(marker)
        if start < 0:
            return None
        start += len(marker)
        end = self.content.find(_CHUNK_MARKER_PREFIX, start)
        span = self.content[start:end if end >= 0 else len(self.content)]
        return span.strip("\n")


class HttpMatch(BaseModel):
    """What an HTTP caller is looking for: one service's method+path contract."""

    mechanism: Literal["http"] = "http"
    service: Optional[str] = Field(None, description="Service identity addressed; None when the URL named none"
    )
    method: str = Field(..., description="HTTP verb at the call site")
    path: str = Field(..., description="Request path, as addressed")
    # The hole the URL's host position held, exactly as the AST pass
    # rendered it (`${ORDER_SERVICE_URL}`, `{url}`, `{expr}`). Set only when
    # `service` is None *because* the host was a hole - never for a literal host, a
    # relative path, localhost or an IP, which are "no identity at all" rather than
    # "an identity not yet known". Until U1 this was lost at `to_match`, and a
    # placeholder call rendered as a bare relative path. A match persisted before
    # the field existed reads as None, i.e. a literal-host match - which is what
    # every such match was recorded as.
    placeholder: Optional[str] = Field(default=None, description="Unresolved host hole, as written; None for a literal or absent host"
    )
    # The runtime call an anonymous `{expr}` host came from
    # (`call lookupService(...)`). Set only beside a placeholder; evidence, never an
    # identity. A match persisted before the field existed reads as None.
    url_origin: str | None = Field(default=None, description="Runtime call the placeholder host came from, e.g. 'call lookupService(...)'"
    )

    @property
    def variable(self) -> Optional[str]:
        """The variable the placeholder host names (`ORDER_SERVICE_URL`), or None.

        Derived, not stored, so it can never disagree with the hole it is read
        from; None for the anonymous `{expr}` and for a host the hole only partly
        fills.
        """
        return hole_variable(self.placeholder)


class SymbolMatch(BaseModel):
    """What an importing caller is looking for: one exported symbol."""

    mechanism: Literal["symbol"] = "symbol"
    package: str = Field(..., description="Package/module the symbol is imported from")
    qualified_name: str = Field(..., description="Symbol referenced, fully qualified")


class TopicMatch(BaseModel):
    """What a publish or consume site is looking for: one topic identity.

    `topic` is the normalised name discovery matches against; `raw` is the identity
    as the code wrote it (an ARN, an SQS URL, a Kafka topic) so the evidence and
    the re-link input are exact; `client_type` names the client library.
    """

    mechanism: Literal["topic"] = "topic"
    topic: str = Field(..., description="Topic published to or subscribed from, normalised")
    raw: Optional[str] = Field(None, description="The identity as written at the call site")
    client_type: Optional[str] = Field(None, description="sns, sqs, kafka, rabbit, jms, pubsub, ...")


class ModuleSourceMatch(BaseModel):
    """What a module call is looking for: a repository, a directory in it, a ref.

    `mechanism="module"` is a permanent persisted string. `repository` is None for a
    registry or other non-repository source - such an edge stays pending forever and
    is counted as its own population. `outputs` are the outputs the caller reads
    through the call, carried here so a re-link reproduces the evidence (TD21).
    """
    mechanism: Literal["module"] = "module"
    repository: Optional[str] = Field(None, description="Normalised host/org/repo, or None when the source names no repository"
    )
    subdir: str = Field("", description="Directory inside the repository; empty for its root")
    ref: Optional[str] = Field(None, description="The ?ref= pin as written, if any")
    source: str = Field(..., description="The module source as written")
    outputs: List[str] = Field(default_factory=list, description="Outputs read through this call"
    )


class RemoteStateMatch(BaseModel):
    """What a `terraform_remote_state` read is looking for: one backend key."""
    mechanism: Literal["state"] = "state"
    backend: str = Field(..., description="Backend type: s3, gcs, azurerm, ...")
    key: str = Field(..., description="The state key as configured")


class PageMatch(BaseModel):
    """A page link's contract: the target page id on a named site.

    `mechanism="page"` is a permanent persisted string. `site` is the linking
    space's own wiki base URL - the classification already refused foreign
    hosts at link time (the A9 lesson), so a retry needs only same-site facts.
    """

    mechanism: Literal["page"] = "page"
    site: str = Field(..., description="The referencing space's wiki base URL")
    page_id: str = Field(..., description="The target page id captured from the href")


#: What an outbound edge is looking for, in the form its coupling mechanism uses.
#: HTTP is one kind, not the architecture - symbol coupling resolves by exact
#: qualified name and needs no path matching at all.
MatchTemplate = Annotated[
    Union[HttpMatch, SymbolMatch, TopicMatch, PageMatch, ModuleSourceMatch, RemoteStateMatch],
    Field(discriminator="mechanism"),
]


class CrossRepoEdge(BaseModel):
    """A cross-repository edge (e.g., inter-service REST/gRPC call).

    Resolved when ``to_id`` names a component; **pending** when ``to_id`` is None.
    An outbound call whose target route is not yet known - because the serving repo
    has not been ingested, or is outside this hyperspace - is persisted with no
    ``to_id`` rather than discarded or resolved to whatever else serves that path.

    ``match`` is what makes a pending edge self-describing: it names the contract
    the call is waiting for, so reconciliation retries from the edge alone with no
    side lookup. It is also the caller's own re-link input - the shard is the only
    persisted record of the calls this space makes.

    Consumers that fold these edges into a call graph MUST skip pending ones -
    ``to_id is None`` is not a node (enforced in
    ``GraphTraversal.add_cross_repo_edges``).
    """

    from_id: str = Field(..., description="Source component ID (caller)")
    to_id: Optional[str] = Field(None,
        description="Target component ID (callee); None => pending, unresolved",
    )
    # IMPORTS is symbol coupling - a consumer referencing a symbol a sibling
    # declares. A distinct label, so the two populations are never summed as one.
    # DOCUMENTS: a doc space's assertion about code, doc -> code. Its
    # own literal so the population is never summed with CALLS_REMOTE/IMPORTS
    # and never re-read as a call or an import (from_edge guards both readers).
    # REFERENCES_REMOTE: a doc space's page link into a sibling doc
    # space, doc -> doc. Pending-capable and tombstone-aware; gated at the same
    # fold point as DOCUMENTS (DOC_EDGE_TYPES is the predicate, never equality).
    # USES_MODULE / READS_STATE: an infra space's module call into a sibling
    # repository's module directory, and its remote-state read of a sibling's root
    # module. Their own literals so the population is never summed with
    # CALLS_REMOTE or IMPORTS; `INFRA_EDGE_TYPES` is the predicate.
    edge_type: Literal["CALLS_REMOTE", "IMPORTS", "SUBSCRIBES", "EMITS",
        "DOCUMENTS", "REFERENCES_REMOTE",
        "USES_MODULE", "READS_STATE"] = Field(default="CALLS_REMOTE", description="Type of cross-repo relationship"
    )
    match: MatchTemplate = Field(..., description="The contract this edge looks for")

    # Resolution metadata
    confidence: float = Field(..., ge=0, le=1, description="Confidence in this edge")
    # `inferred` joins the edge's vocabulary only, not `ProvenanceSource`: a
    # placeholder host resolved through a configuration or contract literal, or a
    # value provider, is neither read off the AST nor a heuristic match on a literal
    # host. Kept off the shared alias so prose and annotation provenance do not gain
    # a value nothing there produces.
    source: Literal[ProvenanceSource, "inferred"] = Field(default="heuristic",
        description="How this edge was discovered"
    )
    # Which rung of the placeholder-host chain produced the identity this
    # edge matched on (`config`, `infra`, `alias`, `provider:<name>`,
    # `name-heuristic`). `source` cannot tell them apart - every rung is `inferred`.
    # None = the host was never rebuilt (a literal host, or a seam still pending on
    # its placeholder); an edge persisted before the field reads as None.
    resolved_by: str | None = Field(default=None,
        description="The resolver-chain rung that rebuilt a placeholder host, if any",
    )
    evidence: Optional[str] = Field(None, description="Evidence for this edge (URL, pattern)")
    # The resolution chain a placeholder host walked (`config`, `infra`,
    # `provider:<name>`, `provider:<name> (skipped)`), in order. U12 wrote it only
    # into `evidence` prose, so a tool surfacing the seam would have had to parse
    # text at query time to say what was tried; it is copied here once, at link
    # time, from the resolution itself. None = no resolution was attempted (a
    # literal host, or a hole naming no variable) - distinct from an empty walk.
    # Names only, never a value: the chain records sources, not what they held.
    tried: Optional[List[str]] = Field(default=None,
        description="Resolution sources consulted for a placeholder host, in order",
    )

    @property
    def pending(self) -> bool:
        """True when the target has not been resolved to a component."""
        return self.to_id is None


#: The doc-tier edge populations. Every "is this a doc edge" guard -
#: the flagless fold gate, the ensure_reverse carve-out, the admin split - keys
#: on this set: equality against one literal is how REFERENCES_REMOTE would
#: have leaked into flagless graphs as a "code" edge.
DOC_EDGE_TYPES: FrozenSet[str] = frozenset({"DOCUMENTS", "REFERENCES_REMOTE"})

#: The infra-tier cross-space populations. Code-side for every gate that
#: keys on DOC_EDGE_TYPES; named so a consumer can count them apart.
INFRA_EDGE_TYPES: FrozenSet[str] = frozenset({"USES_MODULE", "READS_STATE"})

#: The queue-coupling populations: a code space's publish and consume
#: sites, resolved to the infra resource that provisions the topic or queue.
QUEUE_EDGE_TYPES: FrozenSet[str] = frozenset({"EMITS", "SUBSCRIBES"})


class CrossRepoEdges(BaseModel):
    """One space's cross-repo edge shard: ``spaces/<space_id>/cross_repo_edges.json``.

    The shard holds the edges that **originate** in ``space_id`` (resolved and
    pending), so the space that owns the prefix is the only writer (the
    single-writer invariant). This used to be a single bucket-root object
    that every ingest read-modify-wrote, so two concurrent ingests both read, both
    linked, and the slower PUT silently discarded the other's edges.

    ``space_id`` is optional on the model but **required to persist**: a
    resolution result that spans several spaces (the store-wide control in the
    tests, the benchmark harness) is a legitimate in-memory value with no single
    owner, and ``S3Storage.write_cross_repo_edges`` refuses it rather than
    inventing a key for it.
    """

    version: str = Field(default="1.0")
    space_id: Optional[str] = Field(None, description="Owning space; the shard holds edges originating here"
    )
    edges: List[CrossRepoEdge] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class DocumentedBy(BaseModel):
    """A doc-asserted, space-level association: document/collection -> a code space.

    Deliberately NOT a CrossRepoEdge: a bare service mention targets no component,
    and a to_id of None would collide with
    *pending*, which every consumer skips. Lives ONLY in the inbound fragments -
    derived at link time and regenerated each pass, so there is no forward copy
    to drift.
    """

    from_id: str = Field(..., description="Document or collection component asserting it")
    to_space: str = Field(..., description="The code space the assertion is about")
    source: ProvenanceSource = Field(..., description="Which ladder rung produced it")
    evidence: str = Field(..., description="Names the rung and the matched token/label")
    page_edited_at: Optional[str] = Field(None,
        description="The page's own last-edit time (Q5's page-side half), verbatim"
    )


class ProvisionedBy(BaseModel):
    """An infra-asserted, space-level association: a provisioning resource -> a code space.

    The `documented_by` shape, for the same reason: an ECS service, a Kubernetes
    deployment or a Helm release *names* the service a code space is, and a name
    targets no component. Deliberately NOT a `CrossRepoEdge` and never the infra
    space's `service_name` (the design's first hazard). Lives ONLY in the inbound
    fragments - derived at link time by the infra space, the single writer, and
    regenerated each pass, so there is no forward copy to drift.
    """

    from_id: str = Field(..., description="The provisioning resource component")
    to_space: str = Field(..., description="The code space whose declared service name it provisions")
    source: ProvenanceSource = Field(default="ast", description="How the name was read: a literal attribute")
    evidence: str = Field(..., description="The resource and the attribute that carried the name")
    # Which rule produced the row. `name` is TD27's declared service name;
    # `image` a container image's basename matched to a code space's service or
    # repository name. One list so `get_space_overview` shows both, a field so
    # nothing downstream sums the two populations blindly.
    kind: Literal["name", "image"] = Field(default="name",
        description="name: a declared service name; image: a container image basename"
    )



class ConnectsTo(BaseModel):
    """An infra-asserted, space-level association: a code space's variable -> its resource.

    The other half of the wire `provisioned_by` starts. A code space's configuration
    names a hole (`spring.datasource.url` -> `ORDER_MYSQL_HOST`); the infra space hands
    the workload that runs it that variable through a chain of Terraform addresses; this
    records where the chain ENDS - the database release, the queue, the service - and
    through which workload. The `provisioned_by` shape for the same reasons: a variable
    targets no component on the code side, so it is never an edge, and it lives ONLY in
    the `(code space, infra space)` inbound fragment, written by the infra space (the
    single writer) and regenerated each pass.

    Joined on the variable's NAME. Neither side's value is read for it - a denied row
    (a Secret's key, a password) joins like any other and carries no value, so "which
    secret does this service read" is answerable without a secret crossing.
    """

    from_id: str = Field(...,
        description="The resource at the end of the chain: its declaration's component id"
    )
    #: The `for_each` key the end resource was addressed with (`helm_release.x["order"]`
    #: is `from_id=...helm_release.x`, `instance="order"`); None for a singleton.
    instance: Optional[str] = Field(None, description="The end resource's for_each key, if any")
    to_space: str = Field(..., description="The code space whose configuration names the variable")
    variable: str = Field(..., description="The variable both sides name: ORDER_MYSQL_HOST")
    via: str = Field(..., description="The workload component that hands the variable over")
    kind: Literal["database", "service", "topic", "gateway", "unknown"] = Field(...,
        description="What the end resource is, from its type and declared identities"
    )
    #: The weakest provenance along the chain: `ast` read as written, `tool` from a plan,
    #: `inferred` evaluated from source literals (a template, an instance expansion).
    source: Literal["ast", "inferred", "tool"] = Field(...,
        description="Weakest provenance along the chain"
    )
    #: Chain ends a conditional's other arm leads to: recorded, never picked. Addresses
    #: qualified by the infra space (`ts-infra@main::helm_release.tsdb`), an instance in
    #: brackets the way Terraform writes it.
    alternatives: List[str] = Field(default_factory=list,
        description="Ends under a conditional's other arms, recorded not picked"
    )
    evidence: str = Field(...,
        description="The code row's key and file:line, and the infra chain rendered - names only"
    )



class ReverseIndex(BaseModel):
    """
    Intra-space reverse adjacency, materialized at ingest.

    Stored as `spaces/<space_id>/reverse_index.json`, separate from
    `knowledge_base.json` so a forward-only query never pays to parse it. Only
    pairs where *both* endpoints live in this space are recorded; cross-space
    callers live in `inbound/<callee_space>/from_<caller_space>.json` because the
    calling space is the only writer that knows about them.
    """

    version: str = Field(default="1.0", description="Schema version")
    space_id: str = Field(..., description="Owning space ID")
    callers: Dict[str, List[str]] = Field(default_factory=dict,
        description="Adjacency list: callee_id -> [caller_id, ...], both in this space",
    )
    # The doc populations reversed, so "who contains/references X" is a
    # materialized read like every reverse answer. Default empty so every index
    # written before the fields existed parses unchanged.
    contained_by: Dict[str, List[str]] = Field(default_factory=dict,
        description="child document id -> [containing collection/document ids]"
    )
    referenced_by: Dict[str, List[str]] = Field(default_factory=dict,
        description="page id -> [same-space page ids that link it]"
    )
    describes: Dict[str, List[str]] = Field(default_factory=dict,
        description="description component id -> [collection id]"
    )
    # The imports map reversed, so "who imports X" is a materialized read.
    imported_by: Dict[str, List[str]] = Field(default_factory=dict,
        description="imported component id -> [same-space importer ids]"
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)


class InboundEdges(BaseModel):
    """
    One space's calls *into* another, materialized at ingest.

    Stored as `inbound/<callee_space>/from_<caller_space>.json`. Only the calling
    space writes `from_<caller_space>.json`, so fragments are single-writer by
    construction and concurrent ingests touch disjoint objects. A reverse query on
    a component in B lists `inbound/B/` - which names exactly the spaces that call
    into B - and reads only those fragments: K reads, not N.

    The full `CrossRepoEdge` is carried rather than a bare caller ID so
    `edge_type`/`confidence`/`source`/`evidence` survive a lazy read; a reverse
    answer assembled from fragments is as well-labelled as one assembled from the
    whole corpus.
    """

    version: str = Field(default="1.0", description="Schema version")
    callee_space: str = Field(..., description="Space being called into")
    caller_space: str = Field(..., description="Space making the calls (the writer)")
    edges: List[CrossRepoEdge] = Field(default_factory=list,
        description="Edges from caller_space into callee_space, with provenance",
    )
    # The annotation half of a doc space's fragment. Default empty so
    # every fragment written before the field existed parses unchanged, and the
    # retraction rule becomes "no edges AND no annotations justify it".
    documented_by: List["DocumentedBy"] = Field(default_factory=list,
        description="Doc-asserted space-level associations from caller_space into callee_space",
    )
    # The infra half of the same idea. Default empty so every fragment
    # written before the field existed parses unchanged; the retraction rule is
    # "no edges AND no annotations of either kind justify it".
    provisioned_by: List["ProvisionedBy"] = Field(default_factory=list,
        description="Infra-asserted provisioning associations from caller_space into callee_space",
    )
    # The variable-name join, the same infra writer and the same default: every
    # fragment written before the field existed parses with none, and the retraction
    # rule widens to "no edges AND no annotations of any kind justify it".
    connects_to: List["ConnectsTo"] = Field(default_factory=list,
        description="Infra-asserted variable joins from caller_space (infra) into callee_space",
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Hyperspace(BaseModel):
    """
    A named collection of space IDs to load together.
    Represents a multi-repo project or organization.
    """

    id: str = Field(..., description="Unique hyperspace ID")
    name: str = Field(..., description="Human-readable name")
    description: Optional[str] = Field(None)
    space_ids: List[str] = Field(default_factory=list, description="Space IDs to load")
    # The embedding pin, stamped by `hyperspace create` from the
    # configuration of the machine that created the record. None on both means
    # the record predates the pin - the stated legacy rule is warn-and-proceed,
    # never a refusal and never an implicit backfill. A pinned record is
    # enforced by ingest and serve, and the pin changes only by re-creating
    # the hyperspace. One pin per hyperspace is the whole mechanism: a
    # per-vector fingerprint was considered and rejected.
    embedding_model_id: str | None = Field(None,
        description="Embedding model id the corpus was built with; None = pre-pin record"
    )
    embedding_dimension: int | None = Field(None,
        description="Vector width recorded at creation; None = pre-pin record"
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


def embedding_pin_conflict(hyperspace: "Hyperspace", model_id: str, dimension: int
) -> str | None:
    """The refusal message when configuration disagrees with a hyperspace's pin.

    None when the record is unpinned (it predates the pin; the caller warns and
    proceeds - the stated legacy rule) or when both values match. The id is
    compared as well as the dimension because the corrupting case is the
    same-width swap: a different-width model already fails loudly at the index,
    while a same-width one writes incomparable vectors with no error anywhere.
    One shared composer so ingest and serve cannot drift apart in what they say.
    """
    if hyperspace.embedding_model_id is None:
        return None
    if (hyperspace.embedding_model_id == model_id
            and hyperspace.embedding_dimension == dimension):
        return None
    return (f"hyperspace '{hyperspace.id}' is pinned to embedding model "
        f"'{hyperspace.embedding_model_id}' ({hyperspace.embedding_dimension}d); this "
        f"configuration names '{model_id}' ({dimension}d). An index holds one model's "
        f"vectors, so the pin changes only by re-creating the hyperspace WITH its "
        f"member spaces (`hyperspace create {hyperspace.id} --space ... --force` - "
        f"`hyperspace list` shows them; create builds the record from its arguments "
        f"alone) and re-ingesting - otherwise fix models.embedding in the "
        f"configuration.")


def embedding_pin_missing_warning(hyperspace_id: str) -> str:
    """The one warning both gates log for a record that predates the pin.

    Shared for the same reason `embedding_pin_conflict` is: two sites saying
    the same thing must not drift. The remedy repeats the member spaces
    because `hyperspace create` builds the record from its arguments alone -
    a bare `--force` re-create would empty `space_ids` and orphan every
    member from linking.
    """
    return (f"hyperspace '{hyperspace_id}' predates the embedding pin: "
        f"nothing is enforced. To pin the current model, re-create it WITH its "
        f"member spaces (`hyperspace create {hyperspace_id} --space ... --force`; "
        f"`hyperspace list` shows them).")


class HyperspaceDocConfig(BaseModel):
    """Operator-authored doc config: ``hyperspaces/<id>/doc_config.json``.

    Its own single-writer object, deliberately NOT a field on ``Hyperspace``:
    ``_record_membership`` read-modify-writes the whole hyperspace object on
    every ingest of every member space, so operator config there would have N
    concurrent writers - and a lost genre map does not error, it silently
    reclassifies every subsequent chunk's ``genre``, which the doc filter then
    selects on. Written only by an operator; read by ingest. The alias map
    lands in this object as a sibling key.
    """

    version: str = Field(default="1.0", description="Schema version")
    hyperspace_id: str = Field(..., description="The hyperspace this config belongs to")
    genre_map: Dict[str, str] = Field(default_factory=dict,
        description="Page label -> closed-vocabulary genre, overlaying the identity map"
    )
    # Q4's alias map: declared service name -> the aliases prose uses.
    # Alias values are single tokens; the doc-config command validates that,
    # because the rung-2 dictionary scan matches whole tokens.
    aliases: Dict[str, List[str]] = Field(default_factory=dict,
        description="Declared service name -> alias tokens (rung 2 of the ladder)"
    )
    # Keyed by alias value. An entry absent here reads as "human". "llm" marks an
    # accepted LLM proposal, which is what keeps rung 4 separately attributable
    # (A7): a rung-2 hit through such an entry stamps source="llm".
    alias_provenance: Dict[str, Literal["human", "llm"]] = Field(default_factory=dict,
        description="alias value -> how it entered the map"
    )
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class HyperspaceLinkConfig(BaseModel):
    """Operator-authored link config: ``hyperspaces/<id>/link_config.json``.

    The alias table a placeholder host's hole variable is resolved through, after
    every repository literal and before the value providers. Its own single-writer
    object for the same reason as ``HyperspaceDocConfig``: a field on ``Hyperspace``
    would be read-modify-written by every member's ingest, and a lost alias does not
    error, it silently turns resolved seams back to pending. Optional - an absent
    object means no aliases, and the alias rung is then not consulted. A plain
    model: values are validated by the command that writes them, so a hand-edited
    object still reads.
    """

    version: str = Field(default="1.0")
    hyperspace_id: str
    hosts: dict[str, str] = Field(default_factory=dict,
        description="Hole variable name -> identity or locator (a hostname or URL); operator-written",
    )


#: Vector-index entry kinds. The index holds three kinds - one per component,
#: one per space overview, and one per document chunk - so a component lookup
#: is not polluted by overview hits, a coarse "which repo does X?" query can
#: filter to overviews, and a doc search reads only chunks.
EmbeddingKind = Literal["component", "overview", "doc_chunk"]

#: The ``component_id`` an overview vector is keyed by: ``<space_id>::overview``.
OVERVIEW_SUFFIX = "overview"


def overview_vector_key(space_id: str) -> str:
    """The vector-index key for a space's overview entry."""
    return f"{space_id}::{OVERVIEW_SUFFIX}"


class ComponentEmbedding(BaseModel):
    """One vector-index entry: the vector plus the metadata needed to filter it.

    The index key is ``<space_id>::<component_id>`` (which
    globally namespaced component IDs already are) or ``<space_id>::overview``,
    with ``metadata: {space_id, kind, type, file_path}``. ``kind`` is what keeps
    the two entry kinds apart: a component search MUST filter to
    ``kind="component"`` or coarse overview vectors pollute fine-grained results.

    There is deliberately **no text_content** field. The embedding *input* is
    composed at ingest from fields already in ``knowledge_base.json`` (plus
    ``overview.md``), so storing it here duplicated the source text into the
    index - it was ~9 KB of the 13.3 KB an entry cost, bought nothing that could
    not be recomposed, and "there is no second copy".
    """

    component_id: str = Field(...,
        description="Index key. For kind='component' the namespaced component ID; "
                    "for kind='overview' the synthetic '<space_id>::overview'."
    )
    space_id: str = Field(..., description="Owning space ID")
    kind: EmbeddingKind = Field(default="component",
        description="Entry kind: per-component vector, or the space overview vector"
    )
    component_type: str = Field(...,
        description="Component type; 'overview' for the space overview entry"
    )
    file_path: str = Field(...,
        description="File path within repo; 'overview.md' for the overview entry"
    )
    vector: List[float] = Field(default_factory=list, description="Embedding vector")
    genre: List[str] = Field(default_factory=list,
        description="Closed-vocabulary genre, doc chunks only; ['unlabelled'] when nothing mapped"
    )
    labels: List[str] = Field(default_factory=list,
        description="The page's labels, doc chunks only; ['unlabelled'] when the page has none"
    )

    def to_index_metadata(self) -> Dict[str, Any]:
        """The filterable metadata attached to the entry.

        The design writes it as ``{space_id, kind, type, file_path}``; the model
        field is ``component_type``, so it is projected to ``type`` here rather
        than leaking the model's name into the index. (Metadata keys are fixed
        once written for the *data* - old vectors keep what they were written
        with - but not for the *schema*: only non-filterable keys are declared
        at index creation, so a new filterable key needs no recreate.)
        """
        metadata: Dict[str, Any] = {
            "space_id": self.space_id,
            "kind": self.kind,
            "type": self.component_type,
            "file_path": self.file_path,
        }
        if self.kind == "doc_chunk":
            # Written unconditionally for a doc chunk, sentinel included: an
            # absent key and an empty list are both things a filter has to
            # special-case - and S3 Vectors REJECTS an empty array outright
            # (measured 2026-08-27: "Empty arrays are not allowed in metadata").
            # The sentinel covers BOTH keys, by the owner's decision of
            # 2026-08-27, so `$nin` behaves identically on either; the stored
            # records (source.json, the page front matter) keep `labels`
            # verbatim - the index is where filter semantics need the sentinel.
            metadata["genre"] = self.genre or ["unlabelled"]
            metadata["labels"] = self.labels or ["unlabelled"]
        return metadata


class EmbeddingIndex(BaseModel):
    """
    One space's vectors in flight - every component plus that space's overview.

    This is the batch an ingest hands to the vector index, **not** a stored
    artifact: S3 Vectors is the only place a vector is stored.
    """

    version: str = Field(default="1.0", description="Schema version")
    space_id: str = Field(..., description="Owning space ID")
    model_id: str = Field(..., description="Bedrock embedding model used")
    dimensions: int = Field(..., description="Embedding vector dimensionality")
    embeddings: List[ComponentEmbedding] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def of_kind(self, kind: EmbeddingKind) -> List[ComponentEmbedding]:
        """Entries of one kind - the filter every reader needs."""
        return [e for e in self.embeddings if e.kind == kind]


class IngestionStatus(BaseModel):
    """Status tracking for ingestion pipeline. Stored as status.json."""

    space_id: str
    repo_url: str
    last_commit_sha: Optional[str] = None
    last_ingested_at: Optional[datetime] = None
    status: Literal["pending", "in_progress", "completed", "failed"] = "pending"
    error_message: Optional[str] = None
    stats: Dict[str, Any] = Field(default_factory=dict)


class ConfigRow(BaseModel):
    """One configuration value as a repository writes it, with provenance.

    A row *reads*; it never resolves. A hole stays a hole - ``placeholders`` names
    its variables and ``fallbacks`` keeps an inline default the format itself
    defines - and an alternative (a profile file, a ``-var-file``) is recorded
    beside the base value, never chosen over it: which profile a deployment ran
    with is not knowable from the repository (D5).
    """

    #: The dotted path as the format addresses it: ``spring.datasource.url``,
    #: ``ORDER_MYSQL_HOST`` (dotenv), ``var.image_registry`` / ``local.namespace``
    #: (Terraform), ``env.ORDER_MYSQL_HOST`` (a process environment set by a
    #: manifest, compose or a Dockerfile ``ENV``).
    key: str
    #: The value text as written, None when denied. A string scalar is its decoded
    #: text (no quotes); a collection is canonical text in the format's own syntax.
    raw: str | None = None
    #: The value when it contains no hole, else None.
    literal: str | None = None
    #: Variable names the value references, in order of appearance, deduped.
    placeholders: list[str] = Field(default_factory=list)
    #: placeholder -> the inline fallback literal the format defines for it
    #: (Spring ``${X:fb}``, shell/compose ``${X:-fb}``, ``os.getenv("X", "fb")``).
    fallbacks: dict[str, str] = Field(default_factory=dict)
    file: str
    line: int
    #: The reader's name.
    format: str
    #: Rank within the format's own layering; 0 is the weakest (a default).
    precedence: int = 0
    #: An ALTERNATIVE the row belongs to - a Spring profile, a ``-var-file`` stem,
    #: a ``.env.<name>`` suffix, a compose service, a workload - never a winner.
    profile: str | None = None
    #: The key matched the secret rule (or Terraform ``sensitive = true``): raw,
    #: literal and fallbacks are empty; the key and placeholder NAMES are kept.
    denied: bool = False
    #: A URL-shaped value carried userinfo (``://user:pass@``); stored without it.
    scrubbed: bool = False


class SpaceConfiguration(BaseModel):
    """One space's configuration rows: ``spaces/<space_id>/configuration.json``.

    Its own object rather than a field of ``knowledge_base.json``: rows would grow
    every KB, and the declaration prefix read depends on the KB's head staying
    small.
    """

    space_id: str
    commit_sha: str
    rows: list[ConfigRow] = Field(default_factory=list)
    #: Files at least one reader opened.
    files_read: int = 0
    #: True when the per-space file cap stopped the walk early.
    files_capped: bool = False
    #: Files a reader wanted but over the per-file size cap, so not read (paths only).
    files_too_large: list[str] = Field(default_factory=list)
    #: The denied KEYS (names only), sorted and deduped.
    secrets_denied: list[str] = Field(default_factory=list)
    #: reader name -> units it could not parse (a file that is not valid in its
    #: format, a HOCON line outside the subset read). Counted, never guessed at.
    unparsed: dict[str, int] = Field(default_factory=dict)


# --- environment contracts, infra side ----------------------------------------------


class EnvContract(BaseModel):
    """One environment variable an infra space hands a workload, as Terraform writes it.

    The other end of the wire from a code space's configuration hole (U2): the
    Deployment, task definition, Lambda or Helm release that receives the variable,
    and either the literal it is set to or the chain of Terraform addresses that
    produces it. A row *reads* and follows references inside its own space; it never
    names a service, never resolves a hostname, and never picks between the arms of
    a conditional - an arm not taken is an ``alternatives`` chain, recorded.
    """

    #: Component id of the resource that receives the variable.
    workload_id: str
    #: The container name, when the form has one (Kubernetes, ECS).
    container: Optional[str] = None
    #: ``env`` a variable; ``env_from`` a whole Secret / ConfigMap as a source (kept
    #: beside the rows it expands into, so the count of sources is auditable);
    #: ``set`` a Helm value; ``data`` a Secret / ConfigMap entry; ``field`` a
    #: ``field_ref`` / ``resource_field_ref``; ``opaque`` an expression not read.
    kind: Literal["env", "env_from", "set", "data", "field", "opaque"]
    #: The concrete name (``ORDER_MYSQL_HOST``; ``set:<name>`` for Helm) when known.
    variable: Optional[str] = None
    #: The key template with ``*`` for a hole not evaluated (``*_MYSQL_HOST``);
    #: None whenever ``variable`` is known.
    pattern: Optional[str] = None
    #: The value when it is a literal; None when denied, a reference, or forked.
    literal: Optional[str] = None
    #: Addresses from the workload outward, an instance in brackets the way Terraform
    #: writes it: ``['kubernetes_secret.service_mysql["order"]', 'local.mysql_host',
    #: 'helm_release.service_mysql["order"]']``. Relative to the workload's module.
    chain: List[str] = Field(default_factory=list)
    #: The chains of the arms a conditional did not lead ``chain`` down.
    alternatives: List[List[str]] = Field(default_factory=list)
    #: The guard the row exists or forks under: a ``dynamic`` block's condition, a
    #: ``count`` / ``for_each`` gate (``!x`` when the gate opens on false), or the
    #: predicate that forks the value.
    conditional: Optional[str] = None
    #: The ``for_each`` key the row was expanded for; None for a singleton.
    instance: Optional[str] = None
    #: ``ast`` read as written; ``inferred`` a template, for-expression or instance
    #: expansion evaluated from source literals; ``tool`` the plan overlay supplied
    #: the instances.
    source: Literal["ast", "inferred", "tool"] = "ast"
    #: The key inside the referenced Secret / ConfigMap (``secret_key_ref``), or the
    #: path a ``field_ref`` / ``resource_field_ref`` reads.
    source_key: Optional[str] = None
    #: An ``opaque`` row's expression text, bounded; None when denied.
    expression: Optional[str] = None
    #: Secret ``data``, ``set_sensitive``, ECS ``secrets``, a chain ending in a
    #: ``sensitive = true`` variable, a secret-shaped name (U2's rule), or a literal
    #: the URL scrub would have to cut: no literal, no expression; names kept.
    denied: bool = False
    file: str
    line: int


class SpaceEnvContracts(BaseModel):
    """One space's environment contracts: ``spaces/<space_id>/env_contracts.json``.

    Its own object for the reason ``configuration.json`` is: rows would grow every
    KB, and the declaration-prefix read depends on the KB's head staying small. A
    space with no Terraform writes the empty object, so absence means "ingested
    before U4", never "has none".
    """

    space_id: str
    commit_sha: str
    rows: List[EnvContract] = Field(default_factory=list)
    #: Rows whose chain names an address this space does not declare - a ConfigMap a
    #: Helm chart creates, a typo - left as written, never guessed at.
    unresolved_chains: int = 0
    #: Resource blocks whose bindings, or a whole resolution pass, raised: counted and
    #: logged, never fatal to the build - a reader bug costs contracts, not the space.
    read_failures: int = 0
