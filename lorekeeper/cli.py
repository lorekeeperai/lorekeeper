"""
Command-line interface for Lorekeeper.
Provides commands to ingest repositories, query the knowledge base, and manage the system.
"""

import json
import logging
import os
import random
import re
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import boto3
import click
from click.core import ParameterSource
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.logging import RichHandler
from rich.markup import escape

from lorekeeper.models.config import (CONFIG_PATH_ENV,
    DEFAULT_CONFIG_FILE,
    LorekeeperConfig,
    RepoConfig,
    render_config_toml,
)
from lorekeeper.models.schema import (Component,
    CrossRepoEdge,
    CrossRepoEdges,
    DocumentedBy,
    DocumentPage,
    Hyperspace,
    HyperspaceDocConfig,
    HyperspaceLinkConfig,
    InboundEdges,
    IngestionStatus,
    KnowledgeBase,
    SpaceDeclarations,
    SpaceEnvContracts,
    chunk_marker,
    embedding_pin_conflict,
    embedding_pin_missing_warning,
    overview_vector_key,
)
from lorekeeper.ingestion.kb_builder import (KnowledgeBaseBuilder,
    build_reverse_index,
    group_inbound_edges,
    merge_reference_blocks,
)
from lorekeeper.ingestion.configuration import configuration_stats, read_configuration
from lorekeeper.ingestion.env_contracts import env_contract_stats
from lorekeeper.ingestion.connectors import get_connector
from lorekeeper.ingestion.connectors.confluence import (ConfluenceConnector,
    parse_selector,
)
from lorekeeper.ingestion.documents import get_document_extractor
from lorekeeper.ingestion.documents.base import (GENRE_VOCABULARY,
    chunk_key,
)
from lorekeeper.ingestion.documents.chunker import DocumentChunk
from lorekeeper.ingestion.service_identity import (branch_of,
    image_basename,  # moved to service_identity; re-exported here
    repo_name_of,
    space_id_for,
)
from lorekeeper.ingestion.summarizer import ProseGenerator, deterministic_overview
from lorekeeper.storage.s3_storage import HyperspaceConflict, MalformedLinkConfig, S3Storage
from lorekeeper.storage.embeddings import (EmbeddingGenerator,
    S3VectorsClient,
    chunks_to_embed,
    components_to_embed,
)
from lorekeeper.cross_repo.route_detector import Route
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.doc_linker import (DocSibling,
    build_dictionary,
    link_document_references,
    names_needing_proposals,
    page_references_from_source,
)
from lorekeeper.cross_repo.linker import (candidate_identities,
    create_cross_repo_edges_file,
)
from lorekeeper.cross_repo.infra_linker import (InfraLinker,
    ModuleSource,
    RemoteState,
)
from lorekeeper.cross_repo.topic_linker import TopicLinker, TopicUse
from lorekeeper.ingestion.inferred_overlay import apply_inferred_overlay
from lorekeeper.ingestion.plan_overlay import apply_plan_overlay, load_plan
from lorekeeper.models.schema import INFRA_EDGE_TYPES, QUEUE_EDGE_TYPES, ProvisionedBy
from lorekeeper.cross_repo.linker import HostResolver
from lorekeeper.models.schema import ConnectsTo, HttpMatch
from lorekeeper.seams.join import (CodeSibling,
    HostResolution,
    InfraEnvironment,
    connects_to_annotations,
    resolve_placeholder_host,
)
from lorekeeper.seams.providers.base import ValueResolver
from lorekeeper.seams.providers.base import credential_in_value
from lorekeeper.ingestion.configuration.secrets import is_secret_key
from lorekeeper.seams.var_file import read_var_file_pairs
from lorekeeper.models.placeholders import is_hole_variable_name
from lorekeeper.models.schema import SpaceConfiguration
from lorekeeper.cross_repo.symbol_linker import (SYMBOL_EDGE_TYPE,
    SymbolImport,
    create_symbol_edges,
)
from lorekeeper.orchestration.sqs_transport import SqsFifoTransport
from lorekeeper.orchestration.triggers import (INGEST_MODES,
    LINK_GATE,
    DrainResult,
    HyperspaceEvent,
    IngestQueue,
    IngestRequest,
    ReconcilePass,
    ReconcileQueue,
    ReExamineScope,
    detect_ci_provider,
    ingestion_completed_event,
    membership_changed_event,
    registers_for_scope,
    request_from_ci_env,
    scheduled_requests,
)

# Setup logging
logging.basicConfig(level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, show_time=False)]
)
logger = logging.getLogger(__name__)

console = Console()

#: Excluded from parsing unless `--no-default-excludes` is passed. Additive with
#: `--exclude`: replacing them meant `--exclude test_*` silently re-admitted
#: `node_modules`, so a Node repo was parsed **and embedded** in full.
# `.terraform` is the provider and MODULE cache: it holds copies of
# `.tf` files that would otherwise produce every cached module's resources twice.
DEFAULT_EXCLUDES = ('node_modules', 'venv', '.git', 'dist', 'build', 'target', '.next', '.terraform')


@click.group()
@click.option('--config',
    type=click.Path(dir_okay=False),
    help=f'Path to the TOML configuration file (default: ./{DEFAULT_CONFIG_FILE})',
    envvar=CONFIG_PATH_ENV
)
@click.option('--verbose', '-v', count=True, help='Increase verbosity')
@click.pass_context
def cli(ctx: click.Context, config: Optional[str], verbose: int) -> None:
    """
    Lorekeeper - Knowledge graph from code and operational knowledge.

    Build unified knowledge graphs from your organization's code repositories
    and expose them to AI coding agents via MCP server.
    """
    # Set log level based on verbosity
    if verbose == 1:
        logging.getLogger().setLevel(logging.DEBUG)
    elif verbose >= 2:
        logging.getLogger().setLevel(logging.DEBUG)
        # Enable boto3 debug logging
        logging.getLogger('boto3').setLevel(logging.DEBUG)
        logging.getLogger('botocore').setLevel(logging.DEBUG)

    # An absent config file is not an error - environment alone is a complete
    # configuration - but a mistyped --config is, so only the flag is checked.
    if (config
        and not Path(config).exists()
        and ctx.get_parameter_source('config') is ParameterSource.COMMANDLINE
    ):
        raise click.BadParameter(f"no configuration file at {config!r}", param_hint='--config')

    # Store config path in context
    ctx.ensure_object(dict)
    ctx.obj['config_path'] = config
    # Exported so every LorekeeperConfig() in this process reads the same file.
    if config:
        os.environ[CONFIG_PATH_ENV] = config


@cli.command()
@click.argument('repo_url')
@click.option('--space-id',
    help=('Unique space ID for THIS repository (defaults to <repo>@<branch>, and an '
        'explicit one is used verbatim). A space is one repo on one branch and '
        'every write replaces it wholesale, so an ID already holding a different '
        'repo is rejected - see --rename.'
    )
)
@click.option('--rename', is_flag=True,
    help=('Declare that this space ID is the same repository at a new URL (a rename '
        'or host move), not a second repo being merged in.'
    )
)
@click.option('--force', is_flag=True,
    help='Re-ingest even if this space is already at this commit (skips the dedup check)'
)
@click.option('--hyperspace', required=True,
    help=('The hyperspace this space belongs to. It must already exist - create it '
        'with `hyperspace create` - and `hyperspace move-space` is what changes it.'
    )
)
@click.option('--branch', default='main', help='Git branch to process')
@click.option('--owner', 'owners', multiple=True,
    help='Who answers for this space (repeatable; a team name and an email are both '
         'fine). An operator claim recorded in the declared identities and re-derived '
         'on every ingest - stop passing it and the next ingest reads as unowned.'
)
@click.option('--confluence-space', 'confluence_spaces', multiple=True,
    help='Every page in this Confluence space, recursively (repeatable)'
)
@click.option('--confluence-page', 'confluence_pages', multiple=True,
    help='Exactly one page, by id (repeatable)'
)
@click.option('--confluence-tree', 'confluence_trees', multiple=True,
    help='A page and its descendants: ID or ID:DEPTH (repeatable)'
)
@click.option('--confluence-label', 'confluence_labels', multiple=True,
    help='Pages carrying this label: LABEL or LABEL@SPACEKEY (repeatable)'
)
@click.option('--confluence-exclude-space', 'confluence_exclude_spaces', multiple=True,
    help='Subtract a whole Confluence space after the includes resolve'
)
@click.option('--confluence-exclude-page', 'confluence_exclude_pages', multiple=True,
    help='Subtract one page after the includes resolve'
)
@click.option('--confluence-exclude-tree', 'confluence_exclude_trees', multiple=True,
    help='Subtract a page and its descendants after the includes resolve'
)
@click.option('--confluence-exclude-label', 'confluence_exclude_labels', multiple=True,
    help='Subtract pages carrying this label after the includes resolve'
)
@click.option('--source-file', type=click.Path(),
    help='TOML of [[source]] selector tables - the escape hatch for large bundles'
)
@click.option('--exclude', multiple=True,
    help=f'Pattern(s) to exclude from parsing, ADDED to the defaults '
         f'({", ".join(DEFAULT_EXCLUDES)})'
)
@click.option('--no-default-excludes', is_flag=True,
    help='Use only the --exclude patterns given, dropping the defaults above'
)
@click.option('--no-embeddings', is_flag=True,
    help='Skip embedding generation. Also skips every other Bedrock call, so the '
         'required overview.md is written from the deterministic inventory instead '
         'of LLM prose (and is stamped source=heuristic to say so).'
)
@click.option('--enrich', is_flag=True,
    help='Also generate a per-component LLM summary. One Bedrock call PER COMPONENT '
         '(thousands per repo); overview.md is produced either way.'
)
@click.option('--local-only', is_flag=True, help='Build KB locally without uploading to S3')
@click.option('--output', '-o', type=click.Path(), help='Local output path (if --local-only)')
@click.option('--incremental', is_flag=True,
    help='Incremental sync: skip if unchanged since last ingest, else re-extract only changed files (requires S3)'
)
@click.option('--plan-json', type=click.Path(exists=True, dir_okay=False),
    help=('A `terraform show -json` file (plan or state) the operator produced. Its '
        'evaluated values are attached to the Terraform components as an overlay with '
        'source=tool; Lorekeeper never runs terraform itself')
)
@click.option('--plan-root', default='',
    help='Repository directory the plan was made in (the root module); default the repo root'
)
@click.pass_context
def ingest(ctx: click.Context,
    repo_url: str,
    space_id: Optional[str],
    rename: bool,
    force: bool,
    hyperspace: str,
    branch: str,
    owners: tuple,
    confluence_spaces: tuple,
    confluence_pages: tuple,
    confluence_trees: tuple,
    confluence_labels: tuple,
    confluence_exclude_spaces: tuple,
    confluence_exclude_pages: tuple,
    confluence_exclude_trees: tuple,
    confluence_exclude_labels: tuple,
    source_file: Optional[str],
    exclude: tuple,
    no_default_excludes: bool,
    no_embeddings: bool,
    enrich: bool,
    local_only: bool,
    output: Optional[str],
    incremental: bool,
    plan_json: Optional[str],
    plan_root: str,
) -> None:
    """
    Ingest a repository and build its knowledge base.

    The source host is auto-detected (GitHub, GitLab, Bitbucket, or plain git)
    via the pluggable connector layer.

    NOTE: run directly, this is the **manual** trigger origin - and
    it bypasses the trigger tier, so it is *not* serialized against another
    concurrent ingest of the same space. `lorekeeper trigger` submits the same
    request through the queue, which is where per-space ordering lives.

    Example:
        lorekeeper ingest https://github.com/user/repo --hyperspace checkout
        lorekeeper ingest https://bitbucket.org/ws/repo --hyperspace shop --incremental
        lorekeeper ingest /path/to/local/repo --hyperspace shop --local-only -o kb.json
    """
    # Twelve flags fold into ONE ordered canonical list here, so `_run_ingest` -
    # which the trigger worker also calls - takes one `selectors` parameter
    # rather than twelve chances for the queue and the CLI to diverge.
    selectors = [
        *(f"space:{v}" for v in confluence_spaces),
        *(f"page:{v}" for v in confluence_pages),
        *(f"tree:{v}" for v in confluence_trees),
        *(f"label:{v}" for v in confluence_labels),
        *(f"exclude:space:{v}" for v in confluence_exclude_spaces),
        *(f"exclude:page:{v}" for v in confluence_exclude_pages),
        *(f"exclude:tree:{v}" for v in confluence_exclude_trees),
        *(f"exclude:label:{v}" for v in confluence_exclude_labels),
    ]
    _run_ingest(repo_url=repo_url,
        space_id=space_id,
        rename=rename,
        force=force,
        hyperspace=hyperspace,
        branch=branch,
        owners=owners,
        selectors=selectors,
        source_file=source_file,
        exclude=exclude,
        no_default_excludes=no_default_excludes,
        no_embeddings=no_embeddings,
        enrich=enrich,
        local_only=local_only,
        output=output,
        incremental=incremental,
        plan_json=plan_json,
        plan_root=plan_root,
        verbose=ctx.obj.get('verbose', 0) if ctx.obj else 0,
    )


def _run_ingest(repo_url: str,
    space_id: Optional[str] = None,
    rename: bool = False,
    force: bool = False,
    hyperspace: Optional[str] = None,
    branch: str = 'main',
    owners: Sequence[str] = (),
    selectors: Sequence[str] = (),
    source_file: Optional[str] = None,
    exclude: tuple = (),
    no_default_excludes: bool = False,
    no_embeddings: bool = False,
    enrich: bool = False,
    local_only: bool = False,
    output: Optional[str] = None,
    incremental: bool = False,
    verbose: int = 0,
    plan_json: Optional[str] = None,
    plan_root: str = "",
) -> None:
    """One ingest run, callable without a Click context.

    Extracted from the `ingest` command so the trigger tier's worker can execute
    a request without going back through argv parsing - the queue and the CLI
    must run the *same* pipeline, or serialization would be proven on a path
    nobody uses. Error handling is unchanged: a failure prints and exits(1), and
    the queue records that SystemExit as a failed completion - and so
    does the space's own status.json.
    """
    connector = None
    prepared = None
    run_status: Optional[_RunStatus] = None
    reconcile_incomplete = False
    # Defaults are merged here rather than as a Click default, so `trigger` and the
    # reconcile sweep - which reach this without the `ingest` option - get them too.
    excludes = list(exclude) if no_default_excludes else list(DEFAULT_EXCLUDES) + [
        pattern for pattern in exclude if pattern not in DEFAULT_EXCLUDES
    ]
    try:
        # Load config
        config = LorekeeperConfig()

        # Resolve the connector BEFORE the space id: it is cheap (no network),
        # and the derivation needs what only the connector knows - whether this
        # source has branches at all, and what its source name is. Deriving
        # first is F7: a Confluence source at the Click default lands on
        # `<name>@main`, a branch it does not have.
        connector = get_connector(repo_url, config)

        # --confluence-* flags and --source-file author a selector set; against
        # any other source they are an error, not a silent ignore.
        doc_selectors = list(selectors)
        declared_associations: Dict[str, List[str]] = {}
        if source_file:
            file_selectors, file_owners, declared_associations = _parse_source_file(source_file)
            doc_selectors.extend(file_selectors)
            owners = list(owners) + [o for o in file_owners if o not in owners]
        if doc_selectors:
            if not isinstance(connector, ConfluenceConnector):
                raise click.BadParameter(f"--confluence-*/--source-file selectors describe a Confluence "
                    f"source, but {repo_url!r} resolved to the {connector.name!r} "
                    f"connector"
                )
            # Attached here rather than passed to the constructor: `can_handle`
            # runs on the URL alone, so `get_connector` cannot carry them.
            connector.selectors = [parse_selector(s) for s in doc_selectors]

        # Read as optional extensions, not attributes: `get_connector` is a
        # monkeypatch seam and duck-typed connectors written before these
        # existed must keep working unchanged.
        version_line_label = getattr(connector, "version_line_label", None)
        version_line = version_line_label or branch
        if version_line_label is not None:
            console.print(f"[yellow]--branch is ignored for {connector.name} sources: the version "
                f"line is '{version_line_label}'.[/yellow]"
            )

        # Derive space_id from repo if not provided. An explicit one is checked
        # too: it prefixes every S3 key, so an unsafe value writes to the wrong
        # place just as silently as a mis-derived one.
        if not space_id:
            derive = getattr(connector, "derived_source_name", lambda: None)
            space_id = _derive_space_id(repo_url, version_line,
                source_name=derive(),
                require_source_name=version_line_label is not None,
            )
        else:
            _validate_space_id(space_id, repo_url)

        # Fail before spending anything. Embeddings and LLM prose are paid, serial
        # Bedrock calls; discovering the missing bucket after them would burn the
        # whole spend and then throw the result away.
        if not local_only and not config.s3_kb_bucket:
            console.print("[bold red]Error:[/bold red] S3 bucket not configured. "
                "Use --local-only or set LOREKEEPER_S3_KB_BUCKET"
            )
            sys.exit(1)

        # Same reasoning for the vector index: S3 Vectors is the only place a
        # vector is stored, so generating ~1 embedding per component
        # with nowhere to put them is pure waste. --local-only has no index, so it
        # skips embedding entirely rather than writing a JSON copy that would
        # reintroduce the store this replaced.
        embed = not no_embeddings and not local_only
        if not local_only and not no_embeddings and not config.s3_vector_bucket:
            console.print("[bold red]Error:[/bold red] Vector bucket not configured. "
                "Set LOREKEEPER_S3_VECTOR_BUCKET or pass --no-embeddings"
            )
            sys.exit(1)
        if local_only and not no_embeddings:
            console.print("[yellow]--local-only: skipping embeddings (vectors live only in "
                "S3 Vectors).[/yellow]"
            )

        console.print(f"[bold blue]Ingesting repository:[/bold blue] {repo_url}")
        console.print(f"[dim]Space ID:[/dim] {space_id}")
        console.print(f"[dim]Branch:[/dim] {version_line}")
        console.print(f"[dim]Connector:[/dim] {connector.name}")
        if hyperspace:
            console.print(f"[dim]Hyperspace:[/dim] {hyperspace}")
        if hyperspace and local_only:
            console.print("[yellow]--hyperspace needs S3 to record membership; ignored with --local-only.[/yellow]"
            )

        # Incremental sync path: needs S3 to read prior KB + status.
        storage: Optional[S3Storage] = None
        existing_kb: Optional[KnowledgeBase] = None
        embed_base: Optional[KnowledgeBase] = None
        if not local_only and config.s3_kb_bucket:
            storage = S3Storage(bucket_name=config.s3_kb_bucket, region=config.aws_region,
                profile=config.aws_profile
            )

            # Before cloning anything: a space ID already bound to a different
            # repository must not be silently overwritten.
            renamed_from = _guard_space_id_reuse(storage, space_id, repo_url, rename)
            if renamed_from:
                console.print(f"[yellow]Rename accepted:[/yellow] space '{space_id}' moves from "
                    f"{renamed_from} to {repo_url}."
                )

            # Resolved before anything is fetched or embedded: a refusal here must
            # not cost a clone or a Bedrock call.
            hyperspace = _resolve_ingest_hyperspace(storage, space_id, hyperspace)

            # The embedding pin, enforced at the same early point and for
            # the same reason. Skipped when this run cannot write vectors
            # (--no-embeddings / --local-only): it can corrupt nothing. An
            # unpinned record predates the pin - the stated rule is warn and
            # proceed, never a refusal and never an implicit backfill.
            if embed:
                pinned_record = storage.read_hyperspace(hyperspace)
                if pinned_record is not None:
                    conflict = embedding_pin_conflict(pinned_record,
                        config.models.embedding.id, config.models.embedding.dimension,
                    )
                    if conflict:
                        raise ValueError(conflict)
                    if pinned_record.embedding_model_id is None:
                        logger.warning("%s", embedding_pin_missing_warning(hyperspace))

        # --- the doc run's shape, decided BEFORE the fetch (G2 + F5) ----------
        # A selector-set change is a change even when it resolves to the same
        # pages: dropping `space:ARCH` is not a "changed page", so an incremental
        # run would leave those documents, their vectors and their bodies
        # standing. Decided BEFORE `prepare`, because a selective fetch cannot
        # be promoted to a full one after the fact; and compared BEFORE the
        # duplicate check, because a set that resolves to an identical page set
        # produces an identical digest and would otherwise skip every write.
        doc_extractor = get_document_extractor(connector.name)
        prior_source: Optional[Dict[str, Any]] = None
        selectors_changed = False
        # An association edit changes no page, so it moves neither the
        # digest nor the selector set and BOTH gates below would skip it. It is
        # deliberately outside the canonical selector string (ruling 5) - inside
        # it, an edit would read as a selector change and promote the run to the
        # full rebuild whose replacement writes retract every document.
        incoming_associations: Dict[str, List[str]] = {}
        associations_changed = False
        if doc_extractor is not None and storage is not None:
            prior_source = storage.read_source(space_id)
            # The connector diffs against the prior resolved map; it makes no
            # storage call of its own. setattr, because which connectors carry
            # the handle is the document registry's business, not this type's.
            setattr(connector, "prior_source", prior_source)
            if prior_source is not None and doc_selectors:
                # The canonical SET is compared: order alone is not a semantic
                # change (includes union, excludes subtract) - and case is not
                # folded, since Confluence keys are case-sensitive.
                incoming = [parse_selector(s).canonical() for s in doc_selectors]
                selectors_changed = (set(prior_source.get("selectors") or [])
                    != set(incoming)
                )
            # Compared as sorted values, so re-authoring the same targets in a
            # different order is not a change. The authored form is the whole
            # claim, exactly as `owners` is: a run that authors none says there
            # are none, and the refresh below retracts what was stored.
            incoming_associations = {
                key: sorted(values) for key, values in declared_associations.items()
            }
            stored_associations = {
                key: sorted(values)
                for key, values in (prior_source.get("declared_associations") or {}).items()
            } if prior_source else {}
            associations_changed = bool(prior_source is not None and doc_selectors
                and incoming_associations != stored_associations
            )

        if incremental:
            if storage is None:
                console.print("[yellow]--incremental needs S3; falling back to full ingest.[/yellow]")
            else:
                prior = storage.read_status(space_id)
                if prior and prior.last_commit_sha:
                    with console.status("Checking for changes..."):
                        head = connector.resolve_head(branch)
                    # A changed selector set is a change even at an equal digest
                    # (F5) - the narrow case where the set moved but resolves to
                    # the identical page set.
                    unchanged = head == prior.last_commit_sha and not selectors_changed
                    if unchanged and not force:
                        # The content really is unchanged; only the operator's
                        # claim about it moved, so this refreshes instead of
                        # returning a no-op that silently discarded the edit.
                        if associations_changed:
                            detail = _refresh_doc_associations(storage, space_id,
                                incoming_associations,
                            )
                            console.print(f"[green]✓ Associations refreshed[/green]: {detail}")
                            return
                        console.print(f"[green]✓ Up to date[/green] (commit {head[:8]}); "
                            f"nothing to do. Use --force to re-ingest anyway."
                        )
                        return
                    stored_kb = storage.read_knowledge_base(space_id)
                    # --force at an unchanged head re-parses in full; the stored KB stays
                    # the embedding-diff base so unchanged components are not re-embedded.
                    embed_base = stored_kb
                    existing_kb = None if unchanged else stored_kb

        # The F5 promotion, and G2's fetch shape - both settled before `prepare`.
        force_write = False
        doc_full_fetch = True
        if doc_extractor is not None:
            if selectors_changed:
                force_write = True          # source.json is rewritten at an equal digest
                existing_kb = None          # a full build, the same switch the
                #                             undiffable-base promotion throws
            elif existing_kb is not None and prior_source is not None:
                # Provably incremental: a prior manifest exists, its selector set
                # is unchanged, and there is a diffable base. Every other path -
                # including a missing or unreadable source.json - fetches whole.
                doc_full_fetch = False

        with Progress(SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console
        ) as progress:
            # Step 1: Clone/prepare repository via the connector
            task = progress.add_task("Preparing repository...", total=None)
            if isinstance(connector, ConfluenceConnector):
                prepared = connector.prepare(branch, cache_dir=Path(config.clone_cache_dir),
                    full=doc_full_fetch,
                )
            else:
                prepared = connector.prepare(branch, cache_dir=Path(config.clone_cache_dir))
            commit_sha = prepared.commit_sha
            repo_path = prepared.path
            progress.update(task, description=f"[green]✓[/green] Repository ready (commit: {commit_sha[:8]})")

            try:
                # A commit already stored is a no-op.
                #
                # Serializing ingests of the *same* space is deliberately NOT done
                # here: it belongs in the trigger tier, as a queue
                # ordered by `space_id`. A storage-level lock would be a second
                # mechanism for a decision already made, and would put a mutable
                # object in a keyspace the design treats as written once per
                # ingest. Until the queue exists two concurrent ingests of
                # one space at *different* commits can interleave across the
                # objects that space owns; dedup below covers the common case of a
                # redelivered trigger for the same commit.
                if storage is not None:
                    task = progress.add_task("Checking prior ingest...", total=None)
                    prior_status = storage.read_status(space_id)
                    # `_is_duplicate_ingest` stays a pure function over the
                    # status object; the F5 bypass extends the condition here
                    # instead of teaching it a third input.
                    if (_is_duplicate_ingest(prior_status, commit_sha, repo_url)
                        and not force and not selectors_changed
                    ):
                        # Same reasoning as the freshness gate above, at the
                        # other digest gate: an association-only edit is not
                        # "nothing to do", and `--force` must not be the only way
                        # to land one (ruling 21).
                        if associations_changed:
                            progress.update(task,
                                description=(f"[green]✓[/green] {space_id} is already at "
                                    f"{commit_sha[:8]}; refreshing associations only"
                                )
                            )
                            detail = _refresh_doc_associations(storage, space_id,
                                incoming_associations,
                            )
                            console.print(f"[green]✓ Associations refreshed[/green]: {detail}")
                            return
                        progress.update(task,
                            description=(f"[green]✓[/green] {space_id} is already at "
                                f"{commit_sha[:8]}; nothing to do"
                            )
                        )
                        console.print(f"[green]✓ Already ingested[/green] "
                            f"({space_id}:{commit_sha[:8]}); no objects rewritten. "
                            f"Use --force to re-ingest anyway."
                        )
                        return
                    progress.update(task, description="[green]✓[/green] No prior ingest at this commit"
                    )

                    # Only now, so a redelivered trigger for a stored commit does
                    # not replace a good `completed` marker with `in_progress`.
                    run_status = _RunStatus(storage=storage,
                        space_id=space_id,
                        repo_url=repo_url,
                        stored_sha=(prior_status.last_commit_sha
                            if prior_status else None
                        ),
                    )
                    run_status.begin()

                # Step 2: Build knowledge base (full or incremental)
                kb_builder = KnowledgeBaseBuilder(space_id=space_id,
                    repo_url=repo_url,
                    commit_sha=commit_sha
                )
                changed = None
                if existing_kb is not None:
                    # Only incremental depends on order, through its
                    # diff base: it is valid only where the connector can produce a
                    # forward diff from the recorded last_commit_sha, and is
                    # otherwise promoted to full, which is order-independent.
                    #
                    # So a diff the connector cannot produce - a shallow clone
                    # that cannot be deepened, a host whose compare API does not
                    # know the base, a base commit rewritten out of the branch - is
                    # not an error and not a partial build: it drops `existing_kb`,
                    # which is the single switch that makes the rest of this run a
                    # full one. That matters beyond the KB itself, because the seam
                    # shard and the vector diff below are both gated on the same
                    # value; promoting by any narrower means would leave a run that
                    # rebuilt the graph fully but published a partial seam set.
                    task = progress.add_task("Computing changed files...", total=None)
                    base_sha = existing_kb.commit_sha
                    try:
                        changed = connector.changed_files(base_sha, commit_sha, prepared=prepared
                        )
                    except Exception as exc:  # noqa: BLE001 - any failure to diff
                        existing_kb = None
                        changed = None
                        progress.update(task,
                            description=(f"[yellow]![/yellow] No forward diff from "
                                f"{base_sha[:8]} ({exc}); promoting to a full build"
                            )
                        )
                        console.print(f"[yellow]Promoted to full:[/yellow] the connector could "
                            f"not produce a forward diff from {base_sha[:8]}, so "
                            f"incremental is not valid here."
                        )
                    else:
                        progress.update(task,
                            description=f"[green]✓[/green] {len(changed)} changed file(s) since {base_sha[:8]}"
                        )

                # Dispatch through the registry, not `connector.name ==
                # "confluence"`: a second prose source should be a registration,
                # and identity by string convention is the failure
                # `service_identity.py` exists to prevent. `--exclude` is not
                # passed to the doc path - a selector list is the doc
                # equivalent, and silently accepting it would imply it filters
                # pages.
                doc_chunks: List[DocumentChunk] = []
                # The space's configuration rows, read ONCE off this
                # checkout with the ingest's excludes - before the build, because
                # the builder folds them into the KB's declared `databases`, and
                # written below exactly as read. A document space has none.
                configuration: Optional[SpaceConfiguration] = None
                if doc_extractor is None:
                    configuration = read_configuration(repo_path,
                        excludes,
                        space_id=space_id,
                        commit_sha=commit_sha,
                    )
                if doc_extractor is not None:
                    if not doc_full_fetch and existing_kb is None:
                        # A selective fetch cannot back a full build: the temp
                        # dir holds only the changed pages, so "promoting" here
                        # would truncate the space behind a completed status.
                        raise RuntimeError(f"the incremental fetch for {space_id} lost its diff base; "
                            f"re-run without --incremental for a full rebuild"
                        )
                    task = progress.add_task("Building document knowledge base...", total=None)
                    # The label->genre map is the hyperspace's, in its own
                    # single-writer object - never a field on the Hyperspace,
                    # which every member ingest read-modify-writes.
                    doc_config = (storage.read_doc_config(hyperspace)
                        if storage is not None and hyperspace else None
                    )
                    kb, doc_chunks = kb_builder.process_documents(prepared_path=repo_path,
                        owners=owners,
                        existing_kb=existing_kb,
                        changed=changed,
                        genre_map=(doc_config.genre_map if doc_config else None),
                        prior_references=(prior_source or {}).get("references"),
                    )
                elif existing_kb is not None:
                    task = progress.add_task("Rebuilding knowledge base (incremental)...", total=None)
                    kb = kb_builder.process_incremental(repo_path=repo_path,
                        existing_kb=existing_kb,
                        changed_files=changed,
                        exclude_patterns=excludes,
                        owners=owners,
                        configuration=configuration,
                    )
                else:
                    task = progress.add_task("Building knowledge base...", total=None)
                    kb = kb_builder.process_repository(repo_path=repo_path,
                        exclude_patterns=excludes,
                        owners=owners,
                        configuration=configuration,
                    )
                progress.update(task,
                    description=f"[green]✓[/green] Knowledge base built ({len(kb.components)} components, {len(kb.call_graph)} call edges)"
                )

                # Step 2b: the evaluated overlay. BEFORE prose and embeddings,
                # because an evaluated value is part of the embedding input. An
                # operator-supplied file, never a terraform run; an overlay on the
                # components just built, never a node or an edge.
                overlay_stats: Dict[str, Any] = {}
                # --- the inferred overlay, BEFORE the plan's -------------------------
                # Terraform's own configuration layer folded into the infra
                # components' identity and value expressions (`source: inferred`).
                # Ahead of the plan overlay so a plan's `tool` value replaces it, and
                # ahead of embeddings so the values join the embedding input. The
                # configuration is the ONE read made before the build; one object, read once.
                if configuration is not None and any(
                    c.language.startswith("terraform") for c in kb.components
                ):
                    inferred = apply_inferred_overlay(kb,
                        configuration,
                        commit_sha,
                        repo_path=repo_path,
                        exclude_patterns=excludes,
                    )
                    overlay_stats.update(inferred.as_stats())
                if plan_json:
                    task = progress.add_task("Applying evaluated overlay...", total=None)
                    overlay = apply_plan_overlay(kb, load_plan(Path(plan_json)),
                        plan_root=plan_root, commit_sha=commit_sha,
                    )
                    overlay_stats.update(overlay.as_stats())  # beside the inferred stats
                    # The overlay's instance keys are one place an env
                    # contract's instances come from (`source: tool`), and they land
                    # after the build resolved the contracts - so resolve again, over
                    # the same components the overlay just valued.
                    kb_builder._resolve_env_contracts()
                    # The re-run folded the new names onto the builder's list; the
                    # KB holds its own, and the fold replaces rather than mutates.
                    kb_builder._fold_component_variables(kb.components)
                    progress.update(task,
                        description=(f"[green]✓[/green] Overlay: {overlay.matched} component(s) "
                            f"valued, {overlay.instances} instance(s), {overlay.declared} "
                            f"identit(ies) declared, {len(overlay.unmatched_addresses)} "
                            f"address(es) unmatched"
                        )
                    )
                    if overlay.unmatched_addresses:
                        console.print(f"[dim]Unmatched plan addresses:[/dim] "
                            f"{', '.join(overlay.unmatched_addresses[:8])}"
                            + (" ..." if len(overlay.unmatched_addresses) > 8 else "")
                        )

                # Step 3: Prose layer. Runs BEFORE
                # embeddings because Component.summary is part of the embedding
                # input (embeddings.py:125) - summarize after embedding and the
                # summaries never reach the vectors.
                #
                # overview.md is required, so it is always produced. Only its
                # *body* depends on model access: with --no-embeddings (i.e. no
                # Bedrock at all) it is the deterministic inventory, stamped
                # source=heuristic rather than mislabelled as llm prose.
                enrich_enabled = enrich or config.enable_llm_enrichment
                # Read off `kb.kind`, not the connector, so it is right for any
                # future prose source. Per-component summaries were 68% of the
                # measured enriched build and buy nothing on prose (D12).
                if enrich_enabled and kb.kind == "docs":
                    console.print("[yellow]--enrich ignored for doc spaces: a page is already "
                        "prose.[/yellow]"
                    )
                    enrich_enabled = False
                if kb.kind == "docs":
                    # Deterministic, deliberately: a doc space's overview exists
                    # to make the space *findable* - a collection census, not
                    # prose about prose. D12's reasoning applies to the LLM
                    # pass, not to this one. Still embedded (kind="overview"),
                    # which is what puts a doc space into search_spaces.
                    task = progress.add_task("Writing space overview...", total=None)
                    overview = deterministic_overview(kb)
                elif no_embeddings:
                    task = progress.add_task("Writing space overview...", total=None)
                    overview = deterministic_overview(kb)
                    if enrich_enabled:
                        console.print("[yellow]--enrich ignored: --no-embeddings disables all "
                            "Bedrock calls.[/yellow]"
                        )
                        enrich_enabled = False
                else:
                    task = progress.add_task("Generating space overview...", total=None)
                    prose_gen = ProseGenerator(overview_model_id=config.models.overview.id,
                        summary_model_id=config.models.component_summary.id,
                        overview_max_tokens=config.models.overview.max_tokens,
                        summary_max_tokens=config.models.component_summary.max_tokens,
                        summary_concurrency=config.models.component_summary.concurrency,
                        overview_temperature=config.models.overview.temperature,
                        summary_temperature=config.models.component_summary.temperature,
                        region=config.aws_region,
                        profile=config.aws_profile
                    )
                    overview = prose_gen.generate_space_overview(kb)
                progress.update(task,
                    description=f"[green]✓[/green] Overview ready "
                                f"({len(overview.content)} chars, "
                                f"source={overview.provenance.source})"
                )

                summaries_written = 0
                if enrich_enabled:
                    task = progress.add_task(f"Summarizing {len(kb.components)} components "
                        f"(1 Bedrock call each)...",
                        total=None
                    )
                    summaries_written = prose_gen.summarize_knowledge_base(kb)
                    progress.update(task,
                        description=f"[green]✓[/green] Wrote {summaries_written} component summaries"
                    )

                # Step 4: Generate embeddings (unless skipped). The overview is
                # embedded as its own kind="overview" entry so coarse retrieval
                # works.
                embedding_failures = 0
                index_key_collisions = 0
                complete = True
                if embed:
                    # One Bedrock call per component, so an incremental run embeds
                    # only what moved and leaves the rest of the index standing.
                    # The vectors are keyed by component ID, so an entry
                    # nobody re-published is still the right entry.
                    #
                    # An entry that is *absent* is not: a lost write is never
                    # retried once the commit is claimed, so the index decides.
                    # Gated on the embedding base, not the parse base: --force at an
                    # unchanged head still diffs vectors, so it still needs the check.
                    indexed_ids = None
                    if embed_base is not None:
                        indexed_ids = S3VectorsClient(vector_bucket=config.s3_vector_bucket,
                            index_name=config.vector_index_name,
                            region=config.aws_region,
                            profile=config.aws_profile,
                        ).keys_for_space(space_id)
                    embedding_gen = EmbeddingGenerator(model_id=config.models.embedding.id,
                        region=config.aws_region,
                        profile=config.aws_profile,
                        batch_size=config.models.embedding.batch_size,
                        concurrency=config.models.embedding.concurrency,
                    )
                    if doc_extractor is not None:
                        # For a doc space the unit is the chunk. A chunk's prior
                        # text is not reconstructable from the prior KB, so the
                        # source-version diff stands in for the content
                        # comparison: a re-fetched page's chunks always re-embed.
                        changed_ids = set()
                        for changed_file in changed or []:
                            if changed_file.is_deleted:  # nosemgrep: is-function-without-parentheses
                                continue
                            if changed_file.path.startswith("collection."):
                                changed_ids.add(f"{space_id}::{changed_file.path}")
                                # The description component
                                # owns the chunk now - the same ChangedFile must
                                # re-embed it, or an edited description goes
                                # silently stale on incremental runs.
                                key = changed_file.path.split(".", 1)[1]
                                changed_ids.add(f"{space_id}::{doc_extractor.qualify_description(key)}"
                                )
                            else:
                                changed_ids.add(f"{space_id}::{doc_extractor.qualify(changed_file.path)}"
                                )
                        chunk_targets = chunks_to_embed(doc_chunks, prior_kb=embed_base,
                            indexed_ids=indexed_ids,
                            changed_component_ids=changed_ids,
                        )
                        task = progress.add_task(f"Generating embeddings for {len(chunk_targets)}/"
                            f"{len(doc_chunks)} chunk(s)...",
                            total=None
                        )
                        embeddings = embedding_gen.generate_for_document_chunks(kb, chunk_targets,
                            overview=overview,
                            genres=kb_builder.document_genres,
                            labels=kb_builder.document_labels,
                        )
                        embedded = len(embeddings.of_kind("doc_chunk"))
                        embedding_failures = len(chunk_targets) - embedded
                        # The same refusal as the component path: every
                        # call failing must not publish an empty index.
                        if chunk_targets and not embedded:
                            raise RuntimeError(f"every embedding call failed for {space_id} "
                                f"({len(chunk_targets)} chunk(s)); refusing to publish "
                                f"an index with no vectors"
                            )
                        progress.update(task,
                            description=f"[green]✓[/green] Generated {embedded}/"
                                        f"{len(chunk_targets)} chunk embedding(s)"
                                        + (f", {embedding_failures} failed"
                                           if embedding_failures else ""
                                        )
                        )
                    else:
                        targets = components_to_embed(kb, prior_kb=embed_base, indexed_ids=indexed_ids
                        )
                        task = progress.add_task(f"Generating embeddings for {len(targets)}/"
                            f"{len(kb.components)} component(s)...",
                            total=None
                        )
                        embeddings = embedding_gen.generate_for_knowledge_base(kb, overview=overview, components=targets
                        )
                        embedded = len(embeddings.of_kind("component"))
                        embedding_failures = len(targets) - embedded
                        # Refusing beats writing a mostly-empty index: with every call
                        # throttled `dimensions` is 0, and publishing that would leave
                        # the space silently unsearchable but marked complete.
                        if targets and not embedded:
                            raise RuntimeError(f"every embedding call failed for {space_id} "
                                f"({len(targets)} component(s)); refusing to publish an "
                                f"index with no vectors"
                            )
                        progress.update(task,
                            description=f"[green]✓[/green] Generated {embedded}/{len(targets)} "
                                        f"component embedding(s)"
                                        + (f", {embedding_failures} failed"
                                           if embedding_failures else ""
                                        )
                        )

                # Step 5: Upload to S3 or save locally
                if local_only:
                    output_path = Path(output) if output else Path(f"{space_id}_kb.json")
                    task = progress.add_task(f"Writing to {output_path}...", total=None)
                    output_path.write_text(kb.model_dump_json(indent=2, exclude_none=True))
                    # overview.md is required for every space, so it is written on
                    # the local path too - alongside the KB.
                    output_path.with_name(f"{output_path.stem}_overview.md"
                    ).write_text(overview.to_markdown())
                    progress.update(task, description=f"[green]✓[/green] Saved to {output_path}")
                else:
                    task = progress.add_task("Uploading to S3...", total=None)
                    if storage is None:  # pragma: no cover - guarded above
                        storage = S3Storage(bucket_name=config.s3_kb_bucket,
                            region=config.aws_region,
                            profile=config.aws_profile
                        )
                    # Read the outgoing component set BEFORE overwriting it - it is
                    # what tells the vector index which keys to retract,
                    # and a doc space's tombstones name pages only it still knows.
                    prior_kb = embed_base or existing_kb
                    if (embed or doc_extractor is not None) and prior_kb is None:
                        prior_kb = storage.read_knowledge_base(space_id)


                    s3_key = storage.write_knowledge_base(kb)

                    # The space's configuration rows (read above, before
                    # the build), written right after the KB and so inside the
                    # window status.json brackets. Read in full on every build,
                    # incremental included - it is one walk over config files, and a
                    # partial set would read as keys that went away. A document
                    # space has no configuration, so it writes none.
                    config_stats: dict[str, Any] = {}
                    env_stats: dict[str, Any] = {}
                    # Read ONCE before the build, written
                    # here; `configuration is not None` is exactly "not a document
                    # space", so the env contracts keep their every-non-document-space
                    # rule.
                    if configuration is not None:
                        storage.write_configuration(configuration)
                        config_stats = configuration_stats(configuration)
                        # The environment contracts the builder resolved,
                        # right after the configuration (the other end of the same
                        # wire) and so inside the window status.json brackets. Every
                        # non-document space writes one, empty when it has no
                        # Terraform, so absence means "ingested before U4".
                        env_contracts = kb_builder.env_contracts or SpaceEnvContracts(
                            space_id=space_id, commit_sha=commit_sha
                        )
                        storage.write_env_contracts(env_contracts)
                        env_stats = env_contract_stats(env_contracts)

                    doc_siblings_ingest: Optional[List[DocSibling]] = None
                    if doc_extractor is not None:
                        # ONE sibling read set per ingest, three
                        # consumers - the reaper, the B6 warning (both inside
                        # _write_doc_space_objects) and the link step's
                        # REFERENCES_REMOTE resolution. Membership is resolvable
                        # pre-write: the hyperspace must pre-exist, and
                        # `hyperspace` is its validated id.
                        assert hyperspace is not None  # resolved by _resolve_ingest_hyperspace
                        held = storage.read_hyperspace(hyperspace)
                        sibling_declarations = [d for d in (storage.read_declarations(sid)
                                for sid in sorted(set(held.space_ids if held else []))
                                if sid != space_id
                            ) if d is not None
                        ]
                        doc_siblings_ingest = _read_doc_siblings(storage, sibling_declarations)
                        # source.json right after the KB, so a run interrupted
                        # mid-write leaves the manifest consistent with the KB it
                        # was built from; the bodies after it; status.json still
                        # last, covering all of them.
                        task = progress.add_task("Writing source manifest and documents...",
                            total=None
                        )
                        written_docs, deleted_docs = _write_doc_space_objects(storage,
                            space_id=space_id,
                            kb=kb,
                            builder=kb_builder,
                            chunks=doc_chunks,
                            prepared_path=repo_path,
                            prior_source=prior_source,
                            prior_kb=prior_kb,
                            selectors_changed=selectors_changed,
                            commit_sha=commit_sha,
                            connector=connector,
                            declared_associations=declared_associations,
                            doc_siblings=doc_siblings_ingest,
                        )
                        progress.update(task,
                            description=f"[green]✓[/green] Wrote source.json and "
                                        f"{written_docs} document bod(y/ies)"
                                        + (f", retracted {deleted_docs}"
                                           if deleted_docs else ""
                                        )
                        )

                    # Required - every space has an overview.md.
                    storage.write_overview(overview)

                    # Publish vectors into the S3 Vectors index - the only place a
                    # vector is stored. Retraction uses the space's
                    # *previous* component set, the same "full replacement from the
                    # prior view" rule the edge shards and reverse fragments follow:
                    # LWW per key can only forget a component that went away if the
                    # run knows which keys it used to publish.
                    if embed:
                        task = progress.add_task("Indexing vectors...", total=None)
                        written, retracted, index_key_collisions = _sync_vector_index(config, embeddings, prior_kb=prior_kb, current_kb=kb
                        )
                        progress.update(task,
                            description=f"[green]✓[/green] Indexed {written} vector(s)"
                                        + (f", retracted {retracted}" if retracted else "")
                                        + (f", {index_key_collisions} dropped to a "
                                           f"duplicate ID" if index_key_collisions else ""
                                        )
                        )

                    # Materialize this space's intra-space reverse index.
                    # Its own object, so a forward-only query never
                    # pays to parse it, and written at ingest because a reverse
                    # answer derived from whatever a lazy query happened to load
                    # would be silently partial.
                    storage.write_reverse_index(build_reverse_index(kb))
                    # Nothing writes a vector here: S3 Vectors, published just above,
                    # is the only place one is stored.

                    progress.update(task,
                        description=f"[green]✓[/green] Uploaded to s3://{config.s3_kb_bucket}/{s3_key}"
                    )

                    # Recorded before linking, since the hyperspace is what bounds
                    # the candidate set. Re-recording an unchanged
                    # membership is a no-op write, so no branch on "is this new".
                    task = progress.add_task("Recording hyperspace membership...", total=None)
                    _record_membership(storage, hyperspace, space_id)
                    progress.update(task,
                        description=(f"[green]✓[/green] {space_id} is in hyperspace "
                            f"{hyperspace}"
                        )
                    )

                    # Refresh cross-repo edges, scoped to this space's hyperspace
                    # (never store-wide). A link failure does not roll back the KB
                    # that is already persisted, but it does make this run `failed`:
                    # the shard was not replaced, so the space is not complete at
                    # this commit and must not be reported as such.
                    link_stats: dict
                    task = progress.add_task("Linking cross-repo edges...", total=None)
                    try:
                        # One link step per space at a time, from read to save:
                        # a pass another ingest started may be linking this
                        # space right now, and the later save would carry the older
                        # reads. Released before the completion is published, so
                        # this ingest never holds it while waiting on a pass.
                        with _link_step_of(space_id, INGEST_LINK_TIMEOUT):
                            # Either way the linker gets this space's COMPLETE current
                            # call set, since the shard it writes is a full replacement.
                            # A full build hands over what it just detected; an
                            # incremental one merges the delta into the calls its own
                            # shard still vouches for - re-linking from the shard alone
                            # resurrected edges the commit had deleted.
                            outcome = _link_for_space(storage,
                                space_id,
                                client_calls=(kb_builder.client_calls
                                    if existing_kb is None
                                    else kb_builder.merge_client_calls(_calls_from_shard(storage, space_id), existing_kb
                                    )
                                ),
                                symbol_imports=(kb_builder.symbol_imports
                                    if existing_kb is None
                                    else kb_builder.merge_symbol_imports(_imports_from_shard(storage, space_id), existing_kb
                                    )
                                ),
                                doc_siblings=doc_siblings_ingest,
                                # The infra seams, on the same full-or-merged rule.
                                module_sources=(kb_builder.module_sources
                                    if existing_kb is None
                                    else kb_builder.merge_module_sources(_module_sources_from_shard(storage, space_id), existing_kb
                                    )
                                ),
                                remote_states=(kb_builder.remote_states
                                    if existing_kb is None
                                    else kb_builder.merge_remote_states(_remote_states_from_shard(storage, space_id), existing_kb
                                    )
                                ),
                                # Publish / consume sites, same rule.
                                topic_uses=(kb_builder.topic_uses
                                    if existing_kb is None
                                    else kb_builder.merge_topic_uses(_topic_uses_from_shard(storage, space_id), existing_kb
                                    )
                                ),
                            )
                            link_stats = outcome.as_stats()
                            # Resolved vs pending, not a single total - and a
                            # doc space's edges are named as their own population, so
                            # the one word an operator greps for ("cross-repo") never
                            # appears over a DOCUMENTS count.
                            if outcome.is_document_pass:
                                # Computed from doc_stats, never
                                # from the type-blind shard counts - REFERENCES_
                                # REMOTE edges would silently inflate the DOCUMENTS
                                # clause otherwise.
                                link = outcome.doc_stats or {}
                                summary = (f"Resolved {link.get('documents_edges_resolved', 0)} "
                                    "DOCUMENTS edge(s)"
                                )
                                if link.get("documents_edges_pending"):
                                    summary += f", {link['documents_edges_pending']} pending"
                                refs = tuple(link.get(key, 0) for key in (
                                    "references_remote_resolved", "references_remote_pending",
                                    "references_remote_tombstoned",
                                ))
                            else:
                                summary = (f"Resolved {outcome.resolved_count} cross-repo edge(s)"
                                )
                                if outcome.pending_count:
                                    summary += f", {outcome.pending_count} pending"
                                if outcome.symbol_count:
                                    summary += f", {outcome.symbol_count} symbol"
                                if outcome.infra_count:
                                    summary += f", {outcome.infra_count} infra"
                                if outcome.queue_count:
                                    summary += f", {outcome.queue_count} queue"
                                refs = ()
                            progress.update(task,
                                description=(f"[green]✓[/green] {summary} into "
                                    f"spaces/{space_id}/cross_repo_edges.json "
                                    f"across {len(outcome.scope)} space(s) in "
                                    f"{outcome.hyperspace_id}"
                                )
                            )
                            if any(refs):
                                console.print(f"[green]✓[/green] {refs[0]} REFERENCES edge(s) resolved, "
                                    f"{refs[1]} pending, {refs[2]} deleted"
                                )
                            # MERGE NOTE: the link used to fan the
                            # resolved edges out into inbound/<callee>/from_<caller>
                            # fragments off a *store-wide* link pass. The link is
                            # hyperspace-scoped now and the forward shard is
                            # written by the linker, so the fan-out is driven
                            # from this outcome instead. It must not be dropped: the
                            # fragments are the only way a callee learns about callers
                            # in spaces a lazy query never opens, i.e. the entire
                            # reverse ("what breaks if I change this?") direction.
                            fragments, retracted = _publish_cross_repo_artifacts(storage, outcome.edges, caller_spaces=[space_id],
                                documented_by=outcome.documented_by,
                                provisioned_by=outcome.provisioned_by,
                                connects_to=outcome.connects_to,
                            )
                            if fragments or retracted:
                                console.print(f"[dim]Inbound fragments:[/dim] {fragments} "
                                    f"written, {retracted} retracted"
                                )
                    except Exception as link_err:
                        link_stats = {
                            "cross_repo_link": "failed",
                            "cross_repo_link_reason": str(link_err),
                            "cross_repo_edges": 0,
                        }
                        progress.update(task,
                            description=f"[yellow]![/yellow] Cross-repo linking failed: {link_err}"
                        )
                        logger.warning("Cross-repo linking failed: %s", link_err)

                    # status.json is written LAST: it is the commit
                    # marker, so it must not claim completion before the objects
                    # it summarises exist - which is also what lets it carry the
                    # link outcome above.
                    stats = {
                        "components": len(kb.components),
                        # Edges, not callers - len(call_graph) is the number of
                        # distinct callers, and reporting it as an edge count
                        # understated the graph everywhere.
                        "call_edges": sum(len(c) for c in kb.call_graph.values()),
                        "languages": list(kb.metadata.get("language_breakdown", {}).keys()),
                        "parsed_files": kb.metadata.get("file_count", 0),
                        "discovered_files": kb.metadata.get("discovered_file_count", 0),
                        "parse_failures": kb.metadata.get("parse_failures", 0),
                        "embedding_failures": embedding_failures,
                        # Every call succeeded and the vector still never reached
                        # the index, because a second component answered to its ID.
                        "index_key_collisions": index_key_collisions,
                        **link_stats,
                        # Prose coverage, so freshness is visible without
                        # reading overview.md or the whole KB.
                        "overview_source": overview.provenance.source,
                        "components_with_summary": sum(1 for c in kb.components if c.summary is not None
                        ),
                        **overlay_stats,
                        **config_stats,
                        **env_stats,
                    }
                    complete = run_status.finish(commit_sha=commit_sha,
                        ingested_at=kb.created_at,
                        stats=stats,
                    )

                    # After status.json, so no member re-links against a
                    # half-written sibling - which is why this sits here and not
                    # next to the link pass above. Skipped when the run failed:
                    # completion is what tells siblings to re-link against this
                    # space, and it did not complete.
                    #
                    # There is no separate "first ingest" path: the siblings holding
                    # a pending edge into this space register themselves and resolve
                    # it, as does a sibling whose resolved edge into it may have
                    # just moved.
                    #
                    # A pass that stops at its deadline does not make this run
                    # failed - every object this space owns is in place and
                    # status.json already says so - but the command must not exit
                    # 0 over link steps it left undone.
                    if complete:
                        try:
                            _publish_ingest_completion(storage, space_id)
                        except ReconcileIncomplete:
                            reconcile_incomplete = True

                if run_status is not None and not complete:
                    console.print(f"\n[bold yellow]! Ingestion did not complete[/bold yellow] - "
                        f"{space_id} is recorded failed and still at "
                        f"{(run_status.stored_sha or 'no commit')[:8]}."
                    )
                else:
                    console.print("\n[bold green]✓ Ingestion complete![/bold green]")
                _print_kb_summary(kb)
                if not complete or reconcile_incomplete:
                    sys.exit(1)

            finally:
                # Release any temporary clone created by the connector.
                if prepared is not None:
                    prepared.cleanup()

    except Exception as e:
        # The terminal status comes from the exception path too, or a crashed run
        # would leave `in_progress` behind forever and never say why.
        if run_status is not None:
            run_status.fail(str(e))
        console.print(f"[bold red]Error:[/bold red] {e}")
        if verbose > 0:
            console.print_exception()
        sys.exit(1)
    finally:
        if connector is not None:
            connector.cleanup()


def _parse_source_file(path: str) -> Tuple[List[str], List[str], Dict[str, List[str]]]:
    """The --source-file TOML: `[[source]]` tables -> (selectors, owners, associations).

    A table per selector, not a flat list of strings, precisely so a doc space can
    hang a per-selector `documents = [...]` off one - which a flat list could
    not carry. The flat canonical list still exists in `source.json` as the
    *resolved* form; this TOML is the *authored* form.

    The third value is the declared-association map: include-selector canonical
    -> the code spaces its pages document. It is returned separately from
    `selectors` because it must NOT enter the canonical string (ruling 5): an
    association edit would otherwise read as a selector change and trip F5's
    full-rebuild promotion.
    """
    import tomllib

    try:
        raw = tomllib.loads(Path(path).read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise click.BadParameter(f"unreadable --source-file {path!r}: {exc}")
    selectors: List[str] = []
    owners: List[str] = []
    associations: Dict[str, List[str]] = {}
    for table in raw.get("source") or []:
        include_canonical: Optional[str] = None
        if table.get("confluence_space"):
            selectors.append(f"space:{table['confluence_space']}")
            include_canonical = parse_selector(selectors[-1]).canonical()
        elif table.get("confluence_page"):
            selectors.append(f"page:{table['confluence_page']}")
            include_canonical = parse_selector(selectors[-1]).canonical()
        elif table.get("confluence_tree"):
            include = f"tree:{table['confluence_tree']}"
            if table.get("depth") is not None:
                include += f":{table['depth']}"
            selectors.append(include)
            include_canonical = parse_selector(selectors[-1]).canonical()
        elif table.get("confluence_label"):
            selectors.append(f"label:{table['confluence_label']}")
            include_canonical = parse_selector(selectors[-1]).canonical()
        for op, key in (("space", "exclude_space"), ("page", "exclude_page"),
            ("tree", "exclude_tree"), ("label", "exclude_label"),
        ):
            for value in table.get(key) or []:
                selectors.append(f"exclude:{op}:{value}")
        for owner in table.get("owners") or []:
            if owner not in owners:
                owners.append(owner)
        documents = [str(v) for v in (table.get("documents") or [])]
        if documents and include_canonical is None:
            # An exclude names no container, so there is nothing for the
            # association to anchor on - authoring one is a mistake, not a
            # no-op to swallow.
            raise click.BadParameter("`documents` needs an include selector in the same "
                f"[[source]] table; {path!r} has one on an exclude-only table"
            )
        if documents and include_canonical is not None:
            # D11: the association anchors on the CONTAINER the selector names.
            associations.setdefault(include_canonical, [])
            for target in documents:
                if target not in associations[include_canonical]:
                    associations[include_canonical].append(target)
    return selectors, owners, associations


def _reap_tombstones(carried: List[Dict[str, Any]], current_resolved: Mapping[str, Any],
    reference_blocks: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Q14's reaper: self-limiting tombstones, no timer.

    Filters the CARRIED prior entries only (Ruling I) - a removal detected this
    run always records, and is reaped at the NEXT ingest if nothing points at
    it; that one-composition survival is what the deleted/archived/deselected
    pins assert. Drops (a) entries whose page re-entered the current resolved
    set (the returned-page staleness), and (b) entries no references block
    still points at - own or any sibling doc space's. The page-id match is
    deliberately host-blind and may over-retain (a foreign-site link carrying
    the same numeric id keeps a tombstone alive one ingest longer): retention
    errs long, never short. Evaluated at the owning space's ingest only - the
    single-writer-correct place; a stale tombstone between a referencing
    space's retraction and this ingest is harmless.
    """
    referenced: Set[str] = set()
    for blocks in reference_blocks:
        for block in (blocks or {}).values():
            for link in block.get("links") or []:
                if link.get("page_id"):
                    referenced.add(str(link["page_id"]))
    return [entry for entry in carried
        if str(entry.get("page_id")) not in current_resolved
        and str(entry.get("page_id")) in referenced
    ]


def _write_doc_space_objects(storage: S3Storage, *,
    space_id: str,
    kb: KnowledgeBase,
    builder: KnowledgeBaseBuilder,
    chunks: List[DocumentChunk],
    prepared_path: Path,
    prior_source: Optional[Dict[str, Any]],
    prior_kb: Optional[KnowledgeBase],
    selectors_changed: bool,
    commit_sha: str,
    connector: Any,
    declared_associations: Optional[Dict[str, List[str]]] = None,
    doc_siblings: Optional[Sequence[DocSibling]] = None,
) -> Tuple[int, int]:
    """`source.json`, then the page bodies, then the retractions - never status.

    Returns `(bodies written, bodies deleted)`. Tombstones are now self-limiting:
    the reaper drops carried entries whose page returned or that no
    reference block still points at; a removal detected this run always records
    (Ruling I) and is reaped at the next ingest if unreferenced. Tombstones used to
    grow monotonically because the retention rule could not be evaluated
    before REFERENCES_REMOTE edges existed.

    A page's body is retracted when the page leaves the set: `get_document`
    reads `documents/<page_id>.md` straight from S3, so a KB tombstone alone
    would keep serving a deleted or unselected page forever, stamped with
    whatever commit last touched it. The deletion reconciles the stored object
    set against the resolved map rather than trusting the diff - which is what
    `list_document_keys` exists for.
    """
    manifest = json.loads((prepared_path / "manifest.json").read_text())
    now = kb.created_at.isoformat()
    current_resolved = {
        str(k): int(v) for k, v in (manifest.get("resolved") or {}).items()
    }
    prior_resolved = {
        str(k): int(v)
        for k, v in ((prior_source or {}).get("resolved") or {}).items()
    }
    # B6: overlapping selection is the operator's call, not the
    # pipeline's - warn, never forbid. Same-site siblings only: two sites can
    # legitimately reuse page ids.
    source_site = manifest.get("site")
    for sib in doc_siblings or []:
        if sib.site != source_site:
            continue
        overlap = sorted(set(current_resolved) & set(sib.resolved or {}))
        if overlap:
            shown = ", ".join(overlap[:5]) + (
                f" (+{len(overlap) - 5} more)" if len(overlap) > 5 else ""
            )
            console.print(f"[yellow]![/yellow] {space_id} and {sib.space_id} "
                f"both select page(s) {shown} (B6: warn, never forbid)"
            )
    # Compute merged_references ONCE - the reaper and source["references"]
    # must see the same view so they agree on which page ids are linked.
    merged_references = _merged_references(builder, prior_source, current_resolved)
    prior_titles = {
        c.qualified_name.split(".", 1)[1]: c.name
        for c in (prior_kb.components if prior_kb else [])
        # Description components are type "document" too; this map is page-keyed
        if c.type == "document" and "." in c.qualified_name and c.qualified_name.startswith("page.")
    }

    # `deleted` and `no longer selected` are different facts, and (c)'s
    # reference resolver will want to tell them apart; `archived` is recoverable
    # by un-archiving, which neither of the others is.
    tombstones = _reap_tombstones(list((prior_source or {}).get("tombstones") or []),
        current_resolved,
        [merged_references, *(sib.references for sib in doc_siblings or [])],
    )
    removal_reason = getattr(connector, "removal_reason", lambda pid: "deleted_upstream")
    for page_id in sorted(prior_resolved):
        if page_id in current_resolved:
            continue
        reason = removal_reason(page_id)
        if reason == "deleted_upstream" and selectors_changed:
            reason = "deselected"
        tombstones.append({
            "page_id": page_id,
            "title": prior_titles.get(page_id, ""),
            "last_version": prior_resolved[page_id],
            "reason": reason,
            "removed_at": now,
        })

    source = {
        "version": "1.0",
        "space_id": space_id,
        "site": manifest.get("site"),
        "connector": manifest.get("connector"),
        "ingested_by": manifest.get("ingested_by") or "",
        "ingested_at": now,
        "commit_sha": commit_sha,
        "selectors": list(manifest.get("selectors") or []),
        "resolved": current_resolved,
        "edited_at": dict(manifest.get("edited_at") or {}),
        "parents": dict(manifest.get("parents") or {}),
        "positions": dict(manifest.get("positions") or {}),
        "collections": dict(manifest.get("collections") or {}),
        "labels": dict(manifest.get("labels") or {}),
        # The link pass's whole input, re-derived every ingest. A page
        # the incremental fetch skipped keeps its prior block verbatim, exactly
        # as its component is carried.
        "titles": dict(manifest.get("titles") or {}),
        "references": merged_references,
        "declared_associations": dict(declared_associations or {}),
        # Every space key on the site, ingested or not: Q10's "N other spaces
        # on this site are not ingested" has no other query-time source.
        "site_spaces": list(manifest.get("site_spaces") or []),
        "tombstones": tombstones,
    }
    storage.write_source(space_id, source)

    by_component: Dict[str, List[DocumentChunk]] = {}
    for chunk in chunks:
        by_component.setdefault(chunk.component_id, []).append(chunk)
    edited_at_raw = dict(manifest.get("edited_at") or {})

    written = 0
    for document in builder.extracted_documents:
        component_id = f"{space_id}::page.{document.doc_id}"
        own = sorted(by_component.get(component_id, []), key=lambda c: c.index)
        body = "".join(f"{chunk_marker(chunk.index)}\n{chunk.text}\n"
            for chunk in own
        )
        storage.write_document(DocumentPage(space_id=space_id,
            page_id=document.doc_id,
            component_id=component_id,
            title=document.title,
            space_key=document.collection_key,
            breadcrumb=document.breadcrumb,
            url_path=document.url_path,
            version=document.version,
            edited_at=edited_at_raw.get(document.doc_id),
            labels=list(document.labels),
            genre=builder.document_genres.get(component_id, []),
            jira_keys=list(dict.fromkeys(document.jira_keys)),
            chunks=len(own),
            commit_sha=commit_sha,
            generated_at=kb.created_at,
            content=body,
        ))
        written += 1

    deleted = 0
    for page_id in storage.list_document_keys(space_id):
        if page_id not in current_resolved:
            storage.delete_document(space_id, page_id)
            deleted += 1

    return written, deleted


def _merged_references(builder: KnowledgeBaseBuilder,
    prior_source: Optional[Dict[str, Any]],
    current_resolved: Dict[str, int],
) -> Dict[str, Any]:
    """See kb_builder.merge_reference_blocks - one rule, two consumers (Ruling L)."""
    return merge_reference_blocks(builder.document_references,
        (prior_source or {}).get("references") or {}, current_resolved,
    )


@cli.command()
@click.argument('repo_url', required=False)
@click.option('--space-id', help='Target space (derived from the repo URL when omitted)')
@click.option('--branch', help='Branch to ingest (default: main, or the CI branch)')
@click.option('--commit-sha', help="The trigger's assertion of the current commit")
@click.option('--mode', type=click.Choice(list(INGEST_MODES)), default='incremental',
    help='full rebuild, or re-extract only changed files'
)
@click.option('--from-ci', is_flag=True,
    help='Pipeline-step origin: read repo, branch and SHA from the CI environment'
)
@click.option('--force', is_flag=True, help='Re-ingest even if this commit is stored')
@click.option('--exclude', multiple=True, help='Glob pattern(s) to exclude')
@click.option('--no-embeddings', is_flag=True, help='Skip embedding generation')
@click.option('--enrich', is_flag=True, help='Generate per-component LLM summaries')
@click.option('--timeout', type=float, default=3600, show_default=True,
    help='Seconds to wait for the ingest; a run still going at the deadline is an error'
)
def trigger(repo_url: Optional[str],
    space_id: Optional[str],
    branch: Optional[str],
    commit_sha: Optional[str],
    mode: str,
    from_ci: bool,
    force: bool,
    exclude: tuple,
    no_embeddings: bool,
    enrich: bool,
    timeout: float = 3600,
) -> None:
    """
    Submit an ingestion request through the trigger tier.

    Every origin reduces to one request `{space_id, repo_url, branch, commit_sha,
    mode}`, and this is the submission point for the two implemented ones:

    \b
      --from-ci   the CI/CD pipeline step origin. The pipeline already knows its
                  repo, branch and exact SHA, so there is no payload to parse and
                  no signature to verify - it authenticates as a caller. Supports
                  GitHub Actions, GitLab CI, Bitbucket Pipelines, CodeBuild /
                  CodePipeline and Jenkins.
      (explicit)  the manual origin - the same request submitted by hand.

    Unlike `ingest`, this goes through the queue, so it is **serialized per
    space**: a second request for the same space waits rather than interleaving
    its writes with the first. It is also idempotent on
    `space_id:commit_sha`.

    Example:
        lorekeeper trigger --from-ci                     # in a CI job
        lorekeeper trigger https://github.com/acme/api --commit-sha abc123
    """
    try:
        config = LorekeeperConfig()

        if from_ci:
            provider = detect_ci_provider()
            request = request_from_ci_env(space_id=space_id, repo_url=repo_url, branch=branch, mode=mode
            )
            console.print(f"[dim]Origin:[/dim] pipeline ({provider})")
        else:
            if not repo_url:
                console.print("[bold red]Error:[/bold red] pass a REPO_URL, or --from-ci to "
                    "read it from the pipeline's environment."
                )
                sys.exit(1)
            request = IngestRequest.for_repo(repo_url,
                space_id=space_id,
                branch=branch or 'main',
                commit_sha=commit_sha or '',
                mode=mode,
                origin='manual',
            )

        console.print(f"[bold blue]Trigger:[/bold blue] {request.describe()}")

        storage = (S3Storage(bucket_name=config.s3_kb_bucket, region=config.aws_region,
                profile=config.aws_profile
            )
            if config.s3_kb_bucket else None
        )
        queue = IngestQueue(lambda req: _handle_request(storage, req,
                force=force,
                exclude=exclude,
                no_embeddings=no_embeddings,
                enrich=enrich,
            ),
            workers=1,
        )
        acceptance = queue.submit(request)
        console.print(f"[green]✓ Accepted[/green] as {request.dedup_key}"
            if acceptance.accepted
            else f"[yellow]Coalesced:[/yellow] {acceptance.reason}"
        )

        completions = queue.process_all(timeout=timeout)
        failures = [c for c in completions if not c.ok]
        for failure in failures:
            console.print(f"[bold red]Failed:[/bold red] {failure.request.describe()} - "
                f"{failure.error}"
            )
        if not queue.last_drain.drained:
            _print_unfinished(queue.last_drain, what="Trigger")
        if failures or not queue.last_drain.drained:
            sys.exit(1)

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@cli.command()
@click.option('--branch', default='main',
    help='Branch to resolve for spaces whose ID carries none'
)
@click.option('--dry-run', is_flag=True,
    help='Report which spaces moved without ingesting them'
)
@click.option('--workers', default=4, help='Spaces to ingest concurrently')
@click.option('--no-embeddings', is_flag=True, help='Skip embedding generation')
@click.option('--timeout', type=float, default=7200, show_default=True,
    help='Seconds to wait for the sweep; spaces still unswept at the deadline are an error'
)
def reconcile(branch: str, dry_run: bool, workers: int, no_embeddings: bool,
    timeout: float = 7200,
) -> None:
    """
    Scheduled reconciliation: re-ingest every space whose branch tip moved.

    The safety net - "periodically resolve each space's branch tip and
    enqueue anything that moved ... for missed or failed triggers from any
    origin". With an in-process queue it is also what repairs a request lost when
    the submitting process died, so it is not optional.

    Freshness only: a space already at its branch tip is skipped without a fetch,
    the same comparison `ingest --incremental` makes.

    Each space is resolved at the branch its own ID names, so a sweep cannot pull
    a feature-branch space up to `main`. `--branch` covers only the IDs that carry
    no branch.
    """
    try:
        config = LorekeeperConfig()
        if not config.s3_kb_bucket:
            console.print("[bold red]Error:[/bold red] S3 bucket not configured. "
                "Set LOREKEEPER_S3_KB_BUCKET."
            )
            sys.exit(1)
        storage = S3Storage(bucket_name=config.s3_kb_bucket, region=config.aws_region,
            profile=config.aws_profile
        )

        spaces = []
        for space_id in storage.list_spaces():
            status = storage.read_status(space_id)
            if status is None:
                continue
            spaces.append((space_id,
                status.repo_url,
                branch_of(space_id) or branch,
                status.last_commit_sha or "",
            ))

        def resolve_head(repo_url: str, ref: str) -> Optional[str]:
            connector = get_connector(repo_url, config)
            try:
                return connector.resolve_head(ref)
            except Exception as exc:  # an unreachable host is not a change
                logger.warning("Could not resolve %s@%s: %s", repo_url, ref, exc)
                return None
            finally:
                connector.cleanup()

        with console.status(f"Resolving {len(spaces)} branch tip(s)..."):
            requests = scheduled_requests(spaces, resolve_head)

        if not requests:
            console.print(f"[green]✓ All {len(spaces)} space(s) up to date[/green]; "
                "nothing enqueued."
            )
            return

        table = Table(title="Spaces whose tip moved")
        table.add_column("Space", style="cyan")
        table.add_column("Stored", style="dim")
        table.add_column("Tip", style="green")
        stored = {sid: sha for sid, _, _, sha in spaces}
        for request in requests:
            table.add_row(request.space_id,
                (stored.get(request.space_id) or "-")[:8],
                request.commit_sha[:8],
            )
        console.print(table)

        if dry_run:
            console.print(f"[yellow]--dry-run:[/yellow] {len(requests)} not enqueued.")
            return

        queue = IngestQueue(lambda req: _handle_request(storage, req, no_embeddings=no_embeddings
            ),
            workers=workers,
            name="lorekeeper-sweep",
        )
        queue.submit_all(requests)
        completions = queue.process_all(timeout=timeout)

        failures = [c for c in completions if not c.ok]
        console.print(f"[green]✓[/green] Swept {len(completions)} space(s); "
            f"{len(completions) - len(failures)} succeeded"
            + (f", {queue.coalesced_count} coalesced" if queue.coalesced_count else "")
        )
        for failure in failures:
            console.print(f"[yellow]![/yellow] {failure.request.space_id}: {failure.error}"
            )
        if not queue.last_drain.drained:
            _print_unfinished(queue.last_drain, what="Sweep")
            sys.exit(1)

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@cli.command()
@click.argument('space_id')
@click.option('--format', 'output_format', type=click.Choice(['json', 'summary', 'stats']), default='summary')
@click.pass_context
def show(ctx: click.Context, space_id: str, output_format: str) -> None:
    """
    Show knowledge base for a space.

    Example:
        lorekeeper show my-repo
        lorekeeper show my-repo --format json
    """
    try:
        config = LorekeeperConfig()
        storage = S3Storage(bucket_name=config.s3_kb_bucket, region=config.aws_region,
            profile=config.aws_profile
        )

        with console.status(f"Loading knowledge base for {space_id}..."):
            kb = storage.read_knowledge_base(space_id)

        if not kb:
            console.print(f"[yellow]No knowledge base found for space:[/yellow] {space_id}")
            sys.exit(1)

        if output_format == 'json':
            console.print(kb.model_dump_json(indent=2, exclude_none=True))
        elif output_format == 'stats':
            _print_kb_stats(kb)
        else:
            _print_kb_summary(kb)

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@cli.command()
@click.pass_context
def list_spaces(ctx: click.Context) -> None:
    """
    List all ingested spaces in the knowledge base.

    Example:
        lorekeeper list-spaces
    """
    try:
        config = LorekeeperConfig()
        storage = S3Storage(bucket_name=config.s3_kb_bucket, region=config.aws_region,
            profile=config.aws_profile
        )

        with console.status("Fetching spaces..."):
            spaces = storage.list_spaces()

        if not spaces:
            console.print("[yellow]No spaces found.[/yellow]")
            return

        table = Table(title="Knowledge Base Spaces")
        table.add_column("Space ID", style="cyan")
        table.add_column("Repository", style="blue")
        table.add_column("Commit", style="dim")
        table.add_column("Ingested", style="green")
        table.add_column("Components", justify="right")

        for space_id in spaces:
            status = storage.read_status(space_id)
            if status:
                table.add_row(space_id,
                    status.repo_url,
                    status.last_commit_sha[:8] if status.last_commit_sha else "N/A",
                    status.last_ingested_at.strftime("%Y-%m-%d %H:%M") if status.last_ingested_at else "N/A",
                    str(status.stats.get("components", "?"))
                )

        console.print(table)

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@cli.group()
def hyperspace() -> None:
    """
    Manage hyperspaces - named sets of spaces that form one system.

    A hyperspace is both the query scoping unit and the cross-repo linking
    boundary: candidate routes for a space's outbound calls come only from the
    other spaces in the same hyperspace. A space belongs to exactly one, so a
    space joins on its first ingest and leaves only by `move-space` (to another
    hyperspace) or `delete-space` (out of the store entirely).

    Example:
        lorekeeper hyperspace create checkout --name "Checkout" --space cart --space orders
        lorekeeper hyperspace move-space cart --from checkout --to basket
        lorekeeper hyperspace list
    """


def _hyperspace_storage() -> S3Storage:
    """Storage handle for the hyperspace commands, failing loudly without a bucket."""
    config = LorekeeperConfig()
    if not config.s3_kb_bucket:
        console.print("[bold red]Error:[/bold red] S3 bucket not configured. "
            "Set LOREKEEPER_S3_KB_BUCKET."
        )
        sys.exit(1)
    return S3Storage(bucket_name=config.s3_kb_bucket, region=config.aws_region,
        profile=config.aws_profile
    )


#: Shared by every membership-changing command. A membership change
#: reconciles the hyperspaces it touches, and that trigger is folded
#: into this contract. `--no-reconcile` exists for the one honest case - staging
#: several changes and reconciling once at the end, which is cheaper than letting
#: each command reconcile - and it prints what it deferred so the deferral cannot
#: be forgotten silently.
_no_reconcile_option = click.option('--no-reconcile', is_flag=True,
    help='Change membership without re-linking (run `hyperspace reconcile` after)'
)


def _defer_notice(hyperspace_ids: List[str]) -> None:
    console.print("[yellow]--no-reconcile:[/yellow] cross-repo edges now reflect the previous "
        f"membership. Run `lorekeeper hyperspace reconcile {' '.join(hyperspace_ids)}` "
        "to re-link; until then a pending edge whose target just became visible "
        "stays pending (it is never resolved at query time)."
    )


@hyperspace.command('create')
@click.argument('hyperspace_id')
@click.option('--name', help='Human-readable name (defaults to the ID)')
@click.option('--description', help='What system this hyperspace represents')
@click.option('--space', 'spaces', multiple=True, help='Space ID(s) to include (repeatable)')
@click.option('--force', is_flag=True, help='Overwrite an existing hyperspace')
@_no_reconcile_option
def hyperspace_create(hyperspace_id: str,
    name: Optional[str],
    description: Optional[str],
    spaces: tuple,
    force: bool,
    no_reconcile: bool = False,
) -> None:
    """Create a hyperspace, optionally with its initial spaces."""
    try:
        storage = _hyperspace_storage()

        if storage.read_hyperspace(hyperspace_id) and not force:
            console.print(f"[bold red]Error:[/bold red] hyperspace '{hyperspace_id}' already exists. "
                "Use `hyperspace update` / `hyperspace add-space`, or --force to replace it."
            )
            sys.exit(1)

        _guard_single_membership(storage, spaces, hyperspace_id)

        # Creation is the one place the embedding pin is written - the
        # design records the model and dimension on the hyperspace so ingest
        # and serve can refuse a mismatched configuration before any vector is
        # written or queried. Re-creating (--force) is the sanctioned pin
        # change; nothing else touches these two fields. The ignore is the
        # pydantic-settings false positive every bare LorekeeperConfig() call
        # in this file carries: all fields default, the plugin disagrees.
        embedding = LorekeeperConfig().models.embedding  # type: ignore[call-arg]
        record = Hyperspace(id=hyperspace_id,
            name=name or hyperspace_id,
            description=description,
            space_ids=list(dict.fromkeys(spaces)),
            embedding_model_id=embedding.id,
            embedding_dimension=embedding.dimension,
        )
        key = storage.write_hyperspace(record)

        console.print(f"[green]✓[/green] Hyperspace [cyan]{record.id}[/cyan] written to {key} "
            f"with {len(record.space_ids)} space(s)"
        )
        if len(record.space_ids) < 2:
            console.print("[yellow]Note:[/yellow] cross-repo linking needs at least two spaces "
                "in a hyperspace to resolve anything."
            )

        # Creating a populated hyperspace *is* a membership change for those
        # spaces - it is the moment they first have a candidate set - so it
        # reconciles like any other. A one-member hyperspace is not
        # a special case: it resolves nothing, but it is where that member's
        # outbound calls first become recorded *pending* edges.
        if record.space_ids:
            if no_reconcile:
                _defer_notice([hyperspace_id])
            else:
                _reconcile_membership_change(storage,
                    [membership_changed_event(hyperspace_id, added=record.space_ids)],
                    label="affected",
                )

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@hyperspace.command('update')
@click.argument('hyperspace_id')
@click.option('--name', help='New human-readable name')
@click.option('--description', help='New description')
def hyperspace_update(hyperspace_id: str, name: Optional[str], description: Optional[str]
) -> None:
    """Update a hyperspace's name or description (membership: add-space/move-space)."""
    try:
        storage = _hyperspace_storage()
        record = storage.read_hyperspace(hyperspace_id)
        if record is None:
            console.print(f"[bold red]Error:[/bold red] no hyperspace '{hyperspace_id}'")
            sys.exit(1)

        if name is None and description is None:
            console.print("[yellow]Nothing to update.[/yellow] Pass --name or --description.")
            return

        def rename(current: Hyperspace) -> bool:
            if name is not None:
                current.name = name
            if description is not None:
                current.description = description
            return True

        record = _update_hyperspace(storage, hyperspace_id, rename)

        console.print(f"[green]✓[/green] Updated hyperspace [cyan]{record.id}[/cyan]")

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@hyperspace.command('list')
def hyperspace_list() -> None:
    """List hyperspaces and their member spaces."""
    try:
        storage = _hyperspace_storage()

        with console.status("Fetching hyperspaces..."):
            records = _load_hyperspaces(storage)

        if not records:
            console.print("[yellow]No hyperspaces found.[/yellow] Ingestion does not create "
                "one, so `hyperspace create` comes before the first ingest."
            )
            return

        table = Table(title="Hyperspaces")
        table.add_column("ID", style="cyan")
        table.add_column("Name", style="bold")
        table.add_column("Spaces", justify="right")
        table.add_column("Members", style="dim")
        table.add_column("Updated", style="green")

        for record in records:
            table.add_row(record.id,
                record.name,
                str(len(record.space_ids)),
                ", ".join(record.space_ids) or "-",
                record.updated_at.strftime("%Y-%m-%d %H:%M") if record.updated_at else "N/A",
            )

        console.print(table)

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@hyperspace.command('add-space')
@click.argument('hyperspace_id')
@click.argument('space_ids', nargs=-1, required=True)
@_no_reconcile_option
def hyperspace_add_space(hyperspace_id: str, space_ids: tuple, no_reconcile: bool
) -> None:
    """Add one or more spaces to a hyperspace, then re-link its members.

    Adding spaces changes which candidates every member may resolve against, so
    every member is re-linked - not only the ones added. All the spaces named in
    one invocation are one membership change, which is what keeps adding N spaces
    from costing N x members reconciles.
    """
    try:
        storage = _hyperspace_storage()
        record = storage.read_hyperspace(hyperspace_id)
        if record is None:
            console.print(f"[bold red]Error:[/bold red] no hyperspace '{hyperspace_id}'. "
                "Create it first with `hyperspace create`."
            )
            sys.exit(1)

        _guard_single_membership(storage, space_ids, hyperspace_id)

        # Recomputed on every attempt: after a lost race the winner may already
        # have added some of these.
        added: List[str] = []

        def extend(current: Hyperspace) -> bool:
            added[:] = [sid for sid in dict.fromkeys(space_ids) if sid not in current.space_ids]
            current.space_ids.extend(added)
            return bool(added)

        record = _update_hyperspace(storage, hyperspace_id, extend)

        console.print(f"[green]✓[/green] Added {len(added)} space(s) to [cyan]{record.id}[/cyan]; "
            f"now {len(record.space_ids)} member(s)"
        )
        already = [sid for sid in space_ids if sid not in added]
        if already:
            console.print(f"[dim]Already members:[/dim] {', '.join(already)}")

        if not added:
            return  # membership did not change, so nothing was invalidated
        if no_reconcile:
            _defer_notice([hyperspace_id])
            return
        _reconcile_membership_change(storage,
            [membership_changed_event(hyperspace_id, added=added)],
            label="affected",
        )

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@hyperspace.command('delete-space')
@click.argument('space_id')
@click.option('--yes', is_flag=True,
    help='Skip the confirmation prompt (for non-interactive callers)'
)
@_no_reconcile_option
def hyperspace_delete_space(space_id: str, yes: bool, no_reconcile: bool) -> None:
    """Delete a space from the store entirely, then re-link its former siblings.

    Leaving a hyperspace without joining another is not a membership operation -
    a space belongs to exactly one - so removing a space means deleting it. Use
    `move-space` to change which hyperspace it is in.

    Deletion spans three places, not just `spaces/<id>/`: the space's outbound
    fragments live under *other* spaces' prefixes and its vectors in the vector
    index, and leaving either behind keeps reverse queries returning callers from
    a repo that no longer exists.

    The knowledge base costs real Bedrock spend to rebuild, so this confirms
    before destroying anything.
    """
    try:
        storage = _hyperspace_storage()
        record = _hyperspace_for_space(_load_hyperspaces(storage), space_id)
        if record is None:
            console.print(f"[bold red]Error:[/bold red] no space '{space_id}' in any hyperspace"
            )
            sys.exit(1)

        status = storage.read_status(space_id)
        kb = storage.read_knowledge_base(space_id)
        console.print(f"About to delete [cyan]{space_id}[/cyan] from hyperspace "
            f"[cyan]{record.id}[/cyan]: "
            f"{len(kb.components) if kb else 0} component(s), "
            f"{len(storage.list_inbound_callers(space_id))} inbound fragment(s), "
            f"and its vectors"
            + (f" (repo {status.repo_url})" if status and status.repo_url else "")
        )
        if not yes:
            click.confirm("Re-ingesting means paying for embeddings again. Delete it?",
                abort=True,
            )

        # Membership goes first: the space must not be a member when the pass runs,
        # or it would try to re-link objects that are about to disappear.
        def leave(current: Hyperspace) -> bool:
            if space_id not in current.space_ids:
                return False
            current.space_ids = [sid for sid in current.space_ids if sid != space_id]
            return True

        record = _update_hyperspace(storage, record.id, leave)

        _retract_cross_repo_artifacts(storage, space_id)
        vectors = _retract_space_vectors(space_id, kb)
        removed = storage.delete_space_objects(space_id)

        console.print(f"[green]✓[/green] Deleted [cyan]{space_id}[/cyan]: {len(removed)} "
            f"object(s), {vectors} vector(s); [cyan]{record.id}[/cyan] now has "
            f"{len(record.space_ids)} member(s)"
        )

        if no_reconcile:
            _defer_notice([record.id])
            return
        _reconcile_membership_change(storage,
            [membership_changed_event(record.id, removed=[space_id])],
            label="affected",
        )

    except click.Abort:
        console.print("[yellow]Aborted:[/yellow] nothing was deleted.")
        sys.exit(1)
    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@hyperspace.command('move-space')
@click.argument('space_id')
@click.option('--from', 'from_id', required=True, help='Hyperspace to leave')
@click.option('--to', 'to_id', required=True, help='Hyperspace to join')
@_no_reconcile_option
def hyperspace_move_space(space_id: str, from_id: str, to_id: str, no_reconcile: bool
) -> None:
    """Move a space between hyperspaces, re-linking **both**.

    Moving a space between hyperspaces "re-links every member of each affected
    hyperspace - the old and the new".
    It is one command rather than remove-then-add so both hyperspaces are one
    membership change: the moved space is reconciled once, not twice, and the two
    member sets are unioned before any reconcile runs (so no member ever links
    against a half-applied move).
    """
    try:
        storage = _hyperspace_storage()
        source = storage.read_hyperspace(from_id)
        target = storage.read_hyperspace(to_id)
        for hyperspace_id, record in ((from_id, source), (to_id, target)):
            if record is None:
                console.print(f"[bold red]Error:[/bold red] no hyperspace '{hyperspace_id}'"
                )
                sys.exit(1)
        if space_id not in source.space_ids:
            console.print(f"[bold red]Error:[/bold red] '{space_id}' is not a member of "
                f"'{from_id}'"
            )
            sys.exit(1)
        # Two spaces of one id is what a second membership would leak edges across.
        if space_id in target.space_ids:
            console.print(f"[bold red]Error:[/bold red] '{to_id}' already holds a space "
                f"'{space_id}'"
            )
            sys.exit(1)

        left: List[bool] = []

        def leave(current: Hyperspace) -> bool:
            left[:] = [space_id in current.space_ids]
            if not left[0]:
                return False
            current.space_ids = [sid for sid in current.space_ids if sid != space_id]
            return True

        def join(current: Hyperspace) -> bool:
            if space_id in current.space_ids:
                return False
            current.space_ids.append(space_id)
            return True

        source = _update_hyperspace(storage, from_id, leave)
        # Someone else moved it between the check above and this write; joining
        # the target now would give the space a second hyperspace.
        if not left[0]:
            console.print(f"[bold red]Error:[/bold red] '{space_id}' left '{from_id}' "
                f"concurrently; nothing was moved"
            )
            sys.exit(1)
        target = _update_hyperspace(storage, to_id, join)

        console.print(f"[green]✓[/green] Moved [cyan]{space_id}[/cyan] from "
            f"[cyan]{from_id}[/cyan] ({len(source.space_ids)} member(s)) to "
            f"[cyan]{to_id}[/cyan] ({len(target.space_ids)} member(s))"
        )

        if no_reconcile:
            _defer_notice([from_id, to_id])
            return
        # One event per hyperspace, with the moved space in the old one's `removed`
        # and the new one's `added` ("a move publishes to both the old
        # and the new one"). `removed` is what makes the moved space a candidate of
        # the source's pass at all - it is no longer in that member list - and it is
        # the only writer that can retract the edges its lost membership scoped.
        _reconcile_membership_change(storage,
            [
                membership_changed_event(from_id, removed=[space_id]),
                membership_changed_event(to_id, added=[space_id]),
            ],
            label="affected",
        )

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@hyperspace.command('reconcile')
@click.argument('hyperspace_ids', nargs=-1, required=True)
@click.option('--workers', default=4, help='Members to re-link concurrently')
@click.option('--timeout', type=float, default=None,
    help='Seconds to wait for the passes (default: until done); stopping early is an error'
)
def hyperspace_reconcile(hyperspace_ids: tuple, workers: int,
    timeout: Optional[float] = None,
) -> None:
    """Re-link every member of these hyperspaces (cross-repo edges only).

    The membership-changing commands do this for you; this is the same operation
    on demand - for repair, and after `--no-reconcile`. It touches no component, no
    call graph and no prose, and it is the only thing that resolves a pending edge
    whose target arrived after the caller's last ingest.
    """
    try:
        storage = _hyperspace_storage()
        missing = [hid for hid in hyperspace_ids if storage.read_hyperspace(hid) is None]
        if missing:
            console.print(f"[bold red]Error:[/bold red] no hyperspace(s): {', '.join(missing)}"
            )
            sys.exit(1)

        # No membership delta: a repair changes nothing, and a `membership-changed`
        # already puts every member's every edge in scope.
        events = [membership_changed_event(hid) for hid in hyperspace_ids]
        passes = _reconcile_membership_change(storage, events, workers=workers, label="requested",
            timeout=timeout,
        )
        queued = bool(LorekeeperConfig().reconcile_queue_url)  # type: ignore[call-arg]
        if not queued and not any(p.jobs for p in passes):
            console.print("[yellow]Nothing to reconcile:[/yellow] every member's shard is "
                "empty, so re-running the join could only reproduce what is "
                "already stored."
            )
        if any(p.failures for p in passes):
            sys.exit(1)

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@hyperspace.command('repair')
@click.argument('hyperspace_id')
@click.option('--dry-run', is_flag=True, help='Report what would be recorded without writing')
@click.option('--workers', default=4, help='Members to re-link concurrently')
@click.option('--timeout', type=float, default=None,
    help='Seconds to wait for the reconcile (default: until done); stopping early is an error'
)
def hyperspace_repair(hyperspace_id: str, dry_run: bool, workers: int,
    timeout: Optional[float] = None,
) -> None:
    """Record every ingested space the membership lost, then reconcile.

    An ingest writes the space's knowledge base before it records membership. If
    the process crashes or fails between the two, the knowledge base stays in the
    store, in no hyperspace, and no sibling links against it. Older stores
    can hold such spaces too. This finds them - a knowledge base, and
    no membership - and records them in HYPERSPACE_ID with a conditional write.

    A space never linked anywhere counts as an orphan of whichever hyperspace is
    repaired, so run --dry-run first.

    It never takes a space from another hyperspace, since a space belongs to
    exactly one: a space this hyperspace last linked that is now a member
    elsewhere is reported, and `move-space` is the way to change it. An orphan
    whose own status says it last linked in a different hyperspace is reported
    too, rather than guessed into this one.
    """
    try:
        storage = _hyperspace_storage()
        if storage.read_hyperspace(hyperspace_id) is None:
            console.print(f"[bold red]Error:[/bold red] no hyperspace '{hyperspace_id}'")
            sys.exit(1)

        hyperspaces = _load_hyperspaces(storage)
        orphans: List[str] = []
        elsewhere: List[Tuple[str, str]] = []
        foreign: List[Tuple[str, str]] = []
        for space_id in storage.list_spaces():
            status = storage.read_status(space_id)
            if status is None and storage.read_declarations(space_id) is None:
                continue  # no knowledge base: nothing an ingest ever recorded
            linked_in = (status.stats.get("cross_repo_link_hyperspace")
                if status is not None else None
            )
            held = _hyperspace_for_space(hyperspaces, space_id)
            if held is not None:
                if held.id != hyperspace_id and linked_in == hyperspace_id:
                    elsewhere.append((space_id, held.id))
                continue
            if linked_in and linked_in != hyperspace_id:
                foreign.append((space_id, linked_in))
                continue
            orphans.append(space_id)

        for space_id, held_id in elsewhere:
            console.print(f"[yellow]Not moved:[/yellow] {space_id} last linked in "
                f"{hyperspace_id} but is now a member of {held_id}; use `lorekeeper "
                f"hyperspace move-space {space_id} --from {held_id} --to {hyperspace_id}` "
                f"if that is wrong."
            )
        for space_id, linked_in in foreign:
            console.print(f"[yellow]Not recorded:[/yellow] {space_id} is in no hyperspace but "
                f"last linked in {linked_in}; run `lorekeeper hyperspace repair {linked_in}`."
            )
        if not orphans:
            console.print(f"[green]✓[/green] Nothing to repair: every ingested space that "
                f"belongs in [cyan]{hyperspace_id}[/cyan] is recorded."
            )
            return
        if dry_run:
            console.print(f"[yellow]--dry-run:[/yellow] would record {len(orphans)} space(s) in "
                f"[cyan]{hyperspace_id}[/cyan]: {', '.join(orphans)}"
            )
            return

        added: List[str] = []

        def adopt(current: Hyperspace) -> bool:
            # Re-checked per attempt: a concurrent ingest may have recorded one.
            added[:] = [sid for sid in orphans if sid not in current.space_ids]
            current.space_ids.extend(added)
            return bool(added)

        record = _update_hyperspace(storage, hyperspace_id, adopt)
        console.print(f"[green]✓[/green] Recorded {len(added)} space(s) in "
            f"[cyan]{record.id}[/cyan]: {', '.join(added) or '-'}; now "
            f"{len(record.space_ids)} member(s)"
        )
        if not added:
            return
        _reconcile_membership_change(storage,
            [membership_changed_event(hyperspace_id, added=added)],
            workers=workers,
            label="repaired",
            timeout=timeout,
        )

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# doc-config group
#
# Operator-facing read-modify-write of ``hyperspaces/<id>/doc_config.json``.
# Single writer: only this group touches the object, so no locking is needed.
# Creating the config on first write is the L2 flow: if read_doc_config returns
# None for an existing hyperspace, start from HyperspaceDocConfig(hyperspace_id=…).
# A missing hyperspace is always a hard error (sys.exit(1)) so an operator
# typo cannot silently mint a config orphaned from every membership.
# ---------------------------------------------------------------------------


@cli.group('doc-config')
def doc_config() -> None:
    """Manage per-hyperspace document configuration (genre map, service aliases).

    Each subcommand is a read-modify-write of ``hyperspaces/<id>/doc_config.json``
    via storage. All changes are applied by the operator; the ingest path reads
    the config but never writes it.

    Example:
        lorekeeper doc-config set-genre shop "How-to Guide" guide
        lorekeeper doc-config set-alias shop payments-svc pay payments
        lorekeeper doc-config accept-proposal shop pay payments-svc
        lorekeeper doc-config show shop
    """


def _validate_alias(alias: str) -> None:
    """Raise click.BadParameter when *alias* fails the rung-2 token contract."""
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9._-]*[a-z0-9])?", alias):
        raise click.BadParameter(
            f"'{alias}' is not a valid alias — must be a single lowercase token "
            "(letters, digits, dots, underscores, hyphens; start and end with "
            "a letter or digit)",
            param_hint="alias",
        )


def _refuse_conflicting_alias(cfg: HyperspaceDocConfig, service: str, aliases: Iterable[str]
) -> None:
    """Exit non-zero when an alias is already mapped to a *different* service.

    `build_dictionary` flattens the service -> aliases map into
    `aliases[token] = (service, provenance)`, a plain dict: the same token under
    two services does not record a tie the way a duplicated declared name does,
    it silently resolves to whichever service sorted last. That contradicts the
    rule the rest of the linker keeps - a genuine tie is recorded, never resolved
    - so the collision is refused at the only place that can still name both
    sides. The CLI is doc_config.json's sole writer, which is what makes an
    authoring-side guard sufficient; a hand-edited file can still collapse.

    Compared lowercased on both sides because that is the form the dictionary
    keys on, so this refuses exactly the pairs that would collide there and no
    others. Re-adding a token to the service it already names is not a collision
    and stays idempotent.
    """
    for alias in aliases:
        token = alias.lower()
        for other, existing in sorted(cfg.aliases.items()):
            if other.lower() == service.lower():
                continue
            if token in {str(value).lower() for value in existing}:
                console.print(f"[bold red]Error:[/bold red] alias '{alias}' is already "
                    f"mapped to service '{other}'. An alias resolves to one service, so "
                    f"remove it from '{other}' first or choose another token."
                )
                sys.exit(1)


def _require_hyperspace(storage: S3Storage, hyperspace_id: str) -> None:
    """Exit non-zero when the named hyperspace doesn't exist.

    Doc-config lives under the hyperspace's prefix; creating it for an unknown
    ID would produce an orphan the membership commands never touch.
    """
    if storage.read_hyperspace(hyperspace_id) is None:
        console.print(f"[bold red]Error:[/bold red] no hyperspace '{hyperspace_id}'")
        sys.exit(1)


def _load_or_empty_doc_config(storage: S3Storage, hyperspace_id: str) -> HyperspaceDocConfig:
    """Return the stored config, or an empty one when the file doesn't exist yet.

    L2 flow: the first write creates the file; no pre-existing object is required.
    """
    existing = storage.read_doc_config(hyperspace_id)
    if existing is None:
        return HyperspaceDocConfig(hyperspace_id=hyperspace_id)
    return existing


@doc_config.command('show')
@click.argument('hyperspace_id')
def doc_config_show(hyperspace_id: str) -> None:
    """Print the genre map, aliases (with provenance), and pending proposals."""
    try:
        storage = _hyperspace_storage()
        _require_hyperspace(storage, hyperspace_id)

        cfg = storage.read_doc_config(hyperspace_id)
        proposals = storage.read_alias_proposals(hyperspace_id)

        console.print(f"[bold cyan]doc-config:[/bold cyan] {hyperspace_id}")

        # Genre map
        console.print("\n[bold]Genre map[/bold]")
        if cfg and cfg.genre_map:
            for label, genre in sorted(cfg.genre_map.items()):
                console.print(f"  {label!r} -> {genre}")
        else:
            console.print("  (empty — identity map applies)")

        # Aliases with provenance
        console.print("\n[bold]Aliases[/bold]")
        if cfg and cfg.aliases:
            for service, aliases in sorted(cfg.aliases.items()):
                for alias in aliases:
                    # Absent key in alias_provenance means human (A7).
                    prov = cfg.alias_provenance.get(alias, "human")
                    # Escape brackets so Rich does not interpret the provenance
                    # label as a markup tag.
                    console.print(f"  {service}: {alias}  \\[{prov}]")
        else:
            console.print("  (none)")

        # Pending proposals
        console.print("\n[bold]Pending proposals[/bold]")
        if proposals:
            for alias, service in sorted(proposals.items()):
                console.print(f"  {alias} -> {service}")
        else:
            console.print("  (none)")

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@doc_config.command('set-genre')
@click.argument('hyperspace_id')
@click.argument('label')
@click.argument('genre')
def doc_config_set_genre(hyperspace_id: str, label: str, genre: str) -> None:
    """Map a Confluence page label to a closed-vocabulary genre.

    GENRE must be one of: runbook, adr, guide, spec, meeting-notes,
    reference, unlabelled.
    """
    try:
        if genre not in GENRE_VOCABULARY:
            console.print(
                f"[bold red]Error:[/bold red] '{genre}' is not a valid genre. "
                f"Must be one of: {', '.join(sorted(GENRE_VOCABULARY))}"
            )
            sys.exit(1)

        storage = _hyperspace_storage()
        _require_hyperspace(storage, hyperspace_id)

        cfg = _load_or_empty_doc_config(storage, hyperspace_id)
        cfg.genre_map[label] = genre
        key = storage.write_doc_config(cfg)

        console.print(f"[green]✓[/green] genre map updated ({label!r} -> {genre}) "
            f"written to {key}"
        )

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@doc_config.command('set-alias')
@click.argument('hyperspace_id')
@click.argument('service')
@click.argument('aliases', nargs=-1, required=True)
def doc_config_set_alias(hyperspace_id: str, service: str, aliases: tuple) -> None:
    """Add one or more alias tokens for a service name.

    Each ALIAS must be a single lowercase token (letters, digits, dots,
    underscores, hyphens; start and end with a letter or digit). This is the
    rung-2 dictionary-scan contract: the doc linker matches whole tokens, so a
    multi-word or uppercase alias would never produce a hit.

    Operator-provided aliases carry no provenance entry — absent means human (A7).
    """
    try:
        for alias in aliases:
            _validate_alias(alias)

        storage = _hyperspace_storage()
        _require_hyperspace(storage, hyperspace_id)

        cfg = _load_or_empty_doc_config(storage, hyperspace_id)
        # Before any mutation: one token, one service (F2). Refused rather than
        # accepted-and-collapsed, because build_dictionary's alias map has no
        # place to record the tie.
        _refuse_conflicting_alias(cfg, service, aliases)
        existing = list(cfg.aliases.get(service, []))
        for alias in aliases:
            if alias not in existing:
                existing.append(alias)
        cfg.aliases[service] = existing
        # Deliberately no alias_provenance entry: absent == human (A7).
        # Writing "human" would conflate operator-authored aliases with the
        # default and make the llm sentinel meaningless on round-trip.
        key = storage.write_doc_config(cfg)

        console.print(
            f"[green]✓[/green] aliases for '{service}' updated "
            f"({', '.join(aliases)}) written to {key}"
        )

    except SystemExit:
        raise
    except click.BadParameter as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@doc_config.command('accept-proposal')
@click.argument('hyperspace_id')
@click.argument('alias')
@click.argument('service')
def doc_config_accept_proposal(hyperspace_id: str, alias: str, service: str) -> None:
    """Accept an LLM alias proposal, moving it into the alias map.

    Sets alias_provenance[alias] = "llm" (A7) so the doc linker can attribute
    rung-2 hits through this entry to an accepted LLM suggestion rather than
    operator authorship. Removes the entry from the pending proposals file.
    """
    try:
        storage = _hyperspace_storage()
        _require_hyperspace(storage, hyperspace_id)

        proposals = storage.read_alias_proposals(hyperspace_id) or {}
        if alias not in proposals:
            console.print(
                f"[bold red]Error:[/bold red] alias '{alias}' not found in pending "
                f"proposals for hyperspace '{hyperspace_id}'"
            )
            sys.exit(1)

        cfg = _load_or_empty_doc_config(storage, hyperspace_id)
        # The same one-token-one-service refusal as set-alias (F2): an accepted
        # proposal enters the very same map, so a proposal naming a token another
        # service already claims would collapse it just as silently.
        _refuse_conflicting_alias(cfg, service, [alias])
        existing = list(cfg.aliases.get(service, []))
        if alias not in existing:
            existing.append(alias)
        cfg.aliases[service] = existing
        # "llm" stamps this entry as an accepted proposal (A7 provenance rule).
        cfg.alias_provenance[alias] = "llm"
        storage.write_doc_config(cfg)

        # The alias was accepted, so it is no longer pending: drop it and rewrite
        # the file. Membership was checked above, so the `del` cannot miss - and
        # the rewrite happens whether or not the proposal rung is enabled, since
        # this command is the only writer of the proposals object.
        del proposals[alias]
        storage.write_alias_proposals(hyperspace_id, proposals)

        console.print(
            f"[green]✓[/green] accepted alias '{alias}' for service '{service}' "
            "(provenance: llm)"
        )

    except SystemExit:
        raise
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# link-config group
#
# Operator-facing read-modify-write of ``hyperspaces/<id>/link_config.json``,
# the optional alias table a placeholder host's hole variable resolves through.
# Single writer, as doc-config: only this group touches the object. The table
# holds identities only, so a secret-shaped variable or a value carrying a
# credential is refused here - and a refused value is never echoed back.
# ---------------------------------------------------------------------------


@cli.group('link-config')
def link_config() -> None:
    """Manage a hyperspace's host alias table (optional).

    The table maps a placeholder host's variable (``ORDER_SERVICE_URL``,
    ``this.apiBaseUrl``) to the identity or locator it stands for. Nothing
    requires it: write an alias only for a placeholder host the automatic
    rungs cannot resolve, then run ``lorekeeper hyperspace reconcile`` to
    re-link. Values are identities, never secrets.

    \b
    Example:
        lorekeeper link-config set-host --hyperspace shop ORDER_SERVICE_URL http://order-service
        lorekeeper link-config set-host --hyperspace shop --var-file .env
        lorekeeper link-config show --hyperspace shop
        lorekeeper link-config unset-host --hyperspace shop ORDER_SERVICE_URL
    """


def _refuse_malformed_link_config(e: MalformedLinkConfig) -> None:
    """Exit 1 naming the broken object; never its content (it may hold a refused value)."""
    console.print(f"[bold red]Error:[/bold red] {escape(e.key)} is malformed; fix or delete it "
        "before writing", highlight=False, soft_wrap=True)
    sys.exit(1)


def _load_or_empty_link_config(storage: S3Storage, hyperspace_id: str) -> HyperspaceLinkConfig:
    """Return the stored table, or an empty one when the object doesn't exist yet.

    Strict: a malformed stored table raises MalformedLinkConfig rather than reading
    as empty, so a write can never silently replace it.
    """
    existing = storage.read_link_config(hyperspace_id, strict=True)
    if existing is None:
        return HyperspaceLinkConfig(hyperspace_id=hyperspace_id)
    return existing


def _print_hosts(cfg: HyperspaceLinkConfig, deny: list[str]) -> None:
    """Print each host alias as ``variable = value``, sorted; a refused value withheld."""
    if not cfg.hosts:
        console.print(f"no host aliases for {cfg.hyperspace_id}", markup=False,
            highlight=False, soft_wrap=True)
        return
    for variable, value in sorted(cfg.hosts.items()):
        # A hand edit can put a credential in the stored table; the resolver
        # refuses such an entry, and show never prints its value.
        if credential_in_value(value, deny) or is_secret_key(variable, deny):
            value = "<withheld: credential-bearing>"
        # markup=False: a value is operator text, not Rich markup.
        console.print(f"{variable} = {value}", markup=False, highlight=False,
            soft_wrap=True)


_HYPERSPACE_OPTION = click.option('--hyperspace', 'hyperspace_id', required=True,
    metavar='HYPERSPACE_ID')


@link_config.command('show')
@_HYPERSPACE_OPTION
def link_config_show(hyperspace_id: str) -> None:
    """Print each host alias as ``variable = value``, sorted by variable."""
    try:
        storage = _hyperspace_storage()
        _require_hyperspace(storage, hyperspace_id)

        cfg = storage.read_link_config(hyperspace_id, strict=True)
        if cfg is None:
            cfg = HyperspaceLinkConfig(hyperspace_id=hyperspace_id)
        _print_hosts(cfg, LorekeeperConfig().seams.deny_keys)  # type: ignore[call-arg]

    except SystemExit:
        raise
    except MalformedLinkConfig as e:
        _refuse_malformed_link_config(e)
    except Exception:  # noqa: BLE001 - doc-config's contract: any failure exits 1
        # Not the exception text: it may quote a stored value.
        console.print(f"[bold red]Error:[/bold red] could not read the host aliases for "
            f"'{escape(hyperspace_id)}'", highlight=False, soft_wrap=True)
        sys.exit(1)


@link_config.command('set-host')
@_HYPERSPACE_OPTION
@click.argument('pair', nargs=-1, metavar='[VARIABLE VALUE]')
@click.option('--var-file', 'var_file', type=click.Path(exists=True, dir_okay=False,
    path_type=Path), help='Load every alias from a .env or tfvars (HCL or JSON) file')
def link_config_set_host(hyperspace_id: str, pair: tuple[str, ...], var_file: Path | None
) -> None:
    """Map a placeholder host's VARIABLE to VALUE (a hostname or URL).

    Give VARIABLE VALUE, or --var-file PATH to load a .env or tfvars file: each
    pair is written or skipped with its reason, and the resulting table printed.

    Refused: a VARIABLE that is not a placeholder variable name, a secret-shaped
    VARIABLE, or a VALUE that carries a credential (the value is not printed).
    """
    if var_file is not None and not pair:
        _set_hosts_from_var_file(hyperspace_id, var_file)
        return
    if var_file is not None or len(pair) != 2:
        raise click.UsageError("give VARIABLE VALUE, or --var-file PATH, not both")
    variable, value = pair
    try:
        storage = _hyperspace_storage()
        _require_hyperspace(storage, hyperspace_id)

        if not is_hole_variable_name(variable):
            console.print(f"[bold red]Error:[/bold red] '{escape(variable)}' is not a placeholder "
                "variable name", highlight=False, soft_wrap=True)
            sys.exit(1)
        if is_secret_key(variable):
            console.print(f"[bold red]Error:[/bold red] '{escape(variable)}' is secret-shaped; the "
                "link table holds identities, never secrets", highlight=False, soft_wrap=True)
            sys.exit(1)
        # The configured `[seams] deny_keys` too, as the resolver applies them.
        if credential_in_value(value, LorekeeperConfig().seams.deny_keys):  # type: ignore[call-arg]
            console.print(f"[bold red]Error:[/bold red] the value for '{escape(variable)}' carries a "
                "credential and was refused", highlight=False, soft_wrap=True)
            sys.exit(1)

        cfg = _load_or_empty_link_config(storage, hyperspace_id)
        cfg.hosts[variable] = value
        key = storage.write_link_config(cfg)

        console.print(f"[green]✓[/green] host alias {escape(variable)} written to {key}",
            highlight=False, soft_wrap=True)

    except SystemExit:
        raise
    except MalformedLinkConfig as e:
        _refuse_malformed_link_config(e)
    except Exception:  # noqa: BLE001 - doc-config's contract: any failure exits 1
        # Not the exception text: it may quote the value this command exists to
        # keep out of output.
        console.print(f"[bold red]Error:[/bold red] could not write the host alias for "
            f"'{escape(variable)}'", highlight=False, soft_wrap=True)
        sys.exit(1)


def _set_hosts_from_var_file(hyperspace_id: str, path: Path) -> None:
    """``set-host --var-file``: merge a file's accepted pairs into the table in one write.

    The stored table is read strictly before the file is touched, so a malformed
    one exits 1 untouched. A skipped pair is printed by key and reason only.
    """
    try:
        storage = _hyperspace_storage()
        _require_hyperspace(storage, hyperspace_id)

        cfg = _load_or_empty_link_config(storage, hyperspace_id)
        deny = LorekeeperConfig().seams.deny_keys  # type: ignore[call-arg]
        pairs = read_var_file_pairs(path.name, path.read_bytes(), deny=deny)

        for skipped in pairs.skipped:
            console.print(f"skipped {skipped.key}: {skipped.reason}", markup=False,
                highlight=False, soft_wrap=True)
        cfg.hosts.update(pairs.accepted)
        written = len(pairs.accepted)
        key = storage.write_link_config(cfg) if written else None
        console.print(f"written {written}, skipped {len(pairs.skipped)} ({pairs.format})",
            markup=False, highlight=False, soft_wrap=True)
        if key is not None:
            console.print(f"[green]✓[/green] host aliases written to {escape(key)}",
                highlight=False, soft_wrap=True)
        else:
            console.print("nothing written", markup=False, highlight=False, soft_wrap=True)
        _print_hosts(cfg, deny)

    except SystemExit:
        raise
    except MalformedLinkConfig as e:
        _refuse_malformed_link_config(e)
    except Exception:  # noqa: BLE001 - doc-config's contract: any failure exits 1
        # Not the exception text: a parser's message may quote the file's content.
        console.print(f"[bold red]Error:[/bold red] could not load host aliases from "
            f"{escape(path.name)}", highlight=False, soft_wrap=True)
        sys.exit(1)


@link_config.command('unset-host')
@_HYPERSPACE_OPTION
@click.argument('variable')
def link_config_unset_host(hyperspace_id: str, variable: str) -> None:
    """Remove the host alias for VARIABLE."""
    try:
        storage = _hyperspace_storage()
        _require_hyperspace(storage, hyperspace_id)

        cfg = storage.read_link_config(hyperspace_id, strict=True)
        if cfg is None or variable not in cfg.hosts:
            console.print(f"[bold red]Error:[/bold red] no alias for '{escape(variable)}'",
                highlight=False, soft_wrap=True)
            sys.exit(1)
        del cfg.hosts[variable]
        key = storage.write_link_config(cfg)

        console.print(f"[green]✓[/green] host alias {escape(variable)} removed from {key}",
            highlight=False, soft_wrap=True)

    except SystemExit:
        raise
    except MalformedLinkConfig as e:
        _refuse_malformed_link_config(e)
    except Exception:  # noqa: BLE001 - doc-config's contract: any failure exits 1
        # Not the exception text: it may quote a stored value.
        console.print(f"[bold red]Error:[/bold red] could not remove the host alias for "
            f"'{escape(variable)}'", highlight=False, soft_wrap=True)
        sys.exit(1)


@cli.command()
@click.argument('query')
@click.option('--space-id', multiple=True, help='Space ID(s) to search (can specify multiple)')
@click.option('--hyperspace', 'hyperspace_ids', multiple=True,
    help='Scope the search to the spaces in these hyperspace(s)'
)
@click.option('--type', 'component_type', help='Filter by component type')
@click.option('--limit', default=10, help='Maximum results to return')
@click.pass_context
def search(ctx: click.Context,
    query: str,
    space_id: tuple,
    hyperspace_ids: tuple,
    component_type: Optional[str],
    limit: int
) -> None:
    """
    Search for components in the knowledge base.

    Reads one space at a time and keeps only the rows it will print, so peak
    memory is one repo's knowledge base rather than the whole corpus. This command
    used to be a second eager-load-everything path: with no
    `--space-id` it defaulted to every space and read each one's full knowledge
    base into a list, ~2.4 GB at 150 repos, so fixing only the MCP server would
    have left the defect in place here.

    An unfiltered substring search still has to *visit* every space - there is
    nowhere else to look without a real vector index - so pass
    `--space-id` to make it O(spaces named).

    Example:
        lorekeeper search "payment processing"
        lorekeeper search "calculate" --space-id my-repo --type function
        lorekeeper search "payment" --hyperspace checkout
    """
    try:
        config = LorekeeperConfig()
        storage = S3Storage(bucket_name=config.s3_kb_bucket, region=config.aws_region,
            profile=config.aws_profile
        )

        # A hyperspace is the query scoping unit: it expands to its
        # member spaces, unioned with any explicit --space-id.
        if hyperspace_ids:
            scoped: List[str] = list(space_id)
            for hyperspace_id in hyperspace_ids:
                record = storage.read_hyperspace(hyperspace_id)
                if record is None:
                    console.print(f"[bold red]Error:[/bold red] no hyperspace '{hyperspace_id}'"
                    )
                    sys.exit(1)
                scoped.extend(record.space_ids)
            space_id = tuple(dict.fromkeys(scoped))

        # Unfiltered search scans every space; naming spaces (or a hyperspace)
        # avoids that.
        space_ids = list(space_id) if space_id else storage.list_spaces()

        console.print(f"[bold]Searching for:[/bold] {query}")
        console.print(f"[dim]Spaces:[/dim] {', '.join(space_ids)}")

        needle = query.lower()
        rows: List[tuple] = []
        match_count = 0
        with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}")) as progress:
            task = progress.add_task("Searching...", total=len(space_ids))

            for sid in space_ids:
                kb = storage.read_knowledge_base(sid)
                if kb:
                    # Simple text search (TODO: use vector search when available)
                    for component in kb.components:
                        if component_type and component.type != component_type:
                            continue

                        # Search in name, qualified_name, docstring
                        searchable = f"{component.name} {component.qualified_name} {component.docstring or ''}"
                        if needle in searchable.lower():
                            match_count += 1
                            if len(rows) < limit:
                                rows.append((component.type,
                                    component.qualified_name,
                                    component.space_id,
                                    f"{component.file_path}:{component.start_line}",
                                ))
                # The knowledge base goes out of scope here: only the rows to be
                # printed are retained, never the components of every space.
                progress.update(task, advance=1)

        # Display results
        if not match_count:
            console.print("[yellow]No results found.[/yellow]")
            return

        console.print(f"\n[bold green]Found {match_count} results[/bold green] (showing top {limit}):\n")

        table = Table()
        table.add_column("Type", style="cyan")
        table.add_column("Name", style="bold")
        table.add_column("Space", style="dim")
        table.add_column("Location", style="blue")

        for row in rows:
            table.add_row(*row)

        console.print(table)

    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@cli.command()
@click.option('--space', 'space_ids', multiple=True, help='Space ID(s) to serve (default: all)')
@click.option('--local-dir',
    type=click.Path(file_okay=False),
    envvar='LOREKEEPER_LOCAL_KB_DIR',
    help='Serve from a local knowledge-base directory instead of S3'
)
@click.option('--transport',
    type=click.Choice(['stdio']),
    default='stdio',
    help='MCP transport (stdio is what agent hosts speak)'
)
@click.pass_context
def serve(ctx: click.Context,
    space_ids: tuple,
    local_dir: Optional[str],
    transport: str
) -> None:
    """
    Serve the knowledge base to AI agents over MCP.

    Blocks until the client closes the transport. On stdio, stdout is the JSON-RPC
    channel, so all logging is redirected to stderr for the lifetime of the server.

    Example:
        lorekeeper serve
        lorekeeper serve --local-dir ./kb --space my-repo
    """
    import asyncio

    from lorekeeper.mcp_server.server import build_backend, serve_stdio

    # stdout belongs to the protocol from here on: re-point logging at stderr and
    # replace the module-level RichHandler (which writes to stdout).
    logging.basicConfig(level=logging.getLogger().level,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True
    )

    async def run() -> None:
        backend = await build_backend(space_ids=list(space_ids) or None,
            local_dir=Path(local_dir) if local_dir else None
        )
        await serve_stdio(backend)

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logger.info("Interrupted, shutting down")
    except Exception:
        logger.exception("MCP server failed")
        sys.exit(1)


@cli.command('admin-ui')
@click.option(
    '--local-dir',
    type=click.Path(file_okay=False),
    envvar='LOREKEEPER_LOCAL_KB_DIR',
    help='Read a local knowledge-base directory instead of S3'
)
@click.option('--host', default='127.0.0.1', help='Bind address (default: loopback)')
@click.option('--port', default=8080, type=int, help='Port to listen on')
@click.pass_context
def admin_ui(
    ctx: click.Context, local_dir: Optional[str], host: str, port: int
) -> None:
    """
    Serve the read-only admin UI.

    A human-facing browser view: hyperspace list, the cross-repo map, space
    detail, the flat component inventory, keyword search and - once a vector
    index exists - semantic search.

    Read-only: every route is a GET and the reader only ever reads the store's
    keyspace. Ingest, editing and triggering stay in this CLI, which is why the UI
    needs no credentials of its own beyond read access to the store. It binds to
    loopback by default for the same reason - it applies no authentication, so
    exposing it on a network is a decision the operator has to make explicitly.

    Example:
        lorekeeper admin-ui --local-dir ./kb
        lorekeeper admin-ui --port 9000
    """
    import uvicorn

    from lorekeeper.admin.app import build_app_from_config

    try:
        app = build_app_from_config(Path(local_dir) if local_dir else None)
    except Exception as e:
        console.print(f"[red]Cannot start the admin UI:[/red] {e}")
        sys.exit(1)

    console.print(f"[green]Admin UI (read-only)[/green] on http://{host}:{port}/")
    if host not in ("127.0.0.1", "localhost", "::1"):
        console.print(
            "[yellow]Bound beyond loopback and this surface has no "
            "authentication - put it behind one.[/yellow]"
        )
    uvicorn.run(app, host=host, port=port, log_level="info")


@cli.command()
@click.option('--output', '-o',
    type=click.Path(),
    default=DEFAULT_CONFIG_FILE,
    show_default=True,
    help='Where to write the configuration file'
)
@click.pass_context
def init(ctx: click.Context, output: str) -> None:
    """
    Deploy the `lorekeeper` stack and write the configuration file.

    Prompts for the two bucket names, the region and the profile - an existing
    file's values are the defaults - then creates or updates the one
    CloudFormation stack holding every AWS resource the tool needs: the
    knowledge-base bucket, the S3 Vectors bucket and index, the link-step queue
    and its Lambda consumer. Buckets that already exist are adopted. The file is
    rendered from the config field definitions, so it always lists every key the
    tool accepts, and credentials are never written to it.
    """
    import tempfile

    from lorekeeper import deploy as deploy_module

    console.print("[bold]Initializing Lorekeeper...[/bold]\n")

    config_path = Path(output)
    loaded: Dict[str, Any] = {}
    if config_path.exists():
        loaded = _load_config_file(config_path)
        console.print(f"[dim]Existing values from {config_path} are the defaults.[/dim]")

    # Prompt for configuration. An existing file's value is the default in brackets.
    s3_kb_bucket = click.prompt("S3 bucket name for knowledge base", type=str,
        **({"default": loaded["s3_kb_bucket"]} if loaded.get("s3_kb_bucket") else {}),
    )
    s3_vector_bucket = click.prompt("S3 Vectors vector bucket name (semantic search)",
        default=loaded.get("s3_vector_bucket") or f"{s3_kb_bucket}-vectors",
        type=str,
    )
    aws_region = click.prompt("AWS region", default=loaded.get("aws_region") or "us-east-1", type=str)
    aws_profile = click.prompt("AWS profile (blank for the default credential chain)",
        default=loaded.get("aws_profile") or "",
        type=str,
    )
    # The queue half is optional: without it every ingest reconciles in-process.
    with_queue = click.confirm("Deploy the reconcile queue for parallel ingests?"
        + (" (currently deployed)" if loaded.get("reconcile_queue_url") else ""),
        default=True,
    )
    # Asked now, written only after the deploy succeeds, so the file carries the
    # queue URL and a failed deploy leaves nothing behind.
    save = click.confirm(f"Save to {config_path}?", default=True)

    # Unprompted keys keep their loaded values: the file is rendered from this
    # config, not from a fresh one.
    config = LorekeeperConfig(**{**loaded,
        "s3_kb_bucket": s3_kb_bucket,
        "s3_vector_bucket": s3_vector_bucket,
        "aws_region": aws_region,
        "aws_profile": aws_profile or None,
    })

    try:
        # The index's dimension is fixed at creation, so it has to be what the
        # configured model actually returns - one call, read off the response.
        console.print(f"Reading the vector dimension from {config.models.embedding.id}...")
        embedder = EmbeddingGenerator(model_id=config.models.embedding.id,
            region=config.aws_region,
            profile=config.aws_profile,
            batch_size=config.models.embedding.batch_size,
            concurrency=config.models.embedding.concurrency,
        )
        embedder.generate_embedding("lorekeeper", "search_query")
        dimension = embedder.dimensions
        if not dimension:
            raise RuntimeError(f"{config.models.embedding.id} returned no vector")
        console.print(f"  dimension {dimension}")

        root = deploy_module.project_root()
        template = deploy_module.render_template(deploy_module.template_path(root).read_text(),
            kb_bucket=config.s3_kb_bucket,
            vector_bucket=config.s3_vector_bucket,
            index_name=config.vector_index_name,
        )
        parameters = {
            "KnowledgeBaseBucket": config.s3_kb_bucket,
            "VectorBucket": config.s3_vector_bucket,
            "VectorIndexName": config.vector_index_name,
            "VectorDimension": str(dimension),
            **deploy_module.FIXED_PARAMETERS,
        }
        cloudformation, s3, sqs = _deploy_clients(config)
        deployer = deploy_module.StackDeployer(cloudformation, s3, sqs,
            log=lambda message: console.print(f"  {message}"),
        )
        if with_queue:
            with tempfile.TemporaryDirectory(prefix="lorekeeper-init-") as workdir:
                console.print(f"Building the link-step Lambda package from {root}...")
                zip_path, sha256 = deploy_module.build_lambda_zip(root, Path(workdir))
                console.print(f"  {zip_path.stat().st_size / 1_000_000:.1f} MB, sha256 {sha256[:12]}")
                outputs = deployer.deploy_with_queue(template, parameters,
                    kb_bucket=config.s3_kb_bucket, zip_path=zip_path, zip_sha256=sha256,
                )
            queue_url = outputs.get("QueueUrl")
            if not queue_url:
                raise RuntimeError(f"stack {deploy_module.STACK_NAME} has no QueueUrl output")
            config = config.model_copy(update={"reconcile_queue_url": queue_url})
            console.print(f"[green]✓[/green] Stack {deploy_module.STACK_NAME} is up; queue {queue_url}")
        else:
            deployer.deploy_without_queue(template, parameters)
            config = config.model_copy(update={"reconcile_queue_url": None})
            console.print(f"[green]✓[/green] Stack {deploy_module.STACK_NAME} is up without a queue; "
                "ingests reconcile in-process")
    except Exception as e:
        console.print(f"[red]Initialization failed:[/red] {e}")
        sys.exit(1)

    if not save:
        console.print("[yellow]Not saved.[/yellow]")
        return
    config_path.write_text(render_config_toml(config))
    console.print(f"[green]✓[/green] Wrote {config_path}")

    console.print("\n[bold green]✓ Initialization complete![/bold green]")
    console.print("\n[dim]Next steps:[/dim]")
    console.print(f"  1. Review {config_path} - it lists every setting with its default")
    console.print("  2. Run: lorekeeper ingest <repo-url>")


def _load_config_file(path: Path) -> Dict[str, Any]:
    """The keys an existing config file sets, as `init` re-reads them for its defaults."""
    from pydantic_settings import TomlConfigSettingsSource

    return dict(TomlConfigSettingsSource(LorekeeperConfig, toml_file=str(path))())


def _deploy_clients(config: LorekeeperConfig) -> Tuple[Any, Any, Any]:
    """The CloudFormation, S3 and SQS clients `init` deploys with, on the config's profile and region."""
    session = (boto3.Session(profile_name=config.aws_profile, region_name=config.aws_region)
        if config.aws_profile else boto3.Session(region_name=config.aws_region)
    )
    return session.client("cloudformation"), session.client("s3"), session.client("sqs")


# Helper functions

def _incomplete_reasons(stats: dict) -> List[str]:
    """Why this run did not achieve what it set out to, from its own stats.

    Each reason becomes a sentence in `error_message`: "failed" with no reason is
    only marginally better than "completed" with no basis.
    """
    reasons = []
    if stats.get("cross_repo_link") == "failed":
        reasons.append(f"cross-repo linking failed: {stats.get('cross_repo_link_reason')}"
        )
    # Every file failing is a build of nothing; some failing is a repo with a file
    # this extractor cannot read, which is a count, not a failed run.
    if stats.get("discovered_files") and not stats.get("parsed_files"):
        reasons.append(f"all {stats['discovered_files']} discovered file(s) failed to parse"
        )
    return reasons


@dataclass
class _RunStatus:
    """One space's status.json across one ingest: `in_progress` first, terminal last.

    `last_commit_sha` advances only on `completed`. It is what freshness and dedup
    compare against, and it means "the commit whose objects are all in place" - so a
    run that failed leaves the space at the commit it really is at, and the next
    freshness check sees a tip that moved instead of skipping forever.
    """

    storage: S3Storage
    space_id: str
    repo_url: str
    #: The commit the space was complete at before this run, carried unchanged
    #: through `in_progress` and `failed`.
    stored_sha: Optional[str] = None

    def _write(self, status: str, **fields) -> None:
        self.storage.write_status(IngestionStatus(space_id=self.space_id,
            repo_url=self.repo_url,
            last_commit_sha=fields.pop("last_commit_sha", self.stored_sha),
            status=status,
            **fields,
        ))

    def begin(self) -> None:
        """Mark the space mid-run, before anything it owns is rewritten."""
        self._write("in_progress")

    def finish(self, *, commit_sha: str, ingested_at, stats: dict) -> bool:
        """Write the terminal status. Returns True when the run completed."""
        reasons = _incomplete_reasons(stats)
        if reasons:
            self._write("failed",
                last_ingested_at=ingested_at,
                error_message="; ".join(reasons),
                stats=stats,
            )
            return False
        self._write("completed",
            last_commit_sha=commit_sha,
            last_ingested_at=ingested_at,
            stats=stats,
        )
        return True

    def fail(self, error: str) -> None:
        """Record a run that raised. Best-effort: it must not mask the real error."""
        try:
            self._write("failed", error_message=error)
        except Exception as exc:  # noqa: BLE001 - the original failure is the news
            logger.warning("Could not record failed status for %s: %s", self.space_id, exc)


#: The `cross_repo_*` *count* keys `as_stats` reports, named because a doc
#: outcome has to zero exactly these and nothing else. Its shard is
#: DOCUMENTS edges - a different population - and these six keys read 0 in every
#: doc space's status.json before this slice, so zeroing them keeps that value
#: semantics. The pass-level keys (`cross_repo_link` and its hyperspace/scope)
#: describe the pass that ran rather than a population, so they stay as they are.
_CROSS_REPO_COUNT_KEYS = ("cross_repo_edges",
    "cross_repo_pending_edges",
    "cross_repo_edges_total",
    "cross_repo_unmatched_calls",
    "cross_repo_calls",
    "cross_repo_symbol_edges",
)


@dataclass
class LinkOutcome:
    """What the hyperspace-scoped link pass did, so the caller can report it."""

    hyperspace_id: str = ""
    scope: List[str] = field(default_factory=list)
    edges: Optional[CrossRepoEdges] = None
    routes: int = 0
    calls: int = 0
    #: The annotation half of a doc space's outcome, and the per-rung
    #: statistics. Empty/None for a code space - as_stats stays byte-identical
    #: for every code ingest.
    documented_by: List[DocumentedBy] = field(default_factory=list)
    doc_stats: Optional[Dict[str, int]] = None
    #: The infra half of the annotation idea - the code spaces this infra
    #: space provisions a service for. Empty for every non-infra space.
    provisioned_by: List[ProvisionedBy] = field(default_factory=list)
    #: The variable-name join, written by the same infra space beside `provisioned_by`:
    #: which resource each provisioned code space's configuration variables reach.
    #: Empty for every non-infra space.
    connects_to: List[ConnectsTo] = field(default_factory=list)

    @property
    def edge_count(self) -> int:
        return len(self.edges.edges) if self.edges else 0

    @property
    def is_document_pass(self) -> bool:
        """True when this outcome came from the doc->code join.

        `doc_stats` is the discriminator, not the shard's edge types: a doc space
        whose references resolved to nothing still writes an empty shard, and
        reporting *that* as a code space's zero would put a doc space back inside
        the cross-repo population it is deliberately kept out of.
        """
        return self.doc_stats is not None

    # MERGE NOTE: the hyperspace scoping
    # stays - linking is never store-wide. The resolved/pending split
    # was first applied to the global link block
    # this scoped one replaced; it is carried here so it is not lost. A pending edge
    # is a seam whose target route is not in scope yet: persisted, but counting it as
    # "resolved" overstates what the graph can actually traverse.
    @property
    def resolved_count(self) -> int:
        """Edges with a target. The rest are pending seams."""
        return sum(1 for e in self.edges.edges if not e.pending) if self.edges else 0

    @property
    def pending_count(self) -> int:
        return self.edge_count - self.resolved_count

    @property
    def unmatched_count(self) -> int:
        """Seams whose URL named no service at all, so there was nothing to match.

        The other pending edges *did* resolve an identity and are only waiting for
        the route; collapsing the two hides which of the caller's calls the linker
        could not even attempt.
        """
        return sum(1 for e in self.edges.edges
            if e.pending and e.edge_type == "CALLS_REMOTE"
            and not getattr(e.match, "service", None)
        ) if self.edges else 0

    @property
    def call_count(self) -> int:
        """HTTP call edges alone, resolved or pending. The shard also
        holds IMPORTS and infra edges, and once every language emits imports a
        type-blind count stopped meaning "calls" for anything but Java."""
        return sum(1 for e in self.edges.edges if e.edge_type == "CALLS_REMOTE"
        ) if self.edges else 0

    @property
    def symbol_count(self) -> int:
        """Cross-space symbol edges. Its own number - never added to the HTTP one."""
        return sum(1 for e in self.edges.edges
            if e.edge_type == SYMBOL_EDGE_TYPE
        ) if self.edges else 0

    @property
    def queue_count(self) -> int:
        """Resolved queue edges: EMITS and SUBSCRIBES. Its own number - a
        subscription is not a call and is never summed with one."""
        return sum(1 for e in self.edges.edges
            if e.edge_type in QUEUE_EDGE_TYPES and not e.pending
        ) if self.edges else 0

    @property
    def infra_count(self) -> int:
        """Resolved infra seams: module sources and remote-state reads.
        Its own number - never added to the HTTP or the symbol one."""
        return sum(1 for e in self.edges.edges
            if e.edge_type in INFRA_EDGE_TYPES and not e.pending
        ) if self.edges else 0

    def as_stats(self) -> dict:
        """Durable record for status.json, so the outcome survives the run."""
        stats = {
            "cross_repo_link": "linked",
            "cross_repo_link_hyperspace": self.hyperspace_id,
            "cross_repo_link_scope": self.scope,
            # MERGE NOTE: `cross_repo_edges` counts *traversable*
            # edges, not the document length - a pending edge is a recorded seam, not
            # a hop. The total is reported separately so shard size stays visible.
            "cross_repo_edges": self.resolved_count,
            "cross_repo_pending_edges": self.pending_count,
            "cross_repo_edges_total": self.edge_count,
            # The shard is this space's complete outbound view - one edge per call -
            # so matched (`cross_repo_edges`) and unmatched are both recorded rather
            # than only logged at INFO and then lost with the process.
            "cross_repo_unmatched_calls": self.unmatched_count,
            "cross_repo_calls": self.call_count,
            "cross_repo_symbol_edges": self.symbol_count,
            "cross_repo_infra_edges": self.infra_count,
            "cross_repo_queue_edges": self.queue_count,
            "provisioned_annotations": len(self.provisioned_by),
            "connects_to_annotations": len(self.connects_to),
        }
        # A separate population gets separate keys, and for a doc space that is
        # the ONLY place its edges are counted: the DOCUMENTS shard rides
        # `self.edges` because the fan-out needs it there, so the counts above
        # would otherwise report doc assertions as calls - a value change on keys
        # that read 0 for every doc space before doc linking, and the first half of the
        # summation this population must never enter (F1). `documents_link`
        # already carries documents_edges_resolved/pending, so nothing is lost by
        # zeroing them. The block is absent for a code space, so every code
        # ingest's status.json is byte-identical to before doc linking.
        if self.doc_stats is not None:
            for key in _CROSS_REPO_COUNT_KEYS:
                stats[key] = 0
            stats["documents_link"] = dict(self.doc_stats)
            stats["documents_annotations"] = len(self.documented_by)
        return stats


def _load_hyperspaces(storage: S3Storage) -> List[Hyperspace]:
    """Read every hyperspace definition in the store."""
    loaded = []
    for hyperspace_id in storage.list_hyperspaces():
        hyperspace = storage.read_hyperspace(hyperspace_id)
        if hyperspace:
            loaded.append(hyperspace)
    return loaded


def _hyperspace_for_space(hyperspaces: List[Hyperspace], space_id: str
) -> Optional[Hyperspace]:
    """The one hyperspace a space belongs to, or None if it is in none.

    One, not a list: an edge records no hyperspace and a query applies no boundary
    filter, so a second membership would leak edges between boundaries. Sorted so
    a store that somehow holds two collapses to a fixed answer.
    """
    members = sorted((h for h in hyperspaces if space_id in h.space_ids), key=lambda h: h.id
    )
    return members[0] if members else None


def _guard_single_membership(storage: S3Storage, space_ids: Iterable[str], hyperspace_id: str
) -> None:
    """Refuse to give a space a second hyperspace; moving is the only way to change it."""
    hyperspaces = [h for h in _load_hyperspaces(storage) if h.id != hyperspace_id]
    for space_id in dict.fromkeys(space_ids):
        held = _hyperspace_for_space(hyperspaces, space_id)
        if held is not None:
            raise ValueError(f"space '{space_id}' already belongs to hyperspace '{held.id}'. A "
                f"space belongs to exactly one, so use `lorekeeper hyperspace "
                f"move-space {space_id} --from {held.id} --to {hyperspace_id}`."
            )


def _resolve_ingest_hyperspace(storage: S3Storage, space_id: str, requested: Optional[str]
) -> str:
    """The hyperspace this ingest links in, which must already exist.

    `ingest` always names one, whether or not the space is new. A trigger names
    none, so it resolves membership and can only re-ingest an existing space.
    """
    held = _hyperspace_for_space(_load_hyperspaces(storage), space_id)
    if not requested:
        if held is None:
            raise ValueError(f"space '{space_id}' is in no hyperspace, and a trigger cannot "
                f"create a space. Ingest it first with `lorekeeper ingest <url> "
                f"--space-id {space_id} --hyperspace <id>`."
            )
        return held.id
    if storage.read_hyperspace(requested) is None:
        raise ValueError(f"no hyperspace '{requested}'. Ingestion does not create one, so a "
            f"mistyped name fails here: `lorekeeper hyperspace create {requested}`."
        )
    if held is not None and held.id != requested:
        raise ValueError(f"space '{space_id}' already belongs to hyperspace '{held.id}'. "
            f"Ingesting one source twice as two independent spaces is not "
            f"supported yet, so to change it: `lorekeeper hyperspace move-space "
            f"{space_id} --from {held.id} --to {requested}`."
        )
    return requested


#: Conditional writes a membership change attempts before it gives up. A lost race
#: costs one re-read, so ten only run out when the record is being rewritten
#: continuously - which is worth an error rather than an unbounded spin.
HYPERSPACE_CAS_ATTEMPTS = 10


def _update_hyperspace(storage: S3Storage,
    hyperspace_id: str,
    mutate: Callable[[Hyperspace], bool],
) -> Hyperspace:
    """Read-modify-write `hyperspaces/<id>.json` without losing a concurrent writer.

    Every member's ingest and every membership command mutate this one record, and
    an unconditional write let two ingests finishing together drop one of them.
    So the write is conditional on the version that was read, and a writer
    that lost the race re-reads and re-applies `mutate` to the winner's record.
    `mutate` returns False when the record already says what it would write, so an
    unchanged membership costs no write and cannot conflict.

    A record that is gone on a re-read is the same error as one gone on the first:
    nothing here recreates a hyperspace. A store without versioned reads (the
    test doubles) is written unconditionally, as every write was before.
    """
    read_versioned = getattr(storage, "read_hyperspace_versioned", None)
    for attempt in range(HYPERSPACE_CAS_ATTEMPTS):
        if read_versioned is None:
            record, version = storage.read_hyperspace(hyperspace_id), None
        else:
            record, version = read_versioned(hyperspace_id)
        if record is None:
            raise ValueError(f"hyperspace '{hyperspace_id}' no longer exists; a membership "
                f"change never creates one."
            )
        if not mutate(record):
            return record
        record.updated_at = datetime.utcnow()
        try:
            if version is None:
                storage.write_hyperspace(record)
            else:
                storage.write_hyperspace(record, expected_version=version)
            return record
        except HyperspaceConflict:
            # Jittered, so writers that collided do not collide again in lockstep.
            time.sleep(random.uniform(0, 0.02 * (attempt + 1)))
    raise RuntimeError(f"hyperspace '{hyperspace_id}' changed under every one of "
        f"{HYPERSPACE_CAS_ATTEMPTS} conditional writes; nothing was lost, but this "
        f"change was not applied - run the command again."
    )


def _record_membership(storage: S3Storage, hyperspace_id: str, space_id: str
) -> None:
    """Add `space_id` to its hyperspace, which resolving the ingest proved exists.

    Never creates one: a hyperspace that has gone missing since then is an error,
    not something ingestion mints. An already-recorded member still re-stamps
    `updated_at`, as it always has; the write is conditional like any other, so
    concurrent re-ingests retry rather than overwrite each other.
    """
    def join(record: Hyperspace) -> bool:
        if space_id not in record.space_ids:
            record.space_ids.append(space_id)
        return True

    _update_hyperspace(storage, hyperspace_id, join)


def _index_keys_of(kb: KnowledgeBase) -> Set[str]:
    """Every vector key this knowledge base accounts for.

    Both retraction paths already treat the KB as the statement of what exists;
    chunks broke that only because their keys were not derivable from it (F1). A
    component with no `chunk_count` contributes only itself, which is exactly
    right for every code space and for every object written before the field
    existed. Keys are composed through the tier's `chunk_key`, never by string
    arithmetic: a re-derived shape that drifts deletes live vectors, or lets
    stale ones stand, with no error either way.
    """
    keys = {overview_vector_key(kb.space_id)}
    for component in kb.components:
        keys.add(component.id)
        for i in range(component.chunk_count or 0):
            keys.add(chunk_key(component.id, i))
    return keys


def _retract_space_vectors(space_id: str, kb: Optional[KnowledgeBase]) -> int:
    """Delete a deleted space's entries from the vector index.

    Keys are deterministic, so the outgoing knowledge base is what says which ones
    exist; without a vector bucket configured there is no index to retract from.
    The document and collection component ids in the derived set never had a
    vector, so they are no-op deletes that inflate the reported count - harmless
    to correctness.
    """
    config = LorekeeperConfig()
    if not config.s3_vector_bucket:
        return 0
    keys = (sorted(_index_keys_of(kb)) if kb is not None
        else [overview_vector_key(space_id)]
    )
    index = S3VectorsClient(vector_bucket=config.s3_vector_bucket,
        index_name=config.vector_index_name,
        region=config.aws_region,
        profile=config.aws_profile,
    )
    return index.delete(keys)


class SiblingReadCache:
    """One consumer run's sibling reads: each declaration and KB fetched once.

    A pass of N link jobs read every sibling's declarations once per job, and a
    sibling's full knowledge base whenever `_may_declare_any` could not rule it
    out - N x (N-1) declaration reads per pass, and 85+ KB GETs for one caller
    with 9 outbound calls. The inputs are the same objects for
    every job, so they are read once and handed to all of them.

    Entries are keyed by the sibling's stored commit (`status.last_commit_sha`),
    so a re-ingested sibling is read again rather than served from before its
    ingest. The commit itself is re-read at most once per `max_status_age`
    seconds per space: often enough that a long-running consumer sees a
    re-ingest, rarely enough that a pass costs O(N) status reads, not O(N^2).

    Read-only, in memory, and dropped with the run - the ingest's own hoisted
    read set and the request-scoped query graph are the precedent.
    It changes how often an object is read, never which object: an entry is the
    value `storage` returned for that space at that commit.
    """

    def __init__(self, storage: S3Storage, *, max_status_age: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._storage = storage
        self._max_status_age = max_status_age
        self._clock = clock
        self._lock = threading.Lock()
        #: (kind, space_id) -> lock, so two jobs wanting one object fetch it once.
        self._key_locks: Dict[Tuple[str, str], threading.Lock] = {}
        #: space_id -> (commit, when it was read).
        self._commits: Dict[str, Tuple[Optional[str], float]] = {}
        #: (kind, space_id) -> (commit, value).
        self._entries: Dict[Tuple[str, str], Tuple[Optional[str], Any]] = {}

    def _key_lock(self, key: Tuple[str, str]) -> threading.Lock:
        with self._lock:
            return self._key_locks.setdefault(key, threading.Lock())

    def commit_of(self, space_id: str) -> Optional[str]:
        """The sibling's stored commit, re-read once it is older than the age bound."""
        with self._key_lock(("status", space_id)):
            known = self._commits.get(space_id)
            if known is not None and self._clock() - known[1] < self._max_status_age:
                return known[0]
            status = self._storage.read_status(space_id)
            commit = status.last_commit_sha if status else None
            self._commits[space_id] = (commit, self._clock())
            return commit

    def _read(self, kind: str, space_id: str, fetch: Callable[[str], Any]) -> Any:
        commit = self.commit_of(space_id)
        key = (kind, space_id)
        with self._key_lock(key):
            entry = self._entries.get(key)
            if entry is not None and entry[0] == commit:
                return entry[1]
            value = fetch(space_id)
            self._entries[key] = (commit, value)
            return value

    def read_declarations(self, space_id: str) -> Optional[SpaceDeclarations]:
        return self._read("declarations", space_id, self._storage.read_declarations)

    def read_knowledge_base(self, space_id: str) -> Optional[KnowledgeBase]:
        return self._read("knowledge_base", space_id, self._storage.read_knowledge_base)


def _link_for_space(storage: S3Storage,
    space_id: str,
    client_calls: Optional[List[ClientCall]] = None,
    symbol_imports: Optional[List[SymbolImport]] = None,
    doc_siblings: Optional[List[DocSibling]] = None,
    module_sources: Optional[List[ModuleSource]] = None,
    remote_states: Optional[List[RemoteState]] = None,
    topic_uses: Optional[List[TopicUse]] = None,
    reads: Optional[SiblingReadCache] = None,
) -> LinkOutcome:
    """Resolve cross-repo edges for `space_id` and write only that space's shard.

    Linking is unconditional - every space is in a hyperspace, so every space gets
    a shard, and a lone member simply holds every edge pending. The hyperspace is
    the boundary: candidate routes come only from its members, because at several
    hundred repos a path like `GET /api/users/{id}` recurs in dozens of unrelated
    repos and a store-wide match would confidently connect unrelated products.

    Two further restrictions make the run own exactly one object:

    * only *this space's* outbound calls are resolved, so an ingest never
      recomputes a sibling's edges; and
    * the result is written to `spaces/<space_id>/cross_repo_edges.json`, the
      shard this space is the sole writer of.

    Together those remove the read-modify-write on a shared bucket-root document
    that let two concurrent ingests silently discard each other's edges.

    `reads` is the consumer run's sibling cache; None reads every declaration
    and knowledge base directly, as a single link step always has.
    """
    membership = _hyperspace_for_space(_load_hyperspaces(storage), space_id)
    if membership is None:
        raise ValueError(f"space '{space_id}' belongs to no hyperspace, which the store cannot "
            f"produce: every space joins one on its first ingest and leaves only by "
            f"`hyperspace move-space` or `hyperspace delete-space`."
        )

    declared = (reads or storage).read_declarations(space_id)
    if declared is not None and declared.kind == "docs":
        # The doc->code join: its own pass, so _link_spaces - the code
        # join probe_docs_neutrality measures - is untouched.
        return _link_documents_for_space(storage, space_id, membership,
            doc_siblings=doc_siblings,
            reads=reads,
        )

    # Candidate route spaces: this space's siblings, never the space itself (a
    # CALLS_REMOTE into its own repo would contradict the intra-repo CALLS graph).
    scope = sorted(set(membership.space_ids))
    # The hyperspace's operator alias table, read once per pass and from
    # `storage` - it is per hyperspace, not a sibling's object.
    link_config = storage.read_link_config(membership.id)
    edges, routes, calls = _link_spaces(storage, scope, caller_space_id=space_id, client_calls=client_calls, symbol_imports=symbol_imports,
        module_sources=module_sources, remote_states=remote_states, topic_uses=topic_uses,
        caller_declarations=declared,
        reads=reads,
        link_config=link_config,
    )

    result = edges if edges is not None else CrossRepoEdges(version="1.0", space_id=space_id, edges=[]
    )
    # Written even when empty: the shard is a full replacement, so publishing the
    # space's complete current outbound view is the only way last-write-wins can
    # retract a call it no longer makes.
    storage.write_cross_repo_edges(result)

    # An infra space says which code spaces it provisions a service
    # for. Regenerated each pass from its own components' declared names against
    # the siblings' declared service names - one read of its own KB, bounded by
    # membership like the rest - and written only into the inbound fragments.
    provisioned: List[ProvisionedBy] = []
    connects: List[ConnectsTo] = []
    # An evaluated image is a key too, and it is not in the
    # prefix, so every infra space's own KB is read (one read, the cost one with
    # `provisions` already paid) and the siblings only when either key is present.
    own = ((reads or storage).read_knowledge_base(space_id)
        if declared is not None and declared.kind == "infra" else None
    )
    if own is not None and (own.provisions or _carries_an_image(own)):
        siblings = {
            sid: sibling
            for sid in scope
            if sid != space_id
            for sibling in [(reads or storage).read_declarations(sid)]
            if sibling is not None
        }
        provisioned = provisioned_by_annotations(own, siblings)
        # The variable-name join rides the provisioning match rather than
        # re-deriving it: only the code spaces `provisioned` names are read, one
        # configuration.json each, plus this space's own env_contracts.json - so
        # the reads stay bounded by `provisions`, and a reconcile re-runs it off
        # materialized objects with nothing new fetched.
        if provisioned:
            connects = connects_to_annotations(own,
                storage.read_env_contracts(space_id),
                provisioned,
                {
                    sid: CodeSibling(configuration=storage.read_configuration(sid),
                        declared=siblings.get(sid),
                    )
                    for sid in sorted({note.to_space for note in provisioned})
                },
            )

    return LinkOutcome(hyperspace_id=membership.id,
        scope=scope,
        edges=result,
        routes=routes,
        calls=calls,
        provisioned_by=provisioned,
        connects_to=connects,
    )


def provisioned_by_annotations(infra: KnowledgeBase, siblings: Mapping[str, SpaceDeclarations]
) -> List[ProvisionedBy]:
    """The code spaces `infra` provisions a service for, as space-level annotations.

    A resource's declared service name (`declares["service"]`, a literal `name` on
    an ECS service, a Kubernetes deployment, a Cloud Run service, a Helm release) is
    matched case-insensitively against each sibling **code** space's declared
    `service_name` - the same identity the HTTP join resolves against, read the same
    way. It is an annotation and never an edge, because a name targets no component;
    and it never becomes the infra space's own `service_name`, which is the hazard
    the design's first row records.
    """
    by_name: Dict[str, List[str]] = {}
    for sid, declared in sorted(siblings.items()):
        if declared.kind != "code" or not declared.service_name:
            continue
        by_name.setdefault(declared.service_name.lower(), []).append(sid)
    notes: List[ProvisionedBy] = []
    for component in sorted(infra.components, key=lambda c: c.id):
        for name in (component.declares or {}).get("service", []):
            for sid in by_name.get(name.lower(), []):
                notes.append(ProvisionedBy(from_id=component.id,
                    to_space=sid,
                    source="ast",
                    evidence=f"{component.qualified_name} name = {name}",
                ))
    notes.extend(_image_annotations(infra, siblings))
    return notes


# --- images as a key to the repository that builds them -------------------------------


def _image_annotations(infra: KnowledgeBase, siblings: Mapping[str, SpaceDeclarations]
) -> List[ProvisionedBy]:
    """`kind = "image"` annotations: a resource's evaluated container image names the
    code space that builds it.

    The image is read from `evaluated.values["image"]` only - U5's fold or an
    operator's plan supplies it (ruling R40); a template in source
    (`"${var.image_registry}/ts-order-service:${...}"`) is never parsed here. Its
    basename is matched case-insensitively against each sibling **code** space's
    declared `service_name` AND its repository name (`repo_name_of`), because an
    image is named after what builds it and that is as often the repository as the
    service. A basename that reaches more than one space - a service name here, a
    different repository there - is a tie: logged and left unannotated, never
    picked. Counted apart from the name rule by `kind`, never summed with it.
    """
    by_key: Dict[str, Set[str]] = {}
    for sid, declared in siblings.items():
        if declared.kind != "code":
            continue
        if declared.service_name:
            by_key.setdefault(declared.service_name.lower(), set()).add(sid)
        by_key.setdefault(repo_name_of(sid).lower(), set()).add(sid)
    notes: List[ProvisionedBy] = []
    for component in sorted(infra.components, key=lambda c: c.id):
        evaluated = component.evaluated
        image = evaluated.values.get("image") if evaluated is not None else None
        if evaluated is None or not image:
            continue
        spaces = by_key.get(image_basename(image).lower(), set())
        if len(spaces) > 1:
            logger.debug("Image %s on %s names %d spaces (%s); not annotated",
                image, component.qualified_name, len(spaces), ", ".join(sorted(spaces)),
            )
            continue
        for sid in spaces:
            notes.append(ProvisionedBy(from_id=component.id,
                to_space=sid,
                source=evaluated.provenance.source,
                evidence=f"image = {image} ({component.qualified_name})",
                kind="image",
            ))
    return notes


def _carries_an_image(kb: KnowledgeBase) -> bool:
    """Whether any component has an evaluated container image - the image rule's input."""
    return any(c.evaluated is not None and c.evaluated.values.get("image") for c in kb.components)


def _read_doc_siblings(storage: S3Storage, declarations: List[SpaceDeclarations]
) -> List[DocSibling]:
    """K membership-bounded reads: one source.json per DOC-kind sibling - the
    code join filters doc spaces OUT of its candidates; this pass filters them
    IN (they are the only spaces a page link can resolve into)."""
    siblings: List[DocSibling] = []
    for declared in sorted((d for d in declarations if d.kind == "docs"),
            key=lambda d: d.space_id):
        sib = storage.read_source(declared.space_id) or {}
        siblings.append(DocSibling(space_id=declared.space_id,
            site=sib.get("site"),
            resolved=dict(sib.get("resolved") or {}),
            tombstones=list(sib.get("tombstones") or []),
            references=dict(sib.get("references") or {}),
        ))
    return siblings


def _link_documents_for_space(storage: S3Storage,
    space_id: str,
    membership: Hyperspace,
    own_components: Optional[List[Component]] = None,
    doc_siblings: Optional[List[DocSibling]] = None,
    reads: Optional[SiblingReadCache] = None,
) -> LinkOutcome:
    """Resolve a doc space's references and write only that space's shard.

    Input is the just-written source.json - the pipeline writes it before the
    link step, so ingest and reconcile share one path (ruling 24). Candidates
    come from the doc side's references, never a sibling's exposure.
    """
    source = storage.read_source(space_id) or {}
    pages = page_references_from_source(space_id, source)
    # The declarations and the dictionary are built from the SAME membership set:
    # `link_document_references` trusts its dictionary, so a name known to one
    # and not the other resolves to a space that was never a candidate (M5).
    reader = reads or storage
    declarations = [d for d in (reader.read_declarations(sid)
            for sid in sorted(set(membership.space_ids)) if sid != space_id
        ) if d is not None
    ]
    doc_config = storage.read_doc_config(membership.id)
    if own_components is None:
        own_kb = reader.read_knowledge_base(space_id)
        own_components = list(own_kb.components) if own_kb else []
    if doc_siblings is None:
        # Reconcile and association-refresh reach this pass with no hoisted
        # read set (ruling 24: one path); ingest hands the set it already read.
        doc_siblings = _read_doc_siblings(storage, declarations)
    collection_ids = {
        f"space:{c.qualified_name.split('.', 1)[1]}": c.id
        for c in own_components if c.type == "collection"
    }
    result = link_document_references(space_id, pages,
        build_dictionary(declarations, doc_config),
        declarations=declarations,
        declared_associations=dict(source.get("declared_associations") or {}),
        collection_component_ids=collection_ids,
        own_components=own_components,
        edited_at=dict(source.get("edited_at") or {}),
        page_labels=dict(source.get("labels") or {}),
        read_kb=reader.read_knowledge_base,
        own_resolved=dict(source.get("resolved") or {}),
        own_tombstones=list(source.get("tombstones") or []),
        site=source.get("site"),
        doc_siblings=doc_siblings,
        parents=dict(source.get("parents") or {}),
    )
    shard = CrossRepoEdges(version="1.0", space_id=space_id, edges=result.edges)
    storage.write_cross_repo_edges(shard)
    _maybe_propose_aliases(storage, membership.id, result.unresolved_names, doc_config)
    return LinkOutcome(hyperspace_id=membership.id,
        scope=sorted(set(membership.space_ids)),
        edges=shard,
        documented_by=result.annotations,
        doc_stats=result.statistics,
    )


def _maybe_propose_aliases(storage: S3Storage,
    hyperspace_id: str,
    unresolved: List[str],
    doc_config: Optional[HyperspaceDocConfig],
) -> None:
    """Rung 4, designed and disabled (decision 3). With the flag off this is a
    no-op; with it on and no proposer adapter - and none ships in this slice - it
    logs the names that would be proposed and writes nothing. Nothing here ever
    writes `alias_proposals.json`: that file gains entries only when an adapter
    lands, and today its only writer is `doc-config accept-proposal`."""
    # The file's config idiom - a bare instance, so env > .env > lorekeeper.toml
    # all reach the flag. Ignored rather than parameterised because every field
    # declared `Field(None, ...)` passes its default positionally, which
    # dataclass_transform does not read as a default: mypy therefore calls all 13
    # of them required at every one of these call sites. Suppressed here so this
    # slice adds none of that pre-existing noise, not because a bucket is missing.
    config = LorekeeperConfig()  # type: ignore[call-arg]
    if not config.enable_alias_proposals or not unresolved:
        return
    existing = storage.read_alias_proposals(hyperspace_id) or {}
    pending = names_needing_proposals(unresolved, doc_config, existing)
    if not pending:
        return
    logger.warning("%d unresolved doc service name(s) await an alias proposer; no live "
        "adapter is wired in this slice: %s",
        len(pending), ", ".join(pending),
    )


def _retract_cross_repo_artifacts(storage: S3Storage, space_id: str) -> bool:
    """Drop a departing space's shard and every inbound fragment it wrote.

    Only this space can do it: it owns its shard and is the sole writer of every
    `inbound/*/from_<id>.json` fragment.
    """
    _publish_cross_repo_artifacts(storage, None, caller_spaces=[space_id])
    return storage.delete_cross_repo_edges(space_id)


#: How long an ingest waits for its own space's link step when another holds it -
#: a pass another ingest started, typically. The same budget the ingest-triggered
#: drain has, so an ingest is bounded end to end by one number.
INGEST_LINK_TIMEOUT = 600.0

#: Set on a ReconcileQueue link job's thread while it runs: the queue already
#: holds that space in LINK_GATE, which is not reentrant, and hands the job its
#: pass's read cache. A thread-local rather than an argument because the link
#: callable's `(storage, space_id)` signature is the seam tests substitute at.
_QUEUE_LINK_JOB = threading.local()


class ReconcileIncomplete(RuntimeError):
    """A reconcile stopped at its deadline with link steps still owed.

    Its own type so an ingest can tell "my objects are complete, the pass I
    triggered is not" from its own failure: the first must not rewrite the
    space's status.json as failed, only make the command exit non-zero.
    """

    def __init__(self, message: str, drain: DrainResult) -> None:
        super().__init__(message)
        self.drain = drain


@contextmanager
def _link_step_of(space_id: str, timeout: Optional[float]):
    """Hold `space_id` in LINK_GATE for one link step outside a ReconcileQueue.

    Bounded, because a hung link step holds the gate forever and waiting on it
    unbounded would turn one hang into many; a caller that cannot take it fails
    naming the space rather than linking concurrently with the holder.
    """
    if not LINK_GATE.acquire(space_id, timeout=timeout):
        raise RuntimeError(f"the link step for '{space_id}' is still held by another run "
            f"after {timeout:g}s; not linking concurrently with it"
        )
    try:
        yield
    finally:
        LINK_GATE.release(space_id)


def _reconcile_space(storage: S3Storage, space_id: str,
    reads: Optional[SiblingReadCache] = None,
) -> LinkOutcome:
    """Re-run the cross-repo join for one space and rewrite only its own shard.

    This is the whole of reconciliation for one member. It is
    deliberately **not** an ingest: it re-runs the join and rewrites this space's
    edge shard plus the inbound fragments it owns, "touching no component, no
    call graph and no prose". Nothing is fetched and no commit changes, so
    `status.json` - the commit marker - is left alone; the space is still at the
    commit it was ingested at.

    It is also the only thing that resolves a *pending* edge whose target
    arrived after this space's last ingest; the read path never resolves one.

    One link step per space at a time, from read to save: inside a
    ReconcileQueue job the queue already holds the space in LINK_GATE, so this
    takes it only when called from anywhere else - the Lambda consumer, a local
    worker, a direct call.
    """
    if getattr(_QUEUE_LINK_JOB, "active", False):
        return _reconcile_space_held(storage, space_id, reads or _QUEUE_LINK_JOB.reads)
    with LINK_GATE.hold(space_id):
        return _reconcile_space_held(storage, space_id, reads)


def _reconcile_space_held(storage: S3Storage, space_id: str,
    reads: Optional[SiblingReadCache],
) -> LinkOutcome:
    outcome = _link_for_space(storage, space_id, reads=reads)
    _publish_cross_repo_artifacts(storage, outcome.edges, caller_spaces=[space_id],
        documented_by=outcome.documented_by,
        provisioned_by=outcome.provisioned_by,
        connects_to=outcome.connects_to,
    )
    return outcome


def _refresh_doc_associations(storage: S3Storage, space_id: str,
    associations: Dict[str, List[str]],
) -> str:
    """An association-only edit: reconcile-shaped, never a rebuild (ruling 21).

    Rewrites source.json's declared_associations in place, re-runs the doc
    link pass and republishes the fragments. No fetch, no re-embed, and
    status.json's commit marker is deliberately untouched - the content did
    not change, only the operator's claim about it.

    Returns the scale clause the two gates print, rather than each printing a
    line of its own. The message they used to share disclosed no scale, so a
    flag-only re-ingest retracting a source-file-authored map read exactly
    like a deliberate one-claim edit - and a wipe is the one outcome here an
    operator must not have to diff the store to notice. Counted in (selector,
    target) pairs because that is the unit the operator authored, and
    formatted here so the two gates cannot drift apart.
    """
    source = storage.read_source(space_id) or {}
    stored = source.get("declared_associations") or {}
    before = sum(len(targets) for targets in stored.values())
    source["declared_associations"] = dict(associations)
    storage.write_source(space_id, source)
    with _link_step_of(space_id, INGEST_LINK_TIMEOUT):
        outcome = _link_for_space(storage, space_id)
        _publish_cross_repo_artifacts(storage, outcome.edges, caller_spaces=[space_id],
            documented_by=outcome.documented_by,
            provisioned_by=outcome.provisioned_by,
            connects_to=outcome.connects_to,
        )
    after = sum(len(targets) for targets in associations.values())
    # Kept to one short line on purpose: `console` is 80 columns when stdout is
    # not a terminal, and a count that wraps is a count an operator scans past.
    tail = " - all retracted." if after == 0 and before else " published."
    return f"{before} -> {after} claims, {len(outcome.documented_by)} annotations{tail}"


def _registers_for_pass(storage: S3Storage, space_id: str, scope: ReExamineScope,
    reads: Optional[SiblingReadCache] = None,
) -> bool:
    """The registration predicate, read from what the member stores.

    The scope was already derived from the events (`triggers.scope_for_member`);
    all this adds is the member's own shard, which is the only object registration
    reads - no new artifact, and nothing of anyone else's.

    A shard that is absent counts as empty: linking is unconditional, so the only
    space without one is a departing space whose objects are already gone, and it
    has nothing left to re-resolve.
    """
    shard = storage.read_cross_repo_edges(space_id)
    if registers_for_scope(shard.edges if shard else (), scope):
        return True
    # An unresolved doc name is deliberately NOT an edge, so the shard
    # alone under-registers a doc space (the review's blocker). Its join input
    # is source.json's references block - non-empty means a later arrival may
    # resolve something.
    # A links-only doc space must also register - a `links` block with
    # page_ids feeds REFERENCES_REMOTE resolution, and pending edges there never
    # heal if the space does not run.
    if scope.pending or scope.everything:
        declared = (reads or storage).read_declarations(space_id)
        if declared is not None and declared.kind == "docs":
            source = storage.read_source(space_id) or {}
            return any((block.get("candidates") or block.get("endpoints")
                    or block.get("symbols") or block.get("tokens")
                    or block.get("links"))
                for block in (source.get("references") or {}).values()
            )
    return False


def _reconcile_queue(storage: S3Storage, *, workers: int = 4) -> ReconcileQueue:
    """The in-process reconcile transport, bound to this store.

    The three callables are the only things the queue needs to know about
    storage, which is what keeps `triggers` free of it: who the members are, which
    of them register, and what a per-space link job does.

    `members_of` re-reads the hyperspace on every pass rather than closing over a
    snapshot: a membership change is precisely what causes a pass, so a snapshot
    taken before the change would reconcile the old member set.

    There is no exclusion argument. A member that must do nothing - the space that
    sourced the event - is decided by the event's own `source` field inside the
    pass, so no caller can hand this queue a list of spaces to
    silence.

    One SiblingReadCache per queue, and a queue is built per publish and drained
    once, so the cache lives exactly one `process_all` run.
    """
    def members_of(hyperspace_id: str) -> List[str]:
        record = storage.read_hyperspace(hyperspace_id)
        return list(record.space_ids) if record else []

    reads = SiblingReadCache(storage)

    def link(space_id: str) -> LinkOutcome:
        _QUEUE_LINK_JOB.active, _QUEUE_LINK_JOB.reads = True, reads
        try:
            return _reconcile_space(storage, space_id)
        finally:
            _QUEUE_LINK_JOB.active, _QUEUE_LINK_JOB.reads = False, None

    return ReconcileQueue(members_of=members_of,
        registers=lambda space_id, scope: _registers_for_pass(storage, space_id, scope, reads),
        link=link,
        workers=workers,
    )


def _report_passes(passes: List[ReconcilePass], *, label: str, coalesced: int = 0) -> None:
    """Print what a batch of reconcile passes did.

    A mixed hyperspace reconciles code spaces and doc spaces in the same batch, so
    the sum has to be split by population: DOCUMENTS edges are the
    doc->code join's output and adding them to CALLS_REMOTE/IMPORTS makes one
    number that is neither an answer to "how much of the call graph is
    traversable" nor to "how much prose points at code". Its own clause on the
    same line rather than a line of its own, because that is how the ingest
    summary already reports the other separate population (symbol edges), and
    because a batch with no doc member must keep printing exactly one line.
    """
    linked = [job for p in passes for job in p.jobs]
    declined = sum(len(p.declined) for p in passes)
    outcomes = [job.result for job in linked
        if job.ok and isinstance(job.result, LinkOutcome)
    ]
    resolved = sum(o.resolved_count for o in outcomes if not o.is_document_pass)
    pending = sum(o.pending_count for o in outcomes if not o.is_document_pass)
    doc_resolved = sum(
        (o.doc_stats or {}).get("documents_edges_resolved", 0) for o in outcomes
        if o.is_document_pass
    )
    doc_pending = sum(
        (o.doc_stats or {}).get("documents_edges_pending", 0) for o in outcomes
        if o.is_document_pass
    )
    ref_resolved = sum(
        (o.doc_stats or {}).get("references_remote_resolved", 0) for o in outcomes
        if o.is_document_pass
    )
    ref_pending = sum(
        (o.doc_stats or {}).get("references_remote_pending", 0) for o in outcomes
        if o.is_document_pass
    )
    ref_deleted = sum(
        (o.doc_stats or {}).get("references_remote_tombstoned", 0) for o in outcomes
        if o.is_document_pass
    )
    console.print(f"[green]✓[/green] Reconciled {len(linked)} member(s) of "
        f"{len(passes)} {label} pass(es): {resolved} cross-repo edge(s) "
        f"resolved, {pending} pending"
        + (f"; {doc_resolved} DOCUMENTS edge(s) resolved, {doc_pending} pending"
            if doc_resolved or doc_pending else ""
        )
        + (f"; {ref_resolved} REFERENCES edge(s) resolved, {ref_pending} pending, "
            f"{ref_deleted} deleted"
            if ref_resolved or ref_pending or ref_deleted else ""
        )
        + (f"; {declined} member(s) had nothing to re-resolve"
            if declined else ""
        )
        + (f", {coalesced} ask(s) coalesced" if coalesced else "")
    )
    for job in linked:
        if not job.ok:
            console.print(f"[yellow]![/yellow] Reconcile failed for {job.space_id}: {job.error}"
            )


def _sqs_client(config: LorekeeperConfig) -> Any:
    """The SQS client for the reconcile queue, on the config's profile and region."""
    if config.aws_profile:
        return boto3.Session(profile_name=config.aws_profile).client('sqs', region_name=config.aws_region
        )
    return boto3.client('sqs', region_name=config.aws_region)


def _print_unfinished(drain: DrainResult, *, what: str) -> None:
    """Name what a stopped drain left, in red: silence here would hide it."""
    console.print(f"[bold red]{what} stopped at its deadline before finishing.[/bold red]"
        + (f" Unfinished hyperspace(s): {', '.join(drain.unfinished_hyperspaces)}."
            if drain.unfinished_hyperspaces else "")
        + (f" Unfinished space(s): {', '.join(drain.unfinished_spaces)}."
            if drain.unfinished_spaces else "")
    )


def _publish_events(storage: S3Storage,
    events: List[HyperspaceEvent],
    *,
    workers: int = 4,
    label: str,
    timeout: Optional[float] = 600,
) -> List[ReconcilePass]:
    """Publish hyperspace events and drain the passes they cause.

    The single publish path for both event kinds, because the consumer side does
    not branch on which one it got: each member derives its own scope from the
    event's `name` and `source` and registers itself. A pass publishes nothing, so
    this terminates in one round plus at most one coalesced follow-up.

    With `reconcile_queue_url` configured the events go to the SQS FIFO queue -
    one message per member offered them, grouped by that member - and nothing is
    drained here: this process runs no other space's link step. Without
    one, the in-process queue drains them, and a drain that stops at `timeout`
    names what it left and raises `ReconcileIncomplete` instead of exiting 0.
    """
    if not events:
        return []

    config = LorekeeperConfig()  # type: ignore[call-arg]
    if config.reconcile_queue_url:
        def members_of(hyperspace_id: str) -> List[str]:
            record = storage.read_hyperspace(hyperspace_id)
            return list(record.space_ids) if record else []

        transport = SqsFifoTransport(sqs_client=_sqs_client(config),
            queue_url=config.reconcile_queue_url,
            members_of=members_of,
        )
        transport.publish_all(events)
        console.print(f"[green]✓[/green] Queued {transport.sent_count} link step(s) for "
            f"{len(events)} {label} event(s) on the reconcile queue"
        )
        return []

    queue = _reconcile_queue(storage, workers=workers)
    queue.publish_all(events)
    passes = queue.process_all(timeout=timeout)
    _report_passes(passes, label=label, coalesced=queue.coalesced_count)
    drain = queue.last_drain
    if not drain.drained:
        _print_unfinished(drain, what="Reconcile")
        raise ReconcileIncomplete(f"reconcile stopped at its {timeout:g}s deadline with "
            f"{len(drain.unfinished_spaces)} space(s) unfinished",
            drain,
        )
    return passes


def _reconcile_membership_change(storage: S3Storage,
    events: List[HyperspaceEvent],
    *,
    workers: int = 4,
    label: str = "changed",
    timeout: Optional[float] = 600,
) -> List[ReconcilePass]:
    """Publish a `membership-changed` per affected hyperspace.

    Adding, removing or moving a space "re-links every member of each affected
    hyperspace - the old and the new", so the caller builds one event per
    hyperspace the change touched; for a move that is two, and the moved space is
    in the old one's `removed` and the new one's `added`.

    No member is the `source` of a `membership-changed`, so every member acts on
    it and re-resolves **all** of its edges - membership determines the candidate
    set for every one of them. The events reduce to one pass per hyperspace, so
    adding N spaces to a 150-member hyperspace costs 150 link jobs rather than
    N x 150.
    """
    return _publish_events(storage, events, workers=workers, label=label, timeout=timeout)


def _publish_ingest_completion(storage: S3Storage, space_id: str, *, workers: int = 4,
    timeout: Optional[float] = 600,
) -> List[ReconcilePass]:
    """Publish one `ingestion-completed` into the space's hyperspace.

    One event, because a space has one hyperspace. Called *after* `status.json` is
    written, so no member re-links against a half-written sibling.

    It fires on every completed ingest, not only a first one: an already-joined
    member's re-ingest is exactly the event that resolves a sibling's pending edge
    whose target arrived after the sibling last linked, and repairing that on the
    read path is forbidden.

    The ingesting space does nothing on its own completion, and that is not a
    special case here: it is the event's `source`, and a member ignores an event it
    sourced. The reason it is also a no-op is that membership is recorded *above*
    the ingest's link step, so the link that just ran already resolved this space
    against the current membership and the siblings' current seams. Nothing is lost
    if a sibling changes concurrently: that sibling's own completion publishes its
    own event, and this space registers for *that* pass on the strength of its
    pending edge or its edge into the sibling.
    """
    membership = _hyperspace_for_space(_load_hyperspaces(storage), space_id)
    return _publish_events(storage,
        [ingestion_completed_event(membership.id, space_id)] if membership else [],
        workers=workers,
        label="ingest-completion",
        timeout=timeout,
    )


def _handle_request(storage: Optional[S3Storage], request: IngestRequest, **ingest_kwargs):
    """Execute one trigger request, whatever origin produced it.

    Nothing here inspects `request.origin`: that is the property the trigger tier
    exists to provide. And nothing branches on `mode` either - `full` and
    `incremental` are the same run with a different diff base, which `_run_ingest`
    resolves. A reconcile is not a mode and never reaches here: it travels as a
    `HyperspaceEvent` on the reconcile queue, keyed by hyperspace, not by space.
    """
    return _run_ingest(repo_url=request.repo_url,
        space_id=request.space_id,
        branch=request.branch,
        incremental=request.mode == "incremental",
        **ingest_kwargs,
    )


def _sync_vector_index(config: LorekeeperConfig,
    embeddings,
    prior_kb: Optional[KnowledgeBase] = None,
    current_kb: Optional[KnowledgeBase] = None,
) -> tuple:
    """Publish a space's vectors to S3 Vectors and retract the ones it dropped.

    Returns ``(written, retracted, collapsed)``. A component that disappeared
    between two ingests must be removed explicitly: keys are deterministic so an
    upsert overwrites, but it cannot delete, and a lingering vector would keep
    offering a seed ID that no longer resolves to anything.

    ``collapsed`` is the entries the index would not take because another entry had
    the same key - a knowledge base of 6,215 components can reach the index as
    5,065 vectors with no call having failed.

    Retraction compares the prior component set against the **knowledge base**, not
    against the batch just published: an incremental run publishes only the
    components that changed, so measuring "gone" by the batch would delete
    the vector of every component the commit left alone.
    """
    # The model's own response wins; the configured dimension only declares what to
    # expect, because a wrong one builds an index that rejects the vectors it is for.
    index = S3VectorsClient(vector_bucket=config.s3_vector_bucket,
        index_name=config.vector_index_name,
        region=config.aws_region,
        dimension=embeddings.dimensions or config.models.embedding.dimension,
        profile=config.aws_profile,
    )
    index.ensure_index()
    written = index.put(embeddings.embeddings)

    retracted = 0
    if prior_kb is not None:
        # `_index_keys_of` covers chunk keys too (F1): a chunk key is not a
        # component id, so before it a page that lost a section kept a live
        # seed forever, and `delete-space` leaked the whole chunk population.
        # The `else` branch - deriving `current` from the published batch -
        # must NOT be reached for a doc space: an incremental doc run publishes
        # only changed chunks, so measuring "gone" by the batch would delete
        # every unchanged page's vectors. The doc call site passes `current_kb`
        # always.
        current = (_index_keys_of(current_kb) if current_kb is not None
            else {e.component_id for e in embeddings.embeddings}
        )
        stale = [k for k in sorted(_index_keys_of(prior_kb)) if k not in current]
        if stale:
            retracted = index.delete(stale)

    return written, retracted, index.collapsed_keys


def _calls_from_shard(storage: S3Storage, space_id: str) -> List[ClientCall]:
    """A space's outbound calls, read back off its own edge shard.

    The shard is the only persisted record of the calls a space makes, and each
    edge's match template names the contract it wants - so a re-link needs no side
    lookup and no re-parse of the repo.
    """
    shard = storage.read_cross_repo_edges(space_id)
    if not shard:
        return []
    calls = [ClientCall.from_edge(space_id, edge) for edge in shard.edges]
    return [call for call in calls if call is not None]


def _imports_from_shard(storage: S3Storage, space_id: str) -> List[SymbolImport]:
    """A space's cross-space imports, read back off its own edge shard.

    Same contract as `_calls_from_shard`: the shard's match templates are the
    re-link input, so a reconcile needs no re-parse. Pending imports are read back
    too - they are what a reconcile retries, so an import whose provider is
    ingested later resolves without re-ingesting the importing space.
    """
    shard = storage.read_cross_repo_edges(space_id)
    if not shard:
        return []
    records = [SymbolImport.from_edge(space_id, edge) for edge in shard.edges]
    return [record for record in records if record is not None]


def _module_sources_from_shard(storage: S3Storage, space_id: str) -> List[ModuleSource]:
    """A space's module sources, read back off its own edge shard.

    Same contract as `_calls_from_shard`: the match template is the re-link input,
    pending records included - they are what a reconcile retries when the
    repository a source names is ingested later.
    """
    shard = storage.read_cross_repo_edges(space_id)
    if not shard:
        return []
    records = [ModuleSource.from_edge(space_id, edge) for edge in shard.edges]
    return [record for record in records if record is not None]


def _remote_states_from_shard(storage: S3Storage, space_id: str) -> List[RemoteState]:
    """A space's remote-state reads, read back off its own edge shard."""
    shard = storage.read_cross_repo_edges(space_id)
    if not shard:
        return []
    records = [RemoteState.from_edge(space_id, edge) for edge in shard.edges]
    return [record for record in records if record is not None]


def _topic_uses_from_shard(storage: S3Storage, space_id: str) -> List[TopicUse]:
    """A space's publish / consume sites, read back off its own edge shard."""
    shard = storage.read_cross_repo_edges(space_id)
    if not shard:
        return []
    records = [TopicUse.from_edge(space_id, edge) for edge in shard.edges]
    return [record for record in records if record is not None]


def _routes_of(kb: KnowledgeBase) -> List[Route]:
    """The route contracts a knowledge base declares, as linking candidates."""
    handler_names = {
        component.id: component.qualified_name for component in kb.components
    }
    routes: List[Route] = []
    for component in kb.components:
        if component.type != "route":
            continue
        handlers = kb.handled_by.get(component.id) or []
        route = Route.from_component(component,
            handler_names.get(handlers[0], "") if handlers else "",
        )
        if route is not None:
            routes.append(route)
    return routes


def _declared_service_name(declared: Optional[SpaceDeclarations], space_id: str) -> str:
    """The name a caller's URL addresses this space by.

    The repo name is a fallback for a space that declares nothing, never a second
    identity: matching on it is what leaves a service whose declared name differs
    from its repository unreachable.
    """
    if declared is not None and declared.service_name:
        return declared.service_name
    return repo_name_of(space_id)


def _shares_namespace(declared: str, imported: str) -> bool:
    """True when one dotted name is the other's ancestor, or they are equal."""
    return (declared == imported
        or declared.startswith(f"{imported}.")
        or imported.startswith(f"{declared}.")
    )


def _may_declare_any(declared: Optional[SpaceDeclarations], imported_names: Set[str]
) -> bool:
    """True when this space could hold one of the symbols those imports name.

    A space that declares no namespace was written before the field existed;
    excluding it would silently drop the edges it can still provide.
    """
    if not imported_names:
        return False
    if declared is None or not declared.package_namespaces:
        return True
    return any(_shares_namespace(namespace, imported)
        for namespace in declared.package_namespaces
        for imported in imported_names
    )


def _seams_value_resolver() -> ValueResolver:
    """The `[seams]` provider chain, built per link pass - no cache, so an edited
    `lorekeeper.toml` is what the next reconcile resolves against."""
    return ValueResolver(LorekeeperConfig().seams)  # type: ignore[call-arg]


def _placeholder_host_resolver(storage: S3Storage,
    caller_space_id: str,
    calls: List[ClientCall],
    prefixes: Mapping[str, Optional[SpaceDeclarations]],
    value_resolver: Optional[ValueResolver],
    caller: Optional[SpaceDeclarations] = None,
    *,
    aliases: Mapping[str, str] | None = None,
    alias_source: str = "",
) -> Tuple[Optional[HostResolver], Set[str]]:
    """Resolve the caller's placeholder hosts once, before the candidate loop.

    Returns the per-call lookup the linker consults and the services the rebuilt hosts
    name, which join `referenced` so those spaces' routes are read. Nothing is read
    unless a call's hole names a variable: the caller's own configuration.json (its
    declarations are the ones `_link_for_space` already read, passed in), then - only
    for an infra sibling whose `provisions` names the caller's service - the
    `inbound/<caller>/from_<infra>.json` fragment that sibling wrote, whose
    `provisioned_by` rows name the caller's workloads (their `from_id` IS the workload
    component), and the sibling's env_contracts.json. Never the sibling's knowledge base
    (R51): a sibling that has not linked since the caller arrived wrote no rows for it,
    so the seam stays a placeholder and the reconcile that lets the sibling see the
    caller is the one that resolves it.

    The infra sibling is evidence and never a target: the rebuilt host is matched like
    any literal one, and the candidate loop offers an infra space only for its gateways.
    """
    wanted = [match for match in (call.to_match() for call in calls)
        if match.placeholder and match.variable and not match.service
    ]
    if not wanted:
        return None, set()
    configuration = storage.read_configuration(caller_space_id)
    if caller is None:
        caller = storage.read_declarations(caller_space_id)
    caller_name = _declared_service_name(caller, caller_space_id).lower()
    infra: List[InfraEnvironment] = []
    for sid, declared in sorted(prefixes.items()):
        if (declared is None or declared.kind != "infra"
                or caller_name not in {name.lower() for name in declared.provisions}):
            continue
        fragment = storage.read_inbound_edges(caller_space_id, sid)
        workloads = frozenset(note.from_id
            for note in (fragment.provisioned_by if fragment is not None else [])
            if note.to_space == caller_space_id
            and note.from_id.split("::", 1)[0] == sid
        )
        if workloads:
            infra.append(InfraEnvironment(space_id=sid, workload_ids=workloads,
                contracts=storage.read_env_contracts(sid),
            ))
    resolver = value_resolver if value_resolver is not None else _seams_value_resolver()
    # The names the code siblings answer to, for the chain's name heuristic.
    service_names = {_declared_service_name(declared, sid).lower()
        for sid, declared in prefixes.items()
        if declared is not None and declared.kind == "code" and sid != caller_space_id
    }
    resolved: Dict[Tuple[Optional[str], str, str], Optional[HostResolution]] = {}
    for match in wanted:
        key = (match.placeholder, match.method, match.path)
        if key not in resolved:
            resolved[key] = resolve_placeholder_host(match, configuration=configuration,
                infra=infra, resolver=resolver,
                aliases=aliases, alias_source=alias_source, service_names=service_names,
            )
    services = {r.match.service.lower()
        for r in resolved.values()
        if r is not None and r.match is not None and r.match.service
    }

    def lookup(call: ClientCall, match: HttpMatch) -> Optional[HostResolution]:
        return resolved.get((match.placeholder, match.method, match.path))

    return lookup, services


# `caller_space_id` names the space that OWNS the resulting shard, which the shard
# writer requires and which scopes pending-edge attribution.
def _link_spaces(storage: S3Storage,
    space_ids: List[str],
    caller_space_id: Optional[str] = None,
    client_calls: Optional[List[ClientCall]] = None,
    symbol_imports: Optional[List[SymbolImport]] = None,
    module_sources: Optional[List[ModuleSource]] = None,
    remote_states: Optional[List[RemoteState]] = None,
    topic_uses: Optional[List[TopicUse]] = None,
    value_resolver: Optional[ValueResolver] = None,
    caller_declarations: Optional[SpaceDeclarations] = None,
    reads: Optional[SiblingReadCache] = None,
    link_config: HyperspaceLinkConfig | None = None,
):
    """
    Resolve cross-repo edges over the given spaces. Never writes.

    `space_ids` is the candidate boundary - a hyperspace, never the store.

    Persistence is deliberately *not* here: a resolution can span several spaces,
    while a shard has exactly one owner, so only `_link_for_space` - which knows
    whose shard it is writing - persists.

    Args:
        caller_space_id: when set, resolve only this space's outbound calls and
            offer only the *other* spaces' routes as candidates, and stamp the
            result as that space's shard. When None the pass is symmetric and
            unowned (used to demonstrate what store-wide linking would match).
        client_calls: the caller's calls when the ingesting process still holds
            them; otherwise they are read back off the caller's own shard.
        symbol_imports: the caller's imports, same contract as `client_calls`.
        value_resolver: the value-provider chain a placeholder host is
            resolved through when no literal on either side names a service; built from
            `[seams]` when not given.
        caller_declarations: the caller's declarations when the caller
            already read them, so resolving a placeholder host does not read them twice.
        reads: the consumer run's sibling cache; None reads each
            candidate's declarations and knowledge base directly.
        link_config: the hyperspace's operator alias table, consulted for
            a placeholder host after the repository literals; None (no object) means
            the alias rung is not consulted, an empty table that it is and finds nothing.

    Route contracts come from the target's `knowledge_base.json`, because a caller
    cannot know that `/api/orders/123` has a parameter where `/api/orders/{id}`
    declares one.

    Which space answers to a name cannot be caller-driven, so every member's
    *declarations* are read - a short prefix of its knowledge base, never its
    components - and only the spaces those declarations put in scope are opened in
    full. Matching therefore stays bounded by the caller's fan-out while discovery
    is bounded by hyperspace size.

    Returns:
        (CrossRepoEdges, routes_count, calls_count). Edges is None when there was
        nothing - no call and no import - to resolve.
    """
    if caller_space_id is not None:
        all_calls = (list(client_calls)
            if client_calls is not None
            else _calls_from_shard(storage, caller_space_id)
        )
        all_imports = (list(symbol_imports)
            if symbol_imports is not None
            else _imports_from_shard(storage, caller_space_id)
        )
        # The infra seams, same contract - the build's own records when the
        # ingesting process still holds them, else read back off the shard.
        all_module_sources = (list(module_sources)
            if module_sources is not None
            else _module_sources_from_shard(storage, caller_space_id)
        )
        all_remote_states = (list(remote_states)
            if remote_states is not None
            else _remote_states_from_shard(storage, caller_space_id)
        )
        all_topic_uses = (list(topic_uses)
            if topic_uses is not None
            else _topic_uses_from_shard(storage, caller_space_id)
        )
        candidates = [sid for sid in space_ids if sid != caller_space_id]
    else:
        all_calls = [
            call for sid in space_ids for call in _calls_from_shard(storage, sid)
        ]
        all_imports = [
            record for sid in space_ids for record in _imports_from_shard(storage, sid)
        ]
        all_module_sources = [
            record for sid in space_ids for record in _module_sources_from_shard(storage, sid)
        ]
        all_remote_states = [
            record for sid in space_ids for record in _remote_states_from_shard(storage, sid)
        ]
        all_topic_uses = [
            record for sid in space_ids for record in _topic_uses_from_shard(storage, sid)
        ]
        candidates = list(space_ids)

    if (not all_calls and not all_imports and not all_module_sources
            and not all_remote_states and not all_topic_uses):
        return None, 0, 0

    referenced = {
        match.service.lower()
        for match in (call.to_match() for call in all_calls)
        if match.service
    }
    imported_names = {record.imported_qualified_name for record in all_imports}
    all_routes: List[Route] = []
    all_components: List[Component] = []
    service_names: Dict[str, str] = {}
    # Every candidate's declarations, kept for the infra join below: a module
    # source resolves off `repo_url` and a remote-state read off `state_keys`,
    # both in the same 4 KB prefix this loop already paid for.
    declarations_by_space: Dict[str, SpaceDeclarations] = {}
    # Read up front rather than inside the loop (the same one read per candidate):
    # a placeholder host has to be resolved BEFORE the loop decides which spaces a
    # call addresses, and the infra siblings that may hold its value are found off
    # these same prefixes.
    reader = reads or storage  # the consumer run's sibling cache when there is one
    prefixes = {sid: reader.read_declarations(sid) for sid in candidates}
    host_resolver = None
    if caller_space_id is not None:
        host_resolver, rebuilt_services = _placeholder_host_resolver(storage, caller_space_id,
            all_calls, prefixes, value_resolver, caller_declarations,
            aliases=link_config.hosts if link_config is not None else None,
            alias_source=(f"hyperspaces/{link_config.hyperspace_id}/link_config.json"
                if link_config is not None else ""
            ),
        )
        referenced |= rebuilt_services
    # Declarations the R41 check below reads for spaces OUTSIDE this candidate set,
    # each at most once. Seeded from the prefixes read up front (one read per
    # sibling). `prefixes` is read once above; the ladder
    # runs after the placeholder resolver so a rebuilt host's DNS forms join
    # `addressable` too.
    # The declarations are read up front - once each, as before - because which
    # spaces a call names now depends on them: `<svc>.<ns>.svc` names `<svc>` only
    # when an infra sibling declares `<ns>`. The union of those namespaces goes to the
    # linker, and every rung of each host's DNS ladder joins `addressable` (code
    # spaces only; the infra gateway test below keeps the hosts as written, so an
    # infra space is never opened for a DNS form).
    namespaces = sorted({
        ns.lower()
        for declared in prefixes.values()
        if declared is not None and declared.kind == "infra"
        for ns in declared.namespaces
    })
    addressable = {
        name
        for host in referenced
        for name, _ in candidate_identities(host, set(namespaces))
    }
    infra_targets: Set[str] = set()
    sibling_reads: Dict[str, Optional[SpaceDeclarations]] = dict(prefixes)
    for sid in candidates:
        declared = prefixes[sid]  # read once, above
        if declared is not None:
            declarations_by_space[sid] = declared
        # A doc space is never an HTTP target and never an import target: it only
        # emits edges. Excluded here rather than by suppressing its
        # `package_namespaces`, which would invert the deliberate compatibility
        # rule in `_may_declare_any` and risk dropping edges for old code spaces.
        # An infra space is excluded for the sharper reason: it
        # *provisions* services, so a declared name equal to one it provisions
        # would capture that service's calls and turn the real target's edges
        # pending. Only `code` may answer here; a missing declaration reads as
        # code, the compatibility rule for stores written before the field.
        if declared is not None and declared.kind == "docs":
            continue
        if declared is not None and declared.kind == "infra":
            # An infra space answers for the gateway hostnames it
            # fronts - an API's name, a custom domain - and for nothing else. Its
            # `service_name` (the repo name) and the services it provisions are
            # never HTTP identities here, and it is never an import target.
            # R41, the half of TD26 only the scope can decide: a gateway or hostname
            # equal (case-insensitively) to the declared service name of a code
            # space in this scope is that code space's name, so it is not offered
            # here - the infra space would otherwise capture the service's calls.
            # A resolution decision, not a declaration change: `gateways` /
            # `hostnames` (and `infra.*_declared`) still count it. Siblings'
            # declarations are read only when one of this space's names is
            # referenced at all, and each at most once (`sibling_reads`).
            if any(n.lower() in referenced for n in (*declared.gateways, *declared.hostnames)):
                code_names: Dict[str, str] = {}
                for other in space_ids:
                    if other == sid:
                        continue
                    if other in declarations_by_space:
                        other_declared: Optional[SpaceDeclarations] = declarations_by_space[other]
                    else:
                        if other not in sibling_reads:
                            sibling_reads[other] = reader.read_declarations(other)
                        other_declared = sibling_reads[other]
                    if other_declared is not None and other_declared.kind in ("infra", "docs"):
                        continue
                    code_names.setdefault(
                        _declared_service_name(other_declared, other).lower(), other
                    )
                kept: Dict[str, List[str]] = {"gateways": [], "hostnames": []}
                for field_name, names in (
                    ("gateways", declared.gateways),
                    ("hostnames", declared.hostnames),
                ):
                    for name in names:
                        owner = code_names.get(name.lower())
                        if owner is None:
                            kept[field_name].append(name)
                        else:
                            logger.debug(
                                "%r of %s not offered: code space %s declares that "
                                "service name",
                                name,
                                sid,
                                owner,
                            )
                declared = declared.model_copy(update=kept)
                # R43: a hostname (an Ingress host, a CloudFront alias, ...) fronts
                # no route the space declares, so it is the call's identity and is
                # offered NO route - the call stays pending. Offering the space's
                # routes would resolve it onto an API Gateway route that merely
                # shares the path: a confident wrong edge. Only a `gateway` falls
                # through to the route offer below; the KB is not read for this.
                if not any(g.lower() in referenced for g in declared.gateways):
                    for name in declared.hostnames:
                        if name.lower() in referenced:
                            logger.debug(
                                "%r is a hostname of %s: identity known, no route offered",
                                name,
                                sid,
                            )
            gateway = next((g for g in declared.gateways if g.lower() in referenced), None)
            if gateway is None:
                continue
            kb = reader.read_knowledge_base(sid)
            if kb is None:
                continue
            service_names[sid] = gateway
            infra_targets.add(sid)  # a gateway answers only as written
            all_routes.extend(_routes_of(kb))
            continue
        addressed = _declared_service_name(declared, sid).lower() in addressable
        if not addressed and not _may_declare_any(declared, imported_names):
            continue
        kb = reader.read_knowledge_base(sid)
        if kb is None:
            continue
        all_components.extend(kb.components)
        # Route candidates stay scoped to the services a call names: a space read
        # only to resolve a symbol must not widen the path join's candidate set.
        if not addressed:
            continue
        service_names[sid] = kb.service_name or sid
        all_routes.extend(_routes_of(kb))

    edges = create_cross_repo_edges_file(all_routes,
        all_calls,
        service_names,
        owner_space_id=caller_space_id,
        host_resolver=host_resolver,
        namespaces=namespaces,
        infra_spaces=infra_targets,
    )
    # Two edge populations in one shard, told apart by `edge_type`/`match`: HTTP
    # resolves a path against a route, a symbol resolves a name against a component.
    edges.edges.extend(create_symbol_edges(all_imports, all_components, owner_space_id=caller_space_id
        ).edges
    )
    # The infra seams. A third population in the same shard, told apart by
    # `edge_type` (USES_MODULE / READS_STATE) and by its match templates. Discovery
    # is off the declarations already read; only a matched sibling's components are
    # opened, so the join stays bounded by the caller's fan-out.
    if all_module_sources or all_remote_states:
        def _components_of(sid: str) -> List[Component]:
            kb = reader.read_knowledge_base(sid)
            return list(kb.components) if kb is not None else []

        infra = InfraLinker(all_module_sources, all_remote_states, declarations_by_space,
            _components_of, owner_space_id=caller_space_id,
        ).link()
        edges.edges.extend(infra.edges)
        for source, spaces in infra.ambiguous:
            logger.warning("%s is the repository of more than one space in scope (%s); "
                "the branch matching its ref, else the first, was chosen",
                source, ", ".join(spaces),
            )
    # Queue coupling. A fourth population - EMITS / SUBSCRIBES into the infra
    # resource that provisions the topic - resolved off the `topics` each member
    # declares in the prefix already read; only the declaring space is opened.
    if all_topic_uses:
        def _components_for_topics(sid: str) -> List[Component]:
            kb = reader.read_knowledge_base(sid)
            return list(kb.components) if kb is not None else []

        queue = TopicLinker(all_topic_uses, declarations_by_space, _components_for_topics,
            owner_space_id=caller_space_id,
        ).link()
        edges.edges.extend(queue.edges)
        for topic, spaces in queue.ambiguous:
            logger.warning("topic %s is declared by more than one space in scope (%s); the "
                "first in sorted order was chosen", topic, ", ".join(spaces),
            )
    return edges, len(all_routes), len(all_calls)


#: Characters a space_id may not contain. It prefixes every component ID
#: (``<space_id>::<qualified_name>``) and every S3 key under ``spaces/``, so a
#: separator or path segment leaking in silently addresses the wrong object.
_SPACE_ID_FORBIDDEN = ("/", "\\", ":")


def _strip_repo_suffixes(value: str) -> str:
    """Reduce a URL or path to its final segment with any ``.git`` suffix removed."""
    segment = value.rstrip("/").replace("\\", "/").rsplit("/", 1)[-1]
    # scp-style remotes have no slash before the repo: git@host:owner/repo.git.
    segment = segment.rsplit(":", 1)[-1]
    if segment.endswith(".git"):
        segment = segment[: -len(".git")]
    return segment


def _normalize_repo_url(repo_url: str) -> str:
    """Compare repo identities without tripping over cosmetic URL differences."""
    normalized = repo_url.strip().rstrip('/')
    if normalized.endswith('.git'):
        normalized = normalized[: -len('.git')]
    return normalized.lower()


def _guard_space_id_reuse(storage: S3Storage, space_id: str, repo_url: str, rename: bool
) -> Optional[str]:
    """Refuse to point one space ID at a second repository.

    A space is one repo, and every per-space write is a full replacement - so
    reusing a `--space-id` across two repos does not merge them, it silently
    destroys the first. The only legitimate case is the *same* repo at a new URL
    (a rename or a host move), which `--rename` declares explicitly.

    Returns the previous repo URL when `--rename` accepted a change, so the
    caller can say what happened; None when nothing changed.
    """
    prior = storage.read_status(space_id)
    if prior is None or not prior.repo_url:
        return None
    if _normalize_repo_url(prior.repo_url) == _normalize_repo_url(repo_url):
        return None

    if not rename:
        raise ValueError(f"space '{space_id}' already holds {prior.repo_url}, not {repo_url}. "
            f"A space is one repo and every write is a full replacement, so reusing "
            f"the ID would destroy the existing knowledge base rather than merge "
            f"into it. Use a different --space-id, or pass --rename if this really "
            f"is the same repository at a new URL."
        )
    return prior.repo_url


def _is_duplicate_ingest(prior: Optional[IngestionStatus], commit_sha: str, repo_url: str
) -> bool:
    """True when `space_id:commit_sha` has already been ingested successfully.

    Serialization is paired with dedup on `space_id:commit_sha`: without
    it, a queue that redelivers or a re-triggered webhook rewrites every object
    for a commit already stored, which is pure churn and widens the window in
    which a reader sees a space mid-run.

    Two things are deliberately not deduped:

    * an unresolvable SHA - `LocalGitConnector._local_head` returns "unknown" for
      a directory that is not a git repo, and every such source would otherwise
      collide with every other; and
    * a different `repo_url` at the same SHA, which is the accepted rename case:
      the stored `repo_url` still has to be updated.
    """
    return bool(prior
        and prior.status == "completed"
        and prior.last_commit_sha == commit_sha
        and commit_sha not in ("", "unknown")
        and _normalize_repo_url(prior.repo_url or "") == _normalize_repo_url(repo_url)
    )



def _publish_cross_repo_artifacts(storage: S3Storage,
    edges: Optional[CrossRepoEdges],
    caller_spaces: Optional[List[str]] = None,
    documented_by: Optional[List[DocumentedBy]] = None,
    provisioned_by: Optional[List[ProvisionedBy]] = None,
    connects_to: Optional[List[ConnectsTo]] = None,
) -> tuple[int, int]:
    """
    Shard the linker's output so a lazy query can read one space's worth of it.

    Two per-space views of the same resolved edges, because
    the global `cross_repo_edges.json` answers neither direction without being
    parsed whole:

    - `inbound/<callee>/from_<caller>.json` - the **reverse** direction. A
      component's callers in other repos cannot be derived from the component's own
      space, and scanning every space to find them is the cost this item exists to
      remove. So the calling space publishes what it calls into, one small object
      per (callee space, caller space) pair, and a reverse query lists
      `inbound/<callee>/` to learn exactly which ones to read. This is what makes a
      reverse answer *complete* under lazy reads, not merely cheap.
    - `spaces/<caller>/cross_repo_edges.json` - the **forward** direction: that
      space's outbound edges, so a forward walk crossing a boundary reads one small
      object instead of filtering every edge in the corpus.

    Retraction matters as much as writing: a fragment left behind after its caller
    stopped calling would report a caller that no longer exists. Only the caller
    space writes `from_<caller>.json`, so it is also the only thing that can say
    the edge is gone - fragments owned by `caller_spaces` that the current edge set
    does not justify are deleted, and an outbound shard with no edges is rewritten
    empty rather than left stale.

    Both views are rewritten from the same edge set in the same pass that writes the
    global file, so a shard can never be staler than the file it projects - which
    matters, because a stale *outbound* shard would report a call that no longer
    exists. Every space gets a shard, empty ones included, so no space silently
    falls back to filtering the whole edge file.

    Today's linker is global (it re-links across every space after each ingest), so
    this necessarily writes objects under other spaces' prefixes - the same
    cross-writer compromise the root `cross_repo_edges.json` already makes.
    Per-space linking is what turns that back into single-writer; pass
    `caller_spaces` then.

    Args:
        storage: Store to write through.
        edges: Resolved cross-repo edges (None means "no edges resolved").
        caller_spaces: The caller spaces this call is authoritative for. Defaults
            to every space in the store, matching today's globally-scoped linker;
            pass a subset once linking is sharded per space.
        documented_by: the space-level annotations. They live ONLY here -
            there is no forward copy - so a fragment is justified by its edges
            UNION its annotations, and a doc space that resolved a declared
            association but no edge still gets one.

    Returns:
        (fragments_written, fragments_retracted)
    """
    grouped = group_inbound_edges(edges.edges if edges else [])
    existing = set(storage.list_inbound_fragments())

    # Grouped on the same (callee space, caller space) key the edges use, off the
    # annotation's own from_id: the caller is whichever space the annotated
    # component belongs to. A self-annotation is dropped rather than written -
    # `inbound/X/from_X.json` would claim a space documents itself across a
    # boundary that is not there.
    annotations: Dict[Tuple[str, str], List[DocumentedBy]] = {}
    for note in documented_by or []:
        caller = note.from_id.split("::", 1)[0]
        if caller != note.to_space:
            annotations.setdefault((note.to_space, caller), []).append(note)
    # The infra half, grouped the same way; the two never share a list.
    provisions: Dict[Tuple[str, str], List[ProvisionedBy]] = {}
    for provision in provisioned_by or []:
        caller = provision.from_id.split("::", 1)[0]
        if caller != provision.to_space:
            provisions.setdefault((provision.to_space, caller), []).append(provision)
    # The variable-name join, grouped the same way off the end resource's space - the
    # infra space, the one writer of both annotation kinds into this fragment.
    joins: Dict[Tuple[str, str], List[ConnectsTo]] = {}
    for join in connects_to or []:
        caller = join.from_id.split("::", 1)[0]
        if caller != join.to_space:
            joins.setdefault((join.to_space, caller), []).append(join)

    owned = (set(caller_spaces)
        if caller_spaces is not None
        else set(storage.list_spaces())
        | {caller for _, caller in grouped}
        | {caller for _, caller in annotations}
        | {caller for _, caller in provisions}
        | {caller for _, caller in joins}
        | {caller for _, caller in existing}
    )

    written = 0
    for pair in sorted(set(grouped) | set(annotations) | set(provisions) | set(joins)):
        callee_space, caller_space = pair
        if caller_space not in owned:
            continue
        storage.write_inbound_edges(InboundEdges(callee_space=callee_space, caller_space=caller_space, edges=grouped.get(pair, []),
            documented_by=annotations.get(pair, []),
            provisioned_by=provisions.get(pair, []),
            connects_to=joins.get(pair, []),
        ))
        written += 1

    # MERGE NOTE: this also rewrote
    # `spaces/<caller>/cross_repo_edges.json` from `grouped`. The linker
    # owns that shard and has already written it, and `grouped` is a strict subset -
    # it drops pending edges (no callee to group under) and same-space edges - so
    # rewriting from it silently emptied shards the linker had just filled. The
    # forward half is therefore left to its owner; this function now publishes only
    # the inbound fragments, which is the half nothing else writes.

    retracted = 0
    for callee_space, caller_space in existing:
        if caller_space not in owned:
            continue
        # The union, not `grouped` alone: an annotation-only fragment has no edge
        # to justify it, so retracting on the edge set would delete the fragment
        # this same pass had just written.
        if ((callee_space, caller_space) not in grouped
            and (callee_space, caller_space) not in annotations
            and (callee_space, caller_space) not in provisions
            and (callee_space, caller_space) not in joins
        ):
            storage.delete_inbound_edges(callee_space, caller_space)
            retracted += 1

    return written, retracted


def _derive_space_id(repo_url: str, branch: str, *,
    source_name: Optional[str] = None,
    require_source_name: bool = False,
) -> str:
    """
    Derive a space ID from a repository URL or local path, and the branch.

    Examples:
        https://github.com/user/repo.git   + main   -> repo@main
        https://github.com/u/train-ticket  + master -> train-ticket@master
        git@github.com:user/repo.git       + main   -> repo@main
        /path/to/repo                      + main   -> repo@main

    A space is one repo *on one branch*: two branches are two independent graphs,
    and one shared ID means the second ingest silently replaces the first.

    The space_id prefixes every component ID and every S3 key for the space, so
    a wrong one silently merges two repos into one and the full-replace write
    destroys the first. It used to be derived with ``rstrip('.git')``, which
    strips a *character set* rather than a suffix and so truncated any name
    ending in ``.``, ``g``, ``i`` or ``t`` (``train-ticket`` -> ``train-ticke``,
    ``ts-config`` -> ``ts-conf``). This strips the suffix, and validates the
    result rather than trusting it.

    `require_source_name` is for a source whose URL is not the thing being
    ingested. A Confluence site base names a *site*, not a corpus, so
    `_strip_repo_suffixes` would derive `wiki` from it and two unrelated doc
    spaces would silently share one storage address - and a shared address is a
    full replacement, not a conflict. Such a source passes
    `require_source_name=True` and, when no `source_name` was derived, gets a
    `BadParameter` telling the operator to pass `--space-id` rather than a
    plausible wrong answer.
    """
    if source_name is not None:
        space_id = space_id_for(source_name, branch)
    elif require_source_name:
        raise click.BadParameter(f"cannot derive a space ID from {repo_url!r}: this source's URL names a "
            "site, not the corpus being ingested, and the selector set does not "
            "name exactly one source to derive from. Pass an explicit --space-id."
        )
    else:
        space_id = space_id_for(_strip_repo_suffixes(repo_url), branch)
    _validate_space_id(space_id, repo_url)
    return space_id


def _validate_space_id(space_id: str, repo_url: str) -> None:
    """Reject a space ID that is empty, unsafe as a key, or not a fixed point."""
    def reject(reason: str) -> None:
        raise click.BadParameter(f"space ID {space_id!r} (for {repo_url!r}) {reason}. It prefixes every "
            "component ID and every S3 key for the space; pass a valid --space-id."
        )

    if not space_id or space_id in (".", ".."):
        reject("is empty or a path shorthand")
    for bad in _SPACE_ID_FORBIDDEN:
        if bad in space_id:
            reject(f"contains {bad!r}")
    if any(c.isspace() for c in space_id):
        reject("contains whitespace")
    # Round-trip: re-deriving from the ID itself must return it unchanged. A
    # derivation that keeps mutating its own output is corrupting the name.
    if _strip_repo_suffixes(space_id) != space_id:
        reject("does not round-trip through the derivation")


def _print_kb_summary(kb: KnowledgeBase) -> None:
    """Print a summary of a knowledge base."""
    console.print()
    console.print(f"[bold]Space ID:[/bold] {kb.space_id}")
    console.print(f"[bold]Service name:[/bold] {kb.service_name or kb.space_id}")
    console.print(f"[bold]Repository:[/bold] {kb.repo_url}")
    console.print(f"[bold]Commit:[/bold] {kb.commit_sha[:8]}")
    console.print(f"[bold]Created:[/bold] {kb.created_at.strftime('%Y-%m-%d %H:%M:%S')}")
    console.print()
    console.print(f"[bold cyan]Components:[/bold cyan] {len(kb.components)}")
    console.print(f"[bold cyan]Call edges:[/bold cyan] {len(kb.call_graph)}")

    # Language breakdown
    lang_breakdown = kb.metadata.get("language_breakdown", {})
    if lang_breakdown:
        console.print("\n[bold]Language breakdown:[/bold]")
        for lang, count in sorted(lang_breakdown.items(), key=lambda x: x[1], reverse=True):
            console.print(f"  {lang}: {count}")


def _print_kb_stats(kb: KnowledgeBase) -> None:
    """Print detailed statistics for a knowledge base."""
    _print_kb_summary(kb)

    # Component type breakdown
    type_counts: dict[str, int] = {}
    for component in kb.components:
        type_counts[component.type] = type_counts.get(component.type, 0) + 1

    console.print("\n[bold]Component types:[/bold]")
    for comp_type, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
        console.print(f"  {comp_type}: {count}")

    # Call graph stats
    console.print("\n[bold]Call graph:[/bold]")
    console.print(f"  Total callers: {len(kb.call_graph)}")

    total_calls = sum(len(callees) for callees in kb.call_graph.values())
    console.print(f"  Total call edges: {total_calls}")

    if kb.call_graph:
        max_calls = max(len(callees) for callees in kb.call_graph.values())
        avg_calls = total_calls / len(kb.call_graph)
        console.print(f"  Average calls per function: {avg_calls:.1f}")
        console.print(f"  Max calls from single function: {max_calls}")


def main() -> None:
    """Main entry point."""
    cli(obj={})


if __name__ == '__main__':
    main()
