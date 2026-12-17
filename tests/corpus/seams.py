"""Corpus seam collection and configuration helpers shared by the corpus tests and the benchmarks."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.linker import CrossRepoLinker, LinkResult
from lorekeeper.cross_repo.route_detector import Route
from lorekeeper.cross_repo.symbol_linker import (SymbolLinker,
    SymbolLinkResult,
    imports_from_edges,
)
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder, should_exclude
from lorekeeper.ingestion.languages import get_extractor, language_of_path
from lorekeeper.cross_repo.topic_linker import TopicUse
from lorekeeper.ingestion.service_identity import repo_name_of, resolve_service_name
from lorekeeper.models.schema import Component
from tests.corpus.corpora import Corpus, spaces_for


def _is_excluded(rel_path: str, exclude: Iterable[str]) -> bool:
    """The production exclusion test, not a mirror of it.

    This used to re-implement kb_builder's full-build matcher and record that the
    incremental path disagreed for glob patterns. Both paths now share one
    matcher, so the harness measures that instead of describing the divergence.
    """
    return should_exclude(rel_path, exclude)


def _source_files(root: Path, exclude: Iterable[str]) -> List[Tuple[Path, str]]:
    """Every indexable source file, as ``(abs_path, rel_path)``."""
    out = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        if _is_excluded(rel, exclude):
            continue
        if language_of_path(p) is None:
            continue
        out.append((p, rel))
    return out


#: Ground-truth route census. Deliberately textual and framework-shaped so it is
#: independent of the detector it measures. The JS pattern requires a quoted path
#: starting with ``/`` because ``app.get('env')`` is Express's *settings getter*,
#: not a route - and it will still count a commented-out route, which biases the
#: denominator up (conservative) rather than down.
_ROUTE_CENSUS = (
    re.compile(
        r"@(?:RequestMapping|GetMapping|PostMapping|PutMapping|DeleteMapping"
        r"|PatchMapping)\b"
    ),
    re.compile(r"@(?:app|api|router|blueprint|bp)\.(?:route|get|post|put|delete|patch)\("),
    re.compile(r"\b(?:app|router)\.(?:get|post|put|delete|patch|all)\(\s*['\"]/"),
)

#: ``@RequestMapping`` is the one mapping annotation that may be either a route or
#: a *type-level prefix*. In this corpus all 40 are class-level, so they are
#: counted in ``routes_present`` while correctly producing no route of their own.
_ROUTE_PREFIX_CENSUS = re.compile(r"@RequestMapping\b")

#: Ground-truth outbound-call census across the languages actually in the corpus.
_CALL_CENSUS = (
    re.compile(
        r"\.(?:exchange|getForObject|postForObject|getForEntity|postForEntity)\("
    ),
    re.compile(r"\b(?:requests|httpx|aiohttp)\.(?:get|post|put|delete|patch)\("),
    re.compile(r"\burlopen\("),
    re.compile(r"\bfetch\(|\baxios\.(?:get|post|put|delete|patch)\("),
)


@dataclass
class SeamCollection:
    """Every seam record and component the corpus yields, plus the ground-truth census."""

    routes: List[Route] = field(default_factory=list)
    calls: List[ClientCall] = field(default_factory=list)
    components: List[Component] = field(default_factory=list)
    #: Raw extractor edges. Carried because HANDLED_BY is resolved *by the
    #: production builder* from these, not re-derived here - re-implementing
    #: resolution in a probe is what made two earlier probes measure code that does
    #: not exist.
    edges: List[Any] = field(default_factory=list)
    space_ids: List[str] = field(default_factory=list)
    #: ``{space_id: service_name}`` from what each space declares - the index the
    #: linker matches a call's host against, and not an identity map.
    service_names: Dict[str, str] = field(default_factory=dict)
    routes_present: int = 0
    calls_present: int = 0
    route_prefixes: int = 0
    #: Publish / consume sites, the fourth seam population; probe_infra links
    #: them against the topics the infra member declares.
    topic_uses: list[TopicUse] = field(default_factory=list)


def collect_seams(corpus: Corpus, root: Path) -> SeamCollection:
    """Walk the corpus once, collecting seams, components and the census.

    Shared with the corpus tests so they assert against the same records the
    probe reports on, rather than re-implementing the walk and drifting from it.
    """
    spaces = spaces_for(corpus, root)
    out = SeamCollection(space_ids=sorted(spaces),
        service_names={
            space_id: resolve_service_name(space_root,
                fallback=repo_name_of(space_id),
                exclude_patterns=corpus.exclude,
            ).name
            for space_id, space_root in spaces.items()
        },
    )

    for space_id, space_root in spaces.items():
        for abs_path, rel in _source_files(space_root, corpus.exclude):
            lang = language_of_path(abs_path)
            extractor = get_extractor(lang) if lang else None
            if extractor is None:
                continue
            src = abs_path.read_text(errors="ignore")

            out.routes_present += sum(len(p.findall(src)) for p in _ROUTE_CENSUS)
            out.route_prefixes += len(_ROUTE_PREFIX_CENSUS.findall(src))
            out.calls_present += sum(len(p.findall(src)) for p in _CALL_CENSUS)

            # Seams come off the same AST walk that produces components,
            # so one call yields both halves and the names agree by construction.
            seams = extractor.extract_all(
                f"{space_id}/{rel}", space_id, abs_path.read_bytes()
            )
            out.routes.extend(seams.routes)
            out.calls.extend(seams.client_calls)
            out.components.extend(seams.components)
            out.edges.extend(seams.edges)
            out.topic_uses.extend(seams.topic_uses)

    return out


def link_collected(seams: SeamCollection) -> LinkResult:
    """Run the linker over a collected corpus.

    Components are handed in so edge endpoints are *resolved* against the real
    component set rather than synthesized from ``<space>::<qualified_name>``.
    assumption; the production path carries the same IDs on the seam records
    themselves, bound at ingest.
    """
    return CrossRepoLinker(
        routes=seams.routes,
        client_calls=seams.calls,
        space_id_to_service_name=seams.service_names,
        components=seams.components,
    ).link_calls_to_routes()


def link_symbols(seams: SeamCollection) -> SymbolLinkResult:
    """Resolve the corpus's imports against every space's components.

    Grouped per space before resolving, because the whole question is whether a
    symbol is declared *elsewhere*: handing in one flat list with no owner would
    let a space resolve its own imports against itself and count intra-repo
    structure as coupling.
    """
    by_space: Dict[str, List[Any]] = defaultdict(list)
    for edge in seams.edges:
        by_space[(getattr(edge, "from_id", "") or "").split("::", 1)[0]].append(edge)
    imports = [
        record
        for space_id, edges in by_space.items()
        for record in imports_from_edges(space_id, edges)
    ]
    return SymbolLinker(imports, seams.components).link_imports_to_symbols()


#: The one corpus credential named for this check: the Spring fallback of 18
#: train-ticket services' `spring.datasource.password`. Checked for absence; the rest
#: are derived from the corpus itself (``denied_source_values``) so no other
#: credential has to be written down here to be looked for.
KNOWN_CORPUS_CREDENTIALS = ("Abcd1234#",)

#: Shorter derived values are words that are also legitimately stored elsewhere -
#: `root` is both a password fallback and 21 services' `username` fallback - so they
#: cannot tell a leak from a coincidence.
_MIN_DERIVED_CREDENTIAL_CHARS = 6


def denied_source_values(path: Path, configuration: Any) -> list[str]:
    """The values written on the source lines of a space's DENIED rows.

    What a denied row withheld, re-read from the checkout: the inline fallbacks on
    that line and the literal after its separator. Used only to look for them in
    what was stored - never reported, since each one is a credential.
    """
    from lorekeeper.ingestion.configuration import scan_holes
    from lorekeeper.ingestion.configuration.base import is_template_marker

    found: set[str] = set()
    for row in configuration.rows:
        if not row.denied:
            continue
        try:
            text = (path / row.file).read_text(errors="replace").splitlines()[row.line - 1]
        except (OSError, IndexError):
            continue
        for style in ("spring", "shell"):
            found.update(scan_holes(text, style=style)[1].values())  # type: ignore[arg-type]
        _, sep, value = text.partition(":" if ":" in text.split("=")[0] else "=")
        value = value.split(" #")[0].strip().strip("'\"")
        if sep and "${" not in value:
            found.add(value)
    return sorted(
        v for v in found if len(v) >= _MIN_DERIVED_CREDENTIAL_CHARS and not is_template_marker(v)
    )


def stored_values(configuration: Any) -> list[str]:
    """Every value a SpaceConfiguration stores: raw, literal and fallbacks."""
    out: list[str] = []
    for row in configuration.rows:
        out += [v for v in (row.raw, row.literal) if v is not None]
        out += list(row.fallbacks.values())
    return out


def collect_databases(corpus: Corpus, root: Path) -> dict[str, list[Any]]:
    """Every space's declared ``databases``, built by the production builder.

    ``KnowledgeBaseBuilder.process_repository`` end to end - the configuration read,
    the language tier's driver-call seams and the fold - rather than the fold
    re-assembled here, which is how two earlier probes came to measure code that
    does not exist. Shared with the corpus test, so both assert on one population.
    """
    import logging

    out: dict[str, list[Any]] = {}
    # The builder logs each space at INFO; 48 full builds would bury the report.
    package_logger = logging.getLogger("lorekeeper")
    level = package_logger.level
    package_logger.setLevel(logging.WARNING)
    try:
        for space_id, path in spaces_for(corpus, root).items():
            builder = KnowledgeBaseBuilder(space_id, f"file://{path}", corpus.root_sha)
            kb = builder.process_repository(path, exclude_patterns=list(corpus.exclude))
            out[space_id] = list(kb.databases)
    finally:
        package_logger.setLevel(level)
    return out


def principal_values(configuration: Any) -> set[str]:
    """The usernames a space's configuration writes (literal or fallback): D2 does
    not deny them, so the configuration may hold them - a DatabaseUse never may."""
    found: set[str] = set()
    for row in configuration.rows:
        if row.key.rsplit(".", 1)[-1].lower() in ("username", "user", "uid"):
            found.update(v for v in (row.literal, *row.fallbacks.values()) if v)
    return found
