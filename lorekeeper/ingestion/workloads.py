"""Kubernetes manifests, Helm templates and compose files as an infra space.

A Helm chart repository, a GitOps manifest repository or a compose deployment
repository holds no language file, so the language walk finds nothing in it and
the placeholder-host resolver had no infra sibling to read. This reader turns
those files into what the Terraform tier produces for the same estate:

* ``resource`` components - ``k8s.<Kind>.<name>``, ``helm.<chart>`` and its
  ``helm.<chart>.<Kind>.<name>``,
  ``compose.<service>`` - that declare the services, hostnames and namespaces they
  provision (``declares``), so ``provisioned_by_annotations`` can name the code
  space each one runs;
* ``EnvContract`` rows - what each workload's containers are handed as
  environment - so ``resolve_placeholder_host`` reads them exactly as it reads
  Terraform's.

Pure reading: no exception escapes, a file that does not parse is counted in
``read_failures``. Identities and locators only - a Secret's values are never read,
and every row passes the secret rule last.

A Helm template is read as **text**, never rendered: control-action lines are
blanked (so line numbers stay the file's), ``{{ .Values.a.b }}`` is the chart's
``values.yaml`` leaf ``a.b`` when it is a scalar there and the hole
``${values.a.b}`` otherwise, and any other inline action is ``{expr}`` - which
makes an env row that holds one ``opaque``.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from yaml.nodes import Node

from lorekeeper.ingestion.configuration import _yaml
from lorekeeper.ingestion.configuration.base import MAX_FILE_BYTES
from lorekeeper.ingestion.configuration.containers import (
    _DEPENDENT,
    _FROM_REFS,
    _KEY_REFS,
    _POD_SPEC,
    _in_chart_templates,
    _manifests,
)
from lorekeeper.ingestion.configuration.secrets import is_secret_key
from lorekeeper.ingestion.fixture_paths import is_fixture_path
from lorekeeper.ingestion.kb_builder import should_exclude
from lorekeeper.ingestion.service_identity import image_basename
from lorekeeper.models.placeholders import ANONYMOUS_HOLE, contains_hole
from lorekeeper.models.schema import Component, EnvContract
from lorekeeper.seams.providers.base import credential_in_value

logger = logging.getLogger(__name__)

KUBERNETES = "kubernetes"
HELM = "helm"
COMPOSE = "compose"
#: The languages this reader's components carry; with Terraform's, an infra space.
WORKLOAD_LANGUAGES: frozenset[str] = frozenset({KUBERNETES, HELM, COMPOSE})

#: The manifest kinds read: the workloads, and what they are wired to.
_KINDS = frozenset({*_POD_SPEC, "Service", "Ingress", "ConfigMap", "Secret"})
_SECRET_DATA_FIELDS = ("data", "stringData", "binaryData")
_YAML_SUFFIXES = (".yaml", ".yml")
_CHART_FILE = "Chart.yaml"
_VALUES_FILES = ("values.yaml", "values.yml")
#: An opaque row's expression is bounded, as Terraform's is.
_EXPRESSION_BOUND = 200

#: A Go template action, ``{{ ... }}`` with optional ``-`` trims.
_ACTION = re.compile(r"\{\{-?(.*?)-?\}\}", re.DOTALL)
#: ``.Values.a.b`` with optional pipes (``| quote``, ``| default "x"``).
_VALUES_REF = re.compile(r"^\s*\.Values\.([A-Za-z0-9_\-]+(?:\.[A-Za-z0-9_\-]+)*)\s*((?:\|.*)?)$",
    re.DOTALL,
)
#: The pipes that hand the leaf through unchanged (``default`` only matters when
#: the leaf is absent, and then the row is a hole anyway). Any other pipe -
#: ``upper``, ``b64enc``, ``add 1`` - computes a new value: ``{expr}``.
_IDENTITY_PIPES = frozenset({"quote", "squote", "toString", "trim"})
_DEFAULT_PIPE = re.compile(r'^default\s+("[^"]*"|\S+)$')


def _identity_pipes(pipes: str) -> bool:
    """Whether every ``| f`` in ``pipes`` leaves the value as written."""
    for segment in pipes.split("|")[1:]:
        function = segment.strip()
        if function not in _IDENTITY_PIPES and not _DEFAULT_PIPE.match(function):
            return False
    return True
#: What an action is replaced with before parsing: a plain, YAML-inert word, so a
#: substitution never changes the document's shape (``{expr}`` unquoted would be a
#: flow mapping). Expanded back after parsing, per scalar.
_TOKEN = re.compile(r"LKTPL(\d+)Z")

ContractKind = Literal["env", "env_from", "set", "data", "field", "opaque"]


@dataclass
class WorkloadFacts:
    """What the reader found: components, contracts, and what it could not read."""

    components: list[Component] = field(default_factory=list)
    contracts: list[EnvContract] = field(default_factory=list)
    #: Files (or manifests) that raised or did not parse: counted, never fatal.
    read_failures: int = 0
    #: Rows whose chain names something this space does not hold - a ConfigMap
    #: another repository creates, a values key the chart does not set.
    unresolved_chains: int = 0
    #: Manifests whose component id an earlier one already took (the same resource
    #: in two overlays, two `{expr}` names in one chart): the first is kept.
    duplicates: int = 0


# --- Helm template text ------------------------------------------------------------


@dataclass(frozen=True)
class _Sub:
    """One inline template action: its text, and what it stands for."""

    original: str
    #: The values path it reads (``a.b``), or None for any other action.
    path: str | None
    #: The values leaf, when ``path`` names a scalar the chart sets.
    resolved: str | None


@dataclass(frozen=True)
class _Value:
    """A scalar as the reader sees it, template substitutions expanded."""

    text: str
    #: The text as the file wrote it, template actions included.
    original: str
    chain: tuple[str, ...] = ()
    opaque: bool = False
    holes: int = 0


def _template_text(text: str, values: dict[str, str], subs: list[_Sub]) -> str:
    """``text`` with control lines blanked and inline actions replaced by tokens."""
    lines: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        lines.append("" if stripped.startswith("{{") and stripped.endswith("}}") else line)

    def token(match: re.Match[str]) -> str:
        reference = _VALUES_REF.match(match.group(1))
        path = reference.group(1) if reference and _identity_pipes(reference.group(2)) else None
        subs.append(_Sub(match.group(0), path, values.get(path) if path else None))
        return f"LKTPL{len(subs) - 1}Z"

    return _ACTION.sub(token, "\n".join(lines))


@dataclass
class _Source:
    """One parsed file: where it is, what it is, and its template substitutions."""

    rel_path: str
    language: str
    documents: list[Node]
    subs: list[_Sub] = field(default_factory=list)
    #: The chart a Helm template belongs to; scopes its resources' names.
    chart: str | None = None

    def value(self, node: Node | None) -> _Value | None:
        raw = _yaml.scalar(node)
        if raw is None:
            return None
        if not self.subs:
            return _Value(raw, raw)
        chain: list[str] = []
        flags = {"opaque": False, "holes": 0}

        def expand(match: re.Match[str]) -> str:
            index = int(match.group(1))
            if index >= len(self.subs):
                return match.group(0)
            sub = self.subs[index]
            if sub.path is None:
                flags["opaque"] = True
                return ANONYMOUS_HOLE
            chain.append(f"values.{sub.path}")
            if sub.resolved is None:
                flags["holes"] += 1
                return "${values." + sub.path + "}"
            return sub.resolved

        def original(match: re.Match[str]) -> str:
            index = int(match.group(1))
            return self.subs[index].original if index < len(self.subs) else match.group(0)

        text = _TOKEN.sub(expand, raw)
        return _Value(text, _TOKEN.sub(original, raw), tuple(chain),
            bool(flags["opaque"]), int(flags["holes"]),
        )

    def text(self, node: Node | None) -> str | None:
        value = self.value(node)
        return value.text if value is not None else None


def _identity(text: str | None) -> str | None:
    """``text`` as a declarable identity, or None when it is empty or holds a hole."""
    if not text or contains_hole(text) or "$(" in text:
        return None
    return text


def _add(declares: dict[str, list[str]], kind: str, name: str | None) -> None:
    name = _identity(name)
    if name is not None and name not in declares.setdefault(kind, []):
        declares[kind].append(name)


# --- the reader --------------------------------------------------------------------


class _Reader:
    def __init__(self, space_id: str) -> None:
        self.space_id = space_id
        self.facts = WorkloadFacts()
        #: ConfigMap name -> key -> value, across the whole space. A name holding a
        #: hole is never indexed: two charts' `{expr}` would be one name.
        self.config_maps: dict[str, dict[str, _Value]] = {}
        self._ids: set[str] = set()

    def config_map(self, name: str) -> dict[str, _Value] | None:
        """The in-space ConfigMap ``name``, or None - always None for a templated name."""
        return None if _identity(name) is None else self.config_maps.get(name)

    # The row builder and the deny step, shared by every source.
    def contract(self, *, workload_id: str, container: str | None, kind: ContractKind,
        variable: str | None, value: _Value | None, file: str, line: int,
        chain: Iterable[str] = (), source_key: str | None = None, denied: bool = False,
        inferred: bool = False, hole: bool = False,
    ) -> None:
        """Append one row; ``hole`` says the value is not a literal even when present."""
        full_chain = [*chain, *(value.chain if value is not None else ())]
        literal: str | None = None
        expression: str | None = None
        source: Literal["ast", "inferred"] = "inferred" if inferred else "ast"
        if value is not None:
            if value.chain:
                source = "inferred"
            if value.opaque:
                kind = "opaque"
                expression = value.original[:_EXPRESSION_BOUND]
            elif value.holes or hole:
                expression = value.text[:_EXPRESSION_BOUND]
            else:
                literal = value.text
            if value.holes:
                self.facts.unresolved_chains += 1
                source = "ast"
        denied = (
            denied
            or is_secret_key(variable or "")
            or is_secret_key(source_key or "")
            or any(is_secret_key(c.removeprefix("values.")) for c in full_chain
                if c.startswith("values."))
            or (literal is not None and credential_in_value(literal))
            or (expression is not None and credential_in_value(expression))
        )
        if denied:
            literal = expression = None
        self.facts.contracts.append(EnvContract(workload_id=workload_id,
            container=container,
            kind=kind,
            variable=variable,
            literal=literal,
            chain=full_chain,
            source=source,
            source_key=source_key,
            expression=expression,
            denied=denied,
            file=file,
            line=line,
        ))

    def component(self, source: _Source, qualified_name: str, name: str, line: int,
        declares: dict[str, list[str]], language: str | None = None,
    ) -> str | None:
        """Add a component and return its id; None when the id is already taken."""
        component_id = f"{self.space_id}::{qualified_name}"
        if component_id in self._ids:
            self.facts.duplicates += 1
            logger.warning("%s: workload %s (%s) is declared more than once; "
                "keeping the first declaration", self.space_id, qualified_name, source.rel_path,
            )
            return None
        self._ids.add(component_id)
        self.facts.components.append(Component(  # type: ignore[call-arg]
            id=component_id,
            type="resource",
            name=name,
            qualified_name=qualified_name,
            file_path=source.rel_path,
            start_line=line,
            language=language or source.language,
            space_id=self.space_id,
            declares={k: v for k, v in declares.items() if v} or None,
        ))
        return component_id

    # --- Kubernetes ----------------------------------------------------------------

    @staticmethod
    def manifests(source: _Source) -> list[Node]:
        return [
            manifest
            for document in source.documents
            if _yaml.owner_of(document) == "k8s-manifest"
            for manifest in _manifests(document)
            if _yaml.scalar(_yaml.get(manifest, "kind")) in _KINDS
        ]

    def index_config_maps(self, source: _Source) -> None:
        for manifest in self.manifests(source):
            if _yaml.scalar(_yaml.get(manifest, "kind")) != "ConfigMap":
                continue
            name = source.text(_yaml.get(manifest, "metadata", "name"))
            if name is None or _identity(name) is None or name in self.config_maps:
                continue  # the first declaration wins, as for any duplicate
            data: dict[str, _Value] = {}
            for key, _, node in _yaml.items(_yaml.get(manifest, "data")):
                value = source.value(node)
                if value is not None:
                    data[key] = value
            self.config_maps[name] = data

    def kubernetes(self, source: _Source) -> None:
        for manifest in self.manifests(source):
            try:
                self.manifest(source, manifest)
            except Exception as err:  # noqa: BLE001 - one manifest never fails the pass
                logger.debug("workload manifest in %s not read: %s", source.rel_path, err)
                self.facts.read_failures += 1

    def manifest(self, source: _Source, manifest: Node) -> None:
        kind = _yaml.scalar(_yaml.get(manifest, "kind")) or ""
        name = source.text(_yaml.get(manifest, "metadata", "name"))
        if not name:
            return
        declares: dict[str, list[str]] = {}
        pod = _yaml.get(manifest, *_POD_SPEC[kind]) if kind in _POD_SPEC else None
        if kind == "Service" or pod is not None:
            # A workload also declares its own name, as Terraform's
            # `kubernetes_deployment` does: it is the component holding the env rows.
            _add(declares, "service", name)
        for container in _yaml.sequence(_yaml.get(pod, "containers")):
            image = source.text(_yaml.get(container, "image"))
            if image:
                _add(declares, "service", image_basename(image))
        if kind == "Ingress":
            for rule in _yaml.sequence(_yaml.get(manifest, "spec", "rules")):
                _add(declares, "hostname", source.text(_yaml.get(rule, "host")))
        _add(declares, "namespace", source.text(_yaml.get(manifest, "metadata", "namespace")))
        # A chart's resources are scoped by the chart, so two charts cannot collide.
        scope = f"helm.{source.chart}" if source.chart is not None else "k8s"
        workload_id = self.component(source, f"{scope}.{kind}.{name}", name,
            _yaml.line_of(manifest), declares,
        )
        if workload_id is None:
            return
        if pod is not None:
            self.pod_env(source, workload_id, pod)
        elif kind == "ConfigMap":
            for key, key_node, node in _yaml.items(_yaml.get(manifest, "data")):
                self.contract(workload_id=workload_id, container=None, kind="data",
                    variable=key, value=source.value(node), file=source.rel_path,
                    line=_yaml.line_of(key_node),
                )
        elif kind == "Secret":
            # Key names only: a Secret's values are never read.
            for data_field in _SECRET_DATA_FIELDS:
                for key, key_node, _ in _yaml.items(_yaml.get(manifest, data_field)):
                    self.contract(workload_id=workload_id, container=None, kind="data",
                        variable=key, value=None, file=source.rel_path,
                        line=_yaml.line_of(key_node), denied=True,
                    )

    def pod_env(self, source: _Source, workload_id: str, pod: Node) -> None:
        containers = [
            *_yaml.sequence(_yaml.get(pod, "containers")),
            *_yaml.sequence(_yaml.get(pod, "initContainers")),
        ]
        for container_node in containers:
            container = source.text(_yaml.get(container_node, "name"))
            for item in _yaml.sequence(_yaml.get(container_node, "env")):
                self.env_entry(source, workload_id, container, item)
            for item in _yaml.sequence(_yaml.get(container_node, "envFrom")):
                self.env_from(source, workload_id, container, item)

    def env_entry(self, source: _Source, workload_id: str, container: str | None,
        item: Node,
    ) -> None:
        name = source.text(_yaml.get(item, "name"))
        if not name:
            return
        line = _yaml.line_of(item)

        def emit(kind: ContractKind, value: _Value | None, **extra: Any) -> None:
            self.contract(workload_id=workload_id, container=container, kind=kind,
                variable=name, value=value, file=source.rel_path, line=line, **extra,
            )

        value_from = _yaml.get(item, "valueFrom")
        if value_from is None:
            # No `value` is no value - not the empty string. A `$(VAR)` dependent
            # reference is expanded by the kubelet: a hole, as the manifest reader has it.
            value = source.value(_yaml.get(item, "value"))
            dependent = value is not None and bool(_DEPENDENT.search(value.text))
            emit("env", value, hole=dependent)
            return
        for ref_field, ref_kind in _KEY_REFS:
            ref = _yaml.get(value_from, ref_field)
            if ref is None:
                continue
            ref_name = source.text(_yaml.get(ref, "name")) or ""
            key = source.text(_yaml.get(ref, "key"))
            chain = [f"{ref_kind}/{ref_name}"]
            if ref_kind == "Secret":
                emit("env", None, chain=chain, source_key=key, denied=True)
                return
            found = (self.config_map(ref_name) or {}).get(key or "")
            if found is None:
                self.facts.unresolved_chains += 1
            emit("env", found, chain=chain, source_key=key, inferred=found is not None)
            return
        for ref_field in ("fieldRef", "resourceFieldRef"):
            ref = _yaml.get(value_from, ref_field)
            if ref is not None:
                path = _yaml.get(ref, "fieldPath" if ref_field == "fieldRef" else "resource")
                emit("field", None, source_key=source.text(path))
                return

    def env_from(self, source: _Source, workload_id: str, container: str | None,
        item: Node,
    ) -> None:
        line = _yaml.line_of(item)
        prefix = source.text(_yaml.get(item, "prefix")) or ""
        for ref_field, ref_kind in _FROM_REFS:
            ref = _yaml.get(item, ref_field)
            if ref is None:
                continue
            ref_name = source.text(_yaml.get(ref, "name")) or ""
            chain = [f"{ref_kind}/{ref_name}"]
            secret = ref_kind == "Secret"
            self.contract(workload_id=workload_id, container=container, kind="env_from",
                variable=None, value=None, file=source.rel_path, line=line, chain=chain,
                denied=secret,
            )
            if secret:
                continue
            data = self.config_map(ref_name)
            if data is None:
                self.facts.unresolved_chains += 1
                continue
            for key, value in data.items():
                self.contract(workload_id=workload_id, container=container, kind="env",
                    variable=f"{prefix}{key}", value=value, file=source.rel_path, line=line,
                    chain=chain, source_key=key, inferred=True,
                )

    # --- compose -------------------------------------------------------------------

    def compose(self, source: _Source) -> None:
        for document in source.documents:
            if _yaml.owner_of(document) != "compose":
                continue
            for service, key_node, spec in _yaml.items(_yaml.get(document, "services")):
                try:
                    self.compose_service(source, service, key_node, spec)
                except Exception as err:  # noqa: BLE001 - one service never fails the pass
                    logger.debug("compose service %s in %s not read: %s",
                        service, source.rel_path, err,
                    )
                    self.facts.read_failures += 1

    def compose_service(self, source: _Source, service: str, key_node: Node, spec: Node
    ) -> None:
        declares: dict[str, list[str]] = {}
        _add(declares, "service", service)
        image = source.text(_yaml.get(spec, "image"))
        if image:
            _add(declares, "service", image_basename(image))
        workload_id = self.component(source, f"compose.{service}", service,
            _yaml.line_of(key_node), declares, language=COMPOSE,
        )
        if workload_id is None:
            return
        container = source.text(_yaml.get(spec, "container_name"))
        environment = _yaml.get(spec, "environment")
        entries: list[tuple[str, str | None, Node]] = []
        for item in _yaml.sequence(environment):
            entry = _yaml.scalar(item)
            if entry is None:
                continue
            key, sep, value = entry.partition("=")
            entries.append((key, value if sep else None, item))
        for key, key_entry, value_node in _yaml.items(environment):
            entries.append((key, _yaml.scalar(value_node), key_entry))
        for key, text, node in entries:
            if not key:
                continue
            # `- NAME` / `NAME:` with no value passes the host's NAME through: a hole.
            read = _Value(text, text) if text is not None else _Value(f"${{{key}}}", key)
            self.contract(workload_id=workload_id, container=container, kind="env",
                variable=key, value=read, file=source.rel_path, line=_yaml.line_of(node),
                hole=text is None or contains_hole(text),
            )


# --- discovery ---------------------------------------------------------------------


def _walk(repo_path: Path, exclude_patterns: list[str]) -> list[str]:
    """Every repo-relative file path, excluded directories pruned, in repository order."""
    paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(repo_path):
        rel_dir = Path(dirpath).relative_to(repo_path)
        dirnames[:] = sorted(d for d in dirnames
            if not should_exclude(str(rel_dir / d), exclude_patterns)
        )
        for filename in sorted(filenames):
            rel = (rel_dir / filename).as_posix()
            if not should_exclude(rel, exclude_patterns):
                paths.append(rel)
    return paths


def _read_text(repo_path: Path, rel: str) -> str | None:
    full = repo_path / rel
    if full.stat().st_size > MAX_FILE_BYTES:
        logger.debug("workload file over the size cap, not read: %s", rel)
        return None
    return full.read_bytes().decode("utf-8", errors="replace")


def _chart_dir(rel: str) -> str:
    parent = PurePosixPath(rel).parent.as_posix()
    return "" if parent == "." else parent


def _template_chart(rel: str, charts: dict[str, tuple[str, dict[str, str]]]) -> str | None:
    """The chart directory whose ``templates/`` holds ``rel`` (the nearest one)."""
    parts = PurePosixPath(rel).parts
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] == "templates":
            chart = "/".join(parts[:index])
            if chart in charts:
                return chart
    return None


def read_workloads(repo_path: Path, space_id: str, exclude_patterns: list[str]) -> WorkloadFacts:
    """Read a repository's Kubernetes manifests, Helm charts and compose files.

    Content-detected: a ``*.yaml`` / ``*.yml`` file not excluded and not a fixture
    path (``is_fixture_path``) whose documents are Kubernetes manifests of a kind
    this reader knows, or compose files (``_yaml.owner_of``); a directory holding a
    ``Chart.yaml`` is a Helm chart, its ``templates/`` read as templates against its
    ``values.yaml``.
    """
    reader = _Reader(space_id)
    facts = reader.facts
    repo_path = Path(repo_path)
    try:
        paths = _walk(repo_path, exclude_patterns)
    except OSError as err:
        logger.debug("workload walk of %s failed: %s", repo_path, err)
        facts.read_failures += 1
        return facts
    tree = frozenset(paths)
    yaml_paths = [p for p in paths if p.endswith(_YAML_SUFFIXES) and not is_fixture_path(p, tree)]

    # Charts first: a template is read against its chart's values.
    charts: dict[str, tuple[str, dict[str, str]]] = {}
    chart_nodes: list[tuple[str, str, int]] = []
    for rel in yaml_paths:
        if PurePosixPath(rel).name != _CHART_FILE:
            continue
        directory = _chart_dir(rel)
        name = PurePosixPath(directory).name or space_id
        line = 1
        values: dict[str, str] = {}
        try:
            text = _read_text(repo_path, rel)
            for document in _yaml.documents(text or ""):
                declared = _yaml.get(document, "name")
                chart_name = _yaml.scalar(declared)
                if declared is not None and chart_name:
                    name, line = chart_name, _yaml.line_of(declared)
            for values_file in _VALUES_FILES:
                values_rel = f"{directory}/{values_file}" if directory else values_file
                if values_rel in tree:
                    for document in _yaml.documents(_read_text(repo_path, values_rel) or ""):
                        for key, _, leaf in _yaml.leaves(document):
                            values.setdefault(key, leaf)
                    break
        except Exception as err:  # noqa: BLE001 - a bad chart file is counted, not fatal
            logger.debug("Helm chart %s not read: %s", rel, err)
            facts.read_failures += 1
        charts[directory] = (name, values)
        chart_nodes.append((rel, name, line))

    sources: list[_Source] = []
    for rel in yaml_paths:
        if PurePosixPath(rel).name == _CHART_FILE:
            continue
        try:
            text = _read_text(repo_path, rel)
            if text is None:
                continue
            if _in_chart_templates(rel, tree):
                chart = _template_chart(rel, charts)
                if chart is None:
                    continue
                subs: list[_Sub] = []
                rendered = _template_text(text, charts[chart][1], subs)
                sources.append(
                    _Source(rel, HELM, _yaml.documents(rendered), subs, charts[chart][0])
                )
            else:
                sources.append(_Source(rel, KUBERNETES, _yaml.documents(text)))
        except Exception as err:  # noqa: BLE001 - a file that does not parse is counted
            logger.debug("workload file %s not read: %s", rel, err)
            facts.read_failures += 1

    for source in sources:
        reader.index_config_maps(source)
    for rel, name, line in chart_nodes:
        reader.component(_Source(rel, HELM, []), f"helm.{name}", name, line, {})
    for source in sources:
        reader.kubernetes(source)
        if source.language == KUBERNETES:
            reader.compose(source)
    return facts
