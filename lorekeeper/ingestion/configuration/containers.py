"""Container and cluster configuration: Dockerfile, compose, Helm, manifests.

Each sets a process environment, keyed the way the process sees it -
``env.<NAME>`` - so a later unit can line ``ORDER_MYSQL_HOST`` up across a
Dockerfile, a compose service and a Deployment. A compose service and a Kubernetes
workload each own their environment: a variable set for one is not set for
another, so their rows name the owner as ``profile`` (``ts-order-service``,
``Deployment/ts-order-service``) - alternatives, never merged.

What is never read: a Kubernetes ``Secret``'s values (its key names are kept, every
row denied), a ``fieldRef`` (the platform's, not configuration), and a Helm chart's
``templates/`` (Go templates, not manifests - their values come from
``values.yaml``, which is read).
"""

from __future__ import annotations

import re
import shlex
from fnmatch import fnmatch
from pathlib import PurePosixPath
from typing import ClassVar

from yaml.nodes import Node

from lorekeeper.ingestion.configuration import _yaml
from lorekeeper.ingestion.configuration.base import (ConfigurationReader,
    HoleStyle,
    in_secret_payload,
    register_configuration_reader,
    secret_payload_paths,
)
from lorekeeper.models.schema import ConfigRow

# --- Dockerfile ------------------------------------------------------------------


def _instructions(text: str) -> list[tuple[int, str, str]]:
    """``(line, INSTRUCTION, arguments)`` with ``\\`` continuations joined."""
    out: list[tuple[int, str, str]] = []
    pending: tuple[int, str] | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if pending is None and (not stripped or stripped.startswith("#")):
            continue
        if pending is not None and stripped.startswith("#"):
            continue  # a comment line inside a continuation is dropped by Docker
        start, body = (
            (number, stripped) if pending is None else (pending[0], pending[1] + " " + stripped)
        )
        if body.endswith("\\"):
            pending = (start, body[:-1].rstrip())
            continue
        pending = None
        instruction, _, arguments = body.partition(" ")
        out.append((start, instruction.upper(), arguments.strip()))
    if pending is not None:
        instruction, _, arguments = pending[1].partition(" ")
        out.append((pending[0], instruction.upper(), arguments.strip()))
    return out


@register_configuration_reader
class DockerfileReader(ConfigurationReader):
    """``ENV K=V`` / ``ENV K V`` as ``env.K``; ``ARG NAME[=default]`` as a hole."""

    name = "dockerfile"
    hole_style: ClassVar[HoleStyle] = "shell"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        name = PurePosixPath(rel_path).name
        return (
            name == "Dockerfile" or name.startswith("Dockerfile.") or name.endswith(".Dockerfile")
        )

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        rows: list[ConfigRow] = []
        for line, instruction, arguments in _instructions(self.text(data)):
            if instruction == "ENV":
                rows.extend(self._env(rel_path, line, arguments))
            elif instruction == "ARG":
                for token in shlex.split(arguments, posix=True):
                    name, sep, default = token.partition("=")
                    # An ARG is a build-time input: a hole named after itself, its
                    # default the fallback - never a literal, since `--build-arg`
                    # overrides it at every build.
                    rows.append(
                        self.row(
                            key=f"arg.{name}",
                            raw=default if sep else None,
                            file=rel_path,
                            line=line,
                            placeholders=[name],
                            fallbacks={name: default} if sep else {},
                            literal_ok=False,
                        )
                    )
        return rows

    def _env(self, rel_path: str, line: int, arguments: str) -> list[ConfigRow]:
        first = arguments.split(None, 1)
        if not first:
            self.skip()
            return []
        if "=" not in first[0]:
            # The legacy form: one variable, the rest of the line its value.
            value = first[1].strip() if len(first) > 1 else ""
            return [self.row(key=f"env.{first[0]}", raw=value, file=rel_path, line=line)]
        rows: list[ConfigRow] = []
        for token in shlex.split(arguments, posix=True):
            key, sep, value = token.partition("=")
            if not sep or not key:
                self.skip()
                continue
            rows.append(self.row(key=f"env.{key}", raw=value, file=rel_path, line=line))
        return rows


# --- compose ---------------------------------------------------------------------

_COMPOSE_NAMES = ("docker-compose*.yml", "docker-compose*.yaml", "compose*.yml", "compose*.yaml")


@register_configuration_reader
class ComposeReader(ConfigurationReader):
    """``services.<svc>.environment`` in both its list and its map form."""

    name = "compose"
    hole_style: ClassVar[HoleStyle] = "shell"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        name = PurePosixPath(rel_path).name
        return any(fnmatch(name, pattern) for pattern in _COMPOSE_NAMES)

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        rows: list[ConfigRow] = []
        for document in _yaml.documents(self.text(data)):
            if _yaml.owner_of(document) != "compose":
                continue
            for service, _, spec in _yaml.items(_yaml.get(document, "services")):
                environment = _yaml.get(spec, "environment")
                for item in _yaml.sequence(environment):
                    entry = _yaml.scalar(item)
                    if entry is None:
                        self.skip()
                        continue
                    key, sep, value = entry.partition("=")
                    rows.append(self._entry(rel_path, service, key, value if sep else None, item))
                for key, key_node, value_node in _yaml.items(environment):
                    rows.append(
                        self._entry(rel_path, service, key, _yaml.scalar(value_node), key_node)
                    )
        return rows

    def _entry(
        self, rel_path: str, service: str, key: str, value: str | None, node: Node
    ) -> ConfigRow:
        # `- NAME` / `NAME:` with no value passes the host's NAME through: a hole.
        return self.row(
            key=f"env.{key}",
            raw=value,
            file=rel_path,
            line=_yaml.line_of(node),
            profile=service,
            placeholders=[key] if value is None else None,
            literal_ok=value is not None,
        )


# --- Helm values -----------------------------------------------------------------


def _chart_dir(rel_path: str, tree: frozenset[str]) -> bool:
    parent = PurePosixPath(rel_path).parent
    return (parent / "Chart.yaml").as_posix().removeprefix("./") in tree


@register_configuration_reader
class HelmValuesReader(ConfigurationReader):
    """``values.yaml`` / ``values-<p>.yaml`` beside a ``Chart.yaml``, flattened."""

    name = "helm-values"
    hole_style: ClassVar[HoleStyle] = "braced"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        name = PurePosixPath(rel_path).name
        is_values = name in ("values.yaml", "values.yml") or fnmatch(name, "values-*.y*ml")
        return is_values and _chart_dir(rel_path, tree)

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        stem = PurePosixPath(rel_path).stem
        profile = stem[len("values-") :] if stem.startswith("values-") else None
        rows: list[ConfigRow] = []
        for document in _yaml.documents(self.text(data)):
            # A chart's values may carry whole manifests (`extraObjects: [{kind:
            # Secret, stringData: ...}]`); their payload is denied like any Secret's.
            payload = secret_payload_paths(_yaml.plain(document))
            for key, line, value in _yaml.leaves(document):
                rows.append(
                    self.row(
                        key=key,
                        raw=value,
                        file=rel_path,
                        line=line,
                        precedence=1 if profile else 0,
                        profile=profile,
                        denied=in_secret_payload(key, payload),
                    )
                )
        return rows


# --- Kubernetes manifests --------------------------------------------------------

#: Where each workload kind keeps its pod spec.
_POD_SPEC = {
    "Deployment": ("spec", "template", "spec"),
    "StatefulSet": ("spec", "template", "spec"),
    "DaemonSet": ("spec", "template", "spec"),
    "Job": ("spec", "template", "spec"),
    "CronJob": ("spec", "jobTemplate", "spec", "template", "spec"),
    "Pod": ("spec",),
}
_KEY_REFS = (("secretKeyRef", "Secret"), ("configMapKeyRef", "ConfigMap"))
#: Kubernetes' dependent-variable reference, ``$(VAR)``: expanded by the kubelet
#: from the container's other env entries, so a hole - in a manifest only. Local to
#: this reader on purpose: the shared ``placeholders.HOLE`` rule (U1) also decides
#: HTTP hosts and topics, and ``$(...)`` is a command substitution everywhere else.
#: ``$$(VAR)`` is the escape for a literal ``$(VAR)``.
_DEPENDENT = re.compile(r"(?<!\$)\$\(([A-Za-z_][A-Za-z0-9_]*)\)")
_FROM_REFS = (("secretRef", "Secret"), ("configMapRef", "ConfigMap"))


def _in_chart_templates(rel_path: str, tree: frozenset[str]) -> bool:
    parts = PurePosixPath(rel_path).parts
    for index, part in enumerate(parts[:-1]):
        if part == "templates":
            chart = (
                PurePosixPath(*parts[:index], "Chart.yaml")
                if index
                else PurePosixPath("Chart.yaml")
            )
            if chart.as_posix() in tree:
                return True
    return False


def _manifests(document: Node) -> list[Node]:
    """A document's manifests: itself, or each item of a ``kind: List`` (recursively).

    ``kubectl get ... -o yaml`` writes a ``List`` whose ``items`` are whole
    manifests; a Secret among them is recorded by key name and denied like any other.
    """
    if _yaml.scalar(_yaml.get(document, "kind")) != "List":
        return [document]
    return [
        manifest
        for item in _yaml.sequence(_yaml.get(document, "items"))
        if _yaml.scalar(_yaml.get(item, "kind"))
        for manifest in _manifests(item)
    ]


@register_configuration_reader
class KubernetesManifestReader(ConfigurationReader):
    """Workload ``env``/``envFrom``, ``ConfigMap`` data, ``Secret`` key names."""

    name = "k8s-manifest"
    hole_style: ClassVar[HoleStyle] = "braced"

    def matches(self, rel_path: str, tree: frozenset[str]) -> bool:
        return rel_path.endswith((".yml", ".yaml")) and not _in_chart_templates(rel_path, tree)

    def read(self, rel_path: str, data: bytes) -> list[ConfigRow]:
        rows: list[ConfigRow] = []
        for document in _yaml.documents(self.text(data)):
            if _yaml.owner_of(document) != "k8s-manifest":
                continue
            for manifest in _manifests(document):
                kind = _yaml.scalar(_yaml.get(manifest, "kind"))
                owner = f"{kind}/{_yaml.scalar(_yaml.get(manifest, 'metadata', 'name')) or ''}"
                if kind in _POD_SPEC:
                    rows.extend(
                        self._workload(rel_path, owner, _yaml.get(manifest, *_POD_SPEC[kind]))
                    )
                elif kind == "ConfigMap":
                    for key, key_node, value in _yaml.items(_yaml.get(manifest, "data")):
                        rows.append(
                            self.row(
                                key=f"env.{key}",
                                raw=_yaml.scalar(value),
                                file=rel_path,
                                line=_yaml.line_of(key_node),
                                profile=owner,
                            )
                        )
                elif kind == "Secret":
                    for field in ("data", "stringData", "binaryData"):
                        for key, key_node, _ in _yaml.items(_yaml.get(manifest, field)):
                            rows.append(
                                self.row(
                                    key=f"env.{key}",
                                    raw=None,
                                    file=rel_path,
                                    line=_yaml.line_of(key_node),
                                    profile=owner,
                                    literal_ok=False,
                                    denied=True,
                                )
                            )
        return rows

    def _workload(self, rel_path: str, owner: str, pod: Node | None) -> list[ConfigRow]:
        rows: list[ConfigRow] = []
        containers = [
            *_yaml.sequence(_yaml.get(pod, "containers")),
            *_yaml.sequence(_yaml.get(pod, "initContainers")),
        ]
        for container in containers:
            for item in _yaml.sequence(_yaml.get(container, "env")):
                name = _yaml.scalar(_yaml.get(item, "name"))
                if not name:
                    continue
                value_from = _yaml.get(item, "valueFrom")
                if value_from is None:
                    # No `value` is no value - not the empty string.
                    value = _yaml.scalar(_yaml.get(item, "value"))
                    dependent = _DEPENDENT.findall(value or "")
                    rows.append(
                        self.row(
                            key=f"env.{name}",
                            raw=value,
                            file=rel_path,
                            line=_yaml.line_of(item),
                            profile=owner,
                            placeholders=dependent or None,
                            literal_ok=value is not None and not dependent,
                        )
                    )
                    continue
                for field, ref_kind in _KEY_REFS:
                    ref = _yaml.get(value_from, field)
                    if ref is None:
                        continue
                    hole = (
                        f"{ref_kind}:{_yaml.scalar(_yaml.get(ref, 'name')) or ''}"
                        f"/{_yaml.scalar(_yaml.get(ref, 'key')) or ''}"
                    )
                    rows.append(
                        self.row(
                            key=f"env.{name}",
                            raw=None,
                            file=rel_path,
                            line=_yaml.line_of(item),
                            profile=owner,
                            placeholders=[hole],
                            literal_ok=False,
                        )
                    )
            for item in _yaml.sequence(_yaml.get(container, "envFrom")):
                for field, ref_kind in _FROM_REFS:
                    ref = _yaml.get(item, field)
                    if ref is None:
                        continue
                    rows.append(
                        self.row(
                            key="envFrom",
                            raw=None,
                            file=rel_path,
                            line=_yaml.line_of(item),
                            profile=owner,
                            placeholders=[
                                f"{ref_kind}:{_yaml.scalar(_yaml.get(ref, 'name')) or ''}"
                            ],
                            literal_ok=False,
                        )
                    )
        return rows
