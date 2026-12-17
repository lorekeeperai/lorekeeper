"""
Terraform / OpenTofu extractors on the language tier.

Terraform is not callable-shaped: there are no types, no functions and no call
sites, so the shared walk in ``base.py`` - which classifies nodes as class /
function / call - has nothing to classify. ``TerraformExtractor`` therefore
overrides ``extract_all`` and keeps the *contract* of the tier rather than its
walk: the registry, ``module_prefix``, the ``ExtractionResult`` shape, and the
rule that names come from one place so an edge target is byte-identical to the
node it points at.

What a file yields:

* one component per ``resource`` / ``ephemeral`` / ``data`` / ``module`` /
  ``variable`` / ``output`` block, named ``<dotted directory>.<Terraform
  address>`` - ``modules.vpc.aws_vpc.main``, ``modules.vpc.data.aws_ami.al2023``,
  ``envs.prod.module.vpc``, ``modules.vpc.var.region``, ``modules.vpc.output.vpc_id``;
* one ``module`` component for the file's **directory** (TD19), because all the
  ``.tf`` files in a directory form one module and reference each other freely -
  the directory, never the file, is the namespace. Every file in the directory
  emits it; the KB builder keeps one, on the route precedent;
* ``CONTAINS`` edges from the directory node to each block, and ``REFERENCES``
  edges from each block to every address its expressions and ``depends_on``
  name, qualified with the file's own directory so the builder resolves them by
  exact name - a simple-name fallback would let ``var.name`` in one module bind
  to ``var.name`` in another;
* for a ``locals`` block, one definition edge per local with **no source
  component** (``from_id=None``): locals are constants and constants are not
  nodes, so the builder contracts a reference through a local to whatever the
  local names (TD14).

Two things the reference walk must not do, both measured on the probe:
read an ``object_elem`` key as a reference (``Team = "platform"`` parses
its key as a ``variable_expr``), and read a one-segment chain as one (the
``string`` in ``type = string``). Error recovery is real but nests a block that
follows a missing ``}`` inside the broken block, so a block whose type is a
top-level Terraform type is treated as top-level **at any depth** (TD9) -
Terraform never nests ``resource`` inside ``resource``, so a nested one is
recovery's doing - and the file is reported ``parse_degraded``.

``TerraformJsonExtractor`` covers the JSON syntax (``.tf.json`` / ``.tofu.json``)
over ``tree-sitter-json``. References inside a JSON string are HCL *templates*,
so each string value is handed to the HCL grammar as ``_ = <string>`` and walked
by the same code - no regex reads a reference out of prose. Both extractors
stamp ``language = "terraform"``; the registry names differ so the language
breakdown can count the variants (TD20).
"""

from __future__ import annotations

import json
import logging
import posixpath
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple, cast

import tree_sitter_hcl
import tree_sitter_json
from tree_sitter import Language, Node, Parser

from lorekeeper.cross_repo.infra_linker import (
    ModuleSource,
    RemoteState,
    module_node_name,
)
from lorekeeper.cross_repo.route_detector import Route, route_qualified_name
from lorekeeper.ingestion.env_bindings import DATA_SOURCE_TYPES, EnvBinding, TerraformEnvFacts
from lorekeeper.ingestion.hcl_eval import (
    Call,
    Cond,
    Expr,
    ForExpr,
    ListExpr,
    Lit,
    MapExpr,
    Opaque,
    Ref,
    Template,
    shape_of,
)
from lorekeeper.ingestion.languages.base import (
    ExtractedEdge,
    ExtractionResult,
    LanguageExtractor,
    register_language,
)
from lorekeeper.ingestion.languages.seams import join_route_path, normalize_method
from lorekeeper.models.schema import Component, ComponentType

logger = logging.getLogger(__name__)

#: What every component of the family is stamped with, whichever syntax it came from.
TERRAFORM_LANGUAGE = "terraform"

#: ``ROOT_MODULE`` (``[root]``) is owned by the infra linker, so the linker names
#: the same node this extractor emits without importing the language tier.

#: Block types that declare a node, and the node type each becomes (TD1, TD16).
NODE_BLOCK_TYPES: dict[str, str] = {
    "resource": "resource",
    "ephemeral": "resource",
    "data": "data_source",
    "module": "module_call",
    "variable": "variable",
    "output": "output",
}

#: Block types Terraform only ever accepts at the top level of a file. One of
#: these found nested is error recovery's doing (TD9), never source structure.
#: ``locals`` is here for the same reason although it is not a node.
TOP_LEVEL_BLOCK_TYPES = frozenset(NODE_BLOCK_TYPES) | {"locals"}

#: Reference roots that address iteration or meta state, never a declaration.
NON_REFERENCE_ROOTS = frozenset({"each", "count", "self", "path", "terraform"})

#: Namespace roots and how many segments complete the address they open.
NAMESPACE_ROOTS: dict[str, int] = {"var": 2, "local": 2, "module": 2, "data": 3, "ephemeral": 3}

#: The data source that reads another root module's state.
REMOTE_STATE_TYPE = "terraform_remote_state"

#: Resource types that provision a topic or queue, and the attribute that
#: carries its name. A literal name is a declared identity (`declares["topic"]`);
#: an interpolated one is evaluated, not declared - that is the plan overlay.
TOPIC_RESOURCE_TYPES: dict[str, str] = {
    "aws_sns_topic": "name",
    "aws_sqs_queue": "name",
    "aws_kinesis_stream": "name",
    "google_pubsub_topic": "name",
    "azurerm_servicebus_topic": "name",
    "azurerm_servicebus_queue": "name",
    "azurerm_eventhub": "name",
    "kafka_topic": "name",
    "confluent_kafka_topic": "topic_name",
    "rabbitmq_queue": "name",
    "rabbitmq_exchange": "name",
}

#: Resource types whose literal name is an HTTP identity a caller may address:
#: an API gateway's name and its custom domain. The ONLY identities
#: an infra space is ever offered as an HTTP target for.
GATEWAY_RESOURCE_TYPES: dict[str, str] = {
    "aws_apigatewayv2_api": "name",
    "aws_apigatewayv2_domain_name": "domain_name",
    "aws_api_gateway_domain_name": "domain_name",
    # A REST API's name, on the v2 precedent. Its stage is not here: a
    # stage is a path segment under the API's host, never a hostname.
    "aws_api_gateway_rest_api": "name",
}


# --- hostnames at list and repeated-block paths -----------------------------------


class HostPaths(NamedTuple):
    """Where a resource keeps the hostnames it owns, and when it owns them at all.

    ``guard`` is a path whose literal must be in ``allowed`` for the resource to
    declare anything - a ``kubernetes_manifest`` is an Ingress only when its
    ``manifest.kind`` says so, a Route 53 record an HTTP identity only for an
    address record. ``qualified_only`` drops a bare label: a Route 53 ``name`` may
    be relative to its zone, so a dotless one is not the hostname a caller writes -
    and a bare label is exactly the shape of a service name.
    """

    paths: tuple[str, ...]
    guard: str | None = None
    allowed: frozenset[str] = frozenset()
    qualified_only: bool = False


#: Resource types that own hostnames a caller may address, read by
#: ``identity_literals`` into ``declares["hostname"]`` - never a path, an id or an
#: ARN, and never a name the space provisions. A kind of its own, apart from
#: ``gateway`` (ruling R43): a gateway fronts the ``route`` nodes the space declares
#: (TD25), a hostname here forwards to Services the space does not model as routes.
#: Under one kind, a call to a CloudFront alias was offered the API Gateway's routes
#: and resolved onto whichever shared its path - a confident wrong edge. An Ingress
#: backend's Service name, a listener rule's path and an HTTPRoute's match are not
#: read: the first is a code space's identity, the others are prefixes forwarded to
#: a Service, not contracts (no ``route`` is built from them).
HOSTNAME_RESOURCE_PATHS: dict[str, tuple[HostPaths, ...]] = {
    "kubernetes_ingress_v1": (HostPaths(("spec[].rule[].host", "spec[].tls[].hosts[]")),),
    "kubernetes_ingress": (HostPaths(("spec[].rule[].host", "spec[].tls[].hosts[]")),),
    "kubernetes_manifest": (
        HostPaths(
            ("manifest.spec.rules[].host", "manifest.spec.tls[].hosts[]"),
            "manifest.kind",
            frozenset({"Ingress"}),
        ),
        HostPaths(("manifest.spec.hostnames[]",), "manifest.kind", frozenset({"HTTPRoute"})),
        HostPaths(("manifest.spec.listeners[].hostname",), "manifest.kind", frozenset({"Gateway"})),
        HostPaths(("manifest.spec.hosts[]",), "manifest.kind", frozenset({"VirtualService"})),
    ),
    "aws_lb_listener_rule": (HostPaths(("condition[].host_header[].values[]",)),),
    # An alias record is `type = "A"` / `"AAAA"` with an `alias` block, so the type
    # covers it; TXT, MX, NS, SRV and the rest are not HTTP identities.
    "aws_route53_record": (
        HostPaths(("name",), "type", frozenset({"A", "AAAA", "CNAME"}), qualified_only=True),
    ),
    "aws_cloudfront_distribution": (HostPaths(("aliases[]",)),),
    "azurerm_application_gateway": (HostPaths(("http_listener[].host_name",)),),
}

#: Resource types that provision a service a code space IS. A dotted
#: attribute (`metadata.name`) reads a nested block. These become annotations on the
#: matching code space, never an HTTP identity of the infra space.
SERVICE_RESOURCE_TYPES: dict[str, str] = {
    "aws_ecs_service": "name",
    "kubernetes_deployment": "metadata.name",
    "kubernetes_service": "metadata.name",
    "kubernetes_stateful_set": "metadata.name",
    "google_cloud_run_service": "name",
    "google_cloud_run_v2_service": "name",
    "helm_release": "name",
}

# --- database identities -------------------------------------------------------------
#: Managed database types and the attribute that carries the identifier a client's
#: connection string or endpoint is derived from (`declares["database"]`). The
#: identifier, never the endpoint: an endpoint is evaluated, so it comes from a plan.
DATABASE_RESOURCE_TYPES: dict[str, str] = {
    "aws_db_instance": "identifier",
    "aws_rds_cluster": "cluster_identifier",
    "aws_rds_cluster_instance": "identifier",
    "aws_docdb_cluster": "cluster_identifier",
    "aws_elasticache_cluster": "cluster_id",
    "aws_elasticache_replication_group": "replication_group_id",
    "google_sql_database_instance": "name",
    "google_redis_instance": "name",
    "azurerm_mssql_server": "name",
    "azurerm_postgresql_flexible_server": "name",
    "azurerm_mysql_flexible_server": "name",
    "azurerm_redis_cache": "name",
    "mongodbatlas_cluster": "name",
}

#: Helm charts that ARE a database: a release of one declares its `name` as a
#: `database` beside the `service` every release declares. `rabbitmq` is absent on
#: purpose - a broker is a topic provider, not a database.
DATABASE_CHARTS = frozenset(
    {
        "mysql",
        "mariadb",
        "postgresql",
        "postgres",
        "mongodb",
        "redis",
        "elasticsearch",
        "cassandra",
        "clickhouse",
        "neo4j",
        "influxdb",
    }
)

#: A Kubernetes Service fronts a database when its name says so or it exposes a
#: database's well-known port (MySQL, Postgres, MongoDB, Redis, Cassandra,
#: Elasticsearch).
DATABASE_SERVICE_TYPES = frozenset({"kubernetes_service", "kubernetes_service_v1"})
DATABASE_SERVICE_SUFFIXES = (
    "-mysql",
    "-mariadb",
    "-postgres",
    "-postgresql",
    "-mongo",
    "-mongodb",
    "-redis",
    "-db",
    "-database",
)
DATABASE_PORTS = frozenset({3306, 5432, 27017, 6379, 9042, 9200})

#: `declares[kind]` = the literal value of `attribute`, per resource type.
DECLARED_IDENTITIES: dict[str, tuple[str, str]] = {
    **{rtype: ("topic", attribute) for rtype, attribute in TOPIC_RESOURCE_TYPES.items()},
    **{rtype: ("gateway", attribute) for rtype, attribute in GATEWAY_RESOURCE_TYPES.items()},
    **{rtype: ("service", attribute) for rtype, attribute in SERVICE_RESOURCE_TYPES.items()},
    # One kind per type here; content rules live in `declared_identities_of`.
    **{rtype: ("database", attribute) for rtype, attribute in DATABASE_RESOURCE_TYPES.items()},
}

# --- the namespace kind ------------------------------------------------------------
#: Resource types that provision a Kubernetes namespace, and the attribute naming it:
#: `declares["namespace"]`. Owned by U5 so the extractor declares a LITERAL namespace
#: today and the inferred overlay folds `var.namespace` into the same kind - one table,
#: so a plan replaces the inferred name through this same path. U8 consumes the kind
#: (`KnowledgeBase.namespaces`, the declaration prefix, the linker ladder) and does
#: not add this map; both MRs target U4. Appended with `update` rather than written
#: into the literal above, which U6 and U7 extend in parallel.
NAMESPACE_RESOURCE_TYPES: dict[str, str] = {
    "kubernetes_namespace": "metadata.name",
    "kubernetes_namespace_v1": "metadata.name",
}
DECLARED_IDENTITIES.update(
    {rtype: ("namespace", attribute) for rtype, attribute in NAMESPACE_RESOURCE_TYPES.items()}
)

#: The HTTP API route resource: its literal `route_key` is a contract
#: a caller addresses, so it is a `route` node beside the resource that declares it.
ROUTE_RESOURCE_TYPE = "aws_apigatewayv2_route"
ROUTE_FRAMEWORK = "apigateway"

#: Attributes whose value addresses a provider configuration, not a declaration.
SKIPPED_ATTRIBUTES = frozenset({"provider", "providers"})

#: Attributes that go into the signature whatever their value's shape: they are
#: what an operator reads a block by.
SIGNATURE_ATTRIBUTES = frozenset({"type", "default", "source", "version", "count", "for_each"})
MAX_SIGNATURE_ATTRIBUTES = 8
MAX_SIGNATURE_VALUE_CHARS = 160

#: HCL expression node types whose source text is a literal worth embedding.
_LITERAL_EXPRESSION_TYPES = frozenset({"literal_value", "template_expr"})


def _text(node: Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode("utf-8", errors="ignore")


def _unquote(label: str) -> str:
    """A block label as written, without its quotes."""
    if len(label) >= 2 and label[0] == label[-1] and label[0] in "\"'":
        return label[1:-1]
    return label


def module_directory(file_path: str) -> str:
    """The repo-relative directory a file's module lives in, ``""`` at the root."""
    parent = str(PurePosixPath(file_path.replace("\\", "/")).parent)
    return "" if parent in (".", "") else parent


def dotted(directory: str) -> str:
    """``modules/vpc`` -> ``modules.vpc``; the root directory -> ``[root]``."""
    return module_node_name(directory)


def block_address(block_type: str, labels: Sequence[str]) -> str | None:
    """The Terraform address of a declaration, or None for a block that is not a node."""
    if block_type in ("resource",) and len(labels) >= 2:
        return f"{labels[0]}.{labels[1]}"
    if block_type in ("ephemeral", "data") and len(labels) >= 2:
        return f"{block_type}.{labels[0]}.{labels[1]}"
    if block_type == "module" and labels:
        return f"module.{labels[0]}"
    if block_type == "variable" and labels:
        return f"var.{labels[0]}"
    if block_type == "output" and labels:
        return f"output.{labels[0]}"
    return None


def reference_target(chain: Sequence[str]) -> str | None:
    """The address a traversal chain refers to, or None when it names no declaration.

    ``aws_vpc.main.id`` -> ``aws_vpc.main``; ``data.aws_ami.x.id`` -> ``data.aws_ami.x``;
    ``module.vpc.vpc_id`` -> ``module.vpc``; ``var.x`` -> ``var.x``; ``each.key`` -> None.
    A one-segment chain outside the namespace roots is a bare identifier (a type
    keyword, a for-iterator), never an address.
    """
    if not chain:
        return None
    root = chain[0]
    if root in NON_REFERENCE_ROOTS:
        return None
    if root in NAMESPACE_ROOTS:
        needed = NAMESPACE_ROOTS[root]
        return ".".join(chain[:needed]) if len(chain) >= needed else None
    return ".".join(chain[:2]) if len(chain) >= 2 else None


def relative_module_directory(directory: str, source: str) -> str | None:
    """The directory a *local* module source names, repo-relative, or None.

    Terraform's own rule: a source is local only when it begins ``./`` or ``../``;
    anything else is a registry, git, S3 or HTTP address resolved
    across spaces. A path that climbs out of the repository names nothing here.
    """
    if not source.startswith(("./", "../")):
        return None
    joined = (
        posixpath.normpath(posixpath.join(directory, source))
        if directory
        else posixpath.normpath(source)
    )
    if joined.startswith(".."):
        return None
    return "" if joined == "." else joined


def _collapse(text: str, limit: int = MAX_SIGNATURE_VALUE_CHARS) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _strip_comment(text: str) -> str:
    text = text.strip()
    for opener in ("//", "#"):
        if text.startswith(opener):
            return text[len(opener) :].strip()
    if text.startswith("/*") and text.endswith("*/"):
        return text[2:-2].strip()
    return text


class _Declaration:
    """One block worth a node, in source-neutral terms, before naming.

    Both syntaxes fill this; ``_emit`` names it. Keeping the two apart is what
    makes the JSON twin of an HCL file produce the same components (TD20).
    """

    def __init__(
        self, block_type: str, labels: Sequence[str], start_line: int, end_line: int
    ) -> None:
        self.block_type = block_type
        self.labels = list(labels)
        self.start_line = start_line
        self.end_line = end_line
        self.description: str | None = None
        self.comment: str | None = None
        #: ``(name, rendered value)`` for the signature, in source order.
        self.literal_attributes: list[tuple[str, str]] = []
        #: Reference chains as written, in source order (deduped at emit).
        self.references: list[list[str]] = []
        #: ``source`` of a module block, when literal.
        self.module_source: str | None = None
        #: ``(backend, key)`` of a ``terraform_remote_state`` data source, when both literal.
        self.remote_state: tuple[str, str] | None = None
        #: Identities this block declares, by kind: a literal name.
        self.declares: dict[str, list[str]] = {}
        #: ``(method, path)`` of an API Gateway route with a literal, addressable key.
        self.route: tuple[str, str] | None = None
        #: The environment this block hands a workload, as written; its
        #: ``for_each`` / ``count`` expression; a variable's ``sensitive = true``.
        self.env_bindings: list[EnvBinding] = []
        self.instances: tuple[str, Expr] | None = None
        self.sensitive = False
        self.env_failures = 0


class _TerraformBase(LanguageExtractor):
    """The naming and emission both syntaxes share."""

    #: ``resource "aws_vpc" "main" {...}`` -> the header the signature opens with.
    _label_quote = '"'

    @classmethod
    def _grammar(cls) -> object:  # pragma: no cover - each concrete class supplies one
        raise NotImplementedError

    def module_prefix(self, file_path: str, root: Node) -> str:
        directory = module_directory(file_path)
        return directory.replace("/", ".") if directory else ""

    def callee_name(self, call_node: Node) -> str | None:
        """Terraform has no call sites; the base contract still wants the hook."""
        return None

    def filter_files(self, paths: Sequence[Path]) -> list[Path]:
        """OpenTofu's shadow rule: ``main.tofu`` beside ``main.tf`` silences the ``.tf``."""
        shadowing = {self._shadow_key(p) for p in paths if self._is_shadowing(p)}
        return [p for p in paths if self._is_shadowing(p) or self._shadow_key(p) not in shadowing]

    def _is_shadowing(self, path: Path) -> bool:
        return path.name.endswith(".tofu")

    def _shadow_key(self, path: Path) -> tuple[str, str]:
        name = path.name
        for suffix in (".tofu", ".tf"):
            if name.endswith(suffix):
                return (str(path.parent), name[: -len(suffix)])
        return (str(path.parent), name)

    # --- emission ---------------------------------------------------------

    def _emit(
        self,
        result: ExtractionResult,
        declarations: Sequence[_Declaration],
        local_definitions: Sequence[tuple[str, list[list[str]], Expr | None]],
        file_path: str,
        space_id: str,
        state_keys: Sequence[str] = (),
    ) -> None:
        directory = module_directory(file_path)
        prefix = directory.replace("/", ".") if directory else ""

        def qualify(address: str) -> str:
            return f"{prefix}.{address}" if prefix else address

        # The file's environment facts, qualified here because only here is
        # the directory known. Every Terraform file carries the object (possibly
        # empty); other languages leave it None.
        facts = TerraformEnvFacts()
        result.env_facts = facts

        module_qn = dotted(directory)
        module = Component(
            id=f"{space_id}::{module_qn}",
            type="module",
            name=module_qn if not directory else directory.rsplit("/", 1)[-1],
            qualified_name=module_qn,
            file_path=directory or ".",
            start_line=1,
            end_line=None,
            language=TERRAFORM_LANGUAGE,
            space_id=space_id,
            # A directory rename is a new module: no path-independent identity to carry.
            stable_key=None,
        )
        result.components.append(module)

        for declaration in declarations:
            address = block_address(declaration.block_type, declaration.labels)
            if address is None:
                continue
            qn = qualify(address)
            component = Component(
                id=f"{space_id}::{qn}",
                type=cast(ComponentType, NODE_BLOCK_TYPES[declaration.block_type]),
                name=address,
                qualified_name=qn,
                file_path=file_path,
                start_line=declaration.start_line,
                end_line=declaration.end_line,
                signature=self._signature(declaration),
                docstring=declaration.description or declaration.comment,
                language=TERRAFORM_LANGUAGE,
                space_id=space_id,
                stable_key=address,
                declares=declaration.declares or None,
            )
            result.components.append(component)
            result.edges.append(ExtractedEdge(module_qn, qn, "CONTAINS", from_id=module.id))
            for binding in declaration.env_bindings:
                binding.file = file_path
                binding.module_prefix = prefix
                facts.bindings.append(binding)
            if declaration.instances is not None:
                facts.instances[qn] = declaration.instances
            if declaration.sensitive:
                facts.sensitive.add(qn)
            facts.failures += declaration.env_failures
            if declaration.route is not None:
                # The contract a caller addresses is its own node (the rule for
                # code routes, and for gateways), keyed on method + path with no
                # directory prefix, and it REFERENCES the resource that declares it -
                # never a handler: the integration and the Lambda are one and two
                # REFERENCES hops beyond, read off the resource's own expressions.
                method, path = declaration.route
                route_qn = route_qualified_name(method, path)
                route_node = Component(
                    id=f"{space_id}::{route_qn}",
                    type="route",
                    name=f"{method} {path}",
                    qualified_name=route_qn,
                    file_path=file_path,
                    start_line=declaration.start_line,
                    end_line=declaration.end_line,
                    signature=f'route_key = "{"ANY" if method == "ALL" else method} {path}"',
                    language=TERRAFORM_LANGUAGE,
                    space_id=space_id,
                    framework=ROUTE_FRAMEWORK,
                )
                result.components.append(route_node)
                result.edges.append(
                    ExtractedEdge(route_qn, qn, "REFERENCES", from_id=route_node.id)
                )
                route = Route.from_component(route_node, "")
                if route is not None:
                    result.routes.append(route)
            for target in self._targets(declaration.references):
                result.edges.append(
                    ExtractedEdge(qn, qualify(target), "REFERENCES", from_id=component.id)
                )
            if declaration.module_source is not None:
                target_dir = relative_module_directory(directory, declaration.module_source)
                if target_dir is not None:
                    result.edges.append(
                        ExtractedEdge(qn, dotted(target_dir), "REFERENCES", from_id=component.id)
                    )
                elif not declaration.module_source.startswith(("./", "../")):
                    # A source outside this space is a seam: the linker
                    # resolves it against the hyperspace's siblings, pending when none
                    # is that repository. Outputs are attached by the builder, which
                    # sees every file of the calling directory.
                    result.module_sources.append(
                        ModuleSource(
                            space_id=space_id,
                            caller_qualified_name=qn,
                            caller_component_id=component.id,
                            source=declaration.module_source,
                        )
                    )
            if declaration.remote_state is not None:
                backend, key = declaration.remote_state
                result.remote_states.append(
                    RemoteState(
                        space_id=space_id,
                        caller_qualified_name=qn,
                        caller_component_id=component.id,
                        backend=backend,
                        key=key,
                    )
                )
            # ``module.x.<out>`` reaches through the call to an output (TD21): the
            # builder resolves it to the local module's output node, and the linker
            # carries it as evidence on the cross-space edge. Recorded off the raw
            # chain, so the call's own REFERENCES edge above is untouched.
            seen_outputs: dict[str, None] = {}
            for chain in declaration.references:
                if len(chain) >= 3 and chain[0] == "module":
                    call_qn = qualify(f"module.{chain[1]}")
                    output_name = chain[2]
                    outputs = result.module_outputs.setdefault(call_qn, [])
                    if output_name not in outputs:
                        outputs.append(output_name)
                    target = f"{call_qn}.{output_name}"
                    if target not in seen_outputs:
                        seen_outputs[target] = None
                        result.edges.append(
                            ExtractedEdge(qn, target, "REFERENCES_OUTPUT", from_id=component.id)
                        )

        for key in state_keys:
            if key not in result.state_keys:
                result.state_keys.append(key)

        for name, chains, expression in local_definitions:
            local_qn = qualify(f"local.{name}")
            if expression is not None:
                facts.locals[local_qn] = expression
            for target in self._targets(chains):
                result.edges.append(
                    ExtractedEdge(local_qn, qualify(target), "REFERENCES", from_id=None)
                )

    @staticmethod
    def _targets(chains: Sequence[Sequence[str]]) -> list[str]:
        seen: dict[str, None] = {}
        for chain in chains:
            target = reference_target(chain)
            if target is not None:
                seen.setdefault(target, None)
        return list(seen)

    def _signature(self, declaration: _Declaration) -> str:
        quote = self._label_quote
        header = " ".join(
            [declaration.block_type] + [f"{quote}{label}{quote}" for label in declaration.labels]
        )
        attributes = declaration.literal_attributes[:MAX_SIGNATURE_ATTRIBUTES]
        if not attributes:
            return header
        body = ", ".join(f"{name} = {value}" for name, value in attributes)
        return f"{header} {{ {body} }}"


# --- HCL ----------------------------------------------------------------------


@register_language
class TerraformExtractor(_TerraformBase):
    """``.tf`` / ``.tofu`` over ``tree-sitter-hcl``. One grammar covers both dialects."""

    name = TERRAFORM_LANGUAGE
    extensions = (".tf", ".tofu")

    @classmethod
    def _grammar(cls) -> object:
        return tree_sitter_hcl.language()

    def extract_all(self, file_path: str, space_id: str, source_code: bytes) -> ExtractionResult:
        result = ExtractionResult()
        try:
            tree = self._parser().parse(source_code)
        except Exception as exc:  # noqa: BLE001 - a bad parse must not abort the repo
            logger.warning("Parse failed for %s (%s): %s", file_path, self.name, exc)
            result.parse_failed = True
            return result

        root = tree.root_node
        if root.has_error:
            # Recovery kept the content; its shape is not to be trusted (TD9).
            logger.warning("%s: syntax error(s); extracted with recovery", file_path)
            result.parse_degraded = True

        declarations: list[_Declaration] = []
        local_definitions: list[tuple[str, list[list[str]], Expr | None]] = []
        state_keys = list(iter_backend_keys(root))
        for block in iter_top_level_blocks(root):
            block_type, labels = block_header(block)
            body = block_body(block)
            if block_type == "locals":
                if body is not None:
                    for attribute in body.children:
                        if attribute.type != "attribute":
                            continue
                        name, value = attribute_parts(attribute)
                        if name and value is not None:
                            # The value rides beside the chains: the chains
                            # still become the TD14 definition edges, unchanged; the
                            # expression is what the env pass follows through.
                            local_definitions.append(
                                (name, list(iter_reference_chains(value)), expression_of(value))
                            )
                continue
            declarations.append(self._declaration(block, block_type, labels, body))

        self._emit(result, declarations, local_definitions, file_path, space_id, state_keys)
        return result

    def _declaration(
        self, block: Node, block_type: str, labels: list[str], body: Node | None
    ) -> _Declaration:
        declaration = _Declaration(
            block_type, labels, block.start_point[0] + 1, block.end_point[0] + 1
        )
        declaration.comment = leading_comment(block)
        if body is None:
            return declaration
        for attribute in body.children:
            if attribute.type != "attribute":
                continue
            name, value = attribute_parts(attribute)
            if not name or value is None:
                continue
            if name == "description":
                literal = string_literal(value)
                if literal is not None:
                    declaration.description = literal
            if name == "source" and block_type == "module":
                declaration.module_source = string_literal(value)
            if block_type == "resource" and labels:
                identity = DECLARED_IDENTITIES.get(labels[0])
                if identity is not None and identity[1] == name:
                    literal = string_literal(value)
                    if literal:
                        declaration.declares.setdefault(identity[0], []).append(literal)
                if labels[0] == ROUTE_RESOURCE_TYPE and name == "route_key":
                    declaration.route = parse_route_key(string_literal(value))
            if is_literal_expression(value) or name in SIGNATURE_ATTRIBUTES:
                declaration.literal_attributes.append((name, _collapse(_text(value))))
        if block_type == "data" and labels and labels[0] == REMOTE_STATE_TYPE:
            declaration.remote_state = _remote_state_of(body)
        if block_type == "resource" and len(labels) >= 2:
            # The environment the resource hands a workload, and the
            # instance expression the builder expands it over.
            address = f"{labels[0]}.{labels[1]}"
            try:
                declaration.env_bindings = env_bindings_of(labels[0], address, body)
            except Exception as exc:  # noqa: BLE001 - a reader bug must not drop the file
                # Fix round 1: counted on the facts and logged, never fatal - the
                # block's component and edges are emitted regardless.
                logger.warning("env bindings of %s could not be read: %s", address, exc)
                declaration.env_failures = 1
            attributes = _attributes(body)
            for meta in ("for_each", "count"):
                expression = _value(attributes.get(meta))
                if expression is not None:
                    declaration.instances = (meta, expression)
                    break
        if block_type == "variable":
            sensitive = _value(_attributes(body).get("sensitive"))
            declaration.sensitive = isinstance(sensitive, Lit) and sensitive.value == "true"
        if block_type == "resource" and labels:
            identity = DECLARED_IDENTITIES.get(labels[0])
            if identity is not None and "." in identity[1]:
                # `metadata { name = ... }`: the name sits in a nested block.
                nested_name = _nested_block_literal(body, identity[1])
                if nested_name:
                    declaration.declares.setdefault(identity[0], []).append(nested_name)
        if block_type == "resource" and labels and labels[0] in HOSTNAME_RESOURCE_PATHS:
            # Hostnames at list / repeated-block paths.
            _declare(
                declaration,
                "hostname",
                declared_hosts(labels[0], lambda path: identity_literals(body, path)),
            )
        declaration.references = list(iter_reference_chains(body))
        if block_type == "resource" and labels and _has_identity_rules(labels[0]):
            # The content rules (a database chart, a Service fronting a
            # database) on top of the table entries the loop above already read.
            # The table is applied twice ON PURPOSE (the sites above and the helper);
            # the merge dedupes, so this is additive - do not collapse the two.
            _merge_declares(declaration, declared_identities_of(labels[0], _literal_values(body)))
        return declaration


def iter_top_level_blocks(root: Node) -> Iterator[Node]:
    """Every block of a top-level type, wherever recovery put it (TD9).

    Descends into every block that is *not* itself a node-bearing type (``check``
    holds a scoped ``data``; a broken ``resource`` holds the one that followed it)
    and into node-bearing blocks too, because a ``resource`` nested inside a
    ``resource`` can only be recovery's doing.
    """
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == "block":
            block_type, _ = block_header(node)
            if block_type in TOP_LEVEL_BLOCK_TYPES:
                yield node
        # Reverse so source order is preserved with a LIFO stack.
        stack.extend(reversed(node.children))


def parse_route_key(route_key: str | None) -> tuple[str, str] | None:
    """``"GET /orders"`` -> ``("GET", "/orders")``; ``ANY`` -> ``ALL``; ``$default``,
    ``$connect`` and the other special keys are not addressable contracts -> None."""
    if not route_key:
        return None
    text = route_key.strip()
    if text.startswith("$"):
        return None
    method, _, path = text.partition(" ")
    verb = normalize_method("ALL" if method.upper() == "ANY" else method)
    if verb is None or not path.strip():
        return None
    return verb, join_route_path(None, path.strip())


def _nested_block_literal(body: Node | None, dotted: str) -> str | None:
    """``metadata.name`` -> the literal ``name`` inside the first ``metadata`` block."""
    if body is None:
        return None
    block_name, attribute_name = dotted.split(".", 1)
    for nested in body.children:
        if nested.type != "block":
            continue
        nested_type, _ = block_header(nested)
        if nested_type != block_name:
            continue
        nested_body = block_body(nested)
        if nested_body is None:
            continue
        for attribute in nested_body.children:
            if attribute.type != "attribute":
                continue
            name, value = attribute_parts(attribute)
            if name == attribute_name and value is not None:
                return string_literal(value)
    return None


# --- declared identities from a mapping of values -------------------------------------
# Additive: `DECLARED_IDENTITIES` keeps its one `(kind, attribute)` per type, which U5's
# inferred overlay reads at run time. This helper applies that table AND the content
# rules a type-keyed table cannot hold, to values shaped like a plan's (`terraform
# show -json`): nested blocks are lists of objects. Source hands it the literals it
# wrote, a plan the values it evaluated, so both declare by one rule.


def _has_identity_rules(rtype: str) -> bool:
    return rtype in DECLARED_IDENTITIES or rtype in DATABASE_SERVICE_TYPES


def _is_literal_text(value: object) -> bool:
    """A string with no interpolation or directive left in it."""
    return isinstance(value, str) and bool(value) and "${" not in value and "%{" not in value


def _path_value(values: Mapping[str, Any], dotted: str) -> Any:
    """``metadata.name`` through ``{"metadata": [{"name": ...}]}`` or ``{...}``."""
    current: Any = values
    for part in dotted.split("."):
        if isinstance(current, list):
            current = current[0] if current else None
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return current


def _each(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    return [] if value is None else [value]


def _chart_names_database(chart: Any) -> bool:
    """R35: the text after the chart's final ``/`` is literal and names a database
    chart - ``${path.module}/charts/mysql``, ``bitnami/mysql``, ``oci://.../redis``, or
    a bare ``postgresql`` beside a ``repository``. A chart that is an expression
    (``var.chart``) or whose last segment is interpolated names nothing."""
    if not isinstance(chart, str):
        return False
    tail = chart.rstrip("/").rsplit("/", 1)[-1]
    return _is_literal_text(tail) and tail.lower() in DATABASE_CHARTS


def _service_fronts_database(values: Mapping[str, Any], name: str) -> bool:
    if name.lower().endswith(DATABASE_SERVICE_SUFFIXES):
        return True
    for spec in _each(values.get("spec")):
        if not isinstance(spec, Mapping):
            continue
        for port in _each(spec.get("port")):
            number = port.get("port") if isinstance(port, Mapping) else None
            # ASCII only: `str.isdigit` accepts `"³"`, which `int` then rejects - and
            # extraction and the overlay must never raise on a value they read.
            if isinstance(number, str) and number.isascii() and number.isdigit():
                number = int(number)
            if isinstance(number, int) and number in DATABASE_PORTS:
                return True
    return False


def declared_identities_of(rtype: str, values: Mapping[str, Any]) -> dict[str, list[str]]:
    """The identities a resource of ``rtype`` with these attribute values declares,
    by kind: the table entry, a Helm release of a database chart (its ``name`` as a
    ``database`` too), a Kubernetes Service fronting a database. Only literal text
    declares - a value still holding ``${`` is evaluated, never declared."""
    out: dict[str, list[str]] = {}

    def add(kind: str, name: object) -> None:
        if _is_literal_text(name) and name not in out.setdefault(kind, []):
            out[kind].append(cast(str, name))

    identity = DECLARED_IDENTITIES.get(rtype)
    if identity is not None:
        add(identity[0], _path_value(values, identity[1]))
    if rtype == "helm_release" and _chart_names_database(values.get("chart")):
        add("database", values.get("name"))
    if rtype in DATABASE_SERVICE_TYPES:
        name = _path_value(values, "metadata.name")
        if _is_literal_text(name) and _service_fronts_database(values, cast(str, name)):
            add("database", name)
    return {kind: names for kind, names in out.items() if names}


def _merge_declares(declaration: _Declaration, found: Mapping[str, list[str]]) -> None:
    """Append what ``found`` holds and the declaration does not, kind by kind."""
    for kind, names in found.items():
        current = declaration.declares.setdefault(kind, [])
        current.extend(name for name in names if name not in current)


def _literal_values(body: Node | None) -> dict[str, Any]:
    """A block body as plan-shaped values, holding only what source wrote literally:
    a string, a number, nested blocks as lists. A ``chart`` keeps its template text,
    because R35 reads only its final path segment."""
    out: dict[str, Any] = {}
    for child in body.children if body is not None else ():
        if child.type == "attribute":
            name, value = attribute_parts(child)
            if not name or value is None or name in out:
                continue
            expression = expression_of(value)
            if isinstance(expression, Lit) and expression.kind == "string":
                out[name] = expression.value
            elif isinstance(expression, Lit) and expression.kind == "number":
                if expression.value.isascii() and expression.value.isdigit():
                    out[name] = int(expression.value)
            elif name == "chart" and isinstance(expression, Template):
                out[name] = expression.text.strip('"')
        elif child.type == "block":
            block_type, _ = block_header(child)
            if block_type == "dynamic":
                continue  # an iterator's body, not a block source wrote
            out.setdefault(block_type, []).append(_literal_values(block_body(child)))
    return out


def _json_values(body: Node) -> dict[str, Any]:
    """A ``.tf.json`` body as values; a body recovery left unparseable reads as none."""
    try:
        loaded = json.loads(_text(body))
    except ValueError:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def iter_blocks(root: Node) -> Iterator[Node]:
    """Every ``block`` node under ``root``, in source order."""
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        if node.type == "block":
            yield node
        stack.extend(reversed(node.children))


def iter_backend_keys(root: Node) -> Iterator[str]:
    """``<backend>:<key>`` for every ``terraform { backend "<b>" { key = ... } }`` (TD6).

    A ``backend "s3" {}`` with no literal key declares nothing: partial
    configuration is filled at ``init`` time, and a guessed key would make a
    sibling's remote-state read resolve to the wrong state.
    """
    for block in iter_blocks(root):
        block_type, _ = block_header(block)
        if block_type != "terraform":
            continue
        body = block_body(block)
        if body is None:
            continue
        for nested in body.children:
            if nested.type != "block":
                continue
            nested_type, labels = block_header(nested)
            if nested_type != "backend" or not labels:
                continue
            nested_body = block_body(nested)
            if nested_body is None:
                continue
            for attribute in nested_body.children:
                if attribute.type != "attribute":
                    continue
                name, value = attribute_parts(attribute)
                if name == "key" and value is not None:
                    key = string_literal(value)
                    if key:
                        yield f"{labels[0]}:{key}"


def object_string_entries(expression: Node) -> dict[str, str]:
    """The literal string entries of an object: ``{ key = "x" }`` -> ``{"key": "x"}``."""
    head = expression.children[0] if expression.children else None
    if head is None or head.type != "collection_value" or not head.children:
        return {}
    obj = head.children[0]
    if obj.type != "object":
        return {}
    entries: dict[str, str] = {}
    for elem in obj.children:
        if elem.type != "object_elem":
            continue
        expressions = [child for child in elem.children if child.type == "expression"]
        if len(expressions) < 2:
            continue
        key_text = _unquote(_text(expressions[0]).strip())
        value = string_literal(expressions[-1])
        if key_text and value is not None:
            entries[key_text] = value
    return entries


def _remote_state_of(body: Node | None) -> tuple[str, str] | None:
    """``(backend, key)`` off a ``terraform_remote_state`` body, when both are literal."""
    if body is None:
        return None
    backend: str | None = None
    key: str | None = None
    for attribute in body.children:
        if attribute.type != "attribute":
            continue
        name, value = attribute_parts(attribute)
        if value is None:
            continue
        if name == "backend":
            backend = string_literal(value)
        elif name == "config":
            key = object_string_entries(value).get("key")
    return (backend, key) if backend and key else None


def block_header(block: Node) -> tuple[str, list[str]]:
    """``(block type, labels)`` off a ``block`` node."""
    block_type = ""
    labels: list[str] = []
    for child in block.children:
        if child.type == "identifier" and not block_type:
            block_type = _text(child)
        elif child.type in ("string_lit", "identifier"):
            labels.append(_unquote(_text(child)))
        elif child.type == "block_start":
            break
    return block_type, labels


def block_body(block: Node) -> Node | None:
    return next((child for child in block.children if child.type == "body"), None)


def attribute_parts(attribute: Node) -> tuple[str, Node | None]:
    """``(name, expression node)`` off an ``attribute``."""
    name = ""
    value: Node | None = None
    for child in attribute.children:
        if child.type == "identifier" and not name:
            name = _text(child)
        elif child.type == "expression":
            value = child
    return name, value


def string_literal(expression: Node) -> str | None:
    """The string an expression holds when it is one with no interpolation, else None.

    The grammar gives a plain string two shapes: ``literal_value > string_lit``
    for ``"AWS region"`` and ``template_expr > quoted_template`` once it carries a
    ``${...}``. Either way the parts are ``template_literal`` nodes between the
    quote markers; an interpolation among them means there is no literal.
    """
    head = expression.children[0] if expression.children else None
    if head is None:
        return None
    if head.type == "literal_value":
        quoted = head.children[0] if head.children else None
        if quoted is None or quoted.type != "string_lit":
            return None
    elif head.type == "template_expr":
        quoted = head.children[0] if head.children else None
        if quoted is None or quoted.type != "quoted_template":
            return None
    else:
        return None
    parts = [
        child
        for child in quoted.children
        if child.type not in ("quoted_template_start", "quoted_template_end")
    ]
    if any(part.type != "template_literal" for part in parts):
        return None
    return "".join(_text(part) for part in parts)


def is_literal_expression(expression: Node) -> bool:
    head = expression.children[0] if expression.children else None
    if head is None or head.type not in _LITERAL_EXPRESSION_TYPES:
        return False
    if head.type == "template_expr":
        # Heredocs are multi-line bodies, not a value an operator greps for.
        return bool(head.children) and head.children[0].type == "quoted_template"
    return True


def leading_comment(block: Node) -> str | None:
    """The contiguous comment lines immediately above a block, or None."""
    lines: list[str] = []
    sibling = block.prev_sibling
    expected_row = block.start_point[0] - 1
    while (
        sibling is not None and sibling.type == "comment" and sibling.end_point[0] == expected_row
    ):
        lines.append(_strip_comment(_text(sibling)))
        expected_row = sibling.start_point[0] - 1
        sibling = sibling.prev_sibling
    if not lines:
        return None
    return "\n".join(reversed(lines)).strip() or None


def iter_reference_chains(node: Node) -> Iterator[list[str]]:
    """Every traversal chain under ``node``, as written, in source order.

    Skips an ``object_elem`` key (it parses as a ``variable_expr``), a provider
    attribute, and any nested top-level-type block - the latter belongs to the
    block recovery mis-nested, not to this one (TD9).
    """
    stack: list[Node] = [node]
    while stack:
        current = stack.pop()
        if current.type == "variable_expr":
            chain = [_text(current)]
            sibling = current.next_sibling
            while sibling is not None and sibling.type == "get_attr":
                identifier = next((c for c in sibling.children if c.type == "identifier"), None)
                if identifier is None:
                    break
                chain.append(_text(identifier))
                sibling = sibling.next_sibling
            yield chain
            continue
        if current.type == "attribute":
            name, _ = attribute_parts(current)
            if name in SKIPPED_ATTRIBUTES:
                continue
        if current.type == "block" and current is not node:
            block_type, _ = block_header(current)
            if block_type in TOP_LEVEL_BLOCK_TYPES:
                continue
        children = list(current.children)
        if current.type == "object_elem":
            key = current.child_by_field_name("key")
            if key is None and children:
                key = children[0]
            children = [child for child in children if child is not key]
        stack.extend(reversed(children))


# --- JSON -------------------------------------------------------------------


@register_language
class TerraformJsonExtractor(_TerraformBase):
    """``.tf.json`` / ``.tofu.json`` over ``tree-sitter-json``, references via the HCL grammar."""

    name = "terraform-json"
    extensions = (".tf.json", ".tofu.json")

    @classmethod
    def _grammar(cls) -> object:
        return tree_sitter_json.language()

    _hcl_parser: Parser | None = None

    @classmethod
    def _hcl(cls) -> Parser:
        if cls._hcl_parser is None:
            cls._hcl_parser = Parser(Language(tree_sitter_hcl.language()))
        return cls._hcl_parser

    def _is_shadowing(self, path: Path) -> bool:
        return path.name.endswith(".tofu.json")

    def _shadow_key(self, path: Path) -> tuple[str, str]:
        name = path.name
        for suffix in (".tofu.json", ".tf.json"):
            if name.endswith(suffix):
                return (str(path.parent), name[: -len(suffix)])
        return (str(path.parent), name)

    def extract_all(self, file_path: str, space_id: str, source_code: bytes) -> ExtractionResult:
        result = ExtractionResult()
        try:
            tree = self._parser().parse(source_code)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Parse failed for %s (%s): %s", file_path, self.name, exc)
            result.parse_failed = True
            return result
        root = tree.root_node
        if root.has_error:
            logger.warning("%s: JSON syntax error(s); extracted with recovery", file_path)
            result.parse_degraded = True

        top = next((child for child in root.children if child.type == "object"), None)
        if top is None:
            result.parse_failed = True
            return result

        declarations: list[_Declaration] = []
        # No expression model for the JSON syntax yet: its locals
        # carry None, so the env pass reads `.tf.json` workloads as nothing.
        local_definitions: list[tuple[str, list[list[str]], Expr | None]] = []
        state_keys: list[str] = []
        for block_type, value in _pairs(top):
            if block_type == "terraform":
                state_keys.extend(_json_backend_keys(value))
                continue
            if value.type != "object":
                continue
            if block_type == "locals":
                for name, expression in _pairs(value):
                    local_definitions.append((name, self._chains_in(expression, name), None))
                continue
            if block_type not in NODE_BLOCK_TYPES:
                continue
            if block_type in ("resource", "data", "ephemeral"):
                for type_label, by_name in _pairs(value):
                    if by_name.type != "object":
                        continue
                    for name, body in _pairs(by_name):
                        declarations.append(self._declaration(block_type, [type_label, name], body))
            else:
                for name, body in _pairs(value):
                    declarations.append(self._declaration(block_type, [name], body))

        self._emit(result, declarations, local_definitions, file_path, space_id, state_keys)
        return result

    def _declaration(self, block_type: str, labels: list[str], body: Node) -> _Declaration:
        declaration = _Declaration(
            block_type, labels, body.start_point[0] + 1, body.end_point[0] + 1
        )
        if body.type != "object":
            return declaration
        backend: str | None = None
        state_key: str | None = None
        for name, value in _pairs(body):
            if block_type == "data" and labels and labels[0] == REMOTE_STATE_TYPE:
                if name == "backend" and value.type == "string":
                    backend = _json_string(value)
                if name == "config" and value.type == "object":
                    for config_name, config_value in _pairs(value):
                        if config_name == "key" and config_value.type == "string":
                            state_key = _json_string(config_value)
            if name == "description" and value.type == "string":
                declaration.description = _json_string(value)
            if name == "source" and block_type == "module" and value.type == "string":
                declaration.module_source = _json_string(value)
            if block_type == "resource" and labels:
                identity = DECLARED_IDENTITIES.get(labels[0])
                if identity is not None:
                    kind, attribute = identity
                    if attribute == name and value.type == "string":
                        declaration.declares.setdefault(kind, []).append(_json_string(value))
                    elif "." in attribute and attribute.split(".")[0] == name:
                        nested_name = _json_nested_string(value, attribute.split(".")[1])
                        if nested_name:
                            declaration.declares.setdefault(kind, []).append(nested_name)
                if (
                    labels[0] == ROUTE_RESOURCE_TYPE
                    and name == "route_key"
                    and value.type == "string"
                ):
                    declaration.route = parse_route_key(_json_string(value))
            if (
                value.type in ("string", "number", "true", "false", "null")
                or name in SIGNATURE_ATTRIBUTES
            ):
                declaration.literal_attributes.append((name, _collapse(_text(value))))
            if name in SKIPPED_ATTRIBUTES:
                continue
            declaration.references.extend(self._chains_in(value, name))
        if backend and state_key:
            declaration.remote_state = (backend, state_key)
        if block_type == "resource" and labels and _has_identity_rules(labels[0]):
            # The same rules as the HCL syntax (TD20 parity). The table is
            # applied twice ON PURPOSE: the site above also accepts a templated string
            # (the earlier behaviour, kept), the helper does not; the merge dedupes.
            _merge_declares(declaration, declared_identities_of(labels[0], _json_values(body)))
        if block_type == "resource" and labels and labels[0] in HOSTNAME_RESOURCE_PATHS:
            # The JSON twin reads the same paths (TD20).
            _declare(
                declaration,
                "hostname",
                declared_hosts(labels[0], lambda path: _json_identity_literals(body, path)),
            )
        return declaration

    def _chains_in(self, value: Node, attribute: str) -> list[list[str]]:
        """Reference chains inside a JSON value, read through the HCL grammar.

        A string is an HCL template; a ``depends_on`` entry is a bare traversal.
        Objects and arrays are walked for the strings they hold.
        """
        chains: list[list[str]] = []
        stack: list[tuple[Node, str]] = [(value, attribute)]
        while stack:
            node, name = stack.pop()
            if node.type == "string":
                text = _text(node)
                source = f"_ = {_json_string(node)}\n" if name == "depends_on" else f"_ = {text}\n"
                hcl = self._hcl().parse(source.encode("utf-8")).root_node
                chains.extend(iter_reference_chains(hcl))
            elif node.type == "object":
                for child_name, child in _pairs(node):
                    if child_name in SKIPPED_ATTRIBUTES:
                        continue
                    stack.append((child, child_name))
            elif node.type == "array":
                stack.extend(
                    (child, name)
                    for child in reversed(node.children)
                    if child.type not in ("[", "]", ",")
                )
        return chains


def _json_nested_string(value: Node, key: str) -> str | None:
    """The string under ``key`` in a JSON object, or the first object of a JSON array."""
    objects = (
        [value]
        if value.type == "object"
        else [child for child in value.children if child.type == "object"]
    )
    for obj in objects:
        for name, child in _pairs(obj):
            if name == key and child.type == "string":
                return _json_string(child)
    return None


def _json_backend_keys(terraform_value: Node) -> Iterator[str]:
    """``<backend>:<key>`` off a JSON ``terraform`` block: ``{"backend": {"s3": {"key": ...}}}``.

    The JSON syntax also allows a list of single-key objects for a block; both
    shapes are read.
    """
    blocks = (
        [terraform_value]
        if terraform_value.type == "object"
        else [child for child in terraform_value.children if child.type == "object"]
    )
    for block in blocks:
        for name, value in _pairs(block):
            if name != "backend":
                continue
            backend_objects = (
                [value]
                if value.type == "object"
                else [child for child in value.children if child.type == "object"]
            )
            for backend_object in backend_objects:
                for backend_name, config in _pairs(backend_object):
                    if config.type != "object":
                        continue
                    for config_name, config_value in _pairs(config):
                        if config_name == "key" and config_value.type == "string":
                            yield f"{backend_name}:{_json_string(config_value)}"


def _pairs(obj: Node) -> Iterator[tuple[str, Node]]:
    """``(key, value node)`` for each pair of a JSON object, in source order."""
    for pair in obj.children:
        if pair.type != "pair":
            continue
        key = pair.child_by_field_name("key")
        value = pair.child_by_field_name("value")
        if key is None or value is None:
            continue
        yield _json_string(key), value


def _json_string(node: Node) -> str:
    try:
        decoded = json.loads(_text(node))
    except ValueError:
        return _unquote(_text(node))
    return decoded if isinstance(decoded, str) else _text(node)


# --- the expression model, read off the AST ---------------------------------------
#
# The environment-contract pass resolves across files, which the extractor never
# sees; so what it hands the builder is data (`hcl_eval`'s model), built here from
# the grammar - the one place that knows the grammar's shapes. `iter_reference_chains`
# above is untouched: its callers want chains that stop at an index, and the instance
# key this model keeps would change every REFERENCES edge they emit.

_HCL_PARSER: Parser | None = None


def parse_expression(source: str) -> Expr:
    """``source`` read as one HCL expression - the JSON twin's trick, used by tests."""
    global _HCL_PARSER
    if _HCL_PARSER is None:
        _HCL_PARSER = Parser(Language(tree_sitter_hcl.language()))
    root = _HCL_PARSER.parse(f"_ = {source}\n".encode()).root_node
    body = next((c for c in root.children if c.type == "body"), None)
    attribute = next((c for c in body.children if c.type == "attribute"), None) if body else None
    value = attribute_parts(attribute)[1] if attribute is not None else None
    return expression_of(value) if value is not None else Opaque(source)


def expression_of(node: Node) -> Expr:
    """The model of an ``expression`` node (or of a bare operand inside an operation)."""
    if node.type == "expression":
        children = [c for c in node.children if c.type != "comment"]
        if len(children) == 3 and children[0].type == "(" and children[2].type == ")":
            return expression_of(children[1])
        return _sequence(children, node)
    return _sequence([node], node)


def _sequence(children: Sequence[Node], whole: Node) -> Expr:
    """A head node and the postfix ``get_attr`` / ``index`` / ``splat`` nodes after it."""
    if not children:
        return Opaque(_text(whole))
    head, postfix = children[0], list(children[1:])
    if head.type == "variable_expr":
        return _traversal(head, postfix, whole)
    if head.type == "function_call":
        name_node = next((c for c in head.children if c.type == "identifier"), None)
        arguments = next((c for c in head.children if c.type == "function_arguments"), None)
        args = tuple(
            expression_of(c)
            for c in (arguments.children if arguments else ())
            if c.type == "expression"
        )
        return Call(_text(name_node), args, _text(whole))
    if postfix:
        return Opaque(_text(whole))
    if head.type == "literal_value":
        return _literal(head)
    if head.type == "template_expr":
        return _template(head)
    if head.type == "collection_value":
        return _collection(head)
    if head.type == "for_expr":
        return _for(head)
    if head.type == "conditional":
        parts = [c for c in head.children if c.type == "expression"]
        if len(parts) == 3:
            return Cond(
                expression_of(parts[0]),
                expression_of(parts[1]),
                expression_of(parts[2]),
                _text(parts[0]).strip(),
            )
    return Opaque(_text(whole))


def _traversal(head: Node, postfix: Sequence[Node], whole: Node) -> Expr:
    root = _text(head)
    segments = [root]
    needed = NAMESPACE_ROOTS.get(root, 2)
    address_open = root not in NON_REFERENCE_ROOTS
    instance: Expr | None = None
    for node in postfix:
        if node.type == "get_attr":
            identifier = next((c for c in node.children if c.type == "identifier"), None)
            if identifier is None:
                break
            segments.append(_text(identifier))
            continue
        if node.type == "index":
            inner = node.children[0] if node.children else None
            index: Expr
            if inner is not None and inner.type == "legacy_index":
                index = Lit(_text(inner).lstrip("."), kind="number")
            else:
                expression = next(
                    (c for c in (inner.children if inner else ()) if c.type == "expression"), None
                )
                index = expression_of(expression) if expression is not None else Opaque(_text(node))
            # Only the index written straight after the address selects an instance.
            if address_open and len(segments) == needed and instance is None:
                instance = index
            continue
        break  # a splat: the attribute path after it is per-element, not read
    address: str | None = None
    if address_open and len(segments) >= needed:
        address = ".".join(segments[:needed])
    return Ref(_text(whole).strip(), tuple(segments), address, instance)


def _literal(node: Node) -> Expr:
    inner = node.children[0] if node.children else None
    if inner is None:
        return Opaque(_text(node))
    if inner.type == "string_lit":
        return Lit("".join(_text(c) for c in inner.children if c.type == "template_literal"))
    if inner.type == "numeric_lit":
        return Lit(_text(inner), kind="number")
    if inner.type == "bool_lit":
        return Lit(_text(inner), kind="bool")
    if inner.type == "null_lit":
        return Lit("", kind="null")
    return Opaque(_text(node))


def _template(node: Node) -> Expr:
    quoted = node.children[0] if node.children else None
    if quoted is None or quoted.type != "quoted_template":
        return Opaque(_text(node))  # a heredoc is a body, not a name
    parts: list[Expr] = []
    for child in quoted.children:
        if child.type in ("quoted_template_start", "quoted_template_end"):
            continue
        if child.type == "template_literal":
            parts.append(Lit(_text(child)))
        elif child.type == "template_interpolation":
            expression = next((c for c in child.children if c.type == "expression"), None)
            if expression is None:
                return Opaque(_text(node))
            parts.append(expression_of(expression))
        else:
            return Opaque(_text(node))  # a %{ } directive is control flow
    if all(isinstance(part, Lit) for part in parts):
        return Lit("".join(cast(Lit, part).value for part in parts))
    return Template(tuple(parts), _text(node))


def _collection(node: Node) -> Expr:
    inner = node.children[0] if node.children else None
    if inner is None:
        return Opaque(_text(node))
    if inner.type == "tuple":
        return ListExpr(
            tuple(expression_of(c) for c in inner.children if c.type == "expression"),
            _text(node),
        )
    if inner.type == "object":
        entries: list[tuple[Expr, Expr, int]] = []
        for elem in inner.children:
            if elem.type != "object_elem":
                continue
            expressions = [c for c in elem.children if c.type == "expression"]
            if len(expressions) < 2:
                continue
            entries.append(
                (
                    _object_key(expressions[0]),
                    expression_of(expressions[-1]),
                    elem.start_point[0] + 1,
                )
            )
        return MapExpr(tuple(entries), _text(node))
    return Opaque(_text(node))


def _object_key(expression: Node) -> Expr:
    """A bare identifier key is the key's NAME (``A = 1`` is ``"A"``); anything else is
    an expression - ``(var.k)`` and ``"${...}"`` are evaluated, as Terraform does."""
    children = [c for c in expression.children if c.type != "comment"]
    if len(children) == 1 and children[0].type == "variable_expr":
        return Lit(_text(children[0]))
    return expression_of(expression)


def _for(node: Node) -> Expr:
    inner = node.children[0] if node.children else None
    if inner is None or inner.type not in ("for_object_expr", "for_tuple_expr"):
        return Opaque(_text(node))
    intro = next((c for c in inner.children if c.type == "for_intro"), None)
    if intro is None:
        return Opaque(_text(node))
    names = [_text(c) for c in intro.children if c.type == "identifier"]
    collection = next((c for c in intro.children if c.type == "expression"), None)
    body = [c for c in inner.children if c.type == "expression"]
    if collection is None or not names or not body:
        return Opaque(_text(node))
    is_object = inner.type == "for_object_expr"
    if is_object and len(body) < 2:
        return Opaque(_text(node))
    key_var, value_var = (names[0], names[1]) if len(names) >= 2 else (None, names[0])
    return ForExpr(
        key_var=key_var,
        value_var=value_var,
        collection=expression_of(collection),
        key=expression_of(body[0]) if is_object else None,
        value=expression_of(body[1] if is_object else body[0]),
        is_object=is_object,
        text=_text(node),
    )


# --- environment bindings, read per file -----------------------------------------
#
# What a workload receives, recorded as written - the key text or template, the value
# literal or index-aware reference - for the builder to follow across files
# (`ingestion/env_contracts.py`). The forms, by resource type, are the brief's table.

#: Kubernetes resources whose containers receive an environment. The provider spells
#: the DaemonSet two ways across its versions; both are read.
KUBERNETES_WORKLOAD_TYPES = frozenset(
    {
        "kubernetes_deployment",
        "kubernetes_deployment_v1",
        "kubernetes_stateful_set",
        "kubernetes_stateful_set_v1",
        "kubernetes_daemonset",
        "kubernetes_daemon_set_v1",
        "kubernetes_job",
        "kubernetes_job_v1",
        "kubernetes_cron_job",
        "kubernetes_cron_job_v1",
        "kubernetes_pod",
        "kubernetes_pod_v1",
    }
)
#: The attributes of a Secret / ConfigMap whose entries a workload can read.
DATA_ATTRIBUTES = ("data", "binary_data", "string_data")
HELM_RELEASE_TYPE = "helm_release"
ECS_TASK_DEFINITION_TYPE = "aws_ecs_task_definition"
LAMBDA_FUNCTION_TYPE = "aws_lambda_function"
#: Blocks that hold a container, and the ``value_from`` sources a container env names.
CONTAINER_BLOCK_TYPES = frozenset({"container", "init_container"})
_KEY_REF_SOURCES = {"secret_key_ref": "secret", "config_map_key_ref": "config_map"}
_FIELD_SOURCES = {"field_ref": "field_path", "resource_field_ref": "resource"}
_ENV_FROM_SOURCES = {"secret_ref": "secret", "config_map_ref": "config_map"}


def _line(node: Node) -> int:
    return node.start_point[0] + 1


def _attributes(body: Node | None) -> dict[str, Node]:
    """``name -> attribute node`` for the attributes directly in ``body``."""
    out: dict[str, Node] = {}
    for child in body.children if body is not None else ():
        if child.type == "attribute":
            name, value = attribute_parts(child)
            if name and value is not None:
                out.setdefault(name, child)
    return out


def _value(attribute: Node | None) -> Expr | None:
    if attribute is None:
        return None
    _, value = attribute_parts(attribute)
    return expression_of(value) if value is not None else None


def _nested_blocks(body: Node | None) -> Iterator[tuple[str, list[str], Node | None, Node]]:
    """``(type, labels, body, block)`` for the blocks directly in ``body``, skipping a
    top-level-type block recovery mis-nested (TD9)."""
    for child in body.children if body is not None else ():
        if child.type != "block":
            continue
        block_type, labels = block_header(child)
        if block_type in TOP_LEVEL_BLOCK_TYPES:
            continue
        yield block_type, labels, block_body(child), child


def _literal_attribute(body: Node | None, name: str) -> str | None:
    found = _value(_attributes(body).get(name))
    return found.value if isinstance(found, Lit) and found.kind != "null" else None


def _opaque(
    workload: str,
    node: Node,
    expr: Expr | None,
    *,
    container: str | None = None,
    denied: bool = False,
) -> EnvBinding:
    """A form not read: one row carrying its expression's SHAPE (``hcl_eval.shape_of``),
    never an object's values, bounded like a signature."""
    return EnvBinding(
        workload=workload,
        kind="opaque",
        line=_line(node),
        container=container,
        denied=denied,
        expression=_collapse(shape_of(expr)),
    )


def env_bindings_of(resource_type: str, address: str, body: Node | None) -> list[EnvBinding]:
    """The environment bindings one resource block writes, by its type."""
    if body is None:
        return []
    if resource_type in KUBERNETES_WORKLOAD_TYPES:
        return [
            b
            for container, name in _containers(body)
            for b in _container_env(address, container, name)
        ]
    if resource_type in DATA_SOURCE_TYPES:
        return _data_entries(address, body, denied=DATA_SOURCE_TYPES[resource_type] == "secret")
    if resource_type == HELM_RELEASE_TYPE:
        return _helm_values(address, body)
    if resource_type == ECS_TASK_DEFINITION_TYPE:
        return _ecs_containers(address, body)
    if resource_type == LAMBDA_FUNCTION_TYPE:
        return _lambda_environment(address, body)
    return []


def _containers(body: Node) -> Iterator[tuple[Node, str | None]]:
    """Every container body under a workload, at whatever depth its spec nests it
    (a CronJob's is four blocks down), with its literal name."""
    for block_type, labels, nested, _ in _nested_blocks(body):
        if nested is None:
            continue
        if block_type in CONTAINER_BLOCK_TYPES:
            yield nested, _literal_attribute(nested, "name")
        elif block_type == "dynamic" and labels and labels[0] in CONTAINER_BLOCK_TYPES:
            for content_type, _, content, _ in _nested_blocks(nested):
                if content_type == "content" and content is not None:
                    yield content, _literal_attribute(content, "name")
        else:
            yield from _containers(nested)


def _container_env(workload: str, body: Node, container: str | None) -> list[EnvBinding]:
    out: list[EnvBinding] = []
    for block_type, labels, nested, block in _nested_blocks(body):
        if block_type == "env":
            out.extend(_env_block(workload, container, nested, block))
        elif block_type == "env_from":
            out.extend(_env_from_block(workload, container, nested, block))
        elif block_type == "dynamic" and labels and labels[0] in ("env", "env_from"):
            attributes = _attributes(nested)
            for_each = attributes.get("for_each")
            content = next((c for t, _, c, _ in _nested_blocks(nested) if t == "content"), None)
            for_each_expr = _value(for_each)
            if labels[0] == "env_from" or content is None:
                out.append(_opaque(workload, block, for_each_expr, container=container))
                continue
            iterator = _value(attributes.get("iterator"))
            content_attributes = _attributes(content)
            out.append(
                EnvBinding(
                    workload=workload,
                    kind="dynamic",
                    line=_line(block),
                    container=container,
                    key=_value(content_attributes.get("name")),
                    value=_value(content_attributes.get("value")),
                    for_each=for_each_expr,
                    iterator=(
                        ".".join(iterator.segments) if isinstance(iterator, Ref) else labels[0]
                    ),
                    expression=_collapse(shape_of(for_each_expr)),
                )
            )
    return out


def _env_block(
    workload: str, container: str | None, body: Node | None, block: Node
) -> list[EnvBinding]:
    attributes = _attributes(body)
    key = _value(attributes.get("name"))
    if key is None:  # before the sources, so a nameless
        return []  # `*_key_ref` / `field_ref` env no longer yields a row naming nothing
    for source_type, _, source, _ in (
        (t, labels, s, b)
        for value_from_type, _, value_from, _ in _nested_blocks(body)
        if value_from_type == "value_from"
        for t, labels, s, b in _nested_blocks(value_from)
    ):
        if source_type in _KEY_REF_SOURCES:
            source_attributes = _attributes(source)
            return [
                EnvBinding(
                    workload=workload,
                    kind="env",
                    line=_line(block),
                    container=container,
                    key=key,
                    value=_value(source_attributes.get("name")),
                    source_type=_KEY_REF_SOURCES[source_type],
                    source_key=_literal_attribute(source, "key"),
                )
            ]
        if source_type in _FIELD_SOURCES:
            return [
                EnvBinding(
                    workload=workload,
                    kind="field",
                    line=_line(block),
                    container=container,
                    key=key,
                    source_key=_literal_attribute(source, _FIELD_SOURCES[source_type]),
                )
            ]
    if any(t == "value_from" for t, _, _, _ in _nested_blocks(body)):
        # Fix round 1: a nameless env (now refused above, whatever its source), or a
        # `value_from` with no source this reader knows (`value_from {}`), names
        # nothing and says nothing - no row.
        return []
    return [
        EnvBinding(
            workload=workload,
            kind="env",
            line=_line(block),
            container=container,
            key=key,
            value=_value(attributes.get("value")),
        )
    ]


def _env_from_block(
    workload: str, container: str | None, body: Node | None, block: Node
) -> list[EnvBinding]:
    prefix = _literal_attribute(body, "prefix")
    out: list[EnvBinding] = []
    for source_type, _, source, _ in _nested_blocks(body):
        if source_type not in _ENV_FROM_SOURCES:
            continue
        out.append(
            EnvBinding(
                workload=workload,
                kind="env_from",
                line=_line(block),
                container=container,
                value=_value(_attributes(source).get("name")),
                source_type=_ENV_FROM_SOURCES[source_type],
                prefix=prefix,
            )
        )
    return out


def _data_entries(workload: str, body: Node, *, denied: bool) -> list[EnvBinding]:
    out: list[EnvBinding] = []
    attributes = _attributes(body)
    for name in DATA_ATTRIBUTES:
        attribute = attributes.get(name)
        value = _value(attribute)
        if attribute is None or value is None:
            continue
        if not isinstance(value, MapExpr):
            out.append(_opaque(workload, attribute, value, denied=denied))
            continue
        for key, entry, line in value.entries:
            out.append(
                EnvBinding(
                    workload=workload, kind="data", line=line, key=key, value=entry, denied=denied
                )
            )
    return out


def _helm_values(workload: str, body: Node) -> list[EnvBinding]:
    out: list[EnvBinding] = []
    for block_type, labels, nested, block in _nested_blocks(body):
        if block_type in ("set", "set_sensitive"):
            attributes = _attributes(nested)
            out.append(
                EnvBinding(
                    workload=workload,
                    kind="set",
                    line=_line(block),
                    key=_value(attributes.get("name")),
                    value=_value(attributes.get("value")),
                    denied=block_type == "set_sensitive",
                )
            )
        elif block_type == "dynamic" and labels and labels[0] in ("set", "set_sensitive"):
            for_each = _attributes(nested).get("for_each")
            out.append(
                _opaque(workload, block, _value(for_each), denied=labels[0] == "set_sensitive")
            )
    values = _attributes(body).get("values")
    if values is not None:
        out.append(_opaque(workload, values, _value(values)))
    return out


def _map_entry(expr: Expr | None, name: str) -> tuple[Expr | None, int]:
    """The value and line of the ``MapExpr`` entry literally keyed ``name``."""
    if isinstance(expr, MapExpr):
        for key, value, line in expr.entries:
            if isinstance(key, Lit) and key.value == name:
                return value, line
    return None, 0


def _ecs_containers(workload: str, body: Node) -> list[EnvBinding]:
    """``container_definitions = jsonencode([{ name, environment, secrets }])``, read off
    the HCL object inside ``jsonencode``; any other shape (a string, ``file()``,
    ``templatefile()``) is one opaque row - its content is not HCL to read."""
    attribute = _attributes(body).get("container_definitions")
    value = _value(attribute)
    if attribute is None or value is None:
        return []
    definitions = (
        value.args[0]
        if isinstance(value, Call) and value.name == "jsonencode" and value.args
        else None
    )
    if not isinstance(definitions, ListExpr):
        return [_opaque(workload, attribute, value)]
    out: list[EnvBinding] = []
    for definition in definitions.items:
        name_expr, _ = _map_entry(definition, "name")
        container = name_expr.value if isinstance(name_expr, Lit) else None
        for section, value_key, denied in (
            ("environment", "value", False),
            ("secrets", "valueFrom", True),
        ):
            entries, _ = _map_entry(definition, section)
            if not isinstance(entries, ListExpr):
                continue
            for entry in entries.items:
                key, line = _map_entry(entry, "name")
                entry_value, _ = _map_entry(entry, value_key)
                out.append(
                    EnvBinding(
                        workload=workload,
                        kind="env",
                        line=line or _line(attribute),
                        container=container,
                        key=key,
                        value=entry_value,
                        denied=denied,
                        locator=denied,
                    )
                )
    return out


def _lambda_environment(workload: str, body: Node) -> list[EnvBinding]:
    out: list[EnvBinding] = []
    for block_type, _, nested, _ in _nested_blocks(body):
        if block_type != "environment":
            continue
        attribute = _attributes(nested).get("variables")
        variables = _value(attribute)
        if attribute is None or variables is None:
            continue
        if not isinstance(variables, MapExpr):
            out.append(_opaque(workload, attribute, variables))
            continue
        for key, value, line in variables.entries:
            out.append(EnvBinding(workload=workload, kind="env", line=line, key=key, value=value))
    return out


# --- the list-aware identity reader -------------------------------------------------
#
# Before U7 an identity was one literal per attribute (`name`, or `metadata.name` in
# the first nested block). The hostnames an Ingress, a listener rule or a CloudFront
# distribution owns are lists and repeated blocks, so a path names them instead:
#
#   segments are joined by `.`; a segment is an attribute, a nested block type, or an
#   object key inside an attribute's value (`manifest.spec.rules`), whichever the
#   level holds; a segment ending in `[]` means EVERY block of that type / EVERY
#   element of that list, and one without it means the first block (the
#   `metadata.name` precedent) or the value itself. So `aliases[]` is a list
#   attribute, `spec[].rule[].host` a repeated block's attribute and
#   `condition[].host_header[].values[]` a nested block's list attribute.
#
# Each path yields zero or more string literals, deduped, in source order. A member
# that is not a literal (a template, a reference, a call) contributes nothing - a
# partial list is still a list of the literals it holds, and the overlay,
# not this reader, is what values the rest. A wildcard (`*`, `*.example.com`) is not
# a host a caller's URL can equal, so it is no identity either.


def identity_literals(body: Node | None, path: str) -> list[str]:
    """The string literals at ``path`` under an HCL block ``body`` (syntax above)."""
    current: list[Node | Expr] = [body] if body is not None else []
    for segment in path.split("."):
        name, every = _path_segment(segment)
        current = [found for item in current for found in _hcl_step(item, name, every)]
    return _identity_strings([cast(Lit, item).value for item in current if _is_string(item)])


def _path_segment(segment: str) -> tuple[str, bool]:
    return (segment[:-2], True) if segment.endswith("[]") else (segment, False)


def _is_string(item: object) -> bool:
    return isinstance(item, Lit) and item.kind == "string"


def _identity_strings(values: Iterator[str] | Sequence[str]) -> list[str]:
    """Deduped case-insensitively - a DNS name has no case - keeping the first spelling."""
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value and "*" not in value and value.lower() not in seen:
            seen.add(value.lower())
            out.append(value)
    return out


def _hcl_step(item: Node | Expr, name: str, every: bool) -> list[Node | Expr]:
    """One path segment from a block body (attribute or nested blocks) or a value."""
    if isinstance(item, Node):
        attribute = _attributes(item).get(name)
        if attribute is not None:
            value = _value(attribute)
            return [] if value is None else _elements(value, every)
        bodies = [nested for kind, _, nested, _ in _nested_blocks(item) if kind == name]
        found: list[Node | Expr] = [nested for nested in bodies if nested is not None]
        return found if every else found[:1]
    if isinstance(item, MapExpr):
        for key, value, _ in item.entries:
            if isinstance(key, Lit) and key.value == name:
                return _elements(value, every)
    return []


def _elements(value: Expr, every: bool) -> list[Node | Expr]:
    """``[]`` over a value: a list's elements; a lone object is its own one element."""
    if not every:
        return [value]
    if isinstance(value, ListExpr):
        return list(value.items)
    return [value] if isinstance(value, MapExpr) else []


def _json_identity_literals(value: Node, path: str) -> list[str]:
    """``identity_literals`` over the JSON syntax (TD20): a block is an object or an
    array of objects, a list an array; a string holding ``${`` is a template."""
    current = [value]
    for segment in path.split("."):
        name, every = _path_segment(segment)
        stepped: list[Node] = []
        for item in current:
            if item.type != "object":
                continue
            for key, child in _pairs(item):
                if key == name:
                    stepped.extend(_json_elements(child, every))
                    break
        current = stepped
    strings = [_json_string(item) for item in current if item.type == "string"]
    return _identity_strings([text for text in strings if "${" not in text])


def _json_elements(value: Node, every: bool) -> list[Node]:
    if value.type != "array":
        return [value] if (not every or value.type == "object") else []
    members = [child for child in value.children if child.type not in ("[", "]", ",", "comment")]
    if every:
        return members
    # A JSON block written as an array: the first object, the `metadata.name` rule.
    return [member for member in members if member.type == "object"][:1]


def declared_hosts(resource_type: str, read: Callable[[str], list[str]]) -> list[str]:
    """The hostnames ``resource_type`` declares, read through ``read`` (either syntax)."""
    hosts: list[str] = []
    seen: set[str] = set()
    for variant in HOSTNAME_RESOURCE_PATHS.get(resource_type, ()):
        if variant.guard is not None and not any(v in variant.allowed for v in read(variant.guard)):
            continue
        for path in variant.paths:
            for host in read(path):
                # A fully qualified name may carry the root's dot; a URL host never does.
                host = host.rstrip(".")
                if variant.qualified_only and "." not in host:
                    continue
                # An underscore label (`_acme-challenge`, an ACM or DKIM validation
                # CNAME) names a record for a verifier, never an HTTP host.
                if not host or host.startswith("_") or host.lower() in seen:
                    continue
                seen.add(host.lower())
                hosts.append(host)
    return hosts


def _declare(declaration: _Declaration, kind: str, names: Sequence[str]) -> None:
    """Append ``names`` to ``declares[kind]``, deduped, keeping what is already there."""
    if not names:
        return
    declared = declaration.declares.setdefault(kind, [])
    seen = {name.lower() for name in declared}
    for name in names:
        if name.lower() not in seen:
            seen.add(name.lower())
            declared.append(name)


def owned_identities(components: Sequence[Component], kind: str) -> list[str]:
    """The space's ``gateways`` / ``hostnames``: every name its components declare
    as ``kind``, less those it provisions; sorted, deduped case-insensitively.

    R41, the half of TD26 the space can decide alone. A hostname equal
    (case-insensitively) to a service name this same space provisions
    (``declares["service"]``) is that service's name - an Ingress or a mesh host
    written as the Service it fronts - and a code space IS that service (TD27), so
    offering it here would capture the service's calls. Dropped from ``gateways``
    with a debug log; the resource keeps it in its own ``declares``, because what a
    block declares is a fact about the block and ownership is the space's decision.
    The other half - a name a code *sibling* declares - is only knowable in the
    scope, so ``_link_spaces`` decides it. Deterministic and order-independent: it
    reads nothing but this space's own components.
    """
    provisioners: dict[str, str] = {}
    for component in components:
        for name in (component.declares or {}).get("service", []):
            provisioners.setdefault(name.lower(), component.qualified_name)
    owned: set[str] = set()
    for component in components:
        for host in (component.declares or {}).get(kind, []):
            provisioner = provisioners.get(host.lower())
            if provisioner is None:
                owned.add(host)
            else:
                logger.debug(
                    "%s %r of %s dropped: %s provisions that service name",
                    kind,
                    host,
                    component.qualified_name,
                    provisioner,
                )
    out: list[str] = []
    seen: set[str] = set()
    for host in sorted(owned):
        if host.lower() not in seen:
            seen.add(host.lower())
            out.append(host)
    return out
