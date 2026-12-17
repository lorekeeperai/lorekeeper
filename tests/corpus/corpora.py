"""Corpus registry for the real-corpus harness.

One entry per real repository the harness can run against. Each entry pins a
commit SHA so measurements are reproducible, and carries the *complete* exclude
set rather than a delta - see ``CLI_DEFAULT_EXCLUDES`` below for why that matters.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

from lorekeeper.ingestion.service_identity import space_id_for

# The CLI's default exclude set (`cli.DEFAULT_EXCLUDES`). `--exclude`
# is ADDED to those defaults instead of replacing them, so a CLI caller no longer
# silently re-admits node_modules by passing one extra pattern. The harness bypasses
# the CLI and passes `Corpus.exclude` straight to the builder, so each corpus's set
# is still the complete one - which is why these eight are restated here.
CLI_DEFAULT_EXCLUDES: Tuple[str, ...] = (
    "node_modules",
    "venv",
    ".git",
    "dist",
    "build",
    "target",
    ".next",
    ".terraform",
)


@dataclass(frozen=True)
class Member:
    """A space of the estate that is a repository of its own, not a subtree of the corpus.

    The train-ticket monorepo holds 47 ``ts-*`` directories and no infrastructure;
    ``ts-infra`` is the 48th member. It was rendered under ``terraform/`` in
    this repo first and resolved against this repo's root until it existed as a
    repository; it is one now, so a member is pinned like the corpus and checked
    out beside it in the cache (``ensure_member_checkout``), under the directory name
    the connector derives from its URL. It joins ``spaces_for`` like any directory and
    the multirepo layout as a bare repo of its own, so every harness sees one estate of
    48 rather than a corpus of 47 plus a special case.

    A member carries its own ``branch``. The estate is on ``master`` because that is
    upstream's default; ``ts-infra`` is on ``main`` because that is its own. A space is
    one repository at one branch, so the member's space is ``ts-infra@main`` - not
    ``@master`` by analogy, which would name a branch the repository does not have.
    """

    name: str
    clone_url: str
    branch: str
    pinned_sha: str
    languages: tuple[str, ...] = field(default_factory=tuple)
    notes: str = ""

    @property
    def space_id(self) -> str:
        return space_id_for(self.name, self.branch)


@dataclass(frozen=True)
class Corpus:
    """A pinned real repository the harness measures against, or an estate of members only.

    A corpus with a root repository (train-ticket) has ``branch`` and ``pinned_sha`` set
    and ``clone_url`` names that repository. A corpus with none (Mojaloop) has both
    ``None``: ``clone_url`` then names the organisation the members belong to, and every
    space is a member. Setting only one of the two is a half-pinned root and is rejected.
    """

    name: str
    # The root repository, or the organisation when the corpus has no root.
    clone_url: str
    # The root's branch and pin; both None when the estate is members only.
    branch: str | None
    pinned_sha: str | None
    # Complete exclude set passed to `ingest --exclude` (see CLI_DEFAULT_EXCLUDES).
    exclude: Tuple[str, ...]
    # Glob matching top-level directories that each become their own space.
    # None means the whole repo is a single space.
    space_dir_glob: Optional[str] = None
    notes: str = ""
    # Languages actually present in first-party code, for coverage honesty.
    languages: Tuple[str, ...] = field(default_factory=tuple)
    # Estate members outside the checkout (see Member).
    members: tuple[Member, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if (self.branch is None) != (self.pinned_sha is None):
            raise ValueError(
                f"corpus {self.name!r}: branch and pinned_sha must both be set (a root "
                "repository) or both be None (an estate of members only), not one of each"
            )

    @property
    def root_branch(self) -> str:
        """The root's branch, for a caller that needs the root; an estate without one raises."""
        if self.branch is None:
            raise ValueError(
                f"corpus {self.name!r} has no root repository; it is an estate of members only"
            )
        return self.branch

    @property
    def root_sha(self) -> str:
        """The root's pin, for a caller that needs the root; an estate without one raises."""
        if self.pinned_sha is None:
            raise ValueError(
                f"corpus {self.name!r} has no root repository; it is an estate of members only"
            )
        return self.pinned_sha


#: Where the ts-infra member is cloned from, read at import time like
#: ``LOREKEEPER_CORPUS_DIR``. Unset, the member carries an inert placeholder URL that is
#: never cloned: the tests that need its checkout skip instead.
TS_INFRA_URL_ENV = "LOREKEEPER_TS_INFRA_URL"
TS_INFRA_URL = os.environ.get(TS_INFRA_URL_ENV) or "https://github.com/example/ts-infra.git"

TRAIN_TICKET = Corpus(
    name="train-ticket",
    clone_url="https://github.com/FudanSELab/train-ticket.git",
    # Default branch is master, not main - the CLI's --branch default is 'main',
    # so this must be passed explicitly or prepare() fails to find the ref.
    branch="master",
    pinned_sha="313886e99befb94be6cd45f085c98e0019f59829",
    # Nothing beyond the CLI defaults - see test_excludes_only_node_modules for why
    # adding to them here biases the measurement rather than cleaning it up.
    exclude=CLI_DEFAULT_EXCLUDES,
    space_dir_glob="ts-*",
    languages=("java", "python", "javascript", "terraform"),
    notes=(
        "41 deployed microservices in a 47-directory monorepo. Java/Spring "
        "dominant. Inter-service calls are RestTemplate with URLs built from "
        "injected config values - there are ZERO @FeignClient in this corpus. "
        "Contains no Kotlin and no PHP, so it cannot validate those two of the "
        "four languages. The monorepo holds no Terraform; the "
        "infra member below is the deployment topology it does hold (Kubernetes "
        "manifests, Helm charts, deploy scripts) rendered as Terraform."
    ),
    members=(
        Member(
            name="ts-infra",
            clone_url=TS_INFRA_URL,
            branch="main",
            pinned_sha="844386c3cbca78346136c0ea9673da0748bc9e27",
            languages=("terraform",),
            notes=(
                "make deploy DeployArgs=\"--all\" @ 313886e9 as one Terraform root: 46 "
                "literal service Deployment+Service pairs, 27 for_each MySQL releases, "
                "two RabbitMQ queues as topic nodes, observability as local modules. "
                "Differs from the terraform/ rendering it was generated from (tracked in the "
                "Lorekeeper repo until 2026-10-08) by one variable (mysql_replication_password), "
                "no credential defaults and a partial backend config: 198 components, not 197."
            ),
        ),
    ),
)


# The Mojaloop estate, one row per repository in the table's order:
# (name, default branch, HEAD of that branch on 2026-10-23, language, notes).
_MOJALOOP_ROWS: tuple[tuple[str, str, str, str, str], ...] = (
    # Step 1: Base Libraries
    (
        "api-snippets", "main", "0ced19c677a30bcf5c4aefff0b9617b75963466b", "typescript",
        (
            "Step 1: Base Libraries. https://mojaloop.github.io/api-snippets/. Topics: "
            "core-spec, ml-automated-releases, mojaloop."
        ),
    ),
    (
        "ml-number", "master", "5c70844ef2ba6c34a66e55333722e50bd2c1b03a", "javascript",
        (
            "Step 1: Base Libraries. Mojaloop Number Library implementation that handles decimal "
            "processing of amounts/numbers. Topics: ml-core-library, mojaloop."
        ),
    ),
    (
        "central-services-logger", "master",
        "ead79865d29b1789beb20f4edb5e5f880b0a2681", "javascript",
        (
            "Step 1: Base Libraries. Common shared Logging lib for Mojaloop components. Topics: "
            "ml-core-library, mojaloop."
        ),
    ),
    (
        "central-services-metrics", "master",
        "5bbb8f2874f50fffffd3967f3765d481cf13267a", "typescript",
        "Step 1: Base Libraries. central-services-metrics. Topics: ml-core-library, mojaloop.",
    ),
    (
        "central-services-error-handling", "master",
        "3aa823ea8df57dffc070e26b1b660060f0f9c50c", "javascript",
        "Step 1: Base Libraries. Hapi error handling module. Topics: ml-core-library, mojaloop.",
    ),
    (
        "ml-testing-toolkit-shared-lib", "main",
        "3ecd76d3ac9599fde638eae65a656209ace77fd0", "javascript",
        (
            "Step 1: Base Libraries. RELEASE: Library for shared code between Mojaloop "
            "testing-toolkit backend and frontend. Topics: ml-core-library, ml-test-library, "
            "mojaloop."
        ),
    ),
    # Step 2: First-level Dependencies
    (
        "object-store-lib", "main", "aa98ec7eacfda0a2653cf408a96ad539e0a67dc0", "javascript",
        (
            "Step 2: First-level Dependencies. Common object persistence store library to manage "
            "larger messages (in the order of MBs). Topics: ml-core-library, mojaloop."
        ),
    ),
    (
        "central-services-stream", "main", "c34bfbb38a864afbfbcacbabad61fe6884bc2f55", "javascript",
        "Step 2: First-level Dependencies. Topics: ml-core-library, mojaloop.",
    ),
    (
        "central-services-health", "master",
        "4c36aa41b3fbcc03ee40878e8d454c7002e7e704", "typescript",
        (
            "Step 2: First-level Dependencies. Shared server config for making configurable "
            "health check handlers for Hapi and standalone health checks. Topics: "
            "ml-core-library, mojaloop."
        ),
    ),
    (
        "inter-scheme-proxy-cache-lib", "main",
        "5c9ead23f2a349f88fc851ee85106cd61fd4b0f1", "typescript",
        (
            "Step 2: First-level Dependencies. A common component that provides proxy caching "
            "mapping. It helps reliably integrate proxy functionality throughout the all "
            "involved services. Topics: ml-core-library."
        ),
    ),
    # Step 3: Second-level Dependencies
    (
        "event-sdk", "main", "2710456e0c32721a54472c2180b64befcc320b9b", "typescript",
        (
            "Step 3: Second-level Dependencies. Event SDK for Client & Server implementations. "
            "Topics: ml-core-library."
        ),
    ),
    # Step 4: Circular Dependency Group
    (
        "ml-schema-transformer-lib", "main",
        "5b9f3f4c39dc33b4158bed8fa171170acab4575a", "typescript",
        (
            "Step 4: Circular Dependency Group. Common code and schemas used in ML services to "
            "transform between schemas. Topics: ml-core-library, ml-tool-library."
        ),
    ),
    (
        "sdk-standard-components", "master",
        "d6fd55f9d0f0679c03d04dadec5ddf8d7fe8e923", "javascript",
        (
            "Step 4: Circular Dependency Group. A set of components that encode standard "
            "practices for interacting with Mojaloop API compliant systems. Topics: "
            "ml-core-library, ml-tool-library, mojaloop."
        ),
    ),
    (
        "central-services-shared", "main", "c39a7d9fc1f24b2d212954efccf63e47eceaf6c7", "javascript",
        (
            "Step 4: Circular Dependency Group. Shared code for central services. Topics: "
            "ml-core-library, mojaloop."
        ),
    ),
    # Step 5: Database Layer
    (
        "database-lib", "main", "b3fed446c8daebb2fb461eb8a277106eb142eb7d", "javascript",
        (
            "Step 5: Database Layer. Shared database code for central services (previously "
            "@mojaloop/central-services-database). Topics: ml-core-library, mojaloop."
        ),
    ),
    # Step 6: Platform Libraries
    (
        "logging-bc", "main", "91831a975ffd00d997deec9628ffff9fb9467c3d", "typescript",
        (
            "Step 6: Platform Libraries. **EXPERIMENTAL** vNext Logging Bounded Context Mono "
            "Repository. Topics: vnext."
        ),
    ),
    (
        "platform-shared-lib", "main", "a73c7c53a1454dd440385672e5c5b0f8b4d4a86c", "typescript",
        (
            "Step 6: Platform Libraries. **EXPERIMENTAL** vNext Platform Shared Library Mono "
            "Repository. Topics: vnext."
        ),
    ),
    # Step 7: Core Services
    (
        "central-ledger", "main", "4286e64e9afada6ef9fc06dd099c3002a4dca8c2", "javascript",
        (
            "Step 7: Core Services. Central Ledger hosted by a scheme to record and settle "
            "transfers. Topics: ml-automated-releases, ml-core-service, ml-l1-secured, mojaloop."
        ),
    ),
    (
        "central-settlement", "main", "11ee57f3043f2f6c94d28a6829a3efa3a6529bfa", "javascript",
        (
            "Step 7: Core Services. Service to expose the Mojaloop Settlements API. Topics: "
            "ml-core-service, ml-l1-secured, mojaloop."
        ),
    ),
    # Step 8: API Services
    (
        "account-lookup-service", "main", "503f06ee95d2fe5b8756211cae0ac7261cbb568e", "javascript",
        (
            "Step 8: API Services. ALS - Account Lookup Service for the central switch. Topics: "
            "ml-automated-releases, ml-core-service, ml-l1-secured, mojaloop."
        ),
    ),
    (
        "auth-service", "main", "41fca0180e13174f7e2838a0e86dcd33e1d50ae2", "typescript",
        (
            "Step 8: API Services. Authorization and Authentication Service. Used primarily for "
            "3PPI transfers in addition to services where authentication is required, usually "
            "during quoting phase. Topics: ml-core-service, ml-l1-secured."
        ),
    ),
    (
        "ml-api-adapter", "main", "a56bc8d03d6ce74c1ab008a7758cfed2c67c07bf", "javascript",
        (
            "Step 8: API Services. Translation layer to convert to/from Mojaloop API to an "
            "internal format that is used in Central Services Stack. Topics: ml-core-service, "
            "ml-l1-secured, mojaloop."
        ),
    ),
    (
        "sdk-scheme-adapter", "master", "b5487dcb02798d12d6e80f39ebaf7e0b88e94402", "javascript",
        (
            "Step 8: API Services. A mojaloop connector implementation that demonstrates use of "
            "the Mojaloop SDK Standard Components to interface a DFSP backend system to a "
            "Mojaloop API compliant system. Topics: ml-dfsp-service, mojaloop-connector."
        ),
    ),
    # Step 9: Remaining Services
    (
        "als-consent-oracle", "main", "df29744d62a2aec82bd9bd5aa37ff541b8591331", "typescript",
        "Step 9: Remaining Services. Topics: ml-core-operations.",
    ),
    (
        "als-oracle-pathfinder", "main", "2cd5aa656acf8c3b2a125439df01db94dd8e14a5", "javascript",
        (
            "Step 9: Remaining Services. An Account Lookup Service Oracle using GSMA PathFinder "
            "for resolution of MSISDNs used for testing and reference. Topics: "
            "ml-core-operations."
        ),
    ),
    (
        "bulk-api-adapter", "main", "c96369dd25ca4f90e6904b6b4a01a0e7ea9e4e3e", "javascript",
        (
            "Step 9: Remaining Services. Bulk Transfers API and notifications. Topics: "
            "ml-core-service, ml-l1-secured."
        ),
    ),
    (
        "central-event-processor", "main", "64bf1516f6a16a2a830202e4e09a23558a7c6e51", "javascript",
        (
            "Step 9: Remaining Services. Standalone service that process events based on set of "
            "rules. Currently used to monitor the notification topic and create various "
            "notifications (e.g. email, etc). Topics: ml-core-operations, mojaloop."
        ),
    ),
    (
        "email-notifier", "main", "263f20303eb482e592d9179a209ac674189b1572", "javascript",
        (
            "Step 9: Remaining Services. Stand-alone email service that consumes messages from "
            "kafka topic, produced by the central-notifier service. Topics: ml-core-operations."
        ),
    ),
    (
        "event-sidecar", "main", "c6daa0d7eaf535ce5c502cc2b1204b3ce3137a4f", "javascript",
        (
            "Step 9: Remaining Services. Sidecar service that runs along Mojaloop Components for "
            "monitoring, stats etc. Topics: ml-core-service, ml-l1-secured."
        ),
    ),
    (
        "event-stream-processor", "main", "c9fd9e4690db39dfeaa0c2cea3ef0327f54713d4", "javascript",
        (
            "Step 9: Remaining Services. Event Stream Processor for Event Stream (logs, audits, "
            "errors, trace, etc) PoC. Topics: ml-core-service, ml-l1-secured."
        ),
    ),
    (
        "mojaloop-simulator", "main", "eb4c55aec5cc54d089529e37f821dfa16f6a71ce", "javascript",
        (
            "Step 9: Remaining Services. Mojaloop Simulator that includes SDK components, scheme "
            "adapter and an FSP backend that can be used as a Simulator for Payer and/or Payee "
            "FSPs. Topics: ml-l1-secured, ml-test-service."
        ),
    ),
    (
        "ml-testing-toolkit", "main", "bd1bc7e90e4c9cc84b606b868a04dfd744f6338b", "javascript",
        (
            "Step 9: Remaining Services. A functional / testing tool kit that FSPs and Hubs can "
            "use for self-testing to validation, streamline on-boarding, FSP feature "
            "development. Topics: ml-l1-secured, ml-test-service."
        ),
    ),
    (
        "ml-testing-toolkit-client-lib", "main",
        "cd3600bff777d6076a907d8804b699f9cf91efda", "javascript",
        (
            "Step 9: Remaining Services. Mojaloop Testing Toolkit CLI and client library. "
            "Topics: ml-test-library."
        ),
    ),
    (
        "ml-testing-toolkit-ui", "main", "b48e44090856286d8af4ddcb89b135d9e7e14a38", "javascript",
        (
            "Step 9: Remaining Services. Experimental: UI for the ml-self-testing-toolkit for "
            "demonstration purposes initially and then standard usage later. Topics: "
            "ml-test-service."
        ),
    ),
    (
        "quoting-service", "main", "80761965f76685f78ab4bbe9f624bb6de685e1f5", "javascript",
        (
            "Step 9: Remaining Services. Mojaloop Quoting Service. Topics: ml-core-service, "
            "ml-l1-secured."
        ),
    ),
    (
        "simulator", "main", "3d5e00b17dd5ed7a2d82e877578bc2ae0f1bbec5", "javascript",
        (
            "Step 9: Remaining Services. FSP Simulator Implementation in Javascript. Topics: "
            "ml-test-service, mojaloop."
        ),
    ),
    (
        "thirdparty-api-svc", "main", "1462bf37ce9d59b9a5c732ec834d1e56bca51076", "typescript",
        (
            "Step 9: Remaining Services. Mojaloop Third Party API Service v1. Topics: "
            "ml-core-service, ml-l1-secured."
        ),
    ),
    (
        "thirdparty-sdk", "main", "e11b6899ba78708c6c7ff65d59b20a01a956abb5", "typescript",
        (
            "Step 9: Remaining Services. Thirdparty SDK. Topics: ml-dfsp-service, "
            "mojaloop-connector, pisp."
        ),
    ),
    (
        "transaction-requests-service", "main",
        "189b188e25d1dd4c5327105e1db63e21d86b7b6b", "javascript",
        (
            "Step 9: Remaining Services. transaction-requests-service to support \"Payee "
            "initiated\" Use Cases. Topics: ml-core-service, ml-l1-secured."
        ),
    ),
    # Extended set: no update step, by last push
    (
        "als-msisdn-oracle-svc", "main", "4ec7a5e678d0281cc0c6ddbc4702001254f06e50", "typescript",
        (
            "Extended set, no update step. An oracle service for MSISDN party type. Topics: "
            "ml-core-operations."
        ),
    ),
    (
        "ml-deployment-toolkit", "main", "cc5acedcb576083ee4774ab0ce10b53d7e9107f7", "terraform",
        "Extended set, no update step. EXPERIMENTAL: IaC lite repository to deploy Mojaloop.",
    ),
    (
        "tpp-api-svc", "main", "4d3e7cb16d201ee010bffa9aac37210e808d8177", "typescript",
        (
            "Extended set, no update step. [Experimental] The tpp-api-svc service handles HTTP "
            "Requests from the Mojaloop Third Party API (v2)."
        ),
    ),
    (
        "inter-scheme-proxy-adapter", "main",
        "a12e1f073f9cb5b880c54f8c5abef2b7cb4ea8a4", "typescript",
        (
            "Extended set, no update step. cross-network-proxy-adapter is a Schemes Proxy "
            "Implementation. Topics: ml-core-service, ml-l1-secured."
        ),
    ),
    (
        "documentation", "master", "46a2ae63ece609c1855f5ed3cc2c0a44674b7489", "javascript",
        (
            "Extended set, no update step. Repo that contains documentation for the Mojaloop "
            "project. Topics: core-spec, mojaloop, mojaloop-docs."
        ),
    ),
    (
        "connection-manager-ui", "main", "c7fd1ce5f1cdc594cb0cc36c79c0543d2cac5f7b", "javascript",
        "Extended set, no update step. Mojaloop Connection Manager UI.",
    ),
    (
        "reporting-hub-bop-settlements-ui", "master",
        "8dad26298f831614068047db0533ce9b2761063d", "typescript",
        "Extended set, no update step. Topics: bop, ml-core-operations, ml-l1-secured.",
    ),
    (
        "role-assignment-service", "master",
        "237361ec71728846444ccc760d49dea775a8058f", "typescript",
        (
            "Extended set, no update step. Incubation: Business Operations Framework Role API to "
            "assign users to roles and participants. Topics: bop, ml-core-operations, "
            "ml-l1-secured."
        ),
    ),
    (
        "reporting-hub-bop-api-svc", "master",
        "7516dbccd3c471e9b0b62063bab490462b52c810", "typescript",
        (
            "Extended set, no update step. Reporting BC graphql service. Topics: bof, "
            "ml-core-operations, ml-l1-secured."
        ),
    ),
    (
        "connection-manager-api", "main", "d04db3a08c4e3cf9918af9e80610cc66c3524041", "javascript",
        "Extended set, no update step. Mojaloop Connection Manager API.",
    ),
    (
        "ml-iam-services", "main", "5bd0ca3d2f16b69b7aa4af07c64f263eaa346a31", "typescript",
        (
            "Extended set, no update step. Microservices that extend and integrate Ory Keto and "
            "Kratos for authorization and identity management."
        ),
    ),
    (
        "ml-perf-whitepaper-ws", "main", "e15fb11f264718ea6790f68696a03c92e878895e", "python",
        "Extended set, no update step.",
    ),
    (
        "reporting-hub-bop-experience-api-svc", "master",
        "660419c9d3e02e003f9783c4ae559860e1edd137", "typescript",
        (
            "Extended set, no update step. BOF: Experience API for business operations "
            "framework. Topics: bof, ml-core-operations, ml-l1-secured."
        ),
    ),
    (
        "reporting", "master", "0613db7487a345215e8b423e896eea18fb684a1d", "javascript",
        (
            "Extended set, no update step. Reporting service. Topics: bop, ml-core-operations, "
            "ml-l1-secured."
        ),
    ),
    (
        "reporting-hub-bop-shell", "master",
        "22a348a4748ef8acec04d43b1eebb11dd34953fd", "typescript",
        (
            "Extended set, no update step. Incubation: Business Operations Framework UI Shell "
            "that accomodates microfrontends. Topics: bof, ml-core-operations, ml-l1-secured."
        ),
    ),
    (
        "reporting-hub-bop-trx-ui", "master",
        "b91be8164bf50797b460c2e565e5a177d287378f", "typescript",
        (
            "Extended set, no update step. Incubation: Business Operations Framework UI for "
            "business view for end-to-end tracing of a transfer. Topics: bop, "
            "ml-core-operations, ml-l1-secured."
        ),
    ),
    (
        "reporting-hub-bop-role-ui", "master",
        "60d1327e660761fb74947f399f6ca4d52ecd2dea", "typescript",
        (
            "Extended set, no update step. Incubation: Business Operations Framework UI for role "
            "and participant assignment view. Topics: bop, ml-core-operations, ml-l1-secured."
        ),
    ),
    (
        "reporting-hub-bop-positions-ui", "master",
        "cd309458a02cd8dfaa024f87e670f19dc93792de", "typescript",
        "Extended set, no update step. Topics: bof, ml-core-operations, ml-l1-secured.",
    ),
    (
        "ml-core-test-harness", "main", "21875204e04e508c8606babe92a08105ee736f40", "javascript",
        (
            "Extended set, no update step. Can be used to spin-up mojaloop and make test "
            "transfers (P2P, etc) using TTK. This repo can also be used for functional tests in "
            "the core services. Topics: ml-tools."
        ),
    ),
    (
        "mcm-client", "main", "91329f1fa81f60d3b81f8dddc5cebf937c6f014b", "typescript",
        "Extended set, no update step.",
    ),
    (
        "license-scanner-tool", "main", "dfea1f5b97dcb3f19751c925c8a84a41c9400acf", "javascript",
        (
            "Extended set, no update step. A utility for scanning OSS Licences across projects "
            "and within CI workflows. Topics: mojaloop, tools."
        ),
    ),
    (
        "merchant-registry-svc", "main", "625f719e6c0052bb5dae61d170be075d2260368b", "typescript",
        (
            "Extended set, no update step. The API, frontend, backend codes and all necessary "
            "tech related items of merchant payment. Topics: ml-operations."
        ),
    ),
    (
        "security-role-perm-operator-svc", "master",
        "9fe25f80ca8451733c51220efe65e4796dad4669", "typescript",
        (
            "Extended set, no update step. Incubation: Role Permission Operator (on k8s). "
            "Topics: bop, ml-core-operations, ml-l1-secured."
        ),
    ),
    (
        "ml-reference-connectors", "main", "c9c40becc958a341a658defeee6e79f114fb7984", "typescript",
        (
            "Extended set, no update step. EXPERIMENTAL: Mojaloop reference connectors which can "
            "be used the sdk scheme adapter. Topics: ml-dfsp-service."
        ),
    ),
    (
        "ml-participant-connection-test-svc", "main",
        "a48451742b3af9723311d6694fd595d0ad8566ff", "typescript",
        (
            "Extended set, no update step. It's a service with endpoints to monitor jws "
            "validation and TLS for participants. It pings the SDK expecting to receive a put "
            "pong as to whether the connection is working. Topics: ml-test-service."
        ),
    ),
    (
        "als-static-oracle-svc", "main", "4843d0907b1e295f10002f6e9b6da96cd7faff7a", "typescript",
        "Extended set, no update step. A static configuration based oracle for static routing.",
    ),
    (
        "callback-handler-simulator-svc", "main",
        "e6fc8ae57b878637d615252e303140b59071509c", "javascript",
        (
            "Extended set, no update step. EXPERIMENTAL: High performance callback handler "
            "simulator service for Mojaloop. Topics: ml-test-service."
        ),
    ),
    (
        "ci-config", "master", "7dab60a38ca145cff242c5f2debabf78d486249d", "javascript",
        (
            "Extended set, no update step. Shared config for Mojaloop CI/CD Pipelines. Topics: "
            "cd-pipelines, circleci-orbs, container-scanning, ml-tools."
        ),
    ),
    (
        "simulator-kafka", "master", "3066cc5a7fbf5244c376a20eadc5c036dda38382", "javascript",
        (
            "Extended set, no update step. PoC of DFSP simulator that runs on kafka. Topics: "
            "ml-test-service."
        ),
    ),
    (
        "beneficiary-registration-portal-backend", "main",
        "de32ac1c5b6d237e3cd8ae970d2b6a1c39bda1d6", "typescript",
        (
            "Extended set, no update step. EXPERIMENTAL: Beneficiary Registration Portal which "
            "is called by a beneficiary management system using an Open ID connect flow. If the "
            "registration is successfully, then a JTW token is returned that contains the "
            "payment token to be used in Mojaloop payments. Topics: ml-poc."
        ),
    ),
    (
        "mifos-core-connector", "main", "e56c3a2c67609389f7c773f030b1bca6bc733674", "typescript",
        (
            "Extended set, no update step. EXPERIMENTAL - Core Connector to support integration "
            "between Mifos and Mojaloop. Topics: ml-dfsp-service."
        ),
    ),
    (
        "beneficiary-management-system-svc", "main",
        "97b0f74d376adf484b8a1eaa17d718e83af118d7", "typescript",
        (
            "Extended set, no update step. EXPERIMENTAL: Calls the Beneficiary Registration "
            "Portal to register a token for the beneficiary using the kyc received from MOSIP "
            "and is registered in Mojaloop. Topics: ml-poc."
        ),
    ),
    (
        "sdk-mock-dfsp-backend", "master", "02c7c2b8e7695058910f050325941ec8f9c839ed", "javascript",
        (
            "Extended set, no update step. A \"mock\" DFSP backend service that illustrates the "
            "API that must be implemented by DFSPs in order to send and receive via the Mojaloop "
            "SDK. Topics: modusbox, mojaloop, sdk."
        ),
    ),
    (
        "payment-token-adapter", "main", "7aaa938cdfa82fda43b283342f197d2c7664cfa4", "typescript",
        (
            "Extended set, no update step. EXPERIMENTAL: Facilitates payment token mapping "
            "between Mojaloop Connector (SDK Scheme Adapter) & CBS Connector. Topics: ml-poc."
        ),
    ),
    (
        "beneficiary-registration-portal-frontend", "main",
        "31c19f57c7e172148d04a0dd264e0d69f76a41a4", "typescript",
        (
            "Extended set, no update step. EXPERIMENTAL: Beneficiary Registration Portal "
            "frontend which is called by a beneficiary management system using an Open ID "
            "connect flow. If the registration is successfully, then a JTW token is returned "
            "that contains the payment token to be used in Mojaloop payments. Topics: ml-poc."
        ),
    ),
    (
        "mono", "main", "93a3c7535537b3b61e14c505507b28ca85b74db7", "javascript",
        "Extended set, no update step. EXPERIMENTAL: Monorepo. Topics: ml-poc.",
    ),
    (
        "alias-oracle", "main", "341c5514ad2b9cb0c90c74e5c4e54ff5b3084667", "javascript",
        (
            "Extended set, no update step. An Oracle for Mojaloop ALS for Alias type "
            "(reference). Topics: ml-core-operations."
        ),
    ),
    (
        "community-tools", "master", "fa8062da04f5ac48566b0c8f6ea77fb6b4335bb7", "typescript",
        (
            "Extended set, no update step. Github and general tools for the Mojaloop Community. "
            "Topics: ml-tools."
        ),
    ),
    (
        "reporting-events-processor-svc", "master",
        "ba6f39803bf811ea5c348a7ade6d040806b398f7", "javascript",
        (
            "Extended set, no update step. Incubation: Service that listens to events, filters, "
            "transforms them (if needed) and populates the event store. Topics: "
            "ml-core-operations."
        ),
    ),
    (
        "reporting-aggregator-svc", "main",
        "3c41c8ea61d4a6d056607ef5a98bc7936953d99e", "typescript",
        (
            "Extended set, no update step. A Mojaloop reporting service that aggregates "
            "transactional data from MySQL by joining multiple tables and composes denormalized "
            "records into MongoDB for efficient reporting and analytics. Topics: "
            "ml-core-operations."
        ),
    ),
    (
        "itk-configuration-utility", "main", "306bc72d02d75bd5137e7ef071ca5444f81e4513", "python",
        (
            "Extended set, no update step. EXPERIMENTAL: A terminal utility to help with "
            "configuring components of the Mojaloop Integration Toolkit. Topics: "
            "ml-dfsp-service."
        ),
    ),
    (
        "contrib-pisp-demo-svc", "master", "2fc633d0d8e9e075da88bd1250fdd3816b53ed3d", "typescript",
        (
            "Extended set, no update step. NodeJS/Firebase backend for the contrib-pisp-demo-ui. "
            "Topics: ml-poc."
        ),
    ),
    (
        "typescript-svc-template", "master",
        "1dc825709a2ff56219e51a55df27f635476a0904", "typescript",
        (
            "Extended set, no update step. A project template for new mojaloop services and "
            "libraries that uses Typescript. Topics: ml-tools."
        ),
    ),
    (
        "iso-20022-docs", "main", "e77ba5f416e00d2b5bfc2dc55b9a2594fc8ffe4e", "javascript",
        (
            "Extended set, no update step. Documentation for the Mojaloop ISO 20022 change "
            "proposals. Topics: mojaloop-docs."
        ),
    ),
    (
        "poc-architecture", "master", "feea78901130d0b8a3d88ef383bcc9e3076de807", "typescript",
        (
            "Extended set, no update step. Proof of Concept for Scalability Architecture Stream. "
            "Topics: ml-poc."
        ),
    ),
    (
        "ml-iso-hackathon", "master", "39142a869301e9b9c165af4f3a0f1f31eed24314", "typescript",
        (
            "Extended set, no update step. Mojaloop's Entry to the ISO20022 Hackathon. Topics: "
            "ml-poc."
        ),
    ),
    (
        "mojaloop-adapter", "master", "ef87fbdfec337c38322e4d6e60889c98dc8a3e96", "typescript",
        (
            "Extended set, no update step. [EXPERIMENTAL] The Mojaloop Adapter adapts messages "
            "from non-Mojaloop systems into Mojaloop API calls and visa-versa."
        ),
    ),
    (
        "contrib-mojawallet-demo", "master",
        "c7ac97a38b40f0beea6d9b7d83eea8c069fe2a66", "typescript",
        "Extended set, no update step. Topics: ml-poc.",
    ),
    (
        "ml-schema-validator", "master", "4d435873b7db3a6f386aaa177a8e9431001002c2", "javascript",
        (
            "Extended set, no update step. A Mojaloop library that contains Joi validation "
            "schemas defined in the Mojaloop API Specification. Topics: ml-core-library, "
            "mojaloop."
        ),
    ),
    (
        "typescript-bc-template", "main", "bacd133ee6e564b409e39b1750180cd449c1340f", "typescript",
        (
            "Extended set, no update step. **EXPERIMENTAL** vNext Template based on initial "
            "Logging Bounded Context Mono Repository. Topics: vnext."
        ),
    ),
    (
        "contrib-pos-demo", "master", "0e7c8b6181bb647a284ecc61b3b4ab171d3f890a", "javascript",
        "Extended set, no update step. Experiments in POS and ATM integration. Topics: ml-poc.",
    ),
    (
        "contrib-cross-network-demo", "master",
        "480bd5daaacc1a66ac04c7a5d2d5bedfb308ad94", "typescript",
        (
            "Extended set, no update step. Doing cross-network transfers with Mojaloop. Topics: "
            "ml-poc."
        ),
    ),
    (
        "postman", "master", "6e1b87e23e6758614c0bab8f70adc2e93cda6fec", "javascript",
        (
            "Extended set, no update step. The recommendation is to use TTK GP collection in "
            "favor of postman. This is the repo for postman collection and environments. Topics: "
            "core-spec."
        ),
    ),
    (
        "fineract-core-connector", "main", "0d78d066044696c9807ac8c3702517bd82a5dd32", "typescript",
        (
            "Extended set, no update step. EXPERIMENTAL: An ITK core connector for Apache "
            "Fineract. Topics: ml-dfsp-service."
        ),
    ),
    (
        "iac-aws-backend", "master", "3abe4b875b2b794ab073aaec38d2adb62d5699af", "terraform",
        "Extended set, no update step. Terraform Backend for AWS. Topics: mojaloop-iac.",
    ),
    (
        "gsp-connector", "master", "a2055d4dcf3c88af3cfca0a9b2bf5c74dc688832", "typescript",
        (
            "Extended set, no update step. [EXPERIMENTAL] This is a connector developed for the "
            "https://github.com/mojaloop/ml-pisp-bootcamp. Topics: ml-poc, pisp."
        ),
    ),
    (
        "vuepress-plugin-versioning", "develop",
        "dcb14962a69b8e5aaf184d2d1a31ae4f43870bc1", "javascript",
        (
            "Extended set, no update step. Tooling for Axway Appcelerator open source "
            "documentation. https://titanium-docs-devkit.netlify.com/. Fork. Topics: ml-tools."
        ),
    ),
    (
        "node-version-checker", "main", "118793d9510c2aaf7ba4cdc69549067a8b6c38d2", "typescript",
        (
            "Extended set, no update step. Mojaloop repository NodeJs version checker. Topics: "
            "ml-tools."
        ),
    ),
    (
        "security-rbac-tests", "master", "8ee30b3d5097378c227d68b53314687bc3bc1743", "typescript",
        (
            "Extended set, no update step. A collection of test cases to test Role Based Access "
            "Control (RBAC) feature in mojaloop business operations framework. Topics: "
            "ml-test-service."
        ),
    ),
    (
        "ml-oss-sandbox", "master", "560b918b0ee348701aa6c11860ef6a2281d29d7a", "typescript",
        "Extended set, no update step. Topics: ml-tools.",
    ),
    (
        "contrib-fido-test-ui", "main", "554308f8e599fbce505868f64046c031e7b8b3b4", "typescript",
        (
            "Extended set, no update step. Easily generate FIDO test credentials for the Third "
            "Party API. Topics: ml-test-service."
        ),
    ),
    (
        "microfrontend-boilerplate", "master",
        "c8dd111bddd2bd0d4bb3e7d42708f17f32fe6265", "typescript",
        "Extended set, no update step. Topics: ml-tools.",
    ),
    (
        "microfrontend-shell-boilerplate", "master",
        "31c487ffe9054f9483dc43e5c8651f3a6063bd1a", "typescript",
        "Extended set, no update step. Topics: ml-tools.",
    ),
    (
        "ml-operator", "master", "b078817e46dedd122f23c32d96d3d39269fe7a55", "typescript",
        (
            "Extended set, no update step. A POC to watch deployments and check if they are up "
            "to date. Topics: ml-poc."
        ),
    ),

)


def _mojaloop_members() -> tuple[Member, ...]:
    return tuple(
        Member(
            name=name,
            clone_url=f"https://github.com/mojaloop/{name}.git",
            branch=branch,
            pinned_sha=sha,
            languages=(language,),
            notes=notes,
        )
        for name, branch, sha, language, notes in _MOJALOOP_ROWS
    )


MOJALOOP = Corpus(
    name="Mojaloop",
    # The organisation, not a repository: the estate has no root (see Corpus).
    clone_url="https://github.com/mojaloop",
    branch=None,
    pinned_sha=None,
    # Nothing beyond the CLI defaults, for the same reason as TRAIN_TICKET.
    exclude=CLI_DEFAULT_EXCLUDES,
    space_dir_glob=None,
    languages=("javascript", "typescript", "terraform", "python"),
    notes=(
        "The basic idea behind Mojaloop is that we need to connect multiple Digital Financial "
        "Services Providers (DFSPs) together into a competitive and interoperable network in "
        "order to maximize opportunities for poor people to get access to financial services "
        "with low or no fees. We don't want a single monopoly power in control of all payments "
        "in a country, or a system that shuts out new players. It also doesn't help if there "
        "are too many isolated subnetworks. "
        "An estate of 103 repositories of the mojaloop GitHub organisation and no root "
        "repository: selected 2026-10-22 from the 209 public repositories as those neither "
        "archived nor marked deprecated whose primary language is TypeScript, JavaScript, "
        "Python or HCL; 39 carry an update step in the Mojaloop Repository Update Guide "
        "(RC v17) and lead the list in step order, the other 64 follow by last push; each is "
        "pinned to the HEAD of its default branch on 2026-10-23."
    ),
    members=_mojaloop_members(),
)


REGISTRY: Dict[str, Corpus] = {c.name: c for c in (TRAIN_TICKET, MOJALOOP)}


def get_corpus(name: str) -> Corpus:
    """Look up a corpus by name."""
    try:
        return REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(REGISTRY))
        raise KeyError(f"unknown corpus {name!r}; known: {known}") from None


def spaces_for(corpus: Corpus, root: Path) -> Dict[str, Path]:
    """Map a checked-out corpus to ``{space_id: path}``.

    A monorepo must be split per service, not ingested as one space: the linker
    resolves a call's host against each space's *declared* service name, so
    collapsing 47 services into one space leaves nothing to discriminate on.

    A space is one source on one branch, so the IDs are ``<dir>@<branch>`` -
    passed explicitly via ``--space-id``, since a service lives in a subdirectory
    of one repo and there is no per-service URL to derive from. The service name
    is *not* this ID: it comes from what each directory declares.
    """
    spaces: dict[str, Path] = {}
    # An estate of members only (no root repository) contributes no root space.
    branch = corpus.branch
    if corpus.pinned_sha is not None and branch is not None:
        if corpus.space_dir_glob is None:
            spaces[space_id_for(corpus.name, branch)] = root
        else:
            spaces.update(
                (space_id_for(d.name, branch), d)
                for d in sorted(root.glob(corpus.space_dir_glob))
                if d.is_dir()
            )
    # Members are spaces of the same estate, each on its own branch; only their
    # checkout is elsewhere - a sibling of ``root`` in the cache, which already holds
    # one directory per repository. Adding them here, not in each probe, is what keeps
    # "the corpus" one thing for every harness that walks it.
    for member in corpus.members:
        spaces[member.space_id] = member_checkout(member, root.parent)
    return spaces


def member_checkout(member: Member, cache_dir: Path) -> Path:
    """Where ``member`` is checked out: beside the corpus, named like its clone.

    The connector names a clone ``<name>-<sha256(url)[:8]>`` since the credential fix on
    ``main`` (collision-free clone cache); a cache populated before that holds the bare
    ``<name>`` and is still honoured, so an existing checkout is never re-cloned.
    """
    from lorekeeper.ingestion.connectors.local_git import _repo_dir_name

    legacy = cache_dir / member.name
    if (legacy / ".git").exists():
        return legacy
    return cache_dir / _repo_dir_name(member.clone_url)


def member_paths(corpus: Corpus, cache_dir: Path) -> list[tuple[str, Path]]:
    """``[(name, checkout)]`` for the estate members, each a sibling of the corpus."""
    return [(member.name, member_checkout(member, cache_dir)) for member in corpus.members]


def ensure_member_checkout(member: Member, cache_dir: Path) -> Path:
    """The member's checkout at its pin, cloned on first use and otherwise left alone.

    ``LocalGitConnector.prepare`` is clone-once-then-refresh and the refresh is a
    fetch on every call; a checkout already at the pin needs neither, so it is
    recognised by HEAD and returned without touching the network - which is what
    lets the baseline run offline once the cache is populated, as it does for the
    corpus itself. A drifted checkout is forced back onto the pin the way
    ``checkout_pinned`` does for the corpus.
    """
    from lorekeeper.ingestion.connectors.local_git import LocalGitConnector
    from lorekeeper.models.config import LorekeeperConfig

    path = member_checkout(member, cache_dir)
    if not (path / ".git").exists():
        connector = LocalGitConnector(member.clone_url, LorekeeperConfig())
        prepared = connector.prepare(member.branch, cache_dir=cache_dir)
        if prepared.path != path:
            raise RuntimeError(
                f"member {member.name!r} cloned to {prepared.path}, expected {path}: "
                "the member's name must be the directory the connector derives from its URL"
            )
    actual = checkout_pinned(path, member.pinned_sha)
    if actual != member.pinned_sha:
        raise RuntimeError(
            f"member {member.name!r} not at pinned SHA: wanted {member.pinned_sha}, got {actual}"
        )
    return path


def checkout_pinned(root: Path, sha: str) -> str:
    """Force ``root`` onto ``sha``, fetching it if the shallow clone lacks it.

    ``LocalGitConnector.prepare`` clones ``--depth 1`` at the branch tip, so the
    SHA drifts as upstream moves. Reproducible measurement needs the pin.
    Returns the resulting HEAD SHA.
    """
    def _git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    if _git("rev-parse", "HEAD") == sha:
        return sha

    try:
        _git("cat-file", "-e", f"{sha}^{{commit}}")
    except subprocess.CalledProcessError:
        # Not in the shallow history - fetch just that commit.
        _git("fetch", "--depth", "1", "origin", sha)

    _git("checkout", "--quiet", "--force", sha)
    return _git("rev-parse", "HEAD")
