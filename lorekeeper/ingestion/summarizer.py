"""
The prose layer: a required per-space ``overview.md`` and optional
per-component summaries.

The structural graph answers *what* and *how connected*. It cannot answer *why*,
and it has no coarse-grained entry point at all - "what does this service do?"
has no structural answer. So enrichment produces prose at two granularities, and
they are **not** equally optional, because their costs
differ by three orders of magnitude:

* ``overview.md`` is **required** - one LLM call per *repo*, so negligible even
  across hundreds of repos, and it is what gives the graph a coarse entry point.
* per-component ``summary`` is **optional** - one call per *component*, i.e.
  thousands per repo. Skipping it degrades ranking; it does not leave a space
  unrepresented.

Both carry mandatory provenance (``source`` + the generating ``commit_sha``)
because prose is generated where the rest of the graph is parsed, and because
stale prose is worse than no prose - the stamp is what makes staleness detectable.

When no model is reachable the overview still gets written, but from the
deterministic inventory and stamped ``source="heuristic"``. That keeps the rule
"every space has one" true without ever labelling non-LLM text as LLM prose.
"""

from __future__ import annotations

import logging
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from lorekeeper.models.schema import (Component,
    KnowledgeBase,
    ProseProvenance,
    SpaceOverview,
)
# One composer for the declares/uses lines, shared with the embedding text.
from lorekeeper.storage.embeddings import identity_lines

logger = logging.getLogger(__name__)

# Prompt budget. A repo can hold thousands of components and hundreds of files;
# an overview is one call, so the inventory it sees must be bounded and the
# truncation must be visible to the model rather than silently changing what it
# is describing.
MAX_INVENTORY_COMPONENTS = 120
MAX_INVENTORY_FILES = 150

OVERVIEW_SYSTEM = ("You are a staff engineer writing the orientation document for a code "
    "repository you have just inherited. You are given an inventory extracted "
    "from its source: languages, file tree, component counts, HTTP routes and a "
    "sample of named components. Describe what the service does, its main "
    "responsibilities, and the seams through which other services reach it. "
    "Ground every statement in the inventory - if the inventory does not support "
    "a claim, do not make it, and say plainly what is unclear. Reply with "
    "markdown: a single '# <name>' heading, then short sections. No preamble."
)

SUMMARY_SYSTEM = ("You summarize one code component for a search index. Reply with one or two "
    "sentences stating what it does and why it exists. No preamble, no bullet "
    "points, no restating the signature."
)


def _file_tree(kb: KnowledgeBase) -> List[str]:
    """Distinct file paths holding components, in path order."""
    return sorted({c.file_path for c in kb.components})


def _inventory(kb: KnowledgeBase) -> Dict[str, Any]:
    """The bounded facts an overview is allowed to describe.

    Ordering is deliberate: routes first, because a route is the *contract* other
    services depend on and is therefore the most informative thing about a
    service; then classes (structure); then functions.
    """
    by_type: Counter = Counter(c.type for c in kb.components)
    languages: Dict[str, int] = kb.metadata.get("language_breakdown") or dict(Counter(c.language for c in kb.components)
    )

    # An interface ranks with classes: it is structure, and splitting it out would
    # reorder every overview that has one.
    rank = {"route": 0, "class": 1, "interface": 1, "module": 2, "method": 3, "function": 4, "file": 5}
    ordered = sorted(kb.components, key=lambda c: (rank.get(c.type, 9), c.file_path, c.qualified_name)
    )
    files = _file_tree(kb)

    return {
        "space_id": kb.space_id,
        "repo_url": kb.repo_url,
        "commit_sha": kb.commit_sha,
        "component_total": len(kb.components),
        "by_type": dict(sorted(by_type.items(), key=lambda kv: -kv[1])),
        "languages": languages,
        "call_edges": sum(len(v) for v in kb.call_graph.values()),
        "files": files[:MAX_INVENTORY_FILES],
        "files_truncated": max(0, len(files) - MAX_INVENTORY_FILES),
        "sample": ordered[:MAX_INVENTORY_COMPONENTS],
        "sample_truncated": max(0, len(kb.components) - MAX_INVENTORY_COMPONENTS),
    }


def _render_inventory(inv: Dict[str, Any]) -> str:
    """Flatten the inventory into the prompt body / the deterministic overview."""
    by_type = ', '.join(f'{k}={v}' for k, v in inv['by_type'].items()) or 'none'
    lines = [
        f"Repository: {inv['repo_url']}",
        f"Space: {inv['space_id']}",
        f"Commit: {inv['commit_sha']}",
        "",
        f"Components: {inv['component_total']} ({by_type})",
        f"Languages: {', '.join(f'{k}={v}' for k, v in inv['languages'].items()) or 'none'}",
        f"Resolved call edges: {inv['call_edges']}",
        "",
        "Files:",
    ]
    lines += [f"  {p}" for p in inv["files"]]
    if inv["files_truncated"]:
        lines.append(f"  ... and {inv['files_truncated']} more file(s)")

    lines += ["", "Components (routes first, then classes, then functions):"]
    for c in inv["sample"]:
        detail = c.signature or c.docstring or ""
        detail = " ".join(detail.split())[:160]
        lines.append(f"  [{c.type}] {c.qualified_name} ({c.file_path})"
            + (f" - {detail}" if detail else "")
        )
        # The inventory lists components, so it carries what each sampled one
        # declares and uses - the same lines the embedding text gains - or an
        # overview of the infra space describes `ts_order_service` and never says
        # it provisions `ts-order-service`. Indented under its component, and
        # absent for one with nothing to fold, so every other inventory is
        # byte-identical.
        lines += [f"      {line}" for line in identity_lines(c)]
    if inv["sample_truncated"]:
        lines.append(f"  ... and {inv['sample_truncated']} more component(s)")

    return "\n".join(lines)


def deterministic_overview(kb: KnowledgeBase) -> SpaceOverview:
    """The overview a space gets when no model is available.

    Not prose - an inventory. It exists because *every* space must have an
    ``overview.md``, and because a run with no Bedrock access (offline,
    ``--no-embeddings``, missing credentials) must still produce a complete space.
    Stamped ``source="heuristic"`` with low confidence so no consumer can mistake
    it for a model's description of the system.
    """
    inv = _inventory(kb)
    content = "\n".join([
            f"# {kb.space_id}",
            "",
            "Structural inventory only - no model was available to describe this repository in prose.",
            "",
            "```",
            _render_inventory(inv),
            "```",
            "",
        ]
    )
    return SpaceOverview(space_id=kb.space_id,
        content=content,
        provenance=ProseProvenance(source="heuristic",
            commit_sha=kb.commit_sha,
            confidence=0.2,
            model_id=None,
        ),
    )


class ProseGenerator:
    """Generates the prose layer via Bedrock (Converse API, model-agnostic).

    ``client`` is injectable so tests and the benchmark harness can drive the
    generator without reaching Bedrock.
    """

    def __init__(self,
        overview_model_id: str,
        summary_model_id: str,
        region: str = "us-east-1",
        client: Optional[Any] = None,
        overview_max_tokens: int = 1500,
        summary_max_tokens: int = 200,
        profile: Optional[str] = None,
        summary_concurrency: int = 8,
        overview_temperature: Optional[float] = None,
        summary_temperature: Optional[float] = None,
    ):
        # A model each, because the two halves are priced per-space and
        # per-component: one overview can afford what thousands of summaries cannot.
        # Same reasoning for the budgets, which is why each role carries its own.
        self.overview_model_id = overview_model_id
        self.summary_model_id = summary_model_id
        self.overview_max_tokens = overview_max_tokens
        self.summary_max_tokens = summary_max_tokens
        self.overview_temperature = overview_temperature
        self.summary_temperature = summary_temperature
        self.summary_concurrency = max(1, summary_concurrency)
        self.region = region
        self.profile = profile
        self._client = client
        self.calls_made = 0
        self._calls_lock = threading.Lock()

    @property
    def client(self) -> Any:
        """The bedrock-runtime client, built on first use."""
        if self._client is None:
            # Adaptive retry belongs here, not in an operator's environment: the
            # summary path is the many-call half and it runs concurrently.
            cfg = BotoConfig(retries={"max_attempts": 10, "mode": "adaptive"},
                max_pool_connections=max(10, self.summary_concurrency * 2),
            )
            self._client = (boto3.Session(profile_name=self.profile).client("bedrock-runtime", region_name=self.region, config=cfg)
                if self.profile
                else boto3.client("bedrock-runtime", region_name=self.region, config=cfg)
            )
        return self._client

    def _converse(self, model_id: str, system: str, prompt: str, max_tokens: int,
        temperature: Optional[float] = None,
    ) -> str:
        """One Converse call, returning the assistant's text.

        ``temperature`` is sent only when configured - current Claude models reject
        it, so sending it by default guarantees a failed first call.
        """
        config: Dict[str, Any] = {"maxTokens": max_tokens}
        if temperature is not None:
            config["temperature"] = temperature

        response = self.client.converse(modelId=model_id,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig=config,
        )

        with self._calls_lock:
            self.calls_made += 1
        blocks = response["output"]["message"]["content"]
        return "\n".join(b["text"] for b in blocks if "text" in b).strip()

    def generate_space_overview(self, kb: KnowledgeBase) -> SpaceOverview:
        """The one LLM call per repo.

        Falls back to :func:`deterministic_overview` on any failure, so an ingest
        never leaves a space without the required artifact - and the fallback is
        stamped ``heuristic``, so the difference stays visible.
        """
        prompt = ("Inventory extracted from the repository:\n\n"
            + _render_inventory(_inventory(kb))
        )
        try:
            content = self._converse(self.overview_model_id, OVERVIEW_SYSTEM, prompt, max_tokens=self.overview_max_tokens,
                temperature=self.overview_temperature,
            )
        # Deliberately broad: the guarantee is that an ingest never leaves a space
        # without its required overview.md. Any failure to reach or parse a model -
        # throttling, missing credentials, an unfamiliar response shape - must
        # degrade to the deterministic inventory rather than abort the ingest.
        except Exception as exc:
            logger.warning("Overview generation failed for %s (%s); writing the deterministic "
                "inventory instead, stamped source=heuristic.",
                kb.space_id,
                exc,
            )
            return deterministic_overview(kb)

        if not content:
            logger.warning("Model returned an empty overview for %s; falling back to the "
                "deterministic inventory.",
                kb.space_id,
            )
            return deterministic_overview(kb)

        return SpaceOverview(space_id=kb.space_id,
            content=content if content.endswith("\n") else content + "\n",
            provenance=ProseProvenance(source="llm",
                commit_sha=kb.commit_sha,
                confidence=0.6,
                model_id=self.overview_model_id,
            ),
        )

    def summarize_component(self, component: Component, commit_sha: str) -> bool:
        """Write one component's ``summary`` and its provenance, in place.

        Returns True if a summary was written. One Bedrock call.
        """
        parts = [
            f"Type: {component.type}",
            f"Name: {component.qualified_name}",
            f"File: {component.file_path}",
            f"Language: {component.language}",
        ]
        if component.signature:
            parts.append(f"Signature: {component.signature}")
        if component.docstring:
            parts.append(f"Documentation: {component.docstring}")

        try:
            summary = self._converse(self.summary_model_id, SUMMARY_SYSTEM, "\n".join(parts), max_tokens=self.summary_max_tokens,
                temperature=self.summary_temperature,
            )
        # Broad for the same reason as the overview, plus one more: summaries are
        # optional, so one component failing to summarize must not cost the caller
        # the thousands of calls already spent on the rest.
        except Exception as exc:
            logger.warning("Failed to summarize %s: %s", component.id, exc)
            return False

        if not summary:
            return False

        component.summary = summary
        component.summary_provenance = ProseProvenance(source="llm",
            commit_sha=commit_sha,
            confidence=0.6,
            model_id=self.summary_model_id,
        )
        return True

    def summarize_knowledge_base(self,
        kb: KnowledgeBase,
        only_missing: bool = True,
        limit: Optional[int] = None,
    ) -> int:
        """Summarize a KB's components - one Bedrock call each. Returns the count.

        This is the expensive half of the prose layer and the whole reason it sits
        behind a flag: thousands of calls per repo.

        ``only_missing`` skips components that already carry a summary, which is
        what makes enrichment cheap on an incremental re-ingest: components from
        unchanged files are carried over with their existing summary and stamp,
        so only re-extracted components are paid for again: prose is regenerated
        when the code it describes changes.
        """
        targets = [
            c
            for c in kb.components
            if not (only_missing and c.summary is not None)
        ]
        if limit is not None:
            targets = targets[:limit]

        written = 0
        if targets:
            with ThreadPoolExecutor(max_workers=self.summary_concurrency) as pool:
                results = pool.map(lambda c: self.summarize_component(c, kb.commit_sha), targets)
                for i, ok in enumerate(results, start=1):
                    written += 1 if ok else 0
                    if i % 100 == 0:
                        logger.info("Summarized %d/%d components", i, len(targets))

        logger.info("Wrote %d summaries for %s (%d skipped as already summarized)",
            written,
            kb.space_id,
            len(kb.components) - len(targets),
        )
        return written
