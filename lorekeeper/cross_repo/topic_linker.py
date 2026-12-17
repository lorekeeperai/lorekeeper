"""
Queue coupling: `EMITS` / `SUBSCRIBES` between a code space and a Topic node.

The schema advertised these two edge types for a year with no producer, and the
task recorded two questions that had to be answered first. Both are answered the
way the Terraform record's TD7 proposes:

* **Where the Topic node lives.** In the infra space, as the ``resource`` that
  provisions the topic or queue - ``aws_sns_topic``, ``aws_sqs_queue``,
  ``google_pubsub_topic`` and their peers. That resource *declares* the topic
  identity (its literal ``name``) on the component (``declares["topic"]``), and
  the infra space carries the union in its declaration prefix (``topics``), so
  discovery costs the same 4 KB read as ``service_name`` and only the declaring
  space is opened. A topic shared by N spaces therefore has ONE writer - the
  space that provisions it - which is what keeps parallel onboarding lock-free.
  A topic nobody provisions in the hyperspace is a pending edge, self-describing.
* **What discovery matches against.** The identity as the code addresses it,
  normalised to the bare name: an SNS/SQS ARN and an SQS URL end in it, a Pub/Sub
  path ends in it, a Kafka topic *is* it. A placeholder - a value the string
  resolver could not bind, rendered ``{name}`` - stays pending and says so,
  because guessing a queue from a variable name is how a wrong edge is born.

Code-side detection is the language tier's (``topic_specs`` on a definition for
listener annotations, ``topic_use_spec`` on a call site for publish / consume
calls), one ``TopicUse`` record per site, persisted only through the shard's
match template like every other seam - so a reconcile re-links from the shard
and re-parses nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

# A value the string resolver could not bind: ``{name}`` (the resolver's own
# placeholder), ``${VAR}`` (a template), or a shell/format hole. The rule lives in
# the shared placeholder module, verbatim, so a topic, an HTTP host and a
# declared name agree on what a hole is; it is re-exported here for its callers.
from lorekeeper.models.placeholders import is_placeholder
from lorekeeper.models.schema import (
    QUEUE_EDGE_TYPES,
    Component,
    CrossRepoEdge,
    SpaceDeclarations,
    TopicMatch,
)

logger = logging.getLogger(__name__)

Direction = Literal["EMITS", "SUBSCRIBES"]


def normalize_topic(raw: str) -> str:
    """The bare topic or queue name, however the client addressed it.

    ``arn:aws:sns:region:account:name`` -> ``name``; an SQS URL's last path
    segment; a Pub/Sub ``projects/p/topics/name`` -> ``name``; anything else is
    already the name. A placeholder is returned as written so the pending edge
    shows what could not be resolved.
    """
    text = (raw or "").strip()
    if not text or is_placeholder(text):
        return text
    if text.startswith("arn:"):
        return text.rsplit(":", 1)[-1].rsplit("/", 1)[-1]
    if "://" in text:
        return text.rstrip("/").rsplit("/", 1)[-1]
    if "/" in text:
        return text.rstrip("/").rsplit("/", 1)[-1]
    return text


@dataclass
class TopicUse:
    """One publish or consume site: who, which direction, and the identity as written."""

    space_id: str
    caller_qualified_name: str
    direction: Direction
    raw: str
    client_type: str
    file_path: str = ""
    line: int = 0
    caller_component_id: str | None = None

    @property
    def topic(self) -> str:
        return normalize_topic(self.raw)

    @property
    def placeholder(self) -> bool:
        return is_placeholder(self.raw)

    def to_match(self) -> TopicMatch:
        return TopicMatch(topic=self.topic, raw=self.raw, client_type=self.client_type)

    @classmethod
    def from_edge(cls, space_id: str, edge: CrossRepoEdge) -> TopicUse | None:
        """Rebuild the record from the space's own persisted edge - the re-link input."""
        if edge.edge_type not in QUEUE_EDGE_TYPES or not isinstance(edge.match, TopicMatch):
            return None
        direction: Direction = "EMITS" if edge.edge_type == "EMITS" else "SUBSCRIBES"
        return cls(
            space_id=space_id,
            caller_qualified_name=edge.from_id.split("::", 1)[-1],
            direction=direction,
            raw=edge.match.raw or edge.match.topic,
            client_type=edge.match.client_type or "",
            caller_component_id=edge.from_id,
        )


@dataclass
class TopicLinkResult:
    edges: list[CrossRepoEdge]
    statistics: dict[str, int]
    #: ``(topic, [declaring spaces])`` per topic more than one sibling declares.
    ambiguous: list[tuple[str, list[str]]] = field(default_factory=list)


class TopicLinker:
    """Resolve a space's topic uses against the topics its siblings declare."""

    def __init__(
        self,
        uses: Iterable[TopicUse],
        declarations: Mapping[str, SpaceDeclarations],
        load_components: Callable[[str], Iterable[Component]],
        owner_space_id: str | None = None,
    ) -> None:
        self._uses = list(uses)
        self._declarations = dict(declarations)
        self._load = load_components
        self._owner = owner_space_id
        self._resources: dict[str, list[Component]] = {}

    def _by_topic(self) -> dict[str, list[str]]:
        index: dict[str, list[str]] = {}
        for space_id, declared in sorted(self._declarations.items()):
            if space_id == self._owner or declared.kind == "docs":
                continue
            for topic in declared.topics:
                index.setdefault(topic, []).append(space_id)
        return index

    def _declaring_resource(self, space_id: str, topic: str) -> Component | None:
        """The resource in ``space_id`` whose ``declares["topic"]`` names ``topic``."""
        if space_id not in self._resources:
            self._resources[space_id] = sorted(
                (c for c in self._load(space_id) if c.declares and c.declares.get("topic")),
                key=lambda c: c.id,
            )
        for component in self._resources[space_id]:
            if topic in (component.declares or {}).get("topic", []):
                return component
        return None

    def link(self) -> TopicLinkResult:
        stats = {
            "topic_uses": len(self._uses),
            "emits_resolved": 0,
            "subscribes_resolved": 0,
            "topic_edges_pending": 0,
            "topic_placeholders": 0,
        }
        result = TopicLinkResult(edges=[], statistics=stats)
        by_topic = self._by_topic()
        for use in self._uses:
            from_id = use.caller_component_id or f"{use.space_id}::{use.caller_qualified_name}"
            match = use.to_match()
            if use.placeholder:
                stats["topic_placeholders"] += 1
                stats["topic_edges_pending"] += 1
                result.edges.append(
                    _pending(
                        from_id,
                        use.direction,
                        match,
                        f"pending: topic {use.raw} is not a literal (unresolved value)",
                    )
                )
                continue
            candidates = by_topic.get(use.topic, [])
            if not candidates:
                stats["topic_edges_pending"] += 1
                result.edges.append(
                    _pending(
                        from_id,
                        use.direction,
                        match,
                        f"pending: no space in scope declares topic {use.topic}",
                    )
                )
                continue
            ordered = sorted(candidates)
            chosen = ordered[0]
            if len(ordered) > 1:
                result.ambiguous.append((use.topic, ordered))
            resource = self._declaring_resource(chosen, use.topic)
            if resource is None:
                stats["topic_edges_pending"] += 1
                result.edges.append(
                    _pending(
                        from_id,
                        use.direction,
                        match,
                        f"pending: {chosen} declares topic {use.topic} but no resource carries it",
                    )
                )
                continue
            stats["emits_resolved" if use.direction == "EMITS" else "subscribes_resolved"] += 1
            result.edges.append(
                CrossRepoEdge(
                    from_id=from_id,
                    to_id=resource.id,
                    edge_type=use.direction,
                    match=match,
                    confidence=0.7 if len(ordered) > 1 else 1.0,
                    source="ast",
                    evidence=(
                        f"{use.direction.lower()} {use.topic} via {use.client_type} -> "
                        f"{chosen} ({resource.qualified_name}); as written: {use.raw}"
                    ),
                )
            )
        logger.info(
            "Queue linking: %d/%d use(s) resolved (%d emits, %d subscribes), %d pending "
            "of which %d placeholder(s)",
            stats["emits_resolved"] + stats["subscribes_resolved"],
            stats["topic_uses"],
            stats["emits_resolved"],
            stats["subscribes_resolved"],
            stats["topic_edges_pending"],
            stats["topic_placeholders"],
        )
        return result


def _pending(from_id: str, direction: Direction, match: TopicMatch, evidence: str) -> CrossRepoEdge:
    return CrossRepoEdge(
        from_id=from_id,
        to_id=None,
        edge_type=direction,
        match=match,
        confidence=0.0,
        source="ast",
        evidence=evidence,
    )
