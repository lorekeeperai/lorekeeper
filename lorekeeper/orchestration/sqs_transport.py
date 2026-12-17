"""Per-space link steps on an SQS FIFO queue.

The in-process :class:`~lorekeeper.orchestration.triggers.ReconcileQueue`
coalesces only the events published into one instance, and every ingest builds
its own, so N parallel ingests ran N uncoordinated passes - each running other
spaces' link steps in its own process, two of them free to overlap on one
space. Two rules make reconciliation hold across processes and machines:

* **One link step per space at a time, from read to save.** Here that is the
  FIFO group: every message for a space carries ``MessageGroupId = space_id``,
  and SQS delivers nothing else from a group while one of its messages is in
  flight. Different groups are delivered concurrently, so spaces still link in
  parallel. No lock object exists anywhere - the queue is the exclusion.
* **No ingest runs another space's link step.** An ingest publishes one message
  per member it offers the event to and exits; the member's own consumer does
  the rest, from S3 alone.

The fan-out moves from the pass to the publisher, but the candidate set and the
self-ignore do not change: candidates are computed exactly as
``ReconcileQueue._run_pass`` computes them, and the member that sourced the
event gets no message. Registration stays with the member: the
consumer derives the scope with :func:`scope_for_member` and asks ``registers``
before linking, so a message is an offer, never an instruction.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Sequence

from lorekeeper.orchestration.triggers import (EventTransport,
    HyperspaceEvent,
    LinkJob,
    Registration,
    ReExamineScope,
    scope_for_member,
)

logger = logging.getLogger(__name__)

#: SendMessageBatch's hard limit.
SQS_BATCH_LIMIT = 10


def encode_message(space_id: str, event: HyperspaceEvent) -> str:
    """The body of one per-member message: the member and the whole event.

    The whole event rather than a precomputed scope, so the consumer derives the
    scope itself - which keeps "a member registers itself" true on this
    transport as well.
    """
    return json.dumps({"space_id": space_id,
            "event": {
                "name": event.name,
                "hyperspace_id": event.hyperspace_id,
                "source": event.source,
                "added": sorted(event.added),
                "removed": sorted(event.removed),
            },
        }, sort_keys=True,
    )


def decode_message(body: str) -> tuple:
    """``(space_id, HyperspaceEvent)`` from a body; raises on a malformed one."""
    payload = json.loads(body)
    raw = payload["event"]
    event = HyperspaceEvent(name=raw["name"],
        hyperspace_id=raw["hyperspace_id"],
        source=raw["source"],
        added=frozenset(raw.get("added") or ()),
        removed=frozenset(raw.get("removed") or ()),
    )
    space_id = payload["space_id"]
    if not isinstance(space_id, str) or not space_id:
        raise ValueError("message names no space")
    return space_id, event


class SqsFifoTransport(EventTransport):
    """Publish an event as one FIFO message per member offered it.

    ``MessageDeduplicationId`` is a fresh uuid per message, deliberately not
    derived from the content: two ingests of one sibling publish identical
    events, and both must reach the member - the second may carry routes the
    first did not. Coalescing is the consumer's job (one step covers every
    message sent before it started), not the queue's.
    """

    def __init__(self,
        *,
        sqs_client: Any,
        queue_url: str,
        members_of: Callable[[str], Sequence[str]],
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._sqs = sqs_client
        self._queue_url = queue_url
        self._members_of = members_of
        self._clock = clock
        #: Messages sent over this transport's life - one per link step offered.
        self.sent_count = 0

    def candidates(self, event: HyperspaceEvent) -> List[str]:
        """Who is offered ``event``: members plus the spaces it names, minus its source.

        The named half matters for a ``membership-changed``: a space in
        ``removed`` is no longer a member, and it is the only writer that can
        retract the edges its lost membership scoped.
        """
        named = sorted({*event.added, *event.removed})
        ordered = dict.fromkeys([*self._members_of(event.hyperspace_id), *named])
        return [space_id for space_id in ordered if space_id != event.source]

    def publish(self, event: HyperspaceEvent) -> Registration:
        targets = self.candidates(event)
        for start in range(0, len(targets), SQS_BATCH_LIMIT):
            chunk = targets[start:start + SQS_BATCH_LIMIT]
            response = self._sqs.send_message_batch(QueueUrl=self._queue_url,
                Entries=[{
                        "Id": str(i),
                        "MessageBody": encode_message(space_id, event),
                        "MessageGroupId": space_id,
                        "MessageDeduplicationId": uuid.uuid4().hex,
                    }
                    for i, space_id in enumerate(chunk)
                ],
            )
            failed = response.get("Failed") or []
            self.sent_count += len(chunk) - len(failed)
            if failed:
                # A message that never reached the queue is a link step that
                # never runs; the caller must hear about it, not a log line.
                names = [chunk[int(entry["Id"])] for entry in failed]
                raise RuntimeError(f"could not queue link steps for {', '.join(names)} "
                    f"({event.describe()}): {failed[0].get('Message') or failed[0].get('Code')}"
                )
        logger.debug("Queued %d link step(s) for %s", len(targets), event.describe())
        return Registration(event, True, f"queued {len(targets)} link step(s)")


@dataclass
class ConsumerResult:
    """What one :meth:`LinkStepConsumer.handle` call did.

    ``batch_item_failures`` holds message ids the queue must deliver again:
    every message of a space whose step failed, and any malformed message.
    ``acknowledged`` is every other message, which a step covered and which is
    deleted.
    """

    linked: List[LinkJob] = field(default_factory=list)
    declined: List[str] = field(default_factory=list)
    failed: List[LinkJob] = field(default_factory=list)
    batch_item_failures: List[str] = field(default_factory=list)
    acknowledged: List[str] = field(default_factory=list)


class LinkStepConsumer:
    """Run one link step per space for a Lambda batch of queued offers.

    The FIFO group already guarantees no other consumer holds this space, so a
    step here is the only one running for it. What the consumer adds is the
    coalescing: all of a space's messages in the batch fold into **one** scope
    (their union, via :func:`scope_for_member`) and **one** link call.

    Every message in a batch was sent before the batch was received, hence
    before the step started, so the step covers all of them and all are
    acknowledged. Handing one back instead would not retry it soon: a reported
    failure waits out the whole visibility timeout and counts toward
    ``maxReceiveCount``, so a busy space would be dead-lettered by deferrals
    alone. Only a failed step or a malformed message is reported back.
    """

    def __init__(self,
        *,
        registers: Callable[[str, ReExamineScope], bool],
        link: Callable[[str], object],
    ) -> None:
        self._registers = registers
        self._link = link

    def handle(self, messages: Sequence[Mapping[str, Any]]) -> ConsumerResult:
        result = ConsumerResult()
        by_space: Dict[str, List[tuple]] = {}
        for record in messages:
            message_id, body = record["messageId"], record["body"]
            attributes = record.get("attributes") or {}
            try:
                space_id, event = decode_message(body)
                # Lambda always sets SentTimestamp; a record without one is malformed.
                int(attributes["SentTimestamp"])
            except (ValueError, KeyError, TypeError) as exc:
                # Handed back so the redrive policy parks it in the DLQ; dropping
                # it would lose an offer silently.
                logger.warning("Malformed link-step message %s: %s", message_id, exc)
                result.batch_item_failures.append(message_id)
                continue
            by_space.setdefault(space_id, []).append((message_id, event))

        for space_id, entries in by_space.items():
            self._step(space_id, entries, result)
        return result

    def _step(self, space_id: str, entries: List[tuple], result: ConsumerResult) -> None:
        ids = [message_id for message_id, _ in entries]
        scope = scope_for_member(space_id, [event for _, event in entries])
        try:
            registered = not scope.empty and self._registers(space_id, scope)
            if registered:
                job = LinkJob(space_id, True, result=self._link(space_id))
        except BaseException as exc:  # noqa: BLE001 - a failed step is data
            logger.warning("Link step failed for %s: %s", space_id, exc)
            result.failed.append(LinkJob(space_id, False, error=str(exc) or type(exc).__name__))
            result.batch_item_failures.extend(ids)
            return

        if registered:
            result.linked.append(job)
        else:
            result.declined.append(space_id)
        result.acknowledged.extend(ids)
