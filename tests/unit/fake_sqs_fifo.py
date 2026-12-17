"""An in-memory SQS FIFO queue with the group semantics the link queue relies on.

The transport's whole correctness argument is "the FIFO group is the per-space
exclusion", so a fake that merely stores messages would let every test pass
vacuously. This one models the parts of SQS FIFO that argument rests on:

* **Group lock.** While any message of a ``MessageGroupId`` is in flight
  (received, not deleted, visibility not expired), nothing else from that group
  is delivered. Other groups are unaffected - that is the per-space parallelism.
* **Order within a group.** A receive returns a group's messages from its head,
  consecutively, and never skips one.
* **Visibility timeout.** An in-flight message that is not deleted before its
  timeout becomes visible again at the head of its group - a consumer that dies
  mid-step is recovered by redelivery.
* **Redrive.** ``ApproximateReceiveCount`` counts receives; a message about to be
  received for the ``max_receive_count + 1``-th time moves to the DLQ instead.
* **Deduplication.** ``ContentBasedDeduplication`` is off, so every send must
  carry a ``MessageDeduplicationId``; a repeat within five minutes is accepted
  and dropped, as SQS does.
* **``SentTimestamp``**, epoch milliseconds as a string, from the injected clock.

Only the calls the transport and the tests make are implemented, with boto3's
request and response shapes.
"""

from __future__ import annotations

import itertools
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

DEDUP_WINDOW_SECONDS = 300.0


class FakeSqsError(Exception):
    """What boto3 would raise as a ClientError for a malformed request."""


@dataclass
class _Message:
    message_id: str
    body: str
    group_id: str
    dedup_id: str
    sent_at: float
    receive_count: int = 0
    receipt_handle: Optional[str] = None
    invisible_until: float = 0.0

    def in_flight(self, now: float) -> bool:
        return self.receipt_handle is not None and now < self.invisible_until


@dataclass
class FakeFifoQueue:
    url: str
    visibility_timeout: float
    max_receive_count: Optional[int] = None
    dlq: Optional["FakeFifoQueue"] = None
    messages: List[_Message] = field(default_factory=list)
    #: dedup id -> (first send time, message id) for the five-minute window.
    dedup: Dict[str, tuple] = field(default_factory=dict)


class FakeSqsFifo:
    """A boto3-shaped SQS client over any number of FIFO queues."""

    def __init__(self, clock: Callable[[], float] = time.time) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._queues: Dict[str, FakeFifoQueue] = {}
        self._handles = itertools.count(1)
        #: Every receive that returned at least one message, for assertions.
        self.receive_calls = 0
        #: Deletes whose receipt handle was no longer current (the message was
        #: redelivered to someone else, or is already gone).
        self.stale_deletes = 0

    def create_queue(self, url: str, *, visibility_timeout: float = 30.0,
        max_receive_count: Optional[int] = None, dlq_url: Optional[str] = None,
    ) -> FakeFifoQueue:
        if not url.endswith(".fifo"):
            raise FakeSqsError("a FIFO queue name must end in .fifo")
        queue = FakeFifoQueue(url=url, visibility_timeout=visibility_timeout,
            max_receive_count=max_receive_count,
            dlq=self._queues[dlq_url] if dlq_url else None,
        )
        self._queues[url] = queue
        return queue

    def queue(self, url: str) -> FakeFifoQueue:
        return self._queues[url]

    # --- send ------------------------------------------------------------

    def _send(self, queue: FakeFifoQueue, body: str, group_id: Optional[str],
        dedup_id: Optional[str], now: float,
    ) -> str:
        if not group_id:
            raise FakeSqsError("MessageGroupId is required for a FIFO queue")
        if not dedup_id:
            raise FakeSqsError("MessageDeduplicationId is required: ContentBasedDeduplication is off"
            )
        for key, (at, _) in list(queue.dedup.items()):
            if now - at >= DEDUP_WINDOW_SECONDS:
                del queue.dedup[key]
        if dedup_id in queue.dedup:
            return queue.dedup[dedup_id][1]
        message = _Message(message_id=str(uuid.uuid4()), body=body, group_id=group_id,
            dedup_id=dedup_id, sent_at=now,
        )
        queue.messages.append(message)
        queue.dedup[dedup_id] = (now, message.message_id)
        return message.message_id

    def send_message(self, *, QueueUrl: str, MessageBody: str, MessageGroupId: str = None,
        MessageDeduplicationId: str = None,
    ) -> dict:
        with self._lock:
            message_id = self._send(self._queues[QueueUrl], MessageBody, MessageGroupId,
                MessageDeduplicationId, self._clock(),
            )
        return {"MessageId": message_id}

    def send_message_batch(self, *, QueueUrl: str, Entries: List[dict]) -> dict:
        if not 1 <= len(Entries) <= 10:
            raise FakeSqsError("a batch carries 1 to 10 entries")
        if len({entry["Id"] for entry in Entries}) != len(Entries):
            raise FakeSqsError("batch entry ids must be distinct")
        successful = []
        with self._lock:
            now = self._clock()
            queue = self._queues[QueueUrl]
            for entry in Entries:
                message_id = self._send(queue, entry["MessageBody"], entry.get("MessageGroupId"),
                    entry.get("MessageDeduplicationId"), now,
                )
                successful.append({"Id": entry["Id"], "MessageId": message_id})
        return {"Successful": successful, "Failed": []}

    # --- receive ---------------------------------------------------------

    def receive_message(self, *, QueueUrl: str, MaxNumberOfMessages: int = 1,
        VisibilityTimeout: Optional[float] = None,
        AttributeNames: Optional[List[str]] = None,
    ) -> dict:
        """Return up to ``MaxNumberOfMessages`` from unlocked groups, head first.

        Groups are served in the order of their oldest available message, and a
        group contributes consecutive messages from its head. A group any of
        whose messages is in flight contributes nothing - that is the lock.
        """
        with self._lock:
            now = self._clock()
            queue = self._queues[QueueUrl]
            timeout = queue.visibility_timeout if VisibilityTimeout is None else VisibilityTimeout
            self._redrive(queue, now)
            locked = {m.group_id for m in queue.messages if m.in_flight(now)}
            picked: List[_Message] = []
            seen_groups: List[str] = []
            for message in queue.messages:
                if message.group_id not in seen_groups:
                    seen_groups.append(message.group_id)
            for group_id in seen_groups:
                if group_id in locked:
                    continue
                for message in queue.messages:
                    if len(picked) >= MaxNumberOfMessages:
                        break
                    if message.group_id == group_id:
                        picked.append(message)
                if len(picked) >= MaxNumberOfMessages:
                    break
            out = []
            for message in picked:
                message.receive_count += 1
                message.receipt_handle = f"rh-{next(self._handles)}"
                message.invisible_until = now + timeout
                out.append({
                    "MessageId": message.message_id,
                    "ReceiptHandle": message.receipt_handle,
                    "Body": message.body,
                    "Attributes": {
                        "SentTimestamp": str(int(message.sent_at * 1000)),
                        "ApproximateReceiveCount": str(message.receive_count),
                        "MessageGroupId": message.group_id,
                        "MessageDeduplicationId": message.dedup_id,
                    },
                })
            if out:
                self.receive_calls += 1
        return {"Messages": out} if out else {}

    def _redrive(self, queue: FakeFifoQueue, now: float) -> None:
        """Move visible messages that already used every receive to the DLQ.

        SQS applies the redrive on the receive that would exceed
        ``maxReceiveCount``, so a message is only ever moved when it is visible
        again - never while a consumer still holds it.
        """
        if queue.max_receive_count is None or queue.dlq is None:
            return
        keep = []
        for message in queue.messages:
            if (not message.in_flight(now)
                    and message.receive_count >= queue.max_receive_count):
                message.receipt_handle = None
                message.receive_count = 0
                queue.dlq.messages.append(message)
            else:
                keep.append(message)
        queue.messages = keep

    # --- delete / visibility --------------------------------------------

    def _current(self, queue: FakeFifoQueue, handle: str) -> Optional[_Message]:
        for message in queue.messages:
            if message.receipt_handle == handle:
                return message
        return None

    def delete_message(self, *, QueueUrl: str, ReceiptHandle: str) -> dict:
        with self._lock:
            queue = self._queues[QueueUrl]
            message = self._current(queue, ReceiptHandle)
            if message is None:
                self.stale_deletes += 1
            else:
                queue.messages.remove(message)
        return {}

    def change_message_visibility(self, *, QueueUrl: str, ReceiptHandle: str,
        VisibilityTimeout: float,
    ) -> dict:
        with self._lock:
            message = self._current(self._queues[QueueUrl], ReceiptHandle)
            if message is not None:
                message.invisible_until = self._clock() + VisibilityTimeout
        return {}

    # --- inspection ------------------------------------------------------

    def depth(self, url: str) -> int:
        """Messages not yet deleted, in flight or not."""
        with self._lock:
            return len(self._queues[url].messages)
