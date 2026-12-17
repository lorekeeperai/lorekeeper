"""Per-space link steps on SQS FIFO: transport, consumer, template.

Everything runs against :mod:`tests.unit.fake_sqs_fifo`, which models the FIFO
group lock, visibility timeout, redrive and deduplication - the properties the
transport's correctness rests on. The concurrency test is the discriminating
one: its ``link`` callable records how many steps run per space at once, so a
queue without the group lock (or a consumer that split a group across threads)
shows up as a peak above 1.
"""

import json
import threading
import time
from pathlib import Path

import pytest
import yaml

from lorekeeper.orchestration import lambda_handler
from lorekeeper.orchestration.sqs_transport import (ConsumerResult,
    LinkStepConsumer,
    SqsFifoTransport,
    decode_message,
    encode_message,
)
from lorekeeper.orchestration.triggers import (ingestion_completed_event,
    membership_changed_event,
)
from tests.unit.fake_sqs_fifo import FakeSqsFifo

QUEUE = "https://sqs.example/queue/link-steps.fifo"
DLQ = "https://sqs.example/queue/link-steps-dlq.fifo"
TEMPLATE = Path(__file__).resolve().parents[2] / "deploy" / "lorekeeper.yaml"


class ManualClock:
    def __init__(self, now: float = 1_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _members(mapping):
    return lambda hyperspace_id: list(mapping.get(hyperspace_id, ()))


def _bodies(sqs, url=QUEUE):
    return [json.loads(m.body) for m in sqs.queue(url).messages]


# --- publish -------------------------------------------------------------


def test_publish_fans_out_one_message_per_member_except_the_source():
    sqs = FakeSqsFifo()
    sqs.create_queue(QUEUE)
    members = ["a", "b", "c", "d", "e"]
    transport = SqsFifoTransport(sqs_client=sqs, queue_url=QUEUE,
        members_of=_members({"hs": members}),
    )

    registration = transport.publish(ingestion_completed_event("hs", "c"))

    assert registration.accepted
    messages = sqs.queue(QUEUE).messages
    assert len(messages) == 4
    assert [m.group_id for m in messages] == ["a", "b", "d", "e"]
    assert [json.loads(m.body)["space_id"] for m in messages] == ["a", "b", "d", "e"]
    assert len({m.dedup_id for m in messages}) == 4
    assert all(json.loads(m.body)["event"] == {"name": "ingestion-completed",
            "hyperspace_id": "hs", "source": "c", "added": [], "removed": []}
        for m in messages
    )


def test_membership_change_offers_the_removed_space_too():
    """A departed space is the only writer that can retract its shard, so it gets a message."""
    sqs = FakeSqsFifo()
    sqs.create_queue(QUEUE)
    transport = SqsFifoTransport(sqs_client=sqs, queue_url=QUEUE,
        members_of=_members({"hs": ["a", "b"]}),
    )

    transport.publish(membership_changed_event("hs", removed=["gone"], added=["b"]))

    assert [b["space_id"] for b in _bodies(sqs)] == ["a", "b", "gone"]


class RecordingSqs(FakeSqsFifo):
    def __init__(self):
        super().__init__()
        self.batch_sizes = []

    def send_message_batch(self, *, QueueUrl, Entries):
        self.batch_sizes.append(len(Entries))
        return super().send_message_batch(QueueUrl=QueueUrl, Entries=Entries)


def test_publish_batches_in_tens():
    sqs = RecordingSqs()
    sqs.create_queue(QUEUE)
    members = [f"s{i:02d}" for i in range(24)]
    transport = SqsFifoTransport(sqs_client=sqs, queue_url=QUEUE,
        members_of=_members({"hs": members}),
    )

    transport.publish(ingestion_completed_event("hs", "s00"))

    assert sqs.batch_sizes == [10, 10, 3]
    assert transport.sent_count == 23
    assert sorted(m.group_id for m in sqs.queue(QUEUE).messages) == members[1:]


def test_identical_events_are_not_deduplicated_by_the_queue():
    """Two ingests of one sibling publish equal events; both must reach the member."""
    sqs = FakeSqsFifo()
    sqs.create_queue(QUEUE)
    transport = SqsFifoTransport(sqs_client=sqs, queue_url=QUEUE,
        members_of=_members({"hs": ["a", "b"]}),
    )
    transport.publish(ingestion_completed_event("hs", "a"))
    transport.publish(ingestion_completed_event("hs", "a"))
    assert sqs.depth(QUEUE) == 2


def test_a_rejected_batch_entry_is_an_error_not_a_log_line():
    class Rejecting(FakeSqsFifo):
        def send_message_batch(self, *, QueueUrl, Entries):
            return {"Successful": [], "Failed": [{"Id": "0", "Code": "Throttled", "Message": "slow down"}]}

    transport = SqsFifoTransport(sqs_client=Rejecting(), queue_url=QUEUE,
        members_of=_members({"hs": ["a", "b"]}),
    )
    with pytest.raises(RuntimeError, match="b"):
        transport.publish(ingestion_completed_event("hs", "a"))


def test_message_round_trips():
    event = membership_changed_event("hs", added=["x"], removed=["y"])
    assert decode_message(encode_message("x", event)) == ("x", event)


# --- the fake itself -------------------------------------------------------


def test_fake_holds_a_group_while_one_of_its_messages_is_in_flight():
    clock = ManualClock()
    sqs = FakeSqsFifo(clock=clock)
    sqs.create_queue(QUEUE, visibility_timeout=30)
    for i, group in enumerate(["a", "a", "b"]):
        sqs.send_message(QueueUrl=QUEUE, MessageBody=str(i), MessageGroupId=group,
            MessageDeduplicationId=f"d{i}",
        )

    first = sqs.receive_message(QueueUrl=QUEUE, MaxNumberOfMessages=1)["Messages"]
    assert [m["Body"] for m in first] == ["0"]
    # Group a is locked by message 0, so only b is deliverable.
    second = sqs.receive_message(QueueUrl=QUEUE, MaxNumberOfMessages=10)["Messages"]
    assert [m["Body"] for m in second] == ["2"]
    assert sqs.receive_message(QueueUrl=QUEUE, MaxNumberOfMessages=10) == {}

    sqs.delete_message(QueueUrl=QUEUE, ReceiptHandle=first[0]["ReceiptHandle"])
    third = sqs.receive_message(QueueUrl=QUEUE)["Messages"]
    assert [m["Body"] for m in third] == ["1"]
    assert third[0]["Attributes"]["SentTimestamp"] == str(int(clock.now * 1000))


def test_fake_deduplicates_within_five_minutes_only():
    clock = ManualClock()
    sqs = FakeSqsFifo(clock=clock)
    sqs.create_queue(QUEUE)
    send = lambda: sqs.send_message(QueueUrl=QUEUE, MessageBody="x", MessageGroupId="a",
        MessageDeduplicationId="same",
    )
    send()
    clock.advance(299)
    send()
    assert sqs.depth(QUEUE) == 1
    clock.advance(2)
    send()
    assert sqs.depth(QUEUE) == 2


# --- consumer --------------------------------------------------------------


def _publish(sqs, transport_members, events, clock=time.time):
    transport = SqsFifoTransport(sqs_client=sqs, queue_url=QUEUE,
        members_of=_members(transport_members), clock=clock,
    )
    for event in events:
        transport.publish(event)


def _lambda_round(consumer, sqs, url=QUEUE, max_messages=10):
    """One Lambda invocation: receive, handle, delete what was acknowledged.

    A reported batch item failure is left in flight, exactly as the event
    source mapping leaves it: visible again only after the visibility timeout.
    Returns None when nothing was delivered - the mapping invokes nothing.
    """
    records = sqs.receive_message(QueueUrl=url, MaxNumberOfMessages=max_messages).get("Messages") or []
    if not records:
        return None
    result = consumer.handle([{"messageId": r["MessageId"], "body": r["Body"],
            "attributes": r["Attributes"]} for r in records]
    )
    handles = {r["MessageId"]: r["ReceiptHandle"] for r in records}
    for message_id in result.acknowledged:
        sqs.delete_message(QueueUrl=url, ReceiptHandle=handles[message_id])
    return result


def test_coalescing_ten_messages_for_one_space_cost_one_link_step():
    clock = ManualClock()
    sqs = FakeSqsFifo(clock=clock)
    sqs.create_queue(QUEUE, visibility_timeout=60)
    sources = [f"s{i}" for i in range(10)]
    transport = SqsFifoTransport(sqs_client=sqs, queue_url=QUEUE,
        members_of=lambda _: ["target"],
    )
    for source in sources:
        transport.publish(ingestion_completed_event("hs", source))
    assert sqs.depth(QUEUE) == 10

    scopes, links = [], []
    consumer = LinkStepConsumer(registers=lambda sid, scope: scopes.append((sid, scope)) or True,
        link=lambda sid: links.append(sid) or "ok",
    )
    clock.advance(10)
    result = _lambda_round(consumer, sqs)

    assert links == ["target"]
    assert len(result.acknowledged) == 10
    assert result.batch_item_failures == []
    assert sqs.depth(QUEUE) == 0
    # One registration over the union of all ten events' scopes.
    assert len(scopes) == 1
    assert scopes[0][1].pending and scopes[0][1].into_spaces == frozenset(sources)


def test_lambda_path_acknowledges_a_message_sent_just_before_the_batch():
    """Received means sent before the step started, so the step covers it.

    Handing it back would cost a whole visibility timeout and a receive count.
    """
    clock = ManualClock()
    sqs = FakeSqsFifo(clock=clock)
    sqs.create_queue(QUEUE, visibility_timeout=60)
    transport = SqsFifoTransport(sqs_client=sqs, queue_url=QUEUE,
        members_of=lambda _: ["target"],
    )
    transport.publish(ingestion_completed_event("hs", "early"))
    clock.advance(20)
    transport.publish(ingestion_completed_event("hs", "late"))  # a second before the receive
    clock.advance(1)

    links = []
    consumer = LinkStepConsumer(registers=lambda sid, scope: True,
        link=lambda sid: links.append(sid),
    )
    result = _lambda_round(consumer, sqs)

    assert links == ["target"]
    assert len(result.acknowledged) == 2 and result.batch_item_failures == []
    assert sqs.depth(QUEUE) == 0


def test_a_busy_space_is_never_dead_lettered_by_its_own_traffic():
    """Six consecutive Lambda batches for one space, each with offers sent a
    second before the receive: every batch links once and is fully acknowledged,
    so nothing accrues receive counts toward the redrive."""
    clock = ManualClock()
    sqs = FakeSqsFifo(clock=clock)
    sqs.create_queue(DLQ)
    sqs.create_queue(QUEUE, visibility_timeout=60, max_receive_count=5, dlq_url=DLQ)
    transport = SqsFifoTransport(sqs_client=sqs, queue_url=QUEUE,
        members_of=lambda _: ["busy"],
    )
    links = []
    consumer = LinkStepConsumer(registers=lambda sid, scope: True,
        link=lambda sid: links.append(sid),
    )
    for round_no in range(6):
        transport.publish(ingestion_completed_event("hs", f"a{round_no}"))
        transport.publish(ingestion_completed_event("hs", f"b{round_no}"))
        clock.advance(1)
        result = _lambda_round(consumer, sqs)
        assert result.batch_item_failures == [] and len(result.acknowledged) == 2
        clock.advance(61)

    assert links == ["busy"] * 6
    assert sqs.depth(QUEUE) == 0 and sqs.depth(DLQ) == 0


def test_a_declining_member_acknowledges_without_linking():
    clock = ManualClock()
    sqs = FakeSqsFifo(clock=clock)
    sqs.create_queue(QUEUE)
    _publish(sqs, {"hs": ["a", "b"]}, [ingestion_completed_event("hs", "a")], clock)
    links = []
    consumer = LinkStepConsumer(registers=lambda sid, scope: False,
        link=lambda sid: links.append(sid),
    )
    clock.advance(10)
    result = _lambda_round(consumer, sqs)
    assert links == [] and result.declined == ["b"]
    assert sqs.depth(QUEUE) == 0


def test_a_member_never_acts_on_an_event_it_sourced_even_if_offered_one():
    clock = ManualClock()
    registered = []
    consumer = LinkStepConsumer(registers=lambda sid, scope: registered.append(sid) or True,
        link=lambda sid: pytest.fail("the source must not link"),
    )
    body = encode_message("a", ingestion_completed_event("hs", "a"))
    result = consumer.handle([{"messageId": "m1", "body": body,
            "attributes": {"SentTimestamp": str(int((clock.now - 60) * 1000))}}]
    )
    assert registered == [] and result.declined == ["a"] and result.acknowledged == ["m1"]


def test_a_malformed_message_is_handed_back_not_dropped():
    consumer = LinkStepConsumer(registers=lambda sid, scope: True, link=lambda sid: None)
    result = consumer.handle([{"messageId": "bad", "body": "{}", "attributes": {"SentTimestamp": "1"}}])
    assert result.batch_item_failures == ["bad"] and result.acknowledged == []


def test_a_failing_step_fails_only_its_own_space():
    clock = ManualClock()
    consumer = LinkStepConsumer(registers=lambda sid, scope: True,
        link=lambda sid: (_ for _ in ()).throw(RuntimeError("boom")) if sid == "a" else "ok",
    )
    sent = str(int((clock.now - 60) * 1000))
    records = [{"messageId": f"{sid}{i}", "attributes": {"SentTimestamp": sent},
            "body": encode_message(sid, ingestion_completed_event("hs", f"src{i}"))}
        for sid in ("a", "b") for i in range(2)
    ]
    result = consumer.handle(records)
    assert [job.space_id for job in result.failed] == ["a"] and result.failed[0].error == "boom"
    assert [job.space_id for job in result.linked] == ["b"]
    assert sorted(result.batch_item_failures) == ["a0", "a1"]
    assert sorted(result.acknowledged) == ["b0", "b1"]


def test_a_consumer_killed_mid_step_is_recovered_by_redelivery():
    clock = ManualClock()
    sqs = FakeSqsFifo(clock=clock)
    sqs.create_queue(DLQ)
    sqs.create_queue(QUEUE, visibility_timeout=60, max_receive_count=3, dlq_url=DLQ)
    _publish(sqs, {"hs": ["a", "b"]}, [ingestion_completed_event("hs", "a")], clock)

    calls = []

    def link(space_id):
        calls.append(space_id)
        if len(calls) == 1:
            raise RuntimeError("killed mid-step")
        return "ok"

    consumer = LinkStepConsumer(registers=lambda sid, scope: True, link=link)
    clock.advance(10)
    first = _lambda_round(consumer, sqs)
    assert first.failed and len(first.batch_item_failures) == 1

    # Still invisible: nobody else can take space b's group before the timeout.
    clock.advance(30)
    assert _lambda_round(consumer, sqs) is None
    assert sqs.depth(QUEUE) == 1

    clock.advance(31)
    second = _lambda_round(consumer, sqs)
    assert [job.space_id for job in second.linked] == ["b"]
    assert sqs.depth(QUEUE) == 0 and sqs.depth(DLQ) == 0


def test_a_step_that_keeps_failing_lands_in_the_dlq_after_max_receive_count():
    clock = ManualClock()
    sqs = FakeSqsFifo(clock=clock)
    sqs.create_queue(DLQ)
    sqs.create_queue(QUEUE, visibility_timeout=60, max_receive_count=3, dlq_url=DLQ)
    _publish(sqs, {"hs": ["a", "b", "c"]}, [ingestion_completed_event("hs", "a")], clock)

    def link(space_id):
        raise RuntimeError("always")

    consumer = LinkStepConsumer(registers=lambda sid, scope: True, link=link)
    clock.advance(10)
    for _ in range(3):
        result = _lambda_round(consumer, sqs)
        assert len(result.failed) == 2
        clock.advance(61)

    assert _lambda_round(consumer, sqs) is None
    assert sqs.depth(QUEUE) == 0
    assert sorted(json.loads(m.body)["space_id"] for m in sqs.queue(DLQ).messages) == ["b", "c"]


def test_concurrent_publishers_and_consumers_never_overlap_one_space():
    """N=6 ingests into one hyperspace, 4 consumer threads, real threads and clock.

    Asserts the three properties slice (d) is for: at most one link step per space
    at any instant, spaces linking in parallel, and every published offer ending
    acknowledged - none lost, none stranded in the DLQ.
    """
    sqs = FakeSqsFifo()
    sqs.create_queue(DLQ)
    sqs.create_queue(QUEUE, visibility_timeout=30, max_receive_count=5, dlq_url=DLQ)
    members = [f"s{i}" for i in range(6)]
    transport = SqsFifoTransport(sqs_client=sqs, queue_url=QUEUE,
        members_of=_members({"hs": members}),
    )

    lock = threading.Lock()
    running = {}
    peak_per_space = {}
    state = {"now": 0, "peak": 0}
    covered_sources = {sid: set() for sid in members}

    def registers(space_id, scope):
        with lock:
            covered_sources[space_id].update(scope.into_spaces)
        return True

    def link(space_id):
        with lock:
            running[space_id] = running.get(space_id, 0) + 1
            state["now"] += 1
            peak_per_space[space_id] = max(peak_per_space.get(space_id, 0), running[space_id])
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.02)
        with lock:
            running[space_id] -= 1
            state["now"] -= 1
        return "ok"

    consumer = LinkStepConsumer(registers=registers, link=link)
    publishing_done = threading.Event()
    acknowledged = []

    def publisher(source):
        time.sleep(0.005 * members.index(source))
        transport.publish(ingestion_completed_event("hs", source))

    deadline = time.monotonic() + 20

    def worker():
        # Bounded, so a queue that redelivers in-flight messages fails the test
        # instead of hanging it.
        while time.monotonic() < deadline:
            result = _lambda_round(consumer, sqs, max_messages=3)
            if result is not None:
                with lock:
                    acknowledged.extend(result.acknowledged)
                continue
            if publishing_done.is_set() and sqs.depth(QUEUE) == 0:
                return
            time.sleep(0.002)

    workers = [threading.Thread(target=worker) for _ in range(4)]
    for thread in workers:
        thread.start()
    publishers = [threading.Thread(target=publisher, args=(sid,)) for sid in members]
    for thread in publishers:
        thread.start()
    for thread in publishers:
        thread.join()
    publishing_done.set()
    for thread in workers:
        thread.join(timeout=30)
        assert not thread.is_alive()

    assert transport.sent_count == 30
    assert max(peak_per_space.values()) == 1
    assert state["peak"] > 1
    assert len(acknowledged) == 30 and len(set(acknowledged)) == 30
    assert sqs.depth(QUEUE) == 0 and sqs.depth(DLQ) == 0
    # Every member saw every sibling's completion through a registration, and
    # never its own.
    assert covered_sources == {sid: set(members) - {sid} for sid in members}


# --- lambda handler ---------------------------------------------------------


def test_handler_speaks_the_partial_batch_response_contract(monkeypatch):
    from lorekeeper import cli

    storage = object()
    monkeypatch.setattr(lambda_handler, "_storage", storage)
    seen = []
    caches = []

    def fake_registers(st, space_id, scope, reads=None):
        assert st is storage
        caches.append(reads)
        return True

    def fake_reconcile(st, space_id, reads=None):
        assert st is storage
        caches.append(reads)
        seen.append(space_id)
        if space_id == "bad":
            raise RuntimeError("no")
        return "ok"

    monkeypatch.setattr(cli, "_registers_for_pass", fake_registers)
    monkeypatch.setattr(cli, "_reconcile_space", fake_reconcile)
    sent = str(int((time.time() - 60) * 1000))
    records = [{"messageId": f"m-{sid}", "attributes": {"SentTimestamp": sent},
            "body": encode_message(sid, ingestion_completed_event("hs", "src"))}
        for sid in ("good", "bad")
    ]

    response = lambda_handler.handler({"Records": records}, None)

    assert seen == ["good", "bad"]
    assert response == {"batchItemFailures": [{"itemIdentifier": "m-bad"}]}
    # One sibling cache, shared by both callables and both steps of the batch.
    assert isinstance(caches[0], cli.SiblingReadCache)
    assert all(cache is caches[0] for cache in caches)

    lambda_handler.handler({"Records": records}, None)
    assert caches[-1] is not caches[0]


def test_one_invocation_reads_a_shared_sibling_once_and_the_next_reads_it_again(
    tmp_path, monkeypatch,
):
    """Real link steps over LocalStorage: two spaces in one batch both call
    ``users``, so its KB is opened by both steps. One cache per invocation makes
    that one read; a warm container's next invocation must read it again, not
    serve it from the last batch."""
    from lorekeeper.models.schema import Hyperspace
    from lorekeeper.storage.local_storage import LocalStorage
    from tests.unit.test_cli_link_queue import _Counting, _plant

    store = LocalStorage(tmp_path / "store")
    _plant(store, "users")
    _plant(store, "orders", calls_to=["users"])
    _plant(store, "cart", calls_to=["users"])
    store.write_hyperspace(Hyperspace(id="shop", name="Shop", space_ids=["users", "orders", "cart"]))
    counting = _Counting(store)
    monkeypatch.setattr(lambda_handler, "_storage", counting)

    sent = str(int((time.time() - 60) * 1000))
    records = [{"messageId": f"m-{sid}", "attributes": {"SentTimestamp": sent},
            "body": encode_message(sid, membership_changed_event("shop"))}
        for sid in ("orders", "cart")
    ]

    assert lambda_handler.handler({"Records": records}, None) == {"batchItemFailures": []}
    assert counting.kbs.get("users") == 1, counting.kbs
    for space_id in ("orders", "cart"):
        assert all(e.to_id for e in store.read_cross_repo_edges(space_id).edges), space_id

    assert lambda_handler.handler({"Records": records}, None) == {"batchItemFailures": []}
    assert counting.kbs.get("users") == 2, counting.kbs


def test_handler_refuses_to_run_without_a_bucket(monkeypatch):
    monkeypatch.setattr(lambda_handler, "_storage", None)
    with pytest.raises(RuntimeError, match="LOREKEEPER_S3_KB_BUCKET"):
        lambda_handler.handler({"Records": []}, None)


def test_consumer_result_defaults_are_independent():
    assert ConsumerResult().acknowledged is not ConsumerResult().acknowledged


# --- template ----------------------------------------------------------------


class _CfnLoader(yaml.SafeLoader):
    pass


_CfnLoader.add_multi_constructor("!", lambda loader, suffix, node: {suffix: (loader.construct_scalar(node) if isinstance(node, yaml.ScalarNode)
        else loader.construct_sequence(node) if isinstance(node, yaml.SequenceNode)
        else loader.construct_mapping(node))
})


def _load_template(text):
    loader = _CfnLoader(text)
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def _walk(node):
    yield node
    if isinstance(node, dict):
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def test_template_declares_the_queue_dlq_lambda_and_scoped_iam():
    template = _load_template(TEMPLATE.read_text())
    resources = template["Resources"]
    types = {res["Type"] for res in resources.values()}
    assert {"AWS::SQS::Queue", "AWS::Lambda::Function", "AWS::Lambda::EventSourceMapping",
        "AWS::IAM::Role"} <= types
    assert "AWS::Lambda::Url" not in types

    queue = resources["LinkStepQueue"]["Properties"]
    assert queue["FifoQueue"] is True and queue["ContentBasedDeduplication"] is False
    assert queue["RedrivePolicy"]["maxReceiveCount"] == {"Ref": "MaxReceiveCount"}
    assert resources["LinkStepDeadLetterQueue"]["Properties"]["FifoQueue"] is True
    mapping = resources["LinkStepEventSourceMapping"]["Properties"]
    assert mapping["FunctionResponseTypes"] == ["ReportBatchItemFailures"]
    assert (resources["LinkStepFunction"]["Properties"]["Handler"]
        == "lorekeeper.orchestration.lambda_handler.handler")
    # Visibility at six times the function timeout, as AWS recommends for SQS sources.
    params = template["Parameters"]
    assert params["VisibilityTimeoutSeconds"]["Default"] >= 6 * params["LinkStepTimeoutSeconds"]["Default"]

    statements = [s for node in _walk(template) if isinstance(node, dict) and "Statement" in node
        for s in node["Statement"] if "Principal" not in s  # the trust policy names no resource
    ]
    assert statements
    for statement in statements:
        assert statement["Resource"] != "*"
        actions = statement["Action"] if isinstance(statement["Action"], list) else [statement["Action"]]
        assert all(a != "*" and not a.endswith(":*") for a in actions)
        if any(a.startswith("s3:") for a in actions):
            # Scoped to the stack's own bucket resource, not a bare parameter.
            assert "KnowledgeBaseBucketResource" in json.dumps(statement["Resource"])


def test_template_holds_the_storage_retained_and_the_lambda_side_conditional():
    """One stack: buckets and index retained on delete, the Lambda gated on HasCode."""
    template = _load_template(TEMPLATE.read_text())
    resources = template["Resources"]

    storage = {name: res for name, res in resources.items()
        if res["Type"] in ("AWS::S3::Bucket", "AWS::S3Vectors::VectorBucket", "AWS::S3Vectors::Index")}
    assert {res["Type"] for res in storage.values()} == {
        "AWS::S3::Bucket", "AWS::S3Vectors::VectorBucket", "AWS::S3Vectors::Index"}
    for res in storage.values():
        assert res["DeletionPolicy"] == "Retain" and res["UpdateReplacePolicy"] == "Retain"
    index = resources["VectorIndex"]["Properties"]
    assert index["DataType"] == "float32" and index["DistanceMetric"] == "cosine"
    assert index["Dimension"] == {"Ref": "VectorDimension"}

    by_condition = {}
    for name, res in resources.items():
        by_condition.setdefault(res.get("Condition"), set()).add(name)
    # Storage is always there; the queue half needs WithQueue; the Lambda side
    # needs the queue AND the code, which one resource can only say via a third
    # condition that conjoins the two.
    # The access-log bucket is storage too; its bucket policy is the one
    # unconditional resource that is not.
    assert by_condition[None] == set(storage) | {"KnowledgeBaseAccessLogBucketPolicy"}
    assert by_condition["WithQueue"] == {"LinkStepQueue", "LinkStepDeadLetterQueue",
        "LinkStepPublisherPolicy"}
    assert by_condition["WithQueueAndCode"] == {"LinkStepFunction", "LinkStepRole",
        "LinkStepLogGroup", "LinkStepEventSourceMapping"}
    assert set(by_condition) == {None, "WithQueue", "WithQueueAndCode"}
    conditions = template["Conditions"]
    assert conditions["WithQueueAndCode"] == {"And": [{"Condition": "WithQueue"}, {"Condition": "HasCode"}]}
    for name in ("HasCode", "WithQueue"):
        assert template["Parameters"][name]["AllowedValues"] == ["true", "false"]
        assert template["Parameters"][name]["Default"] == "true"
    assert "CodeBucket" not in template["Parameters"]
    code = resources["LinkStepFunction"]["Properties"]["Code"]
    assert code["S3Bucket"] == {"Ref": "KnowledgeBaseBucketResource"}
    assert resources["LinkStepFunction"]["Properties"]["Runtime"] == "python3.14"
    assert "AWS::Lambda::Url" not in {res["Type"] for res in resources.values()}

    outputs = template["Outputs"]
    assert {"QueueUrl", "DeadLetterQueueUrl", "FunctionArn", "KnowledgeBaseBucket", "VectorBucket"} <= set(outputs)
    assert outputs["FunctionArn"]["Condition"] == "WithQueueAndCode"
    for name in ("QueueUrl", "QueueArn", "DeadLetterQueueUrl", "PublisherPolicyArn"):
        assert outputs[name]["Condition"] == "WithQueue"
    for name in ("KnowledgeBaseBucket", "VectorBucket"):
        assert "Condition" not in outputs[name]


def test_template_encrypts_both_queues_with_the_aws_managed_kms_key():
    """SSE-KMS on alias/aws/sqs, which Checkov's CKV_AWS_27 recognises and SSE-SQS is not."""
    resources = _load_template(TEMPLATE.read_text())["Resources"]
    for name in ("LinkStepQueue", "LinkStepDeadLetterQueue"):
        queue = resources[name]["Properties"]
        assert queue["KmsMasterKeyId"] == "alias/aws/sqs", name
        assert queue["KmsDataKeyReusePeriodSeconds"] == 3600, name
        # The two are mutually exclusive in CloudFormation.
        assert "SqsManagedSseEnabled" not in queue, name


def test_template_versions_the_kb_bucket_and_logs_it_to_a_retained_log_bucket():
    template = _load_template(TEMPLATE.read_text())
    resources = template["Resources"]

    kb = resources["KnowledgeBaseBucketResource"]
    props = kb["Properties"]
    assert props["VersioningConfiguration"] == {"Status": "Enabled"}
    rules = props["LifecycleConfiguration"]["Rules"]
    assert [r["NoncurrentVersionExpiration"]["NoncurrentDays"] for r in rules
        if r["Status"] == "Enabled" and "NoncurrentVersionExpiration" in r] == [30]
    assert [r["AbortIncompleteMultipartUpload"]["DaysAfterInitiation"] for r in rules
        if "AbortIncompleteMultipartUpload" in r] == [7]
    assert props["LoggingConfiguration"] == {"LogFilePrefix": "kb-access/",
        "DestinationBucketName": {"Ref": "KnowledgeBaseAccessLogBucket"}}
    assert kb["DependsOn"] == "KnowledgeBaseAccessLogBucketPolicy"

    log_bucket = resources["KnowledgeBaseAccessLogBucket"]
    policy = resources["KnowledgeBaseAccessLogBucketPolicy"]
    assert log_bucket["Type"] == "AWS::S3::Bucket"
    assert policy["Type"] == "AWS::S3::BucketPolicy"
    for res in (log_bucket, policy):
        assert res["DeletionPolicy"] == "Retain" and res["UpdateReplacePolicy"] == "Retain"
        assert "Condition" not in res  # the KB bucket it serves is unconditional
    log_props = log_bucket["Properties"]
    # Derived from the parameter, so init can submit it as a literal for auto-import.
    assert log_props["BucketName"] == {"Sub": "${KnowledgeBaseBucket}-logs"}
    # It logs to itself, under its own prefix; the 90-day expiry bounds the growth.
    assert log_props["LoggingConfiguration"] == {"LogFilePrefix": "self-access/",
        "DestinationBucketName": {"Sub": "${KnowledgeBaseBucket}-logs"}}
    assert [r["ExpirationInDays"] for r in log_props["LifecycleConfiguration"]["Rules"]
        if "ExpirationInDays" in r] == [90]
    assert "DependsOn" not in log_bucket  # the policy depends on the bucket; no cycle
    assert all(log_props["PublicAccessBlockConfiguration"].values())
    assert log_props["OwnershipControls"]["Rules"] == [{"ObjectOwnership": "BucketOwnerEnforced"}]
    assert log_props["VersioningConfiguration"] == {"Status": "Enabled"}

    assert policy["Properties"]["Bucket"] == {"Ref": "KnowledgeBaseAccessLogBucket"}
    statement, deny = policy["Properties"]["PolicyDocument"]["Statement"]
    assert statement["Principal"] == {"Service": "logging.s3.amazonaws.com"}
    assert statement["Action"] == "s3:PutObject"
    assert statement["Resource"] == [{"Sub": "${KnowledgeBaseAccessLogBucket.Arn}/kb-access/*"},
        {"Sub": "${KnowledgeBaseAccessLogBucket.Arn}/self-access/*"}]
    condition = statement["Condition"]
    assert condition["StringEquals"] == {"aws:SourceAccount": {"Ref": "AWS::AccountId"}}
    # Built from the parameter: naming the bucket resources would be a cycle.
    assert condition["ArnLike"] == {"aws:SourceArn": [
        {"Sub": "arn:${AWS::Partition}:s3:::${KnowledgeBaseBucket}"},
        {"Sub": "arn:${AWS::Partition}:s3:::${KnowledgeBaseBucket}-logs"}]}

    # TLS only, for everyone, on the bucket and every object in it.
    assert deny["Sid"] == "DenyInsecureTransport"
    assert deny["Effect"] == "Deny"
    assert deny["Principal"] == "*"
    assert deny["Action"] == "s3:*"
    assert deny["Resource"] == [{"GetAtt": "KnowledgeBaseAccessLogBucket.Arn"},
        {"Sub": "${KnowledgeBaseAccessLogBucket.Arn}/*"}]
    assert deny["Condition"] == {"Bool": {"aws:SecureTransport": False}}
