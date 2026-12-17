"""Queue coupling - `EMITS` / `SUBSCRIBES` get a producer, and a Topic node.

The two design questions the task recorded, answered as the Terraform record's TD7
proposes:

1. **Where the Topic node lives.** In the infra space, as the `resource` that
   provisions the topic or queue (`aws_sns_topic`, `aws_sqs_queue`, ...). That
   resource declares the topic identity - its literal `name` - and the infra space
   carries the union in its declaration prefix (`topics`), so discovery reads the
   same 4 KB it reads for `service_name` and opens only the matched space. One
   declaring space, one writer: the single-writer invariant holds.
2. **What discovery matches against.** The topic identity as a code space
   addresses it, normalised: an SNS/SQS ARN and an SQS URL end in the name, a
   Pub/Sub path ends in it, a Kafka topic *is* it. A name that is a placeholder
   (built from a variable nothing resolves) stays pending and says so.

Code-side detection lives on the language tier beside routes and client calls:
listener annotations (Java, Kotlin), publish/consume call sites (all four), one
`TopicUse` record per site, persisted only through the shard's match template.
"""

from __future__ import annotations

from pathlib import Path

from lorekeeper.cli import LinkOutcome, _link_spaces
from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.topic_linker import (
    TopicLinker,
    TopicUse,
    is_placeholder,
    normalize_topic,
)
from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.models.schema import (
    QUEUE_EDGE_TYPES,
    KnowledgeBase,
    SpaceDeclarations,
    TopicMatch,
)
from lorekeeper.query.graph_traversal import GraphTraversal
from lorekeeper.storage.s3_storage import declarations_from_prefix

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
INFRA = "infra@main"
TOPIC_ID = f"{INFRA}::modules.vpc.aws_sns_topic.order_events"

JAVA_CONSUMER = """package orders;

import org.springframework.kafka.annotation.KafkaListener;

public class OrderListener {
    @KafkaListener(topics = "order-events", groupId = "orders")
    public void onOrder(String msg) {}

    @SqsListener("orders")
    public void onQueue(String msg) {}

    @RabbitListener(queues = {"billing", "audit"})
    public void onRabbit(String msg) {}

    public void publish() {
        kafkaTemplate.send("order-events", "x");
        rabbitTemplate.convertAndSend("billing", "key", "m");
    }
}
"""

KOTLIN_CONSUMER = """package orders

class Listener {
    @KafkaListener(topics = ["order-events"])
    fun onOrder(msg: String) {}

    fun publish() {
        kafkaTemplate.send("order-events", "x")
    }
}
"""

PYTHON_PRODUCER = """import boto3

sns = boto3.client("sns")
TOPIC = "arn:aws:sns:eu-west-1:123456789012:order-events"


def publish(event):
    sns.publish(TopicArn=TOPIC, Message=event)


def enqueue(body):
    sqs.send_message(QueueUrl="https://sqs.eu-west-1.amazonaws.com/123456789012/orders", MessageBody=body)


def poll():
    return sqs.receive_message(QueueUrl=queue_url)


def kafka():
    producer = KafkaProducer()
    producer.send("order-events", b"x")
    consumer = KafkaConsumer("billing")
    consumer.subscribe(["audit"])
"""

JS_PRODUCER = """const sns = new SNSClient();

async function publish(e) {
  await sns.publish({ TopicArn: process.env.TOPIC_ARN, Message: e }).promise();
}

async function send(b) {
  await sqs.sendMessage({ QueueUrl: "https://sqs.eu-west-1.amazonaws.com/123456789012/orders", MessageBody: b });
}

async function run() {
  await producer.send({ topic: "order-events", messages: [] });
  await consumer.subscribe({ topic: "billing" });
}
"""


def _uses(language: str, path: str, source: str, space_id: str = "svc"):
    result = get_extractor(language).extract_all(path, space_id, source.encode())
    return {
        (u.caller_qualified_name.rsplit(".", 1)[-1], u.direction, u.topic, u.client_type)
        for u in result.topic_uses
    }


# --- identity ----------------------------------------------------------------------


def test_topic_identity_is_the_name_however_the_client_addresses_it():
    assert normalize_topic("arn:aws:sns:eu-west-1:123456789012:order-events") == "order-events"
    assert normalize_topic("arn:aws:sqs:eu-west-1:123456789012:orders") == "orders"
    assert normalize_topic("https://sqs.eu-west-1.amazonaws.com/123456789012/orders") == "orders"
    assert normalize_topic("projects/acme/topics/order-events") == "order-events"
    assert normalize_topic("order-events") == "order-events"
    assert normalize_topic("  billing ") == "billing"


def test_a_placeholder_is_recognised_and_never_normalised_away():
    assert is_placeholder("{queue_url}") and is_placeholder("arn:aws:sns:x:y:{name}")
    assert is_placeholder("${TOPIC}") and not is_placeholder("order-events")
    assert normalize_topic("{queue_url}") == "{queue_url}"


# --- the infra side declares the topic ----------------------------------------------


def test_a_topic_resource_with_a_literal_name_declares_it_and_an_interpolated_one_does_not():
    result = get_extractor("terraform").extract_all(
        "modules/vpc/main.tf", INFRA, (FIXTURES / "terraform/modules/vpc/main.tf").read_bytes()
    )
    by_qn = {c.qualified_name: c for c in result.components}
    assert by_qn["modules.vpc.aws_sns_topic.order_events"].declares == {"topic": ["order-events"]}
    # `name = "${local.name_prefix}-orders"` is evaluated, not declared (the overlay's job).
    assert by_qn["modules.vpc.aws_sqs_queue.orders"].declares is None
    assert by_qn["modules.vpc.aws_vpc.main"].declares is None
    js = get_extractor("terraform-json").extract_all(
        "q.tf.json", INFRA, b'{"resource": {"aws_sqs_queue": {"q": {"name": "billing"}}}}'
    )
    assert [c.declares for c in js.components if c.type == "resource"] == [{"topic": ["billing"]}]


def test_the_infra_space_carries_its_topics_in_the_declaration_prefix():
    kb = KnowledgeBaseBuilder(
        INFRA, "https://github.com/acme/infra.git", "a" * 40
    ).process_repository(FIXTURES / "terraform", exclude_patterns=[])
    assert kb.topics == ["order-events"]
    assert SpaceDeclarations.of(kb).topics == ["order-events"]
    declared = declarations_from_prefix(INFRA, kb.model_dump_json(exclude_none=True)[:4096])
    assert declared is not None and declared.topics == ["order-events"]


# --- code-side detection ---------------------------------------------------------------


def test_java_listener_annotations_and_template_sends():
    assert _uses("java", "src/orders/OrderListener.java", JAVA_CONSUMER) == {
        ("onOrder", "SUBSCRIBES", "order-events", "kafka"),
        ("onQueue", "SUBSCRIBES", "orders", "sqs"),
        ("onRabbit", "SUBSCRIBES", "billing", "rabbit"),
        ("onRabbit", "SUBSCRIBES", "audit", "rabbit"),
        ("publish", "EMITS", "order-events", "kafka"),
        ("publish", "EMITS", "billing", "rabbit"),
    }


def test_kotlin_listener_annotations_and_template_sends():
    assert _uses("kotlin", "src/orders/Listener.kt", KOTLIN_CONSUMER) == {
        ("onOrder", "SUBSCRIBES", "order-events", "kafka"),
        ("publish", "EMITS", "order-events", "kafka"),
    }


def test_python_boto3_and_kafka_call_sites():
    uses = _uses("python", "svc/events.py", PYTHON_PRODUCER)
    literal = {u for u in uses if not is_placeholder(u[2])}
    assert literal == {
        ("publish", "EMITS", "order-events", "sns"),
        ("enqueue", "EMITS", "orders", "sqs"),
        ("kafka", "EMITS", "order-events", "kafka"),
        ("kafka", "SUBSCRIBES", "billing", "kafka"),
        ("kafka", "SUBSCRIBES", "audit", "kafka"),
    }
    # `receive_message(QueueUrl=queue_url)`: the queue is a variable nothing binds,
    # so the identity is a placeholder - recorded, and pending at link time.
    [(caller, direction, topic, client)] = [u for u in uses if is_placeholder(u[2])]
    assert (caller, direction, client) == ("poll", "SUBSCRIBES", "sqs")


def test_javascript_aws_sdk_and_kafkajs_call_sites():
    uses = _uses("javascript", "src/events.js", JS_PRODUCER)
    literal = {u for u in uses if not is_placeholder(u[2])}
    assert literal == {
        ("send", "EMITS", "orders", "sqs"),
        ("run", "EMITS", "order-events", "kafka"),
        ("run", "SUBSCRIBES", "billing", "kafka"),
    }
    [(caller, direction, _, client)] = [u for u in uses if is_placeholder(u[2])]
    assert (caller, direction, client) == ("publish", "EMITS", "sns")


def test_a_topic_use_carries_the_identity_as_written_and_round_trips_through_the_shard():
    result = get_extractor("python").extract_all("svc/events.py", "svc", PYTHON_PRODUCER.encode())
    [sns] = [u for u in result.topic_uses if u.client_type == "sns"]
    assert sns.raw == "arn:aws:sns:eu-west-1:123456789012:order-events"
    match = sns.to_match()
    assert isinstance(match, TopicMatch) and match.topic == "order-events" and match.raw == sns.raw
    sns.caller_component_id = "svc::svc.events.publish#1"
    from lorekeeper.models.schema import CrossRepoEdge

    edge = CrossRepoEdge(
        from_id=sns.caller_component_id,
        to_id=None,
        edge_type="EMITS",
        match=match,
        confidence=0.0,
        source="ast",
        evidence="pending",
    )
    back = TopicUse.from_edge("svc", edge)
    assert back is not None and (back.direction, back.topic, back.raw) == (
        "EMITS",
        "order-events",
        sns.raw,
    )
    assert ClientCall.from_edge("svc", edge) is None
    assert QUEUE_EDGE_TYPES == {"EMITS", "SUBSCRIBES"}


# --- the builder and the linker ------------------------------------------------------------


def _space(tmp_path: Path, name: str, filename: str, source: str) -> tuple[KnowledgeBase, list]:
    root = tmp_path / name
    (root / "src").mkdir(parents=True)
    (root / "src" / filename).write_text(source)
    builder = KnowledgeBaseBuilder(f"{name}@main", f"https://github.com/acme/{name}.git", "b" * 40)
    kb = builder.process_repository(root, exclude_patterns=[])
    return kb, builder.topic_uses


def _infra() -> KnowledgeBase:
    return KnowledgeBaseBuilder(
        INFRA, "https://github.com/acme/infra.git", "a" * 40
    ).process_repository(FIXTURES / "terraform", exclude_patterns=[])


def _linker(owner: str, uses, siblings, reads):
    kbs = {kb.space_id: kb for kb in siblings}

    def load(space_id):
        reads.append(space_id)
        return kbs[space_id].components if space_id in kbs else []

    return TopicLinker(
        uses, {kb.space_id: SpaceDeclarations.of(kb) for kb in siblings}, load, owner_space_id=owner
    )


def test_the_builder_binds_each_use_to_its_calling_component(tmp_path: Path):
    kb, uses = _space(tmp_path, "producer", "events.py", PYTHON_PRODUCER)
    ids = {c.id for c in kb.components}
    assert uses and all(u.caller_component_id in ids for u in uses)
    publish = next(u for u in uses if u.client_type == "sns")
    assert publish.caller_component_id.startswith("producer@main::src.events.publish")


def test_a_publish_and_a_subscribe_in_two_spaces_resolve_to_the_same_topic_node(tmp_path: Path):
    infra = _infra()
    producer, producer_uses = _space(tmp_path, "producer", "events.py", PYTHON_PRODUCER)
    consumer, consumer_uses = _space(tmp_path, "consumer", "OrderListener.java", JAVA_CONSUMER)
    reads: list = []
    emitted = _linker(producer.space_id, producer_uses, [infra, consumer], reads).link()
    consumed = _linker(consumer.space_id, consumer_uses, [infra, producer], reads).link()
    emits = [e for e in emitted.edges if e.edge_type == "EMITS" and e.to_id]
    subscribes = [e for e in consumed.edges if e.edge_type == "SUBSCRIBES" and e.to_id]
    assert {e.to_id for e in emits} == {TOPIC_ID}
    assert {e.to_id for e in subscribes} == {TOPIC_ID}
    assert all(e.source == "ast" and e.confidence == 1.0 for e in emits + subscribes)
    assert set(reads) == {INFRA}, "only the declaring space is opened"
    # `orders` is provisioned with an interpolated name, so nothing declares it yet.
    pending = [e for e in emitted.edges if e.pending]
    assert any("no space in scope declares topic orders" in (e.evidence or "") for e in pending)
    # The placeholder read stays pending and says why.
    assert any("not a literal" in (e.evidence or "") for e in pending)
    stats = emitted.statistics
    # Six sites in the producer: sns publish, sqs send, sqs receive (placeholder),
    # kafka send, KafkaConsumer, subscribe.
    assert stats["topic_uses"] == 6 and stats["emits_resolved"] == 2
    assert stats["topic_placeholders"] == 1


def test_with_no_infra_space_every_use_is_a_pending_edge_with_its_template(tmp_path: Path):
    producer, uses = _space(tmp_path, "producer", "events.py", PYTHON_PRODUCER)
    result = _linker(producer.space_id, uses, [], []).link()
    assert result.edges and all(e.pending for e in result.edges)
    assert {e.edge_type for e in result.edges} == {"EMITS", "SUBSCRIBES"}
    assert all(isinstance(e.match, TopicMatch) for e in result.edges)


class _CountingStorage:
    def __init__(self, kbs):
        self._kbs = kbs
        self.kb_reads: list = []

    def read_knowledge_base(self, space_id):
        self.kb_reads.append(space_id)
        return self._kbs.get(space_id)

    def read_declarations(self, space_id):
        kb = self._kbs.get(space_id)
        return None if kb is None else SpaceDeclarations.of(kb)

    def read_cross_repo_edges(self, space_id):
        return None


def test_link_spaces_resolves_queue_edges_and_counts_them_apart(tmp_path: Path):
    infra = _infra()
    producer, uses = _space(tmp_path, "producer", "events.py", PYTHON_PRODUCER)
    consumer, _ = _space(tmp_path, "consumer", "OrderListener.java", JAVA_CONSUMER)
    storage = _CountingStorage(
        {INFRA: infra, producer.space_id: producer, consumer.space_id: consumer}
    )
    edges, _, _ = _link_spaces(
        storage,
        [producer.space_id, consumer.space_id, INFRA],
        caller_space_id=producer.space_id,
        client_calls=[],
        symbol_imports=[],
        topic_uses=uses,
    )
    assert edges is not None
    queue = [e for e in edges.edges if e.edge_type in QUEUE_EDGE_TYPES]
    assert {e.to_id for e in queue if e.to_id} == {TOPIC_ID}
    assert INFRA in storage.kb_reads and consumer.space_id not in storage.kb_reads
    outcome = LinkOutcome(hyperspace_id="h", scope=[producer.space_id], edges=edges)
    assert outcome.queue_count == 2
    assert outcome.as_stats()["cross_repo_queue_edges"] == 2
    assert outcome.infra_count == 0 and outcome.symbol_count == 0


def test_a_queue_hop_is_never_rendered_as_a_call(tmp_path: Path):
    infra = _infra()
    producer, uses = _space(tmp_path, "producer", "events.py", PYTHON_PRODUCER)
    edges = _linker(producer.space_id, uses, [infra], []).link().edges
    graph = GraphTraversal(include_documents=False)
    graph.load_knowledge_base(producer)
    graph.load_knowledge_base(infra)
    graph.add_cross_repo_edges(edges)
    emit = next(e for e in edges if e.to_id == TOPIC_ID and e.edge_type == "EMITS")
    assert TOPIC_ID in graph.get_callees(emit.from_id)
    assert graph.describe_edge(emit.from_id, TOPIC_ID)["edge_type"] == "EMITS"
