"""Lambda entry point for the per-space link-step queue.

Thin on purpose: the consumer logic is :class:`LinkStepConsumer` and the
registration check and link step are the CLI's own (``_registers_for_pass`` and
``_reconcile_space``), so a queued link step is byte-for-byte the step an
in-process pass runs. All the Lambda adds is building storage from the
environment - the same ``LOREKEEPER_*`` settings the CLI reads - and speaking the
partial batch response contract, which the event source mapping needs
``ReportBatchItemFailures`` enabled to honour.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.orchestration.sqs_transport import LinkStepConsumer

#: Built on the first invocation and reused while the execution environment is
#: warm; storage holds a connection pool worth keeping.
_storage: Optional[Any] = None


def _get_storage() -> Any:
    global _storage
    if _storage is None:
        from lorekeeper.storage.s3_storage import S3Storage

        config = LorekeeperConfig()
        if not config.s3_kb_bucket:
            raise RuntimeError("LOREKEEPER_S3_KB_BUCKET is not set on the link-step function")
        _storage = S3Storage(bucket_name=config.s3_kb_bucket, region=config.aws_region,
            profile=config.aws_profile,
        )
    return _storage


def build_consumer(storage: Any) -> LinkStepConsumer:
    """The consumer bound to ``storage``: registration, then link, from S3 alone.

    Called once per invocation, and the sibling read cache is built here rather
    than kept beside ``_storage``: a warm container outlives any one batch, and a
    cache carried across invocations could serve a sibling from before its
    re-ingest. Within the invocation every step of the batch shares it, so a
    sibling two spaces both link against is read once.
    """
    # Imported here, not at module top: the CLI pulls in the whole ingest stack,
    # and the tests that exercise the handler's contract substitute this.
    from lorekeeper import cli

    reads = cli.SiblingReadCache(storage)
    return LinkStepConsumer(registers=lambda space_id, scope: cli._registers_for_pass(storage, space_id, scope, reads=reads),
        link=lambda space_id: cli._reconcile_space(storage, space_id, reads=reads),
    )


def handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """Handle one SQS batch; return the messages the queue must deliver again."""
    consumer = build_consumer(_get_storage())
    result = consumer.handle(event.get("Records") or [])
    return {"batchItemFailures": [{"itemIdentifier": message_id}
            for message_id in result.batch_item_failures
        ]
    }
