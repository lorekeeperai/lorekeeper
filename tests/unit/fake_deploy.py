"""In-process stand-ins for what `lorekeeper init` deploys with.

``FakeCloudFormation`` models the change-set protocol the deployer speaks -
CREATE/UPDATE, the no-changes failure, execution and the stack's terminal
status - and records every call, so a test can assert the two-step first
install against the single update. ``FakeS3`` is the bucket the zip lands in;
``FakeEmbedder`` stands in for the Bedrock call that fixes the index dimension.
No AWS. Nothing here builds a client.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from botocore.exceptions import ClientError

from lorekeeper import cli as cli_module
from lorekeeper import deploy as deploy_module

QUEUE_URL = "https://sqs.eu-west-1.amazonaws.com/000000000000/lorekeeper-link-steps.fifo"


def _error(code: str, message: str, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": message}}, operation)


class FakeCloudFormation:
    """``outputs`` pins the outputs; otherwise they follow the stack's state - QueueUrl
    is present exactly when the last executed change set had ``WithQueue=true``
    (or ``has_queue`` for a pre-existing stack)."""

    def __init__(self, *, exists: bool = False, has_queue: bool = True, no_changes: bool = False,
        change_set_fails: Optional[str] = None, stack_fails: Optional[str] = None,
        outputs: Optional[Dict[str, str]] = None,
    ):
        self.exists = exists
        self.has_queue = has_queue
        self.no_changes = no_changes
        self.change_set_fails = change_set_fails
        self.stack_fails = stack_fails
        self.fixed_outputs = outputs
        #: Every create_change_set call: type, parameters as a dict, template body.
        self.change_sets: List[Dict[str, Any]] = []
        self.executed: List[str] = []
        self.deleted: List[str] = []
        self._pending: Dict[str, Dict[str, Any]] = {}
        self._status = "CREATE_COMPLETE"

    def describe_stacks(self, *, StackName):
        if not self.exists:
            raise _error("ValidationError", f"Stack with id {StackName} does not exist", "DescribeStacks")
        outputs = (self.fixed_outputs if self.fixed_outputs is not None
            else {"KnowledgeBaseBucket": "my-kb", **({"QueueUrl": QUEUE_URL} if self.has_queue else {})})
        stack = {"StackName": StackName, "StackStatus": self._status,
            "Outputs": [{"OutputKey": k, "OutputValue": v} for k, v in outputs.items()]}
        if self.stack_fails and self._status.endswith("_IN_PROGRESS"):
            self._status = self.stack_fails
            stack["StackStatus"] = self.stack_fails
            stack["StackStatusReason"] = "simulated failure"
        return {"Stacks": [stack]}

    def create_change_set(self, **kwargs):
        record = {
            "type": kwargs["ChangeSetType"],
            "parameters": {p["ParameterKey"]: p["ParameterValue"] for p in kwargs["Parameters"]},
            "template": kwargs["TemplateBody"],
            "import": kwargs.get("ImportExistingResources"),
            "capabilities": kwargs.get("Capabilities"),
            "name": kwargs["ChangeSetName"],
        }
        self.change_sets.append(record)
        self._pending[kwargs["ChangeSetName"]] = record
        return {"Id": kwargs["ChangeSetName"]}

    def describe_change_set(self, *, StackName, ChangeSetName):
        record = self._pending[ChangeSetName]
        if self.change_set_fails:
            return {"Status": "FAILED", "StatusReason": self.change_set_fails}
        if self.no_changes and record["type"] == "UPDATE":
            return {"Status": "FAILED",
                "StatusReason": "The submitted information didn't contain changes. Submit different information to create a change set."}
        return {"Status": "CREATE_COMPLETE"}

    def delete_change_set(self, *, StackName, ChangeSetName):
        self.deleted.append(ChangeSetName)
        return {}

    def execute_change_set(self, *, StackName, ChangeSetName):
        record = self._pending[ChangeSetName]
        self.executed.append(ChangeSetName)
        self.exists = True
        self.has_queue = record["parameters"].get("WithQueue") == "true"
        self._status = ("CREATE_IN_PROGRESS" if record["type"] == "CREATE" else "UPDATE_IN_PROGRESS")
        if not self.stack_fails:
            self._status = "CREATE_COMPLETE" if record["type"] == "CREATE" else "UPDATE_COMPLETE"
        return {}


class FakeS3:
    def __init__(self, *, put_fails: bool = False):
        self.objects: Dict[str, bytes] = {}
        self.puts: List[str] = []
        self.heads: List[str] = []
        self.put_fails = put_fails

    def head_object(self, *, Bucket, Key):
        self.heads.append(f"{Bucket}/{Key}")
        if f"{Bucket}/{Key}" not in self.objects:
            raise _error("404", "Not Found", "HeadObject")
        return {}

    def put_object(self, *, Bucket, Key, Body):
        if self.put_fails:
            raise _error("AccessDenied", "Access Denied", "PutObject")
        self.objects[f"{Bucket}/{Key}"] = Body.read() if hasattr(Body, "read") else Body
        self.puts.append(f"{Bucket}/{Key}")
        return {}


class FakeSqs:
    def __init__(self, *, visible: int = 0, in_flight: int = 0):
        self.visible = visible
        self.in_flight = in_flight
        self.asked: List[str] = []

    def get_queue_attributes(self, *, QueueUrl, AttributeNames):
        self.asked.append(QueueUrl)
        return {"Attributes": {"ApproximateNumberOfMessages": str(self.visible),
            "ApproximateNumberOfMessagesNotVisible": str(self.in_flight)}}


class FakeEmbedder:
    """What `init` builds in place of ``EmbeddingGenerator``: one call, one dimension."""

    dimension = 1536
    fail: Optional[str] = None
    calls: List[Dict[str, Any]] = []

    def __init__(self, **kwargs):
        type(self).calls.append(kwargs)
        self.dimensions = 0

    def generate_embedding(self, text, input_type="search_document"):
        if type(self).fail:
            raise RuntimeError(type(self).fail)
        self.dimensions = type(self).dimension
        return [0.0] * self.dimensions


ZIP_BYTES = b"PK\x05\x06" + b"\x00" * 18
ZIP_SHA = hashlib.sha256(ZIP_BYTES).hexdigest()


def fake_build(root: Path, workdir: Path, python: str = "python"):
    """Stands in for pip: writes a tiny file and returns its hash."""
    path = workdir / "lorekeeper-lambda.zip"
    path.write_bytes(ZIP_BYTES)
    return path, ZIP_SHA


def stub_init_deploy(monkeypatch, *, cfn: Optional[FakeCloudFormation] = None,
    s3: Optional[FakeS3] = None, sqs: Optional[FakeSqs] = None, build: Optional[Callable] = None,
    embed_fail: Optional[str] = None, dimension: int = 1536,
):
    """Point `init` at the fakes. Returns ``(cfn, s3)``; the SQS fake is ``sqs`` or empty."""
    cfn = cfn or FakeCloudFormation()
    s3 = s3 or FakeS3()
    sqs = sqs or FakeSqs()
    FakeEmbedder.calls = []
    FakeEmbedder.fail = embed_fail
    FakeEmbedder.dimension = dimension
    monkeypatch.setattr(cli_module, "EmbeddingGenerator", FakeEmbedder)
    monkeypatch.setattr(cli_module, "_deploy_clients", lambda config: (cfn, s3, sqs))
    monkeypatch.setattr(deploy_module, "build_lambda_zip", build or fake_build)
    return cfn, s3
