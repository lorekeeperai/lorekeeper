"""The `lorekeeper` CloudFormation stack, as `lorekeeper init` creates and updates it.

Every AWS resource the tool needs - the knowledge-base bucket, the S3 Vectors
bucket and index, the link-step queue and its Lambda consumer - lives in one
stack named :data:`STACK_NAME`, and nothing is created by boto3 outside it. The
Lambda's zip cannot exist before the bucket it is uploaded to does, so a first
install is two stack operations: a CREATE with ``HasCode=false`` that makes the
storage and the queue, then an UPDATE with ``HasCode=true`` once the zip is in
the bucket. Every later ``init`` is one UPDATE.

The reconcile queue half of the stack is optional (``WithQueue``): without it an
ingest reconciles its hyperspace in-process and no zip is built or uploaded.
Re-running ``init`` adds or removes it; removal is refused while the queue still
holds messages.

Change sets are created with ``ImportExistingResources`` so a customer's existing
buckets and index are adopted rather than refused. Auto-import needs the resource
names as literals - a ``!Ref`` to a parameter is rejected - so
:func:`render_template` substitutes them into the template body before it is
submitted.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from botocore.exceptions import ClientError

STACK_NAME = "lorekeeper"

#: Where the deployment package is uploaded inside the knowledge-base bucket.
DEPLOY_PREFIX = "_deploy/"

#: Pip flags that make the package Lambda's and not this machine's.
PIP_PLATFORM_FLAGS = ("--platform", "manylinux2014_x86_64",
    "--python-version", "3.14", "--only-binary=:all:",
)

#: Template parameters `init` does not derive; passed explicitly at the template's
#: own defaults, which `tests/unit/test_sqs_transport.py` holds equal.
FIXED_PARAMETERS: Dict[str, str] = {
    "LinkStepTimeoutSeconds": "120",
    "VisibilityTimeoutSeconds": "720",
    "MaxReceiveCount": "5",
    "MaxConcurrency": "20",
}

#: The non-literal `Name:` lines auto-import rejects, and what replaces them.
#: Matched as whole lines, so the access-log bucket's `DestinationBucketName`
#: lines, which are no import identifiers, keep their `!Sub`.
_NAME_REFS = {
    "BucketName: !Ref KnowledgeBaseBucket": "kb_bucket",
    'BucketName: !Sub "${KnowledgeBaseBucket}-logs"': "kb_log_bucket",
    "VectorBucketName: !Ref VectorBucket": "vector_bucket",
    "IndexName: !Ref VectorIndexName": "index_name",
}

_SUCCESS = {"CREATE_COMPLETE", "UPDATE_COMPLETE", "IMPORT_COMPLETE"}


class DeployError(RuntimeError):
    """A step of the deploy failed; the message is what the operator reads."""


def project_root() -> Path:
    """The source tree `lorekeeper` is installed from - where pyproject.toml lives."""
    import lorekeeper

    return Path(lorekeeper.__file__).resolve().parents[1]


def template_path(root: Optional[Path] = None) -> Path:
    return (root or project_root()) / "deploy" / "lorekeeper.yaml"


def build_lambda_zip(root: Path, workdir: Path, python: str = sys.executable) -> Tuple[Path, str]:
    """Build the Lambda deployment package and return ``(zip_path, sha256)``.

    ``pip install`` of the project root with the Lambda platform flags puts
    lorekeeper and every dependency at the archive root. The zip is written
    deterministically - sorted entries, a fixed timestamp, no ``__pycache__`` -
    so unchanged code hashes to the key already in the bucket.
    """
    if not (root / "pyproject.toml").exists():
        raise DeployError(f"{root} holds no pyproject.toml - cannot build the Lambda package from it")
    # argv[0] is the literal name `python3`, found through the child's PATH with
    # the interpreter's own directory first, so a scanner can see what runs. Not
    # symlink-resolved: a venv's bin/ links out of the venv, and its python3 must
    # be the one that runs to keep the venv's pip.
    interpreter_dir = Path(python).absolute().parent
    if not (interpreter_dir / "python3").exists():
        raise DeployError(f"no python3 in {interpreter_dir} - building the Lambda package needs a "
            "python3 beside the interpreter running lorekeeper")
    env = {**os.environ, "PATH": f"{interpreter_dir}{os.pathsep}{os.environ.get('PATH', '')}"}
    site = workdir / "site"
    completed = subprocess.run(["python3", "-m", "pip", "install", str(root), "--target", str(site),
        *PIP_PLATFORM_FLAGS, "--no-compile", "--quiet", "--disable-pip-version-check",
    ], capture_output=True, text=True, env=env)
    if completed.returncode != 0:
        tail = "\n".join(completed.stderr.strip().splitlines()[-15:])
        raise DeployError(f"pip failed building the Lambda package (exit {completed.returncode}):\n{tail}")
    shutil.rmtree(site / "bin", ignore_errors=True)

    zip_path = workdir / "lorekeeper-lambda.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(site.rglob("*")):
            if path.is_dir() or "__pycache__" in path.parts:
                continue
            info = zipfile.ZipInfo(path.relative_to(site).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return zip_path, hashlib.sha256(zip_path.read_bytes()).hexdigest()


def code_key(sha256: str) -> str:
    return f"{DEPLOY_PREFIX}{sha256}.zip"


def render_template(body: str, *, kb_bucket: str, vector_bucket: str, index_name: str) -> str:
    """The template with the storage resource names as literals.

    Auto-import matches an existing resource by its name and refuses a name that
    is a ``!Ref`` or ``!Sub``; the parameters stay declared and are still passed,
    so the rest of the template is unchanged. The access-log bucket is named
    ``<kb_bucket>-logs``.
    """
    names = {"kb_bucket": kb_bucket, "kb_log_bucket": f"{kb_bucket}-logs",
        "vector_bucket": vector_bucket, "index_name": index_name}
    for line, which in _NAME_REFS.items():
        pattern = re.compile(rf"^([ \t]*){re.escape(line)}[ \t]*$", re.MULTILINE)
        if not pattern.search(body):
            raise DeployError(f"template no longer carries `{line}` - render_template needs updating")
        prop = line.split(":")[0]
        literal = f'{prop}: "{names[which]}"'
        body = pattern.sub(lambda match, literal=literal: match.group(1) + literal, body)
    return body


class StackDeployer:
    """Create or update the stack through change sets, and read its outputs."""

    def __init__(self, cloudformation: Any, s3: Any, sqs: Any = None, *, stack_name: str = STACK_NAME,
        sleep: Callable[[float], None] = time.sleep, poll_seconds: float = 5.0,
        log: Callable[[str], None] = lambda _message: None,
    ):
        self.cfn = cloudformation
        self.s3 = s3
        self.sqs = sqs
        self.stack_name = stack_name
        self._sleep = sleep
        self._poll = poll_seconds
        self._log = log

    # --- stack state ---

    def stack_exists(self) -> bool:
        try:
            self.cfn.describe_stacks(StackName=self.stack_name)
            return True
        except ClientError as e:
            if "does not exist" in e.response.get("Error", {}).get("Message", ""):
                return False
            raise

    def outputs(self) -> Dict[str, str]:
        stack = self.cfn.describe_stacks(StackName=self.stack_name)["Stacks"][0]
        return {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}

    def queue_depth(self, queue_url: str) -> int:
        """Messages in the queue, visible plus in flight."""
        attributes = self.sqs.get_queue_attributes(QueueUrl=queue_url,
            AttributeNames=["ApproximateNumberOfMessages", "ApproximateNumberOfMessagesNotVisible"],
        )["Attributes"]
        return int(attributes.get("ApproximateNumberOfMessages", 0)) + int(
            attributes.get("ApproximateNumberOfMessagesNotVisible", 0))

    # --- the zip ---

    def upload_code(self, bucket: str, key: str, zip_path: Path) -> bool:
        """Put the zip unless that key is already there. Returns True when uploaded."""
        try:
            self.s3.head_object(Bucket=bucket, Key=key)
            return False
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") not in ("404", "NoSuchKey", "NotFound"):
                raise
        with zip_path.open("rb") as body:
            self.s3.put_object(Bucket=bucket, Key=key, Body=body)
        return True

    # --- change sets ---

    def apply(self, template_body: str, parameters: Dict[str, str], *, create: bool) -> str:
        """One change set, executed and waited on. Returns the final stack status.

        A change set that reports no changes is success: the stack already is what
        the template says.
        """
        change_set = f"init-{int(time.time() * 1000)}"
        self.cfn.create_change_set(StackName=self.stack_name,
            ChangeSetName=change_set,
            ChangeSetType="CREATE" if create else "UPDATE",
            TemplateBody=template_body,
            Parameters=[{"ParameterKey": k, "ParameterValue": v} for k, v in parameters.items()],
            Capabilities=["CAPABILITY_IAM"],
            ImportExistingResources=True,
        )
        while True:
            described = self.cfn.describe_change_set(StackName=self.stack_name, ChangeSetName=change_set)
            status = described["Status"]
            if status == "CREATE_COMPLETE":
                break
            if status == "FAILED":
                reason = described.get("StatusReason", "")
                if "didn't contain changes" in reason or "No updates are to be performed" in reason:
                    self.cfn.delete_change_set(StackName=self.stack_name, ChangeSetName=change_set)
                    self._log("no changes")
                    return self.cfn.describe_stacks(StackName=self.stack_name)["Stacks"][0]["StackStatus"]
                raise DeployError(f"change set {change_set} failed: {reason}")
            self._sleep(self._poll)

        self.cfn.execute_change_set(StackName=self.stack_name, ChangeSetName=change_set)
        while True:
            stack = self.cfn.describe_stacks(StackName=self.stack_name)["Stacks"][0]
            status = stack["StackStatus"]
            if status in _SUCCESS:
                return status
            if not status.endswith("_IN_PROGRESS"):
                reason = stack.get("StackStatusReason", "")
                raise DeployError(f"stack {self.stack_name} ended {status}: {reason}".rstrip(": "))
            self._sleep(self._poll)

    # --- the whole deploy ---

    def deploy_with_queue(self, template_body: str, parameters: Dict[str, str], *, kb_bucket: str,
        zip_path: Path, zip_sha256: str,
    ) -> Dict[str, str]:
        """Create or update the stack so it carries the queue and this zip; return its outputs.

        ``parameters`` holds everything but ``WithQueue``, ``HasCode`` and ``CodeKey``,
        which this method sets per step.
        """
        key = code_key(zip_sha256)
        with_queue = {**parameters, "WithQueue": "true"}
        if not self.stack_exists():
            self._log(f"Creating stack {self.stack_name} (buckets, vector index, queue)...")
            self.apply(template_body, {**with_queue, "HasCode": "false", "CodeKey": ""}, create=True)
            self._log(f"Uploading {key} to {kb_bucket}...")
            self.upload_code(kb_bucket, key, zip_path)
            self._log(f"Updating stack {self.stack_name} (link-step function)...")
        else:
            if self.upload_code(kb_bucket, key, zip_path):
                self._log(f"Uploaded {key} to {kb_bucket}")
            else:
                self._log(f"{key} already in {kb_bucket}")
            self._log(f"Updating stack {self.stack_name}...")
        self.apply(template_body, {**with_queue, "HasCode": "true", "CodeKey": key}, create=False)
        return self.outputs()

    def deploy_without_queue(self, template_body: str, parameters: Dict[str, str]) -> Dict[str, str]:
        """Create or update the stack with no queue half; return its outputs.

        On a stack that has the queue this deletes it, so the queue has to be empty
        first: a message still in it is a link step some member is owed.
        """
        without = {**parameters, "WithQueue": "false", "HasCode": "false", "CodeKey": ""}
        if not self.stack_exists():
            self._log(f"Creating stack {self.stack_name} (buckets, vector index; no queue)...")
            self.apply(template_body, without, create=True)
            return self.outputs()
        queue_url = self.outputs().get("QueueUrl")
        if queue_url:
            depth = self.queue_depth(queue_url)
            if depth:
                raise DeployError(f"the reconcile queue still holds {depth} message(s); let it drain or "
                    f"re-run with Y")
            self._log(f"Updating stack {self.stack_name} (removing the empty reconcile queue)...")
        else:
            self._log(f"Updating stack {self.stack_name}...")
        self.apply(template_body, without, create=False)
        return self.outputs()
