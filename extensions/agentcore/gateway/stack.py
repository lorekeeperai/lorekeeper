"""
CloudFormation and ECR operations behind the deploy CLI.

Everything here returns data and raises ``StackError``; no printing, no click. The clients are
passed in (``boto3`` clients from the CLI's one ``Session``) so tests stub them.

``deploy_stack`` is the create-or-update: the same call takes an account without the stack to a
first deployment and an existing stack to the current template, deciding CREATE vs UPDATE from
``describe_stacks`` rather than from a flag. It goes through a change set so ``execute=False``
can leave the diff for review (``deploy --dry-run``), and so "nothing changed" is a normal
outcome instead of an error.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from botocore.exceptions import ClientError, WaiterError  # type: ignore[import-untyped]

__all__ = [
    "CAPABILITIES",
    "EXTENSION_TAG",
    "ClientError",
    "DeployOutcome",
    "DeployResult",
    "StackError",
    "delete_stack",
    "deploy_stack",
    "ensure_ecr_repository",
    "first_failure",
    "stack_outputs",
    "stack_status",
]

#: Every stack and repository this extension creates carries this tag.
EXTENSION_TAG: dict[str, str] = {"lorekeeper:extension": "agentcore-gateway"}

#: The template creates named IAM roles.
CAPABILITIES: list[str] = ["CAPABILITY_IAM", "CAPABILITY_NAMED_IAM"]

#: The CloudFormation waiters poll every 15 s for up to 30 min. Runtime and Gateway creation
#: take minutes, not seconds.
WAITER_CONFIG: dict[str, int] = {"Delay": 15, "MaxAttempts": 120}

#: StatusReason fragments that mean "the template and parameters already match the stack".
_NO_CHANGES = ("didn't contain changes", "No updates are to be performed")

#: A first create that rolled back cannot be updated; the stack has to go before a retry.
_ROLLED_BACK_CREATE = "ROLLBACK_COMPLETE"


class StackError(RuntimeError):
    """A CloudFormation operation failed; the message carries the first failed event's reason."""


class DeployOutcome(str, Enum):
    """What ``deploy_stack`` did."""

    CREATED = "created"
    UPDATED = "updated"
    UNCHANGED = "unchanged"
    #: ``execute=False``: the change set exists and waits for review.
    REVIEW = "review"


@dataclass
class DeployResult:
    outcome: DeployOutcome
    change_set_id: str | None
    stack_id: str | None
    outputs: dict[str, str] = field(default_factory=dict)


def _tags(tags: dict[str, str] | None) -> list[dict[str, str]]:
    merged = {**EXTENSION_TAG, **(tags or {})}
    return [{"Key": key, "Value": value} for key, value in merged.items()]


# --- ECR --------------------------------------------------------------------------------------


def ensure_ecr_repository(ecr: Any, name: str) -> str:
    """The repository URI, creating the repository (scan on push) when it does not exist."""
    try:
        described = ecr.describe_repositories(repositoryNames=[name])
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "RepositoryNotFoundException":
            raise
    else:
        uri: str = described["repositories"][0]["repositoryUri"]
        return uri
    created = ecr.create_repository(
        repositoryName=name,
        imageScanningConfiguration={"scanOnPush": True},
        tags=_tags(None),
    )
    created_uri: str = created["repository"]["repositoryUri"]
    return created_uri


# --- CloudFormation reads ---------------------------------------------------------------------


def _describe_stack(cfn: Any, stack_name: str) -> dict[str, Any] | None:
    """The stack's description, or None when CloudFormation says it does not exist."""
    try:
        response = cfn.describe_stacks(StackName=stack_name)
    except ClientError as exc:
        if "does not exist" in str(exc):
            return None
        raise
    stacks = response.get("Stacks") or []
    if not stacks:
        return None
    first: dict[str, Any] = stacks[0]
    return first


def stack_status(cfn: Any, stack_name: str) -> str | None:
    """The stack's status, or None when there is no such stack."""
    stack = _describe_stack(cfn, stack_name)
    if stack is None:
        return None
    status: str = stack["StackStatus"]
    return status


def stack_outputs(cfn: Any, stack_name: str) -> dict[str, str]:
    """``OutputKey -> OutputValue``; raises ``StackError`` when the stack does not exist."""
    stack = _describe_stack(cfn, stack_name)
    if stack is None:
        raise StackError(f"stack {stack_name} does not exist")
    return {
        output["OutputKey"]: output.get("OutputValue", "")
        for output in stack.get("Outputs") or []
    }


def _all_events(cfn: Any, stack_name: str) -> list[dict[str, Any]]:
    """Every stack event, newest first, across pages."""
    events: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        request: dict[str, Any] = {"StackName": stack_name}
        if token:
            request["NextToken"] = token
        page = cfn.describe_stack_events(**request)
        events.extend(page.get("StackEvents") or [])
        token = page.get("NextToken")
        if not token:
            return events


def first_failure(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The chronologically first ``*_FAILED`` event of the most recent stack operation.

    ``events`` is newest first, as ``describe_stack_events`` returns them. The walk stops at
    the stack-level ``*_IN_PROGRESS`` event that opened the current operation, so a failure
    from last week's rollback cannot be blamed for today's.
    """
    current: list[dict[str, Any]] = []
    for event in events:
        current.append(event)
        if (event.get("ResourceType") == "AWS::CloudFormation::Stack"
                and str(event.get("ResourceStatus", "")).endswith("_IN_PROGRESS")
                and "User Initiated" in str(event.get("ResourceStatusReason", ""))):
            break
    failed = [e for e in current if str(e.get("ResourceStatus", "")).endswith("_FAILED")]
    if not failed:
        return None
    failed.sort(key=lambda e: e.get("Timestamp") or datetime.min.replace(tzinfo=timezone.utc))
    return failed[0]


def _final_status(exc: WaiterError) -> str:
    """The stack status the waiter saw last; no extra describe_stacks call."""
    last = getattr(exc, "last_response", None)
    stacks = last.get("Stacks") if isinstance(last, dict) else None
    if stacks and isinstance(stacks[0], dict) and stacks[0].get("StackStatus"):
        return str(stacks[0]["StackStatus"])
    return "unknown"


def _failure_message(cfn: Any, stack_name: str, exc: WaiterError) -> str:
    final_status = _final_status(exc)
    lines = [f"stack {stack_name} ended in {final_status}"]
    failure = first_failure(_all_events(cfn, stack_name))
    if failure is not None:
        lines.append(
            f"first failure: {failure.get('LogicalResourceId', '?')} "
            f"({failure.get('ResourceType', '?')}) {failure.get('ResourceStatus', '?')}: "
            f"{failure.get('ResourceStatusReason', 'no reason given')}"
        )
    else:
        lines.append(f"waiter: {exc}")
    if final_status == _ROLLED_BACK_CREATE:
        lines.append(
            "a rolled-back first create cannot be updated: run `destroy --yes`, fix the cause, "
            "and deploy again"
        )
    return "; ".join(lines)


def _wait(cfn: Any, waiter_name: str, stack_name: str) -> None:
    try:
        cfn.get_waiter(waiter_name).wait(StackName=stack_name, WaiterConfig=WAITER_CONFIG)
    except WaiterError as exc:
        raise StackError(_failure_message(cfn, stack_name, exc)) from exc


# --- create-or-update -------------------------------------------------------------------------


def deploy_stack(
    cfn: Any,
    *,
    stack_name: str,
    template_body: str,
    parameters: dict[str, str],
    tags: dict[str, str] | None = None,
    wait: bool = True,
    execute: bool = True,
    sleep: Callable[[float], Any] = time.sleep,
    poll_seconds: float = 5.0,
) -> DeployResult:
    """Create or update ``stack_name`` through a change set; see the module docstring."""
    status = stack_status(cfn, stack_name)
    if status == _ROLLED_BACK_CREATE:
        raise StackError(
            f"stack {stack_name} is in {status} (a first create that failed) and cannot be "
            "updated: run `destroy --yes`, then deploy again"
        )
    creating = status in (None, "REVIEW_IN_PROGRESS")
    change_set_type = "CREATE" if creating else "UPDATE"

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    created = cfn.create_change_set(
        StackName=stack_name,
        TemplateBody=template_body,
        Parameters=[{"ParameterKey": k, "ParameterValue": v} for k, v in parameters.items()],
        Capabilities=CAPABILITIES,
        ChangeSetName=f"lorekeeper-{stamp}",
        ChangeSetType=change_set_type,
        Tags=_tags(tags),
        Description=f"Lorekeeper AgentCore Gateway {change_set_type.lower()} at {stamp}",
    )
    change_set_id: str = created["Id"]
    stack_id: str | None = created.get("StackId")

    while True:
        described = cfn.describe_change_set(ChangeSetName=change_set_id)
        cs_status = described.get("Status")
        if cs_status in ("CREATE_COMPLETE", "FAILED"):
            break
        sleep(poll_seconds)

    if cs_status == "FAILED":
        reason = str(described.get("StatusReason") or "")
        if any(marker in reason for marker in _NO_CHANGES):
            cfn.delete_change_set(ChangeSetName=change_set_id)
            # A CREATE that found nothing to do leaves an empty REVIEW_IN_PROGRESS stack; it is
            # reported, not deleted - the operator decides.
            outputs = {} if creating else stack_outputs(cfn, stack_name)
            return DeployResult(DeployOutcome.UNCHANGED, change_set_id, stack_id, outputs)
        raise StackError(f"change set for {stack_name} failed: {reason or 'no reason given'}")

    if not execute:
        return DeployResult(DeployOutcome.REVIEW, change_set_id, stack_id, {})

    cfn.execute_change_set(ChangeSetName=change_set_id)
    outcome = DeployOutcome.CREATED if creating else DeployOutcome.UPDATED
    if not wait:
        return DeployResult(outcome, change_set_id, stack_id, {})

    _wait(cfn, "stack_create_complete" if creating else "stack_update_complete", stack_name)
    return DeployResult(outcome, change_set_id, stack_id, stack_outputs(cfn, stack_name))


def delete_stack(cfn: Any, stack_name: str, wait: bool = True) -> None:
    """Delete the stack; with ``wait`` block until it is gone or raise with the failed event."""
    cfn.delete_stack(StackName=stack_name)
    if wait:
        _wait(cfn, "stack_delete_complete", stack_name)


# --- gateway target synchronization -----------------------------------------------------------

TARGET_FAILED_STATUSES = frozenset({"FAILED", "SYNCHRONIZE_UNSUCCESSFUL", "UPDATE_UNSUCCESSFUL"})


def _list_gateway_targets(control: Any, gateway_id: str) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    token: str | None = None
    while True:
        kwargs: dict[str, Any] = {"gatewayIdentifier": gateway_id}
        if token:
            kwargs["nextToken"] = token
        page = control.list_gateway_targets(**kwargs)
        targets.extend(page.get("items") or [])
        token = page.get("nextToken")
        if not token:
            return targets


def synchronize_gateway_targets(
    control: Any,
    gateway_id: str,
    *,
    sleep: Callable[[float], None] = time.sleep,
    poll_seconds: float = 5.0,
    max_polls: int = 60,
) -> list[dict[str, Any]]:
    """Re-synchronize every target of ``gateway_id`` and wait until each is ``READY``.

    The gateway caches a target's tool schema when the target is created or synchronized; a
    Runtime update alone leaves that cache stale, so a new tool or a new argument is missing
    from ``tools/list`` even though calls pass through. ``deploy`` calls this after an update.

    Returns one ``{"targetId", "name", "status"}`` per target. Raises :class:`StackError` when
    the gateway has no target, a target ends in a failed status, or it is still synchronizing
    after ``max_polls`` polls.
    """
    targets = _list_gateway_targets(control, gateway_id)
    if not targets:
        raise StackError(f"gateway {gateway_id} has no target to synchronize")
    ids = [target["targetId"] for target in targets]
    names = {target["targetId"]: target.get("name") or target["targetId"] for target in targets}
    control.synchronize_gateway_targets(gatewayIdentifier=gateway_id, targetIdList=ids)

    pending = set(ids)
    statuses: dict[str, str] = {}
    for _ in range(max_polls):
        for target_id in sorted(pending):
            described = control.get_gateway_target(gatewayIdentifier=gateway_id, targetId=target_id)
            status = described.get("status", "UNKNOWN")
            statuses[target_id] = status
            if status == "READY":
                pending.discard(target_id)
            elif status in TARGET_FAILED_STATUSES:
                reasons = "; ".join(described.get("statusReasons") or []) or "no reason reported"
                raise StackError(
                    f"gateway target {names[target_id]} ({target_id}) is {status}: {reasons}"
                )
        if not pending:
            break
        sleep(poll_seconds)
    else:
        still = ", ".join(f"{names[t]} ({statuses.get(t, '?')})" for t in sorted(pending))
        raise StackError(
            f"gateway target(s) still synchronizing after {int(max_polls * poll_seconds)} s: {still}"
        )
    return [{"targetId": t, "name": names[t], "status": statuses[t]} for t in ids]
