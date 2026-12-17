"""
stack.py: create-or-update through change sets, against botocore's Stubber.

The Stubber sits on real boto3 clients, so every request is validated against the service
model - a misspelled parameter or a wrong shape fails here rather than against the account. The
CloudFormation waiters run for real too: a stubbed ``describe_stacks`` in a terminal state makes
them return (or raise) on the first poll without sleeping.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

import boto3
import pytest
from botocore.stub import ANY, Stubber

from extensions.agentcore.gateway import stack as stack_mod
from extensions.agentcore.gateway.stack import (
    CAPABILITIES,
    EXTENSION_TAG,
    DeployOutcome,
    StackError,
    delete_stack,
    deploy_stack,
    ensure_ecr_repository,
    first_failure,
    stack_outputs,
    stack_status,
)

STACK = "lorekeeper-agentcore-gateway"
STACK_ID = f"arn:aws:cloudformation:us-east-1:123456789012:stack/{STACK}/0f0f0f0f"
CHANGE_SET_ID = "arn:aws:cloudformation:us-east-1:123456789012:changeSet/lorekeeper-x/1a1a1a1a"
TEMPLATE = "AWSTemplateFormatVersion: '2010-09-09'\nResources: {}\n"
PARAMETERS = {"ImageUri": "1234.dkr.ecr.us-east-1.amazonaws.com/r:t", "KbBucket": "kb"}
OUTPUTS = {"GatewayUrl": "https://gw.example/mcp", "GatewayId": "gw-1"}
NOW = datetime(2026, 9, 28, 12, 0, tzinfo=timezone.utc)
FAKE_ACCESS_KEY_ID = "x"
FAKE_ACCESS_KEY = "y"


def _client(service: str) -> Any:
    return boto3.client(
        service,
        region_name="us-east-1",
        aws_access_key_id=FAKE_ACCESS_KEY_ID,
        aws_secret_access_key=FAKE_ACCESS_KEY,
    )


@pytest.fixture
def cfn() -> Iterator[tuple[Any, Stubber]]:
    client = _client("cloudformation")
    with Stubber(client) as stubber:
        yield client, stubber
        stubber.assert_no_pending_responses()


@pytest.fixture
def ecr() -> Iterator[tuple[Any, Stubber]]:
    client = _client("ecr")
    with Stubber(client) as stubber:
        yield client, stubber
        stubber.assert_no_pending_responses()


def _stack(status: str, outputs: dict[str, str] | None = None) -> dict[str, Any]:
    stack: dict[str, Any] = {
        "StackId": STACK_ID,
        "StackName": STACK,
        "CreationTime": NOW,
        "StackStatus": status,
    }
    if outputs is not None:
        stack["Outputs"] = [{"OutputKey": k, "OutputValue": v} for k, v in outputs.items()]
    return {"Stacks": [stack]}


def _stub_stack_missing(stubber: Stubber) -> None:
    stubber.add_client_error(
        "describe_stacks",
        service_error_code="ValidationError",
        service_message=f"Stack with id {STACK} does not exist",
        http_status_code=400,
        expected_params={"StackName": STACK},
    )


def _stub_describe(stubber: Stubber, status: str, outputs: dict[str, str] | None = None) -> None:
    stubber.add_response("describe_stacks", _stack(status, outputs), {"StackName": STACK})


def _expected_create_change_set(change_set_type: str, extra_tags: dict[str, str] | None = None
                                ) -> dict[str, Any]:
    tags = {**EXTENSION_TAG, **(extra_tags or {})}
    return {
        "StackName": STACK,
        "TemplateBody": TEMPLATE,
        "Parameters": [{"ParameterKey": k, "ParameterValue": v} for k, v in PARAMETERS.items()],
        "Capabilities": CAPABILITIES,
        "ChangeSetName": ANY,
        "ChangeSetType": change_set_type,
        "Tags": [{"Key": k, "Value": v} for k, v in tags.items()],
        "Description": ANY,
    }


def _stub_create_change_set(stubber: Stubber, change_set_type: str,
                            extra_tags: dict[str, str] | None = None) -> None:
    stubber.add_response(
        "create_change_set",
        {"Id": CHANGE_SET_ID, "StackId": STACK_ID},
        _expected_create_change_set(change_set_type, extra_tags),
    )


def _stub_change_set_status(stubber: Stubber, status: str, reason: str | None = None) -> None:
    response: dict[str, Any] = {
        "ChangeSetId": CHANGE_SET_ID,
        "StackId": STACK_ID,
        "Status": status,
    }
    if reason is not None:
        response["StatusReason"] = reason
    stubber.add_response("describe_change_set", response, {"ChangeSetName": CHANGE_SET_ID})


def _event(logical_id: str, status: str, reason: str | None, at: datetime,
           resource_type: str = "AWS::BedrockAgentCore::Runtime") -> dict[str, Any]:
    event: dict[str, Any] = {
        "StackId": STACK_ID,
        "EventId": f"{logical_id}-{status}-{at.timestamp()}",
        "StackName": STACK,
        "Timestamp": at,
        "LogicalResourceId": logical_id,
        "ResourceType": resource_type,
        "ResourceStatus": status,
    }
    if reason is not None:
        event["ResourceStatusReason"] = reason
    return event


# --- deploy_stack: create ---------------------------------------------------------------------


def test_create_path_when_the_stack_does_not_exist(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_stack_missing(stubber)
    _stub_create_change_set(stubber, "CREATE", extra_tags={"team": "lore"})
    _stub_change_set_status(stubber, "CREATE_PENDING")
    _stub_change_set_status(stubber, "CREATE_IN_PROGRESS")
    _stub_change_set_status(stubber, "CREATE_COMPLETE")
    stubber.add_response("execute_change_set", {}, {"ChangeSetName": CHANGE_SET_ID})
    _stub_describe(stubber, "CREATE_COMPLETE", OUTPUTS)  # the waiter's poll
    _stub_describe(stubber, "CREATE_COMPLETE", OUTPUTS)  # stack_outputs
    slept: list[float] = []

    result = deploy_stack(
        client,
        stack_name=STACK,
        template_body=TEMPLATE,
        parameters=PARAMETERS,
        tags={"team": "lore"},
        sleep=slept.append,
        poll_seconds=2.5,
    )

    assert result.outcome is DeployOutcome.CREATED
    assert result.change_set_id == CHANGE_SET_ID
    assert result.stack_id == STACK_ID
    assert result.outputs == OUTPUTS
    assert slept == [2.5, 2.5]


def test_review_in_progress_counts_as_not_yet_created(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_describe(stubber, "REVIEW_IN_PROGRESS")
    _stub_create_change_set(stubber, "CREATE")
    _stub_change_set_status(stubber, "CREATE_COMPLETE")

    result = deploy_stack(
        client, stack_name=STACK, template_body=TEMPLATE, parameters=PARAMETERS,
        execute=False, sleep=lambda s: None,
    )

    assert result.outcome is DeployOutcome.REVIEW


def test_change_set_name_is_a_valid_cloudformation_name(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_stack_missing(stubber)
    captured: dict[str, Any] = {}
    _stub_create_change_set(stubber, "CREATE")
    _stub_change_set_status(stubber, "CREATE_COMPLETE")
    client.meta.events.register("before-parameter-build.cloudformation.CreateChangeSet",
                                lambda params, **kw: captured.update(params))
    deploy_stack(client, stack_name=STACK, template_body=TEMPLATE, parameters=PARAMETERS,
                 execute=False, sleep=lambda s: None)

    name = captured["ChangeSetName"]
    assert name.startswith("lorekeeper-")
    assert name[0].isalpha() and all(c.isalnum() or c == "-" for c in name)
    assert len(name) <= 128


# --- deploy_stack: update ---------------------------------------------------------------------


def test_update_path_when_the_stack_exists(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_describe(stubber, "CREATE_COMPLETE", OUTPUTS)
    _stub_create_change_set(stubber, "UPDATE")
    _stub_change_set_status(stubber, "CREATE_COMPLETE")
    stubber.add_response("execute_change_set", {}, {"ChangeSetName": CHANGE_SET_ID})
    _stub_describe(stubber, "UPDATE_COMPLETE", OUTPUTS)  # the waiter's poll
    _stub_describe(stubber, "UPDATE_COMPLETE", OUTPUTS)  # stack_outputs

    result = deploy_stack(
        client, stack_name=STACK, template_body=TEMPLATE, parameters=PARAMETERS,
        sleep=lambda s: None,
    )

    assert result.outcome is DeployOutcome.UPDATED
    assert result.outputs == OUTPUTS


def test_no_wait_returns_right_after_execute(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_describe(stubber, "UPDATE_COMPLETE", OUTPUTS)
    _stub_create_change_set(stubber, "UPDATE")
    _stub_change_set_status(stubber, "CREATE_COMPLETE")
    stubber.add_response("execute_change_set", {}, {"ChangeSetName": CHANGE_SET_ID})

    result = deploy_stack(
        client, stack_name=STACK, template_body=TEMPLATE, parameters=PARAMETERS,
        wait=False, sleep=lambda s: None,
    )

    assert result.outcome is DeployOutcome.UPDATED
    assert result.outputs == {}
    assert result.change_set_id == CHANGE_SET_ID


# --- deploy_stack: unchanged ------------------------------------------------------------------


@pytest.mark.parametrize("reason", [
    ("The submitted information didn't contain changes. Submit different information to create "
     "a change set."),
    "No updates are to be performed.",
])
def test_a_change_set_without_changes_is_deleted_and_reported_unchanged(
    cfn: tuple[Any, Stubber], reason: str,
) -> None:
    client, stubber = cfn
    _stub_describe(stubber, "UPDATE_COMPLETE", OUTPUTS)
    _stub_create_change_set(stubber, "UPDATE")
    _stub_change_set_status(stubber, "FAILED", reason)
    stubber.add_response("delete_change_set", {}, {"ChangeSetName": CHANGE_SET_ID})
    _stub_describe(stubber, "UPDATE_COMPLETE", OUTPUTS)  # stack_outputs

    result = deploy_stack(
        client, stack_name=STACK, template_body=TEMPLATE, parameters=PARAMETERS,
        sleep=lambda s: None,
    )

    assert result.outcome is DeployOutcome.UNCHANGED
    assert result.change_set_id == CHANGE_SET_ID
    assert result.outputs == OUTPUTS


def test_an_empty_create_change_set_leaves_the_review_stack_alone(
    cfn: tuple[Any, Stubber],
) -> None:
    client, stubber = cfn
    _stub_stack_missing(stubber)
    _stub_create_change_set(stubber, "CREATE")
    _stub_change_set_status(stubber, "FAILED", "The submitted information didn't contain changes.")
    stubber.add_response("delete_change_set", {}, {"ChangeSetName": CHANGE_SET_ID})
    # No delete_stack and no describe_stacks follow: the stack is reported, not touched.

    result = deploy_stack(
        client, stack_name=STACK, template_body=TEMPLATE, parameters=PARAMETERS,
        sleep=lambda s: None,
    )

    assert result.outcome is DeployOutcome.UNCHANGED
    assert result.outputs == {}


def test_any_other_change_set_failure_raises_with_the_reason(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_describe(stubber, "UPDATE_COMPLETE")
    _stub_create_change_set(stubber, "UPDATE")
    _stub_change_set_status(stubber, "FAILED", "Parameter 'KbBucket' must have a value")

    with pytest.raises(StackError, match="Parameter 'KbBucket' must have a value"):
        deploy_stack(client, stack_name=STACK, template_body=TEMPLATE, parameters=PARAMETERS,
                     sleep=lambda s: None)


# --- deploy_stack: execute=False --------------------------------------------------------------


def test_execute_false_leaves_the_change_set_for_review(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_describe(stubber, "UPDATE_COMPLETE", OUTPUTS)
    _stub_create_change_set(stubber, "UPDATE")
    _stub_change_set_status(stubber, "CREATE_COMPLETE")
    # Nothing else is stubbed: execute_change_set would fail the test as an unexpected call.

    result = deploy_stack(
        client, stack_name=STACK, template_body=TEMPLATE, parameters=PARAMETERS,
        execute=False, sleep=lambda s: None,
    )

    assert result.outcome is DeployOutcome.REVIEW
    assert result.change_set_id == CHANGE_SET_ID
    assert result.stack_id == STACK_ID
    assert result.outputs == {}


# --- deploy_stack: failure --------------------------------------------------------------------


def test_a_failed_create_surfaces_the_first_failed_resource_event(
    cfn: tuple[Any, Stubber],
) -> None:
    client, stubber = cfn
    _stub_stack_missing(stubber)
    _stub_create_change_set(stubber, "CREATE")
    _stub_change_set_status(stubber, "CREATE_COMPLETE")
    stubber.add_response("execute_change_set", {}, {"ChangeSetName": CHANGE_SET_ID})
    _stub_describe(stubber, "ROLLBACK_COMPLETE")  # the waiter's poll: a failure state
    t0 = NOW
    stubber.add_response("describe_stack_events", {"StackEvents": [
        # Newest first, the way the API returns them.
        _event(STACK, "ROLLBACK_COMPLETE", None, t0 + timedelta(minutes=4),
               "AWS::CloudFormation::Stack"),
        _event("Gateway", "CREATE_FAILED", "Resource creation cancelled",
               t0 + timedelta(minutes=3), "AWS::BedrockAgentCore::Gateway"),
        _event("Runtime", "CREATE_FAILED",
               "Resource handler returned message: image not found (Service: BedrockAgentCore)",
               t0 + timedelta(minutes=2)),
        _event("RuntimeExecutionRole", "CREATE_COMPLETE", None, t0 + timedelta(minutes=1),
               "AWS::IAM::Role"),
        _event(STACK, "CREATE_IN_PROGRESS", "User Initiated", t0, "AWS::CloudFormation::Stack"),
    ]}, {"StackName": STACK})

    with pytest.raises(StackError) as excinfo:
        deploy_stack(client, stack_name=STACK, template_body=TEMPLATE, parameters=PARAMETERS,
                     sleep=lambda s: None)

    message = str(excinfo.value)
    assert "Runtime" in message
    assert "image not found" in message
    assert "Resource creation cancelled" not in message  # the later cascade is not the cause
    assert "ROLLBACK_COMPLETE" in message
    assert "destroy" in message  # the re-run path: a rolled-back first create must be deleted


def test_a_rolled_back_first_create_is_refused_before_a_change_set_is_made(
    cfn: tuple[Any, Stubber],
) -> None:
    client, stubber = cfn
    _stub_describe(stubber, "ROLLBACK_COMPLETE")

    with pytest.raises(StackError, match="ROLLBACK_COMPLETE"):
        deploy_stack(client, stack_name=STACK, template_body=TEMPLATE, parameters=PARAMETERS,
                     sleep=lambda s: None)


def test_first_failure_ignores_failures_from_an_earlier_operation() -> None:
    t0 = NOW
    events = [  # newest first
        _event("Gateway", "UPDATE_FAILED", "this run", t0 + timedelta(minutes=2)),
        _event(STACK, "UPDATE_IN_PROGRESS", "User Initiated", t0 + timedelta(minutes=1),
               "AWS::CloudFormation::Stack"),
        _event("Runtime", "CREATE_FAILED", "last week", t0 - timedelta(days=7)),
    ]
    failure = first_failure(events)
    assert failure is not None
    assert failure["LogicalResourceId"] == "Gateway"
    assert failure["ResourceStatusReason"] == "this run"


def test_first_failure_is_none_without_a_failed_event() -> None:
    assert first_failure([_event("Runtime", "CREATE_COMPLETE", None, NOW)]) is None
    assert first_failure([]) is None


# --- stack_status / stack_outputs / delete_stack ----------------------------------------------


def test_stack_status_is_none_for_a_missing_stack(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_stack_missing(stubber)
    assert stack_status(client, STACK) is None


def test_stack_status_returns_the_status(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_describe(stubber, "UPDATE_COMPLETE")
    assert stack_status(client, STACK) == "UPDATE_COMPLETE"


def test_stack_status_propagates_other_errors(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    stubber.add_client_error("describe_stacks", service_error_code="AccessDenied",
                             service_message="nope", http_status_code=403)
    with pytest.raises(stack_mod.ClientError):
        stack_status(client, STACK)


def test_stack_outputs_maps_key_to_value(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_describe(stubber, "CREATE_COMPLETE", OUTPUTS)
    assert stack_outputs(client, STACK) == OUTPUTS


def test_stack_outputs_is_empty_when_the_stack_has_none(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_describe(stubber, "REVIEW_IN_PROGRESS")
    assert stack_outputs(client, STACK) == {}


def test_stack_outputs_raises_for_a_missing_stack(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    _stub_stack_missing(stubber)
    with pytest.raises(StackError, match="does not exist"):
        stack_outputs(client, STACK)


def test_delete_stack_waits_for_completion(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    stubber.add_response("delete_stack", {}, {"StackName": STACK})
    _stub_describe(stubber, "DELETE_COMPLETE")  # the waiter's poll
    delete_stack(client, STACK)


def test_delete_stack_without_wait_returns_immediately(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    stubber.add_response("delete_stack", {}, {"StackName": STACK})
    delete_stack(client, STACK, wait=False)


def test_delete_stack_surfaces_the_failed_event(cfn: tuple[Any, Stubber]) -> None:
    client, stubber = cfn
    stubber.add_response("delete_stack", {}, {"StackName": STACK})
    _stub_describe(stubber, "DELETE_FAILED")
    stubber.add_response("describe_stack_events", {"StackEvents": [
        _event("Gateway", "DELETE_FAILED", "Gateway still has targets", NOW + timedelta(minutes=1),
               "AWS::BedrockAgentCore::Gateway"),
        _event(STACK, "DELETE_IN_PROGRESS", "User Initiated", NOW, "AWS::CloudFormation::Stack"),
    ]}, {"StackName": STACK})

    with pytest.raises(StackError, match="Gateway still has targets"):
        delete_stack(client, STACK)


# --- ensure_ecr_repository --------------------------------------------------------------------


def test_ensure_ecr_repository_returns_the_existing_uri(ecr: tuple[Any, Stubber]) -> None:
    client, stubber = ecr
    uri = "123456789012.dkr.ecr.us-east-1.amazonaws.com/lorekeeper-agentcore-gateway"
    stubber.add_response(
        "describe_repositories",
        {"repositories": [{"repositoryName": "lorekeeper-agentcore-gateway", "repositoryUri": uri}]},
        {"repositoryNames": ["lorekeeper-agentcore-gateway"]},
    )
    assert ensure_ecr_repository(client, "lorekeeper-agentcore-gateway") == uri


def test_ensure_ecr_repository_creates_a_missing_one_with_scan_on_push(
    ecr: tuple[Any, Stubber],
) -> None:
    client, stubber = ecr
    uri = "123456789012.dkr.ecr.us-east-1.amazonaws.com/lorekeeper-agentcore-gateway"
    stubber.add_client_error(
        "describe_repositories",
        service_error_code="RepositoryNotFoundException",
        service_message="The repository with name 'lorekeeper-agentcore-gateway' does not exist",
        http_status_code=400,
        expected_params={"repositoryNames": ["lorekeeper-agentcore-gateway"]},
    )
    stubber.add_response(
        "create_repository",
        {"repository": {"repositoryName": "lorekeeper-agentcore-gateway", "repositoryUri": uri}},
        {
            "repositoryName": "lorekeeper-agentcore-gateway",
            "imageScanningConfiguration": {"scanOnPush": True},
            "tags": [{"Key": k, "Value": v} for k, v in EXTENSION_TAG.items()],
        },
    )
    assert ensure_ecr_repository(client, "lorekeeper-agentcore-gateway") == uri


def test_ensure_ecr_repository_propagates_other_errors(ecr: tuple[Any, Stubber]) -> None:
    client, stubber = ecr
    stubber.add_client_error("describe_repositories", service_error_code="AccessDeniedException",
                             service_message="nope", http_status_code=403)
    with pytest.raises(stack_mod.ClientError):
        ensure_ecr_repository(client, "lorekeeper-agentcore-gateway")


# --- synchronize_gateway_targets ---------------------------------------------------------------


class _FakeControl:
    """A control-plane client whose target statuses are scripted per poll."""

    def __init__(self, pages: list[dict[str, Any]], statuses: dict[str, list[str]]) -> None:
        self.pages = pages
        self.statuses = {k: list(v) for k, v in statuses.items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def list_gateway_targets(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("list_gateway_targets", kwargs))
        index = int(kwargs.get("nextToken") or 0)
        return self.pages[index]

    def synchronize_gateway_targets(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("synchronize_gateway_targets", kwargs))
        return {"targets": [{"targetId": t, "status": "SYNCHRONIZING"} for t in kwargs["targetIdList"]]}

    def get_gateway_target(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(("get_gateway_target", kwargs))
        queue = self.statuses[kwargs["targetId"]]
        status = queue.pop(0) if len(queue) > 1 else queue[0]
        described: dict[str, Any] = {"targetId": kwargs["targetId"], "status": status,
                                     "name": f"name-{kwargs['targetId']}"}
        if status in stack_mod.TARGET_FAILED_STATUSES:
            described["statusReasons"] = ["runtime returned 403"]
        return described


def test_synchronize_pages_through_targets_and_waits_for_ready() -> None:
    control = _FakeControl(
        pages=[{"items": [{"targetId": "t1", "name": "lorekeeper-mcp"}], "nextToken": "1"},
               {"items": [{"targetId": "t2", "name": "other"}]}],
        statuses={"t1": ["SYNCHRONIZING", "SYNCHRONIZING", "READY"], "t2": ["READY"]},
    )
    slept: list[float] = []
    result = stack_mod.synchronize_gateway_targets(
        control, "gw-1", sleep=slept.append, poll_seconds=2.0,
    )
    assert result == [{"targetId": "t1", "name": "lorekeeper-mcp", "status": "READY"},
                      {"targetId": "t2", "name": "other", "status": "READY"}]
    sync_calls = [c for c in control.calls if c[0] == "synchronize_gateway_targets"]
    assert sync_calls == [("synchronize_gateway_targets",
                           {"gatewayIdentifier": "gw-1", "targetIdList": ["t1", "t2"]})]
    assert slept == [2.0, 2.0]  # two polls saw t1 still synchronizing
    # t2 was READY on its first poll and is not polled again.
    assert sum(1 for c in control.calls if c[0] == "get_gateway_target"
               and c[1]["targetId"] == "t2") == 1


def test_synchronize_raises_with_the_reason_when_a_target_fails() -> None:
    control = _FakeControl(
        pages=[{"items": [{"targetId": "t1", "name": "lorekeeper-mcp"}]}],
        statuses={"t1": ["SYNCHRONIZING", "SYNCHRONIZE_UNSUCCESSFUL"]},
    )
    with pytest.raises(stack_mod.StackError, match="lorekeeper-mcp .* SYNCHRONIZE_UNSUCCESSFUL: runtime returned 403"):
        stack_mod.synchronize_gateway_targets(control, "gw-1", sleep=lambda s: None)


def test_synchronize_gives_up_after_max_polls_and_says_so() -> None:
    control = _FakeControl(
        pages=[{"items": [{"targetId": "t1", "name": "lorekeeper-mcp"}]}],
        statuses={"t1": ["SYNCHRONIZING"]},
    )
    with pytest.raises(stack_mod.StackError, match="still synchronizing after 6 s"):
        stack_mod.synchronize_gateway_targets(
            control, "gw-1", sleep=lambda s: None, poll_seconds=2.0, max_polls=3,
        )


def test_synchronize_refuses_a_gateway_without_targets() -> None:
    control = _FakeControl(pages=[{"items": []}], statuses={})
    with pytest.raises(stack_mod.StackError, match="no target"):
        stack_mod.synchronize_gateway_targets(control, "gw-1", sleep=lambda s: None)
