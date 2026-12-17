"""
The CloudFormation template is data, so these tests read it the way CloudFormation would
and pin the template contract - parameter and output names, the three AgentCore resources, the IAM
grants (least privilege, no wildcards on S3 or Bedrock) and the hand-encoded Runtime endpoint.

Hermetic: no AWS, no network. The cfn-lint test runs only when the executable is on PATH; cfn-lint
carries the resource schemas, so it catches a misspelled property these structural tests cannot.
"""

from __future__ import annotations

import copy
import re
import shutil
import subprocess
from typing import Any

import pytest

from extensions.agentcore.gateway import template as tpl

NO_VALUE = {"Ref": "AWS::NoValue"}


@pytest.fixture(scope="module")
def doc() -> dict[str, Any]:
    return tpl.load_template()


def _only(doc: dict[str, Any], resource_type: str) -> dict[str, Any]:
    (resource,) = tpl.resources_of_type(doc, resource_type).values()
    return resource["Properties"]


def _role_statements(doc: dict[str, Any], logical_id: str) -> list[dict[str, Any]]:
    return [stmt for role, stmt in tpl.iam_statements(doc) if role == logical_id]


# --- loading -----------------------------------------------------------------------------------


def test_the_template_loads_with_the_short_form_tags_resolved(doc: dict[str, Any]) -> None:
    assert doc["AWSTemplateFormatVersion"] == "2010-09-09"
    assert doc["Description"].strip()
    assert {"Parameters", "Conditions", "Resources", "Outputs"} <= set(doc)
    # A short-form tag reads as its long form, the way CloudFormation's JSON has it.
    assert "Fn::Sub" in doc["Outputs"]["RuntimeMcpUrl"]["Value"]
    assert doc["Outputs"]["GatewayUrl"]["Value"] == {"Fn::GetAtt": ["Gateway", "GatewayUrl"]}


def test_template_body_is_the_file_verbatim_and_parses_to_the_same_document(
    doc: dict[str, Any],
) -> None:
    body = tpl.template_body()
    assert body == tpl.TEMPLATE_PATH.read_text(encoding="utf-8")
    assert tpl.parse_cloudformation(body) == doc


# --- parameters and outputs -------------------------------------------------------------------


def test_parameters_constant_names_exactly_the_template_parameters(doc: dict[str, Any]) -> None:
    assert tuple(doc["Parameters"]) == tpl.PARAMETERS
    assert len(set(tpl.PARAMETERS)) == len(tpl.PARAMETERS)


def test_outputs_constant_names_exactly_the_template_outputs(doc: dict[str, Any]) -> None:
    assert tuple(doc["Outputs"]) == tpl.OUTPUTS
    assert len(set(tpl.OUTPUTS)) == len(tpl.OUTPUTS)


def test_parameter_defaults_and_choices_follow_ll00(doc: dict[str, Any]) -> None:
    params = doc["Parameters"]
    assert "Default" not in params["ImageUri"]
    assert "Default" not in params["KbBucket"]
    assert params["RuntimeName"]["Default"] == "lorekeeper_mcp"
    assert params["GatewayName"]["Default"] == "lorekeeper-gateway"
    assert params["TargetName"]["Default"] == "lorekeeper-mcp"
    assert params["VectorBucket"]["Default"] == ""
    assert params["VectorIndexName"]["Default"] == "components"
    assert params["EmbeddingModelId"]["Default"] == "global.cohere.embed-v4:0"
    assert str(params["EmbeddingDimension"]["Default"]) == "1536"
    assert params["InboundAuthMode"]["Default"] == "AWS_IAM"
    assert set(params["InboundAuthMode"]["AllowedValues"]) == {"AWS_IAM", "NONE", "CUSTOM_JWT"}
    assert params["JwtDiscoveryUrl"]["Default"] == ""
    assert params["JwtAllowedClients"]["Type"] == "CommaDelimitedList"
    assert params["JwtAllowedAudience"]["Type"] == "CommaDelimitedList"
    assert params["SearchType"]["Default"] == "SEMANTIC"
    assert set(params["SearchType"]["AllowedValues"]) == {"SEMANTIC", "NONE"}
    assert params["LogLevel"]["Default"] == "INFO"


def test_outputs_are_read_from_the_resources(doc: dict[str, Any]) -> None:
    values = {name: out["Value"] for name, out in doc["Outputs"].items()}
    assert values["GatewayUrl"] == {"Fn::GetAtt": ["Gateway", "GatewayUrl"]}
    assert values["GatewayArn"] == {"Fn::GetAtt": ["Gateway", "GatewayArn"]}
    assert values["GatewayId"] == {"Fn::GetAtt": ["Gateway", "GatewayIdentifier"]}
    assert values["RuntimeArn"] == {"Fn::GetAtt": ["Runtime", "AgentRuntimeArn"]}
    assert values["RuntimeId"] == {"Fn::GetAtt": ["Runtime", "AgentRuntimeId"]}
    assert values["RuntimeExecutionRoleArn"] == {"Fn::GetAtt": ["RuntimeExecutionRole", "Arn"]}
    assert values["GatewayServiceRoleArn"] == {"Fn::GetAtt": ["GatewayServiceRole", "Arn"]}
    assert values["InboundAuthMode"] == {"Ref": "InboundAuthMode"}


# --- resources --------------------------------------------------------------------------------


def test_the_three_agentcore_resource_types_appear_exactly_once_each(doc: dict[str, Any]) -> None:
    for resource_type in tpl.AGENTCORE_RESOURCE_TYPES:
        assert len(tpl.resources_of_type(doc, resource_type)) == 1, resource_type
    assert set(tpl.resources_of_type(doc, tpl.RUNTIME_TYPE)) == {"Runtime"}
    assert set(tpl.resources_of_type(doc, tpl.GATEWAY_TYPE)) == {"Gateway"}
    assert set(tpl.resources_of_type(doc, tpl.GATEWAY_TARGET_TYPE)) == {"GatewayTarget"}
    assert set(tpl.resources_of_type(doc, "AWS::IAM::Role")) == {
        "RuntimeExecutionRole",
        "GatewayServiceRole",
    }


def test_runtime_speaks_mcp_on_a_public_network_from_the_image_parameter(
    doc: dict[str, Any],
) -> None:
    runtime = _only(doc, tpl.RUNTIME_TYPE)
    assert runtime["ProtocolConfiguration"] == "MCP"
    assert runtime["NetworkConfiguration"] == {"NetworkMode": "PUBLIC"}
    assert runtime["AgentRuntimeArtifact"] == {
        "ContainerConfiguration": {"ContainerUri": {"Ref": "ImageUri"}}
    }
    assert runtime["AgentRuntimeName"] == {"Ref": "RuntimeName"}
    assert runtime["RoleArn"] == {"Fn::GetAtt": ["RuntimeExecutionRole", "Arn"]}
    # IAM SigV4 inbound: the gateway's service role is the only caller.
    assert "AuthorizerConfiguration" not in runtime


def test_runtime_environment_names_the_store_and_disables_the_config_file(
    doc: dict[str, Any],
) -> None:
    env = _only(doc, tpl.RUNTIME_TYPE)["EnvironmentVariables"]
    assert set(env) == {
        "LOREKEEPER_AWS_REGION",
        "LOREKEEPER_S3_KB_BUCKET",
        "LOREKEEPER_S3_VECTOR_BUCKET",
        "LOREKEEPER_VECTOR_INDEX_NAME",
        "LOREKEEPER_MODELS__EMBEDDING__ID",
        "LOREKEEPER_MODELS__EMBEDDING__DIMENSION",
        "LOREKEEPER_LOG_LEVEL",
        "LOREKEEPER_CONFIG",
    }
    assert env["LOREKEEPER_AWS_REGION"] == {"Ref": "AWS::Region"}
    assert env["LOREKEEPER_S3_KB_BUCKET"] == {"Ref": "KbBucket"}
    assert env["LOREKEEPER_S3_VECTOR_BUCKET"] == {"Ref": "VectorBucket"}
    assert env["LOREKEEPER_VECTOR_INDEX_NAME"] == {"Ref": "VectorIndexName"}
    assert env["LOREKEEPER_MODELS__EMBEDDING__ID"] == {"Ref": "EmbeddingModelId"}
    assert env["LOREKEEPER_MODELS__EMBEDDING__DIMENSION"] == {"Ref": "EmbeddingDimension"}
    assert env["LOREKEEPER_LOG_LEVEL"] == {"Ref": "LogLevel"}
    assert env["LOREKEEPER_CONFIG"] == "/nonexistent.toml"


def test_gateway_inbound_auth_and_search_follow_their_parameters(doc: dict[str, Any]) -> None:
    gateway = _only(doc, tpl.GATEWAY_TYPE)
    assert gateway["Name"] == {"Ref": "GatewayName"}
    assert gateway["ProtocolType"] == "MCP"
    assert gateway["RoleArn"] == {"Fn::GetAtt": ["GatewayServiceRole", "Arn"]}
    assert gateway["AuthorizerType"] == {"Ref": "InboundAuthMode"}

    condition, jwt, otherwise = gateway["AuthorizerConfiguration"]["Fn::If"]
    assert condition == "UseJwt"
    assert otherwise == NO_VALUE
    authorizer = jwt["CustomJWTAuthorizer"]
    assert authorizer["DiscoveryUrl"] == {"Ref": "JwtDiscoveryUrl"}
    # Empty lists are rejected by the API (minItems 1), so each list is guarded on its own.
    assert authorizer["AllowedClients"]["Fn::If"][1] == {"Ref": "JwtAllowedClients"}
    assert authorizer["AllowedClients"]["Fn::If"][2] == NO_VALUE
    assert authorizer["AllowedAudience"]["Fn::If"][1] == {"Ref": "JwtAllowedAudience"}
    assert authorizer["AllowedAudience"]["Fn::If"][2] == NO_VALUE

    assert gateway["ProtocolConfiguration"]["Fn::If"] == [
        "SemanticSearch",
        {"Mcp": {"SearchType": "SEMANTIC"}},
        NO_VALUE,
    ]
    assert {"UseJwt", "SemanticSearch", "HasVectorBucket"} <= set(doc["Conditions"])


def test_target_uses_the_gateway_iam_role_signing_for_bedrock_agentcore(
    doc: dict[str, Any],
) -> None:
    target = _only(doc, tpl.GATEWAY_TARGET_TYPE)
    assert target["GatewayIdentifier"] in ({"Fn::GetAtt": ["Gateway", "GatewayIdentifier"]},
        {"Ref": "Gateway"})
    assert target["Name"] == {"Ref": "TargetName"}
    assert target["CredentialProviderConfigurations"] == [
        {
            "CredentialProviderType": "GATEWAY_IAM_ROLE",
            "CredentialProvider": {
                "IamCredentialProvider": {
                    "Service": "bedrock-agentcore",
                    "Region": {"Ref": "AWS::Region"},
                }
            },
        }
    ]


def test_target_endpoint_is_the_hand_url_encoded_runtime_arn(doc: dict[str, Any]) -> None:
    target = _only(doc, tpl.GATEWAY_TARGET_TYPE)
    endpoint = target["TargetConfiguration"]["Mcp"]["McpServer"]["Endpoint"]
    text = endpoint["Fn::Sub"]
    assert isinstance(text, str)
    assert text.startswith("https://bedrock-agentcore.${AWS::Region}.amazonaws.com/runtimes/")
    assert "arn%3Aaws%3Abedrock-agentcore%3A${AWS::Region}%3A${AWS::AccountId}" in text
    assert "%3Aruntime%2F${Runtime.AgentRuntimeId}" in text
    assert text.endswith("/invocations?qualifier=DEFAULT")
    # No raw ':' or '/' from the ARN survives in the path segment (placeholders aside).
    path_segment = text.split("/runtimes/", 1)[1].split("/invocations", 1)[0]
    literal = re.sub(r"\$\{[^}]+\}", "", path_segment)
    assert ":" not in literal and "/" not in literal
    # The same URL is what the RuntimeMcpUrl output advertises.
    assert doc["Outputs"]["RuntimeMcpUrl"]["Value"] == endpoint


# --- IAM --------------------------------------------------------------------------------------


def test_both_trust_policies_are_scoped_to_this_account_and_service(doc: dict[str, Any]) -> None:
    roles = tpl.resources_of_type(doc, "AWS::IAM::Role")
    for logical_id in ("RuntimeExecutionRole", "GatewayServiceRole"):
        trust = roles[logical_id]["Properties"]["AssumeRolePolicyDocument"]
        assert trust["Version"] == "2012-10-17"
        for statement in tpl.as_list(trust["Statement"]):
            assert statement["Effect"] == "Allow", logical_id
            assert statement["Principal"] == {"Service": "bedrock-agentcore.amazonaws.com"}
            assert tpl.as_list(statement["Action"]) == ["sts:AssumeRole"]
            condition = statement["Condition"]
            assert condition["StringEquals"]["aws:SourceAccount"] == {"Ref": "AWS::AccountId"}
            source_arn = condition["ArnLike"]["aws:SourceArn"]["Fn::Sub"]
            assert source_arn == "arn:aws:bedrock-agentcore:${AWS::Region}:${AWS::AccountId}:*"


def test_roles_are_unnamed_so_capability_iam_suffices(doc: dict[str, Any]) -> None:
    for logical_id, role in tpl.resources_of_type(doc, "AWS::IAM::Role").items():
        assert "RoleName" not in role["Properties"], logical_id
        assert "ManagedPolicyArns" not in role["Properties"], logical_id


def test_no_statement_grants_wildcards_on_s3_s3vectors_or_bedrock(doc: dict[str, Any]) -> None:
    guarded = ("s3:", "s3vectors:", "bedrock:")
    for logical_id, statement in tpl.iam_statements(doc):
        assert statement["Effect"] == "Allow"
        actions = tpl.as_list(statement["Action"])
        resources = tpl.as_list(statement["Resource"])
        assert "*" not in actions, logical_id
        for action in actions:
            assert action not in ("s3:*", "s3vectors:*", "bedrock:*"), logical_id
            assert not (action.startswith(guarded) and action.endswith("*")), action
            if action.startswith(guarded):
                assert "*" not in resources, (logical_id, action)
        assert "NotAction" not in statement and "NotResource" not in statement


def test_runtime_role_grants_exactly_what_the_serve_path_calls(doc: dict[str, Any]) -> None:
    statements = _role_statements(doc, "RuntimeExecutionRole")
    by_prefix: dict[str, set[str]] = {"s3:": set(), "s3vectors:": set(), "bedrock:": set()}
    for statement in statements:
        for action in tpl.as_list(statement["Action"]):
            for prefix, seen in by_prefix.items():
                if action.startswith(prefix):
                    seen.add(action)
    # S3Storage on the serve path: list_objects_v2 (paginated) + get_object, nothing else.
    assert by_prefix["s3:"] == {"s3:GetObject", "s3:ListBucket"}
    # S3VectorsClient.query is the only s3vectors call the MCP server makes; with
    # returnMetadata it is authorized as QueryVectors plus GetVectors.
    assert by_prefix["s3vectors:"] == {"s3vectors:QueryVectors", "s3vectors:GetVectors"}
    # EmbeddingGenerator.generate_embedding -> bedrock-runtime invoke_model.
    assert by_prefix["bedrock:"] == {"bedrock:InvokeModel"}

    subs = [
        r["Fn::Sub"] if isinstance(r, dict) else r
        for statement in statements
        for r in tpl.as_list(statement["Resource"])
    ]
    assert "arn:aws:s3:::${KbBucket}" in subs
    assert "arn:aws:s3:::${KbBucket}/*" in subs
    assert "arn:aws:s3vectors:${AWS::Region}:${AWS::AccountId}:bucket/${VectorBucket}" in subs
    assert (
        "arn:aws:s3vectors:${AWS::Region}:${AWS::AccountId}:bucket/${VectorBucket}/index/*" in subs
    )
    # A global. inference profile fans out to foundation models in other regions.
    assert "arn:aws:bedrock:*::foundation-model/*" in subs
    assert "arn:aws:bedrock:${AWS::Region}:${AWS::AccountId}:inference-profile/*" in subs


def test_vector_index_grant_exists_only_when_a_vector_bucket_is_named(
    doc: dict[str, Any],
) -> None:
    role = tpl.resources_of_type(doc, "AWS::IAM::Role")["RuntimeExecutionRole"]
    conditional = [
        raw
        for policy in role["Properties"]["Policies"]
        for raw in policy["PolicyDocument"]["Statement"]
        if isinstance(raw, dict) and "Fn::If" in raw
    ]
    assert len(conditional) == 1
    condition, granted, otherwise = conditional[0]["Fn::If"]
    assert condition == "HasVectorBucket"
    assert tpl.as_list(granted["Action"]) == ["s3vectors:QueryVectors", "s3vectors:GetVectors"]
    assert otherwise == NO_VALUE
    assert doc["Conditions"]["HasVectorBucket"] == {
        "Fn::Not": [{"Fn::Equals": [{"Ref": "VectorBucket"}, ""]}]
    }


def test_runtime_role_carries_the_documented_platform_statements(doc: dict[str, Any]) -> None:
    actions = {
        action
        for statement in _role_statements(doc, "RuntimeExecutionRole")
        for action in tpl.as_list(statement["Action"])
    }
    assert {"ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:GetAuthorizationToken"} <= actions
    assert {"logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"} <= actions
    assert {"logs:DescribeLogStreams", "logs:DescribeLogGroups", "logs:PutResourcePolicy"} <= actions
    assert {"xray:PutTraceSegments", "xray:PutTelemetryRecords"} <= actions
    assert {"xray:GetSamplingRules", "xray:GetSamplingTargets"} <= actions
    assert "cloudwatch:PutMetricData" in actions
    assert {
        "bedrock-agentcore:GetWorkloadAccessToken",
        "bedrock-agentcore:GetWorkloadAccessTokenForJWT",
        "bedrock-agentcore:GetWorkloadAccessTokenForUserId",
    } <= actions
    # PutMetricData is the one non-S3/Bedrock "*" grant, and it is namespace-scoped.
    for statement in _role_statements(doc, "RuntimeExecutionRole"):
        if "cloudwatch:PutMetricData" in tpl.as_list(statement["Action"]):
            assert statement["Condition"] == {
                "StringEquals": {"cloudwatch:namespace": "bedrock-agentcore"}
            }


def test_gateway_role_may_only_invoke_the_runtime(doc: dict[str, Any]) -> None:
    statements = _role_statements(doc, "GatewayServiceRole")
    assert len(statements) == 1
    (statement,) = statements
    assert tpl.as_list(statement["Action"]) == ["bedrock-agentcore:InvokeAgentRuntime"]
    assert tpl.as_list(statement["Resource"]) == [
        {"Fn::GetAtt": ["Runtime", "AgentRuntimeArn"]},
        {"Fn::Sub": "${Runtime.AgentRuntimeArn}/runtime-endpoint/*"},
    ]


# --- validate_structure -----------------------------------------------------------------------


def test_validate_structure_accepts_the_shipped_template(doc: dict[str, Any]) -> None:
    assert tpl.validate_structure(doc) == []


def test_validate_structure_reports_a_missing_output(doc: dict[str, Any]) -> None:
    broken = copy.deepcopy(doc)
    del broken["Outputs"]["GatewayUrl"]
    problems = tpl.validate_structure(broken)
    assert problems
    assert any("GatewayUrl" in problem for problem in problems)


def test_validate_structure_reports_an_unexpected_parameter(doc: dict[str, Any]) -> None:
    broken = copy.deepcopy(doc)
    broken["Parameters"]["Extra"] = {"Type": "String"}
    assert any("Extra" in problem for problem in tpl.validate_structure(broken))


def test_validate_structure_reports_a_duplicated_agentcore_resource(doc: dict[str, Any]) -> None:
    broken = copy.deepcopy(doc)
    broken["Resources"]["Runtime2"] = copy.deepcopy(broken["Resources"]["Runtime"])
    assert any(tpl.RUNTIME_TYPE in problem for problem in tpl.validate_structure(broken))


def test_validate_structure_reports_a_wrong_credential_provider(doc: dict[str, Any]) -> None:
    broken = copy.deepcopy(doc)
    config = broken["Resources"]["GatewayTarget"]["Properties"]["CredentialProviderConfigurations"]
    config[0]["CredentialProviderType"] = "OAUTH"
    config[0]["CredentialProvider"]["IamCredentialProvider"]["Service"] = "lambda"
    problems = tpl.validate_structure(broken)
    assert any("GATEWAY_IAM_ROLE" in problem for problem in problems)
    assert any("bedrock-agentcore" in problem for problem in problems)


# --- cfn-lint ---------------------------------------------------------------------------------


def test_cfn_lint_is_clean() -> None:
    """Schema-level check; skipped where cfn-lint is not installed (``uvx cfn-lint`` by hand)."""
    if shutil.which("cfn-lint") is None:
        pytest.skip("cfn-lint is not on PATH")
    result = subprocess.run(
        ["cfn-lint", "--", str(tpl.TEMPLATE_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
