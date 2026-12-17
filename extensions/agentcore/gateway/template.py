"""
Load and sanity-check the AgentCore Gateway CloudFormation template.

The template is data; this module is the only code that reads it. ``load_template`` parses the
YAML with the CloudFormation short-form tags (``!Ref``, ``!Sub``, ``!GetAtt`` ...) mapped onto
their long forms, so callers walk the document the way CloudFormation sees it. ``PARAMETERS``
and ``OUTPUTS`` are the names the deploy CLI builds its parameter map and output lookups against;
``validate_structure`` is the hermetic check that the shipped file still honours the template
contract. Schema-level validation (a misspelled property) is cfn-lint's job, not this module's.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

TEMPLATE_PATH: Path = Path(__file__).resolve().parent / "cloudformation" / "template.yaml"

#: The template's parameters, in template order (the names are fixed).
PARAMETERS: tuple[str, ...] = (
    "ImageUri",
    "RuntimeName",
    "GatewayName",
    "TargetName",
    "KbBucket",
    "VectorBucket",
    "VectorIndexName",
    "EmbeddingModelId",
    "EmbeddingDimension",
    "InboundAuthMode",
    "JwtDiscoveryUrl",
    "JwtAllowedClients",
    "JwtAllowedAudience",
    "SearchType",
    "LogLevel",
)

#: The template's outputs, in template order (the names are fixed).
OUTPUTS: tuple[str, ...] = (
    "GatewayUrl",
    "GatewayArn",
    "GatewayId",
    "RuntimeArn",
    "RuntimeId",
    "RuntimeMcpUrl",
    "RuntimeExecutionRoleArn",
    "GatewayServiceRoleArn",
    "InboundAuthMode",
)

RUNTIME_TYPE = "AWS::BedrockAgentCore::Runtime"
GATEWAY_TYPE = "AWS::BedrockAgentCore::Gateway"
GATEWAY_TARGET_TYPE = "AWS::BedrockAgentCore::GatewayTarget"
#: Each of these appears exactly once: one Runtime, one Gateway, one target binding them.
AGENTCORE_RESOURCE_TYPES: tuple[str, ...] = (RUNTIME_TYPE, GATEWAY_TYPE, GATEWAY_TARGET_TYPE)

#: Short-form tag -> long-form key. ``!Ref`` and ``!Condition`` are not ``Fn::`` functions.
_SHORT_FORM_TAGS: dict[str, str] = {
    "!Ref": "Ref",
    "!Condition": "Condition",
    **{
        f"!{name}": f"Fn::{name}"
        for name in (
            "Sub",
            "GetAtt",
            "If",
            "Equals",
            "Not",
            "And",
            "Or",
            "Join",
            "Select",
            "Split",
            "FindInMap",
            "Base64",
            "ImportValue",
        )
    },
}


class CloudFormationLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that accepts the CloudFormation short-form intrinsic tags.

    Registered on this subclass only, so importing this module does not teach every
    ``yaml.safe_load`` in the process about CloudFormation.
    """


def _constructor(key: str) -> Callable[[yaml.SafeLoader, yaml.Node], dict[str, Any]]:
    def construct(loader: yaml.SafeLoader, node: yaml.Node) -> dict[str, Any]:
        value: Any
        if isinstance(node, yaml.ScalarNode):
            value = loader.construct_scalar(node)
        elif isinstance(node, yaml.SequenceNode):
            value = loader.construct_sequence(node, deep=True)
        else:
            value = loader.construct_mapping(node, deep=True)
        # ``!GetAtt Resource.Attribute`` is sugar for ``Fn::GetAtt: [Resource, Attribute]``.
        if key == "Fn::GetAtt" and isinstance(value, str):
            value = value.split(".", 1)
        return {key: value}

    return construct


for _tag, _key in _SHORT_FORM_TAGS.items():
    CloudFormationLoader.add_constructor(_tag, _constructor(_key))


def template_body() -> str:
    """The template exactly as shipped - the text the deploy CLI hands to CloudFormation."""
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def parse_cloudformation(text: str) -> Any:
    """Parse CloudFormation YAML with :class:`CloudFormationLoader` (a ``yaml.SafeLoader``)."""
    loader = CloudFormationLoader(text)
    try:
        return loader.get_single_data()
    finally:
        loader.dispose()


def load_template() -> dict[str, Any]:
    """Parse the template into the document CloudFormation sees (long-form intrinsics)."""
    doc = parse_cloudformation(template_body())
    if not isinstance(doc, dict):
        raise TypeError(f"{TEMPLATE_PATH} is not a mapping at the top level")
    return doc


def resources_of_type(doc: dict[str, Any], resource_type: str) -> dict[str, dict[str, Any]]:
    """Logical id -> resource, for every resource of ``resource_type``."""
    resources = doc.get("Resources") or {}
    return {
        logical_id: resource
        for logical_id, resource in resources.items()
        if isinstance(resource, dict) and resource.get("Type") == resource_type
    }


def as_list(value: Any) -> list[Any]:
    """IAM lets ``Action``/``Resource``/``Statement`` be a scalar or a list; always a list here."""
    if value is None:
        return []
    return list(value) if isinstance(value, list) else [value]


def _unwrap_if(value: Any) -> list[Any]:
    """Both branches of an ``Fn::If`` (recursively) minus ``AWS::NoValue``; other values as-is."""
    if isinstance(value, dict) and "Fn::If" in value:
        _condition, when_true, when_false = value["Fn::If"]
        return _unwrap_if(when_true) + _unwrap_if(when_false)
    if value == {"Ref": "AWS::NoValue"}:
        return []
    return [value]


def iam_statements(doc: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Every permission statement of every ``AWS::IAM::Role``, as ``(logical_id, statement)``.

    A statement wrapped in ``Fn::If`` contributes its granted branch, so a conditional grant is
    checked whether or not its condition would hold at deploy time.
    """
    found: list[tuple[str, dict[str, Any]]] = []
    for logical_id, role in resources_of_type(doc, "AWS::IAM::Role").items():
        for policy in role.get("Properties", {}).get("Policies", []):
            for wrapped in as_list(policy.get("PolicyDocument", {}).get("Statement")):
                for statement in _unwrap_if(wrapped):
                    found.append((logical_id, statement))
    return found


def validate_structure(doc: dict[str, Any]) -> list[str]:
    """Problems with ``doc`` against the template contract; empty when it conforms.

    Checks the parameter and output names against the constants, that each AgentCore resource
    type appears exactly once, and that the target signs with the gateway's own role
    (``GATEWAY_IAM_ROLE`` for service ``bedrock-agentcore``).
    """
    problems: list[str] = []
    problems += _compare_keys("Parameters", doc.get("Parameters"), PARAMETERS)
    problems += _compare_keys("Outputs", doc.get("Outputs"), OUTPUTS)
    for resource_type in AGENTCORE_RESOURCE_TYPES:
        count = len(resources_of_type(doc, resource_type))
        if count != 1:
            problems.append(f"expected exactly one {resource_type}, found {count}")
    for logical_id, target in resources_of_type(doc, GATEWAY_TARGET_TYPE).items():
        problems += _check_target_credentials(logical_id, target)
    return problems


def _compare_keys(section: str, actual: Any, expected: tuple[str, ...]) -> list[str]:
    if not isinstance(actual, dict):
        return [f"{section}: missing or not a mapping"]
    problems: list[str] = []
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        problems.append(f"{section}: missing {', '.join(missing)}")
    if extra:
        problems.append(f"{section}: unexpected {', '.join(extra)}")
    return problems


def _check_target_credentials(logical_id: str, target: dict[str, Any]) -> list[str]:
    configs = target.get("Properties", {}).get("CredentialProviderConfigurations")
    if not isinstance(configs, list) or len(configs) != 1:
        return [f"{logical_id}: expected exactly one CredentialProviderConfiguration"]
    config = configs[0] if isinstance(configs[0], dict) else {}
    problems: list[str] = []
    provider_type = config.get("CredentialProviderType")
    if provider_type != "GATEWAY_IAM_ROLE":
        problems.append(
            f"{logical_id}: CredentialProviderType is {provider_type!r}, not 'GATEWAY_IAM_ROLE'"
        )
    provider = config.get("CredentialProvider") or {}
    iam = provider.get("IamCredentialProvider") if isinstance(provider, dict) else None
    service = iam.get("Service") if isinstance(iam, dict) else None
    if service != "bedrock-agentcore":
        problems.append(
            f"{logical_id}: IamCredentialProvider.Service is {service!r}, not 'bedrock-agentcore'"
        )
    return problems
