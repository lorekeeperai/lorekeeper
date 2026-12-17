"""
Host-side client configuration renderers (hermetic; pure functions, no AWS, no network).

The ``.mcp.json`` entry, the ``claude mcp add`` line and the caller policy are what an operator
pastes, so the tests pin their exact shape rather than just their presence.
"""

from __future__ import annotations

import json
import shlex

import pytest

from extensions.agentcore.gateway import client_config

GATEWAY_URL = "https://abc123.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"
GATEWAY_ARN = "arn:aws:bedrock-agentcore:us-east-1:123456789012:gateway/abc123"
REGION = "us-east-1"
PROXY_ARGV = ["uvx", "mcp-proxy-for-aws@latest", GATEWAY_URL, "--service", "bedrock-agentcore",
              "--region", REGION]


# ---------------------------------------------------------------- render_mcp_json


def test_render_mcp_json_is_exactly_the_uvx_proxy_entry() -> None:
    doc = client_config.render_mcp_json(GATEWAY_URL, REGION)
    assert json.loads(json.dumps(doc)) == doc  # JSON-serialisable, round-trips
    assert doc == {
        "mcpServers": {
            "lorekeeper": {"command": "uvx", "args": PROXY_ARGV[1:]},
        }
    }


def test_render_mcp_json_carries_service_and_region_and_no_env_without_profile() -> None:
    entry = client_config.render_mcp_json(GATEWAY_URL, REGION)["mcpServers"]["lorekeeper"]
    args = entry["args"]
    assert entry["command"] == "uvx"
    assert args[0] == "mcp-proxy-for-aws@latest"
    assert args[1] == GATEWAY_URL
    assert args[args.index("--service") + 1] == "bedrock-agentcore"
    assert args[args.index("--region") + 1] == REGION
    assert "env" not in entry
    assert "--read-only" not in args


def test_render_mcp_json_profile_goes_into_env_and_server_name_is_the_key() -> None:
    doc = client_config.render_mcp_json(GATEWAY_URL, REGION, server_name="lorekeeper-gw",
                                        profile="dev")
    assert set(doc["mcpServers"]) == {"lorekeeper-gw"}
    entry = doc["mcpServers"]["lorekeeper-gw"]
    assert entry["env"] == {"AWS_PROFILE": "dev"}
    assert entry["args"] == PROXY_ARGV[1:]


def test_render_mcp_json_read_only_toggles_the_flag() -> None:
    ro = client_config.render_mcp_json(GATEWAY_URL, REGION, read_only=True)
    rw = client_config.render_mcp_json(GATEWAY_URL, REGION, read_only=False)
    ro_args = ro["mcpServers"]["lorekeeper"]["args"]
    rw_args = rw["mcpServers"]["lorekeeper"]["args"]
    assert ro_args[-1] == "--read-only"
    assert ro_args[:-1] == rw_args
    assert "--read-only" not in rw_args


@pytest.mark.parametrize("blank", ["", "   "])
def test_render_mcp_json_refuses_blank_url_or_region(blank: str) -> None:
    with pytest.raises(ValueError, match="gateway_url"):
        client_config.render_mcp_json(blank, REGION)
    with pytest.raises(ValueError, match="region"):
        client_config.render_mcp_json(GATEWAY_URL, blank)


# ---------------------------------------------------------------- render_claude_mcp_add


def test_render_claude_mcp_add_round_trips_through_shlex() -> None:
    line = client_config.render_claude_mcp_add(GATEWAY_URL, REGION)
    assert shlex.split(line) == [
        "claude", "mcp", "add", "--transport", "stdio", "--scope", "project", "lorekeeper", "--",
        *PROXY_ARGV,
    ]
    assert line.startswith("claude mcp add --transport stdio --scope project lorekeeper -- uvx ")


def test_render_claude_mcp_add_profile_scope_and_quoting() -> None:
    line = client_config.render_claude_mcp_add(GATEWAY_URL, REGION, server_name="lk gw",
                                               scope="user", profile="dev")
    argv = shlex.split(line)
    assert argv[:7] == ["claude", "mcp", "add", "--transport", "stdio", "--scope", "user"]
    assert argv[7:9] == ["--env", "AWS_PROFILE=dev"]
    assert argv[9] == "lk gw"
    assert argv[10] == "--"
    assert argv[11:] == PROXY_ARGV
    assert argv.index("--env") < argv.index("--")
    assert "'lk gw'" in line  # shlex.join quoted the space


def test_render_claude_mcp_add_read_only_appends_the_flag() -> None:
    argv = shlex.split(client_config.render_claude_mcp_add(GATEWAY_URL, REGION, read_only=True))
    assert argv[-1] == "--read-only"
    assert argv[:-1][-len(PROXY_ARGV):] == PROXY_ARGV


# ---------------------------------------------------------------- render_caller_policy


def test_render_caller_policy_grants_exactly_one_action_on_exactly_one_resource() -> None:
    policy = client_config.render_caller_policy(GATEWAY_ARN)
    assert json.loads(json.dumps(policy)) == policy
    assert policy["Version"] == "2012-10-17"
    assert len(policy["Statement"]) == 1
    statement = policy["Statement"][0]
    assert statement == {
        "Sid": "AllowLorekeeperGatewayInvocation",
        "Effect": "Allow",
        "Action": ["bedrock-agentcore:InvokeGateway"],
        "Resource": [GATEWAY_ARN],
    }
    assert len(statement["Action"]) == 1 and len(statement["Resource"]) == 1


@pytest.mark.parametrize(
    "bad_arn",
    [
        "",
        "abc123",
        "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/lorekeeper_mcp-abc",  # RuntimeArn
        "arn:aws:s3:::bucket",
    ],
)
def test_render_caller_policy_refuses_anything_but_a_gateway_arn(bad_arn: str) -> None:
    with pytest.raises(ValueError, match="gateway ARN"):
        client_config.render_caller_policy(bad_arn)


def test_render_caller_policy_accepts_other_partitions() -> None:
    arn = "arn:aws-us-gov:bedrock-agentcore:us-gov-west-1:123456789012:gateway/x1"
    assert client_config.render_caller_policy(arn)["Statement"][0]["Resource"] == [arn]


# ---------------------------------------------------------------- merge_mcp_json


def test_merge_mcp_json_keeps_other_servers_and_overrides_the_same_name() -> None:
    existing = {
        "mcpServers": {
            "lorekeeper": {"command": "lorekeeper", "args": ["serve"]},
            "other": {"command": "x", "args": []},
        },
        "unrelated": {"kept": True},
    }
    addition = client_config.render_mcp_json(GATEWAY_URL, REGION)
    merged = client_config.merge_mcp_json(existing, addition)

    assert merged["mcpServers"]["other"] == {"command": "x", "args": []}
    assert merged["mcpServers"]["lorekeeper"] == addition["mcpServers"]["lorekeeper"]
    assert merged["unrelated"] == {"kept": True}
    assert set(merged["mcpServers"]) == {"lorekeeper", "other"}
    # the inputs are not mutated and the result does not alias them
    assert existing["mcpServers"]["lorekeeper"] == {"command": "lorekeeper", "args": ["serve"]}
    assert merged is not existing
    merged["mcpServers"]["lorekeeper"]["args"].append("--x")
    assert "--x" not in addition["mcpServers"]["lorekeeper"]["args"]


def test_merge_mcp_json_into_an_empty_or_serverless_document() -> None:
    addition = client_config.render_mcp_json(GATEWAY_URL, REGION)
    assert client_config.merge_mcp_json({}, addition) == addition
    assert client_config.merge_mcp_json({"mcpServers": {}}, addition) == addition


def test_merge_mcp_json_refuses_a_malformed_servers_table() -> None:
    with pytest.raises(TypeError, match="mcpServers"):
        client_config.merge_mcp_json({"mcpServers": ["not", "a", "table"]}, {})


# ---------------------------------------------------------------- render_python_snippet


def test_render_python_snippet_is_valid_python_naming_the_pieces() -> None:
    snippet = client_config.render_python_snippet(GATEWAY_URL, REGION)
    compile(snippet, "<snippet>", "exec")  # syntactically valid; never executed here
    assert GATEWAY_URL in snippet
    assert REGION in snippet
    assert "SigV4Auth" in snippet
    assert "streamable_http_client" in snippet
    assert "ClientSession" in snippet
    assert "list_tools" in snippet
    assert all(len(line) <= 100 for line in snippet.splitlines())
