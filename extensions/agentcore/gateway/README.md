# Lorekeeper on AgentCore Runtime + Gateway

This directory holds everything needed to run the Lorekeeper MCP server
once, on Amazon Bedrock AgentCore Runtime, and expose it to every agent on a host through an
AgentCore Gateway over SigV4-signed HTTPS. It holds the stateless streamable-HTTP entrypoint
(`server.py`), the ARM64 container build (`Dockerfile`, `image.py`), the CloudFormation template
for the two roles, the Runtime, the Gateway and its target (`cloudformation/`, `template.py`),
the deployment configuration and create-or-update CLI (`config.py`, `stack.py`, `cli.py`), the
host-side client configuration and SigV4 smoke check (`client_config.py`, `smoke.py`), and the
hermetic tests. The core `lorekeeper` package is imported, never modified: this adds a transport
and a deployment, not a second server. Nothing here deploys on its own; the operator runs
`python -m extensions.agentcore.gateway.cli deploy` by hand.

The operator's walkthrough, from prerequisites to teardown and including how agents on a host
connect without a login, is [docs/AGENTCORE_GW_DEPLOYMENT.md](../../../docs/AGENTCORE_GW_DEPLOYMENT.md).
Run the extension's tests from the repository root:

```sh
.venv/bin/python -m pytest extensions/agentcore/gateway/tests -q
```
