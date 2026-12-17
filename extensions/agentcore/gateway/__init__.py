"""
Lorekeeper on Amazon Bedrock AgentCore: Runtime-hosted MCP server behind an AgentCore Gateway.

Everything this extension needs - the streamable-HTTP
entrypoint, the container build, the CloudFormation stack, the deploy CLI, the host-side client
configuration and the tests - lives in this directory; the core ``lorekeeper`` package is
imported, never modified.

``extensions`` and ``extensions.agentcore`` are namespace directories (no ``__init__.py``), so
this package imports from the repository root with ``pythonpath = .`` and, inside the container,
from ``WORKDIR /app``.
"""

__version__ = "0.1.0"
