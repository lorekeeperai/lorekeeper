FROM python:3.12-slim

# Lorekeeper MCP server for Amazon Bedrock AgentCore Runtime.
#
# Build from the REPOSITORY ROOT, naming this file with -f so BuildKit also picks up the
# Dockerfile.dockerignore next to it:
#
#   docker build --platform linux/arm64 -f extensions/agentcore/gateway/Dockerfile \
#       -t <account>.dkr.ecr.<region>.amazonaws.com/lorekeeper-agentcore-gateway:<tag> .
#
# Only named paths are copied (never the whole context), so lorekeeper.toml, .env, .venv,
# cache/, tests and .git cannot end up in a layer even if the ignore file is skipped.

WORKDIR /app

# LOREKEEPER_CONFIG points at a file that does not exist so the server is configured from
# environment variables alone (the Runtime passes them); GIT_PYTHON_REFRESH keeps gitpython
# from aborting at import because the image ships no git binary. The server binds loopback by
# default; the AgentCore runtime reaches the container on all interfaces, hence 0.0.0.0.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LOREKEEPER_CONFIG=/nonexistent.toml \
    GIT_PYTHON_REFRESH=quiet \
    LOREKEEPER_AGENTCORE_HOST=0.0.0.0

# The core package: pyproject declares the dependencies and names README.md as the readme,
# so both must be present for `pip install .` to build the wheel. setuptools leaves its
# build/ and *.egg-info scratch in the source directory; removed in the same layer so they
# take no space in the image.
COPY pyproject.toml README.md ./
COPY lorekeeper/ ./lorekeeper/
RUN pip install --no-cache-dir . && rm -rf build lorekeeper.egg-info

# The extension is not installed; `python -m` imports it from /app, where `extensions` and
# `extensions/agentcore` are namespace directories.
COPY extensions/agentcore/gateway/ ./extensions/agentcore/gateway/

RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin lorekeeper
USER lorekeeper

EXPOSE 8000
CMD ["python", "-m", "extensions.agentcore.gateway.server"]
