# Deploying Lorekeeper on AgentCore: Runtime + Gateway

The operator's guide for running the Lorekeeper MCP server on Amazon Bedrock AgentCore Runtime
behind an AgentCore Gateway, so every agent on this host reaches one shared, always-current
knowledge graph over HTTPS instead of each agent spawning its own `lorekeeper serve` against S3.
It covers the first deployment, every deployment after it, connecting agents, day-to-day
operation and teardown. The code is under `extensions/agentcore/gateway/`.

**Deploying is a manual step the operator performs.** Nothing in this repository deploys on its
own: no test, no import, no CI job and no `lorekeeper` command touches the AgentCore resources
in the account. You run `python -m extensions.agentcore.gateway.cli deploy` from this host, by
hand, when you decide to, and the same command updates the deployment later.

Every command below runs from the repository root with the virtual environment active
(`source .venv/bin/activate`, or write `.venv/bin/python` wherever a command says `python`).
The worked example uses placeholder values: account `123456789012`, region `us-east-1`, knowledge-base bucket
`lorekeeper-123456789012-kb`, vector bucket `lorekeeper-123456789012-kb-vectors`, index
`components`, embedding model `global.cohere.embed-v4:0` at 1536 dimensions. The account id, the bucket names and ids such as
`lorekeeper-gateway-abc123def4` are placeholders; substitute your own values. Output blocks are
illustrative: the wording the CLI prints may vary, the values and their order are what to look
for.

## Contents

1. [What gets deployed](#1-what-gets-deployed)
2. [Prerequisites](#2-prerequisites)
3. [Configure](#3-configure)
4. [First deployment](#4-first-deployment)
5. [Updating an existing deployment](#5-updating-an-existing-deployment)
6. [Connecting agents on this host](#6-connecting-agents-on-this-host)
7. [Operating](#7-operating)
8. [Troubleshooting](#8-troubleshooting)
9. [Teardown](#9-teardown)

## 1. What gets deployed

One CloudFormation stack, `lorekeeper-agentcore-gateway`, holds every AgentCore resource and the
two IAM roles they run as. One ECR repository, created by the CLI before the stack because the
Runtime must be able to pull the image the moment it is created, holds the container. The store
(S3, S3 Vectors, the Bedrock embedding model) already exists and is not touched.

```mermaid
flowchart LR
    subgraph host["This host"]
        A["Agent<br/>Claude Code, Strands, any stdio MCP client"]
        X["uvx mcp-proxy-for-aws<br/>stdio in, SigV4-signed HTTPS out<br/>credentials from the standard AWS chain"]
        A -- "stdio MCP" --> X
    end
    subgraph stack["Stack lorekeeper-agentcore-gateway, us-east-1"]
        G["AgentCore Gateway<br/>lorekeeper-gateway<br/>inbound AWS_IAM"]
        T["Gateway target lorekeeper-mcp<br/>type: MCP server<br/>credentials: GATEWAY_IAM_ROLE"]
        R["AgentCore Runtime<br/>lorekeeper_mcp<br/>ARM64 container, 0.0.0.0:8000/mcp"]
        G --> T
        T -- "InvokeAgentRuntime<br/>gateway service role" --> R
    end
    subgraph store["Existing store, not created here"]
        S3["S3<br/>lorekeeper-123456789012-kb"]
        V["S3 Vectors<br/>lorekeeper-123456789012-kb-vectors / components"]
        B["Bedrock<br/>global.cohere.embed-v4:0"]
    end
    E["ECR lorekeeper-agentcore-gateway<br/>created by the CLI<br/>image tag = short git SHA"]
    X -- "POST /mcp, SigV4<br/>bedrock-agentcore:InvokeGateway" --> G
    R -- "runtime execution role" --> S3
    R --> V
    R --> B
    E -. "pulled at start" .-> R
```

Left to right: the agent speaks stdio to `mcp-proxy-for-aws`, which signs each request with the
host's own AWS credentials and forwards it to the gateway URL. The gateway checks that the
signing identity may call it, then calls the Runtime with its own service role. The Runtime is
the same MCP server `lorekeeper serve` runs, on a different transport, reading the same buckets
with an execution role instead of your credentials. Ingestion does not move: `lorekeeper ingest`
keeps running where it runs today, and the hosted server serves whatever the buckets hold.

| Resource | Type | Name or identifier | Created by | Notes |
| --- | --- | --- | --- | --- |
| Stack | `AWS::CloudFormation::Stack` | `lorekeeper-agentcore-gateway` | `deploy` | Tagged `lorekeeper:extension=agentcore-gateway`. Created and updated through change sets. |
| `RuntimeExecutionRole` | `AWS::IAM::Role` | output `RuntimeExecutionRoleArn` | stack | Trusts `bedrock-agentcore.amazonaws.com` for this account only. ECR pull, CloudWatch Logs, X-Ray, `s3:GetObject` and `s3:ListBucket` on the KB bucket, S3 Vectors query on the vector bucket, `bedrock:InvokeModel` on the embedding model. No wildcard resources on S3 or Bedrock. |
| `GatewayServiceRole` | `AWS::IAM::Role` | output `GatewayServiceRoleArn` | stack | `bedrock-agentcore:InvokeAgentRuntime` on the Runtime ARN and nothing else. |
| `Runtime` | `AWS::BedrockAgentCore::Runtime` | `lorekeeper_mcp`; outputs `RuntimeId`, `RuntimeArn`, `RuntimeMcpUrl` | stack | Protocol MCP, network mode PUBLIC, container from the `ImageUri` parameter. The store is named by environment variables; no config file and no credentials are in the image. |
| `Gateway` | `AWS::BedrockAgentCore::Gateway` | `lorekeeper-gateway`; outputs `GatewayId`, `GatewayArn`, `GatewayUrl` | stack | Protocol MCP, inbound `AWS_IAM` by default, semantic tool search on by default. The URL is `https://<gateway-id>.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp`. |
| `GatewayTarget` | `AWS::BedrockAgentCore::GatewayTarget` | `lorekeeper-mcp` | stack | MCP-server target whose endpoint is the Runtime's `DEFAULT` endpoint; the gateway role signs the outbound call. |
| ECR repository | `AWS::ECR::Repository` | `lorekeeper-agentcore-gateway` | `deploy` (the CLI, not the stack) | Scan on push. Kept by `destroy`. |
| Log group | CloudWatch Logs | `/aws/bedrock-agentcore/runtimes/<runtime-id>-DEFAULT` | the Runtime, at first boot | Kept by `destroy`. |

The template hands the Runtime the store as environment variables, the same names `lorekeeper
serve` honours: `LOREKEEPER_AWS_REGION`, `LOREKEEPER_S3_KB_BUCKET`, `LOREKEEPER_S3_VECTOR_BUCKET`
(only when a vector bucket is set), `LOREKEEPER_VECTOR_INDEX_NAME`,
`LOREKEEPER_MODELS__EMBEDDING__ID`, `LOREKEEPER_MODELS__EMBEDDING__DIMENSION`, plus
`LOREKEEPER_LOG_LEVEL` for the server entrypoint and `LOREKEEPER_CONFIG=/nonexistent.toml` so no
TOML file is ever consulted inside the container.

## 2. Prerequisites

**An AWS identity that can create the resources.** An administrator, or a role with these:

| Service | Actions | Why |
| --- | --- | --- |
| CloudFormation | `cloudformation:CreateChangeSet`, `ExecuteChangeSet`, `DescribeChangeSet`, `DeleteChangeSet`, `DescribeStacks`, `DescribeStackEvents`, `DeleteStack`, `GetTemplateSummary` (`cloudformation:*` on the stack is the simple grant) | The stack is created and updated through change sets. |
| IAM | `iam:CreateRole`, `GetRole`, `UpdateAssumeRolePolicy`, `PutRolePolicy`, `GetRolePolicy`, `DeleteRolePolicy`, `TagRole`, `DeleteRole`, `iam:PassRole` for the two roles | The stack creates the Runtime execution role and the gateway service role and passes them to AgentCore. |
| ECR | `ecr:CreateRepository`, `DescribeRepositories`, `GetAuthorizationToken`, `BatchCheckLayerAvailability`, `InitiateLayerUpload`, `UploadLayerPart`, `CompleteLayerUpload`, `PutImage`, `DescribeImages` | The CLI creates the repository once and pushes an image on every deploy. |
| AgentCore control plane (`bedrock-agentcore-control` API) | `bedrock-agentcore:CreateAgentRuntime`, `UpdateAgentRuntime`, `DeleteAgentRuntime`, `GetAgentRuntime`, `ListAgentRuntimes`, `CreateGateway`, `UpdateGateway`, `DeleteGateway`, `GetGateway`, `ListGateways`, `CreateGatewayTarget`, `UpdateGatewayTarget`, `DeleteGatewayTarget`, `GetGatewayTarget`, `ListGatewayTargets` | CloudFormation calls these on your behalf; `status` calls the `Get*` ones directly. |
| STS | `sts:GetCallerIdentity` | Resolves the account id for the ECR URI. |
| AgentCore data plane | `bedrock-agentcore:InvokeGateway` on the gateway ARN | Not needed to deploy, needed to use the result (`smoke`, and every agent). An administrator has it already. |

A deploy takes 15 to 25 minutes end to end; if your credentials are temporary (SSO, assumed
role), make sure the session outlives it. The CLI deploys with the profile named by
`aws_profile` in `lorekeeper.toml` when there is one, otherwise with
the standard credential chain; `--profile NAME` or `LOREKEEPER_AGENTCORE_AWS_PROFILE` overrides
either.

**Docker with BuildKit.** Docker 23 or later enables BuildKit by default; this host runs Docker
25 on `aarch64`, so the ARM64 image the Runtime requires builds natively. The CLI always passes
`--platform linux/arm64`, so an x86 machine builds the same image under QEMU emulation
(slower; enable it once with `docker run --privileged --rm tonistiigi/binfmt --install arm64`).
Your user must be able to talk to the Docker daemon (`docker info` succeeds).

**The repository's `.venv` with the dev extra.** The extension imports from the repo root
(`extensions/` is a namespace package, nothing to install) and needs `boto3`, `click`,
`pydantic-settings`, `httpx`, `mcp` and `pyyaml`, all of which the dev extra provides:

```sh
source .venv/bin/activate
python -m extensions.agentcore.gateway.cli --help
```

**`uv`, for `uvx`.** The host-side bridge `mcp-proxy-for-aws` is run with `uvx` and is not a
Python dependency of this repository. Every machine that will run an agent against the gateway
needs `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`); this host has it at
`~/.local/bin/uvx`.

**A store that is already ingested.** The gateway serves what the buckets hold, nothing more.
Check what that is before deploying:

```sh
lorekeeper list-spaces
```

The spaces it lists are the spaces the gateway will serve. If the list is empty, ingest first
(see the README); deploying an empty store works but answers nothing.

**Region.** Everything lives in one region: the buckets, the stack and the Runtime. The default
is `us-east-1`, taken from `aws_region` in `lorekeeper.toml`. If you change it, AgentCore Runtime
and Gateway must both be available there (check the AgentCore regional availability table
before deploying), and the Bedrock embedding model must be invocable from there (a `global.`
inference profile such as `global.cohere.embed-v4:0` is).

**Git.** The image tag is the short SHA of `HEAD`, with `-dirty` appended when a tracked file
has uncommitted changes (untracked files do not count; they are not in the image). Commit before deploying and the tag tells you exactly which code is
running (see §5 for why a dirty tag is a trap on updates).

## 3. Configure

Configuration comes from three layers, the later winning: the host's `lorekeeper.toml` (through
`LorekeeperConfig`, for the store settings, the region and the profile), then `LOREKEEPER_AGENTCORE_*`
environment variables, then CLI flags. For the worked example nothing needs to be set: the
defaults below produce a working deployment against the store this host already reads with
`lorekeeper serve`, and that is the point of taking the store settings from `lorekeeper.toml`.

| Variable | Default | Template parameter | What it controls |
| --- | --- | --- | --- |
| `LOREKEEPER_AGENTCORE_REGION` | `us-east-1`, or the host's `aws_region` when set | (stack region) | Region for every AWS client and for the stack. Same as `--region`. |
| `LOREKEEPER_AGENTCORE_AWS_PROFILE` | the host's `aws_profile` when set, otherwise the default credential chain | | Named AWS profile the CLI deploys with. Same as `--profile`. |
| `LOREKEEPER_AGENTCORE_ACCOUNT` | resolved with `sts:GetCallerIdentity` | | Account id, used in the ECR URI. Set it only if STS is blocked. |
| `LOREKEEPER_AGENTCORE_STACK_NAME` | `lorekeeper-agentcore-gateway` | | CloudFormation stack name. Two stack names are two independent deployments. |
| `LOREKEEPER_AGENTCORE_ECR_REPOSITORY` | `lorekeeper-agentcore-gateway` | | ECR repository the image is pushed to. |
| `LOREKEEPER_AGENTCORE_IMAGE_TAG` | short git SHA, `-dirty` suffix when the tree has changes, `manual-<UTC timestamp>` outside a git repo | `ImageUri` | Tag to build, push and deploy. Same as `--image-tag`; `--image-uri` overrides the whole URI. |
| `LOREKEEPER_AGENTCORE_RUNTIME_NAME` | `lorekeeper_mcp` | `RuntimeName` | Runtime name. Letters, digits and underscores only; no hyphens. |
| `LOREKEEPER_AGENTCORE_GATEWAY_NAME` | `lorekeeper-gateway` | `GatewayName` | Gateway name; the gateway id, and therefore the URL, starts with it. |
| `LOREKEEPER_AGENTCORE_TARGET_NAME` | `lorekeeper-mcp` | `TargetName` | Gateway target name. |
| `LOREKEEPER_AGENTCORE_INBOUND_AUTH` | `iam` | `InboundAuthMode` (`AWS_IAM`, `NONE`, `CUSTOM_JWT`) | Who may call the gateway. See the table below. |
| `LOREKEEPER_AGENTCORE_JWT_DISCOVERY_URL` | empty | `JwtDiscoveryUrl` | OIDC discovery URL, ending in `/.well-known/openid-configuration`. `jwt` mode only. |
| `LOREKEEPER_AGENTCORE_JWT_ALLOWED_CLIENTS` | empty list | `JwtAllowedClients` | Client ids accepted, comma-separated, e.g. `client-a,client-b` (a JSON list is also accepted). `jwt` mode only. |
| `LOREKEEPER_AGENTCORE_JWT_ALLOWED_AUDIENCE` | empty list | `JwtAllowedAudience` | Audiences accepted, comma-separated. `jwt` mode only. |
| `LOREKEEPER_AGENTCORE_SEARCH_TYPE` | `semantic` | `SearchType` (`SEMANTIC`, `NONE`) | Whether the gateway indexes the tools for semantic tool search. Only the gateway is affected, not Lorekeeper's own semantic code search. |
| `LOREKEEPER_AGENTCORE_LOG_LEVEL` | `INFO` | `LogLevel` | Becomes `LOREKEEPER_LOG_LEVEL` inside the Runtime. `DEBUG` when chasing a boot problem. |
| `LOREKEEPER_AGENTCORE_KB_BUCKET` | host `s3_kb_bucket`: `lorekeeper-123456789012-kb` | `KbBucket` | Knowledge-base bucket the Runtime reads. Required; the CLI refuses to deploy without it and names this variable and `LOREKEEPER_S3_KB_BUCKET` in the error. |
| `LOREKEEPER_AGENTCORE_VECTOR_BUCKET` | host `s3_vector_bucket`: `lorekeeper-123456789012-kb-vectors` | `VectorBucket` | S3 Vectors bucket. Empty is allowed: the server then falls back to substring search and says so in every `coverage` block. |
| `LOREKEEPER_AGENTCORE_VECTOR_INDEX_NAME` | host `vector_index_name`: `components` | `VectorIndexName` | Index inside the vector bucket. |
| `LOREKEEPER_AGENTCORE_EMBEDDING_MODEL_ID` | host `models.embedding.id`: `global.cohere.embed-v4:0` | `EmbeddingModelId` | Must match what ingestion used; the Runtime refuses to boot otherwise (§8). |
| `LOREKEEPER_AGENTCORE_EMBEDDING_DIMENSION` | host `models.embedding.dimension`: `1536` | `EmbeddingDimension` | Same rule. |

**Inbound authentication modes.** Use `iam`. It is the default and it is what makes "no login
for agents on this host" true without an open endpoint.

| Mode | Gateway `InboundAuthMode` | Who can call | When to use |
| --- | --- | --- | --- |
| `iam` | `AWS_IAM` | Any IAM principal in the account with `bedrock-agentcore:InvokeGateway` on the gateway ARN. Every request is SigV4-signed; on this host the signing is done by `mcp-proxy-for-aws` with the host's credentials, so the agent sees no token. | Recommended. This host, other hosts and roles in the account, Strands and Python agents. |
| `none` | `NONE` | Anyone who knows the URL. | A network-isolated demo only. Security Hub control BedrockAgentCore.2 flags a gateway in this mode. |
| `jwt` | `CUSTOM_JWT` | Bearers of a JWT from the configured OIDC issuer with an allowed client id or audience. | An estate that already has Cognito or another OIDC provider and wants per-user identity. The three `JWT_*` variables are required. `mcp-proxy-for-aws` does not help here; clients must obtain and send the token themselves. |

**How names map to resources.** The stack name is the CloudFormation stack; the ECR repository
name is the ECR repository; `RUNTIME_NAME`, `GATEWAY_NAME` and `TARGET_NAME` are the names of the
three AgentCore resources, visible in the console and in `status`. Treat `RUNTIME_NAME` as
fixed after the first deployment: `AgentRuntimeName` is a create-only property, so changing it
makes CloudFormation replace the Runtime (new runtime id; the gateway target is re-pointed in the
same update, and the gateway URL does not change). `GATEWAY_NAME` and `TARGET_NAME` update in
place. Change the stack name instead if you want a second, independent deployment (for example
one gateway per team, each with its own auth mode).

To see the parameter set the CLI will send, before it builds anything:

```sh
python -m extensions.agentcore.gateway.cli deploy --dry-run --skip-build \
  --image-uri 123456789012.dkr.ecr.us-east-1.amazonaws.com/lorekeeper-agentcore-gateway:preview
```

This prints every template parameter with the value it resolved to, creates a change set for
review (named `lorekeeper-<UTC timestamp>`), reports the outcome `REVIEW` with the change set id
and stops. It needs credentials (it talks to CloudFormation) but pushes no image. On a
first run it leaves the stack in `REVIEW_IN_PROGRESS`, which the real `deploy` treats as
"not yet created".

## 4. First deployment

Five commands. The first two are checks that cost nothing; the third does the work.

**Step 1: confirm the store and the identity.**

```sh
source .venv/bin/activate
lorekeeper list-spaces
python -m extensions.agentcore.gateway.cli status
```

`list-spaces` shows what the gateway will serve. `status` on a fresh account prints that the
stack `lorekeeper-agentcore-gateway` does not exist in `us-east-1`, and by doing so proves the
credentials and region are the ones you meant. If it fails with an authentication error, fix
that first (`--profile`, `AWS_PROFILE`, or refresh your SSO session).

**Step 2 (optional): preview.** Run the `--dry-run` from §3 if you want to see the parameters
first. Skip it if the defaults are what you want.

**Step 3: deploy.**

```sh
python -m extensions.agentcore.gateway.cli deploy
```

What happens, in order, and how long each phase takes on this host:

| Phase | What the CLI does | Time |
| --- | --- | --- |
| Resolve | Reads `lorekeeper.toml` and the environment, calls STS for the account id, prints the resolved parameters. | seconds |
| ECR repository | `describe_repositories`; creates `lorekeeper-agentcore-gateway` with scan-on-push if it does not exist. | seconds |
| Tag and login | Derives the tag from `git rev-parse --short HEAD`, logs Docker in to `123456789012.dkr.ecr.us-east-1.amazonaws.com` (the password goes over stdin, never the command line). | seconds |
| Build | `docker build --platform linux/arm64 -f extensions/agentcore/gateway/Dockerfile .` from the repo root. | 3 to 8 min the first time; under a minute afterwards, layers are cached |
| Push | `docker push` of `.../lorekeeper-agentcore-gateway:<tag>`. | 1 to 3 min |
| Change set | Creates a `CREATE` change set for the stack, executes it, waits. CloudFormation creates the roles, the Runtime (which pulls the image and boots), the gateway, then the target, which synchronizes with the Runtime's tool list. | 5 to 10 min |
| Outputs | Prints the outcome and the stack outputs, then the two next steps. | |

Illustrative output (the last part):

```
stack lorekeeper-agentcore-gateway: CREATED
GatewayUrl                https://lorekeeper-gateway-abc123def4.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp
GatewayArn                arn:aws:bedrock-agentcore:us-east-1:123456789012:gateway/lorekeeper-gateway-abc123def4
GatewayId                 lorekeeper-gateway-abc123def4
RuntimeArn                arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/lorekeeper_mcp-Ab12Cd34Ef
RuntimeId                 lorekeeper_mcp-Ab12Cd34Ef
RuntimeMcpUrl             https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/arn%3Aaws%3Abedrock-agentcore%3Aus-east-1%3A123456789012%3Aruntime%2Florekeeper_mcp-Ab12Cd34Ef/invocations?qualifier=DEFAULT
RuntimeExecutionRoleArn   arn:aws:iam::123456789012:role/...
GatewayServiceRoleArn     arn:aws:iam::123456789012:role/...
InboundAuthMode           AWS_IAM

Next:
  python -m extensions.agentcore.gateway.cli client-config
  python -m extensions.agentcore.gateway.cli smoke
```

Success is the outcome `CREATED` and a `GatewayUrl` output. The URL is the only thing agents
need; everything else is for operating. You can print the outputs again at any time:

```sh
python -m extensions.agentcore.gateway.cli outputs          # table
python -m extensions.agentcore.gateway.cli outputs --json   # for scripts
```

If the CLI exits 1 during the change set, it prints the first `*_FAILED` stack event's reason
on stderr; §8 lists the ones you are likely to meet, and the first-create case (the stack is now
`ROLLBACK_COMPLETE` and must be deleted before retrying) in particular.

**Step 4: smoke check.**

```sh
python -m extensions.agentcore.gateway.cli smoke
```

`smoke` signs a request with your current credentials (the same chain the CLI deployed with),
opens an MCP session against `GatewayUrl`, calls `tools/list` and compares the names with the
tools `lorekeeper serve` advertises. The gateway prefixes every tool of an MCP-server target with
the target name (`lorekeeper-mcp___list_repositories`), and adds its own
`x_amz_bedrock_agentcore_search` when semantic tool search is on; `smoke` strips the prefix and
ignores extras. Success is one line:

```
Gateway https://lorekeeper-gateway-abc123def4.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp: all 11 tools present
```

A failure exits 1 and names the missing tools.

Two things can make `smoke` fail right after a successful deploy: your identity lacks
`bedrock-agentcore:InvokeGateway` (`AccessDeniedException`; an administrator has it, a narrower
deploy role may not, §6.4), or the target is still `SYNCHRONIZING` and the tool list is empty
for another minute (§7). Neither means the deployment is wrong.

**Step 5: connect the agents.** `client-config` prints what goes into `.mcp.json`; §6 explains
where to put it and why it works without a login.

## 5. Updating an existing deployment

Re-run the same command. There is no update flag: `deploy` looks at the stack, sees it exists,
and creates an `UPDATE` change set instead of a `CREATE` one.

```sh
git pull                    # or commit your change
python -m extensions.agentcore.gateway.cli deploy
```

A new commit gives a new short SHA, so the image gets a new tag, `ImageUri` changes, and
CloudFormation calls `UpdateAgentRuntime`. The Runtime mints a new version and its `DEFAULT`
endpoint moves to it; the gateway target keeps pointing at the `DEFAULT` endpoint, so the URL
agents hold does not change. Expect 3 to 6 minutes for build, push and the update, plus a short
`SYNCHRONIZING` window while the CLI re-synchronizes the gateway target.

**Why the CLI re-synchronizes the target.** The gateway caches a target's tool schema when the
target is created or synchronized; a Runtime update alone leaves that cache stale. Calls with a
new argument still pass through, but `tools/list` does not show the new tool or argument, so an
agent never learns it exists. After every `UPDATED` outcome `deploy` therefore calls
`SynchronizeGatewayTargets` and waits for the target to be `READY` again; `deploy --no-wait` skips
it and tells you to run `python -m extensions.agentcore.gateway.cli sync` afterwards. Agents that
were already connected keep the old schema until they reconnect (`/mcp` in Claude Code).

What each kind of change does to the stack:

| You changed | Parameter | What CloudFormation does | Client impact |
| --- | --- | --- | --- |
| Code (new commit) | `ImageUri` | `UpdateAgentRuntime`: new Runtime version, `DEFAULT` endpoint follows | none; same URL |
| `KB_BUCKET`, `VECTOR_BUCKET`, `VECTOR_INDEX_NAME`, `EMBEDDING_*`, `LOG_LEVEL` | Runtime environment | `UpdateAgentRuntime`: new Runtime version | none; same URL |
| `INBOUND_AUTH`, `JWT_*` | `InboundAuthMode`, `Jwt*` | `UpdateGateway` in place | callers must now sign (or stop signing, or send a JWT); same URL |
| `SEARCH_TYPE` | `SearchType` | `UpdateGateway` in place | none |
| `RUNTIME_NAME` | `RuntimeName` | replacement of the Runtime (new runtime id), target re-pointed in the same update | none; same gateway URL, but a cold start while the new Runtime boots |
| `GATEWAY_NAME`, `TARGET_NAME` | `GatewayName`, `TargetName` | `UpdateGateway` / `UpdateGatewayTarget` in place | none |
| Nothing | | change set has no changes: deleted, outcome `UNCHANGED` | none |

**`UNCHANGED` is a normal outcome.** It means the parameters you sent equal the ones already
deployed. The CLI creates the change set, CloudFormation answers that it contains no changes
(the API wording is "The submitted information didn't contain changes" or "No updates are to be
performed"), the CLI deletes the empty change set and reports `UNCHANGED` with exit code 0.

**The dirty-tag trap.** The tag is `<sha>-dirty` whenever a tracked file has uncommitted
changes.
Deploy twice from a dirty tree without committing and the second build produces a different
image with the *same* tag: the push overwrites the tag in ECR, but `ImageUri` is byte-for-byte
the same string as before, so the change set has no changes and the Runtime keeps running the
old image. Commit before deploying, or force a distinct tag:

```sh
python -m extensions.agentcore.gateway.cli deploy --image-tag try-2
```

**Preview an update.**

```sh
python -m extensions.agentcore.gateway.cli deploy --dry-run
```

Builds and pushes the image (add `--skip-build` to reuse the current tag or a given
`--image-uri`), creates the change set (named `lorekeeper-<UTC timestamp>`), prints the
parameters and its id, reports the outcome `REVIEW`, and stops without executing. Inspect it in the CloudFormation console or with
`aws cloudformation describe-change-set --change-set-name <id>`. The next `deploy` without
`--dry-run` creates a fresh change set of its own; delete the previewed one with
`aws cloudformation delete-change-set --change-set-name <id>` when you are done with it, or
leave it, it does not block anything.

**Other flags.**

| Flag | Effect |
| --- | --- |
| `--skip-build` | Do not build or push. Deploys `--image-uri` if given, otherwise the current tag (which must already be in ECR). |
| `--image-tag TAG` | Build, push and deploy under this tag instead of the git SHA. With `--skip-build`: deploy this existing tag. |
| `--image-uri URI` | Deploy exactly this image URI instead of deriving one from the ECR repository and tag. With `--skip-build` it must already be pushed (any registry the execution role can pull from); without it, the image is built and pushed under that URI. |
| `--dry-run` | Create the change set, print the parameters and its id, report `REVIEW`, do not execute. |
| `--no-wait` | Return as soon as the change set is executing; follow with `status`, then `sync` after an update. |
| `--region`, `--profile` (before the command) | Override the region and the credentials for this invocation. |

**Roll back.** Every image ever pushed stays in ECR (`destroy` does not touch the repository and
there is no lifecycle policy), so rolling back is deploying a previous tag:

```sh
aws ecr describe-images --repository-name lorekeeper-agentcore-gateway --region us-east-1 \
  --query 'sort_by(imageDetails,&imagePushedAt)[].imageTags[0]' --output text
python -m extensions.agentcore.gateway.cli deploy --skip-build --image-tag 195a0d6c7e21
```

Prune old images by hand when the repository grows (`aws ecr batch-delete-image`, or add a
lifecycle policy in the console); each image is a few hundred MB.

**Re-ingesting is not a deployment.** `lorekeeper ingest` writes to the buckets; the hosted
server reads them per request, with no cache to invalidate beyond the short per-request read
window. New spaces and new commits are visible on the next tool call without any `deploy`.

## 6. Connecting agents on this host

**Why there is no token and no login.** The gateway's inbound mode is `AWS_IAM`: every request
must carry a SigV4 signature, and the identity behind the signature needs
`bedrock-agentcore:InvokeGateway` on the gateway. On this host that identity already exists. It
is the instance role or the AWS profile that `lorekeeper serve` uses today to read S3. The
piece that turns "agent speaks stdio MCP" into "signed HTTPS to the gateway" is AWS's
`mcp-proxy-for-aws`: the agent host spawns it like any stdio MCP server, it forwards each JSON-RPC
message to `GatewayUrl` as streamable-HTTP, and it signs every request with whatever the
standard AWS credential chain finds (instance role, `AWS_PROFILE`, `AWS_ACCESS_KEY_ID` and
`AWS_SECRET_ACCESS_KEY`, an SSO session). The gateway verifies the signature and checks the IAM
identity. The agent never sees a token, a login prompt or a secret, and when credentials rotate
the chain picks up the new ones without any step on your side. "Without authentication" is
about the agent's experience, not about the boundary: the boundary is IAM.

### 6.1 Generate the client block

```sh
python -m extensions.agentcore.gateway.cli client-config --server-name lorekeeper-gw
```

`client-config` reads `GatewayUrl` from the stack outputs and prints the `.mcp.json` block,
the equivalent `claude mcp add` command and the IAM policy any other principal needs (§6.4).
The block:

```json
{
  "mcpServers": {
    "lorekeeper-gw": {
      "command": "uvx",
      "args": [
        "mcp-proxy-for-aws@latest",
        "https://lorekeeper-gateway-abc123def4.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp",
        "--service", "bedrock-agentcore",
        "--region", "us-east-1"
      ]
    }
  }
}
```

There is no `env` block unless a profile is in play: the default credential chain is the point.
The block carries `"env": {"AWS_PROFILE": "NAME"}` only when the CLI was given a profile
(`--profile NAME`, `LOREKEEPER_AGENTCORE_AWS_PROFILE`, or `aws_profile = "NAME"`
from `lorekeeper.toml`, which the CLI inherits). Keep the `env` block when that profile is the
identity that should sign from this host; delete it when the default identity (the instance role)
is, and grant that identity the §6.4 policy instead. Whichever you choose, it must be the same
identity `aws sts get-caller-identity` shows for the user who runs the agent.

`--write PATH` merges the entry into that `.mcp.json`: the file is created when it does not
exist, other servers in an existing `mcpServers` map are kept, and an entry with the same name is
replaced. The command still prints the block, the `claude mcp add` line and the caller policy.
It refuses to overwrite a file that is not JSON (see §6.6 for this repository's own file).

### 6.2 Where to put it

| Scope | File | Who gets it | How |
| --- | --- | --- | --- |
| Project | `<project>/.mcp.json` | Every user of that project checkout; usually committed | `--write <project>/.mcp.json` (merges), paste the block, or `claude mcp add --scope project ...` |
| User | `~/.claude.json` | Every project you open on this host | `claude mcp add --scope user ...` |
| Local | `~/.claude.json`, keyed by project path | You, in this project only; not committed | `claude mcp add ...` (Claude Code's default scope) |

The one-liner, as `client-config` prints it (scope `project`); change `--scope project` to
`--scope user` to register it once for every project on this host:

```sh
claude mcp add --transport stdio --scope user lorekeeper-gw -- \
  uvx mcp-proxy-for-aws@latest \
  https://lorekeeper-gateway-abc123def4.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp \
  --service bedrock-agentcore --region us-east-1
```

User scope is the right choice for a host whose projects should all see the shared graph.
Project scope is the right choice when the checkout is shared with people on other hosts whose
identities you have granted `InvokeGateway` (§6.4), because the file travels with the repository.

### 6.3 Verify from the agent

```sh
claude mcp list
```

shows `lorekeeper-gw` and whether it connected. The first run downloads `mcp-proxy-for-aws`
through `uvx` (a few seconds); after that it starts instantly. Inside a Claude Code session,
`/mcp` lists the server and its tools. Expect twelve entries: the eleven Lorekeeper tools under
the gateway's target prefix (`lorekeeper-mcp___search_code`, `lorekeeper-mcp___list_repositories`,
...) plus the gateway's own `x_amz_bedrock_agentcore_search`. Agents call them by the prefixed
name; the arguments and answers are the server's, unchanged. Then ask the agent to use one:

> Using lorekeeper-gw, list the repositories in the knowledge graph.

The agent calls `list_repositories` and answers with the spaces `lorekeeper list-spaces` showed
in §4. If you prefer to check without an agent in the loop, `smoke` (§4) does the same
`tools/list` from the shell with the same credentials.

### 6.4 Any other principal

The deploying administrator already has `bedrock-agentcore:InvokeGateway`. Every other identity
that should call the gateway, another EC2 instance role, a CI role, a teammate's SSO permission
set, a Lambda, needs exactly this policy attached (the ARN is the `GatewayArn` output;
`client-config` prints the policy filled in):

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": "bedrock-agentcore:InvokeGateway",
      "Resource": "arn:aws:bedrock-agentcore:us-east-1:123456789012:gateway/lorekeeper-gateway-abc123def4"
    }
  ]
}
```

That is the whole grant. The principal needs nothing on S3, S3 Vectors or Bedrock: the Runtime
reads those with its own execution role. On the other machine, the `.mcp.json` block from §6.1
is identical; only the credentials the chain finds differ.

### 6.5 Non-Claude agents (Python, Strands, anything that speaks MCP directly)

Any MCP client that can attach an auth hook to its HTTP client can skip the proxy
and sign for itself. The extension ships the signer it uses for `smoke`. The shortest check:

```python
from extensions.agentcore.gateway import smoke

GATEWAY_URL = "https://lorekeeper-gateway-abc123def4.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"
print(smoke.list_tools(GATEWAY_URL, "us-east-1"))   # credentials from the default chain
```

A full session, for an agent that wants to call tools. Note that `mcp` 2.x drives the `httpx2`
package (not `httpx`), so the signer is handed to the client through `http_client=`; the
extension's `client_config.render_python_snippet(url, region)` prints this same block with your
values filled in:

```python
import asyncio

import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from extensions.agentcore.gateway.smoke import SigV4Auth, credentials_from_session

GATEWAY_URL = "https://lorekeeper-gateway-abc123def4.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"
REGION = "us-east-1"


async def main() -> None:
    # The default credential chain (env, AWS_PROFILE, instance role) signs every request.
    auth = SigV4Auth(credentials_from_session(region=REGION), REGION)
    async with httpx2.AsyncClient(auth=auth, timeout=60.0) as http:
        transport = streamable_http_client(GATEWAY_URL, http_client=http, terminate_on_close=False)
        async with transport as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools = await session.list_tools()
                print(sorted(tool.name for tool in tools.tools))
                result = await session.call_tool("list_repositories", {})
                print(result.content[0].text)


asyncio.run(main())
```

Run it from the repository root with the `.venv` active so `extensions.agentcore.gateway`
imports (or copy `smoke.py`'s `SigV4Auth`, some sixty lines with no Lorekeeper dependency, into
your agent). For a long-running agent pass `boto3.Session().get_credentials()` to `SigV4Auth`
instead of the frozen result of `credentials_from_session`, so a rotated instance-role credential
is picked up. Strands agents can also use `mcp-proxy-for-aws`'s own Python client,
`aws_iam_streamablehttp_client`, which wraps the same SigV4 signing; either way the credentials
come from the chain and the policy in §6.4 is the only prerequisite.

### 6.6 Coexisting with the local stdio `lorekeeper` entry

This repository's own `.mcp.json` registers the co-located server under the name `lorekeeper`
(`python -m lorekeeper.cli serve` over stdio), and `.claude/settings.local.json` enables it. The
gateway entry is the same eleven tools on a different transport, so **do not load both in one
project**: the agent would see every tool twice, pick one arbitrarily, and hit the store twice
for nothing. Two rules keep this clean:

1. Give the gateway entry a distinct server name (`lorekeeper-gw`, as above), so the two are
   never confused in `claude mcp list` or in `/mcp`, and so removing one never removes the other.
2. Pick one per project. In a project without a stdio entry, add `lorekeeper-gw` and you are
   done. In a project that has the stdio entry (this repository), either replace the stdio object
   in `.mcp.json` with the gateway one, or keep the stdio entry for development and disable the
   gateway there.

If you registered `lorekeeper-gw` at user scope, it applies to this repository too. Keep the
stdio server here for development and silence the duplicate by disabling the project entry in
`.claude/settings.local.json`:

```json
{
  "enabledMcpjsonServers": [],
  "disabledMcpjsonServers": ["lorekeeper"]
}
```

or, the other way round, remove the user-scope entry (`claude mcp remove --scope user
lorekeeper-gw`) and register it per project only where you want it. `claude mcp list` should show
exactly one of `lorekeeper` and `lorekeeper-gw` as connected in any given project.

### 6.7 Which agents can use it

| Agent or host | How it reaches the gateway | Credentials |
| --- | --- | --- |
| Claude Code | `.mcp.json` or `claude mcp add` with `uvx mcp-proxy-for-aws@latest ...` (§6.1, §6.2) | default chain on the host, or `env.AWS_PROFILE` |
| Any stdio MCP host (Claude Desktop, an IDE plugin, a custom harness) | the same `command`/`args` block; every MCP host has a stdio server configuration | same |
| Kiro, Cursor and other editors with an MCP settings file | the same proxy block, pasted into the editor's MCP configuration | same |
| Strands agents and other Python agents | `smoke.SigV4Auth` with `mcp`'s `streamable_http_client` (§6.5), or `mcp-proxy-for-aws`'s `aws_iam_streamablehttp_client` | `boto3.Session`: the chain, or a profile you name |
| Anything else that can sign SigV4 | `POST <GatewayUrl>` with service `bedrock-agentcore`, standard streamable-HTTP MCP | any IAM identity with the §6.4 policy |
| A client that cannot sign | Not with `iam` mode. Deploy a second stack with `LOREKEEPER_AGENTCORE_INBOUND_AUTH=jwt` and an OIDC issuer, or `none` inside a closed network only | JWT, or nothing |

## 7. Operating

**Status.**

```sh
python -m extensions.agentcore.gateway.cli status
```

prints the stack status, then the Runtime and gateway status as the AgentCore control plane
reports them:

```
stack    lorekeeper-agentcore-gateway   UPDATE_COMPLETE   (updated 2026-09-28T19:36:12Z)
runtime  lorekeeper_mcp-Ab12Cd34Ef      READY             image .../lorekeeper-agentcore-gateway:7fae294a1b2c
gateway  lorekeeper-gateway-abc123def4  READY             inbound AWS_IAM
url      https://lorekeeper-gateway-abc123def4.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp
```

Anything other than `READY` on the Runtime or gateway, or a stack status ending in `_FAILED`,
`ROLLBACK_COMPLETE` or `_IN_PROGRESS` for longer than the times in §4, is a §8 case.

**Logs.** The Runtime writes to one CloudWatch log group per endpoint,
`/aws/bedrock-agentcore/runtimes/<runtime-id>-DEFAULT`, where `<runtime-id>` is the `RuntimeId`
output:

```sh
aws logs tail /aws/bedrock-agentcore/runtimes/lorekeeper_mcp-Ab12Cd34Ef-DEFAULT \
  --region us-east-1 --follow
```

The boot line states host, port, tool count and the spaces queryable, exactly as `lorekeeper
serve` logs at start; a Runtime that never prints it did not boot (§8). Tool calls log at `INFO`
with the tool name and the spaces read; set `LOREKEEPER_AGENTCORE_LOG_LEVEL=DEBUG` and re-deploy
to see the S3 reads themselves. Each microVM is a log stream.

**Gateway target status.** The target has a status of its own, separate from the gateway's:
`READY` when the gateway has fetched the Runtime's tool list, `SYNCHRONIZING` while it is doing
so (after a create, and after the `sync` that `deploy` runs following an update), `FAILED` when
it could not. The gateway does not re-fetch on its own when the Runtime changes. `status` prints
the gateway; for the target:

```sh
aws bedrock-agentcore-control list-gateway-targets --region us-east-1 \
  --gateway-identifier lorekeeper-gateway-abc123def4
```

A target that stays `SYNCHRONIZING` past a few minutes, or shows `FAILED`, is §8's second case.
You can ask the gateway to retry without a deploy:

```sh
aws bedrock-agentcore-control synchronize-gateway-targets --region us-east-1 \
  --gateway-identifier lorekeeper-gateway-abc123def4
```

**Freshness.** The served graph is the buckets. Ingest on this host as before; the next tool
call sees it. The per-request read cache is per microVM and lasts seconds, so
there is nothing to flush and no restart to schedule.

**Cost.** There is no always-on compute.

- Runtime: billed for CPU and memory while a session is active, per second, and nothing while
  idle. A microVM lives for the session (up to 15 minutes idle, 8 hours maximum) and is then
  discarded. Agents that call a tool now and then cost cents.
- Gateway: billed per request (each MCP JSON-RPC call is one), plus a small monthly charge per
  indexed tool when `SEARCH_TYPE` is `semantic`, which for eleven tools is negligible; set it to
  `none` if you want that line gone.
- Behind it: S3 GET and LIST requests and S3 Vectors queries per tool call, one Bedrock embedding
  invocation per semantic query, CloudWatch Logs ingestion and storage, ECR storage for every
  image kept (§5). None of these differ from what `lorekeeper serve` on this host costs today,
  except that they are now shared rather than repeated per agent.

## 8. Troubleshooting

Each entry: what you see, what it means, what to do.

**`AccessDeniedException` (HTTP 403) from `smoke`, or `lorekeeper-gw` shows as failed in
`claude mcp list` with an access-denied message.** The identity that signed the request lacks
`bedrock-agentcore:InvokeGateway` on the gateway ARN, or signed for the wrong region. Check who
you are from the same shell (`aws sts get-caller-identity`), attach the §6.4 policy to that
principal, and confirm `--region` in the proxy arguments equals the gateway's region (a mismatch
gives a signature error, also reported as 403). An administrator never sees this; a narrowed
deploy role or a fresh instance role does.

**Target stuck in `SYNCHRONIZING`, or `FAILED`.** The gateway could not get a `tools/list` out
of the Runtime. Two causes. (1) The gateway service role cannot invoke the Runtime: inspect
`GatewayServiceRoleArn`'s inline policy, it must allow `bedrock-agentcore:InvokeAgentRuntime` on
the `RuntimeArn` output and on `<RuntimeArn>/runtime-endpoint/*`. (2) The Runtime is not
answering: read its log group (§7). A Runtime that answers `/ping` but not `tools/list` without
a prior `initialize` on the same connection is not stateless, which the shipped `server.py` is;
this only happens with a hand-built image. Fix the cause, then `synchronize-gateway-targets`
(§7) or re-run `deploy`.

**Runtime status `FAILED`, or the log shows an embedding pin error and the process exits at
boot.** The hyperspace records name the embedding model and dimension the store was built
with, and the server refuses to serve a store whose vectors it could not query correctly. The
stack's `EmbeddingModelId` / `EmbeddingDimension` (from `LOREKEEPER_AGENTCORE_EMBEDDING_MODEL_ID`
/ `_DIMENSION`, defaulting to this host's `lorekeeper.toml`) disagree with the records. Set them
to what ingestion used (for this host: `global.cohere.embed-v4:0` and `1536`) and re-run
`deploy`. The Runtime restarts with the new environment as a new version.

**Agents do not see a new tool or a new argument after an update, but calling it works.** The
gateway is serving the tool schema it cached when the target was last synchronized. Run
`python -m extensions.agentcore.gateway.cli sync` (what `deploy` does after every update unless
`--no-wait` was given), then reconnect the agent (`/mcp` in Claude Code) so it fetches
`tools/list` again.

**The report says "Semantic is off" with `AccessDeniedException ... s3vectors:GetVectors`.** The
execution role predates the fix that grants `GetVectors` next to `QueryVectors` (S3 Vectors
authorizes a metadata-returning query as both). Re-run `deploy` from the current code; the change
set updates only the role's inline policy and the Runtime picks it up without a new image.

**Runtime `FAILED` with `exec format error`, or a manifest or platform error when it pulls.**
The image is not ARM64. The CLI always builds with `--platform linux/arm64`, so this happens with
an image passed by `--image-uri` that was built by hand, or on an x86 machine without ARM
emulation installed (§2). Check with `docker buildx imagetools inspect <image-uri>` (look for
`linux/arm64`), rebuild with `python -m extensions.agentcore.gateway.cli build` and push with
`python -m extensions.agentcore.gateway.cli push` (both accept `--image-tag TAG`), then
`deploy --skip-build`.

**The Runtime boots but every search says it fell back to substring matching.** The Runtime
has no vector bucket (`LOREKEEPER_AGENTCORE_VECTOR_BUCKET` empty) or its execution role cannot
query the index. The log states which. Set the bucket, or check the role's S3 Vectors statement
against the bucket and index name, and re-run `deploy`.

**`No updates are to be performed` / the change set contains no changes / outcome
`UNCHANGED`.** Normal, and exit code 0: the parameters equal what is deployed. If you expected a
change, you are most likely in the dirty-tag trap (§5): the tree was dirty, the tag did not
change, the image did. Commit or pass `--image-tag`.

**Stack in `ROLLBACK_COMPLETE` after a failed first `deploy`.** CloudFormation cannot update a
stack whose creation rolled back; it has to go, and the next `deploy` says so before doing
anything: `stack lorekeeper-agentcore-gateway is in ROLLBACK_COMPLETE (a first create that
failed) and cannot be updated: run destroy --yes, then deploy again`. The deploy that failed
printed the first `*_FAILED` event's reason on stderr; the usual ones are a Runtime that could not pull or boot (image not ARM64,
embedding pin, execution role), an invalid name (`RuntimeName` with a hyphen), or a region without
AgentCore. Delete, fix, retry:

```sh
python -m extensions.agentcore.gateway.cli destroy --yes
# fix the cause
python -m extensions.agentcore.gateway.cli deploy
```

`destroy` leaves the ECR repository and the image in place, so the retry skips the long first
build.

**Stack in `REVIEW_IN_PROGRESS`.** A `--dry-run` was run before any real create. This is not an
error; `deploy` treats it as "not yet created" and proceeds.

**`deploy` exits 1 immediately naming `LOREKEEPER_AGENTCORE_KB_BUCKET` /
`LOREKEEPER_S3_KB_BUCKET`.** No knowledge-base bucket is configured anywhere: `lorekeeper.toml`
has no `s3_kb_bucket` and neither variable is set. Set one. The CLI checks this before it builds
anything so you do not lose twenty minutes to a stack failure. The same early check names
`LOREKEEPER_AGENTCORE_JWT_DISCOVERY_URL` when `INBOUND_AUTH` is `jwt` and no discovery URL is set.

**`docker login` fails, or `docker push` says `denied` or `no basic auth credentials`.** In
order: your identity lacks `ecr:GetAuthorizationToken`; it lacks the push actions listed in §2;
the ECR token (valid twelve hours) expired between login and push because the build took very
long. Re-run `deploy`; it logs in again first.

**`permission denied while trying to connect to the Docker daemon socket`.** Your user is not
in the `docker` group. Add it and start a new shell, or run the build under `sudo` and the rest
as yourself with `deploy --skip-build --image-tag <tag>`.

**Credentials expired mid-deploy.** CloudFormation finishes the change set on its own; only the
CLI's waiter lost its session. Refresh your credentials and run `status`, then `outputs`.

**`uvx: command not found` when the agent starts `lorekeeper-gw`.** `uv` is not installed for
the user running the agent, or `~/.local/bin` is not on that user's `PATH`. Install it (§2) or
put the absolute path to `uvx` in the `command` field.

**The proxy fails with `Unable to locate credentials` or `ExpiredToken`.** The chain found
nothing, or found an expired SSO session, for the user running the agent. Log in (`aws sso
login`) or set `AWS_PROFILE` in the block's `env` (§6.1), and confirm with
`aws sts get-caller-identity` as that user.

**The agent shows every Lorekeeper tool twice.** Both `lorekeeper` (stdio) and `lorekeeper-gw`
are loaded in the same project. Disable one (§6.6).

**A Security Hub finding for control `BedrockAgentCore.2`.** The gateway was deployed with
`LOREKEEPER_AGENTCORE_INBOUND_AUTH=none`. Switch to `iam` (`deploy` updates the gateway in place)
and give callers the §6.4 policy.

**Running the image locally to separate "image is broken" from "account is misconfigured".**

```sh
python -m extensions.agentcore.gateway.cli build
docker run --rm -p 8000:8000 -e LOREKEEPER_LOCAL_KB_DIR=/kb -v /path/to/a/local/kb:/kb \
  123456789012.dkr.ecr.us-east-1.amazonaws.com/lorekeeper-agentcore-gateway:<tag>
curl -s localhost:8000/ping
```

`{"status": "Healthy"}` means the container starts and serves. `LOREKEEPER_LOCAL_KB_DIR` is the
same setting as `local_kb_dir` in `lorekeeper.toml`: a directory mirroring the S3 keyspace, which
lets the server run with no bucket at all.

## 9. Teardown

```sh
python -m extensions.agentcore.gateway.cli destroy --yes
```

Without `--yes` the command asks for confirmation and exits 1 without deleting if it does not
get it; it is the only command that ever prompts. `destroy` deletes the stack and with it the
target, the gateway, the Runtime and the two roles, and waits for `DELETE_COMPLETE` (2 to 5
minutes). Nothing in S3 or S3 Vectors is touched: the store belongs to ingestion, not to this
extension, and `lorekeeper serve` on this host keeps working exactly as before.

What `destroy` leaves behind, on purpose, and how to remove each if you want a clean account:

| Left behind | Why | Remove with |
| --- | --- | --- |
| ECR repository `lorekeeper-agentcore-gateway` and every image in it | Created by the CLI, not the stack; keeping it makes a later `deploy` fast and keeps rollback targets | `aws ecr delete-repository --repository-name lorekeeper-agentcore-gateway --force --region us-east-1` |
| CloudWatch log group `/aws/bedrock-agentcore/runtimes/<runtime-id>-DEFAULT` | Created by the Runtime at boot; retained so you can read why something failed after it is gone | `aws logs delete-log-group --log-group-name /aws/bedrock-agentcore/runtimes/<runtime-id>-DEFAULT --region us-east-1` |
| The `lorekeeper-gw` entries on clients | Client-side files; the extension never edits them | `claude mcp remove --scope user lorekeeper-gw` (or `--scope project`), or delete the object from `.mcp.json` |
| The `bedrock-agentcore:InvokeGateway` policy on other principals | Their policies, not the stack's | Detach it; the ARN it names no longer exists |

If you deploy again later, the gateway gets a new id and therefore a new URL. Run `client-config`
again and re-point every client; the image and the ECR repository are reused as they are.
