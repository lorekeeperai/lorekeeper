<img src="lorekeeper/admin/static/logo.svg" alt="" width="76" align="left" hspace="14"
     style="background:#0B0B0B;border-radius:18px;padding:10px">

# Lorekeeper

A unified knowledge graph over your code and operational knowledge, served to your people and their AI agents.

<br clear="left">


The knowledge needed to understand a system is scattered across places that do not link to each
other. The call graph is in forty repositories. Why the retry limit is 3 is in a post-mortem. Who
to ask is in a rota. The reason the obvious fix was rejected is in a decision record nobody can
find.

So the same questions get asked over and over, by different people, and answered by whoever
happens to remember. *Does this already exist?* *What breaks if we change it?* *Who owns this?*
*Why is it like this?* An engineer spends a morning reassembling the answer, a product manager
asks three people, someone new asks nobody and guesses - and an AI agent, which cannot ask
anyone, guesses too.

Lorekeeper builds one graph across those sources and serves it over MCP, so the answer is one
traversal for whoever needs it - a person through their agent or the CLI, an agent on its own.
The code layer is built today; the operational layer is the direction of the project and is not.

## Table of Contents

- [Background](#background)
- [Install](#install)
- [Usage](#usage)
- [Languages](#languages)
- [Status](#status)
- [API](#api)
- [Contributing](#contributing)
- [License](#license)

## Background

An agent working in one repository cannot see the other forty. Asked to change a shared contract,
it either guesses at the callers or clones the estate to find them. The same holds for a human on
their first week.

Lorekeeper parses repositories with Tree-sitter into components - functions, classes, methods,
HTTP routes - and the edges between them, including edges that cross repository boundaries. The
graph is adjacency-list JSON in S3, with embeddings in a separate S3 Vectors index for semantic
search. There is no graph engine and no always-on service: a query reads a handful of S3 objects
and exits.

| Question | Without Lorekeeper | With Lorekeeper |
|---|---|---|
| Who calls this shared contract, across 47 repositories? | clone all 47, then grep | one graph query · **today** |
| Which repository handles seat allocation? | read READMEs and guess | semantic search over per-repo prose · **today** |
| What answers this HTTP route? | follow it by hand | one traversal · **today** |
| Has this broken before, and why? | search chat and tickets | traverse to the incident · *planned* |
| Who owns the service this calls? | ask around | traverse to the owner · *planned* |
| Why was it built this way? | find someone who remembers | traverse to the decision · *planned* |

Measured on a 47-repository estate: an agent with Lorekeeper cloned **18.9 of 46** repositories on
average against **46 of 46** without it, at **14% lower cost**, completing the task equally often.

## Install

Python 3.11+, and AWS credentials with S3 and Bedrock access.

```sh
git clone <this-repo> && cd lorekeeper
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Usage

```sh
# 1. Deploy the `lorekeeper` stack (buckets, vector index, and optionally the reconcile
#    queue) and write a config file. Prompts for the two bucket names, the region, the
#    profile, and whether to deploy the queue.
lorekeeper init

# 2. Create a hyperspace - the set of repositories that link to each other.
#    Ingest requires one: cross-repo edges need a boundary to resolve within.
lorekeeper hyperspace create acme-platform --name "Acme platform"

# 3. Ingest a repository into it.
lorekeeper ingest https://github.com/acme/orders-service --hyperspace acme-platform

# 4. Ingest another. Cross-repo edges resolve as each one lands.
lorekeeper ingest https://github.com/acme/billing-service --hyperspace acme-platform

# 5. Query it.
lorekeeper list-spaces
lorekeeper search "seat allocation" --hyperspace acme-platform
lorekeeper show orders-service@main --format stats
```

A space id is `<repo>@<branch>`, composed from the repository name and `--branch`, which
**defaults to `main`**. A repository whose default branch is `master` needs `--branch master` at
ingest and is then addressed as `orders-service@master`. `list-spaces` prints the ids that exist.

Steps 2-5 need the stack `init` deploys; ingests from any number of machines coordinate their
cross-repo linking through its queue. `ingest --local-only -o kb.json` parses one repository and writes
one JSON file without touching S3 or Bedrock - the quickest way to see what extraction produces,
but not a store: it skips embeddings, records no hyperspace membership, and `serve` cannot read it.

### Confluence

The same `ingest` command takes a Confluence Cloud site; selectors say which pages bundle into
the doc space.

Three settings make the ingest work, split the way every host credential is split here -
identity in the config file, secret in the environment. The site and the account go in
`lorekeeper.toml`, which is read from the directory you run `lorekeeper` in (set
`LOREKEEPER_CONFIG` to point elsewhere); `lorekeeper init` generates it with both keys present
as comments:

```toml
confluence_url   = "https://acme.atlassian.net/wiki"  # the site base URL
confluence_email = "you@acme.com"                     # the account the API token belongs to
```

The token is an Atlassian API token for that account (create one at
[id.atlassian.com › Security › API tokens](https://id.atlassian.com/manage-profile/security/api-tokens))
and is **environment-only** - `lorekeeper init` writes the file credential-free and it must stay
that way. Export it in the shell that runs the ingest, or put the same line in a `.env` file next
to `lorekeeper.toml`:

```sh
export LOREKEEPER_CONFLUENCE_TOKEN='<api token>'
```

At ingest the token composes with `confluence_email` into Basic auth (omit the email to pass a
pre-encoded Basic value instead), and the email is also recorded as the ingesting account in doc
search answers. Only ingest needs any of this: serving the result reads S3, not Confluence.

* Configuring authentication via API token:
  <https://id.atlassian.com/manage-profile/security/api-tokens>
    - Only perform up to Step 2 ("Base64-encode the credentials"); do not use the Rovo MCP
      Server (deferred at that stage).

* Generate the API token in your account (make sure you are logged in to your profile before
  clicking this link): <https://id.atlassian.com/manage-profile/security/api-tokens>
    - Make sure to grant appropriate and sufficient read permissions!
    - Save your 192-char token in a safe place (for example:
      `ATATT8nRc4TjX1yHdW6q...< omitted :-) >...ATATTgH2sN7wYq4RtZ8m`)

If you leave `confluence_email` out of `lorekeeper.toml`, Base64-encode `email:token` yourself
and export that as `LOREKEEPER_CONFLUENCE_TOKEN` instead of the raw token:

```sh
> echo -n "you@acme.com:ATATT8nRc4TjX1yHdW6q...< omitted :-) >...ATATTgH2sN7wYq4RtZ8m" | base64
eW91QGFjbWUuY29tOkFUQVRUOG5SYzRUalgxeUhkVzZxLi4uPCBvbWl0dGVkIDotKSA+Li4uQVRBVFRnSDJzTjd3WXE0UnRaOG0=
```

With `confluence_email` configured, export the raw token itself - Lorekeeper does the encoding.

```sh
# One whole Confluence space. The space id derives as ENG@confluence -
# a wiki has no branches, so "confluence" fills the branch slot.
lorekeeper ingest https://acme.atlassian.net/wiki --hyperspace acme-platform \
  --confluence-space ENG

# A bundle - two spaces, one page, a subtree two levels deep, minus labelled
# noise - resolves into ONE doc space and needs an explicit --space-id.
lorekeeper ingest https://acme.atlassian.net/wiki \
  --hyperspace acme-platform --space-id platform-docs@confluence \
  --confluence-space ENG --confluence-space ARCH \
  --confluence-page 786433 --confluence-tree 491712:2 \
  --confluence-label runbook@OPS --confluence-exclude-label meeting-notes

# Large bundles live in a TOML of [[source]] tables instead of flags.
lorekeeper ingest https://acme.atlassian.net/wiki --hyperspace acme-platform \
  --space-id platform-docs@confluence --source-file docs.toml
```

Includes union, excludes subtract, and a selector change re-ingests the space; `--incremental`
fetches only changed pages. Pages arrive heading-chunked and searchable through `search_docs`,
and link to the code they document.

### Serving it to an agent

`serve` speaks MCP over stdio, which is what agent hosts expect.

```sh
lorekeeper serve                                # every space
lorekeeper serve --space orders-service@main    # or a subset
```

Registering it with an MCP-capable host:

```json
{
  "mcpServers": {
    "lorekeeper": {
      "command": "lorekeeper",
      "args": ["serve"],
      "env": {
        "LOREKEEPER_S3_KB_BUCKET": "my-kb-bucket",
        "LOREKEEPER_S3_VECTOR_BUCKET": "my-vector-bucket",
        "LOREKEEPER_AWS_REGION": "us-east-1"
      }
    }
  }
}
```

**Hosted on AgentCore.** The same server can also run once, for a whole host or team, on Amazon
Bedrock AgentCore Runtime behind an AgentCore Gateway, instead of every agent spawning its own
`serve` process against S3. Agents on the host reach it through `uvx mcp-proxy-for-aws`, which
signs each request with the host's own AWS credentials, so there is no token or login step; any
other IAM principal needs `bedrock-agentcore:InvokeGateway` on the gateway. Deploying is a manual
step the operator runs from this repository (`python -m extensions.agentcore.gateway.cli deploy`),
and the same command updates an existing deployment. The walkthrough, from prerequisites to
teardown, is [docs/AGENTCORE_GW_DEPLOYMENT.md](docs/AGENTCORE_GW_DEPLOYMENT.md).

### Browsing it yourself

`admin-ui` serves a read-only browser view of the same store: the cross-repo map, a space's
component graph, one component's call graph, and search over both the exact and semantic engines.
The map opens in a window of its own ("Open in a window"), and its find box selects the space a
name or any of its components lives in.

```sh
lorekeeper admin-ui                  # http://127.0.0.1:8080
lorekeeper admin-ui --local-dir ./kb # or a local tree, no S3
```

Every route is a GET and it applies no authentication, which is why it binds to loopback by
default - ingest, editing and triggering stay in this CLI.

## Languages

Java, Kotlin, PHP, Python, JavaScript and TypeScript. Each contributes components plus call,
inheritance and import edges; HTTP routes and clients are detected per framework. Terraform and
OpenTofu (`.tf`, `.tofu`, `.tf.json`) contribute resources, data sources, module calls, variables
and outputs with the references between them, searchable through the same tools. Go is out of
scope.

## Status

**Working today.** Code ingestion from GitHub, GitLab, Bitbucket and local paths; six languages;
intra- and cross-repository edges; per-repo prose overviews; semantic and structural search; the
MCP server and its ten tools; incremental re-ingest and CI-triggered freshness; Confluence Cloud
documentation as doc spaces - selector-bundled, heading-chunked, searchable through `search_docs`.
A 47-repository estate ingests, links and serves.

**Not built.** The operational layer - incidents, post-mortems, runbooks, decision records and
ownership as first-class nodes linked to the code they concern, so an agent can traverse from a
failing endpoint to its root cause, its history, its owner and the remediation in one query. This
is the point of the project rather than an extension of it, and none of it is implemented: the
model is drafted, the connectors are not written. Read the *planned* rows above as direction, not
capability.

## API

The MCP surface is ten tools: `search_spaces`, `get_space_overview`, `search_code`,
`get_component`, `get_file_components`, `trace_dependencies`, `find_call_chain`,
`list_repositories`, `search_docs` and `get_document`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Apache-2.0 - see [LICENSE](LICENSE).
