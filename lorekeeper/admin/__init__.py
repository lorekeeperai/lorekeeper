"""Read-only admin surface.

A human-facing view over the knowledge base: the hyperspace list, a network map
of the spaces in a hyperspace, per-space detail, a flat component inventory,
and search.

Deliberately **separate from the MCP server** (`lorekeeper.mcp_server`). MCP is
the agent contract - a tool schema agents depend on - and this is a human one;
serving the UI off it would couple a browser's pagination and shape needs to that
schema. Both read the same stored keyspace through the same storage classes,
which is where the sharing belongs. Search is the exception: its
endpoints call the MCP search tools in-process, so the UI and an agent answer a
query through the same code.

**Read-only by construction.** Every route is a GET, `AdminReader` calls only
`read_*`/`list_*` on its store, and all editing, ingest and triggering stay in
the CLI - so the UI needs no auth escalation and cannot touch the reconciliation
triggers.
"""

from lorekeeper.admin.reader import AdminReader, UnknownHyperspace, UnknownSpace

__all__ = ["AdminReader", "UnknownHyperspace", "UnknownSpace"]
