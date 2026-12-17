"""Seam resolution: turning a placeholder's variable into an identity.

A top-level package because it is neither ingestion nor query. The linker
consults it at ingest and reconcile time, once a seam is known to name a
variable; the query path never does. Nothing is resolved at query time, so a
store holds only what an ingest resolved, with the provider that resolved it.

``providers/`` is the registry of value providers and the chain that asks them;
``resolve.py`` turns a placeholder seam into a literal-host one using that chain.
"""
