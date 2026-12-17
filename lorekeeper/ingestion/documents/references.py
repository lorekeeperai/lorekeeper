"""Reference predicates for the doc->code join.

Pure functions over rendered text and hrefs - the seam rule holds: references
are extracted by this tier, by the same walk that names components, never by a
regex in the connector or the linker. The shapes here are behavior contracts
pinned by tests/unit/test_doc_references.py; a drift changes which names the
ladder sees.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence
from urllib.parse import urlsplit

from lorekeeper.ingestion.documents.base import Block, EndpointRef, SymbolRef

#: A whole token: starts and ends alphanumeric, may carry . _ - inside. The
#: shape is shared by the census and the identifier predicate so the two can
#: never disagree about token boundaries.
_TOKEN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?")

#: `METHOD /path` in code-marked content. Verbs uppercase, path to whitespace
#: or a closing quote/backtick - what integration guides actually write.
_ENDPOINT = re.compile(r"\b(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+(/[^\s`'\"]+)")

#: A dotted qualified name with >= 3 segments. Two-segment shapes are file
#: names (`source.json`) far more often than symbols, and each false positive
#: is a pending-symbol edge - a counted population, but noise all the same.
_SYMBOL = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){2,}\b")

#: The Jira browse link shape (A9). Keys, not content: metadata only.
_JIRA = re.compile(r"/browse/([A-Z][A-Z0-9]+-\d+)(?:[/?#]|$)")


def is_identifier_shaped(token: str) -> bool:
    """The spec's pinned candidate shape: a single whitespace-free token,
    2-64 chars, containing a lowercase letter and at least one of - _ .,
    and not purely numeric. `pay-svc` qualifies; `true`, `GET` and prose
    words do not."""
    if not 2 <= len(token) <= 64 or _TOKEN.fullmatch(token) is None:
        return False
    if not any(c.islower() for c in token):
        return False
    if not any(c in "-_." for c in token):
        return False
    return not token.replace("-", "").replace("_", "").replace(".", "").isdigit()


def token_census(blocks: Sequence[Block]) -> List[str]:
    """Distinct whole tokens of the rendered text, lowercased and sorted.

    The rung-1/2 dictionary scan is a set intersection against this census at
    link time - dictionary-independent, so the page body is never re-read to
    resolve a name, and code blocks are covered because a name must never hide
    in a fence (ruling 28).
    """
    seen = {match.group(0).lower() for block in blocks
        for match in _TOKEN.finditer(block.text)
    }
    return sorted(seen)


def endpoint_refs_in(text: str) -> List[EndpointRef]:
    """`METHOD /path` occurrences, in order, deduped by the caller."""
    return [EndpointRef(method=m.group(1), path=m.group(2))
        for m in _ENDPOINT.finditer(text)
    ]


def symbol_refs_in(text: str) -> List[SymbolRef]:
    """Dotted qualified names (>= 3 segments), in order."""
    return [SymbolRef(qualified_name=m.group(0)) for m in _SYMBOL.finditer(text)]


def jira_key_of(href: str) -> Optional[str]:
    """The Jira issue key a browse link carries, or None."""
    matched = _JIRA.search(href)
    return matched.group(1) if matched else None


def host_candidate_of(href: str) -> Optional[str]:
    """The href host's first DNS label, lowercased - the base-URL candidate.

    None for a relative link, a local host, an address literal, or a
    placeholder - the same refusals extract_service_from_url makes, minimally
    restated here so this tier keeps no import from the code seam tier.
    """
    if "://" not in href:
        return None
    try:
        host = urlsplit(href).hostname
    except ValueError:
        return None
    if not host or host == "localhost" or "{" in host or "$" in host:
        return None
    first = host.split(".", 1)[0]
    if not first or first.replace("-", "").isdigit():
        return None
    return first.lower()
