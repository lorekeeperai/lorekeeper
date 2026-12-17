"""Mermaid node labels as service-name references.

Node LABELS only, never arrows: a diagram is a human's drawing, frequently
aspirational, and arrows-as-edges would assert unverified architecture as fact.
Switching this extraction off moves only the unresolved-name count.

Deliberately a line-based scan, not a mermaid grammar: the label shapes below
cover flowchart nodes (`A[x]`, `A(x)`, `A{x}`, `A((x))`, `A{{x}}`) and sequence
participants, which is what architecture pages actually contain. Total over
malformed input - every failure degrades to zero labels.
"""

from __future__ import annotations

import re
from typing import List

#: Flowchart node label: id then one bracket/paren/brace group. Innermost
#: capture strips doubled shapes (`((x))`, `{{x}}`).
_NODE = re.compile(r"\b[A-Za-z][A-Za-z0-9_]*\s*(?:\[+([^\[\]]+)\]+|\(+([^()]+)\)+|\{+([^{}]+)\}+)")

#: `participant P as Name` / `participant Name`.
_PARTICIPANT = re.compile(r"^\s*participant\s+(?:\S+\s+as\s+(.+)|(\S+))\s*$")


def mermaid_node_labels(source: str) -> List[str]:
    """Node labels in document order, deduped; `[]` for anything malformed."""
    if not isinstance(source, str) or not source:
        return []
    labels: List[str] = []
    try:
        for line in source.splitlines():
            participant = _PARTICIPANT.match(line)
            if participant:
                label = (participant.group(1) or participant.group(2) or "").strip()
                if label and label not in labels:
                    labels.append(label)
                continue
            for match in _NODE.finditer(line):
                label = (match.group(1) or match.group(2) or match.group(3) or "").strip()
                if label and label not in labels:
                    labels.append(label)
    except Exception:  # total by contract: a diagram is prose, never a failure
        return []
    return labels
