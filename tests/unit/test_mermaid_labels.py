"""A8: mermaid node labels are service-name references; arrows never are.

Totality follows the ADF parser's guard discipline: a malformed diagram degrades to zero
labels, never an exception.
"""

from lorekeeper.ingestion.documents.mermaid import mermaid_node_labels

GRAPH = """graph LR
  A[pay-svc] --> B[legacy-billing]
  B --> C(Queue Worker)
  D{{gateway}}
  E((cache))
"""


def test_node_labels_are_extracted_and_arrows_are_not_edges() -> None:
    labels = mermaid_node_labels(GRAPH)
    assert labels == ["pay-svc", "legacy-billing", "Queue Worker", "gateway", "cache"]
    # Nothing arrow-shaped survives - A8's whole point.
    assert not any("-->" in label or "->" in label for label in labels)


def test_sequence_diagram_participants() -> None:
    src = "sequenceDiagram\n  participant P as pay-svc\n  participant Q\n  P->>Q: hi\n"
    assert mermaid_node_labels(src) == ["pay-svc", "Q"]


def test_bare_node_ids_do_not_leak_as_labels() -> None:
    # `A --> B`: bare ids are diagram plumbing, not names a human wrote out.
    assert mermaid_node_labels("graph TD\n  A --> B\n") == []


def test_malformed_input_degrades_to_zero_labels() -> None:
    for src in ("", "graph LR\n  A[unclosed", "not mermaid at all", "\x00\x01", "[[[["):
        assert mermaid_node_labels(src) == [], src
