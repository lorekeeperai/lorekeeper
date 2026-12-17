"""DOCUMENTS is a separate edge population - the schema and the guards.

The from_edge guards are the blocker fix of the design review: the shard re-read
path used to discriminate on match type alone, so a DOCUMENTS edge reusing
HttpMatch/SymbolMatch would be fed back into the code join as a call or an
import, moving probe_docs_neutrality's deltas.
"""

from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.cross_repo.symbol_linker import SymbolImport
from lorekeeper.models.schema import (CrossRepoEdge,
    DocumentedBy,
    DocumentPage,
    HttpMatch,
    HyperspaceDocConfig,
    InboundEdges,
    SymbolMatch,
)


def _doc_edge_http() -> CrossRepoEdge:
    return CrossRepoEdge(from_id="eng-docs@confluence::page.800001",
        to_id="pay-svc@main::route:GET:/orders",
        edge_type="DOCUMENTS",
        match=HttpMatch(service="pay-svc", method="GET", path="/orders"),
        confidence=1.0,
        source="ast",
        evidence="rung 1 (declared name): GET /orders -> /orders",
    )


def _doc_edge_symbol() -> CrossRepoEdge:
    return CrossRepoEdge(from_id="eng-docs@confluence::page.800001",
        to_id="pay-svc@main::billing.core.RefundPolicy",
        edge_type="DOCUMENTS",
        match=SymbolMatch(package="billing.core", qualified_name="billing.core.RefundPolicy"),
        confidence=1.0,
        source="ast",
        evidence="symbol billing.core.RefundPolicy -> pay-svc@main",
    )


def test_documents_is_a_legal_edge_type_and_round_trips() -> None:
    edge = _doc_edge_http()
    assert CrossRepoEdge.model_validate_json(edge.model_dump_json()).edge_type == "DOCUMENTS"


def test_a_documents_edge_is_never_reread_as_a_client_call() -> None:
    assert ClientCall.from_edge("eng-docs@confluence", _doc_edge_http()) is None


def test_a_documents_edge_is_never_reread_as_an_import() -> None:
    assert SymbolImport.from_edge("eng-docs@confluence", _doc_edge_symbol()) is None


def test_own_edge_types_still_reread() -> None:
    call = CrossRepoEdge(from_id="a@main::f#1", to_id=None, edge_type="CALLS_REMOTE",
        match=HttpMatch(service="s", method="GET", path="/x"), confidence=0.0,
        source="heuristic",
    )
    imp = CrossRepoEdge(from_id="a@main::m", to_id=None, edge_type="IMPORTS",
        match=SymbolMatch(package="p", qualified_name="p.T"), confidence=0.0, source="ast",
    )
    assert ClientCall.from_edge("a@main", call) is not None
    assert SymbolImport.from_edge("a@main", imp) is not None


def test_inbound_edges_documented_by_defaults_empty_so_old_fragments_parse() -> None:
    old = InboundEdges(callee_space="pay-svc@main", caller_space="a@main")
    parsed = InboundEdges.model_validate_json(old.model_dump_json(exclude={"documented_by"}))
    assert parsed.documented_by == []
    annotated = InboundEdges(callee_space="pay-svc@main",
        caller_space="eng-docs@confluence",
        documented_by=[DocumentedBy(from_id="eng-docs@confluence::collection.ENG",
            to_space="pay-svc@main", source="human", evidence="declared",
        )],
    )
    assert annotated.documented_by[0].source == "human"


def test_doc_config_carries_aliases_with_provenance() -> None:
    config = HyperspaceDocConfig(hyperspace_id="shop",
        aliases={"pay-svc": ["payments", "billing"]},
        alias_provenance={"billing": "llm"},
    )
    reread = HyperspaceDocConfig.model_validate_json(config.model_dump_json())
    assert reread.aliases["pay-svc"] == ["payments", "billing"]
    assert reread.alias_provenance.get("payments", "human") == "human"
    assert reread.alias_provenance["billing"] == "llm"


def _page(jira_keys) -> DocumentPage:
    return DocumentPage(space_id="eng-docs@confluence", page_id="800001",
        component_id="eng-docs@confluence::page.800001", title="T", space_key="ENG",
        breadcrumb="Engineering / T", url_path="/wiki/spaces/ENG/pages/800001",
        version="1", chunks=0, commit_sha="d", content="", jira_keys=jira_keys,
    )


def test_jira_keys_front_matter_is_emitted_only_when_non_empty() -> None:
    # Byte permanence: a keyless page's markdown must not gain a line.
    assert "jira_keys" not in _page([]).to_markdown()
    rendered = _page(["LK-99", "PAY-7"]).to_markdown()
    assert "jira_keys: LK-99, PAY-7" in rendered
    assert DocumentPage.from_markdown(rendered).jira_keys == ["LK-99", "PAY-7"]
    assert DocumentPage.from_markdown(_page([]).to_markdown()).jira_keys == []
