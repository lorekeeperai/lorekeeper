"""The four-rung ladder and the DOCUMENTS edge population.

Every rung separately attributable; ties recorded, never resolved; a candidate
no rung resolves produces NOTHING and is counted; endpoint refs resolve only
within page-associated services; symbols are exact-name existence checks.
"""

from typing import Optional

from lorekeeper.cross_repo.doc_linker import (DocSibling,
    LadderDictionary,
    PageReferences,
    build_dictionary,
    link_document_references,
    names_needing_proposals,
    page_references_from_source,
)
from lorekeeper.models.schema import (Component,
    HyperspaceDocConfig,
    KnowledgeBase,
    PageMatch,
    SpaceDeclarations,
)

DOC = "eng-docs@confluence"
SITE = "https://acme.atlassian.net/wiki"
_HREF = "https://acme.atlassian.net/wiki/spaces/OPS/pages/{pid}"


def _doc_sibling(space_id, resolved, tombstones=()):
    return DocSibling(space_id=space_id, site=SITE, resolved=dict(resolved),
        tombstones=list(tombstones), references={},
    )


def _sibling_kb() -> KnowledgeBase:
    return KnowledgeBase(space_id="pay-svc@main", repo_url="r", commit_sha="c",
        service_name="pay-svc", package_namespaces=["billing.core"],
        components=[
            Component(id="pay-svc@main::route:GET:/orders", type="route",
                name="GET /orders", qualified_name="route:GET:/orders",
                file_path="src/orders.py", start_line=1, language="python",
                space_id="pay-svc@main", framework="flask",
            ),
            Component(id="pay-svc@main::billing.core.RefundPolicy", type="class",
                name="RefundPolicy", qualified_name="billing.core.RefundPolicy",
                file_path="src/policy.py", start_line=1, language="python",
                space_id="pay-svc@main",
            ),
        ],
    )


def _declarations() -> list:
    return [SpaceDeclarations(space_id="pay-svc@main", service_name="pay-svc",
        package_namespaces=["billing.core"], kind="code",
    )]


def _page(page_id: str, *, tokens=(), candidates=(), endpoints=(), symbols=(),
          links=()) -> PageReferences:
    return page_references_from_source(DOC, {"resolved": {page_id: 1},
        "references": {page_id: {
            "tokens": list(tokens), "candidates": list(candidates),
            "endpoints": list(endpoints), "symbols": list(symbols),
            "jira_keys": [], "links": list(links),
        }},
        "edited_at": {page_id: "2026-01-01T00:00:00.000Z"},
        "labels": {page_id: []},
    })[0]


def _link(pages, *, doc_config: Optional[HyperspaceDocConfig] = None,
          associations=None, labels=None, own_resolved=None, own_tombstones=None,
          site=None, doc_siblings=None, parents=None, own_components=None):
    dictionary = build_dictionary(_declarations(), doc_config)
    kb = _sibling_kb()
    return link_document_references(DOC, pages, dictionary,
        declarations=_declarations(),
        declared_associations=associations or {},
        collection_component_ids={"space:ENG": f"{DOC}::collection.ENG"},
        own_components=own_components if own_components is not None else [],
        edited_at={p.page_id: "2026-01-01T00:00:00.000Z" for p in pages},
        page_labels=labels or {},
        read_kb=lambda sid: kb if sid == "pay-svc@main" else None,
        own_resolved=own_resolved,
        own_tombstones=own_tombstones,
        site=site,
        doc_siblings=doc_siblings,
        parents=parents,
    )


def test_rung1_a_declared_name_in_the_census_stamps_ast() -> None:
    result = _link([_page("1", tokens=["deploy", "pay-svc"])])
    (annotation,) = result.annotations
    assert (annotation.to_space, annotation.source) == ("pay-svc@main", "ast")
    assert "pay-svc" in annotation.evidence
    assert result.statistics["ladder_rung1_declared"] == 1


def test_rung2_an_alias_stamps_human_and_an_llm_provenance_alias_stamps_llm() -> None:
    config = HyperspaceDocConfig(hyperspace_id="shop",
        aliases={"pay-svc": ["payments", "billing"]},
        alias_provenance={"billing": "llm"},
    )
    human = _link([_page("1", tokens=["payments"])], doc_config=config)
    llm = _link([_page("1", tokens=["billing"])], doc_config=config)
    assert human.annotations[0].source == "human"
    assert "alias: payments -> pay-svc" in human.annotations[0].evidence
    assert llm.annotations[0].source == "llm"
    assert human.statistics["ladder_rung2_alias"] == 1
    assert llm.statistics["ladder_rung4_llm"] == 1


def test_rung3_a_service_mapping_label_stamps_human_with_label_evidence() -> None:
    result = _link([_page("1")], labels={"1": ["pay-svc"]})
    (annotation,) = result.annotations
    assert annotation.source == "human"
    assert "label: pay-svc" in annotation.evidence
    assert result.statistics["ladder_rung3_label"] == 1


def test_first_rung_wins_per_page_and_space_pair() -> None:
    config = HyperspaceDocConfig(hyperspace_id="shop", aliases={"pay-svc": ["payments"]})
    result = _link([_page("1", tokens=["pay-svc", "payments"])], doc_config=config,
        labels={"1": ["pay-svc"]},
    )
    (annotation,) = result.annotations          # ONE annotation, rung 1's
    assert annotation.source == "ast"


def test_an_unresolved_candidate_yields_nothing_and_is_counted_once() -> None:
    pages = [
        _page("1", candidates=[{"name": "legacy-billing", "position": "mermaid"}]),
        _page("2", candidates=[{"name": "legacy-billing", "position": "code_mark"}]),
    ]
    result = _link(pages)
    assert result.annotations == [] and result.edges == []
    assert result.unresolved_names == ["legacy-billing"]     # deduped per hyperspace
    assert result.statistics["unresolved_service_names"] == 1


def test_an_unresolved_url_host_is_an_external_drop_not_an_unresolved_name() -> None:
    result = _link([_page("1",
        candidates=[{"name": "atlassian", "position": "url_host"}],
        links=[{"href": "https://atlassian.com/help", "page_id": None}],
    )])
    assert result.unresolved_names == []
    assert result.statistics["external_links_dropped"] == 1


def test_an_endpoint_ref_resolves_only_within_page_associated_services() -> None:
    associated = _link([_page("1", tokens=["pay-svc"],
        endpoints=[{"method": "GET", "path": "/orders"}],
    )])
    (edge,) = [e for e in associated.edges if e.to_id]
    assert edge.to_id == "pay-svc@main::route:GET:/orders"
    assert edge.edge_type == "DOCUMENTS" and edge.source == "ast"  # rung 1 scoped it
    # No association on the page => no candidates, counted, NO edge.
    unassociated = _link([_page("1", endpoints=[{"method": "GET", "path": "/orders"}])])
    assert unassociated.edges == []
    assert unassociated.statistics["endpoints_unassociated"] == 1


def test_association_without_a_matching_route_is_a_pending_edge() -> None:
    result = _link([_page("1", tokens=["pay-svc"],
        endpoints=[{"method": "GET", "path": "/refunds"}],
    )])
    (pending,) = [e for e in result.edges if e.to_id is None]
    assert pending.edge_type == "DOCUMENTS" and pending.match.service == "pay-svc"
    assert result.statistics["documents_edges_pending"] == 1


def test_a_symbol_ref_is_an_exact_existence_check_stamped_ast() -> None:
    result = _link([_page("1", symbols=["billing.core.RefundPolicy"])])
    (edge,) = result.edges
    assert edge.to_id == "pay-svc@main::billing.core.RefundPolicy"
    assert edge.source == "ast"
    # A symbol nothing declares is pending, its own counted population.
    pending = _link([_page("1", symbols=["other.pkg.Thing"])])
    assert pending.edges[0].to_id is None
    assert pending.statistics["symbols_no_provider"] == 1


def test_a_declared_association_anchors_on_the_container_as_human() -> None:
    result = _link([_page("1")], associations={"space:ENG": ["pay-svc@main"]})
    (annotation,) = result.annotations
    assert annotation.from_id == f"{DOC}::collection.ENG"
    assert (annotation.source, annotation.evidence) == ("human", "declared")
    assert result.statistics["declared_associations"] == 1


def test_a_genuine_tie_is_recorded_not_resolved() -> None:
    twins = [SpaceDeclarations(space_id=s, service_name="pay-svc", kind="code")
        for s in ("pay-a@main", "pay-b@main")
    ]
    dictionary = build_dictionary(twins, None)
    result = link_document_references(DOC, [_page("1", tokens=["pay-svc"])], dictionary,
        declarations=twins, declared_associations={},
        collection_component_ids={}, own_components=[],
        edited_at={}, page_labels={}, read_kb=lambda sid: None,
    )
    assert result.ties == [("pay-svc", ["pay-a@main", "pay-b@main"])]
    (annotation,) = result.annotations          # top of the total order, visibly
    assert annotation.to_space == "pay-a@main"
    assert result.statistics["documents_ties"] == 1


def test_names_needing_proposals_is_once_per_name_per_hyperspace() -> None:
    config = HyperspaceDocConfig(hyperspace_id="shop", aliases={"pay-svc": ["payments"]})
    pending = names_needing_proposals(["legacy-billing", "payments", "seen-before"],
        config, existing_proposals={"seen-before": "pay-svc"},
    )
    assert pending == ["legacy-billing"]


# --- Review findings I1 and I2, pinned ------------------------------------------
# Both were measurable defects in the first landing of this module, invisible to the
# 12 tests above: one assertion emitted twice with conflicting provenance, and a
# guess that did not read as a guess.


def test_a_page_association_and_a_ladder_rung_are_one_annotation() -> None:
    """I1: same `(from_id, to_space)`, so the rung wins and the claim does not repeat.

    The association is the last rung in the order, so its row is dropped - Task 8's
    fan-out would otherwise write two rows disagreeing about who asserted it. The
    statistic still counts the claim: it bound, and it still scopes the page.
    """
    result = _link([_page("1", tokens=["pay-svc"])],
        associations={"page:1": ["pay-svc@main"]},
    )
    (annotation,) = result.annotations
    assert (annotation.from_id, annotation.to_space) == (f"{DOC}::page.1", "pay-svc@main")
    assert annotation.source == "ast"           # rung 1's, not the association's `human`
    assert annotation.evidence == "declared: pay-svc -> pay-svc@main"
    assert result.statistics["ladder_rung1_declared"] == 1
    assert result.statistics["declared_associations"] == 1


def test_a_page_association_no_rung_confirms_still_annotates() -> None:
    """I1's other half: deferring the row must not lose it when nothing supersedes."""
    result = _link([_page("1")], associations={"page:1": ["pay-svc@main"]})
    (annotation,) = result.annotations
    assert (annotation.from_id, annotation.to_space) == (f"{DOC}::page.1", "pay-svc@main")
    assert (annotation.source, annotation.evidence) == ("human", "declared")
    assert annotation.page_edited_at == "2026-01-01T00:00:00.000Z"
    assert result.statistics["declared_associations"] == 1


def _twin_kb(space_id: str) -> KnowledgeBase:
    """Two spaces deploying the same service name and the identical route."""
    return KnowledgeBase(space_id=space_id, repo_url="r", commit_sha="c",
        service_name="pay-svc",
        components=[
            Component(id=f"{space_id}::route:GET:/orders", type="route",
                name="GET /orders", qualified_name="route:GET:/orders",
                file_path="src/orders.py", start_line=1, language="python",
                space_id=space_id, framework="flask",
            ),
        ],
    )


def test_an_endpoint_edge_scoped_by_a_ladder_tie_is_visibly_a_guess() -> None:
    """I2: the scope was picked out of a tie, so the edge cannot read 1.0.

    `pay-b@main` exposes the identical route; the edge points into `pay-a@main`
    only because the total order put it first. The symbol path already downgrades
    on this ambiguity - the endpoint path used to discard it with `spaces[0]`.
    """
    twins = [SpaceDeclarations(space_id=s, service_name="pay-svc", kind="code")
        for s in ("pay-a@main", "pay-b@main")
    ]
    kbs = {space_id: _twin_kb(space_id) for space_id in ("pay-a@main", "pay-b@main")}
    result = link_document_references(DOC,
        [_page("1", tokens=["pay-svc"], endpoints=[{"method": "GET", "path": "/orders"}])],
        build_dictionary(twins, None),
        declarations=twins, declared_associations={},
        collection_component_ids={}, own_components=[],
        edited_at={}, page_labels={}, read_kb=lambda sid: kbs.get(sid),
    )
    (edge,) = result.edges
    assert edge.to_id == "pay-a@main::route:GET:/orders"
    assert edge.confidence == 0.7                # arbitrary choice, disclosed
    assert result.ties == [("pay-svc", ["pay-a@main", "pay-b@main"])]
    assert result.statistics["documents_ties"] == 1     # the name's tie, counted once
    # An unambiguous scope over the same route still reads as a clean match.
    (clean,) = _link([_page("1", tokens=["pay-svc"],
        endpoints=[{"method": "GET", "path": "/orders"}],
    )]).edges
    assert clean.confidence == 1.0


# --- REFERENCES_REMOTE edges, classification ladder, tree: descendants ------------


def test_an_own_resolved_page_link_is_the_kb_population_not_an_edge():
    page = _page("1", links=[{"href": _HREF.format(pid="2"), "page_id": "2"}])
    result = _link([page], own_resolved={"1": 1, "2": 1}, site=SITE)
    assert [e for e in result.edges if e.edge_type == "REFERENCES_REMOTE"] == []
    assert result.statistics["references_remote_pending"] == 0


def test_a_sibling_resolved_link_becomes_a_resolved_references_remote_edge():
    page = _page("1", links=[{"href": _HREF.format(pid="810003"), "page_id": "810003"}])
    result = _link([page], own_resolved={"1": 1}, site=SITE,
        doc_siblings=[_doc_sibling("ops-docs@confluence", {"810003": 1})],
    )
    (edge,) = [e for e in result.edges if e.edge_type == "REFERENCES_REMOTE"]
    assert edge.to_id == "ops-docs@confluence::page.810003"
    assert edge.match == PageMatch(site=SITE, page_id="810003")
    assert edge.confidence == 1.0 and edge.source == "ast"
    assert "-> ops-docs@confluence" in edge.evidence
    assert result.statistics["references_remote_resolved"] == 1


def test_two_resolving_siblings_are_a_recorded_tie_taken_by_total_order():
    page = _page("1", links=[{"href": _HREF.format(pid="7"), "page_id": "7"}])
    result = _link([page], own_resolved={"1": 1}, site=SITE,
        doc_siblings=[_doc_sibling("a-docs@confluence", {"7": 1}),
            _doc_sibling("b-docs@confluence", {"7": 1}),
        ],
    )
    (edge,) = [e for e in result.edges if e.edge_type == "REFERENCES_REMOTE"]
    assert edge.to_id == "a-docs@confluence::page.7" and edge.confidence == 0.7
    assert "ambiguous: 2 doc spaces" in edge.evidence
    assert ("page 7", ["a-docs@confluence", "b-docs@confluence"]) in result.ties
    assert result.statistics["references_remote_ties"] == 1
    assert result.statistics["documents_ties"] == 0        # the populations never merge


def test_a_tombstoned_target_reports_deleted_with_the_reason_verbatim():
    page = _page("1", links=[{"href": _HREF.format(pid="810004"), "page_id": "810004"}])
    result = _link([page], own_resolved={"1": 1}, site=SITE,
        doc_siblings=[_doc_sibling("ops-docs@confluence", {"810003": 1},
            tombstones=[{"page_id": "810004", "title": "Legacy deploy checklist",
                "last_version": 1, "reason": "deleted_upstream", "removed_at": "t"}],
        )],
    )
    (edge,) = [e for e in result.edges if e.edge_type == "REFERENCES_REMOTE"]
    assert edge.pending and edge.confidence == 0.0
    assert edge.evidence == ("deleted: page 810004 ('Legacy deploy checklist') "
        "left ops-docs@confluence (deleted_upstream)"
    )
    assert result.statistics["references_remote_tombstoned"] == 1
    assert result.statistics["references_remote_pending"] == 0


def test_an_own_tombstone_answers_before_any_sibling():
    page = _page("1", links=[{"href": _HREF.format(pid="9"), "page_id": "9"}])
    result = _link([page], own_resolved={"1": 1}, site=SITE,
        own_tombstones=[{"page_id": "9", "title": "Old page", "last_version": 2,
            "reason": "archived", "removed_at": "t"}],
    )
    (edge,) = [e for e in result.edges if e.edge_type == "REFERENCES_REMOTE"]
    assert "(archived)" in edge.evidence and DOC in edge.evidence


def test_an_unresolvable_same_site_link_is_pending():
    page = _page("1", links=[{"href": _HREF.format(pid="810099"), "page_id": "810099"}])
    result = _link([page], own_resolved={"1": 1}, site=SITE)
    (edge,) = [e for e in result.edges if e.edge_type == "REFERENCES_REMOTE"]
    assert edge.pending
    assert edge.evidence == "pending: page 810099 (no doc space in the hyperspace resolves it)"
    assert result.statistics["references_remote_pending"] == 1


def test_a_foreign_site_page_link_is_an_external_drop_never_pending():
    """The A9 lesson: a /pages/<id> on another site is unresolvable by construction."""
    page = _page("1", links=[
        {"href": "https://othercorp.atlassian.net/wiki/spaces/X/pages/555", "page_id": "555"},
    ])
    result = _link([page], own_resolved={"1": 1}, site=SITE)
    assert [e for e in result.edges if e.edge_type == "REFERENCES_REMOTE"] == []
    assert result.statistics["references_remote_pending"] == 0
    assert result.statistics["external_links_dropped"] == 1


def test_duplicate_links_to_one_target_yield_one_edge():
    page = _page("1", links=[
        {"href": _HREF.format(pid="810099"), "page_id": "810099"},
        {"href": "/wiki/spaces/OPS/pages/810099/Capacity+plan", "page_id": "810099"},
    ])
    result = _link([page], own_resolved={"1": 1}, site=SITE)
    assert result.statistics["references_remote_pending"] == 1


def test_a_relative_page_href_is_same_site():
    page = _page("1", links=[{"href": "/wiki/spaces/OPS/pages/810003", "page_id": "810003"}])
    result = _link([page], own_resolved={"1": 1}, site=SITE,
        doc_siblings=[_doc_sibling("ops-docs@confluence", {"810003": 1})],
    )
    assert result.statistics["references_remote_resolved"] == 1


def test_a_tree_association_scopes_the_root_and_its_descendants():
    """Ruling B: a tree: association scopes the root AND its descendants.

    Template: test_a_page_association_no_rung_confirms_still_annotates - same
    sibling KB (pay-svc@main exposing GET /orders), same association shape.
    Only the selector form (tree: instead of page:) and the parents= kwarg are new.
    Page 2 is 1's child per the parents map; an endpoint ref on page 2 must
    resolve within the scope that the tree:1 association establishes.
    """
    # page 1 is the tree root; page 2 is its child per parents map.
    # tree:1 declares pay-svc@main as the associated space - so both pages are
    # in scope; page 2's GET /orders endpoint ref must resolve there.
    pages = [
        _page("1"),
        _page("2", endpoints=[{"method": "GET", "path": "/orders"}]),
    ]
    result = _link(pages,
        associations={"tree:1": ["pay-svc@main"]},
        parents={"2": "1"},
    )
    # The association bound (declared_associations == 1, not 2: one (anchor, target) pair)
    assert result.statistics["declared_associations"] == 1
    # Page 2 is in the tree's scope: its GET /orders should resolve against pay-svc@main
    doc_edges = [e for e in result.edges if e.edge_type == "DOCUMENTS"]
    resolved = [e for e in doc_edges if e.to_id is not None]
    assert len(resolved) == 1
    assert resolved[0].to_id == "pay-svc@main::route:GET:/orders"
    # The four new statistics are present and zero for this result
    assert result.statistics["references_remote_resolved"] == 0
    assert result.statistics["references_remote_pending"] == 0
    assert result.statistics["references_remote_tombstoned"] == 0
    assert result.statistics["references_remote_ties"] == 0


def test_a_foreign_site_sibling_does_not_resolve_a_same_id_page():
    """Ruling M9: page-id resolution is same-site only.

    A page id that recurs on a different Atlassian site must NOT resolve to the
    foreign-site sibling — doing so would mint a wrong edge at confidence 1.0.
    Without the `sib.site == site` guard the comprehension would return the
    foreign-site space and the edge would carry a resolved to_id.
    """
    page = _page("1", links=[{"href": _HREF.format(pid="810003"), "page_id": "810003"}])
    foreign_sibling = DocSibling(space_id="other-corp-docs@confluence",
        site="https://othercorp.atlassian.net/wiki",
        resolved={"810003": 1},
        tombstones=[],
        references={},
    )
    result = _link([page], own_resolved={"1": 1}, site=SITE,
        doc_siblings=[foreign_sibling],
    )
    # Must NOT resolve: the sibling is on a different site
    resolved_edges = [e for e in result.edges
        if e.edge_type == "REFERENCES_REMOTE" and e.to_id is not None
    ]
    assert resolved_edges == []
    # Falls through to pending (id exists in no same-site sibling)
    assert result.statistics["references_remote_pending"] == 1
    assert result.statistics["references_remote_resolved"] == 0


def test_a_parse_failed_page_emits_no_references_remote_edges():
    """Ruling M5: when own_components is supplied and page.<id> is absent,
    the linker holds a carried references block but no KB component - any edge
    emitted would dangle. All REFERENCES_REMOTE counters must stay zero.

    Constructed explicitly: own_components holds a component for page 99 (a
    different page that parsed correctly), and page 1's component is absent.
    With own_by_name non-empty the permissive fallback does not fire, so page 1's
    links are suppressed even though page 1 is in pages."""
    # page 1 has a link to 810099; page 99's component is in own_components (parsed ok)
    page = _page("1", links=[{"href": _HREF.format(pid="810099"), "page_id": "810099"}])
    other_component = Component(id=f"{DOC}::page.99", type="document",
        name="page.99", qualified_name="page.99",
        file_path="/wiki/spaces/ENG/pages/99", start_line=1, language="confluence",
        space_id=DOC,
    )
    result = _link([page], own_resolved={"1": 1}, site=SITE,
        own_components=[other_component],
    )
    assert [e for e in result.edges if e.edge_type == "REFERENCES_REMOTE"] == []
    assert result.statistics["references_remote_pending"] == 0
    assert result.statistics["references_remote_resolved"] == 0
    assert result.statistics["references_remote_tombstoned"] == 0
    assert result.statistics["references_remote_ties"] == 0
