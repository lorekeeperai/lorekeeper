"""Cross-space symbol coupling.

The three cases that discriminate a working resolver from one that merely emits
edges, each asserted here: a consumer's import resolves to the **exact** symbol it
named; a symbol the provider exports but nobody imports produces **nothing**; and a
provider with no consumer at all produces nothing. Everything else in this module
guards one of the ways the pass could produce an edge it should not.
"""

import pytest

from lorekeeper.cross_repo.symbol_linker import (SYMBOL_EDGE_TYPE,
    SymbolImport,
    SymbolLinker,
    create_symbol_edges,
    imports_from_edges,
    package_of,
)
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.models.schema import SymbolMatch

PROVIDER = "lib-common@main"
CONSUMER = "order-service@main"
OTHER = "billing-service@main"

#: Two exported types, so a consumer importing one leaves the other unreferenced.
PROVIDER_SOURCE = b"""
package com.acme.util;

public class Response {
    public int status() { return 200; }
}
"""

PROVIDER_UNUSED_SOURCE = b"""
package com.acme.util;

public class LegacyResponse {
    public int status() { return 500; }
}
"""

CONSUMER_SOURCE = b"""
package order.service;

import com.acme.util.Response;
import java.util.List;

public class OrderService {
    public Response place() { return null; }
}
"""


def _extract(space_id: str, rel_path: str, source: bytes):
    """Components and raw edges for one Java file, through the shipped extractor."""
    result = get_extractor("java").extract_all(rel_path, space_id, source)
    return result.components, result.edges


def _estate(*files):
    """``(imports, components)`` for a set of ``(space_id, path, source)`` files."""
    components = []
    imports = []
    for space_id, rel_path, source in files:
        comps, edges = _extract(space_id, rel_path, source)
        components += comps
        imports += imports_from_edges(space_id, edges)
    return imports, components


# --- the three discriminating cases ----------------------------------------

def test_importing_a_siblings_package_resolves_to_the_exact_imported_symbol():
    """Case 1. The edge lands on the component the import named, not near it.

    ``com.acme.util.Response`` is imported, so the target is the ``Response``
    component in the provider space - and nothing else the provider declares.
    """
    imports, components = _estate(
        (PROVIDER, "src/main/java/com/acme/util/Response.java", PROVIDER_SOURCE),
        (CONSUMER, "src/main/java/order/service/OrderService.java", CONSUMER_SOURCE),
    )

    edges = SymbolLinker(imports, components).link_imports_to_symbols().matched_edges

    assert len(edges) == 1, f"expected one symbol edge, got {[e.evidence for e in edges]}"
    edge = edges[0]
    assert edge.to_id == f"{PROVIDER}::com.acme.util.Response"
    assert edge.from_id == f"{CONSUMER}::order.service.OrderService"
    assert edge.edge_type == SYMBOL_EDGE_TYPE
    assert edge.match == SymbolMatch(package="com.acme.util", qualified_name="com.acme.util.Response"
    )
    # An existence check on an exact name is not a guess, and it is parsed, not
    # inferred - so neither the confidence nor the provenance may say otherwise.
    assert edge.confidence == 1.0
    assert edge.source == "ast"

    component_ids = {c.id for c in components}
    assert edge.from_id in component_ids and edge.to_id in component_ids


def test_an_exported_symbol_no_one_imports_produces_no_edge():
    """Case 2. Edges come from the consumer's references, never the provider's exports.

    The provider declares ``Response`` and ``LegacyResponse``; only the first is
    imported. A pass driven by the provider's exposure would emit two.
    """
    imports, components = _estate(
        (PROVIDER, "src/main/java/com/acme/util/Response.java", PROVIDER_SOURCE),
        (PROVIDER, "src/main/java/com/acme/util/LegacyResponse.java", PROVIDER_UNUSED_SOURCE),
        (CONSUMER, "src/main/java/order/service/OrderService.java", CONSUMER_SOURCE),
    )

    edges = SymbolLinker(imports, components).link_imports_to_symbols().matched_edges

    assert [e.match.qualified_name for e in edges] == ["com.acme.util.Response"]
    assert not any("LegacyResponse" in (e.to_id or "") for e in edges)


def test_a_package_with_no_consumer_produces_no_edge():
    """Case 3. A provider nobody imports from is not coupled to anything."""
    imports, components = _estate(
        (PROVIDER, "src/main/java/com/acme/util/Response.java", PROVIDER_SOURCE),
        (PROVIDER, "src/main/java/com/acme/util/LegacyResponse.java", PROVIDER_UNUSED_SOURCE),
    )

    result = SymbolLinker(imports, components).link_imports_to_symbols()

    assert result.matched_edges == []
    assert result.statistics["provider_symbols"] == 0
    assert result.statistics["consumer_spaces"] == 0


# --- the ways an edge could be produced that should not be -----------------

WILDCARD_CONSUMER_SOURCE = b"""
package order.service;

import com.acme.util.*;

public class OrderService {
    public Response place() { return null; }
}
"""


def test_a_wildcard_import_claims_nothing():
    """A wildcard names a package, so it must not reach the package's contents.

    This is the one shape that could turn a caller-driven join into an
    exposure-driven one: expanding ``com.acme.util.*`` would give this consumer an
    edge to every type the provider declares, including the one it never uses. The
    package must therefore not even leave the language tier as a symbol - asserted
    at both ends, because a resolver that happens to miss the package name today
    would start claiming its members the moment resolution widened.
    """
    imports, components = _estate(
        (PROVIDER, "src/main/java/com/acme/util/Response.java", PROVIDER_SOURCE),
        (PROVIDER, "src/main/java/com/acme/util/LegacyResponse.java", PROVIDER_UNUSED_SOURCE),
        (CONSUMER, "src/main/java/order/service/OrderService.java", WILDCARD_CONSUMER_SOURCE),
    )

    assert [r.imported_qualified_name for r in imports] == []
    assert SymbolLinker(imports, components).link_imports_to_symbols().matched_edges == []


def test_an_import_inside_one_space_is_not_a_cross_space_edge():
    """Intra-repo structure is the parsing space's own; a cross-space edge would double it."""
    imports, components = _estate(
        (PROVIDER, "src/main/java/com/acme/util/Response.java", PROVIDER_SOURCE),
        (PROVIDER, "src/main/java/com/acme/util/Client.java", b"""
package com.acme.util;

import com.acme.util.Response;

public class Client {
    public Response go() { return null; }
}
"""),
    )

    assert SymbolLinker(imports, components).link_imports_to_symbols().matched_edges == []


def test_an_import_naming_nothing_in_scope_is_a_pending_edge():
    """An unresolved import is kept, with its template and no target.

    It cannot be told from an un-ingested sibling's, so dropping it is what loses
    the coupling. Its own population, never folded into the resolved one.
    """
    imports, components = _estate(
        (PROVIDER, "src/main/java/com/acme/util/Response.java", PROVIDER_SOURCE),
        (CONSUMER, "src/main/java/order/service/OrderService.java", CONSUMER_SOURCE),
    )

    result = SymbolLinker(imports, components).link_imports_to_symbols()

    assert result.statistics["third_party_imports"] == 1
    assert result.statistics["pending_imports"] == 1
    assert all(e.match.qualified_name != "java.util.List" for e in result.matched_edges)
    assert all(not e.pending for e in result.matched_edges)

    pending = result.pending_edges
    assert [e.match.qualified_name for e in pending] == ["java.util.List"]
    assert pending[0].pending and pending[0].to_id is None
    assert pending[0].edge_type == SYMBOL_EDGE_TYPE
    assert pending[0].match == SymbolMatch(package="java.util", qualified_name="java.util.List")
    assert pending[0].confidence == 0.0
    # The source must be a real component even with no target to point at.
    assert pending[0].from_id in {c.id for c in components}


def test_a_pending_import_is_persisted_in_its_own_owners_shard_only():
    """Pending edges are attributed like resolved ones: one space, one shard."""
    imports, components = _estate(
        (PROVIDER, "src/main/java/com/acme/util/Response.java", PROVIDER_SOURCE),
        (CONSUMER, "src/main/java/order/service/OrderService.java", CONSUMER_SOURCE),
    )

    shard = create_symbol_edges(imports, components, owner_space_id=CONSUMER)
    unowned = create_symbol_edges(imports, components)

    assert {e.from_id.split("::", 1)[0] for e in shard.edges} == {CONSUMER}
    assert [e.match.qualified_name for e in shard.edges if e.pending] == ["java.util.List"]
    # An unowned in-memory resolution keeps every space's pending edges.
    assert len(unowned.edges) == len(shard.edges)


def test_a_shard_holds_both_populations_so_edge_type_alone_names_no_target():
    """One shard, two populations, and ``edge_type`` does not separate them.

    Resolved and pending symbol edges both carry ``IMPORTS``, so a consumer that
    reads ``to_id`` off that filter alone dereferences None as soon as one import
    names nothing in scope. ``pending`` is the discriminator.
    """
    imports, components = _estate(
        (PROVIDER, "src/main/java/com/acme/util/Response.java", PROVIDER_SOURCE),
        (CONSUMER, "src/main/java/order/service/OrderService.java", CONSUMER_SOURCE),
    )

    shard = create_symbol_edges(imports, components, owner_space_id=CONSUMER)

    by_type = [e for e in shard.edges if e.edge_type == SYMBOL_EDGE_TYPE]
    resolved = [e for e in by_type if not e.pending]
    pending = [e for e in by_type if e.pending]
    assert resolved and pending, "the mix is the point: one population is missing"
    assert len(resolved) + len(pending) == len(by_type)

    assert [e.to_id for e in resolved] == [f"{PROVIDER}::com.acme.util.Response"]
    assert {e.to_id for e in resolved} <= {c.id for c in components}
    # A pending edge names the contract it waits for and nothing to point at.
    assert [e.to_id for e in pending] == [None]
    assert [e.match for e in pending] == [
        SymbolMatch(package="java.util", qualified_name="java.util.List")
    ]


def test_two_spaces_declaring_one_name_is_recorded_not_silently_picked():
    """A duplicated class is a real ambiguity: score it down and keep the alternatives."""
    imports, components = _estate(
        (PROVIDER, "src/main/java/com/acme/util/Response.java", PROVIDER_SOURCE),
        (OTHER, "src/main/java/com/acme/util/Response.java", PROVIDER_SOURCE),
        (CONSUMER, "src/main/java/order/service/OrderService.java", CONSUMER_SOURCE),
    )

    result = SymbolLinker(imports, components).link_imports_to_symbols()

    assert len(result.matched_edges) == 1
    assert len(result.ambiguous_imports) == 1
    edge = result.matched_edges[0]
    assert edge.confidence == 0.7
    # Total order over (space_id, component_id), so the choice is reproducible.
    assert edge.to_id == f"{OTHER}::com.acme.util.Response"
    assert "ambiguous" in edge.evidence


# --- extraction and round-trip --------------------------------------------

def test_a_static_import_names_a_member_and_a_wildcard_names_nothing():
    """What the language tier hands the resolver, for each import form Java has."""
    _, edges = _extract(CONSUMER, "src/main/java/order/service/OrderService.java", b"""
package order.service;

import com.acme.util.Response;
import static com.acme.util.StringUtils.trim;
import com.acme.entity.*;

public class OrderService {}
""")

    assert [e.to_name for e in edges if e.edge_type == SYMBOL_EDGE_TYPE] == [
        "com.acme.util.Response",
        "com.acme.util.StringUtils.trim",
    ]


def test_an_import_is_attributed_to_the_declaration_that_needs_it():
    """The edge's source is a component, because a file is not a graph node."""
    components, edges = _extract(CONSUMER, "src/main/java/order/service/OrderService.java", CONSUMER_SOURCE
    )

    imports = [e for e in edges if e.edge_type == SYMBOL_EDGE_TYPE]
    owner = next(c for c in components if c.type == "class")
    assert {e.from_id for e in imports} == {owner.id}
    assert owner.id in {c.id for c in components}


def test_a_file_declaring_nothing_yields_no_import_edge():
    """A ``package-info`` has imports and no declaration to hang them on."""
    _, edges = _extract(CONSUMER, "src/main/java/order/service/package-info.java", b"""
package order.service;

import com.acme.util.Response;
""")

    assert [e for e in edges if e.edge_type == SYMBOL_EDGE_TYPE] == []


def test_a_persisted_symbol_edge_is_the_re_link_input():
    """A reconcile re-resolves from its own shard, so the round-trip must be exact.

    Same property the HTTP half has: the match template names the contract, so the
    edge alone is enough to retry with - no side lookup and no re-parse.
    """
    imports, components = _estate(
        (PROVIDER, "src/main/java/com/acme/util/Response.java", PROVIDER_SOURCE),
        (CONSUMER, "src/main/java/order/service/OrderService.java", CONSUMER_SOURCE),
    )
    shard = create_symbol_edges(imports, components, owner_space_id=CONSUMER)

    recovered = [SymbolImport.from_edge(CONSUMER, e) for e in shard.edges]
    relinked = create_symbol_edges(recovered, components, owner_space_id=CONSUMER)

    assert shard.space_id == CONSUMER
    assert [e.to_id for e in relinked.edges] == [e.to_id for e in shard.edges]
    assert [e.match for e in relinked.edges] == [e.match for e in shard.edges]


def test_from_edge_ignores_an_edge_of_another_mechanism():
    """An HTTP edge in the same shard is not an import; the discriminator says so."""
    from lorekeeper.models.schema import CrossRepoEdge, HttpMatch

    http = CrossRepoEdge(from_id=f"{CONSUMER}::order.service.OrderService",
        to_id=f"{PROVIDER}::route:GET:/api/x",
        edge_type="CALLS_REMOTE",
        match=HttpMatch(service="lib-common", method="GET", path="/api/x"),
        confidence=1.0,
    )

    assert SymbolImport.from_edge(CONSUMER, http) is None


@pytest.mark.parametrize("qualified_name,expected", [
        ("com.acme.util.Response", "com.acme.util"),
        ("Response", ""),
    ],
)
def test_package_of(qualified_name: str, expected: str):
    """The package half of a symbol name, which is what the match template carries."""
    assert package_of(qualified_name) == expected
