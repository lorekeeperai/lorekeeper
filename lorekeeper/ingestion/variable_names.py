"""The variable names a component uses, folded onto it for search.

Search reads components and nothing else: one knowledge-base read per space in
scope, no second object. The names a contract carries live elsewhere - an infra
workload's in ``env_contracts.json`` (U4), a code component's in the hole its
client call's URL is built from (U1) - so ``search_code("ORDER_MYSQL_HOST")`` found
neither end of the wire. The builder therefore writes the names onto
``Component.variables`` at ingest, and the query path reads the field it already
holds.

Names only. A row's literal, an opaque row's expression and a denied row's value
never reach the field; a denied row's *name* does, because a name is not a secret
and is exactly what an operator searches for.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.ingestion.languages.terraform import TERRAFORM_LANGUAGE
from lorekeeper.models.schema import Component, SpaceEnvContracts


def configuration_variable(call: ClientCall) -> str | None:
    """The configuration variable a client call's host hole names, or None.

    Only the template (``${ORDER_SERVICE_URL}``) and shell (``$PRICE_HOST``) forms:
    those are a configuration or environment reference written into the source. The
    braced ``{url}`` is the AST resolver's own rendering of a binding it could not
    follow - on this corpus a method parameter - and ``{expr}`` names nothing; folding
    either would put a guess on the component, so neither is a variable here. A host
    the hole only partly fills names no variable either (U1's ``hole_variable``).
    """
    match = call.to_match()
    if match.placeholder is None or match.placeholder.startswith("{"):
        return None
    return match.variable


def contract_names(contracts: SpaceEnvContracts | None) -> dict[str, set[str]]:
    """Every concrete variable name each workload's rows name, by workload id.

    A row with no concrete name (an ``env_from`` source, an ``opaque`` row, a
    pattern with an unevaluated ``*``) contributes nothing: a pattern is not a name.
    """
    names: dict[str, set[str]] = defaultdict(set)
    for row in contracts.rows if contracts is not None else []:
        if row.variable:
            names[row.workload_id].add(row.variable)
    return names


def call_names(client_calls: Iterable[ClientCall]) -> dict[str, set[str]]:
    """The configuration variable each calling component's client calls name."""
    names: dict[str, set[str]] = defaultdict(set)
    for call in client_calls:
        variable = configuration_variable(call)
        if variable and call.caller_component_id:
            names[call.caller_component_id].add(variable)
    return names


def fold_variables(
    components: list[Component],
    contracts: SpaceEnvContracts | None,
    client_calls: Iterable[ClientCall],
) -> int:
    """Write ``Component.variables`` across ``components``; returns how many carry it.

    Copy-on-write: a component whose field changes is *replaced* in the list by a
    copy, never mutated. An incremental build retains the stored knowledge base's
    component objects, and that stored KB is the embedding-diff base - writing onto
    the shared object would give the prior text the new line too, and the component
    would never be re-embedded.

    Two rules, because the two sides are rebuilt differently:

    * a Terraform component's names are recomputed in full - the contracts are
      re-resolved over every ``.tf`` file of the checkout on every pass, so the rows
      are the whole truth and a name they no longer carry goes;
    * a code component's names are written when this run's calls name one, and
      otherwise left as they are - an incremental run holds only the touched files'
      calls, and a component of an untouched file is carried with the field its
      unchanged calls gave it, while a re-extracted one starts without it.
    """
    infra = contract_names(contracts)
    code = call_names(client_calls)
    carrying = 0
    for index, component in enumerate(components):
        if component.language == TERRAFORM_LANGUAGE:
            found = infra.get(component.id, set()) | code.get(component.id, set())
            wanted = sorted(found) or None
        elif component.id in code:
            wanted = sorted(code[component.id])
        else:
            wanted = component.variables
        if wanted != component.variables:
            components[index] = component.model_copy(update={"variables": wanted})
        if wanted:
            carrying += 1
    return carrying
