"""The proof that a U1 placeholder seam resolves through a provider.

`resolve_placeholder_match` is pure and not yet called by the linker - U12 wires
it. What it must never do is invent an identity: an unnamed hole, an unresolved
variable, a secret name, an address or a value that does not name a host all
come back as None, never as a guess.
"""

from __future__ import annotations

import pytest

from lorekeeper.cross_repo.client_detector import ClientCall
from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.models.schema import ConfigRow, HttpMatch, SpaceConfiguration
from lorekeeper.seams.join import resolve_placeholder_host
from lorekeeper.seams.providers import ValueResolver
from lorekeeper.seams.resolve import resolve_placeholder_match


def _resolver(**values: str) -> ValueResolver:
    return ValueResolver(LorekeeperConfig(seams={"values": values,
        "secret_names": {"allow": ["ORDER_MYSQL_PASSWORD"]},
    }).seams)


def _match(url: str, method: str = "POST") -> HttpMatch:
    """The match exactly as U1 persists it for this call site."""
    return ClientCall(space_id="s@main", caller_qualified_name="C.f", method=method,
        url_pattern=url, file_path="", line=0, client_type="resttemplate",
    ).to_match()


def test_the_done_when_case_resolves_through_toml_with_its_provenance():
    match = _match("http://${ORDER_SERVICE_URL}/api/v1/orders")
    assert (match.service, match.variable) == (None, "ORDER_SERVICE_URL")  # U1's seam

    result = resolve_placeholder_match(match,
        _resolver(ORDER_SERVICE_URL="http://ts-order-service:12031"),
    )

    assert result is not None
    resolved, resolution = result
    assert resolved == HttpMatch(service="ts-order-service", method="POST", path="/api/v1/orders")
    assert resolved.placeholder is None
    assert (resolution.source, resolution.provider) == ("provider:toml", "toml")
    assert resolution.evidence.startswith("[seams.values] ORDER_SERVICE_URL (lorekeeper.toml")
    assert match.service is None  # the input is not mutated


def test_a_bare_hostname_value_fills_the_host_position():
    match = _match("http://${ORDER_HOST}:8080/api/v1/orders/{id}", method="GET")

    result = resolve_placeholder_match(match, _resolver(ORDER_HOST="ts-order-service"))

    assert result is not None
    assert result[0] == HttpMatch(service="ts-order-service", method="GET",
        path="/api/v1/orders/{id}")


def test_a_leading_hole_takes_the_value_as_the_base_url():
    """`{url}/api/x` is how the AST pass writes a base it could not follow."""
    match = _match("{url}/api/v1/contactservice/preserve")
    assert match.path.startswith("{url}")

    result = resolve_placeholder_match(match, _resolver(url="http://ts-contacts-service:12347"))

    assert result is not None
    assert result[0] == HttpMatch(service="ts-contacts-service", method="POST",
        path="/api/v1/contactservice/preserve")


def test_a_base_url_with_a_path_prefix_keeps_it_for_a_leading_hole():
    result = resolve_placeholder_match(_match("${GATEWAY}/orders"),
        _resolver(GATEWAY="https://api.trainticket.example/v1"),
    )

    assert result is not None
    assert (result[0].service, result[0].path) == ("api.trainticket.example", "/v1/orders")


def test_a_dotted_spring_name_resolves_case_insensitively():
    result = resolve_placeholder_match(_match("http://${order.service.url}/api/v1/orders"),
        _resolver(ORDER_SERVICE_URL="ts-order-service"),
    )
    # Case-insensitive, not separator-insensitive: `.` and `_` are different names.
    assert result is None

    result = resolve_placeholder_match(_match("http://${order.service.url}/api/v1/orders"),
        _resolver(**{"ORDER.SERVICE.URL": "ts-order-service"}),
    )
    assert result is not None and result[0].service == "ts-order-service"


@pytest.mark.parametrize("url", ["http://${UNSET}/api/x",  # nothing configured for it
    "{expr}",                                              # anonymous: names no variable
    "http://ts-{name}-service/api/x",                      # a partial hole: not the value
    "http://ts-order-service/api/x",                       # literal: nothing to resolve
    "/api/x",                                              # relative: no host at all
])
def test_what_has_no_resolvable_variable_comes_back_none(url):
    assert resolve_placeholder_match(_match(url), _resolver(name="order", expr="x")) is None


@pytest.mark.parametrize("value", ["10.176.122.1",       # an address names a machine
    "http://10.176.122.1:8080",
    "localhost",
    "http://localhost:8080",
    "${OTHER_HOST}",                                       # still a hole
    "ftp://files.example",                                 # not an HTTP host
    "",
])
def test_a_value_that_names_no_service_identity_comes_back_none(value):
    match = _match("http://${ORDER_SERVICE_URL}/api/v1/orders")

    assert resolve_placeholder_match(match, _resolver(ORDER_SERVICE_URL=value)) is None


def test_a_url_with_a_path_in_the_host_position_is_not_guessed_at():
    """`http://${X}/api` with X = `http://gw/base` has no single reading; none is picked."""
    match = _match("http://${ORDER_SERVICE_URL}/api/v1/orders")

    assert resolve_placeholder_match(match,
        _resolver(ORDER_SERVICE_URL="http://gateway/base"),
    ) is None


def test_a_cited_secret_name_resolves_no_host():
    match = _match("http://${ORDER_MYSQL_PASSWORD}/x")

    assert resolve_placeholder_match(match, _resolver()) is None


# --- the resolver chain (spec section 8.0) ---------------------------------------------


def _configuration(**values: str) -> SpaceConfiguration:
    """The caller's configuration: one base row per key, each on its own line."""
    return SpaceConfiguration(space_id="s@main", commit_sha="a", rows=[
        ConfigRow(key=key, raw=value, literal=value, file="config/default.json",
            line=35 + offset, format="json",
        )
        for offset, (key, value) in enumerate(values.items())
    ])


def test_localhost_literal_falls_through_to_providers() -> None:
    match = _match("http://${ORDER_URL}/api")
    cfg = _configuration(ORDER_URL="http://localhost:3001")
    res = resolve_placeholder_host(match, configuration=cfg, infra=[],
        resolver=_resolver(ORDER_URL="http://ts-order-service:12031"),
    )
    assert res is not None and res.match is not None
    assert res.match.service == "ts-order-service" and res.rung == "provider:toml"
    assert "names no service" in res.evidence
    assert "config/default.json:35 ORDER_URL = http://localhost:3001 names no service" in res.evidence
    assert res.tried[:2] == ("config", "infra (no provisioning sibling)")


def test_literal_naming_a_service_still_ends_the_chain() -> None:
    match = _match("http://${ORDER_URL}/api")
    cfg = _configuration(ORDER_URL="http://ts-order-service:12031")
    res = resolve_placeholder_host(match, configuration=cfg, infra=[],
        resolver=_resolver(ORDER_URL="http://ts-other-service:1"), aliases={"ORDER_URL": "x-svc"},
    )
    assert res is not None and res.match is not None
    assert res.match.service == "ts-order-service" and res.rung == "config"
    assert res.confidence_cap is None
    assert not any(step.startswith("provider:") for step in res.tried)
    assert "alias" not in res.tried and "name-heuristic" not in res.tried


def test_tie_between_literals_falls_through() -> None:
    match = _match("http://${ORDER_URL}/api")
    cfg = SpaceConfiguration(space_id="s@main", commit_sha="a", rows=[
        ConfigRow(key="ORDER_URL", literal="http://ts-a-service", file=".env", line=1,
            format="dotenv"),
        ConfigRow(key="env.ORDER_URL", literal="http://ts-b-service", file="Dockerfile", line=4,
            format="dockerfile"),
    ])
    res = resolve_placeholder_host(match, configuration=cfg, infra=[],
        resolver=_resolver(ORDER_URL="http://ts-order-service:12031"),
    )
    assert res is not None and res.match is not None
    assert res.match.service == "ts-order-service" and res.rung == "provider:toml"
    assert "tie between literals for ORDER_URL" in res.evidence
    assert "ts-a-service" in res.evidence and "ts-b-service" in res.evidence


def test_unresolved_tried_lists_every_rung() -> None:
    match = _match("http://${ORDER_URL}/api")
    res = resolve_placeholder_host(match, configuration=_configuration(ORDER_URL="http://localhost:3001"),
        infra=[], resolver=_resolver(), aliases={},
    )
    assert res is not None and res.match is None and res.rung == "unresolved"
    assert res.tried == (
        "config", "infra (no provisioning sibling)", "alias", "provider:toml", "name-heuristic",
    )
    assert "names no service" in res.evidence
    assert ("tried: config, infra (no provisioning sibling), alias, provider:toml, "
        "name-heuristic") in res.evidence


def test_an_absent_alias_table_is_not_tried() -> None:
    res = resolve_placeholder_host(_match("http://${ORDER_URL}/api"), configuration=None,
        infra=[], resolver=_resolver(),
    )
    assert res is not None and "alias" not in res.tried
    assert res.tried[-1] == "name-heuristic"


def test_an_alias_names_the_service_with_its_source() -> None:
    res = resolve_placeholder_host(_match("http://${ORDER_URL}/api"),
        configuration=_configuration(ORDER_URL="http://localhost:3001"), infra=[],
        resolver=_resolver(ORDER_URL="http://ts-other-service:1"),
        aliases={"ORDER_URL": "order-service"}, alias_source="lorekeeper.toml [seams.aliases]",
    )
    assert res is not None and res.match is not None
    assert res.match.service == "order-service" and res.rung == "alias"
    assert res.evidence.startswith(
        "inferred: alias ORDER_URL = order-service (lorekeeper.toml [seams.aliases])"
    )
    assert res.tried == ("config", "infra (no provisioning sibling)", "alias")


def test_an_alias_matches_the_variable_case_insensitively() -> None:
    res = resolve_placeholder_host(_match("http://${ORDER_URL}/api"), configuration=None,
        infra=[], resolver=_resolver(), aliases={"order_url": "order-service"},
    )
    assert res is not None and res.match is not None and res.rung == "alias"


def test_an_alias_loses_to_a_literal_naming_a_service() -> None:
    res = resolve_placeholder_host(_match("http://${ORDER_URL}/api"),
        configuration=_configuration(ORDER_URL="http://ts-order-service:12031"), infra=[],
        resolver=_resolver(), aliases={"ORDER_URL": "order-service"}, alias_source="table",
    )
    assert res is not None and res.match is not None
    assert res.match.service == "ts-order-service" and res.rung == "config"
    assert "alias" not in res.evidence


def test_a_localhost_literal_beside_a_service_naming_one_is_not_a_tie() -> None:
    match = _match("http://${ORDER_URL}/api")
    cfg = SpaceConfiguration(space_id="s@main", commit_sha="a", rows=[
        ConfigRow(key="ORDER_URL", literal="http://localhost:3001", file="config/default.json",
            line=35, format="json"),
        ConfigRow(key="env.ORDER_URL", literal="http://ts-order-service:12031",
            file="Dockerfile", line=4, format="dockerfile"),
    ])
    res = resolve_placeholder_host(match, configuration=cfg, infra=[],
        resolver=_resolver(ORDER_URL="http://ts-wrong-service:1"),
    )
    assert res is not None and res.match is not None
    assert res.match.service == "ts-order-service" and res.rung == "config"
    assert not any(step.startswith("provider:") for step in res.tried)
    assert "config/default.json:35 ORDER_URL = http://localhost:3001 names no service" in res.evidence
    assert "tie" not in res.evidence


def test_a_localhost_config_literal_beside_an_infra_service_literal_wins_as_infra() -> None:
    from lorekeeper.models.schema import EnvContract, SpaceEnvContracts
    from lorekeeper.seams.join import InfraEnvironment

    workload = "infra@main::kubernetes_deployment.travel"
    contract = EnvContract(workload_id=workload, variable="ORDER_URL", kind="env",
        literal="http://ts-order-service:12031", file="main.tf", line=7,
    )
    infra = [InfraEnvironment(space_id="infra@main", workload_ids=frozenset({workload}),
        contracts=SpaceEnvContracts(space_id="infra@main", commit_sha="b", rows=[contract]),
    )]
    res = resolve_placeholder_host(_match("http://${ORDER_URL}/api"),
        configuration=_configuration(ORDER_URL="http://localhost:3001"), infra=infra,
        resolver=_resolver(ORDER_URL="http://ts-wrong-service:1"),
    )
    assert res is not None and res.match is not None
    assert res.match.service == "ts-order-service" and res.rung == "infra"
    assert res.tried == ("config", "infra")
    assert "names no service" in res.evidence


def test_a_service_naming_tie_never_reaches_the_name_heuristic() -> None:
    cfg = SpaceConfiguration(space_id="s@main", commit_sha="a", rows=[
        ConfigRow(key="ORDER_URL", literal="http://ts-a-service", file=".env", line=1,
            format="dotenv"),
        ConfigRow(key="env.ORDER_URL", literal="http://ts-b-service", file="Dockerfile", line=4,
            format="dockerfile"),
    ])
    res = resolve_placeholder_host(_match("http://${ORDER_URL}/api"), configuration=cfg,
        infra=[], resolver=_resolver(), aliases={},
    )
    assert res is not None and res.match is None and res.rung == "unresolved"
    assert res.tried == ("config", "infra (no provisioning sibling)", "alias", "provider:toml")
    assert res.evidence.startswith(
        "unresolved: POST http://${ORDER_URL}/api - tie between literals for ORDER_URL"
    )
    assert "name-heuristic skipped: tie between repository literals" in res.evidence
    assert "no literal identity" not in res.evidence


def test_alias_keys_that_fold_to_one_name_are_a_tie_not_picked() -> None:
    res = resolve_placeholder_host(_match("http://${ORDER_URL}/api"), configuration=None,
        infra=[], resolver=_resolver(), aliases={"ORDER_url": "a-service", "order_url": "b-service"},
    )
    assert res is not None and res.match is None
    assert "alias: ambiguous keys ORDER_url, order_url" in res.evidence
    assert res.tried[-2:] == ("provider:toml", "name-heuristic")


# --- the name-heuristic rung (spec section 8.1) ---------------------------------------


def test_rung_caps_confidence_and_names_rule() -> None:
    res = resolve_placeholder_host(_match("http://${ORDER_SERVICE_URL}/api/v1/orders"),
        configuration=_configuration(ORDER_SERVICE_URL="http://localhost:3001"), infra=[],
        resolver=_resolver(), aliases={}, service_names=["order-service", "payment"],
    )
    assert res is not None and res.match is not None
    assert res.match == HttpMatch(service="order-service", method="POST", path="/api/v1/orders")
    assert res.rung == "name-heuristic" and res.confidence_cap == 0.5
    assert res.evidence.startswith(
        "name-heuristic: ORDER_SERVICE_URL names order-service by key name (suffix _URL)"
    )
    # what the chain skipped on the way is still said
    assert "ORDER_SERVICE_URL = http://localhost:3001 names no service" in res.evidence
    assert res.tried == (
        "config", "infra (no provisioning sibling)", "alias", "provider:toml", "name-heuristic",
    )


def test_rung_is_last_and_never_overrides_a_provider() -> None:
    res = resolve_placeholder_host(_match("http://${ORDER_SERVICE_URL}/api"), configuration=None,
        infra=[], resolver=_resolver(ORDER_SERVICE_URL="http://ts-order-service:12031"),
        service_names=["order-service"],
    )
    assert res is not None and res.match is not None
    assert res.match.service == "ts-order-service" and res.rung == "provider:toml"
    assert res.confidence_cap is None
    assert "name-heuristic" not in res.tried and "name-heuristic" not in res.evidence


def test_rung_never_overrides_an_alias_or_a_literal() -> None:
    by_alias = resolve_placeholder_host(_match("http://${ORDER_URL}/api"), configuration=None,
        infra=[], resolver=_resolver(), aliases={"ORDER_URL": "billing"},
        service_names=["order"],
    )
    by_literal = resolve_placeholder_host(_match("http://${ORDER_URL}/api"),
        configuration=_configuration(ORDER_URL="http://billing:80"), infra=[],
        resolver=_resolver(), service_names=["order"],
    )
    for res in (by_alias, by_literal):
        assert res is not None and res.match is not None and res.match.service == "billing"
        assert res.rung != "name-heuristic" and "name-heuristic" not in res.tried


def test_a_name_heuristic_tie_is_noted_and_left_unresolved() -> None:
    res = resolve_placeholder_host(_match("http://${API_GATEWAY_URL}/api"), configuration=None,
        infra=[], resolver=_resolver(), service_names=["api", "api-gateway", "apigateway"],
    )
    assert res is not None and res.match is None and res.rung == "unresolved"
    assert res.confidence_cap is None
    assert res.tried[-1] == "name-heuristic"
    assert "name-heuristic: API_GATEWAY_URL ties between api-gateway, apigateway" in res.evidence


def test_no_matching_service_leaves_the_seam_unresolved_with_no_heuristic_note() -> None:
    res = resolve_placeholder_host(_match("http://${SWITCH_ENDPOINT}/api"), configuration=None,
        infra=[], resolver=_resolver(), service_names=["central-ledger"],
    )
    assert res is not None and res.match is None and res.rung == "unresolved"
    assert res.tried[-1] == "name-heuristic"
    assert "name-heuristic:" not in res.evidence


def test_no_service_names_means_the_rung_finds_nothing() -> None:
    res = resolve_placeholder_host(_match("http://${ORDER_URL}/api"), configuration=None,
        infra=[], resolver=_resolver(),
    )
    assert res is not None and res.match is None and res.tried[-1] == "name-heuristic"


def test_a_service_naming_tie_skips_the_heuristic_even_when_a_candidate_matches() -> None:
    cfg = SpaceConfiguration(space_id="s@main", commit_sha="a", rows=[
        ConfigRow(key="ORDER_URL", literal="http://ts-a-service", file=".env", line=1,
            format="dotenv"),
        ConfigRow(key="env.ORDER_URL", literal="http://ts-b-service", file="Dockerfile", line=4,
            format="dockerfile"),
    ])
    res = resolve_placeholder_host(_match("http://${ORDER_URL}/api"), configuration=cfg,
        infra=[], resolver=_resolver(), service_names=["order"],
    )
    assert res is not None and res.match is None and res.rung == "unresolved"
    assert "name-heuristic" not in res.tried
    assert "name-heuristic skipped: tie between repository literals" in res.evidence
    assert "names order by key name" not in res.evidence


def test_an_alias_value_carrying_a_credential_is_refused_and_withheld() -> None:
    # A hand-edited link_config.json is a plain model: the resolver re-checks the value.
    res = resolve_placeholder_host(_match("http://${ORDER_URL}/api"), configuration=None,
        infra=[], resolver=_resolver(),
        aliases={"ORDER_URL": "http://admin:hunter2@order-service:8080"}, alias_source="table",
    )
    assert res is not None and res.rung != "alias"
    assert "alias for ORDER_URL refused as credential-bearing (value withheld)" in res.evidence
    assert "hunter2" not in res.evidence and "admin:" not in res.evidence


def test_an_alias_for_a_secret_shaped_variable_is_refused() -> None:
    res = resolve_placeholder_host(_match("http://${DB_PASSWORD}/api"), configuration=None,
        infra=[], resolver=_resolver(), aliases={"DB_PASSWORD": "order-service"},
    )
    assert res is not None and res.rung != "alias"
    assert "alias for DB_PASSWORD refused as credential-bearing (value withheld)" in res.evidence
    assert "order-service" not in res.evidence
