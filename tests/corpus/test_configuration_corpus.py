"""Against the real estate: the configuration layer of train-ticket
and ts-infra, read by the code the ingest runs.

The proving cases are the brief's: ts-order-service's datasource URL names its three
variables with their Spring fallbacks and its password is a name with nothing behind
it; ts-infra's `image_registry` is `codewisdom` from the default and again from the
committed example, and `independent_db` is `true` by default with `true` / `false`
as the `all` / `quickstart` alternatives. And across every space, no credential is
stored - the one the brief names, and every value written on a denied row's own line.
Skips without ``LOREKEEPER_CORPUS_DIR`` like the rest of this directory.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.corpus.seams import KNOWN_CORPUS_CREDENTIALS, denied_source_values, stored_values
from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.models.schema import SpaceConfiguration

from .corpora import Corpus

pytestmark = [pytest.mark.corpus]


@pytest.fixture(scope="module")
def configurations(
    train_ticket: Corpus, train_ticket_spaces: dict[str, Path]
) -> dict[str, SpaceConfiguration]:
    return {
        space_id: read_configuration(
            path, list(train_ticket.exclude), space_id=space_id, commit_sha="pinned"
        )
        for space_id, path in train_ticket_spaces.items()
    }


def test_the_order_service_datasource_names_its_variables(configurations):
    rows = {r.key: r for r in configurations["ts-order-service@master"].rows}
    url = rows["spring.datasource.url"]
    assert url.placeholders == ["ORDER_MYSQL_HOST", "ORDER_MYSQL_PORT", "ORDER_MYSQL_DATABASE"]
    assert url.fallbacks == {
        "ORDER_MYSQL_HOST": "10.176.122.1",
        "ORDER_MYSQL_PORT": "3306",
        "ORDER_MYSQL_DATABASE": "ts",
    }
    password = rows["spring.datasource.password"]
    assert password.denied and password.placeholders == ["ORDER_MYSQL_PASSWORD"]
    assert password.raw is None and password.literal is None and password.fallbacks == {}


def test_the_infra_member_reads_terraforms_layer(configurations):
    rows = configurations["ts-infra@main"].rows
    registry = sorted(
        (r.file, r.precedence, r.profile, r.literal) for r in rows if r.key == "var.image_registry"
    )
    assert registry == [
        ("terraform.tfvars.example", 2, "example", "codewisdom"),
        ("variables.tf", 0, None, "codewisdom"),
    ]
    independent = sorted(
        (r.precedence, r.profile or "", r.literal, r.file)
        for r in rows
        if r.key == "var.independent_db" and r.profile != "example"
    )
    assert independent == [
        (0, "", "true", "variables.tf"),
        (5, "all", "true", "all.tfvars"),
        (5, "quickstart", "false", "quickstart.tfvars"),
    ]


def test_no_space_stores_a_credential(configurations, train_ticket_spaces):
    for space_id, cfg in configurations.items():
        serialized = cfg.model_dump_json()
        for known in KNOWN_CORPUS_CREDENTIALS:
            assert known not in serialized, space_id
        withheld = set(denied_source_values(train_ticket_spaces[space_id], cfg))
        assert not withheld & set(stored_values(cfg)), space_id


def test_a_secret_is_present_only_as_a_name(configurations):
    cfg = configurations["ts-order-service@master"]
    mentions = [r for r in cfg.rows if "ORDER_MYSQL_PASSWORD" in (r.key + "".join(r.placeholders))]
    assert mentions and all(r.denied for r in mentions)
    assert all("ORDER_MYSQL_PASSWORD" not in (r.raw or "") for r in cfg.rows)
