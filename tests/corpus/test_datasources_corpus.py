"""Against the real estate: every train-ticket service with a
datasource declares a MySQL ``DatabaseUse`` naming its ``*_MYSQL_HOST`` variable - no
resolved host, no credential.

Built by the production builder over every space (``collect_databases``, shared with
``probe_datasources``), so the test and the baseline assert on one population. Skips
without ``LOREKEEPER_CORPUS_DIR`` like the rest of this directory.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.corpus.seams import (KNOWN_CORPUS_CREDENTIALS,
    collect_databases,
    principal_values,
)
from lorekeeper.ingestion.configuration import read_configuration
from lorekeeper.models.schema import DatabaseUse

from .corpora import Corpus

pytestmark = [pytest.mark.corpus]

#: Measured 2026-10-09: 25 Spring services carry a `spring.datasource.url` row.
SPRING_DATASOURCE_SPACES = 25


@pytest.fixture(scope="module")
def databases(
    train_ticket: Corpus, train_ticket_root: Path, train_ticket_spaces: dict[str, Path]
) -> dict[str, list[DatabaseUse]]:
    return collect_databases(train_ticket, train_ticket_root)


@pytest.fixture(scope="module")
def spring_url_spaces(train_ticket: Corpus, train_ticket_spaces: dict[str, Path]) -> dict[str, str]:
    """``{space_id: the variable prefix}`` for each space with a `spring.datasource.url`."""
    out: dict[str, str] = {}
    for space_id, path in train_ticket_spaces.items():
        cfg = read_configuration(
            path, list(train_ticket.exclude), space_id=space_id, commit_sha="pinned"
        )
        for row in cfg.rows:
            if row.key == "spring.datasource.url":
                host = next(n for n in row.placeholders if n.endswith("_MYSQL_HOST"))
                out[space_id] = host.removesuffix("_MYSQL_HOST")
    return out


def test_every_spring_datasource_declares_one_mysql_use_naming_its_variables(
    databases, spring_url_spaces
):
    assert len(spring_url_spaces) == SPRING_DATASOURCE_SPACES
    for space_id, svc in spring_url_spaces.items():
        config_uses = [u for u in databases[space_id] if u.source == "config"]
        assert len(config_uses) == 1, space_id
        use = config_uses[0]
        assert (use.engine, use.host, use.port, use.database) == ("mysql", None, None, None)
        assert (use.host_var, use.port_var, use.database_var) == (
            f"{svc}_MYSQL_HOST",
            f"{svc}_MYSQL_PORT",
            f"{svc}_MYSQL_DATABASE",
        ), space_id
        assert use.evidence.endswith(" spring.datasource.url")


def test_the_order_service_declaration_as_produced(databases):
    assert databases["ts-order-service@master"] == [
        DatabaseUse(
            engine="mysql",
            host=None,
            host_var="ORDER_MYSQL_HOST",
            port=None,
            port_var="ORDER_MYSQL_PORT",
            database=None,
            database_var="ORDER_MYSQL_DATABASE",
            source="config",
            evidence="src/main/resources/application.yml:13 spring.datasource.url",
        )
    ]


def test_the_one_code_declaration_is_the_voucher_services_driver(databases):
    code = {
        space_id: [u for u in uses if u.source == "code"] for space_id, uses in databases.items()
    }
    assert {space_id: len(uses) for space_id, uses in code.items() if uses} == {
        "ts-voucher-service@master": 1
    }
    [use] = code["ts-voucher-service@master"]
    assert (use.engine, use.host, use.host_var, use.database) == ("mysql", None, None, None)


def test_no_declaration_carries_an_ip_a_username_or_a_credential(
    train_ticket: Corpus, train_ticket_spaces: dict[str, Path], databases
):
    for space_id, uses in databases.items():
        cfg = read_configuration(
            train_ticket_spaces[space_id],
            list(train_ticket.exclude),
            space_id=space_id,
            commit_sha="pinned",
        )
        principals = principal_values(cfg)
        for use in uses:
            dump = use.model_dump_json()
            assert re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", dump) is None, space_id
            assert not any(known in dump for known in KNOWN_CORPUS_CREDENTIALS), space_id
            values = {
                use.host,
                use.host_var,
                use.port,
                use.port_var,
                use.database,
                use.database_var,
            }
            assert not principals & values, space_id
    # The check above is only as good as the usernames it knows: the corpus writes
    # `${<SVC>_MYSQL_USER:root}` beside every URL.
    assert "root" in principal_values(
        read_configuration(
            train_ticket_spaces["ts-order-service@master"],
            list(train_ticket.exclude),
            space_id="o",
            commit_sha="pinned",
        )
    )
