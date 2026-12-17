"""CLI tests for the ``doc-config`` command group.

Four subcommands: show, set-genre, set-alias, accept-proposal.
Each is a read-modify-write of ``hyperspaces/<id>/doc_config.json`` via
storage.read_doc_config / write_doc_config.  Provenance and alias validation
are the load-bearing invariants this suite pins.

The idiom here mirrors test_hyperspace.py exactly: FakeStore substituted for
S3Storage via monkeypatch, CliRunner invokes the CLI, assertions probe the
stored objects and exit codes rather than Rich markup.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest
from click.testing import CliRunner

from lorekeeper import cli as cli_module
from lorekeeper.cli import cli
from lorekeeper.models.schema import (Hyperspace,
    HyperspaceDocConfig,
)


# ---------------------------------------------------------------------------
# Minimal FakeStore: only the methods the doc-config commands touch.
# Deliberately NOT inheriting test_hyperspace.FakeStore — that class has
# no write_doc_config / read_alias_proposals and the import would couple
# the two test files' internals.
# ---------------------------------------------------------------------------


class FakeStore:
    """In-memory double for the methods the doc-config group calls.

    Keyed by the same path templates as S3Storage so the commands exercise the
    real key derivation without touching AWS.
    """

    def __init__(self) -> None:
        self.objects: Dict[str, Any] = {}

    # --- hyperspace (the commands check existence before acting) ---
    def read_hyperspace(self, hyperspace_id: str) -> Optional[Hyperspace]:
        raw = self.objects.get(f"hyperspaces/{hyperspace_id}.json")
        return raw if isinstance(raw, Hyperspace) else None

    def write_hyperspace(self, hyperspace: Hyperspace) -> str:
        key = f"hyperspaces/{hyperspace.id}.json"
        self.objects[key] = hyperspace
        return key

    # --- doc config ---
    def write_doc_config(self, config: HyperspaceDocConfig) -> str:
        key = f"hyperspaces/{config.hyperspace_id}/doc_config.json"
        self.objects[key] = config
        return key

    def read_doc_config(self, hyperspace_id: str) -> Optional[HyperspaceDocConfig]:
        return self.objects.get(f"hyperspaces/{hyperspace_id}/doc_config.json")

    # --- alias proposals ---
    def write_alias_proposals(self, hyperspace_id: str, proposals: Dict[str, Any]) -> str:
        key = f"hyperspaces/{hyperspace_id}/alias_proposals.json"
        self.objects[key] = proposals
        return key

    def read_alias_proposals(self, hyperspace_id: str) -> Optional[Dict[str, Any]]:
        return self.objects.get(f"hyperspaces/{hyperspace_id}/alias_proposals.json")


@pytest.fixture
def store(monkeypatch) -> FakeStore:
    """FakeStore wired into lorekeeper.cli instead of S3Storage."""
    fake = FakeStore()
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "test-bucket")
    monkeypatch.setattr(cli_module, "S3Storage", lambda **_kwargs: fake)
    return fake


# ---------------------------------------------------------------------------
# Tests — one per subcommand, covering the load-bearing assertions in the brief.
# ---------------------------------------------------------------------------


def test_show_displays_config_and_proposals(store: FakeStore) -> None:
    """``doc-config show`` prints the genre map, aliases with provenance, and proposals."""
    store.write_hyperspace(Hyperspace(id="shop", name="Shop"))
    store.write_doc_config(HyperspaceDocConfig(hyperspace_id="shop",
        genre_map={"How-to Guide": "guide"},
        aliases={"payments-svc": ["payments", "pay"]},
        alias_provenance={"pay": "llm"},
    ))
    # Dict[str, str] is the canonical proposals shape: alias -> proposed service.
    # A list value is wrong and would cause show/accept-proposal to misbehave.
    store.write_alias_proposals("shop", {"checkout": "checkout-service"})

    runner = CliRunner()
    result = runner.invoke(cli, ["doc-config", "show", "shop"])

    assert result.exit_code == 0, result.output
    assert "How-to Guide" in result.output
    assert "guide" in result.output
    assert "payments-svc" in result.output
    assert "payments" in result.output
    # pay is an llm-accepted alias; the provenance label must appear
    assert "llm" in result.output
    # proposals section renders as "alias -> service" on one line
    assert "checkout -> checkout-service" in result.output


def test_set_genre_round_trips_and_refuses_unknown_genre(store: FakeStore) -> None:
    """``set-genre`` persists a valid mapping and refuses an out-of-vocabulary genre."""
    store.write_hyperspace(Hyperspace(id="shop", name="Shop"))

    runner = CliRunner()

    # Valid genre from GENRE_VOCABULARY
    ok = runner.invoke(cli, ["doc-config", "set-genre", "shop", "How-to Guide", "guide"])
    assert ok.exit_code == 0, ok.output

    config = store.read_doc_config("shop")
    assert config is not None
    assert config.genre_map.get("How-to Guide") == "guide"

    # Genre outside GENRE_VOCABULARY must be refused
    bad = runner.invoke(cli, ["doc-config", "set-genre", "shop", "Some Label", "blog-post"])
    assert bad.exit_code != 0
    assert "blog-post" in bad.output or "GENRE_VOCABULARY" in bad.output or "valid" in bad.output


def test_set_alias_round_trips_with_human_provenance(store: FakeStore) -> None:
    """``set-alias`` stores aliases and defaults provenance to human (absent entry = human).

    An absent key in alias_provenance is the canonical representation for a
    human-authored alias (A7): no entry means human, an "llm" entry marks an
    accepted proposal.  This test pins that the command does NOT write a
    "human" key for operator-provided aliases.
    """
    store.write_hyperspace(Hyperspace(id="shop", name="Shop"))

    runner = CliRunner()
    result = runner.invoke(cli, ["doc-config", "set-alias", "shop", "payments-svc", "pay", "payments"])
    assert result.exit_code == 0, result.output

    config = store.read_doc_config("shop")
    assert config is not None
    assert "pay" in config.aliases.get("payments-svc", [])
    assert "payments" in config.aliases.get("payments-svc", [])
    # Absent entry = human; the command must NOT write "human" keys
    assert "pay" not in config.alias_provenance
    assert "payments" not in config.alias_provenance


def test_set_alias_refuses_uppercase_and_space(store: FakeStore) -> None:
    """Alias validation: uppercase token and token with a space are both refused."""
    store.write_hyperspace(Hyperspace(id="shop", name="Shop"))

    runner = CliRunner()

    uppercase = runner.invoke(cli, ["doc-config", "set-alias", "shop", "svc", "Pay"])
    assert uppercase.exit_code != 0
    assert "Pay" in uppercase.output or "invalid" in uppercase.output.lower()

    with_space = runner.invoke(cli, ["doc-config", "set-alias", "shop", "svc", "pay service"])
    assert with_space.exit_code != 0


def test_set_alias_refuses_a_token_another_service_already_claims(store: FakeStore) -> None:
    """One token, one service — the tie the alias map has no way to record.

    ``build_dictionary`` flattens the map to ``aliases[token] = (service,
    provenance)``, so the same token under two services does not surface a tie the
    way a duplicated *declared* name does: it silently resolves to whichever
    service sorted last. The CLI is doc_config.json's only writer, so refusing at
    authoring time is what keeps the map single-valued. Re-adding the token to the
    service that already holds it is not a collision and stays idempotent.
    """
    store.write_hyperspace(Hyperspace(id="shop", name="Shop"))
    store.write_doc_config(HyperspaceDocConfig(hyperspace_id="shop",
        aliases={"payments-svc": ["pay"]},
    ))

    runner = CliRunner()
    clash = runner.invoke(cli, ["doc-config", "set-alias", "shop", "billing-svc", "pay"])
    assert clash.exit_code != 0
    message = " ".join(clash.output.split())
    assert "already mapped" in message and "payments-svc" in message

    # Refused before the write, so the second service gained nothing.
    config = store.read_doc_config("shop")
    assert config is not None
    assert "billing-svc" not in config.aliases
    assert config.aliases["payments-svc"] == ["pay"]

    # Same service: idempotent, not a collision.
    again = runner.invoke(cli, ["doc-config", "set-alias", "shop", "payments-svc", "pay"])
    assert again.exit_code == 0, again.output
    assert store.read_doc_config("shop").aliases["payments-svc"] == ["pay"]


def test_accept_proposal_refuses_a_token_another_service_already_claims(
    store: FakeStore,
) -> None:
    """The same refusal on the other authoring path: an accepted proposal lands in
    the very same map, so a proposal naming a claimed token would collapse it too."""
    store.write_hyperspace(Hyperspace(id="shop", name="Shop"))
    store.write_doc_config(HyperspaceDocConfig(hyperspace_id="shop",
        aliases={"payments-svc": ["pay"]},
    ))
    store.write_alias_proposals("shop", {"pay": "billing-svc"})

    runner = CliRunner()
    result = runner.invoke(cli, ["doc-config", "accept-proposal", "shop", "pay", "billing-svc"])
    assert result.exit_code != 0
    message = " ".join(result.output.split())
    assert "already mapped" in message and "payments-svc" in message

    # Nothing was written on either side: no second claim, no provenance stamp,
    # and the proposal is still pending for an operator to re-target.
    config = store.read_doc_config("shop")
    assert config is not None
    assert "billing-svc" not in config.aliases
    assert "pay" not in config.alias_provenance
    assert store.read_alias_proposals("shop") == {"pay": "billing-svc"}


def test_accept_proposal_stamps_llm_and_removes_from_proposals(store: FakeStore) -> None:
    """``accept-proposal`` moves a proposal into aliases with llm provenance.

    The accepted entry must appear in config.aliases[service] with
    alias_provenance[alias] == "llm", and the proposals file must no longer
    contain it.
    """
    store.write_hyperspace(Hyperspace(id="shop", name="Shop"))
    store.write_alias_proposals("shop", {"checkout": "checkout-service",
        "pay": "payments-svc",
    })

    runner = CliRunner()
    result = runner.invoke(cli, ["doc-config", "accept-proposal", "shop", "pay", "payments-svc"])
    assert result.exit_code == 0, result.output

    config = store.read_doc_config("shop")
    assert config is not None
    assert "pay" in config.aliases.get("payments-svc", [])
    assert config.alias_provenance.get("pay") == "llm"

    # The accepted entry must be removed from proposals
    proposals = store.read_alias_proposals("shop")
    assert proposals is None or "pay" not in proposals


def test_accept_proposal_refuses_nonexistent_proposal(store: FakeStore) -> None:
    """``accept-proposal`` exits non-zero when the alias is not in the proposals file."""
    store.write_hyperspace(Hyperspace(id="shop", name="Shop"))
    store.write_alias_proposals("shop", {"checkout": "checkout-service"})

    runner = CliRunner()
    result = runner.invoke(cli, ["doc-config", "accept-proposal", "shop", "ghost", "svc"])
    assert result.exit_code != 0
    assert "ghost" in result.output or "not found" in result.output.lower()


def test_show_missing_hyperspace_exits_nonzero(store: FakeStore) -> None:
    """All doc-config commands refuse a hyperspace that does not exist."""
    runner = CliRunner()
    result = runner.invoke(cli, ["doc-config", "show", "nonexistent"])
    assert result.exit_code != 0
    assert "nonexistent" in result.output
