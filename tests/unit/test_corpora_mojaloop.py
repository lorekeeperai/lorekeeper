"""The Mojaloop estate: 103 member repositories and no root repository.

`tests/corpus/corpora.py` first knew one corpus, a monorepo with a root checkout and one
member beside it. Mojaloop is an organisation, not a repository, so its corpus has no
root (``branch`` and ``pinned_sha`` both None) and every space is a member. Hermetic:
nothing here clones or touches the network.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from lorekeeper.ingestion.service_identity import space_id_for
from tests.corpus.corpora import (
    CLI_DEFAULT_EXCLUDES,
    MOJALOOP,
    TRAIN_TICKET,
    Corpus,
    get_corpus,
    member_checkout,
    spaces_for,
)

_LANGUAGES = {"javascript", "typescript", "terraform", "python"}


def test_mojaloop_is_registered_with_103_uniquely_named_members() -> None:
    assert get_corpus("Mojaloop") is MOJALOOP
    names = [m.name for m in MOJALOOP.members]
    assert len(names) == 103
    assert len(set(names)) == 103


def test_every_member_clones_from_the_mojaloop_organisation_under_its_own_name() -> None:
    for member in MOJALOOP.members:
        assert member.clone_url == f"https://github.com/mojaloop/{member.name}.git"


def test_every_member_is_pinned_on_a_branch_with_one_language_and_notes() -> None:
    for member in MOJALOOP.members:
        assert re.fullmatch(r"[0-9a-f]{40}", member.pinned_sha), member.name
        assert member.branch, member.name
        assert len(member.languages) == 1, member.name
        assert member.languages[0] in _LANGUAGES, member.name
        assert member.notes.strip(), member.name


def test_corpus_languages_are_exactly_the_member_languages() -> None:
    member_languages = {m.languages[0] for m in MOJALOOP.members}
    assert set(MOJALOOP.languages) == member_languages == _LANGUAGES
    assert len(MOJALOOP.languages) == len(set(MOJALOOP.languages))


def test_member_space_ids_are_unique_and_name_the_repository_at_its_branch() -> None:
    ids = [m.space_id for m in MOJALOOP.members]
    assert len(set(ids)) == 103
    for member in MOJALOOP.members:
        assert member.space_id == space_id_for(member.name, member.branch)


def test_the_estate_has_no_root_and_spaces_for_yields_only_the_members(tmp_path: Path) -> None:
    assert MOJALOOP.branch is None
    assert MOJALOOP.pinned_sha is None
    assert MOJALOOP.clone_url == "https://github.com/mojaloop"
    assert MOJALOOP.exclude == CLI_DEFAULT_EXCLUDES

    root = tmp_path / "Mojaloop"
    root.mkdir()
    (root / "stray").mkdir()  # nothing under the (absent) root becomes a space
    spaces = spaces_for(MOJALOOP, root)

    assert spaces == {m.space_id: member_checkout(m, tmp_path) for m in MOJALOOP.members}
    assert len(spaces) == 103
    assert root not in spaces.values()


def _corpus(branch: str | None, pinned_sha: str | None) -> Corpus:
    return Corpus(
        name="half",
        clone_url="https://example.invalid/half.git",
        branch=branch,
        pinned_sha=pinned_sha,
        exclude=CLI_DEFAULT_EXCLUDES,
    )


def test_a_corpus_with_a_branch_but_no_pin_is_rejected() -> None:
    with pytest.raises(ValueError, match="both"):
        _corpus("main", None)


def test_a_corpus_with_a_pin_but_no_branch_is_rejected() -> None:
    with pytest.raises(ValueError, match="both"):
        _corpus(None, "0" * 40)


def test_a_corpus_with_both_or_neither_is_accepted() -> None:
    assert _corpus("main", "0" * 40).branch == "main"
    assert _corpus(None, None).pinned_sha is None


def test_members_keep_table_order_stepped_first_then_the_extended_set() -> None:
    members = MOJALOOP.members
    assert members[0].name == "api-snippets"
    stepped = [m for m in members if m.notes.startswith("Step ")]
    extended = [m for m in members if m.notes.startswith("Extended set")]
    assert (len(stepped), len(extended)) == (39, 64)
    assert list(members) == stepped + extended
    steps = [int(m.notes.split(":", 1)[0].removeprefix("Step ")) for m in stepped]
    assert steps == sorted(steps)


def test_train_ticket_still_has_a_root_whose_directories_are_spaces(tmp_path: Path) -> None:
    root = tmp_path / "train-ticket"
    for name in ("ts-a", "ts-b", "docs"):
        (root / name).mkdir(parents=True)

    spaces = spaces_for(TRAIN_TICKET, root)

    assert TRAIN_TICKET.branch == "master"
    assert spaces[space_id_for("ts-a", "master")] == root / "ts-a"
    assert spaces[space_id_for("ts-b", "master")] == root / "ts-b"
    (infra,) = TRAIN_TICKET.members
    assert spaces[infra.space_id] == member_checkout(infra, tmp_path)
    assert len(spaces) == 3


def test_root_properties_return_the_pin_or_refuse_an_estate_without_a_root() -> None:
    assert TRAIN_TICKET.root_sha == TRAIN_TICKET.pinned_sha
    assert TRAIN_TICKET.root_branch == "master"
    with pytest.raises(ValueError, match="no root repository"):
        _ = MOJALOOP.root_sha
    with pytest.raises(ValueError, match="no root repository"):
        _ = MOJALOOP.root_branch
