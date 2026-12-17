"""Fixtures for the real-corpus harness.

The corpus is fetched on demand to a pinned SHA and cached across sessions - it
is never committed. Set ``LOREKEEPER_CORPUS_DIR`` to enable; without it the
whole corpus suite skips so a bare ``pytest`` stays hermetic and offline. The tests that
need the ts-infra member's checkout also need ``LOREKEEPER_TS_INFRA_URL``, its repository
URL, and skip without it.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from lorekeeper.ingestion.connectors.local_git import LocalGitConnector
from lorekeeper.models.config import LorekeeperConfig

from .corpora import (TS_INFRA_URL_ENV,
    Corpus,
    checkout_pinned,
    ensure_member_checkout,
    get_corpus,
    spaces_for,
)

CORPUS_DIR_ENV = "LOREKEEPER_CORPUS_DIR"
DEFAULT_CORPUS_DIR = "~/.cache/lorekeeper-corpora"


_LIVE_REFUSAL = (
    "a corpus test tried to build an AWS client ({what}); the corpus suite never "
    "reaches the live store or index unless the test requests the `allow_live_store` "
    "fixture and names its buckets itself"
)


def _refuse_aws_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    import boto3.session

    def refuse_client(self, service_name, *args, **kwargs):
        raise RuntimeError(_LIVE_REFUSAL.format(what=f"client {service_name!r}"))

    def refuse_resource(self, service_name, *args, **kwargs):
        raise RuntimeError(_LIVE_REFUSAL.format(what=f"resource {service_name!r}"))

    # `boto3.client(...)` goes through the default Session, so these two cover both.
    monkeypatch.setattr(boto3.session.Session, "client", refuse_client)
    monkeypatch.setattr(boto3.session.Session, "resource", refuse_resource)


#: Where the guard points config discovery: a file that does not exist, so no config
#: file and no `.env` is read (the directory need not exist either).
_ABSENT_CONFIG_DIR = Path(__file__).resolve().parent / ".no-live-store"
#: The two fixtures that patch the same attributes themselves: wrapping them would
#: have the hook's undo overwrite what they set (the refusal, or the opt-in's lift).
_SELF_PATCHING = {"_no_live_store", "allow_live_store"}


def _guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.conftest import neutralize_ambient_config

    neutralize_ambient_config(monkeypatch, _ABSENT_CONFIG_DIR)
    _refuse_aws_clients(monkeypatch)


def guard_corpus_fixture_setup(fixturedef) -> pytest.MonkeyPatch | None:
    """The guard for one fixture's setup, or None when it is not this package's.

    Called by `_CorpusFixtureGuard.pytest_fixture_setup`, registered as a plugin rather
    than written as a conftest hook: pytest runs a session-scoped fixture's setup
    through the Session's hooks, which include no conftest below the rootdir, so a hook
    defined in a conftest never sees the very fixtures it exists for (fix round 1 of the
    U14 review; measured - the session probe kept the live bucket). Applied for the
    duration of the setup only and undone after it, so a fixture defined elsewhere (the
    root conftest's, pytest's own) is untouched. The package-scoped autouse fixture
    below covers the tests, but pytest sets session-scoped fixtures up first - this
    conftest's own six among them, and `train_ticket_root` builds an ambient
    `LorekeeperConfig()` - so before this they ran with the live bucket names and could
    build a boto3 client.
    """
    if not _defined_in_corpus(fixturedef) or fixturedef.argname in _SELF_PATCHING:
        return None
    guard = pytest.MonkeyPatch()
    _guard(guard)
    return guard


def _defined_in_corpus(fixturedef) -> bool:
    baseid = fixturedef.baseid or ""
    # `baseid` is the defining node's id relative to the rootdir: `tests/corpus` for this
    # conftest, `tests/corpus/test_x.py` for a fixture in a test module.
    if baseid == "tests/corpus" or baseid.startswith("tests/corpus/"):
        return True
    # A fixture of this conftest imported into another directory's conftest
    # (`benchmarks/tests`, `evaluation`) carries that directory's baseid, so it is
    # recognised by the module its function was written in.
    return getattr(fixturedef.func, "__module__", None) == __name__


class _CorpusFixtureGuard:
    """The plugin carrying the fixture-setup hook, registered once per run."""

    @pytest.hookimpl(hookwrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        guard = guard_corpus_fixture_setup(fixturedef)
        try:
            yield
        finally:
            if guard is not None:
                guard.undo()


def pytest_configure(config: pytest.Config) -> None:
    # Called for this conftest whenever it is loaded (also when it loads after the
    # run started), before any fixture is set up.
    if not config.pluginmanager.has_plugin("lorekeeper-corpus-fixture-guard"):
        config.pluginmanager.register(_CorpusFixtureGuard(), "lorekeeper-corpus-fixture-guard")


@pytest.fixture(scope="package", autouse=True)
def _no_live_store() -> Iterator[pytest.MonkeyPatch]:
    """Keep every corpus test - and every fixture set up after it - off the live store.

    The root neutralizer is function-scoped, so module-scoped corpus fixtures ran
    before it with the repository's `lorekeeper.toml` (a symlink to live bucket names)
    and the shell's `LOREKEEPER_*` variables in force; one built a server whose vector
    index was the live S3 Vectors one (found in the U13 review). Two layers, package-
    scoped so they precede every module fixture and are undone when the package ends
    (the rest of the suite builds clients against fakes): the same config
    neutralization, and a refusal to build any boto3 client or resource at all.
    Session-scoped fixtures are set up before this one; `_CorpusFixtureGuard` applies
    the same two layers (`guard_corpus_fixture_setup`) around the setup of every
    fixture this package defines, so the claim holds for a corpus fixture of every
    scope (its setup, that is: a generator fixture's teardown runs after the guard).
    """
    guard = pytest.MonkeyPatch()
    _guard(guard)
    try:
        yield guard
    finally:
        guard.undo()


@pytest.fixture
def allow_live_store(_no_live_store: pytest.MonkeyPatch) -> Iterator[None]:
    """The explicit opt-in: lifts the client refusal for one test, then restores it.

    The ambient config stays hidden (the root neutralizer still runs), so a test that
    opts in names the buckets it means - nothing live arrives by accident.
    """
    _no_live_store.undo()
    try:
        yield
    finally:
        _guard(_no_live_store)




def corpus_cache_dir() -> Path | None:
    """Where corpora are cached, or None if the harness is disabled."""
    raw = os.environ.get(CORPUS_DIR_ENV)
    if not raw:
        return None
    return Path(raw).expanduser()


@pytest.fixture(scope="session")
def corpus_dir() -> Path:
    """Root cache directory, skipping the suite when unset."""
    path = corpus_cache_dir()
    if path is None:
        pytest.skip(
            f"{CORPUS_DIR_ENV} not set - real-corpus harness disabled. "
            f"Set it to e.g. {DEFAULT_CORPUS_DIR} to enable."
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.fixture(scope="session")
def train_ticket(corpus_dir: Path) -> Corpus:
    """The Train Ticket corpus definition."""
    return get_corpus("train-ticket")


@pytest.fixture(scope="session")
def train_ticket_root(corpus_dir: Path, train_ticket: Corpus) -> Path:
    """Checked-out Train Ticket at its pinned SHA.

    Reuses ``LocalGitConnector.prepare`` for clone-once-then-refresh, then forces
    the pin (prepare clones ``--depth 1`` at branch tip, which drifts).
    """
    connector = LocalGitConnector(train_ticket.clone_url, LorekeeperConfig())
    prepared = connector.prepare(train_ticket.root_branch, cache_dir=corpus_dir)

    actual = checkout_pinned(prepared.path, train_ticket.root_sha)
    assert actual == train_ticket.pinned_sha, (
        f"corpus not at pinned SHA: wanted {train_ticket.pinned_sha}, got {actual}"
    )
    return prepared.path


@pytest.fixture(scope="session")
def member_roots(corpus_dir: Path, train_ticket: Corpus) -> dict[str, Path]:
    """``{name: checkout}`` for the estate members that are repositories of their own,

    Skips, before any clone is attempted, when the ts-infra member's URL is not
    configured: the placeholder it falls back to is never cloned."""
    if not os.environ.get(TS_INFRA_URL_ENV):
        pytest.skip(f"ts-infra member not configured: set {TS_INFRA_URL_ENV} to its repository URL")
    return {
        member.name: ensure_member_checkout(member, corpus_dir)
        for member in train_ticket.members
    }


@pytest.fixture(scope="session")
def ts_infra_root(member_roots: dict[str, Path]) -> Path:
    """Checked-out ``ts-infra`` at its pinned SHA."""
    return member_roots["ts-infra"]


@pytest.fixture(scope="session")
def train_ticket_spaces(
    train_ticket: Corpus, train_ticket_root: Path, member_roots: dict[str, Path]
) -> dict[str, Path]:
    """``{space_id: path}`` - one space per ``ts-*`` service directory, plus the members.

    ``spaces_for`` resolves a member beside the corpus checkout; ``member_roots`` is what
    put it there, and the two are asserted to agree so the layout cannot drift apart
    from the fixture that populates it.
    """
    spaces = spaces_for(train_ticket, train_ticket_root)
    assert spaces, f"no spaces matched {train_ticket.space_dir_glob!r} under {train_ticket_root}"
    for member in train_ticket.members:
        assert spaces[member.space_id] == member_roots[member.name]
    return spaces
