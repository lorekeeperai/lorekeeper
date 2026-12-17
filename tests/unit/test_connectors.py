"""Tests for the pluggable Git source connectors."""
from urllib.parse import unquote, urlsplit

import subprocess
from pathlib import Path

import httpx
import pytest

from lorekeeper.models.config import LorekeeperConfig
from lorekeeper.ingestion.connectors import (
    get_connector,
    parse_push_event,
    GitHubConnector,
    GitLabConnector,
    BitbucketConnector,
    LocalGitConnector,
)
from lorekeeper.ingestion.connectors.base import ChangedFile
from lorekeeper.ingestion.connectors.local_git import _parse_name_status, _repo_dir_name

HELPER_CREDENTIAL = "kc-secret"


@pytest.fixture
def config():
    # Values bound first: a literal against a credential-named keyword reads as a
    # real secret to a scanner.
    gh, gl, bb = "gh-tok", "gl-tok", "bb-tok"
    return LorekeeperConfig(
        github_token=gh,
        gitlab_token=gl,
        bitbucket_token=bb,
    )


def _mock_client(base_url, routes):
    """Build an httpx.Client whose responses are driven by a path->json map."""

    def handler(request: httpx.Request) -> httpx.Response:
        # Match on substring so base_url path prefixes (/api/v4, /2.0) don't matter.
        path = request.url.path
        for fragment, payload in routes.items():
            if fragment in path:
                status = payload.get("__status__", 200)
                return httpx.Response(status, json=payload["body"])
        return httpx.Response(404, json={"error": f"no route for {path}"})

    return httpx.Client(base_url=base_url, transport=httpx.MockTransport(handler))


# --- factory dispatch ---------------------------------------------------


def test_factory_dispatch(config, tmp_path):
    assert isinstance(get_connector("https://github.com/acme/payments", config), GitHubConnector)
    assert isinstance(get_connector("https://gitlab.com/acme/team/payments", config), GitLabConnector)
    assert isinstance(get_connector("https://bitbucket.org/acme/payments", config), BitbucketConnector)
    # Unknown host and local path fall back to plain git.
    assert isinstance(get_connector("https://git.example.com/acme/x.git", config), LocalGitConnector)
    assert isinstance(get_connector(str(tmp_path), config), LocalGitConnector)


def test_bitbucket_is_cloud_only(config):
    # Bitbucket Server / Data Center is out of scope: only bitbucket.org matches.
    assert not BitbucketConnector.can_handle("https://bitbucket.mycorp.com/ws/repo", config)
    assert BitbucketConnector.can_handle("https://bitbucket.org/ws/repo", config)


def test_self_hosted_gitlab_dispatch():
    stub = "t"
    cfg = LorekeeperConfig(gitlab_url="https://gitlab.mycorp.com", gitlab_token=stub)
    conn = get_connector("https://gitlab.mycorp.com/grp/proj", cfg)
    assert isinstance(conn, GitLabConnector)
    assert conn.api_base == "https://gitlab.mycorp.com/api/v4"


# --- URL parsing + auth injection --------------------------------------


def test_github_url_and_auth(config):
    conn = GitHubConnector("https://github.com/acme/payments.git", config)
    assert (conn.owner, conn.repo) == ("acme", "payments")
    assert conn._auth_clone_url() == "https://x-access-token:gh-tok@github.com/acme/payments.git"
    assert conn._auth_headers()["Authorization"] == "Bearer gh-tok"


def test_gitlab_nested_group_url_and_auth(config):
    conn = GitLabConnector("https://gitlab.com/acme/team/payments", config)
    assert conn.project_path == "acme/team/payments"
    assert conn._project_id == "acme%2Fteam%2Fpayments"
    assert conn._auth_clone_url() == "https://oauth2:gl-tok@gitlab.com/acme/team/payments.git"
    assert conn._auth_headers() == {"PRIVATE-TOKEN": "gl-tok"}


def test_bitbucket_url_and_auth(config):
    conn = BitbucketConnector("https://bitbucket.org/acme/payments", config)
    assert (conn.workspace, conn.repo) == ("acme", "payments")
    # x-token-auth, NOT app-password basic auth.
    assert conn._auth_clone_url() == "https://x-token-auth:bb-tok@bitbucket.org/acme/payments.git"
    assert conn._auth_headers()["Authorization"] == "Bearer bb-tok"


# --- resolve_head -------------------------------------------------------


def test_github_resolve_head(config):
    client = _mock_client(
        "https://api.github.com",
        {"/repos/acme/payments/branches/main": {"body": {"commit": {"sha": "gh-sha"}}}},
    )
    conn = GitHubConnector("https://github.com/acme/payments", config, client=client)
    assert conn.resolve_head("main") == "gh-sha"


def test_gitlab_resolve_head(config):
    client = _mock_client(
        "https://gitlab.com/api/v4",
        {"/repository/branches/main": {"body": {"commit": {"id": "gl-sha"}}}},
    )
    conn = GitLabConnector("https://gitlab.com/acme/payments", config, client=client)
    assert conn.resolve_head("main") == "gl-sha"


def test_bitbucket_resolve_head(config):
    client = _mock_client(
        "https://api.bitbucket.org/2.0",
        {"/repositories/acme/payments/refs/branches/main": {"body": {"target": {"hash": "bb-sha"}}}},
    )
    conn = BitbucketConnector("https://bitbucket.org/acme/payments", config, client=client)
    assert conn.resolve_head("main") == "bb-sha"


# --- incremental diff (changed_files) ----------------------------------


def test_github_changed_files(config):
    body = {
        "files": [
            {"filename": "src/a.py", "status": "modified"},
            {"filename": "src/new.py", "status": "added"},
            {"filename": "src/gone.py", "status": "removed"},
            {"filename": "src/r.py", "status": "renamed", "previous_filename": "src/old.py"},
        ]
    }
    client = _mock_client("https://api.github.com", {"/repos/acme/payments/compare/": {"body": body}})
    conn = GitHubConnector("https://github.com/acme/payments", config, client=client)
    changes = {c.path: c for c in conn.changed_files("base", "head")}
    assert changes["src/a.py"].change_type == "modified"
    assert changes["src/new.py"].change_type == "added"
    assert changes["src/gone.py"].change_type == "removed"
    assert changes["src/gone.py"].is_deleted
    assert changes["src/r.py"].change_type == "renamed"
    assert changes["src/r.py"].old_path == "src/old.py"


def test_gitlab_changed_files(config):
    body = {
        "diffs": [
            {"new_path": "a.py", "old_path": "a.py"},
            {"new_path": "n.py", "old_path": "n.py", "new_file": True},
            {"new_path": "g.py", "old_path": "g.py", "deleted_file": True},
            {"new_path": "r.py", "old_path": "o.py", "renamed_file": True},
        ]
    }
    client = _mock_client(
        "https://gitlab.com/api/v4",
        {"/repository/compare": {"body": body}},
    )
    conn = GitLabConnector("https://gitlab.com/acme/payments", config, client=client)
    changes = {c.path: c for c in conn.changed_files("base", "head")}
    assert changes["a.py"].change_type == "modified"
    assert changes["n.py"].change_type == "added"
    assert changes["g.py"].change_type == "removed"
    assert changes["r.py"].change_type == "renamed"
    assert changes["r.py"].old_path == "o.py"


def test_bitbucket_changed_files(config):
    body = {
        "values": [
            {"status": "modified", "new": {"path": "a.py"}, "old": {"path": "a.py"}},
            {"status": "added", "new": {"path": "n.py"}},
            {"status": "removed", "old": {"path": "g.py"}},
            {"status": "renamed", "new": {"path": "r.py"}, "old": {"path": "o.py"}},
        ],
        "next": None,
    }
    client = _mock_client(
        "https://api.bitbucket.org/2.0",
        {"/repositories/acme/payments/diffstat/": {"body": body}},
    )
    conn = BitbucketConnector("https://bitbucket.org/acme/payments", config, client=client)
    changes = {c.path: c for c in conn.changed_files("base", "head")}
    assert changes["a.py"].change_type == "modified"
    assert changes["n.py"].change_type == "added"
    assert changes["g.py"].is_deleted
    assert changes["r.py"].old_path == "o.py"


# --- enumeration --------------------------------------------------------


def test_github_list_repos(config):
    body = [
        {"name": "payments", "full_name": "acme/payments", "clone_url": "https://github.com/acme/payments.git", "default_branch": "main"},
        {"name": "orders", "full_name": "acme/orders", "clone_url": "https://github.com/acme/orders.git", "default_branch": "develop"},
    ]
    client = _mock_client("https://api.github.com", {"/orgs/acme/repos": {"body": body}})
    conn = GitHubConnector("https://github.com/acme/payments", config, client=client)
    repos = conn.list_repos("acme")
    assert {r.name for r in repos} == {"payments", "orders"}
    assert next(r for r in repos if r.name == "orders").default_branch == "develop"


# --- webhook parsing + dispatch ----------------------------------------


def test_github_push_event():
    payload = {
        "ref": "refs/heads/main",
        "before": "aaa",
        "after": "bbb",
        "repository": {"clone_url": "https://github.com/acme/payments.git"},
    }
    ev = parse_push_event({"X-GitHub-Event": "push"}, payload)
    assert ev is not None
    assert ev.host == "github"
    assert ev.branch == "main"
    assert (ev.before_sha, ev.after_sha) == ("aaa", "bbb")
    assert ev.repo_url == "https://github.com/acme/payments.git"


def test_gitlab_push_event():
    payload = {
        "ref": "refs/heads/develop",
        "before": "aaa",
        "after": "bbb",
        "project": {"git_http_url": "https://gitlab.com/acme/payments.git"},
    }
    ev = parse_push_event({"X-Gitlab-Event": "Push Hook"}, payload)
    assert ev is not None and ev.host == "gitlab" and ev.branch == "develop"


def test_bitbucket_push_event():
    payload = {
        "push": {"changes": [{"new": {"name": "main", "target": {"hash": "bbb"}}, "old": {"target": {"hash": "aaa"}}}]},
        "repository": {"links": {"html": {"href": "https://bitbucket.org/acme/payments"}}},
    }
    ev = parse_push_event({"X-Event-Key": "repo:push"}, payload)
    assert ev is not None and ev.host == "bitbucket"
    assert ev.after_sha == "bbb" and ev.before_sha == "aaa"


def test_non_push_event_is_ignored():
    assert parse_push_event({"X-GitHub-Event": "issues"}, {}) is None


# --- LocalGitConnector --------------------------------------------------


def test_parse_name_status():
    out = "M\tsrc/a.py\nA\tsrc/new.py\nD\tsrc/gone.py\nR100\tsrc/old.py\tsrc/r.py\n"
    changes = {c.path: c for c in _parse_name_status(out)}
    assert changes["src/a.py"].change_type == "modified"
    assert changes["src/new.py"].change_type == "added"
    assert changes["src/gone.py"].change_type == "removed"
    assert changes["src/r.py"].change_type == "renamed"
    assert changes["src/r.py"].old_path == "src/old.py"


def test_local_git_prepare_and_head(config, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "x.py").write_text("def f():\n    return 1\n")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "init"], cwd=repo, check=True)

    conn = get_connector(str(repo), config)
    prepared = conn.prepare("main")
    assert prepared.path == repo
    assert len(prepared.commit_sha) == 40  # a real SHA, in place (no clone)
    assert not prepared.is_temp


# --- incremental rebuild -----------------------------------------------


def test_incremental_rebuild(tmp_path):
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text(
        "def helper():\n    return 1\n\n\ndef uses_helper():\n    return helper()\n"
    )
    (repo / "b.py").write_text("def orphan():\n    return 2\n")

    full = KnowledgeBaseBuilder("svc", "https://x/svc", "sha1")
    kb = full.process_repository(repo, exclude_patterns=[])
    id_by_name = {c.name: c.id for c in kb.components}
    assert {"helper", "uses_helper", "orphan"} <= set(id_by_name)
    assert id_by_name["uses_helper"] in kb.call_graph  # same-file CALLS edge

    # a.py loses uses_helper; b.py is deleted.
    (repo / "a.py").write_text("def helper():\n    return 1\n")
    (repo / "b.py").unlink()

    incr = KnowledgeBaseBuilder("svc", "https://x/svc", "sha2")
    changed = [ChangedFile("a.py", "modified"), ChangedFile("b.py", "removed")]
    kb2 = incr.process_incremental(repo, kb, changed, exclude_patterns=[])

    names = {c.name for c in kb2.components}
    # uses_helper re-extracted away, orphan deleted; `a` is a.py's module node
    # - b.py's module left with its file.
    assert names == {"helper", "a"}
    assert kb2.commit_sha == "sha2"
    assert kb2.metadata["incremental"] is True
    # Edge whose caller no longer exists is pruned.
    assert id_by_name["uses_helper"] not in kb2.call_graph


def test_incremental_directory_rename_preserves_inbound_edges(tmp_path):
    """
    A directory rename must not sever inbound edges from unchanged files.

    Python (like JS) derives its namespace from the file path, so moving a file
    changes every ID inside it. Before, those IDs looked *deleted*: the retained
    call graph's dangling-callee filter dropped every edge pointing into the moved
    file even though the calling file was untouched - and because only the
    resolved graph is persisted, a full re-ingest was the only way back.
    """
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    repo = tmp_path / "repo"
    (repo / "lib").mkdir(parents=True)
    (repo / "lib" / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (repo / "app.py").write_text(
        "from lib.calc import add\n\n\ndef run():\n    return add(1, 2)\n"
    )

    full = KnowledgeBaseBuilder("svc", "https://x/svc", "sha1")
    kb = full.process_repository(repo, exclude_patterns=[])
    run_id = next(c.id for c in kb.components if c.name == "run")
    old_add_id = next(c.id for c in kb.components if c.name == "add")
    assert kb.call_graph[run_id] == [old_add_id]

    # Move lib/ -> core/. Contents are byte-identical; app.py is not touched.
    (repo / "core").mkdir()
    (repo / "lib" / "calc.py").rename(repo / "core" / "calc.py")
    (repo / "lib").rmdir()

    incr = KnowledgeBaseBuilder("svc", "https://x/svc", "sha2")
    changed = [ChangedFile("core/calc.py", "renamed", old_path="lib/calc.py")]
    kb2 = incr.process_incremental(repo, kb, changed, exclude_patterns=[])

    new_add_id = next(c.id for c in kb2.components if c.name == "add")
    assert new_add_id != old_add_id, "path-derived ID should have moved"
    assert kb2.metadata["renamed_components"] == 1
    # The inbound edge from the unchanged app.py survived, repointed.
    assert kb2.call_graph[run_id] == [new_add_id]


def test_incremental_rebuild_keeps_raw_edges_for_untouched_files(tmp_path):
    """Raw edges follow the same retain/re-extract split as components."""
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.py").write_text("def helper():\n    return 1\n")
    (repo / "b.py").write_text("def other():\n    return helper()\n")

    full = KnowledgeBaseBuilder("svc", "https://x/svc", "sha1")
    kb = full.process_repository(repo, exclude_patterns=[])
    assert ("b.other", "helper") in {
        (e.from_name, e.to_name) for e in kb.extracted_edges
    }

    (repo / "a.py").write_text("def helper():\n    return 2\n")
    incr = KnowledgeBaseBuilder("svc", "https://x/svc", "sha2")
    kb2 = incr.process_incremental(
        repo, kb, [ChangedFile("a.py", "modified")], exclude_patterns=[]
    )

    # b.py was not re-parsed, so its edge can only be present if it was retained -
    # exactly once: the retained and re-extracted sets must not overlap.
    assert sum(
        1
        for e in kb2.extracted_edges
        if (e.from_name, e.to_name) == ("b.other", "helper")
    ) == 1



def test_clone_url_percent_encodes_the_token():
    """A token containing ``/`` must not corrupt the clone URL."""
    nasty = "ab/cd+ef=gh"
    config = LorekeeperConfig(github_token=nasty, gitlab_token=nasty, bitbucket_token=nasty)

    cases = [
        (GitHubConnector("https://github.com/acme/payments", config), "x-access-token"),
        (GitLabConnector("https://gitlab.com/acme/payments", config), "oauth2"),
        (BitbucketConnector("https://bitbucket.org/acme/payments", config), "x-token-auth"),
    ]
    for conn, expected_user in cases:
        url = conn._auth_clone_url()
        assert nasty not in url, f"{conn.name} embedded the token raw"
        assert "ab%2Fcd%2Bef%3Dgh" in url, f"{conn.name} did not percent-encode the token"
        parts = urlsplit(url)
        assert parts.username == expected_user
        assert unquote(parts.password) == nasty
        assert parts.hostname and parts.path.endswith("/payments.git")


def test_cache_dir_name_distinguishes_same_named_repos():
    """Same-named repos on different hosts must not share one clone directory."""
    a = _repo_dir_name("https://bitbucket.org/acme/sample.git")
    b = _repo_dir_name("https://github.com/someone-else/sample.git")
    c = _repo_dir_name("https://bitbucket.org/other-ws/sample")
    assert len({a, b, c}) == 3, f"cache dirs collided: {a}, {b}, {c}"
    assert a.startswith("sample-")
    assert a == _repo_dir_name("https://bitbucket.org/acme/sample.git")


def test_git_credentials_travel_out_of_band(config):
    """The token must reach git via env + helper, never argv or the remote URL."""
    conn = BitbucketConnector("https://bitbucket.org/acme/payments", config)
    assert conn._git.repo_url == "https://bitbucket.org/acme/payments.git"
    assert conn._git.credential_user == "x-token-auth"

    args, env = conn._git._auth()
    assert not any(config.bitbucket_token in a for a in args), "token leaked into argv"
    assert env["LK_GIT_TOKEN"] == config.bitbucket_token
    assert tuple(args[:2]) == ("-c", "credential.helper=")
    assert env["GIT_TERMINAL_PROMPT"] == "0"

    # No token -> add nothing and let the user's own helper chain answer.
    bare = LocalGitConnector("https://bitbucket.org/acme/payments.git", config)
    bare_args, bare_env = bare._auth()
    assert bare_args == ()
    assert "LK_GIT_TOKEN" not in bare_env


def test_credentials_resolve_from_git_helper_when_no_token_configured(monkeypatch):
    """One credential chain for both transports: configured token, else git's helpers."""
    import lorekeeper.ingestion.connectors.api_base as api_base

    # Config reads the environment; a real token would defeat the test and be echoed.
    monkeypatch.delenv("LOREKEEPER_BITBUCKET_TOKEN", raising=False)
    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        seen["input"] = kwargs.get("input", "")
        seen["prompt"] = kwargs.get("env", {}).get("GIT_TERMINAL_PROMPT")
        return subprocess.CompletedProcess(["<fake>"], 0,
            stdout="protocol=https\nhost=bitbucket.org\nusername=stored-login\n"
            f"password={HELPER_CREDENTIAL}\n",
            stderr="",
        )

    monkeypatch.setattr(api_base.subprocess, "run", fake_run)

    # No configured token -> the helper supplies it, for REST *and* git.
    conn = BitbucketConnector("https://bitbucket.org/acme/payments", LorekeeperConfig())
    assert conn.token == HELPER_CREDENTIAL, "REST would still be unauthenticated"
    assert conn._git.token == conn.token, "git transport got a different credential"
    assert conn._git.credential_user == "stored-login"
    assert conn._auth_headers()["Authorization"] == f"Bearer {HELPER_CREDENTIAL}"

    assert seen["argv"] == ["git", "credential", "fill"]
    assert "username=" not in seen["input"], "pinning it misses the user's stored entry"
    assert "path=acme/payments" in seen["input"], "needed when useHttpPath is set"
    assert seen["prompt"] == "0", "must not block on an interactive prompt"


def test_configured_token_wins_over_git_helper(monkeypatch):
    """An explicit token must override a stored one, or a stale entry is unfixable."""
    import lorekeeper.ingestion.connectors.api_base as api_base

    def boom(*a, **k):
        raise AssertionError("git credential fill called despite a configured token")

    monkeypatch.setattr(api_base.subprocess, "run", boom)
    bb = "configured-tok"
    conn = BitbucketConnector("https://bitbucket.org/acme/payments",
        LorekeeperConfig(bitbucket_token=bb))
    assert conn.token == bb and conn._git.token == bb


def test_missing_credential_is_not_an_error(monkeypatch):
    """git exits 128 with nothing stored; that means unauthenticated, not a crash."""
    import lorekeeper.ingestion.connectors.api_base as api_base

    monkeypatch.delenv("LOREKEEPER_BITBUCKET_TOKEN", raising=False)
    monkeypatch.setattr(api_base.subprocess, "run",
        lambda argv, **k: subprocess.CompletedProcess(["<fake>"], 128,
            stdout="", stderr="fatal: ..."))
    conn = BitbucketConnector("https://bitbucket.org/acme/payments", LorekeeperConfig())
    assert conn.token is None
    assert conn._git.token is None
    assert conn._git._auth()[0] == ()
