"""
The container build helper: tag derivation, docker argv, ECR login and the Dockerfile.

Hermetic: no Docker daemon, no AWS, no network. The tag tests drive real ``git`` against a
throwaway repository because the whole point of ``resolve_image_tag`` is how it reads git; every
``docker`` invocation is recorded through an injected ``run`` and asserted as argv, never
executed. The Dockerfile and its ignore file are checked as text - the real build is the
"verification beyond tests" step.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from extensions.agentcore.gateway import image
from extensions.agentcore.gateway.image import (
    DEFAULT_DOCKERFILE,
    DockerError,
    build_image,
    ecr_login,
    image_uri,
    push_image,
    registry_host,
    resolve_image_tag,
    run_checked,
)

GATEWAY_DIR = Path(__file__).resolve().parents[1]
MANUAL_TAG = re.compile(r"^manual-\d{14}$")
SHORT_SHA = re.compile(r"^[0-9a-f]{12}$")


# --- helpers -----------------------------------------------------------------


class RecordingRun:
    """Stand-in for ``run_checked``: records every call, executes nothing."""

    def __init__(self, stdout: str = "") -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.stdout = stdout

    def __call__(self, argv: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((list(argv), kwargs))
        return subprocess.CompletedProcess(["<fake>"], 0, stdout=self.stdout, stderr="")

    @property
    def only_call(self) -> tuple[list[str], dict[str, Any]]:
        assert len(self.calls) == 1, self.calls
        return self.calls[0]


class FakeEcrClient:
    """The one ``ecr`` call ``ecr_login`` makes, answering like the real service."""

    def __init__(self, token: str) -> None:
        self.token = token
        self.calls = 0

    def get_authorization_token(self) -> dict[str, Any]:
        self.calls += 1
        return {
            "authorizationData": [
                {
                    "authorizationToken": self.token,
                    "expiresAt": "2026-01-01T00:00:00Z",
                    "proxyEndpoint": "https://123456789012.dkr.ecr.us-east-1.amazonaws.com",
                }
            ]
        }


def _git(cwd: Path, *args: str) -> str:
    env = dict(os.environ)
    # Isolate from the developer's global config (signing, hooks, default branch).
    env["GIT_CONFIG_GLOBAL"] = str(cwd / "no-global-gitconfig")
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    result = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "tracked.txt").write_text("v1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "tracked.txt")
    _git(repo, "commit", "-q", "-m", "initial")
    return repo


# --- resolve_image_tag ----------------------------------------------------------


def test_clean_tree_tags_with_the_12_char_short_sha(git_repo: Path) -> None:
    tag = resolve_image_tag(git_repo)

    assert SHORT_SHA.match(tag), tag
    assert tag == _git(git_repo, "rev-parse", "--short=12", "HEAD")


def test_a_modified_tracked_file_appends_dirty(git_repo: Path) -> None:
    (git_repo / "tracked.txt").write_text("v2\n")

    tag = resolve_image_tag(git_repo)

    sha, suffix = tag.rsplit("-", 1)
    assert suffix == "dirty"
    assert SHORT_SHA.match(sha), tag


def test_untracked_files_do_not_make_the_tree_dirty(git_repo: Path) -> None:
    # The image is built from tracked sources; a scratch file next to them is not a
    # different build, so it must not change the tag.
    (git_repo / "scratch.log").write_text("noise\n")

    assert SHORT_SHA.match(resolve_image_tag(git_repo))


def test_a_directory_that_is_not_a_repo_gets_a_manual_utc_stamp(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()

    tag = resolve_image_tag(plain)

    assert MANUAL_TAG.match(tag), tag


def test_a_missing_git_binary_also_falls_back_to_manual(tmp_path: Path) -> None:
    def no_git(argv: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git")

    assert MANUAL_TAG.match(resolve_image_tag(tmp_path, run=no_git))


def test_an_empty_rev_parse_answer_falls_back_to_manual(tmp_path: Path) -> None:
    # A runner that swallows failures (plain subprocess.run without check=True) hands back an
    # empty stdout instead of raising; that is still "no sha".
    assert MANUAL_TAG.match(resolve_image_tag(tmp_path, run=RecordingRun(stdout="")))


def test_the_git_calls_run_inside_the_repo(git_repo: Path) -> None:
    run = RecordingRun(stdout="abcdef123456\n")

    tag = resolve_image_tag(git_repo, run=run)

    assert tag == "abcdef123456-dirty"  # the fake answers "abcdef123456" to `status` too
    argvs = [argv for argv, _ in run.calls]
    assert argvs == [
        ["git", "rev-parse", "--short=12", "HEAD"],
        ["git", "status", "--porcelain", "--untracked-files=no"],
    ]
    assert all(kwargs["cwd"] == git_repo for _, kwargs in run.calls)
    assert all(kwargs["capture_output"] is True for _, kwargs in run.calls)


# --- naming --------------------------------------------------------------------


def test_image_uri_is_the_ecr_form() -> None:
    assert (
        image_uri("123456789012", "us-east-1", "repo", "abc")
        == "123456789012.dkr.ecr.us-east-1.amazonaws.com/repo:abc"
    )


def test_registry_host_is_the_uri_without_repository_and_tag() -> None:
    host = registry_host("123456789012", "eu-west-1")

    assert host == "123456789012.dkr.ecr.eu-west-1.amazonaws.com"
    assert image_uri("123456789012", "eu-west-1", "r", "t").startswith(host + "/")


# --- docker build / push ------------------------------------------------------------


def test_build_image_runs_docker_build_for_arm64_with_the_extension_dockerfile(
    tmp_path: Path,
) -> None:
    run = RecordingRun()
    uri = image_uri("123456789012", "us-east-1", "lorekeeper-agentcore-gateway", "abc")

    build_image(tmp_path, uri, run=run)

    argv, kwargs = run.only_call
    assert argv[:2] == ["docker", "build"]
    assert argv[argv.index("--platform") + 1] == "linux/arm64"
    assert argv[argv.index("-f") + 1] == str(DEFAULT_DOCKERFILE)
    assert argv[argv.index("-t") + 1] == uri
    assert argv[-1] == str(tmp_path), "the build context is the repository root"
    assert kwargs.get("cwd") == tmp_path
    assert "input" not in kwargs or kwargs["input"] is None


def test_build_image_honours_platform_and_dockerfile_overrides(tmp_path: Path) -> None:
    run = RecordingRun()
    other = tmp_path / "Other.Dockerfile"

    build_image(tmp_path, "img:tag", platform="linux/amd64", dockerfile=other, run=run)

    argv, _ = run.only_call
    assert argv[argv.index("--platform") + 1] == "linux/amd64"
    assert argv[argv.index("-f") + 1] == str(other)


def test_default_dockerfile_is_the_one_shipped_next_to_image_py() -> None:
    assert DEFAULT_DOCKERFILE == GATEWAY_DIR / "Dockerfile"
    assert DEFAULT_DOCKERFILE.is_file()


def test_push_image_runs_docker_push_with_the_uri() -> None:
    run = RecordingRun()

    push_image("123456789012.dkr.ecr.us-east-1.amazonaws.com/repo:abc", run=run)

    argv, _ = run.only_call
    assert argv == ["docker", "push", "123456789012.dkr.ecr.us-east-1.amazonaws.com/repo:abc"]


# --- ecr login ------------------------------------------------------------------


def test_ecr_login_pipes_the_decoded_password_on_stdin_never_in_argv() -> None:
    credential = "s3cret-Password/with+chars="
    ecr = FakeEcrClient(base64.b64encode(f"AWS:{credential}".encode()).decode())
    run = RecordingRun()
    registry = registry_host("123456789012", "us-east-1")

    ecr_login(ecr, registry, run=run)

    assert ecr.calls == 1
    argv, kwargs = run.only_call
    assert argv == ["docker", "login", "--username", "AWS", "--password-stdin", registry]
    assert kwargs["input"] == credential
    assert credential not in " ".join(argv)
    assert ecr.token not in " ".join(argv), "the raw token is a credential too"


def test_ecr_login_rejects_a_token_without_the_user_password_separator() -> None:
    ecr = FakeEcrClient(base64.b64encode(b"just-a-password").decode())
    run = RecordingRun()

    with pytest.raises(DockerError, match="authorization token"):
        ecr_login(ecr, "registry.example", run=run)

    assert run.calls == [], "nothing is run when the token cannot be decoded"


def test_ecr_login_rejects_an_empty_authorization_data_list() -> None:
    class Empty:
        def get_authorization_token(self) -> dict[str, Any]:
            return {"authorizationData": []}

    with pytest.raises(DockerError, match="authorization token"):
        ecr_login(Empty(), "registry.example", run=RecordingRun())


# --- the default runner -----------------------------------------------------------


def test_run_checked_returns_captured_output_on_success() -> None:
    result = run_checked(["git", "--version"], capture_output=True)

    assert result.returncode == 0
    assert result.stdout.startswith("git version")


def test_run_checked_turns_a_non_zero_exit_into_a_readable_docker_error() -> None:
    with pytest.raises(DockerError) as excinfo:
        run_checked(["git", "definitely-not-a-git-command"], capture_output=True)

    message = str(excinfo.value)
    assert "status 1" in message
    assert "is not a git command" in message
    assert excinfo.value.returncode == 1


def test_run_checked_reports_a_missing_binary_as_a_docker_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))

    with pytest.raises(DockerError, match="could not start"):
        run_checked(["docker", "version"])


def test_run_checked_feeds_input_to_stdin() -> None:
    result = run_checked(["git", "hash-object", "--stdin"], input="quiet", capture_output=True)

    expected = hashlib.sha1(b"blob 5\0quiet", usedforsecurity=False).hexdigest()
    assert result.stdout.strip() == expected


def test_run_checked_refuses_a_program_other_than_docker_or_git(tmp_path: Path) -> None:
    marker = tmp_path / "ran"

    with pytest.raises(DockerError, match="refusing to run 'touch'") as excinfo:
        run_checked(["touch", str(marker)])

    assert excinfo.value.returncode is None
    assert excinfo.value.argv == ["touch", str(marker)]
    assert not marker.exists()


# --- the Dockerfile and its ignore file --------------------------------------------


def _dockerfile_lines() -> list[str]:
    text = DEFAULT_DOCKERFILE.read_text()
    return [line.strip() for line in text.splitlines() if line.strip()]


def test_dockerfile_uses_the_slim_312_base_and_exposes_the_runtime_port() -> None:
    lines = _dockerfile_lines()

    assert lines[0].startswith("FROM python:3.12-slim"), lines[0]
    assert "WORKDIR /app" in lines
    assert "EXPOSE 8000" in lines


def test_dockerfile_cmd_is_the_module_entrypoint() -> None:
    assert 'CMD ["python", "-m", "extensions.agentcore.gateway.server"]' in _dockerfile_lines()


def test_dockerfile_copies_named_paths_not_the_whole_context() -> None:
    text = DEFAULT_DOCKERFILE.read_text()

    assert "COPY . ." not in text
    assert not re.search(r"^\s*COPY\s+\.\s+", text, re.MULTILINE), "no COPY of the bare context"
    assert "pyproject.toml" in text
    assert "README.md" in text
    assert re.search(r"^COPY\s+lorekeeper/?\s", text, re.MULTILINE)
    assert re.search(r"^COPY\s+extensions/agentcore/gateway/?\s", text, re.MULTILINE)
    assert "pip install --no-cache-dir ." in text


def test_dockerfile_switches_to_a_non_root_user_and_sets_the_runtime_env() -> None:
    text = DEFAULT_DOCKERFILE.read_text()
    lines = _dockerfile_lines()

    user_lines = [line for line in lines if line.startswith("USER ")]
    assert user_lines and user_lines[-1] != "USER root", user_lines
    for setting in (
        "PYTHONUNBUFFERED=1",
        "PYTHONDONTWRITEBYTECODE=1",
        "LOREKEEPER_CONFIG=/nonexistent.toml",
        "GIT_PYTHON_REFRESH=quiet",
        "LOREKEEPER_AGENTCORE_HOST=0.0.0.0",
    ):
        assert setting in text, setting


def _dockerignore_rules() -> list[str]:
    path = DEFAULT_DOCKERFILE.with_name("Dockerfile.dockerignore")
    rules = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            rules.append(line)
    return rules


def test_dockerignore_excludes_secrets_venv_tests_and_scratch() -> None:
    rules = _dockerignore_rules()

    for excluded in (
        ".git",
        ".venv",
        "cache",
        "tests",
        "extensions/agentcore/gateway/tests",
        "lorekeeper.toml",
        ".env*",
        ".envrc",
        "**/__pycache__",
    ):
        assert excluded in rules, excluded


def test_dockerignore_keeps_readme_which_pyproject_needs() -> None:
    # `**/*.md` catches README.md at the root as well; the negation must come after it so
    # the last matching rule - the re-include - wins, or `pip install .` fails on a missing
    # readme.
    rules = _dockerignore_rules()

    assert "**/*.md" in rules
    assert "!README.md" in rules
    assert rules.index("!README.md") > rules.index("**/*.md")


def test_module_exposes_the_ll00_contract() -> None:
    for name in ("resolve_image_tag", "image_uri", "build_image", "push_image", "ecr_login"):
        assert callable(getattr(image, name)), name
