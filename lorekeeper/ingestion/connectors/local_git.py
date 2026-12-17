"""
LocalGitConnector — the default connector for any Git-standard source.

Wraps plain ``git`` (clone/fetch/ls-remote/diff). It handles:
- local filesystem paths (already-cloned repos), and
- any remote URL reachable over the git protocol (git-over-https/ssh),
  including self-hosted GitHub Enterprise / GitLab / Bitbucket Server that
  the SaaS connectors don't recognize by hostname.

Host-specific connectors (github/gitlab/bitbucket) compose this class for the
actual source fetch and only override freshness (`resolve_head`) and
incremental diff (`changed_files`) with their native APIs.
"""

from __future__ import annotations

import hashlib
import logging
import os
import subprocess
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from lorekeeper.ingestion.connectors.base import (
    ChangedFile,
    PreparedRepo,
    SourceConnector,
    register_connector,
)

logger = logging.getLogger(__name__)

# git status letter -> normalized change type
_STATUS_MAP = {
    "A": "added",
    "M": "modified",
    "D": "removed",
    "R": "renamed",
    "C": "added",  # copy
    "T": "modified",  # type change
}


def _run_git(
    args: List[str],
    cwd: Optional[Path] = None,
    check: bool = True,
    config_args: Sequence[str] = (),
    env: Optional[dict] = None,
) -> str:
    """Run a git command and return stdout (text)."""
    result = subprocess.run(
        ["git", *config_args, *args],
        cwd=str(cwd) if cwd else None,
        check=check,
        capture_output=True,
        text=True,
        env=env,
    )
    return result.stdout


@register_connector
class LocalGitConnector(SourceConnector):
    """Fetch and diff repositories using the git CLI."""

    name = "local-git"
    supports_remote_diff = False

    #: The token travels in the environment, so it never appears in argv.
    _CREDENTIAL_ENV_VAR = "LK_GIT_TOKEN"

    def __init__(self, repo_url: str, config, *, token: Optional[str] = None,
        credential_user: Optional[str] = None,
    ) -> None:
        super().__init__(repo_url, config, token=token)
        self.credential_user = credential_user

    def _auth(self) -> Tuple[Sequence[str], Optional[dict]]:
        """``git -c`` args and environment supplying credentials outside the remote URL."""
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        if not (self.token and self.credential_user):
            return (), env
        env[self._CREDENTIAL_ENV_VAR] = self.token
        helper = (f'!f() {{ echo username={self.credential_user}; '
            f'echo "password=${self._CREDENTIAL_ENV_VAR}"; }}; f'
        )
        # Reset the chain first: an inherited helper could answer stale, or persist ours.
        return ("-c", "credential.helper=", "-c", f"credential.helper={helper}"), env

    @classmethod
    def can_handle(cls, repo_url: str, config) -> bool:
        # Catch-all fallback: local paths and any git-reachable URL. The
        # factory only reaches here after host-specific connectors decline,
        # so this returns True for everything.
        return True

    def _clone_url(self) -> str:
        """URL used for cloning. Subclasses inject auth here."""
        return self.repo_url

    def prepare(self, branch: str, *, cache_dir: Optional[Path] = None) -> PreparedRepo:
        # Local path: use in place, don't clone.
        local_path = Path(self.repo_url)
        if local_path.exists() and local_path.is_dir():
            sha = self._local_head(local_path)
            return PreparedRepo(path=local_path, commit_sha=sha, branch=branch, is_temp=False)

        if cache_dir is None:
            cache_dir = Path(self.config.clone_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        repo_path = cache_dir / _repo_dir_name(self.repo_url)

        config_args, env = self._auth()
        if repo_path.exists():
            logger.info("Updating existing clone at %s", repo_path)
            _run_git(["fetch", "origin", branch], cwd=repo_path, config_args=config_args, env=env)
            _run_git(["checkout", branch], cwd=repo_path)
            _run_git(["reset", "--hard", f"origin/{branch}"], cwd=repo_path)
        else:
            logger.info("Cloning into %s", repo_path)
            _run_git(["clone", "--branch", branch, "--depth", "1", self._clone_url(), str(repo_path)],
                config_args=config_args, env=env,
            )

        sha = self._local_head(repo_path)
        return PreparedRepo(path=repo_path, commit_sha=sha, branch=branch, is_temp=False)

    def resolve_head(self, branch: str) -> str:
        """Get the branch tip SHA from the remote (or local HEAD for a path)."""
        local_path = Path(self.repo_url)
        if local_path.exists() and local_path.is_dir():
            return self._local_head(local_path)

        config_args, env = self._auth()
        out = _run_git(["ls-remote", self._clone_url(), branch], config_args=config_args, env=env)
        for line in out.splitlines():
            sha, _, ref = line.partition("\t")
            if ref.endswith(f"/{branch}") or ref == f"refs/heads/{branch}":
                return sha.strip()
        # Fall back to the first line if the ref name didn't match exactly.
        first = out.split("\t", 1)[0].strip() if out else ""
        return first or "unknown"

    def changed_files(
        self, base_sha: str, head_sha: str, *, prepared: Optional[PreparedRepo] = None
    ) -> List[ChangedFile]:
        if prepared is None:
            raise ValueError("LocalGitConnector.changed_files requires a prepared clone")

        # Ensure both commits are present; a --depth 1 clone may lack base_sha.
        try:
            out = _run_git(
                ["diff", "--name-status", "-M", f"{base_sha}..{head_sha}"],
                cwd=prepared.path,
            )
        except subprocess.CalledProcessError:
            logger.info("Shallow clone missing history; deepening to compute diff")
            config_args, env = self._auth()
            _run_git(["fetch", "--unshallow"], cwd=prepared.path, check=False,
                config_args=config_args, env=env,
            )
            out = _run_git(
                ["diff", "--name-status", "-M", f"{base_sha}..{head_sha}"],
                cwd=prepared.path,
            )

        return _parse_name_status(out)

    @staticmethod
    def _local_head(path: Path) -> str:
        try:
            return _run_git(["rev-parse", "HEAD"], cwd=path).strip()
        except subprocess.CalledProcessError:
            return "unknown"


def _parse_name_status(out: str) -> List[ChangedFile]:
    """Parse ``git diff --name-status`` output into ChangedFile records."""
    changes: List[ChangedFile] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        code = parts[0]
        letter = code[0]
        change_type = _STATUS_MAP.get(letter, "modified")
        if letter == "R" and len(parts) >= 3:
            changes.append(
                ChangedFile(path=parts[2], change_type="renamed", old_path=parts[1])
            )
        else:
            changes.append(ChangedFile(path=parts[-1], change_type=change_type))
    return changes


def _repo_dir_name(repo_url: str) -> str:
    """Cache directory for a repo URL; the digest keeps same-named repos apart."""
    cleaned = repo_url.rstrip("/").removesuffix(".git")
    name = cleaned.split("/")[-1] or "repo"
    return f"{name}-{hashlib.sha256(cleaned.encode()).hexdigest()[:8]}"
