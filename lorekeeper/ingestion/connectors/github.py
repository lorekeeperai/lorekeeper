"""
GitHub connector (github.com and GitHub Enterprise Server).

Freshness + incremental sync via the GitHub REST API:
- ``resolve_head``  -> GET /repos/{owner}/{repo}/branches/{branch}
- ``changed_files`` -> GET /repos/{owner}/{repo}/compare/{base}...{head}
- ``list_repos``    -> GET /orgs|users/{owner}/repos (paginated)
- webhook           -> ``push`` event (``X-GitHub-Event: push``)

Auth: personal access / fine-grained / installation token (Bearer). Source is
fetched over git-over-https with the token injected.
"""

from __future__ import annotations

import logging
from typing import List, Mapping, Optional
from urllib.parse import urlsplit

from lorekeeper.ingestion.connectors.api_base import ApiGitConnector
from lorekeeper.ingestion.connectors.base import (
    ChangedFile,
    PreparedRepo,
    PushEvent,
    RemoteRepo,
    register_connector,
)

logger = logging.getLogger(__name__)

_STATUS_MAP = {
    "added": "added",
    "modified": "modified",
    "removed": "removed",
    "renamed": "renamed",
    "copied": "added",
    "changed": "modified",
}


@register_connector
class GitHubConnector(ApiGitConnector):
    name = "github"
    host = "github.com"
    api_base = "https://api.github.com"

    @classmethod
    def _default_token(cls, config) -> Optional[str]:
        return getattr(config, "github_token", None)

    @classmethod
    def can_handle(cls, repo_url: str, config) -> bool:
        host = (urlsplit(repo_url).hostname or "").lower()
        if host == cls.host:
            return True
        # GitHub Enterprise Server: match a configured host.
        ghe = getattr(config, "github_api_url", None)
        if ghe:
            return host == (urlsplit(ghe).hostname or "").lower().removeprefix("api.")
        return False

    def __init__(self, repo_url, config, *, token=None, client=None):
        # Honor GHE API base if configured.
        ghe = getattr(config, "github_api_url", None)
        if ghe:
            self.api_base = ghe.rstrip("/")
        super().__init__(repo_url, config, token=token, client=client)

    def _parse_url(self, repo_url: str) -> tuple[str, str]:
        parts = urlsplit(repo_url).path.strip("/").removesuffix(".git").split("/")
        if len(parts) < 2:
            raise ValueError(f"Cannot parse GitHub owner/repo from {repo_url!r}")
        return parts[0], parts[1]

    def _auth_clone_url(self) -> str:
        host = urlsplit(self.repo_url).hostname or self.host
        if self.token:
            return f"https://x-access-token:{self._url_token()}@{host}/{self.owner}/{self.repo}.git"
        return f"https://{host}/{self.owner}/{self.repo}.git"

    def _auth_headers(self) -> dict:
        headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def resolve_head(self, branch: str) -> str:
        resp = self._http().get(f"/repos/{self.owner}/{self.repo}/branches/{branch}")
        resp.raise_for_status()
        return resp.json()["commit"]["sha"]

    def changed_files(
        self, base_sha: str, head_sha: str, *, prepared: Optional[PreparedRepo] = None
    ) -> List[ChangedFile]:
        changes: List[ChangedFile] = []
        page = 1
        while True:
            resp = self._http().get(
                f"/repos/{self.owner}/{self.repo}/compare/{base_sha}...{head_sha}",
                params={"per_page": 100, "page": page},
            )
            resp.raise_for_status()
            files = resp.json().get("files", [])
            for f in files:
                changes.append(
                    ChangedFile(
                        path=f["filename"],
                        change_type=_STATUS_MAP.get(f.get("status", "modified"), "modified"),
                        old_path=f.get("previous_filename"),
                    )
                )
            if len(files) < 100:
                break
            page += 1
        return changes

    def list_repos(self, owner: str) -> List[RemoteRepo]:
        repos: List[RemoteRepo] = []
        # Try org endpoint first, fall back to user.
        for kind in ("orgs", "users"):
            page = 1
            resp = self._http().get(f"/{kind}/{owner}/repos", params={"per_page": 100, "page": page})
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            while True:
                batch = resp.json()
                for r in batch:
                    repos.append(
                        RemoteRepo(
                            name=r["name"],
                            full_name=r["full_name"],
                            clone_url=r["clone_url"],
                            default_branch=r.get("default_branch", "main"),
                        )
                    )
                if len(batch) < 100:
                    break
                page += 1
                resp = self._http().get(
                    f"/{kind}/{owner}/repos", params={"per_page": 100, "page": page}
                )
                resp.raise_for_status()
            break
        return repos

    @classmethod
    def parse_push_event(
        cls, headers: Mapping[str, str], payload: dict
    ) -> Optional[PushEvent]:
        event = headers.get("X-GitHub-Event") or headers.get("x-github-event")
        if event != "push":
            return None
        ref = payload.get("ref", "")  # "refs/heads/main"
        branch = ref.removeprefix("refs/heads/") if ref.startswith("refs/heads/") else ref
        repo = payload.get("repository", {})
        return PushEvent(
            repo_url=repo.get("clone_url") or repo.get("html_url", ""),
            branch=branch,
            after_sha=payload.get("after", ""),
            before_sha=payload.get("before"),
            host=cls.name,
        )
