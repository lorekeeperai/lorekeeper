"""
GitLab connector (gitlab.com and self-hosted GitLab).

Freshness + incremental sync via the GitLab REST API (v4):
- ``resolve_head``  -> GET /projects/{id}/repository/branches/{branch}
- ``changed_files`` -> GET /projects/{id}/repository/compare?from=&to=
- ``list_repos``    -> GET /groups/{id}/projects?include_subgroups=true
- webhook           -> Push Hook (``X-Gitlab-Event: Push Hook``)

Projects are addressed by URL-encoded full path (``group/subgroup/project``).
Auth: personal/project/group access token (``PRIVATE-TOKEN``) or OAuth. Source
is fetched over git-over-https with the token injected as ``oauth2:<token>``.
"""

from __future__ import annotations

import logging
from typing import List, Mapping, Optional
from urllib.parse import quote, urlsplit

from lorekeeper.ingestion.connectors.api_base import ApiGitConnector
from lorekeeper.ingestion.connectors.base import (
    ChangedFile,
    PreparedRepo,
    PushEvent,
    RemoteRepo,
    register_connector,
)

logger = logging.getLogger(__name__)


@register_connector
class GitLabConnector(ApiGitConnector):
    name = "gitlab"
    host = "gitlab.com"
    api_base = "https://gitlab.com/api/v4"

    @classmethod
    def _default_token(cls, config) -> Optional[str]:
        return getattr(config, "gitlab_token", None)

    @classmethod
    def can_handle(cls, repo_url: str, config) -> bool:
        host = (urlsplit(repo_url).hostname or "").lower()
        if host == cls.host:
            return True
        configured = getattr(config, "gitlab_url", None)
        if configured:
            return host == (urlsplit(configured).hostname or "").lower()
        return False

    def __init__(self, repo_url, config, *, token=None, client=None):
        configured = getattr(config, "gitlab_url", None)
        self._base_host = urlsplit(configured).hostname if configured else self.host
        if configured:
            self.api_base = f"{configured.rstrip('/')}/api/v4"
        super().__init__(repo_url, config, token=token, client=client)

    def _parse_url(self, repo_url: str) -> tuple[str, str]:
        # Full project path, e.g. "group/subgroup/project"
        path = urlsplit(repo_url).path.strip("/").removesuffix(".git")
        if "/" not in path:
            raise ValueError(f"Cannot parse GitLab project path from {repo_url!r}")
        group, _, project = path.rpartition("/")
        return group, project

    @property
    def project_path(self) -> str:
        return f"{self.owner}/{self.repo}"

    @property
    def _project_id(self) -> str:
        return quote(self.project_path, safe="")

    def _auth_clone_url(self) -> str:
        host = urlsplit(self.repo_url).hostname or self.host
        if self.token:
            return f"https://oauth2:{self._url_token()}@{host}/{self.project_path}.git"
        return f"https://{host}/{self.project_path}.git"

    def _auth_headers(self) -> dict:
        return {"PRIVATE-TOKEN": self.token} if self.token else {}

    def resolve_head(self, branch: str) -> str:
        resp = self._http().get(
            f"/projects/{self._project_id}/repository/branches/{quote(branch, safe='')}"
        )
        resp.raise_for_status()
        return resp.json()["commit"]["id"]

    def changed_files(
        self, base_sha: str, head_sha: str, *, prepared: Optional[PreparedRepo] = None
    ) -> List[ChangedFile]:
        resp = self._http().get(
            f"/projects/{self._project_id}/repository/compare",
            params={"from": base_sha, "to": head_sha},
        )
        resp.raise_for_status()
        changes: List[ChangedFile] = []
        for diff in resp.json().get("diffs", []):
            if diff.get("deleted_file"):
                change_type = "removed"
            elif diff.get("new_file"):
                change_type = "added"
            elif diff.get("renamed_file"):
                change_type = "renamed"
            else:
                change_type = "modified"
            changes.append(
                ChangedFile(
                    path=diff.get("new_path") or diff.get("old_path", ""),
                    change_type=change_type,
                    old_path=diff.get("old_path") if change_type == "renamed" else None,
                )
            )
        return changes

    def list_repos(self, owner: str) -> List[RemoteRepo]:
        repos: List[RemoteRepo] = []
        page = 1
        group_id = quote(owner, safe="")
        while True:
            resp = self._http().get(
                f"/groups/{group_id}/projects",
                params={"include_subgroups": "true", "per_page": 100, "page": page},
            )
            resp.raise_for_status()
            batch = resp.json()
            for p in batch:
                repos.append(
                    RemoteRepo(
                        name=p["path"],
                        full_name=p["path_with_namespace"],
                        clone_url=p["http_url_to_repo"],
                        default_branch=p.get("default_branch", "main"),
                    )
                )
            if len(batch) < 100:
                break
            page += 1
        return repos

    @classmethod
    def parse_push_event(
        cls, headers: Mapping[str, str], payload: dict
    ) -> Optional[PushEvent]:
        event = headers.get("X-Gitlab-Event") or headers.get("x-gitlab-event")
        if event != "Push Hook":
            return None
        ref = payload.get("ref", "")
        branch = ref.removeprefix("refs/heads/") if ref.startswith("refs/heads/") else ref
        project = payload.get("project", {})
        return PushEvent(
            repo_url=project.get("git_http_url") or project.get("web_url", ""),
            branch=branch,
            after_sha=payload.get("after") or payload.get("checkout_sha", ""),
            before_sha=payload.get("before"),
            host=cls.name,
        )
