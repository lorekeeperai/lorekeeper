"""
Bitbucket **Cloud** connector.

Cloud/SaaS only — Bitbucket Server / Data Center is explicitly out of scope.

Freshness + incremental sync via the Bitbucket Cloud REST API (2.0):
- ``resolve_head``  -> GET /repositories/{ws}/{repo}/refs/branches/{branch}
- ``changed_files`` -> GET /repositories/{ws}/{repo}/diffstat/{head}..{base}
- ``list_repos``    -> GET /repositories/{workspace}  (workspace enumeration)
- webhook           -> ``repo:push`` (``X-Event-Key: repo:push``)

Auth: workspace/repository **API token** or OAuth (Bearer). App passwords are
being retired on Bitbucket Cloud and are intentionally NOT supported. Source is
fetched over git-over-https using ``x-token-auth``.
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
    "removed": "removed",
    "modified": "modified",
    "renamed": "renamed",
}


@register_connector
class BitbucketConnector(ApiGitConnector):
    name = "bitbucket"
    host = "bitbucket.org"
    api_base = "https://api.bitbucket.org/2.0"

    @classmethod
    def _default_token(cls, config) -> Optional[str]:
        return getattr(config, "bitbucket_token", None)

    @classmethod
    def can_handle(cls, repo_url: str, config) -> bool:
        # Cloud only.
        return (urlsplit(repo_url).hostname or "").lower() == cls.host

    def _parse_url(self, repo_url: str) -> tuple[str, str]:
        parts = urlsplit(repo_url).path.strip("/").removesuffix(".git").split("/")
        if len(parts) < 2:
            raise ValueError(f"Cannot parse Bitbucket workspace/repo from {repo_url!r}")
        return parts[0], parts[1]

    @property
    def workspace(self) -> str:
        return self.owner

    def _auth_clone_url(self) -> str:
        if self.token:
            return f"https://x-token-auth:{self._url_token()}@{self.host}/{self.workspace}/{self.repo}.git"
        return f"https://{self.host}/{self.workspace}/{self.repo}.git"

    def _auth_headers(self) -> dict:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def resolve_head(self, branch: str) -> str:
        resp = self._http().get(
            f"/repositories/{self.workspace}/{self.repo}/refs/branches/{branch}"
        )
        resp.raise_for_status()
        return resp.json()["target"]["hash"]

    def changed_files(
        self, base_sha: str, head_sha: str, *, prepared: Optional[PreparedRepo] = None
    ) -> List[ChangedFile]:
        # Bitbucket diffstat spec is "<new>..<old>": head relative to base.
        url = f"/repositories/{self.workspace}/{self.repo}/diffstat/{head_sha}..{base_sha}"
        changes: List[ChangedFile] = []
        while url:
            resp = self._http().get(url, params={"pagelen": 100} if url.startswith("/") else None)
            resp.raise_for_status()
            body = resp.json()
            for item in body.get("values", []):
                status = _STATUS_MAP.get(item.get("status", "modified"), "modified")
                new = item.get("new") or {}
                old = item.get("old") or {}
                path = new.get("path") or old.get("path", "")
                changes.append(
                    ChangedFile(
                        path=path,
                        change_type=status,
                        old_path=old.get("path") if status == "renamed" else None,
                    )
                )
            url = body.get("next")  # absolute URL or None
        return changes

    def list_repos(self, owner: str) -> List[RemoteRepo]:
        repos: List[RemoteRepo] = []
        url = f"/repositories/{owner}"
        while url:
            resp = self._http().get(url, params={"pagelen": 100} if url.startswith("/") else None)
            resp.raise_for_status()
            body = resp.json()
            for r in body.get("values", []):
                repos.append(
                    RemoteRepo(
                        name=r["slug"],
                        full_name=r["full_name"],
                        clone_url=_https_clone(r),
                        default_branch=(r.get("mainbranch") or {}).get("name", "main"),
                    )
                )
            url = body.get("next")
        return repos

    @classmethod
    def parse_push_event(
        cls, headers: Mapping[str, str], payload: dict
    ) -> Optional[PushEvent]:
        event = headers.get("X-Event-Key") or headers.get("x-event-key")
        if event != "repo:push":
            return None
        changes = (payload.get("push") or {}).get("changes", [])
        if not changes:
            return None
        change = changes[0]
        new = change.get("new") or {}
        old = change.get("old") or {}
        repo = payload.get("repository", {})
        html = ((repo.get("links") or {}).get("html") or {}).get("href", "")
        return PushEvent(
            repo_url=html,
            branch=new.get("name", ""),
            after_sha=(new.get("target") or {}).get("hash", ""),
            before_sha=(old.get("target") or {}).get("hash"),
            host=cls.name,
        )


def _https_clone(repo: dict) -> str:
    """Extract the https clone URL from a Bitbucket repository object."""
    for link in (repo.get("links") or {}).get("clone", []):
        if link.get("name") == "https":
            return link.get("href", "")
    return ""
