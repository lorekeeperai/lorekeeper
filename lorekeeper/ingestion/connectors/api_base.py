"""
Shared base for API-backed Git host connectors (GitHub / GitLab / Bitbucket).

These hosts share the same shape:
- fetch source over git-over-https with a token-injected clone URL
  (delegated to a composed :class:`LocalGitConnector`),
- resolve freshness and compute incremental diffs via the host REST API
  (so we never need the full history locally — ``supports_remote_diff = True``),
- enumerate repos across an org / group / workspace,
- parse the host's push webhook.

Subclasses fill in the host-specific URL parsing, endpoints, and payload
shapes. An ``httpx.Client`` can be injected for testing.
"""

from __future__ import annotations

import logging
import os
import subprocess
from pathlib import Path
from typing import ClassVar, List, Optional
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

from lorekeeper.ingestion.connectors.base import (
    ChangedFile,
    PreparedRepo,
    RemoteRepo,
    SourceConnector,
)
from lorekeeper.ingestion.connectors.local_git import LocalGitConnector

logger = logging.getLogger(__name__)


def credentials_from_git_helper(clone_url: str) -> tuple[Optional[str], Optional[str]]:
    """``(username, token)`` from git's credential helpers, or ``(None, None)``.

    No username is sent: pinning a host's REST convention misses the user's own
    stored entry. ``path`` is sent; git ignores it unless ``useHttpPath`` is set.
    """
    parts = urlsplit(clone_url)
    if not parts.hostname:
        return None, None
    request = f"protocol={parts.scheme or 'https'}\nhost={parts.hostname}\n"
    path = parts.path.strip("/").removesuffix(".git")
    if path:
        request += f"path={path}\n"
    try:
        result = subprocess.run(["git", "credential", "fill"],
            input=request + "\n",
            capture_output=True,
            text=True,
            timeout=15,
            env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    fields = dict(
        line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
    )
    return fields.get("username") or None, fields.get("password") or None


class ApiGitConnector(SourceConnector):
    """Base class for connectors that use a host REST API for freshness/diff."""

    #: Default SaaS host and API root; subclasses set these.
    host: ClassVar[str] = ""
    api_base: ClassVar[str] = ""

    supports_remote_diff = True

    def __init__(
        self,
        repo_url: str,
        config,
        *,
        token: Optional[str] = None,
        client: Optional[httpx.Client] = None,
    ) -> None:
        super().__init__(repo_url, config, token=token or self._default_token(config))
        self.owner, self.repo = self._parse_url(repo_url)
        self._client = client
        clone_url, credential_user = self._split_auth_clone_url()
        # Configured token first so it can override a stale stored one, and so CI wins.
        if not self.token:
            credential_user, self.token = credentials_from_git_helper(clone_url)
        self._git = LocalGitConnector(clone_url, config,
            token=self.token, credential_user=credential_user,
        )

    # --- to implement in subclasses ------------------------------------

    @classmethod
    def _default_token(cls, config) -> Optional[str]:
        return None

    def _parse_url(self, repo_url: str) -> tuple[str, str]:
        """Return (owner_or_group, repo) parsed from the repo URL."""
        raise NotImplementedError

    def _auth_clone_url(self) -> str:
        """git-over-https clone URL with the token injected."""
        raise NotImplementedError

    def _split_auth_clone_url(self) -> tuple[str, Optional[str]]:
        """Split ``_auth_clone_url`` into (credential-free URL, credential username)."""
        parts = urlsplit(self._auth_clone_url())
        netloc = parts.hostname or ""
        if parts.port:
            netloc = f"{netloc}:{parts.port}"
        plain = urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
        return plain, parts.username

    def _url_token(self) -> str:
        """Token percent-encoded for userinfo; a raw ``/`` makes git reject the URL."""
        return quote(self.token or "", safe="")

    def _auth_headers(self) -> dict:
        raise NotImplementedError

    # --- shared plumbing -----------------------------------------------

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.api_base,
                headers=self._auth_headers(),
                timeout=30.0,
            )
        return self._client

    def prepare(self, branch: str, *, cache_dir: Optional[Path] = None) -> PreparedRepo:
        return self._git.prepare(branch, cache_dir=cache_dir)

    def cleanup(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    # --- enumeration (subclasses implement) ----------------------------

    def list_repos(self, owner: str) -> List[RemoteRepo]:
        """Enumerate repositories under an org / group / workspace."""
        raise NotImplementedError

    @staticmethod
    def _host_of(url: str) -> str:
        return (urlsplit(url).hostname or "").lower()
