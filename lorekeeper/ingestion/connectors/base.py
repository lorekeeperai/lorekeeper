"""
Source connector interface.

Ingestion no longer shells out to ``git`` directly. Instead it goes through a
``SourceConnector``: a small, pluggable contract that any Git-standard host
(GitHub, GitLab, Bitbucket, or a self-hosted server reached over plain git)
can implement. Each connector knows how to:

- ``prepare`` a working copy of a repo at a branch (clone/pull),
- ``resolve_head`` — the current tip SHA of a branch, cheaply (host API or
  ``git ls-remote``) so freshness can be checked without a full clone,
- ``changed_files`` between two commits (native compare API where available,
  local ``git diff`` otherwise) for incremental sync,
- ``parse_push_event`` — turn a host push webhook into a normalized event.

New hosts are added by subclassing ``SourceConnector`` and registering with
``@register_connector``; nothing else in the pipeline changes.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, ClassVar, List, Mapping, Optional, Type

logger = logging.getLogger(__name__)


@dataclass
class PreparedRepo:
    """A local working copy of a repository, ready for extraction."""

    path: Path
    commit_sha: str
    branch: str
    is_temp: bool = False
    _cleanup: Optional[Callable[[], None]] = None

    def cleanup(self) -> None:
        """Release any temporary resources (temp clone dirs, etc.)."""
        if self._cleanup is not None:
            self._cleanup()


@dataclass
class ChangedFile:
    """A single path that changed between two commits (incremental sync)."""

    path: str
    change_type: str  # "added" | "modified" | "removed" | "renamed"
    old_path: Optional[str] = None  # previous path for renames

    @property
    def is_deleted(self) -> bool:
        return self.change_type == "removed"


@dataclass
class PushEvent:
    """A normalized push notification parsed from a host webhook payload."""

    repo_url: str
    branch: str
    after_sha: str
    before_sha: Optional[str] = None
    host: Optional[str] = None


@dataclass
class RemoteRepo:
    """A repository discovered by enumerating an org / group / workspace."""

    name: str
    full_name: str  # e.g. "acme/payments" or "acme/team/payments"
    clone_url: str
    default_branch: str = "main"
    metadata: dict = field(default_factory=dict)


class SourceConnector(ABC):
    """
    Pluggable source of repositories for the ingestion pipeline.

    Subclasses implement host-specific fetch/freshness/diff behavior. The
    default ``changed_files`` implementation uses local ``git diff`` against a
    prepared clone; hosts with a compare API override it to avoid needing the
    full history locally (``supports_remote_diff = True``).
    """

    #: Stable connector identifier (used in logs / status / factory ordering).
    name: ClassVar[str] = "abstract"

    #: True if this connector can report changed files without a full clone
    #: (i.e. purely via the host API). Local git needs the clone first.
    supports_remote_diff: ClassVar[bool] = False

    #: What fills the *branch* slot of a derived space id. None = use --branch.
    #: A connector whose source has no branches (a wiki site) names its source
    #: system here instead, so the Click default of `main` cannot misname the
    #: space (F7) - and a connector that sets it is by construction one whose
    #: `repo_url` is not the thing being ingested, so the derivation must not
    #: fall back to stripping that URL either.
    version_line_label: ClassVar[Optional[str]] = None

    def __init__(self, repo_url: str, config, *, token: Optional[str] = None) -> None:
        self.repo_url = repo_url
        self.config = config
        self.token = token

    # --- dispatch -------------------------------------------------------

    @classmethod
    @abstractmethod
    def can_handle(cls, repo_url: str, config) -> bool:
        """Return True if this connector should own ``repo_url``."""

    def derived_source_name(self) -> Optional[str]:
        """The source half of a derived space id, when the URL cannot supply it.

        A git repo's URL names the repository, so the derivation strips the name
        out of the URL and this stays None. A source whose URL names a *site*
        supplies the name from what was selected instead - and returns None when
        no safe single name exists, which the derivation must treat as "require
        --space-id" rather than a fallback to the URL.
        """
        return None

    # --- fetch / freshness ---------------------------------------------

    @abstractmethod
    def prepare(self, branch: str, *, cache_dir: Optional[Path] = None) -> PreparedRepo:
        """Produce a local working copy at ``branch`` and return its HEAD SHA."""

    @abstractmethod
    def resolve_head(self, branch: str) -> str:
        """Return the current tip commit SHA of ``branch`` without a full clone."""

    def changed_files(
        self, base_sha: str, head_sha: str, *, prepared: Optional[PreparedRepo] = None
    ) -> List[ChangedFile]:
        """
        Return files changed between ``base_sha`` and ``head_sha``.

        Default implementation diffs a local clone (``prepared``). Hosts with a
        native compare API override this and set ``supports_remote_diff``.
        """
        raise NotImplementedError(
            f"{self.name} connector requires a prepared clone for diffing; "
            "pass prepared= or use a connector with supports_remote_diff=True"
        )

    # --- webhooks -------------------------------------------------------

    @classmethod
    def parse_push_event(
        cls, headers: Mapping[str, str], payload: dict
    ) -> Optional[PushEvent]:
        """Parse a host push webhook into a PushEvent, or None if not applicable."""
        return None

    def cleanup(self) -> None:
        """Release any long-lived resources (HTTP clients, etc.)."""


# --- registry -----------------------------------------------------------

_REGISTRY: List[Type[SourceConnector]] = []


def register_connector(cls: Type[SourceConnector]) -> Type[SourceConnector]:
    """Class decorator: register a connector for URL-based dispatch."""
    _REGISTRY.append(cls)
    return cls


def registered_connectors() -> List[Type[SourceConnector]]:
    """Return registered connectors (host-specific ones, in registration order)."""
    return list(_REGISTRY)
