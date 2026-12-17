"""
Pluggable source connectors.

Public API:
    get_connector(repo_url, config)  -> SourceConnector for that URL
    parse_push_event(headers, body)  -> PushEvent from any host's webhook
    SourceConnector, PreparedRepo, ChangedFile, PushEvent, RemoteRepo

Adding a host = subclass SourceConnector, decorate with @register_connector,
import it here. The factory tries host-specific connectors first and falls
back to LocalGitConnector (plain git) for local paths and unrecognized hosts.
"""

from __future__ import annotations

import logging
from typing import Mapping, Optional

from lorekeeper.ingestion.connectors.base import (
    ChangedFile,
    PreparedRepo,
    PushEvent,
    RemoteRepo,
    SourceConnector,
    register_connector,
    registered_connectors,
)
from lorekeeper.ingestion.connectors.local_git import LocalGitConnector
from lorekeeper.ingestion.connectors.github import GitHubConnector
from lorekeeper.ingestion.connectors.gitlab import GitLabConnector
from lorekeeper.ingestion.connectors.bitbucket import BitbucketConnector
# After the git hosts for readability only: a Confluence URL matches none of
# them, so `get_connector`'s first-match order does not depend on this position.
from lorekeeper.ingestion.connectors.confluence import ConfluenceConnector

__all__ = [
    "get_connector",
    "parse_push_event",
    "SourceConnector",
    "PreparedRepo",
    "ChangedFile",
    "PushEvent",
    "RemoteRepo",
    "LocalGitConnector",
    "GitHubConnector",
    "GitLabConnector",
    "BitbucketConnector",
    "ConfluenceConnector",
    "register_connector",
]

logger = logging.getLogger(__name__)


def get_connector(repo_url: str, config) -> SourceConnector:
    """
    Return the connector that should handle ``repo_url``.

    Host-specific connectors (GitHub/GitLab/Bitbucket, plus any registered by
    third parties) are tried first; ``LocalGitConnector`` is the catch-all
    fallback for local paths and unrecognized/self-hosted Git servers.
    """
    for connector_cls in registered_connectors():
        if connector_cls is LocalGitConnector:
            continue
        try:
            if connector_cls.can_handle(repo_url, config):
                return connector_cls(repo_url, config)
        except Exception:  # noqa: BLE001 - a bad match must not break dispatch
            logger.warning("%s.can_handle(%s) raised; skipping it",
                connector_cls.__name__, repo_url, exc_info=True,
            )
            continue
    return LocalGitConnector(repo_url, config)


def parse_push_event(headers: Mapping[str, str], payload: dict) -> Optional[PushEvent]:
    """Parse a push webhook from any registered host into a PushEvent."""
    for connector_cls in registered_connectors():
        event = connector_cls.parse_push_event(headers, payload)
        if event is not None:
            return event
    return None
