"""Guard: no measured corpus leaks its own names into the ``lorekeeper`` package.

Readers and resolvers must work from the shapes a framework or tool defines, never
from the names one estate happens to use. ``CORPUS_TOKENS`` lists, per measured
corpus, its organisation name, its shared-library scope, its protocol name and its
estate-specific environment keys; each is matched case-insensitively against the
text of every ``lorekeeper/**/*.py``. Adding a corpus is one tuple entry.
"""

from __future__ import annotations

from pathlib import Path

CORPUS_TOKENS: tuple[str, ...] = (
    "mojaloop",
    "@mojaloop",
    "central-services",
    "central_services",
    "fspiop",
    "central_ledger_url",
    "switch_endpoint",
    "ml_api_adapter",
    "ml-api-adapter",
)

_PACKAGE = Path(__file__).resolve().parents[2] / "lorekeeper"


def test_no_corpus_specific_tokens_under_lorekeeper() -> None:
    sources = sorted(_PACKAGE.rglob("*.py"))
    assert sources, f"no sources found under {_PACKAGE}"
    offenders: list[tuple[str, str]] = [
        (str(path.relative_to(_PACKAGE.parent)), token)
        for path in sources
        for token in CORPUS_TOKENS
        if token in path.read_text(encoding="utf-8").lower()
    ]
    assert offenders == []
