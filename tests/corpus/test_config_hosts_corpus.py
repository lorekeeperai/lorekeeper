"""Over the real corpus: reading hosts from configuration moves no hole.

Every ``@Value("${station-service.url}")`` / ``${user-service.url}`` in the ts-*
sources is commented out, and the live code builds its URLs through
``getServiceUrl("ts-x")``, which the resolver inlines to a literal. So on this
corpus U10's hook has nothing to rename: the 41 placeholder hosts U1 censused stay
the same 41 holes, and none of them names a configuration key. The hermetic
per-language tests in ``tests/unit/test_seam_extraction.py`` carry the positive
proof; this test pins that the hook did not disturb what the corpus already had.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from .corpora import Corpus

pytestmark = pytest.mark.corpus


def test_configuration_hosts_move_no_corpus_hole(train_ticket: Corpus, train_ticket_root: Path):
    from tests.corpus.seams import collect_seams, link_collected

    link = link_collected(collect_seams(train_ticket, train_ticket_root))
    holes = Counter(edge.match.placeholder for edge in link.placeholder_edges)
    from_config = sorted(
        f"{edge.from_id}: {edge.match.placeholder}"
        for edge in link.placeholder_edges
        if (edge.match.placeholder or "").startswith("${")
    )
    callers_of_url = sorted(
        edge.from_id for edge in link.placeholder_edges if edge.match.placeholder == "{url}"
    )

    assert len(link.placeholder_edges) == 41
    assert holes == {"{expr}": 40, "{url}": 1}, holes
    assert len(callers_of_url) == 1 and "PollThread.doPreserve" in callers_of_url[0], callers_of_url
    assert from_config == [], from_config
    # 233 -> 244 on 2026-10-10 with the client-call fix (one call per reaching URL binding).
    assert len(link.matched_edges) == 246
