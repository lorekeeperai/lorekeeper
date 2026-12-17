"""Repository paths that hold fixtures, not deployments.

A repo declares what it deploys in a handful of files - a compose file, a
Kubernetes manifest, a Helm chart. The same file shapes also turn up where
nothing is deployed: a ``test/`` or ``spec/`` tree stands a service up under a
throwaway name for an integration run, ``ci/`` and the ``.github``/``.gitlab``/
``.circleci`` trees describe build jobs, ``docker/`` holds local mocks and
sidecars, and ``node_modules``/``vendor`` and a chart's vendored subcharts are
other projects' files. Read as declarations, any of them names the repo after
something it is not.

This module only answers whether a path is one of those. It is pure - no I/O -
and complementary to the ingest's exclude patterns (``kb_builder.should_exclude``),
which decide what is parsed at all; this decides what counts as a deployment
declaration among what is parsed.
"""

from __future__ import annotations

#: Directory names whose contents are tests, CI, local tooling or dependencies.
FIXTURE_DIR_NAMES: frozenset[str] = frozenset({
    "test", "tests", "__tests__", "spec", "specs", "ci", ".github", ".gitlab", ".circleci",
    "docker", "node_modules", "vendor",
})
#: The same set less ``spec``/``specs`` - for API documents, whose
#: natural home is a ``spec/`` directory (in code, ``spec/`` is a Ruby/Jasmine test tree).
TEST_DIR_NAMES: frozenset[str] = FIXTURE_DIR_NAMES - {"spec", "specs"}

#: Final review: directories of helper scripts (`scripts/bump.py`), not of the service.
#: Used by the workload-pass gate only - a chart repository with a release script
#: is still a chart repository; it is not a fixture rule for any reader.
TOOLING_DIR_NAMES: frozenset[str] = frozenset({"scripts", "bin", "hack", "tools"})

_CHARTS_DIR = "charts"
_CHART_FILE = "Chart.yaml"


def _directories(rel_path: str) -> tuple[str, ...]:
    """The directory segments of a repo-relative path, without its file name."""
    parts = [part for part in rel_path.replace("\\", "/").split("/") if part not in ("", ".")]
    return tuple(parts[:-1])


def _is_vendored_chart(directories: tuple[str, ...], tree: frozenset[str] | None) -> bool:
    """Whether a ``charts/`` segment holds another chart's dependencies.

    Helm keeps a chart's subcharts in ``<chart>/charts/``. Without the tree, nesting
    is the tell - a ``charts/`` below another ``charts/<x>/``. With the tree, any
    ``charts/`` whose parent directory holds a ``Chart.yaml`` is a dependency store,
    including a root chart's own ``charts/``.
    """
    seen_charts = False
    for index, segment in enumerate(directories):
        if segment != _CHARTS_DIR:
            continue
        if seen_charts:
            return True
        seen_charts = True
        if tree is not None:
            parent = "/".join(directories[:index])
            if (f"{parent}/{_CHART_FILE}" if parent else _CHART_FILE) in tree:
                return True
    return False


def is_fixture_path(rel_path: str, tree: frozenset[str] | None = None,
    names: frozenset[str] = FIXTURE_DIR_NAMES,
) -> bool:
    """Whether a repo-relative file path sits in a fixture directory or a vendored subchart.

    Args:
        rel_path: The file's path relative to the repository root.
        tree: The repository's relative file paths, when known; lets a root chart's
            ``charts/`` be recognised as vendored, which nesting alone cannot show.
        names: The directory names that mark a fixture; ``TEST_DIR_NAMES`` for a
            reader whose files legitimately live under ``spec/``.
    """
    directories = _directories(rel_path)
    if any(segment in names for segment in directories):
        return True
    return _is_vendored_chart(directories, tree)
