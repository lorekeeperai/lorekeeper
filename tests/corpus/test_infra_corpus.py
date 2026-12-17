"""The `ts-infra` repository against the monorepo it was rendered from.

`test_infra_shape.py` beside this pins the shape of the repository the estate declares as its
member (example/ts-infra at its pin); this checks the shape is *true* against the
monorepo it was rendered from: every `ts-*` service directory at the
pinned SHA except the library has a literal Deployment and Service, and the container port
each Deployment declares is the port `deploy.yaml.sample` gives that service. Skips without
``LOREKEEPER_CORPUS_DIR`` like the rest of this directory.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.corpus]

MANIFESTS = Path("deployment/kubernetes-manifests/quickstart-k8s/yamls")


def _deployment_ports(text: str) -> dict[str, int]:
    ports: dict[str, int] = {}
    for match in re.finditer(
        r'resource "kubernetes_deployment" "(\w+)" \{.*?name\s+= "([\w-]+)".*?container_port = (\d+)',
        text,
        re.DOTALL,
    ):
        ports[match.group(2)] = int(match.group(3))
    return ports


def _rendered_ports(ts_infra_root: Path) -> dict[str, int]:
    return _deployment_ports(
        "\n".join(p.read_text() for p in sorted(ts_infra_root.glob("services-*.tf")))
    )


def test_member_checkout_is_the_pinned_standalone_repository(train_ticket, ts_infra_root: Path):
    """The fixture hands out the repository the registry names, at its pin, beside the
    corpus in the cache - the layout `spaces_for` and the baseline resolve against."""
    import subprocess

    (member,) = train_ticket.members
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ts_infra_root, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert head == member.pinned_sha
    assert ts_infra_root.name == member.name
    assert (ts_infra_root / "versions.tf").is_file()


def test_every_service_directory_is_rendered(train_ticket_root: Path, ts_infra_root: Path):
    services = sorted(
        p.name for p in train_ticket_root.iterdir() if p.is_dir() and p.name.startswith("ts-")
    )
    assert "ts-common" in services
    assert set(services) - {"ts-common"} == set(_rendered_ports(ts_infra_root))


def test_rendered_ports_are_the_manifest_ports(train_ticket_root: Path, ts_infra_root: Path):
    yaml = pytest.importorskip("yaml")
    manifest = {}
    with (train_ticket_root / MANIFESTS / "deploy.yaml.sample").open() as handle:
        for doc in yaml.safe_load_all(handle):
            if doc and doc.get("kind") == "Deployment":
                container = doc["spec"]["template"]["spec"]["containers"][0]
                manifest[doc["metadata"]["name"]] = container["ports"][0]["containerPort"]
    assert _rendered_ports(ts_infra_root) == manifest
