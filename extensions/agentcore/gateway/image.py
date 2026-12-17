"""
Container image helpers for the AgentCore Runtime: tag, build, push, ECR login.

Three things this module is careful about:

* **Every subprocess goes through an injected ``run``.** The default, ``run_checked``, is a thin
  ``subprocess.run(check=True)`` that turns a failure into a :class:`DockerError` with a readable
  message; tests hand in a recorder and assert argv without ever touching ``docker`` or ``git``.
* **The tag is the source's identity.** ``resolve_image_tag`` names the image after the 12-char
  short SHA of ``HEAD``, marks a tree with uncommitted tracked changes ``-dirty`` so a stale
  deployment can be told apart from a clean one, and falls back to a UTC stamp when there is no
  repository to ask.
* **The ECR password never reaches argv.** ``ecr_login`` decodes the ``AWS:<password>`` token and
  pipes it to ``docker login --password-stdin``; a process listing shows the registry, not the
  credential.
"""

from __future__ import annotations

import base64
import shlex
import subprocess
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

DEFAULT_DOCKERFILE = Path(__file__).with_name("Dockerfile")
DEFAULT_PLATFORM = "linux/arm64"
SHORT_SHA_LENGTH = 12


class DockerError(RuntimeError):
    """A command this module drove exited non-zero or could not be started."""

    def __init__(self, argv: Sequence[str], returncode: int | None, stderr: str = "") -> None:
        self.argv = list(argv)
        self.returncode = returncode
        self.stderr = stderr
        outcome = "could not start" if returncode is None else f"exited with status {returncode}"
        detail = f": {stderr.strip()}" if stderr.strip() else ""
        super().__init__(f"`{shlex.join(self.argv)}` {outcome}{detail}")


class Runner(Protocol):
    """The shape of ``run``: ``run_checked`` by default, a recorder in tests."""

    def __call__(
        self,
        argv: Sequence[str],
        *,
        cwd: Path | None = None,
        input: str | None = None,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess[str]: ...


class EcrClient(Protocol):
    """The single ``ecr`` operation ``ecr_login`` needs (a boto3 client satisfies it)."""

    def get_authorization_token(self) -> Any: ...


def run_checked(
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    input: str | None = None,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    """``subprocess.run(check=True, text=True)`` that reports failures as :class:`DockerError`.

    Output streams to the caller's terminal unless ``capture_output`` is set, so a long
    ``docker build`` stays visible while a ``git rev-parse`` answer can be read back.

    Only ``docker`` and ``git`` are run; any other program raises :class:`DockerError`
    without being started.
    """
    command = list(argv)
    options: dict[str, Any] = {
        "cwd": cwd,
        "input": input,
        "capture_output": capture_output,
        "text": True,
    }
    program, *rest = command or [""]
    try:
        if program == "docker":
            return subprocess.run(["docker", *rest], check=True, **options)
        if program == "git":
            return subprocess.run(["git", *rest], check=True, **options)
    except FileNotFoundError as exc:
        raise DockerError(command, None, str(exc)) from exc
    except subprocess.CalledProcessError as exc:
        raise DockerError(command, exc.returncode, exc.stderr or "") from exc
    raise DockerError(
        command, None, f"refusing to run {program!r}: only docker and git are expected here"
    )


# --- naming ----------------------------------------------------------------------


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")


def _git_output(repo_root: Path, args: Sequence[str], run: Runner) -> str | None:
    """Stripped stdout of a git command, or ``None`` when git failed or is absent."""
    try:
        result = run(["git", *args], cwd=repo_root, capture_output=True)
    except (DockerError, subprocess.CalledProcessError, OSError):
        return None
    if result.returncode != 0:
        return None
    return (result.stdout or "").strip()


def resolve_image_tag(repo_root: Path, *, run: Runner = run_checked) -> str:
    """Tag for the image built from ``repo_root``.

    ``<12-char short sha>`` for a clean tree, ``<sha>-dirty`` when tracked files have uncommitted
    changes (untracked files do not count: they are not what the image is built from), and
    ``manual-<UTC yyyymmddHHMMSS>`` when ``repo_root`` is not a git repository or git cannot be
    run.
    """
    sha = _git_output(repo_root, ["rev-parse", f"--short={SHORT_SHA_LENGTH}", "HEAD"], run)
    if not sha:
        return f"manual-{_utc_stamp()}"
    status = _git_output(repo_root, ["status", "--porcelain", "--untracked-files=no"], run)
    if status:
        return f"{sha}-dirty"
    return sha


def registry_host(account: str, region: str) -> str:
    """The ECR registry an account has in a region; what ``docker login`` takes."""
    return f"{account}.dkr.ecr.{region}.amazonaws.com"


def image_uri(account: str, region: str, repository: str, tag: str) -> str:
    """The fully qualified ECR image reference the Runtime pulls."""
    return f"{registry_host(account, region)}/{repository}:{tag}"


# --- docker ----------------------------------------------------------------------


def build_image(
    repo_root: Path,
    uri: str,
    *,
    platform: str = DEFAULT_PLATFORM,
    dockerfile: Path = DEFAULT_DOCKERFILE,
    run: Runner = run_checked,
) -> None:
    """``docker build`` the Runtime image with the repository root as the build context.

    The Dockerfile is named with ``-f`` so BuildKit honours the ``Dockerfile.dockerignore``
    that sits next to it; ``--platform`` stays explicit so an x86 host builds the same ARM64
    image under emulation that this aarch64 host builds natively.
    """
    run(
        [
            "docker",
            "build",
            "--platform",
            platform,
            "-f",
            str(dockerfile),
            "-t",
            uri,
            str(repo_root),
        ],
        cwd=repo_root,
    )


def push_image(uri: str, *, run: Runner = run_checked) -> None:
    """``docker push`` an image already tagged with its ECR URI."""
    run(["docker", "push", uri])


def ecr_login(ecr_client: EcrClient, registry: str, *, run: Runner = run_checked) -> None:
    """Log the local docker daemon into ``registry`` using a fresh ECR authorization token.

    The token decodes to ``AWS:<password>``; the password goes to ``docker login`` on stdin
    (``--password-stdin``) and never appears in the argument list.
    """
    response = ecr_client.get_authorization_token()
    data = (response or {}).get("authorizationData") or []
    if not data or not data[0].get("authorizationToken"):
        raise DockerError(
            ["docker", "login", registry], None, "ECR returned no authorization token"
        )
    try:
        decoded = base64.b64decode(data[0]["authorizationToken"]).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as exc:
        raise DockerError(
            ["docker", "login", registry], None, "ECR authorization token is not base64 text"
        ) from exc
    username, separator, password = decoded.partition(":")
    if not separator or not username or not password:
        raise DockerError(
            ["docker", "login", registry],
            None,
            "ECR authorization token did not decode to `<user>:<password>`",
        )
    run(
        ["docker", "login", "--username", username, "--password-stdin", registry],
        input=password,
    )
