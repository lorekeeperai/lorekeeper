"""The name heuristic: a service named by the variable that holds its host.

The last rung of the placeholder-host chain (``join.resolve_placeholder_host``, spec
section 8.1), asked only when no repository literal, operator alias or value provider
named a service. ``REACT_APP_ORDER_SERVICE_URL`` is read as "the order-service's URL":
a client-side prefix and a host-ish suffix are stripped, and what is left is compared
with the hyperspace's declared service names. Pure and table-driven; the caller owns
the rung, its evidence and its confidence cap.

The weakest evidence the chain has, so it only ever answers for exactly one service:
two declared services that fit are a tie, reported and never picked. Only an
``UPPER_SNAKE`` name is decomposed - a camelCase field (``this.apiBaseUrl``) carries no
separators the tables could strip, and guessing at its word boundaries is not done.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

#: Client-side build-tool prefixes that expose an environment variable to the browser
#: bundle. Generic framework conventions (Create React App, Vite, Next.js, Nuxt, Vue
#: CLI, Expo), not names from any corpus.
CLIENT_PREFIXES: tuple[str, ...] = (
    "REACT_APP_", "VITE_", "NEXT_PUBLIC_", "NUXT_", "VUE_APP_", "EXPO_PUBLIC_",
)

#: Suffixes that say "this variable holds where a service is". Generic naming
#: conventions, not names from any corpus; the composites come first so a longer
#: reading is tried before the shorter one it ends with.
HOST_SUFFIXES: tuple[str, ...] = (
    "_BASE_URL", "_API_URL", "_SERVICE_URL", "_URL", "_URI", "_ENDPOINT", "_HOST",
    "_HOSTNAME", "_ADDR", "_ADDRESS", "_SVC", "_SERVICE", "_API",
)

_UPPER_SNAKE = re.compile(r"[A-Z0-9_]*[A-Z][A-Z0-9_]*")
_SEPARATORS = re.compile(r"[-_.]")


@dataclass(frozen=True)
class NameMatch:
    """What a variable's name says about its target.

    ``service`` is the one declared service the name fits, or None on a tie, when
    ``tied`` names every service that fit. ``rule`` is what was stripped to get there
    (``prefix REACT_APP_, suffix _URL``, ``as written``).
    """

    service: str | None
    rule: str
    tied: tuple[str, ...]


def normalise(name: str) -> str:
    """``name`` compared loosely: lower-cased, ``-``, ``_`` and ``.`` removed."""
    return _SEPARATORS.sub("", name.lower())


def candidates(variable: str) -> list[tuple[str, str]]:
    """The service names ``variable`` could be read as: ``(candidate, rule)``, in order.

    A dotted variable (``Config.ORDER_URL``, ``__ENV.K6_ORDER_URL``) is its last
    segment. One client prefix is stripped if present, then one host suffix - every
    suffix the name ends with, longest first, each its own reading - and each remainder
    is offered with ``_`` as ``-``, with ``_`` removed, and as written. A name that is
    not ``UPPER_SNAKE``, or a remainder that is empty, yields nothing.
    """
    name = variable.rsplit(".", 1)[-1]
    if not _UPPER_SNAKE.fullmatch(name):
        return []
    rule: list[str] = []
    prefix = next((p for p in sorted(CLIENT_PREFIXES, key=len, reverse=True)
        if name.startswith(p)), None)
    if prefix is not None:
        name = name[len(prefix):]
        rule.append(f"prefix {prefix}")
    suffixes = [s for s in sorted(HOST_SUFFIXES, key=len, reverse=True) if name.endswith(s)]
    readings = ([(name[: -len(s)], ", ".join([*rule, f"suffix {s}"])) for s in suffixes]
        if suffixes else [(name, ", ".join(rule) or "as written")]
    )
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for remainder, how in readings:
        remainder = remainder.strip("_")
        if not remainder:
            continue
        lower = remainder.lower()
        for candidate in (lower.replace("_", "-"), lower.replace("_", ""), lower):
            if candidate not in seen:
                seen.add(candidate)
                found.append((candidate, how))
    return found


def match_service(variable: str, service_names: Iterable[str]) -> NameMatch | None:
    """The one declared service ``variable``'s name fits, a tie, or None.

    A candidate fits a service when the two are equal after ``normalise``. Every
    distinct service any candidate fits is collected: one is the answer, more than one
    is a tie (``service`` None, ``tied`` sorted), none is None. ``rule`` is that of the
    first candidate that fit.
    """
    by_key: dict[str, list[str]] = {}
    for service in service_names:
        by_key.setdefault(normalise(service), []).append(service)
    matched: dict[str, str] = {}
    for candidate, rule in candidates(variable):
        for service in by_key.get(normalise(candidate), ()):
            matched.setdefault(service, rule)
    if not matched:
        return None
    first_rule = next(iter(matched.values()))
    if len(matched) == 1:
        return NameMatch(next(iter(matched)), first_rule, ())
    return NameMatch(None, first_rule, tuple(sorted(matched)))
