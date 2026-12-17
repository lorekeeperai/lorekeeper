"""A placeholder HTTP seam turned into a literal-host one through the chain.

U1 keeps ``http://${ORDER_SERVICE_URL}/api/v1/orders`` as an unresolved seam - an
``HttpMatch`` with ``service=None`` and ``placeholder="${ORDER_SERVICE_URL}"``.
This module is the proof that such a seam resolves once a provider knows the
variable: it is pure, and nothing calls it in U3. U12 wires it into the linker,
consulted only when neither side of a seam has a literal.

The identity is never composed here: the value is put back where the hole was
and the URL goes through ``extract_service_from_url``, the same precision floor
every literal-host call goes through - so a value that is an address, localhost,
a non-HTTP URL or another hole names no service here either.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from lorekeeper.cross_repo.client_detector import (extract_path_from_url,
    extract_service_from_url,
)
from lorekeeper.models.schema import HttpMatch
from lorekeeper.seams.providers.base import Resolution, ValueResolver


def _rebuilt_url(match: HttpMatch, value: str) -> str | None:
    """The URL the call addresses once the hole holds ``value``, or None when ambiguous.

    Two shapes, the two U1 stores (``render_http_target`` reads them the same way):

    * the path *begins* with the hole (``{url}/api/x``, ``${GATEWAY}/orders``): the
      hole was the whole base URL, so the value is too - a bare host gets
      ``http://``, and a base path in the value is kept (``https://gw/v1`` +
      ``/orders`` is ``/v1/orders``);
    * the hole was the host of ``http://<hole>[:port]/path``: the value fills the
      host. A bare hostname or an authority-only URL fills it; a URL with a path
      does not, because ``http://${X}/api`` with ``X = http://gw/base`` has two
      readings and picking one would be a guess.
    """
    placeholder = match.placeholder or ""
    value = value.strip()
    if not value:
        return None
    if match.path.startswith(placeholder):
        base = value if "://" in value else f"http://{value}"
        return base.rstrip("/") + match.path[len(placeholder):]
    if "://" not in value:
        return f"http://{value}{match.path}"
    try:
        parts = urlsplit(value)
    except ValueError:
        return None
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return None
    return f"{parts.scheme}://{parts.netloc}{match.path}"


def resolve_placeholder_match(match: HttpMatch, resolver: ValueResolver
) -> tuple[HttpMatch, Resolution] | None:
    """``match`` with its placeholder host resolved, and the resolution that did it.

    None when there is nothing to resolve or no identity results: a literal-host
    match, a hole naming no variable (``{expr}``, a partly templated host), a
    variable no provider answers, a cited secret name (which carries no value), or
    a value that names no service. The input is never mutated.
    """
    if match.service or not match.placeholder:
        return None
    variable = match.variable
    if variable is None:
        return None
    resolution = resolver.resolve(variable)
    if resolution is None or resolution.kind != "identity" or resolution.value is None:
        return None
    resolved = rebuild_match(match, resolution.value)
    if resolved is None:
        return None
    return resolved, resolution


def rebuild_match(match: HttpMatch, value: str) -> HttpMatch | None:
    """``match`` with ``value`` put back where its placeholder host was, or None.

    The one place a value becomes an identity, shared by every source of a value
    (U12: a configuration literal, an infra contract literal, a provider's answer), so
    all three go through the same ``_rebuilt_url`` shapes and the same
    ``extract_service_from_url`` floor: an address, localhost or another hole names
    no service, whichever side wrote it.
    """
    url = _rebuilt_url(match, value)
    if url is None:
        return None
    service = extract_service_from_url(url)
    if service is None:
        return None
    return HttpMatch(service=service, method=match.method, path=extract_path_from_url(url))
