"""
Outbound client-call seam records, and the adapter that reads them off the AST.

The ``ClientCall`` record is the caller half of the cross-repo join:
the calling function's qualified name plus the URL it addresses.

**Detection itself lives in the language tier** (``ingestion/languages/``).
It used to live here as line-based regex, and the regex could only fire when a
quoted URL sat immediately after the opening paren, on the same line::

    r'\\.(\\w+ForObject|exchange)\\([\\'"]([^\\'"]+)[\\'"]'

Real inter-service code does not look like that. Measured over Train Ticket
(47 Spring services), that pattern matched **1 of 146** ``RestTemplate`` call
sites, because the idiomatic shape is::

    String basic_service_url = getServiceUrl("ts-basic-service");
    ResponseEntity<...> re = restTemplate.exchange(basic_service_url + "/api/v1/basicservice/basic/travel",
            HttpMethod.POST, requestEntity, ref);

which defeats it three ways: the call and the URL are on different lines; the
first argument begins with an identifier rather than a quote; and the callee's
*identity* is not in the URL text at all - it is the argument to a helper one
line earlier. Recovering it needs the variable binding followed back to that call,
i.e. dataflow over the AST, which is what the language tier now does. Kotlin and
PHP were additionally not dispatched at all and yielded zero calls.

``ClientCallDetector`` is kept as an adapter so existing callers keep one entry
point, but it now delegates to the registry - there is exactly one implementation.
"""

import ipaddress
import re
from typing import List, Optional
from dataclasses import dataclass
from urllib.parse import urlsplit

from lorekeeper.models.placeholders import HOLE, contains_hole, leading_hole
from lorekeeper.models.schema import CrossRepoEdge, HttpMatch


@dataclass
class ClientCall:
    """A detected client call to another service."""
    space_id: str
    caller_qualified_name: str  # Qualified name of calling function
    method: str  # HTTP method or RPC method
    url_pattern: str  # URL or endpoint pattern; unresolved parts read as {name}
    file_path: str
    line: int
    client_type: str  # requests, httpx, fetch, axios, resttemplate, guzzle, ...
    # ID of the component that *is* this call site's caller, resolved against the
    # owning space's own component set at ingest. Kept on the record so the
    # edge endpoint is a real component ID under whatever ID scheme the extractor
    # uses (a signature discriminator is appended, which string concatenation
    # cannot reproduce).
    caller_component_id: Optional[str] = None
    # The runtime call an anonymous `{expr}` host was produced by
    # (`call lookupService(...)`), or None. Evidence only; never an identity.
    url_origin: str | None = None

    def to_match(self) -> HttpMatch:
        """The contract this call looks for, as the edge persists it.

        Identity and path are extracted once, here, so a re-link joins on the
        stored template instead of re-parsing a URL out of prose.

        The placeholder too. This is where a placeholder host used to
        be lost - ``http://${ORDER_SERVICE_URL}/api/x`` became ``service=None,
        path="/api/x"``, indistinguishable from a relative path - so it is taken
        here, beside the identity it stands in for, and only when there is none.
        """
        service = extract_service_from_url(self.url_pattern)
        placeholder = None if service else extract_placeholder_from_url(self.url_pattern)
        return HttpMatch(service=service,
            method=self.method,
            path=extract_path_from_url(self.url_pattern),
            placeholder=placeholder,
            # The origin explains a placeholder host, so it is kept only
            # beside one.
            url_origin=self.url_origin if placeholder else None,
        )

    @classmethod
    def from_edge(cls, space_id: str, edge: CrossRepoEdge) -> Optional["ClientCall"]:
        """Rebuild a call from the space's own persisted edge - the re-link input.

        The shard is the only record of the calls a space makes, so a reconcile
        reads its own edges back. Call-site file/line/client type are not part of
        the contract and are not persisted; nothing in the join reads them.
        """
        # The match type alone is not the population discriminator any
        # more - a DOCUMENTS edge legitimately carries an HttpMatch, and reading
        # it back as a call would feed a doc assertion into the code join.
        if edge.edge_type != "CALLS_REMOTE":
            return None
        if not isinstance(edge.match, HttpMatch):
            return None
        return cls(space_id=space_id,
            caller_qualified_name=edge.from_id.split("::", 1)[-1],
            method=edge.match.method,
            url_pattern=render_http_target(edge.match),
            file_path="",
            line=0,
            client_type="",
            caller_component_id=edge.from_id,
            url_origin=edge.match.url_origin,
        )


class ClientCallDetector:
    """Reads outbound client calls off the AST via the language registry."""

    def detect_calls_in_file(self,
        file_path: str,
        space_id: str,
        source_code: str,
        language: str,
        current_context: str = "",  # retained for call-site compatibility
    ) -> List[ClientCall]:
        """
        Detect client calls in a file.

        Args:
            file_path: Relative file path
            space_id: Space ID
            source_code: Source code content
            language: Programming language
            current_context: Unused. The caller is now the enclosing function the
                AST walk is already inside, so it never has to be passed in - and
                cannot disagree with the component that owns the call site.

        Returns:
            List of detected client calls. Empty for a language with no registered
            extractor, or one whose extractor declares no HTTP clients.
        """
        # Imported lazily: the language tier imports this module for the
        # ClientCall record, so a module-level import here would be circular.
        from lorekeeper.ingestion.languages import get_extractor

        extractor = get_extractor(language)
        if extractor is None:
            return []
        return extractor.extract_all(file_path, space_id, source_code.encode("utf-8", errors="replace")
        ).client_calls


def _is_local_host(host: str) -> bool:
    """A host that can never identify a *remote* space: loopback names this
    machine, and the unspecified address names nothing."""
    if host.lower() == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False  # not an address literal, so a real hostname
    # ipaddress exposes both as properties.
    return addr.is_loopback or addr.is_unspecified  # nosemgrep: is-function-without-parentheses


def extract_service_from_url(url: str) -> Optional[str]:
    """
    Extract the service identity a URL addresses, or None when it names none.

    The service identity - not the path - is what matching turns on,
    so this function is the precision floor of the whole linking pass.
    It used to be ``re.match(r'https?://([a-zA-Z0-9-]+)/', url)``, which required
    a trailing slash and a hostname of letters, digits and hyphens only. That
    silently returned None for every one of the shapes real service URLs take::

        http://ts-order-service:12031/api/v1/orders  -> None (cannot cross the ':')
        http://payment-service                       -> None (no trailing slash)
        http://payment_service/                      -> None (underscore)
        https://payment.internal.example.com/api     -> None (dots)

    Train Ticket happens to dodge this because its ``getServiceUrl(name)`` returns
    ``"http://" + serviceName`` with no port, which - once the dataflow pass
    resolves the variable - is the one shape the old regex accepted. Any codebase
    that puts a port, an underscore or an FQDN in the URL got no identity at all,
    and with no identity the linker fell through to a path-only guess (see
    ``linker._find_matching_route``).

    Parsing is delegated to ``urllib.parse.urlsplit`` so host/port/path/query are
    separated by the same rules the runtime HTTP client uses, rather than by a
    regex that has to re-derive them.

    Args:
        url: URL pattern. May contain ``{name}`` placeholders where the AST pass
            could not resolve a value.

    Returns:
        The hostname, or None when the URL names no remote service - a relative
        path, a local host, a bare IP, or a host that is still a placeholder.

    Examples:
        'http://payment-service/api/pay'            -> 'payment-service'
        'http://ts-order-service:12031/api/orders'  -> 'ts-order-service'
        'http://payment-service'                    -> 'payment-service'
        'http://payment_service/'                   -> 'payment_service'
        'https://payment.internal.example.com/api'  -> 'payment.internal.example.com'
        'http://localhost:8080/api/users'           -> None (local)
        '/api/users'                                -> None (relative)
        '{url}/api/users'                           -> None (unresolved host)
        'http://${ORDER_SERVICE_URL}/api/x'         -> None (unresolved host)
        'http://$ORDER_HOST:8080/api/x'             -> None (unresolved host)
        '{expr}'                                    -> None (unresolved host)

    A None for an unresolved host is not the end of the seam: the hole itself is
    kept by ``extract_placeholder_from_url``, which is the half of the
    rule that says *what* the host was instead of what it was not.
    """
    if "://" not in url:
        # urlsplit would read 'payment-service/api' as a *path*, not a host, and
        # a scheme-relative '//host/path' is not a shape any client library
        # produces in source. Requiring the scheme keeps a relative path from
        # being mistaken for an identity.
        return None

    try:
        parts = urlsplit(url)
    except ValueError:
        return None

    if parts.scheme.lower() not in ("http", "https"):
        return None

    try:
        host = parts.hostname  # lowercased, port and userinfo removed
    except ValueError:
        # Malformed netloc (e.g. a non-numeric port). No identity to recover.
        return None

    if not host or _is_local_host(host):
        return None

    # A host still carrying a placeholder is an *unresolved* target, not an
    # identity - emitting it would invent a service name from the variable that
    # was supposed to hold one.
    if "{" in host or "}" in host or "$" in host:
        return None

    # A literal address identifies a machine, not a space, and cannot be matched
    # to a space_id. Covers IPv4 and (via the ':' test) bracketed IPv6.
    if re.fullmatch(r"[0-9.]+", host) or ":" in host:
        return None

    return host


#: A URL with a scheme: the host position is right after ``://``.
_SCHEMED = re.compile(r"^(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*)://")
#: The authority, with each hole taken whole - ``${X:8080}`` has a ``:`` that is
#: not a port separator, and ``{a/b}`` a ``/`` that does not start the path.
_AUTHORITY = re.compile(rf"(?:{HOLE.pattern}|[^/?#{{}}$])*")
#: The host within the authority: everything up to a port, holes taken whole.
_HOST = re.compile(rf"(?:{HOLE.pattern}|[^:{{}}$])*")


def extract_placeholder_from_url(url: str) -> Optional[str]:
    """The hole the URL's host position held, exactly as written, or None.

    The other half of ``extract_service_from_url``'s "a placeholder is not an
    identity": that function says the host is *not* a name, this one says what
    it *is*, so the call becomes an unresolved seam naming its variable rather
    than an unmatched call indistinguishable from a relative path.

    Read off the raw text, never through ``urlsplit(...).hostname``, which
    lowercases - ``${ORDER_SERVICE_URL}`` would come back ``${order_service_url}``,
    and a variable name, unlike a hostname, is case-sensitive.

    Two shapes carry a placeholder host:

    * ``http(s)://<host>...`` whose host contains a hole - the whole host text is
      the placeholder, so a partly templated ``ts-{name}-service`` is kept as
      written (and names no variable, see ``hole_variable``);
    * a URL that *begins* with a hole, ``{url}/api/x`` / ``${X}/p`` / ``$X/p`` /
      ``{expr}`` - the base URL came from a value the resolver could not follow,
      so scheme and host are that hole. The dominant shape the AST pass emits.

    Returns None for a literal host, a relative path, localhost, an IP, and a
    non-HTTP scheme: those are "no identity", not "an identity not yet known".

    Examples:
        'http://${ORDER_SERVICE_URL}/api/x'   -> '${ORDER_SERVICE_URL}'
        'http://{url}:8080/p'                 -> '{url}'
        '{url}/api/users'                     -> '{url}'
        '{expr}'                              -> '{expr}'
        '$X/p'                                -> '$X'
        'http://payment-service/api/{id}'     -> None
        '/api/users/{id}'                     -> None
    """
    schemed = _SCHEMED.match(url or "")
    if schemed is None:
        return leading_hole(url)
    if schemed.group("scheme").lower() not in ("http", "https"):
        return None
    authority_match = _AUTHORITY.match(url, schemed.end())
    authority = authority_match.group(0) if authority_match else ""
    # Userinfo is not the host; a hole never legitimately holds an '@'.
    authority = authority.rpartition("@")[2]
    host_match = _HOST.match(authority)
    host = host_match.group(0) if host_match else ""
    return host if contains_hole(host) else None


def render_http_target(match: HttpMatch) -> str:
    """The template as an addressable URL, so it round-trips back to itself.

    ``to_match(from_edge(e)) == e.match``: the render carries exactly what the
    template holds, which is why a re-linked shard is byte-identical to the one
    the ingest wrote.

    A placeholder host is rendered back into the host position -
    ``http://${ORDER_SERVICE_URL}/api/x`` - unless the path already begins with
    the hole, which is how a URL that *began* with one (``{url}/api/x``,
    ``{expr}``) is stored. Prepending a scheme there would turn ``{url}/api/x``
    into ``http://{url}{url}/api/x`` on the first re-link.
    """
    if match.service:
        return f"http://{match.service}{match.path}"
    if match.placeholder and not match.path.startswith(match.placeholder):
        return f"http://{match.placeholder}{match.path}"
    return match.path


def extract_path_from_url(url: str) -> str:
    """
    Extract the request path from a URL, without query string or fragment.

    Query and fragment are dropped here because they are not part of what a
    route declares: a route ``/api/x`` serves ``/api/x?y=1``, so leaving the
    query on the lookup key guarantees a miss.

    Args:
        url: URL pattern

    Returns:
        Path component. Returns the input unchanged when it holds no recoverable
        path (e.g. an unresolved ``{url}`` prefix), so the caller can see that
        the URL was never resolved rather than receive a plausible-looking '/'.

    Examples:
        'http://payment-service/api/pay'     -> '/api/pay'
        'http://payment-service'             -> '/'
        '/api/users?active=1#frag'           -> '/api/users'
        '{url}/api/users'                    -> '{url}/api/users'
    """
    if url.startswith("/"):
        return urlsplit(url).path

    # A placeholder host is taken whole before anything is split, the way
    # `extract_placeholder_from_url` reads it: a hole may hold `://` or `/`
    # (`${X:http://d}`, `{a/b}`), which urlsplit took for the end of the authority -
    # `//d}/p` came back as the path, and grew by one host on every re-link.
    schemed = _SCHEMED.match(url)
    if schemed is not None and schemed.group("scheme").lower() in ("http", "https"):
        authority = _AUTHORITY.match(url, schemed.end())
        if authority is not None and contains_hole(authority.group(0)):
            return urlsplit(url[authority.end():]).path or "/"

    if "://" in url:
        try:
            parts = urlsplit(url)
        except ValueError:
            return url
        if parts.scheme.lower() in ("http", "https"):
            # An authority with no path addresses the service root.
            return parts.path or "/"

    return url
