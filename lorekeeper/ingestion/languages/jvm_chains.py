"""
Fluent HTTP client chains shared by the Java and Kotlin extractors.

Spring's ``WebClient``, OkHttp's ``Request.Builder`` and ``java.net.http``'s
``HttpRequest.newBuilder()`` spread one request across a chain of calls:
``webClient.get().uri("/x").retrieve()``. The base walk visits every link, so a
chain is read at exactly one of them - the link carrying the URL - and the verb
is read off the other links: the receiver side for the links before it, the
parent side for the links after it. The grammars differ only in how a link, a
link's parent and a constructor call look, which is all a language supplies.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from tree_sitter import Node

from lorekeeper.ingestion.languages.base import LanguageExtractor
from lorekeeper.ingestion.languages.seams import ClientCallSpec, normalize_method

#: Verb links of a chain, written lower-case (WebClient, OkHttp) or upper-case
#: (``java.net.http``'s ``.GET()`` / ``.POST(p)``).
_CHAIN_VERBS = frozenset({"get", "post", "put", "delete", "patch", "head", "options"})
#: A ``uri`` argument that is a function building the URI, not the URI.
_URI_FUNCTION_TYPES = frozenset({"lambda_expression", "lambda_literal", "method_reference", "callable_reference"})
#: The link that ends a builder chain: links after it act on the built request.
_CHAIN_END = "build"


@dataclass
class ChainLink:
    """One ``receiver.name(args)`` link of a call chain."""

    node: Node
    name: str
    args: list[Node]
    receiver: Node | None


class JvmClientChains(LanguageExtractor):
    """The chain readers; a JVM language supplies the four node shapes below."""

    def chain_link(self, node: Node) -> ChainLink | None:
        """``node`` as a ``receiver.name(args)`` link, or None."""
        raise NotImplementedError

    def chain_parent(self, node: Node) -> Node | None:
        """The link whose receiver is ``node`` - the next link of the chain."""
        raise NotImplementedError

    def construction(self, node: Node) -> tuple[str, list[Node]] | None:
        """``(type, args)`` when ``node`` constructs an object (``new T(a)``)."""
        raise NotImplementedError

    # --- the chain --------------------------------------------------------

    def chain_client_call_spec(
        self, call_node: Node, resolve: Callable[[Node], str]
    ) -> ClientCallSpec | None:
        """The one call a WebClient, OkHttp or ``java.net.http`` chain makes.

        Matched at its URL link only, so every other link of the chain is no call:
        ``HttpRequest.newBuilder(uri)``, a ``.uri(uri)`` on a ``newBuilder()``
        chain or a WebClient verb, or ``.url(u)`` on a ``Request.Builder()``.
        """
        link = self.chain_link(call_node)
        if link is None:
            return None
        if link.name == "newBuilder":
            if len(link.args) != 1 or not _named(self._text(link.receiver), "HttpRequest"):
                return None
            return self._chain_spec(link, self._uri_argument(link.args[0]), [], "httpclient", resolve)
        if not link.args:
            return None
        before = self._receiver_side(link)
        if link.name == "uri":
            if any(self._is_http_request_builder(node) for node in before):
                return self._chain_spec(link, self._uri_argument(link.args[0]), before, "httpclient", resolve)
            verb = next((v for node in before if (v := self._webclient_verb(node))), None)
            if verb is None:
                return None
            base = self._webclient_base(before, call_node)
            if base is None and not self._starts_at_a_client(before):
                return None
            url_node = self._uri_argument(link.args[0])
            if url_node.type in _URI_FUNCTION_TYPES:
                return None  # `.uri(b -> b.path(...).build())` builds it in code
            url = resolve(url_node)
            if base is not None and "://" not in url:
                url = f"{resolve(base).rstrip('/')}/{url.lstrip('/')}"
            return self._spec(verb, url, "webclient", call_node, url_node)
        if link.name == "url" and len(link.args) == 1:
            if not any(self._constructs(node, "Request.Builder") for node in before):
                return None
            return self._chain_spec(link, link.args[0], before, "okhttp", resolve)
        return None

    def _chain_spec(
        self,
        link: ChainLink,
        url_node: Node,
        before: list[Node],
        client_type: str,
        resolve: Callable[[Node], str],
    ) -> ClientCallSpec:
        """A builder chain's call: its verb from any link, else ``GET``."""
        links = self._parent_side(link.node) + [
            found for node in before if (found := self.chain_link(node)) is not None
        ]
        verb = next((v for found in links if (v := self._link_verb(found))), None)
        return self._spec(verb or "GET", resolve(url_node), client_type, link.node, url_node)

    @staticmethod
    def _spec(method: str, url: str, client_type: str, node: Node, url_node: Node) -> ClientCallSpec:
        return ClientCallSpec(
            method=method, url=url, client_type=client_type, line=node.start_point[0] + 1, url_node=url_node
        )

    def _receiver_side(self, link: ChainLink) -> list[Node]:
        """The nodes before ``link``, nearest first, down to the chain's root."""
        nodes: list[Node] = []
        node = link.receiver
        while node is not None:
            nodes.append(node)
            inner = self.chain_link(node)
            node = inner.receiver if inner is not None else None
        return nodes

    def _parent_side(self, node: Node) -> list[ChainLink]:
        """The links after ``node``, nearest first, through the builder's ``build()``."""
        links: list[ChainLink] = []
        parent = self.chain_parent(node)
        while parent is not None:
            link = self.chain_link(parent)
            if link is None:
                break
            links.append(link)
            if link.name == _CHAIN_END:
                break
            parent = self.chain_parent(parent)
        return links

    def _link_verb(self, link: ChainLink) -> str | None:
        """``.post(body)``, ``.GET()`` or ``.method("PATCH", p)`` -> the verb."""
        if link.name == "method":
            verb = normalize_method(self._text(link.args[0])) if link.args else None
            return verb if verb != "ALL" else None
        if link.name.lower() in _CHAIN_VERBS and link.name in (link.name.lower(), link.name.upper()):
            return link.name.upper()
        return None

    def _webclient_verb(self, node: Node) -> str | None:
        """A WebClient verb link: ``.get()`` takes no argument, ``.method(HttpMethod.X)``."""
        link = self.chain_link(node)
        if link is None or (link.name != "method" and link.args) or link.name != link.name.lower():
            return None
        return self._link_verb(link)

    def _starts_at_a_client(self, before: list[Node]) -> bool:
        """A WebClient chain runs on a client: ``supplier.get().uri(u)`` does not.

        The root's simple name names a client, or the chain builds one itself
        (``WebClient.create(...)`` / ``WebClient.builder()``). A root bound to a
        WebClient built with a base URL is one too; the caller checks that first.
        """
        if not before:
            return False
        if "client" in self._text(before[-1]).split(".")[-1].lower():
            return True
        return any(
            (link := self.chain_link(node)) is not None
            and link.name in ("create", "builder")
            and _named(self._text(link.receiver), "WebClient")
            for node in before
        )

    def _is_http_request_builder(self, node: Node) -> bool:
        link = self.chain_link(node)
        return (
            link is not None
            and link.name == "newBuilder"
            and not link.args
            and _named(self._text(link.receiver), "HttpRequest")
        )

    def _constructs(self, node: Node, type_name: str) -> bool:
        built = self.construction(node)
        return built is not None and _named(built[0], type_name)

    def _uri_argument(self, node: Node) -> Node:
        """``u`` of ``URI.create(u)`` / ``new URI(u)``; any other node as it is."""
        built = self.construction(node)
        if built is not None and _named(built[0], "URI") and len(built[1]) == 1:
            return built[1][0]
        link = self.chain_link(node)
        if (
            link is not None
            and link.name == "create"
            and len(link.args) == 1
            and _named(self._text(link.receiver), "URI")
        ):
            return link.args[0]
        return node

    # --- WebClient base URL -------------------------------------------------

    def _webclient_base(self, before: list[Node], at: Node) -> Node | None:
        """The base URL node the WebClient a chain runs on was built with.

        Read off the chain itself (``WebClient.create(base).get()...``) or, when
        the chain's root is a name, off the value bound to it (``_bound_values``).
        """
        found = self._base_in(before)
        if found is not None or not before:
            return found
        name = self.variable_reference_name(before[-1])
        if name is None:
            return None
        for value in reversed(self._bound_values(name, at)):
            found = self._base_in(self._expression_chain(value))
            if found is not None:
                return found
        return None

    def _base_in(self, nodes: list[Node]) -> Node | None:
        for node in nodes:
            link = self.chain_link(node)
            if link is None or len(link.args) != 1:
                continue
            if link.name == "baseUrl" or (
                link.name == "create" and _named(self._text(link.receiver), "WebClient")
            ):
                return link.args[0]
        return None

    def _expression_chain(self, node: Node) -> list[Node]:
        link = self.chain_link(node)
        return [node] + (self._receiver_side(link) if link is not None else [])

    def _bound_values(self, name: str, at: Node) -> list[Node]:
        """Values bound to ``name`` where the WebClient at ``at`` can come from.

        The enclosing function's own locals first. A parameter of that function
        may be any client, so it binds no base. Otherwise the enclosing type's
        fields and the assignments its members make to them (a constructor's
        ``this.webClient = ...``) - never another type's, nor the file's.
        """
        function: Node | None = at
        while function is not None and function.type not in self.function_node_types:
            function = function.parent
        if function is None:
            return []
        values = [
            value
            for node in self._iter_in_order(function)
            for bound, value in self.bindings(node)
            if bound.split(".")[-1] == name
        ]
        if values:
            return values
        if name in self._parameter_names(function):
            return []
        owner = function.parent
        while owner is not None and owner.type not in self.class_node_types:
            owner = owner.parent
        if owner is None:
            return []
        return [
            value
            for node in self._type_members(owner)
            for bound, value in self.bindings(node)
            if bound.split(".")[-1] == name
        ]

    def _parameter_names(self, function: Node) -> set[str]:
        parameters = self.parameter_list(function)
        names: set[str] = set()
        for parameter in parameters.named_children if parameters is not None else []:
            named = parameter.child_by_field_name("name") or next(
                (c for c in parameter.children if c.type == "identifier"), None
            )
            if named is not None:
                names.add(self._text(named))
        return names

    def _type_members(self, owner: Node) -> list[Node]:
        """``owner``'s field declarations, and assignments in its own members.

        A nested type is another owner; a local declared in a member binds a
        name of that member only, so only assignments count inside a body.
        """
        found: list[Node] = []
        stack = [(child, False) for child in reversed(owner.children)]
        while stack:
            node, in_body = stack.pop()
            if node.type in self.class_node_types:
                continue
            if not in_body or node.type in self.assignment_node_types:
                found.append(node)
            inside = in_body or node.type in self.function_node_types
            stack.extend((child, inside) for child in reversed(node.children))
        return found

def _named(text: str, type_name: str) -> bool:
    """``text`` names ``type_name``, simply or fully qualified."""
    return text == type_name or text.endswith("." + type_name)
