"""Tests for client call detection."""

import pytest
from lorekeeper.cross_repo.client_detector import (ClientCall,
    ClientCallDetector,
    extract_path_from_url,
    extract_placeholder_from_url,
    extract_service_from_url,
    render_http_target,
)
from lorekeeper.models.schema import CrossRepoEdge, HttpMatch


def test_requests_get_detection():
    """Test requests.get() detection."""
    source = """
import requests

def fetch_user(user_id):
    url = 'http://user-service/api/users/123'
    response = requests.get(url)
    return response.json()

def fetch_user_direct():
    response = requests.get('http://user-service/api/users/123')
    return response.json()
"""
    detector = ClientCallDetector()
    calls = detector.detect_calls_in_file(
        "client.py", "service1", source, "python", ""
    )

    assert len(calls) >= 1
    call = calls[0]
    assert call.method == 'GET'
    assert 'user-service' in call.url_pattern
    assert call.client_type == 'requests'


def test_requests_post_detection():
    """Test requests.post() detection."""
    source = """
import requests

def create_order(order_data):
    response = requests.post('http://order-service/api/orders', json=order_data)
    return response.json()
"""
    detector = ClientCallDetector()
    calls = detector.detect_calls_in_file(
        "client.py", "service1", source, "python", ""
    )

    assert len(calls) >= 1
    call = calls[0]
    assert call.method == 'POST'
    assert 'order-service' in call.url_pattern


def test_fetch_detection():
    """Test JavaScript fetch() detection."""
    source = """
async function getUsers() {
    const response = await fetch('http://user-service/api/users');
    return response.json();
}

function getUsersSync() {
    fetch('http://user-service/api/users', {method: 'GET'});
}
"""
    detector = ClientCallDetector()
    calls = detector.detect_calls_in_file(
        "client.js", "service1", source, "javascript", ""
    )

    assert len(calls) >= 1
    call = calls[0]
    assert 'user-service' in call.url_pattern
    assert call.client_type == 'fetch'


def test_axios_detection():
    """Test axios detection."""
    source = """
import axios from 'axios';

async function createUser(userData) {
    const response = await axios.post('http://user-service/api/users');
    return response.data;
}

function getUser() {
    axios.get('http://user-service/api/users/123');
}
"""
    detector = ClientCallDetector()
    calls = detector.detect_calls_in_file(
        "client.js", "service1", source, "javascript", ""
    )

    assert len(calls) >= 1
    # Check for POST call
    post_calls = [c for c in calls if c.method == 'POST']
    assert len(post_calls) >= 1
    assert 'user-service' in post_calls[0].url_pattern
    assert post_calls[0].client_type == 'axios'


def test_extract_service_from_url():
    """Test service name extraction from URLs."""
    assert extract_service_from_url('http://payment-service/api/pay') == 'payment-service'
    assert extract_service_from_url('https://user-service/api/users') == 'user-service'
    assert extract_service_from_url('http://localhost:8080/api') is None
    assert extract_service_from_url('http://127.0.0.1/api') is None
    assert extract_service_from_url('/api/users') is None


def test_extract_service_from_url_rejects_whole_loopback_range():
    """Loopback is classified, not enumerated: the whole 127/8 and IPv6-mapped forms."""
    assert extract_service_from_url('http://127.0.0.2:8080/api') is None
    assert extract_service_from_url('http://[::ffff:127.0.0.1]:8080/api') is None
    assert extract_service_from_url('http://[::1]:8080/api') is None
    assert extract_service_from_url('http://0.0.0.0:8080/api') is None
    assert extract_service_from_url('http://orders-service:8080/api') == 'orders-service'


def test_extract_path_from_url():
    """Test path extraction from URLs."""
    assert extract_path_from_url('http://service/api/users') == '/api/users'
    assert extract_path_from_url('/api/users') == '/api/users'
    assert extract_path_from_url('https://service/api/v1/orders') == '/api/v1/orders'


def test_multiple_calls_in_function():
    """Test detection of multiple calls in one function."""
    source = """
import requests

def sync_data():
    users = requests.get('http://user-service/api/users')
    orders = requests.get('http://order-service/api/orders')
    return users, orders
"""
    detector = ClientCallDetector()
    calls = detector.detect_calls_in_file(
        "sync.py", "service1", source, "python", ""
    )

    assert len(calls) == 2
    services = {extract_service_from_url(call.url_pattern) for call in calls}
    assert 'user-service' in services
    assert 'order-service' in services


# --- a placeholder host is kept as the hole it is ----------------------------


@pytest.mark.parametrize("url, placeholder", [
    ("http://${ORDER_SERVICE_URL}/api/x", "${ORDER_SERVICE_URL}"),
    # Case is kept: a hostname is case-insensitive, a variable name is not, so the
    # hole is read off the raw text and never through urlsplit's lowercasing.
    ("https://$OrderHost:8080/api/x", "$OrderHost"),
    ("http://{url}/p", "{url}"),
    ("http://${ORDER_HOST:ts-order}/p", "${ORDER_HOST:ts-order}"),
    ("http://ts-{name}-service/p", "ts-{name}-service"),
    # A URL that *begins* with a hole has a placeholder host - the dominant shape
    # the AST pass emits when the base URL came from an unresolvable name.
    ("{url}/p", "{url}"),
    ("{expr}", "{expr}"),
    ("${X}/p", "${X}"),
    ("$X/p", "$X"),
    # No hole in the host position: a literal, a relative path, local, an IP.
    ("http://payment-service/api/{id}", None),
    ("/api/users/{id}", None),
    ("api/users", None),
    ("http://localhost:8080/api", None),
    ("http://10.0.0.4/api", None),
    ("ftp://{x}/file", None),
    ("", None),
])
def test_placeholder_is_the_hole_the_host_position_held(url, placeholder):
    assert extract_placeholder_from_url(url) == placeholder
    if placeholder is not None:
        # The identity contract is untouched: a placeholder is still not a name.
        assert extract_service_from_url(url) is None


@pytest.mark.parametrize("url, placeholder, variable, path", [
    ("http://${ORDER_SERVICE_URL}/api/x", "${ORDER_SERVICE_URL}", "ORDER_SERVICE_URL", "/api/x"),
    ("http://{url}/p", "{url}", "url", "/p"),
    ("{url}/p", "{url}", "url", "{url}/p"),
    ("{expr}", "{expr}", None, "{expr}"),
    ("${X}/p", "${X}", "X", "${X}/p"),
    ("$X/p", "$X", "X", "$X/p"),
    ("http://payment-service/api/pay", None, None, "/api/pay"),
    ("/api/users", None, None, "/api/users"),
])
def test_to_match_keeps_the_placeholder_and_names_its_variable(url, placeholder, variable, path):
    match = ClientCall("sp", "a.b", "GET", url, "f.py", 1, "requests").to_match()

    assert match.placeholder == placeholder
    assert match.variable == variable
    assert match.path == path
    if placeholder is not None:
        assert match.service is None


@pytest.mark.parametrize("url", [
    "http://${ORDER_SERVICE_URL}/api/x",
    "http://{url}/p",
    "http://{url}:8080/p",
    # The `:default` form's path goes through urlsplit in extract_path_from_url,
    # and a partly templated host is kept whole: both must still round-trip.
    "http://${ORDER_HOST:ts-order}/p",
    "http://ts-{name}-service/p",
    "{url}/p",
    "{expr}",
    "${X}/p",
    "$X/p",
    "http://payment-service/api/pay",
    "/api/relative",
    "http://localhost:8080/api",
])
def test_a_placeholder_match_round_trips_through_its_render(url):
    """``to_match(from_edge(e)) == e.match`` for every placeholder form.

    The render is the re-link input, so a placeholder lost on the way back would
    turn an unresolved seam into a bare relative path on the first reconcile.
    """
    match = ClientCall("sp", "a.b", "GET", url, "f.py", 1, "requests").to_match()
    edge = CrossRepoEdge(from_id="sp::a.b", to_id=None, edge_type="CALLS_REMOTE",
        match=match, confidence=0.0, source="ast",
    )

    rebuilt = ClientCall.from_edge("sp", edge)

    assert rebuilt is not None
    assert rebuilt.to_match() == match, render_http_target(match)


def test_a_match_persisted_before_the_field_existed_is_a_literal_host_match():
    """Every shard in the store predates `placeholder`; they must still parse."""
    legacy = HttpMatch.model_validate_json(
        '{"mechanism": "http", "service": null, "method": "GET", "path": "/api/x"}'
    )

    assert legacy.placeholder is None
    assert legacy.variable is None
    assert render_http_target(legacy) == "/api/x"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


@pytest.mark.parametrize("url, path", [
    # A `:default` that is itself a URL: the hole holds a `://` and a `/`, which a
    # plain urlsplit read as the end of the authority (`//d}/p`), growing on re-link.
    ("http://${X:http://d}/p", "/p"),
    ("http://${X:http://d}/p?q=1#f", "/p"),
    ("http://${X:http://d}", "/"),
    ("http://{a/b}/p", "/p"),
])
def test_the_path_after_a_hole_holding_a_slash_is_the_path(url, path):
    assert extract_path_from_url(url) == path
    match = ClientCall("sp", "a.b", "GET", url, "f.py", 1, "requests").to_match()
    edge = CrossRepoEdge(from_id="sp::a.b", to_id=None, edge_type="CALLS_REMOTE",
        match=match, confidence=0.0, source="ast",
    )
    # And it is stable: re-linking off the shard twice yields the same contract.
    once = ClientCall.from_edge("sp", edge)
    assert once is not None and once.to_match() == match
    again = ClientCall.from_edge("sp", edge.model_copy(update={"match": once.to_match()}))
    assert again is not None and again.to_match() == match


