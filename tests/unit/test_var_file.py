"""The var-file reader behind ``link-config set-host --var-file``.

Pure: bytes in, ``VarFilePairs`` out. The format is chosen by the file name and
then by content; the rows come from the configuration tier's own parsers; each
pair is accepted as a host alias or skipped with exactly one reason. A skipped
pair's value never appears in the result.
"""

from __future__ import annotations

import pytest

from lorekeeper.seams.var_file import (
    SkippedPair,
    VarFilePairs,
    read_var_file_pairs,
    var_file_format,
)

NOT_NAME = "not a placeholder variable name"
CREDENTIAL_SHAPED = "secret-shaped variable"
NOT_STRING = "not a string literal"
HOLE = "unresolved hole"
STAND_IN = "template stand-in"
CREDENTIAL = "credential-bearing value (withheld)"
DUPLICATE = "duplicate key, later line wins"
NOT_HOST = "not a hostname or URL"
NOT_PAIR = "not a KEY=value pair"


def _pem(label: str, body: str) -> str:
    """A PEM block assembled at runtime: a literal armor line plus a key-like body would read
    as a real key to secret scanners."""
    return f"-----BEGIN {label}-----\n{body}\n-----END {label}-----"


def _reasons(pairs: VarFilePairs) -> dict[str, str]:
    return {s.key: s.reason for s in pairs.skipped}


def _no_value_in(skipped: list[SkippedPair], *values: str) -> None:
    text = repr(skipped)
    for value in values:
        assert value not in text


# --- format ---------------------------------------------------------------------------


@pytest.mark.parametrize("name, expected", [
    (".env", "dotenv"),
    (".env.local", "dotenv"),
    (".env.example", "dotenv"),
    ("aliases.env", "dotenv"),
    ("prod.tfvars", "hcl"),
    ("prod.tfvars.json", "json"),
])
def test_the_format_follows_the_extension(name: str, expected: str) -> None:
    # Content that would sniff otherwise: the name decides.
    assert var_file_format(name, b"PORT = 8080\n") == expected


def test_an_unknown_name_with_a_brace_first_is_json() -> None:
    assert var_file_format("hosts.txt", b'  \n {"order_url": "http://order"}') == "json"


def test_an_unknown_name_with_an_hcl_body_is_hcl() -> None:
    assert var_file_format("hosts.txt", b'order_url = "http://order-service"\n') == "hcl"


def test_an_unknown_name_with_a_bare_dotenv_body_is_dotenv() -> None:
    assert var_file_format("hosts.txt", b"ORDER_URL=http://order-service\n") == "dotenv"


def test_an_empty_unknown_file_is_dotenv() -> None:
    assert var_file_format("hosts.txt", b"") == "dotenv"


# --- dotenv ---------------------------------------------------------------------------


def _dotenv(text: str, name: str = "aliases.env") -> VarFilePairs:
    return read_var_file_pairs(name, text.encode())


def test_dotenv_accepts_plain_and_exported_quoted_values() -> None:
    pairs = _dotenv(
        "# a comment\n"
        "\n"
        "ORDER_URL=http://order-service\n"
        'export PAYMENT_URL="http://payment:8080"\n'
    )
    assert pairs.format == "dotenv"
    assert pairs.accepted == {"ORDER_URL": "http://order-service",
        "PAYMENT_URL": "http://payment:8080"}
    assert pairs.skipped == []


def test_dotenv_a_single_quoted_hole_is_still_an_unresolved_hole() -> None:
    pairs = _dotenv("BASE='${X}'\n")
    assert pairs.accepted == {}
    assert pairs.skipped == [SkippedPair("BASE", HOLE)]


def test_dotenv_an_expanding_hole_is_unresolved() -> None:
    pairs = _dotenv("API_URL=${HOST}/api\n")
    assert pairs.skipped == [SkippedPair("API_URL", HOLE)]


def test_dotenv_a_mustache_hole_is_unresolved() -> None:
    assert _reasons(_dotenv("API_URL=http://{{host}}/api\n")) == {"API_URL": HOLE}


@pytest.mark.parametrize("line", ["PORT=8080", "RATIO=-1.5", "DEBUG=true", "DEBUG=False"])
def test_dotenv_a_bare_number_or_boolean_is_not_a_string_literal(line: str) -> None:
    pairs = _dotenv(line + "\n")
    assert pairs.accepted == {}
    assert [s.reason for s in pairs.skipped] == [NOT_STRING]


def test_dotenv_a_secret_shaped_variable_is_skipped_without_its_value() -> None:
    pairs = _dotenv("DB_PASSWORD=x-very-secret\n")
    assert pairs.skipped == [SkippedPair("DB_PASSWORD", CREDENTIAL_SHAPED)]
    _no_value_in(pairs.skipped, "x-very-secret")


def test_dotenv_a_configured_deny_key_is_secret_shaped() -> None:
    pairs = read_var_file_pairs("a.env", b"ZORK_HOST=zork-service\n", deny=["zork"])
    assert pairs.skipped == [SkippedPair("ZORK_HOST", CREDENTIAL_SHAPED)]


def test_dotenv_a_credential_bearing_value_is_withheld() -> None:
    pairs = _dotenv("ADMIN_URL=http://u:p@host\n")
    assert pairs.accepted == {}
    assert pairs.skipped == [SkippedPair("ADMIN_URL", CREDENTIAL)]
    assert "p@host" not in repr(pairs)


def test_dotenv_a_configured_deny_key_in_a_value_is_credential_bearing() -> None:
    pairs = read_var_file_pairs("a.env", b"ORDER_URL=http://order/x?zork=abc\n", deny=["zork"])
    assert pairs.skipped == [SkippedPair("ORDER_URL", CREDENTIAL)]
    assert "abc" not in repr(pairs)


@pytest.mark.parametrize("line, key", [("ORDER_URL=<order-url>", "ORDER_URL"),
    ("X=changeme", "X"), ("EMPTY_HOST=", "EMPTY_HOST")])
def test_dotenv_a_template_stand_in_is_skipped(line: str, key: str) -> None:
    assert _dotenv(line + "\n").skipped == [SkippedPair(key, STAND_IN)]


def test_dotenv_a_secret_shaped_key_with_a_stand_in_is_secret_shaped() -> None:
    # Rule 2 runs before rule 5: `TOKEN_URL` is secret-shaped whatever its value.
    assert _dotenv("TOKEN_URL=<token-url>\n").skipped == [
        SkippedPair("TOKEN_URL", CREDENTIAL_SHAPED)]


def test_dotenv_a_template_profile_stand_in_is_skipped() -> None:
    pairs = _dotenv("ORDER_URL=http://order\nX=changeme\n", name=".env.example")
    assert pairs.accepted == {"ORDER_URL": "http://order"}
    assert pairs.skipped == [SkippedPair("X", STAND_IN)]


def test_dotenv_a_key_the_reader_takes_but_is_not_a_variable_name_is_skipped() -> None:
    pairs = _dotenv(".order_url=http://order\nORDER_URL=http://order\n")
    assert pairs.accepted == {"ORDER_URL": "http://order"}
    assert pairs.skipped == [SkippedPair(".order_url", NOT_NAME)]


def test_dotenv_a_line_that_is_not_a_pair_is_reported_by_number_only() -> None:
    pairs = _dotenv("# hosts\n\nbad key=1\nORDER_URL=http://order\n")
    assert pairs.accepted == {"ORDER_URL": "http://order"}
    assert pairs.skipped == [SkippedPair("line 3", NOT_PAIR)]
    assert "bad" not in repr(pairs)


def test_dotenv_a_stray_connection_string_and_base64_line_never_echo_their_text() -> None:
    pairs = _dotenv(
        "ORDER_URL=http://order\n"
        "postgres://admin:hunter2@db/x?sslpassword=zzz\n"
        "TUlJRXZRSUJBREFOQmdrcWhraUc5dzBCQVFFRkFBU0MrL3o\n"
    )
    assert pairs.accepted == {"ORDER_URL": "http://order"}
    assert pairs.skipped == [SkippedPair("line 2", NOT_PAIR), SkippedPair("line 3", NOT_PAIR)]
    text = repr(pairs)
    for fragment in ("postgres", "admin", "hunter2", "sslpassword", "zzz", "TUlJ"):
        assert fragment not in text


def test_dotenv_a_duplicate_key_keeps_the_later_line() -> None:
    pairs = _dotenv("ORDER_URL=http://old\nBILLING_HOST=billing\nORDER_URL=http://new\n")
    assert pairs.accepted == {"BILLING_HOST": "billing", "ORDER_URL": "http://new"}
    assert pairs.skipped == [SkippedPair("ORDER_URL", DUPLICATE)]


def test_dotenv_a_duplicate_whose_later_line_is_refused_writes_neither() -> None:
    # The later line wins even when it is refused: nothing is written for the key.
    pairs = _dotenv("ORDER_URL=http://order\nORDER_URL=8080\n")
    assert pairs.accepted == {}
    assert pairs.skipped == [SkippedPair("ORDER_URL", DUPLICATE),
        SkippedPair("ORDER_URL", NOT_STRING)]


PEM = 'CERT="line1\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC==\nend"\n'


def test_dotenv_a_multi_line_value_is_one_pair_and_not_a_host() -> None:
    pairs = _dotenv(PEM + "ORDER_URL=http://order\n")
    assert pairs.accepted == {"ORDER_URL": "http://order"}
    assert pairs.skipped == [SkippedPair("CERT", NOT_HOST)]
    text = repr(pairs)
    assert "MIIEvQ" not in text and "line1" not in text


@pytest.mark.parametrize("line", ['ORDER_URL="order service"', "ORDER_URL='a\tb'"])
def test_dotenv_a_value_with_whitespace_is_not_a_host(line: str) -> None:
    assert _dotenv(line + "\n").skipped == [SkippedPair("ORDER_URL", NOT_HOST)]


@pytest.mark.parametrize("line, key", [
    ("MIIEvQIBADANBgkqhkiG9w0BAQEFAASC==", "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC"),
    ("ORDER_URL==", "ORDER_URL"),
])
def test_dotenv_a_value_with_no_letter_or_digit_is_not_a_host(line: str, key: str) -> None:
    pairs = _dotenv(line + "\n")
    assert pairs.accepted == {}
    assert pairs.skipped == [SkippedPair(key, NOT_HOST)]


def test_dotenv_a_padded_value_beside_a_host_is_skipped_alone() -> None:
    pairs = _dotenv("X=order-service\nY= =\n")
    assert pairs.accepted == {"X": "order-service"}
    assert pairs.skipped == [SkippedPair("Y", NOT_HOST)]


def test_hcl_a_value_with_whitespace_is_not_a_host() -> None:
    pairs = read_var_file_pairs("prod.tfvars", b'order_url = "order service"\n')
    assert pairs.skipped == [SkippedPair("order_url", NOT_HOST)]


def test_whitespace_is_ruled_before_a_hole() -> None:
    assert _dotenv('ORDER_URL="${HOST} x"\n').skipped == [SkippedPair("ORDER_URL", NOT_HOST)]


def test_dotenv_rules_apply_in_order_one_reason_each() -> None:
    # Secret-shaped wins over not-a-string; a hole wins over a stand-in.
    pairs = _dotenv("API_TOKEN=8080\nORDER_URL=<${HOST}>\n")
    assert pairs.skipped == [SkippedPair("API_TOKEN", CREDENTIAL_SHAPED),
        SkippedPair("ORDER_URL", HOLE)]


# --- hcl ------------------------------------------------------------------------------


def test_hcl_accepts_a_string_and_skips_every_non_string() -> None:
    pairs = read_var_file_pairs("prod.tfvars", (
        b"# a comment\n"
        b'order_url = "http://order-service"\n'
        b"port = 8080\n"
        b"debug = true\n"
        b'hosts = ["a"]\n'
        b'm = { a = "b" }\n'
        b"x = var.y\n"
        b't = "${var.z}"\n'
        b"n = null\n"
    ))
    assert pairs.format == "hcl"
    assert pairs.accepted == {"order_url": "http://order-service"}
    assert pairs.skipped == [SkippedPair(k, NOT_STRING)
        for k in ("port", "debug", "hosts", "m", "x", "t", "n")]


def test_hcl_a_tfvars_example_stand_in_is_skipped() -> None:
    pairs = read_var_file_pairs("prod.tfvars.example",
        b'order_url = "http://order"\norder_host = "<password>"\n')
    assert pairs.format == "hcl"
    assert pairs.accepted == {"order_url": "http://order"}
    assert pairs.skipped == [SkippedPair("order_host", STAND_IN)]


def test_hcl_a_secret_and_a_credential_are_skipped_without_their_values() -> None:
    pairs = read_var_file_pairs("prod.tfvars",
        b'db_password = "hunter2"\nadmin_url = "http://admin:hunter3@host"\n')
    assert pairs.skipped == [SkippedPair("db_password", CREDENTIAL_SHAPED),
        SkippedPair("admin_url", CREDENTIAL)]
    assert "hunter2" not in repr(pairs) and "hunter3" not in repr(pairs)


def test_hcl_a_syntax_error_raises_value_error() -> None:
    with pytest.raises(ValueError):
        read_var_file_pairs("prod.tfvars", b'order_url = "unterminated\n')


# --- json -----------------------------------------------------------------------------


def test_json_accepts_a_string_and_skips_a_number_and_a_list() -> None:
    pairs = read_var_file_pairs("prod.tfvars.json",
        b'{"order_url": "http://order-service", "port": 8080, "tags": ["a"]}')
    assert pairs.format == "json"
    assert pairs.accepted == {"order_url": "http://order-service"}
    assert pairs.skipped == [SkippedPair("port", NOT_STRING), SkippedPair("tags", NOT_STRING)]


def test_json_a_non_object_root_raises_value_error() -> None:
    with pytest.raises(ValueError):
        read_var_file_pairs("prod.tfvars.json", b"[1,2]")


def test_json_a_credential_is_skipped_without_its_value() -> None:
    pairs = read_var_file_pairs("x.tfvars.json", b'{"admin_url": "https://u:s3cr3t@host"}')
    assert pairs.skipped == [SkippedPair("admin_url", CREDENTIAL)]
    assert "s3cr3t" not in repr(pairs)


# --- no skipped value anywhere ---------------------------------------------------------


def test_no_skipped_value_appears_in_any_skipped_pair() -> None:
    values = ["x-very-secret", "u:p@host", "8080", "<order-url>", "changeme", "${HOST}/api"]
    pairs = _dotenv(
        "DB_PASSWORD=x-very-secret\n"
        "ADMIN_URL=http://u:p@host\n"
        "PORT=8080\n"
        "ORDER_URL=<order-url>\n"
        "X=changeme\n"
        "API_URL=${HOST}/api\n"
    )
    assert pairs.accepted == {}
    assert len(pairs.skipped) == 6
    _no_value_in(pairs.skipped, *values)


# --- key material; JSON keys by position -----------------------------------------------


def test_a_pem_value_under_a_non_secret_key_is_skipped_without_a_fragment() -> None:
    pairs = _dotenv(f'SSL_CERT_HOST="{_pem("PRIVATE KEY", "bm90LWEtcmVhbC1rZXk=")}"\n')
    assert pairs.accepted == {}
    assert pairs.skipped == [SkippedPair("SSL_CERT_HOST", NOT_HOST)]
    text = repr(pairs)
    for fragment in ("bm90L", "BEGIN", "PRIVATE"):
        assert fragment not in text


def test_a_json_key_that_is_not_a_variable_name_is_reported_by_position() -> None:
    pairs = read_var_file_pairs("x.tfvars.json",
        b'{"postgres://admin:hunter2@db/x": "h", "\\u001b[2J": "h", "order_url": "http://o"}')
    assert pairs.accepted == {"order_url": "http://o"}
    assert pairs.skipped == [SkippedPair("pair 1", NOT_NAME), SkippedPair("pair 2", NOT_NAME)]
    text = repr(pairs)
    assert "hunter2" not in text and "postgres" not in text
    assert "\x1b" not in text and "\\x1b" not in text and "[2J" not in text
