"""CLI tests for the ``link-config`` command group.

Three subcommands, the approved contract exactly: show, set-host, unset-host,
each taking the hyperspace as a required ``--hyperspace`` option; set-host also
bulk-loads a ``.env`` or tfvars file with ``--var-file``.
Each is a read-modify-write of ``hyperspaces/<id>/link_config.json`` via
storage.read_link_config / write_link_config. The load-bearing invariants are
that the table holds identities only - a secret-shaped variable or a value
carrying a credential is refused, and a refused value is never echoed - and
that an unknown hyperspace is a hard error, as in ``doc-config``.

The idiom mirrors test_doc_config_command.py: FakeStore substituted for
S3Storage via monkeypatch, CliRunner invokes the CLI, assertions probe the
stored objects and exit codes rather than Rich markup.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner, Result

from lorekeeper import cli as cli_module
from lorekeeper.cli import cli
from lorekeeper.models.placeholders import is_hole_variable_name
from lorekeeper.models.schema import Hyperspace, HyperspaceLinkConfig
from lorekeeper.storage.s3_storage import MalformedLinkConfig

KEY = "hyperspaces/shop/link_config.json"


class FakeStore:
    """In-memory double for the methods the link-config group calls."""

    def __init__(self) -> None:
        self.objects: dict[str, Any] = {}

    def read_hyperspace(self, hyperspace_id: str) -> Hyperspace | None:
        raw = self.objects.get(f"hyperspaces/{hyperspace_id}.json")
        return raw if isinstance(raw, Hyperspace) else None

    def write_hyperspace(self, hyperspace: Hyperspace) -> str:
        key = f"hyperspaces/{hyperspace.id}.json"
        self.objects[key] = hyperspace
        return key

    def list_hyperspaces(self) -> list[str]:
        # The real listers' rule: only a top-level `<id>.json` is a hyperspace.
        names = [k[len("hyperspaces/"):] for k in self.objects if k.startswith("hyperspaces/")]
        return sorted(n[:-len(".json")] for n in names if n.endswith(".json") and "/" not in n)

    # Held as JSON text, as the real backends hold it, so a test can store a
    # malformed object; the strict/lenient split is the real readers'.
    def write_link_config(self, config: HyperspaceLinkConfig) -> str:
        key = f"hyperspaces/{config.hyperspace_id}/link_config.json"
        self.objects[key] = config.model_dump_json()
        return key

    def read_link_config(self, hyperspace_id: str, *, strict: bool = False
    ) -> HyperspaceLinkConfig | None:
        key = f"hyperspaces/{hyperspace_id}/link_config.json"
        raw = self.objects.get(key)
        if raw is None:
            return None
        try:
            return HyperspaceLinkConfig.model_validate_json(raw)
        except ValueError as e:
            if strict:
                raise MalformedLinkConfig(key, type(e).__name__) from None
            return None


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> FakeStore:
    fake = FakeStore()
    monkeypatch.setenv("LOREKEEPER_AWS_REGION", "us-east-1")
    monkeypatch.setenv("LOREKEEPER_S3_KB_BUCKET", "test-bucket")
    monkeypatch.setattr(cli_module, "S3Storage", lambda **_kwargs: fake)
    # model_validate: the schema's `Field(None)` defaults read as required to mypy.
    fake.write_hyperspace(Hyperspace.model_validate({"id": "shop", "name": "shop"}))
    return fake


def _run(*args: str) -> Result:
    return CliRunner().invoke(cli, ["link-config", *args])


def _hosts(store: FakeStore) -> dict[str, str] | None:
    raw = store.objects.get(KEY)
    return dict(HyperspaceLinkConfig.model_validate_json(raw).hosts) if raw is not None else None


# --- the variable-name grammar ----------------------------------------------------------


@pytest.mark.parametrize("name", ["ORDER_SERVICE_URL", "this.apiBaseUrl", "__ENV.API_URL",
    "order-service.url"])
def test_a_hole_variable_name_is_accepted(name: str) -> None:
    assert is_hole_variable_name(name)


@pytest.mark.parametrize("name", ["", "A=B", "A B", "{url}", "${URL}", "a/b", "1ABC",
    "URL:default"])
def test_anything_else_is_not_a_hole_variable_name(name: str) -> None:
    assert not is_hole_variable_name(name)


# --- set-host / show --------------------------------------------------------------------


def test_set_then_show_round_trips_sorted(store: FakeStore) -> None:
    first = _run("set-host", "--hyperspace", "shop", "ORDER_URL", "http://order-service:8080")
    assert first.exit_code == 0, first.output
    assert f"host alias ORDER_URL written to {KEY}" in first.output
    second = _run("set-host", "--hyperspace", "shop", "BILLING_HOST", "billing-service")
    assert second.exit_code == 0, second.output
    assert _hosts(store) == {"ORDER_URL": "http://order-service:8080",
        "BILLING_HOST": "billing-service"}

    shown = _run("show", "--hyperspace", "shop")
    assert shown.exit_code == 0, shown.output
    lines = [line.strip() for line in shown.output.splitlines() if line.strip()]
    assert lines == ["BILLING_HOST = billing-service", "ORDER_URL = http://order-service:8080"]


def test_set_host_overwrites_an_existing_variable(store: FakeStore) -> None:
    assert _run("set-host", "--hyperspace", "shop", "ORDER_URL", "old-host").exit_code == 0
    assert _run("set-host", "--hyperspace", "shop", "ORDER_URL", "new-host").exit_code == 0
    assert _hosts(store) == {"ORDER_URL": "new-host"}


def test_set_host_accepts_a_dotted_member_variable(store: FakeStore) -> None:
    result = _run("set-host", "--hyperspace", "shop", "this.apiBaseUrl", "https://api-gateway")
    assert result.exit_code == 0, result.output
    assert _hosts(store) == {"this.apiBaseUrl": "https://api-gateway"}


def test_set_host_refuses_a_secret_shaped_variable(store: FakeStore) -> None:
    result = _run("set-host", "--hyperspace", "shop", "DB_PASSWORD", "db-host")
    assert result.exit_code == 1
    assert "'DB_PASSWORD' is secret-shaped" in result.output
    assert "never secrets" in result.output
    assert _hosts(store) is None


def test_set_host_refuses_a_value_carrying_a_credential_without_echoing_it(
    store: FakeStore,
) -> None:
    result = _run("set-host", "--hyperspace", "shop", "ORDER_URL", "http://u:p@host/x")
    assert result.exit_code == 1
    assert "the value for 'ORDER_URL' carries a credential and was refused" in result.output
    assert "p@host" not in result.output
    assert "u:p" not in result.output
    assert _hosts(store) is None


def test_set_host_refuses_a_variable_that_is_not_a_placeholder_name(store: FakeStore) -> None:
    result = _run("set-host", "--hyperspace", "shop", "A=B", "host")
    assert result.exit_code == 1
    assert "'A=B' is not a placeholder variable name" in result.output
    assert _hosts(store) is None


def test_a_refused_variable_is_printed_literally_not_as_markup(store: FakeStore) -> None:
    result = _run("set-host", "--hyperspace", "shop", "[red]X", "host")
    assert result.exit_code == 1
    assert "'[red]X' is not a placeholder variable name" in result.output


@pytest.mark.parametrize("args", [
    ("show", "--hyperspace", "ghost"),
    ("set-host", "--hyperspace", "ghost", "ORDER_URL", "host"),
    ("unset-host", "--hyperspace", "ghost", "ORDER_URL"),
])
def test_an_unknown_hyperspace_exits_1(store: FakeStore, args: tuple) -> None:
    result = _run(*args)
    assert result.exit_code == 1
    assert "no hyperspace 'ghost'" in result.output
    assert "hyperspaces/ghost/link_config.json" not in store.objects


def test_a_written_link_config_is_not_listed_as_a_hyperspace(store: FakeStore) -> None:
    assert _run("set-host", "--hyperspace", "shop", "ORDER_URL", "host").exit_code == 0
    assert store.list_hyperspaces() == ["shop"]


# --- unset-host / show on empty ---------------------------------------------------------


def test_unset_host_removes_the_alias(store: FakeStore) -> None:
    assert _run("set-host", "--hyperspace", "shop", "ORDER_URL", "order-host").exit_code == 0
    assert _run("set-host", "--hyperspace", "shop", "BILLING_HOST", "billing-host").exit_code == 0
    result = _run("unset-host", "--hyperspace", "shop", "ORDER_URL")
    assert result.exit_code == 0, result.output
    assert f"host alias ORDER_URL removed from {KEY}" in result.output
    assert _hosts(store) == {"BILLING_HOST": "billing-host"}
    shown = _run("show", "--hyperspace", "shop")
    assert "ORDER_URL" not in shown.output
    assert "BILLING_HOST = billing-host" in shown.output


def test_unset_host_of_a_missing_alias_exits_1(store: FakeStore) -> None:
    assert _run("set-host", "--hyperspace", "shop", "BILLING_HOST", "billing-host").exit_code == 0
    result = _run("unset-host", "--hyperspace", "shop", "ORDER_URL")
    assert result.exit_code == 1
    assert "no alias for 'ORDER_URL'" in result.output
    assert _hosts(store) == {"BILLING_HOST": "billing-host"}


def test_unset_host_with_no_table_at_all_exits_1(store: FakeStore) -> None:
    result = _run("unset-host", "--hyperspace", "shop", "ORDER_URL")
    assert result.exit_code == 1
    assert "no alias for 'ORDER_URL'" in result.output
    assert KEY not in store.objects


def test_show_on_an_empty_table_prints_the_no_aliases_line(store: FakeStore) -> None:
    result = _run("show", "--hyperspace", "shop")
    assert result.exit_code == 0, result.output
    assert "no host aliases for shop" in result.output
    store.write_link_config(HyperspaceLinkConfig(hyperspace_id="shop"))
    assert "no host aliases for shop" in _run("show", "--hyperspace", "shop").output


# --- a malformed stored table is reported, never replaced -------------------------------


MALFORMED = '{"hyperspace_id": "shop", "hosts": ["ORDER_URL"]}'


@pytest.mark.parametrize("args", [
    ("show", "--hyperspace", "shop"),
    ("set-host", "--hyperspace", "shop", "ORDER_URL", "order-host"),
    ("unset-host", "--hyperspace", "shop", "ORDER_URL"),
])
def test_a_malformed_table_exits_1_and_is_left_untouched(store: FakeStore, args: tuple) -> None:
    store.objects[KEY] = MALFORMED
    result = _run(*args)
    assert result.exit_code == 1
    assert f"Error: {KEY} is malformed; fix or delete it before writing" in result.output
    assert store.objects[KEY] == MALFORMED


# --- an unexpected failure never echoes the exception text -----------------------------


class _Boom(Exception):
    pass


@pytest.mark.parametrize("args", [
    ("show", "--hyperspace", "shop"),
    ("set-host", "--hyperspace", "shop", "ORDER_URL", "order-host"),
    ("unset-host", "--hyperspace", "shop", "ORDER_URL"),
])
def test_an_unexpected_failure_prints_a_fixed_message_not_the_exception(
    store: FakeStore, monkeypatch: pytest.MonkeyPatch, args: tuple,
) -> None:
    def explode(*_a: Any, **_k: Any) -> None:
        raise _Boom("leaked-detail")
    monkeypatch.setattr(store, "read_link_config", explode)
    result = _run(*args)
    assert result.exit_code == 1
    assert "Error:" in result.output
    assert "leaked-detail" not in result.output


# --- the contract -----------------------------------------------------------------------


def test_the_group_lists_exactly_the_three_commands() -> None:
    group = cli.commands["link-config"]
    assert sorted(group.commands) == ["set-host", "show", "unset-host"]  # type: ignore[attr-defined]
    help_text = CliRunner().invoke(cli, ["link-config", "--help"]).output
    for name in ("show", "set-host", "unset-host"):
        assert name in help_text


# --- a hand-edited credential-bearing entry is withheld; deny_keys are honoured ---------


def test_show_withholds_a_hand_edited_credential_bearing_value(store: FakeStore) -> None:
    store.write_link_config(HyperspaceLinkConfig(hyperspace_id="shop", hosts={
        "ORDER_URL": "http://admin:hunter2@order-service:8080", "BILLING_HOST": "billing"}))
    shown = _run("show", "--hyperspace", "shop")
    assert shown.exit_code == 0, shown.output
    assert "hunter2" not in shown.output and "admin:" not in shown.output
    assert "ORDER_URL = <withheld: credential-bearing>" in shown.output
    assert "BILLING_HOST = billing" in shown.output


def test_set_host_refuses_a_value_matching_only_a_configured_deny_key(
    store: FakeStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lorekeeper.models.config import SeamsConfig

    value = "http://order-host/x?zork=abc"
    assert _run("set-host", "--hyperspace", "shop", "ORDER_URL", value).exit_code == 0  # no deny key yet
    seams = SeamsConfig.model_validate({"deny_keys": ["zork"]})
    real = cli_module.LorekeeperConfig
    monkeypatch.setattr(cli_module, "LorekeeperConfig",
        lambda *a, **k: real(*a, **k).model_copy(update={"seams": seams}))
    result = _run("set-host", "--hyperspace", "shop", "BILLING_URL", value)
    assert result.exit_code == 1
    assert "the value for 'BILLING_URL' carries a credential and was refused" in result.output
    assert _hosts(store) == {"ORDER_URL": value}


# --- --hyperspace is required ----------------------------------------------------------


@pytest.mark.parametrize("args", [
    ("show",),
    ("set-host", "ORDER_URL", "host"),
    ("unset-host", "ORDER_URL"),
    ("show", "shop"),
])
def test_a_verb_without_the_hyperspace_option_is_a_usage_error(
    store: FakeStore, args: tuple,
) -> None:
    result = _run(*args)
    assert result.exit_code == 2, result.output
    assert KEY not in store.objects


# --- set-host --var-file ---------------------------------------------------------------


MIXED_ENV = (
    "# order and payment hosts\n"
    "ORDER_URL=http://order-service\n"
    "DB_PASSWORD=hunter2\n"
    "ADMIN_URL=http://admin:s3cr3t@admin-host\n"
    "\n"
    'export PAYMENT_URL="http://payment:8080"\n'
    "PORT=8080\n"
)


@pytest.fixture
def cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # A relative --var-file resolves against the working directory.
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _load(name: str, content: str, *extra: str) -> Result:
    Path(name).write_text(content)
    return _run("set-host", "--hyperspace", "shop", "--var-file", name, *extra)


def _lines(result: Result) -> list[str]:
    return [line.strip() for line in result.output.splitlines() if line.strip()]


def test_var_file_loads_a_dotenv_file(store: FakeStore, cwd: Path) -> None:
    result = _load("aliases.env", MIXED_ENV)
    assert result.exit_code == 0, result.output
    assert _hosts(store) == {"ORDER_URL": "http://order-service",
        "PAYMENT_URL": "http://payment:8080"}
    assert _lines(result) == [
        "skipped DB_PASSWORD: secret-shaped variable",
        "skipped ADMIN_URL: credential-bearing value (withheld)",
        "skipped PORT: not a string literal",
        "written 2, skipped 3 (dotenv)",
        f"✓ host aliases written to {KEY}",
        "ORDER_URL = http://order-service",
        "PAYMENT_URL = http://payment:8080",
    ]
    assert "hunter2" not in result.output
    assert "s3cr3t" not in result.output and "admin:" not in result.output


def test_var_file_loads_an_hcl_tfvars_file(store: FakeStore, cwd: Path) -> None:
    result = _load("prod.tfvars", 'order_url = "http://order-service"\nport = 8080\n')
    assert result.exit_code == 0, result.output
    assert _hosts(store) == {"order_url": "http://order-service"}
    assert _lines(result) == [
        "skipped port: not a string literal",
        "written 1, skipped 1 (hcl)",
        f"✓ host aliases written to {KEY}",
        "order_url = http://order-service",
    ]


def test_var_file_loads_a_json_tfvars_file(store: FakeStore, cwd: Path) -> None:
    result = _load("prod.tfvars.json", '{"order_url": "http://order-service", "port": 8080}')
    assert result.exit_code == 0, result.output
    assert _hosts(store) == {"order_url": "http://order-service"}
    assert _lines(result) == [
        "skipped port: not a string literal",
        "written 1, skipped 1 (json)",
        f"✓ host aliases written to {KEY}",
        "order_url = http://order-service",
    ]


def test_var_file_with_every_pair_skipped_writes_nothing(store: FakeStore, cwd: Path) -> None:
    result = _load("aliases.env", "PORT=8080\nDB_PASSWORD=hunter2\n")
    assert result.exit_code == 0, result.output
    assert KEY not in store.objects
    assert _lines(result) == [
        "skipped PORT: not a string literal",
        "skipped DB_PASSWORD: secret-shaped variable",
        "written 0, skipped 2 (dotenv)",
        "nothing written",
        "no host aliases for shop",
    ]
    assert "hunter2" not in result.output


def test_var_file_merges_into_the_existing_table(store: FakeStore, cwd: Path) -> None:
    store.write_link_config(HyperspaceLinkConfig(hyperspace_id="shop", hosts={
        "BILLING_HOST": "billing", "ORDER_URL": "http://old-order"}))
    result = _load("aliases.env", "ORDER_URL=http://order-service\n")
    assert result.exit_code == 0, result.output
    assert _hosts(store) == {"BILLING_HOST": "billing", "ORDER_URL": "http://order-service"}
    assert _lines(result)[-2:] == ["BILLING_HOST = billing", "ORDER_URL = http://order-service"]


@pytest.mark.parametrize("extra", [("ORDER_URL", "host"), ("ORDER_URL",)])
def test_var_file_with_positionals_is_a_usage_error(
    store: FakeStore, cwd: Path, extra: tuple,
) -> None:
    result = _load("aliases.env", "ORDER_URL=http://order-service\n", *extra)
    assert result.exit_code == 2, result.output
    assert "give VARIABLE VALUE, or --var-file PATH, not both" in result.output
    assert KEY not in store.objects


@pytest.mark.parametrize("args", [("ORDER_URL",), ()])
def test_set_host_with_one_positional_or_none_is_a_usage_error(
    store: FakeStore, args: tuple,
) -> None:
    result = _run("set-host", "--hyperspace", "shop", *args)
    assert result.exit_code == 2, result.output
    assert "give VARIABLE VALUE, or --var-file PATH, not both" in result.output
    assert KEY not in store.objects


def test_var_file_with_a_malformed_table_exits_1_before_reading_the_file(
    store: FakeStore, cwd: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store.objects[KEY] = MALFORMED
    read: list[str] = []
    real = Path.read_bytes
    def spy(self: Path) -> bytes:
        read.append(self.name)
        return real(self)
    monkeypatch.setattr(Path, "read_bytes", spy)
    result = _load("aliases.env", "ORDER_URL=http://order-service\n")
    assert result.exit_code == 1
    assert f"Error: {KEY} is malformed; fix or delete it before writing" in result.output
    assert store.objects[KEY] == MALFORMED
    assert "aliases.env" not in read


def test_var_file_that_does_not_exist_is_a_usage_error(store: FakeStore, cwd: Path) -> None:
    result = _run("set-host", "--hyperspace", "shop", "--var-file", "missing.env")
    assert result.exit_code == 2, result.output
    assert KEY not in store.objects


@pytest.mark.parametrize("name, content", [
    ("prod.tfvars.json", '["http://u:leak@host"]'),
    ("prod.tfvars", 'order_url = "http://u:leak@host\n'),
    ("aliases.env", None),
])
def test_var_file_that_cannot_be_read_exits_1_with_a_fixed_message(
    store: FakeStore, cwd: Path, name: str, content: str | None,
) -> None:
    if content is None:
        Path(name).write_bytes(b"ORDER_URL=\xff\xfeleak\n")  # not UTF-8
    else:
        Path(name).write_text(content)
    result = _run("set-host", "--hyperspace", "shop", "--var-file", name)
    assert result.exit_code == 1, result.output
    assert f"could not load host aliases from {name}" in result.output
    assert "leak" not in result.output
    assert KEY not in store.objects


def test_var_file_with_an_unknown_hyperspace_exits_1(store: FakeStore, cwd: Path) -> None:
    Path("aliases.env").write_text("ORDER_URL=http://order-service\n")
    result = _run("set-host", "--hyperspace", "ghost", "--var-file", "aliases.env")
    assert result.exit_code == 1
    assert "no hyperspace 'ghost'" in result.output
    assert "hyperspaces/ghost/link_config.json" not in store.objects


def test_var_file_a_duplicate_key_stores_the_later_value(store: FakeStore, cwd: Path) -> None:
    result = _load("aliases.env", "ORDER_URL=http://old\nORDER_URL=http://new\n")
    assert result.exit_code == 0, result.output
    assert _hosts(store) == {"ORDER_URL": "http://new"}
    assert "skipped ORDER_URL: duplicate key, later line wins" in result.output


def test_var_file_never_echoes_a_line_that_is_not_a_pair(store: FakeStore, cwd: Path) -> None:
    result = _load("aliases.env", "ORDER_URL=http://order-service\n"
        "postgres://admin:hunter2@db/x?sslpassword=zzz\n"
        'CERT="line1\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASC==\nend"\n')
    assert result.exit_code == 0, result.output
    assert _hosts(store) == {"ORDER_URL": "http://order-service"}
    assert _lines(result)[:3] == [
        "skipped line 2: not a KEY=value pair",
        "skipped CERT: not a hostname or URL",
        "written 1, skipped 2 (dotenv)",
    ]
    for fragment in ("postgres", "hunter2", "sslpassword", "zzz", "MIIEvQ", "line1"):
        assert fragment not in result.output


def test_var_file_never_echoes_a_rejected_json_key(store: FakeStore, cwd: Path) -> None:
    result = _load("x.tfvars.json",
        '{"postgres://admin:hunter2@db/x": "h", "\\u001b[2J": "h", "order_url": "http://o"}')
    assert result.exit_code == 0, result.output
    assert _lines(result)[:2] == ["skipped pair 1: not a placeholder variable name",
        "skipped pair 2: not a placeholder variable name"]
    assert "hunter2" not in result.output and "postgres" not in result.output
    assert "\x1b" not in result.output and "[2J" not in result.output
    assert _hosts(store) == {"order_url": "http://o"}


def test_set_host_help_names_the_pair_as_variable_value() -> None:
    help_text = _run("set-host", "--help").output
    assert "[VARIABLE VALUE]" in help_text
    assert "[PAIR]" not in help_text


def test_set_host_refuses_a_pem_value_without_echoing_it(store: FakeStore) -> None:
    result = _run("set-host", "--hyperspace", "shop", "--", "ORDER_URL",
        "-----BEGIN PRIVATE KEY-----MIIEvQIB")
    assert result.exit_code == 1
    assert "the value for 'ORDER_URL' carries a credential and was refused" in result.output
    assert "MIIEvQIB" not in result.output and "BEGIN" not in result.output
    assert _hosts(store) is None
