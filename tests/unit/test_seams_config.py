"""The `[seams]` table of `lorekeeper.toml` (D1/D2/D4).

Three claims. The table loads at all - `LorekeeperConfig` forbids unknown keys, so
before U3 a `[seams.values]` failed every command at startup. A misconfiguration
fails at startup, not at query time: an unknown provider names the registered
ones, and a secret cannot be put under `[seams.values]` - neither under a
secret-shaped key nor as a credentialed URL - and the refusal names the key and
never echoes the value. And the environment override behaves the way
pydantic-settings makes it behave, which is pinned here rather than fought.

No AWS. Nothing here builds a client.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from lorekeeper.cross_repo.client_detector import extract_placeholder_from_url
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.ingestion.languages.base import ExtractionResult
from lorekeeper.models.config import (CONFIG_PATH_ENV,
    LorekeeperConfig,
    SeamsConfig,
    SeamsSecretRefused,
    SecretNames,
)
from lorekeeper.models.placeholders import hole_variable

#: A value that must never appear in an error. Bound to a name, not written
#: inline beside a credential-named key, so a scanner does not read it as real.
_SENTINEL = "never-echo-me"


def _config_from(monkeypatch, tmp_path: Path, body: str) -> LorekeeperConfig:
    path = tmp_path / "c.toml"
    path.write_text(body)
    monkeypatch.setenv(CONFIG_PATH_ENV, str(path))
    return LorekeeperConfig()


def test_the_defaults_are_empty_and_the_toml_provider_alone():
    seams = LorekeeperConfig().seams

    assert seams.values == {}
    assert seams.secret_names.allow == []
    assert seams.providers == ["toml"]
    assert seams.deny_keys == []


def test_a_seams_table_in_the_file_loads(monkeypatch, tmp_path):
    """The defect U3 removes: this file used to fail every command with extra_forbidden."""
    config = _config_from(monkeypatch, tmp_path,
        "[seams.values]\n"
        'ORDER_SERVICE_URL = "http://ts-order-service:12031"\n'
        'ORDER_MYSQL_HOST = "ts-order-mysql-leader"\n'
        "\n[seams.secret_names]\n"
        'allow = ["ORDER_MYSQL_PASSWORD"]\n',
    )

    assert config.seams.values == {"ORDER_SERVICE_URL": "http://ts-order-service:12031",
        "ORDER_MYSQL_HOST": "ts-order-mysql-leader",
    }
    assert config.seams.secret_names.allow == ["ORDER_MYSQL_PASSWORD"]


def test_an_unknown_key_under_seams_is_rejected_rather_than_ignored(monkeypatch, tmp_path):
    # Refused by name before pydantic's extra_forbidden, which would print the input.
    with pytest.raises(SeamsSecretRefused, match="valuse"):
        _config_from(monkeypatch, tmp_path, '[seams.valuse]\nA = "b"\n')
    with pytest.raises(SeamsSecretRefused, match="deny"):
        _config_from(monkeypatch, tmp_path, '[seams.secret_names]\ndeny = ["X"]\n')


# --- providers: an unknown name fails at startup ---------------------------------


def test_an_unknown_provider_fails_at_startup_listing_the_registered_names(monkeypatch, tmp_path):
    with pytest.raises(ValidationError) as caught:
        _config_from(monkeypatch, tmp_path, '[seams]\nproviders = ["toml", "ssmm"]\n')

    message = str(caught.value)
    assert "ssmm" in message
    for registered in ("toml", "ssm", "nacos", "terraform-outputs", "ci-variables"):
        assert registered in message


def test_an_unknown_provider_fails_from_an_explicit_argument_too():
    with pytest.raises(ValidationError, match="unknown value provider"):
        LorekeeperConfig(seams={"providers": ["etcd"]})


def test_a_provider_named_twice_is_refused():
    with pytest.raises(ValidationError, match="more than once"):
        LorekeeperConfig(seams={"providers": ["toml", "ssm", "toml"]})


def test_an_empty_provider_list_is_allowed_and_resolves_through_nothing():
    """Switching providers off is a legitimate setting; the secret rule still applies."""
    assert LorekeeperConfig(seams={"providers": []}).seams.providers == []


# --- no secret enters [seams.values] ---------------------------------------------


@pytest.mark.parametrize("key", ["ORDER_MYSQL_PASSWORD", "db.password", "apiToken",
    "STRIPE_API_KEY", "client-secret", "MYSQL_PWD",
])
def test_a_secret_shaped_key_is_refused_naming_the_key_never_the_value(key):
    with pytest.raises(SeamsSecretRefused) as caught:
        LorekeeperConfig(seams={"values": {key: _SENTINEL}})

    assert key in str(caught.value)
    assert _SENTINEL not in str(caught.value)
    assert _SENTINEL not in repr(caught.value)


def test_the_refusal_from_the_file_never_echoes_the_value(monkeypatch, tmp_path):
    """pydantic prints a validator's input; this refusal must not pass through it."""
    with pytest.raises(SeamsSecretRefused) as caught:
        _config_from(monkeypatch, tmp_path, f'[seams.values]\nRABBITMQ_PASSWORD = "{_SENTINEL}"\n')

    assert "RABBITMQ_PASSWORD" in str(caught.value)
    assert _SENTINEL not in str(caught.value)


def test_deny_keys_add_to_the_rule():
    """D2: configurable by adding only."""
    LorekeeperConfig(seams={"values": {"ORDER_DB_HOST": "db"}})  # innocent by default

    with pytest.raises(SeamsSecretRefused, match="ORDER_DB_HOST"):
        LorekeeperConfig(seams={"values": {"ORDER_DB_HOST": "db"}, "deny_keys": ["DB_HOST"]})


def test_deny_keys_cannot_remove_from_the_rule():
    """There is no setting that lets a PASSWORD key through - an empty list adds nothing."""
    with pytest.raises(SeamsSecretRefused):
        LorekeeperConfig(seams={"values": {"X_PASSWORD": _SENTINEL}, "deny_keys": [""]})


@pytest.mark.parametrize("template", ["http://admin:{v}@ts-order-service:12031",
    "https://{v}@git.example/org/repo",
    "http://ts-order-service:12031/api?token={v}",
    "jdbc:mysql://db:3306/ts?user=ts&password={v}",
    "mysql://db:3306/ts;pwd={v}",
])
def test_a_credentialed_value_is_refused_naming_the_key_never_the_value(template):
    """An operator file is authored, so a credential in it is an error to report, not to hide."""
    value = template.format(v=_SENTINEL)

    with pytest.raises(SeamsSecretRefused) as caught:
        LorekeeperConfig(seams={"values": {"ORDER_SERVICE_URL": value}})

    assert "ORDER_SERVICE_URL" in str(caught.value)
    assert _SENTINEL not in str(caught.value)


@pytest.mark.parametrize("template", ["admin:{v}@ts-order-mysql:3306/ts",
    "scott/{v}@db.internal:1521/orcl",
    "{v}@ts-order-mysql",
])
def test_a_scheme_less_credential_is_refused_too(template):
    """U2's scrub leaves these alone - they are not URL-shaped - so this layer, which
    holds identities only, refuses any `@` outside a URL instead."""
    value = template.format(v=_SENTINEL)

    with pytest.raises(SeamsSecretRefused) as caught:
        LorekeeperConfig(seams={"values": {"ORDER_MYSQL_HOST": value}})

    assert _SENTINEL not in str(caught.value)


def test_an_at_sign_in_a_url_path_is_not_a_credential():
    url = "https://registry.example/@scope/pkg"

    config = LorekeeperConfig(seams={"values": {"REGISTRY_URL": url}})

    assert config.seams.values["REGISTRY_URL"] == url


def test_a_value_the_scrub_cannot_read_is_refused_too():
    """An ambiguous userinfo is the scrub's own 'deny'; here it is a refusal."""
    with pytest.raises(SeamsSecretRefused, match="ORDER_SERVICE_URL"):
        LorekeeperConfig(seams={"values": {"ORDER_SERVICE_URL": "https://u:p@api/users/@me"}})


def test_a_deny_key_extra_reaches_the_value_rule():
    """A query parameter the operator denied is a credential in a value too."""
    LorekeeperConfig(seams={"values": {"U": "http://h/x?sig=abc"}})

    with pytest.raises(SeamsSecretRefused, match="U"):
        LorekeeperConfig(seams={"values": {"U": "http://h/x?sig=abc"}, "deny_keys": ["sig"]})


# --- fix round 1: refusals that run before pydantic's own type checks ---------------
#
# pydantic validates types and extra keys before an after-validator runs, and its
# error text prints the offending input - so a secret written as a number, a list,
# or under a key [seams] does not have would be echoed by the type error.

_DIGITS = 98765432


@pytest.mark.parametrize("body, key", [
    (f"[seams.values]\nDB_PASSWORD = {_DIGITS}\n", "DB_PASSWORD"),
    (f"[seams.values]\nX_HOST = {_DIGITS}\n", "X_HOST"),
    (f'[seams.values]\nX_HOST = ["{_SENTINEL}"]\n', "X_HOST"),
    (f'[seams.values]\nDB_PASSWORD = ["{_SENTINEL}"]\n', "DB_PASSWORD"),
    (f'[seams.values]\nX_HOST = {{ inner = "{_SENTINEL}" }}\n', "X_HOST"),
])
def test_a_non_string_value_is_refused_naming_only_the_key(monkeypatch, tmp_path, body, key):
    with pytest.raises(SeamsSecretRefused) as caught:
        _config_from(monkeypatch, tmp_path, body)

    message = str(caught.value)
    assert key in message
    assert _SENTINEL not in message and str(_DIGITS) not in message


@pytest.mark.parametrize("body, key", [(f'[seams]\ndb_password = "{_SENTINEL}"\n', "db_password"),
    (f'[seams]\nhost = {_DIGITS}\n', "host"),
    (f'[seams.secret_names]\ntoken = "{_SENTINEL}"\n', "token"),
])
def test_an_unknown_seams_key_is_refused_by_name_without_its_value(
    monkeypatch, tmp_path, body, key
):
    with pytest.raises(SeamsSecretRefused) as caught:
        _config_from(monkeypatch, tmp_path, body)

    message = str(caught.value)
    assert key in message
    assert _SENTINEL not in message and str(_DIGITS) not in message


def test_a_values_table_that_is_not_a_table_is_refused_without_its_value(monkeypatch, tmp_path):
    with pytest.raises(SeamsSecretRefused) as caught:
        _config_from(monkeypatch, tmp_path, f'[seams]\nvalues = "{_SENTINEL}"\n')

    assert "values" in str(caught.value) and _SENTINEL not in str(caught.value)


@pytest.mark.parametrize("body", [
    f'[seams]\nsecret_names = "PW={_SENTINEL}"\n',
    f'[seams]\nsecret_names = ["{_SENTINEL}"]\n',
    f'[seams.secret_names]\nallow = "PW={_SENTINEL}"\n',
    f'[seams.secret_names]\nallow = [{_DIGITS}]\n',
])
def test_a_secret_names_entry_of_the_wrong_shape_is_refused_without_its_value(
    monkeypatch, tmp_path, body
):
    """The `values` branch's rule, for `secret_names`: a non-table fell through to
    pydantic, whose type error printed the input."""
    with pytest.raises(SeamsSecretRefused) as caught:
        _config_from(monkeypatch, tmp_path, body)

    message = str(caught.value)
    assert "secret_names" in message
    assert _SENTINEL not in message and str(_DIGITS) not in message




def test_a_secret_shaped_key_is_refused_before_the_type_check_honouring_deny_keys():
    with pytest.raises(SeamsSecretRefused, match="ORDER_DB_HOST") as caught:
        LorekeeperConfig(seams={"values": {"ORDER_DB_HOST": _DIGITS}, "deny_keys": ["DB_HOST"]})

    assert str(_DIGITS) not in str(caught.value)


@pytest.mark.parametrize("value", ["http://ts-order-service:12031", "ts-order-mysql-leader",
    "api.trainticket.example", "https://payment.internal.example.com/api", "10.0.0.7",
])
def test_identities_and_locators_are_accepted(value):
    assert LorekeeperConfig(seams={"values": {"X_URL": value}}).seams.values == {"X_URL": value}


def test_secret_names_may_be_secret_shaped_because_they_are_names():
    """`allow` is the one place a secret's name is written - its value never is."""
    config = LorekeeperConfig(seams={"secret_names": {"allow": ["ORDER_MYSQL_PASSWORD"]}})

    assert config.seams.secret_names == SecretNames(allow=["ORDER_MYSQL_PASSWORD"])


# --- the environment override ---------------------------------------------------


def test_an_env_override_lowercases_the_key_and_sits_beside_the_files(monkeypatch, tmp_path):
    """Pinned, not fought: `case_sensitive=False` lowercases a nested dict key, and
    pydantic-settings merges it BESIDE the file's spelling instead of replacing it.

    That is why the toml provider matches case-insensitively and lets the later key
    win - the environment's, which pydantic-settings merges after the file's.
    """
    monkeypatch.setenv("LOREKEEPER_SEAMS__VALUES__ORDER_SERVICE_URL", "http://from-env:1")
    monkeypatch.setenv("LOREKEEPER_SEAMS__VALUES__API_DOMAIN", "api.example")

    config = _config_from(monkeypatch, tmp_path,
        '[seams.values]\nORDER_SERVICE_URL = "http://from-file:1"\n',
    )

    assert config.seams.values == {"ORDER_SERVICE_URL": "http://from-file:1",
        "order_service_url": "http://from-env:1",
        "api_domain": "api.example",
    }
    assert list(config.seams.values)[-1] == "api_domain"  # env keys merge after the file's


def test_an_env_override_of_a_secret_shaped_key_is_refused(monkeypatch, tmp_path):
    monkeypatch.setenv("LOREKEEPER_SEAMS__VALUES__ORDER_MYSQL_PASSWORD", _SENTINEL)

    with pytest.raises(SeamsSecretRefused) as caught:
        _config_from(monkeypatch, tmp_path, "")

    assert _SENTINEL not in str(caught.value)


def test_the_seams_model_is_importable_on_its_own():
    assert SeamsConfig().providers == ["toml"]


# --- config keys from local config modules and settings objects ------------------
# The extractor names the key a host expression reads, and the URL resolver renders
# it as `${KEY}` - the hole the placeholder-host resolver looks up in the space's
# configuration rows. Asserted through the rendered URL, as the linker reads it.


def _extract(language: str, file_path: str, source: str) -> ExtractionResult:
    extractor = get_extractor(language)
    assert extractor is not None, f"no extractor registered for {language}"
    return extractor.extract_all(file_path, "sp", source.encode())


def _key(language: str, file_path: str, source: str) -> str | None:
    """The configuration key the call's host hole names; None unless it is ``${KEY}``.

    A ``{Config.ORDER_URL}`` hole also reads back a variable, but it is the code
    name, not a key the configuration rows carry.
    """
    [call] = _extract(language, file_path, source).client_calls
    placeholder = extract_placeholder_from_url(call.url_pattern) or ""
    return hole_variable(placeholder) if placeholder.startswith("${") else None


def _node(prelude: str, read: str) -> str:
    return f"{prelude}\nasync function f(){{ await axios.get(`${{{read}}}/orders`) }}"


def test_node_local_config_module_attribute_is_a_key() -> None:
    src = "const Config = require('../lib/config')\nasync function f(){ await axios.get(`${Config.ORDER_URL}/orders`) }"
    call = _extract("javascript", "src/svc/a.js", src).client_calls[0]
    assert hole_variable(extract_placeholder_from_url(call.url_pattern)) == "ORDER_URL"


def test_node_nested_config_key_keeps_the_dotted_path() -> None:
    src = _node("const Config = require('../lib/config')", "Config.ENDPOINTS.ORDERS")
    assert _key("javascript", "src/svc/a.js", src) == "ENDPOINTS.ORDERS"


@pytest.mark.parametrize(
    "prelude",
    [
        "import Config from '../settings.js'",
        "import * as Config from './env'",
        "const Config = require('../config/index')",
        "const Config = require('./config/default.js')",
    ],
    ids=["default-import", "namespace-import", "config-index", "config-default"],
)
def test_node_config_module_spellings(prelude: str) -> None:
    assert _key("typescript", "src/svc/a.ts", _node(prelude, "Config.ORDER_URL")) == "ORDER_URL"


def test_node_non_config_module_attribute_stays_anonymous() -> None:
    src = _node("const Util = require('./util')", "Util.ORDER_URL")
    [call] = _extract("javascript", "src/svc/a.js", src).client_calls
    assert call.url_pattern == "{Util.ORDER_URL}/orders"


def test_node_config_package_bound_by_require_reads_its_get_key() -> None:
    src = _node("const cfg = require('config')", "cfg.get('clients.order.url')")
    assert _key("javascript", "src/svc/a.js", src) == "clients.order.url"


def test_node_local_config_module_get_reads_its_key() -> None:
    src = _node("const Config = require('../lib/config')", "Config.get('clients.order.url')")
    assert _key("javascript", "src/svc/a.js", src) == "clients.order.url"


def _py(prelude: str, read: str) -> str:
    return f"{prelude}\nimport requests\n\ndef f():\n    return requests.get({read} + '/orders')\n"


@pytest.mark.parametrize(
    "prelude,read,key",
    [
        ("import config", "config.ORDER_URL", "ORDER_URL"),
        ("from app.core import config as cfg", "cfg.ORDER_URL", "ORDER_URL"),
        ("from app import conf", "conf.ORDER_URL", "ORDER_URL"),
        ("from app.config import settings", "settings.ENDPOINTS.ORDERS", "ENDPOINTS.ORDERS"),
    ],
    ids=["import-config", "aliased-from-import", "from-package-import", "nested"],
)
def test_python_settings_module_attribute(prelude: str, read: str, key: str) -> None:
    assert _key("python", "app/svc.py", _py(prelude, read)) == key


def test_python_non_config_module_attribute_stays_anonymous() -> None:
    [call] = _extract("python", "app/svc.py", _py("from app import util", "util.ORDER_URL")).client_calls
    assert call.url_pattern == "{util.ORDER_URL}/orders"


def test_java_system_get_property() -> None:
    src = """
package p;
class S {
    String get() {
        return restTemplate.getForObject(System.getProperty("order.url") + "/orders", String.class);
    }
}
"""
    assert _key("java", "S.java", src) == "order.url"


def test_java_configuration_properties_field_is_prefix_dot_field() -> None:
    src = """
package p;
@ConfigurationProperties(prefix = "clients")
class S {
    private String orderUrl;
    String get() {
        return restTemplate.getForObject(orderUrl + "/orders", String.class);
    }
}
"""
    assert _key("java", "S.java", src) == "clients.orderUrl"


def test_kotlin_system_get_property() -> None:
    src = """
package p
class S {
    fun get(): String {
        return restTemplate.getForObject(System.getProperty("order.url") + "/orders", String::class.java)
    }
}
"""
    assert _key("kotlin", "S.kt", src) == "order.url"


@pytest.mark.parametrize("superglobal", ["$_ENV", "$_SERVER"])
def test_php_env_superglobal(superglobal: str) -> None:
    src = f"""<?php
class S {{
    public function index() {{
        $client = new Client();
        return $client->request("GET", {superglobal}['ORDER_URL'] . "/orders");
    }}
}}
"""
    assert _key("php", "S.php", src) == "ORDER_URL"
