"""One definition of "this text is a hole" and "the variable it names".

The host rule (``client_detector``), the topic rule (``topic_linker``) and the
declared-name rule (``service_identity``) each decided on their own what an
unexpanded placeholder looks like. A placeholder is now a seam that names its
variable rather than a dropped value, so the three must agree on both halves -
whether there is a hole, and which variable it is - or the same ``${X}`` would be
an unresolved seam in one population and an identity in another.
"""

from __future__ import annotations

import pytest

from lorekeeper.cross_repo import topic_linker
from lorekeeper.models import placeholders
from lorekeeper.models.placeholders import (hole_variable,
    is_placeholder,
    leading_hole,
)


@pytest.mark.parametrize(
    "hole, variable",
    [
        ("${ORDER_SERVICE_URL}", "ORDER_SERVICE_URL"),
        ("${order.service.url}", "order.service.url"),
        # A Spring / shell default names the same variable; the default is not it.
        ("${ORDER_MYSQL_HOST:10.176.122.1}", "ORDER_MYSQL_HOST"),
        ("${API_HOST:-api.local}", "API_HOST"),
        ("{url}", "url"),
        ("{this.base}", "this.base"),
        # PHP's sigil is part of how the AST pass renders a variable, not its name.
        ("{$url}", "url"),
        ("$ORDER_SERVICE_URL", "ORDER_SERVICE_URL"),
        # The AST pass's anonymous hole for a non-simple expression: still a hole,
        # but it names no variable, and inventing one would be a guess.
        ("{expr}", None),
        ("${}", None),
        ("{a + b}", None),
    ],
)
def test_a_hole_names_its_variable(hole: str, variable):
    assert hole_variable(hole) == variable


@pytest.mark.parametrize(
    "text",
    [
        # Partly templated: the variable does not hold the whole value, so it is not
        # the variable a later unit may resolve the value through.
        "ts-{name}-service",
        "{a}{b}",
        "order-service",
        "",
        None,
    ],
)
def test_text_that_is_not_exactly_one_hole_names_no_variable(text):
    assert hole_variable(text) is None


@pytest.mark.parametrize(
    "text, hole",
    [
        ("{url}/api/x", "{url}"),
        ("{expr}", "{expr}"),
        ("${X}/p", "${X}"),
        ("$X/p", "$X"),
        ("{$url}/api/v1/orders", "{$url}"),
        ("/api/x", None),
        ("api/{id}", None),
        ("", None),
    ],
)
def test_the_leading_hole_is_read_off_the_raw_text(text: str, hole):
    assert leading_hole(text) == hole


def test_the_topic_rule_is_the_shared_one_and_unchanged():
    """The topic linker imports the rule rather than holding a second copy, and
    keeps its semantics byte for byte: a braced hole or an opened ``${``."""
    assert topic_linker.is_placeholder is placeholders.is_placeholder
    for value in ("{queue_url}", "arn:aws:sns:x:y:{name}", "${TOPIC}", "${unterminated"):
        assert is_placeholder(value), value
    for value in ("order-events", "", None, "$share"):
        assert not is_placeholder(value), value
