"""The bounded HCL evaluator and the expression model it evaluates.

The evaluator is a whitelist, not an interpreter: a key or value template is folded
only when every hole is an iteration key the resolver already knows, a string
literal, or one of eight string functions over those. Anything else returns None -
the caller then keeps the template as a ``*`` pattern - because a value guessed
from a half-understood expression is an invented identity.

Expressions are read off real HCL through the language tier's own converter
(``expression_of``), so the shapes under test are the grammar's, not hand-built.
"""

from __future__ import annotations

import pytest

from lorekeeper.ingestion.hcl_eval import (
    Call,
    Cond,
    ForExpr,
    ListExpr,
    Lit,
    MapExpr,
    Opaque,
    Ref,
    Template,
    evaluate,
    pattern,
    render_address,
    static_collection,
)
from lorekeeper.ingestion.languages.terraform import parse_expression

pytestmark = pytest.mark.unit


def _x(source: str):
    return parse_expression(source)


ORDER = {"each.key": Lit("order"), "each.value": Lit("order")}


# --- the expression model -----------------------------------------------------


def test_a_string_number_bool_and_null_are_literals():
    assert _x('"3306"') == Lit("3306")
    assert _x("3306") == Lit("3306", kind="number")
    assert _x("true") == Lit("true", kind="bool")
    assert _x("null") == Lit("", kind="null")


def test_an_index_after_the_address_is_the_instance_and_a_later_index_is_path():
    ref = _x('kubernetes_secret.service_mysql["order"].metadata[0].name')
    assert isinstance(ref, Ref)
    assert ref.address == "kubernetes_secret.service_mysql"
    assert ref.instance == Lit("order")
    assert ref.segments == ("kubernetes_secret", "service_mysql", "metadata", "name")


def test_a_symbolic_index_is_kept_as_an_expression():
    ref = _x("local.mysql_host[each.key]")
    assert isinstance(ref, Ref) and ref.address == "local.mysql_host"
    assert isinstance(ref.instance, Ref) and ref.instance.segments == ("each", "key")
    assert ref.instance.address is None


def test_namespace_roots_complete_their_address_at_their_own_length():
    assert _x("data.aws_ami.al2023.id").address == "data.aws_ami.al2023"
    assert _x("var.mysql_password").address == "var.mysql_password"
    assert _x("module.vpc.vpc_id").address == "module.vpc"
    assert _x("each.key").address is None
    # A legacy `.0` index right after the address is a count instance.
    legacy = _x("aws_instance.web.0.id")
    assert legacy.address == "aws_instance.web" and legacy.instance == Lit("0", kind="number")


def test_templates_conditionals_calls_and_collections_keep_their_shape():
    template = _x('"${upper(each.key)}_HOST"')
    assert isinstance(template, Template) and template.parts[-1] == Lit("_HOST")
    assert isinstance(template.parts[0], Call) and template.parts[0].name == "upper"
    cond = _x('local.skywalking ? merge(local.env, { A = "b" }) : {}')
    assert isinstance(cond, Cond) and cond.text == "local.skywalking"
    assert isinstance(cond.otherwise, MapExpr) and cond.otherwise.entries == ()
    # A bare identifier key is the key's NAME, a quoted one its text.
    mapping = _x('{ A = "b", "c.d" = var.x }')
    assert [k for k, _, _ in mapping.entries] == [Lit("A"), Lit("c.d")]
    assert isinstance(_x('["a", "b"]'), ListExpr)
    assert isinstance(_x("{ for s in local.l : s => s }"), ForExpr)
    assert isinstance(_x('var.a == "b"'), Opaque)
    assert _x("(var.x)").address == "var.x"


def test_a_template_directive_is_opaque():
    assert isinstance(_x('"%{ if var.y }x%{ endif }"'), Opaque)


# --- evaluate -------------------------------------------------------------------


def test_the_corpus_key_template_evaluates_for_a_known_instance():
    key = _x('"${upper(replace(each.key, "-", "_"))}_MYSQL_HOST"')
    assert evaluate(key, ORDER) == "ORDER_MYSQL_HOST"
    assert evaluate(key, {"each.key": Lit("food-delivery")}) == "FOOD_DELIVERY_MYSQL_HOST"


def test_without_the_instance_the_template_is_a_star_pattern():
    key = _x('"${upper(replace(each.key, "-", "_"))}_MYSQL_HOST"')
    assert evaluate(key, {}) is None
    assert pattern(key, {}) == "*_MYSQL_HOST"
    assert pattern(_x('"${var.prefix}_${each.key}"'), ORDER) == "*_order"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('lower("ABC")', "abc"),
        ('title("hello world-x")', "Hello World-X"),
        # Go's strings.Title: `_` continues a word.
        ('title("foo_bar baz")', "Foo_bar Baz"),
        ('format("%s-%s", "a", each.key)', "a-order"),
        ('format("%d%%", 5)', "5%"),
        ('join("-", ["a", each.key])', "a-order"),
        ('trimprefix("ts-order", "ts-")', "order"),
        ('trimsuffix("order-service", "-service")', "order"),
        ('replace("a-b-c", "-", "_")', "a_b_c"),
    ],
)
def test_the_whitelisted_string_functions(source, expected):
    assert evaluate(_x(source), ORDER) == expected


@pytest.mark.parametrize(
    "source",
    [
        'replace("a-b", "/-/", "_")',  # a regex replace is not folded
        'format("%v", "a")',  # only %s, %d and %% are read
        'format("%s %s", "a")',  # too few arguments
        'upper("a", "b")',  # wrong arity
        'lookup(var.m, "k")',  # not whitelisted
        "var.name",  # a variable's value belongs to the configuration layer
        "each.value",  # unbound
        'var.a ? "x" : "y"',
    ],
)
def test_anything_outside_the_whitelist_is_none(source):
    assert evaluate(_x(source), {"each.key": Lit("order")}) is None


def test_null_never_evaluates_to_a_string():
    assert evaluate(_x("null"), {}) is None


def test_a_scope_entry_is_read_through_its_attributes():
    scope = {"env.value": _x('{ name = "A", value = "b" }')}
    assert evaluate(_x("env.value.name"), scope) == "A"


# --- static collections ---------------------------------------------------------


def test_static_collections_read_lists_sets_and_maps():
    assert [k for k, _ in static_collection(_x('toset(["a", "b", "a"])'), {})] == ["a", "b"]
    assert [k for k, _ in static_collection(_x('["x", "y"]'), {})] == ["0", "1"]
    entries = static_collection(_x('merge({ A = "1" }, { B = "2", A = "3" })'), {})
    assert [(k, v) for k, v in entries] == [("A", Lit("3")), ("B", Lit("2"))]


def test_a_local_collection_is_read_through_the_locals_given():
    locals_ = {"local.services": _x('["order", "user"]')}
    keys = static_collection(_x("toset(local.services)"), {}, locals_)
    assert [k for k, _ in keys] == ["order", "user"]


def test_an_unreadable_collection_is_none():
    assert static_collection(_x("var.services"), {}) is None
    assert static_collection(_x('var.x ? toset(["a"]) : toset([])'), {}) is None
    assert static_collection(_x("toset(local.missing)"), {}, {}) is None


def test_render_address_quotes_a_string_instance_and_not_a_number():
    assert render_address("helm_release.service_mysql", "order") == (
        'helm_release.service_mysql["order"]'
    )
    assert render_address("aws_instance.web", "0", numeric=True) == "aws_instance.web[0]"
    assert render_address("helm_release.tsdb", None) == "helm_release.tsdb"


def test_shape_of_keeps_calls_and_references_and_drops_object_values():
    from lorekeeper.ingestion.hcl_eval import shape_of

    assert shape_of(_x('[file("${path.module}/v.yaml")]')) == '[file("${path.module}/v.yaml")]'
    assert shape_of(_x('templatefile("x.tpl", { db_password = "v" })')) == (
        'templatefile("x.tpl", {…})'
    )
    assert shape_of(_x('merge(var.x, { k = "v" })')) == "merge(var.x, {…})"
    assert shape_of(_x("var.extra_env")) == "var.extra_env"
