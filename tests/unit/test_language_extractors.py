"""
Tests for the pluggable, grammar-driven language extractors.

Every required language (Java, Kotlin, PHP, Python) is exercised through the
same public surface: components (class/interface/function/method), CALLS edges
carrying the receiver and its declared type, and INHERITS / IMPLEMENTS edges -
all from real Tree-sitter, not line heuristics.
"""

import pytest

from lorekeeper.ingestion.languages import (
    SUPPORTED_LANGUAGES,
    get_extractor,
    language_of_path,
    registered_languages,
)
from lorekeeper.ingestion.ast_extractor import ASTExtractor
from pathlib import Path


def _extract(language: str, file_path: str, source: str):
    extractor = get_extractor(language)
    assert extractor is not None, f"no extractor registered for {language}"
    return extractor.extract_from_file(file_path, "sp", source.encode())


def _comp(components, name):
    matches = [c for c in components if c.name == name]
    assert matches, f"component {name!r} not found in {[c.name for c in components]}"
    return matches[0]


def _calls(edges):
    return {(e.from_name, e.to_name) for e in edges if e.edge_type == "CALLS"}


def _inherits(edges):
    return {(e.from_name, e.to_name) for e in edges if e.edge_type == "INHERITS"}


def _implements(edges):
    return {(e.from_name, e.to_name) for e in edges if e.edge_type == "IMPLEMENTS"}


def _receiver_types(edges):
    return {
        (e.to_name, e.to_receiver_type) for e in edges if e.edge_type == "CALLS"
    }


# --- registry ------------------------------------------------------------

def test_supported_languages_registered():
    # java/kotlin/php/python + Node.js (javascript/typescript)
    assert set(SUPPORTED_LANGUAGES) == {
        "java", "kotlin", "php", "python", "javascript", "typescript",
        "terraform", "terraform-json",
    }
    assert len(registered_languages()) == 8


def test_language_of_path():
    assert language_of_path(Path("a/b/Foo.java")) == "java"
    assert language_of_path(Path("Foo.kt")) == "kotlin"
    assert language_of_path(Path("Foo.kts")) == "kotlin"
    assert language_of_path(Path("index.php")) == "php"
    assert language_of_path(Path("mod.py")) == "python"
    assert language_of_path(Path("app.js")) == "javascript"
    assert language_of_path(Path("app.jsx")) == "javascript"
    assert language_of_path(Path("app.mjs")) == "javascript"
    assert language_of_path(Path("app.ts")) == "typescript"
    assert language_of_path(Path("app.tsx")) == "typescript"


def test_descoped_languages_unsupported():
    # Go remains explicitly de-scoped (no grammar, ignored by discovery).
    assert language_of_path(Path("main.go")) is None
    assert get_extractor("go") is None


# --- Python --------------------------------------------------------------

def test_python_extraction():
    src = '''
class Base:
    pass

class Animal(Base):
    def speak(self):
        return make_sound(self.name)

def add(a, b):
    return a + b

def calculate(x, y):
    total = add(x, y)
    return multiply(total, 2)
'''
    components, edges = _extract("python", "pkg/calc.py", src)

    animal = _comp(components, "Animal")
    assert animal.type == "class"
    assert animal.qualified_name == "pkg.calc.Animal"
    assert animal.end_line > animal.start_line  # real span, not a single line

    assert _comp(components, "speak").type == "method"
    assert _comp(components, "add").type == "function"

    calls = _calls(edges)
    assert ("pkg.calc.calculate", "add") in calls
    assert ("pkg.calc.calculate", "multiply") in calls
    assert ("pkg.calc.Animal.speak", "make_sound") in calls  # member call resolves to attr

    assert ("pkg.calc.Animal", "Base") in _inherits(edges)


def test_python_parameterised_bases_name_their_base_type():
    """`class X(Base[Foo])` names a superclass, and the subscript is where it hides.

    Accepting only bare identifiers let the plain base through and dropped every
    parameterised and dotted one, so a generic base had no edge at all.
    """
    src = '''
class Store(Base[Order], Iface[Order, str], Plain, mod.Ns[Order]):
    pass
'''
    _, edges = _extract("python", "pkg/store.py", src)

    assert _inherits(edges) == {
        ("pkg.store.Store", "Base"),
        ("pkg.store.Store", "Iface"),
        ("pkg.store.Store", "Plain"),
        ("pkg.store.Store", "Ns"),
    }
    # Python declares abstraction as inheritance, so it asserts no IMPLEMENTS.
    assert _implements(edges) == set()


def test_python_base_list_keywords_and_splats_are_not_supertypes():
    """`metaclass=` and `*bases` share the base list but name no supertype."""
    src = '''
class Registry(Base[Order], metaclass=ABCMeta):
    pass

class Spread(*bases):
    pass
'''
    _, edges = _extract("python", "pkg/reg.py", src)

    assert _inherits(edges) == {("pkg.reg.Registry", "Base")}


# --- Java ----------------------------------------------------------------

def test_java_extraction():
    src = '''package com.acme.svc;

public interface Barker {}

public class Dog extends Animal implements Barker {
    private Vet vet;
    public Dog() {}
    public String speak(Groomer groomer) {
        Kennel kennel = find();
        kennel.open();
        groomer.brush();
        this.vet.checkup();
        return makeSound(this.name);
    }
}
'''
    components, edges = _extract("java", "Dog.java", src)

    dog = _comp(components, "Dog")
    assert dog.type == "class"
    assert dog.qualified_name == "com.acme.svc.Dog"
    # A declaration-only type is its own kind: what it declares has no body, so
    # folding it into `class` makes an abstraction indistinguishable from a provider.
    assert _comp(components, "Barker").type == "interface"

    assert _comp(components, "speak").type == "method"

    assert ("com.acme.svc.Dog.speak", "makeSound") in _calls(edges)
    # `extends` and `implements` are different edges, not one merged supertype list.
    assert _inherits(edges) == {("com.acme.svc.Dog", "Animal")}
    assert _implements(edges) == {("com.acme.svc.Dog", "Barker")}

    # Field, parameter and local declarations all name the receiver's type.
    types = _receiver_types(edges)
    assert ("checkup", "Vet") in types
    assert ("brush", "Groomer") in types
    assert ("open", "Kennel") in types
    # A bare call has no receiver, so there is no type to claim for it.
    assert ("makeSound", None) in types


def test_java_interface_extends_emits_inherits():
    """`interface A extends B` hides its supertypes in an unnamed `extends_interfaces`
    child, so a field-only lookup emits nothing and the abstraction has no supertype.
    """
    src = '''package com.acme.svc;

public interface FoodService {}

public interface JunkFoodService extends FoodService, Auditable {}
'''
    components, edges = _extract("java", "JunkFoodService.java", src)

    assert _comp(components, "JunkFoodService").type == "interface"
    assert _inherits(edges) == {
        ("com.acme.svc.JunkFoodService", "FoodService"),
        ("com.acme.svc.JunkFoodService", "Auditable"),
    }
    # An interface extending another names an abstraction, never an implementation.
    assert _implements(edges) == set()


def test_a_generic_supertypes_arguments_are_not_supertypes():
    """`extends CrudRepository<Food, String>` names ONE supertype, not three.

    Spring Data repositories are this corpus's entire population of interface
    `extends`, so collecting the type arguments would make most of these edges false.
    """
    src = '''package com.acme.svc;

public interface FoodOrderRepository extends CrudRepository<FoodOrder, String> {}
'''
    _, edges = _extract("java", "FoodOrderRepository.java", src)

    assert _inherits(edges) == {("com.acme.svc.FoodOrderRepository", "CrudRepository")}


def test_a_generic_class_supertypes_arguments_are_not_supertypes():
    """The class path reads two other nodes, so pruning the interface path prunes neither.

    `superclass` and `interfaces` are separate fields from `extends_interfaces`; a
    type argument collected off either is a supertype the class never declared.
    """
    src = '''package com.acme.svc;

public class FoodOrderStore extends AbstractStore<FoodOrder>
        implements Store<FoodOrder, String>, Auditable {}
'''
    _, edges = _extract("java", "FoodOrderStore.java", src)

    assert _inherits(edges) == {("com.acme.svc.FoodOrderStore", "AbstractStore")}
    assert _implements(edges) == {
        ("com.acme.svc.FoodOrderStore", "Store"),
        ("com.acme.svc.FoodOrderStore", "Auditable"),
    }


# --- Kotlin --------------------------------------------------------------

def test_kotlin_extraction():
    src = '''package com.acme

class Dog(name: String) : Animal(), Barker {
    fun speak(): String {
        return makeSound(name)
    }
}

object Registry {
    fun register() {
        store.call()
    }
}

fun top() {
    helper()
}
'''
    components, edges = _extract("kotlin", "Dog.kt", src)

    assert _comp(components, "Dog").qualified_name == "com.acme.Dog"
    assert _comp(components, "speak").type == "method"
    assert _comp(components, "top").type == "function"

    calls = _calls(edges)
    assert ("com.acme.Dog.speak", "makeSound") in calls
    assert ("com.acme.Registry.register", "call") in calls  # member call -> trailing id
    assert ("com.acme.top", "helper") in calls

    # Only a superclass is constructed, so the parenthesised supertype is the one
    # `extends` names; a bare one is an abstraction.
    assert _inherits(edges) == {("com.acme.Dog", "Animal")}
    assert _implements(edges) == {("com.acme.Dog", "Barker")}


def test_kotlin_interface_supertypes_emit_inherits():
    """An interface constructs nothing, so a constructed-only read of its supertypes
    finds none - and `implemented_names` already declines them, so `interface A : B`
    ended up with no edge at all.
    """
    src = '''package com.acme

interface Auditable

interface Repo : Auditable, Page<Order>
'''
    components, edges = _extract("kotlin", "Repo.kt", src)

    assert _comp(components, "Repo").type == "interface"
    assert _inherits(edges) == {
        ("com.acme.Repo", "Auditable"),
        ("com.acme.Repo", "Page"),
    }
    assert _implements(edges) == set()


# --- PHP -----------------------------------------------------------------

def test_php_extraction():
    src = '''<?php
namespace App\\Svc;

class Dog extends Animal implements Barker {
    public function speak() {
        return makeSound($this->name);
    }
}

function top() {
    return $obj->call();
}
'''
    components, edges = _extract("php", "Dog.php", src)

    assert _comp(components, "Dog").type == "class"
    assert _comp(components, "speak").type == "method"
    assert _comp(components, "top").type == "function"

    calls = _calls(edges)
    assert any(caller.endswith("Dog.speak") and callee == "makeSound" for caller, callee in calls)
    assert any(caller.endswith("top") and callee == "call" for caller, callee in calls)

    assert {callee for _, callee in _inherits(edges)} == {"Animal"}
    assert {callee for _, callee in _implements(edges)} == {"Barker"}


# --- JavaScript (Node.js) ------------------------------------------------

def test_javascript_extraction():
    src = '''
export function top() { return helper(); }

const fetchUser = async (id) => { return api.get(id); };
const compute = function (y) { return double(y); };

class Animal extends Base {
    constructor() { super(); }
    speak() { return this.makeSound(); }
}
'''
    components, edges = _extract("javascript", "src/svc.js", src)

    assert _comp(components, "top").type == "function"
    # Arrow / function-expression bound to const are captured under the binding name.
    assert _comp(components, "fetchUser").type == "function"
    assert _comp(components, "compute").type == "function"
    assert _comp(components, "Animal").type == "class"
    assert _comp(components, "speak").type == "method"

    calls = _calls(edges)
    assert ("src.svc.top", "helper") in calls
    assert ("src.svc.fetchUser", "get") in calls  # member call api.get -> get
    assert ("src.svc.compute", "double") in calls
    assert ("src.svc.Animal.speak", "makeSound") in calls
    # super() is not a resolvable symbol and must not produce a CALLS edge.
    assert not any(callee == "super" for _, callee in calls)

    assert ("src.svc.Animal", "Base") in _inherits(edges)


# --- TypeScript (Node.js) ------------------------------------------------

def test_typescript_extraction():
    src = '''
interface Barker { bark(): void; }

abstract class Dog extends Animal implements Barker {
    private groomer: Groomer;
    abstract run(): void;
    speak(): string { this.groomer.groom(); return makeSound(this.name); }
}

const build = (n: number): Dog => factory(n);
function top(): void { helper(); }
'''
    components, edges = _extract("typescript", "src/dog.ts", src)

    assert _comp(components, "Dog").type == "class"
    assert _comp(components, "Barker").type == "interface"
    assert _comp(components, "speak").type == "method"
    assert _comp(components, "build").type == "function"  # arrow const

    calls = _calls(edges)
    assert ("src.dog.Dog.speak", "makeSound") in calls
    assert ("src.dog.build", "factory") in calls
    assert ("src.dog.top", "helper") in calls

    assert _inherits(edges) == {("src.dog.Dog", "Animal")}
    assert _implements(edges) == {("src.dog.Dog", "Barker")}
    assert ("groom", "Groomer") in _receiver_types(edges)


def test_typescript_tsx_parses():
    # The tsx grammar must also handle .tsx (JSX) without erroring out.
    src = "export const View = () => render(<div>{load()}</div>);\n"
    components, edges = _extract("typescript", "ui/View.tsx", src)
    assert _comp(components, "View").type == "function"
    callees = {callee for _, callee in _calls(edges)}
    assert "render" in callees


def test_typescript_interface_extends_emits_inherits():
    """TS interface heritage sits in `extends_type_clause`, outside `class_heritage`,
    so a walk that only visits the latter emits nothing for `interface I extends X`.
    """
    src = '''
interface Auditable { auditedAt(): string; }

interface Order extends Auditable, Page<Order>, ns.Wrapped {}
'''
    components, edges = _extract("typescript", "src/order.ts", src)

    assert _comp(components, "Order").type == "interface"
    assert _inherits(edges) == {
        ("src.order.Order", "Auditable"),
        ("src.order.Order", "Page"),
        ("src.order.Order", "Wrapped"),
    }
    # Extending an abstraction is inheritance, never implementation.
    assert _implements(edges) == set()


def test_typescript_class_heritage_is_unaffected_by_the_interface_path():
    """The class path reads `extends_clause`/`implements_clause` under `class_heritage`,
    which the interface clause neither shares nor shadows.
    """
    src = "class Store extends Base<Order> implements Iface<Order>, Plain {}\n"
    _, edges = _extract("typescript", "src/store.ts", src)

    assert _inherits(edges) == {("src.store.Store", "Base")}
    assert _implements(edges) == {
        ("src.store.Store", "Iface"),
        ("src.store.Store", "Plain"),
    }


# --- supertypes: type arguments are not supertypes -----------------------

@pytest.mark.parametrize("language,file_path,source", [
    ("python", "pkg/m.py", "class Store(Base[Order, str]):\n    pass\n"),
    ("typescript", "src/m.ts", "interface Store extends Base<Order, string> {}\n"),
    ("kotlin", "M.kt", "interface Store : Base<Order, String>\n"),
])
def test_type_arguments_never_become_supertypes(language, file_path, source):
    """One parameterised supertype is ONE edge, never one per type argument.

    A false edge is worse than the missing one it replaces: it asserts a
    relationship the source denies, so nothing downstream can tell it is wrong.
    """
    _, edges = _extract(language, file_path, source)

    assert {to for _, to in _inherits(edges) | _implements(edges)} == {"Base"}


# --- adapter -------------------------------------------------------------

def test_ast_extractor_adapter_extracts_and_emits_edges():
    # The adapter preserves the legacy surface and delegates to the registry;
    # simple-name call resolution lives in KnowledgeBaseBuilder, tested below.
    src = "def a():\n    return b()\n\ndef b():\n    return 1\n"
    extractor = ASTExtractor("python")
    components, edges = extractor.extract_from_file("m.py", "sp", src.encode())
    # The file is a `module` node beside its two functions.
    assert {c.name for c in components} == {"a", "b", "m"}
    assert ("m.a", "b") in _calls(edges)


def test_ast_extractor_unsupported_language_is_empty():
    extractor = ASTExtractor("go")
    components, edges = extractor.extract_from_file("m.go", "sp", b"package main")
    assert components == []
    assert edges == []


# --- kb_builder end-to-end ----------------------------------------------

def test_kb_builder_multilang_discovery_and_call_graph(tmp_path):
    """A polyglot repo builds one KB; call graph resolves; de-scoped langs ignored."""
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    (tmp_path / "calc.py").write_text(
        "def add(a, b):\n    return a + b\n\n"
        "def run():\n    return add(1, 2)\n"
    )
    (tmp_path / "Svc.java").write_text(
        "package com.acme;\n"
        "public class Svc {\n"
        "    public int total() { return sum(); }\n"
        "    public int sum() { return 0; }\n"
        "}\n"
    )
    (tmp_path / "svc.ts").write_text(
        "export function run() { return build(); }\n"
        "function build() { return 1; }\n"
    )
    # Go remains de-scoped and must be silently skipped, not parsed.
    (tmp_path / "ignored.go").write_text("package main\nfunc main() {}\n")

    builder = KnowledgeBaseBuilder(space_id="poly", repo_url="file://poly", commit_sha="abc123")
    kb = builder.process_repository(tmp_path, exclude_patterns=[])

    langs = kb.metadata["language_breakdown"]
    assert set(langs) == {"python", "java", "typescript"}
    assert "go" not in langs

    names = {c.name for c in kb.components}
    assert {"add", "run", "Svc", "total", "sum", "build"} <= names

    ids = {c.qualified_name: c.id for c in kb.components}
    # Same-file call resolution works across all languages.
    assert ids["com.acme.Svc.sum"] in kb.call_graph[ids["com.acme.Svc.total"]]
    assert ids["calc.add"] in kb.call_graph[ids["calc.run"]]
    assert ids["svc.build"] in kb.call_graph[ids["svc.run"]]


# --- unique, correct and stable component identity -----------------------

JAVA_OVERLOADS = '''package com.acme;

public class Calc {
    public int add() { return 0; }
    public int add(int a) { return a; }
    public int add(int a, int b) { return a + b; }
    public int add(int a, int b, int c) { return a + b + c; }
    public int run() { return add(1, 2); }
}
'''


def test_java_overloads_get_distinct_ids_and_a_non_empty_call_graph(tmp_path):
    """
    Four overloads of one method must yield four IDs, and the call graph must
    not be empty.

    Before: ``id = <space>::<qualified_name>`` carried no arity, so all four
    collapsed onto one ID *and* every call site saw 4 same-named candidates and
    was dropped as ambiguous - the class produced 5 components, 3 unique IDs and
    zero edges.
    """
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    (tmp_path / "Calc.java").write_text(JAVA_OVERLOADS)
    kb = KnowledgeBaseBuilder("sp", "file://sp", "sha").process_repository(
        tmp_path, exclude_patterns=[]
    )

    adds = [c for c in kb.components if c.name == "add"]
    assert len(adds) == 4
    assert len({c.id for c in adds}) == 4
    # They still share one qualified name - only the ID separates them.
    assert {c.qualified_name for c in adds} == {"com.acme.Calc.add"}
    assert {c.arity for c in adds} == {0, 1, 2, 3}

    run_id = _comp(kb.components, "run").id
    two_arg_id = next(c.id for c in adds if c.arity == 2)
    assert kb.call_graph, "overloaded callee left the call graph empty"
    assert kb.call_graph[run_id] == [two_arg_id]


def test_same_arity_overloads_are_separated_by_parameter_types():
    """Arity alone is not enough: ``f(String)`` and ``f(List<String>)`` collide."""
    src = '''package com.acme;

public class TrainController {
    public String retrieveByName(String name, HttpHeaders headers) { return name; }
    public String retrieveByName(List<String> names, HttpHeaders headers) { return ""; }
}
'''
    components, _ = _extract("java", "TrainController.java", src)
    overloads = [c for c in components if c.name == "retrieveByName"]
    assert len(overloads) == 2
    assert len({c.id for c in overloads}) == 2
    assert {c.arity for c in overloads} == {2}


def test_component_id_is_unchanged_by_a_parameter_rename():
    """
    The discriminator must not make an ID churn on a cosmetic edit.

    Parameter *names* are excluded from it deliberately: renaming one changes
    nothing a caller can observe, so it must not orphan inbound edges.
    """
    before, _ = _extract(
        "java", "C.java", "package p;\nclass C { void f(int a, String b) {} }\n"
    )
    after, _ = _extract(
        "java", "C.java", "package p;\nclass C { void f(int first, String second) {} }\n"
    )
    assert _comp(before, "f").id == _comp(after, "f").id


def test_adding_an_overload_does_not_rename_its_siblings():
    """The discriminator is derived from one declaration, not from the file."""
    one, _ = _extract("java", "C.java", "package p;\nclass C { void f(int a) {} }\n")
    two, _ = _extract(
        "java", "C.java", "package p;\nclass C { void f(int a) {} void f() {} }\n"
    )
    assert _comp(one, "f").id in {c.id for c in two if c.name == "f"}


def test_classes_carry_no_discriminator_and_callables_do():
    components, _ = _extract(
        "java", "Dog.java", "package p;\nclass Dog { void bark(int n) {} }\n"
    )
    assert _comp(components, "Dog").id == "sp::p.Dog"
    assert _comp(components, "bark").id.startswith("sp::p.Dog.bark#1")


@pytest.mark.parametrize("language,file_path,source", [
    ("python", "pkg/mod.py", "def m(a):\n    return a\n"),
    ("java", "C.java", "package p;\nclass C { void m(int a) {} }\n"),
    ("kotlin", "C.kt", "package p\nclass C { fun m(a: Int) {} }\n"),
    ("php", "C.php", "<?php class C { function m(int $a) {} }\n"),
    ("javascript", "a.js", "function m(a) { return a; }\n"),
    ("typescript", "a.ts", "function m(a: number) { return a; }\n"),
])
def test_every_language_stamps_arity_and_a_stable_key(language, file_path, source):
    """Identity must be uniform across languages, or one of them keeps colliding."""
    components, _ = _extract(language, file_path, source)
    target = _comp(components, "m")
    assert target.arity == 1, f"{language}: no arity captured"
    assert target.stable_key, f"{language}: no stable_key captured"
    # The stable key excludes the module/package prefix, so it survives a move.
    assert target.id.endswith(target.stable_key)


def test_stable_key_is_unchanged_by_a_file_move():
    """A path-derived namespace changes the ID; the stable key must not move."""
    before, _ = _extract("python", "lib/calc.py", "def add(a, b):\n    return a + b\n")
    after, _ = _extract("python", "core/calc.py", "def add(a, b):\n    return a + b\n")
    assert _comp(before, "add").id != _comp(after, "add").id
    assert _comp(before, "add").stable_key == _comp(after, "add").stable_key


def test_call_edges_carry_the_callers_id_and_the_call_site_arity():
    """A qualified name no longer identifies a caller, so the edge must carry the ID."""
    components, edges = _extract("java", "Calc.java", JAVA_OVERLOADS)
    run_id = _comp(components, "run").id
    calls = [e for e in edges if e.edge_type == "CALLS"]
    assert calls
    assert all(e.from_id for e in calls)
    assert [(e.from_id, e.to_name, e.to_arity) for e in calls] == [(run_id, "add", 2)]


@pytest.mark.parametrize("language, file_path, source, receiver", [
    ("java", "C.java",
     "class C { void a() { svc.m(1); } void b() { m(1); } void c() { this.m(1); } }\n",
     "svc"),
    ("kotlin", "C.kt",
     "class C { fun a() { svc.m(1) }\nfun b() { m(1) }\nfun c() { this.m(1) } }\n",
     "svc"),
    ("php", "C.php",
     "<?php class C { function a() { $svc->m(1); } function b() { m(1); } "
     "function c() { $this->m(1); } }\n",
     "$svc"),
    ("python", "c.py",
     "class C:\n    def a(self):\n        svc.m(1)\n"
     "    def b(self):\n        m(1)\n    def c(self):\n        self.m(1)\n",
     "svc"),
    ("javascript", "c.js",
     "class C { a() { svc.m(1); } b() { m(1); } c() { this.m(1); } }\n",
     "svc"),
    ("typescript", "c.ts",
     "class C { a() { svc.m(1); } b() { m(1); } c() { this.m(1); } }\n",
     "svc"),
])
def test_every_language_carries_the_call_receiver(language, file_path, source, receiver):
    """Without it resolution falls back to bare names and a call reaches its own caller.

    All three shapes are asserted together because an *absent* receiver has to stay
    distinguishable from a language that captures none: a bare call must report
    None, not the enclosing object.
    """
    _, edges = _extract(language, file_path, source)
    by_caller = {
        e.from_name.rsplit(".", 1)[-1]: e.to_receiver
        for e in edges
        if e.edge_type == "CALLS" and e.to_name == "m"
    }
    assert by_caller.get("a") == receiver, f"{language}: no receiver captured"
    assert by_caller.get("b") is None, f"{language}: invented a receiver for a bare call"
    assert (by_caller.get("c") or "").lstrip("$") in ("this", "self"), (
        f"{language}: self-call receiver not captured"
    )


def test_the_kb_declares_the_package_namespaces_its_components_live_in(tmp_path):
    """The identity an IMPORTS edge resolves against, declared by the provider."""
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    entity = tmp_path / "entity"
    entity.mkdir()
    (entity / "Trip.java").write_text("package edu.fudan.common.entity;\n"
        "public class Trip { public void id() {} }\n"
    )
    util = tmp_path / "util"
    util.mkdir()
    (util / "Response.java").write_text("package edu.fudan.common.util;\n"
        "public class Response { public void ok() {} }\n"
    )

    kb = KnowledgeBaseBuilder("ts-common@master", "file://c", "sha").process_repository(
        tmp_path, exclude_patterns=[]
    )

    assert "edu.fudan.common.entity" in kb.package_namespaces
    assert "edu.fudan.common.util" in kb.package_namespaces
    # A declaration set, not a per-component list.
    assert kb.package_namespaces == sorted(set(kb.package_namespaces))


def test_a_python_module_declares_its_module_namespace(tmp_path):
    """A module path is a declared namespace too - it is what an import names."""
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    (tmp_path / "solo.py").write_text("def go():\n    return 1\n")

    kb = KnowledgeBaseBuilder("flat@master", "file://f", "sha").process_repository(
        tmp_path, exclude_patterns=[]
    )

    assert kb.package_namespaces == ["solo"]


def test_a_space_with_no_components_declares_nothing(tmp_path):
    """Absence is representable, so discovery can tell "none" from "unknown"."""
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder

    (tmp_path / "README.txt").write_text("no parseable code here\n")

    kb = KnowledgeBaseBuilder("empty@master", "file://e", "sha").process_repository(
        tmp_path, exclude_patterns=[]
    )

    assert kb.components == []
    assert kb.package_namespaces == []


def test_raw_extracted_edges_are_readable_back_from_the_stored_kb(tmp_path):
    """
    ``call_graph`` is a lossy projection - it keeps only resolved CALLS. The raw
    edge list is persisted so re-resolution needs no re-parse.
    """
    from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder
    from lorekeeper.models.schema import KnowledgeBase

    (tmp_path / "Barker.java").write_text(
        "package com.acme;\npublic interface Barker { String makeSound(); }\n"
    )
    (tmp_path / "Dog.java").write_text(
        "package com.acme;\n"
        "public class Dog extends Animal implements Barker {\n"
        "    private Vet vet;\n"
        "    public String speak() { this.vet.checkup(); return makeSound(); }\n"
        "    public String makeSound() { return \"woof\"; }\n"
        "}\n"
    )
    kb = KnowledgeBaseBuilder("sp", "file://sp", "sha").process_repository(
        tmp_path, exclude_patterns=[]
    )
    # Exactly how S3Storage round-trips it (s3_storage.py:55,96).
    reloaded = KnowledgeBase.model_validate_json(
        kb.model_dump_json(indent=2, exclude_none=True)
    )

    raw = reloaded.extracted_edges
    assert raw
    assert {"CALLS", "INHERITS", "IMPLEMENTS"} <= {e.edge_type for e in raw}
    # Neither survives call_graph, which keeps only resolved CALLS; both survive here.
    assert ("com.acme.Dog", "Animal") in {
        (e.from_name, e.to_name) for e in raw if e.edge_type == "INHERITS"
    }
    assert ("com.acme.Dog", "Barker") in {
        (e.from_name, e.to_name) for e in raw if e.edge_type == "IMPLEMENTS"
    }
    # The receiver's declared type is what the hop above is keyed on, so it has to
    # survive the round trip too - an incremental rebuild re-resolves from this list.
    assert ("checkup", "Vet") in {
        (e.to_name, e.to_receiver_type) for e in raw if e.edge_type == "CALLS"
    }
    # `interface` is a persisted component type, not a parse-time distinction.
    assert reloaded.components
    assert next(c.type for c in reloaded.components if c.name == "Barker") == "interface"
    valid_ids = {c.id for c in reloaded.components}
    assert all(e.from_id in valid_ids for e in raw)


# --- discovery: excludes ----------------------------------------------------


def test_one_matcher_serves_the_full_and_the_incremental_path():
    """The two paths disagreed: fnmatch on one, plain substring on the other.

    The consequence was that the same commit yielded different component sets
    depending on the mode, which no care at the call sites can fix.
    """
    from lorekeeper.ingestion.kb_builder import should_exclude

    assert should_exclude("test_calculator.py", ["test_*"])
    assert should_exclude("pkg/test_calculator.py", ["test_*"])
    assert should_exclude("node_modules/pkg/index.js", ["node_modules"])
    assert not should_exclude("calculator.py", ["test_*"])


def test_an_excluded_directory_is_pruned_rather_than_walked(tmp_path, monkeypatch):
    """Discovery must not descend into an excluded tree.

    ``rglob("*")`` walked every vendored file and tested each one, so node_modules
    cost one comparison per file inside it rather than one for the directory. The
    exclusion decisions are the measurement: pruning tests the directory and stops.
    """
    from lorekeeper.ingestion import kb_builder

    (tmp_path / "app.py").write_text("def a():\n    return 1\n")
    vendored = tmp_path / "node_modules" / "pkg" / "deep"
    vendored.mkdir(parents=True)
    for i in range(3):
        (vendored / f"m{i}.py").write_text("def v():\n    return 1\n")

    tested = []
    real = kb_builder.should_exclude

    def _counting(rel_path, patterns):
        tested.append(rel_path)
        return real(rel_path, patterns)

    monkeypatch.setattr(kb_builder, "should_exclude", _counting)
    found = kb_builder.KnowledgeBaseBuilder("sp", "", "")._discover_files(
        tmp_path, ["node_modules"]
    )

    assert found == {"python": [tmp_path / "app.py"]}
    assert tested == ["node_modules", "app.py"], (
        f"the walk descended into the excluded tree: {tested}"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
