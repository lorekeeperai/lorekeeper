"""The schema represents the design's code-side node vocabulary.

Three conformance gaps, each pinned here:

- `module` was a legal type nothing emitted and `file` a legal type nothing could
  emit. Every language now emits one `module` per namespace it declares - the file
  for Python / JavaScript / TypeScript, the package for Java / Kotlin / PHP - with
  `CONTAINS` edges to the declarations directly under it; `file` is gone.
- Only Java produced `IMPORTS`. Kotlin, PHP, Python and JavaScript / TypeScript
  now do, each from its own import syntax; Terraform's absence is a stated boundary
  (a module source is a `USES_MODULE` seam, not an import).
- An `IMPORTS` edge whose target is declared in the same space resolves to that
  component's id in a new `imports` map, with `imported_by` materialized in the
  reverse index and both folded into the traversal like the other typed maps. The
  cross-space input is deliberately unchanged: the measured baseline rests on it.
"""

from __future__ import annotations

from pathlib import Path
from typing import get_args

from lorekeeper.ingestion.kb_builder import KnowledgeBaseBuilder, build_reverse_index
from lorekeeper.ingestion.languages import get_extractor
from lorekeeper.models.schema import ComponentType
from lorekeeper.query.graph_traversal import GraphTraversal
from lorekeeper.query.lazy_graph import RequestGraph
from lorekeeper.storage.local_storage import LocalStorage

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _extract(language: str, path: str, source: str, space_id: str = "sp"):
    extractor = get_extractor(language)
    assert extractor is not None
    return extractor.extract_all(path, space_id, source.encode())


def _modules(result):
    return [c for c in result.components if c.type == "module"]


def _edges(result, edge_type):
    return {(e.from_name, e.to_name) for e in result.edges if e.edge_type == edge_type}


def _imports(result):
    return {e.to_name for e in result.edges if e.edge_type == "IMPORTS"}


# --- the type vocabulary -------------------------------------------------------


def test_component_type_holds_no_value_nothing_emits():
    assert set(get_args(ComponentType)) == {
        "function",
        "class",
        "interface",
        "module",
        "method",
        "route",
        "collection",
        "document",
        "resource",
        "data_source",
        "module_call",
        "variable",
        "output",
    }


# --- module nodes and CONTAINS ---------------------------------------------------


def test_a_python_file_is_a_module_containing_its_top_level_declarations():
    result = _extract(
        "python",
        "pkg/mod.py",
        "class A:\n    def m(self):\n        return 1\n\n\ndef f():\n    return 2\n",
    )
    [module] = _modules(result)
    assert (module.qualified_name, module.name, module.file_path) == (
        "pkg.mod",
        "mod",
        "pkg/mod.py",
    )
    assert module.id == "sp::pkg.mod" and module.start_line == 1 and module.end_line == 7
    assert module.language == "python" and module.stable_key is None
    assert _edges(result, "CONTAINS") == {("pkg.mod", "pkg.mod.A"), ("pkg.mod", "pkg.mod.f")}
    assert all(e.from_id == module.id for e in result.edges if e.edge_type == "CONTAINS")


def test_a_java_package_is_a_module_and_a_packageless_file_has_none():
    result = _extract(
        "java",
        "src/main/java/com/acme/Foo.java",
        "package com.acme;\n\npublic class Foo {\n    void m() {}\n}\n",
    )
    [module] = _modules(result)
    assert (module.qualified_name, module.name) == ("com.acme", "acme")
    # A package spans files, so the node carries the directory and no span.
    assert (module.file_path, module.end_line) == ("src/main/java/com/acme", None)
    assert _edges(result, "CONTAINS") == {("com.acme", "com.acme.Foo")}
    bare = _extract("java", "Scratch.java", "public class Scratch {}\n")
    assert _modules(bare) == [] and _edges(bare, "CONTAINS") == set()


def test_javascript_typescript_kotlin_and_php_emit_their_module():
    js = _extract("javascript", "src/lib/util.js", "function a() {}\nexport const b = () => 1;\n")
    assert [m.qualified_name for m in _modules(js)] == ["src.lib.util"]
    assert ("src.lib.util", "src.lib.util.a") in _edges(js, "CONTAINS")
    ts = _extract("typescript", "x.ts", "export function f(): number { return 1 }\n")
    assert [m.qualified_name for m in _modules(ts)] == ["x"]
    kt = _extract("kotlin", "a/b/C.kt", "package a.b\n\nclass C\n")
    assert [m.qualified_name for m in _modules(kt)] == ["a.b"]
    assert ("a.b", "a.b.C") in _edges(kt, "CONTAINS")
    php = _extract("php", "app/Models/User.php", "<?php\nnamespace App\\Models;\nclass User {}\n")
    # PHP keeps the namespace's backslashes and dots the member (its existing scheme).
    assert [m.qualified_name for m in _modules(php)] == ["App\\Models"]
    assert ("App\\Models", "App\\Models.User") in _edges(php, "CONTAINS")


def test_methods_and_routes_are_not_module_members():
    result = _extract(
        "python",
        "app.py",
        "class Svc:\n    def m(self):\n        return 1\n\n\n@app.get('/x')\ndef handler():\n    return {}\n",
    )
    contains = _edges(result, "CONTAINS")
    assert contains == {("app", "app.Svc"), ("app", "app.handler")}
    assert not any(t.startswith("route:") for _, t in contains)


def test_the_builder_keeps_one_module_per_package_and_fills_contains(tmp_path: Path):
    pkg = tmp_path / "src" / "com" / "acme"
    pkg.mkdir(parents=True)
    (pkg / "A.java").write_text("package com.acme;\npublic class A {}\n")
    (pkg / "B.java").write_text("package com.acme;\npublic class B {}\n")
    kb = KnowledgeBaseBuilder("svc", "https://example.com/svc.git", "a" * 40).process_repository(
        tmp_path, exclude_patterns=[]
    )
    modules = [c for c in kb.components if c.type == "module"]
    assert [m.id for m in modules] == ["svc::com.acme"]
    assert set(kb.contains["svc::com.acme"]) == {"svc::com.acme.A", "svc::com.acme.B"}
    assert kb.kind == "code"
    graph = GraphTraversal(include_documents=False)
    graph.load_knowledge_base(kb)
    assert set(graph.get_callees("svc::com.acme")) == {"svc::com.acme.A", "svc::com.acme.B"}


# --- IMPORTS producers --------------------------------------------------------------


def test_python_imports_including_relative_ones_resolve_to_qualified_names():
    result = _extract(
        "python",
        "pkg/sub/mod.py",
        "import a.b\nimport a.c as d\nfrom a.b import C, D as E\nfrom . import x\n"
        "from ..other.m import Y\nfrom a import *\n\n\ndef f():\n    return 1\n",
    )
    assert _imports(result) == {"a.b", "a.c", "a.b.C", "a.b.D", "pkg.sub.x", "pkg.other.m.Y"}


def test_javascript_imports_resolve_relative_paths_and_read_require():
    result = _extract(
        "javascript",
        "src/lib/util.js",
        "import x from './x';\nimport { a, b as c } from '../lib/helpers.js';\n"
        "import * as ns from 'axios';\nimport './side';\nconst q = require('./q');\n"
        "function f() {}\n",
    )
    assert _imports(result) == {
        "src.lib.x",
        "src.lib.helpers.a",
        "src.lib.helpers.b",
        "axios",
        "src.lib.side",
        "src.lib.q",
    }


def test_kotlin_and_php_imports():
    kt = _extract(
        "kotlin",
        "a/b/C.kt",
        "package a.b\nimport a.b.C\nimport a.b.*\nimport a.b.D as E\n\nclass X\n",
    )
    assert _imports(kt) == {"a.b.C", "a.b.D"}
    php = _extract(
        "php",
        "app/X.php",
        "<?php\nnamespace App;\nuse App\\Models\\User;\nuse App\\Models\\{Order, Item as I};\n"
        "use function App\\helpers\\fmt;\nclass X {}\n",
    )
    assert _imports(php) == {
        "App\\Models.User",
        "App\\Models.Order",
        "App\\Models.Item",
        "App\\helpers.fmt",
    }


def test_the_importing_unit_is_the_module_for_file_scoped_languages_and_the_type_otherwise():
    py = _extract("python", "pkg/mod.py", "import json\n\n\nclass A:\n    pass\n")
    [edge] = [e for e in py.edges if e.edge_type == "IMPORTS"]
    assert (edge.from_name, edge.from_id) == ("pkg.mod", "sp::pkg.mod")
    java = _extract(
        "java", "com/acme/Foo.java", "package com.acme;\nimport java.util.List;\nclass Foo {}\n"
    )
    [edge] = [e for e in java.edges if e.edge_type == "IMPORTS"]
    assert (edge.from_name, edge.from_id) == ("com.acme.Foo", "sp::com.acme.Foo")


def test_terraform_emits_no_imports_by_stated_boundary():
    result = get_extractor("terraform").extract_all(
        "envs/prod/main.tf", "infra", (FIXTURES / "terraform/envs/prod/main.tf").read_bytes()
    )
    assert _imports(result) == set()


# --- in-space resolution --------------------------------------------------------------


def _two_module_repo(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir(parents=True)
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "pkg" / "mod.py").write_text("def f():\n    return 1\n")
    (tmp_path / "pkg" / "app.py").write_text(
        "import pkg.mod\nfrom pkg.mod import f\nimport json\n\n\ndef run():\n    return f()\n"
    )
    return tmp_path


def test_an_in_space_import_resolves_into_the_imports_map_and_its_reverse(tmp_path: Path):
    kb = KnowledgeBaseBuilder("svc", "https://example.com/svc.git", "a" * 40).process_repository(
        _two_module_repo(tmp_path), exclude_patterns=[]
    )
    # A callable's id carries its arity discriminator; the module's carries none.
    assert kb.imports["svc::pkg.app"] == sorted(["svc::pkg.mod", "svc::pkg.mod.f#0"])
    # `json` names nothing in the space: not in the map, still a raw edge.
    assert all("json" not in t for t in kb.imports["svc::pkg.app"])
    assert any(e.to_name == "json" and e.edge_type == "IMPORTS" for e in kb.extracted_edges)
    index = build_reverse_index(kb)
    assert index.imported_by["svc::pkg.mod.f#0"] == ["svc::pkg.app"]
    graph = GraphTraversal(include_documents=False)
    graph.load_knowledge_base(kb)
    assert {"svc::pkg.mod", "svc::pkg.mod.f#0"} <= set(graph.get_callees("svc::pkg.app"))


def test_the_cross_space_import_input_is_unchanged_by_in_space_resolution(tmp_path: Path):
    """Pinned on purpose: an import that resolves in-space is still offered to the
    cross-space join, as it was before module nodes. Narrowing that input would move the
    measured IMPORTS baseline and is a decision for when the corpus can be re-run."""
    builder = KnowledgeBaseBuilder("svc", "https://example.com/svc.git", "a" * 40)
    builder.process_repository(_two_module_repo(tmp_path), exclude_patterns=[])
    assert {r.imported_qualified_name for r in builder.symbol_imports} >= {
        "pkg.mod.f",
        "pkg.mod",
        "json",
    }


def test_a_flagless_reverse_answer_includes_importers(tmp_path: Path):
    kb = KnowledgeBaseBuilder("svc", "https://example.com/svc.git", "a" * 40).process_repository(
        _two_module_repo(tmp_path / "repo"), exclude_patterns=[]
    )
    store = LocalStorage(tmp_path / "kb")
    store.write_knowledge_base(kb)
    store.write_reverse_index(build_reverse_index(kb))
    graph = RequestGraph(store, include_docs=False)
    assert graph.ensure_space("svc")
    graph.ensure_reverse("svc")
    assert "svc::pkg.app" in graph.traverser.get_callers("svc::pkg.mod.f#0")


# --- a module is never a callee (found by the benchmark run, 2026-09-23) ----------


def test_a_call_never_resolves_to_a_module_node(tmp_path: Path):
    """`static/js/x.min.js` is a module named `min`; a call to `min(...)` must not land
    on it. The benchmark found 19 such edges in Train Ticket: a module has no body to
    call, so it can never be a callee, whatever its name."""
    (tmp_path / "min.py").write_text("def helper():\n    return 1\n")
    (tmp_path / "app.py").write_text("def pick(values):\n    return min(values)\n")
    kb = KnowledgeBaseBuilder("svc", "https://example.com/svc.git", "a" * 40).process_repository(
        tmp_path, exclude_patterns=[])
    module_ids = {c.id for c in kb.components if c.type == "module"}
    assert "svc::min" in module_ids
    callees = {t for targets in kb.call_graph.values() for t in targets}
    assert not callees & module_ids, "a call resolved to a module node"
    assert kb.call_graph == {}, "the builtin `min` names nothing in the space"
