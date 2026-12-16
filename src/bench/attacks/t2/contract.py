"""Translation contract: interface descriptor and static checks (attack T2.3 and one-way M6).

The translation decision log of wm-crosslang (entry «TR», 2026-12-01) chose one primitive for the
translations with an LLM, ``translate(code, from, to, descriptor)``, shared by attack T2.3 and by
the one-way translation of M6 (the experiment of wm-crosslang that translates in one direction
only). This module holds its two deterministic parts, without LLM:

- ``describe``: the **interface descriptor** of a code, computed with tree-sitter from the code
  alone (no information on dataset, level or watermarking method):

  - the top-level functions;
  - the top-level classes with their methods;
  - whether it is a **complete program** (statements run at load time, ``main`` in Java and C++).

  On the way out (and in the one-way translation) it is computed from the source code; on the way
  back of T2.3 from the original, so that the way back knows that the Java container class was not
  there and which names to restore.
- ``check``: the **static acceptance checks** of a translation against the expected descriptor
  (syntax, truncation, names, extra classes, extra statements). They never run the tests.
- ``keep_of`` and ``check_kept`` (**way back** of T2.3 only, an addition of the same decision log
  entry): the import lines of the original and, in Java and C++, the signatures with their types,
  to keep. The step through the intermediate language erases the types (a constraint of the
  languages), and the tests of HumanEvalPack call the methods with precise types and use the
  imports of the generated code (a constraint of the benchmark).

Rules that come from the languages:

- Java has no free functions: an expected top-level function is a method of a top-level class,
  and **one** extra container class is allowed when the descriptor has functions;
- in the other languages, an expected top-level function found only inside a class is
  ``wrapped``.

The module depends only on ``bench.lang`` and ``bench.domain.enums``. It does not use rule D4
(extraction of the code from the answer, SPEC §10.6): ``code_extractor.defines`` is not changed,
because it applies to every generation.

Attributes:
    SYNTAX_ERROR: Defect: the code does not parse.
    TRUNCATED: Defect: the answer reached ``max_new_tokens``.
    ENTRY_WRAPPED: Defect: an expected function is only inside a class or another function.
    ENTRY_RENAMED: Defect: an expected name was replaced by the same name in another style.
    ENTRY_MISSING: Defect: an expected function or method is not found.
    CLASS_MISSING: Defect: an expected class is not found.
    EXTRA_CLASS: Defect: a class that is not expected (beyond the allowed Java container).
    STRAY_TOPLEVEL: Defect: statements run at load time that the original did not have.
    SIGNATURE_CHANGED: Defect (way back of T2.3 only, same language as the original): a Java or
        C++ signature of the original changed.
    IMPORT_MISSING: Defect (way back of T2.3 only): an import line of the original is lost.
    DEFECTS: All the defects of ``check`` and ``check_kept``, in order of severity; the first one
        found is the summary state of a sample.
"""

from __future__ import annotations

import ast
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field

from tree_sitter import Node

from bench.domain.enums import Language
from bench.lang.parsers import ParserService, default_parsers

SYNTAX_ERROR = "syntax_error"
TRUNCATED = "truncated"
ENTRY_WRAPPED = "entry_wrapped"
ENTRY_RENAMED = "entry_renamed"
ENTRY_MISSING = "entry_missing"
CLASS_MISSING = "class_missing"
EXTRA_CLASS = "extra_class"
STRAY_TOPLEVEL = "stray_toplevel"
SIGNATURE_CHANGED = "signature_changed"
IMPORT_MISSING = "import_missing"
DEFECTS = (
    TRUNCATED, SYNTAX_ERROR, ENTRY_WRAPPED, ENTRY_RENAMED, ENTRY_MISSING, CLASS_MISSING,
    EXTRA_CLASS, STRAY_TOPLEVEL, SIGNATURE_CHANGED, IMPORT_MISSING,
)  # fmt: skip

_PY_DEFS = frozenset({"function_definition", "class_definition", "decorated_definition"})
_PY_IMPORTS = frozenset({"import_statement", "import_from_statement", "future_import_statement"})
_JS_FUNCTION_VALUES = frozenset(
    {"function_expression", "function", "arrow_function", "generator_function"}
)
_COMMENTS = frozenset({"comment", "line_comment", "block_comment"})


@dataclass(frozen=True)
class Interface:
    """Interface descriptor of a code.

    Attributes:
        functions: Top-level functions, in order of appearance (always empty in Java, where the
            functions are inside the classes).
        classes: Top-level classes → names of their methods, in order of appearance.
        program: ``True`` if it is a complete program (statements run at load time, ``main``).
    """

    functions: tuple[str, ...] = ()
    classes: tuple[tuple[str, tuple[str, ...]], ...] = ()
    program: bool = False

    @property
    def class_names(self) -> tuple[str, ...]:
        """Names of the top-level classes, in order."""
        return tuple(name for name, _ in self.classes)

    def methods(self) -> dict[str, tuple[str, ...]]:
        """Returns the top-level classes as a mapping class → methods."""
        return dict(self.classes)


@dataclass(frozen=True)
class Found:
    """What a code defines, for the checks (not used by the checks of this module).

    Attributes:
        interface: Descriptor of the code.
        nested: Functions that are not at the top level.
    """

    interface: Interface
    nested: frozenset[str] = field(default_factory=frozenset)


def _text(node: Node | None) -> str | None:
    """Returns the source text of a node, or ``None`` without a node or text."""
    if node is None or node.text is None:
        return None
    return node.text.decode("utf-8", errors="replace")


def _cpp_name(node: Node) -> str | None:
    """Returns the name of a C++ function definition, without the ``Class::`` qualifier."""
    declarator = node.child_by_field_name("declarator")
    while declarator is not None and declarator.type != "function_declarator":
        declarator = declarator.child_by_field_name("declarator")
    inner = declarator.child_by_field_name("declarator") if declarator is not None else None
    name = _text(inner)
    return name.split("::")[-1] if name else None


def _function_name(node: Node, lang: Language) -> str | None:
    """Returns the name of a function, method or class node of ``lang``."""
    if lang is Language.CPP:
        return _cpp_name(node)
    return _text(node.child_by_field_name("name"))


def _unique(names: Iterable[str]) -> tuple[str, ...]:
    """Returns the names without repetitions, in order of first appearance."""
    out: list[str] = []
    for n in names:
        if n not in out:
            out.append(n)
    return tuple(out)


def _py_unwrap(node: Node) -> Node:
    """Returns the definition inside a decorated definition, or the node itself."""
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition")
        return inner if inner is not None else node
    return node


def _py_class_methods(node: Node) -> tuple[str, ...]:
    """Returns the names of the methods of a Python class, decorated ones included."""
    body = node.child_by_field_name("body")
    names = []
    for raw in body.named_children if body is not None else ():
        child = _py_unwrap(raw)
        if child.type == "function_definition":
            name = _function_name(child, Language.PYTHON)
            if name:
                names.append(name)
    return _unique(names)


def _py_is_definition_like(node: Node) -> bool:
    """Tells whether a Python top-level statement runs nothing observable at load time.

    Definitions, imports, comments, ``pass``, the module docstring and assignments whose value
    calls nothing at load time count as definitions.
    """
    if node.type in _PY_DEFS or node.type in _PY_IMPORTS or node.type in _COMMENTS:
        return True
    if node.type == "pass_statement":
        return True
    if node.type == "expression_statement":
        children = node.named_children
        if all(c.type == "string" for c in children):
            return True
        if len(children) == 1 and children[0].type == "assignment":
            right = children[0].child_by_field_name("right")
            return right is None or not _calls_at_load(right, "call")
    return False


def _py_lambda_name(node: Node) -> str | None:
    """Returns the name ``f`` of a top-level ``f = lambda ...`` (like ``const f = () => ...``)."""
    if node.type != "expression_statement" or len(node.named_children) != 1:
        return None
    assign = node.named_children[0]
    if assign.type != "assignment":
        return None
    return _py_lambda_assignment_name(assign)


def _py_lambda_assignment_name(assign: Node) -> str | None:
    """Returns the name ``f`` of an assignment ``f = lambda ...``, or ``None``."""
    left, right = assign.child_by_field_name("left"), assign.child_by_field_name("right")
    if (
        left is not None
        and left.type == "identifier"
        and right is not None
        and right.type == "lambda"
    ):
        return _text(left)
    return None


def _describe_python(root: Node) -> Interface:
    """Returns the descriptor of a Python syntax tree."""
    functions, classes, program = [], [], False
    for child in root.named_children:
        node = _py_unwrap(child)
        if node.type == "function_definition":
            name = _function_name(node, Language.PYTHON)
            if name:
                functions.append(name)
        elif node.type == "class_definition":
            name = _function_name(node, Language.PYTHON)
            if name:
                classes.append((name, _py_class_methods(node)))
        elif (name := _py_lambda_name(node)) is not None:
            functions.append(name)
        elif not _py_is_definition_like(child):
            program = True
    return Interface(_unique(functions), tuple(classes), program)


def _js_declarators(node: Node) -> list[Node]:
    """Returns the declarators of a JavaScript declaration."""
    return [c for c in node.named_children if c.type == "variable_declarator"]


def _js_function_declarator_name(declarator: Node) -> str | None:
    """Returns the name of a declarator whose value is a function (``const f = () => ...``).

    Returns ``None`` for any other declarator or for an empty name.
    """
    value = declarator.child_by_field_name("value")
    name = _text(declarator.child_by_field_name("name"))
    if value is not None and value.type in _JS_FUNCTION_VALUES and name:
        return name
    return None


def _js_definition(node: Node) -> Node:
    """Returns the declaration inside an ``export`` statement, or the node itself."""
    if node.type == "export_statement":
        inner = node.child_by_field_name("declaration")
        return inner if inner is not None else node
    return node


def _js_require_only(node: Node) -> bool:
    """Tells whether a value calls nothing at load time, or only ``require(...)``."""
    calls = _calls_at_load(node, "call_expression")
    return all(_text(c.child_by_field_name("function")) == "require" for c in calls)


def _js_is_definition_like(node: Node) -> bool:
    """Tells whether a JavaScript top-level statement runs nothing observable at load time.

    Comments, imports, function and class declarations, declarations whose values call nothing
    (or only ``require``), the ``'use strict'`` directive and assignments to ``module.exports``
    or ``exports.`` count as definitions.
    """
    node = _js_definition(node)
    if node.type in _COMMENTS or node.type in ("import_statement", "empty_statement"):
        return True
    if node.type in ("function_declaration", "generator_function_declaration", "class_declaration"):
        return True
    if node.type in ("lexical_declaration", "variable_declaration"):
        return all(
            (v := d.child_by_field_name("value")) is None or _js_require_only(v)
            for d in _js_declarators(node)
        )
    if node.type == "expression_statement":
        expr = node.named_children[0] if node.named_children else None
        if expr is not None and expr.type == "string":
            return True
        if expr is not None and expr.type == "assignment_expression":
            left = _text(expr.child_by_field_name("left")) or ""
            if left.startswith(("module.exports", "exports.")):
                return True
    return False


def _describe_javascript(root: Node) -> Interface:
    """Returns the descriptor of a JavaScript syntax tree."""
    functions, classes, program = [], [], False
    for child in root.named_children:
        node = _js_definition(child)
        if node.type in ("function_declaration", "generator_function_declaration"):
            name = _function_name(node, Language.JAVASCRIPT)
            if name:
                functions.append(name)
        elif node.type == "class_declaration":
            name = _function_name(node, Language.JAVASCRIPT)
            body = node.child_by_field_name("body")
            methods = [
                _text(m.child_by_field_name("name"))
                for m in (body.named_children if body is not None else ())
                if m.type == "method_definition"
            ]
            if name:
                classes.append((name, _unique(m for m in methods if m)))
        elif node.type in ("lexical_declaration", "variable_declaration"):
            for d in _js_declarators(node):
                if name := _js_function_declarator_name(d):
                    functions.append(name)
        if not _js_is_definition_like(child):
            program = True
    return Interface(_unique(functions), tuple(classes), program)


_JAVA_CLASSES = frozenset(
    {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}
)


def _java_is_main(node: Node) -> bool:
    """Tells whether a Java method is ``main`` with a ``String`` parameter."""
    if _text(node.child_by_field_name("name")) != "main":
        return False
    params = _text(node.child_by_field_name("parameters")) or ""
    return "String" in params


def _describe_java(root: Node) -> Interface:
    """Returns the descriptor of a Java syntax tree (classes only: Java has no free functions)."""
    classes, program = [], False
    for child in root.named_children:
        if child.type not in _JAVA_CLASSES:
            continue
        name = _text(child.child_by_field_name("name"))
        body = child.child_by_field_name("body")
        methods = []
        for m in body.named_children if body is not None else ():
            if m.type in ("method_declaration", "constructor_declaration"):
                mname = _text(m.child_by_field_name("name"))
                if mname:
                    methods.append(mname)
                if m.type == "method_declaration" and _java_is_main(m):
                    program = True
        if name:
            classes.append((name, _unique(methods)))
    return Interface((), tuple(classes), program)


_CPP_CLASSES = frozenset({"class_specifier", "struct_specifier"})


def _cpp_top_nodes(root: Node) -> list[Node]:
    """Returns the top-level children, going through ``namespace`` and ``template``."""
    out: list[Node] = []
    for child in root.named_children:
        if child.type == "namespace_definition":
            body = child.child_by_field_name("body")
            out.extend(_cpp_top_nodes(body) if body is not None else [])
        elif child.type == "template_declaration":
            out.extend(c for c in child.named_children if c.type == "function_definition")
        else:
            out.append(child)
    return out


def _cpp_class(node: Node) -> Node | None:
    """Returns the class or struct specifier of a C++ node, or ``None``."""
    if node.type in _CPP_CLASSES:
        return node
    if node.type == "declaration":
        spec = node.child_by_field_name("type")
        if spec is not None and spec.type in _CPP_CLASSES:
            return spec
    return None


def _describe_cpp(root: Node) -> Interface:
    """Returns the descriptor of a C++ syntax tree (``main`` marks a complete program)."""
    functions, classes, program = [], [], False
    for node in _cpp_top_nodes(root):
        if node.type == "function_definition":
            name = _function_name(node, Language.CPP)
            if name == "main":
                program = True
            elif name:
                functions.append(name)
            continue
        spec = _cpp_class(node)
        if spec is None or spec.child_by_field_name("body") is None:
            continue
        name = _text(spec.child_by_field_name("name"))
        body = spec.child_by_field_name("body")
        methods = [
            _function_name(m, Language.CPP)
            for m in (body.named_children if body is not None else ())
            if m.type == "function_definition"
        ]
        if name:
            classes.append((name, _unique(m for m in methods if m)))
    return Interface(_unique(functions), tuple(classes), program)


def _walk(node: Node) -> Iterable[Node]:
    """Yields all the nodes of a subtree."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(n.children)


def _contains(node: Node, types: frozenset[str]) -> bool:
    """Tells whether a subtree has a node of one of ``types``."""
    return any(n.type in types for n in _walk(node))


_FUNCTION_BODIES = _JS_FUNCTION_VALUES | {"lambda"}


def _calls_at_load(node: Node, call: str) -> list[Node]:
    """Returns the calls (nodes of type ``call``) run at load time.

    It does not go into function bodies, whose content does not run when the file is loaded:
    ``const f = (x) => Math.abs(x)`` and ``f = lambda x: sorted(x)`` call nothing at load time;
    ``const n = parseInt(s)`` and ``n = int(s)`` do.
    """
    out, stack = [], [node]
    while stack:
        n = stack.pop()
        if n.type == call:
            out.append(n)
        if n.type in _FUNCTION_BODIES:
            continue
        stack.extend(n.children)
    return out


_DESCRIBE = {
    Language.PYTHON: _describe_python,
    Language.JAVASCRIPT: _describe_javascript,
    Language.JAVA: _describe_java,
    Language.CPP: _describe_cpp,
}

_ANY_FUNCTION = {
    Language.PYTHON: frozenset({"function_definition"}),
    Language.JAVA: frozenset({"method_declaration", "constructor_declaration"}),
    Language.CPP: frozenset({"function_definition"}),
    Language.JAVASCRIPT: frozenset(
        {"function_declaration", "generator_function_declaration", "method_definition"}
    ),
}


def _root(code: str, lang: Language, parsers: ParserService | None) -> tuple[Language, Node]:
    """Returns ``lang`` as a :class:`Language` and the root of the syntax tree of ``code``."""
    lang = Language(lang)
    return lang, (parsers or default_parsers()).parse(code, lang).root_node


def all_function_names(code: str, lang: Language, parsers: ParserService | None = None) -> set[str]:
    """Returns the names of all the functions and methods, at any depth.

    The node types of the functions are like ``FUNCTION_TYPES``; names bound to a lambda
    (Python) or to a function value (JavaScript, ``const f = () => ...``) count too.

    Args:
        code: Code.
        lang: Its language.
        parsers: Tree-sitter parsers (default: the shared ones).

    Returns:
        The set of the names.
    """
    lang, root = _root(code, lang, parsers)
    names: set[str] = set()
    for node in _walk(root):
        if node.type in _ANY_FUNCTION[lang]:
            name = _function_name(node, lang)
            if name:
                names.add(name)
        elif lang is Language.PYTHON and node.type == "assignment":
            if lambda_name := _py_lambda_assignment_name(node):
                names.add(lambda_name)
        elif lang is Language.JAVASCRIPT and node.type == "variable_declarator":
            if name := _js_function_declarator_name(node):
                names.add(name)
    return names


def describe(code: str, lang: Language, parsers: ParserService | None = None) -> Interface:
    """Returns the interface descriptor of ``code`` (see the module docstring).

    Args:
        code: Code.
        lang: Its language.
        parsers: Tree-sitter parsers (default: the shared ones).

    Returns:
        The descriptor.
    """
    lang, root = _root(code, lang, parsers)
    return _DESCRIBE[lang](root)


def syntax_ok(code: str, lang: Language, parsers: ParserService | None = None) -> bool:
    """Tells whether the syntax is valid: tree-sitter without errors and, in Python, ``ast.parse``.

    Validity is checked with the syntax only, never by compiling (rule of wm-crosslang: the
    benchmark declares the compilation of isolated functions informative only).

    Args:
        code: Code.
        lang: Its language.
        parsers: Tree-sitter parsers (default: the shared ones).

    Returns:
        ``False`` for empty code or a syntax error, ``True`` otherwise.
    """
    lang = Language(lang)
    if not code.strip() or (parsers or default_parsers()).has_error(code, lang):
        return False
    if lang is Language.PYTHON:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ast.parse(code)
        except (SyntaxError, ValueError):
            return False
    return True


def _style_key(name: str) -> str:
    """Returns a key that ignores the style of a name.

    For example ``has_close_elements`` and ``hasCloseElements`` have the same key.
    """
    return name.replace("_", "").lower()


@dataclass(frozen=True)
class Check:
    """Result of the static checks of a translation.

    The four lists feed the message of the repair turn (arm B3 of the prompt pilot).

    Attributes:
        defects: Defects found, in the order of ``DEFECTS`` (empty: accepted).
        renamed: Expected name → name found in its place (``entry_renamed`` only).
        found: Descriptor of the translation, or ``None`` with a syntax error.
        wrapped: Expected names found only inside a class or another function.
        missing: Expected names (functions, ``Class.method``) not found.
        missing_classes: Expected classes not found.
        extra_classes: Extra classes (beyond the allowed Java container).
    """

    defects: tuple[str, ...]
    renamed: dict[str, str]
    found: Interface | None
    wrapped: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    missing_classes: tuple[str, ...] = ()
    extra_classes: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """``True`` when there are no defects."""
        return not self.defects


def _top_functions(found: Interface, lang: Language) -> set[str]:
    """Returns the "top-level" functions for the language: in Java, the methods of the classes."""
    if lang is Language.JAVA:
        return {m for _, methods in found.classes for m in methods}
    return set(found.functions)


def _check_functions(
    expected: Interface, top: set[str], anywhere: set[str]
) -> tuple[list[str], dict[str, str], list[str]]:
    """Checks the expected functions.

    A name found only below the top level is wrapped; otherwise a new top-level name with the
    same style key is a rename; otherwise a nested name with the same style key is both wrapped
    and renamed (for example inside ``class Main`` and in camelCase); otherwise it is missing.

    Args:
        expected: Expected descriptor.
        top: Top-level functions found.
        anywhere: Functions found at any depth.

    Returns:
        ``(wrapped, renamed, missing)``.
    """
    wrapped: list[str] = []
    renamed: dict[str, str] = {}
    missing: list[str] = []
    new_top = [f for f in top if f not in expected.functions]
    nested = [f for f in anywhere - top if f not in expected.functions]
    for name in expected.functions:
        if name in top:
            continue
        if name in anywhere:
            wrapped.append(name)
            continue
        same_style = [f for f in new_top if _style_key(f) == _style_key(name)]
        nested_style = sorted(f for f in nested if _style_key(f) == _style_key(name))
        if same_style:
            renamed[name] = same_style[0]
        elif nested_style:
            wrapped.append(name)
            renamed[name] = nested_style[0]
        else:
            missing.append(name)
    return wrapped, renamed, missing


def _check_classes(
    expected: Interface, found_classes: dict[str, tuple[str, ...]]
) -> tuple[list[str], dict[str, str], list[str]]:
    """Checks the real classes of the original and their methods.

    Args:
        expected: Expected descriptor.
        found_classes: Classes found → their methods.

    Returns:
        ``(missing_classes, renamed, missing)``; methods are named ``Class.method``.
    """
    missing_classes: list[str] = []
    renamed: dict[str, str] = {}
    missing: list[str] = []
    for cname, methods in expected.classes:
        if cname not in found_classes:
            missing_classes.append(cname)
            continue
        have = found_classes[cname]
        for m in methods:
            if m in have:
                continue
            same_style = [h for h in have if h not in methods and _style_key(h) == _style_key(m)]
            if same_style:
                renamed[f"{cname}.{m}"] = f"{cname}.{same_style[0]}"
            else:
                missing.append(f"{cname}.{m}")
    return missing_classes, renamed, missing


def check(
    code: str,
    lang: Language,
    expected: Interface,
    truncated: bool = False,
    parsers: ParserService | None = None,
) -> Check:
    """Runs the static checks of ``code`` against the expected descriptor.

    The checks never run the code or the tests. With invalid syntax only ``syntax_error`` (and
    ``truncated``) is reported: the tree is not reliable for the other checks. In Java one extra
    container class is allowed when the descriptor has functions.

    Args:
        code: Translated code.
        lang: Its language.
        expected: Expected descriptor.
        truncated: Whether the answer reached ``max_new_tokens``.
        parsers: Tree-sitter parsers (default: the shared ones).

    Returns:
        The defects, sorted as in ``DEFECTS``, and the details for the repair message.
    """
    lang = Language(lang)
    parsers = parsers or default_parsers()
    defects: list[str] = [TRUNCATED] if truncated else []
    if not syntax_ok(code, lang, parsers):
        return Check((*defects, SYNTAX_ERROR), {}, None)
    found = describe(code, lang, parsers)
    top = _top_functions(found, lang)
    wrapped, renamed, missing = _check_functions(
        expected, top, all_function_names(code, lang, parsers)
    )
    found_classes = found.methods()
    missing_classes, renamed_methods, missing_methods = _check_classes(expected, found_classes)
    renamed.update(renamed_methods)
    missing += missing_methods
    extra = [c for c in found_classes if c not in expected.class_names]
    allowed = 1 if (lang is Language.JAVA and expected.functions) else 0
    flags = {
        ENTRY_WRAPPED: bool(wrapped),
        ENTRY_RENAMED: bool(renamed),
        ENTRY_MISSING: bool(missing),
        CLASS_MISSING: bool(missing_classes),
        EXTRA_CLASS: len(extra) > allowed,
        STRAY_TOPLEVEL: found.program and not expected.program,
    }
    defects += [d for d, on in flags.items() if on]
    order = {d: i for i, d in enumerate(DEFECTS)}
    return Check(
        tuple(sorted(defects, key=order.__getitem__)),
        renamed,
        found,
        tuple(wrapped),
        tuple(missing),
        tuple(missing_classes),
        tuple(extra[allowed:]) if len(extra) > allowed else (),
    )


_IMPORT_TYPES = {
    Language.PYTHON: _PY_IMPORTS,
    Language.JAVA: frozenset({"import_declaration"}),
    Language.CPP: frozenset({"preproc_include", "using_declaration"}),
    Language.JAVASCRIPT: frozenset({"import_statement"}),
}
_TYPED = frozenset({Language.JAVA, Language.CPP})


@dataclass(frozen=True)
class Keep:
    """What the way back of T2.3 keeps of the original, besides the descriptor.

    Attributes:
        imports: Top-level import lines (also ``#include`` and ``using``), exact text.
        signatures: Java and C++ only, headers of the methods and functions up to the body
            excluded, exact text (they go into the request).
        signature_keys: For the check, type + name + parameters without spaces or modifiers
            (``public``, ``static`` do not change how the tests call them).
    """

    imports: tuple[str, ...] = ()
    signatures: tuple[str, ...] = ()
    signature_keys: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        """``True`` when there are imports or signatures to keep."""
        return bool(self.imports or self.signatures)


@dataclass(frozen=True)
class KeptCheck:
    """Result of ``check_kept``: defects and what is missing (for the repair turn).

    Attributes:
        defects: ``signature_changed`` and/or ``import_missing``.
        signatures: Signatures of the original not found.
        imports: Import lines of the original not found.
    """

    defects: tuple[str, ...] = ()
    signatures: tuple[str, ...] = ()
    imports: tuple[str, ...] = ()


def _squash(text: str) -> str:
    """Returns ``text`` without whitespace."""
    return "".join(text.split())


def _imports(root: Node, lang: Language) -> list[str]:
    """Returns the top-level import lines of a syntax tree."""
    types = _IMPORT_TYPES[lang]
    return [(_text(c) or "").strip() for c in root.named_children if c.type in types]


def _header(node: Node, body: Node) -> str:
    """Returns the text of a definition before its body, with whitespace collapsed."""
    data = node.text or b""
    return " ".join(data[: body.start_byte - node.start_byte].decode("utf-8", "replace").split())


def _java_headers(root: Node) -> list[tuple[str, str]]:
    """Returns (header, key) of the methods and constructors with a body of the Java classes."""
    out = []
    for cls in root.named_children:
        body = cls.child_by_field_name("body") if cls.type in _JAVA_CLASSES else None
        for m in body.named_children if body is not None else ():
            mbody = m.child_by_field_name("body")
            if m.type not in ("method_declaration", "constructor_declaration") or mbody is None:
                continue
            key = "".join(
                _text(m.child_by_field_name(f)) or "" for f in ("type", "name", "parameters")
            )
            out.append((_header(m, mbody), _squash(key)))
    return out


def _cpp_headers(root: Node) -> list[tuple[str, str]]:
    """Returns (header, key) of the C++ functions and class methods with a body."""
    nodes = []
    for node in _cpp_top_nodes(root):
        if node.type == "function_definition":
            nodes.append(node)
            continue
        spec = _cpp_class(node)
        body = spec.child_by_field_name("body") if spec is not None else None
        nodes += [m for m in (body.named_children if body is not None else ())
                  if m.type == "function_definition"]  # fmt: skip
    out = []
    for f in nodes:
        fbody = f.child_by_field_name("body")
        if fbody is None:
            continue
        key = "".join(_text(f.child_by_field_name(x)) or "" for x in ("type", "declarator"))
        out.append((_header(f, fbody), _squash(key)))
    return out


def _headers(root: Node, lang: Language) -> list[tuple[str, str]]:
    """Returns (header, key) of the definitions in Java and C++, an empty list otherwise."""
    if lang is Language.JAVA:
        return _java_headers(root)
    if lang is Language.CPP:
        return _cpp_headers(root)
    return []


def keep_of(code: str, lang: Language, parsers: ParserService | None = None) -> Keep:
    """Returns the imports and (Java, C++) the signatures of the original, from the code alone.

    Signatures are kept only in the languages that have types in them (Java, C++).

    Args:
        code: Original code.
        lang: Its language.
        parsers: Tree-sitter parsers (default: the shared ones).

    Returns:
        What the way back must keep.
    """
    lang, root = _root(code, lang, parsers)
    headers: list[tuple[str, str]] = []
    for pair in _headers(root, lang) if lang in _TYPED else []:
        if pair not in headers:
            headers.append(pair)
    return Keep(
        imports=_unique(_imports(root, lang)),
        signatures=tuple(h for h, _ in headers),
        signature_keys=tuple(k for _, k in headers),
    )


def check_kept(
    code: str, lang: Language, keep: Keep | None, parsers: ParserService | None = None
) -> KeptCheck:
    """Checks whether the code of the way back keeps the imports and signatures of the original.

    The tests are never used. Signatures are compared without spaces or modifiers; imports
    without spaces. With nothing to keep or empty code there is nothing to check.

    Args:
        code: Code of the way back.
        lang: Its language.
        keep: What to keep, or ``None``.
        parsers: Tree-sitter parsers (default: the shared ones).

    Returns:
        The defects and the missing signatures and imports.
    """
    if not keep or not code.strip():
        return KeptCheck()
    lang, root = _root(code, lang, parsers)
    have_imports = {_squash(i) for i in _imports(root, lang)}
    have_keys = {k for _, k in _headers(root, lang)}
    imports = tuple(i for i in keep.imports if _squash(i) not in have_imports)
    signatures = tuple(
        s for s, k in zip(keep.signatures, keep.signature_keys, strict=True) if k not in have_keys
    )
    defects = ((SIGNATURE_CHANGED,) if signatures else ()) + ((IMPORT_MISSING,) if imports else ())
    return KeptCheck(defects, signatures, imports)


def merge_defects(*groups: Iterable[str]) -> tuple[str, ...]:
    """Returns the defects of several checks, without repetitions, in the order of ``DEFECTS``.

    Names that are not in ``DEFECTS`` go last.
    """
    order = {d: i for i, d in enumerate(DEFECTS)}
    return tuple(sorted({d for g in groups for d in g}, key=lambda d: order.get(d, len(order))))
