"""Contratto di traduzione (T2.3 e M6 della tesi di S. Faraulo; decision log «TR», 2026-12-01).

Una sola primitiva per le traduzioni con LLM: ``translate(codice, da, verso, descrittore)``. Qui ci
sono le due parti deterministiche, senza LLM:

- :func:`describe`: il **descrittore d'interfaccia** di un codice, calcolato con tree-sitter dal
  solo codice (nessuna informazione su dataset, livello o metodo di watermark):
  - le funzioni di primo livello;
  - le classi di primo livello con i loro metodi;
  - se è un **programma completo** (istruzioni eseguite al caricamento, ``main`` in Java e C++).

  All'andata (e nella sola andata) si calcola dal codice sorgente; al ritorno di T2.3
  dall'originale, così il ritorno sa che la classe contenitore di Java non c'era e quali nomi
  ripristinare.
- :func:`check`: i **controlli statici di accettazione** di una traduzione rispetto al descrittore
  atteso (sintassi, troncamento, nomi, classi in più, istruzioni in più). Non eseguono mai i test.
- :func:`keep_of` e :func:`check_kept` (solo **al ritorno** di T2.3, opzione A del decision log
  «TR»): le righe di import dell'originale e, in Java e C++, le firme con i tipi, da conservare.
  Il passaggio nel linguaggio intermedio cancella i tipi [L], e i test di HumanEvalPack chiamano i
  metodi con tipi precisi e usano gli import del codice generato [B].

Regole per linguaggio [L]:

- Java non ha funzioni libere: una funzione attesa «di primo livello» è un metodo di una classe di
  primo livello, ed è ammessa **una** classe contenitore in più se il descrittore ha funzioni;
- negli altri linguaggi una funzione attesa di primo livello che si trova solo dentro una classe è
  ``wrapped``.

Dipende solo da ``bench.lang`` e ``bench.domain.enums`` (niente D4: ``code_extractor.defines`` non
si tocca, vale per tutte le generazioni).
"""

from __future__ import annotations

import ast
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field

from tree_sitter import Node

from bench.domain.enums import Language
from bench.lang.parsers import ParserService, default_parsers

# Difetti trovati da check(), in ordine di gravità (il primo è lo stato riassuntivo).
SYNTAX_ERROR = "syntax_error"
TRUNCATED = "truncated"
ENTRY_WRAPPED = "entry_wrapped"
ENTRY_RENAMED = "entry_renamed"
ENTRY_MISSING = "entry_missing"
CLASS_MISSING = "class_missing"
EXTRA_CLASS = "extra_class"
STRAY_TOPLEVEL = "stray_toplevel"
# Solo al ritorno di T2.3 (stesso linguaggio dell'originale; opzione A, decision log «TR»).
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
    """Descrittore d'interfaccia di un codice.

    Attributes:
        functions: funzioni di primo livello, in ordine di comparsa (in Java sempre vuoto: le
            funzioni stanno nelle classi).
        classes: classi di primo livello → nomi dei loro metodi, in ordine di comparsa.
        program: ``True`` se è un programma completo (istruzioni eseguite al caricamento, ``main``).
    """

    functions: tuple[str, ...] = ()
    classes: tuple[tuple[str, tuple[str, ...]], ...] = ()
    program: bool = False

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.classes)

    def methods(self) -> dict[str, tuple[str, ...]]:
        return dict(self.classes)


@dataclass(frozen=True)
class Found:
    """Che cosa definisce un codice, per i controlli."""

    interface: Interface
    nested: frozenset[str] = field(default_factory=frozenset)  # funzioni non di primo livello


def _text(node: Node | None) -> str | None:
    if node is None or node.text is None:
        return None
    return node.text.decode("utf-8", errors="replace")


def _cpp_name(node: Node) -> str | None:
    declarator = node.child_by_field_name("declarator")
    while declarator is not None and declarator.type != "function_declarator":
        declarator = declarator.child_by_field_name("declarator")
    inner = declarator.child_by_field_name("declarator") if declarator is not None else None
    name = _text(inner)
    return name.split("::")[-1] if name else None


def _function_name(node: Node, lang: Language) -> str | None:
    if lang is Language.CPP:
        return _cpp_name(node)
    return _text(node.child_by_field_name("name"))


def _unique(names: Iterable[str]) -> tuple[str, ...]:
    out: list[str] = []
    for n in names:
        if n not in out:
            out.append(n)
    return tuple(out)


# ---------------------------------------------------------------------------------- Python


def _py_unwrap(node: Node) -> Node:
    if node.type == "decorated_definition":
        inner = node.child_by_field_name("definition")
        return inner if inner is not None else node
    return node


def _py_class_methods(node: Node) -> tuple[str, ...]:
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
    """Istruzione di primo livello che non esegue niente di osservabile al caricamento."""
    if node.type in _PY_DEFS or node.type in _PY_IMPORTS or node.type in _COMMENTS:
        return True
    if node.type == "pass_statement":
        return True
    if node.type == "expression_statement":
        children = node.named_children
        if all(c.type == "string" for c in children):  # docstring del modulo
            return True
        if len(children) == 1 and children[0].type == "assignment":
            right = children[0].child_by_field_name("right")
            return right is None or not _calls_at_load(right, "call")
    return False


def _py_lambda_name(node: Node) -> str | None:
    """``f = lambda ...`` di primo livello: nome ``f`` (come ``const f = () => ...`` in JS)."""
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


# ------------------------------------------------------------------------------ JavaScript


def _js_declarators(node: Node) -> list[Node]:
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
    if node.type == "export_statement":
        inner = node.child_by_field_name("declaration")
        return inner if inner is not None else node
    return node


def _js_require_only(node: Node) -> bool:
    """Valore senza chiamate, o con la sola ``require(...)``."""
    calls = _calls_at_load(node, "call_expression")
    return all(_text(c.child_by_field_name("function")) == "require" for c in calls)


def _js_is_definition_like(node: Node) -> bool:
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
        if expr is not None and expr.type == "string":  # 'use strict'
            return True
        if expr is not None and expr.type == "assignment_expression":
            left = _text(expr.child_by_field_name("left")) or ""
            if left.startswith(("module.exports", "exports.")):
                return True
    return False


def _describe_javascript(root: Node) -> Interface:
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


# ------------------------------------------------------------------------------------ Java

_JAVA_CLASSES = frozenset(
    {"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}
)


def _java_is_main(node: Node) -> bool:
    if _text(node.child_by_field_name("name")) != "main":
        return False
    params = _text(node.child_by_field_name("parameters")) or ""
    return "String" in params


def _describe_java(root: Node) -> Interface:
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


# ------------------------------------------------------------------------------------- C++

_CPP_CLASSES = frozenset({"class_specifier", "struct_specifier"})


def _cpp_top_nodes(root: Node) -> list[Node]:
    """Figli di primo livello, attraversando ``namespace`` e ``template``."""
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
    if node.type in _CPP_CLASSES:
        return node
    if node.type == "declaration":
        spec = node.child_by_field_name("type")
        if spec is not None and spec.type in _CPP_CLASSES:
            return spec
    return None


def _describe_cpp(root: Node) -> Interface:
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


# ---------------------------------------------------------------------------------- comuni


def _walk(node: Node) -> Iterable[Node]:
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(n.children)


def _contains(node: Node, types: frozenset[str]) -> bool:
    return any(n.type in types for n in _walk(node))


# Corpi di funzione: il loro contenuto non si esegue al caricamento del file.
_FUNCTION_BODIES = _JS_FUNCTION_VALUES | {"lambda"}


def _calls_at_load(node: Node, call: str) -> list[Node]:
    """Chiamate (nodi ``call``) eseguite al caricamento: non scende nei corpi di funzione.

    ``const f = (x) => Math.abs(x)`` e ``f = lambda x: sorted(x)`` non chiamano niente quando il
    file viene caricato; ``const n = parseInt(s)`` e ``n = int(s)`` sì.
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

# Tipi di nodo delle funzioni, per trovare un nome a qualunque profondità (come FUNCTION_TYPES).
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
    """Nomi di tutte le funzioni e i metodi, a qualunque profondità (anche ``const f = () =>``)."""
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
    """Descrittore d'interfaccia di ``code`` (vedi la docstring del modulo)."""
    lang, root = _root(code, lang, parsers)
    return _DESCRIBE[lang](root)


def syntax_ok(code: str, lang: Language, parsers: ParserService | None = None) -> bool:
    """Sintassi valida: tree-sitter senza errori e, in Python, anche ``ast.parse`` (vincolo 6)."""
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
    """Chiave che ignora lo stile dei nomi: ``has_close_elements`` ≡ ``hasCloseElements``."""
    return name.replace("_", "").lower()


@dataclass(frozen=True)
class Check:
    """Esito dei controlli statici di una traduzione.

    Attributes:
        defects: difetti trovati, nell'ordine di :data:`DEFECTS` (vuoto = accettata).
        renamed: nome atteso → nome trovato al suo posto (solo per ``entry_renamed``).
        found: descrittore della traduzione.
        wrapped: nomi attesi trovati solo dentro una classe o un'altra funzione.
        missing: nomi attesi (funzioni, ``Classe.metodo``) non trovati.
        missing_classes: classi attese non trovate.
        extra_classes: classi in più (oltre al contenitore Java ammesso).

    I quattro elenchi servono al messaggio del turno di correzione (B3).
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
        return not self.defects


def _top_functions(found: Interface, lang: Language) -> set[str]:
    """Funzioni «di primo livello» per il linguaggio: in Java i metodi delle classi [L]."""
    if lang is Language.JAVA:
        return {m for _, methods in found.classes for m in methods}
    return set(found.functions)


def _check_functions(
    expected: Interface, top: set[str], anywhere: set[str]
) -> tuple[list[str], dict[str, str], list[str]]:
    """Funzioni attese: ``(wrapped, renamed, missing)``."""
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
        elif nested_style:  # dentro una classe e anche rinominata (``class Main`` + camelCase)
            wrapped.append(name)
            renamed[name] = nested_style[0]
        else:
            missing.append(name)
    return wrapped, renamed, missing


def _check_classes(
    expected: Interface, found_classes: dict[str, tuple[str, ...]]
) -> tuple[list[str], dict[str, str], list[str]]:
    """Classi vere dell'originale e loro metodi: ``(missing_classes, renamed, missing)``."""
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
    """Controlli statici di ``code`` (linguaggio ``lang``) rispetto al descrittore ``expected``.

    Non eseguono mai il codice né i test. Con sintassi non valida si riporta solo ``syntax_error``
    (e ``truncated``): l'albero non è affidabile per gli altri controlli.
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
    allowed = 1 if (lang is Language.JAVA and expected.functions) else 0  # contenitore Java [L]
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


# ------------------------------------------------- ritorno di T2.3: import e firme dell'originale

_IMPORT_TYPES = {
    Language.PYTHON: _PY_IMPORTS,
    Language.JAVA: frozenset({"import_declaration"}),
    Language.CPP: frozenset({"preproc_include", "using_declaration"}),
    Language.JAVASCRIPT: frozenset({"import_statement"}),
}
# Linguaggi con i tipi nelle firme [L]: solo qui le firme si conservano.
_TYPED = frozenset({Language.JAVA, Language.CPP})


@dataclass(frozen=True)
class Keep:
    """Che cosa il ritorno di T2.3 conserva dell'originale, oltre al descrittore (opzione A).

    Attributes:
        imports: righe di import (``#include``, ``using``) di primo livello, testo esatto.
        signatures: Java e C++, intestazioni dei metodi e delle funzioni fino al corpo escluso,
            testo esatto (vanno nella richiesta).
        signature_keys: per il controllo, tipo + nome + parametri senza spazi né modificatori
            (``public``, ``static``: non cambiano la chiamata dei test).
    """

    imports: tuple[str, ...] = ()
    signatures: tuple[str, ...] = ()
    signature_keys: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.imports or self.signatures)


@dataclass(frozen=True)
class KeptCheck:
    """Esito di :func:`check_kept`: difetti e che cosa manca (per il turno di correzione)."""

    defects: tuple[str, ...] = ()
    signatures: tuple[str, ...] = ()
    imports: tuple[str, ...] = ()


def _squash(text: str) -> str:
    return "".join(text.split())


def _imports(root: Node, lang: Language) -> list[str]:
    types = _IMPORT_TYPES[lang]
    return [(_text(c) or "").strip() for c in root.named_children if c.type in types]


def _header(node: Node, body: Node) -> str:
    data = node.text or b""
    return " ".join(data[: body.start_byte - node.start_byte].decode("utf-8", "replace").split())


def _java_headers(root: Node) -> list[tuple[str, str]]:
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
    if lang is Language.JAVA:
        return _java_headers(root)
    if lang is Language.CPP:
        return _cpp_headers(root)
    return []


def keep_of(code: str, lang: Language, parsers: ParserService | None = None) -> Keep:
    """Import e (Java, C++) firme dell'originale, dal solo codice."""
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
    """Il codice del ritorno conserva import e firme dell'originale? (mai i test).

    Le firme si confrontano senza spazi né modificatori; gli import senza spazi.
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
    """Difetti di più controlli, senza ripetizioni, nell'ordine di :data:`DEFECTS`."""
    order = {d: i for i, d in enumerate(DEFECTS)}
    return tuple(sorted({d for g in groups for d in g}, key=lambda d: order.get(d, len(order))))
