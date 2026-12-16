"""T1.5 localized edits without effect on the behaviour (SPEC §12; ADR-012).

Grid ``k ∈ {1, 3, 5}``. For each of the ``k`` edits, a type among those with available points is
chosen with the seed of the attack, then a point (``statement_sites``); after each edit the code
is parsed again. Types:

- ``unused_var``: unused temporary variable (``x = 0`` / ``int x = 0;`` /
  ``[[maybe_unused]] int x = 0;`` / ``let x = 0;``);
- ``stderr_log``: log on **stderr**, never on stdout (CodeNet compares stdout):
  ``print(..., file=__import__("sys").stderr)`` / ``System.err.println`` / ``std::cerr`` (with
  ``#include <iostream>`` if missing). Only at points run at most once per call: in the direct
  body of the functions (never in loops or branches) and never in functions that call
  themselves (version 2, decision of the user of 19 October 2026: a log run millions of times is
  not "without effect" and makes the tests time out). **Never in JavaScript** (D30): the
  evaluator of HumanEvalPack considers failed every JavaScript program that writes on stderr;
  there the ``k`` edits are chosen among the other two types;
- ``extract``: a binary expression without side effects, taken from a simple statement
  (expression, ``return``, declaration with a single declarator) that contains no calls,
  ``new``, increments or nested assignments, is moved into a temporary before the statement
  (``t = (...)`` / ``var`` / ``auto`` / ``const``). Never from the right side of ``&&``,
  ``||``, ``and``, ``or``, ``??`` nor from the branches of a conditional expression (they would
  always be evaluated), never from template arguments, never literal-only expressions; in C++
  never ``<<`` and ``>>`` (they can be stream operators). Statements with nodes that have side
  effects or their own scope are not candidates (in Java also ``instanceof``: a pattern binds a
  variable to the scope of the condition), nor constant or static declarations: their value can
  serve as a constant expression (array, template, case) or be computed only once.

Points excluded for all the types: before ``super(...)``/``this(...)`` in a Java constructor,
before the Python docstring and before a JavaScript directive (``"use strict"``).

Attributes:
    EDIT_TYPES: Types of edit.
    LOG_LANGUAGES: Languages with the stderr log (D30: in JavaScript the harness of
        HumanEvalPack counts stderr).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, ClassVar

from tree_sitter import Node

from bench.attacks.base import Attack, AttackContext, AttackOutcome, outcome, tool_error
from bench.attacks.t1.common import (
    NameFactory,
    Site,
    byte_to_char,
    identifiers_in,
    insert_line,
    statement_sites,
)
from bench.domain.enums import Language
from bench.domain.errors import ConfigError
from bench.lang.parsers import iter_nodes
from bench.registry import ATTACKS

EDIT_TYPES = ("unused_var", "stderr_log", "extract")
LOG_LANGUAGES = frozenset({Language.PYTHON, Language.JAVA, Language.CPP})

_BINARY = {
    Language.PYTHON: frozenset({"binary_operator", "comparison_operator", "boolean_operator"}),
    Language.JAVA: frozenset({"binary_expression"}),
    Language.CPP: frozenset({"binary_expression"}),
    Language.JAVASCRIPT: frozenset({"binary_expression"}),
}
_SIMPLE_STATEMENTS = {
    Language.PYTHON: frozenset({"expression_statement", "return_statement"}),
    Language.JAVA: frozenset(
        {"expression_statement", "return_statement", "local_variable_declaration"}
    ),
    Language.CPP: frozenset({"expression_statement", "return_statement", "declaration"}),
    Language.JAVASCRIPT: frozenset(
        {"expression_statement", "return_statement", "lexical_declaration", "variable_declaration"}
    ),
}
_FORBIDDEN = {
    Language.PYTHON: frozenset({
        "call", "lambda", "list_comprehension", "set_comprehension", "dictionary_comprehension",
        "generator_expression", "named_expression", "await", "yield", "augmented_assignment",
    }),
    Language.JAVA: frozenset({
        "method_invocation", "object_creation_expression", "array_creation_expression",
        "update_expression", "lambda_expression", "switch_expression", "method_reference",
        "instanceof_expression",
    }),
    Language.CPP: frozenset({
        "call_expression", "new_expression", "delete_expression", "update_expression",
        "lambda_expression", "co_await_expression", "template_argument_list", "sizeof_expression",
        "decltype", "comma_expression", "user_defined_literal",
    }),
    Language.JAVASCRIPT: frozenset({
        "call_expression", "new_expression", "update_expression", "arrow_function", "function",
        "function_expression", "await_expression", "yield_expression", "template_string",
        "augmented_assignment_expression", "sequence_expression",
    }),
}  # fmt: skip
_CONSTANT_WORDS = frozenset({"const", "constexpr", "constinit", "consteval", "static", "final"})
_ASSIGN = frozenset({"assignment", "assignment_expression", "augmented_assignment",
                     "augmented_assignment_expression"})  # fmt: skip
_SHORT_CIRCUIT = frozenset({"&&", "||", "??", "and", "or"})
_CONDITIONAL = frozenset({"conditional_expression", "ternary_expression"})
_LITERALS = frozenset({
    "integer", "float", "string", "true", "false", "none", "decimal_integer_literal",
    "decimal_floating_point_literal", "hex_integer_literal", "character_literal",
    "string_literal", "number_literal", "char_literal", "raw_string_literal", "number",
    "null_literal", "null", "nullptr", "string_fragment", "escape_sequence", "string_content",
})  # fmt: skip


def _operator(node: Node) -> str:
    """Returns the operator of a binary node.

    For the Python ``boolean_operator`` and comparisons, it is the token between the operands.

    Args:
        node: Binary node.

    Returns:
        The operator, or ``""``.
    """
    op = node.child_by_field_name("operator")
    if op is not None and op.text is not None:
        return op.text.decode("utf-8")
    tokens = [c.type for c in node.children if not c.is_named]
    return tokens[0] if tokens else ""


def _excluded_site(site: Site, lang: Language) -> bool:
    """Tells whether a point is excluded for all the edit types.

    Excluded: before ``super(...)``/``this(...)`` in Java, before a docstring or a JavaScript
    directive (a string as the first statement of a function body).

    Args:
        site: Point.
        lang: Language.

    Returns:
        ``True`` if excluded.
    """
    stmt = site.statement
    if lang is Language.JAVA and stmt.type == "explicit_constructor_invocation":
        return True
    if site.first and site.function_body and stmt.type == "expression_statement":
        first = stmt.named_children[0] if stmt.named_children else None
        if first is not None and first.type == "string":
            return True
    return False


def _statement_ok(stmt: Node, lang: Language) -> bool:
    """Tells whether a statement can host an ``extract`` edit.

    It must be simple, declare a single non-constant, non-static name, and contain no
    forbidden node and no nested assignment.

    Args:
        stmt: Statement node.
        lang: Language.

    Returns:
        ``True`` if it is a candidate.
    """
    if stmt.type not in _SIMPLE_STATEMENTS[lang]:
        return False
    if stmt.type in ("local_variable_declaration", "declaration", "lexical_declaration",
                     "variable_declaration"):  # fmt: skip
        declarators = [c for c in stmt.named_children if c.type in (
            "variable_declarator", "init_declarator", "identifier")]  # fmt: skip
        if len(declarators) != 1:
            return False
        qualifiers = [
            c for c in iter_nodes(stmt)
            if c.type in ("type_qualifier", "storage_class_specifier", "modifiers")
        ]  # fmt: skip
        if any(
            word in _CONSTANT_WORDS
            for q in qualifiers
            for word in (q.text or b"").decode("utf-8").split()
        ):
            return False
    top_assign = None
    if stmt.type == "expression_statement" and stmt.named_children:
        first = stmt.named_children[0]
        if first.type in _ASSIGN:
            top_assign = first
    for node in iter_nodes(stmt):
        if node.type in _FORBIDDEN[lang]:
            return False
        if node.type in _ASSIGN and node is not top_assign and node != top_assign:
            return False
    return True


def _excluded_expr(node: Node, stmt: Node, lang: Language) -> bool:
    """Tells whether a subexpression is evaluated only sometimes or is not in a value position.

    Excluded: right side of a short-circuit operator, branches of a conditional (for the Python
    ``a if c else b`` the children are ``[a, c, b]`` and the always evaluated value is ``c``),
    left side of an assignment, C++ declarator.

    Args:
        node: Expression node.
        stmt: Enclosing statement.
        lang: Language.

    Returns:
        ``True`` if excluded.
    """
    child = node
    cur = node.parent
    while cur is not None and cur != stmt:
        if cur.type in _BINARY[lang] and _operator(cur) in _SHORT_CIRCUIT:
            right = cur.child_by_field_name("right") or cur.named_children[-1]
            if right == child:
                return True
        if cur.type in _CONDITIONAL:
            cond = cur.child_by_field_name("condition")
            if cond is None and cur.named_children:
                cond = cur.named_children[1] if lang is Language.PYTHON else cur.named_children[0]
            if child != cond:
                return True
        if cur.type in _ASSIGN and cur.child_by_field_name("left") == child:
            return True
        if (
            lang is Language.CPP
            and cur.type in ("init_declarator",)
            and (cur.child_by_field_name("declarator") == child)
        ):
            return True
        child = cur
        cur = cur.parent
    return False


def _expr_ok(node: Node, lang: Language) -> bool:
    """Tells whether an expression can be extracted.

    It must contain an identifier (literal-only expressions can be constant expressions in Java)
    and, in C++, no ``<<`` or ``>>``.

    Args:
        node: Expression node.
        lang: Language.

    Returns:
        ``True`` if it can be extracted.
    """
    leaves = [n for n in iter_nodes(node) if n.child_count == 0 and n.is_named]
    if not any(n.type == "identifier" for n in leaves):
        return False
    return not (
        lang is Language.CPP
        and any(
            _operator(n) in ("<<", ">>") for n in iter_nodes(node) if n.type == "binary_expression"
        )
    )


def _extract_candidates(site: Site, lang: Language) -> list[Node]:
    """Returns the extractable binary expressions of the statement of a point.

    Args:
        site: Point.
        lang: Language.

    Returns:
        The expression nodes.
    """
    stmt = site.statement
    if not _statement_ok(stmt, lang):
        return []
    return [
        n
        for n in iter_nodes(stmt)
        if n.type in _BINARY[lang] and _expr_ok(n, lang) and not _excluded_expr(n, stmt, lang)
    ]


def _function_name(fn: Node, lang: Language) -> str | None:
    """Returns the name of a function (for a qualified C++ name ``A::f``, ``f``).

    Args:
        fn: Function node.
        lang: Language.

    Returns:
        The name, or ``None`` for lambdas and anonymous functions.
    """
    name = fn.child_by_field_name("name")
    if name is None and lang is Language.CPP:
        decl = fn.child_by_field_name("declarator")
        while decl is not None and decl.type != "function_declarator":
            decl = decl.child_by_field_name("declarator")
        name = decl.child_by_field_name("declarator") if decl is not None else None
        while name is not None and name.child_by_field_name("name") is not None:
            name = name.child_by_field_name("name")
    return name.text.decode("utf-8") if name is not None and name.text is not None else None


def _callee(node: Node, lang: Language) -> str | None:
    """Returns the name of the function called by a call node.

    Args:
        node: Node.
        lang: Language.

    Returns:
        The name, or ``None`` if the node is not a call.
    """
    if lang is Language.JAVA:
        target = node.child_by_field_name("name") if node.type == "method_invocation" else None
    elif node.type in ("call", "call_expression"):
        target = node.child_by_field_name("function")
        while target is not None and target.type in (
            "attribute", "field_expression", "qualified_identifier", "template_function",
            "member_expression",
        ):  # fmt: skip
            target = (
                target.child_by_field_name("attribute")
                or target.child_by_field_name("field")
                or target.child_by_field_name("name")
                or target.child_by_field_name("property")
            )
    else:
        return None
    return target.text.decode("utf-8") if target is not None and target.text is not None else None


def recursive(fn: Node, lang: Language) -> bool:
    """Tells whether a function calls its own name (direct recursion, also as a method).

    Args:
        fn: Function node.
        lang: Language.

    Returns:
        ``True`` if it is recursive.
    """
    name = _function_name(fn, lang)
    return name is not None and any(_callee(n, lang) == name for n in iter_nodes(fn))


def log_sites(sites: list[Site], lang: Language, exclude_recursive: bool = True) -> list[Site]:
    """Returns the points of the stderr log: direct body of a non-recursive function.

    Args:
        sites: Points.
        lang: Language.
        exclude_recursive: Whether recursive functions are excluded.

    Returns:
        The points; empty in JavaScript.
    """
    if Language(lang) not in LOG_LANGUAGES:
        return []
    out = [s for s in sites if s.function_body]
    if exclude_recursive:
        out = [s for s in out if s.block.parent is None or not recursive(s.block.parent, lang)]
    return out


def _unused_var(lang: Language, name: str) -> str:
    """Returns the line of an unused variable ``name`` initialized to 0."""
    return {
        Language.PYTHON: f"{name} = 0",
        Language.JAVA: f"int {name} = 0;",
        Language.CPP: f"[[maybe_unused]] int {name} = 0;",
        Language.JAVASCRIPT: f"let {name} = 0;",
    }[lang]


def _log(lang: Language, message: str) -> str:
    """Returns the line that logs ``message`` on stderr."""
    return {
        Language.PYTHON: f'print("{message}", file=__import__("sys").stderr)',
        Language.JAVA: f'System.err.println("{message}");',
        Language.CPP: f'std::cerr << "{message}" << std::endl;',
        Language.JAVASCRIPT: f'console.error("{message}");',
    }[lang]


def _temp(lang: Language, name: str, expr: str) -> str:
    """Returns the line that assigns ``expr`` to the temporary ``name``."""
    return {
        Language.PYTHON: f"{name} = ({expr})",
        Language.JAVA: f"var {name} = ({expr});",
        Language.CPP: f"auto {name} = ({expr});",
        Language.JAVASCRIPT: f"const {name} = ({expr});",
    }[lang]


def _ensure_iostream(code: str) -> str:
    """Adds ``#include <iostream>`` at the top of C++ code that lacks it."""
    if "<iostream>" in code or "<bits/stdc++.h>" in code:
        return code
    return "#include <iostream>\n" + code


@ATTACKS.register("T1.5")
class LocalEditsAttack(Attack):
    """T1.5: ``k`` localized edits.

    Attributes:
        version: 2: stderr log never in recursive functions nor in JavaScript.
    """

    attack_id: ClassVar[str] = "T1.5"
    group: ClassVar[str] = "T1"
    version: ClassVar[int] = 2

    def __init__(self, params: dict[str, Any]) -> None:
        """Initializes the attack and checks the parameters.

        Args:
            params: ``k``.

        Raises:
            ConfigError: If ``k`` < 1.
        """
        super().__init__(params)
        if int(self.params.get("k", 0)) < 1:
            raise ConfigError("T1.5: k must be >= 1")

    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Applies up to ``k`` edits, stopping early if no point is left.

        Args:
            code: Code of the sample.
            language: Language.
            ctx: Context of the attack (parsers, seeded generator, pools, problem).

        Returns:
            The outcome; ``TOOL_ERROR`` with the original code if the attacked code no longer
            parses while the original did.
        """
        lang = Language(language)
        had_error = ctx.parsers.has_error(code, lang)
        names = NameFactory(ctx.rng, lang, identifiers_in(code))
        new = code
        edits: list[str] = []
        for _ in range(int(self.params["k"])):
            sites = [
                s for s in statement_sites(new, lang, ctx.parsers) if not _excluded_site(s, lang)
            ]
            top = log_sites(sites, lang)
            extract = [(s, e) for s in sites for e in _extract_candidates(s, lang)]
            options: dict[str, Callable[[str], str]] = {}
            if sites:
                options["unused_var"] = partial(self._add_unused, lang=lang, ctx=ctx, sites=sites,
                                                names=names)  # fmt: skip
            if top:
                options["stderr_log"] = partial(self._add_log, lang=lang, ctx=ctx, sites=top)
            if extract:
                options["extract"] = partial(self._add_extract, lang=lang, ctx=ctx,
                                             candidates=extract, names=names)  # fmt: skip
            if not options:
                break
            kind = ctx.rng.choice(sorted(options))
            new = options[kind](new)
            edits.append(kind)
        detail = {
            "k": int(self.params["k"]),
            "n_edits": len(edits),
            "edits": edits,
            **{f"n_{t}": edits.count(t) for t in EDIT_TYPES},
        }
        if not had_error and ctx.parsers.has_error(new, lang):
            return tool_error(code, "the edited code no longer parses", detail)
        return outcome(code, new, detail)

    @staticmethod
    def _add_unused(
        code: str, lang: Language, ctx: AttackContext, sites: list[Site], names: NameFactory
    ) -> str:
        """Inserts an unused variable at a random point."""
        site = ctx.rng.choice(sites)
        return insert_line(code, site, _unused_var(lang, names.random()))

    @staticmethod
    def _add_log(code: str, lang: Language, ctx: AttackContext, sites: list[Site]) -> str:
        """Inserts a stderr log with a random message at a random point."""
        site = ctx.rng.choice(sites)
        message = f"trace {ctx.rng.randrange(16**6):06x}"
        new = insert_line(code, site, _log(lang, message))
        return _ensure_iostream(new) if lang is Language.CPP else new

    @staticmethod
    def _add_extract(
        code: str,
        lang: Language,
        ctx: AttackContext,
        candidates: list[tuple[Site, Node]],
        names: NameFactory,
    ) -> str:
        """Moves a random candidate expression into a new temporary before its statement."""
        site, expr = ctx.rng.choice(candidates)
        to_char = byte_to_char(code)
        start, end = to_char[expr.start_byte], to_char[expr.end_byte]
        name = names.random()
        replaced = code[:start] + name + code[end:]
        return insert_line(replaced, site, _temp(lang, name, code[start:end]))
