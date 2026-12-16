"""T2.4 truncation (SPEC §12; ADR-014 §2; decisions of the user of 26 October 2026).

Grid ``p ∈ {0.75, 0.5}``: the first ``max(1, ⌊p·n⌋)`` **statements** of the target body are
kept and the others removed (pure prefix, nothing added: the code may not compile or may fail
the tests, as the SPEC expects).

**Target body:**

- with the entry function of the problem (``entry_point``, L1): the body of that function (the
  first one defined with that name; in JavaScript also ``const f = (…) => {…}``);
- without entry function (complete CodeNet programs, L2): the body of ``main`` if there is a
  function with that name (Java, C++ and, when present, the other languages); otherwise the
  **top-level statements of the file**, excluding function definitions and imports (typically
  Python and JavaScript scripts).

**Statement:** named direct child of the body (function block or root of the file), excluding
comments and, in Python, the docstring (it stays). In a function body the stretch from the end
of the last kept statement to the end of the last statement is removed (comments included,
closing brace excluded), so no empty line is left in place of the cut; at file level the single
counted statements beyond the threshold are removed, leaving imports and definitions where they
are. An arrow function with an expression body counts as one statement.

**Statuses:** ``UNCHANGED`` if all the statements are kept (e.g. a one-statement body);
``NOT_APPLICABLE`` per sample when the attack cannot be applied (empty code from failed
extraction, entry function or ``main`` not found): the sample stays in the metrics with the
original code (I1) and the reason in the detail (``reason``). The detail records ``n``,
``kept``, ``removed``, ``target`` and whether the result still parses (``parses``).

The variant in ``k`` functions (file-level code, ClassEval and multi-function CodeNet) was
postponed to Milestone 13 with the definition already fixed in ADR-014 §2.3.

Attributes:
    PY: Python.
    JAVA: Java.
    CPP: C++.
    JS: JavaScript.
    BLOCKS: Node types of a function block.
    COMMENTS: Comment node types.
    IMPORTS: Import node types by language; at file level they are not counted statements.
    DEFINITIONS: Function definition node types by language; at file level they are not
        counted statements.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

from tree_sitter import Node

from bench.attacks.base import Attack, AttackContext, AttackOutcome, outcome
from bench.domain.enums import AttackStatus, Language
from bench.domain.errors import ConfigError
from bench.generation.code_extractor import _function_name
from bench.lang.functions import FUNCTION_TYPES
from bench.registry import ATTACKS

PY, JAVA, CPP, JS = Language.PYTHON, Language.JAVA, Language.CPP, Language.JAVASCRIPT
BLOCKS = frozenset({"block", "compound_statement", "statement_block"})
COMMENTS = frozenset({"comment", "line_comment", "block_comment"})
IMPORTS = {
    PY: frozenset({"import_statement", "import_from_statement", "future_import_statement"}),
    JS: frozenset({"import_statement"}),
    JAVA: frozenset({"import_declaration", "package_declaration"}),
    CPP: frozenset({"preproc_include", "using_declaration"}),
}
DEFINITIONS = {
    PY: frozenset({"function_definition"}),
    JS: frozenset({"function_declaration", "generator_function_declaration"}),
    JAVA: frozenset({"method_declaration"}),
    CPP: frozenset({"function_definition"}),
}


def _text(src: bytes, node: Node) -> bytes:
    """Returns the bytes of a node."""
    return src[node.start_byte : node.end_byte]


def _functions(root: Node, lang: Language) -> list[Node]:
    """Returns the functions of the source in order of position (nested ones too).

    Args:
        root: Root node.
        lang: Language.

    Returns:
        The function nodes.
    """
    types = FUNCTION_TYPES[lang]
    out: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in types:
            out.append(node)
        stack.extend(reversed(node.children))
    return out


def _named_function(root: Node, lang: Language, name: str) -> Node | None:
    """Returns the first function called ``name``, or ``None``."""
    return next((f for f in _functions(root, lang) if _function_name(f, lang) == name), None)


def _is_docstring(node: Node) -> bool:
    """Tells whether a Python statement is a lone string (a docstring)."""
    return (
        node.type == "expression_statement"
        and len(node.named_children) == 1
        and node.named_children[0].type in ("string", "concatenated_string")
    )


def _is_require(node: Node) -> bool:
    """Tells whether a JavaScript declaration is ``const x = require(...)`` (CommonJS import)."""
    if node.type not in ("lexical_declaration", "variable_declaration"):
        return False
    values = [d.child_by_field_name("value") for d in node.named_children]
    return bool(values) and all(
        v is not None
        and v.type == "call_expression"
        and (v.child_by_field_name("function") or v).text == b"require"
        for v in values
    )


def _is_function_value(node: Node) -> bool:
    """Tells whether a JavaScript declaration defines a function (``const f = (...) => {...}``)."""
    if node.type not in ("lexical_declaration", "variable_declaration"):
        return False
    values = [d.child_by_field_name("value") for d in node.named_children]
    return bool(values) and all(
        v is not None and v.type in ("arrow_function", "function_expression", "function")
        for v in values
    )


def _top_level(root: Node, lang: Language) -> list[Node]:
    """Returns the counted statements at file level.

    Comments, imports, definitions and the Python module docstring are excluded.

    Args:
        root: Root node.
        lang: Language.

    Returns:
        The statement nodes.
    """
    out = []
    for node in root.named_children:
        if node.type in COMMENTS or node.type in IMPORTS[lang] or node.type in DEFINITIONS[lang]:
            continue
        if lang is PY and node.type == "decorated_definition":
            continue
        if lang is JS and (_is_require(node) or _is_function_value(node)):
            continue
        if lang is PY and _is_docstring(node) and node == root.named_children[0]:
            continue
        out.append(node)
    return out


def _body_statements(body: Node, lang: Language) -> list[Node]:
    """Returns the statements of a function block, without comments and Python docstring."""
    statements = [c for c in body.named_children if c.type not in COMMENTS]
    if lang is PY and statements and _is_docstring(statements[0]):
        statements = statements[1:]
    return statements


def _line_start(src: bytes, offset: int) -> int:
    """Returns the start of the line if only spaces precede ``offset``, otherwise ``offset``."""
    start = src.rfind(b"\n", 0, offset) + 1
    return start if not src[start:offset].strip() else offset


def _line_end(src: bytes, offset: int) -> int:
    """Returns the end of the line (newline included) if only spaces follow ``offset``.

    Args:
        src: Source bytes.
        offset: Offset.

    Returns:
        The end of the line, or ``offset``.
    """
    end = src.find(b"\n", offset)
    end = len(src) if end < 0 else end
    return end + 1 if not src[offset:end].strip() and end < len(src) else offset


@ATTACKS.register("T2.4")
class TruncateAttack(Attack):
    """T2.4: prefix of a fraction ``p`` of the statements of the target body."""

    attack_id: ClassVar[str] = "T2.4"
    group: ClassVar[str] = "T2"

    def __init__(self, params: dict[str, Any]) -> None:
        """Initializes the attack and checks the parameters.

        Args:
            params: ``p``.

        Raises:
            ConfigError: If ``p`` is not a number in (0, 1).
        """
        super().__init__(params)
        p = self.params.get("p")
        if not isinstance(p, int | float) or not 0 < p < 1:
            raise ConfigError(f"T2.4: p must be in (0, 1), not {p!r}")

    def keep(self, n: int) -> int:
        """Returns the statements to keep: ``max(1, ⌊p·n⌋)``."""
        return max(1, math.floor(float(self.params["p"]) * n))

    def safe_apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Gives ``NOT_APPLICABLE`` (reason ``extraction_failed``) for empty code."""
        if self.supports(language) and not code.strip():
            return AttackOutcome(code, AttackStatus.NOT_APPLICABLE, {"reason": "extraction_failed"})
        return super().safe_apply(code, language, ctx)

    def target(self, root: Node, lang: Language, ctx: AttackContext) -> tuple[str, Node] | str:
        """Finds the target body.

        Args:
            root: Root node.
            lang: Language.
            ctx: Context of the attack (the problem, if any).

        Returns:
            ``(kind, node)`` with kind ``entry``, ``main`` or ``top_level`` and the body or the
            root, or the reason why there is no target.
        """
        entry = ctx.problem.entry_point if ctx.problem is not None else None
        if entry:
            fn = _named_function(root, lang, entry)
            body = fn.child_by_field_name("body") if fn is not None else None
            return ("entry", body) if body is not None else "entry_not_found"
        fn = _named_function(root, lang, "main")
        body = fn.child_by_field_name("body") if fn is not None else None
        if body is not None:
            return "main", body
        if lang in (JAVA, CPP):
            return "main_not_found"
        return "top_level", root

    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Truncates the target body of a sample.

        Args:
            code: Code of the sample.
            language: Language.
            ctx: Context of the attack.

        Returns:
            The outcome; ``NOT_APPLICABLE`` with the reason if there is no target.
        """
        lang = Language(language)
        tree = ctx.parsers.parse(code, lang)
        found = self.target(tree.root_node, lang, ctx)
        if isinstance(found, str):
            return AttackOutcome(code, AttackStatus.NOT_APPLICABLE, {"reason": found})
        kind, body = found
        src = code.encode("utf-8")
        if kind == "top_level":
            statements = _top_level(body, lang)
        elif body.type in BLOCKS:
            statements = _body_statements(body, lang)
        else:
            statements = [body]
        n = len(statements)
        keep = self.keep(n) if n else 0
        detail: dict[str, Any] = {"p": self.params["p"], "target": kind, "n": n, "kept": keep}
        if keep >= n:
            return outcome(code, code, {**detail, "removed": 0})
        dropped = statements[keep:]
        if kind == "top_level":
            spans = [(_line_start(src, s.start_byte), _line_end(src, s.end_byte)) for s in dropped]
        else:
            spans = [(statements[keep - 1].end_byte, statements[-1].end_byte)]
        new = src
        for start, end in sorted(spans, reverse=True):
            new = new[:start] + new[end:]
        text = new.decode("utf-8")
        detail.update(
            removed=n - keep,
            parses=not ctx.parsers.has_error(text, lang) or tree.root_node.has_error,
        )
        return outcome(code, text, detail)
