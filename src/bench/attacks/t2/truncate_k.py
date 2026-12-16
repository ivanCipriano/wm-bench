"""T2.4 in k functions (SPEC §12; ADR-014 §2.3).

Item 32 of the project TODO list; decisions of the user of 26 and 30 October 2026.

It applies to file-level code with **at least 2 functions**: the ClassEval classes (L3) and the
CodeNet programs of L2 test. The functions are the outermost ones of the file (in ClassEval the
methods of the class), ``main`` and ``__init__`` included like all the others. ``k`` functions
drawn with the RNG of the attack (``sample_rng``, SPEC §18) are kept and the others removed,
with their decorators (Python), the ``template`` declaration (C++) or the ``const f = ...``
declaration (JavaScript); all the rest of the file stays. In ClassEval the class thus stays
with only k methods.

Grid ``k ∈ {1, …, 10}`` (10 = maximum number of functions of a ClassEval class): the curve in k
goes from 1 to the total; with ``k ≥ n`` the sample stays as it is (``UNCHANGED``). A file with
fewer than 2 functions, or with empty code, is ``NOT_APPLICABLE`` (reason in the detail). The
detail records ``n``, ``k``, ``kept`` (kept names), ``removed`` and whether the result still
parses.

Attributes:
    MIN_FUNCTIONS: Minimum number of functions for the attack to apply.
"""

from __future__ import annotations

from typing import Any, ClassVar

from tree_sitter import Node

from bench.attacks.base import Attack, AttackContext, AttackOutcome, outcome
from bench.domain.enums import AttackStatus, Language
from bench.domain.errors import ConfigError
from bench.generation.code_extractor import _function_name
from bench.lang.functions import outermost_functions
from bench.registry import ATTACKS

MIN_FUNCTIONS = 2


def removal_anchor(fn: Node, lang: Language) -> Node:
    """Returns the node to remove together with the function.

    That is the decorated definition (Python), the ``template`` declaration (C++) or the
    ``const f = ...`` declaration (JavaScript), otherwise the function itself.

    Args:
        fn: Function node.
        lang: Language.

    Returns:
        The node.
    """
    node = fn
    parent = node.parent
    if lang is Language.PYTHON and parent is not None and parent.type == "decorated_definition":
        return parent
    if lang is Language.CPP and parent is not None and parent.type == "template_declaration":
        return parent
    if lang is Language.JAVASCRIPT:
        while parent is not None and parent.type in ("variable_declarator", "lexical_declaration",
                                                     "variable_declaration"):  # fmt: skip
            node, parent = parent, parent.parent
    return node


def _line_span(src: bytes, start: int, end: int) -> tuple[int, int]:
    """Extends a span to whole lines where only spaces precede or follow it.

    Args:
        src: Source bytes.
        start: Start offset.
        end: End offset.

    Returns:
        The extended span.
    """
    line_start = src.rfind(b"\n", 0, start) + 1
    if not src[line_start:start].strip():
        start = line_start
    line_end = src.find(b"\n", end)
    line_end = len(src) if line_end < 0 else line_end
    if not src[end:line_end].strip():
        end = min(len(src), line_end + 1)
    return start, end


@ATTACKS.register("T2.4k")
class TruncateKAttack(Attack):
    """T2.4 in k: keeps k functions of the file and removes the others."""

    attack_id: ClassVar[str] = "T2.4k"
    group: ClassVar[str] = "T2"

    def __init__(self, params: dict[str, Any]) -> None:
        """Initializes the attack and checks the parameters.

        Args:
            params: ``k``.

        Raises:
            ConfigError: If ``k`` is not a positive integer.
        """
        super().__init__(params)
        k = self.params.get("k")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ConfigError(f"T2.4k: k must be a positive integer, not {k!r}")

    def safe_apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Gives ``NOT_APPLICABLE`` (reason ``extraction_failed``) for empty code."""
        if self.supports(language) and not code.strip():
            return AttackOutcome(code, AttackStatus.NOT_APPLICABLE, {"reason": "extraction_failed"})
        return super().safe_apply(code, language, ctx)

    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Keeps ``k`` functions of a sample, drawn with the seed of the attack.

        Args:
            code: Code of the sample.
            language: Language.
            ctx: Context of the attack.

        Returns:
            The outcome; ``NOT_APPLICABLE`` with fewer than 2 functions.
        """
        lang = Language(language)
        tree = ctx.parsers.parse(code, lang)
        functions = outermost_functions(tree.root_node, lang)
        functions.sort(key=lambda f: f.start_byte)
        n, k = len(functions), int(self.params["k"])
        detail: dict[str, Any] = {"k": k, "n": n}
        if n < MIN_FUNCTIONS:
            return AttackOutcome(
                code, AttackStatus.NOT_APPLICABLE, {**detail, "reason": "single_function"}
            )
        names = [_function_name(f, lang) or f"<{f.start_point[0]}>" for f in functions]
        if k >= n:
            return outcome(code, code, {**detail, "kept": names, "removed": 0})
        keep = sorted(ctx.rng.sample(range(n), k))
        src = code.encode("utf-8")
        spans = []
        for i, fn in enumerate(functions):
            if i not in keep:
                anchor = removal_anchor(fn, lang)
                spans.append(_line_span(src, anchor.start_byte, anchor.end_byte))
        new = src
        for start, end in sorted(spans, reverse=True):
            new = new[:start] + new[end:]
        text = new.decode("utf-8")
        detail.update(
            kept=[names[i] for i in keep],
            removed=n - k,
            parses=not ctx.parsers.has_error(text, lang) or tree.root_node.has_error,
        )
        return outcome(code, text, detail)
