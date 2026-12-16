"""Translation state of a sample (attack T2.3 and one-way translation), kept apart from rule D4.

The translation decision log of wm-crosslang (entry «TR», 2026-12-01) introduced this state.
``check_attacks.py`` and ``show_attack_diffs.py`` use it instead of a line-by-line comparison (in a
translation every line changes, so every change would be ``body``) and instead of
``interface.entry_status``, which uses ``defines()``: that function searches at any depth, so a
function left inside ``class Main:`` would count as ``kept``. Rule D4 is the extraction of the code
from the answer of the model (SPEC §10.6); the state is a separate diagnostic and does not change
the code that D4 extracts.

Each sample has one **state**, the first that holds in this order:

1. ``extract_fail_forward`` / ``extract_fail_backward``: no code was extracted from a step;
2. ``truncated``: a step reached ``max_new_tokens``;
3. ``syntax_error``: the final code does not parse (tree-sitter, plus ``ast.parse`` in Python);
4. ``entry_wrapped``, ``entry_renamed``, ``entry_missing``, ``class_missing``: the interface was
   lost;
5. ``extra_class``, ``stray_toplevel``: an extra class or extra top-level statements;
6. ``signature_changed``, ``import_missing``: only when the final code is in the language of the
   original (T2.3): a signature with different types (Java, C++) or a lost import line;
7. ``interface_ok``: no static defect (a failed test is then an error of meaning).

``pivot_syntax_error`` (invalid intermediate code) is a **separate flag**, not a state: the way
back may still have produced the same valid code.

No sample is dropped (invariant I1 of the benchmark): the state is counted next to the outcome of
the tests.

Attributes:
    EXTRACT_FAIL_FORWARD: State of a sample whose forward step gave no code.
    EXTRACT_FAIL_BACKWARD: State of a sample whose backward (or only) step gave no code.
    INTERFACE_OK: State of a sample without static defects.
    STATES: All the states, in the order of the list above.
    FORM_DEFECTS: Form defects of threshold R1 of the prompt pilot (translation decision log,
        entry «TR»): syntax error, entry function wrapped, renamed or missing, extra top-level
        statements.
"""

from __future__ import annotations

from dataclasses import dataclass

from bench.attacks.t2.contract import (
    DEFECTS,
    Interface,
    check,
    check_kept,
    describe,
    keep_of,
    merge_defects,
    syntax_ok,
)
from bench.attacks.t2.contract import (
    ENTRY_MISSING as _ENTRY_MISSING,
)
from bench.attacks.t2.contract import (
    ENTRY_RENAMED as _ENTRY_RENAMED,
)
from bench.attacks.t2.contract import (
    ENTRY_WRAPPED as _ENTRY_WRAPPED,
)
from bench.attacks.t2.contract import (
    STRAY_TOPLEVEL as _STRAY_TOPLEVEL,
)
from bench.attacks.t2.contract import (
    SYNTAX_ERROR as _SYNTAX_ERROR,
)
from bench.domain.enums import Language
from bench.lang.parsers import ParserService, default_parsers

EXTRACT_FAIL_FORWARD = "extract_fail_forward"
EXTRACT_FAIL_BACKWARD = "extract_fail_backward"
INTERFACE_OK = "interface_ok"
STATES = (EXTRACT_FAIL_FORWARD, EXTRACT_FAIL_BACKWARD, *DEFECTS, INTERFACE_OK)
FORM_DEFECTS = frozenset(
    {_SYNTAX_ERROR, _ENTRY_WRAPPED, _ENTRY_RENAMED, _ENTRY_MISSING, _STRAY_TOPLEVEL}
)


@dataclass(frozen=True)
class TranslationStatus:
    """Translation state of one sample.

    Attributes:
        state: One of ``STATES``.
        defects: All the static defects of the final code (``state`` is the first one).
        renamed: Expected name → name found in its place, or ``None``.
        pivot_syntax_error: ``True`` if the intermediate code (T2.3 only) does not parse; ``None``
            when there is no intermediate code.
        entry: State of the entry function of the problem alone, when one is given: ``"kept"``,
            ``"wrapped"``, ``"renamed"`` or ``"missing"`` (``None`` without an entry function or
            when the code does not parse).
    """

    state: str
    defects: tuple[str, ...] = ()
    renamed: dict[str, str] | None = None
    pivot_syntax_error: bool | None = None
    entry: str | None = None


def _entry_state(code: str, lang: Language, entry_point: str, parsers: ParserService) -> str | None:
    """Returns the state of the entry function alone in ``code``.

    Args:
        code: Final code.
        lang: Its language.
        entry_point: Name of the entry function of the problem.
        parsers: Tree-sitter parsers.

    Returns:
        ``"wrapped"``, ``"renamed"`` or ``"missing"`` for the first matching defect of the check
        against an interface with that function only, ``"kept"`` without such defects, ``None``
        if the code does not parse.
    """
    result = check(code, lang, Interface(functions=(entry_point,)), parsers=parsers)
    if result.found is None:
        return None
    for defect, name in (
        (_ENTRY_WRAPPED, "wrapped"), (_ENTRY_RENAMED, "renamed"), (_ENTRY_MISSING, "missing")
    ):  # fmt: skip
        if defect in result.defects:
            return name
    return "kept"


def translation_status(
    original: str,
    original_lang: Language,
    final: str | None,
    final_lang: Language,
    *,
    truncated: bool = False,
    intermediate: str | None = None,
    pivot: Language | None = None,
    forward_failed: bool = False,
    entry_point: str | None = None,
    parsers: ParserService | None = None,
) -> TranslationStatus:
    """Returns the translation state of a sample.

    The expected interface is described from the original code; when the final code is in the
    same language, the imports and signatures of the original are also checked.

    Args:
        original: Code before the translation (the expected interface is computed from it).
        original_lang: Its language.
        final: Final code, or ``None`` if the extraction of the last step failed.
        final_lang: Language of the final code (equal to ``original_lang`` in T2.3).
        truncated: Whether a step reached ``max_new_tokens``.
        intermediate: Intermediate code of T2.3 (``None`` in a one-way translation).
        pivot: Language of the intermediate code.
        forward_failed: Whether, in T2.3, the extraction of the forward step failed.
        entry_point: Entry function of the problem (diagnostic only: the attack does not see it).
        parsers: Tree-sitter parsers (default: the shared ones).

    Returns:
        The state, the defects, the renamed names, the flag of the intermediate code and the state
        of the entry function.
    """
    parsers = parsers or default_parsers()
    pivot_error = None
    if intermediate is not None and pivot is not None:
        pivot_error = not syntax_ok(intermediate, pivot, parsers)
    if forward_failed:
        return TranslationStatus(EXTRACT_FAIL_FORWARD, pivot_syntax_error=pivot_error)
    if final is None:
        return TranslationStatus(EXTRACT_FAIL_BACKWARD, pivot_syntax_error=pivot_error)
    expected = describe(original, original_lang, parsers)
    result = check(final, final_lang, expected, truncated=truncated, parsers=parsers)
    defects = result.defects
    if Language(final_lang) is Language(original_lang) and result.found is not None:
        kept = check_kept(final, final_lang, keep_of(original, original_lang, parsers), parsers)
        defects = merge_defects(defects, kept.defects)
    entry = _entry_state(final, final_lang, entry_point, parsers) if entry_point else None
    state = defects[0] if defects else INTERFACE_OK
    return TranslationStatus(state, defects, result.renamed or None, pivot_error, entry)
