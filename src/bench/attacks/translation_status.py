"""Stato di un campione tradotto (T2.3, sola andata di M6): diagnostica separata da D4.

Decision log «TR» (2026-12-01). Serve a ``check_attacks.py`` e ``show_attack_diffs.py`` al posto
del confronto riga per riga (in una traduzione cambiano tutte le righe, quindi tutto sarebbe
``body``) e al posto di ``interface.entry_status`` (che usa ``defines()``, la quale cerca a
qualunque profondità: una funzione rimasta in ``class Main:`` risulterebbe ``kept``).

Lo **stato** è uno solo per campione, il primo vero in quest'ordine:

1. ``extract_fail_forward`` / ``extract_fail_backward``: nessun codice estratto da un passo;
2. ``truncated``: un passo ha raggiunto ``max_new_tokens``;
3. ``syntax_error``: il codice finale non si analizza (tree-sitter, più ``ast.parse`` in Python);
4. ``entry_wrapped``, ``entry_renamed``, ``entry_missing``, ``class_missing``: interfaccia persa;
5. ``extra_class``, ``stray_toplevel``: classe o istruzioni di primo livello in più;
6. ``signature_changed``, ``import_missing``: solo se il codice finale è nel linguaggio
   dell'originale (T2.3): firma con tipi diversi (Java, C++) o riga di import persa;
7. ``interface_ok``: nessun difetto statico (un test fallito è allora un errore di significato).

``pivot_syntax_error`` (intermedio non valido) è un'**indicazione a parte**, non uno stato: il
ritorno può aver prodotto lo stesso codice valido.

Nessun campione si toglie (I1): lo stato si conta accanto all'esito dei test.
"""

from __future__ import annotations

from dataclasses import dataclass

from bench.attacks.t2.contract import (
    DEFECTS,
    ENTRY_MISSING as _ENTRY_MISSING,
    ENTRY_RENAMED as _ENTRY_RENAMED,
    ENTRY_WRAPPED as _ENTRY_WRAPPED,
    STRAY_TOPLEVEL as _STRAY_TOPLEVEL,
    SYNTAX_ERROR as _SYNTAX_ERROR,
    Interface,
    check,
    check_kept,
    describe,
    keep_of,
    merge_defects,
    syntax_ok,
)
from bench.domain.enums import Language
from bench.lang.parsers import ParserService, default_parsers

EXTRACT_FAIL_FORWARD = "extract_fail_forward"
EXTRACT_FAIL_BACKWARD = "extract_fail_backward"
INTERFACE_OK = "interface_ok"
STATES = (EXTRACT_FAIL_FORWARD, EXTRACT_FAIL_BACKWARD, *DEFECTS, INTERFACE_OK)
# Difetti di forma del criterio R1 (decision log «TR»).
FORM_DEFECTS = frozenset(
    {_SYNTAX_ERROR, _ENTRY_WRAPPED, _ENTRY_RENAMED, _ENTRY_MISSING, _STRAY_TOPLEVEL}
)


@dataclass(frozen=True)
class TranslationStatus:
    """Stato di un campione tradotto.

    Attributes:
        state: uno di :data:`STATES`.
        defects: tutti i difetti statici del codice finale (``state`` è il primo).
        renamed: nome atteso → nome trovato.
        pivot_syntax_error: l'intermedio (solo T2.3) non si analizza; ``None`` se non c'è.
        entry: stato della sola funzione d'ingresso del problema, se data: ``kept``, ``wrapped``,
            ``renamed`` o ``missing`` (``None`` senza funzione d'ingresso o con codice illeggibile).
    """

    state: str
    defects: tuple[str, ...] = ()
    renamed: dict[str, str] | None = None
    pivot_syntax_error: bool | None = None
    entry: str | None = None


def _entry_state(code: str, lang: Language, entry_point: str, parsers: ParserService) -> str | None:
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
    """Stato di un campione.

    Args:
        original: codice prima della traduzione (da cui si calcola il descrittore atteso).
        original_lang: suo linguaggio.
        final: codice finale (``None`` se l'estrazione dell'ultimo passo è fallita).
        final_lang: linguaggio del codice finale (= ``original_lang`` in T2.3).
        truncated: un passo ha raggiunto ``max_new_tokens``.
        intermediate: codice intermedio di T2.3 (``None`` nella sola andata).
        pivot: linguaggio dell'intermedio.
        forward_failed: in T2.3, l'estrazione dell'andata è fallita.
        entry_point: funzione d'ingresso del problema (solo diagnostica: l'attacco non la vede).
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
