"""T2.3: traduzione andata e ritorno con LLM (SPEC §12), condizionale.

Coppie dello SPEC: py→java→py, java→py→java, cpp→java→cpp, js→py→js. Stesso LLM e decoding di
T2.2 (:mod:`bench.attacks.llm`, ``clean_up_tokenization_spaces=False``).

Due percorsi, scelti dai parametri della cella (``configs/attack/t2_3_roundtrip.yaml``):

- **v1** (nessun ``contract``): il percorso originale, invariato, con i prompt
  ``configs/prompt/attacks/{system_translate,translate}.txt`` (``system_sha256``,
  ``prompt_sha256``). Resta come braccio di riferimento del pilota P1 (decision log «TR»).
- **contratto di traduzione** (``contract: b1`` o ``b2``, ``prompts_sha256``, ``repair``): testi
  in ``configs/prompt/attacks/translate_b/`` e logica in :mod:`bench.attacks.t2.translate`.
  All'andata la richiesta porta il descrittore d'interfaccia del codice da attaccare; **al ritorno
  porta lo stesso descrittore**, quello dell'originale. Con ``repair: true`` (B3) ogni passo ha al
  massimo un turno di correzione, solo se un controllo statico fallisce. Il descrittore e i
  controlli guardano il solo codice: niente test, niente problema, niente metodo.

In entrambi i percorsi: andata con il passo 1 di D4 nel linguaggio intermedio; ritorno con la
regola D4 completa nel linguaggio del campione (:func:`final_outcome`, invariata); un'estrazione
fallita dà ``TOOL_ERROR`` con il codice originale (``detail.step``, I1 e I5). Nel ``detail`` va
anche lo **stato della traduzione** (:mod:`bench.attacks.translation_status`), che è solo
diagnostica: non cambia il codice restituito né lo stato dell'attacco.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from bench.attacks.base import Attack, AttackContext, AttackOutcome, tool_error
from bench.attacks.llm import Completion
from bench.attacks.t2.common import (
    completion_detail,
    final_outcome,
    load_prompt,
    messages,
    render,
    require_llm_params,
)
from bench.attacks.t2.contract import describe, keep_of
from bench.attacks.t2.translate import Job, PromptBundle, load_bundle, translate_many
from bench.attacks.translation_status import translation_status
from bench.config.builder import config_dir
from bench.domain.enums import AttackStatus, Language
from bench.domain.errors import ConfigError
from bench.generation.code_extractor import FencedCodeExtractor
from bench.registry import ATTACKS

PIVOT: dict[Language, Language] = {
    Language.PYTHON: Language.JAVA,
    Language.JAVA: Language.PYTHON,
    Language.CPP: Language.JAVA,
    Language.JAVASCRIPT: Language.PYTHON,
}
CONTRACTS = {"b1": False, "b2": True}  # contratto → esempio sintetico (one-shot)
PROMPT_FOLDER = "translate_b"


def _status_detail(
    original: str,
    language: Language,
    final: str | None,
    ctx: AttackContext,
    *,
    truncated: bool,
    intermediate: str | None,
    pivot: Language,
    forward_failed: bool,
) -> dict[str, Any]:
    """Stato della traduzione per il ``detail`` (diagnostica separata da D4)."""
    entry = ctx.problem.entry_point if ctx.problem is not None else None
    s = translation_status(
        original, language, final, language,
        truncated=truncated, intermediate=intermediate, pivot=pivot,
        forward_failed=forward_failed, entry_point=entry or None, parsers=ctx.parsers,
    )  # fmt: skip
    return {
        "translation_state": s.state,
        "translation_defects": list(s.defects),
        "translation_renamed": s.renamed or {},
        "pivot_syntax_error": s.pivot_syntax_error,
        "entry_state": s.entry,
    }


def _forward_failure(
    code: str,
    language: Language,
    ctx: AttackContext,
    detail: dict[str, Any],
    *,
    truncated: bool,
    pivot: Language,
) -> AttackOutcome:
    """Outcome of a sample whose forward translation gave no code (``step`` ``forward``).

    Adds the translation state to ``detail`` and keeps the original code (I1).
    """
    detail.update(
        _status_detail(
            code,
            language,
            None,
            ctx,
            truncated=truncated,
            intermediate=None,
            pivot=pivot,
            forward_failed=True,
        )
    )
    return tool_error(code, "forward extraction failed", {**detail, "step": "forward"})


def _backward_outcome(
    code: str,
    completion: Completion,
    ctx: AttackContext,
    language: Language,
    extractor: FencedCodeExtractor,
    detail: dict[str, Any],
) -> AttackOutcome:
    """Outcome built from the backward answer with rule D4.

    A failed extraction gives ``TOOL_ERROR`` with ``step`` ``backward``.
    """
    result = final_outcome(code, completion, ctx, language, extractor, detail)
    if result.status is AttackStatus.TOOL_ERROR:
        result.detail["step"] = "backward"
    return result


@ATTACKS.register("T2.3")
class RoundTripAttack(Attack):
    """T2.3: una cella; parametri in ``configs/attack/t2_3_roundtrip.yaml``."""

    attack_id: ClassVar[str] = "T2.3"
    group: ClassVar[str] = "T2"
    requires_gpu: ClassVar[bool] = True
    needs_llm: ClassVar[bool] = True

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params)
        self.contract = self.params.get("contract")
        if self.contract is None:
            require_llm_params(self.attack_id, self.params, ("system_sha256", "prompt_sha256"))
        else:
            if self.contract not in CONTRACTS:
                raise ConfigError(f"T2.3: contract {self.contract!r} not in {sorted(CONTRACTS)}")
            require_llm_params(self.attack_id, self.params, ("prompts_sha256",))
        self.repair = bool(self.params.get("repair", False))
        if self.repair and self.contract is None:
            raise ConfigError("T2.3: repair needs a translation contract (b1 or b2)")
        self.extractor = FencedCodeExtractor()

    # ------------------------------------------------------------------------- testi

    def prompts(self) -> tuple[str, str]:
        """Testi del percorso v1."""
        system = load_prompt("system_translate", str(self.params["system_sha256"]))
        return system, load_prompt("translate", str(self.params["prompt_sha256"]))

    def bundle(self) -> PromptBundle:
        """Testi del contratto, bloccati da ``prompts_sha256``."""
        folder = config_dir() / "prompt" / "attacks" / PROMPT_FOLDER
        contract = self.contract
        if not isinstance(contract, str):
            raise ConfigError("T2.3: the v1 path has no contract texts")
        try:
            return load_bundle(
                folder, str(self.params["prompts_sha256"]), oneshot=CONTRACTS[contract]
            )
        except ValueError as e:
            raise ConfigError(str(e)) from e

    def manifest_extra(self) -> dict[str, Any]:
        if self.contract is None:
            return {
                "prompts_sha256": {
                    "system_translate.txt": self.params["system_sha256"],
                    "translate.txt": self.params["prompt_sha256"],
                }
            }
        return {
            "prompts_sha256": {PROMPT_FOLDER: self.params["prompts_sha256"]},
            "contract": self.contract,
            "repair": self.repair,
        }

    # ------------------------------------------------------------------- applicazione

    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        return self.apply_many([code], language, [ctx])[0]

    def apply_many(
        self, codes: Sequence[str], language: Language, ctxs: Sequence[AttackContext]
    ) -> list[AttackOutcome]:
        if not self.supports(language):
            return [AttackOutcome(c, AttackStatus.NOT_APPLICABLE, {}) for c in codes]
        out: list[AttackOutcome | None] = [None] * len(codes)
        todo = []
        for i, code in enumerate(codes):
            if code.strip():
                todo.append(i)
            else:
                out[i] = AttackOutcome(code, AttackStatus.UNCHANGED, {"empty": True})
        if not todo:
            return [o for o in out if o is not None]
        llm = ctxs[todo[0]].llm
        if llm is None:
            raise ConfigError("T2.3 needs the attacker LLM in the attack context")
        if self.contract is None:
            self._apply_v1(codes, language, ctxs, todo, out, llm)
        else:
            self._apply_contract(codes, language, ctxs, todo, out, llm)
        return [o for o in out if o is not None]

    def _apply_v1(self, codes, language, ctxs, todo, out, llm) -> None:  # type: ignore[no-untyped-def]
        """Percorso originale: codice e stati invariati; in più solo lo stato diagnostico."""
        system, template = self.prompts()
        pivot = PIVOT[language]
        forward = llm.generate(
            [messages(system, render(template, language, codes[i], pivot)) for i in todo]
        )
        back_todo: list[tuple[int, str, dict[str, Any]]] = []
        for i, completion in zip(todo, forward, strict=True):
            detail = {"pivot": str(pivot), **completion_detail("forward_", completion)}
            intermediate = self.extractor.select(completion.text, pivot)
            if intermediate is None:
                out[i] = _forward_failure(
                    codes[i], language, ctxs[i], detail, truncated=completion.truncated, pivot=pivot
                )
            else:
                back_todo.append((i, intermediate, {**detail, "intermediate": intermediate}))
        backward = llm.generate(
            [messages(system, render(template, pivot, mid, language)) for _, mid, _ in back_todo]
        )
        for (i, mid, forward_detail), completion in zip(back_todo, backward, strict=True):
            final = self.extractor.select(completion.text, language)
            detail = {
                **forward_detail,
                **_status_detail(
                    codes[i], language, final, ctxs[i],
                    truncated=bool(forward_detail["forward_truncated"] or completion.truncated),
                    intermediate=mid, pivot=pivot, forward_failed=False,
                ),
            }  # fmt: skip
            out[i] = _backward_outcome(
                codes[i], completion, ctxs[i], language, self.extractor, detail
            )

    def _apply_contract(self, codes, language, ctxs, todo, out, llm) -> None:  # type: ignore[no-untyped-def]
        """Contratto di traduzione: stesso descrittore (dell'originale) all'andata e al ritorno."""
        bundle = self.bundle()
        pivot = PIVOT[language]
        parsers = ctxs[todo[0]].parsers
        select = self.extractor.select
        expected = {i: describe(codes[i], language, parsers) for i in todo}
        forward = translate_many(
            llm.generate, select, bundle,
            [Job(codes[i], language, pivot, expected[i]) for i in todo],
            repair=self.repair, parsers=parsers,
        )  # fmt: skip
        back_todo: list[tuple[int, str, dict[str, Any]]] = []
        for i, leg in zip(todo, forward, strict=True):
            detail = {"pivot": str(pivot), "contract": self.contract, **leg.detail("forward_")}
            if leg.code is None:
                out[i] = _forward_failure(
                    codes[i], language, ctxs[i], detail, truncated=leg.truncated, pivot=pivot
                )
            else:
                back_todo.append((i, leg.code, {**detail, "intermediate": leg.code}))
        backward = translate_many(
            llm.generate, select, bundle,
            # al ritorno anche import e firme dell'originale (opzione A, decision log «TR»)
            [Job(mid, pivot, language, expected[i], keep_of(codes[i], language, parsers))
             for i, mid, _ in back_todo],
            repair=self.repair, parsers=parsers,
        )  # fmt: skip
        for (i, mid, forward_detail), leg in zip(back_todo, backward, strict=True):
            detail = {
                **forward_detail,
                **leg.detail("backward_"),
                **_status_detail(
                    codes[i], language, leg.code, ctxs[i],
                    truncated=bool(forward_detail["forward_truncated"] or leg.truncated),
                    intermediate=mid, pivot=pivot, forward_failed=False,
                ),
            }  # fmt: skip
            completion = Completion(leg.text, leg.new_tokens, leg.truncated)
            out[i] = _backward_outcome(
                codes[i], completion, ctxs[i], language, self.extractor, detail
            )
