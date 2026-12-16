"""Attack T2.3: round-trip translation with an LLM (SPEC §12), a conditional attack.

Pairs of the SPEC: py→java→py, java→py→java, cpp→java→cpp, js→py→js. Same LLM and decoding as
T2.2 (``bench.attacks.llm``, ``clean_up_tokenization_spaces=False``).

Two paths, chosen by the parameters of the cell (``configs/attack/t2_3_roundtrip.yaml``):

- **v1** (no ``contract``): the original path, unchanged, with the prompts
  ``configs/prompt/attacks/{system_translate,translate}.txt`` (``system_sha256``,
  ``prompt_sha256``). It stays as the reference arm of the prompt pilot P1 of the translation
  decision log of wm-crosslang (entry «TR»).
- **translation contract** (``contract: b1`` or ``b2``, ``prompts_sha256``, ``repair``): texts in
  ``configs/prompt/attacks/translate_b/`` and logic in ``bench.attacks.t2.translate``. On the way
  out the request carries the interface descriptor of the code to attack; **on the way back it
  carries the same descriptor**, the one of the original. With ``repair: true`` (arm B3 of the
  pilot) each step has at most one repair turn, only when a static check fails. The descriptor
  and the checks look at the code only: no tests, no problem, no method.

In both paths the forward step uses step 1 of rule D4 (only the extraction of the code block,
SPEC §10.6) in the intermediate language, and the backward step uses the complete rule D4 in the
language of the sample (``final_outcome``, unchanged). A failed extraction gives ``TOOL_ERROR``
with the original code and ``detail["step"]`` (invariants I1, no sample is dropped, and I5, tests
before and after every attack). The ``detail`` also carries the **translation state**
(``bench.attacks.translation_status``), which is only a diagnostic: it changes neither the
returned code nor the status of the attack.

Attributes:
    PIVOT: Intermediate language of each language of the samples.
    CONTRACTS: Contracts of the translation and whether each uses the synthetic one-shot example
        (``b1`` without, ``b2`` with).
    PROMPT_FOLDER: Folder of the contract texts under ``configs/prompt/attacks/``.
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
CONTRACTS = {"b1": False, "b2": True}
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
    """Returns the translation state of a sample as ``detail`` entries (separate from rule D4).

    Args:
        original: Original code of the sample.
        language: Language of the sample.
        final: Code extracted from the backward answer, or ``None``.
        ctx: Context of the sample; the entry function of its problem, if any, is checked too.
        truncated: Whether a step reached ``max_new_tokens``.
        intermediate: Code of the forward step, or ``None``.
        pivot: Intermediate language.
        forward_failed: Whether the extraction of the forward step failed.

    Returns:
        ``translation_state``, ``translation_defects``, ``translation_renamed``,
        ``pivot_syntax_error`` and ``entry_state``, in this order.
    """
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
    """Returns the outcome of a sample whose forward translation gave no code.

    Adds the translation state to ``detail`` (in place) and keeps the original code (I1).

    Args:
        code: Original code of the sample.
        language: Language of the sample.
        ctx: Context of the sample.
        detail: Detail of the forward step; it is updated.
        truncated: Whether the forward step reached ``max_new_tokens``.
        pivot: Intermediate language.

    Returns:
        ``TOOL_ERROR`` with ``"forward extraction failed"`` and ``detail["step"] == "forward"``.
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
    """Returns the outcome built from the backward answer with rule D4 (``final_outcome``).

    Args:
        code: Original code of the sample.
        completion: Backward answer of the LLM.
        ctx: Context of the sample.
        language: Language of the sample.
        extractor: Code extractor.
        detail: Detail of the two steps.

    Returns:
        The outcome of ``final_outcome``; a failed extraction (``TOOL_ERROR``) also gets
        ``detail["step"] == "backward"``.
    """
    result = final_outcome(code, completion, ctx, language, extractor, detail)
    if result.status is AttackStatus.TOOL_ERROR:
        result.detail["step"] = "backward"
    return result


@ATTACKS.register("T2.3")
class RoundTripAttack(Attack):
    """T2.3: one cell; parameters in ``configs/attack/t2_3_roundtrip.yaml``.

    Attributes:
        contract: Contract of the translation (``"b1"`` or ``"b2"``), or ``None`` for the v1 path.
        repair: Whether each step may have one repair turn (arm B3).
        extractor: Code extractor (rule D4).
    """

    attack_id: ClassVar[str] = "T2.3"
    group: ClassVar[str] = "T2"
    requires_gpu: ClassVar[bool] = True
    needs_llm: ClassVar[bool] = True

    def __init__(self, params: dict[str, Any]) -> None:
        """Initializes the attack and checks the parameters.

        Args:
            params: LLM parameters plus ``system_sha256`` and ``prompt_sha256`` (v1 path), or
                ``contract``, ``prompts_sha256`` and optionally ``repair`` (translation contract).

        Raises:
            ConfigError: If ``contract`` is not one of ``CONTRACTS``, or if ``repair`` is set
                without a contract.
        """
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

    def prompts(self) -> tuple[str, str]:
        """Returns the system prompt and the template of the v1 path (with the SHA-256 check)."""
        system = load_prompt("system_translate", str(self.params["system_sha256"]))
        return system, load_prompt("translate", str(self.params["prompt_sha256"]))

    def bundle(self) -> PromptBundle:
        """Returns the texts of the translation contract, locked by ``prompts_sha256``.

        Raises:
            ConfigError: If the cell has no contract (v1 path), or if a text is missing or its
                SHA-256 differs.
        """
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
        """Returns the SHA-256 of the prompts and, with a contract, its settings (manifest)."""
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

    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Applies the attack to one sample; see ``apply_many``."""
        return self.apply_many([code], language, [ctx])[0]

    def apply_many(
        self, codes: Sequence[str], language: Language, ctxs: Sequence[AttackContext]
    ) -> list[AttackOutcome]:
        """Translates all the non-empty samples of the cell there and back.

        Args:
            codes: Codes of the samples.
            language: Language of the samples.
            ctxs: Contexts of the samples; the first non-empty one gives the LLM.

        Returns:
            One outcome per sample, in order; an empty sample is ``UNCHANGED`` with
            ``{"empty": True}``.

        Raises:
            ConfigError: If the context has no attacker LLM.
        """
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
        """Runs the v1 path: original prompts and outcomes, plus the translation state only."""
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
        """Runs the translation contract.

        The descriptor of the original goes with both steps. On the way back the request also
        carries the import lines and (Java, C++) the signatures of the original, so that the
        tests still find them (translation decision log, entry «TR», addition of 2026-12-01).
        """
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
