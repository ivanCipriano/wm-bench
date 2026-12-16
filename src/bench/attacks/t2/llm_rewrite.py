"""T2.2: LLM rewriting (SPEC §12), variants ``conservative`` and ``full_rewrite``.

Texts approved by the user on 24 October 2026 (draft v2, ``M11_t2_2_preview_draft_v2.txt``):
``configs/prompt/attacks/{system,conservative,full_rewrite}.txt``, the same for all the methods
and languages (only the language name changes), without references to the watermark.
Llama-3.1-8B-Instruct, greedy, ``max_new_tokens`` = 2048 (:mod:`bench.attacks.llm`). The code is
extracted with rule D4; if the extraction fails the sample is ``TOOL_ERROR`` with the original
code, never dropped.

Attributes:
    VARIANTS: Prompt variants.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from bench.attacks.base import Attack, AttackContext, AttackOutcome
from bench.attacks.t2.common import (
    final_outcome,
    load_prompt,
    messages,
    render,
    require_llm_params,
)
from bench.domain.enums import AttackStatus, Language
from bench.domain.errors import ConfigError
from bench.generation.code_extractor import FencedCodeExtractor
from bench.registry import ATTACKS

VARIANTS = ("conservative", "full_rewrite")


@ATTACKS.register("T2.2")
class LLMRewriteAttack(Attack):
    """T2.2: one cell per variant; parameters in ``configs/attack/t2_2_llm_rewrite.yaml``.

    Attributes:
        extractor: Code extractor (rule D4).
    """

    attack_id: ClassVar[str] = "T2.2"
    group: ClassVar[str] = "T2"
    requires_gpu: ClassVar[bool] = True
    needs_llm: ClassVar[bool] = True

    def __init__(self, params: dict[str, Any]) -> None:
        """Initializes the attack and checks the parameters.

        Args:
            params: LLM parameters, ``variant``, ``system_sha256`` and ``prompt_sha256``.

        Raises:
            ConfigError: If ``variant`` is not one of ``VARIANTS``.
        """
        super().__init__(params)
        require_llm_params(
            self.attack_id, self.params, ("variant", "system_sha256", "prompt_sha256")
        )
        if self.params["variant"] not in VARIANTS:
            raise ConfigError(
                f"T2.2: variant must be one of {VARIANTS}, got {self.params['variant']!r}"
            )
        self.extractor = FencedCodeExtractor()

    def prompts(self) -> tuple[str, str]:
        """Returns the system prompt and the template of the variant (with the SHA-256 check)."""
        system = load_prompt("system", str(self.params["system_sha256"]))
        template = load_prompt(str(self.params["variant"]), str(self.params["prompt_sha256"]))
        return system, template

    def manifest_extra(self) -> dict[str, Any]:
        """Returns the SHA-256 of the prompts, for the manifest."""
        return {
            "prompts_sha256": {
                "system.txt": self.params["system_sha256"],
                f"{self.params['variant']}.txt": self.params["prompt_sha256"],
            }
        }

    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Applies the attack to one sample; see ``apply_many``."""
        return self.apply_many([code], language, [ctx])[0]

    def apply_many(
        self, codes: Sequence[str], language: Language, ctxs: Sequence[AttackContext]
    ) -> list[AttackOutcome]:
        """Rewrites all the non-empty samples of the cell, in batches of ``batch_size``.

        Args:
            codes: Codes of the samples.
            language: Language.
            ctxs: Contexts of the samples; the first non-empty one gives the LLM.

        Returns:
            One outcome per sample, in order.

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
        if todo:
            llm = ctxs[todo[0]].llm
            if llm is None:
                raise ConfigError("T2.2 needs the attacker LLM in the attack context")
            system, template = self.prompts()
            convs = [messages(system, render(template, language, codes[i])) for i in todo]
            detail = {"variant": self.params["variant"]}
            for i, completion in zip(todo, llm.generate(convs), strict=True):
                out[i] = final_outcome(
                    codes[i], completion, ctxs[i], language, self.extractor, detail
                )
        return [o for o in out if o is not None]
