"""T3.1 re-marking with a different key (SPEC §12; ADR-014 §3; user decisions of 27 October 2026).

The final code derives from the code marked with k1 (interpretation of the SPEC, ADR-014 §3.1):

- **generation-time methods** (``PromptEmbedder``): the generator of the same method, with the
  frozen configuration and the key ``key_id`` (k2), rewrites the marked sample with the approved
  texts of T2.2(a) (``system.txt`` and ``conservative.txt``, their sha256 among the parameters).
  Generation decoding of the method and of the level (the stage ``attack`` passes it in
  :class:`MethodSetup`), one sample per marked sample, seed from the RNG of the sample (SPEC
  §18); the expected message (MCGMark) is the one of the marked sample. Code extracted with rule
  D4 (a row of ``docs/deviations.md``);
- **post-hoc methods** (``CodeEmbedder``, ACW): the method applied again with k2 to the marked
  code; for mcss and multimark (phase P6 of ``PIPELINE_metodo.md``, the specification of the
  MultiMark library) ``PARTIAL`` is also a successful embedding and ``FAILED``
  with ``no_sites`` is ``UNCHANGED`` (``_post_hoc_multibit``).

**Statuses:** ``APPLIED`` if the code changes; ``UNCHANGED`` if it stays the same (ACW: no rule
of k2 changes it); ``TOOL_ERROR`` with the marked code if generation or extraction fail (I1,
I5); ``NOT_APPLICABLE`` for the languages that the method does not support. The detail records
the embedding status of the worker (``embed_status``), the embedding measures and, for ACW, the
rules of k2 (``rules``) and those that changed the sample (``applicable_rules``), for the
overlap with the subset of k1.

Attributes:
    SEED_MODULUS: Upper bound (excluded) of the seeds drawn for the worker.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from bench_contracts import WorkerItem, WorkerResult

from bench.attacks.base import (
    Attack,
    AttackContext,
    AttackOutcome,
    MethodSetup,
    outcome,
    tool_error,
)
from bench.attacks.t2.common import load_prompt, messages, render
from bench.domain.enums import AttackStatus, Language
from bench.domain.errors import ConfigError
from bench.generation.code_extractor import FencedCodeExtractor
from bench.registry import ATTACKS

SEED_MODULUS = 2**31


@ATTACKS.register("T3.1")
class RemarkAttack(Attack):
    """T3.1: parameters in ``configs/attack/t3_1_remark.yaml``.

    Attributes:
        attack_id: ``T3.1``.
        group: Group of the attack, ``T3``, used by the resource rules.
        requires_gpu: The attack needs a GPU.
        needs_method: The attack uses the generator of the method.
        extractor: Extractor of the code from the raw output (rule D4).
    """

    attack_id: ClassVar[str] = "T3.1"
    group: ClassVar[str] = "T3"
    requires_gpu: ClassVar[bool] = True
    needs_method: ClassVar[bool] = True

    def __init__(self, params: dict[str, Any]) -> None:
        """Initializes the attack and checks the parameters.

        Args:
            params: ``key_id``, ``system_sha256`` and ``prompt_sha256``.

        Raises:
            ConfigError: If a parameter is missing or ``key_id`` is ``k1``.
        """
        super().__init__(params)
        missing = [k for k in ("key_id", "system_sha256", "prompt_sha256") if k not in self.params]
        if missing:
            raise ConfigError(f"T3.1: missing parameters {missing} in configs/attack")
        if self.params["key_id"] == "k1":
            raise ConfigError("T3.1: the re-marking key must differ from k1")
        self.extractor = FencedCodeExtractor()

    @property
    def key_id(self) -> str:
        """Key of the re-marking (k2)."""
        return str(self.params["key_id"])

    def prompts(self) -> tuple[str, str]:
        """Loads the system prompt and the template of T2.2(a), checking their sha256.

        Returns:
            The system prompt and the template.
        """
        system = load_prompt("system", str(self.params["system_sha256"]))
        template = load_prompt("conservative", str(self.params["prompt_sha256"]))
        return system, template

    def manifest_extra(self) -> dict[str, Any]:
        """Returns the key and the sha256 of the prompts, for the manifest of the cell."""
        return {
            "key_id": self.key_id,
            "prompts_sha256": {
                "system.txt": self.params["system_sha256"],
                "conservative.txt": self.params["prompt_sha256"],
            },
        }

    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Not available: T3.1 needs the generator of the method.

        Raises:
            ConfigError: Always; the stage must call :meth:`apply_with_method`.
        """
        raise ConfigError("T3.1 needs the method generator (apply_with_method)")

    def apply_with_method(
        self,
        parents: Sequence[Any],
        language: Language,
        ctxs: Sequence[AttackContext],
        setup: MethodSetup,
    ) -> list[AttackOutcome]:
        """Re-marks the marked samples with k2.

        Args:
            parents: Samples marked with k1, to re-mark.
            language: Language of the samples (``python``, ``java``, ``cpp`` or ``javascript``).
            ctxs: Contexts of the samples, in the same order.
            setup: Adapter, configuration and model of the marked method.

        Returns:
            The outcomes, in the same order; ``NOT_APPLICABLE`` for every sample if the method
            does not support the language.
        """
        adapter = setup.adapter
        if not adapter.supports(language):
            return [AttackOutcome(p.code, AttackStatus.NOT_APPLICABLE, {}) for p in parents]
        from bench.methods.base import CodeEmbedder

        if isinstance(adapter, CodeEmbedder):
            return self._post_hoc(parents, setup)
        return self._regenerate(parents, language, ctxs, setup)

    def _post_hoc(self, parents: Sequence[Any], setup: MethodSetup) -> list[AttackOutcome]:
        """Applies a post-hoc method again with k2 to the code marked with k1.

        ACW is handled here; mcss and multimark go to :meth:`_post_hoc_multibit`.

        Args:
            parents: Samples marked with k1, to re-mark.
            setup: Adapter, configuration and model of the marked method.

        Returns:
            The outcomes, in the order of ``parents``.
        """
        todo = [p for p in parents if p.code.strip()]
        run = setup.adapter.embed_from_code(
            todo, setup.hp, setup.model, self.key_id, setup.run_dir, setup.device
        )
        found = {r.item_id: r for r in (run.worker.results if run.worker else [])}
        from bench.methods.adapters.multimark import PosthocMultibitAdapter

        if isinstance(setup.adapter, PosthocMultibitAdapter):
            return [self._post_hoc_multibit(p, found.get(p.sample_id)) for p in parents]
        out = []
        for parent in parents:
            res = found.get(parent.sample_id)
            if not parent.code.strip():
                out.append(AttackOutcome(parent.code, AttackStatus.UNCHANGED, {"empty": True}))
                continue
            if res is None:
                out.append(tool_error(parent.code, "no worker result"))
                continue
            extra = res.extra or {}
            detail = {
                "embed_status": str(res.status),
                "rules": list(extra.get("rules") or []),
                "applicable_rules": list(extra.get("applicable_rules") or []),
                "n_applicable": extra.get("n_applicable"),
            }
            if str(res.status) == "OK" and res.code is not None:
                out.append(outcome(parent.code, res.code, detail))
            elif res.error == "no transformation applied":
                out.append(outcome(parent.code, parent.code, detail))
            else:
                out.append(tool_error(parent.code, res.error or str(res.status), detail))
        return out

    @staticmethod
    def _post_hoc_multibit(parent: Any, res: WorkerResult | None) -> AttackOutcome:
        """Builds the outcome of mcss and multimark (P6) re-marked with k2 (library statuses).

        The statuses are those of ``PIPELINE_metodo.md`` §3.9. ``PARTIAL`` (fewer sites than the
        24 bits) is a successful embedding, as in the stage
        watermark (``PosthocMultibitAdapter.embed_from_code``): ``APPLIED`` if the code changes.
        ``FAILED`` with reason ``no_sites`` has nothing to re-mark: ``UNCHANGED`` (as ACW without
        rules). The other ``FAILED`` (``syntax_error``, ``rewrite_mismatch``, exceptions) are
        ``TOOL_ERROR``. Fix of 26 November 2026 (docs/deviations.md, P6): before, only ``OK``
        counted as successful and almost all the samples ended in ``TOOL_ERROR``.

        Args:
            parent: Sample marked with k1.
            res: Result of the worker for the sample, or ``None``.

        Returns:
            The outcome.
        """
        if not parent.code.strip():
            return AttackOutcome(parent.code, AttackStatus.UNCHANGED, {"empty": True})
        if res is None:
            return tool_error(parent.code, "no worker result")
        extra = res.extra or {}
        status = str(res.status)
        detail = {
            "embed_status": status,
            "reason": extra.get("reason"),
            "n_sites": extra.get("n_sites"),
        }
        if status in ("OK", "PARTIAL") and res.code is not None:
            return outcome(parent.code, res.code, detail)
        if status == "FAILED" and (res.error or extra.get("reason")) == "no_sites":
            return outcome(parent.code, parent.code, detail)
        return tool_error(parent.code, res.error or status, detail)

    def _regenerate(
        self,
        parents: Sequence[Any],
        language: Language,
        ctxs: Sequence[AttackContext],
        setup: MethodSetup,
    ) -> list[AttackOutcome]:
        """Rewrites the marked samples with the generator of the method and k2.

        Args:
            parents: Samples marked with k1, to re-mark.
            language: Language of the samples (``python``, ``java``, ``cpp`` or ``javascript``).
            ctxs: Contexts of the samples, in the same order.
            setup: Adapter, configuration and model of the marked method.

        Returns:
            The outcomes, in the order of ``parents``.
        """
        system, template = self.prompts()
        items: list[WorkerItem] = []
        for parent, ctx in zip(parents, ctxs, strict=True):
            if not parent.code.strip():
                continue
            items.append(
                WorkerItem(
                    item_id=parent.sample_id,
                    language=str(language),
                    seed=ctx.rng.randrange(SEED_MODULUS),
                    prompt_messages=messages(system, render(template, language, parent.code)),
                    code=None,
                    context_prompt=None,
                    expected_message=parent.expected_message,
                    n=1,
                )
            )
        found: dict[str, WorkerResult] = {}
        if items:
            problems = sorted(
                {p.problem_key: setup.problems[p.problem_key] for p in parents}.values(),
                key=lambda p: p.problem_key,
            )
            run = setup.adapter.rewrite_items(
                items, problems, setup.hp, setup.model, self.key_id, setup.decoding,
                system.strip(), setup.run_dir, setup.device,
            )  # fmt: skip
            found = {r.item_id: r for r in run.results}
        return [self._finish(parent, found.get(parent.sample_id), setup) for parent in parents]

    def _finish(self, parent: Any, res: WorkerResult | None, setup: MethodSetup) -> AttackOutcome:
        """Builds the outcome of a rewritten sample, extracting its code.

        Args:
            parent: Sample marked with k1.
            res: Result of the worker for the sample, or ``None``.
            setup: Adapter, configuration and model of the marked method.

        Returns:
            The outcome; ``TOOL_ERROR`` if the embedding failed or the extraction failed.
        """
        if not parent.code.strip():
            return AttackOutcome(parent.code, AttackStatus.UNCHANGED, {"empty": True})
        if res is None:
            return tool_error(parent.code, "no worker result")
        detail: dict[str, Any] = {
            "embed_status": str(res.status),
            **{k: v for k, v in setup.adapter.embed_metrics(res).items() if v is not None},
        }
        if str(res.status) not in ("OK", "PARTIAL") or res.raw_output is None:
            return tool_error(parent.code, res.error or f"embed {res.status}", detail)
        code, ok = self.extractor.extract(res.raw_output, setup.problems[parent.problem_key])
        detail["extraction_ok"] = ok
        if not ok:
            return tool_error(parent.code, "extraction failed", detail)
        if code.rstrip("\n") == parent.code.rstrip("\n"):
            return outcome(parent.code, parent.code, detail)
        return outcome(parent.code, code, detail)
