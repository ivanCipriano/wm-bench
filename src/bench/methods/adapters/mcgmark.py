"""Adapter of MCGMark (SPEC §9.5; audit ``docs/audit/mcgmark.md``).

Attributes:
    PREFILL: Opening fence and newline (D20; D numbers are rows of ``docs/deviations.md``).
    MESSAGE_BITS: Information payload (24 bits = 12 + 12 of error correction, D1).
    FIXED_NATIVE: Fixed configuration (audit §3): the bias is the largest gap of the logits (paper
        §4.2) and γ is fixed to 0.5 by patch 0001 (D18); ``delta`` is ignored by the repository
        and stays at its default. ``assistant_prefill`` adapts the method to the chat format
        (D20): the turn of the assistant starts with the fence, so the generated code is not
        blocked by the state machine (``` treated as a docstring).
"""

from __future__ import annotations

from typing import Any, ClassVar

from bench_contracts import WorkerResult

from bench.config.schema import ModelSpec
from bench.domain.enums import MethodFamily
from bench.domain.errors import ConfigError
from bench.domain.ids import derive_seed
from bench.domain.models import Problem
from bench.methods.base import Detector, PromptEmbedder
from bench.registry import METHODS

PREFILL = "```python\n"
MESSAGE_BITS = 12
FIXED_NATIVE: dict[str, Any] = {
    "gamma": 0.5,
    "delta": 6.0,
    "seeding_scheme": "simple_1",
    "select_green_tokens": True,
    "assistant_prefill": PREFILL,
}


def message_bits(
    global_seed: int, problem_key: str, language: str, model_id: str, index: int | None
) -> str:
    """Derives the expected 12-bit message (SPEC §9.5), also for the negatives, from their ids.

    Args:
        global_seed: Global seed of the benchmark.
        problem_key: Key of the problem of the code.
        language: Language of the code (``python``, ``java``, ``cpp`` or ``javascript``).
        model_id: Identifier of the generator model; for a negative, the model of the cell.
        index: Index of the sample within its problem, or ``None`` for a negative.

    Returns:
        The message as a string of 12 bits.
    """
    value = derive_seed(global_seed, "mcgmark-msg", problem_key, language, model_id, index)
    return format(value % (2**MESSAGE_BITS), f"0{MESSAGE_BITS}b")


@METHODS.register("mcgmark")
class McgmarkAdapter(PromptEmbedder, Detector):
    """MCGMark: multi-bit, one sample per item, detection on CUDA (random generator).

    Attributes:
        gpu_for_detect: ``True``: ``torch.Generator`` on the device (audit §7).
        one_sample_per_item: ``True``: no batches, because of the global state (audit §7).
        message_bits: Bits of the message (ADR-017 §2).
        twin_baseline: ``True``: twin baseline with the same prefill (D20).
    """

    name: ClassVar[str] = "mcgmark"
    family: ClassVar[MethodFamily] = MethodFamily.LOGIT
    gpu_for_embed: ClassVar[bool] = True
    gpu_for_detect: ClassVar[bool] = True
    one_sample_per_item: ClassVar[bool] = True
    message_bits: ClassVar[int | None] = MESSAGE_BITS
    twin_baseline: ClassVar[bool] = True

    def to_native_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Maps the protocol hyperparameters to the native ones, plus the fixed values.

        The only hyperparameter is ``outlier_scale``, S of the outlier threshold (paper §4.3,
        Eq. 1; patch 0004, D32). Without the key the outliers are off (official code, secondary
        measure) and the native parameters are those before patch 0004: same ``config_hash``.

        Args:
            hp: Configuration of the method with the protocol names (only ``outlier_scale``).

        Returns:
            The native hyperparameters.

        Raises:
            ConfigError: If a hyperparameter is unknown or ``outlier_scale`` is not a positive
                number.
        """
        unknown = sorted(set(hp) - {"outlier_scale"})
        if unknown:
            raise ConfigError(f"mcgmark: unknown hyperparameters {unknown} (only outlier_scale)")
        native = dict(FIXED_NATIVE)
        if "outlier_scale" in hp:
            scale = hp["outlier_scale"]
            if isinstance(scale, bool) or not isinstance(scale, int | float) or scale <= 0:
                raise ConfigError(f"mcgmark: outlier_scale must be a positive number: {scale!r}")
            native["outlier_scale"] = float(scale)
        return native

    def twin_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Returns the hyperparameters of the twin baseline.

        The twin does not use the processor: ``outlier_scale`` does not change the text, so all
        the configurations use the twin of the default (D32).

        Args:
            hp: Configuration of the method with the protocol names (only ``outlier_scale``).

        Returns:
            ``hp`` without ``outlier_scale``.
        """
        return {k: v for k, v in hp.items() if k != "outlier_scale"}

    def embed_metrics(self, result: WorkerResult | None) -> dict[str, Any]:
        """Returns the embedding measures; the eligible sites are the marked positions.

        The unit is the generated token (audit §2); the twin baseline has no sites.

        Args:
            result: Result of the worker for one sample, or ``None`` if it is missing.

        Returns:
            The measures of the base class with ``n_sites``.
        """
        metrics = super().embed_metrics(result)
        extra = result.extra if result is not None else {}
        metrics["n_sites"] = None if extra.get("watermark") is False else extra.get("n_embedded")
        return metrics

    def message_for(
        self, model: ModelSpec, problem_key: str, language: str, index: int | None
    ) -> str | None:
        """Returns the expected message of an item (see :func:`message_bits`)."""
        return message_bits(self.cfg.global_seed, problem_key, language, model.model_id, index)

    def expected_message(self, model: ModelSpec, problem: Problem, index: int) -> str | None:
        """Returns the expected message of a sample (see :func:`message_bits`)."""
        return message_bits(
            self.cfg.global_seed, problem.problem_key, str(problem.language), model.model_id, index
        )
