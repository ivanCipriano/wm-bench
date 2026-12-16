"""Adapter of STONE (SPEC §9.3; audit ``docs/audit/stone.md``).

Attributes:
    FIXED_NATIVE: Fixed values as in ``run.py`` of the repository (audit §3). ``z_threshold``
        is the native threshold, diagnostics only (D2); ``vocab_size`` ``None`` means
        ``len(tokenizer)`` of the generator (audit §7, D15).
"""

from __future__ import annotations

from typing import Any, ClassVar

from bench.domain.enums import MethodFamily
from bench.domain.errors import ConfigError
from bench.methods.base import Detector, PromptEmbedder
from bench.registry import METHODS

FIXED_NATIVE: dict[str, Any] = {
    "skipping_rule": "all_pl",
    "watermark_on_pl": "False",
    "prefix_length": 0,
    "z_threshold": 10.0,
    "vocab_size": None,
}


@METHODS.register("stone")
class StoneAdapter(PromptEmbedder, Detector):
    """STONE: logit processor on the non-syntax tokens only.

    The detection uses only the tokenizer, but it must run on CUDA like the embedding: the green
    list is a ``torch.randperm`` with a ``torch.Generator`` on the device, and the permutation on
    CPU is different (audit §2).

    Attributes:
        gpu_for_detect: ``True``: for the device of the random generator, not for the model.
        primary_score: Main score: z-score with the denominator of the paper (``z_nonsyntax``).
            The z of the official code is dominated by the composition of the code (non-syntax
            against syntax tokens) and inverts the AUROC on human code: second case of the
            discrepancy rule (D16, decision of the user of 12 October 2026).
        native_score_name: Name of the native score, kept as secondary.
        secondary_scores: Secondary scores (the official z).
    """

    name: ClassVar[str] = "stone"
    family: ClassVar[MethodFamily] = MethodFamily.LOGIT
    gpu_for_embed: ClassVar[bool] = True
    gpu_for_detect: ClassVar[bool] = True
    primary_score: ClassVar[str | None] = "z_nonsyntax"
    native_score_name: ClassVar[str] = "z_official"
    secondary_scores: ClassVar[dict[str, str]] = {"z_official": "z_official"}

    def to_native_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Maps γ → ``gamma`` and δ → ``delta``, plus the fixed values.

        The key goes in ``request.key``.

        Args:
            hp: Protocol hyperparameters.

        Returns:
            The native hyperparameters.

        Raises:
            ConfigError: If a hyperparameter is unknown or missing, or γ is not in (0, 1).
        """
        unknown = sorted(set(hp) - {"gamma", "delta"})
        if unknown:
            raise ConfigError(f"stone: unknown hyperparameters {unknown}")
        try:
            gamma, delta = float(hp["gamma"]), float(hp["delta"])
        except KeyError as exc:
            raise ConfigError(f"stone: missing hyperparameter {exc}") from exc
        if not 0.0 < gamma < 1.0:
            raise ConfigError(f"stone: gamma must be in (0, 1), got {gamma}")
        return {"gamma": gamma, "delta": delta, **FIXED_NATIVE}
