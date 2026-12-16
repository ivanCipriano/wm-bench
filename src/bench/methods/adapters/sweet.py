"""Adapter of SWEET (SPEC §9.1; audit ``docs/audit/sweet.md``).

Attributes:
    FIXED_NATIVE: Fixed values as in the repository (audit §3): context of 1 token
        (``simple_1``); ``z_threshold`` is the native threshold, diagnostics only (D2).
    PROTOCOL: Hyperparameters of the protocol.
"""

from __future__ import annotations

from typing import Any, ClassVar

from bench.domain.enums import MethodFamily
from bench.domain.errors import ConfigError
from bench.methods.base import Detector, PromptEmbedder
from bench.registry import METHODS

FIXED_NATIVE: dict[str, Any] = {
    "seeding_scheme": "simple_1",
    "select_green_tokens": True,
    "z_threshold": 4.0,
}
PROTOCOL = ("gamma", "delta", "entropy_threshold")


@METHODS.register("sweet")
class SweetAdapter(PromptEmbedder, Detector):
    """SWEET: green list only on the high-entropy steps; the detection uses the model.

    Attributes:
        gpu_for_detect: ``True``: forward pass of the model for the entropy (audit §2).
    """

    name: ClassVar[str] = "sweet"
    family: ClassVar[MethodFamily] = MethodFamily.LOGIT
    gpu_for_embed: ClassVar[bool] = True
    gpu_for_detect: ClassVar[bool] = True

    def to_native_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Maps the protocol hyperparameters to the native ones, plus the fixed values.

        γ, δ and the threshold have the same names in the repository; the key goes in ``key``.

        Args:
            hp: Protocol hyperparameters.

        Returns:
            The native hyperparameters.

        Raises:
            ConfigError: If a hyperparameter is unknown or missing, if γ is not in (0, 1), or if
                the entropy threshold is negative.
        """
        unknown = sorted(set(hp) - set(PROTOCOL))
        if unknown:
            raise ConfigError(f"sweet: unknown hyperparameters {unknown}")
        missing = [k for k in PROTOCOL if k not in hp]
        if missing:
            raise ConfigError(f"sweet: missing hyperparameters {missing}")
        gamma, delta, threshold = (float(hp[k]) for k in PROTOCOL)
        if not 0.0 < gamma < 1.0:
            raise ConfigError(f"sweet: gamma must be in (0, 1), got {gamma}")
        if threshold < 0:
            raise ConfigError(f"sweet: entropy_threshold must be >= 0, got {threshold}")
        return {"gamma": gamma, "delta": delta, "entropy_threshold": threshold, **FIXED_NATIVE}
