"""Adapter of ACW (SPEC §9.2; audit ``docs/audit/acw.md``).

Attributes:
    PROTOCOL: Hyperparameters of the protocol.
    N_RULES: Number of rules: rules 1-45 of the code without 5 and 10
        (``WatermarkInjector.rule_pool``).
"""

from __future__ import annotations

from typing import Any, ClassVar

from bench_contracts import WorkerResult

from bench.domain.enums import MethodFamily
from bench.domain.errors import ConfigError
from bench.methods.base import CodeEmbedder, Detector
from bench.registry import METHODS

PROTOCOL = ("num_transforms",)
N_RULES = 43


@METHODS.register("acw")
class AcwAdapter(CodeEmbedder, Detector):
    """ACW: idempotent transformations of the code of the baseline (Sourcery and own rules).

    Attributes:
        secrets: ``SOURCERY_TOKEN``, never in the files (cluster_info §1).
    """

    name: ClassVar[str] = "acw"
    family: ClassVar[MethodFamily] = MethodFamily.POST_HOC
    gpu_for_embed: ClassVar[bool] = False
    gpu_for_detect: ClassVar[bool] = False
    secrets: ClassVar[tuple[str, ...]] = ("SOURCERY_TOKEN",)

    def to_native_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Maps the protocol hyperparameters to the native ones.

        The number of transformations is passed; the key (seed of the code) chooses the subset.
        ``random_rules=True`` as the CLI of the code (``refactor.py`` ``main``): order shuffled by
        the seed.

        Args:
            hp: Protocol hyperparameters.

        Returns:
            ``num_transforms`` and ``random_rules``.

        Raises:
            ConfigError: If a hyperparameter is unknown or missing, or ``num_transforms`` is not
                in [1, ``N_RULES``].
        """
        unknown = sorted(set(hp) - set(PROTOCOL))
        if unknown:
            raise ConfigError(f"acw: unknown hyperparameters {unknown}")
        if "num_transforms" not in hp:
            raise ConfigError("acw: missing hyperparameters ['num_transforms']")
        n = int(hp["num_transforms"])
        if not 1 <= n <= N_RULES:
            raise ConfigError(f"acw: num_transforms must be in [1, {N_RULES}], got {n}")
        return {"num_transforms": n, "random_rules": True}

    def embed_metrics(self, result: WorkerResult | None) -> dict[str, Any]:
        """Returns the embed metrics; eligible sites = selected rules that change the code.

        Audit §2.

        Args:
            result: Worker result, or ``None``.

        Returns:
            The metrics, with ``n_sites`` from ``n_applicable``.
        """
        metrics = super().embed_metrics(result)
        extra = result.extra if result is not None else {}
        metrics["n_sites"] = extra.get("n_applicable")
        return metrics
