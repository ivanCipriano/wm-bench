"""Negative control of the attacks: the same attack on the baseline without watermark (D34).

D numbers are rows of ``docs/deviations.md``. This is an additional measure with respect to the
protocol (decision of the user of 26 October 2026), for the points of the grid with
``negative_control`` (``configs/attack/*.yaml``; today only T2.2 full_rewrite). A TPR that remains
after a complete rewrite can come from the watermark that survived or from the style of the
attacker, if the detector takes the code written by the LLM for marked code: the detection of the
rewritten baseline separates the two. Three stages:

- ``attack_baseline``: the attack on the baseline of every model, **once** per (model, level,
  language, split), shared by all the methods. Output
  ``attacked_baseline/<attack>/<params_hash>/<model>/<L>_<lang>_<split>.parquet``, with the same
  format as the attacked samples (stage ``attack``);
- ``detect_attack_control``: detection of the rewritten baseline with the frozen configuration of
  the method; subject ``neg_attacked/<attack>/<params_hash>`` (expected message from the
  identifiers, as for the negatives);
- ``metrics_attack_control``: with the frozen threshold of the cell, ``fpr_llm_rewritten``
  (rewritten baseline above the threshold, Clopper-Pearson) next to ``fpr_llm_original`` (the same
  baseline before the attack) and to ``tpr_at_fpr`` of the rewritten marked samples;
  ``auroc_rewritten`` between rewritten marked samples and rewritten baseline (per-problem bootstrap
  on the positives and resampling of the negatives), to be read next to the ``auroc`` of the cell
  with the attack (against the human negatives). Output
  ``metrics_<levels>/attack_control/<attack>/<params_hash>/<method>/...``.

For MCGMark the reference is the normal baseline, not the twin: the complete rewrite removes the
format of the prompt that tells them apart (D34).
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

from bench.config.resources import ResourceClass
from bench.domain.errors import ConfigError
from bench.domain.models import MetricValue, ThresholdSet
from bench.metrics.stats import auroc, auroc_interval, clopper_pearson, ratio_interval
from bench.metrics.uncertainty import bootstrap_seed
from bench.pipeline.stage import Cell, StageContext
from bench.pipeline.stages.attack import AttackStage, attacked_subject
from bench.pipeline.stages.attack_pools import attack_pool_ref
from bench.pipeline.stages.calibrate import levels_tag, primary_view, threshold_ref
from bench.pipeline.stages.detect import DetectStage, detection_ref
from bench.pipeline.stages.function_pools import function_pool_ref
from bench.pipeline.stages.generate_baseline import baseline_ref, problems_ref
from bench.pipeline.stages.metrics import MetricsStage, _attack_info, _detected, _scores
from bench.pipeline.stages.watermark import watermarked_ref
from bench.registry import STAGES
from bench.store.refs import ArtifactRef


def attacked_baseline_ref(
    attack_id: str, params_hash: str, model_id: str, level: str, language: str, split: str
) -> ArtifactRef:
    """Returns the reference of the attacked baseline of a model (shared by all the methods).

    Args:
        attack_id: ID of the attack (for example ``T2.2``).
        params_hash: ``attack_params_hash`` of the point of the grid.
        model_id: Identifier of the generator model of the baseline.
        level: Data level (``L1``, ``L2`` or ``L3``).
        language: Language of the baseline (``python``, ``java``, ``cpp`` or ``javascript``).
        split: Split of the baseline (``dev`` or ``test``).

    Returns:
        The reference of the parquet file.
    """
    return ArtifactRef.of(
        "attacked_baseline",
        f"attacked_baseline/{attack_id}/{params_hash}/{model_id}/{level}_{language}_{split}.parquet",
    )


def control_subject(attack_id: str, params_hash: str) -> str:
    """Returns the detection subject of the attacked baseline (``neg_attacked/<attack>/<hash>``)."""
    return f"neg_attacked/{attack_id}/{params_hash}"


def control_detection_ref(
    method: str,
    model_id: str,
    cfg_hash: str,
    attack_id: str,
    params_hash: str,
    level: str,
    language: str,
    split: str,
) -> ArtifactRef:
    """Returns the reference of the scores of the attacked baseline with one method.

    The file sits next to the subjects of the stage ``detect``.

    Args:
        method: Name of the method that detects (for example ``multimark``).
        model_id: Identifier of the generator model.
        cfg_hash: ``config_hash`` of the frozen configuration of the method.
        attack_id: ID of the attack in the catalog (for example ``T2.2``).
        params_hash: ``attack_params_hash`` of the point of the grid.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
        split: Split of the cell (``dev`` or ``test``).

    Returns:
        The reference of the parquet file.
    """
    return ArtifactRef.of(
        "detection_control",
        f"detection/{method}/{model_id}/{cfg_hash}/{control_subject(attack_id, params_hash)}/"
        f"{level}_{language}_{split}.parquet",
    )


def control_metrics_ref(
    method: str,
    model_id: str,
    cfg_hash: str,
    level: str,
    language: str,
    split: str,
    threshold_levels: list[str],
    attack: tuple[str, str],
) -> ArtifactRef:
    """Returns the reference of the negative-control metrics of a cell with an attack.

    Args:
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        model_id: Identifier of the generator model.
        cfg_hash: ``config_hash`` of the frozen configuration of the method.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
        split: Split of the cell (``dev`` or ``test``).
        threshold_levels: Levels of the thresholds used; they give the folder ``metrics_<levels>``.
        attack: ID of the attack and ``attack_params_hash``.

    Returns:
        The reference of the parquet file.
    """
    tag = levels_tag(threshold_levels)
    folder = "metrics" + (f"_{tag}" if tag else "")
    return ArtifactRef.of(
        "metrics_control",
        f"{folder}/attack_control/{attack[0]}/{attack[1]}/{method}/{model_id}/{cfg_hash}/"
        f"{level}_{language}_{split}.parquet",
    )


def _attack_key(cell: Cell) -> tuple[str, str]:
    """Returns ID and parameter hash of the attack of a cell.

    Raises:
        ConfigError: If the cell has no attack or no parameter hash.
    """
    if not (cell.attack_id and cell.attack_params_hash):
        raise ConfigError(f"the attack control needs attack_id and its params hash: {cell.key()}")
    return cell.attack_id, cell.attack_params_hash


@STAGES.register("attack_baseline")
class AttackBaselineStage(AttackStage):
    """The attack on the baseline without watermark of a model (negative control, D34)."""

    name: ClassVar[str] = "attack_baseline"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"attacked_baseline"})
    cell_axes: ClassVar[tuple[str, ...]] = ("model_id", "level", "language", "split", "attack_id")
    attack_points: ClassVar[str] = "negative_control"

    @staticmethod
    def _cell(cell: Cell) -> tuple[str, str, str, str, str, str]:
        """Returns model, level, language, split, attack ID and parameter hash of a cell.

        Raises:
            ConfigError: If one of them is missing.
        """
        attack_id, params_hash = _attack_key(cell)
        if not (cell.model_id and cell.level and cell.language and cell.split):
            raise ConfigError(f"attack_baseline needs model, level, language, split: {cell.key()}")
        return cell.model_id, cell.level, cell.language, cell.split, attack_id, params_hash

    def config_hash(self, cell: Cell) -> str:
        """Returns an empty hash: there is no method, the baseline has no configuration."""
        return ""

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns problems and baseline of the cell, plus the pools that the attack uses."""
        model_id, level, language, split, _, _ = self._cell(cell)
        refs = [problems_ref(level, language), baseline_ref(model_id, level, language, split)]
        if self.attack(cell).needs_pools:
            refs.append(attack_pool_ref(language))
        if self.attack(cell).needs_function_pool:
            refs.append(function_pool_ref(language))
        return refs

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the attacked baseline of the cell."""
        model_id, level, language, split, attack_id, params_hash = self._cell(cell)
        return [attacked_baseline_ref(attack_id, params_hash, model_id, level, language, split)]

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Attacks the baseline of the cell and writes it with its manifest."""
        model_id, level, language, split, _, _ = self._cell(cell)
        parents = baseline_ref(model_id, level, language, split)
        self.attack_and_write(ctx, cell, parents, self.outputs(cell)[0], None)


@STAGES.register("detect_attack_control")
class DetectAttackControlStage(DetectStage):
    """Detection of the attacked baseline with the (frozen) configuration of the method."""

    name: ClassVar[str] = "detect_attack_control"
    output_kinds: ClassVar[frozenset[str]] = frozenset({"detection_control"})
    sweep_roles: ClassVar[tuple[str, ...]] = ()
    attack_points: ClassVar[str] = "negative_control"

    @classmethod
    def normalize_cell(cls, cell: Cell) -> Cell | None:
        """Keeps only the cells with an attack."""
        return cell if cell.attack_id else None

    def cell_subjects(self, cell: Cell) -> tuple[str, ...]:
        """Returns the only subject of the cell: the attacked baseline."""
        return (control_subject(*_attack_key(cell)),)

    def _sample_refs(self, cell: Cell) -> dict[str, list[ArtifactRef]]:
        """Returns the attacked baseline of the cell under its subject."""
        _, model_id, level, language, split = self._require(cell)
        attack_id, params_hash = _attack_key(cell)
        ref = attacked_baseline_ref(attack_id, params_hash, model_id, level, language, split)
        return {control_subject(attack_id, params_hash): [ref]}

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the scores of the attacked baseline for the method of the cell."""
        method, model_id, level, language, split = self._require(cell)
        attack_id, params_hash = _attack_key(cell)
        return [
            control_detection_ref(
                method,
                model_id,
                self.config_hash(cell),
                attack_id,
                params_hash,
                level,
                language,
                split,
            )  # fmt: skip
        ]


@STAGES.register("metrics_attack_control")
class MetricsAttackControlStage(MetricsStage):
    """False positives on the attacked baseline and AUROC between attacked marked and baseline
    samples.
    """

    name: ClassVar[str] = "metrics_attack_control"
    output_kinds: ClassVar[frozenset[str]] = frozenset({"metrics_control"})
    attack_points: ClassVar[str] = "negative_control"

    @classmethod
    def normalize_cell(cls, cell: Cell) -> Cell | None:
        """Keeps only the cells with an attack."""
        return cell if cell.attack_id else None

    def _refs(self, cell: Cell) -> dict[str, ArtifactRef]:
        """Returns the inputs of the cell by role.

        The roles are the threshold, the detections of the attacked marked samples, of the attacked
        baseline and of the original baseline (``neg_llm``); for PromptMark also the marked samples,
        whose manifest holds the correctness loop (D27, ``_correctness_loop``).
        """
        method, model_id, level, language, split = self._require(cell)
        attack_id, params_hash = _attack_key(cell)
        cfg_hash = self.config_hash(cell)

        def det(subject: str) -> ArtifactRef:
            """Returns the detection reference of one subject of the cell."""
            return detection_ref(method, model_id, cfg_hash, subject, level, language, split)

        refs = {
            "threshold": threshold_ref(method, model_id, language, cfg_hash, self.levels()),
            "attacked_det": det(attacked_subject(attack_id, params_hash)),
            "control_det": control_detection_ref(
                method, model_id, cfg_hash, attack_id, params_hash, level, language, split
            ),
            "neg_llm": det("neg_llm"),
        }
        if method == "promptmark":
            refs["watermarked"] = watermarked_ref(
                method, model_id, cfg_hash, level, language, split
            )
        return refs

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the negative-control metrics of the cell."""
        method, model_id, level, language, split = self._require(cell)
        return [
            control_metrics_ref(
                method,
                model_id,
                self.config_hash(cell),
                level,
                language,
                split,
                self.levels(),
                _attack_key(cell),
            )  # fmt: skip
        ]

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Computes TPR, the two false positive rates and ``auroc_rewritten`` and writes them."""
        cfg = self._cfg()
        method, model_id, level, language, split = self._require(cell)
        cfg_hash = self.config_hash(cell)
        refs = self._refs(cell)
        thresholds = ctx.store.read_model(refs["threshold"], ThresholdSet)
        self._check_test(ctx, cell, refs["threshold"], thresholds)
        tau = thresholds.threshold
        adapter = self.adapter(method)
        n_boot = cfg.detection.n_bootstrap
        info: dict[str, Any] = {
            "method": method, "model_id": model_id, "level": level, "language": language,
            "split": split, "config_hash": cfg_hash, **_attack_info(cell),
        }  # fmt: skip
        rows: list[MetricValue] = []

        def add(name: str, value: float, ci: tuple[float, float], how: str, n: int) -> None:
            """Appends a metric of the cell to the rows to write; NaN bounds become ``None``."""
            rows.append(
                MetricValue(
                    name=name,
                    value=float(value),
                    ci_low=None if math.isnan(ci[0]) else ci[0],
                    ci_high=None if math.isnan(ci[1]) else ci[1],
                    ci_method=how,
                    n=n,
                    cell=dict(info),
                )  # fmt: skip
            )

        attacked = primary_view(ctx.store.read_table(refs["attacked_det"]), adapter)
        attacked = attacked[attacked["status"] != "NOT_APPLICABLE"]
        table = attacked.assign(hit=_detected(attacked, tau).astype(float))
        seed = bootstrap_seed(cfg.global_seed, "tpr_at_fpr", cell.key())
        add("tpr_at_fpr", float(table["hit"].mean()), ratio_interval(table, "hit", seed, n_boot),
            "cluster_bootstrap", len(table))  # fmt: skip
        for name, key in (("fpr_llm_rewritten", "control_det"), ("fpr_llm_original", "neg_llm")):
            negatives = primary_view(ctx.store.read_table(refs[key]), adapter)
            k = int(_detected(negatives, tau).sum())
            add(name, k / len(negatives), clopper_pearson(k, len(negatives)), "clopper_pearson",
                len(negatives))  # fmt: skip
        control = primary_view(ctx.store.read_table(refs["control_det"]), adapter)
        pos = attacked.assign(score=_scores(attacked, with_embed=True))
        neg = _scores(control)
        seed = bootstrap_seed(cfg.global_seed, "auroc_rewritten", cell.key())
        add(
            "auroc_rewritten",
            auroc(pos["score"].to_numpy(dtype=float), neg),
            auroc_interval(pos, neg, seed, n_boot),
            "cluster_bootstrap+negative_resampling",
            len(pos) + len(neg),
        )
        self._write(ctx, cell, rows, cfg_hash, thresholds, not_applicable=False)


__all__ = [
    "AttackBaselineStage",
    "DetectAttackControlStage",
    "MetricsAttackControlStage",
    "attacked_baseline_ref",
    "control_detection_ref",
    "control_metrics_ref",
    "control_subject",
]
