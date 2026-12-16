"""Stage ``metrics_acw_format``: ACW net of the formatting rules (M12, ADR-015 §7).

Decision of the user of 29 October 2026, **secondary** measures for ACW only (the primary one
stays that of ``metrics`` and ``metrics_imperceptibility``):

- **detection without rules 44 and 45** (autopep8 E30x for the blank lines, spaces → tabs): the
  score is the fraction of the k1 rules other than 44 and 45 left unchanged, from the per-rule
  outcome already saved (``rule_unchanged`` in ``DetectionRecord.extra``); no new detection.
  The threshold is recalibrated on the human development negatives as for the other secondary
  measures (same parts as the ``calibrate`` stage with L1+L2, same calibrator); TPR and AUROC
  on the clean test and after T1.1, next to the official ones (recomputed with the frozen
  threshold, which must match the one recomputed on the same negatives);
- **classifiers on the normalized code** (stages ``adversarial_*_fmtfree``): out-of-fold AUROC
  and mean over the folds, as in ``metrics_imperceptibility``.

Metric names: ``<metric>_<official|format_free>|<clean|T1.1>`` for the detection,
``adversarial_<variant>_fmtfree_auroc_*`` for the classifiers. Output under
``imperceptibility/acw_format/``.

Attributes:
    logger: Logger of the module.
    FORMAT_RULES: Formatting rules of ACW (``one_rule_format.py``).
    FORMAT_ATTACK: Formatting attack.
    DEV_PARTS: Development parts of the negatives, as in ``CalibrateStage._parts``.
    View: Function from a detection table to a table with the score in ``score``.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from typing import Any, ClassVar

import pandas as pd

from bench.attacks.base import grid_attacks
from bench.domain.enums import Language
from bench.domain.errors import ConfigError
from bench.domain.models import MetricValue, ThresholdSet
from bench.metrics.calibration import ThresholdCalibrator
from bench.metrics.stats import auroc, auroc_interval, clopper_pearson, ratio_interval
from bench.metrics.uncertainty import bootstrap_seed
from bench.pipeline.stage import Cell, StageContext
from bench.pipeline.stages.attack import attacked_subject
from bench.pipeline.stages.calibrate import negative_scores, primary_view, threshold_ref
from bench.pipeline.stages.detect import detection_ref
from bench.pipeline.stages.imperceptibility import (
    FORMAT_FREE,
    FORMAT_FREE_METHODS,
    VARIANTS,
    adversarial_metrics,
    adversarial_ref,
    references,
)
from bench.pipeline.stages.metrics import MetricsStage, _detected, _scores
from bench.pipeline.stages.prepare_data import native_ref
from bench.registry import STAGES
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)

FORMAT_RULES = frozenset({"44", "45"})
FORMAT_ATTACK = "T1.1"
DEV_PARTS = ("L1_native", "L2_native", "integration_L1L2")
View = Callable[[pd.DataFrame], pd.DataFrame]


def format_free_score(extra: dict[str, Any]) -> float | None:
    """Returns the fraction of the k1 rules other than 44 and 45 left unchanged.

    Args:
        extra: ``extra`` of a detection record.

    Returns:
        The fraction, or ``None`` without rules.
    """
    kept = [bool(v) for r, v in (extra.get("rule_unchanged") or {}).items()
            if str(r) not in FORMAT_RULES]  # fmt: skip
    return sum(kept) / len(kept) if kept else None


def format_free_view(table: pd.DataFrame) -> pd.DataFrame:
    """Returns the detection table with the score without formatting rules in ``score``.

    Without a value the detection counts as failed (as in ``with_secondary``).

    Args:
        table: Detection table.

    Returns:
        A copy of the table with ``score`` and ``status`` replaced.
    """
    values = [
        format_free_score(json.loads(raw) if isinstance(raw, str) and raw else {})
        if status == "OK"
        else None
        for raw, status in zip(table["extra_json"], table["status"], strict=True)
    ]
    out = table.copy()
    out["score"] = [math.nan if v is None else v for v in values]
    out["status"] = [
        s if v is not None else ("FAILED" if s == "OK" else s)
        for s, v in zip(table["status"], values, strict=True)
    ]
    return out


def k1_rules(table: pd.DataFrame) -> set[str]:
    """Returns the rules of the k1 subset, from the per-rule outcomes of the detections."""
    rules: set[str] = set()
    for raw in table["extra_json"]:
        extra = json.loads(raw) if isinstance(raw, str) and raw else {}
        rules |= {str(r) for r in (extra.get("rule_unchanged") or {})}
    return rules


def acw_format_ref(
    method: str, model_id: str, cfg_hash: str, level: str, language: str, split: str
) -> ArtifactRef:
    """Returns the reference of the ACW metrics net of formatting of a cell."""
    return ArtifactRef.of(
        "acw_format_metrics",
        f"imperceptibility/acw_format/{method}/{model_id}/{cfg_hash}/{level}_{language}_{split}"
        ".parquet",
    )


@STAGES.register("metrics_acw_format")
class AcwFormatMetricsStage(MetricsStage):
    """Detection without formatting rules and classifiers on the normalized code."""

    name: ClassVar[str] = "metrics_acw_format"
    output_kinds: ClassVar[frozenset[str]] = frozenset({"acw_format_metrics"})

    @classmethod
    def normalize_cell(cls, cell: Cell) -> Cell | None:
        """Keeps only the cells without attack of the methods with format-free measures."""
        if cell.method not in FORMAT_FREE_METHODS or cell.attack_id:
            return None
        return cell

    @staticmethod
    def _format_attack(language: str) -> str:
        """Returns the parameter hash of the single grid point of T1.1 for a language.

        Args:
            language: Language.

        Returns:
            The hash.

        Raises:
            ConfigError: If the grid does not have exactly one point.
        """
        hashes = list(grid_attacks(FORMAT_ATTACK, language=language))
        if len(hashes) != 1:
            raise ConfigError(f"{FORMAT_ATTACK}: expected one grid point, got {len(hashes)}")
        return hashes[0]

    def _refs(self, cell: Cell) -> dict[str, ArtifactRef]:
        """Returns the inputs of a cell by role.

        Args:
            cell: Cell.

        Returns:
            Threshold, detections, natives and classifier outputs.

        Raises:
            ConfigError: If the threshold levels do not include L2.
        """
        method, model_id, level, language, split = self._require(cell)
        cfg_hash = self.config_hash(cell)
        if "L2" not in self.levels():
            raise ConfigError(f"{self.name} needs detection.threshold_levels=[L1,L2]")

        def det(subject: str, lvl: str = level, part: str = split) -> ArtifactRef:
            """Returns the detection table of a subject of the cell."""
            return detection_ref(method, model_id, cfg_hash, subject, lvl, language, part)

        refs = {
            "threshold": threshold_ref(method, model_id, language, cfg_hash, self.levels()),
            "positives": det("positives"),
            "neg_human": det("neg_human"),
            "attacked_det": det(attacked_subject(FORMAT_ATTACK, self._format_attack(language))),
            "dev_L1_native": det("neg_human", "L1", "dev"),
            "dev_L2_native": det("neg_human", "L2", "dev"),
            "dev_integration_L1L2": det("neg_integration", "L2", "dev"),
            "natives": native_ref(Language(language)),
        }
        for variant in VARIANTS:
            for reference in references(method):
                refs[f"adv_{variant}_{reference}"] = adversarial_ref(
                    variant + FORMAT_FREE, method, model_id, cfg_hash, reference, level,
                    language, split,
                )  # fmt: skip
        return refs

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the metrics table of the cell."""
        method, model_id, level, language, split = self._require(cell)
        return [acw_format_ref(method, model_id, self.config_hash(cell), level, language, split)]

    def _dev_negatives(self, ctx: StageContext, refs: dict[str, ArtifactRef]) -> pd.DataFrame:
        """Returns the L1+L2 development negatives by part, as ``CalibrateStage._negatives``.

        The ``neg_human`` of L1 dev are natives plus L1 integration: only the natives are kept.

        Args:
            ctx: Stage context.
            refs: Inputs by role.

        Returns:
            The negatives with a ``part`` column.
        """
        natives = set(ctx.store.read_table(refs["natives"])["sample_id"])
        frames = []
        for part in DEV_PARTS:
            table = ctx.store.read_table(refs[f"dev_{part}"])
            if part == "L1_native":
                table = table[table["sample_id"].isin(natives)]
            frames.append(table.assign(part=part))
        return pd.concat(frames, ignore_index=True)

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Computes the format-free measures of a cell and writes them.

        Thresholds: the frozen official one (also recomputed, as a check) and the one without
        formatting, fitted on the development negatives.
        """
        cfg = self._cfg()
        method, model_id, level, language, split = self._require(cell)
        cfg_hash = self.config_hash(cell)
        refs = self._refs(cell)
        thresholds = ctx.store.read_model(refs["threshold"], ThresholdSet)
        self._check_test(ctx, cell, refs["threshold"], thresholds)
        adapter = self.adapter(method)
        n_boot = cfg.detection.n_bootstrap
        info = {"method": method, "model_id": model_id, "level": level, "language": language,
                "split": split, "config_hash": cfg_hash}  # fmt: skip
        rows: list[MetricValue] = []

        def add(name: str, value: float, ci: tuple[float, float], how: str, n: int) -> None:
            """Appends a metric with its interval (``NaN`` bounds become ``None``)."""
            rows.append(MetricValue(
                name=name, value=float(value),
                ci_low=None if math.isnan(ci[0]) else ci[0],
                ci_high=None if math.isnan(ci[1]) else ci[1],
                ci_method=how, n=int(n), cell=dict(info),
            ))  # fmt: skip

        def seed(name: str) -> int:
            """Returns the bootstrap seed of a metric of the cell."""
            return bootstrap_seed(cfg.global_seed, name, cell.key())

        dev = self._dev_negatives(ctx, refs)
        calibrator = ThresholdCalibrator(
            target_fpr=cfg.detection.target_fpr, min_negatives=cfg.detection.min_negatives
        )
        recomputed = calibrator.fit(negative_scores(primary_view(dev, adapter)))
        fitted = calibrator.fit(negative_scores(format_free_view(dev)))
        nan = (math.nan, math.nan)
        add("threshold_official", thresholds.threshold, nan, "frozen", 1)
        add("threshold_official_recomputed", recomputed.threshold, nan, "dev_negatives",
            recomputed.n_negatives)  # fmt: skip
        add("threshold_format_free", fitted.threshold, nan, "dev_negatives", fitted.n_negatives)
        add("achieved_fpr_dev_format_free", fitted.achieved_fpr, nan, "dev_negatives",
            fitted.n_negatives)  # fmt: skip
        if recomputed.threshold != thresholds.threshold:
            logger.warning("%s: recomputed official threshold %s differs from the frozen %s",
                           cell.key(), recomputed.threshold, thresholds.threshold)  # fmt: skip

        positives = ctx.store.read_table(refs["positives"])
        rules = k1_rules(positives)
        add("n_rules_k1", len(rules), nan, "count", len(rules))
        add("n_format_rules_in_k1", len(rules & FORMAT_RULES), nan, "count", len(rules))

        views: dict[str, tuple[View, float]] = {
            "official": (lambda t: primary_view(t, adapter), thresholds.threshold),
            "format_free": (format_free_view, fitted.threshold),
        }
        self._detection(ctx, refs, views, add, seed, n_boot)
        self._classifiers(ctx, refs, method, add, seed, n_boot)
        self._write(ctx, cell, rows, cfg_hash, thresholds, not_applicable=False)

    @staticmethod
    def _detection(
        ctx: StageContext, refs: dict[str, ArtifactRef], views: dict[str, tuple[View, float]],
        add: Callable[..., None], seed: Callable[[str], int], n_boot: int,
    ) -> None:  # fmt: skip
        """Adds FPR, TPR and AUROC for each score with its threshold.

        FPR on the human test negatives, TPR and AUROC on the clean test and after T1.1, for
        each score (official and without formatting).

        Args:
            ctx: Stage context.
            refs: Inputs by role.
            views: Score view and threshold by variant.
            add: Function that appends a metric.
            seed: Bootstrap seed of a metric.
            n_boot: Bootstrap resamples.
        """
        neg_test = ctx.store.read_table(refs["neg_human"])
        for variant, (view, tau) in views.items():
            negatives = view(neg_test)
            k = int(_detected(negatives, tau).sum())
            add(f"fpr_human_test_{variant}", k / len(negatives),
                clopper_pearson(k, len(negatives)), "clopper_pearson", len(negatives))  # fmt: skip
        for scope, key in (("clean", "positives"), (FORMAT_ATTACK, "attacked_det")):
            table = ctx.store.read_table(refs[key])
            table = table[table["status"] != "NOT_APPLICABLE"]
            for variant, (view, tau) in views.items():
                pos = view(table)
                hits = pos.assign(hit=_detected(pos, tau).astype(float))
                name = f"tpr_at_fpr_{variant}|{scope}"
                add(name, float(hits["hit"].mean()),
                    ratio_interval(hits, "hit", seed(name), n_boot), "cluster_bootstrap",
                    len(hits))  # fmt: skip
                pos_scores = pos.assign(score=_scores(pos, with_embed=True))
                neg_scores = _scores(view(neg_test))
                name = f"auroc_{variant}|{scope}"
                add(name, auroc(pos_scores["score"].to_numpy(dtype=float), neg_scores),
                    auroc_interval(pos_scores, neg_scores, seed(name), n_boot),
                    "cluster_bootstrap+negative_resampling",
                    len(pos_scores) + len(neg_scores))  # fmt: skip

    @staticmethod
    def _classifiers(
        ctx: StageContext, refs: dict[str, ArtifactRef], method: str, add: Callable[..., None],
        seed: Callable[[str], int], n_boot: int,
    ) -> None:  # fmt: skip
        """Adds the AUROC of the classifiers on the normalized code.

        Args:
            ctx: Stage context.
            refs: Inputs by role.
            method: Method.
            add: Function that appends a metric.
            seed: Bootstrap seed of a metric.
            n_boot: Bootstrap resamples.
        """
        for variant in VARIANTS:
            for i, reference in enumerate(references(method)):
                suffix = "" if i == 0 else f"_{reference}"
                ref = refs[f"adv_{variant}_{reference}"]
                manifest = ctx.store.read_manifest(ref)
                fold_auc = list((manifest.extra or {}).get("fold_auroc", [])) if manifest else []
                name = f"adversarial_{variant}{FORMAT_FREE}"

                def add_suffixed(metric: str, *args: Any, sfx: str = suffix) -> None:
                    """Adds a metric with the suffix of the reference."""
                    add(f"{metric}{sfx}", *args)

                adversarial_metrics(add_suffixed, ctx.store.read_table(ref), fold_auc, name,
                                    seed(f"{name}{suffix}"), n_boot)  # fmt: skip


__all__ = [
    "FORMAT_RULES",
    "AcwFormatMetricsStage",
    "acw_format_ref",
    "format_free_score",
    "format_free_view",
    "k1_rules",
]
