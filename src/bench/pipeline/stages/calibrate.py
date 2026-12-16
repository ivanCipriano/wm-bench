"""Stage ``calibrate``: thresholds frozen on the human development negatives (SPEC §13.2, I3).

One cell = (method, model, language): one threshold per configuration, computed on the human
negatives of the **dev** split of the levels of the configuration (``levels``).

- **L1 only** (M7, M8): natives and integration of L1 (``neg_human`` of the L1 dev cells). The
  threshold is **provisional** (``provisional=True``, D24) and the ``metrics`` stage does not use
  it on the test. Output: ``thresholds/<method>/<model>/<lang>/<cfg>.json``.
- **L1+L2** (M9, final thresholds, ADR-011): development natives of L1 (the native rows of
  ``neg_human`` of the L1 dev cells: the scores of the L1 integration are not used), natives of
  L2 (``neg_human`` of the L2 dev cells) and combined L1+L2 integration (``neg_integration``,
  item 3 of the project TODO list, option 2). Output on a path of its own,
  ``thresholds/<method>/<model>/<lang>/L1L2/<cfg>.json``, so the provisional thresholds stay and
  are not skipped by mistake. The manifest reports the development FPR per part (L1 natives, L2
  natives, integration), as asked by the user on 13 October 2026.

Attributes:
    logger: Logger of the module.
    CALIBRATION_SPLIT: Split of the calibration negatives.
    FULL_LEVELS: Levels foreseen by the SPEC for the final thresholds.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, ClassVar

import pandas as pd

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.domain.enums import Language
from bench.domain.errors import ConfigError
from bench.domain.models import ThresholdSet
from bench.hpo.freeze import MAIN_KEY_ID, ensure_not_frozen
from bench.hpo.grid import resolve
from bench.metrics.calibration import MIN_SCORE, ThresholdCalibrator
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.pipeline.stages.detect import detection_ref
from bench.pipeline.stages.prepare_data import native_ref
from bench.pipeline.stages.watermark import make_adapter
from bench.registry import STAGES
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)

CALIBRATION_SPLIT = "dev"
FULL_LEVELS = frozenset({"L1", "L2"})


def levels_tag(levels: Sequence[str]) -> str | None:
    """Returns the tag of the calibration levels in the paths.

    Args:
        levels: Calibration levels.

    Returns:
        ``None`` for L1 only (paths of M7 and M8), otherwise the joined levels (``L1L2``).

    Raises:
        ConfigError: If there are no levels.
    """
    ordered = sorted({str(level) for level in levels})
    if not ordered:
        raise ConfigError("calibration needs at least one level")
    return None if ordered == ["L1"] else "".join(ordered)


def threshold_ref(
    method: str,
    model_id: str,
    language: str,
    cfg_hash: str,
    levels: Sequence[str] = ("L1",),
    key_id: str = MAIN_KEY_ID,
) -> ArtifactRef:
    """Returns the reference of the frozen threshold of (method, model, language, configuration).

    The threshold is calibrated on ``levels``; for a key other than k1 (T3.1) it is in the
    subfolder ``<key_id>/``.

    Args:
        method: Method.
        model_id: Model.
        language: Language.
        cfg_hash: Configuration hash.
        levels: Calibration levels.
        key_id: Key.

    Returns:
        The reference.
    """
    tag = levels_tag(levels)
    folder = f"thresholds/{method}/{model_id}/{language}" + (f"/{tag}" if tag else "")
    if key_id != MAIN_KEY_ID:
        return ArtifactRef.of(f"threshold_{key_id}", f"{folder}/{key_id}/{cfg_hash}.json")
    return ArtifactRef.of("threshold", f"{folder}/{cfg_hash}.json")


def json_threshold(value: float) -> float | str:
    """Returns a threshold for the manifests: ``"Infinity"`` instead of ``null`` if unreachable."""
    return value if math.isfinite(value) else "Infinity"


def primary_view(table: pd.DataFrame, adapter: Any) -> pd.DataFrame:
    """Returns the detection table with the primary score of the method in ``score``.

    If the method takes the primary score from ``extra`` (``primary_score``, e.g. STONE, D16), the
    native score moves into ``extra`` with the name ``native_score_name`` (secondary) and
    ``score`` becomes the primary one; without a value (NaN) the detection counts as failed. The
    status stays that of the detection: a missing score already counts as failed
    (``negative_scores``, ``detected``) and the native one stays usable as secondary. The saved
    detections do not change: the choice holds for calibration, metrics and HPO.

    Args:
        table: Detection table.
        adapter: Method adapter.

    Returns:
        The table, or a copy with ``score`` and ``extra_json`` replaced.
    """
    key = getattr(adapter, "primary_score", None)
    if key is None:
        return table
    native = pd.to_numeric(table["score"], errors="coerce")
    extras = []
    for raw, value in zip(table["extra_json"], native, strict=True):
        extra = json.loads(raw) if isinstance(raw, str) and raw else {}
        extra[adapter.native_score_name] = None if pd.isna(value) else float(value)
        extras.append(json.dumps(extra, sort_keys=True))
    out = table.copy()
    out["extra_json"] = extras
    values = [
        json.loads(raw).get(key) if status == "OK" else None
        for raw, status in zip(out["extra_json"], out["status"], strict=True)
    ]
    out["score"] = [math.nan if v is None else float(v) for v in values]
    return out


def with_secondary(table: pd.DataFrame, adapter: Any, name: str) -> pd.DataFrame:
    """Returns the detection table with the secondary score ``name`` in place of ``score``.

    Without a value the detection counts as failed (minimum score).

    Args:
        table: Detection table.
        adapter: Method adapter.
        name: Secondary score.

    Returns:
        A copy of the table with ``score`` and ``status`` replaced.
    """
    values = [
        adapter.secondary_score(name, json.loads(raw)) if status == "OK" else None
        for raw, status in zip(table["extra_json"], table["status"], strict=True)
    ]
    out = table.copy()
    out["score"] = [math.nan if v is None else v for v in values]
    out["status"] = [
        s if v is not None else ("FAILED" if s == "OK" else s)
        for s, v in zip(table["status"], values, strict=True)
    ]
    return out


def negative_scores(table: pd.DataFrame) -> list[float]:
    """Returns the scores of the negatives: ``MIN_SCORE`` for failed detections (SPEC §13.2)."""
    ok = table["status"] == "OK"
    scores = pd.to_numeric(table["score"], errors="coerce")
    return [
        float(s) if good and pd.notna(s) else MIN_SCORE for good, s in zip(ok, scores, strict=True)
    ]


def fpr_by_part(table: pd.DataFrame, scores: list[float], threshold: float) -> dict[str, Any]:
    """Counts negatives and FPR at the threshold for each value of ``part`` of the table.

    Args:
        table: Negatives with a ``part`` column.
        scores: Scores of the negatives, in order.
        threshold: Threshold.

    Returns:
        Negatives, false positives and FPR by part.
    """
    out: dict[str, Any] = {}
    parts = table["part"].tolist()
    for part in dict.fromkeys(parts):
        values = [s for s, p in zip(scores, parts, strict=True) if p == part]
        hits = sum(1 for s in values if s >= threshold)
        out[part] = {
            "n_negatives": len(values),
            "false_positives": hits,
            "fpr": round(hits / len(values), 6) if values else None,
        }
    return out


@STAGES.register("calibrate")
class CalibrateStage(Stage):
    """Threshold at the target FPR on the human development negatives.

    Attributes:
        key_id: Watermark key (k2: stage ``calibrate_k2``, T3.1).
        config: Validated configuration, if given.
    """

    name: ClassVar[str] = "calibrate"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"threshold"})
    cell_axes: ClassVar[tuple[str, ...]] = ("method", "model_id", "language")
    sweep_roles: ClassVar[tuple[str, ...]] = ("candidate",)
    key_id: ClassVar[str] = MAIN_KEY_ID

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        """Initializes the stage.

        Args:
            config: Validated configuration; required by ``run``.
        """
        self.config = config
        self._hashes: dict[str, str] = {}

    @classmethod
    def create(cls, config: ExperimentConfig) -> Stage:
        """Creates the stage with the configuration."""
        return cls(config)

    def _cfg(self) -> ExperimentConfig:
        """Returns the configuration.

        Raises:
            ConfigError: If the stage has no configuration.
        """
        if self.config is None:
            raise ConfigError("calibrate needs the experiment configuration")
        return self.config

    def config_hash(self, cell: Cell | str) -> str:
        """Returns the configuration hash of the cell (with a method name: the default one).

        Args:
            cell: Cell, or a method name.

        Returns:
            The hash, cached.
        """
        if isinstance(cell, str):
            cell = Cell(method=cell)
        key = f"{cell.method}:{cell.config_hash}"
        if key not in self._hashes:
            adapter = make_adapter(self._cfg(), str(cell.method))
            self._hashes[key] = resolve(self._cfg(), adapter, cell.config_hash)[1]
        return self._hashes[key]

    @staticmethod
    def _require(cell: Cell) -> tuple[str, str, str]:
        """Returns method, model and language of the cell.

        Raises:
            ConfigError: If one of them is missing.
        """
        if not (cell.method and cell.model_id and cell.language):
            raise ConfigError(f"calibrate needs method, model_id, language: {cell.key()}")
        return cell.method, cell.model_id, cell.language

    def levels(self) -> list[str]:
        """Returns the calibration levels of the configuration, sorted."""
        return sorted(str(level) for level in self._cfg().levels)

    def _parts(self, cell: Cell) -> dict[str, ArtifactRef]:
        """Returns the development negatives by part.

        The parts are ``L1`` (L1 only, provisional) or ``L1_native``, ``L2_native`` and
        ``integration_L1L2`` (calibration with L2).

        Args:
            cell: Cell.

        Returns:
            Detection tables by part.
        """
        method, model_id, language = self._require(cell)
        cfg_hash = self.config_hash(cell)
        levels = self.levels()

        def det(subject: str, level: str) -> ArtifactRef:
            """Returns the dev detection table of a subject at a level."""
            return detection_ref(
                method, model_id, cfg_hash, subject, level, language, CALIBRATION_SPLIT,
                self.key_id,
            )  # fmt: skip

        if "L2" not in levels:
            return {level: det("neg_human", level) for level in levels}
        parts = {f"{level}_native": det("neg_human", level) for level in levels}
        parts["integration_L1L2"] = det("neg_integration", "L2")
        return parts

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the negatives by part, plus the natives to keep only the L1 natives."""
        _, _, language = self._require(cell)
        refs = list(self._parts(cell).values())
        if "L1_native" in self._parts(cell):
            refs.append(native_ref(Language(language)))
        return refs

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the threshold of the cell."""
        method, model_id, language = self._require(cell)
        return [
            threshold_ref(
                method, model_id, language, self.config_hash(cell), self.levels(), self.key_id
            )
        ]

    def _negatives(self, ctx: StageContext, cell: Cell) -> pd.DataFrame:
        """Returns the table of the development negatives with the ``part`` column.

        The ``neg_human`` of L1 dev are natives plus L1 integration: only the natives are kept.

        Args:
            ctx: Stage context.
            cell: Cell.

        Returns:
            The negatives.
        """
        _, _, language = self._require(cell)
        frames = []
        for part, ref in self._parts(cell).items():
            table = ctx.store.read_table(ref)
            if part == "L1_native":
                natives = ctx.store.read_table(native_ref(Language(language)))
                table = table[table["sample_id"].isin(set(natives["sample_id"]))]
            frames.append(table.assign(part=part))
        return pd.concat(frames, ignore_index=True)

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Calibrates the primary and secondary thresholds and writes them with the manifest.

        The manifest records the development FPR at the threshold per part (L1 and L2, decision
        of 13 October); ``not_applicable`` when all the detections are ``NOT_APPLICABLE``
        (language not supported by the method: the threshold has no meaning); and
        ``frozen_override`` for the recalibration of a frozen method (ADR-013), a deviation to
        record.

        Args:
            cell: Cell.
            ctx: Stage context.
        """
        cfg = self._cfg()
        method, model_id, language = self._require(cell)
        override = ensure_not_frozen(
            ctx.store, method, self.name, cfg.hpo.allow_frozen_override, self.key_id
        )
        cfg_hash = self.config_hash(cell)
        adapter: Any = make_adapter(cfg, method)
        table = primary_view(self._negatives(ctx, cell), adapter)
        calibrator = ThresholdCalibrator(
            target_fpr=cfg.detection.target_fpr, min_negatives=cfg.detection.min_negatives
        )
        scores = negative_scores(table)
        result = calibrator.fit(scores)
        secondary: dict[str, dict[str, float]] = {}
        for name in adapter.secondary_scores:
            fitted = calibrator.fit(negative_scores(with_secondary(table, adapter, name)))
            secondary[name] = {
                "threshold": fitted.threshold,
                "achieved_fpr_dev": fitted.achieved_fpr,
            }
        levels = self.levels()
        provisional = not set(levels) >= FULL_LEVELS
        by_part = fpr_by_part(table, scores, result.threshold)
        thresholds = ThresholdSet(
            method=method,
            model_id=model_id,
            language=language,
            config_hash=cfg_hash,
            target_fpr=calibrator.target_fpr,
            threshold=result.threshold,
            achieved_fpr_dev=result.achieved_fpr,
            n_negatives=result.n_negatives,
            underpowered=result.underpowered,
            created_at=datetime.now(UTC),
            negatives_ref=";".join(str(ref.path) for ref in self.inputs(cell)),
            provisional=provisional,
            levels=levels,
            secondary=secondary,
        )
        ref = self.outputs(cell)[0]
        n_failed = sum(1 for s in scores if s == MIN_SCORE)
        extra: dict[str, Any] = {
            "threshold": json_threshold(result.threshold),
            "achieved_fpr_dev": result.achieved_fpr,
            "n_negatives": result.n_negatives,
            "n_failed_negatives": n_failed,
            "underpowered": result.underpowered,
            "provisional": provisional,
            "levels": levels,
            "fpr_dev_by_part": by_part,
            "unreachable": result.threshold == float("inf"),
            "secondary": {
                k: {**v, "threshold": json_threshold(v["threshold"])} for k, v in secondary.items()
            },
            "not_applicable": bool((table["status"] == "NOT_APPLICABLE").all()),
            "frozen_override": override,
        }
        ctx.store.write_model(
            ref,
            thresholds,
            ctx.make_manifest(
                ref,
                inputs=self.inputs(cell),
                n_rows_in=len(table),
                n_rows_out=1,
                n_rows_expected=1,
                config_hash=cfg_hash,
                extra=extra,
            ),
        )
        logger.info(
            "%s: threshold %s, achieved FPR %.4f on %d negatives (%d failed)%s%s",
            cell.key(),
            result.threshold,
            result.achieved_fpr,
            result.n_negatives,
            n_failed,
            ", UNDERPOWERED" if result.underpowered else "",
            ", provisional" if provisional else "",
        )
