"""Stage ``metrics``: detectability and functional preservation with CIs (SPEC §13.3, §13.5, §13.6).

One cell = (method, model, level, language, split) with the default configuration of the method.
Output ``metrics/<method>/<model>/<cfg>/<L>_<lang>_<split>.parquet``, one row per ``MetricValue``
(invariant I7: every metric has its interval).

- ``tpr_at_fpr``: positives detected with the frozen threshold (I2: a ``FAILED`` embedding = not
  detected), per-problem bootstrap;
- ``fpr_human``: human negatives of the split above the threshold, Clopper-Pearson (on dev it is a
  diagnostic: they are the same negatives as the calibration);
- ``fpr_llm``: baseline without watermark above the threshold, Clopper-Pearson; for MCGMark on the
  twin baseline, with ``fpr_llm_baseline`` on the normal baseline as a secondary comparison
  (decision of the user of 9 October 2026);
- ``auroc``: positives against human negatives (``FAILED`` = minimum score), per-problem bootstrap
  on the positives and resampling of the negatives;
- ``pass_at_1``, ``pass_at_1_baseline``, ``delta_pass_at_1_pp`` (baseline − marked, paired by
  problem); for MCGMark the reference is the twin (TODO 10) and ``delta_pass_at_1_pp_baseline`` uses
  the normal baseline; for ACW the baseline from which the samples derive;
- ``conditional_preservation`` (post-hoc methods, ``CodeEmbedder``: ACW, ``mcss``, ``multimark``;
  ADR-017 §4): P(correct after | correct before), Wilson;
- capacity (multi-bit methods: MCGMark, ``mcss``, ``multimark``): ``message_accuracy``,
  ``bit_accuracy``, ``embedding_success_rate`` with the message length of the adapter
  (``Detector.message_bits``) and ``message_accuracy_detected`` on the detected positives only
  (ADR-017 §2);
- ``wrong_attribution_rate_<name>`` for every secondary score ``<name>`` with the chosen message in
  ``extra["best_<name>"]`` (decoy registry of ``mcss`` and ``multimark``): fraction of the positives
  detected with that score whose chosen message is not the expected one, Wilson; for the methods
  without ``best_<name>`` it is not emitted (ADR-017 §3).

**Level 3** (ADR-016): Pass@1, ΔPass@1 and conditional preservation on ClassEval only (91 classes,
D41, a row of ``docs/deviations.md``); for CodeSearchNet and The Stack ``tree_sitter_valid`` (main),
``syntax_check`` (``py_compile``, ``node --check``) or ``compile_info`` (``javac``, ``g++``,
information only), with baseline and difference; TPR, FPR and AUROC also per dataset
(``<metric>|<dataset>``) and, in the manifest, the datasets with ``contamination_risk`` (invariant
I6).

**Cells with an attack** (milestone M10, ADR-012; ``Cell.attack_id``): same frozen threshold as the
cell without an attack; output ``<folder>/attacked/<attack>/<params_hash>/<method>/...``. Metrics:
``tpr_at_fpr`` and ``auroc`` on the attacked samples (with the secondary scores), ``pass_at_1`` of
the attacked samples, ``delta_pass_at_1_pp`` (reference − attacked, as for the marked samples: the
twin for MCGMark), ``delta_pass_at_1_pp_vs_marked`` (marked not attacked − attacked),
``changed_fraction`` (changed samples, Wilson) and ``codebleu_distance`` (1 − mean CodeBLEU,
per-problem bootstrap): the intensity of the attack next to its effect. For the multi-bit methods
also the capacity on the attacked samples and ``wrong_attribution_rate_<name>`` (ADR-017 §3).

**Provisional thresholds** (decision of the user of 9 October 2026): on the test split the stage
refuses to use them, unless ``detection.allow_provisional_test`` (smoke tests only).

Attributes:
    logger: Logger of the module.
    TESTED_L3: L3 datasets with tests (Pass@1); the others have no tests and a contamination risk
        (I6, ADR-016).
    CONTAMINATED_L3: L3 datasets without tests and with a contamination risk, listed in the
        manifest.
    TREE_SITTER_ERROR: Start of the ``stderr_tail`` of the tree-sitter check of the ``syntax``
        executor.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.data.loaders.classeval import load_pass1_excluded
from bench.domain.enums import P8_METHODS
from bench.domain.errors import ConfigError
from bench.domain.models import MetricValue, ThresholdSet
from bench.hpo.freeze import data_sha256, load_freeze
from bench.hpo.grid import resolve
from bench.methods.base import CodeEmbedder, Detector
from bench.metrics.calibration import MIN_SCORE, detected
from bench.metrics.stats import auroc, auroc_interval, clopper_pearson, ratio_interval, wilson
from bench.metrics.uncertainty import ClusterBootstrap, bootstrap_seed, pass_at_1
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.pipeline.stages.calibrate import (
    json_threshold,
    levels_tag,
    primary_view,
    threshold_ref,
    with_secondary,
)
from bench.pipeline.stages.detect import detection_ref
from bench.pipeline.stages.execute import execution_ref
from bench.pipeline.stages.watermark import make_adapter, twin_config_hash, watermarked_ref
from bench.registry import STAGES
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)


def metrics_ref(
    method: str,
    model_id: str,
    cfg_hash: str,
    level: str,
    language: str,
    split: str,
    threshold_levels: Sequence[str] = ("L1",),
    attack: tuple[str, str] | None = None,
) -> ArtifactRef:
    """Returns the reference of the metrics of a cell.

    The thresholds are those calibrated on ``threshold_levels``.

    The folder is ``metrics_L1L2/`` for the final thresholds and ``metrics/`` for the provisional L1
    ones; with ``attack`` = (attack, params_hash) the subfolder
    ``attacked/<attack>/<params_hash>/``.

    Args:
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        model_id: Identifier of the generator model.
        cfg_hash: ``config_hash`` of the configuration of the method.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
        split: Split of the cell (``dev`` or ``test``).
        threshold_levels: Levels on which the thresholds were calibrated.
        attack: ID of the attack and ``attack_params_hash``, or ``None`` without an attack.

    Returns:
        The reference of the parquet file.
    """
    tag = levels_tag(threshold_levels)
    folder = "metrics" + (f"_{tag}" if tag else "")
    if attack is not None:
        folder += f"/attacked/{attack[0]}/{attack[1]}"
    return ArtifactRef.of(
        "metrics", f"{folder}/{method}/{model_id}/{cfg_hash}/{level}_{language}_{split}.parquet"
    )


def _scores(table: pd.DataFrame, with_embed: bool = False) -> np.ndarray[Any, Any]:
    """Returns the scores, with ``MIN_SCORE`` for failed detections or embeddings.

    Failed embeddings count only for the positives (``with_embed``).
    """
    score = pd.to_numeric(table["score"], errors="coerce")
    bad = (table["status"] != "OK") | score.isna()
    if with_embed:
        bad = bad | (table["embed_status"] == "FAILED")
    return np.where(bad, MIN_SCORE, score).astype(float)


def _detected(table: pd.DataFrame, threshold: float) -> pd.Series:
    """Returns, for every row, whether the code is detected with the threshold.

    I2: a ``FAILED`` embedding is not detected.
    """
    return pd.Series(
        [
            detected(
                None if pd.isna(s) else float(s),
                str(st),
                None if pd.isna(e) else str(e),
                threshold,
            )
            for s, st, e in zip(
                pd.to_numeric(table["score"], errors="coerce"),
                table["status"],
                table.get("embed_status", pd.Series([None] * len(table))),
                strict=True,
            )
        ],
        index=table.index,
    )


def _attack_info(cell: Cell) -> dict[str, str]:
    """Returns the attack keys of the cell for the metric rows (empty without an attack)."""
    if not cell.attack_id:
        return {}
    return {"attack_id": cell.attack_id, "attack_params_hash": str(cell.attack_params_hash)}


TESTED_L3 = frozenset({"classeval"})
CONTAMINATED_L3 = frozenset({"codesearchnet", "thestack_cpp"})
TREE_SITTER_ERROR = "tree-sitter: ERROR node"


def _ts_valid(table: pd.DataFrame) -> pd.DataFrame:
    """Returns the executions with ``status`` = ``PASSED`` if the code is valid for tree-sitter.

    Valid means neither a failed extraction nor a ``SYNTAX_ERROR`` from the tree-sitter check of the
    ``syntax`` executor.
    """
    invalid = [
        status == "EXTRACTION_FAILED" or str(tail or "").startswith(TREE_SITTER_ERROR)
        for status, tail in zip(table["status"], table["stderr_tail"], strict=True)
    ]
    return table.assign(status=["FAILED" if bad else "PASSED" for bad in invalid])


def _compiled(table: pd.DataFrame) -> pd.DataFrame:
    """Returns the executions as they are: ``PASSED`` = also passes the check of the compiler."""
    return table


@STAGES.register("metrics")
class MetricsStage(Stage):
    """Metrics of a cell on the given split.

    Attributes:
        config: Validated configuration, if given.
        sweep_roles: HPO sweep (``hpo.grid``): metrics for every candidate of the grid, only when
            requested explicitly, also on the attacked development cells; the default point stays
            the default cell (ADR-017 §5, §6).
    """

    name: ClassVar[str] = "metrics"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"metrics"})
    cell_axes: ClassVar[tuple[str, ...]] = (
        "method",
        "model_id",
        "level",
        "language",
        "split",
        "attack_id",
    )
    sweep_roles: ClassVar[tuple[str, ...]] = ("candidate",)
    sweep_default_unhashed: ClassVar[bool] = True

    @classmethod
    def sweep_cell(cls, cell: Cell) -> bool:
        """Tells whether a cell expands in the sweep: only the development cells do.

        This holds with or without an attack.

        The test split uses only the frozen configuration (ADR-013; ADR-017 §5, §6). Exception: the
        methods of phase P8 of ``PIPELINE_metodo.md`` (the specification of the MultiMark library;
        ADR-020 §7) have several frozen configurations and on the test split they are planned with
        ``hpo.grid``, as in watermark, execute and detect; ``_check_test`` refuses the hashes that
        are not frozen and the thresholds different from the frozen ones.
        """
        return cell.split != "test" or cell.method in P8_METHODS

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        """Initializes the stage with an empty adapter cache.

        Args:
            config: Validated configuration; required by ``run``.
        """
        self.config = config
        self._adapters: dict[str, Any] = {}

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
            raise ConfigError("metrics needs the experiment configuration")
        return self.config

    def pass1_excluded(self) -> dict[str, str]:
        """Returns the problems excluded from Pass@1 and ΔPass@1, ``problem_key`` → reason.

        They are the ClassEval classes that cannot pass in the sandbox or depend on chance (D41).
        """
        spec = self._cfg().datasets.get("classeval")
        if spec is None or "pass1_excluded" not in spec.files:
            return {}
        return load_pass1_excluded(spec.file("pass1_excluded"))

    def _read_exec(self, ctx: StageContext, ref: ArtifactRef) -> pd.DataFrame:
        """Returns the executions without the problems excluded from Pass@1 (D41).

        The other measures do not change.
        """
        table = ctx.store.read_table(ref)
        excluded = self.pass1_excluded()
        if not excluded or table.empty:
            return table
        return table[~table["problem_key"].isin(excluded)].reset_index(drop=True)

    def adapter(self, method: str) -> Any:
        """Returns the adapter of a method, created once per stage."""
        if method not in self._adapters:
            self._adapters[method] = make_adapter(self._cfg(), method)
        return self._adapters[method]

    def config_hash(self, cell: Cell | str) -> str:
        """Returns the configuration hash of the cell (with a method name: the default one)."""
        cell = Cell(method=cell) if isinstance(cell, str) else cell
        return resolve(self._cfg(), self.adapter(str(cell.method)), cell.config_hash)[1]

    @staticmethod
    def _require(cell: Cell) -> tuple[str, str, str, str, str]:
        """Returns method, model, level, language and split of the cell.

        Raises:
            ConfigError: If one of them is missing.
        """
        if not (cell.method and cell.model_id and cell.level and cell.language and cell.split):
            raise ConfigError(
                f"metrics needs method, model_id, level, language, split: {cell.key()}"
            )
        return cell.method, cell.model_id, cell.level, cell.language, cell.split

    def _twin(self, method: str) -> bool:
        """Tells whether the method has a twin baseline."""
        return bool(getattr(self.adapter(method), "twin_baseline", False))

    def _refs(self, cell: Cell) -> dict[str, ArtifactRef]:
        """Returns the inputs of the cell by role.

        The twin execution uses the twin hash, shared by the configurations (D32).
        """
        method, model_id, level, language, split = self._require(cell)
        cfg_hash = self.config_hash(cell)

        def det(subject: str) -> ArtifactRef:
            """Returns the detection reference of one subject of the cell."""
            return detection_ref(method, model_id, cfg_hash, subject, level, language, split)

        def exe(source: str, with_method: bool) -> ArtifactRef:
            """Returns the execution reference of one source of the cell."""
            c = Cell(
                source=source,
                method=method if with_method else None,
                model_id=model_id,
                level=level,
                language=language,
                split=split,
            )
            if not with_method:
                return execution_ref(c, None)
            if source == "baseline_twin":  # twin shared by the configurations (D32)
                return execution_ref(
                    c, twin_config_hash(self._cfg(), self.adapter(method), cfg_hash)
                )
            return execution_ref(c, cfg_hash)

        if cell.attack_id:
            from bench.pipeline.stages.attack import attacked_ref, attacked_subject

            attack_id, params_hash = cell.attack_id, str(cell.attack_params_hash)
            attacked_cell = replace(cell, source="attacked")  # execution of the attacked samples
            refs = {
                "threshold": threshold_ref(method, model_id, language, cfg_hash, self.levels()),
                "attacked_det": det(attacked_subject(attack_id, params_hash)),
                "neg_human": det("neg_human"),
                "attacked": attacked_ref(
                    attack_id, params_hash, method, model_id, cfg_hash, level, language, split
                ),
                "exec_attacked": execution_ref(attacked_cell, cfg_hash),
                "watermarked": watermarked_ref(method, model_id, cfg_hash, level, language, split),
                "exec_marked": exe("llm_watermarked", True),
                "exec_baseline": exe("llm_baseline", False),
            }
            if self._twin(method):
                refs["exec_twin"] = exe("baseline_twin", True)
            return refs
        refs = {
            "threshold": threshold_ref(method, model_id, language, cfg_hash, self.levels()),
            "positives": det("positives"),
            "neg_human": det("neg_human"),
            "neg_llm": det("neg_llm"),
            "watermarked": watermarked_ref(method, model_id, cfg_hash, level, language, split),
            "exec_marked": exe("llm_watermarked", True),
            "exec_baseline": exe("llm_baseline", False),
        }
        if self._twin(method):
            refs["neg_llm_twin"] = det("neg_llm_twin")
            refs["exec_twin"] = exe("baseline_twin", True)
        return refs

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns all the inputs of the cell."""
        return list(self._refs(cell).values())

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the metrics of the cell."""
        method, model_id, level, language, split = self._require(cell)
        cfg_hash = self.config_hash(cell)
        attack = (cell.attack_id, str(cell.attack_params_hash)) if cell.attack_id else None
        return [
            metrics_ref(method, model_id, cfg_hash, level, language, split, self.levels(), attack)
        ]

    def levels(self) -> list[str]:
        """Returns the levels of the thresholds.

        ``detection.threshold_levels`` if set (on the L1 test split the final L1+L2 thresholds,
        ADR-013), otherwise those of the configuration (as ``calibrate``).
        """
        cfg = self._cfg()
        levels = cfg.detection.threshold_levels or cfg.levels
        return sorted(str(level) for level in levels)

    def _check_test(
        self, ctx: StageContext, cell: Cell, threshold: ArtifactRef, thresholds: ThresholdSet
    ) -> None:
        """On the test split, checks that the thresholds are final and frozen (ADR-013).

        For registries with several configurations (post-hoc, P6) the frozen cell is that of the
        configuration; for the other methods the only cell of (model, language), as before.

        Args:
            ctx: Context of the cell.
            cell: Cell of the metrics; its key gives the bootstrap seeds.
            threshold: Threshold file of the cell.
            thresholds: Thresholds read from ``threshold``.

        Raises:
            ConfigError: If the thresholds are provisional, the method or configuration is not
                frozen, or the threshold file differs from the frozen one.
        """
        if cell.split != "test" or self._cfg().detection.allow_provisional_test:
            return
        if thresholds.provisional:
            raise ConfigError(
                f"{cell.key()}: thresholds are provisional (levels {thresholds.levels}); "
                "no test metrics until they are recalibrated on L1+L2 (Milestone 9)"
            )
        method, model_id, language = str(cell.method), str(cell.model_id), str(cell.language)
        record = load_freeze(ctx.store, method)
        cfg_hash = self.config_hash(cell)
        many = record is not None and len(record.cells_for(model_id, language)) > 1
        frozen = (
            record.cell(model_id, language, cfg_hash if many else None)
            if record is not None
            else None
        )
        if frozen is None and many:
            raise ConfigError(f"{cell.key()}: config {cfg_hash} is not among the frozen ones")
        if frozen is None:
            raise ConfigError(f"{cell.key()}: {method} is not frozen (ADR-013): no test metrics")
        if frozen.config_hash != cfg_hash:
            raise ConfigError(
                f"{cell.key()}: config {cfg_hash} is not the frozen one ({frozen.config_hash})"
            )
        if data_sha256(ctx.store, threshold) != frozen.threshold_sha256:
            raise ConfigError(
                f"{cell.key()}: threshold {threshold.path} differs from the frozen one "
                "(recalibrated after the freeze?)"
            )

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Computes the metrics of the cell and writes them.

        The main score of the method is used, as in the calibration (for STONE ``z_nonsyntax``,
        D16).
        """
        cfg = self._cfg()
        method, model_id, level, language, split = self._require(cell)
        cfg_hash = self.config_hash(cell)
        refs = self._refs(cell)
        thresholds = ctx.store.read_model(refs["threshold"], ThresholdSet)
        self._check_test(ctx, cell, refs["threshold"], thresholds)
        tau = thresholds.threshold
        cell_info = {
            "method": method,
            "model_id": model_id,
            "level": level,
            "language": language,
            "split": split,
            "config_hash": cfg_hash,
            **_attack_info(cell),
        }
        rows: list[MetricValue] = []
        n_boot = cfg.detection.n_bootstrap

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
                    cell=dict(cell_info),
                )
            )

        def boot(name: str) -> ClusterBootstrap:
            """Returns the cluster bootstrap of a metric of the cell."""
            return ClusterBootstrap(
                bootstrap_seed(cfg.global_seed, name, cell.key()), n_resamples=n_boot
            )

        adapter = self.adapter(method)
        if cell.attack_id:
            self._attacked_metrics(ctx, cell, refs, add, boot, tau, thresholds)
            self._write(ctx, cell, rows, cfg_hash, thresholds, not_applicable=False)
            return
        positives = primary_view(ctx.store.read_table(refs["positives"]), adapter)
        applicable = positives[positives["status"] != "NOT_APPLICABLE"]
        if applicable.empty:
            self._write(ctx, cell, rows, cfg_hash, thresholds, not_applicable=True)
            return
        neg_human = primary_view(ctx.store.read_table(refs["neg_human"]), adapter)

        # --- detectability
        hits = _detected(applicable, tau)
        table = applicable.assign(hit=hits.astype(float))
        add(
            "tpr_at_fpr",
            float(table["hit"].mean()),
            ratio_interval(
                table, "hit", bootstrap_seed(cfg.global_seed, "tpr_at_fpr", cell.key()), n_boot
            ),
            "cluster_bootstrap",
            len(table),
        )
        for name, ref_key in self._fpr_subjects(method):
            negatives = primary_view(ctx.store.read_table(refs[ref_key]), adapter)
            k = int(_detected(negatives, tau).sum())
            add(
                name,
                k / len(negatives),
                clopper_pearson(k, len(negatives)),
                "clopper_pearson",
                len(negatives),
            )
        pos_scores = applicable.assign(score=_scores(applicable, with_embed=True))
        neg_scores = _scores(neg_human)
        add(
            "auroc",
            auroc(pos_scores["score"].to_numpy(dtype=float), neg_scores),
            auroc_interval(
                pos_scores, neg_scores, bootstrap_seed(cfg.global_seed, "auroc", cell.key()), n_boot
            ),
            "cluster_bootstrap+negative_resampling",
            len(pos_scores) + len(neg_scores),
        )

        # --- secondary scores (variants of the paper): own threshold, same positives and negatives
        self._secondary_metrics(cell, add, applicable, neg_human, thresholds)
        self._wrong_attribution(
            cell, add, applicable, ctx.store.read_table(refs["watermarked"]), thresholds
        )

        if level == "L3":  # TPR, FPR and AUROC also per dataset, with the I6 flag (ADR-016)
            self._per_dataset(cell, add, applicable, neg_human, tau)

        # --- functional preservation
        marked_exec = self._read_exec(ctx, refs["exec_marked"])
        reference = "exec_twin" if self._twin(method) else "exec_baseline"
        if level == "L3":
            marked_exec = self._l3_functional(ctx, cell, refs, add, boot, marked_exec, reference)
        self._pass_metrics(add, boot, marked_exec, self._l3_exec(ctx, refs[reference], level), "")
        if self._twin(method):
            self._pass_metrics(
                add, boot, marked_exec, self._l3_exec(ctx, refs["exec_baseline"], level),
                "_baseline", only_delta=True,
            )  # fmt: skip
        if self._post_hoc(method):  # ADR-017 §4 (before: method == "acw")
            self._conditional_preservation(
                add, ctx.store.read_table(refs["watermarked"]), marked_exec,
                self._l3_exec(ctx, refs["exec_baseline"], level),
            )  # fmt: skip
        if self._multibit(method):
            self._capacity(add, boot, applicable, self._message_bits(method), tau)
        self._write(ctx, cell, rows, cfg_hash, thresholds, not_applicable=False)

    def _l3_exec(self, ctx: StageContext, ref: ArtifactRef, level: str) -> pd.DataFrame:
        """Returns the executions for Pass@1.

        In L3 only ClassEval (CodeSearchNet and The Stack have no tests, I6), without the 3 classes
        of D41; at the other levels as ``_read_exec``.
        """
        table = self._read_exec(ctx, ref)
        if level != "L3":
            return table
        return table[table["dataset"].isin(TESTED_L3)].reset_index(drop=True)

    def _l3_functional(
        self,
        ctx: StageContext,
        cell: Cell,
        refs: dict[str, ArtifactRef],
        add: Callable[..., None],
        boot: Callable[[str], ClusterBootstrap],
        marked_exec: pd.DataFrame,
        reference: str,
    ) -> pd.DataFrame:
        """Adds the code validity metrics of CodeSearchNet and The Stack.

        Decisions of the user of 29 and 30 October 2026: ``tree_sitter_valid`` (main, all the
        languages), ``syntax_check`` (``py_compile``/``node --check``, a reliable additional check)
        or ``compile_info`` (``javac``/``g++ -fsyntax-only``, information only), each with baseline
        and difference.

        Args:
            ctx: Context of the cell.
            cell: Cell of the metrics; its key gives the bootstrap seeds.
            refs: Inputs of the cell by role.
            add: Function that appends a metric row.
            boot: Function that returns the bootstrap of a metric.
            marked_exec: Executions of the marked samples.
            reference: Role of the reference executions (``exec_twin`` or ``exec_baseline``).

        Returns:
            The ClassEval executions, the only ones that enter Pass@1.
        """
        language = str(cell.language)
        untested_marked = marked_exec[~marked_exec["dataset"].isin(TESTED_L3)]
        untested_ref = self._read_exec(ctx, refs[reference])
        untested_ref = untested_ref[~untested_ref["dataset"].isin(TESTED_L3)]
        if not untested_marked.empty:
            reliable = language in ("python", "javascript")
            compile_name = "syntax_check" if reliable else "compile_info"
            for measure, view in (("tree_sitter_valid", _ts_valid), (compile_name, _compiled)):
                self._pass_metrics(
                    add, boot, view(untested_marked), view(untested_ref), "", measure=measure
                )
        return marked_exec[marked_exec["dataset"].isin(TESTED_L3)].reset_index(drop=True)

    def _per_dataset(
        self,
        cell: Cell,
        add: Callable[..., None],
        positives: pd.DataFrame,
        neg_human: pd.DataFrame,
        tau: float,
    ) -> None:
        """Adds ``tpr_at_fpr|<dataset>``, ``fpr_human|<dataset>`` and ``auroc|<dataset>``.

        I6: the report marks the datasets with ``contamination_risk``.

        Args:
            cell: Cell of the metrics; its key gives the bootstrap seeds.
            add: Function that appends a metric row.
            positives: Positives whose detection is not ``NOT_APPLICABLE``.
            neg_human: Detection of the human negatives of the split.
            tau: Threshold of the cell.
        """
        cfg = self._cfg()
        n_boot = cfg.detection.n_bootstrap
        for dataset in sorted(set(positives["dataset"])):
            pos = positives[positives["dataset"] == dataset]
            neg = neg_human[neg_human["dataset"] == dataset]
            table = pos.assign(hit=_detected(pos, tau).astype(float))
            name = f"tpr_at_fpr|{dataset}"
            seed = bootstrap_seed(cfg.global_seed, name, cell.key())
            add(name, float(table["hit"].mean()), ratio_interval(table, "hit", seed, n_boot),
                "cluster_bootstrap", len(table))  # fmt: skip
            if neg.empty:
                continue
            k = int(_detected(neg, tau).sum())
            add(f"fpr_human|{dataset}", k / len(neg), clopper_pearson(k, len(neg)),
                "clopper_pearson", len(neg))  # fmt: skip
            scores = pos.assign(score=_scores(pos, with_embed=True))
            neg_scores = _scores(neg)
            name = f"auroc|{dataset}"
            seed = bootstrap_seed(cfg.global_seed, name, cell.key())
            add(name, auroc(scores["score"].to_numpy(dtype=float), neg_scores),
                auroc_interval(scores, neg_scores, seed, n_boot),
                "cluster_bootstrap+negative_resampling", len(scores) + len(neg_scores))  # fmt: skip

    def _secondary_metrics(
        self,
        cell: Cell,
        add: Callable[..., None],
        positives: pd.DataFrame,
        neg_human: pd.DataFrame,
        thresholds: ThresholdSet,
    ) -> None:
        """Adds TPR and AUROC of the secondary scores, each with its own threshold.

        The secondary scores are the variants of the paper.

        Args:
            cell: Cell of the metrics; its key gives the bootstrap seeds.
            add: Function that appends a metric row.
            positives: Positives (marked or attacked samples).
            neg_human: Detection of the human negatives of the split.
            thresholds: Thresholds of the cell, with the secondary ones.

        Raises:
            ConfigError: If a secondary score has no threshold.
        """
        cfg = self._cfg()
        adapter = self.adapter(str(cell.method))
        n_boot = cfg.detection.n_bootstrap
        for name in adapter.secondary_scores:
            sec = thresholds.secondary.get(name)
            if sec is None:
                raise ConfigError(f"{cell.key()}: no threshold for the secondary score {name}")
            sec_pos = with_secondary(positives, adapter, name)
            sec_table = sec_pos.assign(hit=_detected(sec_pos, sec["threshold"]).astype(float))
            add(
                f"tpr_at_fpr_{name}",
                float(sec_table["hit"].mean()),
                ratio_interval(
                    sec_table,
                    "hit",
                    bootstrap_seed(cfg.global_seed, f"tpr_at_fpr_{name}", cell.key()),
                    n_boot,
                ),
                "cluster_bootstrap",
                len(sec_table),
            )
            sec_scores = sec_pos.assign(score=_scores(sec_pos, with_embed=True))
            sec_neg = _scores(with_secondary(neg_human, adapter, name))
            add(
                f"auroc_{name}",
                auroc(sec_scores["score"].to_numpy(dtype=float), sec_neg),
                auroc_interval(
                    sec_scores,
                    sec_neg,
                    bootstrap_seed(cfg.global_seed, f"auroc_{name}", cell.key()),
                    n_boot,
                ),
                "cluster_bootstrap+negative_resampling",
                len(sec_scores) + len(sec_neg),
            )

    def _attacked_metrics(
        self,
        ctx: StageContext,
        cell: Cell,
        refs: dict[str, ArtifactRef],
        add: Callable[..., None],
        boot: Callable[[str], ClusterBootstrap],
        tau: float,
        thresholds: ThresholdSet,
    ) -> None:
        """Adds the metrics of a cell with an attack (ADR-012): effect and intensity of the attack.

        Args:
            ctx: Context of the cell.
            cell: Cell with ``attack_id`` and ``attack_params_hash``.
            refs: Inputs of the cell by role.
            add: Function that appends a metric row.
            boot: Function that returns the bootstrap of a metric.
            tau: Threshold of the cell.
            thresholds: Thresholds of the cell, with the secondary ones.
        """
        cfg = self._cfg()
        method = str(cell.method)
        adapter = self.adapter(method)
        n_boot = cfg.detection.n_bootstrap
        attacked = primary_view(ctx.store.read_table(refs["attacked_det"]), adapter)
        attacked = attacked[attacked["status"] != "NOT_APPLICABLE"]
        neg_human = primary_view(ctx.store.read_table(refs["neg_human"]), adapter)
        table = attacked.assign(hit=_detected(attacked, tau).astype(float))
        add(
            "tpr_at_fpr",
            float(table["hit"].mean()),
            ratio_interval(
                table, "hit", bootstrap_seed(cfg.global_seed, "tpr_at_fpr", cell.key()), n_boot
            ),
            "cluster_bootstrap",
            len(table),
        )
        pos_scores = attacked.assign(score=_scores(attacked, with_embed=True))
        neg_scores = _scores(neg_human)
        add(
            "auroc",
            auroc(pos_scores["score"].to_numpy(dtype=float), neg_scores),
            auroc_interval(
                pos_scores, neg_scores, bootstrap_seed(cfg.global_seed, "auroc", cell.key()), n_boot
            ),
            "cluster_bootstrap+negative_resampling",
            len(pos_scores) + len(neg_scores),
        )
        self._secondary_metrics(cell, add, attacked, neg_human, thresholds)
        # --- capacity under attack and wrong attributions (ADR-017 §3)
        samples = ctx.store.read_table(refs["attacked"])
        if self._multibit(method):
            self._capacity(add, boot, attacked, self._message_bits(method), tau)
        self._wrong_attribution(cell, add, attacked, samples, thresholds)
        # --- functional preservation
        attacked_exec = self._read_exec(ctx, refs["exec_attacked"])
        reference = "exec_twin" if self._twin(method) else "exec_baseline"
        self._pass_metrics(add, boot, attacked_exec, self._read_exec(ctx, refs[reference]), "")
        self._pass_metrics(
            add, boot, attacked_exec, self._read_exec(ctx, refs["exec_marked"]), "_vs_marked",
            only_delta=True,
        )  # fmt: skip
        # --- intensity of the attack
        samples = samples[samples["attack_status"] != "NOT_APPLICABLE"]
        changed = int((samples["attack_status"] == "APPLIED").sum())
        add("changed_fraction", changed / len(samples) if len(samples) else math.nan,
            wilson(changed, len(samples)), "wilson", len(samples))  # fmt: skip
        tool_errors = int((samples["attack_status"] == "TOOL_ERROR").sum())
        add("tool_error_fraction", tool_errors / len(samples) if len(samples) else math.nan,
            wilson(tool_errors, len(samples)), "wilson", len(samples))  # fmt: skip
        per_problem = (
            samples["codebleu_distance"].astype(float).groupby(samples["problem_key"]).mean()
        ).to_numpy(dtype=float)
        add(
            "codebleu_distance",
            float(samples["codebleu_distance"].astype(float).mean()) if len(samples) else math.nan,
            boot("codebleu_distance").mean_interval(per_problem),
            "cluster_bootstrap",
            len(samples),
        )

    def _wrong_attribution(
        self,
        cell: Cell,
        add: Callable[..., None],
        positives: pd.DataFrame,
        samples: pd.DataFrame,
        thresholds: ThresholdSet,
    ) -> None:
        """Adds ``wrong_attribution_rate_<name>`` (ADR-017 §3).

        For every secondary score with the chosen message in ``extra["best_<name>"]``: fraction of
        the positives detected with that score (secondary threshold of the cell) whose chosen
        message differs from the expected message of the sample (``expected_message`` of
        ``samples``, by ``sample_id``); Wilson.

        It is not emitted for the scores without ``best_<name>`` in any row (existing methods) nor
        when no positive is detected (I7).

        Args:
            cell: Cell of the metrics; its key gives the bootstrap seeds.
            add: Function that appends a metric row.
            positives: Positives (marked or attacked samples) with their detection.
            samples: Samples with ``expected_message``.
            thresholds: Thresholds of the cell, with the secondary ones.

        Raises:
            ConfigError: If a secondary score with ``best_<name>`` has no threshold.
        """
        adapter = self.adapter(str(cell.method))
        expected = dict(zip(samples["sample_id"], samples["expected_message"], strict=True))
        extras = [
            json.loads(raw) if isinstance(raw, str) and raw else {}
            for raw in positives["extra_json"]
        ]
        for name in adapter.secondary_scores:
            key = f"best_{name}"
            if not any(key in extra for extra in extras):
                continue
            sec = thresholds.secondary.get(name)
            if sec is None:
                raise ConfigError(f"{cell.key()}: no threshold for the secondary score {name}")
            hit = _detected(with_secondary(positives, adapter, name), sec["threshold"])
            wrong = [
                extra.get(key) != expected.get(sid)
                for sid, extra, h in zip(positives["sample_id"], extras, hit, strict=True)
                if h
            ]
            if wrong:
                k, n = int(sum(wrong)), len(wrong)
                add(f"wrong_attribution_rate_{name}", k / n, wilson(k, n), "wilson", n)

    def _post_hoc(self, method: str) -> bool:
        """Tells whether the method marks the code of the baseline (``CodeEmbedder``).

        These methods get the conditional preservation (ADR-017 §4).
        """
        return isinstance(self.adapter(method), CodeEmbedder)

    def _multibit(self, method: str) -> bool:
        """Tells whether the method has a message (it overrides ``Detector.message_for``).

        These methods get the capacity metrics (SPEC §13.5).
        """
        return type(self.adapter(method)).message_for is not Detector.message_for

    def _message_bits(self, method: str) -> int:
        """Returns the message length of a multi-bit method (``Detector.message_bits``, ADR-017 §2).

        Raises:
            ConfigError: If a method with a message does not declare its length.
        """
        bits = self.adapter(method).message_bits
        if not isinstance(bits, int) or bits <= 0:
            raise ConfigError(f"{method}: multi-bit method without message_bits")
        return bits

    def _fpr_subjects(self, method: str) -> list[tuple[str, str]]:
        """Returns the FPR metrics of the method with the role of their negatives."""
        subjects = [("fpr_human", "neg_human")]
        if self._twin(method):
            subjects += [("fpr_llm", "neg_llm_twin"), ("fpr_llm_baseline", "neg_llm")]
        else:
            subjects.append(("fpr_llm", "neg_llm"))
        return subjects

    @staticmethod
    def _pass_metrics(
        add: Callable[..., None],
        boot: Callable[[str], ClusterBootstrap],
        marked: pd.DataFrame,
        baseline: pd.DataFrame,
        suffix: str,
        only_delta: bool = False,
        measure: str = "pass_at_1",
    ) -> None:
        """Adds ``<measure>``, ``<measure>_baseline`` and ``delta_<measure>_pp<suffix>``.

        The difference is reference − marked, paired by problem (same problems, in the order of
        ``problem_key``); ``measure`` = fraction of ``PASSED`` samples.

        Args:
            add: Function that appends a metric row.
            boot: Function that returns the bootstrap of a metric.
            marked: Executions of the marked (or attacked) samples.
            baseline: Executions of the reference.
            suffix: Suffix of the difference name.
            only_delta: Whether to add only the difference.
            measure: Name of the measure (``pass_at_1`` or an L3 validity measure).
        """
        p_marked, per_marked = pass_at_1(marked)
        p_base, per_base = pass_at_1(baseline)
        if not only_delta:
            add(
                measure,
                p_marked,
                boot(measure).mean_interval(per_marked),
                "cluster_bootstrap",
                len(per_marked),
            )
            add(
                f"{measure}_baseline",
                p_base,
                boot(f"{measure}_baseline").mean_interval(per_base),
                "cluster_bootstrap",
                len(per_base),
            )
        # Difference paired by problem (same problems, in the order of problem_key).
        m = (marked["status"] == "PASSED").astype(float).groupby(marked["problem_key"]).mean()
        b = (baseline["status"] == "PASSED").astype(float).groupby(baseline["problem_key"]).mean()
        common = m.index.intersection(b.index)
        diff = (b[common].to_numpy(dtype=float) - m[common].to_numpy(dtype=float)) * 100.0
        name = f"delta_{measure}_pp{suffix}"
        add(
            name,
            float(diff.mean()) if diff.size else math.nan,
            boot(name).mean_interval(diff),
            "cluster_bootstrap",
            int(diff.size),
        )

    @staticmethod
    def _conditional_preservation(
        add: Callable[..., None],
        watermarked: pd.DataFrame,
        marked_exec: pd.DataFrame,
        baseline_exec: pd.DataFrame,
    ) -> None:
        """Adds P(correct after | correct before) of a post-hoc method (Wilson).

        Only the baseline samples that pass their tests count.

        Args:
            add: Function that appends a metric row.
            watermarked: Marked samples, with ``parent_id``.
            marked_exec: Executions of the marked samples.
            baseline_exec: Executions of the baseline samples, by ``sample_id``.
        """
        parent_of = dict(zip(watermarked["sample_id"], watermarked["parent_id"], strict=True))
        passed_before = set(baseline_exec.loc[baseline_exec["status"] == "PASSED", "sample_id"])
        pairs = [
            status == "PASSED"
            for sid, status in zip(marked_exec["sample_id"], marked_exec["status"], strict=True)
            if parent_of.get(sid) in passed_before
        ]
        k, n = int(sum(pairs)), len(pairs)
        add("conditional_preservation", k / n if n else math.nan, wilson(k, n), "wilson", n)

    @staticmethod
    def _capacity(
        add: Callable[..., None],
        boot: Callable[[str], ClusterBootstrap],
        positives: pd.DataFrame,
        message_bits: int,
        tau: float,
    ) -> None:
        """Adds the capacity of the multi-bit methods (SPEC §13.5, ADR-017 §2).

        Correct bits of the positives out of ``message_bits`` (failed detection = 0 bits);
        ``message_accuracy_detected`` = fraction of the positives **detected** with the threshold of
        the cell that have all the bits right (Wilson, ``n`` = detected). Without detected positives
        the metric is not defined and the row is not emitted (I7: a value with a CI).

        Args:
            add: Function that appends a metric row.
            boot: Function that returns the bootstrap of a metric.
            positives: Positives with ``bits_correct``.
            message_bits: Message length of the method.
            tau: Threshold of the cell.
        """
        bits = pd.to_numeric(positives["bits_correct"], errors="coerce").fillna(0)
        bits = bits.where(positives["status"] == "OK", 0)
        n = len(positives)
        full = int((bits == message_bits).sum())
        add("message_accuracy", full / n, wilson(full, n), "wilson", n)
        table = positives.assign(bit_frac=bits / message_bits)
        add(
            "bit_accuracy",
            float(table["bit_frac"].mean()),
            ratio_interval(
                table, "bit_frac", boot("bit_accuracy").seed, boot("bit_accuracy").n_resamples
            ),
            "cluster_bootstrap",
            n,
        )
        ok = int((positives["embed_status"] == "OK").sum())
        add("embedding_success_rate", ok / n, wilson(ok, n), "wilson", n)
        hit = _detected(positives, tau).to_numpy(dtype=bool)
        n_hit = int(hit.sum())
        if n_hit:
            k = int((bits.to_numpy() == message_bits)[hit].sum())
            add("message_accuracy_detected", k / n_hit, wilson(k, n_hit), "wilson", n_hit)

    def _correctness_loop(self, ctx: StageContext, cell: Cell) -> bool | None:
        """Returns whether the correctness loop was on for the marked samples of the cell.

        The value comes from the manifest (``native_hparams``).

        ``None`` for methods other than PromptMark.
        """
        if str(cell.method) != "promptmark":
            return None
        manifest = ctx.store.read_manifest(self._refs(cell)["watermarked"])
        native = ((manifest.extra if manifest else None) or {}).get("native_hparams") or {}
        return bool(native.get("correctness_loop", True))

    def _write(
        self,
        ctx: StageContext,
        cell: Cell,
        rows: list[MetricValue],
        cfg_hash: str,
        thresholds: ThresholdSet,
        not_applicable: bool,
    ) -> None:
        """Writes the metric rows of the cell with the manifest.

        The manifest records the threshold, the correctness loop of PromptMark (D27; ``None`` for
        the other methods), the problems of the cell excluded from Pass@1 and ΔPass@1 with the
        reason (D41) and the datasets of the cell without tests and with a contamination risk (I6,
        ADR-016); the expected rows are one per computed metric.

        Args:
            ctx: Context of the cell.
            cell: Cell of the metrics; its key gives the bootstrap seeds.
            rows: Metrics computed.
            cfg_hash: ``config_hash`` of the configuration.
            thresholds: Thresholds read for the cell (value, levels, provisional flag).
            not_applicable: Whether the method does not apply to the language of the cell.
        """
        records = [r.model_dump(mode="json") for r in rows]
        df = pd.DataFrame(records, columns=list(MetricValue.model_fields))
        df["cell"] = df["cell"].map(lambda c: ";".join(f"{k}={v}" for k, v in sorted(c.items())))
        ref = self.outputs(cell)[0]
        extra = {
            "threshold": json_threshold(thresholds.threshold),
            "achieved_fpr_dev": thresholds.achieved_fpr_dev,
            "provisional_thresholds": thresholds.provisional,
            "threshold_levels": thresholds.levels,
            "underpowered": thresholds.underpowered,
            "correctness_loop": self._correctness_loop(ctx, cell),
            "not_applicable": not_applicable,
            "pass1_excluded": self.pass1_excluded()
            if (cell.level, cell.language) == ("L3", "python")
            else {},
            "contamination_risk": sorted(CONTAMINATED_L3) if cell.level == "L3" else [],
            "metrics": {r.name: r.value for r in rows},
        }
        manifest = ctx.make_manifest(
            ref,
            inputs=self.inputs(cell),
            n_rows_in=None,
            n_rows_out=len(df),
            n_rows_expected=len(rows),
            config_hash=cfg_hash,
            extra=extra,
        )
        ctx.store.write_table(ref, df, manifest)
        logger.info("%s: %s", cell.key(), {r.name: round(r.value, 4) for r in rows})
