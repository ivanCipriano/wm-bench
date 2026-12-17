"""Stage ``freeze``: freeze of the final configuration of a method (ADR-013, milestone M10).

One cell = one method; models and languages are those of the configuration (the languages not
supported by the method are recorded as ``not_applicable``). Before writing ``freeze/<method>.json``
it checks, for every (model, language):

- the final choice ``hpo/selected_L1L2/...`` with levels L1+L2 and not provisional;
- the L1+L2 threshold of the chosen configuration, not provisional;
- that the candidates of the choice (``hpo/candidates_L1L2/...``) are those of the current grid.

If a check fails the stage stops with the list of what is missing and writes nothing. The record is
idempotent: the pipeline skips it if it already exists (``force`` refuses it, ADR-013).

**Post-hoc methods of the registry** ``configs/freeze/posthoc.yaml`` (phase P6 of
``PIPELINE_metodo.md``, the specification of the MultiMark library, ``third_party/multimark``;
ADR-019): no ``tune``; for every (model, language) and every registered configuration (label → hash)
the stage checks that the hash recomputed from the hyperparameters matches the library of the
registry, that the L1+L2 threshold exists, is not provisional and is not ``underpowered``, and that
the thresholds of the aggregated detection exist (§5.10 of ``PIPELINE_metodo.md``). The record has
one labelled cell per configuration, the commit and the sha256 of the patches of the library, the
sha256 of the configuration files and of the aggregated thresholds (checked later on the test split
by :func:`bench.hpo.posthoc_freeze.check_frozen`).

**Methods of phase P8** (``multimark_m4`` … ``multimark_m24``, ADR-020): as the post-hoc methods of
the registry, without registry and without aggregated thresholds. The configurations are the labels
of the campaign (``P8_CAMPAIGN_LABELS``), with the hashes recomputed from the hyperparameters; for
each one the final L1+L2 threshold, not ``underpowered``. The copy of the library must be at the
commit of the submodule with the current patches of ``patches/multimark_p8``. The record has commit
and patches of the copy and the sha256 of the configuration files of the method (method, grid,
attacks): ``metrics`` uses it on the test split (``_check_test``); the P6 registry and its check do
not change.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, ClassVar

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError
from bench.domain.models import SelectedConfig, ThresholdSet
from bench.hpo.freeze import (
    FINAL_LEVELS,
    FreezeRecord,
    FrozenCell,
    data_sha256,
    file_sha256,
    freeze_ref,
    load_freeze,
)
from bench.hpo.grid import grid_path
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.pipeline.stages.calibrate import threshold_ref
from bench.pipeline.stages.tune import TuneStage, candidates_ref, selected_ref
from bench.pipeline.stages.watermark import make_adapter
from bench.registry import STAGES
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)


@STAGES.register("freeze")
class FreezeStage(Stage):
    """Freezes the final choice of a method before the test split.

    Attributes:
        config: Validated configuration, if given.
    """

    name: ClassVar[str] = "freeze"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"freeze"})
    cell_axes: ClassVar[tuple[str, ...]] = ("method",)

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
            raise ConfigError("freeze needs the experiment configuration")
        return self.config

    def adapter(self, method: str) -> Any:
        """Returns the adapter of a method, created once per stage."""
        if method not in self._adapters:
            self._adapters[method] = make_adapter(self._cfg(), method)
        return self._adapters[method]

    @staticmethod
    def _require(cell: Cell) -> str:
        """Returns the method of the cell.

        Raises:
            ConfigError: If the cell has no method.
        """
        if not cell.method:
            raise ConfigError(f"freeze needs method: {cell.key()}")
        return cell.method

    def _pairs(self) -> list[tuple[str, str]]:
        """Returns the (model, language) pairs of the configuration."""
        cfg = self._cfg()
        return [(m, str(lang)) for m in cfg.models for lang in cfg.languages]

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns no inputs required by the pipeline.

        The checks are in ``run``, so an impossible freeze lists **everything** that is missing
        instead of the first file.
        """
        self._require(cell)
        return []

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the freeze record of the method."""
        return [freeze_ref(self._require(cell))]

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Freezes the method of the cell after checking every (model, language).

        Registered post-hoc methods and P8 methods go to their own procedures; for the other methods
        the expected candidates are those of all the cells of ``tune``.

        Raises:
            ConfigError: If the method is already frozen, or a check fails (all the problems are
                listed).
        """
        cfg = self._cfg()
        method = self._require(cell)
        if load_freeze(ctx.store, method) is not None:
            raise ConfigError(f"{method} is already frozen: a new freeze is a deviation (ADR-013)")
        from bench.hpo.posthoc_freeze import is_registered

        if is_registered(method):
            self._run_posthoc(ctx, method)
            return
        from bench.domain.enums import P8_METHODS

        if method in P8_METHODS:
            self._run_p8(ctx, method)
            return
        adapter = self.adapter(method)
        tune = TuneStage(cfg)
        expected = sorted(h for h, _ in tune.candidates(method))
        problems: list[str] = []
        cells: list[FrozenCell] = []
        refs: list[ArtifactRef] = []
        for model_id, language in self._pairs():
            if not adapter.supports(language):
                cells.append(FrozenCell(model_id=model_id, language=language, not_applicable=True))
                continue
            local = sorted(h for h, _ in tune.candidates(method, model_id, language))
            frozen = self._cell(ctx, method, model_id, language, local, problems, refs)
            if frozen is not None:
                cells.append(frozen)
        if problems:
            raise ConfigError(
                f"{method} cannot be frozen:\n" + "\n".join(f"  - {p}" for p in problems)
            )
        record = FreezeRecord(
            method=method,
            frozen_at=datetime.now(UTC),
            levels=list(FINAL_LEVELS),
            grid_sha256=file_sha256(grid_path(method)),
            candidate_hashes=expected,
            cells=cells,
        )
        ref = freeze_ref(method)
        ctx.store.write_model(
            ref,
            record,
            ctx.make_manifest(
                ref,
                inputs=refs,
                n_rows_in=None,
                n_rows_out=len(cells),
                n_rows_expected=len(cells),
                extra={"levels": list(FINAL_LEVELS), "n_cells": len(cells)},
            ),
        )
        logger.info("%s frozen: %d cells", method, len(cells))

    def _run_posthoc(self, ctx: StageContext, method: str) -> None:
        """Freezes the registered configurations of a post-hoc method (P6).

        Raises:
            ConfigError: If a check fails (all the problems are listed).
        """
        from bench.hpo.grid import resolve
        from bench.hpo.posthoc_freeze import (
            aggregated_path,
            config_files_sha256,
            load_registry,
            patches_sha256,
        )

        cfg = self._cfg()
        registry = load_registry()
        labels = registry.labels(method)
        adapter = self.adapter(method)
        problems: list[str] = []
        commit = adapter.source_commit()
        if commit != registry.library_commit:
            problems.append(
                f"patched library at {commit}, the registry wants "
                f"{registry.library_commit} (submodule update, apply_patches.sh)"
            )
        for label, h in labels.items():
            try:
                hp, _, _ = resolve(cfg, adapter, h)
            except ConfigError as exc:
                problems.append(f"{label} {h}: {exc}")
                continue
            if adapter.config_hash(hp) != h:
                problems.append(f"{label}: hash recomputed {adapter.config_hash(hp)}, registry {h}")
        cells: list[FrozenCell] = []
        refs: list[ArtifactRef] = []
        aggregated: dict[str, str] = {}
        for model_id, language in self._pairs():
            if not adapter.supports(language):
                cells.append(FrozenCell(model_id=model_id, language=language, not_applicable=True))
                continue
            for label, h in labels.items():
                frozen = self._posthoc_cell(ctx, method, model_id, language, label, h, problems)
                if frozen is None:
                    continue
                cells.append(frozen)
                refs.append(threshold_ref(method, model_id, language, h, FINAL_LEVELS))
                path = aggregated_path(method, model_id, h, language)
                sha = file_sha256(ctx.store.root / path)
                if sha is None:
                    problems.append(f"{model_id} {language} {label}: no aggregated thresholds "
                                    f"{path} (scripts/report_aggregated.py calibrate)")  # fmt: skip
                else:
                    aggregated[path] = sha
        if problems:
            raise ConfigError(
                f"{method} cannot be frozen:\n" + "\n".join(f"  - {p}" for p in problems)
            )
        record = FreezeRecord(
            method=method,
            frozen_at=datetime.now(UTC),
            levels=list(FINAL_LEVELS),
            grid_sha256=file_sha256(grid_path(method)),
            candidate_hashes=sorted(labels.values()),
            cells=cells,
            library_commit=commit,
            library_patches_sha256=patches_sha256(adapter),
            files_sha256=config_files_sha256(method),
            aggregated_sha256=aggregated,
        )
        self._write_posthoc_record(
            ctx, method, record, refs, labels, "posthoc", "%s frozen (post-hoc registry): %d cells"
        )

    def _run_p8(self, ctx: StageContext, method: str) -> None:
        """Freezes the configurations of the campaign of a P8 method (ADR-020).

        Raises:
            ConfigError: If a check fails (all the problems are listed).
        """
        from bench.config.builder import config_dir
        from bench.hpo.posthoc_freeze import patches_sha256
        from bench.methods.adapters.multimark_p8 import P8_CAMPAIGN_LABELS, P8_CONFIGS

        adapter = self.adapter(method)
        labels = {
            label: adapter.config_hash(P8_CONFIGS[label]) for label in P8_CAMPAIGN_LABELS[method]
        }
        problems: list[str] = []
        commit = adapter.source_commit()
        patches = patches_sha256(adapter)
        problems += p8_copy_problems(adapter, commit, patches)
        cells: list[FrozenCell] = []
        refs: list[ArtifactRef] = []
        for model_id, language in self._pairs():
            if not adapter.supports(language):
                cells.append(FrozenCell(model_id=model_id, language=language, not_applicable=True))
                continue
            for label, h in labels.items():
                frozen = self._posthoc_cell(ctx, method, model_id, language, label, h, problems)
                if frozen is not None:
                    cells.append(frozen)
                    refs.append(threshold_ref(method, model_id, language, h, FINAL_LEVELS))
        if problems:
            raise ConfigError(
                f"{method} cannot be frozen (P8):\n" + "\n".join(f"  - {p}" for p in problems)
            )
        base = config_dir()
        attacks = sorted(p.relative_to(base).as_posix() for p in (base / "attack").glob("*.yaml"))
        files = [f"method/{method}.yaml", f"hpo/{method}.yaml", *attacks]
        record = FreezeRecord(
            method=method,
            frozen_at=datetime.now(UTC),
            levels=list(FINAL_LEVELS),
            grid_sha256=file_sha256(grid_path(method)),
            candidate_hashes=sorted(labels.values()),
            cells=cells,
            library_commit=commit,
            library_patches_sha256=patches,
            files_sha256={name: file_sha256(base / name) or "missing" for name in files},
        )
        self._write_posthoc_record(
            ctx, method, record, refs, labels, "p8", "%s frozen (P8): %d cells"
        )

    def _write_posthoc_record(
        self,
        ctx: StageContext,
        method: str,
        record: FreezeRecord,
        refs: list[ArtifactRef],
        labels: dict[str, str],
        flag: str,
        message: str,
    ) -> None:
        """Writes record and manifest of a post-hoc (P6) or P8 freeze and logs ``message``.

        The two records have the same format.

        Args:
            ctx: Context of the cell.
            method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
            record: Freeze record to write.
            refs: Threshold files recorded as inputs of the manifest.
            labels: Hash of every frozen configuration by label.
            flag: Key of the manifest that marks the freeze (``posthoc`` or ``p8``).
            message: Log message, formatted with method and number of cells.
        """
        cells = record.cells
        ref = freeze_ref(method)
        ctx.store.write_model(
            ref,
            record,
            ctx.make_manifest(
                ref,
                inputs=refs,
                n_rows_in=None,
                n_rows_out=len(cells),
                n_rows_expected=len(cells),
                extra={
                    "levels": list(FINAL_LEVELS),
                    "n_cells": len(cells),
                    flag: True,
                    "labels": labels,
                },  # fmt: skip
            ),
        )
        logger.info(message, method, len(cells))

    def _posthoc_cell(
        self,
        ctx: StageContext,
        method: str,
        model_id: str,
        language: str,
        label: str,
        cfg_hash: str,
        problems: list[str],
    ) -> FrozenCell | None:
        """Returns the frozen cell of a registered configuration.

        Args:
            ctx: Context of the cell.
            method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
            model_id: Identifier of the generator model.
            language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
            label: Label of the configuration in the registry.
            cfg_hash: ``config_hash`` recorded for the label.
            problems: List where the problems found are appended.

        Returns:
            The frozen cell, or ``None`` if a check failed.
        """
        from bench.hpo.grid import resolve

        name = f"{model_id} {language} {label} {cfg_hash}"
        thr_ref = threshold_ref(method, model_id, language, cfg_hash, FINAL_LEVELS)
        if not ctx.store.exists(thr_ref):
            problems.append(f"{name}: no final threshold {thr_ref.path}")
            return None
        thresholds = ctx.store.read_model(thr_ref, ThresholdSet)
        if thresholds.provisional or sorted(thresholds.levels) != list(FINAL_LEVELS):
            problems.append(f"{name}: threshold is provisional (levels {thresholds.levels})")
        if thresholds.underpowered:
            problems.append(f"{name}: underpowered threshold ({thresholds.n_negatives} negatives)")
        try:
            hp = resolve(self._cfg(), self.adapter(method), cfg_hash)[0]
        except ConfigError:
            hp = {}
        return FrozenCell(
            model_id=model_id,
            language=language,
            label=label,
            config_hash=cfg_hash,
            hparams=dict(hp),
            threshold=thresholds.threshold,
            threshold_sha256=data_sha256(ctx.store, thr_ref),
        )

    def _cell(
        self,
        ctx: StageContext,
        method: str,
        model_id: str,
        language: str,
        expected: list[str],
        problems: list[str],
        refs: list[ArtifactRef],
    ) -> FrozenCell | None:
        """Returns the frozen cell of a (model, language) pair.

        Args:
            ctx: Context of the cell.
            method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
            model_id: Identifier of the generator model.
            language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
            expected: Sorted candidate hashes of the current grid.
            problems: List where the problems found are appended.
            refs: List where the files read are appended, as inputs of the manifest.

        Returns:
            The frozen cell, or ``None`` if a check failed.
        """
        name = f"{model_id} {language}"
        sel_ref = selected_ref(method, model_id, language, FINAL_LEVELS)
        cand_ref = candidates_ref(method, model_id, language, FINAL_LEVELS)
        refs.extend([sel_ref, cand_ref])
        if not ctx.store.exists(sel_ref):
            problems.append(f"{name}: no final selection {sel_ref.path} (run tune on L1+L2)")
            return None
        selected = ctx.store.read_model(sel_ref, SelectedConfig)
        if sorted(selected.levels) != list(FINAL_LEVELS) or selected.provisional:
            problems.append(f"{name}: selection is provisional (levels {selected.levels})")
        if selected.not_applicable or selected.config_hash is None:
            problems.append(f"{name}: selection is NOT_APPLICABLE but the method supports it")
            return None
        if ctx.store.exists(cand_ref):
            table = ctx.store.read_table(cand_ref)
            got = sorted({str(h) for h in table["config_hash"]})
            if got != expected:
                problems.append(
                    f"{name}: the HPO grid changed after tune ({len(got)} candidates "
                    f"in the selection, {len(expected)} in configs/hpo)"
                )
        else:
            problems.append(f"{name}: no candidates table {cand_ref.path}")
        thr_ref = threshold_ref(method, model_id, language, selected.config_hash, FINAL_LEVELS)
        if not ctx.store.exists(thr_ref):
            problems.append(f"{name}: no final threshold {thr_ref.path}")
            return None
        thresholds = ctx.store.read_model(thr_ref, ThresholdSet)
        if thresholds.provisional or sorted(thresholds.levels) != list(FINAL_LEVELS):
            problems.append(f"{name}: threshold is provisional (levels {thresholds.levels})")
        refs.append(thr_ref)
        return FrozenCell(
            model_id=model_id,
            language=language,
            config_hash=selected.config_hash,
            hparams=dict(selected.hparams),
            selected_sha256=data_sha256(ctx.store, sel_ref),
            threshold=thresholds.threshold,
            threshold_sha256=data_sha256(ctx.store, thr_ref),
            constraint_satisfied=selected.constraint_satisfied,
        )


def p8_copy_problems(adapter: Any, commit: str, patches: str | None) -> list[str]:
    """Checks the copy of the library of P8 against the submodule and the patches.

    The commit must be that of the submodule (gitlink) and the patches equal to those of
    ``patches/<copy>/`` (the same check as ``bench doctor``, ``PatchedCopiesCheck``).

    Args:
        adapter: Adapter of the P8 method, which gives the folder of the copy.
        commit: Commit recorded by the copy.
        patches: sha256 list of the patches recorded by the copy, if any.

    Returns:
        The problems found; empty if the copy is up to date.
    """
    import hashlib

    from bench.config.builder import repo_root
    from bench.hpo.posthoc_freeze import load_registry

    problems: list[str] = []
    expected_commit = load_registry().library_commit
    if commit != expected_commit:
        problems.append(f"patched library at {commit}, the submodule is at {expected_commit}")
    copy = adapter.source().root.name
    current = {
        f"patches/{copy}/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((repo_root() / "patches" / copy).glob("[0-9][0-9][0-9][0-9]-*.patch"))
    }
    recorded = {
        line.split(maxsplit=1)[1].lstrip("*").strip(): line.split(maxsplit=1)[0]
        for line in (patches or "").splitlines()
        if line.strip()
    }
    if not current or recorded != current:
        problems.append(
            f"build/patched/{copy} was not built from the current patches/{copy}: rerun "
            f"scripts/apply_patches.sh {copy}"
        )
    return problems
