"""Fase ``freeze``: congelamento della configurazione definitiva di un metodo (ADR-013, M10).

Una cella = un metodo; i modelli e i linguaggi sono quelli della configurazione (i linguaggi non
supportati dal metodo si registrano come ``not_applicable``). Prima di scrivere
``freeze/<metodo>.json`` controlla, per ogni (modello, linguaggio):

- la scelta definitiva ``hpo/selected_L1L2/...`` con livelli L1+L2 e non provvisoria;
- la soglia L1+L2 della configurazione scelta, non provvisoria;
- che i candidati della scelta (``hpo/candidates_L1L2/...``) siano quelli della griglia attuale.

Se un controllo fallisce la fase si ferma con l'elenco di quello che manca e non scrive niente.
Il record è idempotente: la pipeline lo salta se esiste già (``force`` lo rifiuta, ADR-013).

**Metodi post-hoc del registro** ``configs/freeze/posthoc.yaml`` (P6, ADR-019): niente ``tune``;
per ogni (modello, linguaggio) e ogni configurazione registrata (etichetta → hash) si controlla
che l'hash ricalcolato dagli iperparametri coincida con la libreria del registro, che la soglia
L1+L2 esista, non sia provvisoria e non sia ``underpowered``, e che ci siano le soglie della
rilevazione aggregata (§5.10). Il record ha una cella con etichetta per configurazione, il commit
e lo sha256 delle patch della libreria, gli sha256 dei file di configurazione e delle soglie
aggregate (controllati poi da :func:`bench.hpo.posthoc_freeze.check_frozen` sul test).

**Metodi di P8** (``multimark_m4`` … ``multimark_m24``, ADR-020): come i post-hoc del registro,
senza registro e senza soglie aggregate. Le configurazioni sono le etichette della campagna
(``P8_CAMPAIGN_LABELS``), con gli hash ricalcolati dagli iperparametri; per ognuna la soglia L1+L2
definitiva e non ``underpowered``. La copia della libreria deve essere al commit del submodule con
le patch attuali di ``patches/multimark_p8``. Il record ha commit e patch della copia e gli sha256
dei file di configurazione del metodo (metodo, griglia, attacchi): ``metrics`` lo usa sul test
(``_check_test``); il registro di P6 e il suo controllo non cambiano.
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
    """Congela la scelta definitiva di un metodo prima della parte di test."""

    name: ClassVar[str] = "freeze"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"freeze"})
    cell_axes: ClassVar[tuple[str, ...]] = ("method",)

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        self.config = config
        self._adapters: dict[str, Any] = {}

    @classmethod
    def create(cls, config: ExperimentConfig) -> Stage:
        return cls(config)

    def _cfg(self) -> ExperimentConfig:
        if self.config is None:
            raise ConfigError("freeze needs the experiment configuration")
        return self.config

    def adapter(self, method: str) -> Any:
        if method not in self._adapters:
            self._adapters[method] = make_adapter(self._cfg(), method)
        return self._adapters[method]

    @staticmethod
    def _require(cell: Cell) -> str:
        if not cell.method:
            raise ConfigError(f"freeze needs method: {cell.key()}")
        return cell.method

    def _pairs(self) -> list[tuple[str, str]]:
        cfg = self._cfg()
        return [(m, str(lang)) for m in cfg.models for lang in cfg.languages]

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Nessun input obbligatorio per la pipeline: i controlli sono in ``run``, così un
        congelamento impossibile elenca **tutto** quello che manca invece del primo file."""
        self._require(cell)
        return []

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        return [freeze_ref(self._require(cell))]

    def run(self, cell: Cell, ctx: StageContext) -> None:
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
        expected = sorted(h for h, _ in tune.candidates(method))  # tutte le celle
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
        """Congelamento delle configurazioni registrate di un metodo post-hoc (P6)."""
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
        """Congelamento delle configurazioni della campagna di un metodo di P8 (ADR-020)."""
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
        """Scrive il record e il manifest di un congelamento post-hoc (P6) o di P8 (stesso
        formato; ``flag`` è la chiave ``posthoc``/``p8`` del manifest) e registra ``message``."""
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
        """Cella congelata di una configurazione registrata; problemi in ``problems``."""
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
        """Cella congelata di (modello, linguaggio); i problemi trovati vanno in ``problems``."""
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
    """Copia della libreria di P8: commit del submodule (gitlink) e patch uguali a quelle di
    ``patches/<copia>/`` (stesso controllo di ``bench doctor``, ``PatchedCopiesCheck``)."""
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
