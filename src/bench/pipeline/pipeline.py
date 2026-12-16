"""Execution of the stages on the cells, skipping outputs already valid (SPEC §7.10).

Attributes:
    logger: Logger of the module.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from bench.config.schema import ExperimentConfig
from bench.domain.errors import InvariantViolation, MissingInputError
from bench.pipeline.observers import StageObserver, StageRun
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.registry import STAGES
from bench.store.artifact_store import ArtifactStore
from bench.store.manifest import ProvenanceCollector

logger = logging.getLogger(__name__)


def producers_from_registry() -> dict[str, str]:
    """Maps each artifact ``kind`` to the name of the registered stage that produces it."""
    result: dict[str, str] = {}
    for name in STAGES.names():
        for kind in STAGES.get(name).output_kinds:
            result[kind] = name
    return result


@dataclass
class PipelineReport:
    """Outcomes of a run of the pipeline.

    Attributes:
        runs: Outcomes of the (stage, cell) pairs.
    """

    runs: list[StageRun] = field(default_factory=list)

    @property
    def ran(self) -> int:
        """Number of (stage, cell) pairs run."""
        return sum(r.status == "RAN" for r in self.runs)

    @property
    def skipped(self) -> int:
        """Number of (stage, cell) pairs skipped."""
        return sum(r.status == "SKIPPED" for r in self.runs)

    def summary(self) -> str:
        """Returns a summary with one line per (stage, cell) pair and a total."""
        lines = [f"{r.status:<8} {r.stage} [{r.cell}] {r.duration_s:.2f}s" for r in self.runs]
        lines.append(f"total: {self.ran} ran, {self.skipped} skipped")
        return "\n".join(lines)


class Pipeline:
    """Chain of stages (Chain of Responsibility, SPEC §6).

    Attributes:
        stages: Stages, in order of execution.
        store: Artifact repository.
        observers: Observers notified for each (stage, cell) pair.
        config: Validated configuration.
        provenance: Provenance collector for the manifests.
    """

    def __init__(
        self,
        stages: Sequence[Stage],
        store: ArtifactStore,
        observers: Sequence[StageObserver],
        *,
        config: ExperimentConfig,
        provenance: ProvenanceCollector,
    ) -> None:
        """Initializes the pipeline.

        Args:
            stages: Stages, in order of execution.
            store: Artifact repository.
            observers: Observers notified for each (stage, cell) pair.
            config: Validated configuration, passed to the contexts of the stages.
            provenance: Provenance collector for the manifests.
        """
        self.stages = list(stages)
        self.store = store
        self.observers = list(observers)
        self.config = config
        self.provenance = provenance

    def run(self, cells: Sequence[Cell], force: bool = False) -> PipelineReport:
        """Runs each stage on each cell.

        If all the outputs exist and are valid and ``force=False`` the pair is skipped. Stage
        errors stop the run (failures of single samples are statuses, not exceptions): see
        ``_run_one`` for ``MissingInputError`` and ``InvariantViolation``.

        Args:
            cells: Cells.
            force: Whether to rerun pairs whose outputs are already valid.

        Returns:
            The report.
        """
        report = PipelineReport()
        for stage in self.stages:
            for cell in cells:
                report.runs.append(self._run_one(stage, cell, force))
        return report

    def _run_one(self, stage: Stage, cell: Cell, force: bool) -> StageRun:
        """Runs one stage on one cell, notifying the observers.

        Args:
            stage: Stage.
            cell: Cell.
            force: Whether to rerun valid outputs.

        Returns:
            The outcome of the pair.

        Raises:
            MissingInputError: If an input is missing; the message names the stage to run.
            InvariantViolation: If the stage does not write its outputs (the observers can
                raise it too, for I1).
        """
        outputs = stage.outputs(cell)
        if not force and outputs and all(self.store.exists(ref) for ref in outputs):
            for obs in self.observers:
                obs.on_skip(stage, cell)
            return StageRun(stage.name, cell.key(), "SKIPPED", 0.0)

        for ref in stage.inputs(cell):
            if not self.store.exists(ref):
                producer = self.store.producers.get(ref.kind)
                raise MissingInputError(str(ref.path), producer)

        ctx = StageContext(self.config, self.store, self.provenance, stage.name, cell)
        for obs in self.observers:
            obs.on_start(stage, cell)
        start = time.perf_counter()
        try:
            stage.run(cell, ctx)
            missing = [str(ref.path) for ref in outputs if not self.store.exists(ref)]
            if missing:
                raise InvariantViolation(f"stage {stage.name} did not write {missing}")
            run = StageRun(stage.name, cell.key(), "RAN", time.perf_counter() - start)
            for obs in self.observers:
                obs.on_end(stage, cell, run)
        except BaseException as exc:
            for obs in self.observers:
                obs.on_error(stage, cell, exc)
            raise
        return run
