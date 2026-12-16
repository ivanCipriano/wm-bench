"""Simple API for CLI and notebooks (Facade, SPEC §7.10).

The facade composes the dependencies (store, provenance, observers, pipeline) and injects them
into the stages (Dependency Injection). The named methods of the SPEC (``prepare_data``,
``generate_baseline``, ...) are added as the real stages are implemented.
"""

from __future__ import annotations

from collections.abc import Sequence

import bench.pipeline.stages  # noqa: F401  (popola STAGES)
from bench.config.schema import ExperimentConfig
from bench.doctor import Doctor, DoctorReport, build_doctor_context
from bench.pipeline.observers import (
    InvariantObserver,
    LoggingObserver,
    StageObserver,
    TimingObserver,
)
from bench.pipeline.pipeline import Pipeline, PipelineReport, producers_from_registry
from bench.pipeline.stage import Cell, CellPlanner
from bench.registry import STAGES
from bench.store.artifact_store import ArtifactStore
from bench.store.manifest import ProvenanceCollector


class BenchmarkFacade:
    """Single entry point to run stages and diagnostics.

    Attributes:
        cfg: Validated configuration.
        store: Artifact repository.
        provenance: Provenance collector for the manifests.
        timing: Timing observer.
        observers: Observers of the pipeline (logs, timings, I1, extra ones).
    """

    def __init__(
        self, cfg: ExperimentConfig, extra_observers: Sequence[StageObserver] = ()
    ) -> None:
        """Initializes the facade.

        Args:
            cfg: Validated configuration.
            extra_observers: Extra observers (e.g. in the tests).
        """
        self.cfg = cfg
        self.store = ArtifactStore(cfg.paths.artifacts, producers_from_registry())
        self.provenance = ProvenanceCollector(cfg.paths.repo)
        self.timing = TimingObserver(cfg.paths.artifacts)
        self.observers: list[StageObserver] = [
            LoggingObserver(cfg.paths.artifacts, cfg.log_level),
            self.timing,
            InvariantObserver(self.store),
            *extra_observers,
        ]

    def run_stage(
        self, name: str, cells: Sequence[Cell] | None = None, force: bool | None = None
    ) -> PipelineReport:
        """Runs a registered stage on the given cells.

        An unregistered stage makes the registry raise ``ConfigError``.

        Args:
            name: Stage name.
            cells: Cells; ``None`` plans them from the configuration.
            force: Whether to rerun valid outputs; ``None`` uses the configuration.

        Returns:
            The report of the run.
        """
        stage_cls = STAGES.get(name)
        planned = list(cells) if cells is not None else CellPlanner(self.cfg).cells_for(stage_cls)
        pipeline = Pipeline(
            [stage_cls.create(self.cfg)],
            self.store,
            self.observers,
            config=self.cfg,
            provenance=self.provenance,
        )
        return pipeline.run(planned, force=self.cfg.force if force is None else force)

    def doctor(self, gpu: bool = False) -> DoctorReport:
        """Runs the installation diagnostics (``bench doctor``).

        Args:
            gpu: Whether to include the GPU checks.

        Returns:
            The report.
        """
        return Doctor(build_doctor_context(self.cfg, gpu=gpu)).run()
