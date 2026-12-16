"""Observers of the pipeline: logs, timings, invariants (Observer, SPEC §17).

Attributes:
    logger: Logger of the module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from bench_contracts import append_jsonl

from bench.domain.errors import InvariantViolation
from bench.pipeline.stage import Cell, Stage
from bench.store.artifact_store import ArtifactStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageRun:
    """Outcome of a (stage, cell) pair.

    Attributes:
        stage: Stage name.
        cell: Cell key.
        status: ``RAN`` or ``SKIPPED``.
        duration_s: Duration in seconds (0 when skipped).
    """

    stage: str
    cell: str
    status: Literal["RAN", "SKIPPED"]
    duration_s: float


class StageObserver:
    """Base observer: all the hooks are no-ops."""

    def on_start(self, stage: Stage, cell: Cell) -> None:
        """Called before running the stage on the cell.

        Args:
            stage: Stage.
            cell: Cell.
        """

    def on_end(self, stage: Stage, cell: Cell, run: StageRun) -> None:
        """Called after a successful run.

        Args:
            stage: Stage.
            cell: Cell.
            run: Outcome of the run.
        """

    def on_skip(self, stage: Stage, cell: Cell) -> None:
        """Called when the outputs are already valid and the stage is skipped.

        Args:
            stage: Stage.
            cell: Cell.
        """

    def on_error(self, stage: Stage, cell: Cell, exc: BaseException) -> None:
        """Called when the stage raises an exception.

        Args:
            stage: Stage.
            cell: Cell.
            exc: The exception.
        """


class LoggingObserver(StageObserver):
    """One log file per stage and cell in ``<artifacts>/_logs/<stage>/<cell>.log``.

    Attributes:
        root: Folder of the logs.
        level: Numeric logging level.
    """

    def __init__(self, artifacts_root: Path, level: str = "INFO") -> None:
        """Initializes the observer.

        Args:
            artifacts_root: Root of the artifacts.
            level: Logging level (``INFO``, ``DEBUG``, ...).
        """
        self.root = artifacts_root / "_logs"
        self.level = logging.getLevelName(level)
        self._handler: logging.Handler | None = None

    def on_start(self, stage: Stage, cell: Cell) -> None:
        """Attaches a file handler for the cell to the ``bench`` logger."""
        path = self.root / stage.name / f"{cell.slug()}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
        handler.setLevel(self.level)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        bench_logger = logging.getLogger("bench")
        bench_logger.addHandler(handler)
        if bench_logger.getEffectiveLevel() > self.level:
            bench_logger.setLevel(self.level)
        self._handler = handler
        logger.info("stage %s cell %s: start", stage.name, cell.key())

    def _close(self) -> None:
        """Detaches and closes the file handler, if any."""
        if self._handler is not None:
            logging.getLogger("bench").removeHandler(self._handler)
            self._handler.close()
            self._handler = None

    def on_end(self, stage: Stage, cell: Cell, run: StageRun) -> None:
        """Logs the duration and closes the file."""
        logger.info("stage %s cell %s: done in %.2fs", stage.name, cell.key(), run.duration_s)
        self._close()

    def on_skip(self, stage: Stage, cell: Cell) -> None:
        """Logs that the stage was skipped."""
        logger.info("stage %s cell %s: SKIPPED (outputs already complete)", stage.name, cell.key())

    def on_error(self, stage: Stage, cell: Cell, exc: BaseException) -> None:
        """Logs the error and closes the file."""
        logger.error("stage %s cell %s: failed: %s", stage.name, cell.key(), exc)
        self._close()


class TimingObserver(StageObserver):
    """Records the timings per stage and cell (SPEC §13.7), in memory and in JSONL.

    Attributes:
        path: JSONL file, or ``None`` for memory only.
        runs: Recorded runs.
    """

    def __init__(self, artifacts_root: Path | None = None) -> None:
        """Initializes the observer.

        Args:
            artifacts_root: Root of the artifacts (``None`` = memory only).
        """
        self.path = artifacts_root / "_timing" / "timings.jsonl" if artifacts_root else None
        self.runs: list[StageRun] = []

    def on_end(self, stage: Stage, cell: Cell, run: StageRun) -> None:
        """Records the run in memory and, if there is a file, in JSONL."""
        self.runs.append(run)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            append_jsonl(
                self.path,
                {
                    "stage": run.stage,
                    "cell": run.cell,
                    "duration_s": run.duration_s,
                    "finished_at": datetime.now(UTC).isoformat(),
                },
            )


class InvariantObserver(StageObserver):
    """Checks invariant I1 after each stage and raises ``InvariantViolation``.

    For each output the manifest must declare ``n_rows_out`` equal to ``n_rows_expected``; for
    Parquet tables the actual number of rows is compared too.

    Attributes:
        store: Artifact repository.
    """

    def __init__(self, store: ArtifactStore) -> None:
        """Initializes the observer.

        Args:
            store: Artifact repository.
        """
        self.store = store

    def on_end(self, stage: Stage, cell: Cell, run: StageRun) -> None:
        """Checks I1 on every output of the stage for the cell.

        Args:
            stage: Stage.
            cell: Cell.
            run: Outcome of the run.

        Raises:
            InvariantViolation: If a manifest is missing, declares only one of the two counts,
                or the counts differ from each other or from the actual rows.
        """
        for ref in stage.outputs(cell):
            manifest = self.store.read_manifest(ref)
            if manifest is None:
                raise InvariantViolation(f"{stage.name}/{cell.key()}: no manifest for {ref.path}")
            if (manifest.n_rows_out is None) != (manifest.n_rows_expected is None):
                raise InvariantViolation(
                    f"{stage.name}/{cell.key()}: {ref.path} must declare both "
                    "n_rows_out and n_rows_expected (I1)"
                )
            if manifest.n_rows_out != manifest.n_rows_expected:
                raise InvariantViolation(
                    f"I1 violated by {stage.name}/{cell.key()}: {ref.path} has "
                    f"{manifest.n_rows_out} rows, expected {manifest.n_rows_expected}"
                )
            actual = self.store.count_rows(ref)
            if actual is not None and actual != manifest.n_rows_out:
                raise InvariantViolation(
                    f"I1 violated by {stage.name}/{cell.key()}: {ref.path} contains {actual} "
                    f"rows but the manifest declares {manifest.n_rows_out}"
                )
