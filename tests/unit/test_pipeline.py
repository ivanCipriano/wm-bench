"""Tests of the pipeline, the observers, ``CellPlanner`` and the facade (SPEC §7.10, M1).

Attributes:
    CELLS: Two cells, one per method.
"""

from __future__ import annotations

from typing import ClassVar

import pandas as pd
import pytest

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError, InvariantViolation, MissingInputError
from bench.pipeline.facade import BenchmarkFacade
from bench.pipeline.observers import InvariantObserver, StageObserver, StageRun, TimingObserver
from bench.pipeline.pipeline import Pipeline, producers_from_registry
from bench.pipeline.stage import Cell, CellPlanner, Stage, StageContext
from bench.store.artifact_store import ArtifactStore
from bench.store.manifest import ProvenanceCollector
from bench.store.refs import ArtifactRef
from tests.conftest import rebuild


class FakeStage(Stage):
    """Fake stage that writes one table per cell and counts its runs.

    Attributes:
        name: Name of the stage.
        resources: Resource class of the stage.
        output_kinds: Kinds of the outputs.
        cell_axes: Axes of the cells.
        rows: Number of rows written.
        declared_extra: Rows declared in the manifest beyond those written.
        write: Whether the stage writes its output.
        calls: Number of runs.
    """

    name: ClassVar[str] = "fake"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"fake"})
    cell_axes: ClassVar[tuple[str, ...]] = ("method",)

    def __init__(self, rows: int = 4, declared_extra: int = 0, write: bool = True) -> None:
        """Initializes the stage.

        Args:
            rows: Number of rows written.
            declared_extra: Rows declared in the manifest beyond those written.
            write: Whether the stage writes its output.
        """
        self.rows = rows
        self.declared_extra = declared_extra
        self.write = write
        self.calls = 0

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns no input."""
        return []

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the table of the cell.

        Args:
            cell: Cell.

        Returns:
            The reference of the table.
        """
        return [ArtifactRef.of("fake", f"fake/{cell.slug()}.parquet")]

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Counts the run and, if enabled, writes the table with its manifest.

        Args:
            cell: Cell.
            ctx: Context of the stage.
        """
        self.calls += 1
        if not self.write:
            return
        df = pd.DataFrame({"i": range(self.rows)})
        ref = self.outputs(cell)[0]
        manifest = ctx.make_manifest(
            ref,
            n_rows_in=self.rows,
            n_rows_out=len(df),
            n_rows_expected=self.rows + self.declared_extra,
        )
        ctx.store.write_table(ref, df, manifest)


class NeedsUpstream(FakeStage):
    """Fake stage that needs an input produced by another stage.

    Attributes:
        name: Name of the stage.
    """

    name: ClassVar[str] = "needs_upstream"

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the input of the ``upstream`` kind."""
        return [ArtifactRef.of("upstream", "up/data.parquet")]


class Recorder(StageObserver):
    """Observer that records the events of the pipeline.

    Attributes:
        events: Events as ``<event>:<cell key>``, or ``error:<exception type>``.
    """

    def __init__(self) -> None:
        """Initializes an empty record."""
        self.events: list[str] = []

    def on_start(self, stage: Stage, cell: Cell) -> None:
        """Records the start of a cell."""
        self.events.append(f"start:{cell.key()}")

    def on_end(self, stage: Stage, cell: Cell, run: StageRun) -> None:
        """Records the end of a cell."""
        self.events.append(f"end:{cell.key()}")

    def on_skip(self, stage: Stage, cell: Cell) -> None:
        """Records a skipped cell."""
        self.events.append(f"skip:{cell.key()}")

    def on_error(self, stage: Stage, cell: Cell, exc: BaseException) -> None:
        """Records the type of an error."""
        self.events.append(f"error:{type(exc).__name__}")


def _pipeline(
    cfg: ExperimentConfig, stage: Stage, *observers: StageObserver
) -> tuple[Pipeline, ArtifactStore]:
    """Builds a pipeline of one stage, with the invariant observer and the given ones.

    The ``upstream`` kind is produced by the ``make_upstream`` stage.

    Args:
        cfg: Real configuration.
        stage: Stage of the pipeline.
        *observers: Further observers.

    Returns:
        The pipeline and its artifact store.
    """
    store = ArtifactStore(cfg.paths.artifacts, producers={"upstream": "make_upstream"})
    obs = [InvariantObserver(store), *observers]
    return Pipeline(
        [stage], store, obs, config=cfg, provenance=ProvenanceCollector(cfg.paths.repo)
    ), store


CELLS = [Cell(method="sweet"), Cell(method="stone")]


def test_acceptance_write_skip_force(cfg: ExperimentConfig) -> None:
    """Checks the M1 criterion: the stage writes, is skipped on the second run, reruns with force.

    Args:
        cfg: Real configuration.
    """
    stage = FakeStage()
    recorder = Recorder()
    pipeline, store = _pipeline(cfg, stage, recorder)

    first = pipeline.run(CELLS)
    assert (first.ran, first.skipped) == (2, 0)
    assert stage.calls == 2
    ref = stage.outputs(CELLS[0])[0]
    assert store.exists(ref)
    started_first = store.read_manifest(ref).started_at  # type: ignore[union-attr]

    second = pipeline.run(CELLS)
    assert (second.ran, second.skipped) == (0, 2)
    assert stage.calls == 2

    third = pipeline.run(CELLS, force=True)
    assert (third.ran, third.skipped) == (2, 0)
    assert stage.calls == 4
    assert store.read_manifest(ref).started_at > started_first  # type: ignore[union-attr]
    assert recorder.events[:4] == [
        "start:method=sweet",
        "end:method=sweet",
        "start:method=stone",
        "end:method=stone",
    ]
    assert recorder.events[4:6] == ["skip:method=sweet", "skip:method=stone"]


def test_manifest_content(cfg: ExperimentConfig) -> None:
    """Checks the content of the manifest written by the stage.

    Args:
        cfg: Real configuration.
    """
    stage = FakeStage()
    pipeline, store = _pipeline(cfg, stage)
    pipeline.run([CELLS[0]])
    manifest = store.read_manifest(stage.outputs(CELLS[0])[0])
    assert manifest is not None
    assert manifest.stage == "fake"
    assert manifest.cell["method"] == "sweet"
    assert manifest.global_seed == 20261001
    assert manifest.config["global_seed"] == 20261001
    assert len(manifest.config_sha256) == 64
    assert manifest.n_rows_out == manifest.n_rows_expected == 4
    assert manifest.finished_at is not None and manifest.finished_at >= manifest.started_at


def test_missing_input_names_the_producer(cfg: ExperimentConfig) -> None:
    """Checks that a missing input raises an error naming the stage that produces it.

    Args:
        cfg: Real configuration.
    """
    pipeline, _ = _pipeline(cfg, NeedsUpstream())
    with pytest.raises(MissingInputError, match="run stage 'make_upstream' first"):
        pipeline.run(CELLS)


def test_invariant_observer_detects_lost_row(cfg: ExperimentConfig) -> None:
    """Checks that fewer rows than expected violate invariant I1, and the error is notified.

    Args:
        cfg: Real configuration.
    """
    recorder = Recorder()
    pipeline, _ = _pipeline(cfg, FakeStage(declared_extra=1), recorder)
    with pytest.raises(InvariantViolation, match="I1 violated"):
        pipeline.run([CELLS[0]])
    assert recorder.events[-1] == "error:InvariantViolation"


def test_invariant_observer_checks_real_row_count(cfg: ExperimentConfig) -> None:
    """Checks that the invariant observer counts the rows actually written.

    Args:
        cfg: Real configuration.
    """

    class Liar(FakeStage):
        """Stage whose manifest declares more rows than it writes."""

        def run(self, cell: Cell, ctx: StageContext) -> None:
            """Writes 3 rows and declares 4."""
            ref = self.outputs(cell)[0]
            df = pd.DataFrame({"i": range(3)})
            ctx.store.write_table(
                ref, df, ctx.make_manifest(ref, n_rows_in=4, n_rows_out=4, n_rows_expected=4)
            )

    pipeline, _ = _pipeline(cfg, Liar())
    with pytest.raises(InvariantViolation, match="contains 3 rows"):
        pipeline.run([CELLS[0]])


def test_stage_that_writes_nothing_is_an_invariant_violation(cfg: ExperimentConfig) -> None:
    """Checks that a stage that writes no output violates an invariant.

    Args:
        cfg: Real configuration.
    """
    pipeline, _ = _pipeline(cfg, FakeStage(write=False))
    with pytest.raises(InvariantViolation, match="did not write"):
        pipeline.run([CELLS[0]])


def test_stage_exception_propagates_and_notifies(cfg: ExperimentConfig) -> None:
    """Checks that an exception of the stage propagates and is notified to the observers.

    Args:
        cfg: Real configuration.
    """

    class Broken(FakeStage):
        """Stage that always fails."""

        def run(self, cell: Cell, ctx: StageContext) -> None:
            """Raises ``RuntimeError``."""
            raise RuntimeError("boom")

    recorder = Recorder()
    pipeline, _ = _pipeline(cfg, Broken(), recorder)
    with pytest.raises(RuntimeError, match="boom"):
        pipeline.run([CELLS[0]])
    assert recorder.events == ["start:method=sweet", "error:RuntimeError"]


def test_timing_observer(cfg: ExperimentConfig) -> None:
    """Checks that the timing observer records one line per cell.

    Args:
        cfg: Real configuration.
    """
    timing = TimingObserver(cfg.paths.artifacts)
    pipeline, _ = _pipeline(cfg, FakeStage(), timing)
    pipeline.run(CELLS)
    assert [r.cell for r in timing.runs] == ["method=sweet", "method=stone"]
    assert timing.path is not None
    assert len(timing.path.read_text(encoding="utf-8").splitlines()) == 2


def test_cell_planner(cfg: ExperimentConfig) -> None:
    """Checks the cells planned from the axes of a stage.

    Without axes there is one cell; an axis that cannot be planned raises ``ConfigError``.

    Args:
        cfg: Real configuration.
    """
    small = rebuild(
        cfg, methods=["sweet", "acw"], models=["qwen25_coder_7b"], languages=["python", "java"]
    )

    class Grid(FakeStage):
        """Stage with method, model and language axes."""

        cell_axes: ClassVar[tuple[str, ...]] = ("method", "model_id", "language")

    cells = CellPlanner(small).cells_for(Grid)
    assert len(cells) == 4
    assert cells[0] == Cell(method="sweet", model_id="qwen25_coder_7b", language="python")

    class NoAxes(FakeStage):
        """Stage without axes."""

        cell_axes: ClassVar[tuple[str, ...]] = ()

    assert CellPlanner(small).cells_for(NoAxes) == [Cell()]

    class Bad(FakeStage):
        """Stage with an axis that cannot be planned."""

        cell_axes: ClassVar[tuple[str, ...]] = ("config_hash",)

    with pytest.raises(ConfigError, match="cannot plan"):
        CellPlanner(small).cells_for(Bad)


def test_cell_key_and_slug() -> None:
    """Checks the key and the slug of a cell."""
    assert Cell().key() == "all"
    cell = Cell(method="sweet", attack_id="T1.4")
    assert cell.key() == "method=sweet__attack_id=T1.4"
    assert Cell(method="a/b c").slug() == "method=a_b_c"


def test_facade_selftest_runs_then_skips(cfg: ExperimentConfig) -> None:
    """Checks that the facade runs ``selftest``, then skips it, then reruns it with force.

    Args:
        cfg: Real configuration.
    """
    facade = BenchmarkFacade(cfg)
    first = facade.run_stage("selftest")
    assert (first.ran, first.skipped) == (1, 0)
    second = facade.run_stage("selftest")
    assert (second.ran, second.skipped) == (0, 1)
    forced = facade.run_stage("selftest", force=True)
    assert forced.ran == 1
    log = cfg.paths.artifacts / "_logs" / "selftest" / "all.log"
    assert "done in" in log.read_text(encoding="utf-8")
    assert (cfg.paths.artifacts / "_selftest" / "selftest.parquet").is_file()
    assert producers_from_registry()["selftest"] == "selftest"


def test_facade_unknown_stage(cfg: ExperimentConfig) -> None:
    """Checks that an unknown stage raises ``ConfigError``.

    Args:
        cfg: Real configuration.
    """
    with pytest.raises(ConfigError, match="unknown stage 'nope'"):
        BenchmarkFacade(cfg).run_stage("nope")
