"""Stage ``promptmark_freq``: frequency list of the initials for PromptMark (SPEC §9.4, D8).

Output ``data/promptmark_freq/python.json`` (``LetterFrequencies``) from the training split of
CodeSearchNet Python (column ``whole_func_string``, the same as the negatives), disjoint from the
evaluation negatives. Python only: PromptMark applies only to Python (audit of PromptMark §5).

Implementation difference from the SPEC (§15.2 put it in ``prepare_data``): a separate stage,
so the already closed ``prepare_data`` (M2) is not rerun.

Attributes:
    logger: Logger of the module.
    ROLE: Dataset file role read.
    COLUMN: Column read.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import ClassVar

import pyarrow.parquet as pq

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.data.loaders.base import check_rows
from bench.data.promptmark_freq import letter_frequencies
from bench.domain.errors import ConfigError
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.registry import STAGES
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)

ROLE = "python/train"
COLUMN = "whole_func_string"


def promptmark_freq_ref(language: str = "python") -> ArtifactRef:
    """Returns the reference of the frequency list of a language."""
    return ArtifactRef.of("promptmark_freq", f"data/promptmark_freq/{language}.json")


@STAGES.register("promptmark_freq")
class PromptMarkFreqStage(Stage):
    """Initials of the identifiers of CodeSearchNet Python train.

    Attributes:
        config: Validated configuration, if given.
    """

    name: ClassVar[str] = "promptmark_freq"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"promptmark_freq"})
    cell_axes: ClassVar[tuple[str, ...]] = ()

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        """Initializes the stage.

        Args:
            config: Validated configuration; required by ``run``.
        """
        self.config = config

    @classmethod
    def create(cls, config: ExperimentConfig) -> Stage:
        """Creates the stage with the configuration."""
        return cls(config)

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns no inputs: the stage reads the dataset files directly."""
        return []

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the Python frequency list."""
        return [promptmark_freq_ref()]

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Counts the initials over the training split and writes the list with its manifest.

        Args:
            cell: Cell (no axes).
            ctx: Stage context.

        Raises:
            ConfigError: If the stage has no configuration.
        """
        if self.config is None:
            raise ConfigError("promptmark_freq needs the experiment configuration")
        spec = self.config.datasets["codesearchnet"]
        path = spec.file(ROLE)
        rows = pq.ParquetFile(path).metadata.num_rows
        check_rows(spec, ROLE, rows)

        def codes() -> Iterator[object]:
            """Yields the values of the column, read in batches."""
            for batch in pq.ParquetFile(path).iter_batches(columns=[COLUMN], batch_size=10_000):
                yield from batch.column(0).to_pylist()

        freqs = letter_frequencies(codes(), source=f"codesearchnet/{ROLE}/{COLUMN}")
        ref = promptmark_freq_ref()
        ctx.store.write_model(
            ref,
            freqs,
            ctx.make_manifest(
                ref,
                inputs=[],
                n_rows_in=rows,
                n_rows_out=1,
                n_rows_expected=1,
                extra={
                    "n_programs": freqs.n_programs,
                    "n_skipped": freqs.n_skipped,
                    "total_identifiers": freqs.total_identifiers,
                },
            ),
        )
        logger.info(
            "%s: %d programs, %d skipped, %d identifiers",
            ref.path,
            freqs.n_programs,
            freqs.n_skipped,
            freqs.total_identifiers,
        )
