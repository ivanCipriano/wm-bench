"""Stage ``selftest``: end-to-end check of store, manifest, skipping and invariants.

It writes a small deterministic table to ``_selftest/selftest.parquet``. It does not depend on
models, datasets or GPU: it serves for the acceptance criterion of M1 and to try the store on
the file system of the cluster.

Attributes:
    SELFTEST_ROWS: Rows of the table.
"""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from bench.config.resources import ResourceClass
from bench.domain.ids import derive_seed
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.registry import STAGES
from bench.store.refs import ArtifactRef

SELFTEST_ROWS = 100


@STAGES.register("selftest")
class SelfTestStage(Stage):
    """Self-check stage without inputs.

    Attributes:
        OUTPUT: Output table.
    """

    name: ClassVar[str] = "selftest"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"selftest"})
    cell_axes: ClassVar[tuple[str, ...]] = ()

    OUTPUT = ArtifactRef.of("selftest", "_selftest/selftest.parquet")

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns no inputs."""
        return []

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the self-check table."""
        return [self.OUTPUT]

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Writes ``SELFTEST_ROWS`` rows with seeds derived from the global seed."""
        seeds = [derive_seed(ctx.config.global_seed, "selftest", i) for i in range(SELFTEST_ROWS)]
        df = pd.DataFrame({"index": range(SELFTEST_ROWS), "seed": seeds})
        manifest = ctx.make_manifest(
            self.OUTPUT, n_rows_in=None, n_rows_out=len(df), n_rows_expected=SELFTEST_ROWS
        )
        ctx.store.write_table(self.OUTPUT, df, manifest)
