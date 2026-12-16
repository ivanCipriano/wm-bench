"""Stage ``evalplus_groundtruth``: expected outputs and times of the canonical solutions (ADR-001).

EvalPlus compares the output of each sample with that of the canonical solution on the same
inputs (base and plus) and derives the time limits from the times of the canonical solution.
EvalPlus computes this *ground truth* once and caches it; here it is computed once, **inside
the sandbox** (it is code execution) with ``evalplus.evaluate.get_groundtruth``, from the pinned
JSONL files (cluster_info §8.1), and saved as an artifact with manifest.

Output: ``execution/_groundtruth/evalplus.parquet``, one row per problem of HumanEval+ and
MBPP+ with the pickle produced by EvalPlus (problem and oracle) and the canonical program.

Attributes:
    logger: Logger of the module.
    GROUNDTRUTH_COLUMNS: Columns of the output table.
"""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from typing import Any, ClassVar

import pandas as pd

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError, SandboxError
from bench.execution import sandbox as sandbox_mod
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.registry import STAGES
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)

GROUNDTRUTH_COLUMNS = ["dataset", "task_id", "canonical_program", "n_base", "n_plus", "payload"]


def groundtruth_ref() -> ArtifactRef:
    """Returns the reference of the EvalPlus ground truth for HumanEval+ and MBPP+."""
    return ArtifactRef.of("evalplus_groundtruth", "execution/_groundtruth/evalplus.parquet")


@STAGES.register("evalplus_groundtruth")
class EvalPlusGroundTruthStage(Stage):
    """EvalPlus ground truth, computed in the sandbox.

    Attributes:
        config: Validated configuration, if given.
    """

    name: ClassVar[str] = "evalplus_groundtruth"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"evalplus_groundtruth"})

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
        """Returns the ground truth table."""
        return [groundtruth_ref()]

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Computes the ground truth in the sandbox and writes it.

        The JSONL files are copied into the work folder (no bind of beegfs, ADR-001), which is
        removed at the end.

        Args:
            cell: Cell (no axes).
            ctx: Stage context.

        Raises:
            ConfigError: If the stage has no configuration.
            SandboxError: If the sandbox does not produce ``result.json``.
        """
        if self.config is None:
            raise ConfigError("evalplus_groundtruth needs the experiment configuration")
        cfg = self.config
        he = cfg.datasets["humanevalplus"].file("data")
        mbpp = cfg.datasets["mbppplus"].file("data")
        sandbox = sandbox_mod.make_sandbox(cfg.execution)
        root = sandbox.workdir_root(cfg.paths.tmp / "evalplus_groundtruth")
        workdir = root / f"groundtruth_{uuid.uuid4().hex[:12]}"
        workdir.mkdir(parents=True)
        try:
            for source in (he, mbpp):
                shutil.copyfile(source, workdir / source.name)
            job = {
                "mode": "groundtruth",
                "datasets": {
                    "humaneval": sandbox.work_path(workdir, he.name),
                    "mbpp": sandbox.work_path(workdir, mbpp.name),
                },
                "out_dir": "gt",
                "mem_mb": cfg.execution.mem_mb["python"],
            }
            (workdir / "job.json").write_text(json.dumps(job), encoding="utf-8")
            logger.info("computing the EvalPlus ground truth in the sandbox (minutes)")
            result = sandbox.run(
                sandbox.runner_command(workdir),
                workdir,
                cfg.execution.groundtruth_timeout_s,
            )
            out = workdir / "result.json"
            if not out.is_file():
                raise SandboxError(
                    f"ground truth failed (exit {result.returncode}, timeout={result.timed_out}): "
                    f"{(result.stderr or result.stdout).strip()[-3000:]}"
                )
            data = json.loads(out.read_text(encoding="utf-8"))
            rows = []
            for entry in data["problems"]:
                payload = (workdir / entry["file"]).read_bytes()
                rows.append({**{k: entry[k] for k in GROUNDTRUTH_COLUMNS[:-1]}, "payload": payload})
            self._write(
                ctx, cell, pd.DataFrame(rows, columns=GROUNDTRUTH_COLUMNS), data, sandbox.image_hash
            )
            logger.info("%s", result.stdout.strip())
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def _write(
        self, ctx: StageContext, cell: Cell, df: pd.DataFrame, data: dict[str, Any], image_hash: str
    ) -> None:
        """Writes the ground truth table with its manifest.

        I1: one row per problem of the two files (counts fixed in ``configs/dataset/*.yaml``).

        Args:
            ctx: Stage context.
            cell: Cell.
            df: Ground truth table.
            data: Result of the sandbox (dataset hashes, versions).
            image_hash: Hash of the sandbox image.
        """
        ref = groundtruth_ref()
        cfg = ctx.config
        expected = sum(
            cfg.datasets[name].expected_rows.get("data", 0)
            for name in ("humanevalplus", "mbppplus")
        )
        counts = df.groupby("dataset").size().to_dict() if len(df) else {}
        manifest = ctx.make_manifest(
            ref,
            n_rows_in=expected,
            n_rows_out=len(df),
            n_rows_expected=expected,
            extra={
                "dataset_hash": data.get("dataset_hash", {}),
                "problems": {str(k): int(v) for k, v in counts.items()},
                "sandbox_versions": data.get("versions", {}),
            },
        ).model_copy(update={"sandbox_image_hash": image_hash})
        ctx.store.write_table(ref, df, manifest)


def load_groundtruth(table: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Indexes the ground truth by ``task_id`` (e.g. ``HumanEval/0``, ``Mbpp/2``).

    Args:
        table: Ground truth table.

    Returns:
        Each row as a dictionary, by ``task_id``.
    """
    return {
        str(r["task_id"]): {str(k): v for k, v in r.items()}
        for r in table.to_dict(orient="records")
    }
