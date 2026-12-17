"""Stage ``execute``: execution of the tests in the sandbox (SPEC §11, §15.2; ADR-001).

Cells:

- ``source=canonical``: canonical solutions of a level and language (all the problems, without model
  or split), to check the executor (expected Pass@1 = 100%);
- ``source=llm_baseline``: baseline samples of (model, level, language, split);
- ``source=llm_watermarked``: marked samples of (method, model, level, language, split), with the
  default configuration of the method (until the HPO); they serve Pass@1 and ΔPass@1 (milestone M7);
- ``source=baseline_twin``: twin baseline of the methods that have one (MCGMark, D20, a row of
  ``docs/deviations.md``);
- ``source=attacked``: attacked samples of (method, ..., attack, ``attack_params_hash``), milestone
  M10 (invariant I5: the tests always run after every attack).

Output: ``execution/canonical/<L>_<lang>.parquet``,
``execution/llm_baseline/<model>/<L>_<lang>_<split>.parquet`` and, for the sources of a method,
``execution/<source>/<method>/<model>/<config_hash>/<L>_<lang>_<split>.parquet`` (for the attacked
samples ``execution/attacked/<attack>/<params_hash>/<method>/...``); one row per input sample (I1)
with the fields of ``ExecutionRecord`` plus ``problem_key``, ``sample_index`` and ``dataset``. One
sandbox call per problem; the problems run in parallel on ``max_workers`` threads (the work is in
the subprocesses of the sandbox).

**Resume** (cluster_info §1): every completed problem goes in a partial JSONL file
(``execution/.../_partial/``); when the stage is run again only the missing problems run.

Attributes:
    logger: Logger of the module.
    EXTRA_COLUMNS: Columns of the sample added to the fields of ``ExecutionRecord``.
    OUTPUT_COLUMNS: Columns of the output tables, in order.
    METHOD_SOURCES: Sources whose samples belong to a method configuration.
"""

from __future__ import annotations

import contextlib
import logging
import os
import statistics
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
from bench_contracts import append_jsonl, iter_jsonl

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.domain.enums import P8_METHODS, ExecStatus, Language, Source
from bench.domain.errors import ConfigError
from bench.domain.ids import sample_id
from bench.domain.models import ExecutionRecord, Problem
from bench.execution import sandbox as sandbox_mod
from bench.execution.executors import (
    EXECUTORS,
    EvalPlusExecutor,
    Executor,
    SampleToRun,
    executor_name,
)
from bench.execution.sandbox import Sandbox
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.pipeline.stages.evalplus_groundtruth import groundtruth_ref, load_groundtruth
from bench.pipeline.stages.generate_baseline import baseline_ref, problems_ref
from bench.registry import METHODS, STAGES
from bench.store.hashing import sha256_json
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)

EXTRA_COLUMNS = ["problem_key", "sample_index", "dataset"]
OUTPUT_COLUMNS = [*EXTRA_COLUMNS, *ExecutionRecord.model_fields]


METHOD_SOURCES = ("llm_watermarked", "baseline_twin", "attacked")


def execution_ref(cell: Cell, config_hash: str | None = None) -> ArtifactRef:
    """Returns the reference of the execution results of a cell.

    Args:
        cell: Cell whose ``source`` chooses the folder.
        config_hash: ``config_hash`` of the method, required for the sources of a method.

    Returns:
        The reference of the parquet file.

    Raises:
        ConfigError: If a source of a method has no ``config_hash``.
    """
    if cell.source == "canonical":
        return ArtifactRef.of(
            "execution", f"execution/canonical/{cell.level}_{cell.language}.parquet"
        )
    if cell.source in METHOD_SOURCES:
        if not config_hash:
            raise ConfigError(f"execute: {cell.source} needs the method config hash")
        if cell.source == "attacked":
            return ArtifactRef.of(
                "execution",
                f"execution/attacked/{cell.attack_id}/{cell.attack_params_hash}/{cell.method}/"
                f"{cell.model_id}/{config_hash}/{cell.level}_{cell.language}_{cell.split}.parquet",
            )
        return ArtifactRef.of(
            "execution",
            f"execution/{cell.source}/{cell.method}/{cell.model_id}/{config_hash}/"
            f"{cell.level}_{cell.language}_{cell.split}.parquet",
        )
    return ArtifactRef.of(
        "execution",
        f"execution/{cell.source}/{cell.model_id}/{cell.level}_{cell.language}_{cell.split}.parquet",
    )


def job_cpus(cfg: ExperimentConfig) -> int:
    """Returns the CPUs assigned to the job.

    In order: the configuration, ``SLURM_CPUS_PER_TASK``, the affinity of the process (never
    ``os.cpu_count()``, which counts all the cores of the node; it is used only where
    ``sched_getaffinity`` is missing, on Windows and in the tests).
    """
    if cfg.execution.max_workers:
        return cfg.execution.max_workers
    slurm = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm:
        return max(1, int(slurm))
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        return max(1, len(affinity(0)))
    return max(1, os.cpu_count() or 1)


def max_workers(cfg: ExperimentConfig, language: str | None = None) -> int:
    """Returns the parallel threads: the CPUs of the job; half of them for Python.

    Half for Python as the default of EvalPlus, because the time limits depend on the load
    (ADR-007).

    Args:
        cfg: Configuration of the experiment.
        language: Language of the cell (``python`` halves the threads), if any.

    Returns:
        The number of threads, at least 1.
    """
    cpus = job_cpus(cfg)
    if language == str(Language.PYTHON):
        return max(1, cpus // 2)
    return cpus


@STAGES.register("execute")
class ExecuteStage(Stage):
    """Execution of the tests of canonical solutions and samples.

    Attributes:
        config: Validated configuration, if given.
    """

    name: ClassVar[str] = "execute"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"execution"})
    sweep_roles: ClassVar[tuple[str, ...]] = ("candidate",)
    cell_axes: ClassVar[tuple[str, ...]] = (
        "source",
        "method",
        "model_id",
        "level",
        "language",
        "split",
        "attack_id",
    )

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

    @classmethod
    def normalize_cell(cls, cell: Cell) -> Cell | None:
        """Keeps only the axes that each source uses.

        Attacked cells need attack and method; the other sources drop the attack; canonical cells
        keep only level and language; baseline cells drop the method; twin cells are dropped when
        the method has no twin baseline.
        """
        if cell.source == "attacked":
            return cell if cell.attack_id and cell.method else None
        cell = replace(cell, attack_id=None, attack_params_hash=None)
        if cell.source == "canonical":
            return Cell(source="canonical", level=cell.level, language=cell.language)
        if cell.source == "llm_baseline":
            return Cell(
                source=cell.source,
                model_id=cell.model_id,
                level=cell.level,
                language=cell.language,
                split=cell.split,
            )
        if cell.source == "baseline_twin" and cell.method:
            import bench.methods.adapters  # noqa: F401  (popola METHODS)

            adapter_cls = METHODS.get(cell.method)
            if not getattr(adapter_cls, "twin_baseline", False):
                return None
        return cell

    @classmethod
    def sweep_cell(cls, cell: Cell) -> bool:
        """Tells whether a cell expands per configuration in the HPO sweep.

        Only the marked samples and, on the development split, the attacked ones (ADR-017 §6); on
        the test split also the attacked samples of the methods of phase P8 of
        ``PIPELINE_metodo.md`` (the specification of the MultiMark library; ADR-020 §7), which have
        several frozen configurations.
        """
        if cell.source == "attacked":
            return cell.split != "test" or cell.method in P8_METHODS
        return cell.source == "llm_watermarked"

    def _cfg(self) -> ExperimentConfig:
        """Returns the configuration.

        Raises:
            ConfigError: If the stage has no configuration.
        """
        if self.config is None:
            raise ConfigError("execute needs the experiment configuration")
        return self.config

    @staticmethod
    def _check(cell: Cell) -> None:
        """Checks that the cell has the fields that its source needs.

        Raises:
            ConfigError: If the cell is incomplete, of an unknown source, or attacked without an
                attack.
        """
        if cell.source == "canonical" and cell.level and cell.language:
            return
        complete = bool(cell.model_id and cell.level and cell.language and cell.split)
        if cell.source == "llm_baseline" and complete:
            return
        if cell.source == "attacked" and not (cell.attack_id and cell.attack_params_hash):
            raise ConfigError(f"execute: attacked cell without attack: {cell.key()}")
        if cell.source in METHOD_SOURCES and complete and cell.method:
            return
        raise ConfigError(f"execute: incomplete or unknown cell {cell.key()}")

    def config_hash(self, cell: Cell) -> str | None:
        """Returns the configuration of the cell for the sources of a method.

        That of the HPO sweep (``Cell.config_hash``) or the default of the method; for the twin
        baseline the hash of the twin, shared by the configurations (D32). ``None`` for the other
        sources.
        """
        if cell.source not in METHOD_SOURCES:
            return None
        from bench.hpo.grid import resolve
        from bench.pipeline.stages.watermark import make_adapter, twin_config_hash

        adapter = make_adapter(self._cfg(), str(cell.method))
        if cell.source == "baseline_twin":
            return twin_config_hash(self._cfg(), adapter, cell.config_hash)
        return resolve(self._cfg(), adapter, cell.config_hash)[1]

    def samples_ref(self, cell: Cell) -> ArtifactRef | None:
        """Returns the samples to run (``None`` for the canonical solutions)."""
        from bench.pipeline.stages.watermark import baseline_twin_ref, watermarked_ref

        level, language, split = str(cell.level), str(cell.language), str(cell.split)
        if cell.source == "llm_baseline":
            return baseline_ref(str(cell.model_id), level, language, split)
        cfg_hash = self.config_hash(cell)
        if cell.source == "llm_watermarked":
            return watermarked_ref(
                str(cell.method), str(cell.model_id), str(cfg_hash), level, language, split
            )
        if cell.source == "baseline_twin":
            return baseline_twin_ref(
                str(cell.method), str(cell.model_id), str(cfg_hash), level, language, split
            )
        if cell.source == "attacked":
            from bench.pipeline.stages.attack import attacked_ref

            return attacked_ref(
                str(cell.attack_id), str(cell.attack_params_hash), str(cell.method),
                str(cell.model_id), str(cfg_hash), level, language, split,
            )  # fmt: skip
        return None

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the problems, the samples and, for Python, the EvalPlus ground truth."""
        self._check(cell)
        refs = [problems_ref(str(cell.level), str(cell.language))]
        samples = self.samples_ref(cell)
        if samples is not None:
            refs.append(samples)
        if cell.language == str(Language.PYTHON):
            refs.append(groundtruth_ref())
        return refs

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the execution results of the cell."""
        self._check(cell)
        return [execution_ref(cell, self.config_hash(cell))]

    def _problems(self, ctx: StageContext, cell: Cell) -> list[Problem]:
        """Returns the problems of the cell (of its split, if any), sorted by key."""
        table = ctx.store.read_table(problems_ref(str(cell.level), str(cell.language)))
        if cell.split is not None:
            table = table[table["split"] == cell.split]
        problems = [Problem.model_validate(r) for r in table.to_dict(orient="records")]
        return sorted(problems, key=lambda p: p.problem_key)

    def _samples(
        self, ctx: StageContext, cell: Cell, problems: list[Problem], executors: dict[str, Executor]
    ) -> dict[str, list[SampleToRun]]:
        """Returns the samples to run, grouped by problem.

        The canonical solution runs ``canonical_repeats`` times: ``sample_index`` is the repetition
        (ADR-007).

        Raises:
            ConfigError: If a sample belongs to an unknown problem.
        """
        if cell.source == "canonical":
            repeats = self._cfg().execution.canonical_repeats
            return {
                p.problem_key: [
                    SampleToRun(
                        sample_id=sample_id(
                            source=Source.HUMAN,
                            problem_key=p.problem_key,
                            language=p.language,
                            sample_index=rep,
                        ),
                        problem_key=p.problem_key,
                        sample_index=rep,
                        code=executors[p.dataset].canonical(p),
                    )
                    for rep in range(repeats)
                ]
                for p in problems
            }
        ref = self.samples_ref(cell)
        assert ref is not None
        table = ctx.store.read_table(ref)
        by_problem: dict[str, list[SampleToRun]] = {p.problem_key: [] for p in problems}
        table = table.sort_values(["problem_key", "sample_index"])
        for row in table.to_dict(orient="records"):
            key = str(row["problem_key"])
            if key not in by_problem:
                raise ConfigError(f"baseline sample for unknown problem {key}")
            by_problem[key].append(
                SampleToRun(
                    sample_id=str(row["sample_id"]),
                    problem_key=key,
                    sample_index=int(row["sample_index"]),
                    code=str(row["code"]),
                    extraction_ok=bool(row["extraction_ok"]),
                )
            )
        return by_problem

    def _executors(
        self, ctx: StageContext, cell: Cell, problems: list[Problem], sandbox: Sandbox
    ) -> dict[str, Executor]:
        """Returns the executor of each dataset of the problems."""
        cfg = self._cfg()
        language = Language(str(cell.language))
        root = sandbox.workdir_root(cfg.paths.tmp / "execute")
        root.mkdir(parents=True, exist_ok=True)
        groundtruth = None
        if language is Language.PYTHON:
            groundtruth = load_groundtruth(ctx.store.read_table(groundtruth_ref()))
        executors: dict[str, Executor] = {}
        for dataset in sorted({p.dataset for p in problems}):
            cls = EXECUTORS.get(executor_name(dataset))
            if cls is EvalPlusExecutor:
                executors[dataset] = EvalPlusExecutor(cfg, sandbox, language, root, groundtruth)
            else:
                executors[dataset] = cls(cfg, sandbox, language, root)
        return executors

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Runs the tests of the cell in parallel, resuming from the partial file, and writes the
        results.

        The sandbox is created through the module attribute at every run: the tests replace it with
        a fake sandbox.
        """
        cfg = self._cfg()
        problems = self._problems(ctx, cell)
        sandbox = sandbox_mod.make_sandbox(cfg.execution)
        executors = self._executors(ctx, cell, problems, sandbox)
        samples = self._samples(ctx, cell, problems, executors)

        input_hashes = {
            str(ref.path): (m.data_sha256 if (m := ctx.store.read_manifest(ref)) else None)
            for ref in self.inputs(cell)
        }
        fingerprint = sha256_json(
            {
                "execution": cfg.execution.model_dump(mode="json"),
                "image": sandbox.image_hash,
                "inputs": input_hashes,
            }
        )
        ref = self.outputs(cell)[0]
        partial = ctx.store.root / ref.path.parent / "_partial" / f"{ref.path.stem}.jsonl"
        done, retries = self._load_partial(partial, fingerprint)
        todo = [p for p in problems if p.problem_key not in done]
        workers = max_workers(cfg, cell.language)
        logger.info(
            "%s: %d problems, %d already done, %d to run with %d workers",
            cell.key(),
            len(problems),
            len(done),
            len(todo),
            workers,
        )
        lock = threading.Lock()
        versions: dict[str, str] = {}

        def work(problem: Problem) -> None:
            """Runs the tests of one problem and appends the result to the partial file."""
            start = time.perf_counter()
            executor = executors[problem.dataset]
            records = executor.run_problem(problem, samples[problem.problem_key])
            entry = {
                "problem_key": problem.problem_key,
                "elapsed_s": time.perf_counter() - start,
                "records": [r.model_dump(mode="json") for r in records],
            }
            with lock:
                append_jsonl(partial, entry)
                done[problem.problem_key] = entry
                versions.update(executor.last_versions)

        if todo:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(work, p) for p in todo]
                for i, future in enumerate(as_completed(futures), start=1):
                    future.result()
                    if i % 50 == 0 or i == len(futures):
                        logger.info("%s: %d/%d problems executed", cell.key(), i, len(futures))
        self._retry_timeouts(cell, problems, samples, executors, done, retries, partial)
        self._write(ctx, cell, problems, samples, done, retries, sandbox, versions, partial)

    def _retry_timeouts(
        self,
        cell: Cell,
        problems: list[Problem],
        samples: dict[str, list[SampleToRun]],
        executors: dict[str, Executor],
        done: dict[str, dict[str, Any]],
        retries: dict[str, dict[str, Any]],
        partial: Path,
    ) -> None:
        """Runs once more, alone and one at a time, the samples that ended in ``TIMEOUT`` (ADR-007).

        Only the failures for time: wrong answers and errors are not repeated. The final result is
        that of the repetition; the first outcome stays in the record.

        Args:
            cell: Cell being run.
            problems: Problems of the cell, sorted by key.
            samples: Samples to run, by problem.
            executors: Executor of each dataset.
            done: Results already obtained, by problem.
            retries: Repetitions already done, by ``sample_id``; filled in place.
            partial: Partial JSONL file where the repetitions are appended.
        """
        pending = [
            (problem, sample)
            for problem in problems
            for sample, record in zip(
                samples[problem.problem_key], done[problem.problem_key]["records"], strict=True
            )
            if record["status"] == ExecStatus.TIMEOUT.value and sample.sample_id not in retries
        ]
        if not pending:
            return
        logger.info("%s: retrying %d timed-out sample(s) alone", cell.key(), len(pending))
        for problem, sample in pending:
            record = executors[problem.dataset].run_problem(problem, [sample])[0]
            retries[sample.sample_id] = record.model_dump(mode="json")
            append_jsonl(partial, {"retry": sample.sample_id, "record": retries[sample.sample_id]})

    @staticmethod
    def _load_partial(
        path: Path, fingerprint: str
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Returns the problems already run and the repetitions already done (by ``sample_id``).

        A partial file written with another fingerprint is deleted and started over.

        Args:
            path: Partial JSONL file.
            fingerprint: Hash of execution configuration, sandbox image and inputs.

        Returns:
            The results by problem and the repetitions by ``sample_id``.
        """
        done: dict[str, dict[str, Any]] = {}
        retries: dict[str, dict[str, Any]] = {}
        if path.is_file():
            records = list(iter_jsonl(path))
            if records and records[0].get("fingerprint") == fingerprint:
                for record in records[1:]:
                    if "retry" in record:
                        retries[str(record["retry"])] = dict(record["record"])
                    else:
                        done[str(record["problem_key"])] = record
                return done, retries
            logger.warning("partial file %s has a different configuration: starting over", path)
            path.unlink()
        path.parent.mkdir(parents=True, exist_ok=True)
        append_jsonl(path, {"fingerprint": fingerprint})
        return done, retries

    @staticmethod
    def _final(first: dict[str, Any], retry: dict[str, Any] | None) -> ExecutionRecord:
        """Returns the final record: the outcome of the repetition if there was one, with the
        first outcome recorded.
        """
        first_record = ExecutionRecord.model_validate(first)
        if retry is None:
            return first_record.model_copy(update={"first_attempt_status": first_record.status})
        retry_record = ExecutionRecord.model_validate(retry)
        return retry_record.model_copy(
            update={
                "first_attempt_status": first_record.status,
                "retry_status": retry_record.status,
            }
        )

    def _write(
        self,
        ctx: StageContext,
        cell: Cell,
        problems: list[Problem],
        samples: dict[str, list[SampleToRun]],
        done: dict[str, dict[str, Any]],
        retries: dict[str, dict[str, Any]],
        sandbox: Sandbox,
        versions: dict[str, str],
        partial: Path,
    ) -> None:
        """Writes the execution results of the cell with the manifest, then removes the partial
        file.

        Args:
            ctx: Context of the cell.
            cell: Cell being run.
            problems: Problems of the cell, sorted by key.
            samples: Samples run, by problem.
            done: Results by problem.
            retries: Repetitions by ``sample_id``.
            sandbox: Sandbox used, for the image hash.
            versions: Versions of the tools reported by the executors.
            partial: Partial JSONL file to remove.
        """
        rows = []
        for problem in problems:
            records = done[problem.problem_key]["records"]
            for sample, record in zip(samples[problem.problem_key], records, strict=True):
                final = self._final(record, retries.get(sample.sample_id))
                rows.append(
                    {
                        "problem_key": problem.problem_key,
                        "sample_index": sample.sample_index,
                        "dataset": problem.dataset,
                        **final.model_dump(mode="json"),
                    }
                )
        df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        df["sample_index"] = df["sample_index"].astype("Int64")
        n_expected = sum(len(v) for v in samples.values())
        statuses = Counter(df["status"])
        first = Counter(df["first_attempt_status"])
        retried = df[df["retry_status"].notna()]
        elapsed = [float(done[p.problem_key]["elapsed_s"]) for p in problems]
        n = len(df)
        extra = {
            "status_counts": {s.value: int(statuses.get(s.value, 0)) for s in ExecStatus},
            "first_attempt_status_counts": {
                s.value: int(first.get(s.value, 0)) for s in ExecStatus
            },
            "retried": len(retried),
            "recovered_timeout_to_passed": int(
                (retried["retry_status"] == ExecStatus.PASSED.value).sum()
            ),
            "passed_fraction": round(statuses.get(ExecStatus.PASSED.value, 0) / n, 6)
            if n
            else None,
            "sandbox_versions": versions,
            "seconds_per_problem": {
                "mean": round(statistics.fmean(elapsed), 3) if elapsed else None,
                "max": round(max(elapsed), 3) if elapsed else None,
            },
            "workers": max_workers(self._cfg(), cell.language),
            "job_cpus": job_cpus(self._cfg()),
        }
        ref = self.outputs(cell)[0]
        manifest = ctx.make_manifest(
            ref,
            inputs=self.inputs(cell),
            n_rows_in=n_expected,
            n_rows_out=n,
            n_rows_expected=n_expected,
            extra=extra,
        ).model_copy(update={"sandbox_image_hash": sandbox.image_hash})
        ctx.store.write_table(ref, df, manifest)
        partial.unlink(missing_ok=True)
        with contextlib.suppress(OSError):  # empty _partial folder
            partial.parent.rmdir()
        logger.info(
            "%s: %d records, status %s, %d retried (%d recovered)",
            cell.key(),
            n,
            dict(statuses),
            extra["retried"],
            extra["recovered_timeout_to_passed"],
        )
