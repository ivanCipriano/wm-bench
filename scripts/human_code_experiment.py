"""P7.b: the multi-bit post-hoc methods (``mcss``, ``multimark``) applied to human code.

Usage (bench-core, on a defq node with Apptainer; see scripts/cluster/human_code_experiment.sh):
    python scripts/human_code_experiment.py --dry-run [--level all] python
    scripts/human_code_experiment.py --level L1 --out DIR [--limit 20] python
    scripts/human_code_experiment.py --level L1 --out DIR --report

P6 and P7.b are phases of ``PIPELINE_metodo.md``, the specification of the MultiMark library; D
numbers are rows of ``docs/deviations.md``. Question: what happens if the code to mark is written by
people and not by an LLM? The human code of the test split is the one already used by P6 as human
negative (``neg_human``):

- L1: the 928 Python natives (140 canonical solutions of HumanEval+, 306 original MBPP solutions for
  the MBPP+ problems of the test split, 482 MBPP solutions without MBPP+ tests), as they are
  (decision of the user, option A); Pass@1 only on the items with tests;
- L2: the Python CodeNet submissions of the test split;
- L3: the ClassEval classes of the test split; Pass@1 without the 3 classes of D41, as in P6.

**Views.** The message depends on the model (``message_bits(..., model_id, ...)``), so for every
model ``m`` the code is marked with the message of ``m`` and detected with the frozen threshold of
``m`` (L1+L2, as in P6): two views per model, reported separately, no combined threshold. The
configurations are the frozen ones of P6 (``freeze/<method>.json``: ``mcss`` main, ``multimark``
prudent and high_capacity), with the library of the freeze.

**Check on the test split (ADR-019).** First of all ``posthoc_freeze.check_frozen`` for every
method; then, for every view, threshold not provisional, ``config_hash`` equal to the frozen one and
sha256 of the threshold equal to that of the record (the same checks as
``MetricsStage._check_test``). The human negative of P6 must hold exactly the same ``sample_id`` as
the items read.

**Measures.** Embedding (``OK``/``PARTIAL``/``FAILED`` with the reasons, sites), 1 − CodeBLEU,
detection at the main threshold, at the secondary ones and at ``score >= 2`` (TPR on the marked
human code, FPR of the same unmarked code taken from the ``neg_human`` detection of P6, without
recomputing it), capacity (``message_accuracy``, ``bit_accuracy``, ``message_accuracy_detected``, as
``MetricsStage._capacity``), Pass@1 of the originals per dataset and paired ΔPass@1 (marked −
original) on all the items with tests and on the items whose original passes only. Intervals:
per-problem bootstrap (TPR, Pass@1, ΔPass@1, ``bit_accuracy``), Clopper-Pearson (FPR), Wilson
(message fractions).

**Execution.** The executors are those of the cells (``ExecuteStage._executors``, same timeouts and
same sandbox), with the samples in ``TIMEOUT`` repeated once, alone (ADR-007). The originals are run
once per level; a marked sample with code identical to the original (for example a ``FAILED``
embedding) inherits its outcome.

**Writes.** Only under ``--out`` (with ``WMB_WRITE_ROOT`` equal to ``--out``: the artifact store is
only read): ``<level>/originals_exec.parquet`` and
``<level>/<method>/<model>/<config_hash>/items.parquet``, each written to a temporary file and then
renamed, never overwritten; on a new run the views already written are skipped (resume). The work
folders of the workers go in ``<out>/_runs/``. With ``--dry-run`` no write, no worker, no execution.

Attributes:
    METHODS: Post-hoc methods applied to the human code.
    LANGUAGE: Language of the human code.
    LEVELS: Data levels of the experiment.
    SPLIT: Split of the human code.
    THEORETICAL_THRESHOLD: Theoretical threshold on the score: ``-log10 p >= 2``, ``p <= 0.01`` (as
        in the logs of P6).
    DEFAULT_OUT: Default output folder on the cluster.
    ORIGINALS_FILE: File of the executions of the originals of a level.
    VIEW_FILE: File of the items of a view.
    WRITE_ROOT_ENV: Variable that confines the writes of the store.
    PASSED: Execution status of a passing sample.
    LEVEL_DATASETS: Datasets of a level (``PIPELINE_metodo.md`` v1.3.18, P7.b): on L3 only the
        ClassEval canonical solutions, as the P6 test cells (CodeSearchNet excluded); the other
        levels take all the natives.
    BASE_OVERRIDES: Base Hydra overrides of the experiment.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

METHODS = ("mcss", "multimark")
LANGUAGE = "python"
LEVELS = ("L1", "L2", "L3")
SPLIT = "test"
THEORETICAL_THRESHOLD = 2.0
DEFAULT_OUT = "/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench/p7b_human_code"
ORIGINALS_FILE = "originals_exec.parquet"
VIEW_FILE = "items.parquet"
WRITE_ROOT_ENV = "WMB_WRITE_ROOT"
PASSED = "PASSED"
LEVEL_DATASETS: dict[str, tuple[str, ...]] = {"L3": ("classeval",)}


def out(line: str = "") -> None:
    """Prints a line on stdout and flushes it.

    Args:
        line: Text to print, without the newline.
    """
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


@dataclass
class View:
    """A frozen configuration with one model: message and threshold of that model.

    Attributes:
        method: Name of the post-hoc method (``mcss`` or ``multimark``).
        label: Label of the frozen configuration (``main``, ``prudent``, ``high_capacity``).
        cfg_hash: ``config_hash`` of the frozen configuration.
        model_id: Model whose message and threshold the view uses.
        hp: Hyperparameters of the frozen configuration, as in the freeze record.
        threshold: Main frozen threshold of the model.
        secondary: Secondary thresholds by score name.
        threshold_path: Path in the store of the threshold file of the model.
        threshold_sha256: SHA-256 of the threshold file, checked against the record.
    """

    method: str
    label: str
    cfg_hash: str
    model_id: str
    hp: dict[str, Any] = field(default_factory=dict)
    threshold: float = float("nan")
    secondary: dict[str, float] = field(default_factory=dict)
    threshold_path: str = ""
    threshold_sha256: str = ""

    def folder(self, root: Path, level: str) -> Path:
        """Returns the folder of the view under the output root.

        Args:
            root: Output folder (``--out``).
            level: Data level (``L1``, ``L2`` or ``L3``).
        """
        return root / level / self.method / self.model_id / self.cfg_hash

    def name(self) -> str:
        """Returns the name of the view for the output."""
        return f"{self.method}/{self.label} ({self.cfg_hash}) model {self.model_id}"


def frozen_views(cfg: Any, store: Any, configs: Sequence[str] | None) -> list[View]:
    """Returns the views of the frozen configurations of P6, after the check on the test split.

    Args:
        cfg: Configuration of the experiment with the execution environment of the level.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        configs: Labels or config hashes to keep (all the frozen ones if ``None``).

    Raises:
        ConfigError: If the check on the test split fails (``check_frozen``), a threshold is
            provisional, or hash or sha256 of a threshold differ from those of the record.
    """
    from bench.domain.errors import ConfigError
    from bench.domain.models import ThresholdSet
    from bench.hpo.freeze import FINAL_LEVELS, data_sha256
    from bench.hpo.grid import resolve
    from bench.hpo.posthoc_freeze import check_frozen
    from bench.pipeline.stages.calibrate import threshold_ref
    from bench.pipeline.stages.watermark import make_adapter

    views: list[View] = []
    for method in METHODS:
        record = check_frozen(cfg, method, store)
        adapter = make_adapter(cfg, method)
        for frozen in record.cells:
            if frozen.language != LANGUAGE or frozen.not_applicable or not frozen.config_hash:
                continue
            label = frozen.label or "main"
            if configs and label not in configs and frozen.config_hash not in configs:
                continue
            cfg_hash = frozen.config_hash
            hp, resolved, _ = resolve(cfg, adapter, cfg_hash)
            if resolved != cfg_hash or adapter.config_hash(hp) != cfg_hash:
                raise ConfigError(f"{method} {label}: hparams do not give {cfg_hash}")
            ref = threshold_ref(method, frozen.model_id, LANGUAGE, cfg_hash, FINAL_LEVELS)
            thresholds = store.read_model(ref, ThresholdSet)
            sha = data_sha256(store, ref)
            if thresholds.provisional:
                raise ConfigError(f"{ref.path}: provisional threshold")
            if thresholds.config_hash != cfg_hash:
                raise ConfigError(f"{ref.path}: config {thresholds.config_hash} != {cfg_hash}")
            if sha is None or sha != frozen.threshold_sha256:
                raise ConfigError(f"{ref.path}: sha256 {sha} != frozen {frozen.threshold_sha256}")
            if frozen.threshold is not None and frozen.threshold != thresholds.threshold:
                raise ConfigError(f"{ref.path}: threshold differs from the frozen value")
            missing = set(adapter.secondary_scores) - set(thresholds.secondary)
            if missing:
                raise ConfigError(f"{ref.path}: no secondary threshold for {sorted(missing)}")
            views.append(
                View(
                    method=method,
                    label=label,
                    cfg_hash=cfg_hash,
                    model_id=frozen.model_id,
                    hp=hp,
                    threshold=float(thresholds.threshold),
                    secondary={
                        n: float(thresholds.secondary[n]["threshold"])
                        for n in adapter.secondary_scores
                    },
                    threshold_path=str(ref.path),
                    threshold_sha256=sha,
                )
            )
    if not views:
        raise ConfigError(f"no frozen configuration selected (--configs {configs})")
    return views


def level_subset(table: pd.DataFrame, level: str) -> pd.DataFrame:
    """Returns the rows of the datasets of the level (``LEVEL_DATASETS``; L3: ClassEval only).

    Args:
        table: Table of natives or problems.
        level: Data level (``L1``, ``L2`` or ``L3``).
    """
    datasets = LEVEL_DATASETS.get(level)
    if datasets is None:
        return table
    return table[table["dataset"].astype(str).isin(datasets)]


def human_table(cfg: Any, store: Any, level: str) -> pd.DataFrame:
    """Returns the human code of the test split.

    The references are those of ``DetectStage`` for ``neg_human`` (L1: natives plus the integration
    of the split if configured; L2, L3: natives), restricted to the datasets of the level (L3:
    ClassEval only).

    Args:
        cfg: Configuration of the experiment with the execution environment of the level.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        level: Data level (``L1``, ``L2`` or ``L3``).
    """
    from bench.domain.enums import Language
    from bench.pipeline.stages.prepare_data import integration_ref, native_ref

    lang = Language(LANGUAGE)
    if level == "L1":
        refs = [native_ref(lang)]
        if SPLIT in cfg.negatives.sources.get(lang, {}):
            refs.append(integration_ref(lang, SPLIT))
    else:
        refs = [native_ref(lang, level)]
    frames = [store.read_table(ref) for ref in refs]
    table = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    table = level_subset(table[table["split"] == SPLIT], level)
    order = table.assign(_i=table["sample_index"].fillna(0).astype(int))
    order = order.sort_values(["problem_key", "_i", "sample_id"]).drop(columns="_i")
    return order.reset_index(drop=True)


def human_sources(cfg: Any, store: Any, level: str) -> list[str]:
    """Returns where the items come from (for the log): file, total rows, rows of the test split.

    Args:
        cfg: Configuration of the experiment with the execution environment of the level.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        level: Data level (``L1``, ``L2`` or ``L3``).
    """
    from bench.domain.enums import Language
    from bench.pipeline.stages.prepare_data import integration_ref, native_ref

    lang = Language(LANGUAGE)
    refs = [native_ref(lang) if level == "L1" else native_ref(lang, level)]
    if level == "L1" and SPLIT in cfg.negatives.sources.get(lang, {}):
        refs.append(integration_ref(lang, SPLIT))
    lines = []
    for ref in refs:
        table = store.read_table(ref)
        parts = dict(Counter(table["split"].astype(str)))
        lines.append(f"{ref.path}: {len(table)} rows, by split {parts}")
        test = table[table["split"] == SPLIT]
        if level in LEVEL_DATASETS:
            kept = level_subset(test, level)
            lines.append(
                f"  split {SPLIT}: {len(test)} rows, by dataset "
                f"{dict(Counter(test['dataset'].astype(str)))}; kept dataset "
                f"{list(LEVEL_DATASETS[level])}: {len(kept)} rows"
            )
    return lines


def limit_items(table: pd.DataFrame, n: int | None) -> pd.DataFrame:
    """Returns ``n`` items taken at a regular step (deterministic, mixes the datasets), or all.

    Args:
        table: Items of the level.
        n: Number of items to keep (all if ``None``).
    """
    if not n or n >= len(table):
        return table
    step = len(table) / n
    picks = sorted({int(i * step) for i in range(n)})
    return table.iloc[picks].reset_index(drop=True)


def test_problems(store: Any, level: str) -> dict[str, Any]:
    """Returns the problems of the test split with runnable tests, by ``problem_key``.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        level: Data level (``L1``, ``L2`` or ``L3``).
    """
    from bench.domain.models import Problem
    from bench.pipeline.stages.generate_baseline import problems_ref

    table = store.read_table(problems_ref(level, LANGUAGE))
    table = table[table["split"] == SPLIT]
    return {
        str(r["problem_key"]): Problem.model_validate(r) for r in table.to_dict(orient="records")
    }


def all_problems(store: Any, level: str) -> dict[str, Any]:
    """Returns all the problems of the level (for the prompts of the detection, as ``DetectStage``).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        level: Data level (``L1``, ``L2`` or ``L3``).
    """
    from bench.domain.models import Problem
    from bench.pipeline.stages.generate_baseline import problems_ref

    table = store.read_table(problems_ref(level, LANGUAGE))
    return {
        str(r["problem_key"]): Problem.model_validate(r) for r in table.to_dict(orient="records")
    }


def pass1_excluded(cfg: Any, level: str) -> dict[str, str]:
    """Returns the problems excluded from Pass@1 (D41, ClassEval only), as the ``metrics`` stage.

    Args:
        cfg: Configuration of the experiment with the execution environment of the level.
        level: Data level (``L1``, ``L2`` or ``L3``).
    """
    if level != "L3":
        return {}
    from bench.pipeline.stages.metrics import MetricsStage

    return MetricsStage(cfg).pass1_excluded()


def with_tests(
    items: pd.DataFrame, problems: dict[str, Any], excluded: dict[str, str]
) -> pd.Series:
    """Tells, for every item, whether it has runnable tests and is not excluded from Pass@1 (D41).

    Args:
        items: Human-code items of the level, one row per sample.
        problems: Test problems with runnable tests, by key.
        excluded: Problems excluded from Pass@1.
    """
    keys = items["problem_key"].astype(str)
    return keys.isin(set(problems)) & ~keys.isin(set(excluded))


def p6_neg_human(store: Any, view: View, level: str) -> pd.DataFrame:
    """Returns the P6 ``neg_human`` detection of the view (unmarked human code).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        view: Frozen view whose model gives message and threshold.
        level: Data level (``L1``, ``L2`` or ``L3``).
    """
    from bench.pipeline.stages.detect import detection_ref

    ref = detection_ref(
        view.method, view.model_id, view.cfg_hash, "neg_human", level, LANGUAGE, SPLIT
    )
    return store.read_table(ref)


class _Ctx:
    """Minimal context for ``ExecuteStage._executors`` (only the store is needed).

    Attributes:
        store: Store of the artifacts read.
    """

    def __init__(self, store: Any) -> None:
        """Initializes the context with the store.

        Args:
            store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        """
        self.store = store


class LevelExecutor:
    """Executors of the cells for a level (same configuration, sandbox and timeouts).

    Attributes:
        stage: ``execute`` stage, whose executors and final record are reused.
        sandbox: Sandbox the executors run the tests in (Apptainer on the cluster).
        problems: Problems of the level by key.
        executors: Executor of every dataset.
        workers: Parallel problems.
    """

    def __init__(self, cfg: Any, store: Any, level: str, problems: dict[str, Any]) -> None:
        """Builds the executors of the level as the ``execute`` stage does.

        Args:
            cfg: Configuration of the experiment with the execution environment of the level.
            store: Store of the artifacts read (``paths.artifacts`` of the cluster).
            level: Data level (``L1``, ``L2`` or ``L3``).
            problems: Problems with runnable tests, by key.
        """
        from bench.execution import sandbox as sandbox_mod
        from bench.pipeline.stage import Cell
        from bench.pipeline.stages.execute import ExecuteStage, max_workers

        self.stage = ExecuteStage(cfg)
        cell = Cell(source="canonical", level=level, language=LANGUAGE)
        self.sandbox = sandbox_mod.make_sandbox(cfg.execution)
        self.problems = problems
        plist = sorted(problems.values(), key=lambda p: p.problem_key)
        self.executors = self.stage._executors(_Ctx(store), cell, plist, self.sandbox)
        self.workers = max_workers(cfg, LANGUAGE)

    def run(self, samples: Sequence[Any]) -> dict[str, Any]:
        """Runs the samples and returns the final ``ExecutionRecord`` by ``sample_id``.

        The samples in ``TIMEOUT`` are repeated once, alone (ADR-007).

        Args:
            samples: Samples to run, as ``SampleToRun``.
        """
        by_problem: dict[str, list[Any]] = {}
        for sample in samples:
            by_problem.setdefault(sample.problem_key, []).append(sample)

        def one(key: str) -> list[Any]:
            """Runs the samples of one problem."""
            problem = self.problems[key]
            return list(self.executors[problem.dataset].run_problem(problem, by_problem[key]))

        first: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for records in pool.map(one, sorted(by_problem)):
                first.update({r.sample_id: r for r in records})
        final: dict[str, Any] = {}
        for sample in samples:
            record = first[sample.sample_id]
            retry = None
            if str(record.status) == "TIMEOUT":
                problem = self.problems[sample.problem_key]
                retry = self.executors[problem.dataset].run_problem(problem, [sample])[0]
                retry = retry.model_dump(mode="json")
            final[sample.sample_id] = self.stage._final(record.model_dump(mode="json"), retry)
        return final


def as_index(value: Any) -> int:
    """Returns the ``sample_index`` for the executor: 0 if missing (L1 has none; NaN after pandas).

    Args:
        value: ``sample_index`` of the item.
    """
    return 0 if value is None or pd.isna(value) else int(value)


def exec_rows(records: dict[str, Any]) -> pd.DataFrame:
    """Returns the table of the execution records, with fixed columns.

    Args:
        records: Final execution records by ``sample_id``.
    """
    rows = [r.model_dump(mode="json") for r in records.values()]
    columns = ["sample_id", "status", "n_tests", "n_passed", "duration_s", "first_attempt_status",
               "retry_status", "stderr_tail"]  # fmt: skip
    return pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)


def write_new(path: Path, table: pd.DataFrame) -> None:
    """Writes to a temporary file and renames it; stops if the destination exists.

    Args:
        path: Destination parquet.
        table: Items of a view or executions of the originals.

    Raises:
        FileExistsError: If the destination already exists.
    """
    if path.exists():
        raise FileExistsError(f"{path} exists: not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    table.to_parquet(tmp, index=False)
    if path.exists():
        raise FileExistsError(f"{path} exists: not overwritten (kept {tmp})")
    tmp.rename(path)


def check_out(out_dir: Path, artifacts: Path, dry_run: bool) -> None:
    """Checks that the output area is outside the artifacts and the only place the store can write.

    The second check (``WMB_WRITE_ROOT``) is skipped in the dry run.

    Args:
        out_dir: Output folder (``--out``).
        artifacts: Root of the artifact store, which is only read.
        dry_run: Whether nothing is written (dry run or report).

    Raises:
        ConfigError: If ``--out`` is inside the artifacts or ``WMB_WRITE_ROOT`` is not ``--out``.
    """
    from bench.domain.errors import ConfigError

    resolved = out_dir.resolve()
    if resolved == artifacts.resolve() or artifacts.resolve() in resolved.parents:
        raise ConfigError(f"--out {out_dir} is inside the artifacts {artifacts}")
    if dry_run:
        return
    root = os.environ.get(WRITE_ROOT_ENV)
    if not root or Path(root).resolve() != resolved:
        raise ConfigError(f"{WRITE_ROOT_ENV} must be set to --out ({out_dir}), found {root!r}")


def embed_detect_view(
    cfg: Any, store: Any, view: View, level: str, items: pd.DataFrame, run_root: Path
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Marks the human code with the message of the model of the view and detects it.

    Args:
        cfg: Configuration of the experiment with the execution environment of the level.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        view: Frozen view whose model gives message and threshold.
        level: Data level (``L1``, ``L2`` or ``L3``).
        items: Human-code items of the level, one row per sample.
        run_root: Folder of the work folders of the workers.

    Returns:
        One row per item with embedding and detection, and the seconds of every phase.
    """
    from bench.domain.models import CodeSample
    from bench.generation.decoding import neutral_settings
    from bench.generation.prompt_builder import PromptBuilder
    from bench.hpo.freeze import MAIN_KEY_ID
    from bench.pipeline.stages.attack import codebleu_distance
    from bench.pipeline.stages.calibrate import with_secondary
    from bench.pipeline.stages.detect import DetectStage, _clean
    from bench.pipeline.stages.generate_baseline import decoding_for
    from bench.pipeline.stages.watermark import make_adapter

    adapter = make_adapter(cfg, view.method)
    model = cfg.models_catalog[view.model_id]
    fields = list(CodeSample.model_fields)
    parents = [CodeSample.model_validate(_clean(r)) for r in items[fields].to_dict("records")]
    run_dir = run_root / level / view.method / view.model_id / view.cfg_hash
    times: dict[str, float] = {}

    start = time.perf_counter()
    embed = adapter.embed_from_code(parents, view.hp, model, MAIN_KEY_ID, run_dir / "embed")
    times["embed_s"] = time.perf_counter() - start
    found = {r.item_id: r for r in embed.worker.results} if embed.worker is not None else {}

    start = time.perf_counter()
    detect = DetectStage(cfg)
    prompts = PromptBuilder.from_config(cfg.prompt)
    problems = all_problems(store, level)
    inputs = [
        detect._input(adapter, model, prompts, problems, s, "positives") for s in embed.samples
    ]
    decoding = {**neutral_settings(decoding_for(cfg, level)), "torch_dtype": model.dtype}
    device = "cuda:0" if adapter.gpu_for_detect else "cpu"
    results = adapter.detect_codes(
        inputs, view.hp, model, MAIN_KEY_ID, decoding, run_dir / "detect", device
    )
    times["detect_s"] = time.perf_counter() - start

    start = time.perf_counter()
    rows = []
    for parent, marked, metrics, result in zip(
        parents, embed.samples, embed.metrics, results, strict=True
    ):
        worker = found.get(parent.sample_id)
        reason = None
        if worker is not None and str(worker.status) != "OK":
            reason = (worker.extra or {}).get("reason") or worker.error
        changed = marked.code != parent.code
        rows.append(
            {
                "sample_id": marked.sample_id,
                "parent_id": parent.sample_id,
                "problem_key": parent.problem_key,
                "dataset": parent.dataset,
                "sample_index": parent.sample_index,
                "embed_status": marked.embed_status,
                "embed_reason": None if reason is None else str(reason),
                "n_sites": metrics.get("n_sites"),
                "expected_message": marked.expected_message,
                "code": marked.code,
                "changed": changed,
                "codebleu_dist": (
                    codebleu_distance(parent.code, marked.code, LANGUAGE) if changed else 0.0
                ),
                "status": str(result.status),
                "score": result.score,
                "decoded_message": result.decoded_message,
                "bits_correct": adapter.bits_correct(result),
                "extra_json": json.dumps(dict(result.extra or {}), sort_keys=True),
            }
        )
    table = pd.DataFrame(rows)
    for name in adapter.secondary_scores:
        sec = with_secondary(table, adapter, name)
        table[f"score_{name}"] = sec["score"].to_numpy()
        table[f"status_{name}"] = sec["status"].to_numpy()
    times["codebleu_s"] = time.perf_counter() - start
    return table, times


def hits(
    table: pd.DataFrame, threshold: float, score: str = "score", status: str = "status"
) -> np.ndarray:
    """Returns the decision of the ``metrics`` stage (``bench.metrics.calibration.detected``).

    Args:
        table: Detections, one row per item, with score and status columns.
        threshold: Detection threshold; an item is detected if its score reaches it.
        score: Column of the score (``score_<name>`` for a secondary threshold).
        status: Column of the detection status.
    """
    from bench.metrics.calibration import detected

    embed = table["embed_status"] if "embed_status" in table else pd.Series([None] * len(table))
    return np.array(
        [
            detected(
                None if pd.isna(s) else float(s), str(st), None if pd.isna(e) else str(e), threshold
            )  # fmt: skip
            for s, st, e in zip(
                pd.to_numeric(table[score], errors="coerce"), table[status], embed, strict=True
            )
        ],
        dtype=bool,
    )


def _f(value: float) -> str:
    """Formats a value with 4 decimals, ``-`` if it is missing or NaN.

    Args:
        value: Rate, interval bound or mean to print.
    """
    return (
        "-" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:.4f}"
    )


def tpr_line(name: str, table: pd.DataFrame, hit: np.ndarray, seed: int, n_boot: int) -> str:
    """Returns the line of a TPR with the per-problem bootstrap CI.

    Args:
        name: Label of the line.
        table: Marked items, with ``problem_key``.
        hit: Detection decision of every item.
        seed: Seed of the per-problem bootstrap.
        n_boot: Number of bootstrap resamples (``detection.n_bootstrap``).
    """
    from bench.metrics.stats import ratio_interval

    k, n = int(hit.sum()), len(hit)
    if not n:
        return f"    {name:<34} -  0/0"
    low, high = ratio_interval(table.assign(hit=hit.astype(float)), "hit", seed, n_boot)
    return f"    {name:<34} {_f(k / n):>7}  [{_f(low)}, {_f(high)}]  {k}/{n}  cluster_bootstrap"


def fpr_line(name: str, hit: np.ndarray) -> str:
    """Returns the line of an FPR with the Clopper-Pearson CI.

    Args:
        name: Label of the line.
        hit: Detection decision of every unmarked item.
    """
    from bench.metrics.stats import clopper_pearson

    k, n = int(hit.sum()), len(hit)
    if not n:
        return f"    {name:<34} -  0/0"
    low, high = clopper_pearson(k, n)
    return f"    {name:<34} {_f(k / n):>7}  [{_f(low)}, {_f(high)}]  {k}/{n}  clopper_pearson"


def capacity_lines(
    table: pd.DataFrame, message_bits: int, tau: float, seed: int, n_boot: int
) -> list[str]:
    """Returns the capacity lines, as ``MetricsStage._capacity`` computes them.

    A failed detection counts as 0 bits; ``message_accuracy_detected`` is on the positives detected
    at the main threshold.

    Args:
        table: Marked items with their detection.
        message_bits: Bits of the message of the method.
        tau: Main threshold.
        seed: Seed of the per-problem bootstrap.
        n_boot: Number of bootstrap resamples (``detection.n_bootstrap``).
    """
    from bench.metrics.stats import ratio_interval, wilson

    bits = pd.to_numeric(table["bits_correct"], errors="coerce").fillna(0)
    bits = bits.where(table["status"] == "OK", 0)
    n = len(table)
    lines = []
    if not n:
        return ["    (no items)"]
    full = int((bits == message_bits).sum())
    lo, hi = wilson(full, n)
    lines.append(
        f"    {'message_accuracy':<34} {_f(full / n):>7}  [{_f(lo)}, {_f(hi)}]  {full}/{n}  wilson"
    )
    frac = table.assign(bit_frac=(bits / message_bits).to_numpy())
    lo, hi = ratio_interval(frac, "bit_frac", seed, n_boot)
    lines.append(
        f"    {'bit_accuracy':<34} {_f(float(frac['bit_frac'].mean())):>7}  [{_f(lo)}, {_f(hi)}]"
        f"  n={n}  cluster_bootstrap"
    )
    ok = int((table["embed_status"] == "OK").sum())
    lo, hi = wilson(ok, n)
    lines.append(
        f"    {'embedding_success_rate':<34} {_f(ok / n):>7}  [{_f(lo)}, {_f(hi)}]"
        f"  {ok}/{n}  wilson"
    )
    hit = hits(table, tau)
    n_hit = int(hit.sum())
    if n_hit:
        k = int((bits.to_numpy() == message_bits)[hit].sum())
        lo, hi = wilson(k, n_hit)
        lines.append(
            f"    {'message_accuracy_detected':<34} {_f(k / n_hit):>7}  [{_f(lo)}, {_f(hi)}]"
            f"  {k}/{n_hit}  wilson"
        )
    else:
        lines.append(f"    {'message_accuracy_detected':<34} -  (no detected positives)")
    return lines


def pass_rate(
    rows: pd.DataFrame, column: str, seed: int, n_boot: int
) -> tuple[float, float, float, int]:
    """Returns Pass@1 (mean per problem of the passed items) with the per-problem bootstrap CI.

    Args:
        rows: Items with ``problem_key`` and the outcome column.
        column: Boolean column of the outcome.
        seed: Seed of the per-problem bootstrap.
        n_boot: Number of bootstrap resamples (``detection.n_bootstrap``).

    Returns:
        Value, CI bounds and number of items.
    """
    from bench.metrics.uncertainty import ClusterBootstrap

    if rows.empty:
        return float("nan"), float("nan"), float("nan"), 0
    per = rows[column].astype(float).groupby(rows["problem_key"], sort=True).mean().to_numpy()
    low, high = ClusterBootstrap(seed, n_boot).mean_interval(per)
    return float(per.mean()), low, high, len(per)


def paired_delta(rows: pd.DataFrame, seed: int, n_boot: int) -> tuple[float, float, float]:
    """Returns the paired ΔPass@1 (marked − original) with the per-problem bootstrap CI.

    It is the mean per problem of the differences.

    Args:
        rows: Items with ``orig_pass`` and ``wm_pass``.
        seed: Seed of the per-problem bootstrap.
        n_boot: Number of bootstrap resamples (``detection.n_bootstrap``).
    """
    from bench.metrics.uncertainty import ClusterBootstrap

    if rows.empty:
        return float("nan"), float("nan"), float("nan")
    diff = rows["wm_pass"].astype(float) - rows["orig_pass"].astype(float)
    per = diff.groupby(rows["problem_key"], sort=True).mean().to_numpy()
    low, high = ClusterBootstrap(seed, n_boot).mean_interval(per)
    return float(per.mean()), low, high


def originals_lines(orig: pd.DataFrame, seed_of: Callable[[str], int], n_boot: int) -> list[str]:
    """Returns Pass@1 of the originals per dataset (a check) and how many fail, with the statuses.

    Args:
        orig: Executions of the originals, with problem and dataset.
        seed_of: Bootstrap seed of every metric name.
        n_boot: Number of bootstrap resamples (``detection.n_bootstrap``).
    """
    lines = []
    for dataset, group in [*sorted(orig.groupby("dataset")), ("ALL", orig)]:
        value, low, high, n_prob = pass_rate(group.assign(p=group["status"] == PASSED), "p",
                                             seed_of(f"pass_orig|{dataset}"), n_boot)  # fmt: skip
        failed = group[group["status"] != PASSED]
        states = dict(Counter(failed["status"].astype(str)))
        lines.append(
            f"    {dataset:<12} items {len(group):>5}  problems {n_prob:>4}  pass@1 {_f(value)} "
            f"[{_f(low)}, {_f(high)}]  originals failing {len(failed)} {states}"
        )
    return lines


def pass_lines(rows: pd.DataFrame, seed_of: Callable[[str], int], n_boot: int) -> list[str]:
    """Returns original and marked Pass@1 and paired ΔPass@1 per dataset.

    On all the items with tests and on the items whose original passes only.

    Args:
        rows: Items with tests, with ``orig_pass`` and ``wm_pass``.
        seed_of: Bootstrap seed of every metric name.
        n_boot: Number of bootstrap resamples (``detection.n_bootstrap``).
    """
    lines = []
    for dataset, group in [*sorted(rows.groupby("dataset")), ("ALL", rows)]:
        po = pass_rate(group, "orig_pass", seed_of(f"pass_orig|{dataset}"), n_boot)
        pw = pass_rate(group, "wm_pass", seed_of(f"pass_wm|{dataset}"), n_boot)
        d = paired_delta(group, seed_of(f"delta_pass|{dataset}"), n_boot)
        sub = group[group["orig_pass"]]
        ds = paired_delta(sub, seed_of(f"delta_pass_origpass|{dataset}"), n_boot)
        broken = int((~sub["wm_pass"]).sum())
        fixed = int((group["wm_pass"] & ~group["orig_pass"]).sum())
        lines.append(
            f"    {dataset:<12} items {len(group):>5}  pass@1 orig {_f(po[0])}  wm {_f(pw[0])} "
            f"[{_f(pw[1])}, {_f(pw[2])}]  delta {_f(d[0])} [{_f(d[1])}, {_f(d[2])}]"
        )
        lines.append(
            f"    {'':<12} orig passing {len(sub):>5}  delta {_f(ds[0])} [{_f(ds[1])}, {_f(ds[2])}]"
            f"  broken by marking {broken}  fixed by marking {fixed}"
        )
    return lines


def compare_lines(old: pd.DataFrame, new: pd.DataFrame, threshold: float) -> list[str]:
    """Returns the comparison with a previous run (same seed, same code).

    Embedding, marked code, score and decision at the main threshold must be identical.

    Args:
        old: Items of the view in the previous run.
        new: Items of the view in this run.
        threshold: Main threshold of the view.
    """
    a = old.set_index("sample_id")
    b = new.set_index("sample_id")
    if set(a.index) != set(b.index):
        return [f"  compare with previous run: DIFFERENT items ({len(a)} vs {len(b)})"]
    a = a.loc[b.index]
    checks = {
        "embed_status": (a["embed_status"].astype(str) == b["embed_status"].astype(str)),
        "code": (a["code"] == b["code"]),
        "detect_status": (a["status"].astype(str) == b["status"].astype(str)),
        "score": (a["score"].fillna(-1e9) == b["score"].fillna(-1e9)),
        "detected_main": pd.Series(
            hits(a.reset_index(), threshold) == hits(b.reset_index(), threshold), index=b.index
        ),
    }
    n = len(b)
    diff = {k: int((~v).sum()) for k, v in checks.items()}
    tpr_old, tpr_new = (
        int(hits(a.reset_index(), threshold).sum()),
        int(hits(b.reset_index(), threshold).sum()),
    )
    verdict = "IDENTICAL" if not any(diff.values()) else "DIFFERENT"
    lines = [
        f"  compare with previous run: {verdict}  (differences per field over {n} items: {diff})",
        f"    tpr main previous {tpr_old}/{n}  now {tpr_new}/{n}",
    ]
    if verdict == "DIFFERENT":
        keys = sorted({k for v in checks.values() for k in v.index[~v]})[:10]
        lines.append(f"    first differing sample_ids: {keys}")
    return lines


def embed_lines(table: pd.DataFrame) -> list[str]:
    """Returns the embedding lines: statuses, reasons, sites, changed code and 1 − CodeBLEU.

    Args:
        table: Items of a view.
    """
    n = len(table)
    statuses = dict(Counter(table["embed_status"].astype(str)))
    reasons = dict(
        Counter(table.loc[table["embed_status"] != "OK", "embed_reason"].astype(str)).most_common(8)
    )
    sites = pd.to_numeric(table["n_sites"], errors="coerce")
    changed = int(table["changed"].sum())
    marked = table[table["embed_status"].isin(["OK", "PARTIAL"])]
    lines = [
        f"    embed status {statuses}  (n={n})",
        f"    reasons (not OK, top 8) {reasons}",
        f"    n_sites mean {_f(float(sites.mean()))}  median {_f(float(sites.median()))}  "
        f"zero {int((sites == 0).sum())}  missing {int(sites.isna().sum())}",
        f"    code changed {changed}/{n}",
        f"    1-CodeBLEU mean all {_f(float(table['codebleu_dist'].mean()))}  "
        f"OK+PARTIAL {_f(float(marked['codebleu_dist'].mean()) if len(marked) else float('nan'))}  "
        f"(n={len(marked)})",
    ]
    by = table.assign(
        group=table["dataset"].astype(str) + np.where(table["has_tests"], "", "_no_tests")
    )
    for group, part in sorted(by.groupby("group")):
        lines.append(
            f"    {group:<20} n {len(part):>5}"
            f"  status {dict(Counter(part['embed_status'].astype(str)))}"
        )
    return lines


BASE_OVERRIDES = ("paths=cluster", "stage=detect", "splits=[test]",
                  "detection.threshold_levels=[L1,L2]")  # fmt: skip


def level_overrides(level: str, wmb: str) -> tuple[str, ...]:
    """Returns the execution overrides of the cells of the level, taken from ``bench.chains``.

    On L3 the image ``sandbox_l3`` with the dependencies of the ClassEval tests (ADR-016).

    Args:
        level: Data level (``L1``, ``L2`` or ``L3``).
        wmb: Root of the data on the cluster.
    """
    from bench.chains import _image

    return _image(wmb) if level == "L3" else ()


def load_level(level: str | None) -> Any:
    """Returns the configuration with the execution environment of the cells of the level.

    Args:
        level: Data level (the base configuration if ``None``).
    """
    from bench.config.builder import load_experiment

    base = load_experiment(list(BASE_OVERRIDES))
    if level is None:
        return base
    extra = level_overrides(level, str(base.paths.wmb))
    return load_experiment([*BASE_OVERRIDES, *extra]) if extra else base


def load(args: argparse.Namespace) -> tuple[Any, Any]:
    """Returns the base configuration and the store of the artifacts (``--artifacts`` if given).

    Args:
        args: Command-line arguments.
    """
    from bench.store.artifact_store import ArtifactStore

    cfg = load_level(None)
    return cfg, ArtifactStore(Path(args.artifacts or cfg.paths.artifacts))


def canonical_image_hashes(store: Any, level: str) -> set[str]:
    """Returns the hashes of the images with which the canonical solutions of the level were run.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        level: Data level (``L1``, ``L2`` or ``L3``).
    """
    from bench.pipeline.stage import Cell
    from bench.pipeline.stages.execute import execution_ref

    table = store.read_table(
        execution_ref(Cell(source="canonical", level=level, language=LANGUAGE))
    )
    return set(table["sandbox_image_hash"].astype(str))


def check_image(cfg: Any, store: Any, level: str) -> str:
    """Checks that the image of the level configuration is that of the stored canonical runs.

    That is the same sandbox as the cells; otherwise STOP.

    Args:
        cfg: Configuration of the experiment with the execution environment of the level.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        level: Data level (``L1``, ``L2`` or ``L3``).

    Returns:
        The hash of the image.

    Raises:
        ConfigError: If the image differs from that of the canonical solutions.
    """
    from bench.domain.errors import ConfigError
    from bench.execution.sandbox import ApptainerSandbox

    ex = cfg.execution
    image = ApptainerSandbox(ex).image_hash if ex.sandbox == "apptainer" else "local"
    expected = canonical_image_hashes(store, level)
    same = expected == {image}
    out(f"  execution image {ex.image_sif}  sha256 {image}")
    out(f"  canonical execution of {level} in the store: images {sorted(expected)}  same: {same}")
    if not same:
        raise ConfigError(
            f"{level}: execution image {image} differs from the canonical cells {sorted(expected)}"
        )
    return image


def canonical_mismatch(
    items: pd.DataFrame,
    orig: pd.DataFrame,
    canonical_exec: pd.DataFrame,
    canonical_codes: dict[str, str],
) -> list[tuple[str, str, str]]:
    """Returns the originals equal to a canonical solution that passes in the store but fail here.

    The canonical solution passes in all its repetitions. Every entry is (problem_key, status,
    stderr tail); an empty list means consistent.

    Args:
        items: Human-code items of the level, one row per sample.
        orig: Executions of the originals.
        canonical_exec: Executions of the canonical solutions in the store.
        canonical_codes: Canonical solution by problem key.
    """
    passed = canonical_exec.groupby("problem_key")["status"].agg(
        lambda s: bool((s == PASSED).all())
    )
    status = orig.set_index("sample_id")
    bad = []
    for row in items.itertuples():
        key = str(row.problem_key)
        if row.sample_id not in status.index or not passed.get(key, False):
            continue
        if canonical_codes.get(key) != row.code:
            continue
        got = str(status.loc[row.sample_id, "status"])
        if got != PASSED:
            raw = status.loc[row.sample_id].get("stderr_tail")
            tail = ("" if raw is None or pd.isna(raw) else str(raw)).strip().splitlines()
            bad.append((key, got, tail[-1] if tail else ""))
    return bad


def check_against_canonical(
    store: Any, level: str, items: pd.DataFrame, orig: pd.DataFrame, executor: Any
) -> None:
    """Stops if an original identical to its canonical solution fails while the canonical passes.

    That would mean an execution environment different from that of the cells.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        level: Data level (``L1``, ``L2`` or ``L3``).
        items: Human-code items of the level, one row per sample.
        orig: Executions of the originals.
        executor: Executor of the level, for the canonical solutions.

    Raises:
        ConfigError: If an original fails although its canonical solution passes.
    """
    from bench.domain.errors import ConfigError
    from bench.pipeline.stage import Cell
    from bench.pipeline.stages.execute import execution_ref

    ref = execution_ref(Cell(source="canonical", level=level, language=LANGUAGE))
    canonical_exec = store.read_table(ref)
    codes = {
        key: executor.executors[p.dataset].canonical(p) for key, p in executor.problems.items()
    }
    same = sum(codes.get(str(r.problem_key)) == r.code for r in items.itertuples())
    bad = canonical_mismatch(items, orig, canonical_exec, codes)
    out(f"  originals identical to the canonical: {same}; passing in the store but not here: "
        f"{len(bad)}")  # fmt: skip
    if bad:
        for key, got, tail in bad:
            out(f"    STOP {key}: {got}  {tail}")
        raise ConfigError(f"{level}: {len(bad)} originals fail although the canonical passes")


def git_head() -> str:
    """Returns the short commit of the repository and its count of changed files, or ``unknown``."""
    repo = Path(__file__).resolve().parent.parent
    try:

        def git(*cmd: str) -> str:
            """Runs a Git command in the repository and returns its output."""
            done = subprocess.run(
                ["git", *cmd], cwd=repo, capture_output=True, text=True, check=True
            )
            return done.stdout

        head = git("rev-parse", "--short=12", "HEAD").strip()
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{head} dirty={len(dirty.splitlines())}"


def header(cfg: Any, views: list[View], args: argparse.Namespace) -> None:
    """Prints the header: commit, seeds, output area, executor settings and frozen views.

    Args:
        cfg: Configuration of the experiment with the execution environment of the level.
        views: Frozen views checked on the test split.
        args: Command-line arguments.
    """
    ex = cfg.execution
    out(f"# P7.b human code  {time.strftime('%Y-%m-%dT%H:%M:%S')}  HEAD {git_head()}")
    out(
        f"global_seed {cfg.global_seed}  n_bootstrap {cfg.detection.n_bootstrap}"
        f"  language {LANGUAGE}  split {SPLIT}"
    )
    root = os.environ.get(WRITE_ROOT_ENV)
    note = "  (not needed: dry run/report write nothing)" if args.dry_run or args.report else ""
    out(f"out {args.out}  {WRITE_ROOT_ENV}={root!r}{note}  limit {args.limit}")
    out(f"executor: timeouts_s {dict(ex.timeouts_s)}  compile_timeout_s {ex.compile_timeout_s}  "
        f"mem_mb {dict(ex.mem_mb)}  evalplus {ex.evalplus.model_dump(mode='json')}  "
        f"sandbox {ex.sandbox}  node_local {ex.node_local}  max_workers(cfg) {ex.max_workers}  "
        "TIMEOUT retried once alone (ADR-007)")  # fmt: skip
    out(
        "## frozen views (check_frozen OK; threshold not provisional, config_hash and sha256"
        " = freeze record)"
    )
    for v in views:
        sec = "  ".join(f"{n} {t:g}" for n, t in v.secondary.items())
        out(
            f"  {v.name()}: threshold {v.threshold:g}  secondary {sec}"
            f"  score>={THEORETICAL_THRESHOLD:g}"
        )
        out(f"      {v.threshold_path}  sha256 {v.threshold_sha256} (verified)")


def level_plan(
    cfg: Any, store: Any, views: list[View], level: str, args: argparse.Namespace
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, str]]:
    """Returns the items of the level after printed checks: counts, tests, D41, identity with P6.

    Args:
        cfg: Configuration of the experiment with the execution environment of the level.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        views: Frozen views checked on the test split.
        level: Data level (``L1``, ``L2`` or ``L3``).
        args: Command-line arguments.

    Returns:
        Items, test problems and problems excluded from Pass@1.

    Raises:
        ConfigError: If the P6 ``neg_human`` of a view has different items.
    """
    from bench.domain.errors import ConfigError

    items = human_table(cfg, store, level)
    out(f"## level {level}")
    check_image(cfg, store, level)
    for line in human_sources(cfg, store, level):
        out(f"  source {line}")
    problems = test_problems(store, level)
    excluded = pass1_excluded(cfg, level)
    items = items.assign(has_tests=with_tests(items, problems, excluded).to_numpy())
    out(
        f"  items (split {SPLIT}) {len(items)}"
        f"  by dataset {dict(Counter(items['dataset'].astype(str)))}"
    )
    out(f"  with tests (Pass@1) {int(items['has_tests'].sum())}  by dataset "
        f"{dict(Counter(items.loc[items['has_tests'], 'dataset'].astype(str)))}")  # fmt: skip
    if excluded:
        n_ex = int(items["problem_key"].isin(set(excluded)).sum())
        out(f"  excluded from Pass@1 (D41): {n_ex} items {sorted(excluded)}")
    ids = set(items["sample_id"])
    for v in views:
        full = p6_neg_human(store, v, level)
        neg = level_subset(full, level)
        same = set(neg["sample_id"]) == ids
        out(
            f"  P6 neg_human {v.method}/{v.label}/{v.model_id}: {len(full)} rows,"
            f" of the level datasets {len(neg)}, same sample_ids: {same}"
        )
        if not same:
            raise ConfigError(f"{level}: P6 neg_human of {v.name()} has different items")
    if level == "L3":
        from bench.domain.enums import Language
        from bench.pipeline.stages.prepare_data import native_ref

        n_ce = int((items["dataset"] == "classeval").sum())
        out(
            f"  ClassEval count: {n_ce} = rows with split {SPLIT} and dataset classeval in "
            f"{native_ref(Language(LANGUAGE), level).path}; same sample_ids as the classeval rows "
            "of the P6 neg_human detection (fpr_human|classeval)"
        )
    if args.limit:
        items = limit_items(items, args.limit)
        out(
            f"  --limit {args.limit}: {len(items)} items"
            f" {dict(Counter(items['dataset'].astype(str)))}"
        )
    return items, problems, excluded


def run_originals(
    cfg: Any, store: Any, level: str, problems: dict[str, Any], tested: pd.DataFrame, path: Path
) -> LevelExecutor | None:
    """Runs the originals with tests once per level and writes them after the canonical check.

    If the file already exists it is reused (no executor).

    Args:
        cfg: Configuration of the experiment with the execution environment of the level.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        level: Data level (``L1``, ``L2`` or ``L3``).
        problems: Test problems with runnable tests, by key.
        tested: Items with tests.
        path: File of the executions of the originals.

    Returns:
        The executor of the level, or ``None`` if the file already existed.
    """
    from bench.execution.executors import SampleToRun

    if path.exists():
        out(f"  originals: {path} exists, reused")
        return None
    start = time.perf_counter()
    executor = LevelExecutor(cfg, store, level, problems)
    out(f"  executor workers {executor.workers}  sandbox image {executor.sandbox.image_hash}")
    samples = [SampleToRun(r.sample_id, r.problem_key, as_index(r.sample_index), r.code)
               for r in tested.itertuples()]  # fmt: skip
    table = exec_rows(executor.run(samples))
    check_against_canonical(store, level, tested, table, executor)  # before writing
    write_new(path, table)
    out(f"  originals executed: {len(table)} in {time.perf_counter() - start:.1f}s")
    return executor


def run_level(
    cfg: Any, store: Any, views: list[View], level: str, args: argparse.Namespace
) -> None:
    """Marks, detects and runs every view of the level that is not written yet.

    Args:
        cfg: Configuration of the experiment with the execution environment of the level.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        views: Frozen views checked on the test split.
        level: Data level (``L1``, ``L2`` or ``L3``).
        args: Command-line arguments.
    """
    from bench.execution.executors import SampleToRun

    items, problems, _ = level_plan(cfg, store, views, level, args)
    root = Path(args.out)
    tested = items[items["has_tests"]]
    orig_path = root / level / ORIGINALS_FILE
    executor = run_originals(cfg, store, level, problems, tested, orig_path)
    orig = pd.read_parquet(orig_path).set_index("sample_id")
    for v in views:
        path = v.folder(root, level) / VIEW_FILE
        if path.exists():
            out(f"  {v.name()}: {path} exists, skipped")
            continue
        table, times = embed_detect_view(cfg, store, v, level, items, root / "_runs")
        table["has_tests"] = items["has_tests"].to_numpy()
        start = time.perf_counter()
        exec_status = [None] * len(table)
        inherited = [False] * len(table)
        to_run = []
        for i, (row, parent) in enumerate(zip(table.itertuples(), items.itertuples(), strict=True)):
            if not row.has_tests:
                continue
            if not row.changed:
                exec_status[i] = str(orig.loc[row.parent_id, "status"])
                inherited[i] = True
            else:
                to_run.append(
                    (
                        i,
                        SampleToRun(
                            row.sample_id, row.problem_key, as_index(parent.sample_index), row.code
                        ),
                    )
                )
        if to_run:
            if executor is None:
                executor = LevelExecutor(cfg, store, level, problems)
            records = executor.run([s for _, s in to_run])
            for i, sample in to_run:
                exec_status[i] = str(records[sample.sample_id].status)
        table["exec_status"] = exec_status
        table["exec_inherited"] = inherited
        times["exec_s"] = time.perf_counter() - start
        write_new(path, table)
        timing = "  ".join(f"{k} {t:.1f}" for k, t in times.items())
        out(
            f"  {v.name()}: {len(table)} items, executed {len(to_run)},"
            f" inherited {sum(inherited)}  {timing}"
        )
        if args.limit:
            full = len(human_table(cfg, store, level))
            total = sum(times.values())
            out(
                f"      time per item {total / len(table):.2f}s -> full level ({full} items)"
                f" ~ {total / len(table) * full / 60:.0f} min for this view"
            )


def compare_view(args: argparse.Namespace, v: View, level: str, table: pd.DataFrame) -> None:
    """With ``--compare-with``, compares the view with that of the previous run.

    Args:
        args: Command-line arguments.
        v: Frozen view.
        level: Data level (``L1``, ``L2`` or ``L3``).
        table: Items of the view in this run.
    """
    if not getattr(args, "compare_with", None):
        return
    old = v.folder(Path(args.compare_with), level) / VIEW_FILE
    if not old.exists():
        out(f"  compare: {old} missing")
        return
    for line in compare_lines(pd.read_parquet(old), table, v.threshold):
        out(line)


# Prints the report of the level: originals, then embedding, detection, capacity and Pass@1 of
# every view. No docstring here: one more statement would exceed the PLR0915 limit of 50.
def report_level(
    cfg: Any, store: Any, views: list[View], level: str, args: argparse.Namespace
) -> None:
    from bench.metrics.uncertainty import bootstrap_seed
    from bench.pipeline.stages.calibrate import with_secondary
    from bench.pipeline.stages.watermark import make_adapter

    root = Path(args.out)
    orig_path = root / level / ORIGINALS_FILE
    out(f"## report {level}")
    if not orig_path.exists():
        out(f"  {orig_path} missing: run the level first")
        return
    n_boot = cfg.detection.n_bootstrap
    items, _, _ = level_plan(cfg, store, views, level, args)
    orig = pd.read_parquet(orig_path)
    meta = items.set_index("sample_id")[["problem_key", "dataset"]]
    orig = orig.join(meta, on="sample_id")

    def seed_of_base(view_key: str) -> Callable[[str], int]:
        return lambda metric: bootstrap_seed(
            cfg.global_seed, metric, f"p7b|{view_key}|{level}|{LANGUAGE}|{SPLIT}"
        )

    out("  originals (unmarked human code) Pass@1 by dataset (control):")
    for line in originals_lines(orig, seed_of_base("originals"), n_boot):
        out(line)
    orig_pass = orig.set_index("sample_id")["status"].eq(PASSED)
    for v in views:
        path = v.folder(root, level) / VIEW_FILE
        out(f"### {v.name()}  level {level}")
        if not path.exists():
            out(f"  {path} missing")
            continue
        adapter = make_adapter(cfg, v.method)
        seed_of = seed_of_base(f"{v.method}|{v.model_id}|{v.cfg_hash}")
        table = pd.read_parquet(path)
        out("  embedding:")
        for line in embed_lines(table):
            out(line)
        compare_view(args, v, level, table)
        neg = p6_neg_human(store, v, level)
        neg = neg[neg["sample_id"].isin(set(table["parent_id"]))]
        out("  detection: TPR on marked human code; FPR on the same code unmarked (P6 neg_human)")
        out(
            tpr_line(
                f"tpr main >= {v.threshold:g}",
                table,
                hits(table, v.threshold),
                seed_of("tpr"),
                n_boot,
            )
        )
        out(fpr_line("fpr_human main (P6)", hits(neg, v.threshold)))
        for name, tau in v.secondary.items():
            sec_hit = hits(table, tau, f"score_{name}", f"status_{name}")
            out(tpr_line(f"tpr {name} >= {tau:g}", table, sec_hit, seed_of(f"tpr_{name}"), n_boot))
            out(fpr_line(f"fpr_human {name} (P6)", hits(with_secondary(neg, adapter, name), tau)))
        theo_hit = hits(table, THEORETICAL_THRESHOLD)
        theo_name = f"tpr score >= {THEORETICAL_THRESHOLD:g}"
        out(tpr_line(theo_name, table, theo_hit, seed_of("tpr_theoretical"), n_boot))
        out(
            fpr_line(
                f"fpr_human score >= {THEORETICAL_THRESHOLD:g} (P6)",
                hits(neg, THEORETICAL_THRESHOLD),
            )
        )
        main_hit = hits(table, v.threshold)
        groups = table["dataset"].astype(str) + np.where(table["has_tests"], "", "_no_tests")
        for dataset, part in sorted(table.assign(hit=main_hit).groupby(groups)):
            out(f"      tpr main {dataset:<20} {int(part['hit'].sum())}/{len(part)}")
        out("  capacity (24-bit message of the view's model):")
        for line in capacity_lines(
            table, int(adapter.message_bits), v.threshold, seed_of("bit_accuracy"), n_boot
        ):
            out(line)
        tested = table[table["has_tests"]].copy()
        tested["orig_pass"] = tested["parent_id"].map(orig_pass).astype(bool)
        tested["wm_pass"] = tested["exec_status"].eq(PASSED)
        out(f"  Pass@1 (items with tests; executed {int((~tested['exec_inherited']).sum())}, "
            f"inherited from the original {int(tested['exec_inherited'].sum())}):")  # fmt: skip
        for line in pass_lines(
            tested[["problem_key", "dataset", "orig_pass", "wm_pass"]], seed_of, n_boot
        ):
            out(line)


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the dry run, the level or its report and returns 0.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--level", default="all", choices=[*LEVELS, "all"])
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help="labels or config hashes (default: all frozen ones)",
    )
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--artifacts", default=None)
    parser.add_argument("--limit", type=int, default=None, help="items per level (trial)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument(
        "--compare-with",
        default=None,
        help="area of a previous run: embedding and detection must be identical",
    )
    args = parser.parse_args(argv)
    cfg, store = load(args)
    check_out(Path(args.out), Path(store.root), args.dry_run or args.report)
    views = frozen_views(cfg, store, args.configs)
    header(cfg, views, args)
    levels = LEVELS if args.level == "all" else (args.level,)
    if args.dry_run:
        for level in levels:
            items, problems, _ = level_plan(load_level(level), store, views, level, args)
            n_test = int(items["has_tests"].sum())
            out(f"  plan: {len(views)} views x {len(items)} items = {len(views) * len(items)} "
                f"embeddings and detections; originals to execute {n_test}; marked to execute "
                f"<= {len(views) * n_test} (unchanged codes inherit the original)")  # fmt: skip
            for v in views:
                path = v.folder(Path(args.out), level) / VIEW_FILE
                out(f"    {v.name()}: {'exists (would skip)' if path.exists() else 'to do'}")
        out("## dry run: nothing written, no worker, no execution")
        return 0
    if args.level == "all":
        parser.error("--level L1|L2|L3 is required without --dry-run")
    lcfg = load_level(args.level)  # execution environment of the cells of the level
    if args.report:
        report_level(lcfg, store, views, args.level, args)
        return 0
    run_level(lcfg, store, views, args.level, args)
    report_level(lcfg, store, views, args.level, args)
    out("## done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
