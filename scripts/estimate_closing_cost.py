"""Overall estimate of the closing (phase 3 of ``M13_M14_plan.md``): GPU and CPU hours, real days.

The hours are those of the missing steps, per method and level.

Usage (with bench-core, login node, no job; a few minutes to read the manifests):
    python scripts/estimate_closing_cost.py | tee docs/milestone_logs/M13_closing_cost.txt
    python scripts/estimate_closing_cost.py --methods mcss multimark   # P6 of the post-hoc only
    python scripts/estimate_closing_cost.py --only stone/L1/T1.6/ --only stone/L1/T2.5/   # P7.a
    (a new file: do not overwrite a log already committed; if it exists, use another name)

P6 and P7.a are phases of ``PIPELINE_metodo.md``, the specification of the MultiMark library. P7.a
(ADR-018 §5): ``--only`` as in ``scripts/chains.py``; the GPU of the steps of the five methods
follows the per-method rule of ``resources.gpu_methods_by_stage`` (the detection of ACW is on CPU,
that of STONE and MCGMark on GPU). T1.6 and T2.5 were never run by these methods: the detection uses
the seconds per row of the detection without an attack of the same method and the rows per problem
of the other methods (post-hoc), so for T2.5 (longer code) the estimate is low, especially for ACW
(Sourcery).

Post-hoc methods ``mcss`` and ``multimark`` (P6, ``PIPELINE_metodo.md`` v1.3.16): the test cells are
planned with the hashes of the registry ``configs/freeze/posthoc.yaml`` also before the freeze
(``CellPlanner`` with ``posthoc_guard=False``, read only); in L3 only the ClassEval problems count
(``posthoc_datasets``); their steps are on GPU only if the step says so (perplexity,
``adversarial_unixcoder``, T2.2), because the embedding with the static proposer runs on CPU. The
times come from the development cells of the two methods (P4) and, for the attacks they never ran
(T2.2 and the other L1 attacks), from the other methods.

Method:

- **missing steps**: those of the chains (``bench.chains.all_steps``) with outputs missing from the
  real artifacts; of the plannable cells only those without outputs count; the SWEET cells on the
  test split (not yet frozen) are planned without the frozen configuration;
- **measured times**: from the manifests of the real artifacts, per cell ``finished_at -
  started_at`` (from the first start to the last end of the outputs of the cell) and rows produced.
  For every cell to do the median of the cells already done with the same stage, method, model,
  language, attack and source is used, in the order: same level and split, same level, L1 test, any
  (T2.4k uses the times of T2.4). For SWEET, outside the development split, there are only the times
  of the sweep (median of the configurations): for Qwen the fixed-node pilot
  (``M13_sweet_timing.txt``) gives lower times, so the SWEET estimate is high;
- **expected rows**: rows per problem of the reference cell for the problems of the cell to do; in
  the detection without an attack the human negatives of the level are added apart (``rows =
  (rows_ref - humans_ref) / problems_ref * problems + humans``). The stages of metrics, thresholds,
  selection and freeze count as the median of one of their cells;
- **real days**: per owner, the maximum between (a) the job hours divided by the 10 slots
  (MaxSubmit) and (b) the critical path of the dependencies, with every step divided among its jobs.
  They do not include the wait in the queue (gpuq, aiq), which must be added.

Attributes:
    BASE: Base Hydra overrides.
    SKIP_DIRS: Folders of the artifacts whose manifests are not read.
    FLAT: Short stages, timed per cell and not per row.
    HUMAN: Detection stages that also detect the human negatives of the level.
    DETECT_LIKE: Detection stages that fall back on the detection without an attack.
    ATTACK_PROXY: Attack whose times stand in for another one.
    LEVELS: Data levels in the table per method and level.
    LEVEL_FILTERS: Level filters of the times, from the strictest.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from bench.chains import MAX_JOBS, OWNERS, POSTHOC, Step, all_steps, sourcery_token_warning
from bench.config.builder import load_experiment
from bench.config.resources import ResourceClass
from bench.domain.enums import Language
from bench.domain.errors import BenchError
from bench.pipeline.stage import Cell, CellPlanner
from bench.pipeline.stages.prepare_data import native_ref, problems_ref
from bench.registry import STAGES
from bench.store.artifact_store import ArtifactStore

BASE = ["paths=cluster"]
SKIP_DIRS = {"_runs", "_slurm", "data", "smoke"}
FLAT = ("metrics", "calibrate", "tune", "freeze")
HUMAN = {"detect", "detect_k2"}
DETECT_LIKE = {"detect", "detect_k2", "detect_attack_control"}
ATTACK_PROXY = {"T2.4k": "T2.4"}
LEVELS = ("L1", "L2", "L3")


@dataclass
class Measured:
    """A cell already done: seconds, rows produced and coordinates.

    Attributes:
        stage: Name of the stage of the cell (for example ``detect``).
        cell: Fields of the cell, from the manifest.
        seconds: Time from the first start to the last end of the outputs of the round.
        rows: Rows produced by the round.
    """

    stage: str
    cell: dict[str, Any]
    seconds: float
    rows: int


def _time(value: str) -> datetime:
    """Parses an ISO timestamp of a manifest (``Z`` accepted).

    Args:
        value: Timestamp of the manifest.
    """
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def scan(root: Path) -> list[Measured]:
    """Returns the cells done from the manifests, merging the outputs of the same round of a cell.

    A round is identified by the same start. A cell can have outputs written in different rounds
    (for example the thresholds of calibrate, one per configuration of the sweep): every round
    counts apart, from its start to its last end.

    Args:
        root: Root of the real artifacts.
    """
    spans: dict[tuple[str, str, str], list[Any]] = {}
    seen = 0
    for top in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in SKIP_DIRS):
        for path in top.rglob("*.manifest.json"):
            seen += 1
            if seen % 5000 == 0:
                progress(f"{seen} manifest letti ({top.name})")
            try:
                m = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not m.get("finished_at") or m.get("status") not in (None, "complete"):
                continue
            key = (str(m["stage"]), json.dumps(m.get("cell") or {}, sort_keys=True),
                   str(m["started_at"]))  # fmt: skip
            start, end = _time(m["started_at"]), _time(m["finished_at"])
            rows = int(m.get("n_rows_out") or 0)
            if key in spans:
                s = spans[key]
                s[0], s[1], s[2] = min(s[0], start), max(s[1], end), s[2] + rows
            else:
                spans[key] = [start, end, rows]
    return [
        Measured(stage, json.loads(cell), (s[1] - s[0]).total_seconds(), s[2])
        for (stage, cell, _), s in spans.items()
        if s[1] > s[0]
    ]


class Counts:
    """Problems and human negatives per (level, language, split), read once.

    Attributes:
        store: Store of the artifacts read.
    """

    def __init__(self, store: ArtifactStore) -> None:
        """Initializes the counts with an empty cache.

        Args:
            store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        """
        self.store = store
        self._cache: dict[tuple[str, str, str, tuple[str, ...] | None], tuple[int, int]] = {}

    def get(
        self,
        level: str | None,
        lang: str | None,
        split: str | None,
        datasets: tuple[str, ...] | None = None,
    ) -> tuple[int, int]:
        """Returns the problems and the human negatives of the level.

        The problems only of ``datasets``, if given; the human negatives all of them.

        Args:
            level: Data level (``0, 0`` if ``None``).
            lang: Language (``0, 0`` if ``None``).
            split: Split (``test`` if ``None``).
            datasets: Datasets of the problems to count (all if ``None``).
        """
        if level is None or lang is None:
            return 0, 0
        key = (level, lang, split or "test", datasets)
        if key not in self._cache:
            self._cache[key] = (
                self._count(problems_ref(Language(lang), level), key[2], datasets),
                self._count(native_ref(Language(lang), level), key[2]),
            )
        return self._cache[key]

    def _count(self, ref: Any, split: str, datasets: tuple[str, ...] | None = None) -> int:
        """Counts the rows of a table in the split (0 if the table is missing).

        Only the rows of ``datasets``, if given.

        Args:
            ref: Reference of the problems or natives table.
            split: Split whose rows are counted (``dev`` or ``test``).
            datasets: Datasets to keep (all if ``None``).
        """
        if not self.store.exists(ref):
            return 0
        table = self.store.read_table(ref)
        if datasets is not None and "dataset" in table.columns:
            table = table[table["dataset"].isin(datasets)]
        return int((table["split"] == split).sum()) if "split" in table.columns else len(table)


def cell_datasets(cell: Cell) -> tuple[str, ...] | None:
    """Returns the datasets of the problems of a cell to do (``None``: all).

    In L3 the post-hoc methods use ClassEval only (P6).

    Args:
        cell: Cell planned for the step and still without outputs.
    """
    return ("classeval",) if cell.method in POSTHOC and cell.level == "L3" else None


def _coords(stage: str, cell: dict[str, Any], method: bool = True) -> tuple[Any, ...]:
    """Returns the coordinates of the times (``method=False``: without the method, for fallbacks).

    Args:
        stage: Name of the stage of the cell (for example ``detect``).
        cell: Fields of the cell, as recorded in the manifest.
        method: Whether the method is part of the coordinates.
    """
    attack = str(cell.get("attack_id") or "") or None
    return (stage, cell.get("method") if method else "*", cell.get("model_id"),
            cell.get("language"), (ATTACK_PROXY.get(attack, attack) if attack else None),
            cell.get("source"))  # fmt: skip


LEVEL_FILTERS: tuple[tuple[str, Any], ...] = (
    ("same level/split", lambda c, t: c.get("level") == t.level and c.get("split") == t.split),
    ("same level", lambda c, t: c.get("level") == t.level),
    ("L1 test", lambda c, t: c.get("level") == "L1" and c.get("split") == "test"),
    ("any", lambda c, t: True),
)


class Rates:
    """Seconds per row and rows per problem of the cells done, with the fallbacks.

    The two quantities are looked up separately, in this order:

    - **seconds per row**: same method; for the detections (after an attack, second key, control)
      the detection without an attack of the same method (the cost is that of the detector); then
      the other methods (attacks, execution and classifiers do not depend on the method);
    - **rows per problem**: same method, then the other methods (how many variants an attack
      produces does not depend on the method).

    Attributes:
        counts: Problems and human negatives per level, language and split.
        by: Cells done by coordinates, with and without the method.
        flat: Seconds of the cells done per stage, for the short stages.
    """

    def __init__(self, measured: list[Measured], counts: Counts) -> None:
        """Indexes the cells done that produced rows.

        Args:
            measured: Cells done (:func:`scan`).
            counts: Problems and human negatives per level, language and split.
        """
        self.counts = counts
        self.by: dict[tuple[Any, ...], list[Measured]] = defaultdict(list)
        self.flat: dict[str, list[float]] = defaultdict(list)
        for m in measured:
            if m.rows <= 0:
                continue
            self.by[_coords(m.stage, m.cell)].append(m)
            self.by[_coords(m.stage, m.cell, method=False)].append(m)
            self.flat[m.stage].append(m.seconds)

    def seconds(self, stage: str, cell: Cell) -> tuple[float, str] | None:
        """Returns the estimated seconds of a cell to do and their source (``None``: no time).

        Args:
            stage: Name of the stage of the cell (for example ``detect``).
            cell: Cell planned for the step and still without outputs.
        """
        if stage.startswith(FLAT):
            values = self.flat.get(stage)
            return (statistics.median(values), "cell median") if values else None
        target = cell.as_dict()
        own = self.by.get(_coords(stage, target), [])
        others = self.by.get(_coords(stage, target, method=False), [])
        row_sources = [("", own)]
        if stage in DETECT_LIKE:
            clean = {**target, "attack_id": None, "source": None}
            row_sources.append(("detect", self.by.get(_coords("detect", clean), [])))
        row_sources.append(("other methods", others))
        per_row = self._first(cell, row_sources, self._per_row)
        per_problem = self._first(cell, [("", own), ("other methods", others)],
                                  lambda m: self._per_problem(stage, cell, m))  # fmt: skip
        if per_row is None or per_problem is None:
            return None
        p, h = self.counts.get(cell.level, cell.language, cell.split, cell_datasets(cell))
        rows = per_problem[0] * p + (h if self._human(stage, cell) else 0)
        label = per_row[1] if per_row[1] == per_problem[1] else f"{per_row[1]} | {per_problem[1]}"
        return per_row[0] * rows, label

    def _first(
        self, cell: Cell, sources: list[tuple[str, list[Measured]]], value: Any
    ) -> tuple[float, str] | None:
        """Returns the median of the first source with values, with the strictest level filter.

        Args:
            cell: Cell planned for the step and still without outputs.
            sources: Name and cells done of every source, in order.
            value: Function that gives the value of a cell done (``None`` to skip it).
        """
        for name, refs in sources:
            for label, keep in LEVEL_FILTERS:
                values = [v for m in refs if keep(m.cell, cell) and (v := value(m)) is not None]
                if values:
                    return statistics.median(values), f"{name} {label}".strip()
        return None

    @staticmethod
    def _human(stage: str, cell: Cell | dict[str, Any]) -> bool:
        """Tells whether the stage detects the human negatives of the level (no attack).

        Args:
            stage: Name of the stage of the cell (for example ``detect``).
            cell: Cell, or the fields of a cell done.
        """
        attack = cell.attack_id if isinstance(cell, Cell) else cell.get("attack_id")
        return stage in HUMAN and attack is None

    def _per_row(self, m: Measured) -> float | None:
        """Returns the seconds per row of a cell done (``None`` without problems).

        Args:
            m: Cell already done.
        """
        p, _ = self.counts.get(m.cell.get("level"), m.cell.get("language"), m.cell.get("split"))
        return m.seconds / m.rows if p > 0 else None

    def _per_problem(self, stage: str, cell: Cell, m: Measured) -> float | None:
        """Returns the rows per problem of a cell done, without the human negatives.

        ``None`` if the cell has no problems.

        Args:
            stage: Stage of the cell to do.
            cell: Cell planned for the step and still without outputs.
            m: Cell already done.
        """
        p, h = self.counts.get(m.cell.get("level"), m.cell.get("language"), m.cell.get("split"))
        if p <= 0:
            return None
        return max(0, m.rows - (h if self._human(m.stage, m.cell) else 0)) / p


def missing_cells(step: Step, store: ArtifactStore) -> Iterator[Cell]:
    """Yields the cells without outputs of a step.

    Unfrozen SWEET: all of them, without configuration; unfrozen post-hoc methods: all of them, with
    the hashes of the registry.

    Args:
        step: Step of the chains (``bench.chains.Step``), with stage and overrides.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
    """
    import bench.pipeline.stages  # noqa: F401  (popola STAGES)

    stage_cls = STAGES.get(step.stage)
    try:
        cfg = load_experiment([*BASE, f"stage={step.stage}", *step.overrides])
        stage = stage_cls.create(cfg)
        for cell in CellPlanner(cfg).cells_for(stage_cls):
            if not all(store.exists(ref) for ref in stage.outputs(cell)):
                yield cell
    except BenchError:
        cfg = load_experiment([*BASE, f"stage={step.stage}", *step.overrides,
                               "hpo.use_selected=false"])  # fmt: skip
        cells = CellPlanner(cfg, posthoc_guard=False).cells_for(stage_cls)
        yield from (c if c.method in POSTHOC else replace(c, config_hash=None) for c in cells)


def is_gpu(step: Step, gpu_rules: dict[str, dict[str, bool]] | None = None) -> bool:
    """Tells whether a step runs on GPU.

    For the post-hoc methods only if the step says so (static proposer, P6); for the others the
    per-method rule of ``resources.gpu_methods_by_stage`` if there is one (P7.a: the detection of
    ACW and PromptMark is on CPU, that of STONE and MCGMark on GPU), otherwise the resource of the
    stage.

    Args:
        step: Step of the chains (``bench.chains.Step``), with stage and overrides.
        gpu_rules: ``resources.gpu_methods_by_stage`` of the configuration.
    """
    method = step.chain.split("/")[0]
    if method in POSTHOC:
        return step.gpu is not None
    rule = (gpu_rules or {}).get(step.stage, {})
    if method in rule:
        return bool(rule[method])
    return STAGES.get(step.stage).resources is not ResourceClass.CPU


def progress(message: str) -> None:
    """Writes the progress on stderr (it does not end up in the log).

    Args:
        message: Text of the progress line, after the time.
    """
    sys.stderr.write(f"[{datetime.now():%H:%M:%S}] {message}\n")
    sys.stderr.flush()


def h(seconds: float) -> str:
    """Formats seconds as hours, 8 characters wide with one decimal.

    Args:
        seconds: Estimated job time, shown in hours.
    """
    return f"{seconds / 3600:8.1f}"


def token_note(steps: list[Step]) -> str:
    """Returns a warning if ACW is among the steps and the Sourcery token is old.

    The warning comes after an empty line.

    The runs last about 15 days; empty string otherwise.

    Args:
        steps: Steps of the chains chosen for the estimate.
    """
    if not any(s.key.startswith("acw/") for s in steps):
        return ""
    warning = sourcery_token_warning()
    return f"\n{warning}\n" if warning else ""


def parse_args(argv: list[str] | None) -> Any:
    """Parses the command-line arguments (``--methods``, ``--only``).

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    import argparse

    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--methods", nargs="*", default=None,
                        help="only the steps of these chains (e.g. mcss multimark)")  # fmt: skip
    parser.add_argument("--only", action="append", default=[],
                        help="only steps whose name starts with this prefix (repeatable, as in "
                             "scripts/chains.py)")  # fmt: skip
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915
    """Prints the hours of the missing steps, the table per method and level and the real days.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).

    Returns:
        0.
    """
    import bench.pipeline.stages  # noqa: F401  (popola STAGES)

    args = parse_args(argv)
    cfg = load_experiment([*BASE, "stage=selftest"])
    store = ArtifactStore(cfg.paths.artifacts)
    w = sys.stdout.write
    w("lettura dei manifest...\n")
    counts = Counts(store)
    rates = Rates(scan(Path(cfg.paths.artifacts)), counts)
    progress("manifest letti; pianificazione dei passi")
    steps = all_steps(str(cfg.paths.wmb))
    by_key = {s.key: s for s in steps}
    if args.methods:
        steps = [s for s in steps if s.chain.split("/")[0] in set(args.methods)]
    if args.only:
        steps = [s for s in steps if s.key.startswith(tuple(args.only))]
    gpu_rules = dict(cfg.resources.gpu_methods_by_stage)
    warning = token_note(steps)
    w(warning)

    step_s: dict[str, float] = {}
    gpu_of: dict[str, bool] = {}
    table: dict[tuple[str, str, str], float] = defaultdict(float)  # (method, level, resource)
    unknown: list[str] = []
    w("\n##### passi che mancano (ore-job, fonte dei tempi)\n")
    for i, step in enumerate(steps, 1):
        progress(f"passo {i}/{len(steps)}: {step.key}")
        sys.stdout.flush()
        gpu = is_gpu(step, gpu_rules)
        total, sources, n = 0.0, set(), 0
        for cell in missing_cells(step, store):
            n += 1
            found = rates.seconds(step.stage, cell)
            if found is None:
                unknown.append(f"{step.key}: {cell.key()}")
                continue
            total += found[0]
            sources.add(found[1])
            level = cell.level if cell.level in LEVELS else "-"
            table[(step.key.split("/")[0], f"{level} {cell.split or ''}".strip(),
                   "GPU" if gpu else "CPU")] += found[0]  # fmt: skip
        if n == 0:
            continue
        step_s[step.key], gpu_of[step.key] = total, gpu
        acw = " (HELD: licenza)" if step.acw else ""
        w(f"  {step.key:<40} {step.owner:<7} {'GPU' if gpu else 'CPU'} {n:>4} celle "
          f"{h(total)} h  [{', '.join(sorted(sources)) or '-'}]{acw}\n")  # fmt: skip

    w("\n##### per metodo e livello (ore-job)\n")
    w(f"  {'metodo':<12} {'livello':<10} {'GPU h':>8} {'CPU h':>8}\n")
    for method, part in sorted({(m, lv) for m, lv, _ in table}):
        w(f"  {method:<12} {part:<10} {h(table[(method, part, 'GPU')])} "
          f"{h(table[(method, part, 'CPU')])}\n")  # fmt: skip

    w("\n##### giorni reali per proprietario (senza attesa in coda)\n")
    for with_acw in (False, True):
        w(f"  {'con' if with_acw else 'senza'} ACW su L2 test e L3:\n")
        for owner in OWNERS:
            mine = [k for k in step_s if by_key[k].owner == owner
                    and (with_acw or not by_key[k].acw)]  # fmt: skip
            gpu_s = sum(step_s[k] for k in mine if gpu_of[k])
            cpu_s = sum(step_s[k] for k in mine if not gpu_of[k])
            slots = (gpu_s + cpu_s) / MAX_JOBS
            path = critical_path(mine, step_s, by_key)
            days = max(slots, path) / 86400
            w(f"    {owner:<7} GPU {h(gpu_s)} h, CPU {h(cpu_s)} h; 10 posti {h(slots)} h; cammino "
              f"critico {h(path)} h -> {days:.1f} giorni\n")  # fmt: skip
    w(posthoc_summary(step_s, gpu_of, by_key))
    sweet = [k for k in step_s if k.startswith("sweet/")]
    w(f"\n  SWEET (priorità sulle GPU): cammino critico {h(critical_path(sweet, step_s, by_key))}"
      f" h, GPU {h(sum(step_s[k] for k in sweet if gpu_of[k]))} h\n")  # fmt: skip
    if unknown:
        w(f"\n##### celle senza tempi di riferimento ({len(unknown)}; non contate)\n")
        for line in unknown[:40]:
            w(f"  {line}\n")
    w(warning)  # repeated at the end, where the estimate is read
    return 0


def posthoc_summary(
    step_s: dict[str, float], gpu_of: dict[str, bool], by_key: dict[str, Step]
) -> str:
    """Returns the P6 line of the post-hoc methods: GPU and CPU hours, slots, critical path, days.

    Args:
        step_s: Estimated seconds per step.
        gpu_of: Whether every step runs on GPU.
        by_key: Every step of the chains, by its key.
    """
    posthoc = [k for k in step_s if k.split("/")[0] in POSTHOC]
    if not posthoc:
        return ""
    gpu_s = sum(step_s[k] for k in posthoc if gpu_of[k])
    cpu_s = sum(step_s[k] for k in posthoc if not gpu_of[k])
    slots = (gpu_s + cpu_s) / MAX_JOBS
    path = critical_path(posthoc, step_s, by_key)
    days = max(slots, path) / 86400
    return (f"\n  P6 post-hoc (mcss, multimark): GPU {h(gpu_s)} h, CPU {h(cpu_s)} h; 10 posti "
            f"{h(slots)} h; cammino critico {h(path)} h -> {days:.1f} giorni\n")  # fmt: skip


def critical_path(keys: list[str], seconds: dict[str, float], by_key: dict[str, Step]) -> float:
    """Returns the longest path among the given steps, every step divided among its jobs.

    Args:
        keys: Keys of the steps on which the path is computed.
        seconds: Estimated seconds per step.
        by_key: Steps by key, with their dependencies.
    """
    wanted = set(keys)
    memo: dict[str, float] = {}

    def longest(key: str) -> float:
        """Returns the longest path that ends with the step, memoized."""
        if key not in memo:
            step = by_key[key]
            before = [longest(n) for n in step.needs if n in wanted]
            memo[key] = seconds.get(key, 0.0) / max(1, step.jobs) + max(before, default=0.0)
        return memo[key]

    return max((longest(k) for k in keys), default=0.0)


if __name__ == "__main__":
    raise SystemExit(main())
