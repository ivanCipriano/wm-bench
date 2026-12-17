"""Backward compatibility of the common changes of P2 on the real cells (ADR-017).

P2 is a phase of ``PIPELINE_metodo.md``, the specification of the MultiMark library. For every
metrics parquet already computed under ``<artifacts>/metrics*/`` of the existing methods (without
and with an attack) the script recomputes the metrics of the cell with the current code
(``MetricsStage.run`` with the write replaced by an in-memory collection: **no artifact file is
touched**) and compares them row by row with the parquet: value, ``ci_low``, ``ci_high`` with
tolerance 1e-9, ``n`` and ``ci_method`` identical.

Only **new** rows of the common changes are allowed: ``message_accuracy_detected`` and
``wrong_attribution_rate_*`` everywhere, the capacity (``message_accuracy``, ``bit_accuracy``,
``embedding_success_rate``) in the attacked cells of the multi-bit methods. A metric that changes or
disappears is an error (exit code 1).

**Cell from the manifest.** The seed of every bootstrap interval is ``bootstrap_seed(global_seed,
metric, cell.key())``, and the key holds only the set fields of the cell. The cells with the default
configuration were computed with ``config_hash = None`` (the hash appears in the path but not in the
cell); those of the sweep or of the test with the hash. To reproduce the intervals the cell is
rebuilt from the manifest of the parquet (``<file>.manifest.json``, field ``cell``), never from the
path: with the hash of the path all the seeds change, and so do ``ci_low`` and ``ci_high`` (first
attempt on the cluster, 16 November 2026). The path is used only to check that the manifest is of
the same cell; ``detection.n_bootstrap`` must also be that of the manifest.

**Test cells.** On the test split ``MetricsStage.run`` checks that configuration and threshold are
the frozen ones (``_check_test``, ADR-013). A test cell computed with an earlier freeze (for example
MCGMark L1 with the configuration ``9df49d3f4f38``) would not pass that check today. The script only
wants to redo the computation and writes nothing, so here the check is skipped: only in this script,
only for the in-memory recomputation, with a note ``freeze check skipped`` on the line of the cell
and a count in the summary. The behaviour of the ``metrics`` stage does not change.

``--only-errors-from REPORT`` redoes only the cells marked ``[ERROR]`` in an earlier summary of the
same script.

Note: the parquet was written by the code of the time the cell was computed. A difference can
therefore also come from a change earlier than P2; then the same check is run again from the commit
before the common changes (``955ab01``) to attribute it.

It runs in **bench-core**, CPU only. Usage::

    python scripts/check_metrics_compat.py [--methods mcgmark stone ...] [--max-cells N] \\
        --report docs/milestone_logs/P2_metrics_compat.txt [Hydra overrides ...]

Attributes:
    EXISTING: Methods that existed before P2, whose cells are checked.
    TOL: Absolute tolerance on value and CI bounds.
    NEW_METRICS: New metric rows allowed in every cell.
    NEW_ATTACKED: New metric rows allowed in the attacked cells only.
    FILE_RE: Name of a metrics file: level, language and split.
    PLAIN_PARTS: Parts of the path of a cell without an attack
        (``metrics*/<method>/<model>/<cfg>/<file>``).
    ATTACKED_PARTS: Parts of the path of an attacked cell
        (``metrics*/attacked/<attack>/<params>/<method>/<model>/<cfg>/<file>``).
    CELL_FIELDS: Fields of the manifest cell that must match the path.
    ERROR_LINE: Line of an ``[ERROR]`` cell in a summary of this script.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import socket
import subprocess
import sys
import time
import traceback
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

EXISTING = ("sweet", "acw", "stone", "promptmark", "mcgmark")
TOL = 1e-9
NEW_METRICS = re.compile(r"^(message_accuracy_detected|wrong_attribution_rate_\w+)$")
NEW_ATTACKED = re.compile(r"^(message_accuracy|bit_accuracy|embedding_success_rate)$")
FILE_RE = re.compile(r"^(L\d)_([a-z]+)_(dev|test)$")
PLAIN_PARTS = 5
ATTACKED_PARTS = 8


def parse_path(rel: Path) -> dict[str, Any] | None:
    """Returns the cell of a metrics parquet from its path relative to the artifacts.

    Args:
        rel: Path of the parquet relative to the root of the artifacts.

    Returns:
        Levels of the thresholds, attack, method, model, hash, level, language and split, or
        ``None`` if the path is not a recognizable cell.
    """
    parts = rel.parts
    m = FILE_RE.match(rel.stem)
    if m is None or not parts[0].startswith("metrics"):
        return None
    tag = parts[0][len("metrics") :].lstrip("_")
    levels = ["L1"] if not tag else re.findall(r"L\d", tag)
    head: dict[str, Any] = {"levels": levels, "attack_id": None, "attack_params_hash": None}
    if len(parts) == ATTACKED_PARTS and parts[1] == "attacked":
        head.update(attack_id=parts[2], attack_params_hash=parts[3])
        method, model, cfg_hash = parts[4:7]
    elif len(parts) == PLAIN_PARTS:
        method, model, cfg_hash = parts[1:4]
    else:
        return None
    level, language, split = m.groups()
    return {**head, "method": method, "model_id": model, "config_hash": cfg_hash,
            "level": level, "language": language, "split": split}  # fmt: skip


def _num(v: Any) -> float | None:
    """Returns a value as a float, or ``None`` if it is missing, not a number or NaN.

    Args:
        v: Value of a metric field.
    """
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _same(a: Any, b: Any) -> bool:
    """Tells whether two values are equal within ``TOL`` (both missing counts as equal).

    Args:
        a: Value of the field as stored in the parquet.
        b: Value of the same field computed again by the current code.
    """
    fa, fb = _num(a), _num(b)
    if fa is None or fb is None:
        return fa is None and fb is None
    return abs(fa - fb) <= TOL or (math.isinf(fa) and fa == fb)


def compare(old: pd.DataFrame, new: list[Any], attacked: bool) -> tuple[list[str], list[str]]:
    """Returns the differences and the new rows between the parquet and the recomputed metrics.

    Args:
        old: Metrics of the parquet.
        new: Recomputed metric rows.
        attacked: Whether the cell has an attack (then the capacity rows are allowed as new).
    """
    now = {r.name: r for r in new}
    diffs: list[str] = []
    for rec in old.to_dict(orient="records"):
        name = str(rec["name"])
        if name not in now:
            diffs.append(f"{name}: missing")
            continue
        r = now[name]
        for field, a, b in (("value", rec["value"], r.value), ("ci_low", rec["ci_low"], r.ci_low),
                            ("ci_high", rec["ci_high"], r.ci_high)):  # fmt: skip
            if not _same(a, b):
                diffs.append(f"{name}.{field}: {a!r} -> {b!r}")
        n_old = None if pd.isna(rec["n"]) else int(rec["n"])
        if n_old != r.n:
            diffs.append(f"{name}.n: {n_old} -> {r.n}")
        if str(rec["ci_method"]) != str(r.ci_method):
            diffs.append(f"{name}.ci_method: {rec['ci_method']} -> {r.ci_method}")
    allowed = [NEW_METRICS, NEW_ATTACKED] if attacked else [NEW_METRICS]
    added = sorted(set(now) - set(old["name"]))
    diffs += [f"{n}: unexpected new metric" for n in added if not any(p.match(n) for p in allowed)]
    return diffs, added


class CellError(RuntimeError):
    """Manifest missing or of another cell, or a different ``n_bootstrap``."""


CELL_FIELDS = ("method", "model_id", "level", "language", "split", "attack_id",
               "attack_params_hash")  # fmt: skip


def manifest_cell(path: Path, info: dict[str, Any], n_bootstrap: int) -> Any:
    """Returns the exact cell with which the ``metrics`` stage wrote ``path``.

    The cell is the ``cell`` field of the manifest.

    Args:
        path: Metrics parquet.
        info: Cell read from the path (:func:`parse_path`).
        n_bootstrap: ``detection.n_bootstrap`` of the current configuration.

    Raises:
        CellError: If the manifest is missing or unreadable, its fields differ from the path, its
            ``config_hash`` (if set) differs from that of the path, or ``n_bootstrap`` differs.
    """
    from bench.pipeline.stage import Cell

    mpath = path.with_name(path.name + ".manifest.json")
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
        cell_data = dict(data["cell"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise CellError(f"no usable manifest {mpath.name}: {exc}") from exc
    for field in CELL_FIELDS:
        if cell_data.get(field) != info[field]:
            raise CellError(f"manifest cell {field}={cell_data.get(field)!r}, path {info[field]!r}")
    if cell_data.get("config_hash") not in (None, info["config_hash"]):
        raise CellError(
            f"manifest config_hash {cell_data['config_hash']}, path {info['config_hash']}"
        )
    recorded = ((data.get("config") or {}).get("detection") or {}).get("n_bootstrap")
    if recorded is not None and int(recorded) != n_bootstrap:
        raise CellError(f"n_bootstrap {recorded} in the manifest, {n_bootstrap} now")
    return Cell(**cell_data)


def recompute(cfg: Any, cell: Any) -> list[Any]:
    """Returns the metrics of the cell recomputed in memory.

    ``MetricsStage._write`` is replaced; on the test split the freeze check ``_check_test`` is
    skipped: it is not needed read-only.

    Args:
        cfg: Configuration of the experiment with the threshold levels of the cell.
        cell: Cell rebuilt from the manifest.
    """
    from bench.pipeline.facade import BenchmarkFacade
    from bench.pipeline.stage import StageContext
    from bench.pipeline.stages.metrics import MetricsStage

    captured: list[Any] = []

    def collect(ctx: Any, c: Any, rows: list[Any], *args: Any, **kwargs: Any) -> None:
        """Collects the metric rows instead of writing them."""
        captured.extend(rows)

    facade = BenchmarkFacade(cfg)
    stage = MetricsStage(cfg)
    stage._write = collect  # type: ignore[method-assign,assignment]
    stage._check_test = lambda *a, **k: None  # type: ignore[method-assign]
    stage.run(cell, StageContext(cfg, facade.store, facade.provenance, "metrics", cell))
    return captured


ERROR_LINE = re.compile(r"^\[ERROR\] (\S+): ")


def error_cells(report: Path) -> set[str]:
    """Returns the cells marked ``[ERROR]`` in an earlier summary, as paths under the artifacts.

    Args:
        report: Summary written by this script.

    Raises:
        ValueError: If the file is not a summary of this script.
    """
    text = report.read_text(encoding="utf-8")
    if "scripts/check_metrics_compat.py" not in text.splitlines()[0]:
        raise ValueError(f"{report} is not a check_metrics_compat.py report")
    return {m.group(1) for line in text.splitlines() if (m := ERROR_LINE.match(line))}


def main(argv: Sequence[str] | None = None) -> int:  # noqa: PLR0915
    """Compares every cell, writes the summary; returns 0 if all pass, otherwise 1.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--methods", nargs="+", default=list(EXISTING), choices=EXISTING)
    p.add_argument("--max-cells", type=int, default=None, help="stop after N cells (trial run)")
    p.add_argument("--report", type=Path, required=True, help="log file (must not exist)")
    p.add_argument("--only-errors-from", type=Path, help="redo only the [ERROR] cells of a report")
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)
    if args.report.exists():
        print(f"[ERROR] {args.report} already exists (logs are never overwritten)", file=sys.stderr)
        return 1
    only: set[str] | None = None
    if args.only_errors_from is not None:
        try:
            only = error_cells(args.only_errors_from)
        except (OSError, ValueError, IndexError) as exc:
            print(f"[ERROR] --only-errors-from: {exc}", file=sys.stderr)
            return 1

    import bench
    from bench.config.builder import load_experiment

    configs: dict[tuple[str, ...], Any] = {}

    def config(levels: list[str]) -> Any:
        """Returns the configuration with the given threshold levels, loaded once per levels."""
        key = tuple(levels)
        if key not in configs:
            over = [f"detection.threshold_levels=[{','.join(levels)}]"]
            paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
            configs[key] = load_experiment([*paths, "stage=metrics", *over, *args.overrides])
        return configs[key]

    root = Path(config(["L1"]).paths.artifacts)
    paths = sorted(p for folder in root.glob("metrics*") for p in folder.rglob("*.parquet"))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=False).stdout.strip()  # fmt: skip
    lines = [
        "# P2 common changes: metrics of existing methods recomputed vs metrics*/ parquet "
        "(scripts/check_metrics_compat.py, ADR-017)",
        f"# date {datetime.now().astimezone().isoformat(timespec='seconds')}, "
        f"host {socket.gethostname()}, wm-bench {commit}",
        f"# artifacts {root}; methods {' '.join(args.methods)}; tolerance {TOL}",
        f"# bench from {Path(bench.__file__).resolve().parent}; cells from the parquet manifests",
        "# test cells: recomputed read-only without the freeze check (MetricsStage._check_test)",
    ]
    if only is not None:
        lines.append(f"# only the {len(only)} [ERROR] cells of {args.only_errors_from}")
        found = {p.relative_to(root).as_posix() for p in paths}
        lines += [f"[ERROR] {rel}: not found under the artifacts" for rel in sorted(only - found)]
        paths = [p for p in paths if p.relative_to(root).as_posix() in only]
    lines.append("")
    counts = {"identical": 0, "with_new_rows": 0, "different": 0, "error": 0, "skipped": 0}
    counts["error"] += sum(line.startswith("[ERROR]") for line in lines)
    n_freeze = 0
    n_cells = 0
    start = time.time()
    for path in paths:
        info = parse_path(path.relative_to(root))
        if info is None or info["method"] not in args.methods:
            counts["skipped"] += info is not None
            continue
        if args.max_cells is not None and n_cells >= args.max_cells:
            break
        n_cells += 1
        rel = path.relative_to(root).as_posix()
        try:
            cfg = config(info["levels"])
            cell = manifest_cell(path, info, int(cfg.detection.n_bootstrap))
            captured = recompute(cfg, cell)
            old = pd.read_parquet(path)
            diffs, added = compare(old, captured, info["attack_id"] is not None)
            note = " (test: freeze check skipped)" if cell.split == "test" else ""
            n_freeze += bool(note)
        except Exception as exc:  # a cell that cannot be recomputed is counted and shown
            counts["error"] += 1
            last = traceback.format_exc().strip().splitlines()[-1]
            lines.append(f"[ERROR] {rel}: {type(exc).__name__}: {last}")
            continue
        if diffs:
            counts["different"] += 1
            lines.append(f"[DIFF] {rel}{note}")
            lines += [f"    {d}" for d in diffs]
        elif added:
            counts["with_new_rows"] += 1
            lines.append(f"[OK+] {rel}: {len(old)} rows identical; new: {', '.join(added)}{note}")
        else:
            counts["identical"] += 1
            lines.append(f"[OK] {rel}: {len(old)} rows identical{note}")
    lines += [
        "",
        f"cells compared: {n_cells} in {time.time() - start:.0f} s",
        *(f"  {k}: {v}" for k, v in counts.items()),
        f"  test cells recomputed without the freeze check: {n_freeze}",
        "outcome: " + ("PASS" if counts["different"] == 0 and counts["error"] == 0 else "FAIL"),
    ]
    text = "\n".join(lines) + "\n"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as fh:
        fh.write(text)
    sys.stdout.write(text)
    return 0 if counts["different"] == 0 and counts["error"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
