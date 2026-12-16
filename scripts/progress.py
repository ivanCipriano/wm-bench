"""Progress of the running workers: samples done and missing per run (``_runs``).

Usage (with bench-core, login node, no job; read only):
    python scripts/progress.py                         # runs touched in the last 24 hours
    python scripts/progress.py --method acw --stage watermark   # with a filter: of any date
    python scripts/progress.py --method acw --stage watermark
    python scripts/progress.py --hours 0 --incomplete  # all the unfinished ones, of any date

For each folder ``_runs/<stage>/<method>/.../<level>_<language>_<split>`` with ``items.jsonl``:

- expected: one result per item, or ``n`` for the items that generate from a prompt (``embed``
  with ``prompt_messages``);
- done: distinct results per ``(item_id, sample_index)`` in ``results.jsonl`` (the lines repeated
  after a resume count once);
- seconds per sample (median of ``elapsed_s``), estimate of the time left with one worker, and
  time of the last write (UTC): if it is old while the job is running, the worker is stuck.

The artifact of the stage is written only at the end: a run at 100% is not ``DONE`` yet until the
job has finished.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench.config.builder import load_experiment


def expected(items_path: Path) -> int:
    """Counts the expected results of a run.

    Args:
        items_path: ``items.jsonl`` of the run.

    Returns:
        One per item, or ``n`` for the items with ``prompt_messages``.
    """
    total = 0
    with items_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            total += int(item.get("n") or 1) if item.get("prompt_messages") else 1
    return total


def done(results_path: Path) -> tuple[int, float | None]:
    """Counts the distinct results of a run and the median seconds per sample.

    A last line that does not parse (being written by the worker) is skipped.

    Args:
        results_path: ``results.jsonl`` of the run.

    Returns:
        The number of distinct ``(item_id, sample_index)`` and the median of ``elapsed_s``
        (``None`` without results).
    """
    if not results_path.is_file():
        return 0, None
    last: dict[tuple[Any, Any], float] = {}
    with results_path.open(encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            last[(row.get("item_id", i), row.get("sample_index"))] = float(
                row.get("elapsed_s") or 0.0
            )
    return len(last), (statistics.median(last.values()) if last else None)


def _hms(seconds: float) -> str:
    """Formats seconds as hours and minutes, such as ``3h05``.

    Args:
        seconds: Seconds.

    Returns:
        The text.
    """
    h, rest = divmod(int(seconds), 3600)
    return f"{h}h{rest // 60:02d}"


def main() -> int:
    """Prints the progress of the selected runs.

    The ``--method`` filter matches the second part of ``_runs/<stage>/<method>/...``.

    Returns:
        Always 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", default="", help="es. watermark, detect, attack")
    parser.add_argument("--method", default="", help="es. acw, sweet")
    parser.add_argument(
        "--hours",
        type=float,
        default=None,
        help="solo le scritte nelle ultime N ore (0: tutte; default 24, 0 con --stage/--method)",
    )
    parser.add_argument("--incomplete", action="store_true", help="solo quelle non finite")
    args = parser.parse_args()
    hours = args.hours if args.hours is not None else (0 if args.stage or args.method else 24)
    cfg = load_experiment(["paths=cluster", "stage=selftest"])
    runs = Path(cfg.paths.artifacts) / "_runs"
    base = runs / args.stage if args.stage else runs
    now = time.time()
    rows = []
    for items in sorted(base.rglob("items.jsonl")):
        run = items.parent
        rel = run.relative_to(runs)
        if args.method and rel.parts[1:2] != (args.method,):
            continue
        results = run / "results.jsonl"
        stamp = (results if results.is_file() else items).stat().st_mtime
        if hours and now - stamp > hours * 3600:
            continue
        n_exp = expected(items)
        n_done, sec = done(results)
        if args.incomplete and n_done >= n_exp:
            continue
        eta = _hms((n_exp - n_done) * sec) if sec is not None and n_done < n_exp else "-"
        last = datetime.fromtimestamp(stamp, UTC).strftime("%m-%d %H:%M")
        rows.append((str(rel), n_done, n_exp, sec, eta, last))
    if not rows:
        sys.stdout.write("no run matched\n")
        return 0
    width = max(len(r[0]) for r in rows)
    sys.stdout.write(f"{'run':<{width}}  {'done':>6} / {'total':<6} {'%':>5}  {'s/sample':>8}"
                     f"  {'left (1 worker)':>15}  last write UTC\n")  # fmt: skip
    for rel, n_done, n_exp, sec, eta, last in rows:
        pct = 100 * n_done / n_exp if n_exp else 100.0
        s = f"{sec:.1f}" if sec is not None else "-"
        sys.stdout.write(f"{rel:<{width}}  {n_done:>6} / {n_exp:<6} {pct:>5.1f}  {s:>8}"
                         f"  {eta:>15}  {last}\n")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
