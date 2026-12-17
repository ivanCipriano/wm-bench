"""Capacity by number of sites and by problem length (§5.6 of ``PIPELINE_metodo.md``, P2).

``PIPELINE_metodo.md`` is the specification of the MultiMark library, PIPELINE for short, and P2 and
P3 are its phases. Command-line version, for the checks on dev. The function ``capacity_by_sites``
of ``src/bench/report.py`` (ADR-020) comes with P3. For the multi-bit methods (MCGMark, ``mcss``,
``multimark``) and for every cell without an attack or with an attack already detected, the script
does three things:

1. It joins, per sample:
   - the detection (positives or attacked samples);
   - ``n_sites`` of the marked sample (for the attacked samples, that of the parent); for MCGMark
     ``n_sites`` are the marked positions;
   - the execution (``PASSED``);
   - ``loc_to_generate`` of the problem.
2. It groups the samples by band of ``n_sites``: ``[1–7], [8–12], [13–19], [20–31], [32–55],
   [56+]``, that is the bounds of the table of §3.10.3 and of the D32 band (32-39 bits) of the MCSS
   paper. Samples with ``n_sites`` equal to 0 or missing are counted apart.
3. Per band it computes:
   - ``n``;
   - ``tpr_at_fpr`` with the threshold of the cell (``thresholds/``, the final ones with ``--levels
     L1 L2``);
   - ``message_accuracy``: all the bits right, with a ``FAILED`` detection = 0 bits, as the
     ``metrics`` stage;
   - ``bit_accuracy``;
   - ``pass_at_1``.

   Proportions with the Wilson CI; ``bit_accuracy`` with the per-problem bootstrap of the
   ``metrics`` stage.

The same is done per band of ``loc_to_generate`` (1–5, 6–10, 11–20, 21–40, 41+, the bands of the
inventory).

Outputs in ``--out-dir`` (default ``<artifacts>/_runs/diagnostics/capacity/<config_hash>``; up to
the first round of P2 the default was the ``capacity`` folder without the hash, and the tables of
that round stay there): ``capacity_by_sites_<method>_<model>_<level>[_<attack>_<params>].csv`` and
``capacity_by_loc_…csv``. A table that already exists with the same content is not rewritten; with a
different content the script stops without touching it (the name does not contain the hash of the
configuration: two rounds with the same folder would clash). The summary goes to stdout or to
``--report`` (which must not exist). It runs in **bench-core**, reading the artifacts only.

Usage::

    python scripts/report_capacity.py --method multimark [--models M ...] [--levels L1 L2] \\
        [--split dev] [--language python] [--attacks] [--report FILE] [Hydra overrides ...]
"""

from __future__ import annotations

import argparse
import math
import socket
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

# Bands and cell table: in bench.metrics.capacity_bands since 28 November 2026 (also used
# by the report, capacity option); the names are re-exported for the scripts that load this file.
from bench.metrics.capacity_bands import (  # noqa: F401
    LOC_BANDS,
    N_RESAMPLES,
    SITE_BANDS,
    band_label,
    band_of,
    band_rows,
    cell_table,
)


def _fmt(row: dict[str, Any]) -> str:
    """Returns the summary line of a band: band, ``n`` and the four measures with their intervals.

    Args:
        row: Row of a band (``band_rows``).
    """
    def f(name: str) -> str:
        """Formats one measure with its interval, right-aligned."""
        v = row[name]
        if isinstance(v, float) and math.isnan(v):
            return f"{'-':>22}"
        return f"{v:.3f} [{row[name + '_low']:.2f},{row[name + '_high']:.2f}]".rjust(22)

    return (f"  {row['band']:<16}{row['n']:>6}" + f("tpr_at_fpr") + f("message_accuracy")
            + f("bit_accuracy") + f("pass_at_1"))  # fmt: skip


class CapacityError(RuntimeError):
    """Table already present with a different content."""


def write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    """Writes the table; leaves it as it is if it is already there and equal.

    Args:
        path: CSV of the table.
        rows: One row per band, with ``n`` and the measures with their intervals.

    Raises:
        CapacityError: If it exists with a different content (it is not overwritten).
    """
    data = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
    if path.exists():
        if path.read_bytes() != data:
            raise CapacityError(f"{path} exists with different content: use another --out-dir")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def report_cell(
    store: Any, info: dict[str, Any], message_bits: int, tau: float, seed: int, out_dir: Path
) -> list[str]:
    """Writes the tables of a cell by site band and by ``loc_to_generate`` band.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        info: Cell (method, model, config, level, language, split and any attack).
        message_bits: Bits of the message of the method.
        tau: Threshold of the cell.
        seed: Seed of the bootstrap of the cell.
        out_dir: Folder where the CSV tables of the cell are written.

    Returns:
        The summary lines of the cell.
    """
    table = cell_table(store, info)
    name = f"{info['method']}_{info['model_id']}_{info['level']}_{info['language']}_{info['split']}"
    if info.get("attack_id"):
        name += f"_{info['attack_id']}_{info['attack_params_hash']}"
    head = f"{'':<18}{'n':>6}{'tpr_at_fpr':>22}{'message_accuracy':>22}{'bit_accuracy':>22}"
    head += f"{'pass_at_1':>22}"
    lines = [f"### {name} (config {info['config_hash']}, threshold {tau:g}, "
             f"{message_bits} bit, {len(table)} samples)"]  # fmt: skip
    for kind, column, bands in (("sites", "n_sites", SITE_BANDS),
                                ("loc", "loc_to_generate", LOC_BANDS)):  # fmt: skip
        rows = band_rows(table, column, bands, message_bits, tau, seed)
        write_table(out_dir / f"capacity_by_{kind}_{name}.csv", rows)
        lines += [f"by {column}:", head, *(_fmt(r) for r in rows)]
    return [*lines, ""]


def attacked_cells(store_root: Path, method: str, model: str, h: str, level: str, lang: str,
                   split: str) -> list[tuple[str, str]]:  # fmt: skip
    """Returns (attack, params_hash) of every detection of attacked samples in the cell.

    Args:
        store_root: Root of the artifact store, where ``detection/`` is searched.
        method: Name of the multi-bit method.
        model: Generator model of the cell.
        h: ``config_hash`` of the cell.
        level: Data level of the cell.
        lang: Language of the cell.
        split: Data split of the cell (``dev`` or ``test``).
    """
    base = store_root / "detection" / method / model / h / "attacked"
    found = sorted(base.glob(f"*/*/{level}_{lang}_{split}.parquet")) if base.is_dir() else []
    return [(p.parent.parent.name, p.parent.name) for p in found]


def main(argv: Sequence[str] | None = None) -> int:
    """Writes the capacity tables and the summary; returns 0, or 1 on an error.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--method", required=True)
    p.add_argument("--models", nargs="+", help="default: models of the configuration")
    p.add_argument("--levels", nargs="+", default=["L1"], help="levels of the cells")
    p.add_argument("--threshold-levels", nargs="+", help="calibration levels (default: --levels)")
    p.add_argument("--language", default="python")
    p.add_argument("--split", default="dev")
    p.add_argument("--config-hash", help="default: the default configuration of the method")
    p.add_argument("--attacks", action="store_true", help="also every attacked cell found")
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--report", type=Path, help="summary file (default stdout; must not exist)")
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)
    if args.report is not None and args.report.exists():
        print(f"[ERROR] {args.report} already exists (logs are never overwritten)", file=sys.stderr)
        return 1

    from bench.config.builder import load_experiment
    from bench.domain.ids import derive_seed
    from bench.domain.models import ThresholdSet
    from bench.pipeline.stages.calibrate import threshold_ref
    from bench.pipeline.stages.metrics import MetricsStage
    from bench.store.artifact_store import ArtifactStore

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    cfg = load_experiment([*paths, "stage=metrics", *args.overrides])
    stage = MetricsStage(cfg)
    if not stage._multibit(args.method):
        print(f"[ERROR] {args.method} is not a multi-bit method", file=sys.stderr)
        return 1
    bits = stage._message_bits(args.method)
    h = args.config_hash or stage.config_hash(args.method)
    store = ArtifactStore(Path(cfg.paths.artifacts))
    out_dir = args.out_dir or Path(cfg.paths.artifacts) / "_runs" / "diagnostics" / "capacity" / h
    t_levels = args.threshold_levels or args.levels
    lines = [
        f"# capacity by number of sites (scripts/report_capacity.py; PIPELINE §5.6), "
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}, {socket.gethostname()}",
        f"# method {args.method}, config {h}, threshold levels {' '.join(t_levels)}; "
        f"tables in {out_dir}",
        "",
    ]
    for model in args.models or list(cfg.models):
        thresholds = store.read_model(
            threshold_ref(args.method, model, args.language, h, t_levels), ThresholdSet
        )
        for level in args.levels:
            base = {"method": args.method, "model_id": model, "config_hash": h, "level": level,
                    "language": args.language, "split": args.split}  # fmt: skip
            cells = [base]
            if args.attacks:
                found = attacked_cells(store.root, args.method, model, h, level, args.language,
                                       args.split)  # fmt: skip
                cells += [{**base, "attack_id": a, "attack_params_hash": ph} for a, ph in found]
            for info in cells:
                seed = derive_seed(cfg.global_seed, "capacity", *sorted(map(str, info.values())))
                try:
                    lines += report_cell(store, info, bits, thresholds.threshold, seed, out_dir)
                except CapacityError as exc:
                    print(f"[ERROR] {exc}", file=sys.stderr)
                    return 1
    text = "\n".join(lines) + "\n"
    if args.report is None:
        sys.stdout.write(text)
    else:
        with args.report.open("x", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
