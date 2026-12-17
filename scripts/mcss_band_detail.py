"""Detail of the ``mcss_mod`` profile in the 32-39 bit band and on the eligible files.

PIPELINE is ``PIPELINE_metodo.md``, the specification of the MultiMark library; this is point 2 of
its §4.4. Request of the user of 15 November 2026, from the files already on the cluster (no new
inventory): for the eligible files of the CodeNet pool (same filters as
``select_mcss_selftest.eligible``: no ``split == "test"``, no problems in the same cluster as a test
problem, no parse errors) and for those among them with ``n_bits_v1`` in 32-39, the mean of
``n_bits_v1``, of the variables, of the structural sites, the structural/variables ratio (ratio of
the means, next to that of Table 3 of the MCSS paper, 10.9 / 11.9) and the mean per channel of the
structural sites.

It runs in the **posthoc** environment (standard library and ``bench_contracts``, through
``select_mcss_selftest``). The summary goes to stdout or to ``--report`` (which must not exist).

Usage::

    <posthoc>/bin/python scripts/mcss_band_detail.py --pool L2_codenet_pool.jsonl \\
        --mcss-table L2_codenet_pool.canonical-paper_guards-on_params-on_modlevel-on.csv \\
        [--test-clusters L2_codenet_pool.test_clusters.json] [--report REP.txt] \\
        [--single-letter exclude|extend_except_loop|extend_all] \\
        [--linking positional] [--name-variant V1]

``--single-letter``, ``--linking`` and ``--name-variant`` tell how the table was read (for the
tables of the pipeline v1.3.0: ``extend_except_loop``, ``positional``, ``V1``) and end up only in
the header.

Attributes:
    NON_CHANNEL: Count columns that are not a structural channel.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import socket
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # select_mcss_selftest is next to it
import select_mcss_selftest as sel

NON_CHANNEL = frozenset({"n_sites_total", "n_sites_structural"})


def channel_columns(path: Path) -> list[str]:
    """Returns the ``n_sites_<channel>`` columns of the table, in the order of the file.

    Args:
        path: CSV of the ``mcss_mod`` table.
    """
    with path.open(encoding="utf-8", newline="") as fh:
        header = next(csv.reader(fh))
    return [c for c in header if c.startswith("n_sites_") and c not in NON_CHANNEL]


def _mean(rows: Sequence[dict[str, str]], key: str) -> float:
    """Returns the mean of an integer column (empty cells count as 0; NaN without rows).

    Args:
        rows: Rows of the ``mcss_mod`` table of one set of files.
        key: Column to average.
    """
    values = [int(r.get(key) or 0) for r in rows]
    return sum(values) / len(values) if values else float("nan")


def _fmt(value: float) -> str:
    """Formats a value with 2 decimals, ``n/a`` if it is NaN.

    Args:
        value: Mean or ratio to print.
    """
    return "n/a" if math.isnan(value) else f"{value:.2f}"


def _ratio(num: float, den: float) -> float:
    """Returns ``num / den``, or NaN if the denominator is zero or NaN.

    Args:
        num: Numerator (mean of the structural sites).
        den: Denominator (mean of the variables).
    """
    return num / den if den and not math.isnan(den) else float("nan")


def detail(
    pool: dict[str, dict[str, Any]],
    mcss: dict[str, dict[str, str]],
    cluster_pids: set[str],
    channels: Sequence[str],
    single_letter: str = "exclude",
    linking: str = "function_channel",
    name_variant: str = "V2",
) -> str:
    """Returns the text of the summary (see the module docstring).

    Args:
        pool: Rows of the CodeNet pool by ``sample_id``.
        mcss: Rows of the ``mcss_mod`` table by ``sample_id``.
        cluster_pids: Test problems and problems in the same cluster as a test problem.
        channels: ``n_sites_<channel>`` columns of the table.
        single_letter: Reading of ``names.single_letter`` of the table (point 9 of §4.2 of
            ``PIPELINE_metodo.md`` v1.2.6), for the header only.
        linking: Bit linking of the table, for the header only.
        name_variant: Names variant of the table, for the header only.
    """
    ids, excluded = sel.eligible(pool, mcss, cluster_pids)
    band = sel.in_band(mcss, ids)
    sets = [(f"band {sel.BAND[0]}-{sel.BAND[1]}", band), ("eligible", ids)]
    width = 26
    head = f"{'':<{width}}" + "".join(f"{name:>14}" for name, _ in sets) + f"{'MCSS T3':>14}"
    lines = [
        "MCSS profile (mcss_mod: canonical paper, params on, module-level on, channels mcss8)"
        + sel.profile_suffix(single_letter, linking, name_variant),
        f"pool files: {len(pool)}; excluded split == test: {excluded['split_test']}, "
        f"same cluster as a test problem: {excluded['test_cluster']}, "
        f"parse errors: {excluded['parse_error']}",
        "",
        head,
        f"{'files':<{width}}" + "".join(f"{len(x):>14}" for _, x in sets) + f"{'':>14}",
        f"{'problems':<{width}}"
        + "".join(f"{len({sel._pid(pool[s]) for s in x}):>14}" for _, x in sets)
        + f"{'':>14}",
    ]
    rows = {name: [mcss[s] for s in x] for name, x in sets}
    paper = {
        "n_bits_v1": sel.PAPER_BITS,
        "n_vars": sel.PAPER_VARS,
        "n_sites_structural": sel.PAPER_STRUCTURAL,
    }
    for key in ("n_bits_v1", "n_vars", "n_vars_module", "n_sites_structural"):
        ref = f"{paper[key]:>14}" if key in paper else f"{'':>14}"
        lines.append(
            f"{'mean ' + key:<{width}}"
            + "".join(f"{_fmt(_mean(rows[n], key)):>14}" for n, _ in sets)
            + ref
        )
    lines.append(
        f"{'structural / variables':<{width}}"
        + "".join(
            f"{_fmt(_ratio(_mean(rows[n], 'n_sites_structural'), _mean(rows[n], 'n_vars'))):>14}"
            for n, _ in sets
        )
        + f"{sel.PAPER_STRUCTURAL / sel.PAPER_VARS:>14.2f}"
    )
    lines.append(f"  (ratio of the means; MCSS T3: {sel.PAPER_STRUCTURAL} / {sel.PAPER_VARS})")
    criterion = sel._criterion(_mean(rows[sets[0][0]], "n_bits_v1"))
    lines += ["", f"criterion on the band files (mean n_bits_v1): {criterion}", ""]
    lines.append("mean structural sites per channel:")
    lines.append(head.replace(f"{'MCSS T3':>14}", ""))
    empty = []
    for col in channels:
        if all(int(r.get(col) or 0) == 0 for n, _ in sets for r in rows[n]):
            empty.append(col[len("n_sites_") :])
            continue
        lines.append(
            f"{'  ' + col[len('n_sites_') :]:<{width}}"
            + "".join(f"{_fmt(_mean(rows[n], col)):>14}" for n, _ in sets)
        )
    if empty:
        lines.append("channels with no sites in either set: " + ", ".join(empty))
    return "\n".join(lines) + "\n"


def header(paths: Sequence[Path]) -> str:
    """Returns the header of the log: date, node and SHA-256 of the inputs.

    Args:
        paths: Input files whose SHA-256 is written.
    """
    lines = [
        "# mcss band detail (scripts/mcss_band_detail.py; PIPELINE v1.2 §4.4 point 2)",
        f"# date {datetime.now().astimezone().isoformat(timespec='seconds')}, "
        f"host {socket.gethostname()}",
    ]
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"# input {path} sha256 {digest}")
    return "\n".join(lines) + "\n\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Writes the summary; returns 0, or 1 on a ``SelectionError``.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--pool", required=True, type=Path, help="L2_codenet_pool[_extra].jsonl")
    p.add_argument("--mcss-table", required=True, type=Path, help="pool table, mcss_mod profile")
    p.add_argument("--test-clusters", type=Path, help="default: <pool stem>.test_clusters.json")
    p.add_argument("--report", type=Path, help="text report (default: stdout; must not exist)")
    p.add_argument(
        "--single-letter",
        choices=("exclude", "extend_except_loop", "extend_all"),
        default="exclude",
        help="names.single_letter reading of the table (header only)",
    )
    p.add_argument(
        "--linking",
        choices=("function_channel", "function_single_run", "positional"),
        default="function_channel",
        help="bit linking of the mcss table (header only; v1.3.0 tables: positional)",
    )
    p.add_argument(
        "--name-variant",
        choices=("V0", "V1", "V1b", "V2", "V2b"),
        default="V2",
        help="names variant of the mcss table (header only; v1.3.0 tables: V1)",
    )
    args = p.parse_args(argv)
    try:
        if args.report is not None and args.report.exists():
            raise sel.SelectionError(f"{args.report} already exists (logs are never overwritten)")
        pool = sel.read_pool(args.pool)
        mcss = sel.read_table(args.mcss_table)
        if set(mcss) != set(pool):
            raise sel.SelectionError("pool and table do not contain the same sample_id")
        clusters_path = args.test_clusters or sel.default_test_clusters(args.pool)
        clusters = sel.read_test_clusters(clusters_path)
        columns = channel_columns(args.mcss_table)
        text = detail(
            pool, mcss, clusters, columns, args.single_letter, args.linking, args.name_variant
        )
        text = header([args.pool, args.mcss_table, clusters_path]) + text
    except sel.SelectionError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    if args.report is None:
        sys.stdout.write(text)
    else:
        sel.write_if_new(args.report, text.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
