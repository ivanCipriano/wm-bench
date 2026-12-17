"""CodeNet selection to check Table 3 of the MCSS paper (``PIPELINE_metodo.md`` v1.2 §4.4.2).

``PIPELINE_metodo.md`` is the specification of the MultiMark library, PIPELINE for short; MD numbers
are the deviations from the MCSS paper listed in ``docs/audit/mcss.md``.

Criteria (pipeline v1.2 and decisions of the user of 13 and 15 November 2026,
``docs/deviations.md``):

- table of the ``mcss`` profile **with the module-level variables** (``--canonical paper
  --include-params --module-level on --channels mcss8``); ``n_bits_v1`` = structural sites + 2 ·
  variables, as the D32 band of the paper;
- source: the pool ``L2_codenet_pool`` of ``scripts/export_inventory_inputs.py`` (human CodeNet
  Python submissions, already without canonical solutions and test negatives), from which the rows
  of the test problems (``split == "test"``: spare submissions and near duplicates) are also
  removed, and those of the problems in the same ``identical_problem_clusters`` cluster as a test
  problem (``<pool>.test_clusters.json``, written by the export); the pool can be the enlarged
  ``L2_codenet_pool_extra`` (extra submissions of the dev problems, role ``extra_dev``, and of the
  M9 candidates outside L2, role ``extra_unused``; candidates and chosen counted per role);
- band **32–39 bits, no widening** (decision of the user of 15 November 2026: the fallback to
  ``n_bits_v1 >= 32`` of the first attempt is removed; the number of files with ``n_bits_v1 >= 32``
  stays in the summary);
- at most ``MAX_FILES`` = 250 files, in the order ``derive_seed(global_seed, "mcss-selftest",
  sample_id)`` (``global_seed`` from the manifest of the pool); **one submission per problem** (the
  first in the order) when the distinct problems among the candidates are at least 100, otherwise
  the first, the second, ... submission of every problem is taken in turn;
- with fewer than ``MIN_FILES`` = 100 chosen files the summary says so;
- acceptance criterion: mean ``n_bits_v1`` within ±10% of 34.6; the means of variables and
  structural sites are reported with the gap from 11.9 and 10.9, without an outcome;
- ``--single-letter``: reading of ``names.single_letter`` of the ``mcss`` table (PIPELINE v1.2.7
  §4.2 point 9: ``extend_except_loop`` for ``mcss``), for the summary only; with ``exclude`` the
  summary stays the one of before;
- ``--linking`` and ``--name-variant``: linking and names variant with which the ``mcss`` table was
  read (``positional`` and ``V1`` for the tables of the pipeline v1.3.0, rules MD20 and MD23 of the
  library), for the summary only; with the defaults the summary stays the one of before.

It runs in the **posthoc** environment (Python >= 3.9, standard library and ``bench_contracts``).
Outputs:

- ``--out``: JSONL of the selection, sorted by ``sample_id``, with the code and the counts;
- ``--report``: summary (pool, counted exclusions, band used, selection per role, means, sites of
  the multimark base on the same files, list of the ``sample_id``).

An output file already present with the same content is not rewritten; with a different content the
script stops without touching it.

Usage (see ``scripts/inventory_sites.sh selftest``)::

    <posthoc>/bin/python scripts/select_mcss_selftest.py --pool POOL.jsonl \\
        --mcss-table T.canonical-paper_guards-on_params-on_modlevel-on.csv \\
        --base-table T.canonical-kind_guards-on_params-off.csv --out SEL.jsonl --report REP.txt

Attributes:
    BAND: D32 band of the MCSS paper, in bits.
    MAX_FILES: Maximum number of chosen files.
    MIN_FILES: Useful minimum (§4.4 point 2): below it, a warning in the summary (no widening).
    SEED_LABEL: ``derive_seed`` label of the order of the files.
    TEST_CLUSTERS_SUFFIX: Suffix of the clusters file of a pool, as in
        ``scripts/export_inventory_inputs.py``.
    PAPER_BITS: Mean ``n_bits_v1`` per file of Table 3 of MCSS (p. 8), 32-39 bit band.
    PAPER_VARS: Mean number of variables per file of the same table.
    PAPER_STRUCTURAL: Mean number of structural sites per file of the same table.
    BITS_TOLERANCE: Acceptance criterion: mean ``n_bits_v1`` within ±10% of 34.6.
    MULTIMARK_THRESHOLDS: Thresholds of the P2 criteria for multimark on the same files (B = 32; TPR
        with ``N_reg = 1`` from 13 sites).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bench_contracts import derive_seed

BAND = (32, 39)
MAX_FILES = 250
MIN_FILES = 100
SEED_LABEL = "mcss-selftest"
TEST_CLUSTERS_SUFFIX = ".test_clusters.json"
PAPER_BITS, PAPER_VARS, PAPER_STRUCTURAL = 34.6, 11.9, 10.9
BITS_TOLERANCE = 0.10
MULTIMARK_THRESHOLDS = (32, 13)


class SelectionError(RuntimeError):
    """Inconsistent input, or output already present with a different content."""


def read_table(path: Path) -> dict[str, dict[str, str]]:
    """Returns the per-sample table of ``inventory_sites.py`` indexed by ``sample_id``.

    Args:
        path: CSV of the inventory.
    """
    with path.open(encoding="utf-8", newline="") as fh:
        return {row["sample_id"]: row for row in csv.DictReader(fh)}


def read_pool(path: Path) -> dict[str, dict[str, Any]]:
    """Returns the rows of the pool JSONL by ``sample_id``.

    Args:
        path: JSONL of the pool.
    """
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[rec["sample_id"]] = rec
    return out


def pool_seed(pool: Path) -> int:
    """Returns ``global_seed`` from the manifest of the pool (``<pool>.manifest.json``).

    Args:
        pool: Path of the pool JSONL (``--pool``), whose siblings are read.

    Raises:
        SelectionError: If the manifest cannot be read or lacks the seed.
    """
    manifest = pool.with_name(pool.name + ".manifest.json")
    try:
        return int(json.loads(manifest.read_text(encoding="utf-8"))["pool"]["global_seed"])
    except (OSError, KeyError, ValueError) as exc:
        raise SelectionError(f"cannot read global_seed from {manifest}: {exc}") from exc


def default_test_clusters(pool: Path) -> Path:
    """Returns ``L2_codenet_pool.test_clusters.json`` next to the pool.

    Args:
        pool: Path of the pool JSONL (``--pool``), whose siblings are read.
    """
    return pool.with_name(pool.stem + TEST_CLUSTERS_SUFFIX)


def read_test_clusters(path: Path) -> set[str]:
    """Returns the ``pid`` of the non-test problems in the same cluster as a test problem.

    Args:
        path: ``<pool>.test_clusters.json``.

    Raises:
        SelectionError: If the file cannot be read or lacks ``same_cluster_as_test``.
    """
    try:
        return set(json.loads(path.read_text(encoding="utf-8"))["same_cluster_as_test"])
    except (OSError, KeyError, ValueError) as exc:
        raise SelectionError(f"cannot read same_cluster_as_test from {path}: {exc}") from exc


def _int(row: dict[str, str], key: str) -> int:
    """Returns an integer column of a table row.

    Args:
        row: Row of an inventory table.
        key: Column to read.
    """
    return int(row[key])


def _pid(rec: dict[str, Any]) -> str:
    """Returns the CodeNet problem ID of a pool row (``problem_key`` without the dataset).

    Args:
        rec: Row of the pool.
    """
    return str(rec["problem_key"]).split("/", 1)[-1]


def eligible(
    pool: dict[str, dict[str, Any]],
    mcss: dict[str, dict[str, str]],
    cluster_pids: set[str],
) -> tuple[list[str], dict[str, int]]:
    """Returns the eligible ``sample_id`` (sorted) and the counts of the excluded ones.

    The filters, in order: ``split == "test"``, same cluster as a test problem, not analysed.

    Args:
        pool: Rows of the CodeNet pool by ``sample_id``.
        mcss: Rows of the ``mcss`` (``mcss_mod``) table by ``sample_id``.
        cluster_pids: Problems in the same cluster as a test problem.
    """
    kept: list[str] = []
    excluded = {"split_test": 0, "test_cluster": 0, "parse_error": 0}
    for sid in sorted(pool):
        rec = pool[sid]
        if rec.get("split") == "test":
            excluded["split_test"] += 1
        elif _pid(rec) in cluster_pids:
            excluded["test_cluster"] += 1
        elif mcss[sid]["parse_ok"] != "True":
            excluded["parse_error"] += 1
        else:
            kept.append(sid)
    return kept, excluded


def in_band(mcss: dict[str, dict[str, str]], ids: Sequence[str]) -> list[str]:
    """Returns the rows with ``n_bits_v1`` in the 32-39 band (the candidates of the selection).

    Args:
        mcss: Rows of the ``mcss`` (``mcss_mod``) table by ``sample_id``.
        ids: Eligible ``sample_id``.
    """
    return [s for s in ids if BAND[0] <= _int(mcss[s], "n_bits_v1") <= BAND[1]]


def select(
    pool: dict[str, dict[str, Any]],
    ids: Sequence[str],
    seed: int,
    limit: int = MAX_FILES,
    minimum: int = MIN_FILES,
) -> tuple[list[str], bool]:
    """Returns ``(chosen in sample_id order, one per problem)``.

    Order ``derive_seed(seed, "mcss-selftest", sample_id)``; every submission has its rank in the
    problem (0 = the first in the order). With at least ``minimum`` distinct problems only the ranks
    0 are kept, otherwise the files are sorted by (rank, seed): one each, then the second, and so
    on.

    Args:
        pool: Rows of the CodeNet pool by ``sample_id``.
        ids: Candidate ``sample_id``.
        seed: ``global_seed`` of the pool.
        limit: Maximum number of chosen files.
        minimum: Distinct problems needed to keep one submission per problem.
    """
    ordered = sorted(ids, key=lambda sid: (derive_seed(seed, SEED_LABEL, sid), sid))
    rank: dict[str, int] = {}
    seen: defaultdict[str, int] = defaultdict(int)
    for sid in ordered:
        pid = _pid(pool[sid])
        rank[sid] = seen[pid]
        seen[pid] += 1
    one_per_problem = len(seen) >= minimum
    if one_per_problem:
        picked = [s for s in ordered if rank[s] == 0]
    else:
        position = {s: i for i, s in enumerate(ordered)}
        picked = sorted(ordered, key=lambda s: (rank[s], position[s]))
    return sorted(picked[:limit]), one_per_problem


def _mean(values: Sequence[float]) -> float:
    """Returns the mean of the values (NaN without values).

    Args:
        values: Counts of the chosen files.
    """
    return sum(values) / len(values) if values else float("nan")


def _col(rows: Sequence[dict[str, str]], key: str) -> list[int]:
    """Returns an integer column of the rows (empty cells count as 0).

    Args:
        rows: Rows of an inventory table.
        key: Column to read.
    """
    return [int(r.get(key) or 0) for r in rows]


def _rel(value: float, paper: float) -> str:
    """Returns ``value vs paper (+x%)``, or ``n/a`` if the value is NaN.

    Args:
        value: Mean measured on the selection.
        paper: Mean of Table 3 of MCSS.
    """
    if math.isnan(value):
        return "n/a"
    return f"{value:.2f} vs {paper} ({(value - paper) / paper:+.1%})"


def _criterion(value: float) -> str:
    """Returns the outcome of the acceptance criterion on the mean ``n_bits_v1``.

    Args:
        value: Mean ``n_bits_v1`` of the files.
    """
    if math.isnan(value):
        return "n/a"
    ok = abs(value - PAPER_BITS) / PAPER_BITS <= BITS_TOLERANCE
    return f"{_rel(value, PAPER_BITS)}: {'PASS' if ok else 'FAIL'} (±{BITS_TOLERANCE:.0%})"


def profile_suffix(
    single_letter: str = "exclude", linking: str = "function_channel", name_variant: str = "V2"
) -> str:
    """Returns the reading options of the ``mcss`` table that are not the default, for the headers.

    Args:
        single_letter: Reading of ``names.single_letter`` of the ``mcss`` table.
        linking: Bit linking with which the ``mcss`` table was read.
        name_variant: Names variant with which the ``mcss`` table was read.
    """
    return (
        ("" if single_letter == "exclude" else f", single_letter={single_letter}")
        + ("" if linking == "function_channel" else f", linking={linking}")
        + ("" if name_variant == "V2" else f", name_variant={name_variant}")
    )


def report(
    pool: dict[str, dict[str, Any]],
    mcss: dict[str, dict[str, str]],
    base: dict[str, dict[str, str]],
    sel: dict[str, Any],
    seed: int,
    single_letter: str = "exclude",
    linking: str = "function_channel",
    name_variant: str = "V2",
) -> str:
    """Returns the text of the summary (see the module docstring).

    Args:
        pool: Rows of the CodeNet pool by ``sample_id``.
        mcss: Rows of the ``mcss`` (``mcss_mod``) table by ``sample_id``.
        base: Rows of the multimark base table by ``sample_id``.
        sel: Eligible, excluded, candidate and chosen files, and whether one per problem was kept.
        seed: ``global_seed`` of the pool.
        single_letter: Reading of ``names.single_letter`` of the ``mcss`` table.
        linking: Bit linking with which the ``mcss`` table was read.
        name_variant: Names variant with which the ``mcss`` table was read.
    """
    ids, excluded = sel["eligible"], sel["excluded"]
    cands, chosen = sel["candidates"], sel["chosen"]
    sel_m = [mcss[s] for s in chosen]
    sel_b = [base[s] for s in chosen]
    roles = Counter(str(pool[s].get("role")) for s in chosen)
    cand_roles = Counter(str(pool[s].get("role")) for s in cands)
    lines = [
        "MCSS self-test selection (PIPELINE_metodo.md v1.2 §4.4 point 2)",
        "mcss profile: canonical paper, params on, module-level variables on, channels mcss8"
        + profile_suffix(single_letter, linking, name_variant),
        f"order: derive_seed({seed}, {SEED_LABEL!r}, sample_id); max {MAX_FILES} files, "
        f"minimum {MIN_FILES}",
        "",
        f"pool files: {len(pool)} (test canonicals and negatives already excluded by the export)",
        f"excluded split == test: {excluded['split_test']}",
        "excluded same identical_problem_clusters cluster as a test problem: "
        f"{excluded['test_cluster']}",
        f"excluded parse errors: {excluded['parse_error']}",
        f"eligible files: {len(ids)} (problems: {len({_pid(pool[s]) for s in ids})})",
        f"eligible files with n_bits_v1 >= {BAND[0]}: "
        f"{sum(1 for s in ids if _int(mcss[s], 'n_bits_v1') >= BAND[0])}",
        f"eligible files in {BAND[0]}-{BAND[1]}: {len(cands)}",
        f"band used: {BAND[0]} <= n_bits_v1 <= {BAND[1]} (no widening)",
        f"candidates: {len(cands)} (problems: {len({_pid(pool[s]) for s in cands})})",
        f"one submission per problem: {'yes' if sel['one_per_problem'] else 'no'}",
        f"selected: {len(chosen)}",
        f"distinct problems among selected: {len({_pid(pool[s]) for s in chosen})}",
    ]
    if len(chosen) < MIN_FILES:
        lines.append(
            f"WARNING: fewer than {MIN_FILES} files in {BAND[0]}-{BAND[1]} "
            "(minimum of §4.4 point 2; no widening)"
        )
    lines += [
        "",
        "candidates by role: " + ", ".join(f"{k}={v}" for k, v in sorted(cand_roles.items())),
        "selected by role: " + ", ".join(f"{k}={v}" for k, v in sorted(roles.items())),
        "",
        "mcss profile on selected files (Table 3 of MCSS, band 32-39 bit):",
        "  mean n_bits_v1 (criterion): " + _criterion(_mean(_col(sel_m, "n_bits_v1"))),
        "  mean variables:             " + _rel(_mean(_col(sel_m, "n_vars")), PAPER_VARS),
        "  mean structural sites:      "
        + _rel(_mean(_col(sel_m, "n_sites_structural")), PAPER_STRUCTURAL),
        f"  mean module variables:      {_mean(_col(sel_m, 'n_vars_module')):.2f}",
        "",
        "multimark base profile on the same files (canonical kind, params off, extended):",
        f"  mean n_sites_total:    {_mean(_col(sel_b, 'n_sites_total')):.2f}",
        *(
            f"  files with n_sites_total >= {th}: "
            f"{sum(1 for v in _col(sel_b, 'n_sites_total') if v >= th)}"
            for th in MULTIMARK_THRESHOLDS
        ),
        "",
        "selected sample_id:",
        *(f"  {s}" for s in chosen),
    ]
    return "\n".join(lines) + "\n"


def selection_bytes(
    pool: dict[str, dict[str, Any]],
    mcss: dict[str, dict[str, str]],
    base: dict[str, dict[str, str]],
    chosen: list[str],
) -> bytes:
    """Returns the JSONL of the selection: one row per chosen file, with counts and code.

    Args:
        pool: Rows of the CodeNet pool by ``sample_id``.
        mcss: Rows of the ``mcss`` (``mcss_mod``) table by ``sample_id``.
        base: Rows of the multimark base table by ``sample_id``.
        chosen: Chosen ``sample_id``, sorted.
    """
    out = []
    for sid in chosen:
        rec = pool[sid]
        out.append(
            json.dumps(
                {
                    "sample_id": sid,
                    "problem_key": rec["problem_key"],
                    "role": rec.get("role"),
                    "split": rec["split"],
                    "loc": rec["loc"],
                    "mcss_n_bits_v1": _int(mcss[sid], "n_bits_v1"),
                    "mcss_n_vars": _int(mcss[sid], "n_vars"),
                    "mcss_n_vars_module": int(mcss[sid].get("n_vars_module") or 0),
                    "mcss_n_sites_structural": _int(mcss[sid], "n_sites_structural"),
                    "multimark_n_sites_total": _int(base[sid], "n_sites_total"),
                    "code": rec["code"],
                },
                ensure_ascii=False,
            )
        )
    return "".join(line + "\n" for line in out).encode("utf-8")


def write_if_new(path: Path, data: bytes) -> str:
    """Writes atomically; returns ``"unchanged"`` if the same content is already there.

    Args:
        path: Selection or summary file.
        data: Bytes to write.

    Returns:
        ``"written"`` or ``"unchanged"``.

    Raises:
        SelectionError: If the file exists with a different content (it is not overwritten).
    """
    if path.exists():
        if hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(data).digest():
            return "unchanged"
        raise SelectionError(f"{path} exists with different content: move it away and rerun")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return "written"


def main(argv: Sequence[str] | None = None) -> int:
    """Writes the selection and its summary; returns 0, or 1 on a ``SelectionError``.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--pool", required=True, type=Path, help="L2_codenet_pool[_extra].jsonl")
    p.add_argument("--mcss-table", required=True, type=Path, help="pool table, mcss_mod profile")
    p.add_argument("--base-table", required=True, type=Path, help="pool table, multimark base")
    p.add_argument("--test-clusters", type=Path, help="default: <pool stem>.test_clusters.json")
    p.add_argument("--out", required=True, type=Path, help="selection JSONL")
    p.add_argument("--report", type=Path, help="text report (default: stdout)")
    p.add_argument(
        "--single-letter",
        choices=("exclude", "extend_except_loop", "extend_all"),
        default="exclude",
        help="names.single_letter reading of the mcss table (report only)",
    )
    p.add_argument(
        "--linking",
        choices=("function_channel", "function_single_run", "positional"),
        default="function_channel",
        help="bit linking of the mcss table (report only; v1.3.0 tables: positional)",
    )
    p.add_argument(
        "--name-variant",
        choices=("V0", "V1", "V1b", "V2", "V2b"),
        default="V2",
        help="names variant of the mcss table (report only; v1.3.0 tables: V1)",
    )
    args = p.parse_args(argv)
    try:
        pool = read_pool(args.pool)
        mcss, base = read_table(args.mcss_table), read_table(args.base_table)
        if set(mcss) != set(pool) or set(base) != set(pool):
            raise SelectionError("pool and tables do not contain the same sample_id")
        seed = pool_seed(args.pool)
        cluster_pids = read_test_clusters(args.test_clusters or default_test_clusters(args.pool))
        ids, excluded = eligible(pool, mcss, cluster_pids)
        cands = in_band(mcss, ids)
        chosen, one_per_problem = select(pool, cands, seed)
        sel = {
            "eligible": ids,
            "excluded": excluded,
            "candidates": cands,
            "chosen": chosen,
            "one_per_problem": one_per_problem,
        }
        write_if_new(args.out, selection_bytes(pool, mcss, base, chosen))
        text = report(
            pool, mcss, base, sel, seed, args.single_letter, args.linking, args.name_variant
        )
        if args.report:
            write_if_new(args.report, text.encode("utf-8"))
        else:
            sys.stdout.write(text)
    except SelectionError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    print(f"[OK] selected {len(chosen)} of {len(cands)} candidates -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
