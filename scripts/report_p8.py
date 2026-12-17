"""P8, phase 5: report on the message length of the post-hoc methods (ADR-020 §9, P8_report.txt).

Usage (bench-core, compute node; the store is only read, no code is executed)::

    WMB_WRITE_ROOT=<out> python scripts/report_p8.py --out <out>

``--out`` must not exist (the script stops without touching it); it is created and only tables,
figures and README are written in it. The store is only read. The log is stdout.

**Cells.** The 22 configurations of the campaign (``P8_CAMPAIGN_LABELS``: B and D with and without
names for m = 4 … 20, without names for m = 24) and, at m = 24 with names, the cells of P6
(``multimark``, e52b040770df and 3fed1f1c1e24: identity verified in phase 1); two models, python,
test, L1, L2 and L3 (ClassEval); without attack and under the eight points of P6 on L1 and L2 and
the three on L3. Frozen L1+L2 thresholds (P8: ``freeze/multimark_m*.json``; P6:
``freeze/multimark.json``). If a cell is missing the report stops (exit 1).

**Measures** (one row per model and one for the mean of the two models):

- TPR at 1% FPR, ``message_accuracy`` and ``bit_accuracy`` recomputed from the detections with the
  frozen threshold and compared with the metrics of the pipeline (they must match, otherwise the
  report stops). CI: bootstrap by problem (1,000 resamples, 95% percentile); for TPR and
  ``bit_accuracy`` of a single model those of the pipeline (same method); for ``message_accuracy``
  (the pipeline uses Wilson) and for the means recomputed here, with the same resamples of the
  problems for the two models.
- ΔTPR = TPR of the clean marked sample − TPR of the attacked one on the same samples (every
  attacked sample with its parent, ``parent_id``), positive = loss, as ΔPass@1; paired bootstrap by
  problem. In the log of phase 4 the column ``dTPR`` had the opposite sign (attacked − clean).
- OK/PARTIAL/FAILED shares of the embedding (clean positives, Wilson), FPR on the human test code
  (Clopper-Pearson, from the pipeline; the same with and without attack: the negatives are not
  attacked), Pass@1 and ΔPass@1 (bootstrap by problem, from the pipeline; ΔPass@1 = reference −
  marked or attacked, in percentage points). In the row of the mean, only the value for these
  measures.
- ``nreg_k`` (TPR with the register of k decoys) only if 2^m ≥ 16·k, otherwise "n/d" (ADR-020 §9).

**Sufficient sites** (question of the supervisor). On the starting code of the positives (baseline,
the parents of the marked samples), with ``multimark`` of the copy ``build/patched/multimark_p8``
(``AstIndex``, ``build_layout``: the sites do not depend on m, B is needed only for the indices):
per program and per function (``AstIndex.functions``, ``MODULE`` excluded) the number N of
structural sites and, with names, the bit positions N + names; share with N ≥ B = m + p.
Cross-check: the structural sites of the ``sites`` records of the detections without names match the
count of the library on the parents (information only).

**Checks in the log:** (a) reasons of the failed negatives without names (``no_sites`` or other), on
dev and test, and of the FAILED positives of L1; (b) L3 problems whose Pass@1 changes (phases 3 and
4), compared with ClassEval_35 (5 s limit of P6) and with the known cases of P7.b; (c) cells with
FPR on the human test code above 1%, with Clopper-Pearson; (d) m = 24 with names = P6 (hashes in the
records of P6, phase 1 detections of ``multimark_m24`` identical to those of P6 on L1).

The tables, figures and README are in Italian, as the thesis.

Attributes:
    REPO_ROOT: Root of the repository, parent of the ``scripts`` folder.
    LIBRARY: Copy of the MultiMark library of P8 (``build/patched/multimark_p8``).
    LANGUAGE: Language of the cells (``python``).
    SPLIT: Data split of the report (``test``).
    DEV: Name of the dev split.
    FINAL: Levels of the frozen thresholds (L1+L2).
    LEVELS: Data levels of the report.
    MS: Message lengths m of the campaign.
    B_OF: Codeword length B = m + p for every m (ADR-020 §1).
    LABELS: The four configurations of P8 (B and D, with and without names).
    P6_HASHES: ``config_hash`` of the P6 cells used at m = 24 with names.
    MODELS_SHORT: Short model names used in the rows.
    MEAN: Value of the ``model`` column in the rows of the mean of the models.
    POINTS: Attack points per level group: (attack, params_hash, label), ADR-020 §8.
    CLEAN: Value of the ``table`` column in the rows without attack.
    COLORS: Figure colors of MCSS, B and D.
    STATUS_COLORS: Figure colors of the embedding statuses.
    FPR_LIMIT: FPR above which a cell is listed in check c.
    DETAIL_LINES: Lines of detail per problem in check b (the rest is in the CSV).
    CHANGES_CSV: CSV of the L3 problems whose Pass@1 changes, relative to ``--out``.
    TOL: Largest difference allowed between the recomputed values and the pipeline.
    SITE_CHANNEL: Position of the channel in a record of ``sites``.
    P6_M: Message length of the P6 cells.
    KNOWN_L3: Known L3 problems whose Pass@1 changes, with the reason.
    NOTES_EN: Fixed notes printed in the log.
    NOTES_IT: The same notes in Italian, for the README.
    CHANCE_TEX: Chance level sentence of the LaTeX captions.
    MEAN_ONLY: Measures of which the row of the mean gives only the value.
    TABLE_COLS: Columns of the LaTeX tables: (title, column of the rows, ``ci`` or ``None``).
    CONFIG_ORDER: Order of the configurations in the tables.
    CAPTIONS: Captions of the figures (a) to (d).
    DODGE: Horizontal shift per configuration, so that the error bars do not overlap.
    METRIC_TITLE: Axis titles of the measures in the figures.
    Failures: (total, failed, ``no_sites``, other reasons) of a set of detections.
    DEV_TEST_PARTS: (split, subject, level) of the negatives counted in check a.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
LIBRARY = REPO_ROOT / "build" / "patched" / "multimark_p8"
LANGUAGE, SPLIT, DEV = "python", "test", "dev"
FINAL = ("L1", "L2")
LEVELS = ("L1", "L2", "L3")
MS = (4, 8, 12, 16, 20, 24)
B_OF = {4: 6, 8: 12, 12: 18, 16: 24, 20: 28, 24: 32}
LABELS = ("B_names", "B_nonames", "D_names", "D_nonames")
P6_HASHES = {"B_names": "e52b040770df", "D_names": "3fed1f1c1e24"}
MODELS_SHORT = {"deepseek_coder_6p7b": "deepseek", "qwen25_coder_7b": "qwen"}
MEAN = "mean"
POINTS: dict[str, list[tuple[str, str, str]]] = {
    "L12": [
        ("T1.4", "23f6be2801c3", "T1.4 natural r=1.0"),
        ("T1.4", "e2770ff72bae", "T1.4 random r=0.5"),
        ("T1.5", "705d07d343b2", "T1.5 k=5"),
        ("T1.6", "9ad68973c317", "T1.6 convert"),
        ("T2.1", "f39d410e0723", "T2.1 b=all"),
        ("T2.4", "214ddb2cb794", "T2.4 p=0.5"),
        ("T2.5", "9528392ed687", "T2.5 n=2 around"),
        ("T4.1", "fe396d74371a", "T4.1 rename=true"),
    ],
    "L3": [
        ("T1.4", "23f6be2801c3", "T1.4 natural r=1.0"),
        ("T1.6", "9ad68973c317", "T1.6 convert"),
        ("T2.5", "9528392ed687", "T2.5 n=2 around"),
    ],
}
CLEAN = "clean"
COLORS = {"MCSS": "#257de0", "B": "#f47230", "D": "#00b894"}
STATUS_COLORS = {"OK": "#2f3e4e", "PARTIAL": "#8a97a6", "FAILED": "#d5dbe1"}
FPR_LIMIT = 0.01
DETAIL_LINES = 12
CHANGES_CSV = "checks/pass1_L3_changes.csv"
TOL = 1e-9
SITE_CHANNEL = 2
P6_M = 24
KNOWN_L3 = {
    "classeval/ClassEval_35": "P6: 5 s limit per test class (deviations.md, P7b_inspect_breaks)",
    "classeval/ClassEval_2": "P7.b: broken by marking human code (P7b_inspect.txt)",
    "classeval/ClassEval_22": "P7.b: broken by marking human code (P7b_inspect.txt)",
    "classeval/ClassEval_96": "P7.b: broken by marking human code (P7b_inspect.txt)",
}
NOTES_EN = (
    "m = 24 with names: the results are those of P6 (multimark e52b040770df and 3fed1f1c1e24); "
    "identity of marked code, statuses, detections and decisions verified in phase 1 "
    "(P8_phase1_check_m24.txt).",
    "Under T1.4, T1.5, T2.1 and T2.5 the randomness of the attack depends on method and "
    "configuration (sample_rng with the sample_id of the marked parent): different lengths "
    "receive different draws on the same program.",
    "bit_accuracy counts 0 correct bits for failed detections (and failed embeddings).",
    "The library was modified after the P6 freeze only for P8 (parity_bits, maxdist; copy "
    "build/patched/multimark_p8 = b2b6c18 + 15 patches); P6 keeps build/patched/multimark.",
    "Chance level: message_accuracy 2^-m, bit_accuracy 0.5.",
)
NOTES_IT = (
    "A m = 24 con i nomi i risultati sono quelli di P6 (`multimark` e52b040770df e "
    "3fed1f1c1e24): identità di codice marcato, stati, rilevazioni e decisioni verificata in "
    "fase 1 (`P8_phase1_check_m24.txt`).",
    "Sotto T1.4, T1.5, T2.1 e T2.5 la casualità dell'attacco dipende da metodo e configurazione "
    "(`sample_rng` con il `sample_id` del marcato): lunghezze diverse ricevono estrazioni "
    "diverse sullo stesso programma.",
    "`bit_accuracy` conta 0 bit corretti per le rilevazioni fallite (e gli inserimenti falliti).",
    "La libreria è stata modificata dopo il congelamento di P6 solo per P8 (`parity_bits`, "
    "`maxdist`; copia `build/patched/multimark_p8` = b2b6c18 + 15 patch); P6 resta su "
    "`build/patched/multimark`.",
    "Livello del caso: `message_accuracy` 2^−m, `bit_accuracy` 0,5.",
)
CHANCE_TEX = r"Livello del caso: message\_accuracy $=2^{-m}$, bit\_accuracy $=0{,}5$."


def out(line: str = "") -> None:
    """Prints a line of the log on stdout and flushes it.

    Args:
        line: Text of the line, without the final newline.
    """
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def nreg_available(m: int, k: int) -> bool:
    """Tells whether ``nreg_k`` makes sense: only if 2^m ≥ 16·k (ADR-020 §9).

    Args:
        m: Message length in bits.
        k: Number of decoys of the register.
    """
    return 2**m >= 16 * k


def family(label: str) -> str:
    """Returns the family of a configuration (``B`` or ``D``).

    Args:
        label: Configuration of P8 (for example ``B_names``).
    """
    return label.split("_", 1)[0]


def with_names(label: str) -> bool:
    """Tells whether a configuration uses the names.

    Args:
        label: Configuration of P8 (for example ``B_names``).
    """
    return label.endswith("_names")


def safe_name(text: str) -> str:
    """Returns the text with every non-alphanumeric character replaced by ``_``, for file names.

    Args:
        text: Label of an attack point (for example ``T1.4 natural r=1.0``).
    """
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")


def hits(table: pd.DataFrame, tau: float) -> np.ndarray:
    """Returns the decisions with the threshold, as the ``metrics`` stage.

    The decision is ``bench.metrics.calibration.detected``.

    Args:
        table: Detection table (``score``, ``status`` and, if present, ``embed_status``).
        tau: Frozen threshold of the cell.

    Returns:
        1.0 for every detected row, 0.0 otherwise.
    """
    from bench.metrics.calibration import detected

    score = pd.to_numeric(table["score"], errors="coerce")
    embed = table["embed_status"] if "embed_status" in table.columns else [None] * len(table)
    return np.array(
        [
            detected(None if pd.isna(s) else float(s), str(st), None if pd.isna(e) else str(e), tau)
            for s, st, e in zip(score, table["status"], embed, strict=True)
        ],
        dtype=float,
    )


def capacity(table: pd.DataFrame, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (whole message right, share of right bits) per row, as ``MetricsStage._capacity``.

    A detection that is not OK counts as 0 bits.

    Args:
        table: Detection table (``bits_correct``, ``status``).
        m: Message length in bits.
    """
    bits = pd.to_numeric(table["bits_correct"], errors="coerce").fillna(0)
    bits = bits.where(table["status"] == "OK", 0).to_numpy(dtype=float)
    return (bits == m).astype(float), bits / m


@dataclass
class Arrays:
    """Per-problem sums of some 0/1 or fractional measures, with the row counts (same rows).

    Attributes:
        keys: ``problem_key`` of the problems, sorted.
        counts: Rows per problem.
        sums: Measure -> per-problem sums.
    """

    keys: list[str]
    counts: np.ndarray
    sums: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def of(cls, problem_keys: Sequence[str], columns: dict[str, np.ndarray]) -> Arrays:
        """Groups per-row values by problem.

        Args:
            problem_keys: ``problem_key`` of every row.
            columns: Measure -> per-row values.
        """
        frame = pd.DataFrame({"k": list(problem_keys), "_n": 1.0, **columns})
        g = frame.groupby("k", sort=True)
        summed = g.sum()
        return cls(
            keys=[str(k) for k in summed.index],
            counts=summed["_n"].to_numpy(dtype=float),
            sums={c: summed[c].to_numpy(dtype=float) for c in columns},
        )

    def value(self, metric: str) -> float:
        """Returns the total of a measure divided by the rows, NaN without rows.

        Args:
            metric: Key of ``sums`` (for example ``hit``).
        """
        n = self.counts.sum()
        return float(self.sums[metric].sum() / n) if n else math.nan


def mean_ci(
    parts: Sequence[Arrays], metric: str, seed: int, n_boot: int, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Returns the mean over the parts (models) of sum/count, with a bootstrap CI by problem.

    The same problems are resampled for all the parts (union of the problems; a part without a
    problem contributes zero rows to it).

    Args:
        parts: Per-problem sums of every model.
        metric: Key of ``sums`` (for example ``hit``).
        seed: Value of ``Report.seed`` for the row, so that the resamples are reproducible.
        n_boot: Number of bootstrap resamples.
        alpha: One minus the confidence level.

    Returns:
        Value, lower and upper bound; NaN without rows.
    """
    parts = [p for p in parts if p.counts.sum() > 0]
    if not parts:
        return (math.nan, math.nan, math.nan)
    keys = sorted(set().union(*[p.keys for p in parts]))
    pos = {k: i for i, k in enumerate(keys)}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(keys), (n_boot, len(keys)))
    values = np.zeros(n_boot)
    for p in parts:
        idx = np.array([pos[k] for k in p.keys], dtype=int)
        s = np.zeros(len(keys))
        c = np.zeros(len(keys))
        s[idx] = p.sums[metric]
        c[idx] = p.counts
        with np.errstate(invalid="ignore", divide="ignore"):
            values += s[picks].sum(axis=1) / c[picks].sum(axis=1)
    values /= len(parts)
    value = float(np.mean([p.value(metric) for p in parts]))
    lo, hi = np.nanpercentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return value, float(lo), float(hi)


def clean_arrays(pos: pd.DataFrame, tau: float, m: int) -> Arrays:
    """Returns ``hit``, ``full`` (right message) and ``bitfrac`` of the applicable clean positives.

    Args:
        pos: Detections of the clean positives (``NOT_APPLICABLE`` rows removed).
        tau: Frozen threshold of the cell.
        m: Message length in bits.
    """
    full, bitfrac = capacity(pos, m)
    return Arrays.of(
        pos["problem_key"].astype(str).tolist(),
        {"hit": hits(pos, tau), "full": full, "bitfrac": bitfrac},
    )


def attacked_arrays(pos: pd.DataFrame, att: pd.DataFrame, tau: float, m: int) -> tuple[Arrays, int]:
    """Returns the measures of the applicable attacked samples paired with their clean parent.

    The parent is the positive whose ``sample_id`` is the ``parent_id`` of the attacked sample. The
    measures are ``hit``, ``full`` and ``bitfrac`` of the attacked sample, ``hit_clean`` of the
    parent and ``delta`` = ``hit_clean`` − ``hit``.

    Args:
        pos: Detections of the clean positives.
        att: Detections of the attacked samples.
        tau: Frozen threshold of the cell.
        m: Message length in bits.

    Returns:
        The per-problem sums and the number of attacked samples without a parent.
    """
    clean_hit = dict(zip(pos["sample_id"].astype(str), hits(pos, tau), strict=True))
    parents = att["parent_id"].astype(str)
    found = parents.isin(clean_hit.keys()).to_numpy()
    paired = att[found]
    h = hits(paired, tau)
    hc = np.array([clean_hit[p] for p in parents[found]], dtype=float)
    full, bitfrac = capacity(paired, m)
    arrays = Arrays.of(
        paired["problem_key"].astype(str).tolist(),
        {"hit": h, "full": full, "bitfrac": bitfrac, "hit_clean": hc, "delta": hc - h},
    )
    return arrays, int((~found).sum())


def embed_counts(pos: pd.DataFrame) -> dict[str, int]:
    """Returns the number of positives per embedding status (OK, PARTIAL, FAILED).

    Args:
        pos: Detections of the clean positives (``embed_status``).
    """
    c = Counter(str(s) for s in pos["embed_status"])
    return {k: int(c.get(k, 0)) for k in ("OK", "PARTIAL", "FAILED")}


def failure_reason(status: Any, extra_json: Any) -> str | None:
    """Returns the reason of a FAILED detection, ``None`` for the other detections.

    The reason is ``reason`` or ``error`` of ``extra``, or ``unknown`` if ``extra`` has neither; it
    is cut to the first line and 60 characters.

    Args:
        status: Outcome of the detection (``OK``, ``FAILED``...).
        extra_json: ``extra`` of the detection, as JSON text.
    """
    if str(status) != "FAILED":
        return None
    try:
        extra = json.loads(extra_json) if isinstance(extra_json, str) and extra_json else {}
    except json.JSONDecodeError:
        extra = {}
    reason = (extra or {}).get("reason") or (extra or {}).get("error") or "unknown"
    return str(reason).splitlines()[0][:60]


def structural_records(extra_json: Any) -> int | None:
    """Returns the structural sites in the ``sites`` records of a detection.

    The structural sites are the records whose channel is neither ``names`` nor ``names_b1``.

    Args:
        extra_json: ``extra`` of the detection, as JSON text.

    Returns:
        The count, or ``None`` if ``extra`` has no list of sites.
    """
    try:
        extra = json.loads(extra_json) if isinstance(extra_json, str) and extra_json else {}
    except json.JSONDecodeError:
        return None
    sites = (extra or {}).get("sites")
    if not isinstance(sites, list):
        return None
    return sum(
        1
        for s in sites
        if isinstance(s, list)
        and len(s) > SITE_CHANNEL
        and not str(s[SITE_CHANNEL]).startswith("names")
    )


def fmt(value: Any, lo: Any = None, hi: Any = None, digits: int = 3) -> str:
    """Formats a value with its interval, ``--`` if it is missing; text is returned as it is.

    Args:
        value: Number, or text returned unchanged.
        lo: Lower bound of the interval.
        hi: Upper bound of the interval.
        digits: Number of decimals of the value and of the bounds.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    if isinstance(value, str):
        return value
    text = f"{value:.{digits}f}"
    if lo is not None and hi is not None and not (pd.isna(lo) or pd.isna(hi)):
        text += f" [{lo:.{digits}f}, {hi:.{digits}f}]"
    return text


def latex(table: pd.DataFrame, caption: str) -> str:
    """Returns a ``booktabs`` table as wide as the text (cells already formatted).

    Args:
        table: Formatted cells, one column per column of the table.
        caption: Text placed under the table, already in LaTeX.
    """
    if table.empty:
        return f"% {caption}: no data\n"

    def esc(x: Any) -> str:
        """Escapes the LaTeX special characters of a cell; ``--`` for a missing value."""
        text = "--" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)
        for a, b in (("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
            text = text.replace(a, b)
        return text

    cols = list(table.columns)
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{'l' * len(cols)}}}",
        r"\toprule",
        " & ".join(esc(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in table.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{caption}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def above_limit(rows: pd.DataFrame, limit: float = FPR_LIMIT) -> pd.DataFrame:
    """Returns the clean rows per model with an FPR on human code above ``limit``.

    Args:
        rows: Rows of ``Report.build_rows``.
        limit: Largest FPR allowed.
    """
    part = rows[(rows["model"] != MEAN) & (rows["table"] == CLEAN)]
    part = part[pd.to_numeric(part["fpr_human"], errors="coerce") > limit]
    return part.sort_values("fpr_human", ascending=False)


def pass_changes(ref: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Returns the problems whose Pass@1 differs (share of ``PASSED`` samples per problem).

    Args:
        ref: Executions of the reference (baseline).
        test: Executions of the marked or attacked samples.

    Returns:
        Columns ``problem_key``, ``p_ref``, ``p_test`` and ``delta_pp`` (reference − test).
    """
    pr = (ref["status"] == "PASSED").groupby(ref["problem_key"]).mean()
    pt = (test["status"] == "PASSED").groupby(test["problem_key"]).mean()
    common = pr.index.intersection(pt.index)
    frame = pd.DataFrame({"p_ref": pr[common], "p_test": pt[common]})
    frame["delta_pp"] = (frame["p_ref"] - frame["p_test"]) * 100.0
    frame = frame[frame["delta_pp"].abs() > TOL]
    return frame.reset_index(names="problem_key")


@dataclass
class CellData:
    """Data of a cell (configuration, level, model, attack or clean) for the rows.

    Attributes:
        arrays: Per-problem sums of the recomputed measures.
        metrics: Pipeline metrics of the cell: name -> (value, CI low, CI high, n).
        clean_metrics: Pipeline metrics of the cell without attack (FPR on human code).
        embed: Number of clean positives per embedding status.
        detect_failed: Failed detections and attacked rows.
        unpaired: Attacked samples without a clean parent.
    """

    arrays: Arrays
    metrics: dict[str, tuple[float, Any, Any, Any]]
    clean_metrics: dict[str, tuple[float, Any, Any, Any]]
    embed: dict[str, int]
    detect_failed: tuple[int, int] = (0, 0)
    unpaired: int = 0


def model_row(base: dict[str, Any], d: CellData, m: int, seed: int, n_boot: int) -> dict[str, Any]:
    """Returns the row of a model: recomputed values, with the pipeline CI where the method matches.

    Args:
        base: Fields that identify the row (table, attack, m, configuration, level...).
        d: Recomputed measures and pipeline metrics of the cell (``Report.cell_data``).
        m: Message length in bits.
        seed: Value of ``Report.seed`` for the row, so that the resamples are reproducible.
        n_boot: Number of bootstrap resamples.
    """
    from bench.metrics.stats import wilson

    attacked = "hit_clean" in d.arrays.sums
    row = dict(base)
    tpr = d.metrics.get("tpr_at_fpr", (math.nan, None, None, None))
    bit = d.metrics.get("bit_accuracy", (math.nan, None, None, None))
    row.update(
        tpr=d.arrays.value("hit"), tpr_lo=tpr[1], tpr_hi=tpr[2], n=int(d.arrays.counts.sum())
    )
    row.update(bit_acc=d.arrays.value("bitfrac"), bit_acc_lo=bit[1], bit_acc_hi=bit[2])
    row["msg_acc"], row["msg_acc_lo"], row["msg_acc_hi"] = mean_ci([d.arrays], "full", seed, n_boot)
    row["check_tpr"] = abs(row["tpr"] - tpr[0]) if not math.isnan(tpr[0]) else math.nan
    row["check_bit"] = abs(row["bit_acc"] - bit[0]) if not math.isnan(bit[0]) else math.nan
    msg = d.metrics.get("message_accuracy", (math.nan, None, None, None))
    row["check_msg"] = abs(row["msg_acc"] - msg[0]) if not math.isnan(msg[0]) else math.nan
    if attacked:
        row["tpr_clean_paired"] = d.arrays.value("hit_clean")
        row["delta_tpr"], row["delta_tpr_lo"], row["delta_tpr_hi"] = mean_ci(
            [d.arrays], "delta", seed + 1, n_boot
        )
        k, n = d.detect_failed
        row["detect_failed"] = k / n if n else math.nan
        row["detect_failed_lo"], row["detect_failed_hi"] = wilson(k, n)
        row["unpaired"] = d.unpaired
    n_emb = sum(d.embed.values())
    for status in ("OK", "PARTIAL", "FAILED"):
        k = d.embed[status]
        lo, hi = wilson(k, n_emb)
        row.update(
            {
                f"{status.lower()}": k / n_emb if n_emb else math.nan,
                f"{status.lower()}_lo": lo,
                f"{status.lower()}_hi": hi,
            }
        )
    fpr = d.clean_metrics.get("fpr_human", (math.nan, None, None, None))
    row.update(fpr_human=fpr[0], fpr_human_lo=fpr[1], fpr_human_hi=fpr[2], n_neg_human=fpr[3])
    for name, col in (
        ("pass_at_1", "pass1"),
        ("delta_pass_at_1_pp", "dpass1_pp"),
        ("delta_pass_at_1_pp_vs_marked", "dpass1_pp_vs_marked"),
    ):
        v = d.metrics.get(name)
        if v is not None:
            row.update({col: v[0], f"{col}_lo": v[1], f"{col}_hi": v[2]})
    for k in (16, 1024):
        col = f"tpr_nreg{k}"
        v = d.metrics.get(f"tpr_at_fpr_nreg{k}")
        if not nreg_available(m, k):
            row[col] = "n/d"
        elif v is not None:
            row.update({col: v[0], f"{col}_lo": v[1], f"{col}_hi": v[2]})
    return row


MEAN_ONLY = (
    "ok",
    "partial",
    "failed",
    "fpr_human",
    "pass1",
    "dpass1_pp",
    "dpass1_pp_vs_marked",
    "detect_failed",
    "tpr_clean_paired",
)


def mean_row(
    base: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    datas: Sequence[CellData],
    m: int,
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    """Returns the row of the mean of the models.

    Bootstrap CI with the same problems for TPR, ΔTPR, message and bit accuracy; only the value for
    the other measures.

    Args:
        base: Fields that identify the row (table, attack, m, configuration, level...).
        rows: Rows of the models (``model_row``).
        datas: Data of the cell of every model.
        m: Message length in bits.
        seed: Value of ``Report.seed`` for the row, so that the resamples are reproducible.
        n_boot: Number of bootstrap resamples.
    """
    row = dict(base, model=MEAN, n=int(sum(r["n"] for r in rows)))
    arrays = [d.arrays for d in datas]
    row["tpr"], row["tpr_lo"], row["tpr_hi"] = mean_ci(arrays, "hit", seed, n_boot)
    row["msg_acc"], row["msg_acc_lo"], row["msg_acc_hi"] = mean_ci(arrays, "full", seed, n_boot)
    row["bit_acc"], row["bit_acc_lo"], row["bit_acc_hi"] = mean_ci(arrays, "bitfrac", seed, n_boot)
    if all("delta" in a.sums for a in arrays):
        row["delta_tpr"], row["delta_tpr_lo"], row["delta_tpr_hi"] = mean_ci(
            arrays, "delta", seed + 1, n_boot
        )
    for col in MEAN_ONLY:
        vals = [r.get(col) for r in rows]
        if all(isinstance(v, int | float) and not math.isnan(v) for v in vals) and vals:
            row[col] = float(np.mean(vals))
    for k in (16, 1024):
        col = f"tpr_nreg{k}"
        vals = [r.get(col) for r in rows]
        if not nreg_available(m, k):
            row[col] = "n/d"
        elif all(isinstance(v, float) for v in vals):
            row[col] = float(np.mean(vals))
    return row


TABLE_COLS = (
    ("m", "m", None),
    ("config", "config", None),
    ("TPR", "tpr", "ci"),
    (r"$\Delta$TPR", "delta_tpr", "ci"),
    ("msg acc", "msg_acc", "ci"),
    ("bit acc", "bit_acc", "ci"),
    ("OK", "ok", "ci"),
    ("PARTIAL", "partial", "ci"),
    ("FAILED", "failed", "ci"),
    ("FPR umano", "fpr_human", "ci"),
    ("Pass@1", "pass1", "ci"),
    (r"$\Delta$Pass@1 (pp)", "dpass1_pp", "ci"),
)
CONFIG_ORDER = {label: i for i, label in enumerate(LABELS)}


def display_table(rows: pd.DataFrame, models: bool) -> pd.DataFrame:
    """Returns the cells formatted for LaTeX (value, CI): one row per (m, configuration[, model]).

    Args:
        rows: Rows of ``Report.build_rows``.
        models: Whether the table has one row per model (otherwise the means).
    """
    cols = list(TABLE_COLS)
    if models:
        cols.insert(2, ("modello", "model", None))
    out_rows = []
    for _, r in rows.iterrows():
        cells = []
        for _title, col, kind in cols:
            v = r.get(col)
            if kind is None:
                cells.append(str(v))
            elif isinstance(v, str):
                cells.append(v)
            else:
                digits = 2 if col.startswith("dpass1") else 3
                cells.append(fmt(v, r.get(f"{col}_lo"), r.get(f"{col}_hi"), digits))
        out_rows.append(cells)
    return pd.DataFrame(out_rows, columns=[c[0] for c in cols])


def ordered(rows: pd.DataFrame) -> pd.DataFrame:
    """Returns the rows sorted by level, m, configuration and model.

    Args:
        rows: Rows of ``Report.build_rows``.
    """
    model_order = {"deepseek": 0, "qwen": 1, MEAN: 2}
    return (
        rows.assign(_c=rows["config"].map(CONFIG_ORDER), _o=rows["model"].map(model_order))
        .sort_values(["level", "m", "_c", "_o"])
        .drop(columns=["_c", "_o"])
    )


def write_tables(rows: pd.DataFrame, out_dir: Path) -> list[str]:
    """Writes CSV (all the columns) and LaTeX (mean of the models; per model) per table and level.

    Args:
        rows: Rows of ``Report.build_rows``.
        out_dir: New folder of the tables.

    Returns:
        The files written, relative to ``--out``.
    """
    out_dir.mkdir(parents=True, exist_ok=False)
    written = []
    rows = ordered(rows)
    rows.to_csv(out_dir / "p8_rows_long.csv", index=False)
    written.append("tables/p8_rows_long.csv")
    for table, part in rows.groupby("table", sort=False):
        name = "clean" if table == CLEAN else f"attack_{safe_name(str(table))}"
        part.to_csv(out_dir / f"{name}.csv", index=False)
        written.append(f"tables/{name}.csv")
        what = "senza attacco" if table == CLEAN else f"sotto {table}"
        for level, lp in part.groupby("level", sort=True):
            for models in (False, True):
                sel = lp[lp["model"] != MEAN] if models else lp[lp["model"] == MEAN]
                kind = "models" if models else "mean"
                caption = (
                    f"P8, test {what}, {level}: "
                    + ("valori per modello" if models else "media dei due modelli")
                    + r" (IC 95\%: bootstrap per problema per TPR, $\Delta$TPR appaiato, message e"
                    r" bit accuracy; Wilson per le quote; Clopper-Pearson per l'FPR; nella media"
                    r" solo il valore per quote, FPR e Pass@1). $\Delta$ = riferimento $-$"
                    r" attaccato, positivo = perdita. A $m=24$ con i nomi: celle di P6. "
                    + CHANCE_TEX
                )
                tex = latex(display_table(sel, models), caption)
                fname = f"{name}_{level}_{kind}.tex"
                (out_dir / fname).write_text(tex, encoding="utf-8")
                written.append(f"tables/{fname}")
    return written


CAPTIONS = {
    "a": (
        "TPR all'1% di FPR (sopra) e message_accuracy (sotto) in funzione di m, test senza "
        "attacco, media dei due modelli con IC 95% (bootstrap per problema); B arancione, D "
        "verde, con i nomi linea continua, senza nomi tratteggiata; a m = 24 con i nomi i valori "
        "di P6; stella blu = MCSS di P6, dove disponibile."
    ),
    "b": (
        "sotto attacco in funzione di m, un pannello per punto d'attacco, media dei due modelli "
        "con IC 95% (bootstrap per problema); stessi colori e tratti della figura (a)."
    ),
    "c": (
        "Frazione di programmi (sopra) e di funzioni (sotto) in cui i siti bastano a riempire le "
        "B = m + p posizioni (N ≥ B), in funzione di m, per livello, sul codice di partenza dei "
        "positivi di test; tratteggio = solo siti strutturali (configurazioni senza nomi), linea "
        "continua = siti strutturali più posizioni dei nomi (configurazioni con i nomi); media "
        "dei due modelli con IC 95% (bootstrap per problema)."
    ),
    "d": (
        "Esito dell'inserimento (OK, PARTIAL, FAILED) dei positivi di test in funzione di m, per "
        "configurazione e livello, media dei due modelli; a m = 24 con i nomi i valori di P6."
    ),
}


def _plt() -> Any:
    """Returns ``matplotlib.pyplot`` with the ``Agg`` backend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _style(label: str) -> dict[str, Any]:
    """Returns the line style of a configuration: family color, line and marker by names.

    Args:
        label: Configuration of P8 (for example ``B_names``).
    """
    names = with_names(label)
    return {
        "color": COLORS[family(label)],
        "linestyle": "-" if names else "--",
        "marker": "o" if names else "s",
        "markersize": 4,
        "linewidth": 1.5,
        "label": f"{family(label)} {'con nomi' if names else 'senza nomi'}",
    }


def _chance(ax: Any, metric: str) -> None:
    """Draws the chance level of ``message_accuracy`` (2^-m) or ``bit_accuracy`` (0.5).

    Args:
        ax: Panel of the figure.
        metric: Column of the measure (``msg_acc`` or ``bit_acc``; others draw nothing).
    """
    if metric == "msg_acc":
        xs = np.array(MS, dtype=float)
        ax.plot(xs, 2.0**-xs, color="grey", linestyle=":", linewidth=1, label="caso $2^{-m}$")
    elif metric == "bit_acc":
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=1, label="caso 0,5")


def _yerr(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> list[list[float]]:
    """Returns the error bars (below, above), non-negative and without NaN, as lists (matplotlib).

    Args:
        y: Point values of the measure.
        lo: Lower bounds.
        hi: Upper bounds.
    """
    below = np.clip(np.nan_to_num(y - lo), 0, None)
    above = np.clip(np.nan_to_num(hi - y), 0, None)
    return [below.tolist(), above.tolist()]


DODGE = {"B_names": -0.6, "B_nonames": -0.2, "D_names": 0.2, "D_nonames": 0.6}


def _series(ax: Any, part: pd.DataFrame, metric: str) -> None:
    """Draws one line per configuration of a measure as a function of m, with error bars.

    Args:
        ax: Panel of the figure.
        part: Rows of the panel.
        metric: Column of the measure.
    """
    for label in LABELS:
        s = part[part["config"] == label].sort_values("m")
        if s.empty:
            continue
        y = s[metric].astype(float).to_numpy()
        err = None
        if f"{metric}_lo" in s.columns:
            lo = s[f"{metric}_lo"].astype(float).to_numpy()
            hi = s[f"{metric}_hi"].astype(float).to_numpy()
            err = _yerr(y, lo, hi)
        x = s["m"].to_numpy(dtype=float) + DODGE[label]
        ax.errorbar(x, y, yerr=err, capsize=2, **_style(label))


def _save(fig: Any, out_dir: Path, name: str, caption: str, captions: list[str]) -> None:
    """Saves a figure as PDF and PNG with the chance note and adds its caption.

    Args:
        fig: Figure to save.
        out_dir: Folder ``figures`` of ``--out``, where the PDF and PNG files are written.
        name: File name, without extension.
        caption: Text that describes the figure, for the README.
        captions: Captions of the figures, to which the caption of this figure is added.
    """
    fig.text(
        0.01,
        0.003,
        "caso: message_accuracy = 2^-m, bit_accuracy = 0,5",
        fontsize=7,
        color="dimgrey",
    )
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    _plt().close(fig)
    captions.append(
        f"- `{name}`: {caption} Livello del caso: message_accuracy = 2^−m, bit_accuracy = 0,5."
    )


METRIC_TITLE = {
    "tpr": "TPR all'1% di FPR",
    "msg_acc": "message_accuracy",
    "bit_acc": "bit_accuracy",
}


def fig_clean(rows: pd.DataFrame, out_dir: Path, captions: list[str], mcss: pd.DataFrame) -> None:
    """Draws figure (a): TPR and message_accuracy against m without attack, one panel per level.

    Args:
        rows: Rows of ``Report.build_rows``.
        out_dir: Folder ``figures`` of ``--out``, where the PDF and PNG files are written.
        captions: Captions of the figures, to which the caption of this figure is added.
        mcss: MCSS of P6 without attack (``Report.mcss_reference``), empty if not available.
    """
    plt = _plt()
    part = rows[(rows["table"] == CLEAN) & (rows["model"] == MEAN)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    for j, level in enumerate(LEVELS):
        for i, metric in enumerate(("tpr", "msg_acc")):
            ax = axes[i][j]
            _series(ax, part[part["level"] == level], metric)
            _chance(ax, metric)
            ref = mcss[(mcss["level"] == level)] if not mcss.empty else mcss
            if not ref.empty and metric in ref.columns:
                ax.plot(
                    ref["m"],
                    ref[metric],
                    marker="*",
                    markersize=9,
                    linestyle="none",
                    color=COLORS["MCSS"],
                    label="MCSS (P6)",
                )
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks(MS)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(level)
            if j == 0:
                ax.set_ylabel(METRIC_TITLE[metric])
            if i == 1:
                ax.set_xlabel("m (bit di messaggio)")
    handles, labels = axes[1][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    _save(
        fig,
        out_dir,
        "fig_a_clean_tpr_msgacc",
        CAPTIONS["a"],
        captions,
    )


def fig_attacks(rows: pd.DataFrame, out_dir: Path, captions: list[str]) -> None:
    """Draws figures (b): one panel per attack, TPR or message_accuracy as a function of m.

    Args:
        rows: Rows of ``Report.build_rows``.
        out_dir: Folder ``figures`` of ``--out``, where the PDF and PNG files are written.
        captions: Captions of the figures, to which the caption of this figure is added.
    """
    plt = _plt()
    for level in LEVELS:
        points = POINTS["L3" if level == "L3" else "L12"]
        for metric in ("tpr", "msg_acc"):
            n = len(points)
            ncol = min(n, 4)
            nrow = math.ceil(n / ncol)
            fig, axes = plt.subplots(
                nrow,
                ncol,
                figsize=(3.0 * ncol, 2.6 * nrow + 0.6),
                sharex=True,
                sharey=True,
                squeeze=False,
            )
            for k, (_a, _p, plabel) in enumerate(points):
                ax = axes[k // ncol][k % ncol]
                part = rows[
                    (rows["table"] == plabel) & (rows["model"] == MEAN) & (rows["level"] == level)
                ]
                _series(ax, part, metric)
                _chance(ax, metric)
                ax.set_title(plabel, fontsize=9)
                ax.set_ylim(-0.02, 1.02)
                ax.set_xticks(MS)
                ax.grid(alpha=0.3)
            for k in range(n, nrow * ncol):
                axes[k // ncol][k % ncol].axis("off")
            for ax in axes[-1]:
                ax.set_xlabel("m")
            for row_axes in axes:
                row_axes[0].set_ylabel(METRIC_TITLE[metric])
            handles, labels = axes[0][0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8, frameon=False)
            fig.tight_layout(rect=(0, 0.02, 1, 0.92))
            _save(
                fig,
                out_dir,
                f"fig_b_attacks_{level}_{metric}",
                f"{METRIC_TITLE[metric]}, {level}: {CAPTIONS['b']}",
                captions,
            )


def fig_sites(sites: pd.DataFrame, out_dir: Path, captions: list[str]) -> None:
    """Draws figure (c): share of programs and functions with N ≥ B as a function of m, per level.

    Args:
        sites: Rows of ``sites_analysis``.
        out_dir: Folder ``figures`` of ``--out``, where the PDF and PNG files are written.
        captions: Captions of the figures, to which the caption of this figure is added.
    """
    plt = _plt()
    part = sites[sites["model"] == MEAN]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True)
    for j, level in enumerate(LEVELS):
        for i, unit in enumerate(("prog", "func")):
            ax = axes[i][j]
            for fam in ("B", "D"):
                s = part[(part["level"] == level) & (part["family"] == fam)].sort_values("m")
                for kind, label in (("struct", f"{fam}_nonames"), ("names", f"{fam}_names")):
                    col = f"frac_{unit}_{kind}"
                    style = _style(label)
                    style["label"] = (
                        f"{fam}: solo siti strutturali"
                        if kind == "struct"
                        else f"{fam}: strutturali + nomi"
                    )
                    y = s[col].astype(float).to_numpy()
                    err = _yerr(
                        y,
                        s[f"{col}_lo"].astype(float).to_numpy(),
                        s[f"{col}_hi"].astype(float).to_numpy(),
                    )
                    ax.errorbar(s["m"].to_numpy(), y, yerr=err, capsize=2, **style)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks(MS)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(level)
            if j == 0:
                ax.set_ylabel(
                    "frazione di " + ("programmi" if unit == "prog" else "funzioni") + " con N ≥ B"
                )
            if i == 1:
                ax.set_xlabel("m (B = m + p)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    _save(
        fig,
        out_dir,
        "fig_c_sufficient_sites",
        CAPTIONS["c"],
        captions,
    )


def fig_status(rows: pd.DataFrame, out_dir: Path, captions: list[str]) -> None:
    """Draws figure (d): stacked OK/PARTIAL/FAILED bars against m, per configuration and level.

    Args:
        rows: Rows of ``Report.build_rows``.
        out_dir: Folder ``figures`` of ``--out``, where the PDF and PNG files are written.
        captions: Captions of the figures, to which the caption of this figure is added.
    """
    plt = _plt()
    part = rows[(rows["table"] == CLEAN) & (rows["model"] == MEAN)]
    fig, axes = plt.subplots(3, 4, figsize=(12, 7.5), sharex=True, sharey=True)
    for i, level in enumerate(LEVELS):
        for j, label in enumerate(LABELS):
            ax = axes[i][j]
            s = part[(part["level"] == level) & (part["config"] == label)].sort_values("m")
            x = np.arange(len(MS))
            bottom = np.zeros(len(MS))
            for status in ("OK", "PARTIAL", "FAILED"):
                y = np.array(
                    [
                        s.loc[s["m"] == m, status.lower()].astype(float).sum()
                        if (s["m"] == m).any()
                        else 0.0
                        for m in MS
                    ]
                )
                ax.bar(
                    x,
                    y,
                    bottom=bottom,
                    width=0.75,
                    color=STATUS_COLORS[status],
                    edgecolor="white",
                    linewidth=0.8,
                    hatch="//" if status == "FAILED" else None,
                    label=status,
                )
                bottom += y
            ax.set_xticks(x, [str(m) for m in MS])
            ax.set_ylim(0, 1.0)
            if i == 0:
                ax.set_title(_style(label)["label"])
            if j == 0:
                ax.set_ylabel(f"{level}\nquota")
            if i == len(LEVELS) - 1:
                ax.set_xlabel("m")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    _save(
        fig,
        out_dir,
        "fig_d_embed_status",
        CAPTIONS["d"],
        captions,
    )


class Report:
    """Reads the store and builds the rows (read only).

    Attributes:
        cfg: Experiment configuration.
        store: Store of the artifacts read.
        n_boot: Number of bootstrap resamples.
        models: Generator models of the configuration.
        missing: Paths of the artifacts not found.
        problems: Problems found by the checks; any of them makes the script exit with 1.
    """

    def __init__(self, cfg: Any, store: Any, n_boot: int) -> None:
        """Keeps the configuration and the store; no artifact is read here.

        Args:
            cfg: Experiment configuration.
            store: Store of the artifacts read (``paths.artifacts`` of the cluster).
            n_boot: Number of bootstrap resamples.
        """
        self.cfg, self.store, self.n_boot = cfg, store, n_boot
        self.models = list(cfg.models)
        self._adapters: dict[str, Any] = {}
        self._tables: dict[str, pd.DataFrame] = {}
        self.missing: list[str] = []
        self.problems: list[str] = []

    def adapter(self, method: str) -> Any:
        """Returns the adapter of a method, created once.

        Args:
            method: Name of the method in the registry (for example ``multimark_m8``).
        """
        from bench.pipeline.stages.watermark import make_adapter

        if method not in self._adapters:
            self._adapters[method] = make_adapter(self.cfg, method)
        return self._adapters[method]

    def cells(self) -> list[tuple[int, str, str, str, str]]:
        """Returns (m, label, method, hash, source) of the 22 configurations plus the 2 of P6."""
        from bench.methods.adapters.multimark_p8 import (
            P8_CAMPAIGN_LABELS,
            P8_CHECK_LABELS,
            P8_CONFIGS,
        )

        found = []
        for m in MS:
            method = f"multimark_m{m}"
            for label in P8_CAMPAIGN_LABELS[method]:
                found.append(
                    (m, label, method, self.adapter(method).config_hash(P8_CONFIGS[label]), "P8")
                )
        for label in P8_CHECK_LABELS:
            h = self.adapter("multimark").config_hash(P8_CONFIGS[label])
            found.append((24, label, "multimark", h, "P6"))
        return found

    def read(self, ref: Any, cache: bool = False) -> pd.DataFrame | None:
        """Returns a table of the store; ``None``, with the path in ``missing``, if it is absent.

        Args:
            ref: Location of the table in the store, as built by the ``*_ref`` functions.
            cache: Whether to keep the table in memory for the next reads.
        """
        if ref.path in self._tables:
            return self._tables[ref.path]
        if not self.store.exists(ref):
            self.missing.append(ref.path)
            return None
        table = self.store.read_table(ref)
        if cache:
            self._tables[ref.path] = table
        return table

    def metrics(
        self, method: str, model: str, h: str, level: str, attack: tuple[str, str] | None = None
    ) -> dict[str, tuple[float, Any, Any, Any]] | None:
        """Returns the pipeline metrics of a cell: name -> (value, CI low, CI high, n).

        Args:
            method: Name of the method in the registry.
            model: Identifier of the generator model.
            h: ``config_hash`` of the cell.
            level: Data level of the cell.
            attack: (attack, params_hash), ``None`` without attack.

        Returns:
            The metrics, or ``None`` if the table is missing.
        """
        from bench.pipeline.stages.metrics import metrics_ref

        t = self.read(metrics_ref(method, model, h, level, LANGUAGE, SPLIT, FINAL, attack))
        if t is None:
            return None
        return {
            str(r["name"]): (float(r["value"]), r.get("ci_low"), r.get("ci_high"), r.get("n"))
            for r in t.to_dict(orient="records")
        }

    def tau(self, method: str, model: str, h: str) -> float:
        """Returns the frozen L1+L2 threshold of a cell.

        Args:
            method: Name of the method in the registry.
            model: Identifier of the generator model.
            h: ``config_hash`` of the cell.
        """
        from bench.domain.models import ThresholdSet
        from bench.pipeline.stages.calibrate import threshold_ref

        ref = threshold_ref(method, model, LANGUAGE, h, FINAL)
        return float(self.store.read_model(ref, ThresholdSet).threshold)

    def detection(
        self,
        method: str,
        model: str,
        h: str,
        subject: str,
        level: str,
        split: str = SPLIT,
        cache: bool = False,
    ) -> pd.DataFrame | None:
        """Returns the primary view of a detection table, or ``None`` if it is missing.

        Args:
            method: Name of the method in the registry.
            model: Identifier of the generator model.
            h: ``config_hash`` of the cell.
            subject: Subject of the detection (``positives``, ``neg_human``, an attacked
                subject...).
            level: Data level of the cell.
            split: Data split (``test`` by default).
            cache: Whether to keep the table in memory for the next reads.
        """
        from bench.pipeline.stages.calibrate import primary_view
        from bench.pipeline.stages.detect import detection_ref

        t = self.read(detection_ref(method, model, h, subject, level, LANGUAGE, split), cache)
        if t is None:
            return None
        return primary_view(t, self.adapter(method))

    def seed(self, *parts: Any) -> int:
        """Returns the bootstrap seed of a row.

        Args:
            *parts: Fields that identify the row, joined with ``|``.
        """
        from bench.metrics.uncertainty import bootstrap_seed

        return bootstrap_seed(int(self.cfg.global_seed), "p8_report", "|".join(map(str, parts)))

    def check_frozen(self, cells: Sequence[tuple[int, str, str, str, str]]) -> None:
        """Checks that every cell is in the freeze record and that the P6 hashes are as expected.

        Args:
            cells: (m, label, method, hash, source) of the configurations (``Report.cells``).
        """
        from bench.hpo.freeze import load_freeze

        for m, label, method, h, source in cells:
            record = load_freeze(self.store, method)
            for model in self.models:
                if record is None or record.cell(model, LANGUAGE, h) is None:
                    self.problems.append(f"{method} {label} {h} {model}: not in the freeze record")
            if source == "P6" and P6_HASHES[label] != h:
                self.problems.append(f"P6 {label}: hash {h}, expected m{m} {P6_HASHES[label]}")

    def build_rows(self, cells: Sequence[tuple[int, str, str, str, str]]) -> pd.DataFrame:
        """Returns the rows of every configuration, level and table, per model and for the mean.

        Args:
            cells: (m, label, method, hash, source) of the configurations (``Report.cells``).
        """
        rows: list[dict[str, Any]] = []
        for m, label, method, h, source in cells:
            bits = int(self.adapter(method).message_bits)
            for level in LEVELS:
                points = POINTS["L3" if level == "L3" else "L12"]
                for table, attack in [(CLEAN, None), *[(p[2], (p[0], p[1])) for p in points]]:
                    base = {
                        "table": table,
                        "attack": attack[0] if attack else "",
                        "params_hash": attack[1] if attack else "",
                        "m": m,
                        "B": B_OF[m],
                        "config": label,
                        "level": level,
                        "source": source,
                        "method": method,
                        "config_hash": h,
                    }
                    per_model, datas = [], []
                    for model in self.models:
                        d = self.cell_data(method, model, h, level, bits, attack)
                        if d is None:
                            continue
                        seed = self.seed(method, model, h, level, table)
                        r = model_row(
                            dict(base, model=MODELS_SHORT.get(model, model)),
                            d,
                            bits,
                            seed,
                            self.n_boot,
                        )
                        per_model.append(r)
                        datas.append(d)
                    rows += per_model
                    if len(per_model) == len(self.models):
                        seed = self.seed(method, MEAN, h, level, table)
                        rows.append(mean_row(base, per_model, datas, bits, seed, self.n_boot))
            self._tables.clear()  # clean positives of this configuration: no longer needed
            out(f"   m{m:<2} {label:<10} {source}: rows {len(rows)}")
        return pd.DataFrame(rows)

    def cell_data(
        self, method: str, model: str, h: str, level: str, bits: int, attack: tuple[str, str] | None
    ) -> CellData | None:
        """Returns the data of a cell, or ``None`` if an artifact is missing.

        Args:
            method: Name of the method in the registry.
            model: Identifier of the generator model.
            h: ``config_hash`` of the cell.
            level: Data level of the cell.
            bits: Message length in bits.
            attack: (attack, params_hash), ``None`` without attack.
        """
        from bench.pipeline.stages.attack import attacked_subject

        clean_metrics = self.metrics(method, model, h, level)
        pos = self.detection(method, model, h, "positives", level, cache=True)
        if clean_metrics is None or pos is None:
            return None
        pos = pos[pos["status"] != "NOT_APPLICABLE"]
        tau = self.tau(method, model, h)
        embed = embed_counts(pos)
        if attack is None:
            return CellData(clean_arrays(pos, tau, bits), clean_metrics, clean_metrics, embed)
        att_metrics = self.metrics(method, model, h, level, attack)
        att = self.detection(method, model, h, attacked_subject(*attack), level)
        if att_metrics is None or att is None:
            return None
        att = att[att["status"] != "NOT_APPLICABLE"]
        arrays, unpaired = attacked_arrays(pos, att, tau, bits)
        failed = int((att["status"] == "FAILED").sum())
        return CellData(arrays, att_metrics, clean_metrics, embed, (failed, len(att)), unpaired)

    def mcss_reference(self) -> pd.DataFrame:
        """Returns TPR and message_accuracy of MCSS of P6 without attack (mean of the models).

        The frame is empty if the reference is not available.
        """
        from bench.hpo.freeze import load_freeze
        from bench.pipeline.stages.metrics import MetricsStage

        try:
            stage = MetricsStage(self.cfg)
            if not stage._multibit("mcss"):
                return pd.DataFrame()
            bits = stage._message_bits("mcss")
            record = load_freeze(self.store, "mcss")
        except Exception as exc:  # optional reference: reported, and the report goes on
            out(f"   MCSS reference skipped: {exc}")
            return pd.DataFrame()
        if record is None:
            return pd.DataFrame()
        rows = []
        for level in LEVELS:
            vals: dict[str, list[float]] = defaultdict(list)
            for model in self.models:
                cells = record.cells_for(model, LANGUAGE)
                if len(cells) != 1 or cells[0].config_hash is None:
                    return pd.DataFrame()
                from bench.pipeline.stages.metrics import metrics_ref

                ref = metrics_ref(
                    "mcss", model, cells[0].config_hash, level, LANGUAGE, SPLIT, FINAL
                )
                if not self.store.exists(ref):
                    continue
                t = {
                    r["name"]: r["value"]
                    for r in self.store.read_table(ref).to_dict(orient="records")
                }
                vals["tpr"].append(float(t.get("tpr_at_fpr", math.nan)))
                vals["msg_acc"].append(float(t.get("message_accuracy", math.nan)))
            if len(vals["tpr"]) == len(self.models):
                rows.append(
                    {
                        "level": level,
                        "m": bits,
                        "tpr": float(np.mean(vals["tpr"])),
                        "msg_acc": float(np.mean(vals["msg_acc"])),
                    }
                )
        return pd.DataFrame(rows)


def import_library(root: Path = LIBRARY) -> Any:
    """Returns ``multimark`` of the P8 copy.

    Args:
        root: Folder of the P8 copy of the library (``LIBRARY``).

    Raises:
        RuntimeError: If ``multimark`` is imported from another folder.
    """
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import multimark

    where = Path(multimark.__file__).resolve()
    if root.resolve() not in where.parents:
        raise RuntimeError(f"multimark imported from {where}, expected under {root}")
    return multimark


def library_config(adapter: Any, overrides: dict[str, Any]) -> Any:
    """Returns the ``Config`` of the library as the shim builds it (``shim_base.setup``).

    Args:
        adapter: Adapter of a ``multimark_m*`` method, which translates the options.
        overrides: Options of the P8 configuration (``P8_CONFIGS``).
    """
    from multimark.config import Config

    native = dict(adapter.to_native_hparams(overrides))
    seed = int(native.pop("registry_seed"))
    native = {k: v for k, v in native.items() if not k.startswith("names_neural_")}
    return Config(registry_seed=seed, **native)


def layout_counts(code: str, configs: dict[str, Any], key: int) -> dict[str, Any] | None:
    """Returns, per configuration, the structural sites, the bit positions and both per function.

    Args:
        code: Source code of the program.
        configs: ``Config`` of the library per configuration.
        key: Watermark key the layout is built with (``k1`` of the adapter).

    Returns:
        Configuration -> (structural sites, bit positions, [(structural, bits) per function]);
        ``None`` if the code cannot be parsed.
    """
    from multimark._astindex import AstIndex
    from multimark.layout import build_layout

    try:
        index = AstIndex.from_code(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    result = {}
    for label, lib_cfg in configs.items():
        layout = build_layout(index, lib_cfg, key)
        per_struct: Counter[int] = Counter()
        per_bits: Counter[int] = Counter()
        for slot in layout.slots:
            unit = slot.site.unit if slot.site is not None else slot.name.unit
            if not slot.is_name:
                per_struct[unit.index] += 1
            per_bits[unit.index] += len(slot.indices)
        funcs = [(per_struct[u.index], per_bits[u.index]) for u in index.functions]
        result[label] = (len(layout.structural), layout.n_bits, funcs)
    return result


def site_arrays(programs: pd.DataFrame, label: str, b: int, kind: str) -> tuple[Arrays, Arrays]:
    """Returns the arrays per program and per function with ``N ≥ B``.

    The programs that cannot be parsed count as N = 0 and without functions.

    Args:
        programs: Parent programs with the counts of ``layout_counts``.
        label: Configuration of P8 (for example ``B_names``).
        b: Codeword length B.
        kind: ``struct`` (structural sites) or ``bits`` (bit positions).
    """
    col = 0 if kind == "struct" else 1
    prog_keys, prog_ok, func_keys, func_ok = [], [], [], []
    for key, counts in zip(programs["problem_key"], programs["counts"], strict=True):
        prog_keys.append(str(key))
        if counts is None:
            prog_ok.append(0.0)
            continue
        c = counts[label]
        prog_ok.append(float(c[col] >= b))
        for f in c[2]:
            func_keys.append(str(key))
            func_ok.append(float(f[col] >= b))
    return (
        Arrays.of(prog_keys, {"ok": np.array(prog_ok)}),
        Arrays.of(func_keys, {"ok": np.array(func_ok)}),
    )


def parent_programs(
    rep: Report, cells: Sequence[tuple[int, str, str, str, str]]
) -> dict[tuple[str, str], pd.DataFrame]:
    """Returns the starting code of the test positives with the library counts, per level and model.

    The programs are the parents of the positives of ``multimark_m24`` B_nonames; the counts are
    those of the four configurations.

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        cells: (m, label, method, hash, source) of the configurations (``Report.cells``).
    """
    from bench.methods.adapters.multimark_p8 import P8_CONFIGS
    from bench.pipeline.stages.generate_baseline import baseline_ref

    mm = import_library()
    out(f"   multimark {getattr(mm, '__version__', '-')} from {Path(mm.__file__).resolve().parent}")
    a24 = rep.adapter("multimark_m24")
    configs = {label: library_config(a24, P8_CONFIGS[label]) for label in LABELS}
    key = int(a24.key("k1"))
    for m in MS:
        lib_cfg = library_config(rep.adapter(f"multimark_m{m}"), P8_CONFIGS["B_nonames"])
        if lib_cfg.codeword_length != B_OF[m]:
            rep.problems.append(
                f"codeword_length of multimark_m{m} is {lib_cfg.codeword_length}, not {B_OF[m]}"
            )
    h_ref = {label: h for _m, label, method, h, _s in cells if method == "multimark_m24"}
    programs_by: dict[tuple[str, str], pd.DataFrame] = {}
    for level in LEVELS:
        for model in rep.models:
            pos = rep.detection(
                "multimark_m24", model, h_ref["B_nonames"], "positives", level, cache=True
            )
            base = rep.read(baseline_ref(model, level, LANGUAGE, SPLIT))
            if pos is None or base is None:
                continue
            code_of = dict(zip(base["sample_id"].astype(str), base["code"], strict=True))
            parents = pos[["parent_id", "problem_key"]].astype(str).drop_duplicates()
            counts = [
                layout_counts(str(code_of.get(p, "")), configs, key) for p in parents["parent_id"]
            ]
            programs_by[(level, model)] = parents.assign(counts=counts)
            n_bad = sum(c is None for c in counts)
            n_func = sum(len(c["B_nonames"][2]) for c in counts if c is not None)
            out(
                f"   {level} {MODELS_SHORT.get(model, model)}: {len(parents)} programs "
                f"({n_bad} not parsed, counted as N = 0), {n_func} functions"
            )
    return programs_by


def site_rows(
    rep: Report, programs_by: dict[tuple[str, str], pd.DataFrame], level: str, m: int, fam: str
) -> list[dict[str, Any]]:
    """Returns the rows per model and the mean for (level, m, family): shares with N ≥ B and CI.

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        programs_by: Parent programs per (level, model) (``parent_programs``).
        level: Data level of the rows.
        m: Message length in bits.
        fam: Family of the configurations (``B`` or ``D``).
    """
    b = B_OF[m]
    rows = []
    per: dict[str, list[Arrays]] = defaultdict(list)
    for model in rep.models:
        programs = programs_by.get((level, model))
        if programs is None:
            continue
        short = MODELS_SHORT.get(model, model)
        row: dict[str, Any] = {"level": level, "m": m, "B": b, "family": fam, "model": short,
                               "n_programs": len(programs)}  # fmt: skip
        for kind, label in (("struct", f"{fam}_nonames"), ("names", f"{fam}_names")):
            prog, func = site_arrays(programs, label, b, "struct" if kind == "struct" else "bits")
            for unit, arr in (("prog", prog), ("func", func)):
                per[f"{unit}_{kind}"].append(arr)
                seed = rep.seed("sites", level, m, fam, short, unit, kind)
                v, lo, hi = mean_ci([arr], "ok", seed, rep.n_boot)
                row.update({f"frac_{unit}_{kind}": v, f"frac_{unit}_{kind}_lo": lo,
                            f"frac_{unit}_{kind}_hi": hi})  # fmt: skip
            row["n_functions"] = int(func.counts.sum())
        rows.append(row)
    if len(rows) == len(rep.models):
        row = {"level": level, "m": m, "B": b, "family": fam, "model": MEAN}
        for name, arrs in per.items():
            v, lo, hi = mean_ci(
                arrs, "ok", rep.seed("sites", level, m, fam, MEAN, name), rep.n_boot
            )
            row.update({f"frac_{name}": v, f"frac_{name}_lo": lo, f"frac_{name}_hi": hi})
        rows.append(row)
    return rows


def sites_analysis(rep: Report, cells: Sequence[tuple[int, str, str, str, str]]) -> pd.DataFrame:
    """Returns the shares of programs and functions with N ≥ B per m, level, family and model.

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        cells: (m, label, method, hash, source) of the configurations (``Report.cells``).
    """
    programs_by = parent_programs(rep, cells)
    rows = [
        r
        for level in LEVELS
        for m in MS
        for fam in ("B", "D")
        for r in site_rows(rep, programs_by, level, m, fam)
    ]
    cross_check_sites(rep, cells, programs_by)
    return pd.DataFrame(rows)


def cross_check_sites(
    rep: Report,
    cells: Sequence[tuple[int, str, str, str, str]],
    programs_by: dict[tuple[str, str], pd.DataFrame],
) -> None:
    """Compares the structural sites of the ``sites`` records with the count of the library.

    The records are those of the clean positives of the configurations without names.

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        cells: (m, label, method, hash, source) of the configurations (``Report.cells``).
        programs_by: Parent programs per (level, model) (``parent_programs``).
    """
    out(
        "   cross-check: structural sites in the detection records (clean positives without names) "
        "vs the library on the parent code"
    )
    for m, label, method, h, _s in cells:
        if with_names(label):
            continue
        for level in LEVELS:
            same = diff = no_list = 0
            for model in rep.models:
                programs = programs_by.get((level, model))
                pos = rep.detection(method, model, h, "positives", level, cache=False)
                if programs is None or pos is None:
                    continue
                lib = {
                    p: (c[label][0] if c is not None else 0)
                    for p, c in zip(programs["parent_id"], programs["counts"], strict=True)
                }
                for parent, extra in zip(
                    pos["parent_id"].astype(str), pos["extra_json"], strict=True
                ):
                    n = structural_records(extra)
                    if n is None:
                        no_list += 1
                    elif n == lib.get(parent, -1):
                        same += 1
                    else:
                        diff += 1
            out(
                f"     m{m:<2} {label:<10} {level}: equal {same}, different {diff}, "
                f"without sites list {no_list}"
            )


Failures = tuple[int, int, int, Counter[str]]


def describe_failures(v: Failures) -> str:
    """Returns the summary of a set of failures: failed/total, ``no_sites`` and the other reasons.

    Args:
        v: Counts of ``count_failures``.
    """
    tot, failed, ns, other = v
    pct = 100 * failed / tot if tot else math.nan
    rest = f", other {sum(other.values())}" + (f" {dict(other.most_common(3))}" if other else "")
    return f"{failed}/{tot} = {pct:.1f}% (no_sites {ns}{rest})"


def count_failures(tables: Iterable[pd.DataFrame]) -> Failures:
    """Counts the detections, the failed ones, those with ``no_sites`` and the other reasons.

    Args:
        tables: Detection tables (``status``, ``extra_json``).
    """
    tot = failed = no_sites = 0
    other: Counter[str] = Counter()
    for t in tables:
        for status, extra in zip(t["status"], t["extra_json"], strict=True):
            tot += 1
            reason = failure_reason(status, extra)
            if reason is None:
                continue
            failed += 1
            if reason == "no_sites":
                no_sites += 1
            else:
                other[reason] += 1
    return tot, failed, no_sites, other


DEV_TEST_PARTS = (
    ("dev", "neg_human", "L1"),
    ("dev", "neg_human", "L2"),
    ("dev", "neg_integration", "L2"),
    ("test", "neg_human", "L1"),
    ("test", "neg_human", "L2"),
    ("test", "neg_human", "L3"),
)


def check_a(rep: Report, cells: Sequence[tuple[int, str, str, str, str]]) -> None:
    """Prints check (a): failed negatives (dev, test) and FAILED L1 positives, by reason.

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        cells: (m, label, method, hash, source) of the configurations (``Report.cells``).
    """
    out("## check a: failed detections (no_sites or other), P8 configurations, both models summed")
    by_part: dict[tuple[str, str, str, str], dict[int, Failures]] = defaultdict(dict)
    for m, label, method, h, source in cells:
        if source == "P6":
            continue
        for split, subject, level in DEV_TEST_PARTS:
            tables = [
                rep.detection(method, model, h, subject, level, split=split) for model in rep.models
            ]
            by_part[(label, split, subject, level)][m] = count_failures(
                t for t in tables if t is not None
            )
    out("   label       split subject          level  m: failed/total (no_sites, other)")
    for (label, split, subject, level), per_m in sorted(
        by_part.items(), key=lambda x: (CONFIG_ORDER[x[0][0]], x[0][1:])
    ):
        first = next(iter(per_m.values()))
        head = f"   {label:<11} {split:<5} {subject:<16} {level}"
        if all(v[:3] == first[:3] for v in per_m.values()):
            out(f"{head}   all m ({','.join(map(str, sorted(per_m)))}): {describe_failures(first)}")
        else:
            for m, v in sorted(per_m.items()):
                out(f"{head}   m{m}: {describe_failures(v)}")
    out("   positives on L1 test with embed FAILED: detection reason on the unchanged code")
    for m, label, method, h, source in cells:
        if source == "P6":
            continue
        tables = []
        tot = 0
        for model in rep.models:
            pos = rep.detection(method, model, h, "positives", "L1", cache=True)
            if pos is None:
                continue
            pos = pos[pos["status"] != "NOT_APPLICABLE"]
            tot += len(pos)
            tables.append(pos[pos["embed_status"] == "FAILED"])
        n, failed, ns, other = count_failures(tables)
        pct = 100 * n / tot if tot else math.nan
        out(
            f"   m{m:<2} {label:<10} embed FAILED {n}/{tot} = {pct:.1f}%: detection no_sites {ns}, "
            f"detection OK (sites present) {n - failed}, other {dict(other)}"
        )


def exec_table(
    rep: Report, cell_kwargs: dict[str, Any], h: str | None, excluded: set[str]
) -> pd.DataFrame | None:
    """Returns the L3 executions as in ``metrics``: ClassEval only, without the classes of D41.

    D41 is a row of ``docs/deviations.md``.

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        cell_kwargs: Fields of the ``Cell`` of the executions.
        h: ``config_hash`` of the cell, ``None`` for the baseline.
        excluded: ``problem_key`` excluded from Pass@1.

    Returns:
        The executions, or ``None`` if the table is missing.
    """
    from bench.pipeline.stage import Cell
    from bench.pipeline.stages.execute import execution_ref
    from bench.pipeline.stages.metrics import TESTED_L3

    t = rep.read(execution_ref(Cell(**cell_kwargs), h))
    if t is None:
        return None
    t = t[t["dataset"].isin(TESTED_L3) & ~t["problem_key"].isin(excluded)]
    return t.reset_index(drop=True)


def id_map(table: pd.DataFrame | None) -> dict[str, str]:
    """Returns ``sample_id`` -> ``parent_id`` of a table (empty if the table is ``None``).

    Args:
        table: Table of marked or attacked samples.
    """
    if table is None:
        return {}
    return dict(zip(table["sample_id"].astype(str), table["parent_id"].astype(str), strict=True))


def broken_samples(
    sub: pd.DataFrame, to_base: dict[str, str], base: pd.DataFrame
) -> tuple[list[str], int]:
    """Returns the broken samples of a problem and the number of fixed ones.

    A sample is broken if the baseline is ``PASSED`` and it is not (it is described with statuses,
    durations and the last line of stderr); it is fixed if the baseline is not ``PASSED`` and it is.

    Args:
        sub: Executions of the problem.
        to_base: ``sample_id`` -> ``sample_id`` of the baseline sample.
        base: Executions of the baseline.
    """
    status_of = dict(zip(base["sample_id"].astype(str), base["status"], strict=True))
    dur_of = dict(zip(base["sample_id"].astype(str), base["duration_s"], strict=True))
    broken, fixed = [], 0
    for sid, status, dur, err in zip(
        sub["sample_id"].astype(str),
        sub["status"],
        sub["duration_s"],
        sub["stderr_tail"],
        strict=True,
    ):
        b = to_base.get(sid, "")
        bs = status_of.get(b)
        if bs == "PASSED" and status != "PASSED":
            last = [x for x in str(err or "").splitlines() if x.strip()]
            tail = last[-1][:70] if last else ""
            broken.append(
                f"{bs}->{status} {float(dur_of.get(b, math.nan)):.2f}s->{float(dur):.2f}s {tail}"
            )
        elif bs is not None and bs != "PASSED" and status == "PASSED":
            fixed += 1
    return broken, fixed


def l3_changes(
    rep: Report,
    model: str,
    cell: tuple[int, str, str, str, str],
    base: pd.DataFrame,
    excluded: set[str],
) -> list[dict[str, Any]]:
    """Returns the L3 problems whose Pass@1 differs from the baseline in a configuration.

    Both the marked samples and the attacked ones are compared.

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        model: Identifier of the generator model.
        cell: (m, label, method, hash, source) of the configuration.
        base: Executions of the baseline.
        excluded: ``problem_key`` excluded from Pass@1.
    """
    from bench.pipeline.stages.attack import attacked_ref
    from bench.pipeline.stages.watermark import watermarked_ref

    m, label, method, h, source = cell
    common = {"model_id": model, "level": "L3", "language": LANGUAGE, "split": SPLIT}
    parent_of = id_map(rep.read(watermarked_ref(method, model, h, "L3", LANGUAGE, SPLIT)))
    found = []
    for table, attack in [(CLEAN, None)] + [(p[2], (p[0], p[1])) for p in POINTS["L3"]]:
        if attack is None:
            kw = {"source": "llm_watermarked", "method": method, **common}
            to_base = parent_of
        else:
            kw = {"source": "attacked", "method": method, "attack_id": attack[0],
                  "attack_params_hash": attack[1], **common}  # fmt: skip
            ref = attacked_ref(attack[0], attack[1], method, model, h, "L3", LANGUAGE, SPLIT)
            to_base = {s: parent_of.get(p, "") for s, p in id_map(rep.read(ref)).items()}
        test = exec_table(rep, kw, h, excluded)
        if test is None:
            continue
        for _, ch in pass_changes(base, test).iterrows():
            sub = test[test["problem_key"] == ch["problem_key"]]
            broken, fixed = broken_samples(sub, to_base, base)
            found.append({
                "model": MODELS_SHORT.get(model, model), "m": m, "config": label,
                "source": source, "table": table, "problem_key": ch["problem_key"],
                "delta_pp_problem": ch["delta_pp"], "broken": len(broken), "fixed": fixed,
                "detail": " | ".join(broken), "known": KNOWN_L3.get(str(ch["problem_key"]), ""),
            })  # fmt: skip
    return found


def check_b(rep: Report, cells: Sequence[tuple[int, str, str, str, str]]) -> pd.DataFrame:
    """Prints check (b): L3 problems whose Pass@1 differs from the baseline, per model.

    The marked samples are those of phase 3, the attacked ones those of phase 4.

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        cells: (m, label, method, hash, source) of the configurations (``Report.cells``).

    Returns:
        One row per (cell, problem) that changes, written to ``CHANGES_CSV``.
    """
    from bench.pipeline.stages.metrics import MetricsStage

    out(
        "## check b: L3 (ClassEval) problems whose Pass@1 differs from the baseline "
        "(phase 3: marked; phase 4: attacked), D41 classes excluded as in metrics"
    )
    excluded = set(MetricsStage(rep.cfg).pass1_excluded())
    found: list[dict[str, Any]] = []
    for model in rep.models:
        kw = {"source": "llm_baseline", "model_id": model, "level": "L3", "language": LANGUAGE,
              "split": SPLIT}  # fmt: skip
        base = exec_table(rep, kw, None, excluded)
        if base is not None:
            for cell in cells:
                found += l3_changes(rep, model, cell, base, excluded)
    frame = pd.DataFrame(found)
    if frame.empty:
        out("   no L3 problem changes Pass@1")
        return frame
    for model in ("deepseek", "qwen"):
        part = frame[frame["model"] == model]
        n_cells = part[["m", "config", "table"]].drop_duplicates().shape[0]
        out(f"   {model}: {len(part)} (cell, problem) changes in {n_cells} cells")
        summary = part.groupby("problem_key").agg(
            cells=("table", "size"), broken=("broken", "sum"), fixed=("fixed", "sum"),
            known=("known", "first"),
        )  # fmt: skip
        for pk, r in summary.sort_values("cells", ascending=False).iterrows():
            out(
                f"     {pk:<26} cells {r['cells']:>3}, samples broken {r['broken']:>3}, "
                f"fixed {r['fixed']:>3}  {r['known'] or 'NOT A KNOWN CASE'}"
            )
        if model != "deepseek":
            continue
        for pk, group in part.sort_values(["m", "config", "table"]).groupby("problem_key"):
            for _, r in group.head(DETAIL_LINES).iterrows():
                out(
                    f"       m{r['m']:<2} {r['config']:<10} {r['table']:<20} {pk}: "
                    f"{r['delta_pp_problem']:+.1f} pp on the problem; {r['detail'] or '-'}"
                )
            if len(group) > DETAIL_LINES:
                out(f"       ... {pk}: {len(group) - DETAIL_LINES} more cells in {CHANGES_CSV}")
    unknown = sorted(set(frame.loc[frame["known"] == "", "problem_key"]))
    out(f"   problems outside the known cases (ClassEval_35, P7.b): {unknown or 'none'}")
    return frame


def check_c(rows: pd.DataFrame) -> pd.DataFrame:
    """Prints check (c): cells with FPR on the human test code above 1%, with Clopper-Pearson.

    Args:
        rows: Rows of ``Report.build_rows``.

    Returns:
        The rows above the limit.
    """
    out(
        f"## check c: cells with human FPR on test above {100 * FPR_LIMIT:.0f}% "
        "(Clopper-Pearson 95%)"
    )
    part = above_limit(rows)
    n_all = int(((rows["model"] != MEAN) & (rows["table"] == CLEAN)).sum())
    out(f"   {len(part)} of {n_all} clean rows (per model)")
    for _, r in part.iterrows():
        n = r["n_neg_human"]
        known_n = n is not None and not pd.isna(n)
        k = round(float(r["fpr_human"]) * float(n)) if known_n else "?"
        ci = fmt(r["fpr_human"], r["fpr_human_lo"], r["fpr_human_hi"])
        tag = "  P6" if r["source"] == "P6" else ""
        out(
            f"   m{r['m']:<2} {r['config']:<10} {r['level']} {r['model']:<8} FPR {ci}  "
            f"({k}/{int(n) if known_n else '?'}){tag}"
        )
    return part


def identity_l1(rep: Report, label: str, h: str, model: str) -> bool:
    """Tells whether the L1 positives of ``multimark_m24`` (phase 1) and of P6 are the same.

    The statuses, scores and decisions with the P6 threshold are compared parent by parent.

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        label: Configuration of P8 at m = 24 with names.
        h: ``config_hash`` of the P6 cell.
        model: Identifier of the generator model.
    """
    p6 = rep.detection("multimark", model, h, "positives", "L1", cache=True)
    p8 = rep.detection("multimark_m24", model, h, "positives", "L1")
    if p6 is None or p8 is None:
        return False
    tau = rep.tau("multimark", model, h)
    a = p6.assign(hit=hits(p6, tau)).set_index("parent_id")
    b = p8.assign(hit=hits(p8, tau)).set_index("parent_id")
    common = a.index.intersection(b.index)
    s_a = pd.to_numeric(a.loc[common, "score"], errors="coerce")
    s_b = pd.to_numeric(b.loc[common, "score"], errors="coerce")
    same = {
        "status": int((a.loc[common, "status"] == b.loc[common, "status"]).sum()),
        "score": int(((s_a == s_b) | (s_a.isna() & s_b.isna())).sum()),
        "decision": int((a.loc[common, "hit"] == b.loc[common, "hit"]).sum()),
    }
    ok = len(common) == len(a) == len(b) and all(v == len(common) for v in same.values())
    out(
        f"     L1 {MODELS_SHORT.get(model, model)}: P6 {len(a)}, multimark_m24 (phase 1) {len(b)}, "
        f"common {len(common)}; same {same}: {'IDENTICAL' if ok else 'DIFFERENT'}"
    )
    return ok


def check_d(
    rep: Report, cells: Sequence[tuple[int, str, str, str, str]], rows: pd.DataFrame
) -> None:
    """Prints check (d): m = 24 with names = P6.

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        cells: (m, label, method, hash, source) of the configurations (``Report.cells``).
        rows: Rows of ``Report.build_rows``.
    """
    out("## check d: m = 24 with names = P6")
    for _m, label, _method, h, source in cells:
        if source != "P6":
            continue
        part = rows[(rows["config"] == label) & (rows["m"] == P6_M) & (rows["model"] != MEAN)]
        checks = part[["check_tpr", "check_msg", "check_bit"]].astype(float).fillna(0)
        equal = bool((checks < TOL).all().all())
        out(
            f"   {label}: {len(part)} rows (per model) read from method "
            f"{sorted(set(part['method']))}, config {sorted(set(part['config_hash']))} "
            f"(P6 {P6_HASHES[label]}); recomputed values equal to the P6 metrics: {equal}"
        )
        if not equal:
            rep.problems.append(f"check d: {label} values differ from the P6 metrics")
        for model in rep.models:
            if not identity_l1(rep, label, h, model):
                rep.problems.append(f"check d: {label} {model} L1 differs from P6")


def sites_latex(mean_sites: pd.DataFrame) -> str:
    """Returns the LaTeX table of the sufficient sites (mean of the models, values with CI).

    Args:
        mean_sites: Rows of the mean of ``sites_analysis``.
    """
    part = mean_sites.sort_values(["level", "m", "family"])
    cols = {
        "prog_struct": "programmi, strutturali",
        "prog_names": "programmi, con nomi",
        "func_struct": "funzioni, strutturali",
        "func_names": "funzioni, con nomi",
    }
    disp = part[["level", "m", "B", "family"]].rename(columns={"family": "famiglia"})
    for c, title in cols.items():
        disp[title] = [
            fmt(v, lo, hi)
            for v, lo, hi in zip(
                part[f"frac_{c}"], part[f"frac_{c}_lo"], part[f"frac_{c}_hi"], strict=True
            )
        ]
    caption = (
        r"P8: frazione di programmi e di funzioni con $N \geq B = m + p$ sul codice di partenza "
        r"dei positivi di test (media dei due modelli, IC 95\% bootstrap per problema); "
        r"strutturali = configurazioni senza nomi, con nomi = siti strutturali più posizioni dei "
        r"nomi. " + CHANCE_TEX
    )
    return latex(disp.astype(str), caption)


def readme(out_dir: Path, written: Iterable[str], captions: Sequence[str], header: str) -> None:
    """Writes the README of ``--out``: header, notes, captions of the figures and list of files.

    Args:
        out_dir: Folder given with ``--out``, where ``README.md`` is written.
        written: Files written, relative to ``--out``.
        captions: One Markdown line per figure (``_save``).
        header: First line of the log: date, host, store and bootstrap resamples.
    """
    lines = [
        "# Report di P8: lunghezza del messaggio dei post-hoc (ADR-020)",
        "",
        header,
        "",
        "Rigenerato dai soli artefatti con `python scripts/report_p8.py --out <cartella>` (sola "
        "lettura dello store). Log: `docs/milestone_logs/P8_report.txt`.",
        "",
        "## Note",
        "",
        *[f"- {n}" for n in NOTES_IT],
        "- ΔTPR = TPR del marcato pulito − TPR dell'attaccato sugli stessi campioni (positivo = "
        "perdita, come ΔPass@1); nel log della fase 4 la colonna `dTPR` aveva il segno opposto.",
        "- IC 95%: bootstrap per problema (1.000 ricampionamenti) per TPR, message_accuracy e "
        "bit_accuracy, appaiato per ΔTPR; Wilson per le quote OK/PARTIAL/FAILED; Clopper-Pearson "
        "per l'FPR sul codice umano; Pass@1 e ΔPass@1 con il bootstrap per problema della "
        "pipeline. Nella media dei due modelli gli stessi problemi ricampionati per i due modelli; "
        "solo il valore per quote, FPR e Pass@1.",
        "- `nreg_k` solo se 2^m ≥ 16·k (`nreg16` per m ≥ 8, `nreg1024` per m = 16, 20, 24), "
        "altrimenti «n/d».",
        "- FPR sul codice umano: uguale nelle tabelle con e senza attacco (i negativi non si "
        "attaccano).",
        "- Siti sufficienti: N contato con `multimark` (copia di P8) sul codice di partenza dei "
        "positivi; N ≥ B è necessario ma non sufficiente per coprire tutte le posizioni (gli "
        "indici di siti diversi possono coincidere).",
        "",
        "## Figure",
        "",
        *captions,
        "",
        "## File",
        "",
        *[f"- `{w}`" for w in written],
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def check_rows(rep: Report, rows: pd.DataFrame, n_cells: int) -> None:
    """Checks the row count, the recomputed values against the pipeline and the attacked pairs.

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        rows: Rows of ``Report.build_rows``.
        n_cells: Number of configurations (P8 and P6) whose rows are expected.
    """
    n_model = int((rows["model"] != MEAN).sum()) if not rows.empty else 0
    want = 2 * n_cells * (3 + 2 * 8 + 3)  # clean (3 levels) + attacks (L1, L2: 8; L3: 3)
    out(f"   rows per model {n_model} (expected {want}), mean rows {len(rows) - n_model}")
    if n_model != want:
        rep.problems.append(f"rows per model {n_model}, expected {want}")
    per_model = rows[rows["model"] != MEAN] if not rows.empty else rows
    for col in ("check_tpr", "check_msg", "check_bit"):
        values = pd.to_numeric(per_model.get(col, pd.Series(dtype=float)), errors="coerce")
        bad, nan = int((values > TOL).sum()), int(values.isna().sum())
        out(f"   {col}: {bad} rows differ from the pipeline, {nan} without the pipeline value")
        if bad or nan:
            rep.problems.append(f"{col}: {bad} rows differ, {nan} missing")
    if "unpaired" in rows.columns:
        unpaired = int(pd.to_numeric(rows["unpaired"], errors="coerce").fillna(0).sum())
        out(f"   attacked rows without a clean parent: {unpaired}")
        if unpaired:
            rep.problems.append(f"{unpaired} attacked rows without a clean parent")


def print_sites(mean_sites: pd.DataFrame) -> None:
    """Prints the table of the sufficient sites (mean of the models).

    Args:
        mean_sites: Rows of the mean of ``sites_analysis``.
    """
    out(
        "   level  m  B  fam  programs struct | programs struct+names | functions struct | "
        "functions struct+names (mean of models)"
    )
    for _, r in mean_sites.sort_values(["level", "m", "family"]).iterrows():
        cells = [
            fmt(r[f"frac_{c}"], r[f"frac_{c}_lo"], r[f"frac_{c}_hi"])
            for c in ("prog_struct", "prog_names", "func_struct", "func_names")
        ]
        out(f"   {r['level']} {r['m']:>3} {r['B']:>2}  {r['family']}   " + " | ".join(cells))


def write_outputs(
    rep: Report,
    out_dir: Path,
    rows: pd.DataFrame,
    sites: pd.DataFrame,
    changes: pd.DataFrame,
    fpr: pd.DataFrame,
    header: str,
) -> None:
    """Writes tables, sites, checks, figures and README in ``out_dir`` (new).

    Args:
        rep: Reader of the store, which collects missing artifacts and problems.
        out_dir: Folder ``--out``, which must not exist.
        rows: Rows of ``Report.build_rows``.
        sites: Rows of ``sites_analysis``.
        changes: Rows of ``check_b``.
        fpr: Rows of ``check_c``.
        header: First line of the log: date, host, store and bootstrap resamples.
    """
    out_dir.mkdir(parents=True)
    written = write_tables(rows, out_dir / "tables")
    sdir = out_dir / "sites"
    sdir.mkdir()
    sites.to_csv(sdir / "sufficient_sites.csv", index=False)
    mean_sites = sites[sites["model"] == MEAN]
    (sdir / "sufficient_sites.tex").write_text(sites_latex(mean_sites), encoding="utf-8")
    written += ["sites/sufficient_sites.csv", "sites/sufficient_sites.tex"]
    cdir = out_dir / "checks"
    cdir.mkdir()
    changes.to_csv(out_dir / CHANGES_CSV, index=False)
    fpr.to_csv(cdir / "fpr_human_above_1pct.csv", index=False)
    written += [CHANGES_CSV, "checks/fpr_human_above_1pct.csv"]
    fdir = out_dir / "figures"
    fdir.mkdir()
    captions: list[str] = []
    fig_clean(rows, fdir, captions, rep.mcss_reference())
    fig_attacks(rows, fdir, captions)
    fig_sites(sites, fdir, captions)
    fig_status(rows, fdir, captions)
    written += sorted(f"figures/{f.name}" for f in fdir.iterdir())
    readme(out_dir, written, captions, f"`{header}`")
    written.append("README.md")
    for w in written:
        out(f"   {w}")


def main(argv: Sequence[str] | None = None) -> int:
    """Writes the report; returns 0, or 1 on an error, a missing artifact or a problem.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--out", type=Path, required=True, help="new folder (must not exist)")
    p.add_argument(
        "--n-boot", type=int, help="bootstrap resamples (default: detection.n_bootstrap)"
    )
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)
    if args.out.exists():
        print(f"[ERROR] {args.out} already exists (never overwritten)", file=sys.stderr)
        return 1

    from bench.config.builder import load_experiment
    from bench.store.artifact_store import ArtifactStore

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    cfg = load_experiment([*paths, "stage=metrics", *args.overrides])
    store = ArtifactStore(Path(cfg.paths.artifacts))
    n_boot = args.n_boot or int(cfg.detection.n_bootstrap)
    rep = Report(cfg, store, n_boot)
    header = (
        f"P8 report (ADR-020), {datetime.now().astimezone().isoformat(timespec='seconds')}, "
        f"{socket.gethostname()}; store {cfg.paths.artifacts}; bootstrap {n_boot}"
    )
    out(f"# {header}")
    out("## fixed notes")
    for n in NOTES_EN:
        out(f"   - {n}")

    cells = rep.cells()
    out(
        f"## cells: {len(cells)} configurations ({sum(c[4] == 'P8' for c in cells)} of P8, "
        f"{sum(c[4] == 'P6' for c in cells)} of P6 at m = 24 with names)"
    )
    for m, label, method, h, source in cells:
        out(f"   m{m:<2} B={B_OF[m]:<2} {label:<10} {method:<14} {h} {source}")
    rep.check_frozen(cells)

    out("## rows (recomputed from the detections and compared with the pipeline metrics)")
    rows = rep.build_rows(cells)
    check_rows(rep, rows, len(cells))

    out("## sufficient sites (N >= B), library on the parent code of the test positives")
    sites = sites_analysis(rep, cells)
    print_sites(sites[sites["model"] == MEAN])

    check_a(rep, cells)
    changes = check_b(rep, cells)
    fpr = check_c(rows)
    check_d(rep, cells, rows)

    out("## outputs")
    write_outputs(rep, args.out, rows, sites, changes, fpr, header)

    missing = sorted(set(rep.missing))
    out(f"## missing artifacts: {len(missing)}")
    for x in missing[:50]:
        out(f"   MISSING {x}")
    out(f"## problems: {len(rep.problems)}")
    for x in rep.problems:
        out(f"   PROBLEM {x}")
    return 0 if not missing and not rep.problems else 1


if __name__ == "__main__":
    sys.exit(main())
