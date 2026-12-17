"""Summary of milestone M7: thresholds and metrics with CI per method, model and language.

Usage (with bench-core):
    python scripts/report_metrics.py [--artifacts DIR] [--level L1] [--split dev] [--method M]
                                     [--final] [--config HASH [HASH ...]]

For every cell it prints the threshold (with the FPR reached on the dev negatives, the sample size
and the flags ``provisional``, ``underpowered`` and ``unreachable``), the thresholds of the
secondary scores and all the metrics with their interval; then the rate of successful embedding and
the eligible sites of the marked samples (manifest of the watermark stage, item 15 of the project
TODO list).

With ``--final`` it reads the metrics with the final thresholds on L1+L2 (``metrics_L1L2/`` and
``thresholds/.../L1L2/``), as on the test split of milestone M10 (ADR-013).

With ``--config`` only the cells of those configurations are printed (for example those of the
second round of P2, a phase of ``PIPELINE_metodo.md``, the specification of the MultiMark library,
with the new library: ``scripts/posthoc_config_hashes.py``). A configuration with the detection but
without the metrics (a point of the sweep of ``configs/hpo/<method>.yaml`` for which the ``metrics``
stage has not been run yet with ``hpo.grid``, ADR-017 §5) is printed anyway, with the calibrated
threshold and the fixed-threshold rows computed from the detection.

**Fixed theoretical threshold (multimark pipeline v1.3.0).** For ``mcss`` and ``multimark`` the main
score is ``-log10 p`` with an exact ``p``, so besides the calibrated threshold of the benchmark
(which stays the rule, for comparability) the fixed threshold ``score >= 2`` (p ≤ 0.01) is reported,
set before any result on the test split: TPR on the positives, FPR on human code (``neg_human``) and
on LLM code without watermark (``neg_llm``), per level (every cell is a level). Same decision as the
``metrics`` stage (``bench.metrics.calibration.detected``: detection succeeded, embedding not
``FAILED``, ``score >= threshold``); Clopper-Pearson intervals per sample (without the per-problem
bootstrap of the ``metrics`` stage).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_ARTIFACTS = "/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench/artifacts"
# Fixed theoretical threshold: score = -log10 p >= 2, that is p <= 0.01 (multimark pipeline v1.3.0).
THEORETICAL_THRESHOLD = 2.0
THEORETICAL_METHODS = ("mcss", "multimark")
# (name of the row, subject of the detection)
FIXED_SUBJECTS = (("tpr", "positives"), ("fpr_human", "neg_human"), ("fpr_llm", "neg_llm"))


def _manifest(path: Path) -> dict:  # type: ignore[type-arg]
    """Returns the manifest of an artifact (empty if missing).

    Args:
        path: Parquet of the artifact; its manifest is ``<path>.manifest.json``.
    """
    file = Path(f"{path}.manifest.json")
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else {}


def _fmt(value: object) -> str:
    """Formats a value: 4 decimals for a float, ``-`` if it is missing or NaN.

    Args:
        value: Metric, bound or count to print.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def rate_at(table: pd.DataFrame, threshold: float) -> tuple[int, int]:
    """Returns (detected, samples) at the threshold, with the decision of the ``metrics`` stage.

    Args:
        table: Detection table of one subject.
        threshold: Score threshold (calibrated, or the theoretical 2.0).
    """
    from bench.metrics.calibration import detected

    embed = table["embed_status"] if "embed_status" in table else pd.Series([None] * len(table))
    hits = sum(
        detected(
            None if pd.isna(s) else float(s),
            str(st),
            None if pd.isna(e) else str(e),
            threshold,
        )
        for s, st, e in zip(
            pd.to_numeric(table["score"], errors="coerce"), table["status"], embed, strict=True
        )
    )
    return int(hits), len(table)


def fixed_lines(
    root: Path, meth: str, model: str, cfg_hash: str, stem: str, threshold: float, label: str
) -> list[str]:
    """Returns the TPR, human FPR and LLM FPR lines of the cell at the threshold ``threshold``.

    Args:
        root: Root of the artifacts (``--artifacts``).
        meth: Name of the method of the cell.
        model: Generator model of the cell.
        cfg_hash: ``config_hash`` of the cell.
        stem: ``<level>_<language>_<split>`` of the cell.
        threshold: Score threshold (calibrated, or the theoretical 2.0).
        label: Heading line of the block.
    """
    from bench.metrics.stats import clopper_pearson

    lines = [f"  {label}"]
    for name, subject in FIXED_SUBJECTS:
        path = root / "detection" / meth / model / cfg_hash / subject / f"{stem}.parquet"
        if not path.is_file():
            lines.append(f"    {name:<30} -  (no {subject} detection)")
            continue
        k, n = rate_at(pd.read_parquet(path), threshold)
        low, high = clopper_pearson(k, n)
        value = k / n if n else float("nan")
        lines.append(
            f"    {name:<30} {_fmt(value):>9}  [{_fmt(low)}, {_fmt(high)}]"
            f"  {k}/{n}  clopper_pearson"
        )
    return lines


def _threshold(threshold_file: Path) -> dict[str, Any] | None:
    """Returns the content of a threshold file (``None`` if missing).

    Args:
        threshold_file: JSON of the threshold set.
    """
    if not threshold_file.is_file():
        return None
    data: dict[str, Any] = json.loads(threshold_file.read_text(encoding="utf-8"))
    return data


def _threshold_lines(t: dict[str, Any]) -> list[str]:
    """Returns the lines of the threshold: value, FPR reached, flags and secondary thresholds.

    Args:
        t: Content of the threshold file.
    """
    flags = [k for k in ("provisional", "underpowered") if t.get(k)]
    if t.get("threshold") == "Infinity":
        flags.append("unreachable")
    lines = [
        f"threshold {t['threshold']}  achieved FPR dev {_fmt(t['achieved_fpr_dev'])}"
        f"  n_neg {t['n_negatives']}  levels {t.get('levels')}  {' '.join(flags)}"
    ]
    for name, sec in (t.get("secondary") or {}).items():
        lines.append(
            f"  secondary {name}: threshold {sec['threshold']}"
            f"  achieved FPR dev {_fmt(sec['achieved_fpr_dev'])}"
        )
    return lines


def _write(lines: Sequence[str]) -> None:
    """Writes the lines on stdout.

    Args:
        lines: Printed lines of one cell, without newlines.
    """
    sys.stdout.write("".join(f"{line}\n" for line in lines))


def find_cells(
    root: Path, level: str, split: str, method: str | None, final: bool,
    configs: Sequence[str] | None,
) -> list[tuple[Path, str, str, str, bool]]:  # fmt: skip
    """Returns (path, method, model, hash, sweep point) of the cells to print.

    The cells with the metrics come first; with ``configs`` also the sweep points (detection of the
    positives without metrics), with the path of the detection.

    Args:
        root: Root of the artifacts (``--artifacts``).
        level: Data level of the cells.
        split: Data split of the cells.
        method: Method of the cells (all if ``None``).
        final: Whether to read the metrics with the final L1+L2 thresholds.
        configs: ``config_hash`` values to keep (all if ``None``).
    """
    pattern = f"{method or '*'}/*/*/{level}_*_{split}.parquet"
    folder = root / ("metrics_L1L2" if final else "metrics")
    paths = sorted(folder.glob(pattern))
    if configs is not None:
        paths = [p for p in paths if p.parts[-2] in configs]
    cells = [(p, p.parts[-4], p.parts[-3], p.parts[-2], False) for p in paths]
    if configs is not None:
        seen = {(m, mo, h, p.stem) for p, m, mo, h, _ in cells}
        detection = root / "detection"
        for p in sorted(detection.glob(f"{method or '*'}/*/*/positives/{level}_*_{split}.parquet")):
            meth, model, cfg_hash = p.parts[-5], p.parts[-4], p.parts[-3]
            if cfg_hash in configs and (meth, model, cfg_hash, p.stem) not in seen:
                cells.append((p, meth, model, cfg_hash, True))
    return cells


def cell_lines(
    root: Path, path: Path, meth: str, model: str, cfg_hash: str, is_sweep: bool, final: bool
) -> list[str]:
    """Returns the lines of a cell (see the module docstring).

    Args:
        root: Root of the artifacts (``--artifacts``).
        path: Metrics file of the cell, or detection file of a sweep point.
        meth: Name of the method of the cell.
        model: Generator model of the cell.
        cfg_hash: ``config_hash`` of the cell.
        is_sweep: Whether the cell is a sweep point without metrics.
        final: Whether the thresholds are the final L1+L2 ones.
    """
    level, language, split = path.stem.split("_")
    note = "; no metrics: sweep point, rates from the detection" if is_sweep else ""
    lines = ["", f"##### {meth} {model} {language} ({level} {split}, config {cfg_hash}{note})"]
    threshold_dir = root / "thresholds" / meth / model / language
    t = _threshold((threshold_dir / "L1L2" if final else threshold_dir) / f"{cfg_hash}.json")
    if t is not None:
        lines += _threshold_lines(t)
    if is_sweep:
        if t is not None and t.get("threshold") not in (None, "Infinity"):
            tau = float(t["threshold"])
            label = f"calibrated threshold {tau:.6g}:"
            lines += fixed_lines(root, meth, model, cfg_hash, path.stem, tau, label)
    else:
        if _manifest(path).get("extra", {}).get("not_applicable"):
            return [*lines, "NOT_APPLICABLE"]
        for row in pd.read_parquet(path).itertuples():
            lines.append(
                f"  {row.name:<32} {_fmt(row.value):>9}  [{_fmt(row.ci_low)}, "
                f"{_fmt(row.ci_high)}]  n={row.n}  {row.ci_method}"
            )
    if meth in THEORETICAL_METHODS:
        label = (
            f"theoretical threshold score >= {THEORETICAL_THRESHOLD:g} (p <= 0.01, "
            "fixed; pipeline v1.3.0):"
        )
        lines += fixed_lines(root, meth, model, cfg_hash, path.stem, THEORETICAL_THRESHOLD, label)
    marked = root / "watermarked" / meth / model / cfg_hash / f"{path.stem}.parquet"
    mextra = _manifest(marked).get("extra", {})
    if mextra:
        lines.append(
            f"  embed_success_rate {_fmt(mextra.get('embed_success_rate'))}"
            f"  n_sites {json.dumps(mextra.get('n_sites'))}"
        )
    return lines


def report(
    root: Path,
    level: str,
    split: str,
    method: str | None,
    final: bool = False,
    configs: Sequence[str] | None = None,
) -> None:
    """Prints all the cells, or a line if there are none.

    Args:
        root: Root of the artifacts (``--artifacts``).
        level: Data level of the cells.
        split: Data split of the cells.
        method: Method of the cells (all if ``None``).
        final: Whether to read the metrics with the final L1+L2 thresholds.
        configs: ``config_hash`` values to keep (all if ``None``).
    """
    cells = find_cells(root, level, split, method, final, configs)
    if not cells:
        folder = root / ("metrics_L1L2" if final else "metrics")
        sys.stdout.write(
            f"no metrics under {folder} for {method or '*'}/*/*/{level}_*_{split}.parquet\n"
        )
        return
    for path, meth, model, cfg_hash, is_sweep in cells:
        _write(cell_lines(root, path, meth, model, cfg_hash, is_sweep, final))


def main(argv: Sequence[str] | None = None) -> None:
    """Prints the summary of the requested cells.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", default=DEFAULT_ARTIFACTS)
    parser.add_argument("--level", default="L1")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--method", default=None)
    parser.add_argument("--final", action="store_true", help="soglie definitive su L1+L2")
    parser.add_argument("--config", nargs="+", help="solo queste configurazioni (config_hash)")
    args = parser.parse_args(argv)
    report(Path(args.artifacts), args.level, args.split, args.method, args.final, args.config)


if __name__ == "__main__":
    main()
