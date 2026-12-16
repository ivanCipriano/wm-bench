"""Spaces lost before ``!``, ``?``, ``,``, ``.`` in the generated code: methods against baseline.

Usage (with bench-core, on the login node, no job):
    python scripts/check_decode_spaces.py [--artifacts DIR]

Request of the user of 24 October 2026. With ``clean_up_tokenization_spaces`` on, ``decode``
replaces `` !`` with ``!`` (and the same for ``?``, ``,``, ``.`` and `` 's``) in the whole text:
in a group of samples generated this way those sequences **never appear**, while in the baseline
(`` !=``, ``a ? b : c``) they are frequent. For each group (source, method, model, language) it
prints the occurrences per sample in the text (``raw_output``, or ``code`` if missing; the empty
samples, such as the ``NOT_APPLICABLE`` ones, are counted apart) and marks as ``SUSPECT`` the
groups with zero occurrences of a sequence that, in the baseline of the same model and language,
appears at least once every 20 samples. It only reads the artifacts: baseline, twin baseline and
watermarked samples.

Attributes:
    DEFAULT_ARTIFACTS: Root of the artifacts on the cluster.
    PATTERNS: Sequences that ``clean_up_tokenization_spaces`` removes.
    MIN_BASELINE_RATE: Minimum rate in the baseline (at least one occurrence every 20 samples)
        for a missing sequence to be suspect.
    MIN_SAMPLES: Minimum number of samples with text for a group to be judged.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

DEFAULT_ARTIFACTS = "/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench/artifacts"
PATTERNS = (" !", " ?", " ,", " .", " 's")
MIN_BASELINE_RATE = 0.05
MIN_SAMPLES = 100


def _groups(root: Path) -> dict[tuple[str, str, str, str], list[Path]]:
    """Groups the artifacts by source, method, model and language.

    The language comes from the name of the file.

    Args:
        root: Root of the artifacts.

    Returns:
        The files of each (source, method, model, language) group.
    """
    groups: dict[tuple[str, str, str, str], list[Path]] = defaultdict(list)
    for path in sorted((root / "baseline").glob("*/*.parquet")):
        groups[("baseline", "-", path.parent.name, path.stem.split("_")[1])].append(path)
    for path in sorted((root / "baseline").glob("*/twin/*/*/*.parquet")):
        model, method = path.parents[3].name, path.parents[1].name
        groups[("twin", method, model, path.stem.split("_")[1])].append(path)
    for path in sorted((root / "watermarked").glob("*/*/*/*.parquet")):
        method, model = path.parents[2].name, path.parents[1].name
        groups[("marked", method, model, path.stem.split("_")[1])].append(path)
    return groups


def _rates(paths: list[Path]) -> tuple[dict[str, int], dict[str, float]]:
    """Counts the occurrences per sample of each pattern in the non-empty texts.

    The text is ``raw_output`` if present, otherwise ``code`` (ACW does not generate: its
    watermarked sample only has ``code``).

    Args:
        paths: Files of a group.

    Returns:
        The counts of samples (``total``, ``raw``, ``code_only``, ``empty``) and the occurrences
        per sample of each pattern.
    """
    texts: list[str] = []
    counts = {"total": 0, "raw": 0, "code_only": 0, "empty": 0}
    for path in paths:
        table = pd.read_parquet(path)
        if "raw_output" in table.columns:
            raw = table["raw_output"]
        else:
            raw = pd.Series([None] * len(table))
        for r, c in zip(raw.fillna(""), table["code"].fillna(""), strict=True):
            counts["total"] += 1
            if str(r):
                counts["raw"] += 1
                texts.append(str(r))
            elif str(c):
                counts["code_only"] += 1
                texts.append(str(c))
            else:
                counts["empty"] += 1
    n = len(texts)
    return counts, {p: (sum(t.count(p) for t in texts) / n if n else 0.0) for p in PATTERNS}


def main() -> int:
    """Prints the occurrences of the patterns for every group and marks the suspect ones.

    Returns:
        Always 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifacts", default=DEFAULT_ARTIFACTS)
    args = parser.parse_args()
    groups = _groups(Path(args.artifacts))
    rates = {key: _rates(paths) for key, paths in groups.items()}
    header = f"{'source':<8} {'method':<11} {'model':<20} {'lang':<10} {'n':>6} {'raw':>6} "
    header += f"{'code':>6} {'empty':>6}  "
    sys.stdout.write(header + "  ".join(f"{p!r:>6}" for p in PATTERNS) + "  flag\n")
    suspects = 0
    for key in sorted(rates):
        source, method, model, lang = key
        counts, rate = rates[key]
        n = counts["raw"] + counts["code_only"]
        base = rates.get(("baseline", "-", model, lang), ({}, {}))[1]
        missing = [
            p
            for p in PATTERNS
            if source != "baseline"
            and n >= MIN_SAMPLES
            and rate[p] == 0
            and base.get(p, 0.0) >= MIN_BASELINE_RATE
        ]
        flag = f"SUSPECT (absent: {', '.join(repr(p) for p in missing)})" if missing else ""
        if n == 0:
            flag = "no text (all samples empty)"
        suspects += bool(missing)
        cells = "  ".join(f"{rate[p]:>6.3f}" for p in PATTERNS)
        sizes = " ".join(f"{counts[k]:>6}" for k in ("total", "raw", "code_only", "empty"))
        row = f"{source:<8} {method:<11} {model:<20} {lang:<10} {sizes}  {cells}  {flag}"
        sys.stdout.write(row + "\n")
    sys.stdout.write(f"##### groups {len(rates)}, suspect {suspects}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
