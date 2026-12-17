"""Compares two ``metrics_long.csv`` files (read only).

It prints the values present in both that differ, and the counts of the rows present in one only.

Usage::

    python -I scripts/confronta_metrics_long.py OLD.csv NEW.csv [--tol 1e-9]

It prints on stdout and writes no file.

Attributes:
    KEYS: Columns that identify a row.
    VALUES: Columns compared with the tolerance.
"""

import argparse
import sys

import pandas as pd

KEYS = ["method", "model_id", "level", "language", "attack", "params", "label", "metric"]
VALUES = ["value", "ci_low", "ci_high", "n"]


def load(path: str) -> pd.DataFrame:
    """Reads a ``metrics_long.csv`` with ``attack``, ``params`` and ``label`` as strings.

    The three columns are added empty if missing, and their missing values become empty strings.

    Args:
        path: CSV file to read.
    """
    t = pd.read_csv(path, dtype={"params": str, "attack": str, "label": str})
    for k in ("attack", "params", "label"):
        if k not in t:
            t[k] = ""
        t[k] = t[k].fillna("")
    return t


def main() -> int:
    """Prints the rows in one file only and the values that differ; returns 0."""
    p = argparse.ArgumentParser()
    p.add_argument("old")
    p.add_argument("new")
    p.add_argument("--tol", type=float, default=1e-9)
    a = p.parse_args()
    old, new = load(a.old), load(a.new)
    keys = [k for k in KEYS if k in old and k in new]
    for name, t in (("old", old), ("new", new)):
        dup = int(t.duplicated(keys).sum())
        print(f"# {name}: {len(t)} rows, {dup} duplicated keys")
    m = old.merge(new, on=keys, how="outer", suffixes=("_old", "_new"), indicator=True)
    only_old, only_new = m[m["_merge"] == "left_only"], m[m["_merge"] == "right_only"]
    both = m[m["_merge"] == "both"]
    print(f"# rows in both {len(both)}, only old {len(only_old)}, only new {len(only_new)}")
    for title, part in (("only in old", only_old), ("only in new", only_new)):
        print(f"\n## {title}, by method and metric")
        for (meth, met), n in part.groupby(["method", "metric"]).size().items():
            print(f"  {meth:<11}{met:<45}{n}")
    print(f"\n## values that differ (|old - new| > {a.tol:g}, or NaN on one side only)")
    n_diff = 0
    for v in [c for c in VALUES if f"{c}_old" in both and f"{c}_new" in both]:
        x = pd.to_numeric(both[f"{v}_old"], errors="coerce")
        y = pd.to_numeric(both[f"{v}_new"], errors="coerce")
        bad = ((x - y).abs() > a.tol) | (x.isna() != y.isna())
        for _, r in both[bad].iterrows():
            n_diff += 1
            key = " ".join(str(r[k]) for k in keys if str(r[k]))
            print(f"  {v:<8}{key}: old {r[f'{v}_old']} new {r[f'{v}_new']}")
    print(f"\n## summary: {n_diff} differing values on {len(both)} common rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
