"""Report of milestone M14 from the artifacts only (``bench.report``).

Usage (with bench-core, login node, no job):
    python scripts/report.py                     # writes in $WMB/report/
    python scripts/report.py --repo-copy         # also copies tables and figures to report/
    python scripts/report.py --with-posthoc --out DIR   # P6: also mcss and multimark
    python scripts/report.py --with-p7a --with-capacity --out DIR   # thesis: P7.a and capacity

It regenerates everything every time (CSV and LaTeX tables, PDF and PNG figures, efficiency, README
with the exclusions of invariant I6 and the deviations of configs/report/annotations.yaml); it does
not write into the artifacts. P6 and P7.a are phases of ``PIPELINE_metodo.md``, the specification of
the MultiMark library.

With ``--with-posthoc`` (P6, ADR-019) the report also includes ``mcss`` and ``multimark``, with the
``label`` column of the configuration and the attack tables on L2 and L3; it needs ``--out`` with a
folder that does not exist (no report already written is overwritten) and does not copy into the
repository. Without the option the report of the five methods is the one of before.

With ``--with-p7a`` (P7.a, ADR-018 §5: T1.6 and T2.5 of ACW, STONE and MCGMark on L1 and L2, table
``attacks_P7a``) and ``--with-capacity`` (capacity of MCGMark in the attack tables and
capacity–length curve) the thesis additions for the five methods (docstring of ``bench.report``);
``--with-p7a`` is not combined with ``--with-posthoc``.

Guard: with ``--out`` the folder must not exist (no report already written is overwritten); without
``--out`` the report is regenerated in ``$WMB/report`` as before.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from bench.config.builder import config_dir, load_experiment
from bench.report import METHODS, POSTHOC_METHODS, build_report
from bench.store.artifact_store import ArtifactStore


def main(argv: list[str] | None = None) -> int:
    """Builds the report (and optionally copies it into the repository); returns 0.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="default: $WMB/report")
    parser.add_argument("--repo-copy", action="store_true")
    parser.add_argument("--with-posthoc", action="store_true",
                        help="also mcss and multimark (P6); needs a new --out folder")  # fmt: skip
    parser.add_argument(
        "--with-p7a",
        action="store_true",
        help="also T1.6 and T2.5 of ACW, STONE, MCGMark (table attacks_P7a)",
    )
    parser.add_argument(
        "--with-capacity",
        action="store_true",
        help="MCGMark capacity in the attack tables, capacity curves",
    )
    args = parser.parse_args(argv)
    if args.out is not None and Path(args.out).exists():
        parser.error(f"{args.out} exists: a report is never overwritten (choose a new --out)")
    if args.with_p7a and args.with_posthoc:
        parser.error("--with-p7a is not combined with --with-posthoc")
    methods: tuple[str, ...] = METHODS
    if args.with_posthoc:
        if args.out is None or args.repo_copy:
            parser.error("--with-posthoc needs --out (a new folder) and no --repo-copy")
        if Path(args.out).exists():
            parser.error(f"{args.out} exists: the P6 report is never overwritten")
        methods = (*METHODS, *POSTHOC_METHODS)
    cfg = load_experiment(["paths=cluster", "stage=metrics"])
    out = Path(args.out) if args.out else Path(cfg.paths.wmb) / "report"
    written = build_report(ArtifactStore(Path(cfg.paths.artifacts)), cfg, out,
                           config_dir() / "report" / "annotations.yaml", methods,
                           p7a=args.with_p7a, capacity=args.with_capacity)  # fmt: skip
    sys.stdout.write("\n".join(written) + f"\nreport in {out}\n")
    if args.repo_copy:
        target = Path(__file__).resolve().parent.parent / "report"
        for sub in ("tables", "figures"):
            if (out / sub).is_dir():
                shutil.copytree(out / sub, target / sub, dirs_exist_ok=True)
        shutil.copy2(out / "README.md", target / "README.md")
        sys.stdout.write(f"copied to {target}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
