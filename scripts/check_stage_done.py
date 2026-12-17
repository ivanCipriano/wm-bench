"""Checks that a stage has finished: every output of every planned cell exists and is complete.

It plans the cells as ``bench submit`` does (``CellPlanner`` with the same Hydra overrides) and, for
every cell, looks at the outputs of the stage with the criterion the pipeline uses to skip a cell
(``ArtifactStore.exists``: file, ``complete`` manifest, same size). It prints the missing cells (at
most ``--show``) and a summary; it exits with 0 if nothing is missing, 1 otherwise. It writes
nothing and submits no job: the phased scripts (``scripts/run_p2_round2.sh``) use it so as not to
start before the previous stage has finished.

It runs in **bench-core**, on the login node::

    python scripts/check_stage_done.py stage=watermark methods=[mcss,multimark] levels=[L1,L2] \\
        splits=[dev] languages=[python] [hpo.grid=multimark] [--show 20]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Prints the missing outputs of the stage; returns 0 if none, 1 if some, 2 on error.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--show", type=int, default=20, help="missing cells to print")
    p.add_argument("overrides", nargs="+", help="Hydra overrides, stage=<name> required")
    args = p.parse_args(argv)
    if not any(o.startswith("stage=") for o in args.overrides):
        print("[ERROR] stage=<name> is required", file=sys.stderr)
        return 2

    import bench.pipeline.stages  # noqa: F401  (popola STAGES)
    from bench.config.builder import load_experiment
    from bench.domain.errors import BenchError
    from bench.pipeline.stage import CellPlanner
    from bench.registry import STAGES
    from bench.store.artifact_store import ArtifactStore

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    try:
        cfg = load_experiment([*paths, *args.overrides])
        stage_cls = STAGES.get(cfg.stage)
        stage = stage_cls.create(cfg)
        store = ArtifactStore(cfg.paths.artifacts)
        cells = CellPlanner(cfg).cells_for(stage_cls)
        missing = []
        for cell in cells:
            refs = [str(r.path) for r in stage.outputs(cell) if not store.exists(r)]
            if refs:
                missing.append((cell, refs))
    except BenchError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    for cell, refs in missing[: args.show]:
        print(f"[MISSING] {cell.key()}: {', '.join(refs)}")
    if len(missing) > args.show:
        print(f"... and {len(missing) - args.show} more")
    done = len(cells) - len(missing)
    status = "DONE" if not missing else "NOT DONE"
    print(f"{cfg.stage}: {done}/{len(cells)} cells complete: {status}")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
