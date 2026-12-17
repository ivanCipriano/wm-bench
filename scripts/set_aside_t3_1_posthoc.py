"""Sets aside the T3.1 test artifacts of ``mcss`` and ``multimark`` made before a fix.

The fix of 26 November 2026 is in ``RemarkAttack._post_hoc_multibit``; see the P6 rows of
``docs/deviations.md``. T3.1 is the re-marking attack of the benchmark and P6 a phase of
``PIPELINE_metodo.md``, the specification of the MultiMark library.

Usage (with bench-core, login node, no job):
    python scripts/set_aside_t3_1_posthoc.py                           # print only (v1)
    python scripts/set_aside_t3_1_posthoc.py --apply                   # rename (v1)
    python scripts/set_aside_t3_1_posthoc.py --stage detect [--apply]  # detection of v2

Before the fix T3.1 treated the ``PARTIAL`` status of the library (embedding succeeded with fewer
sites than the 24 bits) as an error, and almost all the samples ended in ``TOOL_ERROR`` with the
code marked with k1. The hash of T3.1 does not change (``version`` and ``catalog_version`` stay 1:
the change would apply to all the methods and ``configs/attack/t3_1_remark.yaml`` is frozen), so the
old results are moved next to themselves with a suffix and the chains redo the missing cells.

``--stage all`` (default, v1): for every frozen cell (L1, python, test; for ``multimark`` the two
configurations) the artifacts that depend on the attacked code: ``attacked``, ``execution`` of the
attacked samples, ``detection`` with k1 and with k2 of the attacked samples, T3.1 metrics and
metrics of the re-marking, with the suffix ``.v1_partial_bug``.

``--stage detect`` (v2): the detection of v2 had resumed the scores of v1 from the work folder of
the worker (``_runs/detect/...``), because the resume recognizes the items only by ``item_id`` and
the ids of the attacked samples do not depend on the code (P6 rows of ``docs/deviations.md``). With
the suffix ``.v2_stale_detect`` the script moves the ``detection`` with k1 and with k2 of the
attacked samples, the T3.1 and re-marking metrics and the two work folders of the detection of the
attacked samples (k1 and k2). Attack and execution of v2 stay: the attack resumed worker results
computed on the same input (code marked with k1, key k2, same seed), the execution started again
from zero because its resume file checks the sha256 of the inputs.

Data and manifest become ``<file><suffix>`` and ``<manifest><suffix>``, the folders
``<folder><suffix>``: no file is deleted, none is overwritten (if a destination exists the script
stops before moving). These always stay where they are: the detection with k2 on dev and on the
unattacked test, the k2 thresholds and their freeze (they do not depend on the attacked code) and
the work folder of the attack in ``_runs/attack/``.

Attributes:
    METHODS: Post-hoc methods whose artifacts are set aside.
    ATTACK: Attack whose artifacts are set aside (T3.1).
    LEVEL: Data level of the T3.1 cells.
    LANGUAGE: Language of the T3.1 cells.
    SPLIT: Split of the T3.1 cells.
    SUFFIX: Suffix of the v1 artifacts.
    SUFFIXES: Suffix by ``--stage``.
    FIRST: Index of the first artifact of ``t3_1_refs`` (in order) per stage: all of them, or from
        the detection on.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from bench.attacks.base import grid_attacks
from bench.config.builder import load_experiment
from bench.hpo.freeze import FINAL_LEVELS, load_freeze
from bench.pipeline.stage import Cell
from bench.pipeline.stages.attack import attacked_ref, attacked_subject
from bench.pipeline.stages.detect import detection_ref
from bench.pipeline.stages.execute import execution_ref
from bench.pipeline.stages.metrics import metrics_ref
from bench.pipeline.stages.remark import remark_metrics_ref
from bench.store.artifact_store import ArtifactStore
from bench.store.refs import ArtifactRef

METHODS = ("mcss", "multimark")
ATTACK, LEVEL, LANGUAGE, SPLIT = "T3.1", "L1", "python", "test"
SUFFIX = ".v1_partial_bug"
SUFFIXES = {"all": SUFFIX, "detect": ".v2_stale_detect"}
FIRST = {"all": 0, "detect": 2}


def frozen_cells(store: ArtifactStore, method: str) -> list[tuple[str, str, str]]:
    """Returns (name, model, config_hash) of the frozen L1 python cells.

    Args:
        store: Store of the artifacts (``paths.artifacts`` of the cluster).
        method: Name of the post-hoc method (``mcss`` or ``multimark``).
    """
    record = load_freeze(store, method)
    if record is None:
        raise SystemExit(f"##### {method}: NOT FROZEN")
    out = []
    for cell in record.cells:
        if cell.language != LANGUAGE or cell.not_applicable or cell.config_hash is None:
            continue
        name = f"{method} {cell.label or ''} {cell.model_id} {cell.config_hash}"
        out.append((name.replace("  ", " "), cell.model_id, cell.config_hash))
    return out


def t3_1_refs(
    store: ArtifactStore, method: str, stage: str = "all"
) -> list[tuple[str, ArtifactRef]]:
    """Returns (cell name, reference) of the T3.1 test artifacts of the frozen cells.

    With ``stage="detect"`` only from the detection on.

    Args:
        store: Store of the artifacts (``paths.artifacts`` of the cluster).
        method: Name of the post-hoc method (``mcss`` or ``multimark``).
        stage: ``all`` (v1) or ``detect`` (v2).
    """
    ((params_hash, _),) = grid_attacks(ATTACK).items()
    subject = attacked_subject(ATTACK, params_hash)
    attack = (ATTACK, params_hash)
    out = []
    for name, model, h in frozen_cells(store, method):
        base = Cell(
            method=method, model_id=model, level=LEVEL, language=LANGUAGE, split=SPLIT,
            attack_id=ATTACK, attack_params_hash=params_hash,
        )  # fmt: skip
        refs = [
            attacked_ref(ATTACK, params_hash, method, model, h, LEVEL, LANGUAGE, SPLIT),
            execution_ref(replace(base, source="attacked"), h),
            detection_ref(method, model, h, subject, LEVEL, LANGUAGE, SPLIT),
            detection_ref(method, model, h, subject, LEVEL, LANGUAGE, SPLIT, "k2"),
            metrics_ref(method, model, h, LEVEL, LANGUAGE, SPLIT, FINAL_LEVELS, attack),
            remark_metrics_ref(
                method, model, h, LEVEL, LANGUAGE, SPLIT, list(FINAL_LEVELS), attack
            ),  # fmt: skip
        ]
        out += [(name, ref) for ref in refs[FIRST[stage] :]]
    return out


def detect_run_dirs(store: ArtifactStore, method: str) -> list[tuple[str, Path]]:
    """Returns the work folders of the detection of the attacked samples, with k1 and k2.

    They are built as in ``DetectStage.run``:
    ``_runs/detect/<method>/<model>/<config>/[k2/]<subject>/<cell>``.

    Args:
        store: Store of the artifacts (``paths.artifacts`` of the cluster).
        method: Name of the post-hoc method (``mcss`` or ``multimark``).
    """
    ((params_hash, _),) = grid_attacks(ATTACK).items()
    subject = attacked_subject(ATTACK, params_hash)
    out = []
    for name, model, h in frozen_cells(store, method):
        for key in ((), ("k2",)):
            base = store.root.joinpath("_runs", "detect", method, model, h, *key)
            out.append((name, base / subject / f"{LEVEL}_{LANGUAGE}_{SPLIT}"))
    return out


def moves(store: ArtifactStore, ref: ArtifactRef, suffix: str = SUFFIX) -> list[tuple[Path, Path]]:
    """Returns the (source, destination) pairs of the data and manifest files that exist.

    Args:
        store: Store of the artifacts (``paths.artifacts`` of the cluster).
        ref: Reference of the artifact to set aside.
        suffix: Suffix added to the file names.
    """
    files = (store.path_of(ref), store.manifest_of(ref))
    return [(src, src.with_name(src.name + suffix)) for src in files if src.is_file()]


def main() -> int:
    """Prints (or with ``--apply`` makes) the moves; returns 0, or 1 if a destination exists."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="rename (default: print only)")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument(
        "--stage", choices=list(SUFFIXES), default="all",
        help="all: v1, from the attack on; detect: v2 detection, metrics and detect work dirs",
    )  # fmt: skip
    args = parser.parse_args()
    suffix = SUFFIXES[args.stage]
    verb = "move" if args.apply else "would move"
    cfg = load_experiment(["paths=cluster", "stage=attack"])
    store = ArtifactStore(Path(cfg.paths.artifacts))
    plan: list[tuple[Path, Path]] = []
    missing = 0
    for method in args.methods:
        for name, ref in t3_1_refs(store, method, args.stage):
            pairs = moves(store, ref, suffix)
            if not pairs:
                missing += 1
                sys.stdout.write(f"  missing  {name}  {ref.path}\n")
            for src, dst in pairs:
                sys.stdout.write(f"  {verb}  {src} -> {dst.name}\n")
            plan += pairs
        if args.stage == "detect":
            for name, run_dir in detect_run_dirs(store, method):
                if not run_dir.is_dir():
                    missing += 1
                    sys.stdout.write(f"  missing  {name}  {run_dir}/\n")
                    continue
                dst = run_dir.with_name(run_dir.name + suffix)
                sys.stdout.write(f"  {verb}  {run_dir}/ -> {dst.name}/\n")
                plan.append((run_dir, dst))
    clash = [dst for _, dst in plan if dst.exists()]
    if clash:
        sys.stdout.write("".join(f"  EXISTS   {p}\n" for p in clash))
        sys.stdout.write(f"##### {len(clash)} destinations exist: nothing moved\n")
        return 1
    if args.apply:
        for src, dst in plan:
            src.rename(dst)
    done = "moved" if args.apply else "to move (dry run, use --apply)"
    sys.stdout.write(f"##### {len(plan)} paths {done}, {missing} missing ({args.stage})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
