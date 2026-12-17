"""T1.4 attacked samples already produced that are hit by the LibCST defect of the MultiMark bug.

T1.4 (``bench.attacks.t1.rename``) uses ``Assignment.references`` of LibCST like the MultiMark
renaming before 3c47a1f: with nested functions that bind the same name, or with reads that precede a
local binding, the renaming can touch reads of another variable. The script counts, read-only, the
samples hit among the T1.4 attacked samples already produced. T1.4 is not corrected here.

``check_renaming`` comes from ``multimark.rename_check`` of the separate copy (``--multimark``,
default ``/mnt/beegfs/did_tesi_nlp_330/icipriano/repo_multimark``, commit ``3c47a1f``), imported in
isolation as in ``scripts/check_rename_dev.py``; the commit of the copy goes at the top of the log.

Cells: every ``attacked/T1.4/<params>/<method>/<model>/<hash>/<level>_python_<split>.parquet`` of
the store (Python only: ``check_renaming`` parses Python), except those marked as superseded
(counted apart). Every attacked sample is compared with its parent, the marked sample without an
attack (``parent_id`` in the marked samples of the same cell). Per method, split, model, level and
T1.4 point (label from the current grid of ``configs/attack/t1_4_rename.yaml``):

- ``samples``: rows of the attacked samples; ``applied``: attacked samples with status ``APPLIED``
  (the others have the code of the parent and cannot have violations);
- ``checked``: applied samples with code and parent non-empty and parsable;
- ``violations``: number and percentage **over the checked ones**;
- ``fail_vs_marked``: among those with violations, how many fail the tests while the marked sample
  without an attack passes them;
- the first ``--cases`` cases (default 3) with the violations.

At the end, per method and split, the totals. It runs in **bench-core**, CPU::

    python scripts/check_rename_t1_4.py [--methods M ...] [--multimark DIR] [--report FILE]

``--report`` must not exist (logs are never overwritten).

Attributes:
    REPO_ROOT: Root of the wm-bench repository.
    ATTACK: ID of the attack checked.
    LANGUAGE: Language of the cells checked.
    crd: ``scripts/check_rename_dev.py`` loaded as a module, whose counts are reused.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import socket
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ATTACK = "T1.4"
LANGUAGE = "python"


def _load(name: str) -> Any:
    """Loads a script of ``scripts/`` as a module.

    The module is registered in ``sys.modules``, as its dataclasses need.

    Args:
        name: Name of the script without ``.py``.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


crd = _load("check_rename_dev")


@dataclass(frozen=True)
class AttackedCell:
    """An attacked T1.4 cell, read from the path in the store.

    Attributes:
        params_hash: ``attack_params_hash`` of the T1.4 point.
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        model_id: Identifier of the generator model.
        config_hash: ``config_hash`` of the marked samples.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        split: Split of the cell (``dev`` or ``test``).
    """

    params_hash: str
    method: str
    model_id: str
    config_hash: str
    level: str
    split: str


def find_cells(root: Path, methods: Sequence[str] | None = None) -> list[AttackedCell]:
    """Returns the Python ``attacked/T1.4/...`` cells under ``root``, in order.

    Args:
        root: Folder of the artifacts (``paths.artifacts``), which holds ``attacked/``.
        methods: Methods to keep (all if empty).
    """
    out = []
    for path in sorted((root / "attacked" / ATTACK).glob("*/*/*/*/*.parquet")):
        params, method, model, cfg_hash = path.parts[-5:-1]
        stem = path.stem.split("_")
        if len(stem) != 3 or stem[1] != LANGUAGE:  # noqa: PLR2004  <livello>_<ling>_<split>
            continue
        if methods and method not in methods:
            continue
        out.append(AttackedCell(params, method, model, cfg_hash, stem[0], stem[2]))
    return sorted(out, key=lambda c: (c.method, c.split, c.model_id, c.level, c.params_hash,
                                      c.config_hash))  # fmt: skip


def point_labels() -> dict[str, str]:
    """Returns the label of every point of the current T1.4 grid, by ``attack_params_hash``."""
    from bench.attacks.base import grid_attacks

    return {
        h: f"ratio={a.params['ratio']} name_kind={a.params['name_kind']}"
        for h, a in grid_attacks(ATTACK, language=LANGUAGE).items()
    }


def read_cell(store: Any, c: AttackedCell) -> tuple[Any, Any, dict[str, str], dict[str, str]]:
    """Returns attacked samples, marked samples (the parents) and the execution outcomes of both.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        c: Attacked T1.4 cell.
    """
    from bench.pipeline.stage import Cell
    from bench.pipeline.stages.attack import attacked_ref
    from bench.pipeline.stages.execute import execution_ref
    from bench.pipeline.stages.watermark import watermarked_ref

    aref = attacked_ref(ATTACK, c.params_hash, c.method, c.model_id, c.config_hash, c.level,
                        LANGUAGE, c.split)  # fmt: skip
    attacked = store.read_table(aref)
    marked = store.read_table(watermarked_ref(c.method, c.model_id, c.config_hash, c.level,
                                              LANGUAGE, c.split))  # fmt: skip

    def statuses(ref: Any) -> dict[str, str]:
        """Returns the execution status by ``sample_id``, empty if the execution is missing."""
        if not store.exists(ref):
            return {}
        t = store.read_table(ref)
        return {str(k): str(v) for k, v in zip(t["sample_id"], t["status"], strict=True)}

    common = {"method": c.method, "model_id": c.model_id, "level": c.level,
              "language": LANGUAGE, "split": c.split}  # fmt: skip
    att_cell = Cell(source="attacked", attack_id=ATTACK, attack_params_hash=c.params_hash,
                    **common)  # fmt: skip
    wm_cell = Cell(source="llm_watermarked", **common)
    return (attacked, marked, statuses(execution_ref(att_cell, c.config_hash)),
            statuses(execution_ref(wm_cell, c.config_hash)))  # fmt: skip


def is_superseded(store: Any, c: AttackedCell) -> bool:
    """Tells whether the manifest of the attacked cell marks it as superseded.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        c: Attacked T1.4 cell.
    """
    from bench.pipeline.stages.attack import attacked_ref

    aref = attacked_ref(ATTACK, c.params_hash, c.method, c.model_id, c.config_hash, c.level,
                        LANGUAGE, c.split)  # fmt: skip
    manifest = store.read_manifest(aref)
    return bool(manifest is not None and manifest.extra.get("superseded"))


def cell_line(c: AttackedCell, label: str, applied: int, s: dict[str, Any]) -> list[str]:
    """Returns the table line of a cell and its cases.

    Args:
        c: Attacked T1.4 cell.
        label: Label of the T1.4 point.
        applied: Attacked samples with status ``APPLIED``.
        s: Counts of the cell (``check_rename_dev.cell_stats``).
    """
    head = (f"  {c.method:<11}{c.split:<5}{c.model_id:<24}{c.level:<4}{label:<30}"
            f"{c.config_hash:<14}{s['samples']:>8}{applied:>8}{s['checked']:>8}"
            f"{s['violations']:>6} {crd._pct(s['rate']):>8}{s['fail_vs_base']:>15}")  # fmt: skip
    out = [head]
    for case in s["cases"]:
        shown = case["violations"][: crd.MAX_VIOLATIONS_SHOWN]
        more = len(case["violations"]) - len(shown)
        out.append(f"      {case['problem_key']} sample {case['sample_id'][:12]} (marked "
                   f"{case['parent'][:12]}), fails tests while the marked passes: "
                   f"{'yes' if case['fails_vs_base'] else 'no'}")  # fmt: skip
        out += [f"        {v}" for v in shown]
        if more > 0:
            out.append(f"        ... {more} more violations")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Checks every T1.4 cell and writes the report; returns 0, or 1 on an input error.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--methods", nargs="+", help="default: every method with T1.4 cells")
    p.add_argument("--multimark", type=Path, default=crd.DEFAULT_MULTIMARK)
    p.add_argument("--expect-commit", default=crd.EXPECTED_COMMIT)
    p.add_argument("--cases", type=int, default=crd.DEFAULT_CASES)
    p.add_argument("--report", type=Path, help="output file (default stdout; must not exist)")
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)
    if args.report is not None and args.report.exists():
        print(f"[ERROR] {args.report} already exists (logs are never overwritten)", file=sys.stderr)
        return 1
    try:
        check, commit = crd.load_checker(args.multimark, args.expect_commit)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    from bench.config.builder import load_experiment
    from bench.store.artifact_store import ArtifactStore

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    cfg = load_experiment([*paths, "stage=metrics", *args.overrides])
    root = Path(cfg.paths.artifacts)
    store = ArtifactStore(root)
    labels = point_labels()
    cells = find_cells(root, args.methods)
    lines = [
        "# rename check of the T1.4 attacked samples (scripts/check_rename_t1_4.py), "
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}, {socket.gethostname()}",
        f"# multimark.rename_check from {args.multimark} at commit {commit}; "
        f"wm-bench {crd.git_commit(REPO_ROOT)}; read-only, T1.4 not corrected",
        f"# {len(cells)} T1.4 cells of Python under {root / 'attacked' / ATTACK}; each attacked "
        "sample vs its marked parent; violations on the checked (APPLIED) samples; "
        "fail_vs_marked = violations whose tests fail while the marked sample passes",
        "",
        "  " + f"{'method':<11}{'split':<5}{'model':<24}{'lvl':<4}{'point':<30}{'config':<14}"
        f"{'samples':>8}{'applied':>8}{'checked':>8}{'viol':>6} {'viol %':>8}"
        f"{'fail_vs_marked':>15}",
    ]
    lines += check_cells(store, cells, labels, check, args.cases)
    text = "\n".join(lines) + "\n"
    if args.report is None:
        sys.stdout.write(text)
    else:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as fh:
            fh.write(text)
    return 0


def check_cells(store: Any, cells: Sequence[AttackedCell], labels: dict[str, str], check: Any,
                n_cases: int) -> list[str]:  # fmt: skip
    """Returns the lines of the cells and the totals per method and split.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        cells: Attacked T1.4 cells to check.
        labels: Label of every T1.4 point by ``attack_params_hash``.
        check: ``check_renaming`` of the library (original code, attacked code).
        n_cases: Samples with violations kept as cases per cell.
    """
    lines: list[str] = []
    totals: dict[tuple[str, str], list[int]] = {}  # (checked, violations, failures)
    superseded = 0
    for c in cells:
        if is_superseded(store, c):
            superseded += 1
            continue
        label = labels.get(c.params_hash, f"params {c.params_hash}")
        try:
            attacked, marked, exec_att, exec_marked = read_cell(store, c)
        except Exception as exc:  # missing or unreadable artifact: it is reported
            lines.append(f"  {c.method:<11}{c.split:<5}{c.model_id:<24}{c.level:<4}{label:<30}"
                         f"missing ({type(exc).__name__}: {exc})")  # fmt: skip
            continue
        applied = attacked[attacked["attack_status"] == "APPLIED"]
        stats = crd.cell_stats(applied, marked, exec_att, exec_marked, check, n_cases)
        stats["samples"] = len(attacked)
        lines += cell_line(c, label, len(applied), stats)
        if stats["errors"]:
            lines.append(f"      ({stats['errors']} samples not analysable by the check)")
        t = totals.setdefault((c.method, c.split), [0, 0, 0])
        t[0] += stats["checked"]
        t[1] += stats["violations"]
        t[2] += stats["fail_vs_base"]
    lines += ["", "## totals by method and split (checked, with violations, % on checked, "
              "fail_vs_marked)"]  # fmt: skip
    for (method, split), (checked, viol, fails) in sorted(totals.items()):
        rate = viol / checked if checked else math.nan
        lines.append(f"  {method:<11}{split:<5}checked {checked:>7}  violations {viol:>6} "
                     f"({crd._pct(rate)})  fail_vs_marked {fails}")  # fmt: skip
    if superseded:
        lines.append(f"  ({superseded} superseded cells skipped)")
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
