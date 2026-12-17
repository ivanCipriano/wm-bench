"""Planned cells of the existing methods, before and after P8 (ADR-020, phase 0).

P8 and P6 are phases of ``PIPELINE_metodo.md``, the specification of the MultiMark library.
``configs/config.yaml`` is shared: P8 adds six entries to the catalogue and must change neither the
number nor the hashes of the cells of the methods that were already there (the five default ones,
those of the other thesis, ``mcss`` and ``multimark`` of P6). The script takes a snapshot of the
cells that :class:`CellPlanner` plans (post-hoc guard included), stage by stage, for some sets of
overrides:

- ``default``: the configuration as it is (default methods, models, languages, levels, splits);
- ``posthoc_dev`` and ``posthoc_test``: ``mcss`` and ``multimark`` Python only, on dev and on test
  (L1, L2, L3), that is with the check of the P6 registry;
- ``method=<m>``: every method of the catalogue that is not of P8, alone, on dev and test.

For every set and registered stage it writes the keys of the cells (``Cell.key()``, with
``config_hash``) or the planning error, as text: the errors too must stay equal. The same file runs
with the code before (``git show`` from the new commit, before the merge) and with the code after;
``compare`` compares the two snapshots.

Usage (bench-core, login node, read only; a few minutes)::

    python p8_plan_snapshot.py snapshot OUT.json [--paths cluster]
    python p8_plan_snapshot.py compare BEFORE.json AFTER.json

``snapshot`` does not overwrite ``OUT.json``. ``compare`` exits with 1 if a stage of a set has
different cells or hashes; the only extra keys allowed are those of the P8 methods (in no set here).

Attributes:
    POSTHOC: Hydra list of the two post-hoc methods of P6.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

POSTHOC = "[mcss,multimark]"


def existing_methods() -> list[str]:
    """Returns the methods of the catalogue that are not of P8.

    The code before P8 has no ``P8_METHODS``: then all the methods are returned.
    """
    from bench.domain import enums

    p8 = getattr(enums, "P8_METHODS", frozenset())
    return sorted(set(enums.KNOWN_METHODS) - set(p8))


def override_sets() -> dict[str, list[str]]:
    """Returns the sets of Hydra overrides of the snapshot, by name."""
    sets: dict[str, list[str]] = {
        "default": [],
        "posthoc_dev": [f"methods={POSTHOC}", "languages=[python]", "splits=[dev]"],
        "posthoc_test": [
            f"methods={POSTHOC}",
            "languages=[python]",
            "splits=[test]",
            "levels=[L1,L2,L3]",
        ],  # fmt: skip
    }
    for m in existing_methods():
        sets[f"method={m}"] = [f"methods=[{m}]", "splits=[dev,test]"]
    return sets


def plan(paths: str, overrides: list[str], stage: str) -> list[str] | str:
    """Returns the sorted keys of the cells of a stage, or the error (type and first line).

    Errors are part of the snapshot too.

    Args:
        paths: Name of the ``paths`` configuration (``cluster`` or ``local``).
        overrides: Hydra overrides of the set.
        stage: Name of the stage to plan.
    """
    from bench.config.builder import load_experiment
    from bench.pipeline.stage import CellPlanner
    from bench.registry import STAGES

    try:
        cfg = load_experiment([f"paths={paths}", f"stage={stage}", *overrides])
        cells = CellPlanner(cfg).cells_for(STAGES.get(stage))
    except Exception as exc:
        first = (str(exc).splitlines() or [""])[0]
        return f"ERROR {type(exc).__name__}: {first}"
    return sorted(c.key() for c in cells)


def digest(keys: list[str]) -> str:
    """Returns the sha256 of the keys joined by newlines.

    Args:
        keys: Sorted keys of the cells.
    """
    return hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()


def snapshot(out: Path, paths: str) -> int:
    """Writes the snapshot of every set and stage; returns 0, or 1 if ``out`` already exists.

    Args:
        out: JSON file of the snapshot (never overwritten).
        paths: Name of the ``paths`` configuration (``cluster`` or ``local``).
    """
    if out.exists():
        print(f"[ERROR] {out} already exists (never overwritten)", file=sys.stderr)
        return 1
    import bench
    import bench.pipeline.stages  # fills STAGES
    from bench.config.builder import repo_root
    from bench.registry import STAGES

    sets = override_sets()
    data: dict[str, Any] = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "bench_file": str(Path(bench.__file__).resolve()),
        "repo_root": str(repo_root()),
        "methods": existing_methods(),
        "sets": {},
    }
    for name, overrides in sets.items():
        data["sets"][name] = {
            "overrides": overrides,
            "stages": {s: plan(paths, overrides, s) for s in STAGES.names()},
        }
        stages = data["sets"][name]["stages"]
        n = sum(len(v) for v in stages.values() if isinstance(v, list))
        errors = sum(isinstance(v, str) for v in stages.values())
        print(f"{name:<28} cells {n:>7}  stages with errors {errors:>2}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, sort_keys=True)
    print(f"[OK] {out} (bench {data['bench_file']}, repo {data['repo_root']})")
    return 0


def compare(before: dict[str, Any], after: dict[str, Any]) -> tuple[list[str], bool]:
    """Returns the lines of the comparison and whether the two snapshots match.

    They must match on all the sets and stages of the snapshot before.

    Args:
        before: Snapshot taken with the code before P8.
        after: Snapshot taken with the code after P8.
    """
    lines: list[str] = []
    ok = before["methods"] == after["methods"]
    if not ok:
        lines.append(f"methods differ: {before['methods']} -> {after['methods']}")
    for name, b in before["sets"].items():
        a = after["sets"].get(name)
        if a is None:
            lines.append(f"{name}: MISSING after")
            ok = False
            continue
        n_cells, bad = 0, []
        for stage, keys in b["stages"].items():
            other = a["stages"].get(stage, "MISSING after")
            if keys != other:
                bad.append(stage)
            elif isinstance(keys, list):
                n_cells += len(keys)
        if b["overrides"] != a["overrides"]:
            bad.append("overrides")
        all_keys = sorted(k for v in b["stages"].values() if isinstance(v, list) for k in v)
        verdict = "IDENTICAL" if not bad else f"DIFFERENT in {bad}"
        lines.append(f"{name:<28} cells {n_cells:>7}  sha256 {digest(all_keys)[:16]}  {verdict}")
        for stage in bad[:5]:
            x, y = b["stages"].get(stage), a["stages"].get(stage)
            if isinstance(x, list) and isinstance(y, list):
                lines.append(
                    f"    {stage}: {len(x)} -> {len(y)} cells; only before "
                    f"{sorted(set(x) - set(y))[:3]}, only after {sorted(set(y) - set(x))[:3]}"
                )
            else:
                lines.append(f"    {stage}: {str(x)[:120]} -> {str(y)[:120]}")
        ok = ok and not bad
    extra = sorted(set(after["sets"]) - set(before["sets"]))
    if extra:
        lines.append(f"sets only after (not compared): {extra}")
    lines.append("## result: " + ("planned cells of the existing methods IDENTICAL"
                                  if ok else "planned cells DIFFER: stop"))  # fmt: skip
    return lines, ok


def main(argv: list[str] | None = None) -> int:
    """Runs ``snapshot`` or ``compare``; returns 0, or 1 on an existing output or a difference.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("out", type=Path)
    s.add_argument("--paths", default="cluster")
    c = sub.add_parser("compare")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    args = p.parse_args(argv)
    if args.cmd == "snapshot":
        return snapshot(args.out, args.paths)
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    lines, ok = compare(before, after)
    sys.stdout.write("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
