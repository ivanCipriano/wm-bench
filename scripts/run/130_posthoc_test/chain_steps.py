"""Steps of the post-hoc chains, read from ``src/bench/chains.py`` (read only).

The phases 130, 140 and 150 of ``scripts/run/`` submit the same ``bench submit`` commands as the
chains that produced the results (``python scripts/chains.py loop --owner ivan``), without the
loop and its state files: this script imports :mod:`bench.chains`, never changes it, and prints
the steps. It submits nothing and writes nothing.

Families of steps:

- ``posthoc``: :func:`bench.chains.posthoc_steps` of ``mcss`` and ``multimark`` (P6 test: clean
  test on L1, L2 and L3, attacks, T3.1, negative control of T2.2, imperceptibility);
- ``p7a``: :func:`bench.chains.p7a_steps` of ``acw``, ``stone`` and ``mcgmark`` (P7.a);
- ``p8``: the steps of ``multimark_m4`` … ``multimark_m24`` (P8, phase 170). P8 did not run
  through the chains: its steps are reconstructed from the P8 logs in
  ``scripts/run/170_p8/p8_steps.py``, read the same way.

A step key is written without the method: ``L1/watermark``, ``L2/T1.4/attack``, ``M12/logreg``.
Part ``clean`` holds the steps ``L1``-``L3`` ``watermark``, ``execute``, ``detect`` and
``metrics`` (phase 130), part ``rest`` all the other steps (phase 140), part ``all`` every step.

Commands (bench-core, from the repository root)::

    python scripts/run/130_posthoc_test/chain_steps.py list FAMILY METHOD [--part P] [OPTIONS]
    python scripts/run/130_posthoc_test/chain_steps.py args FAMILY METHOD KEY [OPTIONS]
    python scripts/run/130_posthoc_test/chain_steps.py verify FAMILY METHOD [--part P] [OPTIONS]

OPTIONS are ``--wmb DIR`` and Hydra overrides.

- ``list``: one line per step, in the order of the chains: key, stage, parallel jobs, GPU choice
  and the steps that must be complete first (``after:``), separated by tabs;
- ``args``: the GPU choice (``none``, ``auto`` or ``a100``), the number of parallel jobs, then
  ``stage=<stage>`` and the overrides of the step, one per line (read by ``run.sh``);
- ``verify``: for every step, the lines ``### chain:<key> :: <stage> :: <overrides>`` and the
  sorted keys of the planned cells (``Cell.key()``, with ``config_hash``), the same format as the
  planning of R2 and R4 (``R4_pianificazione_ivan.txt``), followed by ``# complete <done>/<cells>``
  (outputs found complete in the store with the criterion of ``scripts/check_stage_done.py``).
  A step that cannot be planned prints ``ERROR <type>: <first line>``.

The Hydra overrides (default ``paths=cluster``) are those of the phase, for example
``paths.repo=<checkout>``. The data folder of the steps (L3 sandbox image) is ``paths.wmb``,
or ``--wmb``.

Attributes:
    FAMILIES: Methods of each family of steps.
    CLEAN_KEY: Pattern of the keys of part ``clean``.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

FAMILIES = {
    "posthoc": ("mcss", "multimark"),
    "p7a": ("acw", "stone", "mcgmark"),
    "p8": tuple(f"multimark_m{m}" for m in (4, 8, 12, 16, 20, 24)),
}
CLEAN_KEY = re.compile(r"^L[123]/(watermark|execute|detect|metrics)$")


def base_overrides(overrides: Sequence[str]) -> list[str]:
    """Returns the overrides of every configuration, with ``paths=cluster`` when none is given.

    Args:
        overrides: Hydra overrides of the phase.
    """
    paths = [] if any(o.startswith("paths=") for o in overrides) else ["paths=cluster"]
    return [*paths, *overrides]


def load_steps(family: str, method: str, base: Sequence[str], wmb: str | None) -> list:
    """Returns the steps of a family for a method, as :mod:`bench.chains` defines them.

    The steps of ``p8`` come from ``scripts/run/170_p8/p8_steps.py``.

    Args:
        family: ``posthoc``, ``p7a`` or ``p8``.
        method: Method of the family.
        base: Overrides of every configuration (see :func:`base_overrides`).
        wmb: Data folder of the steps; ``None`` reads ``paths.wmb`` of the configuration.

    Raises:
        SystemExit: If a step is not of owner ``ivan`` or asks for ``force``.
    """
    from bench.chains import p7a_steps, posthoc_steps

    if wmb is None:
        from bench.config.builder import load_experiment

        wmb = str(load_experiment([*base, "stage=selftest"]).paths.wmb)
    if family == "p8":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "170_p8"))
        from p8_steps import p8_steps

        steps = p8_steps(method, wmb)
    else:
        steps = posthoc_steps(method, wmb) if family == "posthoc" else p7a_steps(method, wmb)
    for step in steps:
        forced = any(o.split("=", 1)[0].lstrip("+") == "force" for o in step.overrides)
        if step.owner != "ivan" or forced:
            sys.exit(f"[ERROR] step {step.key} is not a plain step of owner ivan: refused")
    return steps


def short_key(step, method: str) -> str:
    """Returns the key of a step without the method (``mcss/L1/watermark`` -> ``L1/watermark``).

    Args:
        step: Step of :mod:`bench.chains`.
        method: Method of the step.
    """
    return step.key.removeprefix(f"{method}/")


def in_part(key: str, part: str) -> bool:
    """Tells whether a short key belongs to a part (``clean``, ``rest`` or ``all``).

    Args:
        key: Key without the method.
        part: Part asked for.
    """
    if part == "all":
        return True
    return bool(CLEAN_KEY.match(key)) == (part == "clean")


def plan_lines(base: Sequence[str], step) -> list[str]:
    """Plans the cells of a step and checks their outputs in the store (read only).

    Args:
        base: Overrides of every configuration.
        step: Step of :mod:`bench.chains`.

    Returns:
        The sorted cell keys and the line ``# complete <done>/<cells>``, or ``ERROR ...``.
    """
    import bench.pipeline.stages  # noqa: F401  (registers the stages)
    from bench.config.builder import load_experiment
    from bench.pipeline.stage import CellPlanner
    from bench.registry import STAGES
    from bench.store.artifact_store import ArtifactStore

    try:
        cfg = load_experiment([*base, f"stage={step.stage}", *step.overrides])
        stage_cls = STAGES.get(step.stage)
        cells = CellPlanner(cfg).cells_for(stage_cls)
        stage = stage_cls.create(cfg)
        store = ArtifactStore(cfg.paths.artifacts)
        done = sum(all(store.exists(ref) for ref in stage.outputs(cell)) for cell in cells)
    except Exception as exc:  # the error is part of the comparison, as in the planning of R2
        first = (str(exc).splitlines() or [""])[0]
        return [f"ERROR {type(exc).__name__}: {first}"]
    return [*sorted(c.key() for c in cells), f"# complete {done}/{len(cells)}"]


def main(argv: Sequence[str] | None = None) -> int:
    """Runs ``list``, ``args`` or ``verify``; returns 0, or 1 when a step is missing or fails.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("command", choices=("list", "args", "verify"))
    p.add_argument("family", choices=sorted(FAMILIES))
    p.add_argument("method")
    p.add_argument("--part", choices=("clean", "rest", "all"), default="all")
    p.add_argument("--wmb", help="data folder of the steps (default: paths.wmb)")
    p.add_argument("rest", nargs="*", help="args: KEY, then the Hydra overrides")
    ns = p.parse_intermixed_args(argv)
    if ns.method not in FAMILIES[ns.family]:
        print(f"[ERROR] {ns.method} is not a method of {ns.family}: {FAMILIES[ns.family]}",
              file=sys.stderr)  # fmt: skip
        return 1
    key = None
    rest = list(ns.rest)
    if ns.command == "args":
        if not rest:
            print("[ERROR] args needs the KEY of the step", file=sys.stderr)
            return 1
        key = rest.pop(0)
    base = base_overrides(rest)
    steps = load_steps(ns.family, ns.method, base, ns.wmb)
    if ns.command == "args":
        match = [s for s in steps if short_key(s, ns.method) == key]
        if not match:
            print(f"[ERROR] no step {key} for {ns.method}; see the 'list' command", file=sys.stderr)
            return 1
        step = match[0]
        print(step.gpu or "none")
        print(step.jobs)
        print(f"stage={step.stage}")
        print("\n".join(step.overrides))
        return 0
    selected = [s for s in steps if in_part(short_key(s, ns.method), ns.part)]
    if ns.command == "list":
        for s in selected:
            after = ",".join(n.removeprefix(f"{ns.method}/") for n in s.needs) or "-"
            fields = (short_key(s, ns.method), s.stage, str(s.jobs), s.gpu or "none")
            print("\t".join(fields) + f"\tafter:{after}")
        return 0
    status = 0
    print(f"# verify {ns.family} {ns.method} part {ns.part}; base {base}")
    for s in selected:
        lines = plan_lines(base, s)
        print(f"### chain:{s.key} :: {s.stage} :: {' '.join(s.overrides)}")
        print("\n".join(lines), flush=True)
        complete = lines[-1].split()[-1] if lines[-1].startswith("# complete") else ""
        if not complete or complete.split("/")[0] != complete.split("/")[1]:
            status = 1
    verdict = "all complete" if status == 0 else "some NOT complete"
    print(f"# done: {len(selected)} steps; {verdict}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
