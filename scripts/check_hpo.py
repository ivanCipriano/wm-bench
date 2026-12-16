"""State of the HPO sweep of a method (Milestones 8 and 9): complete cells per step.

Usage (with bench-core, on the login node, no job):
    python scripts/check_hpo.py METHOD [--level L1|L2] [--missing]

For each step (MCGMark twin and PromptMark trajectories on L2, watermark, execute, detect,
calibrate, tune) it counts the **complete** artifacts (manifest with ``status: complete``), one
cell per grid configuration, model and language. With ``--level L2`` (``submit_hpo_l2.sh``): steps
on L2 dev, ``detect`` with the pooled L1+L2 integration, and **final** ``calibrate``/``tune`` on
L1+L2. A job gone from ``squeue`` has really finished only if its step is ``COMPLETE`` here;
otherwise the same command is launched again (it resumes from the cells done). ``--missing`` lists
the missing cells.

Attributes:
    MODELS: Models of the sweep.
    LANGS: Languages of each method.
    SUBJECTS: Detection subjects of every method.
    SHOW: Maximum number of missing cells listed.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from typing import Any

from bench.config.builder import load_experiment
from bench.hpo.grid import load_grid
from bench.pipeline.stage import Cell
from bench.pipeline.stages.calibrate import threshold_ref
from bench.pipeline.stages.detect import detection_ref
from bench.pipeline.stages.execute import execution_ref
from bench.pipeline.stages.tune import selected_ref
from bench.pipeline.stages.watermark import baseline_twin_ref, make_adapter, watermarked_ref
from bench.store.artifact_store import ArtifactStore

MODELS = ["qwen25_coder_7b", "deepseek_coder_6p7b"]
LANGS = {
    "sweet": ["python", "java", "cpp", "javascript"],
    "stone": ["python", "java", "cpp"],
    "mcgmark": ["python"],
    "promptmark": ["python"],
    "acw": ["python"],
}
SUBJECTS = ("positives", "neg_human", "neg_llm")
SHOW = 50


def main() -> int:
    """Prints, for each step of the sweep, how many cells are complete.

    The thresholds and the selection are provisional (L1 only) or final (L1+L2, with the L2
    steps). The steps are listed in the order in which they are launched, so the first
    ``INCOMPLETE`` one is the next to launch; steps that the method does not have (twin,
    trajectories) are not shown. The twin is executed in the ``execute`` step, and the
    ``local`` points (D31) count only in their cells.

    Returns:
        Always 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("method", choices=sorted(LANGS))
    parser.add_argument("--level", default="L1", choices=["L1", "L2"])
    parser.add_argument("--missing", action="store_true")
    args = parser.parse_args()
    method, level, split = args.method, args.level, "dev"
    cfg = load_experiment(["paths=cluster", "stage=watermark"])
    store = ArtifactStore(cfg.paths.artifacts)
    adapter: Any = make_adapter(cfg, method)
    grid = load_grid(method)
    candidates = [adapter.config_hash(p.hparams) for p in grid.candidates()]
    n_local = sum(p.cells is not None for p in grid.candidates())
    trajectories = [adapter.config_hash(p.hparams) for p in grid.trajectories()]
    levels = ["L1", "L2"] if level == "L2" else ["L1"]
    twin = bool(getattr(adapter, "twin_baseline", False))
    subjects = [*SUBJECTS, *(["neg_llm_twin"] if twin else [])]
    if level == "L2":
        subjects.append("neg_integration")
    default_hash = adapter.config_hash(adapter.default_hparams())

    order = ("twin", "trajectories", "watermark", "execute", "detect", "calibrate", "tune")
    steps: dict[str, list[tuple[str, Any]]] = {step: [] for step in order}
    for model in MODELS:
        for lang in LANGS[method]:
            base = Cell(method=method, model_id=model, level=level, language=lang, split=split)
            if twin and level == "L2":
                ref = baseline_twin_ref(method, model, default_hash, level, lang, split)
                steps.setdefault("twin", []).append((f"{model} {lang}", ref))
                twin_cell = replace(base, source="baseline_twin")
                steps["execute"].append(
                    (f"{model} {lang} twin", execution_ref(twin_cell, default_hash))
                )
            for h in trajectories:
                ref = watermarked_ref(method, model, h, level, lang, split)
                steps.setdefault("trajectories", []).append((f"{model} {lang} {h}", ref))
            for h in [adapter.config_hash(p.hparams) for p in grid.candidates(model, lang)]:
                name = f"{model} {lang} {h}"
                steps.setdefault("watermark", []).append(
                    (name, watermarked_ref(method, model, h, level, lang, split))
                )
                marked = replace(base, source="llm_watermarked")
                steps.setdefault("execute", []).append((name, execution_ref(marked, h)))
                for subject in subjects:
                    ref = detection_ref(method, model, h, subject, level, lang, split)
                    steps.setdefault("detect", []).append((f"{name} {subject}", ref))
                steps.setdefault("calibrate", []).append(
                    (name, threshold_ref(method, model, lang, h, levels))
                )
            steps.setdefault("tune", []).append(
                (f"{model} {lang}", selected_ref(method, model, lang, levels))
            )

    sys.stdout.write(
        f"##### HPO {method} ({level} {split}): {len(candidates)} candidates "
        f"({n_local} local), "
        f"{len(trajectories)} trajectories; calibrate/tune on {'+'.join(levels)}"
        f"{'' if level == 'L2' else ' (provisional)'}\n"
    )
    for step, refs in steps.items():
        if not refs:
            continue
        done = [name for name, ref in refs if store.exists(ref)]
        missing = [name for name, ref in refs if not store.exists(ref)]
        state = "COMPLETE" if not missing else "INCOMPLETE"
        sys.stdout.write(f"{step:<13} {len(done):>4}/{len(refs):<4} {state}\n")
        if args.missing and missing:
            sys.stdout.write("".join(f"    missing: {m}\n" for m in missing[:SHOW]))
            if len(missing) > SHOW:
                sys.stdout.write(f"    ... and {len(missing) - SHOW} more\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
