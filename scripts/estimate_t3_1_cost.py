"""Estimate of the cost of T3.1 per method and model, before the launch (ADR-014 §3).

Requested by the user on 27 October 2026.

Usage (with bench-core, on the login node, no job; a few seconds):
    python scripts/estimate_t3_1_cost.py [METHOD ...] | tee docs/milestone_logs/M11_t3_1_cost_2.txt
    (new file: do not overwrite a log already committed; if it exists, use another name)

Without arguments: all the frozen methods (SWEET included, once it is frozen). The times come from
the runs already done with the frozen configuration: sum of ``elapsed_s`` of the results of the
worker (``_runs/<stage>/.../results.jsonl``) or, if the folder is gone, the duration from the
manifest (``finished_at - started_at``, which underestimates after a resume). For each (model,
language):

- **re-watermarking** (attack stage of T3.1): one sample per item. For the methods that already
  generate one sample per item in the watermark stage (MCGMark, PromptMark) the expected cost is
  that of the L1 test watermark stage; for the others (STONE, SWEET: 6 samples per item) there
  are two bounds, the same throughput as the watermark stage (minimum) and one item per sample
  with no advantage from the batch (maximum, ×6). ACW: as its watermark stage (CPU, Sourcery).
  The prompt is longer (it contains the watermarked code): the values are an order of magnitude,
  to review after a pilot;
- **detection with k2**: as that with k1 of the same subjects (dev L1 and L2 human negatives and
  combined integration, test human negatives, test positives instead of the attacked ones);
- resources: GPU or CPU according to ``configs/resources/default.yaml``.

Attributes:
    METHODS: Methods of the benchmark.
    ONE_PER_ITEM: Methods that generate one sample per item in the watermark stage.
    BATCH_N: Samples per item of the watermark stage for STONE and SWEET (decoding n).
    DETECT_SUBJECTS: (subject, level, split) of the detection with k2; the test positives stand
        for the T3.1 attacked samples.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from bench.config.builder import load_experiment
from bench.config.resources import ResourcePolicy
from bench.hpo.freeze import load_freeze
from bench.pipeline.stages.detect import detection_ref
from bench.pipeline.stages.watermark import watermarked_ref
from bench.store.artifact_store import ArtifactStore

METHODS = ("sweet", "acw", "stone", "promptmark", "mcgmark")
ONE_PER_ITEM = frozenset({"mcgmark", "promptmark", "acw"})
BATCH_N = 6
DETECT_SUBJECTS = (
    ("neg_human", "L1", "dev"),
    ("neg_human", "L2", "dev"),
    ("neg_integration", "L2", "dev"),
    ("neg_human", "L1", "test"),
    ("positives", "L1", "test"),
)


def worker_seconds(results: Path) -> float | None:
    """Sums the ``elapsed_s`` of the results of a worker.

    Args:
        results: ``results.jsonl`` of the worker.

    Returns:
        The sum, or ``None`` if the file is missing.
    """
    if not results.is_file():
        return None
    total = 0.0
    with results.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                total += float(json.loads(line).get("elapsed_s") or 0.0)
    return total


def manifest_seconds(store: ArtifactStore, ref: Any) -> float | None:
    """Returns the duration of an artifact from its manifest.

    Args:
        store: Artifact store.
        ref: Reference of the artifact.

    Returns:
        ``finished_at - started_at`` in seconds, or ``None`` without a finished manifest.
    """
    manifest = store.read_manifest(ref)
    if manifest is None or manifest.finished_at is None:
        return None
    return (manifest.finished_at - manifest.started_at).total_seconds()


def seconds(store: ArtifactStore, ref: Any, run_dir: Path) -> tuple[float | None, str]:
    """Returns the computing time of an artifact and where it comes from.

    Args:
        store: Artifact store.
        ref: Reference of the artifact.
        run_dir: Run folder of the worker.

    Returns:
        The seconds (or ``None``) and ``"worker"`` or ``"manifest"``.
    """
    found = worker_seconds(run_dir / "results.jsonl")
    if found is not None:
        return found, "worker"
    return manifest_seconds(store, ref), "manifest"


def hours(value: float | None) -> str:
    """Formats seconds as hours with one decimal, or ``n/a``.

    Args:
        value: Seconds, or ``None``.

    Returns:
        The text.
    """
    return "n/a" if value is None else f"{value / 3600:.1f} h"


def main() -> int:
    """Prints the estimate of each requested method.

    Returns:
        Always 0; unknown methods end the program through ``parser.error``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("methods", nargs="*", help=f"fra {', '.join(METHODS)} (default: tutti)")
    args = parser.parse_args()
    unknown = sorted(set(args.methods) - set(METHODS))
    if unknown:
        parser.error(f"unknown methods {unknown}")
    cfg = load_experiment(["paths=cluster", "stage=attack"])
    store = ArtifactStore(cfg.paths.artifacts)
    policy = ResourcePolicy(cfg.resources, {}, cfg.slurm)
    runs = store.root / "_runs"
    for method in args.methods or METHODS:
        record = load_freeze(store, method)
        if record is None:
            sys.stdout.write(f"\n##### {method}: NOT FROZEN (stima quando sarà congelato)\n")
            continue
        gen = policy.resource_for("attack", method=method, attack="T3.1").value
        det = policy.resource_for("detect_k2", method=method).value
        sys.stdout.write(f"\n##### {method}  (ri-marcatura su {gen}, rilevazione su {det})\n")
        totals = {"gen_min": 0.0, "gen_max": 0.0, "detect": 0.0}
        for cell in record.cells:
            if cell.not_applicable or cell.config_hash is None:
                continue
            model, lang, h = cell.model_id, cell.language, cell.config_hash
            ref = watermarked_ref(method, model, h, "L1", lang, "test")
            wm, source = seconds(
                store, ref, runs / "watermark" / method / model / h / f"L1_{lang}_test"
            )
            low = wm
            high = None if wm is None else wm * (1 if method in ONE_PER_ITEM else BATCH_N)
            parts = []
            det_total = 0.0
            for subject, level, split in DETECT_SUBJECTS:
                dref = detection_ref(method, model, h, subject, level, lang, split)
                run = runs / "detect" / method / model / h / subject / f"{level}_{lang}_{split}"
                value, src = seconds(store, dref, run)
                det_total += value or 0.0
                parts.append(f"{subject}/{level}_{split} {hours(value)} ({src})")
            sys.stdout.write(
                f"  {model} {lang}: ri-marcatura {hours(low)} – {hours(high)} "
                f"(watermark L1 test, {source}); rilevazione k2 {hours(det_total)}\n"
                f"      {'; '.join(parts)}\n"
            )
            totals["gen_min"] += low or 0.0
            totals["gen_max"] += high or 0.0
            totals["detect"] += det_total
        sys.stdout.write(
            f"  TOTALE {method}: ri-marcatura {hours(totals['gen_min'])} – "
            f"{hours(totals['gen_max'])} ({gen}); "
            f"rilevazione k2 {hours(totals['detect'])} ({det})\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
