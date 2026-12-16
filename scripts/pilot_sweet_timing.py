"""Pilot of the SWEET times with Qwen on A100 (gpuq) and H100 (aiq) (closing plan, phase 1).

Usage (bench-core; see scripts/pilot_sweet_timing.sh, which submits one job per partition):
    python scripts/pilot_sweet_timing.py run      # in a GPU job: measures, writes <partition>.json
    python scripts/pilot_sweet_timing.py report   # login node: comparison between the partitions

In the L3 estimate (``M13_l3_cost_2.txt``) the SWEET times with Qwen vary up to 40 times between
the configurations of the sweep on the same data, those of DeepSeek do not: the pilot measures on
a fixed node, with the configuration selected on L1+L2 for (Qwen, Java):

- generation: ``N_PROBLEMS`` L2 dev problems (6 samples each, L2 decoding);
- detection: ``N_DETECT`` L2 dev Java human negatives (with the context of their problem).

Only development data; it writes only in ``$WMB/tmp/sweet_timing/`` (no artifact). The time per
sample is that of the worker (``elapsed_s``), plus the real duration of the process, with the
loading.

Attributes:
    MODEL: Model of the pilot.
    LANG: Language of the pilot.
    LEVEL: Level of the pilot.
    N_PROBLEMS: Problems of the generation.
    N_DETECT: Human negatives of the detection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from bench.config.builder import load_experiment
from bench.domain.enums import Language
from bench.domain.models import CodeSample, Problem, SelectedConfig
from bench.generation.decoding import neutral_settings
from bench.generation.prompt_builder import PromptBuilder
from bench.hpo.freeze import FINAL_LEVELS
from bench.hpo.grid import resolve
from bench.methods.base import DetectInput
from bench.pipeline.stage import hardware
from bench.pipeline.stages.generate_baseline import decoding_for, problems_ref
from bench.pipeline.stages.prepare_data import native_ref
from bench.pipeline.stages.tune import selected_ref
from bench.pipeline.stages.watermark import make_adapter
from bench.store.artifact_store import ArtifactStore

MODEL, LANG, LEVEL = "qwen25_coder_7b", "java", "L2"
N_PROBLEMS, N_DETECT = 5, 50


def run(cfg: Any, out: Path) -> None:
    """Measures generation and detection on this node and writes ``<partition>.json``.

    Args:
        cfg: Configuration of the experiment.
        out: Output folder.
    """
    store = ArtifactStore(Path(cfg.paths.artifacts))
    selected = store.read_model(selected_ref("sweet", MODEL, LANG, FINAL_LEVELS), SelectedConfig)
    adapter = make_adapter(cfg, "sweet")
    hp, cfg_hash, _ = resolve(cfg, adapter, selected.config_hash)
    model = cfg.models_catalog[MODEL]
    decoding = decoding_for(cfg, LEVEL)
    request = {**neutral_settings(decoding), "torch_dtype": model.dtype}
    prompts = PromptBuilder.from_config(cfg.prompt)
    table = store.read_table(problems_ref(LEVEL, LANG))
    problems = [
        Problem.model_validate(r)
        for r in table[table["split"] == "dev"]
        .sort_values("problem_key")
        .head(N_PROBLEMS)
        .to_dict(orient="records")
    ]
    partition = os.environ.get("SLURM_JOB_PARTITION", "local")
    work = out / partition
    start = time.perf_counter()
    gen = adapter.embed_from_prompts(  # type: ignore[attr-defined]
        problems, hp, model, "k1", request, decoding.n, prompts, work / "embed"
    )
    gen_wall = time.perf_counter() - start
    natives = store.read_table(native_ref(Language(LANG), LEVEL))
    natives = natives[natives["split"] == "dev"].sort_values("sample_id").head(N_DETECT)
    by_key = {
        p.problem_key: p
        for p in (Problem.model_validate(r) for r in table.to_dict(orient="records"))
    }
    inputs = []
    for r in natives.to_dict(orient="records"):
        s = CodeSample.model_validate({k: r[k] for k in CodeSample.model_fields})
        problem = by_key.get(s.problem_key)
        inputs.append(
            DetectInput(
                s.sample_id, LANG, s.code, prompts.build(problem) if problem is not None else None
            )
        )
    start = time.perf_counter()
    detect = adapter.detect_codes  # type: ignore[attr-defined]
    results = detect(inputs, hp, model, "k1", request, work / "detect")
    det_wall = time.perf_counter() - start
    worker = gen.worker.results if gen.worker else []
    data = {
        "hardware": hardware(),
        "config_hash": cfg_hash,
        "generation": {
            "problems": len(problems),
            "samples": len(gen.samples),
            "wall_s": round(gen_wall, 1),
            "worker_s": round(sum(r.elapsed_s or 0 for r in worker), 1),
        },
        "detection": {
            "samples": len(results),
            "wall_s": round(det_wall, 1),
            "worker_s": round(sum(r.elapsed_s or 0 for r in results), 1),
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{partition}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    sys.stdout.write(json.dumps(data, indent=1) + "\n")


def report(out: Path) -> None:
    """Prints the times of each partition and the reference values of the L3 estimate.

    Args:
        out: Output folder, with the ``.json`` files of the partitions.
    """
    w = sys.stdout.write
    w(f"##### SWEET timing pilot: {MODEL}, {LANG}, {LEVEL} dev\n")
    for path in sorted(out.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        g, det = d["generation"], d["detection"]
        w(f"\n## {path.stem} ({d['hardware'].get('gpu')}, node {d['hardware'].get('node')})\n")
        per_problem = g["worker_s"] / max(1, g["problems"])
        per_sample = det["worker_s"] / max(1, det["samples"])
        w(f"  generation: {g['problems']} problems, {g['samples']} samples, wall {g['wall_s']} s, ")
        w(f"worker {g['worker_s']} s -> {per_problem:.1f} s/problem\n")
        w(f"  detection: {det['samples']} samples, wall {det['wall_s']} s, ")
        w(f"worker {det['worker_s']} s -> {per_sample:.3f} s/sample\n")
    w(
        "\nreference (M13_l3_cost_2.txt, sweep medians): generation 44.2 s/problem, detection "
        "16.409 s/sample (L2 dev java); minima 12.960 and 1.016\n"
    )


def main() -> int:
    """Runs the requested mode.

    Returns:
        Always 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["run", "report"])
    args = parser.parse_args()
    cfg = load_experiment(["paths=cluster", "stage=watermark", "methods=[sweet]"])
    out = Path(cfg.paths.tmp) / "sweet_timing"
    if args.mode == "run":
        run(cfg, out)
    else:
        report(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
