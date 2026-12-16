"""Check of patch 0004 of MCGMark (outliers of the paper, D32) on 20 Python prompts of L1 dev.

Usage (bench-core; see scripts/check_mcgmark_outliers.sh, which launches the jobs):
    python scripts/check_mcgmark_outliers.py generate [--model qwen25_coder_7b]   # gpuq
    python scripts/check_mcgmark_outliers.py execute  [--model ...]               # defq, sandbox
    python scripts/check_mcgmark_outliers.py report   [--model ...]               # login node

Decision of the user of 21 October 2026: the test serves to check that the patch works
(successful embedding, recovered messages, correct decoding); Pass@1 with and without is only for
information. Two variants, with the same problems, seeds, messages and key of the framework:
- ``off``: no hyperparameter (official code, with 0004 applied but off). The text must be
  **identical character by character** to that of the frozen watermarked samples of L1 dev
  (generated with 0000-0003, same seed);
- ``on``: ``outlier_scale`` = 1.5 (value of the code and of Tukey).
The 20 problems are the first of L1 dev Python in the order
``derive_seed(global_seed, "mcgmark-outliers-check", problem_key)``, 6 samples each (n of L1).
It only writes to ``$WMB/tmp/mcgmark_outliers/<model>/``: no artifacts, no metrics.

Attributes:
    METHOD: Name of the method.
    N_PROBLEMS: Number of problems of the check.
    VARIANTS: Hyperparameters of each variant.
    ROUND: Bits of one round of the message: information bits, then correction bits.
    INFO: Information bits at the start of each round.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from bench.config.builder import load_experiment
from bench.domain.enums import Language
from bench.domain.ids import derive_seed
from bench.domain.models import Problem
from bench.execution.executors import EXECUTORS, EvalPlusExecutor, SampleToRun, executor_name
from bench.execution.sandbox import make_sandbox
from bench.generation.decoding import neutral_settings
from bench.generation.prompt_builder import PromptBuilder
from bench.methods.base import DetectInput, Detector, PromptEmbedder
from bench.pipeline.stage import Cell
from bench.pipeline.stages.evalplus_groundtruth import groundtruth_ref, load_groundtruth
from bench.pipeline.stages.execute import execution_ref
from bench.pipeline.stages.generate_baseline import decoding_for, problems_ref
from bench.pipeline.stages.watermark import KEY_ID, make_adapter, watermarked_ref
from bench.store.artifact_store import ArtifactStore

METHOD = "mcgmark"
N_PROBLEMS = 20
VARIANTS: dict[str, dict[str, Any]] = {"off": {}, "on": {"outlier_scale": 1.5}}
ROUND, INFO = 24, 12


def _problems(store: ArtifactStore, global_seed: int) -> list[Problem]:
    """Returns the problems of the check, sorted by key.

    Args:
        store: Artifact store.
        global_seed: Global seed of the experiment.

    Returns:
        The first ``N_PROBLEMS`` L1 dev Python problems in the order of their derived seed.
    """
    table = store.read_table(problems_ref("L1", "python"))
    problems = [
        Problem.model_validate(r) for r in table[table["split"] == "dev"].to_dict(orient="records")
    ]
    problems.sort(key=lambda p: derive_seed(global_seed, "mcgmark-outliers-check", p.problem_key))
    return sorted(problems[:N_PROBLEMS], key=lambda p: p.problem_key)


def generate(cfg: Any, store: ArtifactStore, out: Path, model_id: str) -> None:
    """Generates and detects the samples of each variant and writes ``<variant>.json``.

    Args:
        cfg: Configuration of the experiment.
        store: Artifact store.
        out: Output folder of the check.
        model_id: Model identifier.
    """
    adapter = make_adapter(cfg, METHOD)
    assert isinstance(adapter, PromptEmbedder) and isinstance(adapter, Detector)
    model = cfg.models_catalog[model_id]
    decoding = decoding_for(cfg, "L1")
    request_decoding = {**neutral_settings(decoding), "torch_dtype": model.dtype}
    prompts = PromptBuilder.from_config(cfg.prompt)
    problems = _problems(store, cfg.global_seed)
    by_key = {p.problem_key: p for p in problems}
    for variant, hp in VARIANTS.items():
        run_dir = out / f"run_{variant}"
        run = adapter.embed_from_prompts(
            problems, hp, model, KEY_ID, request_decoding, decoding.n, prompts, run_dir
        )
        extras = {r.item_id: r.extra or {} for r in (run.worker.results if run.worker else [])}
        inputs = [
            DetectInput(
                item_id=s.sample_id,
                language="python",
                code=s.code,
                prompt_messages=prompts.build(by_key[s.problem_key]),
                expected_message=s.expected_message,
            )
            for s in run.samples
        ]
        detected = adapter.detect_codes(
            inputs, hp, model, KEY_ID, request_decoding, out / f"detect_{variant}"
        )
        rows = []
        for s, d in zip(run.samples, detected, strict=True):
            extra = extras.get(f"{s.problem_key}#{s.sample_index}", {})
            rows.append(
                {
                    "sample_id": s.sample_id,
                    "problem_key": s.problem_key,
                    "sample_index": s.sample_index,
                    "seed": s.seed,
                    "raw_output": s.raw_output,
                    "code": s.code,
                    "embed_status": s.embed_status,
                    "message": s.expected_message,
                    "embedded_bits": extra.get("embedded_bits", ""),
                    "outliers": extra.get("outliers", []),
                    "detect_status": str(d.status),
                    "detect_bits": (d.extra or {}).get("bits", ""),
                    "rounds": (d.extra or {}).get("rounds", []),
                    "score": d.score,
                }
            )
        path = out / f"{variant}.json"
        path.write_text(
            json.dumps({"hp": hp, "config_hash": adapter.config_hash(hp), "rows": rows}, indent=1),
            encoding="utf-8",
        )
        sys.stdout.write(f"wrote {path} ({len(rows)} samples)\n")


def execute(cfg: Any, store: ArtifactStore, out: Path, model_id: str) -> None:
    """Executes the samples of each variant and writes ``<variant>_execution.json``.

    The sandbox is made as in the ``execute`` stage, with the check of the image.

    Args:
        cfg: Configuration of the experiment.
        store: Artifact store.
        out: Output folder of the check.
        model_id: Model identifier.
    """
    problems = {p.problem_key: p for p in _problems(store, cfg.global_seed)}
    sandbox = make_sandbox(cfg.execution)
    root = sandbox.workdir_root(cfg.paths.tmp / "check_mcgmark_outliers")
    root.mkdir(parents=True, exist_ok=True)
    groundtruth = load_groundtruth(store.read_table(groundtruth_ref()))
    executors: dict[str, Any] = {}
    for dataset in sorted({p.dataset for p in problems.values()}):
        cls = EXECUTORS.get(executor_name(dataset))
        executors[dataset] = (
            EvalPlusExecutor(cfg, sandbox, Language.PYTHON, root, groundtruth)
            if cls is EvalPlusExecutor
            else cls(cfg, sandbox, Language.PYTHON, root)
        )
    for variant in VARIANTS:
        data = json.loads((out / f"{variant}.json").read_text(encoding="utf-8"))
        status: dict[str, str] = {}
        for key, problem in problems.items():
            samples = [
                SampleToRun(r["sample_id"], key, r["sample_index"], r["code"])
                for r in data["rows"]
                if r["problem_key"] == key
            ]
            for record in executors[problem.dataset].run_problem(problem, samples):
                status[record.sample_id] = str(record.status)
        path = out / f"{variant}_execution.json"
        path.write_text(json.dumps(status, indent=1), encoding="utf-8")
        passed = sum(s == "PASSED" for s in status.values())
        sys.stdout.write(f"{variant}: Pass@1 {passed}/{len(status)}\n")


def _positions(row: dict[str, Any]) -> tuple[int, int]:
    """Counts the information bits read from the code that differ from the embedded ones.

    Args:
        row: Sample of a variant.

    Returns:
        The number of different information bits, and how many of them are at positions where
        the chosen token was a moved outlier (the correction bit fixes them).
    """
    embedded, read = row["embedded_bits"], row["detect_bits"]
    wrong = [
        i
        for i in range(min(len(embedded), len(read)))
        if i % ROUND < INFO and embedded[i] != read[i]
    ]
    hits = {o["position"] for o in row["outliers"] if o.get("sampled_moved")}
    return len(wrong), sum(1 for i in wrong if i in hits)


def _passed(status: dict[str, str], ids: list[str]) -> str:
    """Returns ``passed/total`` for the given samples.

    Args:
        status: Execution status of each sample.
        ids: Samples to count.

    Returns:
        The fraction as text.
    """
    return f"{sum(status.get(i) == 'PASSED' for i in ids)}/{len(ids)}"


def report(cfg: Any, store: ArtifactStore, out: Path, model_id: str) -> None:
    """Prints embedding, detection, recovered messages and Pass@1 of each variant.

    For ``off`` it also compares the text with the frozen watermarked samples.

    Args:
        cfg: Configuration of the experiment.
        store: Artifact store.
        out: Output folder of the check.
        model_id: Model identifier.
    """
    adapter = make_adapter(cfg, METHOD)
    frozen_hash = adapter.config_hash({})
    frozen = store.read_table(watermarked_ref(METHOD, model_id, frozen_hash, "L1", "python", "dev"))
    frozen_text = dict(zip(frozen["sample_id"], frozen["raw_output"], strict=True))
    cell = Cell(
        source="llm_watermarked",
        method=METHOD,
        model_id=model_id,
        level="L1",
        language="python",
        split="dev",
    )
    frozen_exec = store.read_table(execution_ref(cell, frozen_hash))
    frozen_status = dict(zip(frozen_exec["sample_id"], frozen_exec["status"], strict=True))
    w = sys.stdout.write
    w(f"##### MCGMark, patch 0004: {N_PROBLEMS} prompt di L1 dev Python, {model_id}\n")
    for variant in VARIANTS:
        data = json.loads((out / f"{variant}.json").read_text(encoding="utf-8"))
        rows = data["rows"]
        ids = [r["sample_id"] for r in rows]
        ok = [r for r in rows if r["embed_status"] == "OK"]
        recovered = [r for r in ok if r["rounds"] and r["rounds"][0] == r["message"]]
        wrong = [_positions(r) for r in ok]
        n_pos = mean(len(r["embedded_bits"]) for r in rows)
        w(f"\n=== {variant} {data['hp']} (config {data['config_hash']}), {len(rows)} campioni\n")
        w(f"  inserimento: {dict(Counter(r['embed_status'] for r in rows))}\n")
        w(f"  inserimento riuscito: {len(ok)}/{len(rows)}; posizioni marcate, media {n_pos:.1f}\n")
        w(f"  rilevazione sul codice: {dict(Counter(r['detect_status'] for r in rows))}\n")
        w(f"  messaggio recuperato (primo ciclo = atteso), sugli OK: {len(recovered)}/{len(ok)}\n")
        w(
            f"  bit d'informazione letti diversi dagli inseriti (OK): {sum(a for a, _ in wrong)}"
            f", su outlier spostati e scelti: {sum(b for _, b in wrong)}\n"
        )
        info = [o for r in rows for o in r["outliers"]]
        if info:
            w(
                f"  posizioni d'informazione {len(info)}; per posizione, media: outlier "
                f"{mean(o['n_outliers'] for o in info):.1f}, inclusi "
                f"{mean(o['n_included'] for o in info):.1f}, spostati "
                f"{mean(o['n_moved'] for o in info):.1f}; token scelto fra gli spostati: "
                f"{sum(bool(o.get('sampled_moved')) for o in info)}\n"
            )
        if variant == "off":
            same = sum(frozen_text.get(r["sample_id"]) == r["raw_output"] for r in rows)
            w(f"  testo identico ai campioni congelati (0000-0003): {same}/{len(rows)}\n")
            w(f"  Pass@1 dei campioni congelati (stessi id): {_passed(frozen_status, ids)}\n")
        exec_path = out / f"{variant}_execution.json"
        if exec_path.is_file():
            status = json.loads(exec_path.read_text(encoding="utf-8"))
            w(f"  Pass@1 (informativo): {_passed(status, ids)}\n")


def detail(cfg: Any, store: ArtifactStore, out: Path, model_id: str) -> None:
    """Prints, for the samples embedded ``OK``, the positions, the message and the different bits.

    The different bits are split into the information and the correction half of the round.

    Args:
        cfg: Configuration of the experiment.
        store: Artifact store.
        out: Output folder of the check.
        model_id: Model identifier.
    """
    w = sys.stdout.write
    for variant in VARIANTS:
        rows = json.loads((out / f"{variant}.json").read_text(encoding="utf-8"))["rows"]
        w(f"\n=== {variant}: campioni con inserimento OK\n")
        for r in (r for r in rows if r["embed_status"] == "OK"):
            emb, read = r["embedded_bits"], r["detect_bits"]
            n = min(len(emb), len(read))
            diff = [i for i in range(n) if emb[i] != read[i]]
            hits = {o["position"] for o in r["outliers"] if o.get("sampled_moved")}
            info = [i for i in diff if i % ROUND < INFO]
            corr = [i for i in diff if i % ROUND >= INFO]
            first = r["rounds"][0] if r["rounds"] else None
            matches = (
                sum(a == b for a, b in zip(first, r["message"], strict=True)) if first else None
            )
            w(
                f"  {r['sample_id']}: posizioni inserite {len(emb)}, rilevate {len(read)}, "
                f"primo ciclo {first} contro {r['message']} ({matches}/12); bit diversi: "
                f"informazione {len(info)} (su outlier spostati e scelti "
                f"{sum(i in hits for i in info)}), correzione {len(corr)}; prima differenza "
                f"{diff[0] if diff else None}\n"
            )
            if first != r["message"]:
                w(f"    inseriti {emb[: 2 * ROUND]}\n    letti    {read[: 2 * ROUND]}\n")
                log = [o for o in r["outliers"] if o["position"] < ROUND]
                w(f"    registro degli outlier del primo ciclo: {log}\n")


def _results(path: Path) -> dict[str, dict[str, Any]]:
    """Reads the results of a worker by ``item_id``.

    Args:
        path: ``results.jsonl`` of the worker.

    Returns:
        The records by ``item_id``.
    """
    found: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            found[str(record["item_id"])] = record
    return found


def tokens(cfg: Any, store: ArtifactStore, out: Path, model_id: str) -> None:
    """Prints the tokens of the samples embedded ``OK`` whose message is not recovered.

    It compares the tokens watermarked during generation with those that the detection rebuilds
    from the extracted code, and shows the first divergence and the end of the code.

    Args:
        cfg: Configuration of the experiment.
        store: Artifact store.
        out: Output folder of the check.
        model_id: Model identifier.
    """
    w = sys.stdout.write
    for variant in VARIANTS:
        rows = json.loads((out / f"{variant}.json").read_text(encoding="utf-8"))["rows"]
        embedded = _results(out / f"run_{variant}" / "results.jsonl")
        detected = _results(out / f"detect_{variant}" / "results.jsonl")
        w(f"\n=== {variant}\n")
        for r in rows:
            if r["embed_status"] != "OK" or (r["rounds"] and r["rounds"][0] == r["message"]):
                continue
            gen = embedded[f"{r['problem_key']}#{r['sample_index']}"]["extra"]["embedded_tokens"]
            det = (detected[r["sample_id"]].get("extra") or {}).get("tokens", [])
            split = next(
                (i for i, (a, b) in enumerate(zip(gen, det, strict=False)) if a != b),
                min(len(gen), len(det)),
            )
            w(
                f"  {r['sample_id']}: token marcati in generazione {len(gen)}, dal codice "
                f"{len(det)}; uguali fino alla posizione {split}\n"
                f"    generazione {gen[max(0, split - 3) : split + 5]}\n"
                f"    codice      {det[max(0, split - 3) : split + 5]}\n"
                f"    raw_output {len(r['raw_output'] or '')} caratteri, codice estratto "
                f"{len(r['code'])}; fine del codice {r['code'][-120:]!r}\n"
            )


def main() -> int:
    """Runs the chosen mode with the configuration of its stage.

    Returns:
        Always 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["generate", "execute", "report", "detail", "tokens"])
    parser.add_argument("--model", default="qwen25_coder_7b")
    args = parser.parse_args()
    stage = {
        "generate": "watermark",
        "execute": "execute",
        "report": "metrics",
        "detail": "metrics",
        "tokens": "metrics",
    }[args.mode]
    cfg = load_experiment(["paths=cluster", f"stage={stage}"])
    store = ArtifactStore(cfg.paths.artifacts)
    out = cfg.paths.tmp / "mcgmark_outliers" / args.model
    out.mkdir(parents=True, exist_ok=True)
    modes = {
        "generate": generate,
        "execute": execute,
        "report": report,
        "detail": detail,
        "tokens": tokens,
    }
    modes[args.mode](cfg, store, out, args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
