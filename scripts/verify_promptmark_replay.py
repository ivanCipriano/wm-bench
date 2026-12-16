"""Check of the replayed PromptMark grid (Milestone 8). GPU job on gpuq, about 30-40 min.

Usage (with bench-core, on an NVIDIA node):
    python scripts/verify_promptmark_replay.py [--level L1|L2] [--artifacts DIR] [--out DIR]
                                               [--problems 10] [--samples 2]

Idea: for one size of the green list, **one** trajectory is run with 5 iterations and an
unreachable threshold (η = z 1e6, p < 0 never true), and the result of each combination (maximum
iterations k, threshold η) is derived afterwards, stopping the trajectory where ``run_phase1``
would have stopped (``exp_iterative_wm.py:207-284``):

- stop at the first iteration t < k with correct code and ``p_exact < norm.sf(η)``;
- otherwise the ``best`` candidate: the first correct iteration, if any, else the first one.

First condition (code): the feedback of iteration t depends only on the outcome of iteration t-1
(error on the examples, or p-value and counts if the code is correct but not watermarked) and the
seeds come from ``derive_seed(seed, "promptmark-iter", t)``: neither depends on η or k, except for
the decision to stop. Second condition (this script): on real samples, two configurations actually
run (A: 3 iterations, η = 2.12; B: 5 iterations, η = 1.64) must match the replayed ones character
by character (chosen answer, chosen iteration, number of iterations and all the intermediate
answers). To exercise the stop too, the problems with the lowest p-value among the correct
iterations of M7 (Qwen, default) are chosen.

With ``--level L2`` (D27, M9) the check is repeated on CodeNet, where the correctness loop is off
(empty ``test_list``): every iteration is correct, so the stop depends only on p and η. The
problems are those with the lowest p-value among the iterations of the L2 default or of an L2
trajectory, if they already exist; otherwise the first dev problems in key order.

Everything goes outside the artifacts of the benchmark (``--out``, default
``$WMB/tmp/promptmark_replay[_L2]``). Exit code 1 if there is even one difference.

Attributes:
    WMB: Root of the benchmark on the cluster, from the ``WMB`` environment variable.
    MODEL: Model of the check.
    UNREACHABLE_Z: Unreachable threshold as z: ``norm.sf(1e6) = 0.0``, so ``p_exact < 0`` is
        never true.
    CONFIGS: Configurations actually run, as (iter_cap, η as z).
    TRAJECTORY: Hyperparameters of the full trajectory.
    replay: Same function used by the framework for the replayed candidates (ADR-009).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from bench.methods.adapters.promptmark import replay_selection

WMB = os.environ.get("WMB", "/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench")
MODEL = "qwen25_coder_7b"
UNREACHABLE_Z = 1e6
CONFIGS: dict[str, tuple[int, float]] = {"A": (3, 2.12), "B": (5, 1.64)}
TRAJECTORY = {"iter_cap": 5, "z_threshold": UNREACHABLE_Z}


replay = replay_selection


def compare(
    trajectory: dict[str, Any], actual: dict[str, Any], iter_cap: int, z: float
) -> list[str]:
    """Compares the configuration actually run with the replayed one.

    Args:
        trajectory: Full trajectory of the sample.
        actual: Result of the configuration actually run.
        iter_cap: Maximum iterations of the configuration.
        z: Threshold η of the configuration, as z.

    Returns:
        The differences; empty if they are equal.
    """
    its = trajectory["iterations"]
    chosen, steps = replay(its, iter_cap, z)
    diffs = []
    if actual["n_iterations"] != steps:
        diffs.append(f"n_iterations {actual['n_iterations']} != {steps}")
    if actual["selected_iteration"] != chosen:
        diffs.append(f"selected_iteration {actual['selected_iteration']} != {chosen}")
    if actual["raw_output"] != its[chosen]["response"]:
        diffs.append("raw_output differs")
    for t, (a, b) in enumerate(zip(actual["iterations"], its[:steps], strict=False)):
        if a["response"] != b["response"]:
            diffs.append(f"iteration {t} response differs")
    return diffs


def _results(path: Path) -> list[dict[str, Any]]:
    """Reads a JSON lines file, skipping lines that do not parse.

    Args:
        path: File to read.

    Returns:
        The rows; empty if the file is missing.
    """
    if not path.is_file():
        return []
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def run_results(artifacts: Path, cfg_hash: str, level: str) -> Path:
    """Returns the ``results.jsonl`` of the worker of a configuration (Qwen) on a level, dev split.

    Args:
        artifacts: Root of the artifacts.
        cfg_hash: Configuration hash.
        level: Level.

    Returns:
        The path.
    """
    base = artifacts / "_runs" / "watermark" / "promptmark" / MODEL
    return base / cfg_hash / f"{level}_python_dev" / "results.jsonl"


def pick_problems(artifacts: Path, n: int, sources: list[Path], dev_keys: list[str]) -> list[str]:
    """Picks the problems with the lowest p-value among the correct iterations of ``sources``.

    Only the first existing file of ``sources`` is read.

    Args:
        artifacts: Root of the artifacts (unused).
        n: Number of problems.
        sources: Candidate ``results.jsonl`` files.
        dev_keys: Keys of the dev problems.

    Returns:
        The problem keys; without results, the first ``n`` dev problems in key order.
    """
    rows = next((_results(p) for p in sources if p.is_file()), [])
    if not rows:
        return sorted(dev_keys)[:n]
    best: dict[str, float] = {}
    for row in rows:
        problem = str(row["item_id"]).rpartition("#")[0]
        ps = [
            float(it["p_exact"])
            for it in (row.get("extra") or {}).get("iterations", [])
            if it.get("correctness")
        ]
        if ps:
            best[problem] = min(best.get(problem, 1.0), *ps)
    return sorted(best, key=lambda k: (best[k], k))[:n]


def run_config(diag: Any, problems: list[Any], hp: dict[str, Any], name: str, n: int) -> Any:
    """Runs PromptMark with a configuration and collects the iterations of each item.

    Args:
        diag: Adapter, model, key, decoding, prompts and output folder.
        problems: Problems.
        hp: Hyperparameters.
        name: Subfolder of the run.
        n: Samples per problem.

    Returns:
        For each item, the output, the iterations and the status.
    """
    run = diag["adapter"].embed_from_prompts(
        problems,
        hp,
        diag["model"],
        diag["key_id"],
        diag["decoding"],
        n,
        diag["prompts"],
        diag["out"] / name,
    )
    out = {}
    for r in run.worker.results:
        extra = r.extra or {}
        out[r.item_id] = {
            "raw_output": r.raw_output,
            "n_iterations": extra.get("n_iterations"),
            "selected_iteration": extra.get("selected_iteration"),
            "iterations": extra.get("iterations", []),
            "status": r.status,
        }
    return out


def main() -> int:
    """Runs the trajectory and the two configurations and compares them.

    Returns:
        0 if everything matches, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", default="L1", choices=["L1", "L2"])
    parser.add_argument("--artifacts", default=f"{WMB}/artifacts")
    parser.add_argument("--out", default=None)
    parser.add_argument("--problems", type=int, default=10)
    parser.add_argument("--samples", type=int, default=2)
    args = parser.parse_args()

    import pandas as pd

    from bench.config.builder import load_experiment
    from bench.domain.models import Problem
    from bench.generation.decoding import neutral_settings
    from bench.generation.prompt_builder import PromptBuilder
    from bench.pipeline.stages.generate_baseline import decoding_for
    from bench.pipeline.stages.watermark import KEY_ID, make_adapter

    artifacts = Path(args.artifacts)
    level = args.level
    out = args.out or f"{WMB}/tmp/promptmark_replay" + ("" if level == "L1" else f"_{level}")
    cfg = load_experiment(["paths=cluster", "stage=watermark"])
    model = cfg.models_catalog[MODEL]
    adapter = make_adapter(cfg, "promptmark")
    default = adapter.default_hparams()
    diag = {
        "adapter": adapter,
        "model": model,
        "key_id": KEY_ID,
        "decoding": {**neutral_settings(decoding_for(cfg, level)), "torch_dtype": model.dtype},
        "prompts": PromptBuilder.from_config(cfg.prompt),
        "out": Path(out),
    }
    default_hash = adapter.config_hash(default)
    table = pd.read_parquet(artifacts / "data" / "problems" / f"{level}_python.parquet")
    table = table[table["split"] == "dev"]
    trajectories = sorted(
        (artifacts / "_runs" / "watermark" / "promptmark" / MODEL).glob(
            f"*/{level}_python_dev/results.jsonl"
        )
    )
    sources = [run_results(artifacts, default_hash, level), *trajectories]
    keys = pick_problems(artifacts, args.problems, sources, list(table["problem_key"]))
    rows = table[table["problem_key"].isin(keys)].to_dict(orient="records")
    problems = sorted((Problem.model_validate(r) for r in rows), key=lambda p: p.problem_key)
    sys.stdout.write(f"problems ({len(problems)}): {[p.problem_key for p in problems]}\n")

    trajectory = run_config(diag, problems, {**default, **TRAJECTORY}, "trajectory", args.samples)
    failures = 0
    for name, (cap, z) in CONFIGS.items():
        hp = {"iter_cap": cap, "z_threshold": z}
        actual = run_config(diag, problems, {**default, **hp}, name, args.samples)
        stopped = identical = 0
        for item_id in sorted(actual):
            traj = trajectory[item_id]
            diffs = compare(traj, actual[item_id], cap, z)
            _, steps = replay(traj["iterations"], cap, z)
            stopped += int(steps < cap)
            if diffs:
                failures += 1
                sys.stdout.write(f"  MISMATCH {name} {item_id}: {'; '.join(diffs)}\n")
            else:
                identical += 1
        sys.stdout.write(
            f"config {name} {hp}: {len(actual)} samples, {stopped} stopped early, "
            f"{identical} identical to the replay\n"
        )
    failures += extra_checks(
        trajectory, run_results(artifacts, default_hash, level), default, level
    )
    sys.stdout.write("RESULT: " + ("OK" if failures == 0 else f"{failures} mismatches") + "\n")
    return 0 if failures == 0 else 1


def extra_checks(
    trajectory: dict[str, Any], default_results: Path, default: dict[str, Any], level: str
) -> int:
    """Runs extra checks and returns the differences that count as errors.

    - On L2 the correctness loop is off (D27): every iteration must be correct.
    - The replayed default against the artifacts of the level (other node: informative only).

    Args:
        trajectory: Full trajectories by item.
        default_results: ``results.jsonl`` of the default configuration.
        default: Default hyperparameters.
        level: Level.

    Returns:
        The number of errors.
    """
    failures = 0
    if level == "L2":
        wrong = [
            item_id
            for item_id, traj in trajectory.items()
            if not all(it["correctness"] for it in traj["iterations"])
        ]
        sys.stdout.write(f"L2: samples with an incorrect iteration: {len(wrong)} (expected 0)\n")
        failures += len(wrong)
    stored = {str(r["item_id"]): r for r in _results(default_results)}
    same = total = 0
    for item_id, traj in trajectory.items():
        if item_id in stored:
            chosen, _ = replay(traj["iterations"], default["iter_cap"], default["z_threshold"])
            total += 1
            same += int(stored[item_id].get("raw_output") == traj["iterations"][chosen]["response"])
    sys.stdout.write(
        f"default replay vs {level} artifacts (informative): {same}/{total} identical\n"
    )
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
