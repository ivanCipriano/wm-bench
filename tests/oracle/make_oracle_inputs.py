"""Fixed inputs of the oracle of a method (SPEC §21.4), to run with bench-core on the cluster.

    python tests/oracle/make_oracle_inputs.py sweet

It writes ``tests/fixtures/oracle/<method>/inputs.json``:
- 5 fixed HumanEval+ prompts (``humaneval/0`` … ``humaneval/4``; for PromptMark and ACW also the
  first 5 MBPP+ problems of the dev split) with the chat messages of the ``PromptBuilder`` and the
  generation seed: the one of the baseline (Qwen), or the one of sample 0 for the methods with one
  sample per item (``per_sample`` scheme, D9);
- for the multi-bit methods, the expected message of sample 0 (``message``), also for the codes;
- fixed codes for detection (canonical solutions and sample 0 of the Qwen baseline), each with
  the messages of its problem as context (SPEC §9.1), plus one code without context (negatives
  without a prompt, D3);
- key, default native hyperparameters and neutral decoding with n = 1.

The original path (``<method>_original.py``, method environment) and the shim read the same
inputs.

Attributes:
    MODEL: Model whose baseline and seeds are used.
    KEYS: Fixed HumanEval+ problems.
    EXTRA_MBPP: Number of MBPP+ dev problems added per method: for PromptMark these are problems
        where the model chooses all the names (decision of the user of 8 October 2026).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from bench.config.builder import load_experiment, repo_root
from bench.domain.models import Problem
from bench.generation.decoding import neutral_settings
from bench.generation.hf_generator import generation_seed
from bench.generation.prompt_builder import PromptBuilder
from bench.methods.base import PromptEmbedder
from bench.methods.worker_client import WorkerClient
from bench.pipeline.stages.generate_baseline import baseline_ref, problems_ref
from bench.pipeline.stages.watermark import make_adapter
from bench.store.artifact_store import ArtifactStore

MODEL = "qwen25_coder_7b"
KEYS = [f"humaneval/{i}" for i in range(5)]
EXTRA_MBPP = {"promptmark": 5, "acw": 5}


def main(argv: list[str]) -> int:
    """Builds the inputs of a method and writes them.

    The worker client of the adapter is a stub: it is needed only for the key and the
    hyperparameters. For post-hoc methods (ACW) there is no generation: no seed from the embedder
    and no expected message. The file is written atomically, because the parallel jobs of an
    oracle split into parts write the same content.

    Args:
        argv: Command line; ``argv[1]`` is the method.

    Returns:
        0.
    """
    method = argv[1]
    cfg = load_experiment(["paths=cluster", "stage=watermark", "levels=[L1]"])
    store = ArtifactStore(cfg.paths.artifacts)
    problems = store.read_table(problems_ref("L1", "python")).set_index("problem_key")
    builder = PromptBuilder.from_config(cfg.prompt)
    adapter = make_adapter(cfg, method)
    adapter.worker = WorkerClient({}, Path("."), 1)
    hp = adapter.default_hparams()
    decoding = cfg.decoding["level1"].model_copy(update={"n": 1})
    embedder = adapter if isinstance(adapter, PromptEmbedder) else None
    model = cfg.models_catalog[MODEL]
    prompts, codes = [], []
    table = problems.reset_index()
    mbpp = sorted(
        table[(table["dataset"] == "mbppplus") & (table["split"] == "dev")]["problem_key"]
    )[: EXTRA_MBPP.get(method, 0)]
    for key in [*KEYS, *mbpp]:
        problem = Problem.model_validate({"problem_key": key, **problems.loc[key].to_dict()})
        messages = builder.build(problem)
        seed = (
            embedder.sample_seed(model, problem, 0)
            if embedder is not None and embedder.one_sample_per_item
            else generation_seed(cfg.global_seed, MODEL, key, "python")
        )
        message = embedder.expected_message(model, problem, 0) if embedder else None
        prompts.append(
            {
                "problem_key": key,
                "language": "python",
                "seed": seed,
                "messages": messages,
                "message": message,
                "problem": problem.model_dump(mode="json"),
            }
        )
        canonical = (problem.prompt_text or "") + (problem.canonical_solution or "")
        codes.append(
            {
                "id": f"canonical:{key}",
                "language": "python",
                "code": canonical,
                "messages": messages,
                "message": message,
            }
        )
        baseline = store.read_table(baseline_ref(MODEL, "L1", "python", str(problem.split)))
        row = baseline[(baseline["problem_key"] == key) & (baseline["sample_index"] == 0)].iloc[0]
        codes.append(
            {
                "id": f"baseline:{key}",
                "language": "python",
                "code": str(row["code"]),
                "messages": messages,
                "message": message,
            }
        )
    codes.append(
        {
            "id": "nocontext:humaneval/0",
            "language": "python",
            "code": codes[0]["code"],
            "messages": None,
            "message": codes[0]["message"],
        }
    )
    data = {
        "method": method,
        "model_id": MODEL,
        "model_path": str(model.path),
        "key": adapter.key("k1"),
        "key_k2": adapter.key("k2"),
        "native_hparams": adapter.to_native_hparams(hp),
        "decoding": {**neutral_settings(decoding), "torch_dtype": model.dtype},
        "prompts": prompts,
        "codes": codes,
    }
    out = repo_root() / "tests" / "fixtures" / "oracle" / method / "inputs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    sys.stdout.write(f"wrote {out} ({len(prompts)} prompts, {len(codes)} codes)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
