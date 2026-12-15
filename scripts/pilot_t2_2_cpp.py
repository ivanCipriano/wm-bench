"""Pilot of T2.2(b) on C++ before the full launch (condition of the user of 24 October 2026).

Usage (bench-core; see scripts/pilot_t2_2_cpp.sh, which submits the jobs):
    python scripts/pilot_t2_2_cpp.py generate   # gpuq: T2.2 full_rewrite (class of the attack)
    python scripts/pilot_t2_2_cpp.py execute    # defq: tests of original, attacked, repaired
    python scripts/pilot_t2_2_cpp.py report     # login node: classification and rule

Samples: for each generator and each L1 dev C++ problem (HumanEvalPack), the first baseline sample
extracted correctly (at most ``N_PROBLEMS`` problems per model, in the order
``derive_seed(global_seed, "t2_2-cpp-pilot", problem_key)``). Each failure of the attacked code is
classified as:

- ``boilerplate``: compile error due only to boilerplate lines removed or changed (``#include``,
  ``using``, parameter types of the function of the problem). The code is **repaired** by putting
  back the boilerplate lines of the original and its function header; if the repaired code
  compiles, the error was boilerplate (``boilerplate_only`` if the repaired code passes the tests);
- ``other_compile``: compile error also after the repair;
- ``runtime_or_logic``: it compiles but fails the tests, errors or times out.

**Rule set by the user before the pilot:** if more than 10% of the samples fail **only** because
of boilerplate lines (``boilerplate_only``: the repaired code passes the tests), v3 of the full
rewrite is prepared; otherwise the work goes on with v2 and the issue is declared as a limit of
the attacker. It writes only in ``$WMB/tmp/t2_2_cpp_pilot/``.

Attributes:
    MODELS: Generators of the pilot.
    N_PROBLEMS: Maximum problems per model.
    LEVEL: Level of the pilot.
    LANG: Language of the pilot.
    SPLIT: Split of the pilot.
    THRESHOLD: Share of ``boilerplate_only`` above which v3 is prepared.
    PREAMBLE: Prefixes of the boilerplate lines.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from bench.attacks.base import AttackContext, grid_attacks
from bench.attacks.llm import LocalLLM
from bench.config.builder import load_experiment
from bench.domain.enums import Language
from bench.domain.ids import derive_seed
from bench.domain.models import CodeSample, Problem
from bench.execution.executors import EXECUTORS, SampleToRun, executor_name
from bench.execution.sandbox import make_sandbox
from bench.generation.code_extractor import _function_name
from bench.lang.parsers import ParserService, default_parsers, iter_nodes
from bench.pipeline.stages.generate_baseline import baseline_ref, problems_ref
from bench.store.artifact_store import ArtifactStore

MODELS = ("qwen25_coder_7b", "deepseek_coder_6p7b")
N_PROBLEMS = 100
LEVEL, LANG, SPLIT = "L1", Language.CPP, "dev"
THRESHOLD = 0.10
PREAMBLE = ("#include", "using ")


def _problems(store: ArtifactStore, global_seed: int) -> list[Problem]:
    """Returns the L1 dev C++ problems of the pilot, in the order of the pilot.

    Args:
        store: Artifact store.
        global_seed: Global seed of the experiment.

    Returns:
        At most ``N_PROBLEMS`` problems.
    """
    table = store.read_table(problems_ref(LEVEL, str(LANG)))
    rows = table[table["split"] == SPLIT].to_dict(orient="records")
    problems = [Problem.model_validate(r) for r in rows]
    problems.sort(key=lambda p: derive_seed(global_seed, "t2_2-cpp-pilot", p.problem_key))
    return problems[:N_PROBLEMS]


def _attack() -> Any:
    """Returns the ``full_rewrite`` variant of T2.2 from the grid."""
    attacks = [a for a in grid_attacks("T2.2").values() if a.params["variant"] == "full_rewrite"]
    return attacks[0]


def generate(cfg: Any, store: ArtifactStore, out: Path) -> None:
    """Attacks the chosen baseline samples of each model and writes ``generate.json``.

    Args:
        cfg: Configuration of the experiment.
        store: Artifact store.
        out: Output folder.
    """
    attack = _attack()
    p = attack.params
    llm = LocalLLM(
        cfg.models_catalog[p["attacker"]],
        max_new_tokens=int(p["max_new_tokens"]),
        batch_size=int(p["batch_size"]),
    )
    problems = _problems(store, cfg.global_seed)
    rows: list[dict[str, Any]] = []
    timing: dict[str, dict[str, float]] = {}
    for model_id in MODELS:
        base = store.read_table(baseline_ref(model_id, LEVEL, str(LANG), SPLIT))
        samples = [CodeSample.model_validate(r) for r in base.to_dict(orient="records")]
        chosen: list[tuple[Problem, CodeSample]] = []
        for problem in problems:
            found = sorted(
                (s for s in samples if s.problem_key == problem.problem_key and s.extraction_ok),
                key=lambda s: s.sample_index or 0,
            )
            if found:
                chosen.append((problem, found[0]))
        ctxs = [
            AttackContext(
                rng=random.Random(0),
                problem=problem,
                parsers=default_parsers(),
                sample_id=sample.sample_id,
                llm=llm,
            )
            for problem, sample in chosen
        ]
        start = time.monotonic()
        outcomes = attack.apply_many([s.code for _, s in chosen], LANG, ctxs)
        elapsed = time.monotonic() - start
        timing[model_id] = {"samples": len(chosen), "seconds": round(elapsed, 1)}
        for (problem, sample), result in zip(chosen, outcomes, strict=True):
            rows.append(
                {
                    "model_id": model_id,
                    "problem_key": problem.problem_key,
                    "sample_id": sample.sample_id,
                    "original": sample.code,
                    "attacked": result.code,
                    "attack_status": str(result.status),
                    "detail": result.detail,
                }
            )
        sys.stdout.write(f"{model_id}: {len(chosen)} samples in {elapsed:.0f} s\n")
    data = {"attack_params": p, "attacker": llm.info(), "timing": timing, "rows": rows}
    (out / "generate.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    sys.stdout.write(f"wrote {out / 'generate.json'}\n")


def _entry_header(code: str, entry: str, parsers: ParserService) -> tuple[int, int, str] | None:
    """Finds the header (up to the body) of the function ``entry``.

    Args:
        code: C++ code.
        entry: Name of the function.
        parsers: Parser service.

    Returns:
        The start and end bytes and the text of the header, or ``None`` if not found.
    """
    data = code.encode("utf-8")
    for node in iter_nodes(parsers.parse(code, LANG).root_node):
        if node.type != "function_definition" or _function_name(node, LANG) != entry:
            continue
        body = node.child_by_field_name("body")
        if body is not None:
            return (
                node.start_byte,
                body.start_byte,
                data[node.start_byte : body.start_byte].decode(),
            )
    return None


def repair(original: str, attacked: str, entry: str, parsers: ParserService) -> str:
    """Repairs the attacked code with the boilerplate lines and the function header of the original.

    The missing ``#include`` lines go at the top; the missing ``using`` lines go after the last
    ``#include``, because the namespace must already be declared.

    Args:
        original: Original code.
        attacked: Attacked code.
        entry: Name of the function of the problem.
        parsers: Parser service.

    Returns:
        The repaired code.
    """
    code = attacked
    header_new = _entry_header(code, entry, parsers)
    header_old = _entry_header(original, entry, parsers)
    if header_new is not None and header_old is not None and header_new[2] != header_old[2]:
        data = code.encode("utf-8")
        start, end, _ = header_new
        code = (data[:start] + header_old[2].encode("utf-8") + data[end:]).decode("utf-8")
    lines = code.splitlines()
    present = {line.replace(" ", "") for line in lines}
    missing = [
        line
        for line in original.splitlines()
        if line.strip().startswith(PREAMBLE) and line.replace(" ", "") not in present
    ]
    includes = [m for m in missing if m.strip().startswith("#include")]
    usings = [m for m in missing if m.strip().startswith("using ")]
    lines = includes + lines
    last = max(
        (i for i, line in enumerate(lines) if line.strip().startswith("#include")), default=-1
    )
    lines[last + 1 : last + 1] = usings
    return "\n".join(lines) + "\n" if missing else code


def _executor(cfg: Any, sandbox: Any, root: Path, dataset: str) -> Any:
    """Builds the C++ executor of a dataset.

    Args:
        cfg: Configuration of the experiment.
        sandbox: Sandbox.
        root: Working folder.
        dataset: Name of the dataset.

    Returns:
        The executor.
    """
    return EXECUTORS.get(executor_name(dataset))(cfg, sandbox, LANG, root)


def execute(cfg: Any, store: ArtifactStore, out: Path) -> None:
    """Repairs the attacked codes, runs the tests of the three versions and writes ``execute.json``.

    Args:
        cfg: Configuration of the experiment.
        store: Artifact store.
        out: Output folder, with ``generate.json``.
    """
    data = json.loads((out / "generate.json").read_text(encoding="utf-8"))
    problems = {p.problem_key: p for p in _problems(store, cfg.global_seed)}
    sandbox = make_sandbox(cfg.execution)
    root = sandbox.workdir_root(cfg.paths.tmp / "t2_2_cpp_pilot")
    root.mkdir(parents=True, exist_ok=True)
    parsers = default_parsers()
    for row in data["rows"]:
        problem = problems[row["problem_key"]]
        row["repaired"] = repair(
            row["original"], row["attacked"], str(problem.entry_point), parsers
        )
    statuses: dict[str, dict[str, str]] = {}
    stderr: dict[str, dict[str, str | None]] = {}
    for key, problem in problems.items():
        executor = _executor(cfg, sandbox, root, problem.dataset)
        rows = [r for r in data["rows"] if r["problem_key"] == key]
        samples = [
            SampleToRun(f"{r['sample_id']}#{version}", key, 0, r[version])
            for r in rows
            for version in ("original", "attacked", "repaired")
        ]
        for record in executor.run_problem(problem, samples) if samples else []:
            sid, _, version = record.sample_id.partition("#")
            statuses.setdefault(sid, {})[version] = str(record.status)
            stderr.setdefault(sid, {})[version] = record.stderr_tail
    for row in data["rows"]:
        row["status"] = statuses.get(row["sample_id"], {})
        row["stderr"] = stderr.get(row["sample_id"], {})
    (out / "execute.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    sys.stdout.write(f"wrote {out / 'execute.json'}\n")


def classify(row: dict[str, Any]) -> str:
    """Classifies the attacked code of a row.

    ``attack_tool_error`` means a failed extraction, where the code is the original.

    Args:
        row: Row with the statuses of the three versions.

    Returns:
        The category (``passed`` if the attacked code passes the tests).
    """
    st = row["status"]
    if row["attack_status"] == "TOOL_ERROR":
        return "attack_tool_error"
    if st.get("attacked") == "PASSED":
        return "passed"
    if st.get("attacked") == "COMPILE_ERROR":
        if row["repaired"] == row["attacked"] or st.get("repaired") == "COMPILE_ERROR":
            return "other_compile"
        return "boilerplate_only" if st.get("repaired") == "PASSED" else "boilerplate_then_fails"
    return "runtime_or_logic"


def report(cfg: Any, store: ArtifactStore, out: Path) -> None:
    """Prints the classification per model, the verdict of the rule and every compile error.

    The compile errors are printed in full, to check by hand the classification of the repair.

    Args:
        cfg: Configuration of the experiment (unused).
        store: Artifact store (unused).
        out: Output folder, with ``execute.json``.
    """
    data = json.loads((out / "execute.json").read_text(encoding="utf-8"))
    rows = data["rows"]
    w = sys.stdout.write
    w("##### Pilota T2.2(b) full_rewrite su L1 dev C++ (HumanEvalPack)\n")
    w(f"attack_params {json.dumps(data['attack_params'], sort_keys=True)}\n")
    w(f"attacker {json.dumps(data['attacker'], sort_keys=True)}\n")
    w(f"timing (gpuq) {json.dumps(data.get('timing'), sort_keys=True)}\n")
    for model_id in (*MODELS, "all"):
        sel = [r for r in rows if model_id in ("all", r["model_id"])]
        n = len(sel)
        if not n:
            continue
        cats = Counter(classify(r) for r in sel)
        orig_pass = sum(r["status"].get("original") == "PASSED" for r in sel)
        w(f"\n=== {model_id}: {n} campioni\n")
        w(f"  attack_status {dict(Counter(r['attack_status'] for r in sel))}\n")
        w(f"  Pass@1 originale {orig_pass}/{n}, attaccato {cats['passed']}/{n}\n")
        w(f"  stati dell'attaccato {dict(Counter(r['status'].get('attacked') for r in sel))}\n")
        for cat in (
            "boilerplate_only", "boilerplate_then_fails", "other_compile", "runtime_or_logic",
            "attack_tool_error",
        ):  # fmt: skip
            k = cats[cat]
            both = sum(
                1 for r in sel if classify(r) == cat and r["status"].get("original") != "PASSED"
            )
            w(f"  {cat:<24} {k:>4}  ({k / n:.1%}; di cui {both} con l'originale già fallito)\n")
        if model_id == "all":
            share = cats["boilerplate_only"] / n
            verdict = "v3 della full rewrite" if share > THRESHOLD else "procedere con la v2"
            w(
                f"\nREGOLA: boilerplate_only {share:.1%} "
                f"{'>' if share > THRESHOLD else '<='} {THRESHOLD:.0%} -> {verdict}\n"
            )
    compile_errors = [
        r for r in rows
        if classify(r) in ("boilerplate_only", "boilerplate_then_fails", "other_compile")
    ]  # fmt: skip
    for r in compile_errors:
        w(f"\n----- {r['model_id']} {r['problem_key']} ({classify(r)}) status {r['status']}\n")
        w(f"--- originale\n{r['original']}\n--- attaccato\n{r['attacked']}\n")
        if r["repaired"] != r["attacked"]:
            w(f"--- riparato\n{r['repaired']}\n")
        for version in ("original", "attacked", "repaired"):
            tail = (r.get("stderr") or {}).get(version)
            if tail and r["status"].get(version) == "COMPILE_ERROR":
                w(f"--- stderr {version}\n{tail}\n")


def main() -> int:
    """Runs the requested mode.

    Returns:
        Always 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["generate", "execute", "report"])
    args = parser.parse_args()
    stage = {"generate": "attack", "execute": "execute", "report": "metrics"}[args.mode]
    cfg = load_experiment(["paths=cluster", f"stage={stage}"])
    store = ArtifactStore(cfg.paths.artifacts)
    out = cfg.paths.tmp / "t2_2_cpp_pilot"
    out.mkdir(parents=True, exist_ok=True)
    {"generate": generate, "execute": execute, "report": report}[args.mode](cfg, store, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
