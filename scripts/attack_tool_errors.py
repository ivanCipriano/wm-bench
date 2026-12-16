"""Most frequent tool errors of an attack on L1 test (diagnostics of Milestone 10).

Usage (with bench-core, on the login node, no job):
    python scripts/attack_tool_errors.py METHOD ATTACK LANGUAGE [--top 8] [--rerun N] [--prelude]

Reads the artifacts ``attacked/<ATTACK>/*/<METHOD>/*/*/L1_<LANGUAGE>_test.parquet`` and, for each
cell (attack configuration, model), counts the ``TOOL_ERROR`` rows grouped by the first meaningful
line of the error. For each group it also prints how many watermarked samples were already
``PASSED`` in the execution without attack: if they are few, the tool fails on code that was
already broken.

With ``--rerun N`` it applies the tool again (T1.1 and T1.2) to N ``TOOL_ERROR`` samples that
passed the tests, and prints the full message, diagnostics on stdout included (the artifacts
written before this version only have the end of stderr: for clang-tidy, only the summary). With
``--prelude`` clang-tidy gets the context of the HumanEvalPack harness (``-include``, T1.2
version 2), as in the ``attack`` stage: it serves to check the fix on the same samples. It writes
nothing.

Attributes:
    NOISE: Lines of the tool output that carry no error message.
    MESSAGE: Real compiler messages: clang (``error: ...``) and javac through Maven
        (``.java:[r,c] ...``).
    TOOLS: Tool of T1.1 and T1.2 for each language (ADR-012 §2).
    MAX_ERROR_CHARS: Characters printed for each error with ``--rerun``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from bench.attacks.t1.tooling import cpp_prelude
from bench.attacks.tools import ToolRunner
from bench.config.builder import load_experiment, repo_root
from bench.pipeline.stage import Cell
from bench.pipeline.stages.execute import execution_ref
from bench.store.artifact_store import ArtifactStore

NOISE = re.compile(r"^(exit \d+: )?(\d+ warnings?|Suppressed|Use -header-filter|Error while)")
MESSAGE = re.compile(r"(?:\berror: |\.java:\[\d+,\d+\] )(.+)")
TOOLS = {
    "T1.1": {"java": "google-java-format", "cpp": "clang-format", "javascript": "prettier"},
    "T1.2": {"python": "ruff", "java": "openrewrite", "cpp": "clang-tidy", "javascript": "eslint"},
}
MAX_ERROR_CHARS = 1500


def _key(error: str) -> str:
    """Returns the key that groups an error.

    The key is the first compiler message if there is one, otherwise the first useful line,
    without temporary paths and line numbers; at most 160 characters.

    Args:
        error: Error text of the tool.

    Returns:
        The key of the error.
    """
    found = MESSAGE.search(error)
    if found:
        return found.group(1).strip()[:160]
    lines = [raw.strip() for raw in error.splitlines() if raw.strip()]
    for line in lines:
        if not NOISE.match(line):
            return re.sub(r":\d+:\d+:", ":", re.sub(r"(?<!\S)/\S*/", "", line))[:160]
    return (lines[0] if lines else error)[:160]


def main() -> int:
    """Prints the grouped tool errors of each attacked cell and, if asked, reruns the tool.

    Returns:
        0 on success, 1 if no attacked artifact is found, 2 if ``--rerun`` has no external tool
        for the attack and language.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("method")
    parser.add_argument("attack")
    parser.add_argument("language")
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--rerun", type=int, default=0)
    parser.add_argument("--prelude", action="store_true", help="clang-tidy con il contesto")
    args = parser.parse_args()
    cfg = load_experiment(["paths=cluster", "stage=attack"])
    root = cfg.paths.artifacts
    files = sorted(
        root.glob(f"attacked/{args.attack}/*/{args.method}/*/*/L1_{args.language}_test.parquet")
    )
    if not files:
        sys.stdout.write("no attacked artifacts found\n")
        return 1
    tool = TOOLS.get(args.attack, {}).get(args.language)
    if args.rerun and tool is None:
        sys.stdout.write(f"--rerun: no external tool for {args.attack} {args.language}\n")
        return 2
    for path in files:
        params_hash, model = path.parts[-5], path.parts[-3]
        df = pd.read_parquet(path)
        errors = df[df["attack_status"] == "TOOL_ERROR"]
        passed = _passed(root, path)
        on_passed = errors[errors["parent_id"].isin(passed)]
        sys.stdout.write(
            f"##### {args.attack} {params_hash} {model} {args.language}: "
            f"{len(errors)}/{len(df)} TOOL_ERROR, di cui {len(on_passed)} su marcati PASSED\n"
        )
        groups: Counter[str] = Counter()
        passed_in: Counter[str] = Counter()
        for _, row in errors.iterrows():
            key = _key(str(json.loads(row["attack_detail"]).get("error", "")))
            groups[key] += 1
            passed_in[key] += int(row["parent_id"] in passed)
        for key, n in groups.most_common(args.top):
            sys.stdout.write(f"  {n:5d}  (marcati PASSED: {passed_in[key]:4d})  {key}\n")
        if args.rerun and tool is not None:
            _rerun(cfg.paths.tmp, tool, on_passed.head(args.rerun), args.prelude)
    return 0


def _rerun(tmp: Path, tool: str, rows: pd.DataFrame, prelude: bool) -> None:
    """Applies the tool again, one sample at a time, and prints the full error.

    Args:
        tmp: Temporary directory.
        tool: Name of the tool.
        rows: Samples to rerun.
        prelude: Whether clang-tidy gets the context of the HumanEvalPack harness.
    """
    runner = ToolRunner(repo_root() / "tools", tmp / "attack_tool_errors")
    extra: tuple[str, ...] = ()
    if prelude and tool == "clang-tidy":
        extra = ("-include", str(runner.prelude(cpp_prelude())))
    for _, row in rows.iterrows():
        (result,) = runner.run(tool, [str(row["code"])], extra_args=extra)
        message = result.error if result.code is None else "nessun errore alla riapplicazione"
        sys.stdout.write(
            f"  --- rerun {tool} su {row['parent_id']}:\n"
            + "\n".join(f"      {line}" for line in str(message)[:MAX_ERROR_CHARS].splitlines())
            + "\n"
        )


def _passed(root: Path, path: Path) -> set[str]:
    """Returns the watermarked samples that pass the tests without attack.

    They come from the execution of stage 0 of the watermarked cell of the attacked artifact,
    whose path is ``attacked/<attack>/<hash>/<method>/<model>/<cfg>/<file>``.

    Args:
        root: Root of the artifacts.
        path: Path of the attacked artifact.

    Returns:
        The ``sample_id`` of the samples with status ``PASSED``.

    Raises:
        FileNotFoundError: If the execution of the watermarked samples is missing.
    """
    method, model, cfg_hash = path.parts[-4], path.parts[-3], path.parts[-2]
    level, language, split = path.stem.split("_")
    cell = Cell(
        source="llm_watermarked",
        method=method,
        model_id=model,
        level=level,
        language=language,
        split=split,
    )
    marked = ArtifactStore(root).path_of(execution_ref(cell, cfg_hash))
    if not marked.is_file():
        raise FileNotFoundError(f"marked execution not found: {marked}")
    df = pd.read_parquet(marked, columns=["sample_id", "status"])
    return set(df.loc[df["status"] == "PASSED", "sample_id"])


if __name__ == "__main__":
    raise SystemExit(main())
