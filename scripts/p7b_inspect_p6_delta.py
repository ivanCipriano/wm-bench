"""P7.b, read-only inspection of the ΔPass@1 of P6 (log ``P7b_inspect_p6_delta.txt``).

P6 and P7.b are phases of ``PIPELINE_metodo.md``, the specification of the MultiMark library; D
numbers are rows of ``docs/deviations.md``.

Usage (bench-core, any node; no execution, no write):
    python scripts/p7b_inspect_p6_delta.py

For every frozen view (mcss main, multimark prudent and high_capacity; two models), on the P6
generated code of the test split of L3 (ClassEval only, as ``metrics``):

- paired counts sample by sample from the P6 executions in the store: broken (baseline ``PASSED``,
  marked not) and fixed (baseline not ``PASSED``, marked yes), inside and outside the classes
  excluded from Pass@1 (D41); ΔPass@1 recomputed with the formula of ``MetricsStage`` (mean per
  problem of baseline − marked, in percentage points, without the classes of D41);
- parameters **really** renamed: signatures of the functions of the original and of the marked code
  compared position by position (same order of the functions in the AST), with the kind of function
  (method, module function, nested function, lambda); the count of the log ``P7b_inspect.txt``
  (point 1e) took instead every pair of replaced names whose old name appeared as a parameter in any
  function;
- for every broken sample: diff, renamed parameters with their use in the tests, status and stderr
  of the P6 execution of the marked sample, failing test classes and their source.

Finally the same broken/fixed counts on L1 and L2 (Pass@1 on all the problems with tests).

Attributes:
    SCRIPTS: Folder of this script, where the other scripts are loaded from.
    LEVELS: Data levels of the benchmark (``L1``, ``L2``, ``L3``).
    FUNCTION_NODES: AST nodes counted as functions.
    ins: Module ``p7b_inspect.py``, loaded from its file.
    hce: Module ``human_code_experiment.py``, as loaded by ``ins``.
    out: ``human_code_experiment.out``: prints a line on stdout.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
LEVELS = ("L1", "L2", "L3")
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _load(name: str, file: str) -> Any:
    """Loads a script of the folder as a module, under the given name.

    Args:
        name: Name of the module in ``sys.modules``.
        file: File name of the script.
    """
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ins = _load("wmb_p7b_inspect", "p7b_inspect.py")
hce = ins.hce
out = hce.out


def functions(code: str) -> list[tuple[str, str, list[str]]]:
    """Returns (kind, name, parameters without self/cls) of every function and lambda, in AST order.

    The kind is ``method``, ``function`` (module level), ``nested`` or ``lambda``. Empty if the code
    does not parse.

    Args:
        code: Python code to analyse.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    found: list[tuple[str, str, list[str]]] = []

    def visit(node: ast.AST, parent: str) -> None:
        """Adds the functions under ``node`` to the result, with their kind."""
        for child in ast.iter_child_nodes(node):
            if isinstance(child, FUNCTION_NODES):
                a = child.args
                names = [
                    x.arg
                    for x in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]
                    if x is not None and x.arg not in ("self", "cls")
                ]
                if isinstance(child, ast.Lambda):
                    kind, name = "lambda", "<lambda>"
                else:
                    kind = {"class": "method", "module": "function"}.get(parent, "nested")
                    name = child.name
                found.append((kind, name, names))
                visit(child, "function")
            elif isinstance(child, ast.ClassDef):
                visit(child, "class")
            else:
                visit(child, parent)

    visit(tree, "module")
    return found


def signature_renames(original: str, marked: str) -> list[dict[str, Any]]:
    """Returns the renamed parameters.

    Functions are paired by position (if their number matches) and parameters compared by position.
    Every entry: kind and name of the original function, old name, new name.

    Args:
        original: Baseline code of P6.
        marked: Marked code of P6.
    """
    a, b = functions(original), functions(marked)
    if len(a) != len(b):
        return [{"kind": "unpaired", "function": f"{len(a)} vs {len(b)}", "old": "", "new": ""}]
    found = []
    for (kind, name, pa), (_, _, pb) in zip(a, b, strict=True):
        if len(pa) != len(pb):
            continue
        found += [
            {"kind": kind, "function": name, "old": x, "new": y}
            for x, y in zip(pa, pb, strict=True)
            if x != y
        ]
    return found


def p6_tables(store: Any, view: Any, level: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns marked and baseline samples of P6 (test, python) with their execution status.

    They are joined by ``parent_id``.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        view: Frozen view whose cell is read.
        level: Data level (``L1``, ``L2`` or ``L3``).

    Returns:
        The marked samples with their baseline, and the baseline samples.
    """
    from bench.pipeline.stage import Cell
    from bench.pipeline.stages.execute import execution_ref
    from bench.pipeline.stages.generate_baseline import baseline_ref
    from bench.pipeline.stages.watermark import watermarked_ref

    cell = dict(model_id=view.model_id, level=level, language="python", split="test")
    wm = store.read_table(
        watermarked_ref(view.method, view.model_id, view.cfg_hash, level, "python", "test")
    )
    base = store.read_table(baseline_ref(view.model_id, level, "python", "test"))
    ex_wm = store.read_table(
        execution_ref(Cell(source="llm_watermarked", method=view.method, **cell), view.cfg_hash)
    )
    ex_base = store.read_table(execution_ref(Cell(source="llm_baseline", **cell)))
    wm = wm.merge(
        ex_wm[["sample_id", "status", "stderr_tail"]].rename(
            columns={"status": "wm_status", "stderr_tail": "wm_stderr"}
        ),
        on="sample_id",
        how="inner",
    )
    base = base.merge(
        ex_base[["sample_id", "status"]].rename(columns={"status": "base_status"}),
        on="sample_id",
        how="inner",
    )
    pairs = wm.merge(
        base[["sample_id", "code", "base_status"]].rename(
            columns={"sample_id": "parent_id", "code": "base_code"}
        ),
        on="parent_id",
        how="inner",
    )
    return pairs, base


def delta_pp(pairs: pd.DataFrame, base: pd.DataFrame) -> float:
    """Returns ΔPass@1 as ``MetricsStage._pass_metrics`` computes it.

    It is the mean over the common problems of (PASSED fraction of the baseline − PASSED fraction of
    the marked samples) · 100.

    Args:
        pairs: Marked samples with their baseline (``p6_tables``).
        base: Baseline samples with their execution status.
    """
    m = pairs["wm_status"].eq(hce.PASSED).astype(float).groupby(pairs["problem_key"]).mean()
    b = base["base_status"].eq(hce.PASSED).astype(float).groupby(base["problem_key"]).mean()
    common = m.index.intersection(b.index)
    return float((b[common] - m[common]).mean() * 100.0) if len(common) else float("nan")


def flips(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (broken, fixed) sample by sample.

    Args:
        pairs: Marked samples with their baseline (``p6_tables``).
    """
    bp, wp = pairs["base_status"].eq(hce.PASSED), pairs["wm_status"].eq(hce.PASSED)
    return pairs[bp & ~wp], pairs[~bp & wp]


def section_l3(cfg: Any, store: Any, views: list[Any], summary: list[str]) -> None:
    """Prints section 1: flips, delta and renamed parameters on L3 (ClassEval).

    Args:
        cfg: Base configuration of the experiment.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        views: Frozen views of P7.b (``human_code_experiment.View``).
        summary: Lines of the final summary, extended here.
    """
    out("# 1. L3 (ClassEval), P6 generated code: flips, delta, renamed parameters")
    level_cfg = hce.load_level("L3")
    tests = ins.classeval_tests(level_cfg)
    problems = hce.test_problems(store, "L3")
    excluded = set(hce.pass1_excluded(cfg, "L3"))
    out(f"  Pass@1 exclusions (D41): {sorted(excluded)}")
    for v in views:
        pairs, base = p6_tables(store, v, "L3")
        pairs = pairs[(pairs["dataset"] == "classeval") & pairs["problem_key"].isin(problems)]
        base = base[(base["dataset"] == "classeval") & base["problem_key"].isin(problems)]
        inside = pairs[~pairs["problem_key"].isin(excluded)]
        broken, fixed = flips(pairs)
        b_in, f_in = flips(inside)
        delta = delta_pp(inside, base[~base["problem_key"].isin(excluded)])
        kinds: Counter[str] = Counter()
        n_renamed = n_kw = 0
        for r in pairs.itertuples():
            test_src = tests[problems[r.problem_key].test_ref]["test"]
            ren = signature_renames(str(r.base_code), str(r.code))
            kinds.update({x["kind"] for x in ren})
            n_renamed += bool(ren)
            n_kw += any("keyword" in ins.test_uses(x["old"], test_src) for x in ren if x["old"])
        out(
            f"\n  {v.name()}: samples {len(pairs)} (Pass@1 set {len(inside)});"
            f" broken {len(broken)} (in Pass@1 set {len(b_in)}), fixed {len(fixed)}"
            f" (in Pass@1 set {len(f_in)}); recomputed delta_pass_at_1_pp {delta:.4f}"
        )
        out(
            f"     samples with a renamed parameter (signatures) {n_renamed}; by function kind"
            f" {dict(kinds)}; with the old name used by the tests as keyword {n_kw}"
        )
        for r in broken.itertuples():
            describe(r, tests[problems[r.problem_key].test_ref]["test"], excluded)
        summary.append(
            f"{v.method}/{v.label}/{v.model_id[:8]}: broken {len(b_in)} fixed {len(f_in)}"
            f" delta {delta:.4f}; renamed params {n_renamed} {dict(kinds)}"
        )


def describe(r: Any, test_src: str, excluded: set[str]) -> None:
    """Prints a broken sample: renamed parameters, embedding, stderr, failing test classes and diff.

    Args:
        r: Row of the broken sample.
        test_src: Source of the ClassEval tests of the problem.
        excluded: Problems excluded from Pass@1 (D41).
    """
    out(f"\n     broken {r.problem_key} marked {r.sample_id[:12]} parent {r.parent_id[:12]}"
        f"  in D41 {r.problem_key in excluded}  P6 marked status {r.wm_status}")  # fmt: skip
    for x in signature_renames(str(r.base_code), str(r.code)):
        uses = ins.test_uses(x["old"], test_src) if x["old"] else []
        out(f"     param {x['kind']} {x['function']}: {x['old']} -> {x['new']}"
            f"  used by tests as {uses or '-'}")  # fmt: skip
    for k in ("extra", "extra_json", "embed_extra"):
        if hasattr(r, k) and getattr(r, k) is not None:
            extra = getattr(r, k)
            extra = json.loads(extra) if isinstance(extra, str) else dict(extra)
            keys = {a: extra[a] for a in extra if "site" in a or "renamed" in a or "reason" in a}
            out(f"     embed {k}: {keys}")
    out(f"     P6 stderr: {ins.tail(r.wm_stderr, 8)}")
    failing = ins.failing_test_classes(r.wm_stderr)
    out(f"     failing test classes: {failing or '-'}")
    for line in ins.unified_diff(str(r.base_code), str(r.code)):
        out(f"     | {line}")
    for name in failing[:2]:
        out(f"     --- source of {name}:")
        for line in ins.class_source(test_src, name).splitlines():
            out(f"     > {line}")


def section_l12(cfg: Any, store: Any, views: list[Any], summary: list[str]) -> None:
    """Prints section 2: flips and delta on L1 and L2.

    Args:
        cfg: Base configuration of the experiment.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        views: Frozen views of P7.b (``human_code_experiment.View``).
        summary: Lines of the final summary, extended here.
    """
    out("\n# 2. L1 and L2, P6 generated code: flips and delta")
    for level in ("L1", "L2"):
        excluded = set(hce.pass1_excluded(cfg, level))
        for v in views:
            pairs, base = p6_tables(store, v, level)
            tested = set(base.loc[base["base_status"].notna(), "problem_key"])
            pairs = pairs[pairs["problem_key"].isin(tested - excluded)]
            base = base[base["problem_key"].isin(tested - excluded)]
            broken, fixed = flips(pairs)
            delta = delta_pp(pairs, base)
            out(f"  {level} {v.name()}: samples {len(pairs)} broken {len(broken)} fixed"
                f" {len(fixed)} recomputed delta_pass_at_1_pp {delta:.4f}")  # fmt: skip
            summary.append(f"{level} {v.method}/{v.label}/{v.model_id[:8]}: broken {len(broken)}"
                           f" fixed {len(fixed)}")  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    """Prints the inspection and returns 0.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    argparse.ArgumentParser(description=__doc__.split("\n\n")[0]).parse_args(argv)
    cfg, store = hce.load(argparse.Namespace(artifacts=None))
    out(f"# P7.b inspection of P6 delta  HEAD {hce.git_head()}  (read only)")
    views = hce.frozen_views(cfg, store, None)
    summary: list[str] = []
    section_l3(cfg, store, views, summary)
    section_l12(cfg, store, views, summary)
    out("\n# Summary")
    for line in summary:
        out(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
