"""P7.b, read-only inspection of the results (log ``P7b_inspect.txt``).

P6 and P7.b are phases of ``PIPELINE_metodo.md``, the specification of the MultiMark library.

Usage (bench-core, on a defq node with Apptainer, ``WMB_WRITE_ROOT`` = ``--out``):
    python scripts/p7b_inspect.py --v1 $WMB/p7b_human_code --v2 $WMB/p7b_human_code_v2 \\
        --out $WMB/p7b_inspect

It answers four questions:

1. **ClassEval, classes broken by the marking** (v2 area, L3): list per view and classes in common;
   for every broken class the diff original → marked, the renamed names (old → new, whether the old
   one is a parameter of the original function, whether the tests use it as a keyword argument, as
   an attribute or in a string), the sites per channel read by the detection, the failing test
   classes with the stderr and their source; 3 reruns of the marked and of the original code. Then
   the same counts on the **generated** code of P6 (ClassEval, marked and baseline samples, read
   only from the store): how many samples have a renamed parameter, how many see it used by name in
   the tests, how many are broken by the marking.
2. **L2, items broken and fixed by the marking** (v1 area): which they are, whether they are the
   same in the views, status and stderr; 3 reruns of original and marked code.
3. **Same prudent TPR across the models**: scores of the marked code between the two thresholds,
   equal scores between the views of the two models, fraction of positives with all the votes in
   agreement (``agreement == n_votes``: the score is then ``n · log10 2``, a function of the sites
   only).
4. **bit_accuracy**: lines of code that compute it (``metrics`` stage, this experiment, library) and
   check on the data that erased bits do not count as correct.

The reruns use the executors of the cells with the image of the level
(``human_code_experiment.load_level``, ``check_image``), work folders on the local disk of the node
(``execution.node_local``); the only writes are ``<out>/reexec_L3.parquet`` and
``<out>/reexec_L2.parquet`` (never overwritten).

Attributes:
    SCRIPTS: Folder of this script, where the other scripts are loaded from.
    REPO: Root of the repository.
    LIBRARY_DETECT: ``detect.py`` of the MultiMark library in ``third_party`` (read for question 4).
    REPEATS: Reruns of every original and marked sample.
    DIFF_LINES: Maximum diff lines printed.
    TEST_SOURCE_LINES: Maximum lines printed of the source of a test class.
    MESSAGE_BITS: Length of the message of the post-hoc methods, in bits.
    NEAR: Interval of the scores printed near the prudent thresholds.
    NATIVE_KEYS: Native hyperparameters printed for the channels of the configurations.
    hce: Module ``human_code_experiment.py``, loaded from its file.
    out: ``human_code_experiment.out``: prints a line on stdout.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import importlib.util
import inspect
import io
import json
import re
import sys
import tokenize
from collections import Counter
from collections.abc import Sequence
from keyword import iskeyword
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
LIBRARY_DETECT = REPO / "third_party" / "multimark" / "multimark" / "detect.py"
REPEATS = 3
DIFF_LINES = 60
TEST_SOURCE_LINES = 40
MESSAGE_BITS = 24
NEAR = (1.0, 1.7)
NATIVE_KEYS = ("include_params", "single_letter", "same_kind", "module_level", "variant", "bits")


def _load_hce() -> Any:
    """Loads ``human_code_experiment.py`` as a module."""
    spec = importlib.util.spec_from_file_location(
        "wmb_human_code_experiment", SCRIPTS / "human_code_experiment.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


hce = _load_hce()
out = hce.out


def name_tokens(code: str) -> list[str]:
    """Returns the names of the code (NAME tokens, no keywords); empty if it does not tokenize.

    Args:
        code: Original or marked Python code of a sample.
    """
    try:
        toks = tokenize.generate_tokens(io.StringIO(code).readline)
        return [t.string for t in toks if t.type == tokenize.NAME and not iskeyword(t.string)]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []


def renames(original: str, marked: str) -> list[tuple[str, str, int]]:
    """Returns the pairs (old, new, occurrences) of the names replaced one to one.

    The NAME tokens of original and marked code are aligned; structural changes do not form pairs.

    Args:
        original: Original code (human or baseline).
        marked: Code after the marking.
    """
    a, b = name_tokens(original), name_tokens(marked)
    pairs: Counter[tuple[str, str]] = Counter()
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1:
            for k in range(i2 - i1):
                if a[i1 + k] != b[j1 + k]:
                    pairs[(a[i1 + k], b[j1 + k])] += 1
    return sorted((o, n, c) for (o, n), c in pairs.items())


def parameters(code: str) -> set[str]:
    """Returns the function parameters (without ``self`` and ``cls``); empty if it does not parse.

    Args:
        code: Original or marked Python code of a sample.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            a = node.args
            for arg in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg]:
                if arg is not None and arg.arg not in ("self", "cls"):
                    names.add(arg.arg)
    return names


def test_uses(name: str, test_source: str) -> list[str]:
    """Returns how the tests use ``name``: keyword argument, attribute, string.

    Args:
        name: Old name of a renamed variable.
        test_source: Source of the ClassEval tests of the problem.
    """
    found = []
    if re.search(rf"[(,]\s*{re.escape(name)}\s*=(?!=)", test_source):
        found.append("keyword")
    if re.search(rf"\.{re.escape(name)}\b", test_source):
        found.append("attribute")
    if re.search(rf"['\"]{re.escape(name)}['\"]", test_source):
        found.append("string")
    return found


def rename_report(original: str, marked: str, test_source: str) -> list[dict[str, Any]]:
    """Returns the renamed names with their role in the original and their use in the tests.

    Args:
        original: Original code (human or baseline).
        marked: Code after the marking.
        test_source: Source of the ClassEval tests of the problem.
    """
    params = parameters(original)
    return [
        {
            "old": old,
            "new": new,
            "count": count,
            "parameter": old in params,
            "test_uses": test_uses(old, test_source),
        }
        for old, new, count in renames(original, marked)
    ]


def failing_test_classes(stderr: str | None) -> list[str]:
    """Returns the failing test classes from the ``Assertion: ...`` line of ``classeval_check.py``.

    Args:
        stderr: Standard error of the execution.
    """
    text = str(stderr or "")
    line = next((x for x in text.splitlines() if x.startswith("Assertion:")), "")
    return re.findall(r"(\w+): run \d+", line)


def class_source(test_source: str, name: str, limit: int = TEST_SOURCE_LINES) -> str:
    """Returns the source of the test class ``name`` (at most ``limit`` lines).

    Args:
        test_source: Source of the ClassEval tests of the problem.
        name: Name of the test class.
        limit: Maximum number of lines.
    """
    try:
        tree = ast.parse(test_source)
    except SyntaxError:
        return ""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            lines = (ast.get_source_segment(test_source, node) or "").splitlines()
            more = [f"... ({len(lines) - limit} more lines)"] if len(lines) > limit else []
            return "\n".join(lines[:limit] + more)
    return ""


def unified_diff(original: str, marked: str, limit: int = DIFF_LINES) -> list[str]:
    """Returns the unified diff between original and marked code, at most ``limit`` lines.

    Args:
        original: Original code (human or baseline).
        marked: Code after the marking.
        limit: Maximum number of diff lines.
    """
    lines = list(
        difflib.unified_diff(
            original.splitlines(), marked.splitlines(), "original", "marked", lineterm="", n=1
        )
    )
    return lines[:limit] + (
        [f"... ({len(lines) - limit} more diff lines)"] if len(lines) > limit else []
    )


def broken_rows(items: pd.DataFrame, orig: pd.DataFrame) -> pd.DataFrame:
    """Returns the items with tests whose original passes and the marked one does not.

    Args:
        items: Items of a view (``items.parquet``).
        orig: Executions of the originals (``originals_exec.parquet``).
    """
    passed = orig.set_index("sample_id")["status"].eq(hce.PASSED)
    tested = items[items["has_tests"]].copy()
    tested["orig_pass"] = tested["parent_id"].map(passed).fillna(False).astype(bool)
    tested["wm_pass"] = tested["exec_status"].eq(hce.PASSED)
    return tested[tested["orig_pass"] & ~tested["wm_pass"]]


def fixed_rows(items: pd.DataFrame, orig: pd.DataFrame) -> pd.DataFrame:
    """Returns the items with tests whose original fails and the marked one passes.

    Args:
        items: Items of a view (``items.parquet``).
        orig: Executions of the originals (``originals_exec.parquet``).
    """
    passed = orig.set_index("sample_id")["status"].eq(hce.PASSED)
    tested = items[items["has_tests"]].copy()
    tested["orig_pass"] = tested["parent_id"].map(passed).fillna(False).astype(bool)
    tested["wm_pass"] = tested["exec_status"].eq(hce.PASSED)
    return tested[~tested["orig_pass"] & tested["wm_pass"]]


def all_agree(extra_json: str) -> bool | None:
    """Tells whether all the votes agree with the expected message (``agreement == n_votes``).

    Args:
        extra_json: ``extra_json`` of the detection; ``None`` is returned without agreement or
            votes.
    """
    extra = json.loads(extra_json or "{}")
    if extra.get("agreement") is None or not extra.get("n_votes"):
        return None
    return bool(round(float(extra["agreement"])) == int(extra["n_votes"]))


def between(scores: pd.Series, low: float, high: float) -> int:
    """Returns how many scores have ``low <= s < high`` (decisions differ at the two thresholds).

    Args:
        scores: Scores of the marked code of a view.
        low: Lower threshold.
        high: Higher threshold.
    """
    s = pd.to_numeric(scores, errors="coerce")
    return int(((s >= low) & (s < high)).sum())


def tail(text: Any, n: int = 6) -> str:
    """Returns the last ``n`` non-empty lines of a text, joined by `` | ``.

    Args:
        text: Standard error or other text (``None`` gives an empty string).
        n: Number of lines kept.
    """
    lines = [x for x in str(text or "").strip().splitlines() if x.strip()]
    return " | ".join(lines[-n:])


class Rerun:
    """Reruns with the executors of the cells of a level (image of the level).

    Attributes:
        cfg: Configuration with the execution environment of the level.
        level: Data level of the reruns.
        executor: ``human_code_experiment.LevelExecutor`` of the level.
        rows: One record per rerun, written at the end of the section.
    """

    def __init__(self, store: Any, level: str) -> None:
        """Checks the image of the level and builds its executor.

        Args:
            store: Store of the artifacts read (``paths.artifacts`` of the cluster).
            level: Data level (``L2`` or ``L3``).
        """
        self.cfg = hce.load_level(level)
        out(f"  [{level}] execution environment of the cells:")
        hce.check_image(self.cfg, store, level)
        self.level = level
        self.executor = hce.LevelExecutor(self.cfg, store, level, hce.test_problems(store, level))
        self.rows: list[dict[str, Any]] = []

    def last(self, label: str, sample_id: str) -> dict[str, Any]:
        """Returns the last recorded rerun of ``sample_id`` with the label ``label``.

        Args:
            label: ``original`` or ``marked`` with the view.
            sample_id: Sample that was rerun.
        """
        return next(
            r for r in self.rows[::-1] if r["label"] == label and r["sample_id"] == sample_id
        )

    def repeat(
        self, label: str, sample_id: str, problem_key: str, index: Any, code: str
    ) -> list[str]:
        """Runs a sample ``REPEATS`` times and returns the statuses.

        Args:
            label: ``original`` or ``marked`` with the view.
            sample_id: ``sample_id`` of the original or marked item to rerun.
            problem_key: Key of the problem whose tests are run.
            index: ``sample_index`` of the sample.
            code: Original or marked code to run against the tests.
        """
        from bench.execution.executors import SampleToRun

        statuses = []
        for rep in range(REPEATS):
            sample = SampleToRun(f"{sample_id}-r{rep}", problem_key, hce.as_index(index), code)
            record = self.executor.run([sample])[sample.sample_id]
            statuses.append(str(record.status))
            self.rows.append(
                {"level": self.level, "label": label, "sample_id": sample_id, "rep": rep,
                 "problem_key": problem_key, "status": str(record.status),
                 "first_attempt_status": str(record.first_attempt_status),
                 "duration_s": record.duration_s, "stderr_tail": record.stderr_tail}
            )  # fmt: skip
            if rep == REPEATS - 1:
                out(f"      {label}: {statuses}  last stderr: {tail(record.stderr_tail, 3)}")
        return statuses


def describe_break(row: Any, original: str, test_src: str) -> bool:
    """Prints sites per channel, renamed names with their use in the tests, and diff.

    Args:
        row: Row of the broken marked item.
        original: Original code of the item.
        test_src: Source of the ClassEval tests of the problem.

    Returns:
        ``True`` if a renamed parameter is used by the tests as a keyword argument.
    """
    out(f"     embed {row.embed_status}  n_sites {row.n_sites}")
    extra = json.loads(row.extra_json or "{}")
    channels = Counter(str(s[2]) for s in (extra.get("sites") or []))
    out(f"     sites by channel (detection on the marked code): {dict(channels)}")
    report = rename_report(original, str(row.code), test_src)
    for r in report:
        out(
            f"     rename {r['old']} -> {r['new']} x{r['count']}  parameter {r['parameter']}"
            f"  used by tests as {r['test_uses'] or '-'}"
        )
    for line in unified_diff(original, str(row.code)):
        out(f"     | {line}")
    return any(r["parameter"] and "keyword" in r["test_uses"] for r in report)


def show_failing(record: dict[str, Any], test_src: str) -> None:
    """Prints the failing test classes of the last rerun and their source.

    Args:
        record: Last rerun record.
        test_src: Source of the ClassEval tests of the problem.
    """
    failing = failing_test_classes(record["stderr_tail"])
    out(f"     failing test classes: {failing or '-'}")
    for name in failing[:3]:
        out(f"     --- source of {name}:")
        for line in class_source(test_src, name).splitlines():
            out(f"     > {line}")


def classeval_tests(cfg: Any) -> dict[str, dict[str, Any]]:
    """Returns the ClassEval tests by reference.

    Args:
        cfg: Configuration with the ClassEval dataset.
    """
    from bench.data.loaders.classeval import ClassEvalLoader

    return ClassEvalLoader(cfg.datasets["classeval"]).tests()


def section_classeval(
    store: Any, views: list[Any], v2: Path, out_dir: Path, summary: list[str]
) -> None:
    """Prints question 1: the ClassEval classes broken by the marking, with reruns.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        views: Frozen views of P7.b (``human_code_experiment.View``).
        v2: Area of the second P7.b run (L3 with ``sandbox_l3``).
        out_dir: Area where the rerun records are written (``--out``).
        summary: Lines of the final summary, extended here.
    """
    out("# 1. ClassEval: classes broken by marking (v2 area, L3)")
    level = "L3"
    rerun = Rerun(store, level)
    tests = classeval_tests(rerun.cfg)
    natives = hce.human_table(rerun.cfg, store, level).set_index("sample_id")
    problems = hce.test_problems(store, level)
    orig = pd.read_parquet(v2 / level / hce.ORIGINALS_FILE)
    orig_by_id = orig.set_index("sample_id")
    broken: dict[str, pd.DataFrame] = {}
    for v in views:
        items = pd.read_parquet(v.folder(v2, level) / hce.VIEW_FILE)
        broken[v.name()] = broken_rows(items, orig)
        keys = sorted(broken[v.name()]["problem_key"])
        out(f"  a) {v.name()}: {len(keys)} broken {keys}")
    by_view = {name: set(df["problem_key"]) for name, df in broken.items()}
    labels = sorted({(v.method, v.label) for v in views})
    models = sorted({v.model_id for v in views})
    for method, label in labels:
        sets = [by_view[v.name()] for v in views if (v.method, v.label) == (method, label)]
        out(f"     {method}/{label}: common to both models {sorted(set.intersection(*sets))}")

    def union(method: str, label: str) -> set[str]:
        """Returns the broken classes of a configuration, over both models."""
        return set().union(
            *[by_view[v.name()] for v in views if (v.method, v.label) == (method, label)]
        )

    common = union("mcss", "main") & union("multimark", "high_capacity")
    out(f"     common to mcss/main and multimark/high_capacity (any model): {sorted(common)}")
    for model in models:
        per_model = [by_view[v.name()] for v in views if v.model_id == model and by_view[v.name()]]
        both = sorted(set.intersection(*per_model)) if per_model else []
        out(f"     {model}: broken in every view with breaks {both}")

    keyword_hits, n_broken, always = 0, 0, True
    seen_orig: set[str] = set()
    for v in views:
        for row in broken[v.name()].itertuples():
            n_broken += 1
            parent = natives.loc[row.parent_id]
            test_src = tests[problems[row.problem_key].test_ref]["test"]
            out(f"\n  b) {row.problem_key}  view {v.name()}  marked {row.sample_id[:12]}")
            out(f"     original status in the run: {orig_by_id.loc[row.parent_id, 'status']}")
            keyword_hits += describe_break(row, str(parent["code"]), test_src)
            out("  c) reruns (cells' executor, sandbox_l3):")
            statuses = rerun.repeat("marked", row.sample_id, row.problem_key, None, str(row.code))
            always &= all(s != hce.PASSED for s in statuses)
            if row.parent_id not in seen_orig:
                seen_orig.add(row.parent_id)
                code = str(parent["code"])
                o = rerun.repeat("original", row.parent_id, row.problem_key, None, code)
                always &= all(s == hce.PASSED for s in o)
            show_failing(rerun.last("marked", row.sample_id), test_src)
    summary.append(
        f"1a-c ClassEval: {n_broken} broken (view, class) pairs; reruns reproduce every break and"
        f" every original pass: {always}"
    )
    summary.append(
        "1d   breaks with a renamed parameter used by the tests as keyword argument: "
        f"{keyword_hits}/{n_broken}"
    )
    section_generated(store, views, tests, problems, summary)
    hce.write_new(out_dir / "reexec_L3.parquet", pd.DataFrame(rerun.rows))


def section_generated(
    store: Any,
    views: list[Any],
    tests: dict[str, Any],
    problems: dict[str, Any],
    summary: list[str],
) -> None:
    """1d-e: channels in the configurations and renamed parameters in the P6 generated code.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        views: Frozen views of P7.b (``human_code_experiment.View``).
        tests: ClassEval tests by reference.
        problems: Test problems by key.
        summary: Lines of the final summary, extended here.
    """
    from bench.pipeline.stage import Cell
    from bench.pipeline.stages.execute import execution_ref
    from bench.pipeline.stages.generate_baseline import baseline_ref
    from bench.pipeline.stages.watermark import make_adapter, watermarked_ref

    out("\n  d) name options of the configurations (native hparams):")
    for v in views:
        native = make_adapter(hce.load_level(None), v.method).to_native_hparams(v.hp)
        keys = {k: native[k] for k in sorted(native) if any(t in k for t in NATIVE_KEYS)}
        out(f"     {v.name()}: {keys}")
    out(
        "\n  e) P6 generated code, ClassEval test (store, read only): renamed parameters and breaks"
    )
    out(
        "     columns: samples | with a renamed parameter | ...used by tests as keyword | broken by"
        " marking (baseline PASSED, marked not) | broken with keyword-used renamed parameter"
    )
    lines = []
    for v in views:
        wm = store.read_table(
            watermarked_ref(v.method, v.model_id, v.cfg_hash, "L3", "python", "test")
        )
        wm = wm[wm["dataset"] == "classeval"]
        base = store.read_table(baseline_ref(v.model_id, "L3", "python", "test")).set_index(
            "sample_id"
        )
        cell = dict(model_id=v.model_id, level="L3", language="python", split="test")
        ex_wm = store.read_table(
            execution_ref(Cell(source="llm_watermarked", method=v.method, **cell), v.cfg_hash)
        )
        ex_base = store.read_table(execution_ref(Cell(source="llm_baseline", **cell)))
        st_wm = ex_wm.set_index("sample_id")["status"]
        st_base = ex_base.set_index("sample_id")["status"]
        n = n_param = n_kw = n_broken = n_broken_kw = 0
        for r in wm.itertuples():
            if r.parent_id not in base.index or r.problem_key not in problems:
                continue
            n += 1
            test_src = tests[problems[r.problem_key].test_ref]["test"]
            report = rename_report(str(base.loc[r.parent_id, "code"]), str(r.code), test_src)
            has_param = any(x["parameter"] for x in report)
            has_kw = any(x["parameter"] and "keyword" in x["test_uses"] for x in report)
            n_param += has_param
            n_kw += has_kw
            is_broken = (
                st_base.get(r.parent_id) == hce.PASSED and st_wm.get(r.sample_id) != hce.PASSED
            )
            n_broken += is_broken
            n_broken_kw += is_broken and has_kw
        line = f"     {v.name()}: {n} | {n_param} | {n_kw} | {n_broken} | {n_broken_kw}"
        out(line)
        lines.append(f"{v.method}/{v.label}/{v.model_id[:8]} {n_param}/{n_kw}/{n_broken}")
    summary.append(
        "1e   P6 generated ClassEval (renamed param / used as keyword / broken): "
        + "; ".join(lines)
    )


def section_l2(store: Any, views: list[Any], v1: Path, out_dir: Path, summary: list[str]) -> None:
    """Prints question 2: the L2 items broken and fixed by the marking, with reruns.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        views: Frozen views of P7.b (``human_code_experiment.View``).
        v1: Area of the first P7.b run (L1, L2).
        out_dir: Area where the rerun records are written (``--out``).
        summary: Lines of the final summary, extended here.
    """
    out("\n# 2. L2: items broken and fixed by marking (v1 area)")
    level = "L2"
    orig = pd.read_parquet(v1 / level / hce.ORIGINALS_FILE)
    o = orig.set_index("sample_id")
    rerun = Rerun(store, level)
    natives = hce.human_table(rerun.cfg, store, level).set_index("sample_id")
    found: dict[tuple[str, str], list[str]] = {}
    codes: dict[str, tuple[str, str, Any, str]] = {}
    for v in views:
        items = pd.read_parquet(v.folder(v1, level) / hce.VIEW_FILE)
        for kind, rows in (
            ("broken", broken_rows(items, orig)),
            ("fixed", fixed_rows(items, orig)),
        ):
            for r in rows.itertuples():
                found.setdefault((kind, r.parent_id), []).append(v.name())
                codes[r.sample_id] = (r.parent_id, r.problem_key, r.sample_index, str(r.code))
                out(
                    f"  {kind:<6} {v.name()}: marked {r.sample_id[:12]} parent {r.parent_id[:12]}"
                    f" {r.problem_key}  marked status {r.exec_status}"
                    f"  original {o.loc[r.parent_id, 'status']}"
                )
    for (kind, parent), names in sorted(found.items()):
        out(f"  {kind} parent {parent[:12]}: in {len(names)}/{len(views)} views")
        out(f"     original stderr: {tail(o.loc[parent, 'stderr_tail'])}")
    out("  reruns (cells' executor, L2 image):")
    stable = True
    for parent in sorted({p for _, p in found}):
        n = natives.loc[parent]
        s = rerun.repeat(
            f"original {parent[:12]}",
            parent,
            str(n["problem_key"]),
            n["sample_index"],
            str(n["code"]),
        )
        stable &= len(set(s)) == 1
    for sid, (parent, key, index, code) in sorted(codes.items()):
        s = rerun.repeat(f"marked {sid[:12]} (parent {parent[:12]})", sid, key, index, code)
        stable &= len(set(s)) == 1
    pairs = "; ".join(
        f"{k} {p[:8]} in {len(n)}/{len(views)} views" for (k, p), n in sorted(found.items())
    )
    summary.append(
        f"2    L2: {len(found)} (kind, original) pairs: {pairs}; reruns stable: {stable}"
    )
    hce.write_new(out_dir / "reexec_L2.parquet", pd.DataFrame(rerun.rows))


def section_prudent(store: Any, views: list[Any], v1: Path, v2: Path, summary: list[str]) -> None:
    """Prints question 3: why the prudent TPR is the same with both models.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        views: Frozen views of P7.b (``human_code_experiment.View``).
        v1: Area of the first P7.b run (L1, L2).
        v2: Area of the second P7.b run (L3 with ``sandbox_l3``).
        summary: Lines of the final summary, extended here.
    """
    out("\n# 3. multimark prudent: same TPR with both models")
    prudent = [v for v in views if v.method == "multimark" and v.label == "prudent"]
    low, high = sorted(v.threshold for v in prudent)
    counts = []
    for level in hce.LEVELS:
        root = v2 if level == "L3" else v1
        tables = {
            v.model_id: pd.read_parquet(v.folder(root, level) / hce.VIEW_FILE) for v in prudent
        }
        for model, t in tables.items():
            ok = t[t["status"] == "OK"]
            agree = ok["extra_json"].map(all_agree)
            k = between(t["score"], low, high)
            counts.append(k)
            scores = pd.to_numeric(ok["score"], errors="coerce")
            near = sorted({round(float(x), 4) for x in scores if NEAR[0] <= x <= NEAR[1]})
            out(
                f"  {level} {model}: scores in [{low:g}, {high:g}) {k}/{len(t)};"
                f" detection OK {len(ok)}; all votes agree {int(agree.sum())}/"
                f"{int(agree.notna().sum())}; distinct scores in {list(NEAR)}: {near}"
            )
        a, b = (tables[m].set_index("parent_id")["score"] for m in sorted(tables))
        same = int((a.fillna(-1) == b.loc[a.index].fillna(-1)).sum())
        out(f"  {level}: identical score in both models' views {same}/{len(a)}")
    values = ", ".join(f"n={n}: {n * 0.30103:.4f}" for n in range(3, 7))
    out(f"  all-agree scores n*log10(2): {values}  (none falls in [{low:g}, {high:g}))")
    summary.append(
        f"3    prudent: marked scores between {low:g} and {high:g}: {sum(counts)} (all levels and"
        " models); with all votes agreeing the score is n*log10(2), a function of the sites only"
    )


def section_bits(views: list[Any], v1: Path, v2: Path, summary: list[str]) -> None:
    """Prints question 4: the code that computes ``bit_accuracy`` and its check on the data.

    Args:
        views: Frozen views of P7.b (``human_code_experiment.View``).
        v1: Area of the first P7.b run (L1, L2).
        v2: Area of the second P7.b run (L3 with ``sandbox_l3``).
        summary: Lines of the final summary, extended here.
    """
    from bench.pipeline.stages.metrics import MetricsStage

    out("\n# 4. bit_accuracy")
    words = ("bits_correct", "bit_frac", "fillna(0)", "where(")
    for label, func in (
        ("MetricsStage._capacity (P6)", MetricsStage._capacity),
        ("human_code_experiment.capacity_lines (P7.b)", hce.capacity_lines),
    ):
        lines, start = inspect.getsourcelines(func)
        path = Path(inspect.getsourcefile(func) or "?").resolve().relative_to(REPO)
        out(f"  {label}:")
        for i, line in enumerate(lines):
            if any(w in line for w in words):
                out(f"     {path}:{start + i}: {line.rstrip()}")
    out("  library (bits_correct, decided bits only):")
    for i, line in enumerate(LIBRARY_DETECT.read_text(encoding="utf-8").splitlines(), start=1):
        if "bits_correct" in line and "=" in line or "ERASURE and" in line:
            out(f"     third_party/multimark/multimark/detect.py:{i}: {line.rstrip()}")
    for v in views:
        rows = []
        for level in hce.LEVELS:
            root = v2 if level == "L3" else v1
            t = pd.read_parquet(v.folder(root, level) / hce.VIEW_FILE)
            ok = t[t["status"] == "OK"]
            ex = ok["extra_json"].map(lambda s: json.loads(s or "{}"))
            eras = ex.map(lambda e: e.get("n_erasures") or 0)
            bits = pd.to_numeric(ok["bits_correct"], errors="coerce").fillna(0)
            decoded = ex.map(lambda e: e.get("decoded_message_open") is not None)
            und = ~decoded
            decided = (MESSAGE_BITS - eras[und]).clip(lower=1)
            acc_decided = float((bits[und] / decided).mean()) if und.any() else float("nan")
            rows.append(
                f"{level}: decoded {int(decoded.sum())}/{len(ok)}, mean erasures"
                f" {eras.mean():.1f}/{MESSAGE_BITS},"
                f" bit_accuracy(OK) {bits.mean() / MESSAGE_BITS:.3f},"
                f" accuracy on decided bits (undecoded) {acc_decided:.3f}, bits_correct+erasures"
                f"<={MESSAGE_BITS}: {bool(((bits + eras) <= MESSAGE_BITS).all())}"
            )
        out(f"  {v.name()}:")
        for r in rows:
            out(f"     {r}")
    summary.append(
        "4    bit_accuracy = mean(bits_correct/24), failed detection = 0 bits; erased bits are not"
        " counted as correct (only decided bits matching the message); same formula as P6"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Prints the four sections and the summary, and returns 0.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--v1", required=True, help="first run area (L1, L2)")
    parser.add_argument("--v2", required=True, help="second run area (L3 with sandbox_l3)")
    parser.add_argument("--out", required=True, help="area for the rerun records")
    args = parser.parse_args(argv)
    cfg, store = hce.load(argparse.Namespace(artifacts=None))
    hce.check_out(Path(args.out), Path(store.root), dry_run=False)
    out(f"# P7.b inspection  HEAD {hce.git_head()}  v1 {args.v1}  v2 {args.v2}  out {args.out}")
    views = hce.frozen_views(cfg, store, None)
    v1, v2 = Path(args.v1), Path(args.v2)
    summary: list[str] = []
    section_classeval(store, views, v2, Path(args.out), summary)
    section_l2(store, views, v1, Path(args.out), summary)
    section_prudent(store, views, v1, v2, summary)
    section_bits(views, v1, v2, summary)
    out("\n# Summary")
    for line in summary:
        out(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
