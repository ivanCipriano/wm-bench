"""Do the T1 attacks preserve the semantics? Check on the canonical solutions of L1.

SPEC §12, §21.3; decisions of the user of 16 October 2026, ADR-012.

Usage (on a defq node with Apptainer; see scripts/check_attacks_canonical.sh):
    python scripts/check_attacks_canonical.py [--languages python,java,cpp,javascript]
                                              [--attacks T1.1,T1.2,T1.3,T1.4,T1.5]

For every language and T1 configuration it applies the attack to the canonical solutions of L1
(development and test, the same program that the executor runs for the canonical solutions) and runs
them with the L1 executors. It reports: canonical solutions that pass without the attack (from the
execution of the canonical solutions of milestone M4), that pass after the attack, statuses of the
attack, changed fraction, mean 1 − CodeBLEU; for every **broken** canonical solution (passes without
the attack, fails after it) the problem, the outcome and an excerpt of the diff. For T1.2 on Java
every broken canonical solution is attacked again **one recipe at a time** of CommonStaticAnalysis
(docs/attacks/t1_2_java_recipes.txt) to find the one that breaks it: recipes are not removed without
the user's decision.

The seed of every canonical solution is that of SPEC §18 with the ``sample_id`` of the canonical
solution.

T2.1 (decisions of the user of 26 October 2026): ``--attacks T2.1 --params b=all`` on the canonical
solutions; with ``--baseline-dev`` the attack is applied instead to the samples of the **L1 dev
baseline** of both models and it reports, per language and model, the fraction of the samples that
passed before and still pass (expected: at least 99%). For every sample (or canonical solution)
broken by T2.1 **one rule type at a time** among those applied is re-applied, to find the one that
breaks it: rules are not removed without the user's decision.

T4.1 and T4.2 (decisions of the user of 28 October 2026): ``--languages python,javascript --attacks
T4.1,T4.2``. Besides the summary it prints the default options of the pinned versions
(python-minifier and terser, for the ADR) and, for every configuration, the canonical solutions
where the name of the entry function no longer appears in the attacked code and (Python) those where
the parameters of the entry function changed name. Breakages are closed with a restriction, as for
T2.1.

Attributes:
    LEVEL: Data level of the canonical solutions.
    RECIPES_FILE: List of the CommonStaticAnalysis recipes for T1.2 on Java.
    MIN_PRESERVED: Fraction of the L1 dev baseline that must still pass after T2.1 (expected by the
        user).
"""

from __future__ import annotations

import argparse
import ast
import difflib
import inspect
import json
import re
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

from bench.attacks.base import AttackContext, AttackPools, grid_attacks, sample_rng
from bench.attacks.t1.common import statement_sites
from bench.attacks.t1.local_edits import LOG_LANGUAGES, _excluded_site, log_sites
from bench.attacks.t4.minify import node_builtins, npm_packages
from bench.attacks.tools import ToolRunner
from bench.config.builder import load_experiment, repo_root
from bench.data.attack_pools import AttackPool
from bench.domain.enums import AttackStatus, Language, Source
from bench.domain.ids import sample_id
from bench.domain.models import Problem
from bench.execution import sandbox as sandbox_mod
from bench.execution.executors import SampleToRun
from bench.lang.parsers import default_parsers
from bench.pipeline.stage import Cell
from bench.pipeline.stages.attack import codebleu_distance
from bench.pipeline.stages.attack_pools import attack_pool_ref
from bench.pipeline.stages.execute import ExecuteStage, execution_ref, max_workers
from bench.pipeline.stages.function_pools import function_pool_ref
from bench.pipeline.stages.generate_baseline import baseline_ref, problems_ref
from bench.store.artifact_store import ArtifactStore

LEVEL = "L1"
RECIPES_FILE = repo_root() / "docs" / "attacks" / "t1_2_java_recipes.txt"
MIN_PRESERVED = 0.99


def _recipes() -> list[str]:
    """Returns the active CommonStaticAnalysis recipes for Java.

    The Kotlin recipes are left out: they do not touch Java.
    """
    lines = RECIPES_FILE.read_text(encoding="utf-8").split("## Attive", 1)[1].split("##", 1)[0]
    return [r.strip() for r in lines.splitlines() if r.strip() and ".kotlin." not in r]


def _diff(a: str, b: str, limit: int = 30) -> str:
    """Returns an indented excerpt of the unified diff between two codes.

    Args:
        a: Code before the attack.
        b: Code after the attack.
        limit: Lines of the diff kept.
    """
    lines = list(difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=1))
    return "\n".join(f"      {line}" for line in lines[2 : 2 + limit])


class Checker:
    """Runs the canonical solutions of a language, with and without the attack.

    Attributes:
        cfg: Configuration of the experiment.
        store: Store of the artifacts read.
        language: Language of the canonical solutions.
        problems: L1 problems of the language, sorted by key.
        sandbox: Apptainer sandbox in which the executors run the code.
        executors: L1 executor of every dataset of the problems.
        passed_before: Keys of the problems whose canonical solution passes without the attack (M4).
        ids: ``sample_id`` of the canonical solution by problem key.
        codes: Canonical solution by problem key.
    """

    def __init__(self, cfg: Any, store: ArtifactStore, language: str) -> None:
        """Reads problems and M4 execution of the canonical solutions and prepares the executors.

        Args:
            cfg: Configuration of the experiment (``stage=execute``, cluster paths).
            store: Store of the artifacts read (``paths.artifacts`` of the cluster).
            language: Language of the canonical solutions (``python``, ``java``, ``cpp`` or
                ``javascript``).
        """
        self.cfg = cfg
        self.store = store
        self.language = language
        table = store.read_table(problems_ref(LEVEL, language))
        self.problems = sorted(
            (Problem.model_validate(r) for r in table.to_dict(orient="records")),
            key=lambda p: p.problem_key,
        )
        stage = ExecuteStage(cfg)
        cell = Cell(source="canonical", level=LEVEL, language=language)
        self.sandbox = sandbox_mod.make_sandbox(cfg.execution)
        self.executors = stage._executors(_Ctx(store), cell, self.problems, self.sandbox)
        canonical = store.read_table(execution_ref(cell))
        canonical = canonical[canonical["sample_index"] == 0]
        self.passed_before = set(canonical.loc[canonical["status"] == "PASSED", "problem_key"])
        self.ids = {
            p.problem_key: sample_id(
                source=Source.HUMAN, problem_key=p.problem_key, language=language, sample_index=0
            )
            for p in self.problems
        }
        self.codes = {p.problem_key: self.executors[p.dataset].canonical(p) for p in self.problems}

    def run(self, codes: dict[str, str]) -> dict[str, Any]:
        """Runs one code per problem and returns the ``ExecutionRecord`` by ``problem_key``.

        Args:
            codes: Code to run by problem key.
        """

        def one(problem: Problem) -> tuple[str, Any]:
            """Runs the code of one problem and returns its key with the record."""
            sample = SampleToRun(
                sample_id=self.ids[problem.problem_key],
                problem_key=problem.problem_key,
                sample_index=0,
                code=codes[problem.problem_key],
            )
            record = self.executors[problem.dataset].run_problem(problem, [sample])[0]
            return problem.problem_key, record

        todo = [p for p in self.problems if p.problem_key in codes]
        with ThreadPoolExecutor(max_workers=max_workers(self.cfg, self.language)) as pool:
            return dict(pool.map(one, todo))

    def run_samples(self, samples: list[SampleToRun]) -> dict[str, Any]:
        """Runs any samples (several per problem); returns the ``ExecutionRecord`` by ``sample_id``.

        Args:
            samples: Samples to run, with sample ID, problem key and code.
        """
        by_problem: dict[str, list[SampleToRun]] = {}
        for sample in samples:
            by_problem.setdefault(sample.problem_key, []).append(sample)
        problems = {p.problem_key: p for p in self.problems}

        def one(key: str) -> list[Any]:
            """Runs the samples of one problem."""
            problem = problems[key]
            return list(self.executors[problem.dataset].run_problem(problem, by_problem[key]))

        out: dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=max_workers(self.cfg, self.language)) as pool:
            for records in pool.map(one, sorted(by_problem)):
                out.update({r.sample_id: r for r in records})
        return out


class _Ctx:
    """Minimal context for ``ExecuteStage._executors`` (only the store is needed).

    Attributes:
        store: Store of the artifacts read.
    """

    def __init__(self, store: ArtifactStore) -> None:
        """Initializes the context with the store.

        Args:
            store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        """
        self.store = store


def grid_points(attack_id: str, wanted: dict[str, str], language: str) -> dict[str, Any]:
    """Returns the grid points with the parameters ``wanted``, by cell hash.

    All of them if ``wanted`` is empty (``b=all`` for T2.1); the hashes are those of the cells of
    ``language`` (version of the catalog of the language).

    Args:
        attack_id: ID of the attack in the catalog (for example ``T2.1``).
        wanted: Required value of some parameters, as strings.
        language: Language of the canonical solutions (``python``, ``java``, ``cpp`` or
            ``javascript``).
    """
    return {
        h: a
        for h, a in grid_attacks(attack_id, language=language).items()
        if all(str(a.params.get(k)) == v for k, v in wanted.items())
    }


def isolate_types(
    checker: Checker,
    attack: Any,
    lang: Language,
    items: list[tuple[SampleToRun, Any, AttackContext]],
) -> None:
    """Prints, for T2.1, which rule types break every broken sample on their own.

    Args:
        checker: Execution of the canonical solutions of the language.
        attack: The T2.1 attack of the point.
        lang: Language of the samples.
        items: Broken samples with the outcome of the attack and its context.
    """
    sys.stdout.write("  --- T2.1: un tipo di regola alla volta sui campioni rotti\n")
    for sample, out, ctx in items:
        culprits = []
        for type_name in out.detail.get("applied", []):
            single = attack.apply_types([sample.code], lang, [ctx], forced=[[type_name]])[0]
            if single.code == sample.code:
                continue
            probe = SampleToRun(sample.sample_id, sample.problem_key, sample.sample_index,
                                single.code)  # fmt: skip
            record = checker.run_samples([probe])[sample.sample_id]
            if str(record.status) != "PASSED":
                culprits.append(type_name)
        found = ", ".join(culprits) or "nessuno da solo (effetto combinato)"
        sys.stdout.write(f"  {sample.problem_key} {sample.sample_id[:12]}: {found}\n")


def read_pools(store: ArtifactStore, language: str) -> AttackPools:
    """Returns the pools already computed for the language; empty if the stage did not run.

    The pools are comments and names (``attack_pools``) and functions (``function_pools``, T2.5).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        language: Language of the canonical solutions (``python``, ``java``, ``cpp`` or
            ``javascript``).
    """
    pool_ref = attack_pool_ref(language)
    functions_ref = function_pool_ref(language)
    pools = AttackPools()
    if store.exists(pool_ref):
        pool = store.read_model(pool_ref, AttackPool)
        pools = AttackPools(tuple(pool.comments), tuple(pool.names))
    if store.exists(functions_ref):
        table = store.read_table(functions_ref).sort_values("function_id")
        pools = replace(pools, functions=tuple(str(c) for c in table["code"]))
    return pools


def check_language(
    cfg: Any,
    store: ArtifactStore,
    language: str,
    attack_ids: list[str],
    wanted: dict[str, str] | None = None,
) -> None:
    """Applies the chosen attacks to the canonical solutions of a language and prints the outcome.

    Args:
        cfg: Configuration of the experiment (``stage=execute``, cluster paths).
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        language: Language of the canonical solutions (``python``, ``java``, ``cpp`` or
            ``javascript``).
        attack_ids: IDs of the attacks to check.
        wanted: Required value of some parameters (all the points if ``None``).
    """
    lang = Language(language)
    checker = Checker(cfg, store, language)
    tools = ToolRunner(repo_root() / "tools", cfg.paths.tmp / "attack_canonical")
    parsers = default_parsers()
    pools = read_pools(store, language)
    n_before = len(checker.passed_before)
    sys.stdout.write(
        f"\n########## {language}: {len(checker.problems)} canoniche, {n_before} passano senza "
        "attacco (esecuzione delle canoniche della M4)\n"
    )
    if "T1.5" in attack_ids:
        report_log_sites(checker, language)
    for attack_id in attack_ids:
        for params_hash, attack in grid_points(attack_id, wanted or {}, language).items():
            if attack.needs_pools and not (pools.comments and pools.names):
                sys.stdout.write(f"{attack_id} {attack.params}: SKIPPED (run stage attack_pools)\n")
                continue
            if attack.needs_function_pool and not pools.functions:
                sys.stdout.write(
                    f"{attack_id} {attack.params}: SKIPPED (run stage function_pools)\n"
                )
                continue
            keys = [p.problem_key for p in checker.problems]
            ctxs = [
                AttackContext(
                    rng=sample_rng(cfg.global_seed, attack_id, params_hash, checker.ids[k]),
                    problem=next(p for p in checker.problems if p.problem_key == k),
                    parsers=parsers,
                    tools=tools,
                    pools=pools,
                    sample_id=checker.ids[k],
                )
                for k in keys
            ]
            outcomes = attack.apply_many([checker.codes[k] for k in keys], lang, ctxs)
            attacked = {k: o.code for k, o in zip(keys, outcomes, strict=True)}
            records = checker.run(attacked)
            statuses = Counter(str(o.status) for o in outcomes)
            changed = [k for k, o in zip(keys, outcomes, strict=True)
                       if o.status is AttackStatus.APPLIED]  # fmt: skip
            distances = [
                codebleu_distance(checker.codes[k], attacked[k], language) for k in changed
            ]
            passed = {k for k, r in records.items() if str(r.status) == "PASSED"}
            broken = sorted(checker.passed_before - passed)
            sys.stdout.write(
                f"{attack_id} {json.dumps(attack.params, sort_keys=True)}: passano "
                f"{len(passed & checker.passed_before)}/{n_before}, rotte {len(broken)}, "
                f"stati {dict(statuses)}, modificate {len(changed)}/{len(keys)}, 1-CodeBLEU "
                f"{statistics.fmean(distances) if distances else 0.0:.4f}\n"
            )
            for o in outcomes:
                if o.status is AttackStatus.TOOL_ERROR:
                    sys.stdout.write(f"    TOOL_ERROR: {str(o.detail.get('error'))[:300]}\n")
                    break
            for key in broken:
                record = records[key]
                sys.stdout.write(
                    f"  ROTTA {key}: {record.status} {str(record.stderr_tail or '')[-300:]!r}\n"
                    f"{_diff(checker.codes[key], attacked[key])}\n"
                )
            if attack.group == "T4":
                report_t4_names(checker, lang, keys, attacked)
            if attack_id == "T4.2" and lang is Language.JAVASCRIPT:
                report_t4_2_external(tools, keys, checker.codes, attacked)
            if attack_id == "T1.2" and lang is Language.JAVA and broken:
                isolate_recipes(checker, tools, broken)
            if attack_id == "T2.1" and broken:
                by_key = dict(zip(keys, zip(outcomes, ctxs, strict=True), strict=True))
                items = [
                    (SampleToRun(checker.ids[k], k, 0, checker.codes[k]), *by_key[k])
                    for k in broken
                ]
                isolate_types(checker, attack, lang, items)


def _entry_params(code: str, entry_point: str) -> list[str] | None:
    """Returns the parameter names of the entry function (Python), ``None`` if it is not found.

    Args:
        code: Python code to search for the entry function.
        entry_point: Name of the entry function.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == entry_point:
            args = node.args
            return [a.arg for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]]
    return None


def report_t4_names(
    checker: Checker, lang: Language, keys: list[str], attacked: dict[str, str]
) -> None:
    """Prints, for T4, whether the entry function keeps its name (and, in Python, its parameters).

    Args:
        checker: Execution of the canonical solutions of the language.
        lang: Language of the canonical solutions.
        keys: Keys of the attacked problems.
        attacked: Attacked code by problem key.
    """
    lost: list[str] = []
    never: list[str] = []  # name already missing in the canonical (metadata differ from code)
    renamed: list[str] = []
    for key in keys:
        problem = next(p for p in checker.problems if p.problem_key == key)
        name = problem.entry_point
        if not name:
            continue
        pattern = rf"(?<![\w$]){re.escape(name)}(?![\w$])"
        if not re.search(pattern, checker.codes[key]):
            never.append(f"{key} ({name})")
        elif not re.search(pattern, attacked[key]):
            lost.append(f"{key} ({name})")
        if lang is Language.PYTHON:
            before = _entry_params(checker.codes[key], name)
            after = _entry_params(attacked[key], name)
            if before is not None and after is not None and before != after:
                renamed.append(f"{key} {before} -> {after}")
    sys.stdout.write(f"    funzione d'ingresso assente dopo l'attacco: {len(lost)} {lost[:10]}\n")
    if never:
        sys.stdout.write(
            f"    nome dei metadati assente già nella canonica: {len(never)} {never[:10]}\n"
        )
    if lang is Language.PYTHON:
        sys.stdout.write(
            f"    parametri della funzione d'ingresso rinominati: {len(renamed)} {renamed[:10]}\n"
        )


def report_t4_defaults(languages: list[str]) -> None:
    """Prints the default options of the pinned python-minifier and terser (ADR-014 §4).

    Args:
        languages: Languages requested; only ``python`` and ``javascript`` count.
    """
    if "python" in languages:
        import python_minifier

        signature = inspect.signature(python_minifier.minify)
        sys.stdout.write(f"##### python-minifier: minify{signature}\n")
    if "javascript" in languages:
        readme = repo_root() / "tools" / "js" / "node_modules" / "terser" / "README.md"
        text = readme.read_text(encoding="utf-8") if readme.is_file() else ""
        match = re.search(r"^## Compress options$.*?(?=^## )", text, re.MULTILINE | re.DOTALL)
        section = match.group(0) if match else f"(sezione non trovata in {readme})"
        sys.stdout.write(f"##### terser: opzioni di compress (README installato)\n{section}\n")


def report_t4_2_external(
    tools: ToolRunner, keys: list[str], codes: dict[str, str], attacked: dict[str, str]
) -> None:
    """Prints, for T4.2, the canonical solutions that import npm packages.

    For the others it prints whether the output with ``--packages=external`` is identical to the one
    without (decision of the user, 28 October 2026).

    Args:
        tools: Runner of the external attack tools.
        keys: Keys of the attacked problems.
        codes: Canonical solution by problem key.
        attacked: Attacked code by problem key.
    """
    builtins = node_builtins(tools)
    npm = {k: npm_packages(codes[k], builtins) for k in keys}
    with_npm = [f"{k} {v}" for k, v in npm.items() if v]
    plain = [k for k in keys if not npm[k]]
    bundled = tools.run("esbuild-bundled", [codes[k] for k in plain])
    same = sum(1 for k, r in zip(plain, bundled, strict=True) if r.code == attacked[k])
    sys.stdout.write(
        f"    canoniche con pacchetti npm: {len(with_npm)} {with_npm}\n"
        f"    senza pacchetti npm, output identico senza --packages=external: "
        f"{same}/{len(plain)}\n"
    )


def check_baseline_dev(
    cfg: Any, store: ArtifactStore, language: str, attack_ids: list[str], wanted: dict[str, str]
) -> None:
    """Attacks the L1 dev baseline of both models and prints the samples that still pass.

    It counts the samples that passed before and still pass after the attack, per model and in total
    (decision of the user of 26 October 2026, T2.1 with ``b = all``).

    Args:
        cfg: Configuration of the experiment (``stage=execute``, cluster paths).
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        language: Language of the canonical solutions (``python``, ``java``, ``cpp`` or
            ``javascript``).
        attack_ids: IDs of the attacks to check.
        wanted: Required value of some parameters.
    """
    lang = Language(language)
    checker = Checker(cfg, store, language)
    tools = ToolRunner(repo_root() / "tools", cfg.paths.tmp / "attack_baseline_dev")
    parsers = default_parsers()
    sys.stdout.write(f"\n########## {language}: baseline di L1 dev\n")
    for attack_id in attack_ids:
        for params_hash, attack in grid_points(attack_id, wanted, language).items():
            total_before = total_still = 0
            for model_id in cfg.models:
                table = store.read_table(baseline_ref(model_id, LEVEL, language, "dev"))
                cell = Cell(source="llm_baseline", model_id=model_id, level=LEVEL,
                            language=language, split="dev")  # fmt: skip
                executed = store.read_table(execution_ref(cell, None))
                passed_before = set(executed.loc[executed["status"] == "PASSED", "sample_id"])
                problems = {p.problem_key: p for p in checker.problems}
                rows = [
                    r for r in table.sort_values(["problem_key", "sample_index"]).to_dict("records")
                    if r["problem_key"] in problems
                ]  # fmt: skip
                samples = [
                    SampleToRun(
                        r["sample_id"],
                        r["problem_key"],
                        int(r["sample_index"] or 0),
                        str(r["code"] or ""),
                    )  # fmt: skip
                    for r in rows
                ]
                ctxs = [
                    AttackContext(
                        rng=sample_rng(cfg.global_seed, attack_id, params_hash, s.sample_id),
                        problem=problems[s.problem_key],
                        parsers=parsers,
                        tools=tools,
                        sample_id=s.sample_id,
                    )  # fmt: skip
                    for s in samples
                ]
                outcomes = attack.apply_many([s.code for s in samples], lang, ctxs)
                changed = [
                    (s, o, c) for s, o, c in zip(samples, outcomes, ctxs, strict=True)
                    if o.status is AttackStatus.APPLIED and s.sample_id in passed_before
                ]  # fmt: skip
                probes = [
                    SampleToRun(s.sample_id, s.problem_key, s.sample_index, o.code)
                    for s, o, _ in changed
                ]
                records = checker.run_samples(probes) if probes else {}
                broken = [
                    (s, o, c) for s, o, c in changed if str(records[s.sample_id].status) != "PASSED"
                ]  # fmt: skip
                statuses = Counter(str(o.status) for o in outcomes)
                n_before = len(passed_before & {s.sample_id for s in samples})
                still = n_before - len(broken)
                total_before += n_before
                total_still += still
                sys.stdout.write(
                    f"{attack_id} {json.dumps(attack.params.get('b'))} {model_id}: campioni "
                    f"{len(samples)}, passavano {n_before}, passano ancora {still} "
                    f"({still / n_before if n_before else 1:.2%}), stati {dict(statuses)}\n"
                )
                for s, o, _ in broken:
                    record = records[s.sample_id]
                    sys.stdout.write(
                        f"  ROTTO {s.problem_key} #{s.sample_index}: {record.status} "
                        f"{str(record.stderr_tail or '')[-300:]!r} tipi {o.detail.get('applied')}\n"
                        f"{_diff(s.code, o.code)}\n"
                    )
                if broken and attack_id == "T2.1":
                    isolate_types(checker, attack, lang, broken)
            share = total_still / total_before if total_before else 1.0
            sys.stdout.write(
                f"TOTALE {language} {attack_id} {json.dumps(attack.params.get('b'))}: "
                f"{total_still}/{total_before} ({share:.2%}) "
                f"{'OK' if share >= MIN_PRESERVED else 'SOTTO IL 99%'}\n"
            )


def report_log_sites(checker: Checker, language: str) -> None:
    """Prints, for T1.5, the stderr log sites in the canonical solutions.

    With and without the exclusion of the recursive functions (decision of the user of 19 October
    2026).

    Args:
        checker: Execution of the canonical solutions of the language.
        language: Language of the canonical solutions (``python``, ``java``, ``cpp`` or
            ``javascript``).
    """
    lang = Language(language)
    parsers = default_parsers()
    with_rec = without_rec = recursive_codes = 0
    for code in checker.codes.values():
        sites = [s for s in statement_sites(code, lang, parsers) if not _excluded_site(s, lang)]
        everywhere = log_sites(sites, lang, exclude_recursive=False)
        kept = log_sites(sites, lang)
        with_rec += len(everywhere)
        without_rec += len(kept)
        recursive_codes += len(kept) < len(everywhere)
    lost = with_rec - without_rec
    sys.stdout.write(
        f"T1.5 punti del log su stderr: {with_rec} nel corpo delle funzioni, {without_rec} dopo "
        f"aver escluso le ricorsive (persi {lost}, in {recursive_codes} canoniche)"
        + (" [JavaScript: nessun log, D30]" if lang not in LOG_LANGUAGES else "")
        + "\n"
    )


def isolate_recipes(checker: Checker, tools: ToolRunner, broken: list[str]) -> None:
    """Prints, for T1.2 on Java, which CommonStaticAnalysis recipe breaks every broken solution.

    Args:
        checker: Execution of the canonical solutions of the language.
        tools: Runner of the external attack tools.
        broken: Keys of the broken canonical solutions.
    """
    sys.stdout.write("  --- T1.2 Java: una ricetta alla volta sulle canoniche rotte\n")
    culprits: dict[str, list[str]] = {k: [] for k in broken}
    for recipe in _recipes():
        results = tools.run(
            "openrewrite", [checker.codes[k] for k in broken], extra_args=[f"-Dwmb.recipe={recipe}"]
        )
        codes = {
            k: r.code for k, r in zip(broken, results, strict=True)
            if r.code is not None and r.code != checker.codes[k]
        }  # fmt: skip
        if not codes:
            continue
        for key, record in checker.run(codes).items():
            if str(record.status) != "PASSED":
                culprits[key].append(recipe)
    for key, recipes in culprits.items():
        found = ", ".join(recipes) or "nessuna da sola (effetto combinato)"
        sys.stdout.write(f"  {key}: {found}\n")


def main() -> int:
    """Runs the check on the canonical solutions or on the L1 dev baseline and returns 0."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--languages", default="python,java,cpp,javascript")
    parser.add_argument("--attacks", default="T1.1,T1.2,T1.3,T1.4,T1.5")
    parser.add_argument("--params", default="", help="filtro sui parametri: chiave=valore[,...]")
    parser.add_argument("--baseline-dev", action="store_true", help="baseline di L1 dev")
    args = parser.parse_args()
    wanted = dict(kv.split("=", 1) for kv in args.params.split(",") if kv)
    cfg = load_experiment(["paths=cluster", "stage=execute"])
    store = ArtifactStore(cfg.paths.artifacts)
    target = "baseline di L1 dev" if args.baseline_dev else "canoniche di L1"
    sys.stdout.write(
        f"##### attacchi {args.attacks} {wanted or ''} sulle {target} (repo {Path(repo_root())})\n"
    )
    if any(a.startswith("T4.") for a in args.attacks.split(",")):
        report_t4_defaults(args.languages.split(","))
    for language in args.languages.split(","):
        if args.baseline_dev:
            check_baseline_dev(cfg, store, language, args.attacks.split(","), wanted)
        else:
            check_language(cfg, store, language, args.attacks.split(","), wanted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
