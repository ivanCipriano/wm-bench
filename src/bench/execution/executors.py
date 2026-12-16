"""Executors of the tests (SPEC §11.3, ADR-001).

An executor receives a problem and its samples and returns one ``ExecutionRecord`` per sample:
no sample disappears (I1). The samples with ``extraction_ok=False`` are not run
(``EXTRACTION_FAILED``). The others run in **a single invocation** of the sandbox per problem;
the runner (``containers/runner/wmb_runner.py``) runs them one by one.

- ``evalplus`` (HumanEval+, MBPP+): base+plus tests with the functions of EvalPlus 0.3.1 and the
  ground truth computed once by the stage ``evalplus_groundtruth``;
- ``humanevalpack`` (Java, C++, JavaScript): logic of ``humanevalsynthesize-<lang>`` of
  bigcode-evaluation-harness (``bench.execution.harness``);
- ``syntax`` (data without tests, L3/L4): tree-sitter on the host, then compilation or syntax
  check in the sandbox;
- ``classeval`` (L3): the class with the official tests of ClassEval (``classeval_check.py``).

The executor ``codenet`` (L2, ``io_check.py``) is described in ``CodeNetExecutor``.

Attributes:
    logger: Logger of the module.
    EXECUTORS: Registry of the executors.
    INVOCATION_MARGIN_S: Margin of an invocation beyond the sum of the times of the samples
        (start of the container).
    SYNTAX_CMD: Syntax check by language: command in the sandbox and source file (rule of the
        runner).
    CODENET_COMPILE: CodeNet compilation (or syntax check) command by language.
    CODENET_RUN: CodeNet run command of the complete program by language.
    IO_CHECK: Path of ``io_check.py``, copied into the job.
    CLASSEVAL_CHECK: Path of ``classeval_check.py``, copied into the job.
    CLASSEVAL_CLASS_TIMEOUT_S: Limit of each ClassEval test class, in seconds
        (``func_set_timeout(5)`` of ``test_pipeline.py``).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import textwrap
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from bench.config.schema import ExperimentConfig
from bench.domain.enums import ExecStatus, Language
from bench.domain.errors import ConfigError
from bench.domain.models import ExecutionRecord, Problem
from bench.execution import harness
from bench.execution.sandbox import Sandbox
from bench.registry import Registry

logger = logging.getLogger(__name__)

EXECUTORS: Registry[Executor] = Registry("executor")

INVOCATION_MARGIN_S = 60.0


@dataclass(frozen=True)
class SampleToRun:
    """Sample to run: identity and code.

    Attributes:
        sample_id: Identifier of the sample.
        problem_key: Key of the problem.
        sample_index: Index of the sample, if any.
        code: Code to run.
        extraction_ok: Whether the code extraction succeeded.
    """

    sample_id: str
    problem_key: str
    sample_index: int | None
    code: str
    extraction_ok: bool = True


class Executor(ABC):
    """Execution strategy of a dataset.

    Attributes:
        name: Name of the executor (``ExecutionRecord.executor``).
        config: Validated configuration.
        exec_cfg: Execution section of the configuration.
        sandbox: Sandbox where the runner runs.
        language: Language of the cell.
        workdir_root: Folder under which the temporary work folders are created.
        last_versions: Versions of the tools of the image, from the last invocation.
    """

    name: ClassVar[str]

    def __init__(
        self, config: ExperimentConfig, sandbox: Sandbox, language: Language, workdir_root: Path
    ) -> None:
        """Initializes the executor.

        Args:
            config: Validated configuration.
            sandbox: Sandbox where the runner runs.
            language: Language of the cell.
            workdir_root: Folder under which the temporary work folders are created.
        """
        self.config = config
        self.exec_cfg = config.execution
        self.sandbox = sandbox
        self.language = language
        self.workdir_root = workdir_root
        self.last_versions: dict[str, str] = {}

    @abstractmethod
    def job(
        self, problem: Problem, samples: list[SampleToRun]
    ) -> tuple[dict[str, Any], dict[str, bytes]]:
        """Builds the ``job.json`` of the runner and the accessory files of a problem.

        Args:
            problem: Problem.
            samples: Samples to run.

        Returns:
            The job and the accessory files (name → content).
        """

    @abstractmethod
    def budget_s(self, n_samples: int) -> float:
        """Returns the time limit of an invocation, in seconds.

        Args:
            n_samples: Number of samples in the invocation.

        Returns:
            The limit.
        """

    def canonical(self, problem: Problem) -> str:
        """Returns the program of the canonical solution (as the harness would compose it).

        Args:
            problem: Problem.

        Returns:
            Prompt plus canonical solution.
        """
        return (problem.prompt_text or "") + (problem.canonical_solution or "")

    def precheck(self, sample: SampleToRun) -> ExecutionRecord | None:
        """Decides the outcome of a sample without running it, when possible.

        Args:
            sample: Sample.

        Returns:
            The record, or ``None`` if the sample must be run.
        """
        return None

    def record(self, sample: SampleToRun, status: ExecStatus, **fields: Any) -> ExecutionRecord:
        """Builds the ``ExecutionRecord`` of a sample, with the executor and the image hash.

        Args:
            sample: Sample.
            status: Outcome.
            **fields: Optional ``n_tests``, ``n_passed``, ``duration_s`` and ``stderr_tail``.

        Returns:
            The record.
        """
        return ExecutionRecord(
            sample_id=sample.sample_id,
            status=status,
            n_tests=fields.get("n_tests"),
            n_passed=fields.get("n_passed"),
            duration_s=float(fields.get("duration_s", 0.0)),
            stderr_tail=fields.get("stderr_tail"),
            executor=self.name,
            sandbox_image_hash=self.sandbox.image_hash,
        )

    def run_problem(self, problem: Problem, samples: list[SampleToRun]) -> list[ExecutionRecord]:
        """Runs the samples of a problem.

        Args:
            problem: Problem.
            samples: Samples.

        Returns:
            One record per sample, in the order of the samples.
        """
        decided: dict[str, ExecutionRecord] = {}
        todo: list[SampleToRun] = []
        for sample in samples:
            if not sample.extraction_ok:
                decided[sample.sample_id] = self.record(sample, ExecStatus.EXTRACTION_FAILED)
                continue
            early = self.precheck(sample)
            if early is not None:
                decided[sample.sample_id] = early
            else:
                todo.append(sample)
        if todo:
            decided.update(self._invoke(problem, todo))
        return [decided[s.sample_id] for s in samples]

    def _invoke(self, problem: Problem, todo: list[SampleToRun]) -> dict[str, ExecutionRecord]:
        """Runs the samples in one invocation of the sandbox, in a temporary work folder.

        If the runner writes no ``result.json`` every sample gets ``SANDBOX_ERROR``; a sample
        missing from the results gets ``SANDBOX_ERROR`` too. The work folder is always removed.

        Args:
            problem: Problem.
            todo: Samples to run.

        Returns:
            The records by ``sample_id``.
        """
        workdir = self.workdir_root / f"exec_{os.getpid()}_{uuid.uuid4().hex[:12]}"
        workdir.mkdir(parents=True, exist_ok=False)
        try:
            job, files = self.job(problem, todo)
            for name, content in files.items():
                (workdir / name).write_bytes(content)
            (workdir / "job.json").write_text(json.dumps(job), encoding="utf-8")
            result = self.sandbox.run(
                self.sandbox.runner_command(workdir), workdir, self.budget_s(len(todo))
            )
            out = workdir / "result.json"
            if not out.is_file():
                reason = "timeout" if result.timed_out else f"exit code {result.returncode}"
                tail = (result.stderr or result.stdout).strip()[-self.exec_cfg.stderr_tail_chars :]
                logger.warning("%s: sandbox failed (%s): %s", problem.problem_key, reason, tail)
                return {
                    s.sample_id: self.record(
                        s, ExecStatus.SANDBOX_ERROR, stderr_tail=f"sandbox {reason}: {tail}"
                    )
                    for s in todo
                }
            data = json.loads(out.read_text(encoding="utf-8"))
            by_id = {str(r["id"]): r for r in data["results"]}
            records = {}
            for i, sample in enumerate(todo):
                raw = by_id.get(str(i))
                if raw is None:
                    records[sample.sample_id] = self.record(
                        sample, ExecStatus.SANDBOX_ERROR, stderr_tail="no result from the runner"
                    )
                    continue
                records[sample.sample_id] = self.record(
                    sample,
                    ExecStatus(raw["status"]),
                    n_tests=raw.get("n_tests"),
                    n_passed=raw.get("n_passed"),
                    duration_s=raw.get("duration_s", 0.0),
                    stderr_tail=raw.get("stderr_tail"),
                )
            self.last_versions = data.get("versions", {})
            return records
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def _base_job(self, kind: str) -> dict[str, Any]:
        """Returns the fields of a job common to all the executors.

        Args:
            kind: Kind of job of the runner.

        Returns:
            Mode, kind, language, time and memory limits, length of the stderr tail.
        """
        lang = str(self.language)
        return {
            "mode": "samples",
            "kind": kind,
            "language": lang,
            "timeout_s": self.exec_cfg.timeouts_s[lang],
            "compile_timeout_s": self.exec_cfg.compile_timeout_s,
            "mem_mb": self.exec_cfg.mem_mb[lang],
            "stderr_tail_chars": self.exec_cfg.stderr_tail_chars,
        }


@EXECUTORS.register("humanevalpack")
class HumanEvalPackExecutor(Executor):
    """HumanEvalPack: program = prepared generation + test, compiled and run."""

    name: ClassVar[str] = "humanevalpack"

    def __init__(
        self, config: ExperimentConfig, sandbox: Sandbox, language: Language, workdir_root: Path
    ) -> None:
        """Initializes the executor and loads the tests of the language.

        Args:
            config: Validated configuration.
            sandbox: Sandbox where the runner runs.
            language: Language of the cell.
            workdir_root: Folder under which the temporary work folders are created.

        Raises:
            ConfigError: If the language is not supported.
        """
        super().__init__(config, sandbox, language, workdir_root)
        if language not in harness.RUN_CMD:
            raise ConfigError(f"humanevalpack executor does not support {language}")
        self._tests = self._load_tests()

    def _load_tests(self) -> dict[str, str]:
        """Reads the tests of the language from the dataset, by ``task_id``."""
        from bench.data.loaders.base import read_parquet
        from bench.data.loaders.humanevalpack import DIRS

        spec = self.config.datasets["humanevalpack"]
        frame = read_parquet(spec.file(DIRS[self.language]), ("task_id", "test"))
        return {str(t): str(x) for t, x in zip(frame["task_id"], frame["test"], strict=True)}

    def test_for(self, problem: Problem) -> str:
        """Returns the test of a problem (column ``test`` of the dataset).

        Args:
            problem: Problem.

        Returns:
            The test.

        Raises:
            ConfigError: If there is no test for the problem.
        """
        if problem.test_ref not in self._tests:
            raise ConfigError(f"no humanevalpack test for {problem.test_ref}")
        return self._tests[problem.test_ref]

    def budget_s(self, n_samples: int) -> float:
        """Returns compile and run time plus 5 s per sample, plus the margin."""
        per_sample = self.exec_cfg.compile_timeout_s + self.exec_cfg.timeouts_s[str(self.language)]
        return n_samples * (per_sample + 5) + INVOCATION_MARGIN_S

    def job(
        self, problem: Problem, samples: list[SampleToRun]
    ) -> tuple[dict[str, Any], dict[str, bytes]]:
        """Builds a ``program`` job with the harness commands; no accessory files."""
        test = self.test_for(problem)
        job = self._base_job("program")
        job.update(
            {
                "rule": str(self.language),
                "compile_cmd": harness.COMPILE_CMD[self.language],
                "run_cmd": harness.RUN_CMD[self.language],
                "samples": [
                    {"id": str(i), "program": harness.check_program(s.code, test, self.language)}
                    for i, s in enumerate(samples)
                ],
            }
        )
        return job, {}


@EXECUTORS.register("evalplus")
class EvalPlusExecutor(Executor):
    """HumanEval+ and MBPP+: base+plus tests of EvalPlus with the precomputed ground truth.

    Attributes:
        DATASETS: EvalPlus dataset name of each benchmark dataset.
        groundtruth: ``task_id`` → row of the ground truth.
    """

    name: ClassVar[str] = "evalplus"
    DATASETS: ClassVar[dict[str, str]] = {"humanevalplus": "humaneval", "mbppplus": "mbpp"}

    def __init__(
        self,
        config: ExperimentConfig,
        sandbox: Sandbox,
        language: Language,
        workdir_root: Path,
        groundtruth: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Initializes the executor.

        Args:
            config: Validated configuration.
            sandbox: Sandbox where the runner runs.
            language: Language of the cell.
            workdir_root: Folder under which the temporary work folders are created.
            groundtruth: ``task_id`` → row of the ground truth (``payload`` pickle and
                ``canonical_program``), produced by ``evalplus_groundtruth``.

        Raises:
            ConfigError: If the language is not Python.
        """
        super().__init__(config, sandbox, language, workdir_root)
        if language is not Language.PYTHON:
            raise ConfigError("evalplus executor is Python only")
        self.groundtruth = groundtruth or {}

    def _entry(self, problem: Problem) -> dict[str, Any]:
        """Returns the ground truth row of a problem.

        Args:
            problem: Problem.

        Returns:
            The row.

        Raises:
            ConfigError: If there is no ground truth for the problem.
        """
        entry = self.groundtruth.get(problem.test_ref or "")
        if entry is None:
            raise ConfigError(f"no EvalPlus ground truth for {problem.test_ref}")
        return entry

    def canonical(self, problem: Problem) -> str:
        """Returns the canonical program of the ground truth."""
        return str(self._entry(problem)["canonical_program"])

    def budget_s(self, n_samples: int) -> float:
        """Returns 2 × 65 s per sample, plus the margin.

        ``untrusted_check`` takes at most min(60, sum of the limits) + 3 s per part (base and
        plus).
        """
        return n_samples * 2 * 65.0 + INVOCATION_MARGIN_S

    def job(
        self, problem: Problem, samples: list[SampleToRun]
    ) -> tuple[dict[str, Any], dict[str, bytes]]:
        """Builds an ``evalplus`` job; the accessory file is the pickled payload."""
        entry = self._entry(problem)
        job = self._base_job("evalplus")
        job.update(
            {
                "evalplus": {
                    "dataset": self.DATASETS[problem.dataset],
                    "payload": "payload.pkl",
                    "min_time_limit": self.exec_cfg.evalplus.min_time_limit,
                    "gt_time_limit_factor": self.exec_cfg.evalplus.gt_time_limit_factor,
                },
                "samples": [{"id": str(i), "program": s.code} for i, s in enumerate(samples)],
            }
        )
        return job, {"payload.pkl": bytes(entry["payload"])}


SYNTAX_CMD: dict[Language, list[str]] = {
    Language.PYTHON: ["python3", "-m", "py_compile", "main.py"],
    Language.JAVA: ["javac", "-d", "classes", "Main.java"],
    Language.CPP: ["g++", "-std=c++17", "-fsyntax-only", "main.cpp"],
    Language.JAVASCRIPT: ["node", "--check", "main.js"],
}


@EXECUTORS.register("syntax")
class SyntaxExecutor(Executor):
    """Syntax validity (tree-sitter) and compilation for the data without tests (SPEC §11.3).

    The reference measure is the validity with tree-sitter (``tree_sitter_valid``: no ERROR
    node, with the wrappers of the isolated functions): if it fails, ``SYNTAX_ERROR`` with
    ``tree-sitter: ERROR node`` without invoking the sandbox. The other samples go to ``javac``,
    ``g++ -fsyntax-only``, ``node --check`` or ``py_compile``, only informative for Java and C++
    (decision of the user of 29 October 2026, ADR-016): detached from their project they fail
    even on correct code. Isolated Java methods go into a class before ``javac``; Python code
    loses its common indentation.

    Attributes:
        parsers: Parser service.
    """

    name: ClassVar[str] = "syntax"

    def __init__(
        self, config: ExperimentConfig, sandbox: Sandbox, language: Language, workdir_root: Path
    ) -> None:
        """Initializes the executor and the parsers.

        Args:
            config: Validated configuration.
            sandbox: Sandbox where the runner runs.
            language: Language of the cell.
            workdir_root: Folder under which the temporary work folders are created.
        """
        super().__init__(config, sandbox, language, workdir_root)
        from bench.lang.parsers import default_parsers

        self.parsers = default_parsers()

    def precheck(self, sample: SampleToRun) -> ExecutionRecord | None:
        """Returns ``SYNTAX_ERROR`` if tree-sitter finds an ERROR node, else ``None``."""
        from bench.data.l3_prompts import tree_sitter_valid

        if not tree_sitter_valid(sample.code, self.language, self.parsers):
            return self.record(
                sample, ExecStatus.SYNTAX_ERROR, stderr_tail="tree-sitter: ERROR node"
            )
        return None

    def canonical(self, problem: Problem) -> str:
        """Returns the complete human function (in L3 the prompt is part of it, ADR-016)."""
        return problem.canonical_solution or ""

    def budget_s(self, n_samples: int) -> float:
        """Returns compile time plus 5 s per sample, plus the margin."""
        return n_samples * (self.exec_cfg.compile_timeout_s + 5) + INVOCATION_MARGIN_S

    def source(self, code: str) -> str:
        """Returns the source that is checked and compiled.

        Isolated Java methods go into a class ``Main`` (and ``public`` classes lose the
        modifier); Python code loses its common indentation (``textwrap.dedent``: CodeSearchNet
        methods, ADR-016).

        Args:
            code: Code of the sample.

        Returns:
            The source.
        """
        if self.language is Language.PYTHON:
            return textwrap.dedent(code)
        if self.language is Language.JAVA:
            root = self.parsers.parse(code, Language.JAVA).root_node
            kinds = {child.type for child in root.children}
            declarations = {
                "class_declaration",
                "interface_declaration",
                "enum_declaration",
                "record_declaration",
            }
            if not kinds & declarations:
                return "class Main {\n" + code + "\n}\n"
            return code.replace("public class ", "class ").replace(
                "public final class ", "final class "
            )
        return code

    def job(
        self, problem: Problem, samples: list[SampleToRun]
    ) -> tuple[dict[str, Any], dict[str, bytes]]:
        """Builds a ``program`` job with the syntax command and no run command."""
        job = self._base_job("program")
        job.update(
            {
                "rule": f"syntax_{self.language}",
                "compile_cmd": SYNTAX_CMD[self.language],
                "run_cmd": None,
                "samples": [
                    {"id": str(i), "program": self.source(s.code)} for i, s in enumerate(samples)
                ],
            }
        )
        return job, {}


CODENET_COMPILE: dict[Language, list[str]] = {
    Language.PYTHON: ["python3", "-m", "py_compile", "main.py"],
    Language.JAVA: ["javac", "Main.java"],
    Language.CPP: ["g++", "-std=c++17", "-O2", "-o", "a.out", "main.cpp"],
    Language.JAVASCRIPT: ["node", "--check", "main.js"],
}
CODENET_RUN: dict[Language, list[str]] = {
    Language.PYTHON: ["python3", "main.py"],
    Language.JAVA: ["java", "-cp", ".", "Main"],
    Language.CPP: ["./a.out"],
    Language.JAVASCRIPT: ["node", "main.js"],
}
IO_CHECK = Path(__file__).with_name("io_check.py")


@EXECUTORS.register("codenet")
class CodeNetExecutor(Executor):
    """CodeNet (L2): complete program with the input of the problem on stdin, stdout compared.

    It uses the ``program`` mode of the runner already in the image, without rebuilding it: the
    file names come from the rules ``syntax_<lang>`` (``main.py``, ``Main.java``, ``main.cpp``,
    ``main.js``), the compilation gives ``COMPILE_ERROR`` (C++, Java) or ``SYNTAX_ERROR`` (Python,
    JavaScript), and the run goes through ``io_check.py`` (accessory file of the job), which gives
    the input and compares the output: the generic rule of ``classify`` gives PASSED, FAILED or
    RUNTIME_ERROR. A single I/O case per problem (``derived/input_output/data/<pid>``,
    cluster_info §8.6).

    Attributes:
        io_root: Folder of the I/O cases.
    """

    name: ClassVar[str] = "codenet"

    def __init__(
        self,
        config: ExperimentConfig,
        sandbox: Sandbox,
        language: Language,
        workdir_root: Path,
        io_root: Path | None = None,
    ) -> None:
        """Initializes the executor.

        Args:
            config: Validated configuration.
            sandbox: Sandbox where the runner runs.
            language: Language of the cell.
            workdir_root: Folder under which the temporary work folders are created.
            io_root: Folder of the I/O cases (default: ``datasets.codenet.dirs.io_data``).

        Raises:
            ConfigError: If the language is not supported.
        """
        super().__init__(config, sandbox, language, workdir_root)
        if language not in CODENET_RUN:
            raise ConfigError(f"codenet executor does not support {language}")
        if io_root is None:
            io_root = config.datasets["codenet"].dirs["io_data"]
        self.io_root = io_root

    def io_case(self, problem: Problem) -> tuple[bytes, bytes]:
        """Reads the input and the expected output of a problem.

        Args:
            problem: Problem.

        Returns:
            The input and the expected output.

        Raises:
            ConfigError: If the case is missing.
        """
        pid = (problem.test_ref or problem.problem_key).rsplit("/", 1)[-1]
        folder = self.io_root / pid
        files = folder / "input.txt", folder / "output.txt"
        if not all(f.is_file() for f in files):
            raise ConfigError(f"no CodeNet input/output case in {folder}")
        return files[0].read_bytes(), files[1].read_bytes()

    def canonical(self, problem: Problem) -> str:
        """Returns the canonical solution of the problem."""
        return problem.canonical_solution or ""

    def budget_s(self, n_samples: int) -> float:
        """Returns compile and run time plus 5 s per sample, plus the margin."""
        per_sample = self.exec_cfg.compile_timeout_s + self.exec_cfg.timeouts_s[str(self.language)]
        return n_samples * (per_sample + 5) + INVOCATION_MARGIN_S

    def job(
        self, problem: Problem, samples: list[SampleToRun]
    ) -> tuple[dict[str, Any], dict[str, bytes]]:
        """Builds a ``program`` job run through ``io_check.py``, with input and expected output."""
        stdin, expected = self.io_case(problem)
        job = self._base_job("program")
        job.update(
            {
                "rule": f"syntax_{self.language}",
                "compile_cmd": CODENET_COMPILE[self.language],
                "run_cmd": [
                    "python3",
                    "../io_check.py",
                    "../input.txt",
                    "../expected.txt",
                    "--",
                    *CODENET_RUN[self.language],
                ],
                "samples": [{"id": str(i), "program": s.code} for i, s in enumerate(samples)],
            }
        )
        files = {
            "io_check.py": IO_CHECK.read_bytes(),
            "input.txt": stdin,
            "expected.txt": expected,
        }
        return job, files


CLASSEVAL_CHECK = Path(__file__).with_name("classeval_check.py")
CLASSEVAL_CLASS_TIMEOUT_S = 5


def add_static_statement(code: str) -> str:
    """Reproduces ``AutoTest.add_static_statement`` of ClassEval, line by line.

    It removes the ``@staticmethod`` lines and puts one back before the methods (indentation 4)
    without ``self`` or ``cls`` in the signature line.

    Args:
        code: Code of the class.

    Returns:
        The code with the ``@staticmethod`` decorators.
    """
    lines = [line for line in code.split("\n") if "@staticmethod" not in line]
    out: list[str] = []
    for line in lines:
        spaces = len(line) - len(line.lstrip())
        if (
            line.strip().startswith("def ")
            and "self" not in line
            and "cls" not in line
            and spaces == 4  # noqa: PLR2004 - regola dell'originale
        ):
            out.append("    @staticmethod")
        out.append(line)
    return "\n".join(out)


def classeval_program(code: str, imports: list[str], test: str) -> str:
    """Builds the executed program: imports of the class + generation + ``"\\n"`` + test.

    As ``gen_code_list`` and ``gen_py_file`` of ``test_pipeline.py``; the code extraction is the
    single one of the benchmark (D4), not ``extract_code`` of ClassEval.

    Args:
        code: Generated code.
        imports: Import lines of the class.
        test: Tests of the class.

    Returns:
        The program.
    """
    return "\n".join(imports) + "\n" + add_static_statement(code) + "\n" + test


@EXECUTORS.register("classeval")
class ClassEvalExecutor(Executor):
    """ClassEval (L3): the class with the official tests, each test class within 5 s.

    It uses the ``program`` mode of the runner like ``codenet``: ``main.py`` (rule
    ``syntax_python``), ``py_compile`` (``SYNTAX_ERROR``), then ``classeval_check.py`` (accessory
    file) imports the module and runs the test classes: PASSED only if all of them pass (the
    ``success`` of ClassEval). The dependencies of the tests are in the image ``sandbox_l3``.

    Attributes:
        tests: ``task_id`` → ``test``, ``test_classes``, ``import_statement``.
    """

    name: ClassVar[str] = "classeval"

    def __init__(
        self,
        config: ExperimentConfig,
        sandbox: Sandbox,
        language: Language,
        workdir_root: Path,
        tests: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Initializes the executor.

        Args:
            config: Validated configuration.
            sandbox: Sandbox where the runner runs.
            language: Language of the cell.
            workdir_root: Folder under which the temporary work folders are created.
            tests: ``task_id`` → ``test``, ``test_classes``, ``import_statement`` (default: from
                the ClassEval loader).

        Raises:
            ConfigError: If the language is not Python.
        """
        super().__init__(config, sandbox, language, workdir_root)
        if language is not Language.PYTHON:
            raise ConfigError("classeval executor is Python only")
        if tests is None:
            from bench.data.loaders.classeval import ClassEvalLoader

            tests = ClassEvalLoader(config.datasets["classeval"]).tests()
        self.tests = tests

    def test_for(self, problem: Problem) -> dict[str, Any]:
        """Returns the tests, the test classes and the imports of a class.

        Args:
            problem: Problem.

        Returns:
            The test entry.

        Raises:
            ConfigError: If there is no test for the problem.
        """
        if problem.test_ref not in self.tests:
            raise ConfigError(f"no ClassEval test for {problem.test_ref}")
        return self.tests[problem.test_ref]

    def canonical(self, problem: Problem) -> str:
        """Returns the canonical solution of the problem."""
        return problem.canonical_solution or ""

    def class_timeout_s(self, problem: Problem) -> float:
        """Returns the run time limit of a problem: 5 s per test class plus 10 s for the start.

        Args:
            problem: Problem.

        Returns:
            The limit, in seconds.
        """
        return CLASSEVAL_CLASS_TIMEOUT_S * len(self.test_for(problem)["test_classes"]) + 10.0

    def budget_s(self, n_samples: int) -> float:
        """Returns the budget per sample, sized on the class with the most test classes."""
        most = max((len(t["test_classes"]) for t in self.tests.values()), default=1)
        per_sample = self.exec_cfg.compile_timeout_s + CLASSEVAL_CLASS_TIMEOUT_S * most + 10
        return n_samples * (per_sample + 5) + INVOCATION_MARGIN_S

    def job(
        self, problem: Problem, samples: list[SampleToRun]
    ) -> tuple[dict[str, Any], dict[str, bytes]]:
        """Builds a ``program`` job run through ``classeval_check.py``."""
        entry = self.test_for(problem)
        job = self._base_job("program")
        job.update(
            {
                "rule": "syntax_python",
                "timeout_s": self.class_timeout_s(problem),
                "compile_cmd": CODENET_COMPILE[Language.PYTHON],
                "run_cmd": [
                    "python3",
                    "../classeval_check.py",
                    "main",
                    ",".join(entry["test_classes"]),
                    str(CLASSEVAL_CLASS_TIMEOUT_S),
                ],
                "samples": [
                    {
                        "id": str(i),
                        "program": classeval_program(
                            s.code, entry["import_statement"], entry["test"]
                        ),
                    }
                    for i, s in enumerate(samples)
                ],
            }
        )
        return job, {"classeval_check.py": CLASSEVAL_CHECK.read_bytes()}


def executor_name(dataset: str) -> str:
    """Returns the executor of a dataset (SPEC §11.3).

    Args:
        dataset: Name of the dataset.

    Returns:
        The name of the executor.

    Raises:
        ConfigError: If the dataset has no executor.
    """
    names = {
        "humanevalplus": "evalplus",
        "mbppplus": "evalplus",
        "humanevalpack": "humanevalpack",
        "codenet": "codenet",
        "classeval": "classeval",
        "codesearchnet": "syntax",
        "thestack_cpp": "syntax",
    }
    if dataset not in names:
        raise ConfigError(f"no executor for dataset '{dataset}' (yet)")
    return names[dataset]
