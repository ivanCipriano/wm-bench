"""T1.1, T1.2 and ``ToolRunner`` (M10, ADR-012).

Locally, ruff and black run (they are in ``bench-core``), and so do the tests of ``ToolRunner``
with a fake Python "tool": batches, splitting in half when a batch fails, timeout, Maven layout
with one package per file. The tests of the non-Python tools (google-java-format, OpenRewrite,
clang, prettier, eslint) are skipped if the tool is not installed (``scripts/setup_tools.sh``):
they run on the cluster.

Attributes:
    EXTERNAL: Non-Python tools, as ``(attack_id, language, tool)``.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

from bench.attacks.base import AttackContext, make_attack
from bench.attacks.t1.tooling import cpp_prelude
from bench.attacks.tools import ToolResult, ToolRunner, _flat, _maven_layout, _ToolSpec
from bench.config.builder import repo_root
from bench.domain.enums import AttackStatus, Language
from bench.lang.parsers import default_parsers
from tests.unit.test_attacks_t1 import SAMPLES, _problem


@pytest.fixture
def runner(tmp_path: Path) -> ToolRunner:
    """Creates a tool runner with the tools of the repository and batches of 3 files.

    Args:
        tmp_path: Temporary directory of the test.

    Returns:
        The tool runner.
    """
    return ToolRunner(repo_root() / "tools", tmp_path / "tmp", chunk_size=3)


def _ctxs(runner: ToolRunner, n: int) -> list[AttackContext]:
    """Builds attack contexts without a problem, each with its own seeded generator.

    Args:
        runner: Tool runner of the contexts.
        n: Number of contexts.

    Returns:
        The contexts.
    """
    return [
        AttackContext(rng=random.Random(i), problem=None, parsers=default_parsers(), tools=runner)
        for i in range(n)
    ]


def test_black_formats_python_and_reports_errors(runner: ToolRunner) -> None:
    """Checks that T1.1 formats Python with black and reports invalid code as a tool error.

    Args:
        runner: Tool runner.
    """
    codes = ["def f( x ):\n  return x+1\n", "x = 1\n", "def f(:\n"]
    out = make_attack("T1.1", {}).apply_many(codes, Language.PYTHON, _ctxs(runner, 3))
    assert out[0].status is AttackStatus.APPLIED
    assert out[0].code == "def f(x):\n    return x + 1\n"
    assert out[1].status is AttackStatus.UNCHANGED
    assert out[2].status is AttackStatus.TOOL_ERROR and out[2].code == codes[2]


def test_ruff_fixes_python_in_batches(runner: ToolRunner) -> None:
    """Checks that T1.2 fixes Python with ruff over several batches.

    The unused import is removed by the safe fix of F401.

    Args:
        runner: Tool runner.
    """
    codes = ["import os\n\n\ndef f(x):\n    return x\n"] * 4 + ["def f(x):\n    return x\n"]
    out = make_attack("T1.2", {}).apply_many(codes, Language.PYTHON, _ctxs(runner, len(codes)))
    assert [o.status for o in out[:4]] == [AttackStatus.APPLIED] * 4
    assert "import os" not in out[0].code
    assert out[4].status is AttackStatus.UNCHANGED
    assert out[0].detail == {"tool": "ruff"}


def test_failing_batch_is_split_until_the_bad_file(runner: ToolRunner) -> None:
    """Checks that a failing batch is split until only the bad file fails.

    Args:
        runner: Tool runner.
    """
    script = (
        "import sys, pathlib\n"
        "files = [pathlib.Path(f) for f in sys.argv[1:]]\n"
        "if any('BAD' in f.read_text() for f in files): sys.exit(3)\n"
        "for f in files: f.write_text(f.read_text().upper())\n"
    )
    spec = _ToolSpec(
        "fake", _flat(".txt"), lambda root, files: [sys.executable, "-c", script, *map(str, files)]
    )
    results = runner._run_chunk(spec, ["a", "b", "BAD", "c", "d"])
    assert [r.code for r in results] == ["A", "B", None, "C", "D"]
    assert results[2].error is not None and "exit 3" in results[2].error


def test_error_keeps_diagnostics_printed_on_stdout(runner: ToolRunner) -> None:
    """Checks that the error of a tool keeps the diagnostics it printed on stdout.

    The fake tool behaves like clang-tidy: the diagnostics on stdout, only the summary on
    stderr. The error starts with the first error diagnostic and leaves out the warnings.

    Args:
        runner: Tool runner.
    """
    script = (
        "import sys\n"
        "print('a.cpp:1:1: warning: something [readability-x]')\n"
        'print("f00000.cpp:3:5: error: variable length array of non-POD element type")\n'
        "sys.stderr.write('1 warning and 1 error generated.\\n'); sys.exit(1)\n"
    )
    spec = _ToolSpec("fake", _flat(".cpp"), lambda root, files: [sys.executable, "-c", script])
    (result,) = runner._run_chunk(spec, ["int main() {}"])
    assert result.code is None and result.error is not None
    assert result.error.startswith("exit 1: f00000.cpp:3:5: error: variable length array")
    assert "1 warning and 1 error generated." in result.error
    assert "warning: something" not in result.error


def test_tool_timeout_becomes_an_error(tmp_path: Path) -> None:
    """Checks that a tool that exceeds its timeout gives an error and no code.

    Args:
        tmp_path: Temporary directory of the test.
    """
    runner = ToolRunner(repo_root() / "tools", tmp_path, timeout_s=0.5, per_file_s=0.0)
    spec = _ToolSpec(
        "slow",
        _flat(".txt"),
        lambda root, files: [sys.executable, "-c", "import time; time.sleep(5)"],
    )
    (result,) = runner._run_chunk(spec, ["a"])
    assert result.code is None and "timeout" in str(result.error)


def test_maven_layout_one_package_per_file(tmp_path: Path) -> None:
    """Checks that the Maven layout gives each file its own package and restores the code.

    Args:
        tmp_path: Temporary directory of the test.
    """
    layout = _maven_layout()
    original = "package foo.bar;\n\nimport java.util.*;\n\npublic class Main { }\n"
    path = layout.write(tmp_path, 7, original)
    assert path.relative_to(tmp_path).as_posix() == "src/main/java/p00007/Main.java"
    assert path.read_text(encoding="utf-8").startswith("package p00007;\n\nimport java.util.*;")
    assert layout.read(path, original) == original
    plain = "class Solution { }\n"
    path = layout.write(tmp_path, 8, plain)
    assert path.name == "Solution.java"
    assert layout.read(path, plain) == plain


EXTERNAL = [
    ("T1.1", "java", "google-java-format"),
    ("T1.1", "cpp", "clang-format"),
    ("T1.1", "javascript", "prettier"),
    ("T1.2", "java", "openrewrite"),
    ("T1.2", "cpp", "clang-tidy"),
    ("T1.2", "javascript", "eslint"),
]


@pytest.mark.parametrize(("attack_id", "language", "tool"), EXTERNAL)
def test_external_tools(runner: ToolRunner, attack_id: str, language: str, tool: str) -> None:
    """Checks a non-Python tool on the samples of its language, if it is installed.

    The results must be applied or unchanged and still parse; the first one must be applied,
    because the samples are not in the style of the tool.

    Args:
        runner: Tool runner.
        attack_id: ``"T1.1"`` or ``"T1.2"``.
        language: Language of the tool.
        tool: Name of the tool.
    """
    if not runner.available(tool):
        pytest.skip(f"{tool} not installed (scripts/setup_tools.sh)")
    codes = [SAMPLES[language], SAMPLES[language] + "\n"]
    out = make_attack(attack_id, {}).apply_many(codes, Language(language), _ctxs(runner, 2))
    for o in out:
        assert o.status in (AttackStatus.APPLIED, AttackStatus.UNCHANGED), o.detail
        assert not default_parsers().has_error(o.code, Language(language))
    assert out[0].status is AttackStatus.APPLIED
    assert runner.version(tool)


class _RecordingRunner(ToolRunner):
    """``ToolRunner`` that records the extra arguments and returns the code unchanged.

    Attributes:
        calls: Number of codes and extra arguments of each run.
    """

    calls: list[tuple[int, tuple[str, ...]]]

    def run(self, tool, codes, extra_args=()):  # type: ignore[no-untyped-def]
        """Records the run and returns every code unchanged.

        Args:
            tool: Name of the tool; ignored.
            codes: Codes to process.
            extra_args: Extra arguments of the tool.

        Returns:
            One result per code, with the code unchanged.
        """
        self.calls.append((len(codes), tuple(extra_args)))
        return [ToolResult(c) for c in codes]


def test_clang_tidy_gets_the_harness_prelude_only_for_humanevalpack(tmp_path: Path) -> None:
    """Checks that clang-tidy gets the prelude of the harness only for HumanEvalPack.

    In version 2 of T1.2, the C++ of HumanEvalPack gets an ``-include`` of the context of the
    harness (the includes before ``using namespace std``, without boost); CodeNet (L2) does
    not. The prelude is the same file at every call.

    Args:
        tmp_path: Temporary directory of the test.
    """
    runner = _RecordingRunner(repo_root() / "tools", tmp_path)
    runner.calls = []
    codenet = _problem("cpp").model_copy(update={"dataset": "codenet", "level": "L2"})
    problems = [_problem("cpp"), codenet, _problem("cpp")]
    ctxs = [
        AttackContext(rng=random.Random(i), problem=p, parsers=default_parsers(), tools=runner)
        for i, p in enumerate(problems)
    ]
    out = make_attack("T1.2", {}).apply_many(["int f() { return 1; }\n"] * 3, Language.CPP, ctxs)
    calls = dict((args, n) for n, args in runner.calls)
    prelude_args = next(a for a in calls if a)
    assert calls == {prelude_args: 2, (): 1}
    assert prelude_args[0] == "-include"
    text = Path(prelude_args[1]).read_text(encoding="utf-8")
    assert text.rstrip().endswith("using namespace std;") and "#include<vector>" in text
    assert "boost" not in text
    assert [o.detail.get("context") for o in out] == ["prelude", None, "prelude"]
    assert cpp_prelude() == text
    assert runner.prelude(cpp_prelude()) == Path(prelude_args[1])


def test_clang_tidy_with_the_prelude_fixes_code_without_includes(runner: ToolRunner) -> None:
    """Checks that clang-tidy with the prelude fixes code without includes or ``using``.

    The code is like that of the models. It runs on the cluster, where clang-tidy is
    installed. The fix adds braces to the ``if``, and the file stays the code of the sample.

    Args:
        runner: Tool runner.
    """
    if not runner.available("clang-tidy"):
        pytest.skip("clang-tidy not installed (scripts/setup_tools.sh)")
    code = "vector<int> f(vector<int> v) {\n    if (v.size() == 0) return v;\n    return v;\n}\n"
    ctx = AttackContext(
        rng=random.Random(0), problem=_problem("cpp"), parsers=default_parsers(), tools=runner
    )
    (out,) = make_attack("T1.2", {}).apply_many([code], Language.CPP, [ctx])
    assert out.status is AttackStatus.APPLIED, out.detail
    assert out.code.startswith("vector<int> f(")
