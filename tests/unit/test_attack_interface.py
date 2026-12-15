"""Entry function kept, renamed or missing (``bench.attacks.interface``).

The cases are those seen in T3.1 on STONE (``M11_t3_1_stone_java_regressions.txt``,
``..._cpp_regressions.txt``).

Attributes:
    JAVA_PROMPT: HumanEvalPack Java prompt that ends with the signature of ``intersperse``.
    JAVA_BODY: Body that completes ``JAVA_PROMPT``.
    JAVA_RENAMED_FILE: Whole Java file with the entry function renamed to
        ``intersperseNumbers``.
    CPP_PROMPT: HumanEvalPack C++ prompt that ends with the signature of ``sum_to_n``.
    CPP_CLASS: C++ file with the function inside a class, under another name.
    PY_PROMPT: Python prompt of ``add``.
    JAVA: Java problem with entry point ``intersperse``.
    CPP: C++ problem with entry point ``sum_to_n``.
    PY: HumanEval+ Python problem with entry point ``add``.
"""

from __future__ import annotations

import pytest

from bench.attacks.interface import (
    KEPT,
    MISSING,
    RENAMED,
    entry_status,
    function_names,
    pass_failures,
)
from bench.domain.enums import Language
from bench.domain.models import Problem

JAVA_PROMPT = """import java.util.*;
import java.lang.*;

class Solution {
    /**
    Insert a number 'delimeter' between every two consecutive elements.
     */
    public List<Integer> intersperse(List<Integer> numbers, int delimiter) {
"""
JAVA_BODY = """        List<Integer> result = new ArrayList<>();
        for (int i = 0; i < numbers.size(); i++) {
            result.add(numbers.get(i));
        }
        return result;
    }
}
"""
JAVA_RENAMED_FILE = """import java.util.*;
import java.lang.*;

class Solution {
    public List<Integer> intersperseNumbers(List<Integer> numbers, int delimiter) {
        return numbers;
    }
}
"""
CPP_PROMPT = "#include<stdio.h>\nusing namespace std;\nint sum_to_n(int n){\n"
CPP_CLASS = """#include<iostream>

class SumNumbers {
public:
  int sum(int n) {
    return n;
  }
};

int main() {
  return 0;
}
"""
PY_PROMPT = 'def add(x: int, y: int) -> int:\n    """Add two numbers."""\n'


def problem(lang: Language, prompt: str, entry: str, dataset: str = "humanevalpack") -> Problem:
    """Builds a minimal L1 test problem.

    Args:
        lang: Language of the problem.
        prompt: Prompt text.
        entry: Name of the entry function.
        dataset: Dataset of the problem, also used in its key.

    Returns:
        The problem.
    """
    return Problem(
        problem_key=f"{dataset}/0",
        dataset=dataset,
        level="L1",
        language=lang,
        split="test",
        prompt_text=prompt,
        entry_point=entry,
        canonical_solution=None,
        test_ref=None,
        contamination_risk=False,
        loc_to_generate=None,
    )


JAVA = problem(Language.JAVA, JAVA_PROMPT, "intersperse")
CPP = problem(Language.CPP, CPP_PROMPT, "sum_to_n")
PY = problem(Language.PYTHON, PY_PROMPT, "add", dataset="humanevalplus")


@pytest.mark.parametrize(
    ("prob", "code", "status", "name"),
    [
        (JAVA, JAVA_PROMPT + JAVA_BODY, KEPT, None),
        (JAVA, JAVA_RENAMED_FILE.replace("intersperseNumbers", "intersperse"), KEPT, None),
        (JAVA, JAVA_PROMPT + JAVA_RENAMED_FILE, RENAMED, "intersperseNumbers"),
        (CPP, CPP_PROMPT + "    return n;\n}\n", KEPT, None),
        (CPP, CPP_PROMPT + CPP_CLASS, RENAMED, "sum"),
        (PY, PY_PROMPT + "    return x + y\n", KEPT, None),
        (PY, PY_PROMPT + "def plus(x, y):\n    return x + y\n", RENAMED, "plus"),
        (PY, PY_PROMPT + "x = 1\n", MISSING, None),
    ],
)
def test_entry_status(prob: Problem, code: str, status: str, name: str | None) -> None:
    """Checks the status of the entry function and its new name, if it was renamed.

    The first case repeats the prompt word for word.

    Args:
        prob: Problem.
        code: Code to check.
        status: Expected status.
        name: Expected new name, or ``None``.
    """
    got = entry_status(code, prob)
    assert (got.status, got.new_name) == (status, name)


def test_mbpp_without_prompt_and_fresh_name() -> None:
    """Checks an MBPP problem, whose prompt has no signature, against the original code.

    The new name is a function that is not in the original code: ``helper`` was already there,
    so the renamed entry is ``bar``.
    """
    mbpp = problem(Language.PYTHON, "Write a function.", "foo", dataset="mbppplus")
    original = "def helper(x):\n    return x\n\ndef foo(x):\n    return helper(x)\n"
    renamed = "def helper(x):\n    return x\n\ndef bar(x):\n    return helper(x)\n"
    assert entry_status(original, mbpp, original).status == KEPT
    assert entry_status(renamed, mbpp, original).new_name == "bar"
    assert entry_status("x = 1\n", mbpp, original).status == MISSING


def test_pass_failures_split() -> None:
    """Checks how ``pass_failures`` splits the failed samples by status of the entry function.

    Of the three failed samples, only the one with an applied attack and a renamed entry is
    counted as renamed; the other two (entry kept, attack failed with ``TOOL_ERROR``) count as
    other failures.
    """
    rows = [
        {"sample_id": "a", "problem_key": "j", "code": JAVA_PROMPT + JAVA_BODY,
         "attack_status": "APPLIED"},
        {"sample_id": "b", "problem_key": "j", "code": JAVA_PROMPT + JAVA_RENAMED_FILE,
         "attack_status": "APPLIED"},
        {"sample_id": "c", "problem_key": "j", "code": JAVA_PROMPT + JAVA_BODY,
         "attack_status": "APPLIED"},
        {"sample_id": "d", "problem_key": "j", "code": JAVA_PROMPT + JAVA_RENAMED_FILE,
         "attack_status": "TOOL_ERROR"},
    ]  # fmt: skip
    status = {"a": "PASSED", "b": "COMPILE_ERROR", "c": "FAILED", "d": "FAILED"}
    got = pass_failures(rows, status, {"j": JAVA})
    assert got == {"n": 4, "failed": 3, RENAMED: 1, MISSING: 0, "other": 2}


def test_function_names_in_order() -> None:
    """Checks that ``function_names`` lists the C++ functions in order of appearance."""
    assert function_names(CPP_PROMPT + CPP_CLASS, Language.CPP)[:1] == ["sum_to_n"]
    assert function_names(CPP_CLASS, Language.CPP) == ["sum", "main"]
