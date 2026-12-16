"""Tests of the single rule for extracting the code (SPEC §10.6, D4).

Attributes:
    HE_PROMPT: HumanEval-style prompt of ``add``.
    HE: HumanEval+ problem with prompt ``HE_PROMPT``.
    MBPP: MBPP+ problem, whose prompt is only a description.
    X: Code extractor under test.
"""

from __future__ import annotations

import pytest

from bench.domain.enums import Language
from bench.domain.models import Problem
from bench.generation.code_extractor import FencedCodeExtractor, defines

HE_PROMPT = 'def add(a, b):\n    """Somma."""\n'


def _problem(dataset: str, lang: Language, prompt: str, entry: str) -> Problem:
    """Builds a minimal L1 dev problem.

    Args:
        dataset: Dataset of the problem.
        lang: Language of the problem.
        prompt: Prompt text.
        entry: Entry point.

    Returns:
        The problem.
    """
    return Problem(
        problem_key="humaneval/0",
        dataset=dataset,
        level="L1",  # type: ignore[arg-type]
        language=lang,
        split="dev",  # type: ignore[arg-type]
        prompt_text=prompt,
        entry_point=entry,
        canonical_solution=None,
        test_ref=None,
        contamination_risk=False,
        loc_to_generate=None,
    )


HE = _problem("humanevalplus", Language.PYTHON, HE_PROMPT, "add")
MBPP = _problem("mbppplus", Language.PYTHON, '"""\nWrite add.\n"""\n', "add")
X = FencedCodeExtractor()


def test_tagged_block_wins() -> None:
    """Checks that a block tagged with the language wins over other blocks."""
    raw = "Here:\n```text\nnot code\n```\n```python\ndef add(a, b):\n    return a + b\n```\nBye"
    assert X.extract(raw, HE) == ("def add(a, b):\n    return a + b\n", True)


def test_alias_tag_and_untagged_block() -> None:
    """Checks that an alias of the language tag and an untagged block are accepted."""
    assert X.extract("```py\ndef add(a, b): return a+b\n```", HE)[1]
    code, ok = X.extract("```\ndef add(a, b):\n    return 0\n```", HE)
    assert ok and code.startswith("def add")


def test_other_language_block_is_skipped() -> None:
    """Checks that a block tagged with another language is skipped."""
    raw = "```java\nclass A {}\n```\n```\ndef add(a, b):\n    return 1\n```"
    assert X.extract(raw, HE)[0].startswith("def add")


def test_truncated_block_is_accepted() -> None:
    """Checks that a block without its closing fence is accepted."""
    raw = "Sure:\n```python\ndef add(a, b):\n    return a +"
    code, ok = X.extract(raw, HE)
    assert ok and code.startswith("def add")


def test_plain_text_only_if_valid_code() -> None:
    """Checks that text without fences is taken only if it is valid code."""
    assert X.extract("def add(a, b):\n    return a + b", HE)[1]
    assert X.extract("I cannot solve this, sorry (", HE) == ("", False)
    assert X.extract("", HE) == ("", False)


def test_prompt_prepended_for_function_completion() -> None:
    """Checks that the prompt is prepended when the output completes the function body."""
    raw = "```python\n    return a + b\n```"
    code, ok = X.extract(raw, HE)
    assert ok
    assert code == HE_PROMPT + "    return a + b\n"


def test_no_prepend_for_mbpp() -> None:
    """Checks that the prompt is never prepended for MBPP."""
    code, ok = X.extract("```python\nresult = 1\n```", MBPP)
    assert ok and code == "result = 1\n"


@pytest.mark.parametrize(
    ("lang", "code", "entry"),
    [
        (Language.PYTHON, "def has_x(a):\n    return a\n", "has_x"),
        (Language.JAVA, "class Solution {\n  public int hasX(int a) { return a; }\n}", "hasX"),
        (
            Language.CPP,
            "#include <vector>\nbool has_x(std::vector<int> v){ return true; }",
            "has_x",
        ),
        (Language.JAVASCRIPT, "const hasX = (a) => {\n  return a;\n};", "hasX"),
        (Language.JAVASCRIPT, "function hasX(a) { return a; }", "hasX"),
    ],
)
def test_defines_entry_point(lang: Language, code: str, entry: str) -> None:
    """Checks that ``defines`` finds the entry point and not another name.

    Args:
        lang: Language of the code.
        code: Code that defines ``entry``.
        entry: Entry point.
    """
    assert defines(code, lang, entry)
    assert not defines(code, lang, entry + "Other")


def test_hep_java_body_only_gets_prompt() -> None:
    """Checks that a HumanEvalPack Java output with only the body gets the prompt prepended."""
    prompt = "import java.util.*;\nclass Solution {\n    public int f(int a) {\n"
    problem = _problem("humanevalpack", Language.JAVA, prompt, "f")
    code, ok = X.extract("```java\n        return a;\n    }\n}\n```", problem)
    assert ok and code.startswith(prompt)
