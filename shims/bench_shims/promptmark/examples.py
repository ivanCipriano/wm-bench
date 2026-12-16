"""Examples of the prompt used as tests in the correctness loop of PromptMark (audit §8).

Decision of the user of 7 October 2026: the loop runs **only** the examples already present in
the prompt shared by all the methods, never the evaluation tests. Compatible with Python 3.9.

- HumanEval+ (doctest examples ``>>>``): every example whose expected output is a valid Python
  expression becomes ``assert (<source>) == (<expected output>)``. The comparison by value
  tolerates differences of form (quotes, spaces) that a textual doctest comparison would report
  as errors; examples whose source is not an expression, or whose output cannot be evaluated,
  are dropped.
- MBPP+ (``assert`` lines in the docstring of the prompt): the lines as they are.
Examples in other forms (for example ``f(1) == 2`` in prose, ``➞``) are not extracted.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from typing import List

_PROMPT = re.compile(r"^(\s*)>>> ?(.*)$")
_STOP = (">>>", '"""', "'''", "```")


def _is_expression(text: str) -> bool:
    """Tells whether a text parses as a Python expression.

    Args:
        text: Text to check.

    Returns:
        True if it is a valid expression.
    """
    try:
        ast.parse(text, mode="eval")
    except SyntaxError:
        return False
    return True


def _without_comments(code: str) -> str:
    """Removes the ``#`` comments from an expression, leaving strings intact.

    It uses the Python tokenizer; there is at most one comment per line, up to the end of the
    line. A code that cannot be tokenized is returned unchanged.

    Args:
        code: Expression, possibly on several lines.

    Returns:
        The expression without comments.
    """
    if "#" not in code:
        return code
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError):
        return code
    lines = code.splitlines()
    for token in tokens:
        if token.type == tokenize.COMMENT:
            row, col = token.start
            lines[row - 1] = lines[row - 1][:col].rstrip()
    return "\n".join(lines).strip()


def doctest_examples(text: str) -> List[str]:
    """Builds assertions from the ``>>>`` examples of a text.

    Reading line by line, like doctest but tolerant: the prompt of the framework wraps the code in
    a fenced block, and the fence right after the docstring would make ``doctest.DocTestParser``
    fail (inconsistent indentation) for the whole text. The expected output is the following
    lines with the same indentation, up to an empty line, a new ``>>>``, the end of the docstring
    or a fence. A trailing comment of the example (for example ``f(x)  # note``) would close the
    line of the assertion, so it is removed (examples without comments stay unchanged).

    Args:
        text: Text of the prompt.

    Returns:
        The assertions that parse as Python.
    """
    out: List[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        match = _PROMPT.match(lines[i])
        i += 1
        if match is None:
            continue
        indent, source = match.group(1), match.group(2)
        while i < len(lines) and lines[i].startswith(indent + "..."):
            source += "\n" + lines[i][len(indent) + 3 :].lstrip(" ")
            i += 1
        want: List[str] = []
        while i < len(lines):
            line = lines[i]
            if not line.strip() or line.strip().startswith(_STOP) or not line.startswith(indent):
                break
            want.append(line[len(indent) :])
            i += 1
        expected = "\n".join(want).strip()
        source = source.strip()
        if not expected or not _is_expression(source) or not _is_expression(expected):
            continue
        test = f"assert ({_without_comments(source)}) == ({_without_comments(expected)})"
        try:
            ast.parse(test)
        except SyntaxError:
            continue
        out.append(test)
    return out


def assert_lines(text: str) -> List[str]:
    """Returns the ``assert`` lines of a text (prompt of MBPP+) that are valid Python statements.

    Args:
        text: Text of the prompt.

    Returns:
        The stripped lines.
    """
    out: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("assert "):
            continue
        try:
            ast.parse(stripped)
        except SyntaxError:
            continue
        out.append(stripped)
    return out


def prompt_examples(text: str) -> List[str]:
    """Returns the examples of a prompt, without repetitions and in the order they appear.

    Args:
        text: Text of the prompt.

    Returns:
        The doctest assertions followed by the ``assert`` lines.
    """
    seen: List[str] = []
    for test in doctest_examples(text) + assert_lines(text):
        if test not in seen:
            seen.append(test)
    return seen
