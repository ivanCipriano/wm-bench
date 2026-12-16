"""Eligible sites of PromptMark: identifiers chosen freely by the model (audit §10).

Decision of the user of 8 October 2026: for every sample, count how many identifiers of the code
the model chose freely, that is the identifiers that the detection scores (``CodeNavigator``:
unique non-public ones, excluding ``self`` and ``cls``) and that do **not** already appear in the
prompt of the problem (signature and docstring of HumanEval+, text and example asserts of
MBPP+). Compatible with Python 3.9.
"""

from __future__ import annotations

import ast
import re
import textwrap
from typing import Any, Optional, Set

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BLOCK = re.compile(r"^```[^\n`]*\n(.*?)^```", re.DOTALL | re.MULTILINE)


def prompt_block(user_message: str) -> str:
    """Returns the problem inside the user message of the framework: the last fenced block.

    Only fences at the start of a line count, because the text of the template also names the
    fence in the middle of a sentence ("in a single ```python code block").

    Args:
        user_message: User message of the framework.

    Returns:
        The content of the last fenced block, or the whole message when there is no block (this
        does not happen with the L1 templates).
    """
    blocks = _BLOCK.findall(user_message)
    return blocks[-1] if blocks else user_message


def evaluated_identifiers(code: str, navigator: Any) -> Optional[Set[str]]:
    """Returns the identifiers scored by the detection of PromptMark.

    Args:
        code: Code to analyse.
        navigator: Class ``CodeNavigator`` of the repository.

    Returns:
        The non-public class, function and variable names, without ``self`` and ``cls``; or
        ``None`` if the code cannot be parsed.
    """
    try:
        tree = ast.parse(textwrap.dedent(code))
    except SyntaxError:
        return None
    nav = navigator()
    nav.visit(tree)
    tokens = nav.non_public_classes | nav.non_public_funcs | nav.non_public_vars
    return {t for t in tokens if t not in {"self", "cls"}}


def free_identifiers(code: str, user_message: str, navigator: Any) -> Optional[int]:
    """Counts the scored identifiers that do not already appear in the prompt of the problem.

    Args:
        code: Code to analyse.
        user_message: User message of the framework.
        navigator: Class ``CodeNavigator`` of the repository.

    Returns:
        The number of free identifiers, or ``None`` if the code cannot be parsed.
    """
    found = evaluated_identifiers(code, navigator)
    if found is None:
        return None
    given = set(_WORD.findall(prompt_block(user_message)))
    return len(found - given)
