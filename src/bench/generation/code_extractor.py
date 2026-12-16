"""Extraction of the code from the chat output (SPEC §10.6, D4; ADR-006).

The same rule applies to the baseline and to all the generation-time methods:

1. the first closed fenced block with the tag of the expected language (aliases included);
   otherwise the first closed block without a tag; otherwise a block opened and never closed
   (output truncated by ``max_new_tokens``), with the expected tag or without a tag; otherwise
   the whole text, if it is not empty and parses without errors;
2. for the function-completion datasets (HumanEval+, HumanEvalPack; in L3 CodeSearchNet and
   The Stack, ADR-016), if the code does not define the ``entry_point``, the prompt of the
   dataset is put in front; not for MBPP+, because its prompt is only text;
3. if nothing is found: ``code=""`` and ``extraction_ok=False``.

For CodeSearchNet Python the extracted code loses its common indentation (``textwrap.dedent``)
before step 2 and any later analysis (ADR-016).

Attributes:
    LANGUAGE_TAGS: Fence tags accepted for each language.
    DEDENT_DATASETS: Datasets whose Python code is normalized with ``textwrap.dedent``
        (decision of the user of 29 October 2026: the CodeSearchNet methods are all indented,
        otherwise "unexpected indent").
    PREPEND_PROMPT_DATASETS: Function-completion datasets: if the definition is missing, the
        prompt is put in front (CodeSearchNet and The Stack for L3, ADR-016).
"""

from __future__ import annotations

import re
import textwrap
from abc import ABC, abstractmethod

from tree_sitter import Node

from bench.domain.enums import Language
from bench.domain.models import Problem
from bench.lang.functions import FUNCTION_TYPES
from bench.lang.parsers import ParserService, default_parsers

LANGUAGE_TAGS: dict[Language, frozenset[str]] = {
    Language.PYTHON: frozenset({"python", "py", "python3"}),
    Language.JAVA: frozenset({"java"}),
    Language.CPP: frozenset({"cpp", "c++", "cc", "cxx", "hpp"}),
    Language.JAVASCRIPT: frozenset({"javascript", "js", "node", "jsx"}),
}
DEDENT_DATASETS: frozenset[str] = frozenset({"codesearchnet"})
PREPEND_PROMPT_DATASETS: frozenset[str] = frozenset(
    {
        "humanevalplus",
        "humanevalpack",
        "codesearchnet",
        "thestack_cpp",
    }
)

_CLOSED = re.compile(r"```[ \t]*([^\n`]*)\n(.*?)```", re.DOTALL)
_OPEN = re.compile(r"```[ \t]*([^\n`]*)\n(.*)\Z", re.DOTALL)


class CodeExtractor(ABC):
    """Strategy of code extraction (SPEC §7.5)."""

    @abstractmethod
    def extract(self, raw_output: str, problem: Problem) -> tuple[str, bool]:
        """Extracts the code of a problem from the output of a model.

        Args:
            raw_output: Full answer of the model.
            problem: Problem of the answer.

        Returns:
            The code and whether the extraction succeeded.
        """


def _tag(info: str) -> str:
    """Returns the tag of a fence info string: its first word, in lower case, or ``""``.

    Args:
        info: Text after the opening backticks.

    Returns:
        The tag.
    """
    return info.strip().split(maxsplit=1)[0].lower() if info.strip() else ""


def _function_name(node: Node, lang: Language) -> str | None:
    """Returns the name of the function defined by a node.

    For C++ the name comes from the innermost function declarator, without the qualifiers
    before ``::``; for JavaScript an anonymous function takes the name of the variable it is
    assigned to.

    Args:
        node: Function node.
        lang: Language of the code.

    Returns:
        The name, or ``None`` if the function is anonymous.
    """
    name = node.child_by_field_name("name")
    if name is not None and name.text is not None:
        return name.text.decode("utf-8", errors="replace")
    if lang is Language.CPP:
        declarator = node.child_by_field_name("declarator")
        while declarator is not None and declarator.type != "function_declarator":
            declarator = declarator.child_by_field_name("declarator")
        inner = declarator.child_by_field_name("declarator") if declarator is not None else None
        if inner is not None and inner.text is not None:
            return inner.text.decode("utf-8", errors="replace").split("::")[-1]
        return None
    parent = node.parent
    if lang is Language.JAVASCRIPT and parent is not None and parent.type == "variable_declarator":
        var = parent.child_by_field_name("name")
        if var is not None and var.text is not None:
            return var.text.decode("utf-8", errors="replace")
    return None


def defines(
    code: str, lang: Language, entry_point: str, parsers: ParserService | None = None
) -> bool:
    """Tells whether the code defines a function or a method called ``entry_point``.

    Args:
        code: Source code.
        lang: Language of the code.
        entry_point: Name to look for.
        parsers: Parser service; ``None`` uses the default one.

    Returns:
        ``True`` if such a definition exists anywhere in the code.
    """
    root = (parsers or default_parsers()).parse(code, lang).root_node
    types = FUNCTION_TYPES[Language(lang)]
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in types and _function_name(node, lang) == entry_point:
            return True
        stack.extend(node.children)
    return False


class FencedCodeExtractor(CodeExtractor):
    """The single extraction rule (D4).

    Attributes:
        parsers: Parser service.
    """

    def __init__(self, parsers: ParserService | None = None) -> None:
        """Initializes the extractor.

        Args:
            parsers: Parser service; ``None`` uses the default one.
        """
        self.parsers = parsers or default_parsers()

    def select(self, raw_output: str, lang: Language) -> str | None:
        """Applies step 1 of the rule: chooses the code in the output.

        An odd number of fences means that the last one opens a block never closed (truncated
        output).

        Args:
            raw_output: Full answer of the model.
            lang: Expected language.

        Returns:
            The text of the chosen code, or ``None``.
        """
        tags = LANGUAGE_TAGS[Language(lang)]
        closed = [(_tag(m.group(1)), m.group(2)) for m in _CLOSED.finditer(raw_output)]
        for wanted in (lambda t: t in tags, lambda t: t == ""):
            for tag, body in closed:
                if wanted(tag) and body.strip():
                    return body
        if raw_output.count("```") % 2 == 1:
            opened = _OPEN.match(raw_output[raw_output.rfind("```") :])
            tag_ok = opened is not None and _tag(opened.group(1)) in (tags | {""})
            if opened is not None and tag_ok and opened.group(2).strip():
                return opened.group(2)
        text = raw_output.strip()
        if text and "```" not in text and not self.parsers.has_error(text, lang):
            return text + "\n"
        return None

    def extract(self, raw_output: str, problem: Problem) -> tuple[str, bool]:
        """Extracts the code of a problem from the output of a model (SPEC §10.6).

        Args:
            raw_output: Full answer of the model.
            problem: Problem of the answer.

        Returns:
            The code (possibly dedented and with the prompt in front) and ``True``, or ``""``
            and ``False`` if nothing was found.
        """
        lang = Language(problem.language)
        code = self.select(raw_output or "", lang)
        if code is None:
            return "", False
        if problem.dataset in DEDENT_DATASETS and lang is Language.PYTHON:
            code = textwrap.dedent(code)
        if (
            problem.dataset in PREPEND_PROMPT_DATASETS
            and problem.entry_point
            and not defines(code, lang, problem.entry_point, self.parsers)
        ):
            prompt = (
                problem.prompt_text
                if problem.prompt_text.endswith("\n")
                else problem.prompt_text + "\n"
            )
            code = prompt + code
        return code, True
