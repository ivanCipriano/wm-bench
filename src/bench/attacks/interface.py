"""Entry function kept, renamed or missing in an attacked sample (M11).

Decision of the user of 28 October 2026 on T3.1.

The LLM rewrites (T2.2, T3.1) can rename the function of the problem, even if the prompt forbids
it. The rule D4 (``bench.generation.code_extractor``) then does not find the ``entry_point`` and,
for the function-completion datasets, puts the prompt in front: the final code is prompt +
rewrite, with the original signature open and the rewritten file inside its body. The sample
does not compile (Java, C++) or the entry function contains only the docstring (Python).

:func:`entry_status` classifies the final code **without** the raw output of the model (T2.2
does not keep it), so the same measure applies to T2.2 and T3.1:

- ``kept``: the entry function is there;
- ``renamed``: it is missing, and the rewritten code defines other functions (the new name is
  the first one that does not appear in the original code, ``main`` excluded);
- ``missing``: it is missing and there is no other function.

Recognising the prepended prompt (completion dataset, code that starts with the prompt):

- the rest after the prompt does not define the ``entry_point``;
- Java, C++, JavaScript: the code has syntax errors (a rewrite that repeats the prompt verbatim
  and goes on with the body is instead a valid program);
- Python: the entry function contains only docstrings, comments or ``pass``, and the rest starts
  in column 0 (a file, not an indented body).

It is a heuristic: a rewrite that repeats the prompt, has a syntax error and defines helper
functions in the body would be ``renamed``.

Attributes:
    KEPT: Status of a kept entry function.
    RENAMED: Status of a renamed entry function.
    MISSING: Status of a missing entry function.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from tree_sitter import Node

from bench.domain.enums import Language
from bench.domain.models import Problem
from bench.generation.code_extractor import PREPEND_PROMPT_DATASETS, _function_name, defines
from bench.lang.functions import FUNCTION_TYPES
from bench.lang.parsers import ParserService, default_parsers

KEPT, RENAMED, MISSING = "kept", "renamed", "missing"
_NOT_NAMES = frozenset({"main"})


@dataclass(frozen=True)
class EntryStatus:
    """Outcome for a sample.

    Attributes:
        status: ``kept``, ``renamed`` or ``missing``.
        new_name: New name, only for ``renamed``.
    """

    status: str
    new_name: str | None = None


def function_names(code: str, lang: Language, parsers: ParserService | None = None) -> list[str]:
    """Returns the names of the defined functions and methods, in order of appearance.

    Args:
        code: Code.
        lang: Language.
        parsers: Parser service; ``None`` uses the default one.

    Returns:
        The names, without repetitions.
    """
    root = (parsers or default_parsers()).parse(code, lang).root_node
    types = FUNCTION_TYPES[Language(lang)]
    found: list[tuple[int, str]] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in types:
            name = _function_name(node, lang)
            if name is not None:
                found.append((node.start_byte, name))
        stack.extend(node.children)
    out: list[str] = []
    for _, name in sorted(found):
        if name not in out:
            out.append(name)
    return out


def _python_stub(code: str, entry: str, parsers: ParserService) -> bool:
    """Tells whether the Python entry function contains only docstrings, comments or ``pass``.

    Args:
        code: Python code.
        entry: Name of the entry function.
        parsers: Parser service.

    Returns:
        ``True`` if the function is such a stub; ``False`` if it is not found.
    """
    stack = [parsers.parse(code, Language.PYTHON).root_node]
    while stack:
        node: Node = stack.pop()
        if node.type == "function_definition" and _function_name(node, Language.PYTHON) == entry:
            body = node.child_by_field_name("body")
            if body is None:
                return True
            for child in body.named_children:
                if child.type in ("comment", "pass_statement"):
                    continue
                if child.type == "expression_statement" and all(
                    c.type == "string" for c in child.named_children
                ):
                    continue
                return False
            return True
        stack.extend(node.children)
    return False


def _prompt(problem: Problem) -> str:
    """Returns the prompt of a problem, ending with a newline.

    Args:
        problem: Problem.

    Returns:
        The prompt.
    """
    text = problem.prompt_text
    return text if text.endswith("\n") else text + "\n"


def entry_status(
    code: str, problem: Problem, original: str = "", parsers: ParserService | None = None
) -> EntryStatus:
    """Classifies the entry function in the attacked code.

    Args:
        code: Attacked code.
        problem: Problem.
        original: Original code, to choose the new name.
        parsers: Parser service; ``None`` uses the default one.

    Returns:
        The status; ``kept`` if the problem has no entry point or the code is empty.
    """
    entry = problem.entry_point
    if not entry or not code.strip():
        return EntryStatus(KEPT)
    lang = Language(problem.language)
    parsers = parsers or default_parsers()
    prompt = _prompt(problem)
    rewritten = code
    if problem.dataset in PREPEND_PROMPT_DATASETS and code.startswith(prompt):
        rest = code[len(prompt) :]
        if defines(rest, lang, entry, parsers):
            return EntryStatus(KEPT)
        if lang is Language.PYTHON:
            first = next((x for x in rest.splitlines() if x.strip()), "")
            prepended = _python_stub(code, entry, parsers) and not first[:1].isspace()
        else:
            prepended = parsers.has_error(code, lang)
        if not prepended:
            return EntryStatus(KEPT)
        rewritten = rest
    elif defines(code, lang, entry, parsers):
        return EntryStatus(KEPT)
    before = set(function_names(original, lang, parsers)) if original.strip() else set()
    names = [n for n in function_names(rewritten, lang, parsers) if n not in _NOT_NAMES | {entry}]
    if not names:
        return EntryStatus(MISSING)
    fresh = [n for n in names if n not in before]
    return EntryStatus(RENAMED, (fresh or names)[0])


def pass_failures(
    samples: Iterable[Mapping[Any, Any]],
    exec_status: Mapping[str, str],
    problems: Mapping[str, Problem],
    parsers: ParserService | None = None,
) -> dict[str, int]:
    """Counts the attacked samples that fail the tests, by status of the entry function.

    Failures of Pass@1, all attack statuses, divided into ``renamed``, ``missing`` and
    ``other``. Only the ``APPLIED`` samples can have lost the function.

    Args:
        samples: Rows with ``sample_id``, ``problem_key``, ``code`` and ``attack_status``.
        exec_status: Execution status by ``sample_id``.
        problems: Problems by ``problem_key``.
        parsers: Parser service; ``None`` uses the default one.

    Returns:
        ``n``, ``failed``, ``renamed``, ``missing`` and ``other``.
    """
    parsers = parsers or default_parsers()
    out = {"n": 0, "failed": 0, RENAMED: 0, MISSING: 0, "other": 0}
    for row in samples:
        out["n"] += 1
        if exec_status.get(str(row["sample_id"])) == "PASSED":
            continue
        out["failed"] += 1
        state = KEPT
        if str(row["attack_status"]) == "APPLIED":
            problem = problems[str(row["problem_key"])]
            state = entry_status(str(row["code"] or ""), problem, parsers=parsers).status
        out["other" if state == KEPT else state] += 1
    return out
