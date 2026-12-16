"""Frequency lists of the initials of the identifiers for PromptMark (SPEC §9.4, D8).

PromptMark chooses the green list among the most frequent initials of the identifiers of human
code and estimates the expected rate γ from the same frequencies. The repository computes them on
HumanEval and MBPP (evaluation data); here functions **disjoint** from the negatives are used:
the training split of CodeSearchNet Python (D8). Python only, because PromptMark applies only to
Python (audit).

The procedure replicates that of the authors (``scripts/utils/calculate_gamma_for_code.ipynb``):
for each program the **unique** identifiers of all the categories collected by ``CodeNavigator``
(classes, functions, public and non-public variables), excluding builtins and common names, with
the first alphabetic letter in lower case; the counts are summed over the whole corpus. The file
format is that of the repository (``letter_freqs``, ``total_identifiers``).

Attributes:
    COMMON_STD_METHODS: Common names, copied from PromptMark
        (``shared_utils.COMMON_STD_METHODS``, the same in the notebook).
    BUILTIN_NAMES: Builtins plus the common names.
"""

from __future__ import annotations

import ast
import builtins
import string
import textwrap
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict

COMMON_STD_METHODS = frozenset(
    {
        "self", "re", "cls", "append", "join", "dummy_function", "find", "kwargs",
        "args", "range", "print", "len", "dict", "list", "str", "int", "float",
        "set", "tuple", "os", "np", "subprocess", "now", "today", "timedelta",
        "strptime", "date", "time", "datetime", "logging", "log", "info", "debug",
        "error", "warning", "exception", "lower", "upper", "strip", "split",
        "replace", "endswith", "startswith", "extend", "insert", "remove", "pop",
        "sort", "clear", "keys", "values", "items", "get", "update", "copy",
        "format", "count", "index",
    }
)  # fmt: skip
BUILTIN_NAMES = frozenset(dir(builtins)) | COMMON_STD_METHODS


class LetterFrequencies(BaseModel):
    """Frequency list (format of the repository plus the provenance).

    Attributes:
        letter_freqs: Count of each initial.
        total_identifiers: Total identifiers counted.
        n_programs: Programs with at least one identifier.
        n_skipped: Programs skipped (empty or not parsing).
        source: Description of the corpus.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    letter_freqs: dict[str, int]
    total_identifiers: int
    n_programs: int
    n_skipped: int
    source: str


class _Navigator(ast.NodeVisitor):
    """``CodeNavigator`` of PromptMark (only the collection of the identifiers).

    Attributes:
        public_classes: Public classes.
        non_public_classes: Non-public classes.
        public_funcs: Public functions, and attributes of ``self``.
        non_public_funcs: Non-public functions.
        public_vars: Upper-case assigned names.
        non_public_vars: Other names, parameters and attributes.
    """

    def __init__(self) -> None:
        """Initializes the empty sets."""
        self.public_classes: set[str] = set()
        self.non_public_classes: set[str] = set()
        self.public_funcs: set[str] = set()
        self.non_public_funcs: set[str] = set()
        self.public_vars: set[str] = set()
        self.non_public_vars: set[str] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        """Collects a function (dunders excluded) and its parameters.

        Args:
            node: Function node.
        """
        name = node.name
        if name.startswith("__") and name.endswith("__"):
            pass
        elif name.startswith("_"):
            self.non_public_funcs.add(name)
        else:
            self.public_funcs.add(name)
        for arg in node.args.args:
            if arg.arg not in BUILTIN_NAMES:
                self.non_public_vars.add(arg.arg)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:  # noqa: N802
        """Collects a class, also as a variable.

        Args:
            node: Class node.
        """
        if node.name.startswith("_"):
            self.non_public_classes.add(node.name)
        else:
            self.public_classes.add(node.name)
        self.non_public_vars.add(node.name)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
        """Collects the assigned names: upper case as public, the others as non-public.

        Args:
            node: Assignment node.
        """
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id not in BUILTIN_NAMES:
                if target.id.isupper():
                    self.public_vars.add(target.id)
                else:
                    self.non_public_vars.add(target.id)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:  # noqa: N802
        """Collects an attribute: of ``self`` as a public function, otherwise as a variable.

        Args:
            node: Attribute node.
        """
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            if node.attr not in BUILTIN_NAMES and node.attr not in COMMON_STD_METHODS:
                self.public_funcs.add(node.attr)
        elif node.attr not in BUILTIN_NAMES and node.attr not in COMMON_STD_METHODS:
            self.non_public_vars.add(node.attr)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:  # noqa: N802
        """Collects a name as a non-public variable.

        Args:
            node: Name node.
        """
        if node.id not in BUILTIN_NAMES:
            self.non_public_vars.add(node.id)
        self.generic_visit(node)


def identifiers(code: str) -> set[str] | None:
    """Returns the valid identifiers of a program.

    Args:
        code: Python code (dedented before parsing).

    Returns:
        The identifiers without builtins and common names, or ``None`` if it does not parse.
    """
    try:
        tree = ast.parse(textwrap.dedent(code))
    except (SyntaxError, ValueError):
        return None
    nav = _Navigator()
    nav.visit(tree)
    found = (
        nav.public_classes
        | nav.non_public_classes
        | nav.non_public_funcs
        | nav.non_public_vars
        | nav.public_funcs
        | nav.public_vars
    )
    return {i for i in found if i not in COMMON_STD_METHODS and i not in BUILTIN_NAMES}


def initial(identifier: str) -> str | None:
    """Returns the first alphabetic letter in lower case, as the notebook of the authors does.

    Args:
        identifier: Identifier.

    Returns:
        The letter, or ``None`` if there is none.
    """
    for char in identifier:
        if char.isalpha():
            return char.lower()
    return None


def letter_frequencies(codes: Iterable[Any], source: str) -> LetterFrequencies:
    """Counts the initials of the unique identifiers of each program of the corpus.

    Args:
        codes: Programs; non-strings and empty ones are skipped.
        source: Description of the corpus.

    Returns:
        The frequency list.
    """
    counts = dict.fromkeys(string.ascii_lowercase, 0)
    total = programs = skipped = 0
    for code in codes:
        if not isinstance(code, str) or not code.strip():
            skipped += 1
            continue
        found = identifiers(code)
        if found is None:
            skipped += 1
            continue
        letters = [c for c in (initial(i) for i in found) if c is not None]
        if not letters:
            continue
        programs += 1
        total += len(letters)
        for letter in letters:
            if letter in counts:
                counts[letter] += 1
    return LetterFrequencies(
        letter_freqs=counts,
        total_identifiers=total,
        n_programs=programs,
        n_skipped=skipped,
        source=source,
    )
