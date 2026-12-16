"""Counting of code lines (SPEC §10.3, ADR-004).

A row counts if it contains at least one leaf node that is not a comment; a leaf that spans
several rows (for example a string) counts for every row it covers. In Python the docstrings
are excluded: a string that is the first statement of a module, a class or a function. Empty
rows contain no leaf and so do not count.

The rule is calibrated on the values of the protocol: HumanEval+ 5.1 ± 4.4 (region of the
canonical solution, parsed together with the prompt) and MBPP+ 4.0 ± 3.7 (whole canonical
solution).

Attributes:
    _PY_SCOPES: Python node types whose first statement may be a docstring.
"""

from __future__ import annotations

from tree_sitter import Node

from bench.domain.enums import Language
from bench.lang.parsers import COMMENT_TYPES, ParserService, default_parsers

_PY_SCOPES = frozenset({"module", "function_definition", "class_definition"})


def _first_statement_string(block: Node) -> Node | None:
    """Returns the docstring statement of a Python block, if there is one.

    Comments before the first statement are skipped.

    Args:
        block: Module node or body of a function or class.

    Returns:
        The first statement when it is a single (possibly concatenated) string, otherwise
        ``None``.
    """
    for child in block.named_children:
        if child.type in COMMENT_TYPES:
            continue
        if (
            child.type == "expression_statement"
            and child.named_child_count == 1
            and child.named_children[0].type in {"string", "concatenated_string"}
        ):
            return child
        return None
    return None


def _python_docstrings(root: Node) -> set[int]:
    """Collects the docstring nodes of a Python tree.

    Args:
        root: Root of the syntax tree.

    Returns:
        The ids of the docstring nodes of the module, classes and functions in the tree.
    """
    found: set[int] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in _PY_SCOPES:
            block = node if node.type == "module" else node.child_by_field_name("body")
            if block is not None:
                doc = _first_statement_string(block)
                if doc is not None:
                    found.add(doc.id)
        stack.extend(node.children)
    return found


def code_rows(root: Node, lang: Language) -> set[int]:
    """Returns the rows that contain at least one code leaf in a subtree.

    Comments, missing nodes, empty leaves and (in Python) docstrings do not count.

    Args:
        root: Root of the subtree.
        lang: Language of the tree.

    Returns:
        The 0-based indices of the code rows.
    """
    skip = _python_docstrings(root) if Language(lang) is Language.PYTHON else set()
    rows: set[int] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node.id in skip or node.type in COMMENT_TYPES or node.is_missing:
            continue
        if node.child_count == 0:
            if node.end_byte > node.start_byte:
                rows.update(range(node.start_point[0], node.end_point[0] + 1))
            continue
        stack.extend(node.children)
    return rows


def count_code_lines(
    code: str,
    lang: Language,
    *,
    start_line: int = 0,
    parsers: ParserService | None = None,
) -> int:
    """Counts the code lines, only among the rows with index ``>= start_line``.

    Args:
        code: Source code (to count only the generated part: prompt plus solution).
        lang: Language of ``code``.
        start_line: First row to count (for example the number of rows of the prompt).
        parsers: Parser service (default: the shared one).

    Returns:
        The number of code lines from ``start_line`` on.
    """
    tree = (parsers or default_parsers()).parse(code, lang)
    return sum(1 for row in code_rows(tree.root_node, lang) if row >= start_line)


def prompt_line_count(prompt: str) -> int:
    """Counts the rows taken entirely by the prompt.

    Args:
        prompt: Text of the prompt.

    Returns:
        The number of newlines of the prompt: the solution starts at this row.
    """
    return prompt.count("\n")
