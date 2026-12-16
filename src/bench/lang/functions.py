"""Extraction of functions and of the code lines inside functions (ADR-004).

It is used to:

- extract candidate functions from the files of The Stack (C++);
- measure the length of the negatives in the same way (``function_loc``): only the code lines
  inside the outermost functions count, so the imports, ``class Solution`` or ``#include`` of
  the canonical solutions do not weigh against the isolated functions of CodeSearchNet and
  The Stack.

Attributes:
    FUNCTION_TYPES: tree-sitter node types that count as a function, per language.
    _WRAPPERS: Wrappers ``(prefix, suffix)`` tried in order to parse an isolated function
        without errors, per language.
"""

from __future__ import annotations

from dataclasses import dataclass

from tree_sitter import Node

from bench.domain.enums import Language
from bench.lang.line_counter import code_rows
from bench.lang.parsers import ParserService, default_parsers

FUNCTION_TYPES: dict[Language, frozenset[str]] = {
    Language.PYTHON: frozenset({"function_definition"}),
    Language.JAVA: frozenset({"method_declaration", "constructor_declaration"}),
    Language.CPP: frozenset({"function_definition"}),
    Language.JAVASCRIPT: frozenset(
        {
            "function_declaration",
            "generator_function_declaration",
            "function_expression",
            "function",
            "arrow_function",
            "method_definition",
        }
    ),
}

_WRAPPERS: dict[Language, tuple[tuple[str, str], ...]] = {
    Language.PYTHON: (("", ""),),
    Language.JAVA: (("", ""), ("class __Wrapper__ {\n", "\n}")),
    Language.CPP: (("", ""), ("struct __Wrapper__ {\n", "\n};")),
    Language.JAVASCRIPT: (("", ""), ("(", ")"), ("class __Wrapper__ {\n", "\n}")),
}


@dataclass(frozen=True)
class ExtractedFunction:
    """Function extracted from a source file.

    Attributes:
        code: Text of the function.
        start_line: Row where the function starts in the source (0-based).
        loc: Number of code lines of the function.
    """

    code: str
    start_line: int
    loc: int


def outermost_functions(root: Node, lang: Language) -> list[Node]:
    """Returns the function nodes that are not inside other functions.

    Args:
        root: Root of the syntax tree to search.
        lang: Language of the tree.

    Returns:
        The outermost function nodes, in source order.
    """
    types = FUNCTION_TYPES[Language(lang)]
    found: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type in types:
            found.append(node)
            continue
        stack.extend(reversed(node.children))
    return found


def function_loc(code: str, lang: Language, parsers: ParserService | None = None) -> int:
    """Counts the code lines inside the outermost functions.

    Args:
        code: Source code.
        lang: Language of ``code``.
        parsers: Parser service (default: the shared one).

    Returns:
        The number of code lines inside the outermost functions, or of the whole source if it
        has no function.
    """
    root = (parsers or default_parsers()).parse(code, lang).root_node
    functions = outermost_functions(root, lang)
    if not functions:
        return len(code_rows(root, lang))
    rows: set[int] = set()
    for fn in functions:
        rows |= code_rows(fn, lang)
    return len(rows)


def parse_standalone(
    code: str, lang: Language, parsers: ParserService | None = None
) -> tuple[str, str] | None:
    """Finds the wrapper with which an isolated function parses without errors.

    The wrappers of each language are tried in order: none, then (Java, C++, JavaScript) a
    class or struct around the function, and (JavaScript) parentheses.

    Args:
        code: Code of the isolated function.
        lang: Language of ``code``.
        parsers: Parser service (default: the shared one).

    Returns:
        The wrapper as ``(prefix, suffix)``, or ``None`` if no wrapper removes the errors.
    """
    service = parsers or default_parsers()
    for prefix, suffix in _WRAPPERS[Language(lang)]:
        if not service.has_error(prefix + code + suffix, lang):
            return prefix, suffix
    return None


def standalone_function_loc(
    code: str, lang: Language, parsers: ParserService | None = None
) -> int | None:
    """Computes ``function_loc`` of an isolated function, inside its wrapper.

    Args:
        code: Code of the isolated function.
        lang: Language of ``code``.
        parsers: Parser service (default: the shared one).

    Returns:
        The number of code lines, or ``None`` if the function does not parse without errors.
    """
    wrapper = parse_standalone(code, lang, parsers)
    if wrapper is None:
        return None
    return function_loc(wrapper[0] + code + wrapper[1], lang, parsers)


def extract_functions(
    source: str, lang: Language, parsers: ParserService | None = None
) -> list[ExtractedFunction]:
    """Extracts the outermost functions of a source file.

    Functions with syntax errors are skipped.

    Args:
        source: Source code.
        lang: Language of ``source``.
        parsers: Parser service (default: the shared one).

    Returns:
        The extracted functions, in source order.
    """
    root = (parsers or default_parsers()).parse(source, lang).root_node
    data = source.encode("utf-8")
    out: list[ExtractedFunction] = []
    for fn in outermost_functions(root, lang):
        if fn.has_error:
            continue
        text = data[fn.start_byte : fn.end_byte].decode("utf-8", errors="replace")
        out.append(ExtractedFunction(text, fn.start_point[0], len(code_rows(fn, lang))))
    return out
