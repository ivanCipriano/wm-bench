"""tree-sitter parsers for the four languages of the benchmark (SPEC §20, ADR-005).

The grammars are pinned to versions compatible with ``tree-sitter==0.22.3`` (required by
codebleu 0.7.0): their ``language()`` returns an integer and their ABI is at most 14.

Attributes:
    GRAMMAR_MODULES: Python module of the tree-sitter grammar of each language.
    COMMENT_TYPES: Node types of comments in the four grammars (Java distinguishes line and
        block comments).
"""

from __future__ import annotations

import importlib
from functools import cache

from tree_sitter import Language as TSLanguage
from tree_sitter import Node, Parser, Tree

from bench.domain.enums import Language

GRAMMAR_MODULES: dict[Language, str] = {
    Language.PYTHON: "tree_sitter_python",
    Language.JAVA: "tree_sitter_java",
    Language.CPP: "tree_sitter_cpp",
    Language.JAVASCRIPT: "tree_sitter_javascript",
}

COMMENT_TYPES: frozenset[str] = frozenset({"comment", "line_comment", "block_comment"})


@cache
def ts_language(lang: Language) -> TSLanguage:
    """Returns the tree-sitter ``Language`` of a benchmark language (cached).

    Args:
        lang: Benchmark language.

    Returns:
        The tree-sitter language built from the grammar module of ``lang``.
    """
    module = importlib.import_module(GRAMMAR_MODULES[Language(lang)])
    return TSLanguage(module.language())


class ParserService:
    """Cache of tree-sitter parsers, one per language, created on first use."""

    def __init__(self) -> None:
        """Initializes an empty cache of parsers."""
        self._parsers: dict[Language, Parser] = {}

    def parser(self, lang: Language) -> Parser:
        """Returns the parser of a language, creating it on the first request.

        Args:
            lang: Benchmark language.

        Returns:
            The cached parser of ``lang``.
        """
        lang = Language(lang)
        if lang not in self._parsers:
            self._parsers[lang] = Parser(ts_language(lang))
        return self._parsers[lang]

    def parse(self, code: str, lang: Language) -> Tree:
        """Parses source code.

        Args:
            code: Source code.
            lang: Language of ``code``.

        Returns:
            The syntax tree of ``code`` (encoded as UTF-8).
        """
        return self.parser(lang).parse(code.encode("utf-8"))

    def has_error(self, code: str, lang: Language) -> bool:
        """Tells whether source code has syntax errors.

        Args:
            code: Source code.
            lang: Language of ``code``.

        Returns:
            ``True`` if the syntax tree contains ``ERROR`` or missing nodes.
        """
        return self.parse(code, lang).root_node.has_error


@cache
def default_parsers() -> ParserService:
    """Returns the parser service shared by the whole process.

    Returns:
        The same ``ParserService`` at every call.
    """
    return ParserService()


def iter_nodes(root: Node) -> list[Node]:
    """Lists all the nodes of a subtree in depth-first (pre-order) order.

    Args:
        root: Root of the subtree.

    Returns:
        ``root`` and all its descendants, each node before its children, children left to right.
    """
    out: list[Node] = []
    stack = [root]
    while stack:
        node = stack.pop()
        out.append(node)
        stack.extend(reversed(node.children))
    return out
