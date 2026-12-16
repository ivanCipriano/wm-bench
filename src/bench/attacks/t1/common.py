"""Common tools of the T1 attacks: points between statements, reserved names, new names.

**Points between statements** (T1.3(b), T1.5): a point is the start of a statement that is a
direct child of a block inside a function (``block`` of Python and Java, ``constructor_body``,
``compound_statement`` of C++, ``statement_block`` of JavaScript), when the statement opens its
line (only spaces before it). A new line with the same indentation is inserted there: never
inside a multi-line string, never inside an expression, never between the ``case`` of a
``switch`` without braces (they are not blocks).

Attributes:
    BLOCK_TYPES: Block node types by language.
    FUNCTION_LIKE: Functions and lambdas by language: the blocks inside these nodes are
        "inside a function".
    LINE_COMMENT: Line comment marker by language.
"""

from __future__ import annotations

import builtins
import keyword
import random
import re
import string
from dataclasses import dataclass
from functools import cache

from tree_sitter import Node

from bench.domain.enums import Language
from bench.lang.functions import FUNCTION_TYPES
from bench.lang.parsers import ParserService

BLOCK_TYPES: dict[Language, frozenset[str]] = {
    Language.PYTHON: frozenset({"block"}),
    Language.JAVA: frozenset({"block", "constructor_body"}),
    Language.CPP: frozenset({"compound_statement"}),
    Language.JAVASCRIPT: frozenset({"statement_block"}),
}
FUNCTION_LIKE: dict[Language, frozenset[str]] = {
    Language.PYTHON: FUNCTION_TYPES[Language.PYTHON] | {"lambda"},
    Language.JAVA: FUNCTION_TYPES[Language.JAVA] | {"lambda_expression"},
    Language.CPP: FUNCTION_TYPES[Language.CPP] | {"lambda_expression"},
    Language.JAVASCRIPT: FUNCTION_TYPES[Language.JAVASCRIPT],
}
LINE_COMMENT: dict[Language, str] = {
    Language.PYTHON: "#",
    Language.JAVA: "//",
    Language.CPP: "//",
    Language.JAVASCRIPT: "//",
}
_IDENT = re.compile(r"[A-Za-z_$][\w$]*")

_JAVA_RESERVED = frozenset(
    """abstract assert boolean break byte case catch char class const continue default do double
    else enum extends final finally float for goto if implements import instanceof int interface
    long native new package private protected public return short static strictfp super switch
    synchronized this throw throws transient try void volatile while true false null var record
    yield sealed permits non-sealed when module open exports requires
    String Object Math System Integer Long Double Float Boolean Character Byte Short Arrays List
    ArrayList Map HashMap Set HashSet Collections Optional Stream Collectors Iterator Comparator
    StringBuilder Exception RuntimeException Error Thread Number Void Iterable Objects""".split()
)
_CPP_RESERVED = frozenset(
    """alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t
    char16_t char32_t class compl concept const consteval constexpr constinit const_cast continue
    co_await co_return co_yield decltype default delete do double dynamic_cast else enum explicit
    export extern false float for friend goto if inline int long mutable namespace new noexcept
    not not_eq nullptr operator or or_eq private protected public register reinterpret_cast
    requires return short signed sizeof static static_assert static_cast struct switch template
    this thread_local throw true try typedef typeid typename union unsigned using virtual void
    volatile wchar_t while xor xor_eq final override main std NULL EOF assert errno stdin stdout
    stderr size_t string vector map set pair abs min max swap sort printf scanf cout cin cerr endl
    INT_MAX INT_MIN LLONG_MAX LLONG_MIN UINT_MAX FLT_MAX DBL_MAX""".split()
)
_JS_RESERVED = frozenset(
    """break case catch class const continue debugger default delete do else export extends false
    finally for function if import in instanceof let new null return super switch this throw true
    try typeof var void while with yield await async static enum implements interface package
    private protected public of get set undefined NaN Infinity arguments eval globalThis console
    require module exports process Buffer Math Object Array String Number Boolean Symbol BigInt
    JSON Promise Map Set WeakMap WeakSet Date RegExp Error TypeError RangeError parseInt
    parseFloat isNaN isFinite setTimeout setInterval clearTimeout clearInterval""".split()
)


@cache
def reserved_names(language: Language) -> frozenset[str]:
    """Returns the keywords, builtins and common global names not to use as new names.

    Args:
        language: Language.

    Returns:
        The names.
    """
    lang = Language(language)
    if lang is Language.PYTHON:
        return frozenset(keyword.kwlist) | frozenset(keyword.softkwlist) | frozenset(dir(builtins))
    return {
        Language.JAVA: _JAVA_RESERVED,
        Language.CPP: _CPP_RESERVED,
        Language.JAVASCRIPT: _JS_RESERVED,
    }[lang]


def identifiers_in(code: str) -> set[str]:
    """Returns all the words that could be identifiers.

    Also in strings and comments: a deliberately wide set, to avoid collisions.

    Args:
        code: Code.

    Returns:
        The words.
    """
    return set(_IDENT.findall(code))


class NameFactory:
    """New names without collisions with reserved words, names of the file and names given.

    Attributes:
        rng: Generator of the sample.
        blocked: Names that cannot be used.
        pool: Natural names.
        fallbacks: Times ``natural`` fell back to a random name.
    """

    def __init__(
        self,
        rng: random.Random,
        language: Language,
        taken: set[str],
        pool: tuple[str, ...] = (),
    ) -> None:
        """Initializes the factory.

        Args:
            rng: Generator of the sample.
            language: Language (reserved words).
            taken: Names already in the code.
            pool: Natural names (for ``natural``); empty means random names only.
        """
        self.rng = rng
        self.blocked = set(taken) | reserved_names(language)
        self.pool = pool
        self.fallbacks = 0

    def _free(self, name: str) -> bool:
        """Tells whether a name is not blocked and is not a dunder."""
        return name not in self.blocked and not (name.startswith("__") and name.endswith("__"))

    def random(self) -> str:
        """Returns a new random name: a lower-case letter plus 7 lower-case alphanumerics."""
        alphabet = string.ascii_lowercase + string.digits
        while True:
            name = self.rng.choice(string.ascii_lowercase) + "".join(
                self.rng.choice(alphabet) for _ in range(7)
            )
            if self._free(name):
                self.blocked.add(name)
                return name

    def natural(self, tries: int = 50) -> str:
        """Returns a name of the pool not yet used; after ``tries`` attempts, a random name.

        Args:
            tries: Attempts on the pool.

        Returns:
            The name.
        """
        for _ in range(tries if self.pool else 0):
            name = self.rng.choice(self.pool)
            if self._free(name):
                self.blocked.add(name)
                return name
        self.fallbacks += 1
        return self.random()

    def new(self, kind: str) -> str:
        """Returns a ``natural`` name if ``kind`` is ``natural``, otherwise a random one."""
        return self.natural() if kind == "natural" else self.random()


@dataclass(frozen=True)
class Site:
    """Point before a statement.

    Attributes:
        line_start: Offset (in characters) of the start of the line.
        indent: Indentation of the statement.
        statement: Statement node.
        block: Block node.
        function_body: Whether the block is the body of a function (not a nested block).
        first: Whether the statement is the first of the block.
    """

    line_start: int
    indent: str
    statement: Node
    block: Node
    function_body: bool
    first: bool


def byte_to_char(code: str) -> list[int]:
    """Builds the table UTF-8 byte offset → character offset.

    Args:
        code: Code.

    Returns:
        The table, of length ``len(bytes) + 1``.
    """
    table: list[int] = []
    for i, ch in enumerate(code):
        table.extend([i] * len(ch.encode("utf-8")))
    table.append(len(code))
    return table


def _inside_function(node: Node, language: Language) -> bool:
    """Tells whether a node has a function or lambda among its ancestors.

    Args:
        node: Node.
        language: Language.

    Returns:
        ``True`` if it is inside a function.
    """
    kinds = FUNCTION_LIKE[language]
    cur = node.parent
    while cur is not None:
        if cur.type in kinds:
            return True
        cur = cur.parent
    return False


def statement_sites(code: str, language: Language, parsers: ParserService) -> list[Site]:
    """Returns the points before the statements of the blocks inside functions.

    A statement that does not open its line is skipped.

    Args:
        code: Code.
        language: Language.
        parsers: Parser service.

    Returns:
        The points, in order of position.
    """
    lang = Language(language)
    root = parsers.parse(code, lang).root_node
    to_char = byte_to_char(code)
    blocks = BLOCK_TYPES[lang]
    sites: list[Site] = []
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.children))
        if node.type not in blocks or not _inside_function(node, lang):
            continue
        statements = [
            c
            for c in node.named_children
            if c.type not in ("comment", "line_comment", "block_comment")
        ]
        is_body = node.parent is not None and node.parent.type in FUNCTION_LIKE[lang]
        for i, stmt in enumerate(statements):
            start = to_char[stmt.start_byte]
            line_start = code.rfind("\n", 0, start) + 1
            prefix = code[line_start:start]
            if prefix.strip():
                continue
            sites.append(Site(line_start, prefix, stmt, node, is_body, i == 0))
    return sorted(sites, key=lambda s: s.line_start)


def insert_line(code: str, site: Site, text: str) -> str:
    """Inserts ``text`` on a new line before the statement of a point.

    Args:
        code: Code.
        site: Point.
        text: Line to insert, without indentation.

    Returns:
        The new code.
    """
    return code[: site.line_start] + site.indent + text + "\n" + code[site.line_start :]
