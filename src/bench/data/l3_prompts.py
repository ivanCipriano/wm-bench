"""Prompts of the Level 3 functions without tests (CodeSearchNet, The Stack C++; ADR-016 §2).

Decisions of the user of 29 October 2026:

- **CodeSearchNet** (Python, Java, JavaScript): prompt = **signature + docstring**. Python: the
  code up to the end of the docstring (first statement of the body). Java and JavaScript: the
  documentation comment (that of the source if ``whole_func_string`` contains it, otherwise
  rebuilt from ``func_documentation_string`` as ``/** ... */``) + the signature up to the brace
  of the body;
- **The Stack C++**: prompt = **documentation comment + signature**: the contiguous block of
  comments right above the function (or above its ``template``), filtered with the same criteria
  as the attack pools (ADR-012, ``bench.data.attack_pools``): no licences or copyright, no
  generated comments, no tool directives, no commented-out code, English only.

The model generates the body; ``loc_to_generate`` are the code lines of the body (SPEC §10.3).

Attributes:
    DOC_MIN_CHARS: Minimum length of a documentation comment.
    DOC_MAX_CHARS: Maximum length of a documentation comment.
    DOC_FILTERS: Filters of the documentation comments, in order.
    DOXYGEN_STARTS: Starts of a Doxygen comment.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Callable
from dataclasses import dataclass

from tree_sitter import Node

from bench.data.attack_pools import (
    _DIRECTIVE,
    _GENERATED,
    _LICENSE,
    MAX_LINE_CHARS,
    _is_code,
    _non_english,
)
from bench.domain.enums import Language
from bench.generation.code_extractor import _function_name
from bench.lang.functions import outermost_functions, parse_standalone
from bench.lang.line_counter import code_rows
from bench.lang.parsers import ParserService

DOC_MIN_CHARS, DOC_MAX_CHARS = 10, 2000
DOC_FILTERS = ("length", "license", "generated", "directive", "code", "non_english")
_DOC_MARKERS = re.compile(r"^\s*(/\*+!?|//+!?|\*+/|\*(?!/))\s?|\s*\*+/\s*$")
DOXYGEN_STARTS = ("/**", "/*!", "///", "//!")


@dataclass(frozen=True)
class PromptedFunction:
    """Function with its prompt.

    Attributes:
        code: Complete human function (canonical).
        prompt: Part given to the model.
        entry_point: Name of the function.
        loc_to_generate: Code lines of the body.
        doc_kind: Kind of documentation (``docstring``, ``source``, ``built``, ``doxygen``,
            ``plain``).
        start_line: Line of the function in the file (key of The Stack, as for the negatives).
    """

    code: str
    prompt: str
    entry_point: str
    loc_to_generate: int
    doc_kind: str = "docstring"
    start_line: int = 0


def dedent_python(code: str, lang: Language) -> str:
    """Removes the common indentation of Python code (``textwrap.dedent``); others unchanged.

    Decision of the user of 29 October 2026: the CodeSearchNet methods and the answers of the
    models can have all their lines indented, and without this normalization they are invalid
    ("unexpected indent") even if correct. It is applied before any analysis that parses, in the
    same way for baseline, methods and negatives.

    Args:
        code: Code.
        lang: Language.

    Returns:
        The code.
    """
    return textwrap.dedent(code) if Language(lang) is Language.PYTHON else code


def tree_sitter_valid(code: str, lang: Language, parsers: ParserService) -> bool:
    """Tells whether code is syntactically valid: the reference measure of L3 without tests.

    Decision of the user of 29 October 2026: the code (Python without common indentation)
    parses without ERROR nodes, alone or in the wrappers of the isolated functions (Java methods
    in a class, ADR-004). ``javac`` and ``g++ -fsyntax-only`` stay informative: outside their
    project they fail even on correct code.

    Args:
        code: Code.
        lang: Language.
        parsers: Parser service.

    Returns:
        ``True`` if the code is not empty and parses without errors.
    """
    code = dedent_python(code, lang)
    return bool(code.strip()) and parse_standalone(code, lang, parsers) is not None


def clean_doc(raw: str) -> str:
    """Returns the text of a documentation comment without markers, on one line.

    Args:
        raw: Comment as in the source.

    Returns:
        The text.
    """
    lines = [_DOC_MARKERS.sub("", line).strip() for line in raw.split("\n")]
    return " ".join(" ".join(x for x in lines if x).split())


def doc_drop_reason(raw: str) -> str | None:
    """Returns the first filter that drops a documentation comment.

    Same criteria as the attack pools (ADR-012) on the clean text of the whole block; the allowed
    length (10-2,000 characters) is that of a multi-line comment, not of a single line.

    Args:
        raw: Comment as in the source.

    Returns:
        The name of the filter, or ``None`` if the comment is kept.
    """
    text = clean_doc(raw)
    checks: tuple[tuple[str, Callable[[str], bool]], ...] = (
        ("length", lambda t: not DOC_MIN_CHARS <= len(t) <= DOC_MAX_CHARS),
        ("license", lambda t: bool(_LICENSE.search(t))),
        ("generated", lambda t: bool(_GENERATED.search(t))),
        ("directive", lambda t: bool(_DIRECTIVE.search(t))),
        ("code", _is_code),
        ("non_english", _non_english),
    )
    return next((name for name, check in checks if check(text)), None)


def _body_loc(fn: Node, lang: Language) -> int:
    """Counts the code lines of the body (without the signature line and the Python docstring).

    Args:
        fn: Function node.
        lang: Language.

    Returns:
        The number of lines.
    """
    body = fn.child_by_field_name("body")
    if body is None:
        return 0
    rows = code_rows(body, lang)
    rows.discard(fn.start_point[0])
    return len(rows)


def _python_docstring(body: Node) -> Node | None:
    """Returns the docstring statement of a Python body (comments skipped).

    Args:
        body: Body node.

    Returns:
        The statement, or ``None`` if the first statement is not a string.
    """
    first = next((c for c in body.named_children if c.type != "comment"), None)
    if first is None or first.type != "expression_statement":
        return None
    if not first.named_children or first.named_children[0].type != "string":
        return None
    return first


def _first_function(root: Node, lang: Language) -> Node | None:
    """Returns the first outermost function of a tree.

    Args:
        root: Root node.
        lang: Language.

    Returns:
        The function node, or ``None``.
    """
    functions = outermost_functions(root, lang)
    return functions[0] if functions else None


def python_prompt(code: str, parsers: ParserService) -> PromptedFunction | str:
    """Builds the prompt signature + docstring of a Python function.

    Args:
        code: Code of the function.
        parsers: Parser service.

    Returns:
        The function with its prompt, or the reason for dropping it (``parse_error``,
        ``no_name``, ``no_doc_in_code``, ``empty_body``).
    """
    root = parsers.parse(code, Language.PYTHON).root_node
    fn = _first_function(root, Language.PYTHON)
    if fn is None or root.has_error:
        return "parse_error"
    name = _function_name(fn, Language.PYTHON)
    body = fn.child_by_field_name("body")
    if name is None or body is None:
        return "no_name"
    doc = _python_docstring(body)
    if doc is None:
        return "no_doc_in_code"
    data = code.encode("utf-8")
    prompt = data[: doc.end_byte].decode("utf-8") + "\n"
    rows = code_rows(body, Language.PYTHON) - set(range(doc.end_point[0] + 1))
    if not rows:
        return "empty_body"
    return PromptedFunction(code, prompt, name, len(rows))


def javadoc(text: str) -> str:
    """Builds a ``/** ... */`` comment from ``func_documentation_string``.

    Args:
        text: Documentation text.

    Returns:
        The comment, ending with a newline.
    """
    lines = [line.rstrip() for line in text.strip().split("\n")]
    return "/**\n" + "".join(f" * {line}".rstrip() + "\n" for line in lines) + " */\n"


def brace_prompt(
    code: str, lang: Language, documentation: str, parsers: ParserService
) -> PromptedFunction | str:
    """Builds the prompt documentation comment + signature up to the brace (Java, JavaScript).

    The signature line keeps its original indentation, up to the brace included.

    Args:
        code: Code of the function.
        lang: Language.
        documentation: ``func_documentation_string``, used if the source has no comment.
        parsers: Parser service.

    Returns:
        The function with its prompt (``doc_kind`` ``source`` or ``built``), or the reason for
        dropping it (``parse_error``, ``no_name``, ``empty_body``).
    """
    wrapper = parse_standalone(code, lang, parsers)
    if wrapper is None:
        return "parse_error"
    prefix = wrapper[0].encode("utf-8")
    source = (wrapper[0] + code + wrapper[1]).encode("utf-8")
    root = parsers.parse(source.decode("utf-8"), lang).root_node
    fn = _first_function(root, lang)
    if fn is None:
        return "parse_error"
    name = _function_name(fn, lang)
    body = fn.child_by_field_name("body")
    if name is None or body is None or body.type not in ("block", "statement_block"):
        return "no_name"
    loc = _body_loc(fn, lang)
    if loc == 0:
        return "empty_body"
    start, brace = fn.start_byte - len(prefix), body.start_byte - len(prefix)
    data = code.encode("utf-8")
    head = data[:start].decode("utf-8")
    in_source = head.strip().startswith(("/*", "//"))
    doc = head.strip() + "\n" if in_source else javadoc(documentation)
    line_start = data.rfind(b"\n", 0, start) + 1
    indent = data[line_start:start].decode("utf-8") if not data[line_start:start].strip() else ""
    signature = indent + data[start:brace].decode("utf-8").rstrip() + " {\n"
    return PromptedFunction(code, doc + signature, name, loc, "source" if in_source else "built")


def preceding_comments(anchor: Node) -> list[Node]:
    """Returns the contiguous comments right above ``anchor`` (no empty line in between).

    Args:
        anchor: Node.

    Returns:
        The comment nodes, top to bottom.
    """
    out: list[Node] = []
    node, row = anchor.prev_sibling, anchor.start_point[0]
    while node is not None and node.type == "comment" and node.end_point[0] >= row - 1:
        out.append(node)
        row = node.start_point[0]
        node = node.prev_sibling
    return out[::-1]


def cpp_prompts(
    source: str, parsers: ParserService
) -> tuple[list[PromptedFunction], dict[str, int]]:
    """Returns the C++ functions of a file with a documentation comment, and the filter counts.

    Args:
        source: Content of the file.
        parsers: Parser service.

    Returns:
        The functions with their prompts, and the counts (``functions``, ``kept`` and the drop
        reasons).
    """
    counts: dict[str, int] = {}

    def drop(reason: str) -> None:
        """Counts a dropped function under ``reason``."""
        counts[reason] = counts.get(reason, 0) + 1

    root = parsers.parse(source, Language.CPP).root_node
    data = source.encode("utf-8")
    out: list[PromptedFunction] = []
    for fn in outermost_functions(root, Language.CPP):
        counts["functions"] = counts.get("functions", 0) + 1
        if fn.has_error:
            drop("parse_error")
            continue
        anchor = (
            fn.parent if fn.parent is not None and fn.parent.type == "template_declaration" else fn
        )
        comments = preceding_comments(anchor)
        if not comments:
            drop("no_doc")
            continue
        doc_raw = data[comments[0].start_byte : comments[-1].end_byte].decode("utf-8", "replace")
        code = data[anchor.start_byte : fn.end_byte].decode("utf-8", "replace")
        if max((len(x) for x in code.split("\n")), default=0) > MAX_LINE_CHARS or _GENERATED.search(
            code
        ):
            drop("generated_or_minified")
            continue
        name = _function_name(fn, Language.CPP)
        body = fn.child_by_field_name("body")
        if name is None or body is None:
            drop("no_name")
            continue
        loc = _body_loc(fn, Language.CPP)
        if loc == 0:
            drop("empty_body")
            continue
        reason = doc_drop_reason(doc_raw)
        if reason is not None:
            drop(f"doc_{reason}")
            continue
        signature = data[anchor.start_byte : body.start_byte].decode("utf-8", "replace").rstrip()
        prompt = doc_raw.rstrip() + "\n" + signature + " {\n"
        kind = "doxygen" if doc_raw.lstrip().startswith(DOXYGEN_STARTS) else "plain"
        out.append(
            PromptedFunction(
                doc_raw.rstrip() + "\n" + code, prompt, name, loc, kind, fn.start_point[0]
            )
        )
        counts["kept"] = counts.get("kept", 0) + 1
    return out, counts
