"""Pool of Python functions for the dilution attack T2.5 (ADR-018 §4; PIPELINE_metodo.md §5.5).

``PIPELINE_metodo.md`` is the specification of the MultiMark library (``third_party/multimark``);
§ numbers without a document refer to it.

Source: Python functions of the CodeSearchNet **train** split (``whole_func_string``), an
auxiliary reference, never evaluation data. The rows are read in a random order fixed by the seed
``derive_seed(global_seed, "function_pool", "python")`` (§5.5), and the first ``MAX_FUNCTIONS``
(5,000) that pass all the filters are kept. The filters, in order (with a count after each one):

1. ``generated``: a line longer than 200 characters, or markers of generated code (the same
   filters as the pools of ADR-012, ``bench.data.attack_pools``);
2. ``parse``: ``ast.parse`` or ``compile`` fails on the text without its common indentation
   (``compile`` also rejects a ``nonlocal`` without an enclosing function, which does not compile
   at module level);
3. ``single_function``: the text is not a single function definition (``def`` or
   ``async def``);
4. ``loc``: lines of code outside 3–40 (lines that are not empty and not only a comment,
   docstrings included);
5. ``import``: an ``import`` or ``from ... import`` inside the function;
6. ``decorator``: the function has decorators;
7. ``recursive``: the body uses the name of the function;
8. ``global``: a ``global`` statement in the function;
9. ``definition_time``: annotations (of parameters or return) or default values that are not
   literals (``ast.literal_eval``). This filter is not in §5.5: annotations and defaults are
   evaluated when the ``def`` runs, so a name not defined in the host file (``np.ndarray``,
   ``DEFAULT_TIMEOUT``) would make the attacked program fail at load time, and the canonical
   solutions of L1 would no longer pass (a property required by §5.5);
10. ``duplicate``: the same text as a function already kept.

Each kept function has ``function_id`` (order of acceptance), ``name``, ``code`` (text without
common indentation, Unix line endings, no trailing empty lines), ``n_loc`` and
``repository_name``.

Attributes:
    MIN_LOC: Minimum lines of code of a kept function.
    MAX_LOC: Maximum lines of code of a kept function.
    MAX_FUNCTIONS: Number of functions kept in the pool (the first that pass the filters).
    FUNCTION_FILTERS: Names of the filters, in the order of application.
    COLUMNS: Columns of the pool table.
"""

from __future__ import annotations

import ast
import textwrap
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from bench.data.attack_pools import _GENERATED, MAX_LINE_CHARS, _filter_table
from bench.data.loaders.base import normalize_newlines

MIN_LOC, MAX_LOC = 3, 40
MAX_FUNCTIONS = 5_000
FUNCTION_FILTERS = (
    "generated", "parse", "single_function", "loc", "import", "decorator", "recursive", "global",
    "definition_time", "duplicate",
)  # fmt: skip
COLUMNS = ("function_id", "name", "code", "n_loc", "repository_name")


def lines_of_code(code: str) -> int:
    """Counts the lines of code of a text.

    Args:
        code: Source text.

    Returns:
        The number of lines that are not empty and not only a comment; docstrings count.
    """
    return sum(1 for line in code.splitlines() if line.strip() and not line.strip().startswith("#"))


def _literal(node: ast.expr) -> bool:
    """Tells whether an expression is a literal accepted by ``ast.literal_eval``."""
    try:
        ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return True


def _evaluated_at_definition(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Tells whether a function has parts evaluated when its ``def`` runs.

    Args:
        fn: Function definition.

    Returns:
        ``True`` if it has an annotation (of a parameter or of the return) or a default value
        that is not a literal.
    """
    args = fn.args
    every = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    every += [a for a in (args.vararg, args.kwarg) if a is not None]
    if fn.returns is not None or any(a.annotation is not None for a in every):
        return True
    defaults = [*args.defaults, *(d for d in args.kw_defaults if d is not None)]
    return not all(_literal(d) for d in defaults)


def clean_function(raw: str) -> str:
    """Normalizes the text of a function.

    Args:
        raw: Text as read from the dataset.

    Returns:
        The text without common indentation, with Unix line endings, without trailing spaces on
        each line and without empty lines at the end, followed by one newline.
    """
    text = textwrap.dedent(normalize_newlines(raw))
    return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n") + "\n"


def drop_reason(code: str) -> tuple[str | None, str, int]:
    """Applies the filters of the module docstring to a function, except ``duplicate``.

    The ``duplicate`` filter belongs to :class:`FunctionPoolBuilder`.

    Args:
        code: Text already normalized by :func:`clean_function`.

    Returns:
        The first filter that drops the function, or ``None`` if it passes; the name of the
        function and its lines of code (``""`` and 0 when the drop happens before parsing it).
    """
    if max((len(line) for line in code.splitlines()), default=0) > MAX_LINE_CHARS or (
        _GENERATED.search(code)
    ):
        return "generated", "", 0
    try:
        tree = ast.parse(code)
        compile(tree, "<function_pool>", "exec")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return "parse", "", 0
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef | ast.AsyncFunctionDef):
        return "single_function", "", 0
    fn = tree.body[0]
    n_loc = lines_of_code(code)
    nodes = list(ast.walk(fn))
    checks = (
        ("loc", not MIN_LOC <= n_loc <= MAX_LOC),
        ("import", any(isinstance(n, ast.Import | ast.ImportFrom) for n in nodes)),
        ("decorator", bool(fn.decorator_list)),
        ("recursive", any(isinstance(n, ast.Name) and n.id == fn.name for n in nodes)),
        ("global", any(isinstance(n, ast.Global) for n in nodes)),
        ("definition_time", _evaluated_at_definition(fn)),
    )
    reason = next((name for name, failed in checks if failed), None)
    return reason, fn.name, n_loc


@dataclass
class FunctionPoolBuilder:
    """Collects the functions that pass the filters, with the counts of the dropped ones.

    Attributes:
        max_functions: Number of functions to keep; the builder is full when it is reached.
        rows: Kept functions, with the columns of ``COLUMNS``.
        drops: Number of dropped functions by filter.
        seen: Texts of the kept functions, for the ``duplicate`` filter.
        scanned: Number of functions examined.
    """

    max_functions: int = MAX_FUNCTIONS
    rows: list[dict[str, Any]] = field(default_factory=list)
    drops: Counter[str] = field(default_factory=Counter)
    seen: set[str] = field(default_factory=set)
    scanned: int = 0

    @property
    def full(self) -> bool:
        """Tells whether the pool has reached ``max_functions``."""
        return len(self.rows) >= self.max_functions

    def add(self, raw: str, repository: str) -> bool:
        """Examines one function and keeps it if it passes all the filters.

        Args:
            raw: Text of the function as read from the dataset.
            repository: Name of the repository of the function.

        Returns:
            ``True`` if the function enters the pool.
        """
        self.scanned += 1
        code = clean_function(raw)
        reason, name, n_loc = drop_reason(code)
        if reason is None and code in self.seen:
            reason = "duplicate"
        if reason is not None:
            self.drops[reason] += 1
            return False
        self.seen.add(code)
        self.rows.append({"function_id": len(self.rows), "name": name, "code": code,
                          "n_loc": n_loc, "repository_name": repository})  # fmt: skip
        return True

    def add_all(self, functions: Iterable[tuple[str, str]]) -> None:
        """Examines functions in order until the pool is full.

        Args:
            functions: Pairs ``(code, repository)``.
        """
        for raw, repository in functions:
            if self.full:
                break
            self.add(raw, repository)

    def stats(self) -> dict[str, Any]:
        """Returns the counts of the pool.

        Returns:
            ``raw``, ``dropped`` and ``left_after`` for each filter, plus ``kept``,
            ``max_functions``, ``loc_range`` and the number of distinct ``repositories``.
        """
        table = _filter_table(self.scanned, self.drops, FUNCTION_FILTERS)
        return table | {
            "kept": len(self.rows),
            "max_functions": self.max_functions,
            "loc_range": [MIN_LOC, MAX_LOC],
            "repositories": len({r["repository_name"] for r in self.rows}),
        }
