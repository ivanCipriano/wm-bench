"""T2.5 dilution: human functions added to the file (ADR-018 §4; ``PIPELINE_metodo.md`` §5.5).

``PIPELINE_metodo.md`` is the specification of the MultiMark library (``third_party/multimark``);
§ numbers without a document refer to it.

Python only (``NOT_APPLICABLE`` on the other languages), file level. For every sample, ``n``
distinct functions are drawn from the pool of the stage ``function_pools`` with the RNG of the
attack (``sample_rng``, SPEC §18) and added at module level; they are never called.

**Position** (``position``):

- ``before``: after the initial part of the file made of the module docstring and the
  ``import`` statements (``from __future__`` included), so before the first statement that is
  not an ``import`` (at most the first definition); with neither ``import`` nor docstring, at
  the top of the file;
- ``after``: at the end of the file;
- ``around``: the first ``ceil(n/2)`` before, the others after.

Every added function is separated from the rest by two blank lines (PEP 8).

**Collisions.** If the name of an added function is already a word of the file (also in strings
and comments, as in T1.4 and T1.6), a reserved word or a builtin, or the name of another added
function, its ``def`` is renamed to ``<name>_ext<k>`` with the first free ``k = 1, 2, …``.
Renaming the ``def`` is enough: the functions of the pool are not recursive. Checking the
builtins prevents a function added before the code from changing its behaviour (for example a
``def sorted`` at the top of the file).

**Outcomes.** ``APPLIED``; empty code ``NOT_APPLICABLE`` (§5.5); ``TOOL_ERROR`` with the original
code if the input or the output do not pass ``ast.parse``. ``attack_detail``: ``n_inserted``,
``names`` (names of the added functions, after the renames), ``position``, ``added_loc`` (added
lines of code, as ``n_loc`` of the pool), ``function_ids`` (indices in the pool), ``n_renamed``
(``def`` renamed because of a collision).

Grid (decision G of §7 and of the user of 23 November 2026): ``(n, position)`` ∈
``{(1, before), (2, around), (4, around)}``; (2, around) is the cell of §6.3 and §6.4.

Attributes:
    POSITIONS: Allowed values of the parameter ``position``.
    _DEF_NAME: Pattern of the first ``def`` of a function and its name.
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any, ClassVar

from bench.attacks.base import Attack, AttackContext, AttackOutcome, tool_error
from bench.attacks.t1.common import identifiers_in, reserved_names
from bench.data.function_pools import lines_of_code
from bench.domain.enums import AttackStatus, Language
from bench.domain.errors import ConfigError
from bench.registry import ATTACKS

POSITIONS = ("before", "after", "around")
_DEF_NAME = re.compile(r"^(\s*(?:async\s+)?def\s+)([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)


def insertion_line(tree: ast.Module) -> int:
    """Returns the number of lines of the file before the ``before`` insertion point.

    Args:
        tree: ``ast`` module of the code of the sample.

    Returns:
        The last line of the initial part made of the module docstring and the ``import``
        statements; 0 for the top of the file.
    """
    end = 0
    for i, stmt in enumerate(tree.body):
        docstring = (
            i == 0
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
        if not (docstring or isinstance(stmt, ast.Import | ast.ImportFrom)):
            break
        end = stmt.end_lineno or stmt.lineno
    return end


def rename_def(code: str, new: str) -> str:
    """Renames the outermost ``def`` of a function (the first one).

    Args:
        code: Source code of a function of the pool.
        new: Name to give to the function.

    Returns:
        The renamed code.
    """
    return _DEF_NAME.sub(lambda m: m.group(1) + new, code, count=1)


def _block(functions: list[str]) -> str:
    """Joins functions, each ending with one newline, separated by two blank lines."""
    return "\n\n".join(f.rstrip("\n") + "\n" for f in functions)


def dilute(code: str, functions: list[str], position: str, tree: ast.Module) -> str:
    """Inserts functions into the code (see the module docstring).

    Args:
        code: Python source code of the sample.
        functions: Source codes of the functions to insert, in order.
        position: ``before``, ``after`` or ``around``.
        tree: ``ast`` module of ``code``.

    Returns:
        The diluted code.
    """
    n_before = {"before": len(functions), "after": 0}.get(position, math.ceil(len(functions) / 2))
    head, tail = functions[:n_before], functions[n_before:]
    lines = code.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cut = insertion_line(tree)
    top, rest = "".join(lines[:cut]), "".join(lines[cut:])
    out = top
    if head:
        if top.strip():
            out = top.rstrip("\n") + "\n\n\n"
        out += _block(head)
        out += "\n\n" + rest.lstrip("\n") if rest.strip() else rest.lstrip("\n")
    else:
        out += rest
    if tail:
        out = out.rstrip("\n") + "\n\n\n" + _block(tail)
    return out


@ATTACKS.register("T2.5")
class DilutionAttack(Attack):
    """T2.5: ``n`` human functions added at module level, never called.

    Attributes:
        attack_id: ``T2.5``.
        group: Group of the attack, ``T2``, used by the resource rules.
        supported_languages: Python only.
        needs_function_pool: ``True``: the functions come from the stage ``function_pools``.
    """

    attack_id: ClassVar[str] = "T2.5"
    group: ClassVar[str] = "T2"
    supported_languages: ClassVar[frozenset[Language]] = frozenset({Language.PYTHON})
    needs_function_pool: ClassVar[bool] = True

    def __init__(self, params: dict[str, Any]) -> None:
        """Initializes the attack and checks the parameters.

        Args:
            params: Parameters of the cell: ``n`` (functions to add) and ``position``.

        Raises:
            ConfigError: If ``n`` is not a positive integer or ``position`` is not one of
                ``POSITIONS``.
        """
        super().__init__(params)
        n, position = self.params.get("n"), self.params.get("position")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ConfigError(f"T2.5: n must be a positive integer, got {n!r}")
        if position not in POSITIONS:
            raise ConfigError(f"T2.5: position must be one of {POSITIONS}, got {position!r}")

    def safe_apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Runs ``apply`` as the base class does, but empty code is ``NOT_APPLICABLE`` (§5.5).

        Args:
            code: Python source code of the sample.
            language: Language of the sample (``python``, ``java``, ``cpp`` or ``javascript``).
            ctx: Random generator, parsers and pools for the sample.

        Returns:
            The outcome.
        """
        if self.supports(language) and not code.strip():
            return AttackOutcome(code, AttackStatus.NOT_APPLICABLE, {"reason": "empty_code"})
        return super().safe_apply(code, language, ctx)

    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Adds ``n`` functions of the pool to a sample.

        Args:
            code: Python source code of the sample.
            language: Language of the sample (Python, checked by ``safe_apply``).
            ctx: Context of the attack (seeded generator, function pool).

        Returns:
            The outcome; ``TOOL_ERROR`` with the original code if the code does not parse before
            or after.

        Raises:
            ConfigError: If the pool has fewer than ``n`` functions.
        """
        pool = ctx.pools.functions
        n, position = int(self.params["n"]), str(self.params["position"])
        if len(pool) < n:
            raise ConfigError(f"T2.5: {len(pool)} functions in the pool (run stage function_pools)")
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return tool_error(code, f"SyntaxError: {exc}", {"n_inserted": 0})
        ids = ctx.rng.sample(range(len(pool)), n)
        blocked = identifiers_in(code) | reserved_names(Language.PYTHON)
        chosen: list[str] = []
        names: list[str] = []
        renamed = 0
        for i in ids:
            fn = pool[i]
            name = ast.parse(fn).body[0].name  # type: ignore[attr-defined]
            new, k = name, 0
            while new in blocked:
                k += 1
                new = f"{name}_ext{k}"
            if k:
                fn = rename_def(fn, new)
                renamed += 1
            blocked.add(new)
            names.append(new)
            chosen.append(fn)
        detail = {
            "n_inserted": n,
            "names": names,
            "position": position,
            "added_loc": sum(lines_of_code(f) for f in chosen),
            "function_ids": ids,
            "n_renamed": renamed,
        }
        new_code = dilute(code, chosen, position, tree)
        try:
            ast.parse(new_code)
        except SyntaxError as exc:
            return tool_error(code, f"diluted code does not parse: {exc}", detail)
        return AttackOutcome(new_code, AttackStatus.APPLIED, detail)
