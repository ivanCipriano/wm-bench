"""T1.6 names made uniform in ``snake_case`` (PEP 8; ADR-018, ``PIPELINE_metodo.md`` §5.5).

``PIPELINE_metodo.md`` is the specification of the MultiMark library (``third_party/multimark``);
§ numbers without a document refer to it.

Python only (``NOT_APPLICABLE`` on the other languages); deterministic (it does not use the
RNG). Grid ``caps ∈ {convert, keep}`` (decision of the user of 19 November 2026):

- ``convert``: everything in ``snake_case``, module constants included (§5.5);
- ``keep``: the **module** names in ``ALL_CAPS`` (a core with no lower-case letter and at least
  one letter: ``MOD``, ``N``, ``MAX_N``) stay unchanged, as PEP 8 asks for constants; the names
  in ``ALL_CAPS`` inside the functions are converted anyway.

**Candidates.**

- Function scopes (lambdas included): the same as T1.4 (``rename.python_candidates``: local
  variables and parameters, with the same exclusions: ``self``, ``cls``, dunders,
  ``entry_point``, names in ``global``/``nonlocal``, names used as keyword arguments, functions
  with ``locals``, ``vars``, ``eval``, ``exec``).
- Module names (a departure from §5.5, which takes the candidates of T1.4; ADR-018): the names
  bound at module level only by names (no ``def``, ``class``, ``import``), with the exclusions
  (h) and (i) of §3.6.1: no name that appears in a ``global`` or ``nonlocal`` statement or in
  ``__all__``, is used as a keyword argument, or is ``self``, ``cls``, a dunder or the
  ``entry_point``; no module name at all if the file uses ``globals``, ``locals``, ``vars``,
  ``eval`` or ``exec`` (anywhere: a prudent rule). The rename covers all the occurrences,
  including the reads inside functions and classes (``ScopeProvider``).
- Comprehension variables and class attributes: never (as in T1.4 and §3.6.1).

**Conversion.** ``norm(n)`` of §3.6.2, identical to ``multimark.names.normalize_name``: the
segments (split on ``_``, on lower→upper case changes and on runs of capitals followed by a
lower-case letter), in lower case, joined by ``_``. Leading and trailing ``_`` are kept and only
the core is converted (``_tmpVal`` → ``_tmp_val``, ``list_`` stays ``list_``). Names already in
``snake_case`` (``norm(n) == n``), empty cores and cores with characters outside
``[A-Za-z0-9_]``: unchanged.

**Collisions.** An original name has a single new name in the whole file (the same rename in
every scope: a consistent rename does not change the relations between names). If ``norm(n)``
is already a word of the file (also in strings and comments, as in T1.4), a reserved word, a
builtin or the new name of another name, ``norm(n) + "_1"`` is tried, then ``"_2"`` and so on
(``n_collisions``). Names are assigned in the order of their first occurrence: with ``maxVal``
and ``MaxVal`` the first becomes ``max_val``, the second ``max_val_1``; with ``N`` and ``n``
(``n`` stays) ``N`` becomes ``n_1``.

**Outcomes.** ``APPLIED`` with at least one rename, otherwise ``UNCHANGED``; ``TOOL_ERROR`` with
the original code if the input or the output do not pass ``ast.parse``. ``attack_detail``:
``n_candidates`` (function + module), ``n_module`` (module candidates), ``n_renamed``,
``n_module_renamed``, ``n_collisions``, ``n_caps_kept`` (module names in ``ALL_CAPS`` left with
``caps=keep`` that would have changed), ``n_occurrences``.

Attributes:
    _SEGMENT: Pattern of the segments of §3.6.2, the same expression as
        ``multimark.names._SEGMENT`` (a test compares it with the library).
    _CORE: Splits a name into leading underscores, core and trailing underscores.
    _ASCII_CORE: Pattern of a core that can be converted.
    _PY_DYNAMIC_MODULE: Calls that exclude every module name (``globals``, ``locals``, ``vars``,
        ``eval``, ``exec``).
    CAPS_MODES: Allowed values of the parameter ``caps``.
"""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from typing import Any, ClassVar

from bench.attacks.base import Attack, AttackContext, AttackOutcome, outcome, tool_error
from bench.attacks.t1.common import identifiers_in, reserved_names
from bench.attacks.t1.rename import Candidate, _python_spans, python_candidates
from bench.domain.enums import Language
from bench.domain.errors import ConfigError
from bench.registry import ATTACKS

_SEGMENT = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z0-9]+|[A-Z]+[0-9]*|[0-9]+")
_CORE = re.compile(r"^(_*)(.*?)(_*)$", re.DOTALL)
_ASCII_CORE = re.compile(r"[A-Za-z0-9_]+")
_PY_DYNAMIC_MODULE = re.compile(r"\b(?:globals|locals|vars|eval|exec)\s*\(")
CAPS_MODES = ("convert", "keep")


def norm(name: str) -> str:
    """Computes ``norm(n)`` of §3.6.2.

    Args:
        name: Python identifier to convert or classify.

    Returns:
        The segments in lower case joined by ``_``; the underscores at the edges are dropped.
    """
    out: list[str] = []
    for part in name.split("_"):
        out.extend(_SEGMENT.findall(part))
    return "_".join(s.lower() for s in out)


def snake_name(name: str) -> str:
    """Converts a name to ``snake_case``, keeping leading and trailing underscores.

    Args:
        name: Python identifier to convert or classify.

    Returns:
        The converted name; the name itself if its core is empty, has characters outside
        ``[A-Za-z0-9_]`` or converts to nothing.
    """
    match = _CORE.match(name)
    assert match is not None
    lead, core, trail = match.groups()
    if not core or not _ASCII_CORE.fullmatch(core):
        return name
    new = norm(core)
    return f"{lead}{new}{trail}" if new else name


def is_all_caps(name: str) -> bool:
    """Tells whether a name is in ``ALL_CAPS`` (``MOD``, ``N``, ``MAX_N``, ``INF2``).

    Args:
        name: Python identifier to convert or classify.

    Returns:
        ``True`` if the core has at least one letter and no lower-case letter.
    """
    core = name.strip("_")
    return any(c.isalpha() for c in core) and not any(c.islower() for c in core)


def _all_names(tree: ast.Module) -> set[str]:
    """Returns the strings of ``__all__`` (assigned, annotated or extended in the module)."""
    out: set[str] = set()
    for node in ast.walk(tree):
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AugAssign | ast.AnnAssign):
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            value = getattr(node, "value", None)
            if value is not None:
                for sub in ast.walk(value):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        out.add(sub.value)
    return out


def module_candidates(code: str, entry_point: str | None) -> list[Candidate]:
    """Lists the module names that can be renamed (exclusions (h) and (i) of §3.6.1).

    See the module docstring for the rules.

    Args:
        code: Python source code of the sample.
        entry_point: Name of the entry point, which is never renamed.

    Returns:
        The candidates, sorted by name, with function ``0`` (the module); empty if the code uses
        ``globals``, ``locals``, ``vars``, ``eval`` or ``exec``.

    Raises:
        SyntaxError: If the code does not parse.
    """
    import libcst as cst
    from libcst.metadata import GlobalScope, MetadataWrapper, PositionProvider, ScopeProvider

    if _PY_DYNAMIC_MODULE.search(code):
        return []
    tree = ast.parse(code)
    keyword_args = {kw.arg for kw in ast.walk(tree) if isinstance(kw, ast.keyword) and kw.arg}
    declared: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Global | ast.Nonlocal):
            declared.update(node.names)
    exported = _all_names(tree)
    wrapper = MetadataWrapper(cst.parse_module(code))
    scopes = wrapper.resolve(ScopeProvider)
    positions = wrapper.resolve(PositionProvider)
    line_starts = [0]
    for line in code.splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))

    def span(node: Any) -> tuple[int, int]:
        """Returns the character offsets of a node in ``code``."""
        rng = positions[node]
        return (
            line_starts[rng.start.line - 1] + rng.start.column,
            line_starts[rng.end.line - 1] + rng.end.column,
        )

    scope = next((s for s in scopes.values() if isinstance(s, GlobalScope)), None)
    if scope is None:
        return []
    groups: dict[str, list[Any]] = defaultdict(list)
    for assignment in scope.assignments:
        groups[assignment.name].append(assignment)
    out: list[Candidate] = []
    for name, assignments in sorted(groups.items()):
        if (
            name in ("self", "cls")
            or name == entry_point
            or name in declared
            or name in keyword_args
            or name in exported
            or (name.startswith("__") and name.endswith("__"))
        ):
            continue
        spans = _python_spans(assignments, span)
        if spans:
            out.append(Candidate(name, 0, spans))
    return out


def _rewrite(code: str, renames: list[tuple[Candidate, str]]) -> str:
    """Applies the renames to the code.

    Args:
        code: Python source code of the sample.
        renames: Candidates with their new names.

    Returns:
        The renamed code.

    Raises:
        ValueError: If the same span gets two different new names, or two spans overlap.
    """
    edits: dict[tuple[int, int], str] = {}
    for cand, new in renames:
        for s in cand.spans:
            if edits.setdefault(s, new) != new:
                raise ValueError(f"span {s} renamed twice ({edits[s]}, {new})")
    ordered = sorted(edits.items(), reverse=True)
    for ((start, end), _), ((after, _end), _t) in zip(ordered[1:], ordered, strict=False):
        if end > after:
            raise ValueError(f"overlapping spans at {start}")
    out = code
    for (start, end), text in ordered:
        out = out[:start] + text + out[end:]
    return out


@ATTACKS.register("T1.6")
class SnakeCaseAttack(Attack):
    """T1.6: local variables, parameters and module names in ``snake_case``.

    Attributes:
        attack_id: ``T1.6``.
        group: Group of the attack, ``T1``, used by the resource rules.
        supported_languages: Python only.
    """

    attack_id: ClassVar[str] = "T1.6"
    group: ClassVar[str] = "T1"
    supported_languages: ClassVar[frozenset[Language]] = frozenset({Language.PYTHON})

    def __init__(self, params: dict[str, Any]) -> None:
        """Initializes the attack and checks the parameters.

        Args:
            params: Parameters of the cell: ``caps`` (``convert`` or ``keep``).

        Raises:
            ConfigError: If ``caps`` is not ``convert`` or ``keep``.
        """
        super().__init__(params)
        if self.params.get("caps") not in CAPS_MODES:
            raise ConfigError(f"T1.6: caps must be one of {CAPS_MODES}")

    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Converts the candidates of a sample to ``snake_case``.

        Args:
            code: Python source code of the sample.
            language: Language of the sample (Python, checked by ``safe_apply``).
            ctx: Context of the attack (problem of the sample).

        Returns:
            The outcome; ``TOOL_ERROR`` with the original code if the code does not parse before
            or after, or if two renames clash on the same span.
        """
        entry = ctx.problem.entry_point if ctx.problem is not None else None
        try:
            local = python_candidates(code, entry)
            module = module_candidates(code, entry)
        except SyntaxError as exc:
            return tool_error(code, f"SyntaxError: {exc}", {"n_candidates": 0})
        candidates = sorted([*local, *module], key=lambda c: (c.first, c.function, c.name))
        blocked = identifiers_in(code) | reserved_names(Language.PYTHON)
        given: dict[str, str] = {}
        renames: list[tuple[Candidate, str]] = []
        collisions = caps_kept = module_renamed = 0
        for cand in candidates:
            target = snake_name(cand.name)
            if target == cand.name:
                continue
            if cand.function == 0 and self.params["caps"] == "keep" and is_all_caps(cand.name):
                caps_kept += 1
                continue
            if cand.name not in given:
                new, i = target, 0
                while new in blocked or (new.startswith("__") and new.endswith("__")):
                    i += 1
                    new = f"{target}_{i}"
                collisions += i > 0
                blocked.add(new)
                given[cand.name] = new
            renames.append((cand, given[cand.name]))
            module_renamed += cand.function == 0
        detail = {
            "n_candidates": len(candidates),
            "n_module": len(module),
            "n_renamed": len(renames),
            "n_module_renamed": module_renamed,
            "n_collisions": collisions,
            "n_caps_kept": caps_kept,
            "n_occurrences": sum(len(c.spans) for c, _ in renames),
        }
        try:
            new_code = _rewrite(code, renames)
        except ValueError as exc:
            return tool_error(code, str(exc), detail)
        try:
            ast.parse(new_code)
        except SyntaxError as exc:
            return tool_error(code, f"renamed code does not parse: {exc}", detail)
        return outcome(code, new_code, detail)
