"""Robustness attacks: interface, context, outcome and parameter grids (SPEC §7.7, §12).

Every attack is a subclass of :class:`Attack` registered in ``bench.registry.ATTACKS`` with its
ID (``"T1.4"``). The parameters come from ``configs/attack/<file>.yaml``::

    attack_id: T1.4
    space:                 # cartesian product: one cell per combination
      ratio: [0.25, 0.5, 0.75, 1.0]
      name_kind: [random, natural]

or from an explicit list ``points`` (combinations with different parameters, as in T1.3).
``fixed`` adds the same parameters to every combination; ``enabled: false`` turns off a
conditional attack (T2.3): asking for it stops the planning.

Every combination has an ``attack_params_hash`` (12 characters) of the canonical JSON of ID,
parameters and version of the implementation: fixing an attack (``version``) changes the hash and
therefore the cells, instead of mixing results of different implementations.

``catalog_version`` (for example ``{cpp: 2}``) is the version of the implementation **per
language** (decision of the user of 27 October 2026, T2.1 C++): a fix that concerns one language
changes the hash of the cells of that language only. Version 1 (the default) does not enter the
hash, so the cells of the other languages keep their previous hash; the results of the previous
version stay with their hash, marked as superseded (``scripts/supersede_attack_cells.py``).

**Determinism:** the RNG of a sample comes from
``derive_seed(global_seed, "attack", attack_id, params_hash, sample_id)`` (SPEC §18).

Attributes:
    logger: Logger of the module.
    ALL_LANGUAGES: All the languages of the benchmark.
    PARAMS_HASH_LENGTH: Length of ``attack_params_hash``.
"""

from __future__ import annotations

import itertools
import logging
import random
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import yaml

from bench.config.builder import config_dir
from bench.domain.enums import AttackStatus, Language
from bench.domain.errors import ConfigError
from bench.domain.ids import derive_seed
from bench.domain.models import Problem
from bench.lang.parsers import ParserService
from bench.store.hashing import sha256_json

if TYPE_CHECKING:
    from bench.attacks.llm import LocalLLM
    from bench.attacks.tools import ToolRunner

logger = logging.getLogger(__name__)

ALL_LANGUAGES: frozenset[Language] = frozenset(Language)
PARAMS_HASH_LENGTH = 12


@dataclass(frozen=True)
class AttackPools:
    """Human pools of a language.

    Attributes:
        comments: Comments (stage ``attack_pools``).
        names: Identifiers (stage ``attack_pools``).
        functions: Functions (stage ``function_pools``, T2.5); empty for the attacks that do not
            use them.
    """

    comments: tuple[str, ...] = ()
    names: tuple[str, ...] = ()
    functions: tuple[str, ...] = ()


@dataclass(frozen=True)
class AttackContext:
    """Dependencies of an attack for one sample.

    Attributes:
        rng: Random generator of the sample (seed of SPEC §18).
        problem: Problem of the sample (its ``entry_point`` must not be renamed), if known.
        parsers: tree-sitter parsers.
        tools: Runner of the external tools (formatters and linters).
        pools: Pools of comments and names of the language.
        sample_id: Identifier of the attacked sample (diagnostics).
        llm: Attacker LLM (T2.2, T2.3).
    """

    rng: random.Random
    problem: Problem | None
    parsers: ParserService
    tools: ToolRunner | None = None
    pools: AttackPools = field(default_factory=AttackPools)
    sample_id: str = ""
    llm: LocalLLM | None = None


@dataclass(frozen=True)
class MethodSetup:
    """Generator of the method for the re-marking (T3.1, ADR-014 §3).

    Attributes:
        adapter: Adapter of the marked method, used to regenerate or re-embed.
        hp: Frozen configuration of the method (protocol hyperparameters).
        model: Specification of the generator model of the marked samples.
        decoding: Generation decoding of the level.
        problems: Problems of the cell, by identifier.
        run_dir: Work folder of the worker (for resuming).
        device: Torch device of the worker (for example ``cuda:0``).
    """

    adapter: Any
    hp: dict[str, Any]
    model: Any
    decoding: dict[str, Any]
    problems: Mapping[str, Problem]
    run_dir: Path
    device: str = "cuda:0"


@dataclass(frozen=True)
class AttackOutcome:
    """Outcome of an attack on one sample.

    Attributes:
        code: Attacked code; the original one if the attack was not applied.
        status: Outcome of the attack (``APPLIED``, ``UNCHANGED``, ``TOOL_ERROR`` or
            ``NOT_APPLICABLE``).
        detail: Counters and diagnostics of the attack, saved in ``attack_detail``.
    """

    code: str
    status: AttackStatus
    detail: dict[str, Any] = field(default_factory=dict)


def outcome(original: str, new: str, detail: dict[str, Any] | None = None) -> AttackOutcome:
    """Builds the outcome of an attack from the original and the new code.

    Args:
        original: Code of the sample before the attack.
        new: Code returned by the attack.
        detail: Counters and diagnostics of the attack, saved in ``attack_detail``.

    Returns:
        ``APPLIED`` with the new code if it changed, otherwise ``UNCHANGED`` with the original.
    """
    if new == original:
        return AttackOutcome(original, AttackStatus.UNCHANGED, dict(detail or {}))
    return AttackOutcome(new, AttackStatus.APPLIED, dict(detail or {}))


def tool_error(original: str, error: str, detail: dict[str, Any] | None = None) -> AttackOutcome:
    """Builds the outcome of an error of the tool or of the attack.

    The sample keeps its original code and is still executed and detected (I5).

    Args:
        original: Code of the sample before the attack, kept as the outcome code.
        error: Error message; only its first 2000 characters are kept.
        detail: Counters and diagnostics of the attack, added to the error.

    Returns:
        A ``TOOL_ERROR`` outcome with the original code.
    """
    return AttackOutcome(
        original, AttackStatus.TOOL_ERROR, {**(detail or {}), "error": error[:2000]}
    )


def attack_params_hash(
    attack_id: str, params: Mapping[str, Any], version: int, catalog_version: int = 1
) -> str:
    """Computes the hash of a combination of parameters.

    Args:
        attack_id: ID of the attack in the catalog (for example ``T1.4``).
        params: Parameters of the combination.
        version: Version of the implementation of the attack (``Attack.version``).
        catalog_version: Version of the catalog of the language of the cell; it enters the hash
            only when different from 1, so the hashes of version 1 do not change.

    Returns:
        The first 12 characters of the sha256 of the canonical JSON.
    """
    payload: dict[str, Any] = {"attack_id": attack_id, "params": dict(params), "version": version}
    if catalog_version != 1:
        payload["catalog_version"] = catalog_version
    return sha256_json(payload)[:PARAMS_HASH_LENGTH]


class Attack(ABC):
    """Robustness attack (SPEC §7.7).

    Attributes:
        attack_id: ID of the attack in the catalog (for example ``T1.4``).
        group: Group of the attack (``T1`` to ``T4``), used by the resource rules.
        supported_languages: Languages to which the attack applies.
        requires_gpu: Whether the attack needs a GPU.
        needs_pools: Whether the attack uses the pools of comments and names.
        needs_function_pool: Whether the attack uses the function pool of the stage
            ``function_pools`` (T2.5).
        needs_tools: Whether the attack uses external tools.
        needs_llm: Whether the attack uses the attacker LLM.
        needs_method: Whether the attack uses the generator of the marked method (T3.1): the
            stage ``attack`` calls ``apply_with_method``.
        version: Version of the implementation; changing it changes the hashes of the cells.
        params: Parameters of the cell (one combination of the grid).
        catalog_versions: Version of the catalog per language (``catalog_version`` of the grid;
            1 by default).
    """

    attack_id: ClassVar[str]
    group: ClassVar[str]
    supported_languages: ClassVar[frozenset[Language]] = ALL_LANGUAGES
    requires_gpu: ClassVar[bool] = False
    needs_pools: ClassVar[bool] = False
    needs_function_pool: ClassVar[bool] = False
    needs_tools: ClassVar[bool] = False
    needs_llm: ClassVar[bool] = False
    needs_method: ClassVar[bool] = False
    version: ClassVar[int] = 1

    def __init__(self, params: Mapping[str, Any]) -> None:
        """Initializes the attack.

        Args:
            params: Parameters of the cell (one combination of the grid).
        """
        self.params = dict(params)
        self.catalog_versions: dict[str, int] = {}

    def catalog_version(self, language: Language | str | None) -> int:
        """Returns the version of the catalog for a language.

        Args:
            language: Language of the cell, or ``None`` when not known.

        Returns:
            The version; 1 if it is not given or without a language.
        """
        return 1 if language is None else self.catalog_versions.get(str(language), 1)

    def params_hash(self, language: Language | str | None = None) -> str:
        """Returns the ``attack_params_hash`` of the cell of a language.

        Args:
            language: Language of the cell, or ``None``.

        Returns:
            The hash.
        """
        return attack_params_hash(
            self.attack_id, self.params, self.version, self.catalog_version(language)
        )

    def manifest_extra(self) -> dict[str, Any]:
        """Returns information of the attack for the manifest of the cell (e.g. prompt sha256)."""
        return {}

    def supports(self, language: Language | str) -> bool:
        """Tells whether the attack applies to a language (otherwise ``NOT_APPLICABLE``)."""
        return Language(language) in self.supported_languages

    @abstractmethod
    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Applies the attack to one sample.

        Args:
            code: Source code of the sample to attack.
            language: Language of the sample (``python``, ``java``, ``cpp`` or ``javascript``).
            ctx: Random generator, parsers, tools and pools for the sample.

        Returns:
            The outcome.
        """

    def apply_many(
        self, codes: Sequence[str], language: Language, ctxs: Sequence[AttackContext]
    ) -> list[AttackOutcome]:
        """Applies the attack to several samples.

        The attacks with external tools override it to work in batches. An error on one sample
        does not stop the others: it becomes ``TOOL_ERROR``.

        Args:
            codes: Source codes of the samples to attack.
            language: Language of the samples (``python``, ``java``, ``cpp`` or ``javascript``).
            ctxs: Contexts of the samples, in the same order.

        Returns:
            The outcomes, in the same order.
        """
        out: list[AttackOutcome] = []
        for code, ctx in zip(codes, ctxs, strict=True):
            out.append(self.safe_apply(code, language, ctx))
        return out

    def apply_with_method(
        self,
        parents: Sequence[Any],
        language: Language,
        ctxs: Sequence[AttackContext],
        setup: MethodSetup,
    ) -> list[AttackOutcome]:
        """Applies the attack with the generator of the method to the marked samples.

        Only the attacks with ``needs_method`` override it.

        Args:
            parents: Marked samples (``CodeSample``) to attack.
            language: Language of the samples (``python``, ``java``, ``cpp`` or ``javascript``).
            ctxs: Contexts of the samples, in the same order.
            setup: Adapter, configuration and model of the marked method.

        Returns:
            The outcomes, in the same order.

        Raises:
            ConfigError: Always, for the attacks that do not use the generator of the method.
        """
        raise ConfigError(f"{self.attack_id} does not use the method generator")

    def safe_apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Runs ``apply``, handling the common cases.

        Args:
            code: Source code of the sample to attack.
            language: Language of the sample (``python``, ``java``, ``cpp`` or ``javascript``).
            ctx: Random generator, parsers, tools and pools for the sample.

        Returns:
            ``NOT_APPLICABLE`` for an unsupported language, ``UNCHANGED`` for empty code,
            ``TOOL_ERROR`` if ``apply`` raises (one sample must not stop the cell), otherwise the
            outcome of ``apply``.
        """
        if not self.supports(language):
            return AttackOutcome(code, AttackStatus.NOT_APPLICABLE, {})
        if not code.strip():
            return AttackOutcome(code, AttackStatus.UNCHANGED, {"empty": True})
        try:
            return self.apply(code, language, ctx)
        except Exception as exc:
            logger.warning(
                "%s on %s: %s: %s", self.attack_id, ctx.sample_id, type(exc).__name__, exc
            )
            return tool_error(code, f"{type(exc).__name__}: {exc}")


def sample_rng(global_seed: int, attack_id: str, params_hash: str, sample_id: str) -> random.Random:
    """Returns the random generator of an attacked sample (SPEC §18).

    Args:
        global_seed: Global seed of the benchmark.
        attack_id: ID of the attack in the catalog (for example ``T1.4``).
        params_hash: ``attack_params_hash`` of the cell.
        sample_id: Identifier of the attacked sample.

    Returns:
        The generator.
    """
    return random.Random(derive_seed(global_seed, "attack", attack_id, params_hash, sample_id))


@dataclass(frozen=True)
class AttackGrid:
    """Grid of an attack: configuration file and combinations of parameters.

    Attributes:
        attack_id: ID of the attack in the catalog (for example ``T1.4``).
        path: File ``configs/attack/<file>.yaml`` of the grid.
        points: Combinations of parameters, one per cell.
        enabled: Whether the attack is enabled.
        negative_control: Points with the negative control (additional measure, D34, a row of
            ``docs/deviations.md``): the same
            attack applied to the baseline without watermark; each entry is a subset of the
            parameters that the point must have.
        catalog_version: Version of the catalog per language (``catalog_version``; the missing
            languages count as 1).
    """

    attack_id: str
    path: Path
    points: tuple[dict[str, Any], ...]
    enabled: bool = True
    negative_control: tuple[dict[str, Any], ...] = ()
    catalog_version: Mapping[str, int] = field(default_factory=dict)


def _product(space: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Returns the cartesian product of a ``space``, one dictionary per combination."""
    if not space:
        return [{}]
    keys = list(space)
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*space.values())]


@cache
def _grids(root: Path) -> dict[str, AttackGrid]:
    """Reads all the grids of a folder; cached by folder.

    Args:
        root: Folder of the attack configurations.

    Returns:
        ID of the attack → grid.

    Raises:
        ConfigError: If a file has no ``attack_id``, repeats an attack, has both ``space`` and
            ``points``, has a ``negative_control`` that matches no point, or has an invalid
            ``catalog_version``.
    """
    grids: dict[str, AttackGrid] = {}
    for path in sorted(root.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        attack_id = str(data.get("attack_id") or "")
        if not attack_id:
            raise ConfigError(f"{path}: attack_id is required")
        if attack_id in grids:
            raise ConfigError(
                f"{path}: attack {attack_id} already defined in {grids[attack_id].path}"
            )
        space = {str(k): list(v) for k, v in (data.get("space") or {}).items()}
        fixed = dict(data.get("fixed") or {})
        explicit = [dict(p) for p in (data.get("points") or [])]
        if explicit and space:
            raise ConfigError(f"{path}: use either space or points, not both")
        points = tuple({**fixed, **p} for p in (explicit or _product(space)))
        enabled = bool(data.get("enabled", True))
        control = tuple(dict(c) for c in (data.get("negative_control") or []))
        for match in control:
            if not any(match.items() <= p.items() for p in points):
                raise ConfigError(f"{path}: negative_control {match} matches no point")
        versions = {str(k): v for k, v in (data.get("catalog_version") or {}).items()}
        for lang, v in versions.items():
            if lang not in {str(x) for x in Language} or not isinstance(v, int) or v < 1:
                raise ConfigError(f"{path}: catalog_version {lang}: {v!r} is not valid")
        grids[attack_id] = AttackGrid(attack_id, path, points, enabled, control, versions)
    return grids


def attack_grid(attack_id: str, root: Path | None = None) -> AttackGrid:
    """Returns the grid of an attack from ``configs/attack/*.yaml``.

    Args:
        attack_id: ID of the attack in the catalog (for example ``T1.4``).
        root: Folder of the attack configurations; ``configs/attack`` by default.

    Returns:
        The grid.

    Raises:
        ConfigError: If the attack has no configuration file or is disabled (conditional
            attack T2.3, SPEC ``attack.t2_3.enabled``).
    """
    grids = _grids(root or config_dir() / "attack")
    if attack_id not in grids:
        raise ConfigError(f"no configs/attack/*.yaml for attack {attack_id} ({sorted(grids)})")
    grid = grids[attack_id]
    if not grid.enabled:
        raise ConfigError(f"attack {attack_id} is disabled ({grid.path}: enabled: false)")
    return grid


def make_attack(attack_id: str, params: Mapping[str, Any]) -> Attack:
    """Builds the registered attack with the given parameters.

    Args:
        attack_id: ID of the attack in the catalog (for example ``T1.4``).
        params: Parameters of the attack (one combination of its grid).

    Returns:
        The attack.
    """
    import bench.attacks.t1
    import bench.attacks.t2
    import bench.attacks.t3
    import bench.attacks.t4  # noqa: F401  (popola ATTACKS)
    from bench.registry import ATTACKS

    return ATTACKS.get(attack_id)(params)


def grid_attacks(
    attack_id: str, root: Path | None = None, language: Language | str | None = None
) -> dict[str, Attack]:
    """Builds the attacks of all the combinations of a grid.

    Args:
        attack_id: ID of the attack in the catalog (for example ``T1.4``).
        root: Folder of the attack configurations; ``configs/attack`` by default.
        language: Language of the cells, whose catalog version the hashes use.

    Returns:
        ``attack_params_hash`` → attack.
    """
    grid = attack_grid(attack_id, root)
    out: dict[str, Attack] = {}
    for params in grid.points:
        attack = make_attack(attack_id, params)
        attack.catalog_versions = dict(grid.catalog_version)
        out[attack.params_hash(language)] = attack
    return out


def negative_control_attacks(
    attack_id: str, root: Path | None = None, language: Language | str | None = None
) -> dict[str, Attack]:
    """Returns the points of a grid with the negative control on the baseline.

    Args:
        attack_id: ID of the attack in the catalog (for example ``T1.4``).
        root: Folder of the attack configurations; ``configs/attack`` by default.
        language: Language of the cells, whose catalog version the hashes use.

    Returns:
        ``attack_params_hash`` → attack, for the points that match ``negative_control`` (D34).
    """
    grid = attack_grid(attack_id, root)
    return {
        h: a
        for h, a in grid_attacks(attack_id, root, language).items()
        if any(match.items() <= a.params.items() for match in grid.negative_control)
    }


def resolve_attack(
    attack_id: str, params_hash: str | None, language: Language | str | None = None
) -> Attack:
    """Returns the attack of a cell from its hash.

    Args:
        attack_id: ID of the attack in the catalog (for example ``T1.4``).
        params_hash: ``attack_params_hash`` of the cell.
        language: Language of the cell, among whose hashes the search is made.

    Returns:
        The attack.

    Raises:
        ConfigError: If the hash is missing or not in the grid.
    """
    attacks = grid_attacks(attack_id, language=language)
    if params_hash is None or params_hash not in attacks:
        raise ConfigError(
            f"attack {attack_id}: attack_params_hash {params_hash} is not in the grid "
            f"({sorted(attacks)})"
        )
    return attacks[params_hash]
