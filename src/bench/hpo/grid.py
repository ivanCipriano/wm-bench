"""HPO grids (SPEC §14.1) and resolution of the hyperparameters of a cell.

A grid is in ``configs/hpo/<method>.yaml``::

    method: stone
    space:                 # Cartesian product (protocol names)
      gamma: [0.25, 0.5]
      delta: [0.5, 1.0]
    include:               # extra points, e.g. the default of the code
      - {gamma: 0.5, delta: 1.0}
    replay:                # optional (PromptMark, ADR-009)
      fixed: {iter_cap: 5, z_threshold: 1000000.0}
    local:                 # optional: points only for some cells (model, language)
      - hparams: {gamma: 0.25, delta: 5.0}
        cells: [{model_id: deepseek_coder_6p7b, language: python}]

With ``replay`` the points of ``space`` are not generated: they are derived from a
**trajectory** (the point with the values of ``fixed``), one per combination of the other
hyperparameters. The points of ``include`` are always generated. The points of ``local`` (local
extension of the grid, D31) enter the sweep and the selection **only** of the listed cells: the
other cells keep the previous grid.

Each point has a ``config_hash`` (``MethodAdapter.config_hash``): the cells of a sweep carry the
hash in the field ``Cell.config_hash`` and the stages get the hyperparameters from it with
:func:`resolve`. A cell without a hash uses the default configuration of the method (until the
HPO).

Attributes:
    Role: Role of a grid point: ``candidate`` or ``trajectory``.
    PARTS: Parts of a sweep (``hpo.part``).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from bench.config.builder import config_dir
from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError

Role = Literal["candidate", "trajectory"]
PARTS = ("all", "trajectories", "candidates")


@dataclass(frozen=True)
class GridPoint:
    """A configuration of the grid.

    Attributes:
        hparams: Hyperparameters (protocol names).
        role: ``candidate`` (it enters the selection) or ``trajectory`` (generation only, from
            which the candidates are replayed, ADR-009).
        trajectory: For replayed candidates, the hyperparameters of the trajectory.
        cells: For the points of ``local``, the cells (model, language) where they apply;
            ``None`` means all.
    """

    hparams: dict[str, Any]
    role: Role = "candidate"
    trajectory: dict[str, Any] | None = None
    cells: tuple[tuple[str, str], ...] | None = None

    def applies_to(self, model_id: str | None, language: str | None) -> bool:
        """Tells whether the point applies to a cell.

        A missing axis (``None``) excludes nothing.

        Args:
            model_id: Model of the cell, or ``None``.
            language: Language of the cell, or ``None``.

        Returns:
            ``True`` if the point has no cells, or one of its cells matches.
        """
        if self.cells is None:
            return True
        return any(
            (model_id is None or model_id == m) and (language is None or language == lang)
            for m, lang in self.cells
        )


@dataclass(frozen=True)
class Grid:
    """Grid of a method: candidates (default included) and trajectories.

    Attributes:
        method: Name of the method.
        points: Points of the grid.
    """

    method: str
    points: list[GridPoint] = field(default_factory=list)

    def candidates(
        self, model_id: str | None = None, language: str | None = None
    ) -> list[GridPoint]:
        """Returns the candidates; with model and language, only those of that cell.

        Args:
            model_id: Model of the cell, or ``None``.
            language: Language of the cell, or ``None``.

        Returns:
            The candidate points.
        """
        return [
            p for p in self.points if p.role == "candidate" and p.applies_to(model_id, language)
        ]

    def trajectories(self) -> list[GridPoint]:
        """Returns the trajectory points."""
        return [p for p in self.points if p.role == "trajectory"]

    def part(self, part: str) -> list[GridPoint]:
        """Returns the points of a part of the sweep.

        Args:
            part: ``all`` (trajectories, then candidates), ``trajectories`` or ``candidates``.

        Returns:
            The points.

        Raises:
            ConfigError: If ``part`` is not in ``PARTS``.
        """
        if part not in PARTS:
            raise ConfigError(f"unknown hpo.part {part!r}; expected one of {PARTS}")
        if part == "trajectories":
            return self.trajectories()
        if part == "candidates":
            return self.candidates()
        return [*self.trajectories(), *self.candidates()]


def _product(space: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Returns the Cartesian product of the axes as a list of configurations.

    Args:
        space: Values of each hyperparameter.

    Returns:
        One configuration per combination; empty if ``space`` is empty.
    """
    if not space:
        return []
    keys = list(space)
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*space.values())]


def grid_path(method: str, root: Path | None = None) -> Path:
    """Returns the path of the grid of a method.

    Args:
        method: Name of the method.
        root: Folder of the grids; ``None`` uses ``configs/hpo``.

    Returns:
        The path of ``<method>.yaml``.
    """
    return (root or config_dir() / "hpo") / f"{method}.yaml"


def load_grid(method: str, root: Path | None = None) -> Grid:
    """Loads the grid of ``configs/hpo/<method>.yaml``.

    Args:
        method: Name of the method.
        root: Folder of the grids; ``None`` uses ``configs/hpo``.

    Returns:
        The grid.

    Raises:
        ConfigError: If the file is missing or malformed, if ``replay.fixed`` does not name
            hyperparameters of ``space``, or if there are duplicated points.
    """
    path = grid_path(method, root)
    if not path.is_file():
        raise ConfigError(f"no HPO grid for {method}: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if data.get("method") != method:
        raise ConfigError(f"{path}: method must be {method!r}, got {data.get('method')!r}")
    space = {str(k): list(v) for k, v in (data.get("space") or {}).items()}
    include = [dict(p) for p in (data.get("include") or [])]
    replay = data.get("replay")
    points: list[GridPoint] = []
    if replay:
        fixed = dict(replay.get("fixed") or {})
        if not fixed or not set(fixed) <= set(space):
            raise ConfigError(f"{path}: replay.fixed must name hyperparameters of space")
        free = {k: v for k, v in space.items() if k not in fixed}
        for base in _product(free) or [{}]:
            trajectory = {**base, **fixed}
            points.append(GridPoint(trajectory, role="trajectory"))
        for hp in _product(space):
            trajectory = {**hp, **fixed}
            points.append(GridPoint(hp, trajectory=trajectory))
    else:
        points.extend(GridPoint(hp) for hp in _product(space))
    points.extend(GridPoint(hp) for hp in include)
    points.extend(_local_points(path, data.get("local") or []))
    keys = [repr(sorted(p.hparams.items())) + p.role for p in points]
    if len(set(keys)) != len(keys):
        raise ConfigError(f"{path}: duplicated grid points")
    return Grid(method, points)


def _local_points(path: Path, entries: list[Any]) -> list[GridPoint]:
    """Builds the points of ``local``: ``{hparams: {...}, cells: [{model_id, language}, ...]}``.

    Args:
        path: File of the grid, for the error messages.
        entries: Entries of ``local``.

    Returns:
        The points, each with its sorted cells.

    Raises:
        ConfigError: If an entry does not have exactly ``hparams`` and ``cells``, or if its
            cells are not a non-empty list of ``model_id``/``language``.
    """
    points: list[GridPoint] = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"hparams", "cells"}:
            raise ConfigError(f"{path}: each local point needs exactly 'hparams' and 'cells'")
        cells = entry["cells"] or []
        if not cells or not all(
            isinstance(c, dict) and set(c) == {"model_id", "language"} for c in cells
        ):
            raise ConfigError(f"{path}: local cells must be a non-empty list of model_id/language")
        pairs = tuple(sorted({(str(c["model_id"]), str(c["language"])) for c in cells}))
        points.append(GridPoint(dict(entry["hparams"]), cells=pairs))
    return points


def _grid_or_default(cfg: ExperimentConfig, adapter: Any) -> Grid:
    """Returns the grid of the method if it exists, otherwise only the default (no HPO).

    Args:
        cfg: Configuration of the experiment.
        adapter: Adapter of the method.

    Returns:
        The grid.
    """
    method = str(adapter.name)
    if grid_path(method).is_file():
        return load_grid(method)
    return Grid(method, [GridPoint(dict(cfg.methods_catalog[method].default_hparams))])


def hashed_points(cfg: ExperimentConfig, adapter: Any) -> dict[str, GridPoint]:
    """Maps ``config_hash`` → point for all the points of the grid.

    The map is computed once and cached on the adapter (``_grid_points``).

    Args:
        cfg: Configuration of the experiment.
        adapter: Adapter of the method.

    Returns:
        The map.
    """
    cached: dict[str, GridPoint] | None = getattr(adapter, "_grid_points", None)
    if cached is None:
        cached = {adapter.config_hash(p.hparams): p for p in _grid_or_default(cfg, adapter).points}
        adapter._grid_points = cached
    return cached


def resolve(
    cfg: ExperimentConfig, adapter: Any, config_hash: str | None
) -> tuple[dict[str, Any], str, GridPoint]:
    """Resolves the hyperparameters, the hash and the grid point of a cell.

    Without a hash: the default configuration of the method.

    Args:
        cfg: Configuration of the experiment.
        adapter: Adapter of the method.
        config_hash: Configuration hash of the cell, or ``None``.

    Returns:
        The hyperparameters, the configuration hash and the grid point.

    Raises:
        ConfigError: If the hash matches neither the default nor a point of the grid.
    """
    default = adapter.default_hparams()
    default_hash = adapter.config_hash(default)
    if config_hash is None or config_hash == default_hash:
        return default, default_hash, GridPoint(default)
    point = hashed_points(cfg, adapter).get(config_hash)
    if point is None:
        raise ConfigError(f"{adapter.name}: config_hash {config_hash} is not in the HPO grid")
    return dict(point.hparams), config_hash, point


def sweep_points(
    cfg: ExperimentConfig, method: str, roles: tuple[Role, ...]
) -> list[tuple[str, GridPoint]]:
    """Lists the (hash, point) pairs of the sweep of a method (``hpo.part``), without repeats.

    The points of ``local`` carry their cells.

    Args:
        cfg: Configuration of the experiment.
        method: Name of the method.
        roles: Roles of the points to keep.

    Returns:
        The pairs, in the order of the grid.
    """
    from bench.pipeline.stages.watermark import make_adapter

    adapter = make_adapter(cfg, method)
    grid = load_grid(method)
    out: list[tuple[str, GridPoint]] = []
    for point in grid.part(cfg.hpo.part):
        if point.role in roles:
            h = adapter.config_hash(point.hparams)
            if all(h != seen for seen, _ in out):
                out.append((h, point))
    return out


def sweep_hashes(cfg: ExperimentConfig, method: str, roles: tuple[Role, ...]) -> list[str]:
    """Lists the hashes of the configurations of the sweep of a method (all the cells).

    Args:
        cfg: Configuration of the experiment.
        method: Name of the method.
        roles: Roles of the points to keep.

    Returns:
        The hashes.
    """
    return [h for h, _ in sweep_points(cfg, method, roles)]
