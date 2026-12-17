"""Abstract stage, work cell, context and planning of the cells (SPEC §7.10).

Attributes:
    _UNSAFE: Characters replaced by ``_`` when a cell key becomes a file name.
"""

from __future__ import annotations

import functools
import itertools
import os
import re
import shutil
import socket
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from datetime import UTC, datetime
from typing import Any, ClassVar

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError
from bench.store.artifact_store import ArtifactStore
from bench.store.hashing import sha256_json
from bench.store.manifest import Manifest, ProvenanceCollector
from bench.store.refs import ArtifactRef

_UNSAFE = re.compile(r"[^A-Za-z0-9._=-]+")


@functools.lru_cache(maxsize=1)
def hardware() -> dict[str, str | None]:
    """Returns node, SLURM partition and GPU of the process.

    Decision of the user of 30 October 2026: the GPU type goes in the manifest of every cell,
    because A100 and H100 do not give identical numbers. The value is computed once per process.

    Returns:
        ``node``, ``slurm_partition``, ``slurm_job_id`` and ``gpu`` (``None`` without a visible GPU
        or ``nvidia-smi``).
    """
    gpu = None
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "", "-1") and shutil.which(
        "nvidia-smi"
    ):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=20, check=False,
            )  # fmt: skip
            gpu = out.stdout.strip().splitlines()[0] if out.stdout.strip() else None
        except (OSError, subprocess.SubprocessError):
            gpu = None
    return {
        "node": socket.gethostname(),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "gpu": gpu,
    }


@dataclass(frozen=True)
class Cell:
    """Smallest unit of work; the missing fields are ``None``.

    Attributes:
        method: Name of the method, if the stage varies by method.
        model_id: Identifier of the generator model.
        language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
        level: Data level (``L1``, ``L2`` or ``L3``).
        split: Split (``dev`` or ``test``).
        config_hash: ``config_hash`` of the configuration of the method (sweep or frozen one).
        attack_id: ID of the attack in the catalog (for example ``T2.2``).
        attack_params_hash: ``attack_params_hash`` of the point of the attack grid.
        source: Origin of the samples in the stage ``execute``: ``canonical``, ``llm_baseline``, and
            so on.
    """

    method: str | None = None
    model_id: str | None = None
    language: str | None = None
    level: str | None = None
    split: str | None = None
    config_hash: str | None = None
    attack_id: str | None = None
    attack_params_hash: str | None = None
    source: str | None = None

    def as_dict(self) -> dict[str, str | None]:
        """Returns the fields of the cell as a dictionary, in declaration order."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def key(self) -> str:
        """Returns the canonical key: only the set fields, in a fixed order; ``"all"`` if empty."""
        parts = [f"{k}={v}" for k, v in self.as_dict().items() if v is not None]
        return "__".join(parts) if parts else "all"

    def slug(self) -> str:
        """Returns the key with the characters unsafe for file names replaced by ``_``."""
        return _UNSAFE.sub("_", self.key())


class StageContext:
    """Dependencies and metadata passed to ``Stage.run`` for one (stage, cell) pair.

    Attributes:
        config: Validated configuration of the run.
        store: Artifact store where the stage reads and writes.
        provenance: Collector of the provenance written in every manifest.
        stage_name: Name of the running stage.
        cell: Cell being run; its fields go in the manifests.
        started_at: Start time of the cell, written in the manifests.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        store: ArtifactStore,
        provenance: ProvenanceCollector,
        stage_name: str,
        cell: Cell,
    ) -> None:
        """Initializes the context and records the start time.

        Args:
            config: Validated configuration of the run.
            store: Artifact store where the stage reads and writes.
            provenance: Collector of the provenance written in every manifest.
            stage_name: Name of the running stage.
            cell: Cell being run; its fields go in the manifests.
        """
        self.config = config
        self.store = store
        self.provenance = provenance
        self.stage_name = stage_name
        self.cell = cell
        self.started_at = datetime.now(UTC)

    def make_manifest(
        self,
        ref: ArtifactRef,
        *,
        n_rows_in: int | None,
        n_rows_out: int | None,
        n_rows_expected: int | None,
        inputs: Sequence[ArtifactRef] = (),
        config_hash: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Manifest:
        """Prepares the manifest of an output; the store adds hash, size and status.

        Args:
            ref: Artifact to write (kind and path).
            n_rows_in: Number of input rows, if meaningful.
            n_rows_out: Number of rows written.
            n_rows_expected: Number of rows expected (invariant I1), if known.
            inputs: Input artifacts; their data sha256 are recorded.
            config_hash: ``config_hash`` of the method configuration, if any.
            extra: Diagnostics of the stage; the hardware of :func:`hardware` is always added.

        Returns:
            The manifest, with status ``running``.
        """
        config_dump = self.config.model_dump(mode="json")
        input_hashes: dict[str, str] = {}
        for inp in inputs:
            manifest = self.store.read_manifest(inp)
            input_hashes[str(inp.path)] = (manifest.data_sha256 or "") if manifest else ""
        return Manifest(
            kind=ref.kind,
            stage=self.stage_name,
            cell=self.cell.as_dict(),
            config=config_dump,
            config_sha256=sha256_json(config_dump),
            config_hash=config_hash,
            extra={"hardware": hardware(), **(extra or {})},
            global_seed=self.config.global_seed,
            provenance=self.provenance.provenance,
            inputs=input_hashes,
            started_at=self.started_at,
            n_rows_in=n_rows_in,
            n_rows_out=n_rows_out,
            n_rows_expected=n_rows_expected,
        )


class Stage(ABC):
    """Stage of the pipeline.

    Attributes:
        name: Registered name of the stage.
        resources: Default class of resources (the ``ResourcePolicy`` can refine it).
        output_kinds: Kinds of artifact produced, used to find the producer of an input.
        cell_axes: Fields of ``Cell`` along which the stage varies (cartesian product).
        sweep_roles: HPO sweep (``hpo.grid``): roles of the grid points for which the stage has one
            cell per configuration (``Cell.config_hash``); empty means that the stage does not take
            part in the sweep.
        sweep_default_unhashed: In the sweep, the point with the hash of the default becomes the
            default cell (``config_hash = None``), that is the one planned without ``hpo.grid``:
            same key and therefore same bootstrap seeds (ADR-017 §5). Set for ``metrics`` and the
            imperceptibility stages (ADR-017 §7); the cells with an attack do so in every stage
            (ADR-017 §6).
        attack_points: Points of the attack grid: all (``grid``) or only those with the negative
            control on the baseline (``negative_control``, D34, a row of ``docs/deviations.md``).
        frozen_config: Whether the stage uses the frozen configuration also outside the test split
            (second key, T3.1): for the post-hoc methods of the registry the cells expand into the
            registered configurations on every split (phase P6 of ``PIPELINE_metodo.md``, the
            specification of the MultiMark library; :mod:`bench.hpo.posthoc_freeze`).
    """

    name: ClassVar[str]
    resources: ClassVar[ResourceClass]
    output_kinds: ClassVar[frozenset[str]]
    cell_axes: ClassVar[tuple[str, ...]] = ()
    sweep_roles: ClassVar[tuple[str, ...]] = ()
    sweep_default_unhashed: ClassVar[bool] = False
    attack_points: ClassVar[str] = "grid"
    frozen_config: ClassVar[bool] = False

    @classmethod
    def create(cls, config: ExperimentConfig) -> Stage:
        """Creates the stage; the stages that depend on the configuration override it."""
        return cls()

    @classmethod
    def normalize_cell(cls, cell: Cell) -> Cell | None:
        """Adapts a cell of the cartesian product (for example clears the axes not needed).

        ``None`` drops the cell; cells equal after the normalization count once.
        """
        return cell

    @classmethod
    def sweep_cell(cls, cell: Cell) -> bool:
        """Tells whether a cell (of a method) expands per configuration in the sweep."""
        return True

    @abstractmethod
    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the artifacts that the stage needs for the cell."""

    @abstractmethod
    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the artifacts that the stage produces for the cell."""

    @abstractmethod
    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Runs the stage on the cell; it must write all the ``outputs`` through ``ctx.store``."""


class CellPlanner:
    """Builds the cells of a stage from the lists of the configuration.

    Attributes:
        config: Validated configuration of the run.
        posthoc_guard: ``False`` only for read-only estimates (``estimate_closing_cost.py``): the
            test cells of the post-hoc methods are planned with the hashes of the registry even
            before the freeze.
    """

    def __init__(self, config: ExperimentConfig, posthoc_guard: bool = True) -> None:
        """Initializes the planner with the axes of the configuration.

        Without attacks the axis ``attack_id`` is ``None``: the stages that have it (execute,
        detect, metrics) plan the cells without an attack as before milestone M10.

        Args:
            config: Validated configuration of the run.
            posthoc_guard: ``False`` to skip the freeze checks of the post-hoc methods (read-only
                estimates).
        """
        self.config = config
        self.posthoc_guard = posthoc_guard
        self._axes: dict[str, list[str]] = {
            "method": list(config.methods),
            "model_id": list(config.models),
            "language": [str(x) for x in config.languages],
            "level": [str(x) for x in config.levels],
            "split": [str(x) for x in config.splits],
            "attack_id": list(config.attacks) or [None],  # type: ignore[list-item]
            "source": list(config.execution.sources),
        }

    def cells_for(self, stage: type[Stage]) -> list[Cell]:
        """Returns the cells of a stage.

        The cartesian product of the axes of the stage (a single empty cell if it has none),
        normalized, then expanded by HPO sweep, attack grid, post-hoc registry and frozen
        configuration.

        Args:
            stage: Stage class to plan.

        Returns:
            The cells, without duplicates.

        Raises:
            ConfigError: If an axis cannot be planned from the configuration, or a later step
                refuses the cells.
        """
        unknown = [a for a in stage.cell_axes if a not in self._axes]
        if unknown:
            raise ConfigError(f"stage '{stage.name}': cannot plan axes {unknown}")
        values = [self._axes[a] for a in stage.cell_axes]
        cells: list[Cell] = []
        for combo in itertools.product(*values):
            cell = stage.normalize_cell(Cell(**dict(zip(stage.cell_axes, combo, strict=True))))
            if cell is not None and cell not in cells:
                cells.append(cell)
        cells = self._attack_grid(stage, self._sweep(stage, cells))
        return self._selected(stage, self._posthoc(stage, cells))

    def _attack_grid(self, stage: type[Stage], cells: list[Cell]) -> list[Cell]:
        """Expands the cells with an attack into one cell per point of the attack grid.

        One cell per combination of the parameters of each attack (``configs/attack/*.yaml``), with
        ``Cell.attack_params_hash``, as the HPO sweep does for the methods (ADR-012). With
        ``attack_points`` only those points, for the attacks that have at least one of them in the
        list. There are no cells for the languages that the attack does not support (T4: Python and
        JavaScript only).

        Raises:
            ConfigError: If ``attack_points`` has hashes that are not points of the planned attacks.
        """
        if "attack_id" not in stage.cell_axes:
            return cells
        from bench.attacks.base import grid_attacks, negative_control_attacks

        control = stage.attack_points == "negative_control"
        points = negative_control_attacks if control else grid_attacks
        wanted = self.config.attack_points
        known: set[str] = set()
        out: list[Cell] = []
        for cell in cells:
            if cell.attack_id is None or cell.attack_params_hash is not None:
                out.append(cell)
                continue
            found = points(cell.attack_id, language=cell.language)
            known.update(found)
            if wanted is not None and set(found) & set(wanted):
                found = {h: a for h, a in found.items() if h in set(wanted)}
            out.extend(
                replace(cell, attack_params_hash=h)
                for h, attack in found.items()
                if cell.language is None or attack.supports(cell.language)
            )
        if wanted is not None and not control and any(c.attack_id for c in cells):
            unknown = sorted(set(wanted) - known)
            if unknown:
                raise ConfigError(f"attack_points not among the points of {self.config.attacks}: "
                                  f"{unknown}")  # fmt: skip
        return out

    def _posthoc(self, stage: type[Stage], cells: list[Cell]) -> list[Cell]:
        """Plans the post-hoc methods of the registry ``configs/freeze/posthoc.yaml`` (P6, ADR-019).

        On the test split only the frozen configurations, with the checks of
        :func:`bench.hpo.posthoc_freeze.plan_cells`; the other methods do not change.
        """
        from bench.hpo.posthoc_freeze import plan_cells

        return plan_cells(self.config, stage, cells, guard=self.posthoc_guard)

    def _selected(self, stage: type[Stage], cells: list[Cell]) -> list[Cell]:
        """On the test split, gives the cells the frozen configuration of the method (ADR-013).

        With ``hpo.use_selected`` (and outside a sweep) every cell with a method, ``split=test`` and
        no ``config_hash`` takes the hash from ``freeze/<method>.json``; a method that is not frozen
        stops the planning. The languages that are not applicable stay without a hash.
        """
        cfg = self.config
        if not cfg.hpo.use_selected or cfg.hpo.grid is not None:
            return cells
        if not {"method", "split"} <= set(stage.cell_axes):
            return cells
        from bench.hpo.freeze import selected_hash

        store = ArtifactStore(cfg.paths.artifacts)
        out: list[Cell] = []
        for cell in cells:
            if cell.method and cell.split == "test" and cell.config_hash is None:
                h = selected_hash(store, cell.method, str(cell.model_id), str(cell.language))
                out.append(replace(cell, config_hash=h))
            else:
                out.append(cell)
        return out

    def _sweep(self, stage: type[Stage], cells: list[Cell]) -> list[Cell]:
        """With ``hpo.grid``, expands the cells of the method into one cell per configuration of the
        grid.

        The cells without a method (for example the execution of the baseline) stay as they are;
        those of other methods are dropped. The stages without ``sweep_roles`` do not expand. The
        points of ``local`` expand only into their own (model, language) cells. With ``hpo.points``
        only the points with those hashes. For the cells with an attack (ADR-017 §6) the default
        stays the default cell in every stage.

        Raises:
            ConfigError: If ``hpo.points`` has hashes that are not in the grid.
        """
        method = self.config.hpo.grid
        if method is None or not stage.sweep_roles:
            return cells
        from bench.hpo.grid import sweep_points

        points = sweep_points(self.config, method, stage.sweep_roles)  # type: ignore[arg-type]
        wanted = self.config.hpo.points
        if wanted is not None:
            unknown = sorted(set(wanted) - {h for h, _ in points})
            if unknown:
                raise ConfigError(f"hpo.points not in the {method} grid: {unknown}")
            points = [(h, p) for h, p in points if h in set(wanted)]
        default: str | None = None
        if stage.sweep_default_unhashed or any(c.attack_id for c in cells):
            from bench.hpo.grid import resolve
            from bench.pipeline.stages.watermark import make_adapter

            default = resolve(self.config, make_adapter(self.config, method), None)[1]
        out: list[Cell] = []
        for cell in cells:
            if cell.method is None or not stage.sweep_cell(cell):
                out.append(cell)
            elif cell.method == method:
                unhashed = stage.sweep_default_unhashed or cell.attack_id is not None
                out.extend(
                    replace(cell, config_hash=None if unhashed and h == default else h)
                    for h, point in points
                    if point.applies_to(cell.model_id, cell.language)
                )
        return out
