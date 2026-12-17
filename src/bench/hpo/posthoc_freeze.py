"""Freeze and test-split check of the multi-bit post-hoc methods (phase P6, ADR-019).

P6 is a phase of ``PIPELINE_metodo.md``, the specification of the MultiMark library
(``third_party/multimark``). Decisions of the user of 24 November 2026 (points 2 and 3 of
``PIPELINE_metodo.md`` v1.3.16):

- **registry** ``configs/freeze/posthoc.yaml``: for ``mcss`` and ``multimark``, the
  configurations to freeze with a label (``main``; ``prudent`` and ``high_capacity``) and the
  commit of the library. The freeze (stage ``freeze``) writes in ``freeze/<method>.json`` one
  labelled cell per (model, language, configuration), without going through ``tune``;
- **check on the test split, for these methods only**: every planning of ``split=test`` cells
  refuses ``hpo.grid``, ``hpo.points``, ``hpo.use_selected=false``, a method that is not
  frozen, a ``config_hash`` that is not in the record, a patched copy at another commit or with
  other patches, and a configuration file or a threshold of the aggregated detection whose
  sha256 differs from the one in the record. Cells without ``config_hash`` expand into the
  frozen configurations. Nothing changes for the other methods (the gap of
  ``CellPlanner._selected`` with a grid, which skips the freeze, stays and is reported in
  ``docs/deviations.md``);
- **stages of the second key** (``frozen_config``: ``detect_k2``, ``calibrate_k2``,
  ``metrics_remark``): the cells of the methods of the registry expand into the registered
  configurations also on dev and before the freeze (k2 is calibrated on dev before 1 December,
  point 6), then into those of the record.

Attributes:
    AGGREGATED_LEVELS: Levels of the thresholds of the aggregated detection: development
        negatives of L1+L2.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import Field

from bench.config.builder import config_dir
from bench.domain.errors import ConfigError
from bench.domain.models import FrozenModel
from bench.hpo.freeze import FreezeRecord, file_sha256, load_freeze
from bench.store.artifact_store import ArtifactStore

if TYPE_CHECKING:
    from bench.config.schema import ExperimentConfig
    from bench.pipeline.stage import Cell, Stage

AGGREGATED_LEVELS = "L1L2"


class PosthocRegistry(FrozenModel):
    """Content of ``configs/freeze/posthoc.yaml``.

    Attributes:
        library_commit: Commit of the library of the post-hoc methods.
        methods: Method → label → configuration hash.
    """

    library_commit: str
    methods: dict[str, dict[str, str]] = Field(default_factory=dict)

    def labels(self, method: str) -> dict[str, str]:
        """Returns the registered configurations of a method.

        Args:
            method: Name of the method (for example ``mcss`` or ``multimark``).

        Returns:
            Label → configuration hash; empty for a method that is not registered.
        """
        return dict(self.methods.get(method, {}))


def registry_path(root: Path | None = None) -> Path:
    """Returns the path of the registry, under ``root`` or under ``configs/``."""
    return (root or config_dir()) / "freeze" / "posthoc.yaml"


@functools.lru_cache(maxsize=4)
def _load(path: str, mtime: float) -> PosthocRegistry:
    """Reads and validates the registry; cached by path and modification time.

    Args:
        path: Path of ``configs/freeze/posthoc.yaml``, as a string (part of the cache key).
        mtime: Modification time of the file, part of the cache key.

    Returns:
        The registry.

    Raises:
        ConfigError: If a method has no configuration or repeated hashes.
    """
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    registry = PosthocRegistry.model_validate(data)
    for method, labels in registry.methods.items():
        hashes = list(labels.values())
        if len(set(hashes)) != len(hashes) or not hashes:
            raise ConfigError(f"{path}: {method} needs distinct config hashes")
    return registry


def load_registry(root: Path | None = None) -> PosthocRegistry:
    """Loads the registry of the post-hoc methods.

    Args:
        root: Folder of the configuration; ``configs/`` by default.

    Returns:
        The registry, empty if the file does not exist.

    Raises:
        ConfigError: If the file is malformed or a method has repeated hashes.
    """
    path = registry_path(root)
    if not path.is_file():
        return PosthocRegistry(library_commit="", methods={})
    try:
        return _load(str(path), path.stat().st_mtime)
    except (ValueError, yaml.YAMLError) as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def is_registered(method: str | None) -> bool:
    """Tells whether a method is in the registry of the post-hoc methods."""
    return bool(method) and method in load_registry().methods


def config_files(method: str, root: Path | None = None) -> list[str]:
    """Lists the configuration files frozen with a method.

    Args:
        method: Name of the post-hoc method (for example ``mcss`` or ``multimark``).
        root: Folder of the configuration; ``configs/`` by default.

    Returns:
        Paths relative to ``configs/``: the method, its grid, the registry and all the attacks
        (sorted).
    """
    base = root or config_dir()
    attacks = sorted(p.relative_to(base).as_posix() for p in (base / "attack").glob("*.yaml"))
    return [f"method/{method}.yaml", f"hpo/{method}.yaml", "freeze/posthoc.yaml", *attacks]


def config_files_sha256(method: str, root: Path | None = None) -> dict[str, str]:
    """Computes the sha256 of the files of :func:`config_files`.

    Args:
        method: Name of the post-hoc method (for example ``mcss`` or ``multimark``).
        root: Folder of the configuration; ``configs/`` by default.

    Returns:
        Path → sha256, ``"missing"`` for a file that does not exist.
    """
    base = root or config_dir()
    return {name: file_sha256(base / name) or "missing" for name in config_files(method, root)}


def patches_sha256(adapter: Any) -> str | None:
    """Reads the list of the patches applied to the patched copy of a method.

    Args:
        adapter: Adapter of the method; its ``source()`` gives the patched copy.

    Returns:
        The content of ``build/patched/<copy>.patches.sha256``, stripped, or ``None`` if the
        file does not exist.
    """
    path = Path(f"{adapter.source().root}.patches.sha256")
    return path.read_text(encoding="utf-8").strip() if path.is_file() else None


def aggregated_path(method: str, model_id: str, cfg_hash: str, language: str = "python") -> str:
    """Returns the path of the thresholds τ_k of the aggregated detection.

    The aggregated detection is described in ``PIPELINE_metodo.md`` §5.10.

    ``scripts/report_aggregated.py calibrate`` writes them; the freeze records their sha256.

    Args:
        method: Name of the post-hoc method.
        model_id: Identifier of the generator model.
        cfg_hash: ``config_hash`` of the configuration whose thresholds are wanted.
        language: Language of the thresholds (only ``python`` for the post-hoc methods).

    Returns:
        The path, relative to the artifacts.
    """
    return f"aggregated/{method}/{model_id}/{cfg_hash}/{AGGREGATED_LEVELS}_{language}.json"


def _record_problems(
    cfg: ExperimentConfig, method: str, store: ArtifactStore, record: FreezeRecord
) -> list[str]:
    """Compares library, configuration files and aggregated thresholds with a freeze record.

    Args:
        cfg: Configuration of the run.
        method: Name of the post-hoc method.
        store: Artifact store with the aggregated thresholds and the freeze record.
        record: Freeze record of the method.

    Returns:
        The problems found, empty if everything matches.
    """
    from bench.pipeline.stages.watermark import make_adapter

    problems: list[str] = []
    adapter = make_adapter(cfg, method)
    commit = adapter.source_commit()
    if commit != record.library_commit:
        problems.append(f"patched library at {commit}, frozen at {record.library_commit}")
    patches = patches_sha256(adapter)
    if patches != record.library_patches_sha256:
        problems.append(f"patches of the library {patches}, frozen "
                        f"{record.library_patches_sha256}")  # fmt: skip
    now = config_files_sha256(method)
    for name in sorted(set(now) | set(record.files_sha256)):
        before = record.files_sha256.get(name)
        if now.get(name) != before:
            problems.append(
                f"configs/{name} changed after the freeze: " f"{before} -> {now.get(name)}"
            )
    for path, sha in sorted(record.aggregated_sha256.items()):
        got = file_sha256(store.root / path)
        if got != sha:
            problems.append(f"aggregated thresholds {path} changed ({sha} -> {got})")
    return problems


def check_frozen(cfg: ExperimentConfig, method: str, store: ArtifactStore) -> FreezeRecord:
    """Runs the checks of the test split for a method of the registry.

    The checks are point 3 of ``PIPELINE_metodo.md`` v1.3.16 (see the module docstring).

    Args:
        cfg: Configuration of the run.
        method: Name of the post-hoc method.
        store: Artifact store with the aggregated thresholds and the freeze record.

    Returns:
        The freeze record of the method.

    Raises:
        ConfigError: With the list of all the problems found.
    """
    hpo = cfg.hpo
    problems: list[str] = []
    if hpo.grid is not None:
        problems.append(f"hpo.grid={hpo.grid} is not allowed on the test split")
    if hpo.points is not None:
        problems.append("hpo.points is not allowed on the test split")
    if not hpo.use_selected:
        problems.append("hpo.use_selected=false is not allowed on the test split")
    record = load_freeze(store, method)
    if record is None:
        problems.append(f"{method} is not frozen: run `python scripts/freeze_method.py {method}`")
    elif record.library_commit is None:
        problems.append(f"freeze/{method}.json has no library commit (not a post-hoc freeze)")
    else:
        problems += _record_problems(cfg, method, store, record)
    if problems:
        raise ConfigError(
            f"{method} on the test split (P6 freeze check):\n"
            + "\n".join(f"  - {p}" for p in problems)
        )
    assert record is not None
    return record


def plan_cells(
    cfg: ExperimentConfig, stage: type[Stage], cells: list[Cell], guard: bool = True
) -> list[Cell]:
    """Expands the cells of the methods of the registry (see the module docstring).

    The other cells stay as they are. A cell whose language is not applicable stays without a
    hash, as in ``CellPlanner._selected``.

    Args:
        cfg: Configuration of the run.
        stage: Stage class of the cells; ``frozen_config`` stages also expand dev cells.
        cells: Cells planned so far, before the expansion into the frozen configurations.
        guard: ``False`` (read-only estimates only) skips the checks and uses the hashes of the
            registry when the method is not frozen.

    Returns:
        The planned cells.

    Raises:
        ConfigError: If the check of the test split fails, a pair has no frozen configuration,
            or a cell has a hash that is not registered.
    """
    from dataclasses import replace

    registry = load_registry()
    if not any(c.method in registry.methods for c in cells):
        return cells
    frozen_stage = bool(getattr(stage, "frozen_config", False))
    store = ArtifactStore(cfg.paths.artifacts)
    records: dict[str, FreezeRecord | None] = {}

    def record_of(method: str, test: bool) -> FreezeRecord | None:
        """Returns the freeze record of a method, checked on the test split, once per method."""
        key = f"{method}:{test and guard}"
        if key not in records:
            records[key] = (
                check_frozen(cfg, method, store) if test and guard else load_freeze(store, method)
            )
        return records[key]

    out: list[Cell] = []
    for cell in cells:
        method = cell.method
        test = cell.split == "test"
        if (
            method not in registry.methods
            or cell.model_id is None
            or cell.language is None
            or not (test or frozen_stage)
        ):
            out.append(cell)
            continue
        record = record_of(method, test)
        if record is not None and record.library_commit is not None:
            frozen = record.cells_for(cell.model_id, str(cell.language))
            if any(c.not_applicable for c in frozen):
                out.append(cell)
                continue
            hashes = [str(c.config_hash) for c in frozen if c.config_hash]
        else:
            hashes = list(registry.labels(method).values())
        if not hashes:
            raise ConfigError(f"{method} {cell.model_id} {cell.language}: no frozen configuration")
        if cell.config_hash is not None:
            if cell.config_hash not in hashes:
                raise ConfigError(
                    f"{cell.key()}: config_hash {cell.config_hash} is not registered for "
                    f"{method} (configs/freeze/posthoc.yaml, freeze/{method}.json): {hashes}"
                )
            out.append(cell)
            continue
        out.extend(replace(cell, config_hash=h) for h in hashes)
    return out
