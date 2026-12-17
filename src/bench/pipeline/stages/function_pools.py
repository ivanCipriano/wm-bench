"""Stage ``function_pools``: pool of Python functions for T2.5 (ADR-018 §4).

The pool follows §5.5 of ``PIPELINE_metodo.md``, the specification of the MultiMark library
(``third_party/multimark``); § numbers without a document refer to it.

One cell per language, Python only (the other languages stop the stage: T2.5 is Python only). If the
source runs out before ``MAX_FUNCTIONS`` functions (only on the test fixtures) the pool has the
functions found and the manifest says so (``exhausted``). Output
``data/function_pools/python.parquet`` (columns ``bench.data.function_pools.COLUMNS``): functions of
the CodeSearchNet **train** split read in a random order fixed by the seed
``derive_seed(global_seed, "function_pool", "python")``; filters and counts in
``bench.data.function_pools`` (manifest: ``stats``).

Attributes:
    logger: Logger of the module.
"""

from __future__ import annotations

import logging
import random
from typing import ClassVar

import pandas as pd
import pyarrow.parquet as pq

from bench.attacks.base import Attack, AttackPools
from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.data.function_pools import COLUMNS, MAX_FUNCTIONS, FunctionPoolBuilder
from bench.data.loaders.base import check_rows
from bench.domain.enums import Language
from bench.domain.errors import ConfigError, DataError
from bench.domain.ids import derive_seed
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.registry import STAGES
from bench.store.artifact_store import ArtifactStore
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)


def function_pool_ref(language: str) -> ArtifactRef:
    """Returns the reference of the function pool of a language (Python only).

    Args:
        language: Language of the pool; only ``python`` has one.

    Returns:
        The reference ``data/function_pools/<language>.parquet``.
    """
    return ArtifactRef.of("function_pools", f"data/function_pools/{language}.parquet")


def function_pool_seed(cfg: ExperimentConfig, language: str) -> int:
    """Derives the seed of the reading order of the source (§5.5).

    Args:
        cfg: Configuration of the experiment, for the global seed.
        language: Language of the pool; only ``python`` has one.

    Returns:
        The seed.
    """
    return derive_seed(cfg.global_seed, "function_pool", language)


def load_attack_pools(store: ArtifactStore, attack: Attack, language: str) -> AttackPools:
    """Loads the pools that an attack needs.

    Comments and names come from ``attack_pools`` (if ``needs_pools``), functions from
    ``function_pools`` (if ``needs_function_pool``), in the order of ``function_id``.

    Args:
        store: Artifact store with the pools.
        attack: Attack whose ``needs_*`` flags choose the pools.
        language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).

    Returns:
        The pools; those that the attack does not need are empty.
    """
    comments: tuple[str, ...] = ()
    names: tuple[str, ...] = ()
    functions: tuple[str, ...] = ()
    if attack.needs_pools:
        from bench.data.attack_pools import AttackPool
        from bench.pipeline.stages.attack_pools import attack_pool_ref

        pool = store.read_model(attack_pool_ref(language), AttackPool)
        comments, names = tuple(pool.comments), tuple(pool.names)
    if attack.needs_function_pool:
        table = store.read_table(function_pool_ref(language)).sort_values("function_id")
        functions = tuple(str(c) for c in table["code"])
    return AttackPools(comments, names, functions)


@STAGES.register("function_pools")
class FunctionPoolsStage(Stage):
    """Python functions of CodeSearchNet train for T2.5.

    Attributes:
        config: Validated configuration, if given.
    """

    name: ClassVar[str] = "function_pools"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"function_pools"})
    cell_axes: ClassVar[tuple[str, ...]] = ("language",)

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        """Initializes the stage.

        Args:
            config: Validated configuration; required by ``run``.
        """
        self.config = config

    @classmethod
    def create(cls, config: ExperimentConfig) -> Stage:
        """Creates the stage with the configuration."""
        return cls(config)

    def _cfg(self) -> ExperimentConfig:
        """Returns the configuration.

        Raises:
            ConfigError: If the stage has no configuration.
        """
        if self.config is None:
            raise ConfigError("function_pools needs the experiment configuration")
        return self.config

    @staticmethod
    def _language(cell: Cell) -> Language:
        """Returns the language of a cell, which must be Python.

        Raises:
            ConfigError: If the language of the cell is not Python (T2.5 is Python only).
        """
        lang = Language(str(cell.language))
        if lang is not Language.PYTHON:
            raise ConfigError(f"function_pools: Python only (T2.5), got {lang}")
        return lang

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns no inputs: the stage reads the dataset file directly."""
        return []

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the function pool of the language of the cell."""
        return [function_pool_ref(str(self._language(cell)))]

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Builds the function pool of the cell and writes it with its manifest.

        The expected rows of the manifest (I1) are ``MAX_FUNCTIONS``, or fewer only when the source
        was read to the end (``exhausted``).

        Raises:
            DataError: If the source file is missing or no function passes the filters.
        """
        lang = self._language(cell)
        cfg = self._cfg()
        spec = cfg.datasets["codesearchnet"]
        role = f"{lang}/train"
        path = spec.file(role)
        if not path.is_file():
            raise DataError(f"file not found: {path}")
        table = pq.read_table(path, columns=["whole_func_string", "repository_name"])
        check_rows(spec, role, table.num_rows)
        order = list(range(table.num_rows))
        random.Random(function_pool_seed(cfg, str(lang))).shuffle(order)
        codes = table.column("whole_func_string")
        repos = table.column("repository_name")
        builder = FunctionPoolBuilder(MAX_FUNCTIONS)
        for i in order:
            if builder.full:
                break
            builder.add(str(codes[i].as_py() or ""), str(repos[i].as_py() or ""))
            if builder.scanned % 20_000 == 0:
                logger.info("%s: %d scanned, %d kept", cell.key(), builder.scanned,
                            len(builder.rows))  # fmt: skip
        if not builder.rows:
            raise DataError("function_pools: no function passed the filters")
        frame = pd.DataFrame(builder.rows, columns=list(COLUMNS))
        ref = function_pool_ref(str(lang))
        stats = builder.stats()
        ctx.store.write_table(
            ref,
            frame,
            ctx.make_manifest(
                ref,
                inputs=[],
                n_rows_in=builder.scanned,
                n_rows_out=len(frame),
                n_rows_expected=MAX_FUNCTIONS if builder.full else len(frame),
                extra={
                    "stats": stats,
                    "rows": table.num_rows,
                    "source": "codesearchnet/train",
                    "seed": function_pool_seed(cfg, str(lang)),
                    "exhausted": not builder.full,
                },  # fmt: skip
            ),
        )
        logger.info("%s: %d functions from %d scanned (%d rows)", ref.path, len(frame),
                    builder.scanned, table.num_rows)  # fmt: skip
