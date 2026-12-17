"""Stage ``watermark``: samples marked by the methods during generation (SPEC §15.2; ADR-008).

One cell = (method, model, level, language, split), with the default configuration of the method
(until the HPO). Output
``watermarked/<method>/<model>/<config_hash>/<level>_<language>_<split>.parquet`` with N
``CodeSample`` samples per problem (``source=llm_watermarked``), same prompt and same seed as the
baseline; the languages not supported by the method give N ``NOT_APPLICABLE`` rows (invariant I1).

**Resume:** the work folder of the worker is stable per cell
(``_runs/watermark/<method>/<model>/<cfg>/<cell>/``): when the stage is run again, the runner of the
shim skips the items already written in ``results.jsonl``.

**HPO sweep** (``hpo.grid``, milestone M8): one cell per configuration of the grid
(``Cell.config_hash``, hyperparameters from :func:`bench.hpo.grid.resolve`). The rebuilt PromptMark
candidates (ADR-009) do not call the worker: they are derived from the results of the trajectory
(``_runs/watermark/.../<trajectory hash>/<cell>/results.jsonl``), an input of the cell.

Stage ``generate_baseline_twin`` (D20; D numbers are rows of ``docs/deviations.md``): for the
methods with ``twin_baseline`` (MCGMark), the same generation as the method with the watermark
turned off (same worker and environment, same prompt and prefill, same seeds per sample). Output
``baseline/<model>/twin/<method>/<config_hash>/<level>_<language>_<split>.parquet``,
``llm_baseline`` samples with ``method`` set. It is the reference baseline of the method for
ΔPass@1, CodeBLEU, ΔPPL and the adversarial classifier; the comparison with the normal baseline is
secondary.

Attributes:
    logger: Logger of the module.
    KEY_ID: Main watermark key (SPEC §9.6).
    WORKER_FACTORY: Factory of the worker client; the tests replace it to use local interpreters.
"""

from __future__ import annotations

import logging
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import pandas as pd

from bench.config.builder import repo_root
from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError
from bench.domain.models import CodeSample, Problem
from bench.generation.decoding import neutral_settings
from bench.generation.prompt_builder import PromptBuilder
from bench.hpo.grid import GridPoint, resolve
from bench.methods.base import EMBED_COLUMNS, CodeEmbedder, MethodAdapter, PromptEmbedder
from bench.methods.worker_client import WorkerClient
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.pipeline.stages.generate_baseline import (
    baseline_ref,
    decoding_for,
    decoding_overrides,
    problems_ref,
)
from bench.registry import METHODS, STAGES
from bench.store.hashing import sha256_json
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)

KEY_ID = "k1"


def make_worker_client(cfg: ExperimentConfig, timeout_s: float) -> WorkerClient:
    """Creates the worker client with the interpreters of ``configs/envs/envs.yaml``.

    The workers get ``WMB_TMP``, a temporary folder outside repository, artifacts and datasets, for
    the code that the methods run (for example the examples of the PromptMark loop).

    Args:
        cfg: Configuration of the experiment (environments and paths).
        timeout_s: Timeout of one worker call, in seconds.

    Returns:
        The client.
    """
    return WorkerClient(
        envs={name: spec.python for name, spec in cfg.envs.items()},
        shims_root=repo_root() / "shims",
        timeout_s=timeout_s,
        env={"WMB_TMP": str(cfg.paths.tmp)},
    )


WORKER_FACTORY: Callable[[ExperimentConfig, float], WorkerClient] = make_worker_client


def make_adapter(cfg: ExperimentConfig, method: str) -> MethodAdapter:
    """Creates the registered adapter of a method, with its worker client.

    Args:
        cfg: Configuration of the experiment, with the catalog of the methods.
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).

    Returns:
        The adapter.

    Raises:
        ConfigError: If the method has no ``configs/method/<method>.yaml``.
    """
    import bench.methods.adapters  # noqa: F401  (popola METHODS)

    if method not in cfg.methods_catalog:
        raise ConfigError(f"no configs/method/{method}.yaml")
    method_cfg = cfg.methods_catalog[method]
    return METHODS.get(method)(method_cfg, cfg, WORKER_FACTORY(cfg, method_cfg.worker_timeout_s))


def twin_config_hash(cfg: ExperimentConfig, adapter: MethodAdapter, cfg_hash: str | None) -> str:
    """Returns the hash of the twin baseline used by the configuration ``cfg_hash``.

    It is the hash of the hyperparameters that matter for the twin only
    (:meth:`MethodAdapter.twin_hparams`, D32).

    Args:
        cfg: Configuration of the experiment.
        adapter: Adapter of the method, which hashes the twin hyperparameters.
        cfg_hash: ``config_hash`` of the configuration, or ``None`` for the default.

    Returns:
        The ``config_hash`` of the twin.
    """
    hp = resolve(cfg, adapter, cfg_hash)[0]
    return adapter.config_hash(adapter.twin_hparams(hp))


def watermarked_ref(
    method: str, model_id: str, cfg_hash: str, level: str, language: str, split: str
) -> ArtifactRef:
    """Returns the reference of the marked samples of a cell.

    Args:
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        model_id: Identifier of the generator model.
        cfg_hash: ``config_hash`` of the configuration of the method.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
        split: Split of the cell (``dev`` or ``test``).

    Returns:
        The reference of the parquet file.
    """
    return ArtifactRef.of(
        "watermarked",
        f"watermarked/{method}/{model_id}/{cfg_hash}/{level}_{language}_{split}.parquet",
    )


def _success_rate(statuses: Counter[str]) -> float | None:
    """Returns the embedding success rate: OK / (OK + PARTIAL + FAILED), without NOT_APPLICABLE.

    ``None`` if no sample is applicable.
    """
    applicable = sum(n for status, n in statuses.items() if status != "NOT_APPLICABLE")
    return round(statuses.get("OK", 0) / applicable, 6) if applicable else None


def _summary(values: list[Any]) -> dict[str, Any] | None:
    """Returns mean, median, minimum and maximum of the measured values (``None`` if none)."""
    data = sorted(float(v) for v in values if v is not None)
    if not data:
        return None
    return {
        "n": len(data),
        "mean": round(statistics.fmean(data), 3),
        "median": statistics.median(data),
        "min": data[0],
        "max": data[-1],
    }


def baseline_twin_ref(
    method: str, model_id: str, cfg_hash: str, level: str, language: str, split: str
) -> ArtifactRef:
    """Returns the reference of the twin baseline of a method (D20).

    Args:
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        model_id: Identifier of the generator model.
        cfg_hash: ``config_hash`` of the twin.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
        split: Split of the cell (``dev`` or ``test``).

    Returns:
        The reference of the parquet file.
    """
    return ArtifactRef.of(
        "baseline_twin",
        f"baseline/{model_id}/twin/{method}/{cfg_hash}/{level}_{language}_{split}.parquet",
    )


@STAGES.register("watermark")
class WatermarkStage(Stage):
    """Embedding of the watermark during generation (``PromptEmbedder`` methods).

    Post-hoc methods (``CodeEmbedder``) mark the baseline instead.

    Attributes:
        config: Validated configuration, if given.
        watermark: ``False`` in the twin baseline stage, which generates without watermark.
    """

    name: ClassVar[str] = "watermark"
    resources: ClassVar[ResourceClass] = ResourceClass.GPU_NVIDIA
    output_kinds: ClassVar[frozenset[str]] = frozenset({"watermarked"})
    cell_axes: ClassVar[tuple[str, ...]] = ("method", "model_id", "level", "language", "split")
    sweep_roles: ClassVar[tuple[str, ...]] = ("trajectory", "candidate")
    watermark: ClassVar[bool] = True

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        """Initializes the stage with an empty adapter cache.

        Args:
            config: Validated configuration; required by ``run``.
        """
        self.config = config
        self._adapters: dict[str, MethodAdapter] = {}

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
            raise ConfigError("watermark needs the experiment configuration")
        return self.config

    def adapter(self, method: str) -> MethodAdapter:
        """Returns the adapter of a method, created once per stage."""
        if method not in self._adapters:
            self._adapters[method] = make_adapter(self._cfg(), method)
        return self._adapters[method]

    @staticmethod
    def _require(cell: Cell) -> tuple[str, str, str, str, str]:
        """Returns method, model, level, language and split of the cell.

        Raises:
            ConfigError: If one of them is missing.
        """
        if not (cell.method and cell.model_id and cell.level and cell.language and cell.split):
            raise ConfigError(
                f"watermark needs method, model_id, level, language, split: {cell.key()}"
            )
        return cell.method, cell.model_id, cell.level, cell.language, cell.split

    def cell_config(self, cell: Cell) -> tuple[dict[str, Any], str, GridPoint]:
        """Returns hyperparameters, hash and grid point of the cell (the default without a hash)."""
        return resolve(self._cfg(), self.adapter(str(cell.method)), cell.config_hash)

    def config_hash(self, cell: Cell | str) -> str:
        """Returns the configuration hash of the cell (with a method name: the default one)."""
        return self.cell_config(Cell(method=cell) if isinstance(cell, str) else cell)[1]

    def trajectory_hash(self, cell: Cell) -> str | None:
        """Returns the hash of the trajectory from which the cell is rebuilt (ADR-009), if any.

        On the test split the frozen configuration runs directly (ADR-013): the rebuild only saves
        the sweep on dev, and ADR-009 guarantees its equivalence with the direct run.
        """
        point = self.cell_config(cell)[2]
        if point.trajectory is None or cell.split == "test":
            return None
        return self.adapter(str(cell.method)).config_hash(point.trajectory)

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the problems, the baseline for post-hoc methods and the trajectory, if any."""
        method, model_id, level, language, split = self._require(cell)
        refs = [problems_ref(level, language)]
        if isinstance(self.adapter(method), CodeEmbedder):  # post-hoc: starts from the baseline
            refs.append(baseline_ref(model_id, level, language, split))
        trajectory = self.trajectory_hash(cell) if self.watermark else None
        if trajectory is not None:
            refs.append(watermarked_ref(method, model_id, trajectory, level, language, split))
        return refs

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the marked samples of the cell."""
        method, model_id, level, language, split = self._require(cell)
        return [watermarked_ref(method, model_id, self.config_hash(cell), level, language, split)]

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Generates the marked samples of the cell and writes them.

        Candidates of a trajectory are rebuilt instead of generated (ADR-009).

        ClassEval problems use the decoding override of their dataset (2,048 tokens, D40).

        Raises:
            ConfigError: If the method does not embed from prompts, or has no twin baseline in the
                twin stage.
        """
        cfg = self._cfg()
        method, model_id, level, language, split = self._require(cell)
        adapter = self.adapter(method)
        if isinstance(adapter, CodeEmbedder) and self.watermark:
            self._run_post_hoc(cell, ctx, adapter)
            return
        if not isinstance(adapter, PromptEmbedder):
            raise ConfigError(f"{method} does not embed from prompts (stage watermark)")
        if not self.watermark and not adapter.twin_baseline:
            raise ConfigError(f"{method} has no twin baseline (stage {self.name})")
        model = cfg.models_catalog[model_id]
        decoding = decoding_for(cfg, level)
        prompts = PromptBuilder.from_config(cfg.prompt)
        hp, cfg_hash, point = self.cell_config(cell)

        table = ctx.store.read_table(problems_ref(level, language))
        table = table[table["split"] == split]
        problems = sorted(
            (Problem.model_validate(r) for r in table.to_dict(orient="records")),
            key=lambda p: p.problem_key,
        )
        run_dir = (
            ctx.store.root
            / "_runs"
            / ("watermark" if self.watermark else "baseline_twin")
            / method
            / model_id
            / cfg_hash
            / f"{level}_{language}_{split}"
        )
        request_decoding = {**neutral_settings(decoding), "torch_dtype": model.dtype}
        by_dataset = {
            d: {**neutral_settings(dec), "torch_dtype": model.dtype}
            for d, dec in decoding_overrides(cfg, level, problems).items()
        }
        supported = adapter.supports(language)
        logger.info(
            "%s: %d problems, method %s %s (config %s)",
            cell.key(),
            len(problems),
            method,
            "supported" if supported else "NOT_APPLICABLE",
            cfg_hash,
        )
        trajectory_hash = self.trajectory_hash(cell) if self.watermark else None
        if trajectory_hash is not None:
            # Candidate rebuilt from the trajectory (ADR-009): no generation.
            trajectory_dir = run_dir.parent.parent / trajectory_hash / run_dir.name
            result = adapter.embed_from_trajectory(  # type: ignore[attr-defined]
                problems, hp, model, KEY_ID, decoding.n, trajectory_dir
            )
        else:
            result = adapter.embed_from_prompts(
                problems,
                hp,
                model,
                KEY_ID,
                request_decoding,
                decoding.n,
                prompts,
                run_dir,
                watermark=self.watermark,
                decoding_by_dataset=by_dataset or None,
            )
        introspect = adapter.introspect() if supported else {}
        self._write(
            ctx,
            cell,
            problems,
            result.samples,
            decoding.n,
            hp,
            cfg_hash,
            result,
            introspect,
            prompts,
            adapter.seed_scheme(),
        )

    def _run_post_hoc(self, cell: Cell, ctx: StageContext, adapter: CodeEmbedder) -> None:
        """Runs a post-hoc method (ACW, SPEC §9.2): one marked sample per baseline sample.

        With ``posthoc_datasets`` only the problems of those datasets are kept (P6: L3 = ClassEval
        only, decision of 24 November 2026).
        """
        cfg = self._cfg()
        method, model_id, level, language, split = self._require(cell)
        model = cfg.models_catalog[model_id]
        hp, cfg_hash, _ = self.cell_config(cell)
        table = ctx.store.read_table(problems_ref(level, language))
        table = table[table["split"] == split]
        problems = sorted(
            (Problem.model_validate(r) for r in table.to_dict(orient="records")),
            key=lambda p: p.problem_key,
        )
        baseline = ctx.store.read_table(baseline_ref(model_id, level, language, split))
        parents = sorted(
            (CodeSample.model_validate(r) for r in baseline.to_dict(orient="records")),
            key=lambda s: (s.problem_key, s.sample_index or 0),
        )
        if cfg.posthoc_datasets is not None:
            problems, parents = only_datasets(problems, parents, cfg.posthoc_datasets, cell.key())
        run_dir = (
            ctx.store.root / "_runs" / "watermark" / method / model_id / cfg_hash
            / f"{level}_{language}_{split}"
        )  # fmt: skip
        supported = adapter.supports(language)
        logger.info(
            "%s: %d baseline samples, method %s %s (config %s)",
            cell.key(),
            len(parents),
            method,
            "supported" if supported else "NOT_APPLICABLE",
            cfg_hash,
        )
        result = adapter.embed_from_code(parents, hp, model, KEY_ID, run_dir)
        introspect = adapter.introspect() if supported else {}
        n = len(parents) // max(1, len(problems))
        self._write(
            ctx,
            cell,
            problems,
            result.samples,
            n,
            hp,
            cfg_hash,
            result,
            introspect,
            PromptBuilder.from_config(cfg.prompt),
            adapter.seed_scheme(),
        )

    def _write(
        self,
        ctx: StageContext,
        cell: Cell,
        problems: list[Problem],
        samples: list[CodeSample],
        n: int,
        hp: dict[str, Any],
        cfg_hash: str,
        result: Any,
        introspect: dict[str, Any],
        prompts: PromptBuilder,
        seed_scheme: str,
    ) -> None:
        """Writes the samples of the cell with the manifest and the diagnostics of the embedding.

        The samples of the twin baseline have an empty ``embed_status`` (as the baseline); here it
        counts as OK.

        Args:
            ctx: Context of the cell.
            cell: Cell of the samples; it gives the output path.
            problems: Problems of the cell, sorted by key.
            samples: Marked (or twin) samples, one per row.
            n: Expected samples per problem.
            hp: Configuration of the method with the protocol names.
            cfg_hash: ``config_hash`` of the configuration.
            result: Result of the embedding (samples, metrics, request and worker run).
            introspect: Description of the worker environment (empty if the language is not
                supported).
            prompts: Builder of the prompts, for their hashes.
            seed_scheme: Seeding scheme of the method.
        """
        metrics = result.metrics or [dict.fromkeys(EMBED_COLUMNS) for _ in samples]
        df = pd.DataFrame(
            [s.model_dump(mode="json") | m for s, m in zip(samples, metrics, strict=True)],
            columns=[*CodeSample.model_fields, *EMBED_COLUMNS],
        )
        statuses = Counter(s.embed_status or "OK" for s in samples)
        extracted = sum(1 for s in samples if s.extraction_ok)
        generation = next(
            (
                r.extra.get("generation_config")
                for r in (result.worker.results if result.worker else [])
                if r.extra.get("generation_config")
            ),
            None,
        )
        extra = {
            "method": cell.method,
            "hparams": hp,
            "native_hparams": result.native_hparams,
            "key_id": KEY_ID if self.watermark else None,
            "watermark": self.watermark,
            "seed_scheme": seed_scheme,
            "config_hash": cfg_hash,
            "embed_status_counts": dict(statuses),
            "posthoc_datasets": self._cfg().posthoc_datasets,
            "extraction_rate": round(extracted / len(samples), 6) if samples else None,
            "embed_success_rate": _success_rate(statuses),
            "n_sites": _summary([m.get("n_sites") for m in metrics]),
            "generation_config": generation,
            "request_sha256": sha256_json(result.request) if result.request else None,
            "worker": {
                "attempts": result.worker.attempts if result.worker else 0,
                "missing_results": result.worker.missing if result.worker else 0,
            },
            "worker_env": introspect,
            "prompt_hashes": prompts.prompt_hashes(),
            # Candidate rebuilt from a trajectory (ADR-009): hash of the trajectory.
            "replayed_from": getattr(result, "replayed_from", None),
        }
        ref = self.outputs(cell)[0]
        manifest = ctx.make_manifest(
            ref,
            inputs=self.inputs(cell),
            n_rows_in=len(problems),
            n_rows_out=len(df),
            n_rows_expected=len(problems) * n,
            config_hash=cfg_hash,
            extra=extra,
        )
        packages = introspect.get("packages_sha256")
        if introspect:
            manifest = manifest.model_copy(
                update={
                    "worker_env": {k: v for k, v in introspect.items() if k != "packages"},
                    "worker_packages_sha256": packages,
                }
            )
        ctx.store.write_table(ref, df, manifest)
        logger.info(
            "%s: %d samples, status %s, extraction %s",
            cell.key(),
            len(df),
            dict(statuses),
            extra["extraction_rate"],
        )


def only_datasets(
    problems: list[Problem], parents: list[CodeSample], datasets: Sequence[str], where: str
) -> tuple[list[Problem], list[CodeSample]]:
    """Keeps only the problems and baseline samples of ``datasets`` (``posthoc_datasets``, P6).

    Args:
        problems: Problems of the cell, sorted by key.
        parents: Baseline samples of the cell.
        datasets: Names of the datasets to keep.
        where: Key of the cell, for the messages.

    Returns:
        The problems and samples kept.

    Raises:
        ConfigError: If no problem or no sample is left.
    """
    keep = set(datasets)
    problems = [p for p in problems if p.dataset in keep]
    parents = [s for s in parents if s.dataset in keep]
    if not problems or not parents:
        raise ConfigError(f"{where}: posthoc_datasets={sorted(keep)} leaves no problems")
    logger.info("%s: only datasets %s (posthoc_datasets)", where, sorted(keep))
    return problems, parents


@STAGES.register("generate_baseline_twin")
class BaselineTwinStage(WatermarkStage):
    """Twin baseline of the methods with ``twin_baseline`` (D20).

    It is the generation of the method without watermark.
    """

    name: ClassVar[str] = "generate_baseline_twin"
    output_kinds: ClassVar[frozenset[str]] = frozenset({"baseline_twin"})
    sweep_roles: ClassVar[tuple[str, ...]] = ()
    watermark: ClassVar[bool] = False

    def cell_config(self, cell: Cell) -> tuple[dict[str, Any], str, GridPoint]:
        """Returns hyperparameters and hash of the twin of the configuration (D32).

        The twin is shared by all the configurations that differ only in hyperparameters without
        effect on the twin.
        """
        hp, _, point = super().cell_config(cell)
        adapter = self.adapter(str(cell.method))
        twin_hp = adapter.twin_hparams(hp)
        return twin_hp, adapter.config_hash(twin_hp), point

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the twin baseline of the cell."""
        method, model_id, level, language, split = self._require(cell)
        return [baseline_twin_ref(method, model_id, self.config_hash(cell), level, language, split)]
