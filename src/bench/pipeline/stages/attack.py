"""Stage ``attack``: robustness attacks on the marked samples (SPEC §12, §15.2; ADR-012).

One cell = (method, model, level, language, split, attack, ``attack_params_hash``): the
``CellPlanner`` expands every attack on its grid (``configs/attack/*.yaml``) and, on the test split,
gives the method its frozen configuration (ADR-013). Input: the marked samples of the cell. Output:
``attacked/<attack>/<params_hash>/<method>/<model>/<cfg>/<L>_<lang>_<split>.parquet``, one row per
marked sample (invariant I1) with the fields of ``CodeSample`` (``source=attacked``, ``parent_id`` =
the marked sample, ``attack_status``; ``embed_status`` and ``expected_message`` of the parent, so
that a ``FAILED`` embedding stays undetected, invariant I2) plus:

- ``attack_detail``: JSON with the counts of the attack (for example ``n_comments``,
  ``added_token_fraction``, ``n_renamed``, ``edits``, ``tool``, ``error``);
- ``codebleu_distance``: 1 − CodeBLEU between marked and attacked sample (0 if the code does not
  change).

The manifest summarizes the **intensity** of the attack: fraction of changed samples, mean distance,
counts by status, means of the counts of the attack and versions of the tools. The T1 attacks run on
CPU; the external tools work in batches (``ToolRunner``). The T2 attacks with an LLM (T2.2, T2.3)
run on GPU (``gpu_attack_groups``) with the attacker loaded once per stage
(:class:`~bench.attacks.llm.LocalLLM`); the manifest also reports model, decoding and SHA-256 of the
prompts.

Attributes:
    logger: Logger of the module.
    CODEBLEU_LANG: Language name for ``codebleu`` of each language of the benchmark.
    EXTRA_COLUMNS: Columns added to the fields of ``CodeSample`` in the output.
    IN_PROCESS_TOOLS: Python tools that run in the process; their version comes from the installed
        package.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections import Counter
from typing import Any, ClassVar

import pandas as pd

from bench.attacks.base import (
    Attack,
    AttackContext,
    MethodSetup,
    resolve_attack,
    sample_rng,
)
from bench.attacks.llm import LocalLLM
from bench.attacks.tools import ToolRunner
from bench.config.builder import repo_root
from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.domain.enums import P8_METHODS, AttackStatus, Language, Source
from bench.domain.errors import ConfigError
from bench.domain.ids import sample_id
from bench.domain.models import CodeSample, Problem
from bench.generation.decoding import neutral_settings
from bench.hpo.grid import resolve
from bench.lang.parsers import default_parsers
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.pipeline.stages.attack_pools import attack_pool_ref
from bench.pipeline.stages.function_pools import function_pool_ref, load_attack_pools
from bench.pipeline.stages.generate_baseline import decoding_for, problems_ref
from bench.pipeline.stages.watermark import make_adapter, watermarked_ref
from bench.registry import STAGES
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)

CODEBLEU_LANG = {"python": "python", "java": "java", "cpp": "cpp", "javascript": "javascript"}
EXTRA_COLUMNS = ["attack_detail", "codebleu_distance"]
IN_PROCESS_TOOLS = frozenset({"black", "python-minifier"})


def attacked_ref(
    attack_id: str,
    params_hash: str,
    method: str,
    model_id: str,
    cfg_hash: str,
    level: str,
    language: str,
    split: str,
) -> ArtifactRef:
    """Returns the reference of the attacked samples of a cell.

    Args:
        attack_id: ID of the attack (for example ``T1.4``).
        params_hash: ``attack_params_hash`` of the point of the grid.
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
        "attacked",
        f"attacked/{attack_id}/{params_hash}/{method}/{model_id}/{cfg_hash}/"
        f"{level}_{language}_{split}.parquet",
    )


def attacked_subject(attack_id: str, params_hash: str) -> str:
    """Returns the detection subject of the attacked samples (SPEC §15.2)."""
    return f"attacked/{attack_id}/{params_hash}"


def codebleu_distance(original: str, attacked: str, language: str) -> float:
    """Returns 1 − CodeBLEU (``codebleu==0.7.0``) between the starting code and the attacked code.

    Args:
        original: Code before the attack.
        attacked: Code after the attack.
        language: Language of the code (``python``, ``java``, ``cpp`` or ``javascript``).

    Returns:
        The distance, rounded to 6 digits; 0 if the code did not change.
    """
    if original == attacked:
        return 0.0
    from codebleu import calc_codebleu

    score = calc_codebleu([original], [attacked], lang=CODEBLEU_LANG[language])["codebleu"]
    return round(1.0 - float(score), 6)


@STAGES.register("attack")
class AttackStage(Stage):
    """Attacks on the marked samples of a cell.

    Attributes:
        config: Validated configuration, if given.
        sweep_roles: In the HPO sweep (``hpo.grid``) the attacks run on the marked code of the
            candidates, on the development split only; the default point stays the default cell
            (ADR-017 §6).
    """

    name: ClassVar[str] = "attack"
    resources: ClassVar[ResourceClass] = ResourceClass.CPU
    output_kinds: ClassVar[frozenset[str]] = frozenset({"attacked"})
    cell_axes: ClassVar[tuple[str, ...]] = (
        "method",
        "model_id",
        "level",
        "language",
        "split",
        "attack_id",
    )
    sweep_roles: ClassVar[tuple[str, ...]] = ("candidate",)

    @classmethod
    def sweep_cell(cls, cell: Cell) -> bool:
        """Tells whether a cell expands in the sweep: only the development cells do.

        The test split uses only the frozen configuration (ADR-013). Exception: the methods of phase
        P8 of ``PIPELINE_metodo.md`` (the specification of the MultiMark library; ADR-020 §7) have
        several frozen configurations and on the test split they are planned with ``hpo.grid``, also
        under attack (every configuration attacks its own marked code); ``metrics`` refuses the
        hashes that are not frozen.
        """
        return cell.split != "test" or cell.method in P8_METHODS

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        """Initializes the stage with empty adapter and attacker caches.

        Args:
            config: Validated configuration; required by ``run``.
        """
        self.config = config
        self._adapters: dict[str, Any] = {}
        self._llms: dict[tuple[str, int, int], LocalLLM] = {}

    @classmethod
    def create(cls, config: ExperimentConfig) -> Stage:
        """Creates the stage with the configuration."""
        return cls(config)

    def llm(self, attack: Attack) -> LocalLLM:
        """Returns the attacker of a T2 attack: one per model and decoding, loaded once.

        Raises:
            ConfigError: If the attacker model has no ``configs/model/<name>.yaml``.
        """
        p = attack.params
        key = (str(p["attacker"]), int(p["max_new_tokens"]), int(p["batch_size"]))
        if key not in self._llms:
            catalog = self._cfg().models_catalog
            if key[0] not in catalog:
                raise ConfigError(f"{attack.attack_id}: no configs/model/{key[0]}.yaml")
            self._llms[key] = LocalLLM(catalog[key[0]], max_new_tokens=key[1], batch_size=key[2])
        return self._llms[key]

    @classmethod
    def normalize_cell(cls, cell: Cell) -> Cell | None:
        """Keeps only the cells with an attack."""
        return cell if cell.attack_id else None

    def _cfg(self) -> ExperimentConfig:
        """Returns the configuration.

        Raises:
            ConfigError: If the stage has no configuration.
        """
        if self.config is None:
            raise ConfigError("attack needs the experiment configuration")
        return self.config

    @staticmethod
    def _require(cell: Cell) -> tuple[str, str, str, str, str, str, str]:
        """Returns method, model, level, language, split, attack ID and parameter hash of the cell.

        Raises:
            ConfigError: If one of them is missing.
        """
        if not (
            cell.method and cell.model_id and cell.level and cell.language and cell.split
            and cell.attack_id and cell.attack_params_hash
        ):  # fmt: skip
            raise ConfigError(
                "attack needs method, model_id, level, language, split, attack_id and "
                f"attack_params_hash: {cell.key()}"
            )
        return (
            cell.method, cell.model_id, cell.level, cell.language, cell.split, cell.attack_id,
            cell.attack_params_hash,
        )  # fmt: skip

    def config_hash(self, cell: Cell) -> str:
        """Returns the configuration hash of the method of the cell (the frozen one on the test
        split).
        """
        method = str(cell.method)
        if method not in self._adapters:
            self._adapters[method] = make_adapter(self._cfg(), method)
        return resolve(self._cfg(), self._adapters[method], cell.config_hash)[1]

    def attack(self, cell: Cell) -> Attack:
        """Returns the attack of the cell with the parameters of its grid point."""
        return resolve_attack(str(cell.attack_id), cell.attack_params_hash, cell.language)

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns problems and marked samples of the cell, plus the pools that the attack uses."""
        method, model_id, level, language, split, _, _ = self._require(cell)
        refs = [
            problems_ref(level, language),
            watermarked_ref(method, model_id, self.config_hash(cell), level, language, split),
        ]
        if self.attack(cell).needs_pools:
            refs.append(attack_pool_ref(language))
        if self.attack(cell).needs_function_pool:
            refs.append(function_pool_ref(language))
        return refs

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the attacked samples of the cell."""
        method, model_id, level, language, split, attack_id, params_hash = self._require(cell)
        cfg_hash = self.config_hash(cell)
        return [
            attacked_ref(attack_id, params_hash, method, model_id, cfg_hash, level, language, split)
        ]

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Attacks the marked samples of the cell and writes them."""
        method, model_id, level, language, split, _, _ = self._require(cell)
        cfg_hash = self.config_hash(cell)
        marked_ref = watermarked_ref(method, model_id, cfg_hash, level, language, split)
        self.attack_and_write(ctx, cell, marked_ref, self.outputs(cell)[0], cfg_hash)

    def attack_and_write(
        self,
        ctx: StageContext,
        cell: Cell,
        parents_ref: ArtifactRef,
        ref: ArtifactRef,
        cfg_hash: str | None,
    ) -> None:
        """Attacks the samples of ``parents_ref`` (one row per sample, I1) and writes ``ref``.

        Args:
            ctx: Context of the cell.
            cell: Cell with level, language, attack and parameter hash.
            parents_ref: Samples to attack.
            ref: Artifact to write (kind and path).
            cfg_hash: ``config_hash`` recorded in the manifest, or ``None`` for the baseline.
        """
        cfg = self._cfg()
        level, language = str(cell.level), str(cell.language)
        attack_id, params_hash = str(cell.attack_id), str(cell.attack_params_hash)
        attack = self.attack(cell)
        lang = Language(language)
        problems = {
            r["problem_key"]: Problem.model_validate(r)
            for r in ctx.store.read_table(problems_ref(level, language)).to_dict(orient="records")
        }
        table = ctx.store.read_table(parents_ref).sort_values(["problem_key", "sample_index"])
        parents = [
            CodeSample.model_validate(_clean(r))
            for r in table[list(CodeSample.model_fields)].to_dict(orient="records")
        ]
        pools = load_attack_pools(ctx.store, attack, language)
        tools = (
            ToolRunner(repo_root() / "tools", cfg.paths.tmp / "attack")
            if attack.needs_tools
            else None
        )
        parsers = default_parsers()
        llm = self.llm(attack) if attack.needs_llm else None
        contexts = [
            AttackContext(
                rng=sample_rng(cfg.global_seed, attack_id, params_hash, p.sample_id),
                problem=problems.get(p.problem_key),
                parsers=parsers,
                tools=tools,
                pools=pools,
                sample_id=p.sample_id,
                llm=llm,
            )
            for p in parents
        ]
        logger.info(
            "%s: %d samples, attack %s %s", cell.key(), len(parents), attack_id, attack.params
        )
        if attack.needs_method:
            setup = self.method_setup(ctx, cell, problems)
            outcomes = attack.apply_with_method(parents, lang, contexts, setup)
        else:
            outcomes = attack.apply_many([p.code for p in parents], lang, contexts)
        rows = []
        for parent, out in zip(parents, outcomes, strict=True):
            child = parent.model_copy(
                update={
                    "sample_id": sample_id(
                        source=Source.ATTACKED,
                        problem_key=parent.problem_key,
                        language=str(parent.language),
                        model_id=parent.model_id,
                        method=parent.method,
                        config_hash=parent.config_hash,
                        key_id=parent.key_id,
                        sample_index=parent.sample_index,
                        parent_id=parent.sample_id,
                        attack_id=attack_id,
                        attack_params_hash=params_hash,
                    ),
                    "source": Source.ATTACKED,
                    "raw_output": None,
                    "code": out.code,
                    "parent_id": parent.sample_id,
                    "attack_id": attack_id,
                    "attack_params_hash": params_hash,
                    "attack_status": out.status,
                }
            )
            distance = (
                codebleu_distance(parent.code, out.code, language)
                if out.status is AttackStatus.APPLIED
                else 0.0
            )
            rows.append(
                child.model_dump(mode="json")
                | {
                    "attack_detail": json.dumps(out.detail, sort_keys=True, default=str),
                    "codebleu_distance": distance,
                }
            )
        df = pd.DataFrame(rows, columns=[*CodeSample.model_fields, *EXTRA_COLUMNS])
        df["sample_index"] = df["sample_index"].astype("Int64")
        extra = self._summary(attack, outcomes, df, tools, lang)
        if llm is not None:
            extra["attacker"] = llm.info()
        manifest = ctx.make_manifest(
            ref,
            inputs=self.inputs(cell),
            n_rows_in=len(parents),
            n_rows_out=len(df),
            n_rows_expected=len(parents),
            config_hash=cfg_hash,
            extra=extra,
        )
        ctx.store.write_table(ref, df, manifest)
        logger.info(
            "%s: status %s, changed %s, mean distance %s",
            cell.key(),
            extra["status_counts"],
            extra["changed_fraction"],
            extra["codebleu_distance_mean"],
        )

    def method_setup(
        self, ctx: StageContext, cell: Cell, problems: dict[str, Problem]
    ) -> MethodSetup:
        """Returns the generator of the method of the cell for T3.1 (ADR-014 §3).

        It uses the frozen configuration, the generation decoding of the level and a stable work
        folder (so the worker can resume).

        Args:
            ctx: Context of the cell.
            cell: Cell with method, model, level, language, split and attack.
            problems: Problems of the cell by key.

        Returns:
            The setup of the method.
        """
        cfg = self._cfg()
        method, model_id, level, language, split, attack_id, params_hash = self._require(cell)
        if method not in self._adapters:
            self._adapters[method] = make_adapter(cfg, method)
        adapter = self._adapters[method]
        hp, cfg_hash, _ = resolve(cfg, adapter, cell.config_hash)
        model = cfg.models_catalog[model_id]
        decoding = {**neutral_settings(decoding_for(cfg, level)), "torch_dtype": model.dtype}
        run_dir = ctx.store.root.joinpath(
            "_runs", "attack", attack_id, params_hash, method, model_id, cfg_hash,
            f"{level}_{language}_{split}",
        )  # fmt: skip
        device = "cuda:0" if self.method_uses_gpu(method) else "cpu"
        return MethodSetup(adapter, hp, model, decoding, problems, run_dir, device)

    def method_uses_gpu(self, method: str) -> bool:
        """Tells whether the generator of a method uses the GPU (``watermark`` rule of the
        resources).
        """
        rule = self._cfg().resources.gpu_methods_by_stage.get("watermark", {})
        return bool(rule.get(method, True))

    @staticmethod
    def _summary(
        attack: Attack,
        outcomes: list[Any],
        df: pd.DataFrame,
        tools: ToolRunner | None,
        language: Language,
    ) -> dict[str, Any]:
        """Returns the intensity of the attack in the cell, comparable across languages.

        Args:
            attack: Attack of the cell, with the parameters of its grid point.
            outcomes: Outcome of the attack on each sample.
            df: Rows written.
            tools: Runner of the external tools, if the attack uses them.
            language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).

        Returns:
            The ``extra`` fields of the manifest.
        """
        statuses = Counter(str(o.status) for o in outcomes)
        applicable = len(outcomes) - statuses.get(AttackStatus.NOT_APPLICABLE.value, 0)
        changed = statuses.get(AttackStatus.APPLIED.value, 0)
        applied = df[df["attack_status"] == AttackStatus.APPLIED.value]
        numeric: dict[str, list[float]] = {}
        for out in outcomes:
            if out.status is not AttackStatus.APPLIED:
                continue
            for key, value in out.detail.items():
                if isinstance(value, int | float) and not isinstance(value, bool):
                    numeric.setdefault(key, []).append(float(value))
        tool_names = sorted({str(o.detail["tool"]) for o in outcomes if "tool" in o.detail})
        return {
            "attack_id": attack.attack_id,
            "attack_params": attack.params,
            "attack_params_hash": attack.params_hash(language),
            "attack_version": attack.version,
            "catalog_version": attack.catalog_version(language),
            "status_counts": dict(statuses),
            "changed_fraction": round(changed / applicable, 6) if applicable else None,
            "codebleu_distance_mean": round(float(df["codebleu_distance"].mean()), 6)
            if len(df)
            else None,
            "codebleu_distance_mean_changed": round(float(applied["codebleu_distance"].mean()), 6)
            if len(applied)
            else None,
            "detail_means_changed": {
                k: round(statistics.fmean(v), 6) for k, v in sorted(numeric.items())
            },
            "tool_versions": {
                t: tools.version(t)
                for t in tool_names
                if tools is not None and t not in IN_PROCESS_TOOLS
            }
            | {t: _package_version(t) for t in tool_names if t in IN_PROCESS_TOOLS},
            "parent_embed_status_counts": dict(Counter(df["embed_status"].fillna("None"))),
            **attack.manifest_extra(),
        }


def _package_version(package: str) -> str:
    """Returns the version of a Python tool that runs in the process (black, python-minifier)."""
    from importlib.metadata import version

    return version(package)


def _clean(row: dict[Any, Any]) -> dict[str, Any]:
    """Returns a table row with the missing values (NaN, NA) replaced by ``None``."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        try:
            missing = bool(pd.isna(value))
        except (TypeError, ValueError):
            missing = False
        out[str(key)] = None if missing else value
    return out
