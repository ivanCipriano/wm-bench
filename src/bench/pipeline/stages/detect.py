"""Stage ``detect``: detection scores on positives and negatives (SPEC §13.1, §15.2).

One cell = (method, model, level, language, split), with the default configuration of the method
(until the HPO). Subjects, one artifact each
(``detection/<method>/<model>/<cfg>/<subject>/<L>_<lang>_<split>.parquet``):

- ``positives``: marked samples of the cell (all of them, including ``FAILED`` and ``PARTIAL``,
  invariant I2);
- ``neg_human``: human negatives of the split (native and integration, §10.4);
- ``neg_llm``: baseline without watermark of the same model;
- ``neg_llm_twin``: twin baseline, only for the methods that have one (MCGMark, D20, a row of
  ``docs/deviations.md``; it is the primary reference of its ``fpr_llm``, decision of the user of 9
  October 2026);
- ``neg_integration``: combined L1+L2 development integration (TODO 3, option 2, ADR-011), only in
  the L2 dev cells. It is per language, not per level: it sits in the L2 dev cell because those
  cells are all new, while adding it to the L1 dev cells already done would run them again entirely.
  With the calibration on L1+L2 it replaces the integration of L1, whose scores are not reused;
- ``attacked/<attack>/<params_hash>``: attacked samples (milestone M10, ADR-012), the only subject
  of the cells with an attack (``Cell.attack_id``); like the positives, with the prompt of the
  problem and the expected message of the sample.

Conditioning context (SPEC §9.1): the chat prompt of the problem when it exists (positives, LLM
negatives, native human negatives with a problem of the level); empty context for the negatives
without a prompt (integration and MBPP solutions outside MBPP+, D3). Expected message (MCGMark):
that of the sample for the positives, from the identifiers for the negatives (SPEC §9.5).

One row per code (I1), with the fields of ``DetectionRecord`` (``extra`` as JSON) plus
``problem_key``, ``sample_index``, ``dataset``, ``source``, ``embed_status`` and ``parent_id``.
``bits_correct`` is computed by the adapter (``Detector.bits_correct``, ADR-017 §1). **Resume:** the
work folder of the worker is stable per cell and subject.

Attributes:
    logger: Logger of the module.
    SUBJECTS: Subjects of the cells without an attack, in output order.
    EXTRA_COLUMNS: Columns of the sample added to the fields of ``DetectionRecord``.
    RECORD_COLUMNS: Fields of ``DetectionRecord``, with ``extra`` replaced by ``extra_json``.
    OUTPUT_COLUMNS: Columns of the output tables, in order.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any, ClassVar

import pandas as pd

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.domain.enums import P8_METHODS, Language
from bench.domain.errors import ConfigError
from bench.domain.models import CodeSample, DetectionRecord, Problem
from bench.generation.decoding import neutral_settings
from bench.generation.prompt_builder import PromptBuilder
from bench.hpo.grid import resolve
from bench.methods.base import DetectInput, Detector
from bench.pipeline.stage import Cell, Stage, StageContext
from bench.pipeline.stages.generate_baseline import baseline_ref, decoding_for, problems_ref
from bench.pipeline.stages.prepare_data import (
    integration_ref,
    native_ref,
    pooled_integration_ref,
)
from bench.pipeline.stages.watermark import (
    KEY_ID,
    baseline_twin_ref,
    make_adapter,
    twin_config_hash,
    watermarked_ref,
)
from bench.registry import STAGES
from bench.store.refs import ArtifactRef

logger = logging.getLogger(__name__)

SUBJECTS = ("positives", "neg_human", "neg_llm", "neg_llm_twin", "neg_integration")
EXTRA_COLUMNS = ["problem_key", "sample_index", "dataset", "source", "embed_status", "parent_id"]
RECORD_COLUMNS = [f for f in DetectionRecord.model_fields if f != "extra"] + ["extra_json"]
OUTPUT_COLUMNS = [*EXTRA_COLUMNS, *RECORD_COLUMNS]


def detection_ref(
    method: str,
    model_id: str,
    cfg_hash: str,
    subject: str,
    level: str,
    language: str,
    split: str,
    key_id: str = KEY_ID,
) -> ArtifactRef:
    """Returns the reference of the scores of one subject of a cell.

    With a key other than ``k1`` (T3.1, ADR-014 §3) the file goes in the subfolder ``<key_id>/`` of
    the configuration (the paths of k1 do not change).

    Args:
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        model_id: Identifier of the generator model.
        cfg_hash: ``config_hash`` of the configuration of the method.
        subject: Subject: one of ``SUBJECTS`` or ``attacked/<attack>/<params_hash>``.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        language: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
        split: Split of the cell (``dev`` or ``test``).
        key_id: Watermark key (``k1``; ``k2`` for the re-marking T3.1).

    Returns:
        The reference of the parquet file.

    Raises:
        ConfigError: If the subject is unknown.
    """
    if subject not in SUBJECTS and not subject.startswith("attacked/"):
        raise ConfigError(f"unknown detection subject {subject!r}")
    key = "" if key_id == KEY_ID else f"{key_id}/"
    return ArtifactRef.of(
        "detection" if key_id == KEY_ID else f"detection_{key_id}",
        f"detection/{method}/{model_id}/{cfg_hash}/{key}{subject}/{level}_{language}_{split}"
        ".parquet",
    )


@STAGES.register("detect")
class DetectStage(Stage):
    """Detection on positives, human negatives and LLM negatives.

    Attributes:
        config: Validated configuration, if given.
        key_id: Key of the detection (k2 in the stages ``detect_k2``, T3.1).
    """

    name: ClassVar[str] = "detect"
    resources: ClassVar[ResourceClass] = ResourceClass.GPU_NVIDIA
    output_kinds: ClassVar[frozenset[str]] = frozenset({"detection"})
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
        """Tells whether a cell expands in the sweep.

        The cells with an attack expand only on the development split, as the stage ``attack`` that
        produces them (ADR-017 §6); the others as before. For the methods of phase P8 of
        ``PIPELINE_metodo.md`` (the specification of the MultiMark library; ADR-020 §7) also the
        test cells, as in ``attack``.
        """
        return not (cell.attack_id and cell.split == "test") or cell.method in P8_METHODS

    key_id: ClassVar[str] = KEY_ID

    def __init__(self, config: ExperimentConfig | None = None) -> None:
        """Initializes the stage with an empty adapter cache.

        Args:
            config: Validated configuration; required by ``run``.
        """
        self.config = config
        self._adapters: dict[str, Any] = {}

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
            raise ConfigError("detect needs the experiment configuration")
        return self.config

    def adapter(self, method: str) -> Any:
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
                f"detect needs method, model_id, level, language, split: {cell.key()}"
            )
        return cell.method, cell.model_id, cell.level, cell.language, cell.split

    def cell_config(self, cell: Cell) -> tuple[dict[str, Any], str]:
        """Returns hyperparameters and hash of the cell.

        Without ``config_hash`` the default of the method; in the HPO sweep the point of the cell.
        """
        hp, cfg_hash, _ = resolve(self._cfg(), self.adapter(str(cell.method)), cell.config_hash)
        return hp, cfg_hash

    def config_hash(self, cell: Cell | str) -> str:
        """Returns the configuration hash of the cell (with a method name: the default one)."""
        return self.cell_config(Cell(method=cell) if isinstance(cell, str) else cell)[1]

    def cell_subjects(self, cell: Cell) -> tuple[str, ...]:
        """Returns the subjects of a cell: that of the attack for the cells with an attack."""
        if cell.attack_id:
            from bench.pipeline.stages.attack import attacked_subject

            return (attacked_subject(cell.attack_id, str(cell.attack_params_hash)),)
        method, _, level, _, split = self._require(cell)
        return self.subjects(method, level, split)

    def subjects(self, method: str, level: str = "L1", split: str = "dev") -> tuple[str, ...]:
        """Returns the subjects of a cell without an attack.

        The twin only for the methods that have one, the combined integration only in the L2 dev
        cells.

        Args:
            method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
            level: Data level of the cell.
            split: Split of the cell (``dev`` or ``test``).

        Returns:
            The subjects, in the order of ``SUBJECTS``.
        """
        twin = getattr(self.adapter(method), "twin_baseline", False)
        pooled = level == "L2" and split == "dev"
        return tuple(
            s
            for s in SUBJECTS
            if (s != "neg_llm_twin" or twin) and (s != "neg_integration" or pooled)
        )

    def _sample_refs(self, cell: Cell) -> dict[str, list[ArtifactRef]]:
        """Returns the sample files of each subject of the cell.

        L1: native negatives plus the integration of the split, if the split has one (SPEC §10.2:
        Python test uses only the 928 native ones); L2: only the CodeNet native negatives (the
        combined development integration L1+L2 is the subject ``neg_integration``, ADR-011).
        """
        method, model_id, level, language, split = self._require(cell)
        cfg_hash = self.config_hash(cell)
        if cell.attack_id:
            from bench.pipeline.stages.attack import attacked_ref

            ref = attacked_ref(
                cell.attack_id, str(cell.attack_params_hash), method, model_id, cfg_hash, level,
                language, split,
            )  # fmt: skip
            return {self.cell_subjects(cell)[0]: [ref]}
        lang = Language(language)
        integration = split in self._cfg().negatives.sources.get(lang, {})
        refs: dict[str, list[ArtifactRef]] = {
            "positives": [watermarked_ref(method, model_id, cfg_hash, level, language, split)],
            "neg_human": (
                [native_ref(lang), *([integration_ref(lang, split)] if integration else [])]
                if level == "L1"
                else [native_ref(lang, level)]
            ),
            "neg_llm": [baseline_ref(model_id, level, language, split)],
        }
        subjects = self.subjects(method, level, split)
        if "neg_llm_twin" in subjects:
            twin_hash = twin_config_hash(self._cfg(), self.adapter(method), cfg_hash)
            refs["neg_llm_twin"] = [
                baseline_twin_ref(method, model_id, twin_hash, level, language, split)
            ]
        if "neg_integration" in subjects:
            refs["neg_integration"] = [pooled_integration_ref(Language(language))]
        return refs

    def inputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns the problems and the sample files of all the subjects of the cell."""
        _, _, level, language, _ = self._require(cell)
        refs = [problems_ref(level, language)]
        for subject_refs in self._sample_refs(cell).values():
            refs.extend(subject_refs)
        return refs

    def outputs(self, cell: Cell) -> list[ArtifactRef]:
        """Returns one detection file per subject of the cell."""
        method, model_id, level, language, split = self._require(cell)
        cfg_hash = self.config_hash(cell)
        return [
            detection_ref(method, model_id, cfg_hash, s, level, language, split, self.key_id)
            for s in self.cell_subjects(cell)
        ]

    def _samples(self, ctx: StageContext, cell: Cell, subject: str) -> list[CodeSample]:
        """Returns the samples of one subject, sorted by problem, index and ID.

        The native negatives hold both splits; only those of the split of the cell are kept.
        """
        split = str(cell.split)
        frames = [ctx.store.read_table(ref) for ref in self._sample_refs(cell)[subject]]
        table = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
        if subject == "neg_human":
            table = table[table["split"] == split]
        fields = list(CodeSample.model_fields)
        rows = table[fields].to_dict(orient="records")
        samples = [CodeSample.model_validate(_clean(r)) for r in rows]
        return sorted(samples, key=lambda s: (s.problem_key, s.sample_index or 0, s.sample_id))

    def run(self, cell: Cell, ctx: StageContext) -> None:
        """Detects the samples of every subject of the cell and writes the scores.

        Raises:
            ConfigError: If the method has no detector.
        """
        cfg = self._cfg()
        method, model_id, level, language, split = self._require(cell)
        adapter = self.adapter(method)
        if not isinstance(adapter, Detector):
            raise ConfigError(f"{method} has no detector")
        model = cfg.models_catalog[model_id]
        hp, cfg_hash = self.cell_config(cell)
        prompts = PromptBuilder.from_config(cfg.prompt)
        problems = {
            r["problem_key"]: Problem.model_validate(r)
            for r in ctx.store.read_table(problems_ref(level, language)).to_dict(orient="records")
        }
        decoding = {**neutral_settings(decoding_for(cfg, level)), "torch_dtype": model.dtype}
        device = "cuda:0" if adapter.gpu_for_detect else "cpu"
        subjects = self.cell_subjects(cell)
        for subject, ref in zip(subjects, self.outputs(cell), strict=True):
            samples = self._samples(ctx, cell, subject)
            inputs = [
                self._input(adapter, model, prompts, problems, sample, subject)
                for sample in samples
            ]
            key = () if self.key_id == KEY_ID else (self.key_id,)
            run_dir = (
                ctx.store.root.joinpath("_runs", "detect", method, model_id, cfg_hash, *key)
                / subject / f"{level}_{language}_{split}"
            )  # fmt: skip
            logger.info("%s %s (%s): %d codes", cell.key(), subject, self.key_id, len(inputs))
            results = adapter.detect_codes(
                inputs, hp, model, self.key_id, decoding, run_dir, device
            )
            self._write(ctx, cell, subject, ref, samples, results, cfg_hash, model_id)

    def _input(
        self,
        adapter: Any,
        model: Any,
        prompts: PromptBuilder,
        problems: dict[str, Problem],
        sample: CodeSample,
        subject: str,
    ) -> DetectInput:
        """Returns the detection input of a sample.

        Samples without a problem get no prompt (D3). The expected message is that of the sample for
        positives and attacked samples, and that derived from the identifiers for the negatives.

        Args:
            adapter: Adapter of the method, which derives the expected message of the negatives.
            model: Specification of the generator model.
            prompts: Builder of the chat messages of each problem.
            problems: Problems of the cell by key.
            sample: Sample to detect, with its code, problem and expected message.
            subject: Subject of the sample (for example ``positives`` or ``neg_human``).

        Returns:
            The detection input.
        """
        problem = problems.get(sample.problem_key)
        messages = prompts.build(problem) if problem is not None else None
        if subject == "positives" or subject.startswith("attacked/"):
            message = sample.expected_message
        else:
            message = adapter.message_for(
                model, sample.problem_key, str(sample.language), sample.sample_index
            )
        return DetectInput(
            item_id=sample.sample_id,
            language=str(sample.language),
            code=sample.code,
            prompt_messages=messages,
            expected_message=message,
        )

    def _write(
        self,
        ctx: StageContext,
        cell: Cell,
        subject: str,
        ref: ArtifactRef,
        samples: list[CodeSample],
        results: list[Any],
        cfg_hash: str,
        model_id: str,
    ) -> None:
        """Writes the scores of one subject with the manifest and a summary of statuses and scores.

        Args:
            ctx: Context of the cell.
            cell: Cell of the detection; it gives method and manifest inputs.
            subject: Subject of the samples (for example ``positives`` or ``neg_human``).
            ref: Artifact to write (kind and path).
            samples: Samples detected, in the order of ``results``.
            results: Detection result of each sample.
            cfg_hash: ``config_hash`` of the configuration.
            model_id: Identifier of the generator model.
        """
        adapter = self.adapter(str(cell.method))
        rows = []
        for sample, result in zip(samples, results, strict=True):
            record = DetectionRecord(
                sample_id=sample.sample_id,
                method=str(cell.method),
                model_id=model_id,
                config_hash=cfg_hash,
                key_id=self.key_id,
                status=result.status,
                score=result.score,
                native_decision=result.native_decision,
                decoded_message=result.decoded_message,
                bits_correct=adapter.bits_correct(result),
                extra=dict(result.extra or {}),
            )
            dump = record.model_dump(mode="json")
            extra = dump.pop("extra")
            rows.append(
                {
                    "problem_key": sample.problem_key,
                    "sample_index": sample.sample_index,
                    "dataset": sample.dataset,
                    "source": str(sample.source),
                    "embed_status": sample.embed_status,
                    "parent_id": sample.parent_id,
                    **dump,
                    "extra_json": json.dumps(extra, sort_keys=True),
                }
            )
        df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        df["sample_index"] = df["sample_index"].astype("Int64")
        statuses = Counter(df["status"])
        scores = pd.to_numeric(df["score"], errors="coerce")
        extra = {
            "subject": subject,
            "status_counts": dict(statuses),
            "score_summary": {
                "n": int(scores.notna().sum()),
                "mean": float(scores.mean()) if scores.notna().any() else None,
                "min": float(scores.min()) if scores.notna().any() else None,
                "max": float(scores.max()) if scores.notna().any() else None,
            },
            "key_id": self.key_id,
        }
        manifest = ctx.make_manifest(
            ref,
            inputs=self.inputs(cell),
            n_rows_in=len(samples),
            n_rows_out=len(df),
            n_rows_expected=len(samples),
            config_hash=cfg_hash,
            extra=extra,
        )
        ctx.store.write_table(ref, df, manifest)
        logger.info("%s %s: %d records, status %s", cell.key(), subject, len(df), dict(statuses))


def _clean(row: dict[Any, Any]) -> dict[str, Any]:
    """Replaces the missing values of pandas with ``None`` for the validation."""
    return {str(k): (None if _is_missing(v) else v) for k, v in row.items()}


def _is_missing(value: Any) -> bool:
    """Tells whether a value is missing for pandas; values that pandas cannot check are not."""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


__all__ = ["SUBJECTS", "DetectStage", "detection_ref"]
