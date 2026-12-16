"""Domain models of the orchestrator (Pydantic v2, immutable; SPEC §5.2).

The ``Worker*Model`` models mirror the dataclasses of ``bench_contracts.schema`` and add
validation; a contract test checks that the fields are the same (SPEC §21.2).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from bench_contracts import SCHEMA_VERSION, DetectStatus, EmbedStatus, WorkerOp
from bench_contracts.schema import MAX_ERROR_CHARS
from pydantic import BaseModel, ConfigDict, Field, field_validator

from bench.domain.enums import AttackStatus, ExecStatus, Language, Level, Source, Split


class FrozenModel(BaseModel):
    """Common base: immutable and without extra fields."""

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())


class Problem(FrozenModel):
    """Problem of a dataset, in one language.

    Attributes:
        problem_key: Canonical cross-language key of the problem.
        dataset: Name of the dataset.
        level: Benchmark level.
        language: Language.
        split: ``dev`` or ``test``; ``None`` only before the assignment by ``ProblemSplitter``,
            never in the artifacts.
        prompt_text: Text of the prompt of the dataset.
        entry_point: Name of the function (or class) to generate, if any.
        canonical_solution: Reference solution, if any.
        test_ref: Reference to the tests of the problem, if any.
        contamination_risk: Whether the problem may be in the training data of the models.
        loc_to_generate: Lines of code to generate, if known.
    """

    problem_key: str
    dataset: str
    level: Level
    language: Language
    split: Split | None
    prompt_text: str
    entry_point: str | None
    canonical_solution: str | None
    test_ref: str | None
    contamination_risk: bool
    loc_to_generate: int | None


class CodeSample(FrozenModel):
    """Code sample (human, baseline, watermarked or attacked).

    Attributes:
        sample_id: Identifier of the sample (``bench.domain.ids.sample_id``).
        problem_key: Canonical key of the problem.
        dataset: Name of the dataset.
        language: Language.
        level: Benchmark level.
        split: ``dev`` or ``test``; ``None`` only before the assignment by ``ProblemSplitter``,
            never in the artifacts.
        source: Origin of the sample.
        model_id: Generator model, if any.
        method: Watermarking method, if any.
        config_hash: Configuration hash of the method, if any.
        key_id: Watermark key, if any.
        sample_index: Index of the sample for the problem, if any.
        seed: Generation seed, if any.
        raw_output: Full answer of the model, if any.
        code: Code of the sample.
        extraction_ok: Whether the code was extracted correctly from the answer.
        embed_status: Status of the watermark embedding, one of ``EmbedStatus.ALL``, or
            ``None``.
        expected_message: Embedded message as a string of ``0`` and ``1``, if any.
        parent_id: ``sample_id`` of the parent sample, for attacked samples.
        attack_id: Attack identifier, if any.
        attack_params_hash: Hash of the attack parameters, if any.
        attack_status: Status of the attack, if any.
        contamination_risk: Whether the problem may be in the training data of the models.
    """

    sample_id: str
    problem_key: str
    dataset: str
    language: Language
    level: Level
    split: Split | None
    source: Source
    model_id: str | None
    method: str | None
    config_hash: str | None
    key_id: str | None
    sample_index: int | None
    seed: int | None
    raw_output: str | None
    code: str
    extraction_ok: bool
    embed_status: str | None
    expected_message: str | None
    parent_id: str | None
    attack_id: str | None
    attack_params_hash: str | None
    attack_status: AttackStatus | None
    contamination_risk: bool

    @field_validator("embed_status")
    @classmethod
    def _check_embed_status(cls, value: str | None) -> str | None:
        """Validates ``embed_status``.

        Args:
            value: Value of the field.

        Returns:
            The value unchanged.

        Raises:
            ValueError: If the value is not ``None`` and not in ``EmbedStatus.ALL``.
        """
        if value is not None and value not in EmbedStatus.ALL:
            raise ValueError(f"invalid embed_status {value!r}")
        return value


class ExecutionRecord(FrozenModel):
    """Outcome of the execution of the tests on a sample.

    Attributes:
        sample_id: Identifier of the sample.
        status: Final status of the execution.
        n_tests: Number of tests, if known.
        n_passed: Number of passed tests, if known.
        duration_s: Duration in seconds.
        stderr_tail: Tail of stderr, if any.
        executor: Name of the executor.
        sandbox_image_hash: Hash of the sandbox image.
        first_attempt_status: Status of the first attempt, when TIMEOUT samples are retried
            (ADR-007).
        retry_status: Status of the retry; ``None`` if the sample was not retried.
    """

    sample_id: str
    status: ExecStatus
    n_tests: int | None
    n_passed: int | None
    duration_s: float
    stderr_tail: str | None
    executor: str
    sandbox_image_hash: str
    first_attempt_status: ExecStatus | None = None
    retry_status: ExecStatus | None = None


class DetectionRecord(FrozenModel):
    """Outcome of the detection on a sample.

    Attributes:
        sample_id: Identifier of the sample.
        method: Watermarking method.
        model_id: Model of the method.
        config_hash: Configuration hash of the method.
        key_id: Watermark key.
        status: Status of the detection, one of ``DetectStatus.ALL``.
        score: Detection score, if any.
        native_decision: Decision of the method itself, if any.
        decoded_message: Decoded message, if any.
        bits_correct: Number of correctly decoded bits, if any.
        extra: Extra information returned by the method.
    """

    sample_id: str
    method: str
    model_id: str
    config_hash: str
    key_id: str
    status: str
    score: float | None
    native_decision: bool | None
    decoded_message: str | None
    bits_correct: int | None
    extra: dict[str, Any]

    @field_validator("status")
    @classmethod
    def _check_status(cls, value: str) -> str:
        """Validates ``status``.

        Args:
            value: Value of the field.

        Returns:
            The value unchanged.

        Raises:
            ValueError: If the value is not in ``DetectStatus.ALL``.
        """
        if value not in DetectStatus.ALL:
            raise ValueError(f"invalid detect status {value!r}")
        return value


class SelectedConfig(FrozenModel):
    """Configuration selected by the HPO for (method, model, language) (SPEC §14.5, I9).

    Attributes:
        method: Watermarking method.
        model_id: Model.
        language: Language.
        config_hash: Selected configuration; ``None`` if the language is NOT_APPLICABLE for the
            method.
        hparams: Hyperparameters of the selected configuration.
        tpr_dev: TPR on dev, if any.
        pass1_dev: Pass@1 on dev, if any.
        pass1_baseline_dev: Pass@1 of the baseline on dev, if any.
        pass1_drop_pp: Drop of Pass@1 in percentage points, if any.
        constraint_satisfied: Whether the constraint on the drop of Pass@1 is met, if known.
        max_pass1_drop_pp: Maximum allowed drop of Pass@1, in percentage points.
        n_candidates: Number of candidate configurations.
        n_admissible: Number of admissible configurations.
        provisional: Provisional HPO (item 23 of the project TODO list): thresholds calibrated
            without all the levels; it is redone in M9.
        levels: Levels used for the selection.
        not_applicable: Whether the language is not applicable for the method.
        created_at: Creation time.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    method: str
    model_id: str
    language: Language
    config_hash: str | None
    hparams: dict[str, Any] = Field(default_factory=dict)
    tpr_dev: float | None = None
    pass1_dev: float | None = None
    pass1_baseline_dev: float | None = None
    pass1_drop_pp: float | None = None
    constraint_satisfied: bool | None = None
    max_pass1_drop_pp: float
    n_candidates: int
    n_admissible: int = 0
    provisional: bool = False
    levels: list[str] = Field(default_factory=list)
    not_applicable: bool = False
    created_at: datetime


class ThresholdSet(FrozenModel):
    """Frozen detection threshold (I3).

    A threshold of +inf (no value meets the target FPR) is written in JSON as ``"Infinity"``,
    not as ``null``.

    Attributes:
        method: Watermarking method.
        model_id: Model.
        language: Language.
        config_hash: Configuration hash of the method.
        target_fpr: Target false positive rate.
        threshold: Calibrated threshold.
        achieved_fpr_dev: False positive rate reached on the dev negatives.
        n_negatives: Number of negatives used.
        underpowered: Whether there are too few negatives.
        created_at: Creation time.
        negatives_ref: Reference of the negatives used.
        provisional: Provisional thresholds (decision of the user of 9 October 2026): calibrated
            without all the planned levels (L1+L2, SPEC §13.2); the metrics stage does not use
            them on the test.
        levels: Levels used for the calibration.
        secondary: Thresholds of the secondary scores (``Detector.secondary_scores``): name →
            ``{"threshold", "achieved_fpr_dev"}``.
    """

    model_config = ConfigDict(
        frozen=True, extra="forbid", protected_namespaces=(), ser_json_inf_nan="strings"
    )

    method: str
    model_id: str
    language: Language
    config_hash: str
    target_fpr: float
    threshold: float
    achieved_fpr_dev: float
    n_negatives: int
    underpowered: bool
    created_at: datetime
    negatives_ref: str
    provisional: bool = False
    levels: list[str] = Field(default_factory=list)
    secondary: dict[str, dict[str, float]] = Field(default_factory=dict)


class MetricValue(FrozenModel):
    """Value of a metric with its confidence interval (I7).

    Attributes:
        name: Name of the metric.
        value: Value.
        ci_low: Lower end of the interval, if any.
        ci_high: Upper end of the interval, if any.
        ci_method: Method of the interval.
        n: Sample size.
        cell: Cell of the metric (name → value).
    """

    name: str
    value: float
    ci_low: float | None
    ci_high: float | None
    ci_method: str
    n: int
    cell: dict[str, str]


class WorkerRequestModel(FrozenModel):
    """Validated version of ``bench_contracts.WorkerRequest``.

    Attributes:
        schema_version: Version of the contract schema; it must be ``SCHEMA_VERSION``.
        op: Operation, one of ``WorkerOp.ALL``.
        method: Watermarking method.
        model_id: Model.
        model_path: Path of the model.
        tokenizer_path: Path of the tokenizer.
        hparams: Native hyperparameters of the method.
        key: Watermark key.
        key_id: Identifier of the key.
        decoding: Decoding settings.
        system_prompt: System prompt.
        items_path: Path of the input items.
        output_path: Path of the results.
        device: Torch device.
        log_path: Path of the log.
    """

    schema_version: str
    op: str
    method: str
    model_id: str
    model_path: str
    tokenizer_path: str
    hparams: dict[str, Any]
    key: int
    key_id: str
    decoding: dict[str, Any]
    system_prompt: str
    items_path: str
    output_path: str
    device: str
    log_path: str

    @field_validator("schema_version")
    @classmethod
    def _check_version(cls, value: str) -> str:
        """Validates ``schema_version``.

        Args:
            value: Value of the field.

        Returns:
            The value unchanged.

        Raises:
            ValueError: If the value is not ``SCHEMA_VERSION``.
        """
        if value != SCHEMA_VERSION:
            raise ValueError(f"schema_version {value!r} != {SCHEMA_VERSION!r}")
        return value

    @field_validator("op")
    @classmethod
    def _check_op(cls, value: str) -> str:
        """Validates ``op``.

        Args:
            value: Value of the field.

        Returns:
            The value unchanged.

        Raises:
            ValueError: If the value is not in ``WorkerOp.ALL``.
        """
        if value not in WorkerOp.ALL:
            raise ValueError(f"invalid op {value!r}")
        return value


class WorkerItemModel(FrozenModel):
    """Validated version of ``bench_contracts.WorkerItem``.

    Attributes:
        item_id: Identifier of the item.
        language: Language.
        seed: Seed of the item.
        prompt_messages: Chat messages to generate from, if any.
        code: Code to detect, if any.
        context_prompt: Prompt of the problem, as context for the detection, if any.
        expected_message: Message to embed, as a string of ``0`` and ``1``, if any.
        n: Number of samples to generate; at least 1.
    """

    item_id: str
    language: Language
    seed: int
    prompt_messages: list[dict[str, str]] | None
    code: str | None
    context_prompt: str | None
    expected_message: str | None
    n: int = Field(ge=1)

    @field_validator("expected_message")
    @classmethod
    def _check_bits(cls, value: str | None) -> str | None:
        """Validates ``expected_message``.

        Args:
            value: Value of the field.

        Returns:
            The value unchanged.

        Raises:
            ValueError: If the value contains characters other than ``0`` and ``1``.
        """
        if value is not None and set(value) - {"0", "1"}:
            raise ValueError("expected_message must contain only '0' and '1'")
        return value


class WorkerResultModel(FrozenModel):
    """Validated version of ``bench_contracts.WorkerResult``.

    Attributes:
        item_id: Identifier of the item.
        sample_index: Index of the sample, if any.
        status: Status, one of ``EmbedStatus.ALL`` or ``DetectStatus.ALL``.
        raw_output: Full answer of the model, if any.
        code: Generated code, if any.
        score: Detection score, if any.
        native_decision: Decision of the method itself, if any.
        decoded_message: Decoded message, if any.
        extra: Extra information returned by the method.
        error: Error message, at most ``MAX_ERROR_CHARS`` characters, if any.
        elapsed_s: Seconds spent on the item.
    """

    item_id: str
    sample_index: int | None
    status: str
    raw_output: str | None
    code: str | None
    score: float | None
    native_decision: bool | None
    decoded_message: str | None
    extra: dict[str, Any] = Field(default_factory=dict)
    error: str | None = Field(default=None, max_length=MAX_ERROR_CHARS)
    elapsed_s: float = 0.0

    @field_validator("status")
    @classmethod
    def _check_status(cls, value: str) -> str:
        """Validates ``status``.

        Args:
            value: Value of the field.

        Returns:
            The value unchanged.

        Raises:
            ValueError: If the value is not in ``EmbedStatus.ALL`` or ``DetectStatus.ALL``.
        """
        if value not in EmbedStatus.ALL | DetectStatus.ALL:
            raise ValueError(f"invalid status {value!r}")
        return value
