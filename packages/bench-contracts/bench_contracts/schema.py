"""Request and result dataclasses of the workers (SPEC §5.1 and §8).

Every dataclass offers ``to_dict``/``from_dict``: the serialization is plain JSON and
``from_dict`` rejects unknown or missing fields, so a contract mismatch shows up at once instead
of losing data silently.

Attributes:
    SCHEMA_VERSION: Version of the contract; a worker rejects requests with another version.
    MAX_ERROR_CHARS: Maximum length of the error message in ``WorkerResult`` (SPEC §5.1).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional, TypeVar

SCHEMA_VERSION = "1.0"

MAX_ERROR_CHARS = 2000

_T = TypeVar("_T", bound="_Contract")


class ContractError(ValueError):
    """Data that do not follow the contract (unknown or missing fields, wrong version)."""


class _Contract:
    """Common base: conversion to and from JSON-serializable dictionaries."""

    def to_dict(self) -> dict[str, Any]:
        """Returns the fields as a dictionary (deep copy).

        Returns:
            The fields and their values.
        """
        result: dict[str, Any] = dataclasses.asdict(self)  # type: ignore[call-overload]
        return result

    @classmethod
    def from_dict(cls: type[_T], data: Mapping[str, Any]) -> _T:
        """Builds an instance from a dictionary.

        Args:
            data: Dictionary with exactly the fields of the dataclass (those with a default
                may be missing).

        Returns:
            The instance.

        Raises:
            ContractError: If required fields are missing or unknown fields are present.
        """
        fields = dataclasses.fields(cls)  # type: ignore[arg-type]
        names = {f.name for f in fields}
        unknown = sorted(set(data) - names)
        if unknown:
            raise ContractError(f"{cls.__name__}: unknown fields {unknown}")
        required = {
            f.name
            for f in fields
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        }
        missing = sorted(required - set(data))
        if missing:
            raise ContractError(f"{cls.__name__}: missing fields {missing}")
        return cls(**dict(data))


@dataclass
class WorkerRequest(_Contract):
    """Request passed to the worker through ``request.json``.

    Attributes:
        schema_version: Version of the contract (for example ``"1.0"``); the worker rejects
            other versions (exit code 3).
        op: Operation, one of ``WorkerOp``.
        method: Name of the method.
        model_id: Identifier of the model (for example ``"qwen25_coder_7b"``).
        model_path: Local path of the weights.
        tokenizer_path: Local path of the tokenizer.
        hparams: Hyperparameters, already translated into the names of the original
            repository.
        key: Secret key of the watermark.
        key_id: ``"k1"`` (main key) or ``"k2"`` (T3.1).
        decoding: Decoding parameters: temperature, top_p, max_new_tokens, n.
        system_prompt: System prompt.
        items_path: JSONL file of ``WorkerItem``.
        output_path: JSONL file of ``WorkerResult`` (appended, flushed per line).
        device: ``"cuda:0"`` or ``"cpu"``.
        log_path: Log file of the worker.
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

    def check_version(self) -> None:
        """Checks that the schema version is the one of the package.

        Raises:
            ContractError: If ``schema_version`` differs from ``SCHEMA_VERSION``.
        """
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(f"schema_version {self.schema_version!r} != {SCHEMA_VERSION!r}")


@dataclass
class WorkerItem(_Contract):
    """Single unit of work read from ``items_path``.

    Attributes:
        item_id: ``sample_id`` (detect) or ``prompt_id`` (embed).
        language: Language of the item.
        seed: Seed of the item.
        prompt_messages: Chat already built by the orchestrator.
        code: Input code, for ACW (embed) and for detect.
        context_prompt: Context for SWEET in detect (SPEC §9.1).
        expected_message: String of ``"0"``/``"1"`` for MCGMark.
        n: Number of samples to generate (embed from a prompt).
    """

    item_id: str
    language: str
    seed: int
    prompt_messages: Optional[list[dict[str, str]]]
    code: Optional[str]
    context_prompt: Optional[str]
    expected_message: Optional[str]
    n: int


@dataclass
class WorkerResult(_Contract):
    """Result written by the worker to ``output_path``, one JSONL line per result.

    Attributes:
        item_id: Identifier of the item.
        sample_index: ``0..n-1`` for embed from a prompt.
        status: One of ``EmbedStatus`` or ``DetectStatus``.
        raw_output: Raw text of the model (embed).
        code: Watermarked code (ACW); for the other methods the orchestrator extracts it.
        score: Detection score: higher means more likely watermarked.
        native_decision: Decision with the method's own threshold (diagnostics only).
        decoded_message: Decoded message (MCGMark).
        extra: Method-specific diagnostics.
        error: Error message, truncated to ``MAX_ERROR_CHARS``.
        elapsed_s: Elapsed time, in seconds.
    """

    item_id: str
    sample_index: Optional[int]
    status: str
    raw_output: Optional[str]
    code: Optional[str]
    score: Optional[float]
    native_decision: Optional[bool]
    decoded_message: Optional[str]
    extra: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    elapsed_s: float = 0.0

    def __post_init__(self) -> None:
        """Truncates ``error`` to ``MAX_ERROR_CHARS`` characters."""
        if self.error is not None and len(self.error) > MAX_ERROR_CHARS:
            self.error = self.error[:MAX_ERROR_CHARS]
