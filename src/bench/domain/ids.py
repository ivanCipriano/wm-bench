"""Canonical identifiers: problem_key, sample_id, config_hash (SPEC §5.3).

Attributes:
    SAMPLE_ID_FIELDS: Order of the fields in the canonical concatenation of ``sample_id``
        (SPEC §5.3).
    CONFIG_HASH_LENGTH: Number of hexadecimal characters of a ``config_hash``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import xxhash
from bench_contracts import SCHEMA_VERSION, derive_seed

__all__ = [
    "SAMPLE_ID_FIELDS",
    "canonical_json",
    "config_hash",
    "derive_seed",
    "problem_key",
    "sample_id",
]

SAMPLE_ID_FIELDS: tuple[str, ...] = (
    "source",
    "problem_key",
    "language",
    "model_id",
    "method",
    "config_hash",
    "key_id",
    "sample_index",
    "parent_id",
    "attack_id",
    "attack_params_hash",
)

CONFIG_HASH_LENGTH = 12


def canonical_json(obj: Any) -> str:
    """Serializes to canonical JSON: sorted keys, compact separators, UTF-8, no NaN.

    Args:
        obj: Object to serialize.

    Returns:
        The JSON text.
    """
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def problem_key(family: str, problem_id: str | int) -> str:
    """Builds the canonical cross-language key ``"{family}/{id}"``.

    Args:
        family: Family of the problem (``humaneval``, ``mbpp``, ``codenet``, ...).
        problem_id: Identifier of the problem in the family.

    Returns:
        The problem key.

    Raises:
        ValueError: If ``family`` is empty or contains ``/``.
    """
    if not family or "/" in family:
        raise ValueError(f"invalid problem family: {family!r}")
    return f"{family}/{problem_id}"


def sample_id(
    *,
    source: str,
    problem_key: str,
    language: str,
    model_id: str | None = None,
    method: str | None = None,
    config_hash: str | None = None,
    key_id: str | None = None,
    sample_index: int | None = None,
    parent_id: str | None = None,
    attack_id: str | None = None,
    attack_params_hash: str | None = None,
) -> str:
    """Computes ``sample_id``: the hexadecimal xxh3_128 of the canonical concatenation.

    The fields are joined with ``|`` in the order of ``SAMPLE_ID_FIELDS``; missing fields are
    empty strings.

    Args:
        source: Source of the sample.
        problem_key: Canonical key of the problem.
        language: Language.
        model_id: Generator model, if any.
        method: Watermarking method, if any.
        config_hash: Configuration hash of the method, if any.
        key_id: Watermark key, if any.
        sample_index: Index of the sample for the problem, if any.
        parent_id: ``sample_id`` of the parent sample (for attacked samples), if any.
        attack_id: Attack identifier, if any.
        attack_params_hash: Hash of the attack parameters, if any.

    Returns:
        The sample identifier.
    """
    values: list[object | None] = [
        source,
        problem_key,
        language,
        model_id,
        method,
        config_hash,
        key_id,
        sample_index,
        parent_id,
        attack_id,
        attack_params_hash,
    ]
    payload = "|".join("" if v is None else str(v) for v in values)
    return xxhash.xxh3_128_hexdigest(payload.encode("utf-8"))


def config_hash(
    hparams: Mapping[str, Any],
    submodule_commit: str,
    contract_version: str = SCHEMA_VERSION,
) -> str:
    """Returns the 12-character hash of the effective configuration of a method.

    It is the truncated SHA-256 of the canonical JSON of the effective hyperparameters, the
    contract version and the commit of the submodule of the method (ADR-003).

    Args:
        hparams: Effective hyperparameters.
        submodule_commit: Commit of the submodule of the method.
        contract_version: Version of the contract schema.

    Returns:
        The configuration hash.
    """
    payload = canonical_json(
        {
            "hparams": dict(hparams),
            "contract_version": contract_version,
            "submodule_commit": submodule_commit,
        }
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:CONFIG_HASH_LENGTH]
