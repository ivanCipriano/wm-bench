"""Neutral decoding configuration, identical for everyone (SPEC §2.1; ADR-006).

Decision of the user: besides temperature, top_p, max_new_tokens and N (SPEC §2.1) everything is
disabled (top_k = 0, repetition_penalty = 1.0, no_repeat_ngram_size = 0, sampling on) and the
``generation_config.json`` of the models are ignored: only the end-of-sequence and padding tokens
are taken from the model. The shims of the methods (M5, M6) must use the same configuration.

Attributes:
    NEUTRAL_OVERRIDES: Parameters not set by SPEC §2.1, with neutral values (no effect on the
        distribution).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from bench.config.schema import DecodingConfig

NEUTRAL_OVERRIDES: dict[str, Any] = {
    "do_sample": True,
    "num_beams": 1,
    "top_k": 0,
    "typical_p": 1.0,
    "epsilon_cutoff": 0.0,
    "eta_cutoff": 0.0,
    "min_p": None,
    "repetition_penalty": 1.0,
    "encoder_repetition_penalty": 1.0,
    "no_repeat_ngram_size": 0,
    "length_penalty": 1.0,
    "bad_words_ids": None,
    "suppress_tokens": None,
    "begin_suppress_tokens": None,
    "forced_bos_token_id": None,
    "forced_eos_token_id": None,
    "min_new_tokens": None,
    "min_length": 0,
}


def neutral_settings(decoding: DecodingConfig) -> dict[str, Any]:
    """Returns all the generation parameters, except the special tokens.

    Args:
        decoding: Decoding configuration.

    Returns:
        ``NEUTRAL_OVERRIDES`` plus temperature, top_p, max_new_tokens and
        ``num_return_sequences``.
    """
    return {
        **NEUTRAL_OVERRIDES,
        "temperature": decoding.temperature,
        "top_p": decoding.top_p,
        "max_new_tokens": decoding.max_new_tokens,
        "num_return_sequences": decoding.n,
    }


def _ids(value: int | Iterable[int] | None) -> list[int]:
    """Turns a token id, some ids or ``None`` into a list of ids.

    Args:
        value: Token id, ids or ``None``.

    Returns:
        The ids.
    """
    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    return [int(v) for v in value]


def special_token_ids(
    tokenizer_eos: int | None,
    tokenizer_pad: int | None,
    model_eos: int | Iterable[int] | None,
) -> tuple[list[int], int]:
    """Returns the end-of-sequence tokens (union of tokenizer and model) and the padding token.

    Args:
        tokenizer_eos: End-of-sequence token of the tokenizer.
        tokenizer_pad: Padding token of the tokenizer.
        model_eos: End-of-sequence token(s) of the model.

    Returns:
        The sorted end-of-sequence ids, and the padding id (the first end-of-sequence id if the
        tokenizer has none).

    Raises:
        ValueError: If there is no end-of-sequence token.
    """
    eos = sorted(set(_ids(tokenizer_eos)) | set(_ids(model_eos)))
    if not eos:
        raise ValueError("no eos token id in tokenizer or model config")
    pad = tokenizer_pad if tokenizer_pad is not None else eos[0]
    return eos, pad


def neutral_generation_config(
    decoding: DecodingConfig, eos_token_id: list[int], pad_token_id: int
) -> Any:
    """Builds a ``transformers.GenerationConfig`` from scratch with the neutral values.

    Args:
        decoding: Decoding configuration.
        eos_token_id: End-of-sequence ids.
        pad_token_id: Padding id.

    Returns:
        The generation configuration.
    """
    from transformers import GenerationConfig

    return GenerationConfig(
        **neutral_settings(decoding),
        eos_token_id=list(eos_token_id),
        pad_token_id=pad_token_id,
    )


def effective_config(generation_config: Any) -> dict[str, Any]:
    """Returns the effective configuration in JSON form, for the manifest.

    Args:
        generation_config: Generation configuration.

    Returns:
        Its fields sorted by name, without ``transformers_version``.
    """
    data: dict[str, Any] = generation_config.to_dict()
    data.pop("transformers_version", None)
    return {k: data[k] for k in sorted(data)}
