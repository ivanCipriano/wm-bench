"""Decoding of the workers (SPEC §8.4, ADR-006). Compatible with Python 3.9.

The **complete** configuration arrives in the request (``request.decoding``), built by the
orchestrator with ``bench.generation.decoding.neutral_settings``: a single source for the
baseline and the methods. Here only the end-of-sequence and padding tokens are added (union of
tokenizer and model, as in the baseline), and the seed is set before each ``generate``.

Keys of the dictionary that are not generation parameters:
- ``torch_dtype``: type of the weights (``bfloat16`` for both generators).

Attributes:
    NON_GENERATION_KEYS: Keys of ``request.decoding`` that are not passed to
        ``GenerationConfig``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Dict, List, Optional, Tuple, Union

NON_GENERATION_KEYS = ("torch_dtype",)


def generation_settings(decoding: Dict[str, Any]) -> Dict[str, Any]:
    """Returns the parameters for ``GenerationConfig``.

    Args:
        decoding: Decoding settings of the request.

    Returns:
        The settings without ``NON_GENERATION_KEYS``.
    """
    return {k: v for k, v in decoding.items() if k not in NON_GENERATION_KEYS}


def _ids(value: Union[int, Iterable[int], None]) -> List[int]:
    """Turns a token id, a list of ids or ``None`` into a list of ids.

    Args:
        value: Token id, ids or ``None``.

    Returns:
        The ids (empty for ``None``).
    """
    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    return [int(v) for v in value]


def special_token_ids(
    tokenizer_eos: Optional[int],
    tokenizer_pad: Optional[int],
    model_eos: Union[int, Iterable[int], None],
) -> Tuple[List[int], int]:
    """Chooses the end-of-sequence and padding ids, like ``bench.generation.decoding``.

    Same rule as the baseline: the end-of-sequence ids are the union of those of the tokenizer
    and of the model; the padding id is the tokenizer's, or the first end-of-sequence id.

    Args:
        tokenizer_eos: End-of-sequence id of the tokenizer.
        tokenizer_pad: Padding id of the tokenizer.
        model_eos: End-of-sequence id or ids of the model's generation config.

    Returns:
        The sorted end-of-sequence ids and the padding id.

    Raises:
        ValueError: If neither the tokenizer nor the model has an end-of-sequence id.
    """
    eos = sorted(set(_ids(tokenizer_eos)) | set(_ids(model_eos)))
    if not eos:
        raise ValueError("no eos token id in tokenizer or model config")
    pad = tokenizer_pad if tokenizer_pad is not None else eos[0]
    return eos, pad


def build_generation_config(decoding: Dict[str, Any], tokenizer: Any, model: Any) -> Any:
    """Builds a new ``GenerationConfig`` and sets it on the model, replacing the model's own.

    Args:
        decoding: Decoding settings of the request.
        tokenizer: Tokenizer of the model.
        model: Model whose ``generation_config`` is replaced.

    Returns:
        The new configuration: the request settings plus the end-of-sequence and padding ids.

    Raises:
        ValueError: If no end-of-sequence id is available (see :func:`special_token_ids`).
    """
    from transformers import GenerationConfig

    eos, pad = special_token_ids(
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
        getattr(model.generation_config, "eos_token_id", None),
    )
    config = GenerationConfig(**generation_settings(decoding), eos_token_id=eos, pad_token_id=pad)
    model.generation_config = config
    return config


def effective_config(generation_config: Any) -> Dict[str, Any]:
    """Returns the effective generation configuration as JSON (recorded in ``extra``).

    Args:
        generation_config: ``GenerationConfig`` used.

    Returns:
        Its fields sorted by name, without ``transformers_version``.
    """
    data: Dict[str, Any] = generation_config.to_dict()
    data.pop("transformers_version", None)
    return {k: data[k] for k in sorted(data)}


def set_seed(seed: int) -> None:
    """Sets the torch seeds before ``generate``.

    Calls ``torch.manual_seed`` and, when CUDA is available, ``torch.cuda.manual_seed_all``.

    Args:
        seed: Seed.
    """
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def torch_dtype(decoding: Dict[str, Any]) -> Any:
    """Returns the torch type of the weights given in the request.

    Args:
        decoding: Decoding settings of the request (key ``torch_dtype``, default
            ``bfloat16``).

    Returns:
        ``torch.bfloat16``, ``torch.float16`` or ``torch.float32``.

    Raises:
        KeyError: If the type is not one of these three.
    """
    import torch

    name = str(decoding.get("torch_dtype", "bfloat16"))
    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]
