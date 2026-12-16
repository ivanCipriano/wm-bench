"""Shim of STONE (SPEC §9.3; audit ``docs/audit/stone.md``). Compatible with Python 3.9.

It runs in the ``stone`` environment with ``PYTHONPATH`` = ``shims/`` +
``build/patched/stone/stone_implementation`` (the imports of the repository are absolute:
``watermark``, ``utils``, ``visualize``, ``exceptions``).

- **embed**: the official processor (``STONE.logits_processor``, with the row-wise patch 0001)
  passed to ``model.generate`` with the chat prompt of the framework, the neutral decoding of the
  request, the seed of the problem and ``num_return_sequences = n``;
- **detect**: ``STONE.detect_watermark(code)`` gives the official ``score``; ``score_sequence``
  gives the flags and weights for the z-score with the denominator of the paper
  (``z_nonsyntax`` in ``extra``, decision of the user, audit §5).

The green list uses the vocabulary of the generator (``vocab_size=None`` gives
``len(tokenizer)``, audit §7). One ``STONE`` instance per language; the model is loaded once.

Attributes:
    SUPPORTED_LANGUAGES: Languages handled by STONE (audit §4).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from bench_contracts import WorkerItem, WorkerRequest, WorkerResult
from bench_contracts.enums import DetectStatus, EmbedStatus

from bench_shims._common.base import ShimBase
from bench_shims._common.chat import decode_new_tokens, encode_chat
from bench_shims._common.decoding import (
    build_generation_config,
    effective_config,
    set_seed,
    torch_dtype,
)
from bench_shims._common.runner import main

SUPPORTED_LANGUAGES = ("python", "cpp", "java")


def z_nonsyntax(n_green: int, n_nonsyntax: int, gamma: float) -> Optional[float]:
    """Computes the z-score of the paper (Algorithm 2): ``(N_GE - g*N_E) / sqrt(g(1-g)*N_E)``.

    Args:
        n_green: Number of green non-syntax tokens (``N_GE``).
        n_nonsyntax: Number of non-syntax tokens (``N_E``).
        gamma: Fraction of the green list (``g``).

    Returns:
        The z-score, or ``None`` when ``N_E < 1``.
    """
    if n_nonsyntax < 1:
        return None
    return (n_green - gamma * n_nonsyntax) / math.sqrt(gamma * (1 - gamma) * n_nonsyntax)


class StoneShim(ShimBase):
    """Embedding and detection with the official implementation of STONE.

    Attributes:
        method: Name of the method (``stone``).
        request: Request of the worker.
        hp: Hyperparameters of the request.
        device: Device of the model.
        tokenizer: Tokenizer of the generator.
        model: Generator, loaded only for embed (``None`` for detect).
        generation_config: Generation configuration (embed only).
    """

    method = "stone"

    def setup(self, request: WorkerRequest) -> None:
        """Loads the tokenizer and, for embed, the model and its generation configuration.

        Args:
            request: Request of the worker.
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.request = request
        self.hp = dict(request.hparams)
        self.device = request.device
        self.tokenizer = AutoTokenizer.from_pretrained(
            request.tokenizer_path, local_files_only=True
        )
        self.model = None
        if request.op == "embed":
            self.model = AutoModelForCausalLM.from_pretrained(
                request.model_path, torch_dtype=torch_dtype(request.decoding), local_files_only=True
            ).to(self.device)
            self.model.eval()
            self.generation_config = build_generation_config(
                request.decoding, self.tokenizer, self.model
            )
        self._instances: Dict[str, Any] = {}
        self._logged_config = False

    def stone(self, language: str) -> Any:
        """Returns the ``STONE`` instance of a language, building it on first use.

        It is built as in ``run.py`` of the original repository, except for the vocabulary:
        ``vocab_size`` from the hyperparameters, where ``None`` means ``len(tokenizer)``
        (audit §7).

        Args:
            language: Language of the item.

        Returns:
            The instance.

        Raises:
            ValueError: If STONE does not support the language (audit §4).
        """
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"STONE does not support {language!r} (audit §4)")
        if language not in self._instances:
            from utils.transformers_config import TransformersConfig
            from watermark.auto_watermark import STONEAutoWatermark

            config = TransformersConfig(
                model=self.model,
                tokenizer=self.tokenizer,
                vocab_size=self.hp.get("vocab_size"),
                device=self.device,
            )
            self._instances[language] = STONEAutoWatermark.load(
                "STONE",
                transformers_config=config,
                skipping_rule=self.hp["skipping_rule"],
                watermark_on_pl=self.hp["watermark_on_pl"],
                gamma=float(self.hp["gamma"]),
                delta=float(self.hp["delta"]),
                hash_key=int(self.request.key),
                z_threshold=float(self.hp["z_threshold"]),
                prefix_length=int(self.hp["prefix_length"]),
                language=language,
            )
        return self._instances[language]

    def embed(self, item: WorkerItem) -> List[WorkerResult]:
        """Generates ``n`` watermarked samples for a prompt.

        The first result of the first item of the worker also records the effective
        generation configuration (SPEC §21.4 point 4).

        Args:
            item: Item with the prompt.

        Returns:
            ``n`` results with the raw outputs.

        Raises:
            ValueError: If STONE does not support the language.
        """
        import torch
        from transformers import LogitsProcessorList

        stone = self.stone(item.language)
        input_ids = encode_chat(self.tokenizer, item.prompt_messages or [], self.device)
        set_seed(item.seed)
        with torch.no_grad():
            output = self.model.generate(  # type: ignore[union-attr]
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                generation_config=self.generation_config,
                logits_processor=LogitsProcessorList([stone.logits_processor]),
                num_return_sequences=item.n,
            )
        texts = decode_new_tokens(self.tokenizer, output, input_ids.shape[1])
        extra: Dict[str, Any] = {"vocab_size": stone.config.vocab_size}
        if not self._logged_config:
            extra["generation_config"] = effective_config(self.generation_config)
            self._logged_config = True
        return [
            self.result(
                item, EmbedStatus.OK, sample_index=i, raw_output=text, extra=extra if i == 0 else {}
            )
            for i, text in enumerate(texts)
        ]

    def detect(self, item: WorkerItem) -> WorkerResult:
        """Scores a code with the official z-score and the z-score of the paper.

        The score is the z-score of the official code (audit §5). When no token is a syntax
        token (T < 1, audit §10) the official detector raises ``ValueError``: the result is then
        ``FAILED``. ``extra`` holds the z-score of the paper and the token counts.

        Args:
            item: Item with the code.

        Returns:
            The result.

        Raises:
            ValueError: If STONE does not support the language.
        """
        stone = self.stone(item.language)
        code = item.code or ""
        try:
            official = stone.detect_watermark(code)
        except ValueError as exc:
            return self.result(item, DetectStatus.FAILED, error=f"ValueError: {exc}")
        encoded = self.tokenizer(code, return_tensors="pt", add_special_tokens=False)["input_ids"][
            0
        ]
        _, flags, weights = stone.utils.score_sequence(encoded.to(stone.config.device))
        prefix = int(self.hp["prefix_length"])
        n_nonsyntax = sum(1 for w in weights[prefix:] if w == 1)
        n_green = sum(1 for f, w in zip(flags, weights) if f == 1 and w == 1)
        n_syntax = len(encoded) - prefix - n_nonsyntax
        gamma = float(self.hp["gamma"])
        return self.result(
            item,
            DetectStatus.OK,
            score=float(official["score"]),
            native_decision=bool(official["is_watermarked"]),
            extra={
                "z_nonsyntax": z_nonsyntax(n_green, n_nonsyntax, gamma),
                "n_tokens": len(encoded),
                "n_syntax": n_syntax,
                "n_nonsyntax": n_nonsyntax,
                "n_green_nonsyntax": n_green,
                "vocab_size": stone.config.vocab_size,
            },
        )


if __name__ == "__main__":
    raise SystemExit(main(StoneShim))
