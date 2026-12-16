"""Shim of MCGMark (SPEC §9.5; audit ``docs/audit/mcgmark.md``). Compatible with Python 3.9.

It runs in the ``mcgmark`` environment with ``PYTHONPATH`` = ``shims/`` +
``build/patched/mcgmark/Watermark`` (patch 0000 for the imports and the missing symbols, 0001
fixed γ, 0002 without the useless decoding of the vocabulary, 0003 without useless computations,
0004 outliers of the paper behind an option).

The processor does not support several sequences at a time and keeps state in module-level
global variables (``First_watermark_token``, ``Bich_kaiwen_First_watermark_token``,
``_global_dict``): every item is **a single sample** (the adapter sends one item per sample,
with its own seed and message) and the global state is reset before every sample and every
detection.

- **embed**: ``WatermarkLogitsProcessor`` built as in ``Watermark/watermark.py:225-234``
  (vocabulary sorted by id), 12-bit message set with ``set_old_water_info``, ``model.generate``
  with the chat prompt, the neutral decoding and the seed of the sample. The assistant turn
  starts with ``hparams.assistant_prefill`` (opening fence, D20): its tokens are in the prompt,
  they are not generated, and ``raw_output`` is the prefill plus the generated text.
  Status: ``OK`` with at least one complete round (24 watermarked positions, like ``dww`` of the
  repository), ``PARTIAL`` otherwise (also with 0 positions).
  With ``hparams.watermark = False`` (twin baseline) the generation is the same but without the
  processor: status ``OK``.
  With ``hparams.outlier_scale`` = S (patch 0004, D32) the processor includes the outliers of the
  paper (§4.3, Algorithm 1) in the information positions; without the key the processor is built
  as before and the text is identical. For each information position ``extra["outliers"]``
  records how many outliers were found, included and moved to the other part of the partition,
  and whether the sampled token was a moved one.
- **detect**: extraction from the code alone, made of two parts of the repository:
  ``WatermarkDetector._pseudo_generate_mask`` (the state machine replayed on the tokens, which
  rebuilds the watermarked positions) and ``WatermarkLogitsProcessor.detect`` (the bits from the
  green lists per position); then, for each round of 24, ``information XOR correction`` like the
  function ``detection_result`` inside ``__call__``. Score = bits of the first round equal to
  the expected message (0–12, D1).

Attributes:
    ROUND: Positions per round: 12 of information and 12 of correction (paper §4.5).
    INFO: Information positions per round, which is also the length of the message.
"""

from __future__ import annotations

import contextlib
import io
import os
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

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

ROUND = 24
INFO = 12


def xor_decode(info_bits: str, coll_bits: str) -> str:
    """Decodes one round, like ``detection_result`` in ``__call__`` of the processor.

    Args:
        info_bits: Bits of the information positions.
        coll_bits: Bits of the correction positions.

    Returns:
        The bitwise XOR of the two strings.
    """
    return "".join("1" if a != b else "0" for a, b in zip(info_bits, coll_bits))


def decode_rounds(bits: str) -> List[str]:
    """Decodes the messages of the complete 24-bit rounds.

    Args:
        bits: Bits of the watermarked positions, in order.

    Returns:
        One 12-bit message per complete round; an incomplete last round is ignored.
    """
    return [
        xor_decode(bits[r * ROUND : r * ROUND + INFO], bits[r * ROUND + INFO : (r + 1) * ROUND])
        for r in range(len(bits) // ROUND)
    ]


def matches(a: str, b: str) -> int:
    """Counts the positions where two bit strings are equal.

    Args:
        a: First string.
        b: Second string.

    Returns:
        The number of equal positions (up to the shorter length).
    """
    return sum(1 for x, y in zip(a, b) if x == y)


class McgmarkShim(ShimBase):
    """Embedding and detection with the implementation of MCGMark.

    Attributes:
        method: Name of the method (``mcgmark``).
        wg: Module ``watermark_global`` of the repository (global state).
        wp: Module ``watermark_processor`` of the repository.
        request: Request of the worker.
        hp: Hyperparameters of the request.
        device: Device of the model.
        tokenizer: Tokenizer of the generator.
        vocab: Token ids of the vocabulary, sorted by id.
        model: Generator, loaded only for embed (``None`` for detect).
        generation_config: Generation configuration (embed only).
    """

    method = "mcgmark"

    def setup(self, request: WorkerRequest) -> None:
        """Imports the repository modules and loads the tokenizer and, for embed, the model.

        ``watermark_global`` reads ``MCG_RESULT_DIR`` at import time (patch 0000): it is set to
        a ``mcgmark_results`` folder next to the output file, so the files the repository
        writes stay in the working folder. The vocabulary is sorted by id as in
        ``watermark.py:225-228``.

        Args:
            request: Request of the worker.
        """
        run_dir = os.path.dirname(os.path.abspath(request.output_path))
        os.environ["MCG_RESULT_DIR"] = os.path.join(run_dir, "mcgmark_results")
        os.makedirs(os.environ["MCG_RESULT_DIR"], exist_ok=True)
        import watermark_global
        import watermark_processor
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.wg = watermark_global
        self.wp = watermark_processor
        self.request = request
        self.hp = dict(request.hparams)
        self.device = request.device
        self.tokenizer = AutoTokenizer.from_pretrained(
            request.tokenizer_path, local_files_only=True
        )
        vocab_dict = self.tokenizer.get_vocab()
        self.vocab = list(OrderedDict(sorted(vocab_dict.items(), key=lambda x: x[1])).values())
        self.model = None
        self.generation_config = None
        if request.op == "embed":
            self.model = AutoModelForCausalLM.from_pretrained(
                request.model_path, torch_dtype=torch_dtype(request.decoding), local_files_only=True
            ).to(self.device)
            self.model.eval()
            self.generation_config = build_generation_config(
                request.decoding, self.tokenizer, self.model
            )
        self._logged_config = False

    def reset_state(self, message: str) -> None:
        """Resets the module-level global state of the repository and sets the 12-bit message.

        Args:
            message: Message to embed or to look for.
        """
        self.wg.First_watermark_token.clear()
        self.wg.Bich_kaiwen_First_watermark_token.clear()
        del self.wg.second_watermark_token[:]
        self.wg._global_dict.clear()
        self.wg._global_dict["water_round"] = 1
        self.wg._global_dict["is_ready_new_round"] = False
        self.wg.set_old_water_info(message)
        self.wg.set_waterinfo_12_global(None)

    def _common(self) -> Dict[str, Any]:
        """Returns the arguments shared by the logits processor and the detector.

        ``delta`` is passed but ignored by the repository (the bias is the gap between
        logits). ``outlier_scale`` is passed only when the hyperparameter is set: without it
        the constructor receives the same arguments as before patch 0004.

        Returns:
            The constructor arguments.
        """
        common: Dict[str, Any] = {
            "vocab": self.vocab,
            "gamma": float(self.hp["gamma"]),
            "delta": float(self.hp["delta"]),
            "seeding_scheme": self.hp["seeding_scheme"],
            "hash_key": int(self.request.key),
            "select_green_tokens": bool(self.hp["select_green_tokens"]),
        }
        if self.hp.get("outlier_scale") is not None:
            common["outlier_scale"] = float(self.hp["outlier_scale"])
        return common

    @staticmethod
    def _message(item: WorkerItem) -> str:
        """Returns the expected message of an item after checking it.

        Args:
            item: Item.

        Returns:
            The 12-bit message.

        Raises:
            ValueError: If the message is not 12 characters of ``0`` and ``1``.
        """
        message = item.expected_message or ""
        if len(message) != INFO or set(message) - {"0", "1"}:
            raise ValueError(f"expected_message must be 12 bits, got {message!r}")
        return message

    def prompt_ids(self, item: WorkerItem, prefill: str) -> Any:
        """Encodes the chat prompt with ``add_generation_prompt``, followed by the prefill tokens.

        Args:
            item: Item with the prompt.
            prefill: Start of the assistant turn (empty for none).

        Returns:
            The input ids, on the device of the model.
        """
        import torch

        input_ids = encode_chat(self.tokenizer, item.prompt_messages or [], self.device)
        if not prefill:
            return input_ids
        ids = self.tokenizer(prefill, add_special_tokens=False)["input_ids"]
        tail = torch.tensor([ids], dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat([input_ids, tail], dim=1)

    def embed(self, item: WorkerItem) -> List[WorkerResult]:
        """Generates one sample with the 12-bit message of the item.

        The output that the repository prints at every token is captured and discarded.

        Args:
            item: Item with the prompt, the seed and the expected message.

        Returns:
            One result: ``OK`` with at least one complete round (or without watermark),
            ``PARTIAL`` otherwise; ``extra`` holds the embedded bits and tokens.

        Raises:
            ValueError: If ``n`` is not 1 or the message is not 12 bits.
        """
        import torch
        from transformers import LogitsProcessorList

        if item.n != 1:
            raise ValueError("MCGMark generates one sample per item (n must be 1)")
        message = self._message(item)
        watermark = bool(self.hp.get("watermark", True))
        prefill = str(self.hp.get("assistant_prefill") or "")
        self.reset_state(message)
        processors = []
        if watermark:
            processors.append(
                self.wp.WatermarkLogitsProcessor(tokenizer=self.tokenizer, **self._common())
            )
        outliers_on = watermark and self.hp.get("outlier_scale") is not None
        input_ids = self.prompt_ids(item, prefill)
        set_seed(item.seed)
        log = io.StringIO()
        with torch.no_grad(), contextlib.redirect_stdout(log):
            output = self.model.generate(  # type: ignore[union-attr]
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                generation_config=self.generation_config,
                logits_processor=LogitsProcessorList(processors),
                num_return_sequences=1,
            )
        text = prefill + decode_new_tokens(self.tokenizer, output, input_ids.shape[1])[0]
        records = list(self.wg.First_watermark_token.items()) if watermark else []
        bits = "".join(str(v[0]) for _, v in records)
        if not watermark:
            status = EmbedStatus.OK
        else:
            status = EmbedStatus.OK if len(records) >= ROUND else EmbedStatus.PARTIAL
        extra: Dict[str, Any] = {
            "message": message,
            "watermark": watermark,
            "n_embedded": len(records),
            "embedded_bits": bits,
            "embedded_tokens": [str(v[1]) for _, v in records],
            "n_generated_tokens": int(output.shape[1] - input_ids.shape[1]),
            "seed_scheme": "per_sample",
        }
        if outliers_on:
            extra["outliers"] = list(processors[0].outlier_log)
        if not self._logged_config:
            extra["generation_config"] = effective_config(self.generation_config)
            self._logged_config = True
        return [self.result(item, status, sample_index=0, raw_output=text, extra=extra)]

    def context_ids(self) -> List[int]:
        """Returns the tokens that the state machine sees before the code (audit §2).

        In generation the first step of the processor receives the last token of the prompt,
        that is the last token of the prefill (a newline): detection starts from the same token,
        so counters and eligible positions stay aligned with generation.

        Returns:
            The last token of the prefill, or an empty list without prefill.
        """
        prefill = str(self.hp.get("assistant_prefill") or "")
        if not prefill:
            return []
        return [int(self.tokenizer(prefill, add_special_tokens=False)["input_ids"][-1])]

    def extract(self, code: str, message: str) -> Tuple[str, List[str], List[str]]:
        """Rebuilds from the code the watermarked tokens, their bits and the round messages.

        A leading BOS token is removed and the context tokens are put before the code.

        Args:
            code: Code to analyse.
            message: Expected message (set in the global state).

        Returns:
            The bits of the watermarked positions, the messages of the complete rounds and the
            watermarked tokens; empty values when no position is found.
        """
        self.reset_state(message)
        detector = self.wp.WatermarkDetector(
            device=self.device, tokenizer=self.tokenizer, **self._common()
        )
        ids = self.tokenizer(code, add_special_tokens=False)["input_ids"]
        if ids and ids[0] == self.tokenizer.bos_token_id:
            ids = ids[1:]
        ids = self.context_ids() + list(ids)
        split_tokens = [self.tokenizer.decode(int(t), skip_special_tokens=False) for t in ids]
        with contextlib.redirect_stdout(io.StringIO()):
            detector._pseudo_generate_mask(split_tokens)
        records = list(self.wg.Bich_kaiwen_First_watermark_token.items())
        tokens = [str(v[1]) for _, v in records]
        if not tokens:
            return "", [], []
        with contextlib.redirect_stdout(io.StringIO()):
            bits = self.wp.WatermarkLogitsProcessor.detect(
                detector,
                tokens,
                self.device,
                call_count_list=[v[2] for _, v in records],
                result_detection=True,
            )
        return bits, decode_rounds(bits), tokens

    def detect(self, item: WorkerItem) -> WorkerResult:
        """Extracts the message from a code and compares it with the expected one.

        Without a complete round the extraction is impossible and the result is ``FAILED``
        (minimum score in M7, SPEC §9.5).

        Args:
            item: Item with the code and the expected message.

        Returns:
            The result, with the number of bits of the first round equal to the message as
            score (0–12) and the exact match as native decision.

        Raises:
            ValueError: If the message is not 12 bits.
        """
        message = self._message(item)
        bits, rounds, tokens = self.extract(item.code or "", message)
        extra: Dict[str, Any] = {
            "message": message,
            "n_eligible": len(tokens),
            "tokens": tokens,
            "bits": bits,
            "rounds": rounds,
            "round_matches": [matches(r, message) for r in rounds],
        }
        if not rounds:
            return self.result(
                item, DetectStatus.FAILED, error="no complete 24-position round", extra=extra
            )
        first: Optional[str] = rounds[0]
        return self.result(
            item,
            DetectStatus.OK,
            score=float(matches(first, message)),
            native_decision=first == message,
            decoded_message=first,
            extra=extra,
        )


if __name__ == "__main__":
    raise SystemExit(main(McgmarkShim))
