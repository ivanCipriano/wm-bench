"""Shim of SWEET (SPEC §9.1; audit ``docs/audit/sweet.md``). Compatible with Python 3.9.

It runs in the ``sweet`` environment with ``PYTHONPATH`` = ``shims/`` + ``build/patched/sweet``.
It imports **only** ``sweet.py`` and ``watermark.py`` of the repository: ``lm_eval`` pulls in
useless dependencies (Cython, ``fcntl``, ``mosestokenizer``) and ``evaluator.py`` contains
``pdb.set_trace()``.

- **embed**: ``SweetLogitsProcessor`` built as in ``lm_eval/generation.py:74-78``
  (``vocab = list(tokenizer.get_vocab().values())``) and passed to ``model.generate`` with the
  chat prompt of the framework, the neutral decoding of the request, the seed of the problem and
  ``num_return_sequences = n``;
- **detect**: the steps of ``lm_eval/evaluator.py:130-170``: per-token entropy with a forward
  pass of the model (``calculate_entropy``), shifted by one position (``[0] + entropy[:-1]``),
  then ``SweetDetector.detect`` with ``prefix_len`` = length of the context.

Context of the detection (SPEC §9.1): the ids of the chat prompt (``item.prompt_messages``, the
same as in generation), or ``item.context_prompt`` as text, or empty (D3). The code scored is
the extracted one (D4).
"""

from __future__ import annotations

from typing import Any, Dict, List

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


def calculate_entropy(model: Any, tokenized_text: Any) -> List[float]:
    """Computes the per-token entropy; copy of ``lm_eval/utils.py::calculate_entropy``.

    The original module is not imported (see the module docstring).

    Args:
        model: Language model.
        tokenized_text: Token ids of the text (one dimension).

    Returns:
        The entropy of the next-token distribution at each position.
    """
    import torch

    with torch.no_grad():
        output = model(torch.unsqueeze(tokenized_text, 0), return_dict=True)
        probs = torch.softmax(output.logits, dim=-1)
        entropy = -torch.where(probs > 0, probs * probs.log(), probs.new([0.0])).sum(dim=-1)
        return entropy[0].cpu().tolist()


class SweetShim(ShimBase):
    """Embedding and detection with the official implementation of SWEET.

    Attributes:
        method: Name of the method (``sweet``).
        request: Request of the worker.
        hp: Hyperparameters of the request.
        device: Device of the model.
        tokenizer: Tokenizer of the generator.
        model: Generator; it is loaded for detection too, because the entropy needs a forward
            pass (audit §2).
        vocab: Token ids of the vocabulary of the tokenizer.
        generation_config: Generation configuration (embed only; ``None`` for detect).
    """

    method = "sweet"

    def setup(self, request: WorkerRequest) -> None:
        """Loads the tokenizer, the model and, for embed, the generation configuration.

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
        self.model = AutoModelForCausalLM.from_pretrained(
            request.model_path, torch_dtype=torch_dtype(request.decoding), local_files_only=True
        ).to(self.device)
        self.model.eval()
        self.vocab = list(self.tokenizer.get_vocab().values())
        self.generation_config = None
        if request.op == "embed":
            self.generation_config = build_generation_config(
                request.decoding, self.tokenizer, self.model
            )
        self._logged_config = False

    def _common(self) -> Dict[str, Any]:
        """Returns the arguments shared by the logits processor and the detector.

        Returns:
            Vocabulary, gamma, delta, seeding scheme, key, green-token selection and entropy
            threshold.
        """
        return {
            "vocab": self.vocab,
            "gamma": float(self.hp["gamma"]),
            "delta": float(self.hp["delta"]),
            "seeding_scheme": self.hp["seeding_scheme"],
            "hash_key": int(self.request.key),
            "select_green_tokens": bool(self.hp["select_green_tokens"]),
            "entropy_threshold": float(self.hp["entropy_threshold"]),
        }

    def processor(self) -> Any:
        """Builds a new ``SweetLogitsProcessor``.

        Its random generator is created at the first call.

        Returns:
            The logits processor.
        """
        from sweet import SweetLogitsProcessor

        return SweetLogitsProcessor(**self._common())

    def detector(self) -> Any:
        """Builds a ``SweetDetector`` as in ``lm_eval/evaluator.py:247-251`` (framework key).

        Returns:
            The detector.
        """
        from sweet import SweetDetector

        return SweetDetector(
            tokenizer=self.tokenizer, z_threshold=float(self.hp["z_threshold"]), **self._common()
        )

    def embed(self, item: WorkerItem) -> List[WorkerResult]:
        """Generates ``n`` watermarked samples for a prompt.

        The first result of the first item of the worker also records the effective
        generation configuration.

        Args:
            item: Item with the prompt.

        Returns:
            ``n`` results with the raw outputs.
        """
        import torch
        from transformers import LogitsProcessorList

        input_ids = encode_chat(self.tokenizer, item.prompt_messages or [], self.device)
        set_seed(item.seed)
        with torch.no_grad():
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                generation_config=self.generation_config,
                logits_processor=LogitsProcessorList([self.processor()]),
                num_return_sequences=item.n,
            )
        texts = decode_new_tokens(self.tokenizer, output, input_ids.shape[1])
        extra: Dict[str, Any] = {"vocab_size": len(self.vocab)}
        if not self._logged_config:
            extra["generation_config"] = effective_config(self.generation_config)
            self._logged_config = True
        return [
            self.result(
                item, EmbedStatus.OK, sample_index=i, raw_output=text, extra=extra if i == 0 else {}
            )
            for i, text in enumerate(texts)
        ]

    def context_ids(self, item: WorkerItem) -> List[int]:
        """Returns the ids of the detection context (D3).

        Args:
            item: Item to score.

        Returns:
            The ids of the chat prompt (as in generation), else of ``context_prompt`` as text,
            else an empty list.
        """
        if item.prompt_messages:
            return list(
                self.tokenizer.apply_chat_template(item.prompt_messages, add_generation_prompt=True)
            )
        if item.context_prompt:
            return list(self.tokenizer(item.context_prompt, add_special_tokens=False)["input_ids"])
        return []

    def detect(self, item: WorkerItem) -> WorkerResult:
        """Scores a code with the SWEET detector.

        The entropy is shifted as in ``evaluator.py``: ``entropy[i]`` is the entropy that
        generated token ``i``. The result is ``FAILED`` when the code has no tokens, when the
        detector finds no generated tokens to score, or when no token is above the entropy
        threshold (the repository then returns -100, audit §10; the raw z-score is kept in
        ``extra``).

        Args:
            item: Item with the code and its context.

        Returns:
            The result, with the z-score as score.
        """
        import torch

        prefix = self.context_ids(item)
        code_ids = list(self.tokenizer(item.code or "", add_special_tokens=False)["input_ids"])
        tokenized_text = torch.tensor(prefix + code_ids, dtype=torch.long)
        tokenized_prefix = torch.tensor(prefix, dtype=torch.long)
        if len(code_ids) == 0:
            return self.result(
                item, DetectStatus.FAILED, error="no code tokens", extra={"n_tokens": 0}
            )
        entropy = calculate_entropy(self.model, tokenized_text.to(self.device))
        entropy = [0] + entropy[
            :-1
        ]
        result = self.detector().detect(
            tokenized_text=tokenized_text, tokenized_prefix=tokenized_prefix, entropy=entropy
        )
        extra = {
            "n_tokens": len(code_ids),
            "prefix_len": len(prefix),
            "num_tokens_scored": result.get("num_tokens_scored"),
            "num_green_tokens": result.get("num_green_tokens"),
        }
        if result.get("invalid"):
            return self.result(
                item, DetectStatus.FAILED, error="no generated tokens to score", extra=extra
            )
        z = float(result["z_score"])
        if result.get("num_tokens_scored") == 0:
            extra["z_score_raw"] = z
            return self.result(
                item, DetectStatus.FAILED, error="no token above the entropy threshold", extra=extra
            )
        return self.result(
            item,
            DetectStatus.OK,
            score=z,
            native_decision=bool(result.get("prediction")),
            extra=extra,
        )


if __name__ == "__main__":
    raise SystemExit(main(SweetShim))
