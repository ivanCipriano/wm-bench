"""Generation of the baseline without watermark with transformers (SPEC §7.5, §10.5; ADR-006).

One prompt at a time: before each ``generate``, ``torch.manual_seed(seed)`` and
``torch.cuda.manual_seed_all(seed)`` are set with ``seed = derive_seed(global_seed, "gen",
model_id, problem_key, language)``, the same seed passed to the workers of the methods; then the
N samples are generated with ``num_return_sequences``. The backend can be injected, for the
tests without GPU.

Attributes:
    logger: Logger of the module.
"""

from __future__ import annotations

import logging
import platform
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from bench.config.schema import DecodingConfig, ModelSpec
from bench.domain.enums import Source
from bench.domain.ids import derive_seed, sample_id
from bench.domain.models import CodeSample, Problem
from bench.generation.code_extractor import CodeExtractor, FencedCodeExtractor
from bench.generation.decoding import effective_config, neutral_generation_config, special_token_ids
from bench.generation.prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


def generation_seed(global_seed: int, model_id: str, problem_key: str, language: str) -> int:
    """Returns the generation seed of a problem (SPEC §10.5, §18).

    Args:
        global_seed: Global seed.
        model_id: Generator model.
        problem_key: Key of the problem.
        language: Language.

    Returns:
        The seed.
    """
    return derive_seed(global_seed, "gen", model_id, problem_key, language)


class TextGenerator(Protocol):
    """Generation backend: N completions for a chat, given a seed."""

    def generate(self, messages: list[dict[str, str]], n: int, seed: int) -> list[str]:
        """Generates N texts (only the new part, without the prompt).

        Args:
            messages: Chat messages.
            n: Number of completions.
            seed: Generation seed.

        Returns:
            The generated texts.
        """
        ...

    def info(self) -> dict[str, Any]:
        """Returns diagnostics: effective configuration, versions, device."""
        ...


def sample_sequences(model: Any, input_ids: Any, generation_config: Any, n: int, seed: int) -> Any:
    """Runs ``generate`` with the seed set and returns only the new tokens.

    Args:
        model: Causal language model.
        input_ids: Tokens of the prompt.
        generation_config: Generation configuration.
        n: Number of sequences.
        seed: Seed set on torch (and on CUDA, if available).

    Returns:
        The new tokens, one row per sequence (``n`` rows).
    """
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
            num_return_sequences=n,
        )
    return output[:, input_ids.shape[1] :]


class HFTextGenerator:
    """Real backend: local model and tokenizer from the snapshot (offline).

    Attributes:
        spec: Model specification.
        device: Torch device.
        tokenizer: Tokenizer.
        model: Model, in evaluation mode.
        generation_config: Neutral generation configuration; it replaces the
            ``generation_config.json`` of the model, so that none of its defaults leak in.
    """

    def __init__(
        self, model: ModelSpec, decoding: DecodingConfig, device: str | None = None
    ) -> None:
        """Loads the model and the tokenizer and builds the neutral generation configuration.

        Args:
            model: Model (``path`` = snapshot of the HF cache).
            decoding: Decoding parameters (SPEC §2.1).
            device: Device (default: ``cuda`` if available); on CPU a warning is logged.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.spec = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            logger.warning("no CUDA device: generation on CPU will be very slow")
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
            model.dtype
        ]
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model.tokenizer_path), local_files_only=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model.path), torch_dtype=dtype, local_files_only=True
        ).to(self.device)
        self.model.eval()
        eos, pad = special_token_ids(
            self.tokenizer.eos_token_id,
            self.tokenizer.pad_token_id,
            getattr(self.model.generation_config, "eos_token_id", None),
        )
        self.generation_config = neutral_generation_config(decoding, eos, pad)
        self.model.generation_config = self.generation_config

    def generate(self, messages: list[dict[str, str]], n: int, seed: int) -> list[str]:
        """Generates N texts for a chat with the chat template of the tokenizer.

        Args:
            messages: Chat messages.
            n: Number of completions.
            seed: Generation seed.

        Returns:
            The decoded new texts, without special tokens.
        """
        input_ids = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(self.device)
        new_tokens = sample_sequences(self.model, input_ids, self.generation_config, n, seed)
        return [str(t) for t in self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]

    def info(self) -> dict[str, Any]:
        """Returns the effective configuration, the model, the device and the versions."""
        import torch
        import transformers

        return {
            "generation_config": effective_config(self.generation_config),
            "model_path": str(self.spec.path),
            "snapshot": self.spec.snapshot,
            "dtype": self.spec.dtype,
            "device": self.device,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "python": platform.python_version(),
        }


class HFBaselineGenerator:
    """Baseline without watermark (SPEC §7.5).

    Attributes:
        model: Generator model.
        decoding: Decoding parameters.
        prompts: Builder of the chat messages.
        global_seed: Global seed.
        backend: Generation backend.
        extractor: Code extractor.
    """

    def __init__(
        self,
        model: ModelSpec,
        decoding: DecodingConfig,
        *,
        prompts: PromptBuilder,
        global_seed: int,
        backend: TextGenerator | None = None,
        extractor: CodeExtractor | None = None,
    ) -> None:
        """Initializes the generator.

        Args:
            model: Generator model.
            decoding: Decoding parameters.
            prompts: Builder of the chat messages.
            global_seed: Global seed.
            backend: Generation backend (default: ``HFTextGenerator``).
            extractor: Code extractor (default: the single rule D4).
        """
        self.model = model
        self.decoding = decoding
        self.prompts = prompts
        self.global_seed = global_seed
        self.backend: TextGenerator = backend or HFTextGenerator(model, decoding)
        self.extractor = extractor or FencedCodeExtractor()

    def seed_for(self, problem: Problem) -> int:
        """Returns the seed of a problem (the same as for the workers of the methods).

        Args:
            problem: Problem.

        Returns:
            The seed.
        """
        return generation_seed(
            self.global_seed, self.model.model_id, problem.problem_key, problem.language
        )

    def generate_problem(self, problem: Problem, seed: int | None = None) -> list[CodeSample]:
        """Generates the N samples of a problem, with the extracted code.

        Args:
            problem: Problem.
            seed: Generation seed; ``None`` uses ``seed_for``.

        Returns:
            The samples.

        Raises:
            RuntimeError: If the backend returns a number of outputs different from N.
        """
        seed = self.seed_for(problem) if seed is None else seed
        outputs = self.backend.generate(self.prompts.build(problem), self.decoding.n, seed)
        if len(outputs) != self.decoding.n:
            raise RuntimeError(
                f"{problem.problem_key}: {len(outputs)} outputs, expected {self.decoding.n}"
            )
        samples = []
        for index, raw in enumerate(outputs):
            code, ok = self.extractor.extract(raw, problem)
            samples.append(
                CodeSample(
                    sample_id=sample_id(
                        source=Source.LLM_BASELINE,
                        problem_key=problem.problem_key,
                        language=problem.language,
                        model_id=self.model.model_id,
                        sample_index=index,
                    ),
                    problem_key=problem.problem_key,
                    dataset=problem.dataset,
                    language=problem.language,
                    level=problem.level,
                    split=problem.split,
                    source=Source.LLM_BASELINE,
                    model_id=self.model.model_id,
                    method=None,
                    config_hash=None,
                    key_id=None,
                    sample_index=index,
                    seed=seed,
                    raw_output=raw,
                    code=code,
                    extraction_ok=ok,
                    embed_status=None,
                    expected_message=None,
                    parent_id=None,
                    attack_id=None,
                    attack_params_hash=None,
                    attack_status=None,
                    contamination_risk=problem.contamination_risk,
                )
            )
        return samples

    def generate(self, problems: Sequence[Problem], seeds: Mapping[str, int]) -> list[CodeSample]:
        """Generates the samples of all the problems (SPEC §7.5).

        Args:
            problems: Problems.
            seeds: Seed of each problem, by ``problem_key``.

        Returns:
            The samples, problem by problem.
        """
        out: list[CodeSample] = []
        for problem in problems:
            out.extend(self.generate_problem(problem, seeds[problem.problem_key]))
        return out
