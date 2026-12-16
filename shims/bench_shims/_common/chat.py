"""Chat prompts of the workers (SPEC §8.4). Compatible with Python 3.9.

The messages arrive already built by the orchestrator (``PromptBuilder``, same system prompt and
template as the baseline): here only the native chat template is applied.
"""

from __future__ import annotations

from typing import Any, Dict, List


def encode_chat(tokenizer: Any, messages: List[Dict[str, str]], device: str) -> Any:
    """Encodes the chat with the tokenizer's template, as the baseline does.

    Args:
        tokenizer: Tokenizer of the model.
        messages: Chat messages.
        device: Device of the model.

    Returns:
        The ``input_ids`` of the prompt, with ``add_generation_prompt=True``, on ``device``.
    """
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(device)


def decode_new_tokens(tokenizer: Any, output: Any, prompt_length: int) -> List[str]:
    """Decodes only the tokens generated after the prompt, as the baseline does.

    Args:
        tokenizer: Tokenizer of the model.
        output: Output ids of ``generate`` (one row per sequence).
        prompt_length: Number of tokens of the prompt.

    Returns:
        The generated texts, without special tokens.
    """
    new_tokens = output[:, prompt_length:]
    return [str(t) for t in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]
