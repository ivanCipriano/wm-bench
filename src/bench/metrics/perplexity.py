"""Per-token NLL with an observer model (SPEC §13.4; ADR-015).

The observer is ``StarCoder2-7B`` in bf16; only the code is scored (without the prompt),
truncated to 2,048 tokens.

The code is tokenized without special tokens and the BOS token of the tokenizer is put in front
of it (``<|endoftext|>`` for StarCoder2), so that the first token of the code also has a context
and is counted: mean NLL = sum of the negative log-likelihoods of the code tokens / number of
code tokens (at most 2,047 after the BOS). Empty code is not scored (``nll`` = NaN, D37).

Attributes:
    MAX_TOKENS: Maximum number of tokens of a sequence, BOS included.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

MAX_TOKENS = 2048


def token_nll(
    model: Any, tokenizer: Any, codes: Sequence[str], batch_size: int = 8, device: str = "cuda:0"
) -> list[tuple[float, int]]:
    """Computes the mean NLL per token of each code.

    Codes are scored in batches of similar length (sorted by number of tokens). The BOS token
    is the tokenizer's, or its EOS token when there is none; padding uses the pad token, or the
    BOS token.

    Args:
        model: Causal language model (observer).
        tokenizer: Tokenizer of the model.
        codes: Codes to score.
        batch_size: Number of codes per batch.
        device: Device of the model.

    Returns:
        ``(mean NLL per token, number of scored tokens)`` for each code, in the same order;
        ``(nan, 0)`` for an empty or blank code.
    """
    import torch

    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else bos
    out: list[tuple[float, int]] = [(float("nan"), 0)] * len(codes)
    todo = [i for i, c in enumerate(codes) if c and c.strip()]
    ids = {
        i: [bos, *tokenizer(codes[i], add_special_tokens=False)["input_ids"]][:MAX_TOKENS]
        for i in todo
    }
    todo.sort(key=lambda i: len(ids[i]))
    model.eval()
    for s in range(0, len(todo), batch_size):
        batch = todo[s : s + batch_size]
        width = max(len(ids[i]) for i in batch)
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, i in enumerate(batch):
            input_ids[r, : len(ids[i])] = torch.tensor(ids[i])
            mask[r, : len(ids[i])] = 1
        input_ids, mask = input_ids.to(device), mask.to(device)
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=mask).logits.float()
        logp = torch.log_softmax(logits[:, :-1], dim=-1)
        target = input_ids[:, 1:]
        nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1) * mask[:, 1:]
        for r, i in enumerate(batch):
            n = int(mask[r, 1:].sum())
            out[i] = (float(nll[r].sum()) / n, n) if n else (float("nan"), 0)
    return out
