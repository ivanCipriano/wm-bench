"""Row-wise equivalence of the SWEET processor (cluster_info §11; SPEC §21.4). Env ``sweet``.

    PYTHONPATH=build/patched/sweet <sweet python> tests/oracle/sweet_rowwise.py \\
        --tokenizer <model path> --vocab-width <width of the logits>

A block of 6 sequences: 3 rows with a flat distribution (high entropy: the bias applies) and 3
rows with a dominant logit (low entropy: no bias). The processor applied to the block must give,
row by row, the same logits as the processor applied to the row alone. The random generator of
the processor is on CPU: the check is also done with the tensors on GPU.
It prints a JSON on stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def main() -> int:
    """Runs the check on CPU and on the given device and prints the report.

    The flat rows have logits scaled by 0.01 (high entropy); rows 1, 3 and 5 get a logit of 60
    on their last token (entropy close to 0).

    Returns:
        0 if, on both devices, the rows are equal and the biased rows are the expected ones;
        1 otherwise.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--vocab-width", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    ns = parser.parse_args()

    import torch
    from sweet import SweetLogitsProcessor
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ns.tokenizer, local_files_only=True)
    vocab = list(tokenizer.get_vocab().values())
    width = ns.vocab_width or len(vocab)
    report: dict[str, Any] = {"vocab_size": len(vocab), "vocab_width": width, "devices": {}}
    ok = True
    for device in ("cpu", ns.device):
        generator = torch.Generator().manual_seed(0)
        ids = torch.randint(0, len(vocab), (6, 16), generator=generator)
        scores = torch.randn(6, width, generator=generator) * 0.01
        for row in (1, 3, 5):
            scores[row, int(ids[row, -1])] = 60.0
        ids, scores = ids.to(device), scores.to(device)

        def fresh() -> Any:
            """Builds a new SWEET logits processor with fixed parameters."""
            return SweetLogitsProcessor(
                vocab=vocab, gamma=0.5, delta=0.5, entropy_threshold=0.5, hash_key=12345
            )

        batched = fresh()(ids.clone(), scores.clone())
        single = torch.cat(
            [fresh()(ids[i : i + 1].clone(), scores[i : i + 1].clone()) for i in range(6)]
        )
        biased = [bool((batched[i] - scores[i]).abs().sum().item() > 0) for i in range(6)]
        equal = bool(torch.equal(batched, single))
        expected = [True, False, True, False, True, False]
        report["devices"][device] = {
            "rows_equal": equal,
            "biased": biased,
            "expected_biased": expected,
        }
        ok = ok and equal and biased == expected
    report["ok"] = ok
    sys.stdout.write(json.dumps(report) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
