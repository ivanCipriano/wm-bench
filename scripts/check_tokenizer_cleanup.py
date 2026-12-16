"""Actual value of ``clean_up_tokenization_spaces`` of a tokenizer, in the current environment.

Usage (with the interpreter of the environment to test; see scripts/check_tokenizer_cleanup.sh):
    python scripts/check_tokenizer_cleanup.py ENV MODEL_ID TOKENIZER_PATH

Request of the user of 24 October 2026: the watermarked code was generated in the environments of
the methods, with versions of transformers other than that of bench-core, and the default of the
space cleanup could differ even if ``tokenizer_config.json`` says ``false``. It prints one JSON
line per (environment, model): version of transformers, class of the tokenizer, value of the
attribute after loading, and the probe text rebuilt with ``decode`` as the baseline and the shims
call it (only ``skip_special_tokens=True``).
Compatible with Python 3.9, without dependencies on bench.

Attributes:
    PROBE: Probe text with the sequences that the cleanup changes.
"""

from __future__ import annotations

import json
import sys
from typing import Any

PROBE = 'print("Yes !") ; a != b , c .. x ? y : z ; it \'s'


def main() -> int:
    """Loads the tokenizer, decodes the probe text and prints the result as one JSON line.

    Without transformers, the line only says so.

    Returns:
        Always 0.
    """
    env, model_id, path = sys.argv[1], sys.argv[2], sys.argv[3]
    row: dict[str, Any] = {"env": env, "model": model_id, "python": sys.version.split()[0]}
    try:
        import transformers
        from transformers import AutoTokenizer
    except ImportError:
        row["transformers"] = None
        print(json.dumps(row), flush=True)
        return 0
    row["transformers"] = transformers.__version__
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ids = tok(PROBE, add_special_tokens=False)["input_ids"]
    decoded = tok.decode(ids, skip_special_tokens=True)
    batch = tok.batch_decode([ids], skip_special_tokens=True)[0]
    row.update(
        {
            "tokenizer": type(tok).__name__,
            "clean_up_tokenization_spaces": getattr(tok, "clean_up_tokenization_spaces", "n/a"),
            "init_kwarg": tok.init_kwargs.get("clean_up_tokenization_spaces", "absent"),
            "decode_equal": decoded == PROBE,
            "batch_decode_equal": batch == PROBE,
            "decoded": decoded,
        }
    )
    print(json.dumps(row), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
