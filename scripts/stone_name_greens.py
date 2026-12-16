"""Green STONE tokens in the function names (``stone`` env; run by ``t3_1_renames.py --greens``).

It is not run by hand. Compatible with Python 3.9.

For each cell it builds the ``STONE`` instance with the shim of the framework (``StoneShim``, same
detection request, keys k1 and k2, detection device) and takes the green list. With
``prefix_length = 0`` the seed is ``hash_key * 1`` at each step (``stone.py:65-72``): the list does
not depend on the context. Each name is tokenized with the space that precedes it in the code
(``" " + name``, ``add_special_tokens=False`` as in the detection). For each name and key: number
of tokens, green tokens, whether the first one is green.
"""

from __future__ import annotations

import argparse
import json
from typing import Any


def main() -> int:
    """Reads the cells, counts the green tokens of each pair of names and writes the output.

    Returns:
        Always 0.

    Raises:
        SystemExit: If ``prefix_length`` is not 0, because then the green list depends on the
            context.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    ns = parser.parse_args()

    import torch
    from bench_contracts import WorkerRequest
    from bench_shims.stone.__main__ import StoneShim

    with open(ns.input, encoding="utf-8") as handle:
        cells: list[dict[str, Any]] = json.load(handle)
    out = []
    for cell in cells:
        green: dict[str, Any] = {}
        tokenizer = None
        for key_id, req in cell["requests"].items():
            shim = StoneShim()
            shim.setup(WorkerRequest.from_dict(req))
            stone = shim.stone(cell["language"])
            if int(stone.config.prefix_length) != 0:
                raise SystemExit("prefix_length != 0: the green list depends on the context")
            dummy = torch.zeros(1, dtype=torch.long, device=stone.config.device)
            green[key_id] = {int(i) for i in stone.utils.get_greenlist_ids(dummy).tolist()}
            tokenizer = shim.tokenizer
        pairs = []
        for pair in cell["pairs"]:
            row = dict(pair)
            for which in ("original", "new"):
                ids = tokenizer(" " + pair[which], add_special_tokens=False)["input_ids"]
                row[which + "_tokens"] = len(ids)
                for key_id, ids_green in green.items():
                    flags = [int(i in ids_green) for i in ids]
                    row[f"{which}_{key_id}_green"] = sum(flags)
                    row[f"{which}_{key_id}_first"] = flags[0] if flags else None
            pairs.append(row)
        out.append({k: v for k, v in cell.items() if k != "requests"} | {"pairs": pairs})
    with open(ns.output, "w", encoding="utf-8") as handle:
        json.dump(out, handle)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
