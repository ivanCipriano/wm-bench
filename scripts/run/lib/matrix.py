"""Print the benchmark matrix (methods, models, levels, languages) from the Hydra configuration.

The scripts in ``scripts/run/`` read the lists of methods, models and languages from here, so
that they are defined in one place only: ``configs/config.yaml`` and ``configs/method/*.yaml``.
A method added to the configuration appears in every phase without editing the scripts.

Usage (with bench-core, from the repository root)::

    python scripts/run/lib/matrix.py                 # all keys, one ``KEY=value`` line each
    python scripts/run/lib/matrix.py methods         # one key, values separated by spaces
    python scripts/run/lib/matrix.py languages.stone # supported languages of one method

Keys: ``methods``, ``models``, ``levels``, ``languages`` (all languages of the benchmark) and
``languages.<method>`` (``supported_languages`` of ``configs/method/<method>.yaml``).
"""

from __future__ import annotations

import sys

from bench.config.builder import compose_config


def matrix() -> dict[str, list[str]]:
    """Read the matrix from the composed Hydra configuration.

    Returns:
        Mapping from key to list of values, in configuration order.
    """
    cfg = compose_config(["stage=selftest"])
    out: dict[str, list[str]] = {
        "methods": [str(m) for m in cfg.methods],
        "models": [str(m) for m in cfg.models],
        "levels": [str(level) for level in cfg.levels],
        "languages": [str(lang) for lang in cfg.languages],
    }
    for method in out["methods"]:
        langs = cfg.methods_catalog[method].get("supported_languages", cfg.languages)
        out[f"languages.{method}"] = [str(lang) for lang in langs]
    return out


def main(argv: list[str]) -> int:
    """Print one key or all keys of the matrix.

    Args:
        argv: command-line arguments without the program name: an optional key.

    Returns:
        Exit code: 0 on success, 2 for an unknown key.
    """
    data = matrix()
    if not argv:
        for key, values in data.items():
            sys.stdout.write(f"{key}={' '.join(values)}\n")
        return 0
    key = argv[0]
    if key not in data:
        sys.stderr.write(f"unknown key {key!r}; known keys: {', '.join(data)}\n")
        return 2
    sys.stdout.write(" ".join(data[key]) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
