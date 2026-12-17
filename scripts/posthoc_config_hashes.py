"""``config_hash`` of the ``mcss`` and ``multimark`` configurations with the current library.

The ``config_hash`` is the truncated SHA-256 of native hyperparameters, contract version and
submodule commit of the patched copy (``build/patched/multimark.source_commit``, ADR-003): with the
new library every cell of the second round of P2 has a hash different from that of the first round,
and so different paths in ``watermarked/``, ``execution/``, ``detection/``, ``thresholds/`` and
``metrics*/``. P2 is a phase of ``PIPELINE_metodo.md``, the specification of the MultiMark library.

For every method the script prints the default (``default``) and the points of the grid
``configs/hpo/<method>.yaml`` (``grid:<hyperparameters>``), one line per configuration::

    <method> <config_hash> <label>

With ``--only default`` or ``--only grid`` it prints only the hash (one line per configuration), for
the scripts: ``scripts/run_p2_round2.sh`` passes it to ``report_metrics.py --config`` and
``report_capacity.py --config-hash``. ``--expect-commit`` stops the script if the patched copy is at
another commit (old copy: the hashes would be those of the first round).

It runs in **bench-core** and reads only the configuration::

    python scripts/posthoc_config_hashes.py [--methods mcss multimark] [--only default|grid]
        [--expect-commit SHA] [Hydra overrides ...]

Attributes:
    METHODS: Post-hoc methods whose hashes are printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

METHODS = ("mcss", "multimark")


def rows(cfg: object, method: str) -> list[tuple[str, str, str]]:
    """Returns (method, hash, label) of the default and of the grid points, without repeated hashes.

    Args:
        cfg: Configuration of the experiment (``stage=watermark``).
        method: Name of the post-hoc method (``mcss`` or ``multimark``).
    """
    from bench.hpo.grid import grid_path, load_grid
    from bench.pipeline.stages.watermark import make_adapter

    adapter = make_adapter(cfg, method)  # type: ignore[arg-type]
    out = [(method, adapter.config_hash(adapter.default_hparams()), "default")]
    if grid_path(method).is_file():
        for point in load_grid(method).points:
            h = adapter.config_hash(point.hparams)
            if all(h != seen for _, seen, _ in out):
                label = json.dumps(point.hparams, sort_keys=True, separators=(",", ":"))
                out.append((method, h, f"grid:{label}"))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Prints the hashes; returns 0, or 1 on a configuration error or a wrong commit.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--only", choices=("default", "grid"), help="print only these hashes")
    p.add_argument("--expect-commit", help="stop if the patched copy is at another commit")
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)

    from bench.config.builder import load_experiment
    from bench.domain.errors import BenchError
    from bench.pipeline.stages.watermark import make_adapter

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    try:
        cfg = load_experiment([*paths, "stage=watermark", *args.overrides])
        for method in args.methods:
            commit = make_adapter(cfg, method).source_commit()
            if args.expect_commit and commit != args.expect_commit:
                print(
                    f"[ERROR] {method}: patched copy at {commit}, expected {args.expect_commit}: "
                    "run git submodule update and bash scripts/apply_patches.sh multimark",
                    file=sys.stderr,
                )
                return 1
        found = [r for m in args.methods for r in rows(cfg, m)]
    except BenchError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    for method, h, label in found:
        if args.only is None:
            print(f"{method} {h} {label}")
        elif (label == "default") == (args.only == "default"):
            print(h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
