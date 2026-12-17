"""Freeze of the P8 methods (``multimark_m4`` … ``multimark_m24``, ADR-020).

P8 is a phase of ``PIPELINE_metodo.md``, the specification of the MultiMark library.

Usage (with bench-core, login node, no job; a few seconds; after the L1+L2 calibration on dev, phase
2 of ``scripts/run_p8.sh``)::

    python scripts/p8_freeze.py [METHOD ...] > "$OUT/P8_freeze.txt"   # default: all six

For every method it runs the ``freeze`` stage (Python only, the two models of the configuration):
the P8 branch of :class:`bench.pipeline.stages.freeze.FreezeStage` checks the L1+L2 thresholds of
every configuration of the campaign (final, not ``underpowered``), the commit and the patches of the
copy ``build/patched/multimark_p8``, then writes ``freeze/<method>.json`` with one labelled cell per
configuration. A method already frozen is not touched (the existing record is printed): a new freeze
would be a deviation (ADR-013). It stops first if the repository has uncommitted changes (the record
carries the commit of the repository). It exits with 1 if a method is not frozen.

Attributes:
    ORDER: P8 methods sorted by message length (``m4`` first).
"""

from __future__ import annotations

import argparse
import sys

from bench.config.builder import load_experiment
from bench.domain.enums import P8_METHODS
from bench.domain.errors import BenchError
from bench.hpo.freeze import freeze_ref, load_freeze
from bench.pipeline.facade import BenchmarkFacade

ORDER = tuple(sorted(P8_METHODS, key=lambda m: int(m.rsplit("m", 1)[1])))


def freeze_one(method: str, base: list[str]) -> bool:
    """Freezes a method (or prints the record already there); ``False`` if it is not frozen.

    Args:
        method: P8 method to freeze (for example ``multimark_m8``).
        base: Base Hydra overrides (``paths=cluster``, or ``paths=local`` in the tests).
    """
    cfg = load_experiment([*base, "stage=freeze", f"methods=[{method}]", "languages=[python]"])
    facade = BenchmarkFacade(cfg)
    prov = facade.provenance.provenance
    if load_freeze(facade.store, method) is None and prov.repo_dirty:
        sys.stdout.write(f"##### {method}: NOT FROZEN\nthe repository has uncommitted changes "
                         f"{prov.repo_dirty_paths}: commit first\n")  # fmt: skip
        return False
    try:
        report = facade.run_stage("freeze")
    except BenchError as exc:
        sys.stdout.write(f"##### {method}: NOT FROZEN\n{exc}\n")
        return False
    record = load_freeze(facade.store, method)
    manifest = facade.store.read_manifest(freeze_ref(method))
    if record is None or manifest is None:
        sys.stdout.write(f"##### {method}: no freeze record after the stage\n")
        return False
    state = "frozen now" if report.ran else "already frozen (record unchanged)"
    mp = manifest.provenance
    sys.stdout.write(
        f"##### {method}: {state}\n"
        f"frozen_at   {record.frozen_at.isoformat()}\n"
        f"commit      {mp.repo_commit} (dirty: {mp.repo_dirty})\n"
        f"library     {record.library_commit}\n"
        f"levels      {record.levels}\n"
        f"grid_sha256 {record.grid_sha256} ({len(record.candidate_hashes)} configurations)\n"
        f"record      {freeze_ref(method).path} (sha256 {manifest.data_sha256})\n"
    )
    for c in record.cells:
        if c.not_applicable:
            sys.stdout.write(f"  {c.model_id:<22} {c.language:<10} NOT_APPLICABLE\n")
            continue
        sys.stdout.write(
            f"  {c.model_id:<22} {c.language:<10} {c.label:<10} {c.config_hash}  "
            f"threshold {c.threshold:.4f}  sha256 {str(c.threshold_sha256)[:16]}\n"
        )
    return True


def main(argv: list[str] | None = None) -> int:
    """Freezes the requested P8 methods; returns 0, or 1 if a method is not frozen.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("methods", nargs="*", help=f"default: all of {list(ORDER)}")
    parser.add_argument("--base", nargs="*", default=["paths=cluster"],
                        help="override di base (test: paths=local)")  # fmt: skip
    ns = parser.parse_args(argv)
    unknown = sorted(set(ns.methods) - set(ORDER))
    if unknown:
        parser.error(f"not P8 methods: {unknown} (known: {list(ORDER)})")
    methods = [m for m in ORDER if m in (ns.methods or ORDER)]
    ok = [freeze_one(m, list(ns.base)) for m in methods]
    sys.stdout.write(f"##### P8 freeze: {sum(ok)}/{len(ok)} methods frozen\n")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
