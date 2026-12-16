"""Congelamento dei metodi di P8 (``multimark_m4`` … ``multimark_m24``, ADR-020).

Uso (con bench-core, nodo di login, nessun job; pochi secondi; dopo la calibrazione L1+L2 su
sviluppo, fase 2 di ``scripts/run_p8.sh``)::

    python scripts/p8_freeze.py [METODO ...] > "$OUT/P8_freeze.txt"   # default: tutti e sei

Per ogni metodo lancia la fase ``freeze`` (solo Python, i due modelli della configurazione): il
ramo di P8 di :class:`bench.pipeline.stages.freeze.FreezeStage` controlla le soglie L1+L2 di ogni
configurazione della campagna (definitive, non ``underpowered``), il commit e le patch della copia
``build/patched/multimark_p8``, poi scrive ``freeze/<metodo>.json`` con una cella con etichetta
per configurazione. Un metodo già congelato non si tocca (si stampa il record esistente): un nuovo
congelamento sarebbe una deviazione (ADR-013). Si ferma prima se il repository ha modifiche non
committate (il record porta il commit del repository). Esce con 1 se un metodo non si congela.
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
    """Congela un metodo (o stampa il record che c'è già); ``False`` se non si congela."""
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
