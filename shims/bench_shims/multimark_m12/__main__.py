"""Punto d'ingresso dello shim di ``multimark_m12`` (``python -m bench_shims.multimark_m12``).
Compatibile con Python 3.9."""

from __future__ import annotations

from bench_shims._common.runner import main
from bench_shims.multimark.shim_p8 import P8Shim


class MultimarkM12Shim(P8Shim):
    """MultiMark con messaggi di 12 bit (P8): libreria build/patched/multimark_p8, esche di
    ``multimark``."""

    method = "multimark_m12"


if __name__ == "__main__":
    raise SystemExit(main(MultimarkM12Shim))
