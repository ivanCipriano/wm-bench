"""Punto d'ingresso dello shim di ``multimark_m24`` (``python -m bench_shims.multimark_m24``).
Compatibile con Python 3.9."""

from __future__ import annotations

from bench_shims._common.runner import main
from bench_shims.multimark.shim_p8 import P8Shim


class MultimarkM24Shim(P8Shim):
    """MultiMark con messaggi di 24 bit (P8): libreria build/patched/multimark_p8, esche di
    ``multimark``."""

    method = "multimark_m24"


if __name__ == "__main__":
    raise SystemExit(main(MultimarkM24Shim))
