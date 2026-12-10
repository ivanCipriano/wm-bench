"""Punto d'ingresso dello shim di ``multimark_m16`` (``python -m bench_shims.multimark_m16``).
Compatibile con Python 3.9."""

from __future__ import annotations

from bench_shims._common.runner import main
from bench_shims.multimark.shim_p8 import P8Shim


class MultimarkM16Shim(P8Shim):
    """MultiMark con messaggi di 16 bit (P8): libreria build/patched/multimark_p8, esche di
    ``multimark``."""

    method = "multimark_m16"


if __name__ == "__main__":
    raise SystemExit(main(MultimarkM16Shim))
