"""Entry point of the shim of ``multimark_m20`` (``python -m bench_shims.multimark_m20``).

Compatible with Python 3.9.
"""

from __future__ import annotations

from bench_shims._common.runner import main
from bench_shims.multimark.shim_p8 import P8Shim


class MultimarkM20Shim(P8Shim):
    """MultiMark with messages of 20 bits (P8).

    It uses the library in ``build/patched/multimark_p8`` and the decoys of ``multimark``.

    Attributes:
        method: Name of the P8 method, used in the logs and in ``--introspect``.
    """

    method = "multimark_m20"


if __name__ == "__main__":
    raise SystemExit(main(MultimarkM20Shim))
