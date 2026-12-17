"""Entry point of the shim of ``multimark`` (``python -m bench_shims.multimark``).

Compatible with Python 3.9.
"""

from __future__ import annotations

from bench_shims._common.runner import main
from bench_shims.multimark.shim_base import PosthocShim


class MultimarkShim(PosthocShim):
    """MultiMark, with the configuration in the hyperparameters of the adapter.

    The configuration fields are those of §3.11 of ``PIPELINE_metodo.md``, the specification of the
    library.

    Attributes:
        method: Name of the method, used for the profile and the decoy label.
    """

    method = "multimark"


if __name__ == "__main__":
    raise SystemExit(main(MultimarkShim))
