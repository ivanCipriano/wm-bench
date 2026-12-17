"""Entry point of the shim of ``mcss`` (``python -m bench_shims.mcss``).

Compatible with Python 3.9.
"""

from __future__ import annotations

from bench_shims._common.runner import main
from bench_shims.multimark.shim_base import PosthocShim


class McssShim(PosthocShim):
    """Reimplementation of MCSS with the multimark library.

    The mcss profile is in the hyperparameters of the adapter (§3.11 and §4 of
    ``PIPELINE_metodo.md``, the specification of the MultiMark library). ``method = "mcss"`` gives
    the decoys ``mcss-registry`` and the ``native_decision`` of point 5 of §4.2.

    Attributes:
        method: Name of the method, used for the profile and the decoy label.
    """

    method = "mcss"


if __name__ == "__main__":
    raise SystemExit(main(McssShim))
