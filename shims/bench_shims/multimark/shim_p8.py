"""Shim of the methods of phase P8 (``multimark_m4`` … ``multimark_m24``, ADR-020).

Compatible with Python 3.9. P8 is a phase of ``PIPELINE_metodo.md``, the specification of the
MultiMark library; § numbers refer to it. The shim works like ``PosthocShim`` (same code, no
computation reimplemented), with two differences:

- the library is imported from the copy ``build/patched/multimark_p8`` (submodule b2b6c18 plus
  ``patches/multimark_p8``, identical to 3ffc8ff), which the adapter puts in the ``PYTHONPATH``
  (``configs/method/multimark_m*.yaml``, ``patched_dir``). The message length and the check bits
  arrive in the native hyperparameters (``message_bits``, ``parity_bits``) and go into
  ``multimark.config.Config`` like the others;
- the decoys of the registry (§3.10.1) use the P6 label, ``multimark-registry`` (``SEED_METHOD``),
  as key and message of the adapter: at 24 bits the scores ``score_nreg16`` and ``score_nreg1024``
  match those of ``multimark``. ``method`` stays the name of the P8 method (logs, ``--introspect``).

Attributes:
    SEED_METHOD: Method name in the decoys: that of P6
        (``src/bench/methods/adapters/multimark_p8.py``).
"""

from __future__ import annotations

from typing import Any

from bench_contracts import WorkerRequest

from bench_shims.multimark.shim_base import PosthocShim

SEED_METHOD = "multimark"


class P8Shim(PosthocShim):
    """Shim of a P8 method: ``PosthocShim`` with the decoys of ``multimark``."""

    def setup(self, request: WorkerRequest) -> None:
        """Prepares the library as ``PosthocShim`` and switches the detection to the P6 decoys."""
        super().setup(request)
        detect = self._detect

        def detect_p6_decoys(*args: Any, **kwargs: Any) -> Any:
            """Calls the detection of the library with the P6 method name for the decoys."""
            kwargs["method"] = SEED_METHOD
            return detect(*args, **kwargs)

        self._detect = detect_p6_decoys
