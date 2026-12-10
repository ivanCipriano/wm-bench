"""Shim dei metodi di P8 (``multimark_m4`` … ``multimark_m24``, ADR-020). Compatibile con
Python 3.9.

Come ``PosthocShim`` (stesso codice, nessun calcolo reimplementato), con due differenze:

- la libreria si importa dalla copia ``build/patched/multimark_p8`` (submodule b2b6c18 più
  ``patches/multimark_p8``, identica a 3ffc8ff), che l'adapter mette nel ``PYTHONPATH``
  (``configs/method/multimark_m*.yaml``, ``patched_dir``). La lunghezza del messaggio e i bit di
  controllo arrivano negli iperparametri nativi (``message_bits``, ``parity_bits``) e vanno in
  ``multimark.config.Config`` come gli altri;
- le esche del registro (§3.10.1) usano l'etichetta di P6, ``multimark-registry``
  (``SEED_METHOD``), come chiave e messaggio dell'adapter: a 24 bit i punteggi ``score_nreg16`` e
  ``score_nreg1024`` coincidono con quelli di ``multimark``. ``method`` resta il nome del metodo
  di P8 (log, ``--introspect``).
"""

from __future__ import annotations

from typing import Any

from bench_contracts import WorkerRequest

from bench_shims.multimark.shim_base import PosthocShim

# Nome di metodo nelle esche: quello di P6 (src/bench/methods/adapters/multimark_p8.py).
SEED_METHOD = "multimark"


class P8Shim(PosthocShim):
    """Shim di un metodo di P8: ``PosthocShim`` con le esche di ``multimark``."""

    def setup(self, request: WorkerRequest) -> None:
        super().setup(request)
        detect = self._detect

        def detect_p6_decoys(*args: Any, **kwargs: Any) -> Any:
            kwargs["method"] = SEED_METHOD
            return detect(*args, **kwargs)

        self._detect = detect_p6_decoys
