"""Adapter dei metodi di P8 (ADR-020): MultiMark con messaggi di m bit, un metodo per lunghezza.

Esperimento sulla lunghezza del messaggio (decisioni dell'utente del 10 dicembre 2026). Coppie
(bit di messaggio m, bit di controllo p) e matrice del codice compatto:

==========================  ====  ==================  ===========  ====
metodo                      m     ``parity_bits``     matrice      B
==========================  ====  ==================  ===========  ====
``multimark_m4``            4     2                   ``maxdist``  6
``multimark_m8``            8     4                   ``maxdist``  12
``multimark_m12``           12    6                   ``dmin4``    18
``multimark_m16``           16    omesso (4t = 8)     ``dmin4``    24
``multimark_m20``           20    omesso (4t = 8)     ``dmin4``    28
``multimark_m24``           24    omesso (4t = 8)     ``dmin4``    32
==========================  ====  ==================  ===========  ====

Un metodo per lunghezza perché metriche, report e negativi leggono la lunghezza del messaggio dal
metodo (``Detector.message_bits``, ``Detector.message_for`` senza la configurazione): così
``metrics.py``, ``detect.py`` e ``report.py`` restano come sono.

Cosa cambia rispetto a ``multimark`` (``MultimarkAdapter``, che non si tocca):

- **libreria**: copia separata ``build/patched/multimark_p8`` (submodule b2b6c18 più
  ``patches/multimark_p8``, identica a 3ffc8ff), con ``Config.parity_bits`` e la matrice
  ``maxdist``; la copia di P6 (``build/patched/multimark``) resta quella congelata;
- **semi identici a P6**: chiave ``derive_seed(global_seed, "wm-key", "multimark", key_id)`` e
  messaggio atteso = ultime m cifre del messaggio di 24 bit di ``multimark``, cioè
  ``derive_seed(global_seed, "multimark-msg", ...) % 2**m``; gli shim hanno
  ``method = "multimark"``, quindi anche le esche (``multimark-registry``) sono quelle di P6;
- **iperparametri nativi**: quelli di ``multimark`` più ``message_bits = m`` e, solo se il metodo
  lo indica, ``parity_bits``. Con ``parity_bits`` omesso (m = 16, 20, 24) la libreria usa 4t = 8,
  lo stesso percorso di codice di P6: a m = 24 B e D con i nomi hanno gli stessi nativi, quindi lo
  stesso ``config_hash`` di P6 (e52b040770df, 3fed1f1c1e24), in celle di un altro metodo;
- **valori fissati**: ``code.matrix`` (quella della tabella), ``t`` (2) e ``names.proposer``
  (static). ``maxdist`` è ammessa solo qui: ``CHOICES`` di ``multimark.py`` resta quello della
  libreria b2b6c18.
"""

from __future__ import annotations

from typing import Any, ClassVar

from bench.config.schema import ModelSpec
from bench.domain.errors import ConfigError
from bench.domain.ids import derive_seed
from bench.methods.adapters.multimark import MultimarkAdapter, message_bits
from bench.methods.base import KEY_MODULUS
from bench.registry import METHODS

# Nome di metodo nei semi di chiave, messaggio ed esche: quello di P6.
SEED_METHOD = "multimark"
# Matrici della copia di P8 (``multimark.codec.ALL_MATRICES`` a 3ffc8ff).
P8_MATRICES = ("random", "dmin4", "maxdist")
# m -> (parity_bits, code.matrix); parity_bits None = 4t = 8 (comportamento di P6).
P8_LENGTHS: dict[int, tuple[int | None, str]] = {
    4: (2, "maxdist"),
    8: (4, "maxdist"),
    12: (6, "dmin4"),
    16: (None, "dmin4"),
    20: (None, "dmin4"),
    24: (None, "dmin4"),
}

# Configurazioni di ogni lunghezza (chiavi della griglia configs/hpo/multimark_m*.yaml, nomi del
# protocollo). B e D con i nomi sono quelle congelate in P6 (e52b040770df, 3fed1f1c1e24 a 24 bit);
# senza nomi: V0, con names.bits_per_name di nuovo a 1 (2 richiede V2) e, per D, solo
# canonical.same_kind=binding_order (names.single_letter e names.include_params non contano con V0).
P8_CONFIGS: dict[str, dict[str, Any]] = {
    "B_names": {"names.bits_per_name": 2},
    "B_nonames": {"names.variant": "V0"},
    "D_names": {
        "names.single_letter": "extend_except_loop",
        "canonical.same_kind": "binding_order",
        "names.bits_per_name": 2,
        "names.include_params": True,
    },
    "D_nonames": {"names.variant": "V0", "canonical.same_kind": "binding_order"},
}
# Etichette della campagna per metodo (22 configurazioni): a 24 bit B e D con i nomi sono quelli di
# P6 (si riusano i risultati); nella griglia di multimark_m24 restano solo per il controllo a 24 bit
# (scripts/p8_check_m24.py), da selezionare con hpo.points.
P8_CAMPAIGN_LABELS: dict[str, tuple[str, ...]] = {
    **{f"multimark_m{m}": tuple(P8_CONFIGS) for m in (4, 8, 12, 16, 20)},
    "multimark_m24": ("B_nonames", "D_nonames"),
}
P8_CHECK_LABELS: tuple[str, ...] = ("B_names", "D_names")  # multimark_m24, uguali a P6


def _profile(matrix: str) -> dict[str, Any]:
    """Profilo di ``multimark`` con la matrice della lunghezza."""
    return {**MultimarkAdapter.PROFILE, "code.matrix": matrix}


class MultimarkP8Adapter(MultimarkAdapter):
    """Base dei metodi di P8: MultiMark con ``message_bits`` e ``parity_bits`` del metodo."""

    name: ClassVar[str] = ""
    gpu_for_embed: ClassVar[bool] = False  # names.proposer fissato a static
    message_bits: ClassVar[int | None] = None
    # Bit di controllo (``Config.parity_bits``); None = 4t, omesso dagli iperparametri nativi.
    PARITY_BITS: ClassVar[int | None] = None
    # code.matrix si controlla a parte (_check_choices): maxdist non è in CHOICES.
    FIXED: ClassVar[tuple[str, ...]] = ("t", "names.proposer")

    # ------------------------------------------------------------------ iperparametri
    def to_native_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Nativi di ``multimark`` con ``message_bits`` del metodo e, se indicato,
        ``parity_bits``."""
        native = super().to_native_hparams(hp)
        if not isinstance(self.message_bits, int) or self.message_bits <= 0:
            raise ConfigError(f"{self.name}: message_bits must be a positive integer")
        native["message_bits"] = self.message_bits
        if self.PARITY_BITS is not None:
            native["parity_bits"] = self.PARITY_BITS
        return native

    def _check_choices(self, merged: dict[str, Any]) -> None:
        """``code.matrix`` fissata alla matrice del metodo (anche ``maxdist``, che non è in
        ``CHOICES``); il resto come ``multimark``, con una matrice ammessa al suo posto."""
        matrix = merged["code.matrix"]
        if matrix not in P8_MATRICES:
            raise ConfigError(f"{self.name}: code.matrix must be one of {list(P8_MATRICES)}")
        if matrix != self.PROFILE["code.matrix"]:
            raise ConfigError(
                f"{self.name}: code.matrix is fixed to {self.PROFILE['code.matrix']!r}"
            )
        super()._check_choices({**merged, "code.matrix": "dmin4"})

    # ------------------------------------------------------------------ semi
    def key(self, key_id: str) -> int:
        """Chiave di ``multimark`` (SPEC §9.6 con il nome di metodo di P6)."""
        return derive_seed(self.cfg.global_seed, "wm-key", SEED_METHOD, key_id) % KEY_MODULUS

    def message_for(
        self, model: ModelSpec, problem_key: str, language: str, index: int | None
    ) -> str | None:
        """Ultime m cifre del messaggio di 24 bit di ``multimark`` (= valore % 2**m)."""
        assert isinstance(self.message_bits, int)
        full = message_bits(
            self.cfg.global_seed, SEED_METHOD, problem_key, language, model.model_id, index
        )
        return full[-self.message_bits :]


@METHODS.register("multimark_m4")
class MultimarkM4Adapter(MultimarkP8Adapter):
    """MultiMark con messaggi di 4 bit (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m4"
    message_bits: ClassVar[int | None] = 4
    PARITY_BITS: ClassVar[int | None] = 2
    PROFILE: ClassVar[dict[str, Any]] = _profile("maxdist")


@METHODS.register("multimark_m8")
class MultimarkM8Adapter(MultimarkP8Adapter):
    """MultiMark con messaggi di 8 bit (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m8"
    message_bits: ClassVar[int | None] = 8
    PARITY_BITS: ClassVar[int | None] = 4
    PROFILE: ClassVar[dict[str, Any]] = _profile("maxdist")


@METHODS.register("multimark_m12")
class MultimarkM12Adapter(MultimarkP8Adapter):
    """MultiMark con messaggi di 12 bit (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m12"
    message_bits: ClassVar[int | None] = 12
    PARITY_BITS: ClassVar[int | None] = 6
    PROFILE: ClassVar[dict[str, Any]] = _profile("dmin4")


@METHODS.register("multimark_m16")
class MultimarkM16Adapter(MultimarkP8Adapter):
    """MultiMark con messaggi di 16 bit (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m16"
    message_bits: ClassVar[int | None] = 16
    PARITY_BITS: ClassVar[int | None] = None  # 4t = 8, come P6
    PROFILE: ClassVar[dict[str, Any]] = _profile("dmin4")


@METHODS.register("multimark_m20")
class MultimarkM20Adapter(MultimarkP8Adapter):
    """MultiMark con messaggi di 20 bit (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m20"
    message_bits: ClassVar[int | None] = 20
    PARITY_BITS: ClassVar[int | None] = None  # 4t = 8, come P6
    PROFILE: ClassVar[dict[str, Any]] = _profile("dmin4")


@METHODS.register("multimark_m24")
class MultimarkM24Adapter(MultimarkP8Adapter):
    """MultiMark con messaggi di 24 bit (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m24"
    message_bits: ClassVar[int | None] = 24
    PARITY_BITS: ClassVar[int | None] = None  # 4t = 8, come P6
    PROFILE: ClassVar[dict[str, Any]] = _profile("dmin4")


P8_ADAPTERS: dict[str, type[MultimarkP8Adapter]] = {
    cls.name: cls
    for cls in (
        MultimarkM4Adapter,
        MultimarkM8Adapter,
        MultimarkM12Adapter,
        MultimarkM16Adapter,
        MultimarkM20Adapter,
        MultimarkM24Adapter,
    )
}
