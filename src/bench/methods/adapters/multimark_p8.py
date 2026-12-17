"""Adapters of the P8 methods (ADR-020): MultiMark with m-bit messages, one method per length.

P8 and P6 are phases of ``PIPELINE_metodo.md``, the specification of the MultiMark library.

Experiment on the length of the message (decisions of the user of 10 December 2026). Pairs
(message bits m, parity bits p) and matrix of the compact code:

==========================  ====  ==================  ===========  ====
method                      m     ``parity_bits``     matrix       B
==========================  ====  ==================  ===========  ====
``multimark_m4``            4     2                   ``maxdist``  6
``multimark_m8``            8     4                   ``maxdist``  12
``multimark_m12``           12    6                   ``dmin4``    18
``multimark_m16``           16    omitted (4t = 8)    ``dmin4``    24
``multimark_m20``           20    omitted (4t = 8)    ``dmin4``    28
``multimark_m24``           24    omitted (4t = 8)    ``dmin4``    32
==========================  ====  ==================  ===========  ====

One method per length because metrics, reports and negatives read the length of the message from
the method (``Detector.message_bits``, ``Detector.message_for`` without the configuration): this
way ``metrics.py``, ``detect.py`` and ``report.py`` stay as they are.

What changes with respect to ``multimark`` (``MultimarkAdapter``, which is not touched):

- **library**: a separate copy ``build/patched/multimark_p8`` (submodule b2b6c18 plus
  ``patches/multimark_p8``, identical to 3ffc8ff), with ``Config.parity_bits`` and the matrix
  ``maxdist``; the P6 copy (``build/patched/multimark``) stays the frozen one;
- **seeds identical to P6**: key ``derive_seed(global_seed, "wm-key", "multimark", key_id)`` and
  expected message = last m digits of the 24-bit message of ``multimark``, that is
  ``derive_seed(global_seed, "multimark-msg", ...) % 2**m``; the shims have
  ``method = "multimark"``, so the decoys (``multimark-registry``) are also those of P6;
- **native hyperparameters**: those of ``multimark`` plus ``message_bits = m`` and, only if the
  method gives it, ``parity_bits``. With ``parity_bits`` omitted (m = 16, 20, 24) the library
  uses 4t = 8, the same code path as P6: at m = 24, B and D with names have the same native
  hyperparameters, hence the same ``config_hash`` as P6 (e52b040770df, 3fed1f1c1e24), in cells
  of another method;
- **fixed values**: ``code.matrix`` (the one of the table), ``t`` (2) and ``names.proposer``
  (static). ``maxdist`` is allowed only here: ``CHOICES`` of ``multimark.py`` stays the one of
  library b2b6c18.

Attributes:
    SEED_METHOD: Method name in the seeds of key, message and decoys: the P6 one.
    P8_MATRICES: Matrices of the P8 copy (``multimark.codec.ALL_MATRICES`` at 3ffc8ff).
    P8_LENGTHS: m → (``parity_bits``, ``code.matrix``); ``parity_bits`` ``None`` means 4t = 8
        (the P6 behaviour).
    P8_CONFIGS: Configurations of every length (keys of the grid
        ``configs/hpo/multimark_m*.yaml``, protocol names). B and D with names are those frozen
        in P6 (e52b040770df, 3fed1f1c1e24 at 24 bits); without names: V0, with
        ``names.bits_per_name`` back to 1 (2 needs V2) and, for D, only
        ``canonical.same_kind=binding_order`` (``names.single_letter`` and
        ``names.include_params`` do not matter with V0).
    P8_CAMPAIGN_LABELS: Labels of the campaign per method (22 configurations): at 24 bits, B and
        D with names are those of P6 (their results are reused); in the grid of
        ``multimark_m24`` they stay only for the 24-bit check (``scripts/p8_check_m24.py``), to
        be selected with ``hpo.points``.
    P8_CHECK_LABELS: Labels of the 24-bit check of ``multimark_m24``, equal to P6.
    P8_ADAPTERS: Method name → adapter class of the P8 methods.
"""

from __future__ import annotations

from typing import Any, ClassVar

from bench.config.schema import ModelSpec
from bench.domain.errors import ConfigError
from bench.domain.ids import derive_seed
from bench.methods.adapters.multimark import MultimarkAdapter, message_bits
from bench.methods.base import KEY_MODULUS
from bench.registry import METHODS

SEED_METHOD = "multimark"
P8_MATRICES = ("random", "dmin4", "maxdist")
P8_LENGTHS: dict[int, tuple[int | None, str]] = {
    4: (2, "maxdist"),
    8: (4, "maxdist"),
    12: (6, "dmin4"),
    16: (None, "dmin4"),
    20: (None, "dmin4"),
    24: (None, "dmin4"),
}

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
P8_CAMPAIGN_LABELS: dict[str, tuple[str, ...]] = {
    **{f"multimark_m{m}": tuple(P8_CONFIGS) for m in (4, 8, 12, 16, 20)},
    "multimark_m24": ("B_nonames", "D_nonames"),
}
P8_CHECK_LABELS: tuple[str, ...] = ("B_names", "D_names")


def _profile(matrix: str) -> dict[str, Any]:
    """Returns the profile of ``multimark`` with the matrix of the length."""
    return {**MultimarkAdapter.PROFILE, "code.matrix": matrix}


class MultimarkP8Adapter(MultimarkAdapter):
    """Base of the P8 methods: MultiMark with the method's ``message_bits`` and ``parity_bits``.

    Attributes:
        gpu_for_embed: ``False``: ``names.proposer`` is fixed to ``static``.
        message_bits: Length m of the message of the method, set by each subclass.
        PARITY_BITS: Parity bits (``Config.parity_bits``); ``None`` means 4t and is omitted from
            the native hyperparameters.
        FIXED: Keys that cannot change; ``code.matrix`` is checked apart
            (:meth:`_check_choices`), because ``maxdist`` is not in ``CHOICES``.
    """

    name: ClassVar[str] = ""
    gpu_for_embed: ClassVar[bool] = False
    message_bits: ClassVar[int | None] = None
    PARITY_BITS: ClassVar[int | None] = None
    FIXED: ClassVar[tuple[str, ...]] = ("t", "names.proposer")

    def to_native_hparams(self, hp: dict[str, Any]) -> dict[str, Any]:
        """Maps the protocol hyperparameters to the native ones of ``multimark``.

        ``message_bits`` is the one of the method, and ``parity_bits`` is added if the method
        gives it.

        Args:
            hp: Configuration of the method with the protocol names.

        Returns:
            The native hyperparameters.

        Raises:
            ConfigError: As in ``multimark``, or if ``message_bits`` is not a positive integer.
        """
        native = super().to_native_hparams(hp)
        if not isinstance(self.message_bits, int) or self.message_bits <= 0:
            raise ConfigError(f"{self.name}: message_bits must be a positive integer")
        native["message_bits"] = self.message_bits
        if self.PARITY_BITS is not None:
            native["parity_bits"] = self.PARITY_BITS
        return native

    def _check_choices(self, merged: dict[str, Any]) -> None:
        """Checks the values as ``multimark`` does, with ``code.matrix`` fixed to the method's.

        The matrix of the method may be ``maxdist``, which is not in ``CHOICES``; the other keys
        are checked by ``multimark`` with an allowed matrix in its place.

        Args:
            merged: Hyperparameters of the profile with those of the configuration.

        Raises:
            ConfigError: If the matrix is not a P8 matrix or not the one of the method, or as in
                ``multimark``.
        """
        matrix = merged["code.matrix"]
        if matrix not in P8_MATRICES:
            raise ConfigError(f"{self.name}: code.matrix must be one of {list(P8_MATRICES)}")
        if matrix != self.PROFILE["code.matrix"]:
            raise ConfigError(
                f"{self.name}: code.matrix is fixed to {self.PROFILE['code.matrix']!r}"
            )
        super()._check_choices({**merged, "code.matrix": "dmin4"})

    def key(self, key_id: str) -> int:
        """Returns the key of ``multimark`` (SPEC §9.6 with the P6 method name).

        Args:
            key_id: Watermark key (``k1``; ``k2`` for the re-marking T3.1).

        Returns:
            The numeric key.
        """
        return derive_seed(self.cfg.global_seed, "wm-key", SEED_METHOD, key_id) % KEY_MODULUS

    def message_for(
        self, model: ModelSpec, problem_key: str, language: str, index: int | None
    ) -> str | None:
        """Returns the last m digits of the 24-bit message of ``multimark`` (= value % 2**m).

        Args:
            model: Generator model of the code; for a negative, the model of the cell.
            problem_key: Key of the problem of the code.
            language: Language of the code (``python``, ``java``, ``cpp`` or ``javascript``).
            index: Index of the sample within its problem, or ``None`` for a negative.

        Returns:
            The message as a string of m bits.
        """
        assert isinstance(self.message_bits, int)
        full = message_bits(
            self.cfg.global_seed, SEED_METHOD, problem_key, language, model.model_id, index
        )
        return full[-self.message_bits :]


@METHODS.register("multimark_m4")
class MultimarkM4Adapter(MultimarkP8Adapter):
    """MultiMark with 4-bit messages (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m4"
    message_bits: ClassVar[int | None] = 4
    PARITY_BITS: ClassVar[int | None] = 2
    PROFILE: ClassVar[dict[str, Any]] = _profile("maxdist")


@METHODS.register("multimark_m8")
class MultimarkM8Adapter(MultimarkP8Adapter):
    """MultiMark with 8-bit messages (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m8"
    message_bits: ClassVar[int | None] = 8
    PARITY_BITS: ClassVar[int | None] = 4
    PROFILE: ClassVar[dict[str, Any]] = _profile("maxdist")


@METHODS.register("multimark_m12")
class MultimarkM12Adapter(MultimarkP8Adapter):
    """MultiMark with 12-bit messages (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m12"
    message_bits: ClassVar[int | None] = 12
    PARITY_BITS: ClassVar[int | None] = 6
    PROFILE: ClassVar[dict[str, Any]] = _profile("dmin4")


@METHODS.register("multimark_m16")
class MultimarkM16Adapter(MultimarkP8Adapter):
    """MultiMark with 16-bit messages (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m16"
    message_bits: ClassVar[int | None] = 16
    PARITY_BITS: ClassVar[int | None] = None
    PROFILE: ClassVar[dict[str, Any]] = _profile("dmin4")


@METHODS.register("multimark_m20")
class MultimarkM20Adapter(MultimarkP8Adapter):
    """MultiMark with 20-bit messages (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m20"
    message_bits: ClassVar[int | None] = 20
    PARITY_BITS: ClassVar[int | None] = None
    PROFILE: ClassVar[dict[str, Any]] = _profile("dmin4")


@METHODS.register("multimark_m24")
class MultimarkM24Adapter(MultimarkP8Adapter):
    """MultiMark with 24-bit messages (P8, ADR-020)."""

    name: ClassVar[str] = "multimark_m24"
    message_bits: ClassVar[int | None] = 24
    PARITY_BITS: ClassVar[int | None] = None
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
