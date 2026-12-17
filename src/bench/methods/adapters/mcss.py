"""Adapter of ``mcss``: Multi-Channel Spread-Spectrum reimplemented as a ``multimark`` profile.

MCSS is by Choi, Gao and Duan (2026; arXiv 2607.06009v1); the reimplementation follows §4 of
``PIPELINE_metodo.md``, the specification of the MultiMark library (``third_party/multimark``),
and the audit ``docs/audit/mcss.md``. § numbers without a document refer to
``PIPELINE_metodo.md``.

Same base as ``multimark`` (``PosthocMultibitAdapter``): post-hoc, 24 bits, Python only, same
score for the calibration at 1% (§4.2 point 5: MCSS has no continuous score). The profile is the
one of §3.11, column ``mcss``; the deviations from the paper are in §4.2 and in the audit. Grid of
``t``: 2 only (decision E of §7).

MD numbers are the deviations from the MCSS paper listed in ``docs/audit/mcss.md``.
"""

from __future__ import annotations

from typing import Any, ClassVar

from bench.methods.adapters.multimark import PosthocMultibitAdapter
from bench.registry import METHODS


@METHODS.register("mcss")
class McssAdapter(PosthocMultibitAdapter):
    """MCSS: positional linking, no mask, canonical forms of the paper, V1 names (4 styles).

    Attributes:
        name: ``mcss``, the name of the method in the registry and in the configurations.
        PROFILE: Fixed parameters of the profile. Notes on some of them:

            - ``names.proposer``: not used by V1 (styles); fixed (MD31);
            - ``names.include_params``: §4.2 point 8;
            - ``names.module_level``: §3.6.1, always true for mcss;
            - ``code.matrix``: MD18, fidelity to the paper, "random by construction";
            - ``names.single_letter``: §4.2 point 9, outcome of PIPELINE_metodo.md v1.2.7 (MD19);
            - ``names.bits_per_name``: one name, one style (PIPELINE_metodo.md v1.3.2, MD27);
            - ``canonical.same_kind``: forms of the paper (PIPELINE_metodo.md v1.3.2, MD28);
            - ``canonical.natural_forms`` and ``names.suffix_by_type``: multimark only
              (PIPELINE_metodo.md v1.3.9, MD29 and MD30); fixed.

        FIXED: Parameters that cannot be changed. MD29 and MD30 are multimark options, never
            active with the mcss profile (the library refuses them with ``canonical=paper``; the
            adapter refuses them even if ``canonical`` changed). MD31: the neural proposer is
            for multimark only (V1 uses no candidates), so it stays ``static``.
    """

    name: ClassVar[str] = "mcss"
    PROFILE: ClassVar[dict[str, Any]] = {
        "t": 2,
        "linking": "positional",
        "mask": "off",
        "canonical": "paper",
        "names.variant": "V1",
        "names.proposer": "static",
        "names.include_params": True,
        "channels": "mcss8",
        "names.module_level": True,
        "code.matrix": "random",
        "names.single_letter": "extend_except_loop",
        "names.bits_per_name": 1,
        "canonical.same_kind": "off",
        "canonical.natural_forms": "off",
        "names.suffix_by_type": "off",
        "voting": "simple",
        "channel_weights": None,
    }
    FIXED: ClassVar[tuple[str, ...]] = (
        "canonical.natural_forms",
        "names.suffix_by_type",
        "names.proposer",
    )
