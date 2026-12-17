"""Concrete adapters; importing this package fills ``bench.registry.METHODS``.

Explicit imports (SPEC §7.1). STONE (Milestone 5); SWEET, MCGMark, PromptMark, ACW (Milestone 6);
``mcss`` and ``multimark`` (phase P2 of ``PIPELINE_metodo.md``, the specification of the MultiMark
library); the six methods of its phase P8, ``multimark_m4``…``multimark_m24`` (ADR-020).
"""

from bench.methods.adapters import (
    acw,
    mcgmark,
    mcss,
    multimark,
    multimark_p8,
    promptmark,
    stone,
    sweet,
)

__all__ = ["acw", "mcgmark", "mcss", "multimark", "multimark_p8", "promptmark", "stone", "sweet"]
