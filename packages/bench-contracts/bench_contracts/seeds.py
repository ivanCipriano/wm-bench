"""Deterministic derivation of seeds, identical for the orchestrator and the workers (SPEC §18)."""

from __future__ import annotations

import hashlib


def derive_seed(*parts: object) -> int:
    """Derives an integer seed in [0, 2**31 - 1) from the given parts.

    The parts are converted with ``str`` and joined by ``|``; the seed is the first 8 bytes of
    the SHA-256 (big endian) reduced modulo ``2**31 - 1``. The result depends neither on the
    Python version nor on ``PYTHONHASHSEED``.

    Args:
        *parts: Components of the seed, usually ``global_seed`` followed by labels and
            identifiers (for example ``20261001, "split", "humaneval/0"``).

    Returns:
        The derived seed.
    """
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**31 - 1)
