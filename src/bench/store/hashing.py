"""Hashing functions for files, bytes and configurations."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from bench.domain.ids import canonical_json

_CHUNK = 1 << 20


def sha256_bytes(data: bytes) -> str:
    """Returns the hexadecimal SHA-256 of a sequence of bytes.

    Args:
        data: Bytes to hash.

    Returns:
        The hash.
    """
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Returns the hexadecimal SHA-256 of the content of a file, read in blocks of 1 MiB.

    Args:
        path: File to hash.

    Returns:
        The hash.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(obj: Any) -> str:
    """Returns the SHA-256 of the canonical JSON of an object (e.g. the resolved configuration).

    Args:
        obj: Object to hash.

    Returns:
        The hash.
    """
    return sha256_bytes(canonical_json(obj).encode("utf-8"))
