"""Dataset loaders; importing this package fills ``bench.registry.LOADERS``.

The imports are explicit (no discovery from the file system, SPEC §7.1).
"""

from bench.data.loaders import (
    classeval,
    codenet,
    codesearchnet,
    humanevalpack,
    humanevalplus,
    mbpp_original,
    mbppplus,
    thestack_cpp,
)

__all__ = [
    "classeval",
    "codenet",
    "codesearchnet",
    "humanevalpack",
    "humanevalplus",
    "mbpp_original",
    "mbppplus",
    "thestack_cpp",
]
