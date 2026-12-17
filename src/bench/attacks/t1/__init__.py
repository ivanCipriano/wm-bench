"""T1 attacks: semantics-preserving transformations.

Importing this package fills ``bench.registry.ATTACKS`` (explicit imports, SPEC §7.1).
"""

from bench.attacks.t1 import comments, local_edits, rename, snake_case, tooling

__all__ = ["comments", "local_edits", "rename", "snake_case", "tooling"]
