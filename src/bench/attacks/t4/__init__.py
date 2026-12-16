"""T4 attacks: minification (T4.1) and bundling (T4.2).

Importing this package fills ``bench.registry.ATTACKS`` (explicit imports, SPEC §7.1).
"""

from bench.attacks.t4 import minify

__all__ = ["minify"]
