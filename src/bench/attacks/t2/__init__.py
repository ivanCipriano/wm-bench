"""T2 attacks: refactoring, truncation, LLM rewriting and translation, dilution.

Rule-based refactoring (T2.1), truncation (T2.4, T2.4k in k functions), LLM-based attacks (T2.2
rewrite, T2.3 round-trip translation) and dilution (T2.5). Importing this package fills
``bench.registry.ATTACKS`` (explicit imports, SPEC §7.1).
"""

from bench.attacks.t2 import dilution, llm_rewrite, refactor, roundtrip, truncate, truncate_k

__all__ = ["dilution", "llm_rewrite", "refactor", "roundtrip", "truncate", "truncate_k"]
