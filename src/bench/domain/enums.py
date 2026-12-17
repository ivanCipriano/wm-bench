"""Enumerations of the domain (SPEC §5.2) and the sets of known methods.

Attributes:
    BENCHMARK_METHODS: The five methods of the benchmark (SPEC §1; D10, a row of
        ``docs/deviations.md``), the default ``methods`` list.
    THESIS_METHODS: Post-hoc methods of the thesis, added in phase P2 of ``PIPELINE_metodo.md``
        (the specification of the MultiMark library, ``third_party/multimark``). They are in
        ``methods_catalog`` but not in the default ``methods``, so the runs of the five methods
        do not change.
    P8_METHODS: Methods of phase P8 of the same specification (ADR-020): MultiMark with messages
        of 4 to 24 bits, one method per length, using the same library in a separate copy
        (``build/patched/multimark_p8``). They are in the catalog but never among the default
        methods.
    KNOWN_METHODS: Union of the three sets above: the names accepted in ``methods``.
    LOCKED_GLOBAL_SEED: Global seed fixed by the user on 1 October 2026 (cluster_info §10); it
        cannot be changed.
"""

from __future__ import annotations

from enum import StrEnum


class Language(StrEnum):
    """Programming languages evaluated."""

    PYTHON = "python"
    JAVA = "java"
    CPP = "cpp"
    JAVASCRIPT = "javascript"


class Level(StrEnum):
    """Difficulty levels of the protocol."""

    L1 = "L1"
    L2 = "L2"
    L3 = "L3"
    L4 = "L4"


class Split(StrEnum):
    """Development or test split (I4)."""

    DEV = "dev"
    TEST = "test"


class Source(StrEnum):
    """Origin of a code sample."""

    HUMAN = "human"
    LLM_BASELINE = "llm_baseline"
    LLM_WATERMARKED = "llm_watermarked"
    ATTACKED = "attacked"


class MethodFamily(StrEnum):
    """Family of a watermarking method."""

    LOGIT = "logit"
    PROMPT = "prompt"
    POST_HOC = "post_hoc"


class ExecStatus(StrEnum):
    """Outcome of running the tests on a sample."""

    PASSED = "PASSED"
    FAILED = "FAILED"
    SYNTAX_ERROR = "SYNTAX_ERROR"
    COMPILE_ERROR = "COMPILE_ERROR"
    RUNTIME_ERROR = "RUNTIME_ERROR"
    TIMEOUT = "TIMEOUT"
    NO_TESTS = "NO_TESTS"
    EXTRACTION_FAILED = "EXTRACTION_FAILED"
    SANDBOX_ERROR = "SANDBOX_ERROR"


class AttackStatus(StrEnum):
    """Outcome of applying an attack to a sample."""

    APPLIED = "APPLIED"
    UNCHANGED = "UNCHANGED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    TOOL_ERROR = "TOOL_ERROR"


BENCHMARK_METHODS: frozenset[str] = frozenset({"sweet", "acw", "stone", "promptmark", "mcgmark"})
THESIS_METHODS: frozenset[str] = frozenset({"mcss", "multimark"})
P8_METHODS: frozenset[str] = frozenset(
    {"multimark_m4", "multimark_m8", "multimark_m12", "multimark_m16", "multimark_m20",
     "multimark_m24"}
)  # fmt: skip
KNOWN_METHODS: frozenset[str] = BENCHMARK_METHODS | THESIS_METHODS | P8_METHODS

LOCKED_GLOBAL_SEED = 20261001
