"""Contracts shared by the wm-bench orchestrator and the workers of the methods (SPEC §5.1).

Constraints: standard library only, Python >= 3.9, no ``match`` and no ``X | Y`` in types
evaluated at runtime. The same code runs in all 6 environments.

Attributes:
    __version__: Version of the package.
"""

from __future__ import annotations

from bench_contracts.enums import DetectStatus, EmbedStatus, WorkerOp
from bench_contracts.jsonl import append_jsonl, iter_jsonl, read_done_ids, write_jsonl
from bench_contracts.schema import (
    SCHEMA_VERSION,
    ContractError,
    WorkerItem,
    WorkerRequest,
    WorkerResult,
)
from bench_contracts.seeds import derive_seed

__version__ = "1.0.0"

__all__ = [
    "SCHEMA_VERSION",
    "ContractError",
    "DetectStatus",
    "EmbedStatus",
    "WorkerItem",
    "WorkerOp",
    "WorkerRequest",
    "WorkerResult",
    "append_jsonl",
    "derive_seed",
    "iter_jsonl",
    "read_done_ids",
    "write_jsonl",
]
