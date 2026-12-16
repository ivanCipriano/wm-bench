"""Constant strings of the statuses exchanged with the workers (SPEC §5.1).

They are string constants and not ``Enum`` members, for the widest portability in JSON.
"""

from __future__ import annotations

from typing import ClassVar


class EmbedStatus:
    """Outcome of the watermark embedding for a sample.

    Attributes:
        OK: Watermark embedded as expected.
        PARTIAL: Watermark embedded only in part (for example MCGMark: fewer than 24 bits).
        FAILED: Embedding impossible or failed with an error; it counts as not detected (I2).
        NOT_APPLICABLE: Language not supported (for example ACW on Java).
        ALL: Every status.
    """

    OK = "OK"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    NOT_APPLICABLE = "NOT_APPLICABLE"

    ALL: ClassVar[frozenset[str]] = frozenset({OK, PARTIAL, FAILED, NOT_APPLICABLE})


class DetectStatus:
    """Outcome of the detection for a sample.

    Attributes:
        OK: Detection completed.
        FAILED: Error of the detector; the sample gets the minimum score.
        NOT_APPLICABLE: Language not supported.
        ALL: Every status.
    """

    OK = "OK"
    FAILED = "FAILED"
    NOT_APPLICABLE = "NOT_APPLICABLE"

    ALL: ClassVar[frozenset[str]] = frozenset({OK, FAILED, NOT_APPLICABLE})


class WorkerOp:
    """Operations requested from a worker.

    Attributes:
        EMBED: Embedding, from a prompt (generation-time methods) or from code (ACW).
        DETECT: Detection.
        ALL: Every operation.
    """

    EMBED = "embed"
    DETECT = "detect"

    ALL: ClassVar[frozenset[str]] = frozenset({EMBED, DETECT})
