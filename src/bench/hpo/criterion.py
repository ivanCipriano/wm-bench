"""Selection criterion of the HPO (SPEC §14.4): maximum TPR with a constraint on ΔPass@1."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from bench.domain.errors import ConfigError


@dataclass(frozen=True)
class Candidate:
    """A configuration evaluated on the development split (SPEC §14.3).

    Attributes:
        config_hash: Configuration hash.
        hparams: Hyperparameters.
        n_positives: Number of watermarked samples.
        n_detected: Number of detected watermarked samples.
        tpr_dev: TPR on dev.
        pass1_dev: Pass@1 of the watermarked samples on dev.
        pass1_baseline_dev: Pass@1 of the baseline on dev.
        pass1_drop_pp: (Pass@1 of the baseline − Pass@1 of the watermarked samples) × 100;
            positive means a loss.
    """

    config_hash: str
    hparams: dict[str, Any]
    n_positives: int
    n_detected: int
    tpr_dev: float
    pass1_dev: float
    pass1_baseline_dev: float
    pass1_drop_pp: float


@dataclass(frozen=True)
class Selection:
    """Selected configuration, with the outcome of the constraint.

    Attributes:
        candidate: Selected candidate.
        constraint_satisfied: Whether the candidate meets the constraint on ΔPass@1.
        n_admissible: Number of admissible candidates.
    """

    candidate: Candidate
    constraint_satisfied: bool
    n_admissible: int


class ConstrainedTprCriterion:
    """Selects the candidate with the highest TPR among the admissible ones.

    Admissible means ``pass1_drop_pp ≤ max``.

    - If there are admissible candidates: maximum ``tpr_dev``; with equal TPR, minimum
      ``pass1_drop_pp``; with further ties, the lexicographically smallest ``config_hash``
      (deterministic).
    - Otherwise: minimum ``pass1_drop_pp`` (ties: smallest ``config_hash``) and
      ``constraint_satisfied = False``: the case must be flagged in the report.

    Attributes:
        max_pass1_drop_pp: Maximum loss of Pass@1, in percentage points.
    """

    def __init__(self, max_pass1_drop_pp: float) -> None:
        """Initializes the criterion.

        Args:
            max_pass1_drop_pp: Maximum loss of Pass@1, in percentage points (``hpo``,
                provisional).

        Raises:
            ConfigError: If ``max_pass1_drop_pp`` is negative.
        """
        if max_pass1_drop_pp < 0:
            raise ConfigError("max_pass1_drop_pp must be >= 0")
        self.max_pass1_drop_pp = max_pass1_drop_pp

    def admissible(self, candidate: Candidate) -> bool:
        """Tells whether a candidate meets the constraint on ΔPass@1.

        Args:
            candidate: Candidate configuration.

        Returns:
            ``True`` if ``pass1_drop_pp`` is at most ``max_pass1_drop_pp``.
        """
        return candidate.pass1_drop_pp <= self.max_pass1_drop_pp

    def select(self, candidates: list[Candidate]) -> Selection:
        """Selects a configuration among the candidates.

        Args:
            candidates: Evaluated candidates.

        Returns:
            The selected candidate, whether it meets the constraint and the number of admissible
            candidates.

        Raises:
            ConfigError: If there are no candidates, or if a TPR or ΔPass@1 is NaN.
        """
        if not candidates:
            raise ConfigError("no HPO candidates")
        bad = [
            c.config_hash
            for c in candidates
            if math.isnan(c.tpr_dev) or math.isnan(c.pass1_drop_pp)
        ]
        if bad:
            raise ConfigError(f"HPO candidates with missing TPR or Pass@1: {bad}")
        ok = [c for c in candidates if self.admissible(c)]
        if ok:
            best = min(ok, key=lambda c: (-c.tpr_dev, c.pass1_drop_pp, c.config_hash))
            return Selection(best, True, len(ok))
        best = min(candidates, key=lambda c: (c.pass1_drop_pp, c.config_hash))
        return Selection(best, False, 0)
