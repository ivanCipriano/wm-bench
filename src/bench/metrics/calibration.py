"""Detection thresholds calibrated on negative scores (SPEC §13.2, invariant I3).

The threshold of a configuration is chosen on the scores of the negatives only, so that the
false positive rate on them does not exceed a target; the detection decision then compares a
score with that threshold.

Attributes:
    MIN_SCORE: Score given to a negative whose detection FAILED (minus infinity), so that it can
        never be a false positive.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

MIN_SCORE = -math.inf


@dataclass(frozen=True)
class Calibration:
    """Result of a threshold calibration.

    Attributes:
        threshold: Chosen threshold; a score is positive when it is greater than or equal to it.
        achieved_fpr: Fraction of the negatives whose score reaches the threshold.
        n_negatives: Number of negative scores used.
        underpowered: ``True`` when ``n_negatives`` is below the minimum required by the
            calibrator.
    """

    threshold: float
    achieved_fpr: float
    n_negatives: int
    underpowered: bool


class ThresholdCalibrator:
    """Calibrates a threshold that keeps the false positive rate of the negatives within a target.

    The candidates are the distinct negative scores plus ``+inf``; the threshold is the smallest
    candidate ``tau`` with ``mean(neg >= tau) <= target_fpr``. There is no randomization: with
    discrete scores the achieved rate can be much lower than the target, and it is reported as is.

    Attributes:
        target_fpr: Target false positive rate.
        min_negatives: Number of negatives below which a calibration is marked underpowered.
    """

    def __init__(self, target_fpr: float = 0.01, min_negatives: int = 1000) -> None:
        """Initializes the calibrator.

        Args:
            target_fpr: Target false positive rate, strictly between 0 and 1 (protocol: 0.01).
            min_negatives: Number of negatives below which a calibration is marked underpowered.

        Raises:
            ValueError: If ``target_fpr`` is not strictly between 0 and 1.
        """
        if not 0.0 < target_fpr < 1.0:
            raise ValueError("target_fpr must be in (0, 1)")
        self.target_fpr = target_fpr
        self.min_negatives = min_negatives

    def fit(self, neg_scores: Sequence[float]) -> Calibration:
        """Calibrates the threshold on the scores of the negatives.

        Candidates are tried in increasing order and the first one that meets the target is
        returned.

        Args:
            neg_scores: Scores of the negatives, with ``MIN_SCORE`` for FAILED detections.

        Returns:
            The chosen threshold with its achieved false positive rate and sample size.

        Raises:
            ValueError: If there are no scores, or if a score is NaN.
            AssertionError: If no candidate meets the target; it cannot happen, because ``+inf``
                always does.
        """
        neg = np.asarray(neg_scores, dtype=float)
        if neg.size == 0:
            raise ValueError("no negatives to calibrate on")
        if np.isnan(neg).any():
            raise ValueError("negative scores contain NaN: use MIN_SCORE for FAILED detections")
        candidates = np.append(np.unique(neg), math.inf)
        for tau in candidates:
            fpr = float(np.mean(neg >= tau))
            if fpr <= self.target_fpr:
                return Calibration(
                    threshold=float(tau),
                    achieved_fpr=fpr,
                    n_negatives=int(neg.size),
                    underpowered=bool(neg.size < self.min_negatives),
                )
        raise AssertionError("unreachable: +inf always satisfies the constraint")


def detected(score: float | None, status: str, embed_status: str | None, threshold: float) -> bool:
    """Decides whether a sample is detected as watermarked (SPEC §13.2).

    Args:
        score: Detection score, or ``None`` when there is none.
        status: Status of the detection; only ``"OK"`` can give a positive.
        embed_status: Status of the watermark embedding, or ``None``; ``"FAILED"`` gives a
            negative.
        threshold: Calibrated threshold.

    Returns:
        ``True`` if the detection succeeded, the embedding did not fail and ``score`` is greater
        than or equal to ``threshold``.
    """
    if status != "OK" or score is None or embed_status == "FAILED":
        return False
    return bool(score >= threshold)
