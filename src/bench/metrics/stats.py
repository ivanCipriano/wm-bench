"""Statistics of the detectability metrics (SPEC §13.3, §13.6).

Attributes:
    FloatArray: Type of the NumPy arrays of scores (``float64``).
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.stats import beta, norm
from sklearn.metrics import roc_auc_score

FloatArray = npt.NDArray[np.float64]


def wilson(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Computes the Wilson interval of a proportion.

    Args:
        successes: Number of successes.
        n: Number of trials.
        alpha: One minus the confidence level.

    Returns:
        The interval ``(low, high)``, clipped to ``[0, 1]``; ``(nan, nan)`` when ``n`` is 0.
    """
    if n == 0:
        return (math.nan, math.nan)
    z = float(norm.ppf(1 - alpha / 2))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def clopper_pearson(successes: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Computes the exact Clopper-Pearson interval of a proportion (used for the FPR).

    Args:
        successes: Number of successes.
        n: Number of trials.
        alpha: One minus the confidence level.

    Returns:
        The interval ``(low, high)``; ``(nan, nan)`` when ``n`` is 0.
    """
    if n == 0:
        return (math.nan, math.nan)
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, n - successes + 1))
    high = 1.0 if successes == n else float(beta.ppf(1 - alpha / 2, successes + 1, n - successes))
    return (low, high)


def finite_scores(pos: FloatArray, neg: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Replaces infinite scores with finite ones, keeping their order, for the AUROC.

    ``-inf`` (failed detection or embedding) becomes one less than the smallest finite score,
    ``+inf`` (for example p = 0) one more than the largest. The order, the only thing that
    matters for the AUROC, is kept.

    Args:
        pos: Scores of the positives.
        neg: Scores of the negatives.

    Returns:
        The positive and negative scores without infinities.
    """
    both = np.concatenate([pos, neg])
    finite = both[np.isfinite(both)]
    floor = (finite.min() - 1.0) if finite.size else 0.0
    ceil = (finite.max() + 1.0) if finite.size else 1.0

    def clip(x: FloatArray) -> FloatArray:
        """Replaces the infinities of an array with the floor and the ceiling."""
        return np.where(x == -np.inf, floor, np.where(x == np.inf, ceil, x))

    return clip(pos), clip(neg)


def auroc(pos: FloatArray, neg: FloatArray) -> float:
    """Computes the AUROC of the positives against the negatives.

    Uses ``sklearn.metrics.roc_auc_score`` after ``finite_scores``.

    Args:
        pos: Scores of the positives.
        neg: Scores of the negatives.

    Returns:
        The AUROC, or ``nan`` when either array is empty.
    """
    if pos.size == 0 or neg.size == 0:
        return math.nan
    p, n = finite_scores(pos, neg)
    labels = np.concatenate([np.ones(p.size), np.zeros(n.size)])
    return float(roc_auc_score(labels, np.concatenate([p, n])))


def auroc_interval(
    positives: pd.DataFrame,
    neg: FloatArray,
    seed: int,
    n_resamples: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Computes the confidence interval of the AUROC (SPEC §13.3).

    The positives are resampled by problem (cluster bootstrap) and the negatives are resampled
    independently; the interval is given by the percentiles of the resampled AUROCs, ignoring
    ``nan`` values.

    Args:
        positives: Positives, with columns ``problem_key`` and ``score``.
        neg: Scores of the negatives.
        seed: Seed of the random generator.
        n_resamples: Number of resamples.
        alpha: One minus the confidence level.

    Returns:
        The interval ``(low, high)``; ``(nan, nan)`` when there are no positives or negatives.
    """
    if positives.empty or neg.size == 0:
        return (math.nan, math.nan)
    groups = [g["score"].to_numpy(dtype=float) for _, g in positives.groupby("problem_key")]
    rng = np.random.default_rng(seed)
    values = np.empty(n_resamples)
    for b in range(n_resamples):
        picks = rng.integers(0, len(groups), len(groups))
        pos_b = np.concatenate([groups[i] for i in picks])
        neg_b = neg[rng.integers(0, neg.size, neg.size)]
        values[b] = auroc(pos_b, neg_b)
    low, high = np.nanpercentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def ratio_interval(
    table: pd.DataFrame, column: str, seed: int, n_resamples: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Computes the confidence interval of a mean over samples (for example the TPR) (SPEC §13.6).

    Bootstrap by problem. It is equivalent to ``ClusterBootstrap.interval`` with the mean as
    statistic, but works on sums and counts per problem instead of concatenating tables at each
    resample.

    Args:
        table: Samples, with a ``problem_key`` column.
        column: Column whose mean is computed.
        seed: Seed of the random generator.
        n_resamples: Number of resamples.
        alpha: One minus the confidence level.

    Returns:
        The interval ``(low, high)``; ``(nan, nan)`` when the table is empty.
    """
    grouped = table.groupby("problem_key", sort=True)[column]
    sums = grouped.sum().to_numpy(dtype=float)
    counts = grouped.count().to_numpy(dtype=float)
    if sums.size == 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, sums.size, (n_resamples, sums.size))
    values = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)
