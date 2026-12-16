"""Confidence intervals (SPEC §13.6, invariant I7).

``ClusterBootstrap`` resamples the ``problem_key`` values with replacement: the samples of the
same problem are not independent, so the resampling unit is the problem. It was introduced in
Milestone 4 for Pass@1; the other metrics came in Milestone 7.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pandas as pd
from bench_contracts import derive_seed


class UncertaintyEstimator(ABC):
    """Estimator of a confidence interval for a statistic of a table."""

    @abstractmethod
    def interval(
        self, table: pd.DataFrame, statistic: Callable[[pd.DataFrame], float], alpha: float
    ) -> tuple[float, float]:
        """Returns the interval of a statistic at level ``1 - alpha``.

        Args:
            table: Table of samples.
            statistic: Function that computes the statistic from a table.
            alpha: One minus the confidence level.

        Returns:
            The interval ``(low, high)``.
        """


class ClusterBootstrap(UncertaintyEstimator):
    """Bootstrap by problem with a percentile interval.

    Attributes:
        seed: Seed of the random generator.
        n_resamples: Number of resamples.
        cluster_column: Column that identifies the problem.
    """

    def __init__(
        self, seed: int, n_resamples: int = 1000, cluster_column: str = "problem_key"
    ) -> None:
        """Initializes the bootstrap.

        Args:
            seed: Seed of the random generator, from ``bootstrap_seed``.
            n_resamples: Number of resamples (SPEC: 1,000).
            cluster_column: Column that identifies the problem.

        Raises:
            ValueError: If ``n_resamples`` is not positive.
        """
        if n_resamples <= 0:
            raise ValueError("n_resamples must be positive")
        self.seed = seed
        self.n_resamples = n_resamples
        self.cluster_column = cluster_column

    def interval(
        self, table: pd.DataFrame, statistic: Callable[[pd.DataFrame], float], alpha: float = 0.05
    ) -> tuple[float, float]:
        """Returns the interval of any statistic, recomputed on each resample.

        Each resample draws as many problems as there are, with replacement, and concatenates
        their rows.

        Args:
            table: Table of samples, with the cluster column.
            statistic: Function that computes the statistic from a table.
            alpha: One minus the confidence level.

        Returns:
            The percentile interval ``(low, high)``; ``(nan, nan)`` when the table is empty.
        """
        groups = {k: g for k, g in table.groupby(self.cluster_column, sort=True)}
        keys = list(groups)
        if not keys:
            return (float("nan"), float("nan"))
        rng = np.random.default_rng(self.seed)
        values = np.empty(self.n_resamples)
        for b in range(self.n_resamples):
            picks = rng.integers(0, len(keys), len(keys))
            values[b] = statistic(pd.concat([groups[keys[i]] for i in picks], ignore_index=True))
        low, high = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return float(low), float(high)

    def mean_interval(
        self, per_cluster: npt.NDArray[np.float64], alpha: float = 0.05
    ) -> tuple[float, float]:
        """Returns the interval of the mean of one value per problem.

        For example Pass@1, the mean of the ``c/n`` values of the problems.

        Args:
            per_cluster: One value per problem.
            alpha: One minus the confidence level.

        Returns:
            The percentile interval ``(low, high)``; ``(nan, nan)`` when the array is empty.
        """
        per_cluster = np.asarray(per_cluster, dtype=float)
        if per_cluster.size == 0:
            return (float("nan"), float("nan"))
        rng = np.random.default_rng(self.seed)
        picks = rng.integers(0, per_cluster.size, (self.n_resamples, per_cluster.size))
        means = per_cluster[picks].mean(axis=1)
        low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return float(low), float(high)


def bootstrap_seed(global_seed: int, metric: str, cell_key: str) -> int:
    """Derives the seed of a bootstrap (SPEC §18).

    Args:
        global_seed: Global seed of the experiment.
        metric: Name of the metric.
        cell_key: Key of the cell.

    Returns:
        ``derive_seed(global_seed, "bootstrap", metric, cell_key)``.
    """
    return derive_seed(global_seed, "bootstrap", metric, cell_key)


def pass_at_1(table: pd.DataFrame) -> tuple[float, npt.NDArray[np.float64]]:
    """Computes Pass@1, the unbiased estimator with N samples per problem: the mean of ``c/n``.

    Args:
        table: One row per sample, with ``problem_key`` and ``status`` (``PASSED`` counts as
            correct).

    Returns:
        The value (``nan`` when the table is empty) and the ``c/n`` values per problem, in
        ``problem_key`` order, to pass to the bootstrap.
    """
    passed = (table["status"] == "PASSED").groupby(table["problem_key"], sort=True).mean()
    per_problem = passed.to_numpy(dtype=float)
    return (float(per_problem.mean()) if per_problem.size else float("nan")), per_problem
