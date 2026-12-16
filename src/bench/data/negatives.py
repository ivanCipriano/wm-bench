"""Integration of the human negatives with stratified sampling (SPEC §10.4, ADR-004).

Decisions of the user (3 October 2026):

- the reference distribution is that of the lines of the **native** human negatives of the
  same split (development or test) and of the same language;
- the candidates are chosen by deciles of that distribution; if a decile does not have enough
  candidates, they are taken from the adjacent deciles and the move is recorded;
- the seed derives from ``derive_seed`` (SPEC §18).

The lines of the reference and of the candidates are counted in the same way
(``function_loc``).
"""

from __future__ import annotations

import bisect
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xxhash

from bench.data.sources import Candidate
from bench.domain.errors import DataError


def code_fingerprint(code: str) -> str:
    """Returns a fingerprint of the code independent of spaces and newlines (for deduplication).

    Args:
        code: Code.

    Returns:
        The fingerprint.
    """
    return xxhash.xxh3_64_hexdigest(" ".join(code.split()).encode("utf-8"))


def deduplicate(
    candidates: Iterable[Candidate], exclude: Iterable[str] = ()
) -> tuple[list[Candidate], int]:
    """Removes the duplicates (same fingerprint) and the candidates equal to code to exclude.

    With the same fingerprint, the candidate with the smallest key stays (deterministic).

    Args:
        candidates: Candidates.
        exclude: Fingerprints of the code to exclude.

    Returns:
        The remaining candidates, sorted by key, and how many were removed.
    """
    seen = set(exclude)
    kept: list[Candidate] = []
    dropped = 0
    for cand in sorted(candidates, key=lambda c: c.key):
        fp = code_fingerprint(cand.code)
        if fp in seen:
            dropped += 1
            continue
        seen.add(fp)
        kept.append(cand)
    return kept, dropped


def largest_remainder(weights: Sequence[float], n: int) -> list[int]:
    """Splits ``n`` units in proportion to the weights (largest remainder method).

    With equal remainders, the smallest index wins.

    Args:
        weights: Weights.
        n: Units to split.

    Returns:
        The units of each weight; all zero if ``n`` or the total weight is not positive.
    """
    total = float(sum(weights))
    if n <= 0 or total <= 0:
        return [0] * len(weights)
    exact = [w * n / total for w in weights]
    base = [int(x) for x in exact]
    order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - base[i]), i))
    for i in order[: n - sum(base)]:
        base[i] += 1
    return base


@dataclass
class SampleResult:
    """Outcome of the sampling.

    Attributes:
        selected: Selected candidates, sorted by key.
        moved: Candidates taken from an adjacent group.
        edges: Upper edges of the groups; the last one is the maximum of the reference.
        targets: Target of each group.
        available: Candidates available in each group.
        taken: Candidates taken from each own group.
        details: Further diagnostics.
    """

    selected: list[Candidate]
    moved: int
    edges: list[float]
    targets: list[int]
    available: list[int]
    taken: list[int]
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Returns the diagnostics for the manifest."""
        return {
            "selected": len(self.selected),
            "moved_between_bins": self.moved,
            "bin_upper_edges": self.edges,
            "bin_targets": self.targets,
            "bin_available": self.available,
            "bin_taken": self.taken,
            **self.details,
        }


class StratifiedSampler:
    """Stratified sampling by quantiles of the lines of a reference.

    The groups are delimited by the quantiles of the reference and, at the ends, by its minimum
    and its maximum: a candidate outside ``[min, max]`` belongs to no quantile and is not chosen
    (counted in ``out_of_range``).

    Attributes:
        n_bins: Number of quantiles.
    """

    def __init__(self, n_bins: int = 10) -> None:
        """Initializes the sampler.

        Args:
            n_bins: Number of quantiles (10 = deciles). Repeated edges (discrete values) merge,
                so the actual groups can be fewer than ``n_bins``.
        """
        self.n_bins = n_bins

    def edges(self, reference: Sequence[int]) -> list[float]:
        """Returns the upper edges of the groups; the last one is the maximum of the reference.

        Args:
            reference: Lines of the reference.

        Returns:
            The sorted distinct edges.

        Raises:
            DataError: If the reference is empty.
        """
        if not reference:
            raise DataError("stratified sampling needs a non-empty reference")
        qs = [i / self.n_bins for i in range(1, self.n_bins)]
        inner = {float(x) for x in np.quantile(np.asarray(reference, dtype=float), qs)}
        return sorted(inner | {float(max(reference))})

    @staticmethod
    def bin_of(edges: Sequence[float], low: float, loc: float) -> int | None:
        """Returns the group of a value (``edges[i-1] < loc <= edges[i]``).

        Args:
            edges: Upper edges of the groups.
            low: Minimum of the reference.
            loc: Value.

        Returns:
            The index of the group, or ``None`` if out of range.
        """
        if loc < low or loc > edges[-1]:
            return None
        return bisect.bisect_left(edges, loc)

    def sample(
        self, reference: Sequence[int], candidates: Sequence[Candidate], n: int, seed: int
    ) -> SampleResult:
        """Chooses ``n`` candidates with the line distribution of the reference.

        Args:
            reference: Lines of the reference.
            candidates: Candidates.
            n: Number to choose.
            seed: Sampling seed.

        Returns:
            The outcome of the sampling.

        Raises:
            DataError: If the candidates in the range of the reference are fewer than ``n``.
        """
        edges = self.edges(reference)
        low = float(min(reference))
        n_groups = len(edges)
        if n <= 0:
            return SampleResult([], 0, edges, [0] * n_groups, [0] * n_groups, [0] * n_groups)

        ref_counts = [0] * n_groups
        for loc in reference:
            group = self.bin_of(edges, low, loc)
            assert group is not None
            ref_counts[group] += 1
        targets = largest_remainder(ref_counts, n)

        rng = random.Random(seed)
        pools: list[list[Candidate]] = [[] for _ in range(n_groups)]
        out_of_range = 0
        for cand in sorted(candidates, key=lambda c: c.key):
            group = self.bin_of(edges, low, cand.loc)
            if group is None:
                out_of_range += 1
            else:
                pools[group].append(cand)
        in_range = sum(len(p) for p in pools)
        if in_range < n:
            raise DataError(
                f"not enough candidates in the reference range [{low:g}, {edges[-1]:g}]: "
                f"need {n}, have {in_range} ({out_of_range} out of range)"
            )
        for pool in pools:
            rng.shuffle(pool)
        available = [len(p) for p in pools]

        taken = [min(t, len(p)) for t, p in zip(targets, pools, strict=True)]
        selected = [c for p, k in zip(pools, taken, strict=True) for c in p[:k]]
        cursor = list(taken)
        moved = 0
        for group in range(n_groups):
            deficit = targets[group] - taken[group]
            while deficit > 0:
                donor = self._nearest_donor(group, cursor, pools)
                if donor is None:
                    raise DataError("stratified sampling: no donor group left")
                selected.append(pools[donor][cursor[donor]])
                cursor[donor] += 1
                moved += 1
                deficit -= 1
        selected.sort(key=lambda c: c.key)
        details = {"reference_range": [low, edges[-1]], "out_of_range": out_of_range}
        return SampleResult(selected, moved, edges, targets, available, taken, details)

    @staticmethod
    def _nearest_donor(group: int, cursor: list[int], pools: list[list[Candidate]]) -> int | None:
        """Returns the nearest adjacent group with candidates left (ties: the lower one).

        Args:
            group: Group in deficit.
            cursor: Candidates already taken from each group.
            pools: Shuffled candidates of each group.

        Returns:
            The donor group, or ``None`` (impossible when there are at least ``n`` candidates
            in range).
        """
        for distance in range(1, len(pools)):
            for other in (group - distance, group + distance):
                if 0 <= other < len(pools) and cursor[other] < len(pools[other]):
                    return other
        return None


def ks_statistic(a: Sequence[float], b: Sequence[float]) -> float:
    """Returns the two-sample Kolmogorov–Smirnov statistic (maximum distance between the CDFs).

    Args:
        a: First sample.
        b: Second sample.

    Returns:
        The statistic.

    Raises:
        DataError: If a sample is empty.
    """
    x, y = np.sort(np.asarray(a, dtype=float)), np.sort(np.asarray(b, dtype=float))
    if not len(x) or not len(y):
        raise DataError("KS statistic needs two non-empty samples")
    grid = np.concatenate([x, y])
    fx = np.searchsorted(x, grid, side="right") / len(x)
    fy = np.searchsorted(y, grid, side="right") / len(y)
    return float(np.max(np.abs(fx - fy)))
