"""Dev/test split by problem (SPEC §7.4, §10.4; invariant I4; D7).

Rule: for each family the ``problem_key`` values are sorted by
``derive_seed(global_seed, "split", problem_key)`` (ties by key) and the first ``dev`` go to
development. The assignment depends only on the key, not on the language, the dataset or the
input order: the same problem has the same split everywhere.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

from bench.config.schema import SplitConfig
from bench.domain.enums import Split
from bench.domain.errors import DataError
from bench.domain.ids import derive_seed
from bench.domain.models import CodeSample, Problem


def family_of(key: str) -> str:
    """Returns the family of a ``problem_key`` (the part before ``/``).

    Args:
        key: Key of the problem.

    Returns:
        The family.
    """
    return key.split("/", 1)[0]


class ProblemSplitter:
    """Assigns ``problem_key`` → ``Split``.

    Attributes:
        cfg: Split rules (families with ``dev``/``total``, rule for the MBPP extras).
        seed: Global seed.
    """

    def __init__(self, cfg: SplitConfig, seed: int) -> None:
        """Initializes the splitter.

        Args:
            cfg: Split rules (families with ``dev``/``total``, rule for the MBPP extras).
            seed: Global seed.
        """
        self.cfg = cfg
        self.seed = seed

    def rank(self, key: str) -> tuple[int, str]:
        """Returns the sort key of a problem: the derived seed, then the key itself.

        Args:
            key: Key of the problem.

        Returns:
            The sort key.
        """
        return derive_seed(self.seed, "split", key), key

    def _first_k_dev(self, keys: Iterable[str], k: int) -> dict[str, Split]:
        """Puts the first ``k`` keys in the order of ``rank`` in dev, the others in test.

        Args:
            keys: Keys (repetitions count once).
            k: Number of dev keys.

        Returns:
            The split of each key.
        """
        ordered = sorted(set(keys), key=self.rank)
        return {key: Split.DEV if i < k else Split.TEST for i, key in enumerate(ordered)}

    def assign(self, problems: Sequence[Problem]) -> dict[str, Split]:
        """Splits the problems with a prompt.

        Repeated keys (several languages) count once.

        Args:
            problems: Problems.

        Returns:
            The split of each key.

        Raises:
            DataError: If a family has no rule or its number of problems is not the expected one.
        """
        by_family: dict[str, set[str]] = {}
        for problem in problems:
            by_family.setdefault(family_of(problem.problem_key), set()).add(problem.problem_key)
        result: dict[str, Split] = {}
        for family, keys in sorted(by_family.items()):
            rule = self.cfg.families.get(family)
            if rule is None:
                raise DataError(f"no split rule for problem family '{family}'")
            if len(keys) != rule.total:
                raise DataError(f"family '{family}': {len(keys)} problems, expected {rule.total}")
            result.update(self._first_k_dev(keys, rule.dev))
        return result

    def extra_dev_count(self, n_extra: int) -> int:
        """Returns how many MBPP extras go to development under the configured rule (D7).

        With the proportional rule, the count is rounded to the nearest integer, halves up
        (596 × 72 / 378 → 114).

        Args:
            n_extra: Number of extras.

        Returns:
            The number of dev extras.
        """
        if self.cfg.mbpp_extra_assignment == "dev":
            return n_extra
        if self.cfg.mbpp_extra_assignment == "test":
            return 0
        ref = self.cfg.families[self.cfg.mbpp_extra_reference]
        return math.floor(n_extra * ref.dev / ref.total + 0.5)

    def assign_extra(self, keys: Iterable[str], assigned: Mapping[str, Split]) -> dict[str, Split]:
        """Splits the keys that have only negatives (MBPP solutions without MBPP+, D7).

        Args:
            keys: Keys of the negatives; those already in ``assigned`` are ignored.
            assigned: Split of the problems with a prompt.

        Returns:
            The split of the extra keys.
        """
        extra = sorted(set(keys) - set(assigned))
        return self._first_k_dev(extra, self.extra_dev_count(len(extra)))


def apply_split(problems: Sequence[Problem], split: Mapping[str, Split]) -> list[Problem]:
    """Returns a copy of the problems with their assigned split.

    Args:
        problems: Problems.
        split: Split of each key.

    Returns:
        The copies.

    Raises:
        DataError: If a problem has no split.
    """
    missing = sorted({p.problem_key for p in problems} - set(split))
    if missing:
        raise DataError(f"problems without split: {missing[:5]}")
    return [p.model_copy(update={"split": split[p.problem_key]}) for p in problems]


def apply_split_samples(
    samples: Sequence[CodeSample], split: Mapping[str, Split]
) -> list[CodeSample]:
    """Returns a copy of the samples with the split of their problem (I4).

    Args:
        samples: Samples.
        split: Split of each key.

    Returns:
        The copies.

    Raises:
        DataError: If a sample has no split.
    """
    missing = sorted({s.problem_key for s in samples} - set(split))
    if missing:
        raise DataError(f"samples without split: {missing[:5]}")
    return [s.model_copy(update={"split": split[s.problem_key]}) for s in samples]
