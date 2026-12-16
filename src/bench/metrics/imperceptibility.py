"""Paired imperceptibility measures: CodeBLEU and perplexity (SPEC §13.4; ADR-015; D9 and D37).

Decisions of the user of 28 October 2026 (extension of D9, D37):

- **CodeBLEU, main measure for every method:** each watermarked sample against **each** of the
  reference samples of the same problem, then the mean (reference: the baseline; for MCGMark
  the twin). No multiple references (they inflate the score). **Natural variability:** the same
  computation among the reference samples of the same problem (each against the others); the
  difference main − natural, per problem, is reported too;
- **secondary CodeBLEU:** for STONE and SWEET the comparison by index (same seed, SPEC); for ACW
  the comparison with the sample it derives from (``parent_id``);
- **ΔNLL and ΔPPL, main measure for every method:** per problem, mean of the watermarked −
  mean of the reference (NLL per token and perplexity = exp(NLL) of the single sample); mean
  and median over the problems. Secondary for STONE and SWEET (index) and for ACW (exact):
  mean of the differences per pair. For ACW, without empty samples, the difference of the
  means per problem equals the mean of the exact differences (only the interval changes);
- **empty code** (failed extraction, empty string): excluded from every measure (from the
  means per problem; in the pairs the pair is dropped); samples with embedding ``FAILED`` or
  ``PARTIAL`` that have code are kept.

Every table has at least ``sample_id``, ``problem_key`` and ``code``; the measures per problem
return a series indexed by ``problem_key`` (sorted), to pass to the bootstrap by problem.

Attributes:
    MIN_WITHIN: Minimum number of reference samples of a problem for the natural variability.
    CODEBLEU_LANG: Language name passed to ``codebleu`` for each benchmark language.
    TAB_WIDTH: Spaces per tab of rule 45 of ACW (``tab_convert_process``).
    Scorer: Type of a function that scores a hypothesis against one reference.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

MIN_WITHIN = 2
CODEBLEU_LANG = {"python": "python", "java": "java", "cpp": "cpp", "javascript": "javascript"}


def is_empty(code: Any) -> bool:
    """Tells whether a code is really empty.

    Args:
        code: Code value of a table (it may be ``None`` or NaN).

    Returns:
        ``True`` if the code is missing, NaN or only whitespace.
    """
    return code is None or (isinstance(code, float) and np.isnan(code)) or not str(code).strip()


def non_empty(table: pd.DataFrame) -> pd.DataFrame:
    """Keeps the rows with non-empty code.

    Args:
        table: Table with a ``code`` column.

    Returns:
        The rows whose code is not empty.
    """
    return table[[not is_empty(c) for c in table["code"]]]


def empty_counts(table: pd.DataFrame) -> tuple[int, int]:
    """Counts the empty samples of a table.

    Args:
        table: Table with a ``code`` column.

    Returns:
        ``(empty samples, samples)``.
    """
    return sum(is_empty(c) for c in table["code"]), len(table)


TAB_WIDTH = 4


def format_free(code: str) -> str:
    """Removes the formatting changes of ACW from a code (decision of the user of 29 October 2026).

    The tabs of the indentation become 4 spaces (the inverse of rule 45) and runs of blank lines
    are reduced to one (rule 44, autopep8 E301/E302/E305/E306). It is applied in the same way to
    the watermarked samples and to the reference.

    Args:
        code: Source code.

    Returns:
        The code without those formatting differences.
    """
    out: list[str] = []
    previous_blank = False
    for raw in code.split("\n"):
        body = raw.lstrip(" \t")
        line = raw[: len(raw) - len(body)].replace("\t", " " * TAB_WIDTH) + body
        blank = not line.strip()
        if not (blank and previous_blank):
            out.append(line)
        previous_blank = blank
    return "\n".join(out)


def codebleu_score(reference: str, hypothesis: str, language: str) -> float:
    """Computes the CodeBLEU of a hypothesis against a single reference (``codebleu==0.7.0``).

    Args:
        reference: Reference code.
        hypothesis: Code to score.
        language: Benchmark language of the codes.

    Returns:
        The CodeBLEU score; 1.0 when the two codes are identical (without calling ``codebleu``).
    """
    if reference == hypothesis:
        return 1.0
    from codebleu import calc_codebleu

    lang = CODEBLEU_LANG[language]
    return float(calc_codebleu([reference], [hypothesis], lang=lang)["codebleu"])


Scorer = Callable[[str, str], float]


def _groups(table: pd.DataFrame) -> dict[str, list[tuple[str, str]]]:
    """Groups the non-empty samples of a table by problem.

    Args:
        table: Table with ``problem_key``, ``sample_id`` and ``code``.

    Returns:
        For each problem, the list of ``(sample_id, code)``.
    """
    out: dict[str, list[tuple[str, str]]] = {}
    for row in non_empty(table).itertuples(index=False):
        out.setdefault(str(row.problem_key), []).append((str(row.sample_id), str(row.code)))
    return out


def cross_mean(marked: pd.DataFrame, reference: pd.DataFrame, score: Scorer) -> pd.Series:
    """Scores the watermarked samples against every reference sample of the same problem.

    For each problem: the mean, over the watermarked samples, of the mean of their scores
    against each reference sample. Only problems with at least one non-empty sample on each
    side are included.

    Args:
        marked: Watermarked samples.
        reference: Reference samples.
        score: Scorer, called as ``score(reference_code, marked_code)``.

    Returns:
        The value per problem, indexed by ``problem_key`` (sorted).
    """
    refs = _groups(reference)
    values: dict[str, float] = {}
    for problem, samples in sorted(_groups(marked).items()):
        others = refs.get(problem)
        if not others:
            continue
        per_sample = [np.mean([score(r, code) for _, r in others]) for _, code in samples]
        values[problem] = float(np.mean(per_sample))
    return pd.Series(values, dtype=float).sort_index()


def within_mean(reference: pd.DataFrame, score: Scorer) -> pd.Series:
    """Computes the natural variability of the reference, per problem.

    Each reference sample is scored against the other samples of the same problem; the mean is
    taken per sample and then per problem. Problems with fewer than ``MIN_WITHIN`` non-empty
    samples are skipped.

    Args:
        reference: Reference samples.
        score: Scorer, called as ``score(other_code, code)``.

    Returns:
        The value per problem, indexed by ``problem_key`` (sorted).
    """
    values: dict[str, float] = {}
    for problem, samples in sorted(_groups(reference).items()):
        if len(samples) < MIN_WITHIN:
            continue
        per_sample = [
            np.mean([score(r, code) for j, (_, r) in enumerate(samples) if j != i])
            for i, (_, code) in enumerate(samples)
        ]
        values[problem] = float(np.mean(per_sample))
    return pd.Series(values, dtype=float).sort_index()


def paired(marked: pd.DataFrame, reference: pd.DataFrame, on: tuple[str, str]) -> pd.DataFrame:
    """Pairs watermarked and reference samples, without empty code.

    The pairs are joined on ``problem_key`` and the given columns, except that ``parent_id`` on
    the watermarked side and ``sample_id`` on the reference side are joined without
    ``problem_key``.

    Args:
        marked: Watermarked samples.
        reference: Reference samples.
        on: ``(column of the watermarked, column of the reference)``, for example
            ``("sample_index", "sample_index")`` or ``("parent_id", "sample_id")`` for ACW.

    Returns:
        One row per pair, with ``problem_key`` and the other columns suffixed ``_m``
        (watermarked) and ``_r`` (reference).
    """
    left, right = on
    m = non_empty(marked)
    r = non_empty(reference)
    keys_m = ["problem_key", left] if left != "parent_id" else [left]
    keys_r = ["problem_key", right] if right != "sample_id" else [right]
    out = m.merge(r, left_on=keys_m, right_on=keys_r, suffixes=("_m", "_r"))
    if "problem_key" not in out.columns:
        out["problem_key"] = out["problem_key_m"]
    return out


def difference_of_means(marked: pd.DataFrame, reference: pd.DataFrame, column: str) -> pd.Series:
    """Computes, per problem, the mean of a column of the watermarked minus that of the reference.

    Only problems with both parts are included; empty code is excluded.

    Args:
        marked: Watermarked samples.
        reference: Reference samples.
        column: Column to compare (for example the NLL).

    Returns:
        The difference per problem, indexed by ``problem_key`` (sorted).
    """
    a = non_empty(marked).groupby("problem_key")[column].mean()
    b = non_empty(reference).groupby("problem_key")[column].mean()
    common = a.index.intersection(b.index)
    return (a.loc[common] - b.loc[common]).astype(float).sort_index()


def per_problem_of_pairs(pairs: pd.DataFrame, values: pd.Series) -> pd.Series:
    """Averages a value per pair over the pairs of each problem (for the bootstrap by problem).

    Args:
        pairs: Pairs, as returned by :func:`paired`.
        values: One value per pair, aligned with ``pairs``.

    Returns:
        The mean per problem, indexed by ``problem_key`` (sorted).
    """
    return values.groupby(pairs["problem_key"].to_numpy()).mean().astype(float).sort_index()


def bootstrap_stat(
    per_problem: pd.Series, statistic: Callable[[Any], float], seed: int, n: int
) -> tuple[float, tuple[float, float]]:
    """Computes a statistic of the values per problem and its 95% bootstrap interval.

    Args:
        per_problem: One value per problem.
        statistic: Statistic (for example the mean or the median).
        seed: Seed of the random generator.
        n: Number of resamples.

    Returns:
        The statistic and its percentile interval ``(low, high)``; NaN values when there are
        no problems.
    """
    values = per_problem.to_numpy(dtype=float)
    if values.size == 0:
        return float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, values.size, (n, values.size))
    stats = np.array([statistic(values[p]) for p in picks])
    low, high = np.percentile(stats, [2.5, 97.5])
    return float(statistic(values)), (float(low), float(high))
