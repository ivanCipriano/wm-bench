"""Aggregated detection over k samples for the multi-bit post-hoc methods (§5.10 of the pipeline).

The pipeline is ``PIPELINE_metodo.md``, the specification of the MultiMark library, and v1.x.y are
its versions; the rules come from the decisions of the user of 24 November 2026 (v1.3.16, item 7).
For ``mcss`` and ``multimark`` the score is a function of the votes saved in ``extra``
(``agreement`` A with the expected message of the sample, that is register ``N_reg = 1``, and
``n_votes`` N, §3.10.4), so it is **summed** over k samples without running anything again::

    score_k = -log10 P[Bin(ΣN, 1/2) >= ΣA]

(exact with ``math.comb`` as the library; with non-integer weights the normal approximation of the
library). A sample whose detection failed brings 0 votes; a group without votes is never detected
(``MIN_SCORE``, as the ``FAILED`` samples of the calibration). The positives whose embedding is
``FAILED`` are excluded (I2).

**Groups.** For ``k ∈ {1, 2, 4, 8, 16}`` the script draws 1,000 groups of k samples from **distinct
problems** (k problems without replacement, then one random sample of each) with the seed
``derive_seed(global_seed, "aggregate", method, level, str(k))`` (level ``L1L2`` for the dev
negatives): for the same method, level and k, the configurations and the conditions (without attack
and with an attack) use the same draws of indices. If there are fewer than k problems, that k is not
computed.

**Phases** (subcommands; everything from ``detection`` tables already computed):

- ``verify`` (``split=dev`` only, before the freeze): (1) at k = 1 the score recomputed from (A, N)
  matches the saved ``score`` row by row (difference < 1e-9); (2) half of the problems of the dev
  negatives calibrate τ_k and the other half measure the FPR, and the other way round (half fixed by
  ``derive_seed(global_seed, "aggregate-half", problem_key) % 2``): the FPR must stay below target +
  2σ, with σ² = t(1−t)(1/n_cal + 1/n_out) (error of the threshold estimated on one half plus that of
  the measurement on the other; informative check, WARN: the scores are discrete and the 1%
  threshold from 1,000 groups is noisy; the FPR of the measurement half is always printed also by
  level, L1 natives, L2 natives and integration, also in ``calibrate``); (3) τ_k compared with the
  theoretical threshold ``score_k >= 2``; (4) TPR of the dev positives not decreasing in k (beyond
  2σ of the difference), with rows, distinct problems, mean score per k and the largest drop with
  the 2σ for n = groups and for n = problems; (5) two runs give the same thresholds (determinism).
  Blocking: (1), (5) and (4) **without attack**; (4) with an attack is a warning (change made after
  the FAIL of ``mcss`` under T2.5 in ``P6_aggregated_dev.txt``, decision of the user; thresholds and
  results unchanged). The Wilson intervals by level also have the version with n = distinct
  problems. It writes no thresholds;
- ``calibrate`` (dev only, method not frozen yet): τ_k at the target FPR on the groups of the L1+L2
  human dev negatives (the same parts as the ``calibrate`` stage: L1 natives, L2 natives, combined
  integration), with the rule of :class:`ThresholdCalibrator`. It writes
  ``aggregated/<method>/<model>/<cfg>/L1L2_python.json`` under the artifacts (never overwritten);
  the freeze records its sha256;
- ``evaluate``: TPR@τ_k of the positives (without attack and with the attacks T1.4 natural r = 1.0,
  T2.1 b = all, T1.6 convert, T2.5 (2, around)) and FPR of the human negatives of the same split,
  with Wilson intervals and **bootstrap by group** (resampling of the 1,000 groups, percentiles
  2.5–97.5). On the test split it reads only frozen thresholds (sha256 of the record
  ``freeze/<method>.json``); for ClassEval (L3, no dev split) the τ_k of L1+L2 dev are used, as
  stated in the report. There is a single τ_k (L1+L2 dev, no threshold per level): the FPR is
  reported **by level** (``neg_human`` of the level), with Wilson by groups, Wilson by distinct
  problems and bootstrap, in a separate table of the report. It writes ``aggregated_<level>.csv`` in
  ``--out``.

For MCGMark nothing is computed: its score is not additive over samples.

Usage (bench-core, in a job or with srun: it only reads tables; minutes)::

    python scripts/report_aggregated.py verify --report /tmp/P6_aggregated_dev_v2.txt
    python scripts/report_aggregated.py calibrate --report /tmp/P6_aggregated_calibrate.txt
    python scripts/report_aggregated.py evaluate --split test --levels L1 L2 L3 \\
        --out $WMB/artifacts/tables --report /tmp/P6_aggregated_test.txt

The configurations are those of the registry ``configs/freeze/posthoc.yaml`` (``--config
method:hash:label`` for others, with ``verify`` only). The reports are never overwritten.

Attributes:
    FloatArray: Type of the arrays of floats (scores, sums of votes, hits).
    KS: Group sizes k.
    N_GROUPS: Number of groups drawn for every k.
    N_BOOT: Number of bootstrap resamples of the groups.
    THEORETICAL: Theoretical threshold ``score >= 2`` (§3.10.3, secondary metric).
    MIN_SCORE: Score of a group without votes (never detected).
    IDENTITY_TOL: Largest difference allowed in the k = 1 identity check.
    LANGUAGE: Language of the cells (``python`` only).
    DEV_LEVEL: Level of the seed for the dev negatives (L1 and L2 together).
    ATTACKS: Attacked cells of the aggregated detection (v1.3.16, item 7): attack and parameters the
        point must have.
    Subjects: Sequence of (label, subject) of the attacked cells.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]

KS: tuple[int, ...] = (1, 2, 4, 8, 16)
N_GROUPS = 1000
N_BOOT = 1000
THEORETICAL = 2.0
MIN_SCORE = -math.inf
IDENTITY_TOL = 1e-9
LANGUAGE = "python"
DEV_LEVEL = "L1L2"
ATTACKS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("T1.4", {"ratio": 1.0, "name_kind": "natural"}),
    ("T2.1", {"b": "all"}),
    ("T1.6", {"caps": "convert"}),
    ("T2.5", {"n": 2, "position": "around"}),
)


@dataclass(frozen=True)
class Config:
    """A configuration to aggregate.

    Attributes:
        method: Name of the post-hoc method (``mcss`` or ``multimark``).
        config_hash: ``config_hash`` of the method configuration.
        label: Label printed in the report and written in the outputs.
    """

    method: str
    config_hash: str
    label: str

    @classmethod
    def parse(cls, text: str) -> Config:
        """Parses ``method:hash:label`` (the type of ``--config``).

        Args:
            text: Command-line value, for example ``multimark:59a04735824c:base``.

        Raises:
            argparse.ArgumentTypeError: If the value does not have three non-empty parts.
        """
        parts = text.split(":")
        if len(parts) != 3 or not all(parts):  # noqa: PLR2004
            raise argparse.ArgumentTypeError(f"expected method:hash:label, got {text!r}")
        return cls(*parts)


def binom_score(n: float, a: float) -> float:
    """Returns ``-log10 P[Bin(n, 1/2) >= a]`` as the library does (``multimark.detect``).

    Exact with integer weights, normal approximation otherwise; ``MIN_SCORE`` without votes.

    Args:
        n: Number of votes N.
        a: Votes in agreement with the expected message, A.
    """
    if n <= 0:
        return MIN_SCORE
    if float(a).is_integer() and float(n).is_integer():
        ni, ai = int(n), int(a)
        if ai <= 0:
            return 0.0
        if ai > ni:
            return math.inf
        exact = sum(math.comb(ni, j) for j in range(ai, ni + 1))
        return -(math.log10(exact) - ni * math.log10(2))
    z = (2 * a - n) / math.sqrt(n)
    tail = 0.5 * math.erfc(z / math.sqrt(2))
    return -math.log10(tail) if tail > 0 else math.inf


def votes(table: pd.DataFrame, positives: bool) -> pd.DataFrame:
    """Returns ``problem_key``, A and N per row of a detection table.

    A detection that did not succeed counts as 0 votes; the positives whose embedding is ``FAILED``
    are excluded (I2). The ``part`` column, if present, is kept.

    Args:
        table: Detection table (``status``, ``extra_json``, ``problem_key``).
        positives: Whether the table holds positives (only then the ``FAILED`` embeddings are
            dropped).
    """
    t = table
    if positives and "embed_status" in t.columns:
        t = t[t["embed_status"].astype(str) != "FAILED"]
    a_list, n_list = [], []
    for status, raw in zip(t["status"], t["extra_json"], strict=True):
        extra = json.loads(raw) if isinstance(raw, str) and raw else {}
        ok = status == "OK" and extra.get("n_votes") is not None
        a_list.append(float(extra.get("agreement") or 0) if ok else 0.0)
        n_list.append(float(extra.get("n_votes") or 0) if ok else 0.0)
    out = pd.DataFrame({"problem_key": t["problem_key"].astype(str).to_numpy(),
                        "A": a_list, "N": n_list})  # fmt: skip
    if "part" in t.columns:  # level of the dev negatives (dev_negatives)
        out["part"] = t["part"].astype(str).to_numpy()
    return out


def identity(table: pd.DataFrame) -> dict[str, float]:
    """Counts the ``OK`` rows whose score from (A, N) differs from the saved ``score``.

    A row without ``n_votes`` or ``agreement`` counts as a mismatch.

    Args:
        table: Detection table (``status``, ``score``, ``extra_json``).

    Returns:
        ``n`` (rows checked), ``mismatch`` and ``max_diff`` (largest absolute difference).
    """
    n = bad = 0
    worst: float = 0.0
    for status, score, raw in zip(table["status"], table["score"], table["extra_json"],
                                  strict=True):  # fmt: skip
        if status != "OK" or score is None or (isinstance(score, float) and math.isnan(score)):
            continue
        extra = json.loads(raw) if isinstance(raw, str) and raw else {}
        if extra.get("n_votes") is None or extra.get("agreement") is None:
            bad += 1
            n += 1
            continue
        got = binom_score(float(extra["n_votes"]), float(extra["agreement"]))
        diff = 0.0 if got == float(score) else abs(got - float(score))
        n += 1
        if diff > IDENTITY_TOL:
            bad += 1
        worst = max(worst, diff)
    return {"n": n, "mismatch": bad, "max_diff": worst}


def seed_for(global_seed: int, method: str, level: str, k: int) -> int:
    """Returns the seed of the draws of the groups for a method, a level and a k.

    Args:
        global_seed: Global seed of the experiment.
        method: Post-hoc method (``mcss`` or ``multimark``), part of the seed.
        level: Data level (``L1L2`` for the dev negatives).
        k: Group size.
    """
    from bench.domain.ids import derive_seed

    return int(derive_seed(global_seed, "aggregate", method, level, str(k)))


def groups(pool: pd.DataFrame, k: int, n_groups: int, seed: int) -> FloatArray | None:
    """Returns the sums (ΣA, ΣN) of ``n_groups`` groups of k samples from distinct problems.

    The draw is deterministic and does not depend on the order of the rows.

    Args:
        pool: Votes per row (``votes``).
        k: Group size.
        n_groups: Number of groups to draw.
        seed: Value of ``seed_for`` for the method, the level and k.

    Returns:
        One row (ΣA, ΣN) per group, or ``None`` if there are fewer than k problems.
    """
    pool = pool.sort_values(["problem_key", "A", "N"], kind="mergesort").reset_index(drop=True)
    keys = sorted(pool["problem_key"].unique())
    if len(keys) < k or k < 1:
        return None
    rows = {key: pool.index[pool["problem_key"] == key].to_numpy() for key in keys}
    a, n = pool["A"].to_numpy(dtype=float), pool["N"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    out = np.zeros((n_groups, 2))
    for g in range(n_groups):
        chosen = rng.choice(len(keys), size=k, replace=False)
        idx = [rows[keys[c]][rng.integers(len(rows[keys[c]]))] for c in chosen]
        out[g] = (a[idx].sum(), n[idx].sum())
    return out


def scores(sums: FloatArray) -> FloatArray:
    """Returns the aggregated score of every group.

    Args:
        sums: Sums (ΣA, ΣN) of the groups (``groups``).
    """
    return np.array([binom_score(n, a) for a, n in sums], dtype=float)


def calibrate(neg_scores: FloatArray, target_fpr: float) -> dict[str, float]:
    """Returns τ_k with the rule of the calibration (the smallest candidate with FPR ≤ target).

    Args:
        neg_scores: Aggregated scores of the groups of negatives.
        target_fpr: False positive rate the threshold must not exceed (``detection.target_fpr``).

    Returns:
        ``threshold``, ``achieved_fpr`` and ``n_groups``.
    """
    from bench.metrics.calibration import ThresholdCalibrator

    fit = ThresholdCalibrator(target_fpr=target_fpr, min_negatives=1).fit(neg_scores.tolist())
    return {"threshold": fit.threshold, "achieved_fpr": fit.achieved_fpr,
            "n_groups": fit.n_negatives}  # fmt: skip


def rate(hits: FloatArray, boot_seed: int, n_boot: int = N_BOOT) -> dict[str, float]:
    """Returns a proportion with the Wilson interval and the bootstrap by group (2.5-97.5).

    Args:
        hits: One value per group, 1 if detected and 0 otherwise.
        boot_seed: Value of ``boot_seed`` for the cell, so that the resamples are reproducible.
        n_boot: Number of bootstrap resamples.

    Returns:
        ``value``, ``n``, ``wilson_low``, ``wilson_high``, ``boot_low`` and ``boot_high`` (NaN
        without groups).
    """
    from bench.metrics.stats import wilson

    n = int(hits.size)
    if n == 0:
        return {"value": math.nan, "n": 0, "wilson_low": math.nan, "wilson_high": math.nan,
                "boot_low": math.nan, "boot_high": math.nan}  # fmt: skip
    k = int(hits.sum())
    lo, hi = wilson(k, n)
    rng = np.random.default_rng(boot_seed)
    boots = hits[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    return {"value": k / n, "n": n, "wilson_low": lo, "wilson_high": hi,
            "boot_low": float(np.percentile(boots, 2.5)),
            "boot_high": float(np.percentile(boots, 97.5))}  # fmt: skip


def boot_seed(global_seed: int, *parts: str) -> int:
    """Returns the seed of the bootstrap of a cell.

    Args:
        global_seed: Global seed of the experiment.
        *parts: Fields that identify the cell (method, hash, model, level, condition, k).
    """
    from bench.domain.ids import derive_seed

    return int(derive_seed(global_seed, "aggregate-boot", *parts))


def half_limit(target: float, n_cal: int, n_out: int) -> float:
    """Returns the largest FPR allowed on the measurement half: target + 2σ.

    σ² = t(1−t)(1/n_cal + 1/n_out): the threshold estimated on one half has its own sampling error,
    which adds to that of the measurement on the other half; the Wilson interval of the measurement
    alone would be too narrow.

    Args:
        target: False positive rate t that the limit starts from.
        n_cal: Size of the calibration half.
        n_out: Size of the measurement half.
    """
    return target + 2 * math.sqrt(target * (1 - target) * (1 / max(1, n_cal) + 1 / max(1, n_out)))


def decreases(before: float, after: float, n: int = N_GROUPS) -> bool:
    """Tells whether the TPR drops from one k to the next beyond 2σ of the difference.

    The groups of the two k are taken as independent.

    Args:
        before: TPR at the smaller k.
        after: TPR at the next k.
        n: Number of groups behind each TPR.
    """
    sigma = math.sqrt((before * (1 - before) + after * (1 - after)) / n)
    return after < before - max(2 * sigma, 1e-9)


def half_of(global_seed: int, key: str) -> int:
    """Returns the half (0 or 1) of a problem in the split-halves check.

    Args:
        global_seed: Global seed of the experiment.
        key: ``problem_key`` of the problem.
    """
    from bench.domain.ids import derive_seed

    return int(derive_seed(global_seed, "aggregate-half", key)) % 2


def threshold_for(neg: pd.DataFrame, k: int, seed: int, target: float) -> dict[str, float] | None:
    """Returns τ_k calibrated on the groups of a set of negatives.

    Args:
        neg: Votes per row of the negatives (``votes``).
        k: Group size.
        seed: Value of ``seed_for`` for the method, the level and k.
        target: False positive rate the threshold must not exceed.

    Returns:
        The fields of ``calibrate`` plus ``theoretical_fpr`` (FPR at ``score >= 2``), ``n_problems``
        and ``n_rows``; ``None`` if there are fewer than k problems.
    """
    sums = groups(neg, k, N_GROUPS, seed)
    if sums is None:
        return None
    s = scores(sums)
    out = calibrate(s, target)
    out["theoretical_fpr"] = float(np.mean(s >= THEORETICAL))
    out["n_problems"] = int(neg["problem_key"].nunique())
    out["n_rows"] = len(neg)
    return out


def group_scores(pool: pd.DataFrame, k: int, seed: int) -> FloatArray | None:
    """Returns the aggregated scores of the groups, or ``None`` with fewer than k problems.

    Args:
        pool: Votes per row (``votes``).
        k: Group size.
        seed: Value of ``seed_for`` for the method, the level and k.
    """
    sums = groups(pool, k, N_GROUPS, seed)
    return None if sums is None else scores(sums)


def hits_at(pool: pd.DataFrame, k: int, seed: int, tau: float) -> FloatArray | None:
    """Returns 1 per group detected at τ, 0 otherwise; ``None`` with fewer than k problems.

    Args:
        pool: Votes per row (``votes``).
        k: Group size.
        seed: Value of ``seed_for`` for the method, the level and k.
        tau: Threshold τ_k.
    """
    s = group_scores(pool, k, seed)
    return None if s is None else (s >= tau).astype(float)


def mean_score(s: FloatArray) -> str:
    """Returns the mean aggregated score of the groups with votes (the groups without votes apart).

    Args:
        s: Aggregated scores of the groups.
    """
    finite = s[np.isfinite(s)]
    text = f"{finite.mean():.3f}" if finite.size else "nan"
    return text + (f"({s.size - finite.size} no votes)" if finite.size < s.size else "")


def problem_wilson(rate_value: float, n_problems: int) -> tuple[float, float]:
    """Returns the Wilson interval with n = distinct problems.

    The 1,000 groups reuse the same problems, so the Wilson interval with n = groups is too narrow
    when the problems are few (v1.3.16, stated in the report).

    Args:
        rate_value: Proportion measured on the groups.
        n_problems: Number of distinct problems.
    """
    from bench.metrics.stats import wilson

    return wilson(round(rate_value * n_problems), n_problems)


def worst_drop(vals: Sequence[float], n_groups: int, n_problems: int) -> tuple[float, float, float]:
    """Returns the largest drop between consecutive k, with its 2σ for n = groups and n = problems.

    Args:
        vals: TPR per k (NaN for the k not computed).
        n_groups: Number of groups per k.
        n_problems: Number of distinct problems.
    """
    best = (0.0, 0.0, 0.0)
    finite = [v for v in vals if not math.isnan(v)]
    for a, b in itertools.pairwise(finite):
        var = a * (1 - a) + b * (1 - b)
        if a - b > best[0]:
            best = (a - b, 2 * math.sqrt(var / n_groups), 2 * math.sqrt(var / max(1, n_problems)))
    return best


def _det(store: Any, c: Config, model: str, subject: str, level: str, split: str) -> Any:
    """Returns the detection table of a cell, or ``None`` if it does not exist.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        c: Configuration of the cell (method, hash and label).
        model: Identifier of the generator model.
        subject: Subject of the detection (``positives``, ``neg_human``, an attacked subject...).
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        split: Data split (``dev`` or ``test``).
    """
    from bench.pipeline.stages.detect import detection_ref

    ref = detection_ref(c.method, model, c.config_hash, subject, level, LANGUAGE, split)
    return store.read_table(ref) if store.exists(ref) else None


def dev_negatives(store: Any, c: Config, model: str) -> pd.DataFrame | None:
    """Returns the L1+L2 human dev negatives with the parts of the ``calibrate`` stage.

    The parts are the L1 natives (without the L1 integration), the L2 natives and the combined L1+L2
    integration.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        c: Configuration of the cell (method, hash and label).
        model: Identifier of the generator model.

    Returns:
        The rows with a ``part`` column, or ``None`` if a table is missing.
    """
    from bench.domain.enums import Language
    from bench.pipeline.stages.prepare_data import native_ref

    l1 = _det(store, c, model, "neg_human", "L1", "dev")
    l2 = _det(store, c, model, "neg_human", "L2", "dev")
    integ = _det(store, c, model, "neg_integration", "L2", "dev")
    natives_ref = native_ref(Language(LANGUAGE))
    if l1 is None or l2 is None or integ is None or not store.exists(natives_ref):
        return None
    natives = set(store.read_table(natives_ref)["sample_id"])
    l1 = l1[l1["sample_id"].isin(natives)]
    parts = [l1.assign(part="L1"), l2.assign(part="L2"), integ.assign(part="integration_L1L2")]
    out: pd.DataFrame = pd.concat(parts, ignore_index=True)
    return out


def attack_subjects() -> list[tuple[str, str]]:
    """Returns (label, subject) of the attacked cells of the aggregated detection."""
    from bench.attacks.base import grid_attacks
    from bench.pipeline.stages.attack import attacked_subject

    out = []
    for attack_id, want in ATTACKS:
        for h, attack in grid_attacks(attack_id, language=LANGUAGE).items():
            params = dict(getattr(attack, "params", {}))
            if all(params.get(k) == v for k, v in want.items()):
                label = attack_id + " " + ",".join(f"{k}={v}" for k, v in want.items())
                out.append((label, attacked_subject(attack_id, h)))
    return out


Subjects = Sequence[tuple[str, str]]


def conditions(
    store: Any, c: Config, model: str, level: str, split: str, subjects: Subjects
) -> list[tuple[str, pd.DataFrame | None]]:
    """Returns (condition, positives) without attack and with each attack of the aggregation.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        c: Configuration of the cell (method, hash and label).
        model: Identifier of the generator model.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        split: Data split (``dev`` or ``test``).
        subjects: (label, subject) of the attacked cells (``attack_subjects``).

    Returns:
        One pair per condition; the table is ``None`` if the detection is missing.
    """
    out = [("no attack", _det(store, c, model, "positives", level, split))]
    out += [(label, _det(store, c, model, subj, level, split)) for label, subj in subjects]
    return out


def sha256_file(path: Path) -> str:
    """Returns the sha256 of a file.

    Args:
        path: File whose bytes are hashed (a threshold file of ``calibrate``).
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Aggregated:
    """Reads and computations shared by the three phases.

    Attributes:
        store: Store of the artifacts read.
        seed: Global seed of the experiment.
        target: False positive rate of the calibration (``detection.target_fpr``).
        configs: Configurations to aggregate.
        models: Identifiers of the generator models (the ``models`` of the configuration by
            default).
        out: Lines of the report.
        warnings: Split-halves comparisons above the limit.
        comparisons: Split-halves comparisons made.
        tpr_warnings: Attacked rows whose TPR decreases in k.
    """

    def __init__(self, store: Any, global_seed: int, target_fpr: float,
                 configs: Sequence[Config], models: Sequence[str]) -> None:  # fmt: skip
        """Keeps the inputs and starts an empty report.

        Args:
            store: Store of the artifacts read (``paths.artifacts`` of the cluster).
            global_seed: Global seed of the experiment.
            target_fpr: False positive rate the threshold must not exceed
                (``detection.target_fpr``).
            configs: Configurations to aggregate.
            models: Identifiers of the generator models (the ``models`` of the configuration by
                default).
        """
        self.store, self.seed, self.target = store, global_seed, target_fpr
        self.configs, self.models = list(configs), list(models)
        self.out: list[str] = []
        self.warnings = self.comparisons = self.tpr_warnings = 0

    def w(self, line: str = "") -> None:
        """Adds a line to the report.

        Args:
            line: Text of the line, without the final newline.
        """
        self.out.append(line)

    def thresholds(self, neg: pd.DataFrame, method: str) -> dict[int, dict[str, float]]:
        """Returns τ_k for every k that can be computed, on the groups of the negatives.

        Args:
            neg: Votes per row of the negatives (``votes``).
            method: Name of the method (part of the seed).
        """
        found = {}
        for k in KS:
            t = threshold_for(neg, k, seed_for(self.seed, method, DEV_LEVEL, k), self.target)
            if t is not None:
                found[k] = t
        return found

    def verify(self) -> bool:
        """Runs the ``verify`` checks; returns ``True`` if all the blocking ones pass."""
        ok = True
        subjects = attack_subjects()
        self.w(f"# rilevazione aggregata, verifica su dev (§5.10, v1.3.16): k {list(KS)}, "
               f"{N_GROUPS} gruppi da problemi distinti, FPR obiettivo {self.target}")  # fmt: skip
        for c in self.configs:
            for model in self.models:
                name = f"{c.label} ({c.method} {c.config_hash}) {model}"
                neg = dev_negatives(self.store, c, model)
                if neg is None:
                    self.w(f"## {name}: MISSING dev negatives (neg_human L1/L2, neg_integration)")
                    ok = False
                    continue
                ok &= self._verify_identity(name, c, model, neg)
                above, total = self._verify_halves(name, c, neg)
                self.warnings += above
                self.comparisons += total
                full = self.thresholds(votes(neg, positives=False), c.method)
                again = self.thresholds(votes(neg, positives=False), c.method)
                same = json.dumps(full, sort_keys=True) == json.dumps(again, sort_keys=True)
                self.w(f"## {name}: determinism (two runs, same thresholds): "
                       f"{'OK' if same else 'FAIL'}")  # fmt: skip
                ok &= same
                self.w(f"## {name}: τ_k on all dev negatives vs theoretical score >= "
                       f"{THEORETICAL:g}")  # fmt: skip
                self.w(f"  {'k':>3}{'τ_k':>10}{'FPR dev':>10}{'FPR at 2':>10}{'problems':>10}")
                for k, t in full.items():
                    self.w(f"  {k:>3}{t['threshold']:>10.3f}{t['achieved_fpr']:>10.4f}"
                           f"{t['theoretical_fpr']:>10.4f}{t['n_problems']:>10}")  # fmt: skip
                ok &= self._verify_tpr(name, c, model, full, subjects)
        self.w("")
        self.w(f"## split halves: FPR above the limit in {self.warnings} of {self.comparisons} "
               "comparisons (informative: the scores are discrete and τ_k from 1,000 groups of "
               "one half is noisy; about 5% of the comparisons are expected above a "
               "2σ limit)")  # fmt: skip
        self.w(f"## TPR decreasing in k on attacked rows: {self.tpr_warnings} (WARN, not "
               "blocking: change made after the FAIL of P6_aggregated_dev.txt, thresholds and "
               "results unchanged)")  # fmt: skip
        self.w(f"## result: {'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'} (blocking: "
               "k = 1 identity, determinism, TPR not decreasing in k beyond 2σ without "
               "attack)")  # fmt: skip
        return ok

    def _verify_identity(self, name: str, c: Config, model: str, neg: pd.DataFrame) -> bool:
        """Checks the k = 1 identity on the dev negatives and on the L1 and L2 dev positives.

        Args:
            name: Name of the configuration and model, as printed in the report.
            c: Configuration of the cell (method, hash and label).
            model: Identifier of the generator model.
            neg: L1+L2 human dev negatives (``dev_negatives``).

        Returns:
            ``True`` if no row differs.
        """
        tables = [("dev negatives", neg)]
        for lv in ("L1", "L2"):
            t = _det(self.store, c, model, "positives", lv, "dev")
            if t is not None:
                tables.append((f"positives {lv}", t))
        good = True
        for what, t in tables:
            r = identity(t)
            state = "OK" if r["mismatch"] == 0 else "FAIL"
            good &= state == "OK"
            self.w(f"## {name}: k = 1 identity on {what}: {int(r['n'])} rows, "
                   f"{int(r['mismatch'])} mismatches, max |Δ| {r['max_diff']:.2e} "
                   f"{state}")  # fmt: skip
        return good

    def _verify_halves(self, name: str, c: Config, neg: pd.DataFrame) -> tuple[int, int]:
        """Calibrates τ_k on one half of the problems and measures the FPR on the other.

        Args:
            name: Name of the configuration and model, as printed in the report.
            c: Configuration of the cell (method, hash and label).
            neg: L1+L2 human dev negatives (``dev_negatives``).

        Returns:
            The comparisons above the limit and all the comparisons.
        """
        from bench.metrics.stats import wilson

        pool = votes(neg, positives=False)
        half = np.array([half_of(self.seed, k) for k in pool["problem_key"]])
        parts = (pool[half == 0], pool[half == 1])
        self.w(f"## {name}: split halves of the dev negatives by problem "
               f"({parts[0]['problem_key'].nunique()} / {parts[1]['problem_key'].nunique()} "
               "problems): τ_k on one half, FPR on the other; limit = target + 2σ with the noise "
               "of the calibration and of the measurement, σ² = t(1-t)(1/n_cal + 1/n_out), "
               "n = min(groups, rows of the half); per level: Wilson with n = groups (too "
               "narrow: the groups reuse the same problems) and with n = distinct problems "
               "(conservative)")  # fmt: skip
        self.w(f"  {'k':>3}{'cal':>5}{'τ_k':>10}{'FPR other':>11}{'Wilson':>20}{'limit':>9}"
               f"{'check':>8}")  # fmt: skip
        self.w(f"  {'':>8}{'level':>18}{'FPR':>11}{'Wilson n=groups':>20}"
               f"{'Wilson n=problems':>20}")  # fmt: skip
        above = total = 0
        for k in KS:
            seed = seed_for(self.seed, c.method, DEV_LEVEL, k)
            for i, (cal, other) in enumerate((parts, parts[::-1])):
                t = threshold_for(cal, k, seed, self.target)
                hits = hits_at(other, k, seed, t["threshold"]) if t else None
                if t is None or hits is None:
                    self.w(f"  {k:>3}{'AB'[i]:>5}  not enough problems")
                    continue
                fp = int(hits.sum())
                lo, hi = wilson(fp, hits.size)
                limit = half_limit(self.target, min(N_GROUPS, len(cal)), min(N_GROUPS, len(other)))
                passed = fp / hits.size <= limit
                above += 0 if passed else 1
                total += 1
                self.w(f"  {k:>3}{'AB'[i]:>5}{t['threshold']:>10.3f}{fp / hits.size:>11.4f}"
                       f"{f'[{lo:.4f}, {hi:.4f}]':>20}{limit:>9.4f}"
                       f"{'OK' if passed else 'WARN':>8}")  # fmt: skip
                self._half_levels(other, k, seed, t["threshold"])
        return above, total

    def _half_levels(self, other: pd.DataFrame, k: int, seed: int, tau: float) -> None:
        """Reports the FPR of the measurement half by level (L1 natives, L2 natives, integration).

        The groups are drawn inside the level and use the same τ_k; the lines are always in the log
        (v1.3.16).

        Args:
            other: Votes per row of the measurement half, with the ``part`` column.
            k: Group size.
            seed: Value of ``seed_for`` for the method, the level and k.
            tau: Threshold τ_k of the calibration half.
        """
        from bench.metrics.stats import wilson

        if "part" not in other.columns:
            return
        for part in sorted(set(other["part"])):
            sub = other[other["part"] == part]
            hits = hits_at(sub, k, seed, tau)
            if hits is None:
                self.w(f"  {'':>8}{part:>18}  not enough problems "
                       f"({sub['problem_key'].nunique()})")  # fmt: skip
                continue
            fp = int(hits.sum())
            lo, hi = wilson(fp, hits.size)
            n_problems = int(sub["problem_key"].nunique())
            plo, phi = problem_wilson(fp / hits.size, n_problems)
            self.w(f"  {'':>8}{part:>18}{fp / hits.size:>11.4f}{f'[{lo:.4f}, {hi:.4f}]':>20}"
                   f"{f'[{plo:.4f}, {phi:.4f}]':>20}  rows {len(sub)}, "
                   f"problems {n_problems}")  # fmt: skip

    def _verify_tpr(self, name: str, c: Config, model: str, full: dict[int, dict[str, float]],
                    subjects: Subjects) -> bool:  # fmt: skip
        """Checks that the TPR does not decrease in k: blocking without attack, WARN with an attack.

        With an attack that removes almost all the signal (``mcss`` under T2.5, TPR ≈ 0.07) there is
        nothing to accumulate and, with about 50 problems on L2, the 1,000 groups at large k reuse
        the same problems: the 2σ with n = groups is underestimated. Change made after the FAIL of
        ``P6_aggregated_dev.txt`` (decision of the user, v1.3.16); it changes neither thresholds nor
        results. Below every row: rows, distinct problems, mean score per k and the largest drop
        with the 2σ for n = groups and for n = problems.

        Args:
            name: Name of the configuration and model, as printed in the report.
            c: Configuration of the cell (method, hash and label).
            model: Identifier of the generator model.
            full: τ_k on all the dev negatives, per k.
            subjects: (label, subject) of the attacked cells.

        Returns:
            ``True`` if the TPR without attack never decreases.
        """
        good = True
        self.w(f"## {name}: TPR of the dev positives at τ_k (must not decrease in k; blocking "
               "without attack, WARN with an attack)")  # fmt: skip
        for level in ("L1", "L2"):
            for label, table in conditions(self.store, c, model, level, "dev", subjects):
                if table is None:
                    self.w(f"  {level} {label:<34} no detection")
                    continue
                pool = votes(table, positives=True)
                n_problems = int(pool["problem_key"].nunique())
                vals, means = [], []
                for k, t in full.items():
                    s = group_scores(pool, k, seed_for(self.seed, c.method, level, k))
                    vals.append(math.nan if s is None else float((s >= t["threshold"]).mean()))
                    means.append("-" if s is None else mean_score(s))
                finite = [v for v in vals if not math.isnan(v)]
                mono = all(not decreases(a, b) for a, b in itertools.pairwise(finite))
                if label == "no attack":
                    good &= mono
                    state = "OK" if mono else "FAIL (decreasing)"
                else:
                    self.tpr_warnings += 0 if mono else 1
                    state = "OK" if mono else "WARN (decreasing, attacked: not blocking)"
                cells = "".join(f"{v:>8.3f}" for v in vals)
                self.w(f"  {level} {label:<34}{cells}  {state}")
                drop, s_groups, s_problems = worst_drop(vals, N_GROUPS, n_problems)
                self.w(f"  {'':>4}rows {len(pool)}, problems {n_problems}; mean score_k "
                       f"{' '.join(means)}; largest drop {drop:.3f}, 2σ groups {s_groups:.3f}, "
                       f"2σ problems {s_problems:.3f}")  # fmt: skip
        return good

    def calibrate_all(self, commit: str | None) -> list[tuple[Path, dict[str, Any]]]:
        """Computes τ_k of every configuration and model and prepares the threshold files.

        Args:
            commit: Commit of wm-bench recorded in the files (``None`` if unknown).

        Returns:
            (path, content) of every file to write; nothing is written here.

        Raises:
            SystemExit: If the dev negatives of a cell are missing.
        """
        from bench.hpo.posthoc_freeze import aggregated_path

        out = []
        for c in self.configs:
            for model in self.models:
                neg = dev_negatives(self.store, c, model)
                if neg is None:
                    raise SystemExit(f"{c.label} {model}: missing dev negatives")
                found = self.thresholds(votes(neg, positives=False), c.method)
                above, total = self._verify_halves(f"{c.label} ({c.method} {c.config_hash}) "
                                                   f"{model}", c, neg)  # fmt: skip
                self.w(f"## split halves: FPR above the limit in {above} of {total} comparisons "
                       "(informative, not blocking)")  # fmt: skip
                data = {
                    "method": c.method, "label": c.label, "config_hash": c.config_hash,
                    "model_id": model, "language": LANGUAGE, "levels": ["L1", "L2"],
                    "target_fpr": self.target, "n_groups": N_GROUPS, "ks": list(KS),
                    "seed": "derive_seed(global_seed, 'aggregate', method, 'L1L2', str(k))",
                    "negatives": "L1_native + L2_native + integration_L1L2 (dev)",
                    "wm_bench_commit": commit,
                    "created_at": datetime.now(UTC).isoformat(),
                    "k": {str(k): v for k, v in found.items()},
                }  # fmt: skip
                path = self.store.root / aggregated_path(c.method, model, c.config_hash)
                out.append((path, data))
                self.w(f"## {c.label} {model}: " + ", ".join(
                    f"k={k} τ={v['threshold']:.3f} (FPR {v['achieved_fpr']:.4f})"
                    for k, v in found.items()))  # fmt: skip
        return out

    def evaluate(
        self, levels: Sequence[str], split: str, thresholds: dict[tuple[str, str, str], Any]
    ) -> pd.DataFrame:
        """Measures TPR@τ_k of every condition and the FPR of the human negatives of the same split.

        Args:
            levels: Data levels to measure.
            split: Data split (``dev`` or ``test``).
            thresholds: Threshold files by (method, model, hash) (``load_thresholds``).

        Returns:
            One row per cell, condition and k, with the Wilson and bootstrap intervals.
        """
        rows = []
        subjects = attack_subjects()
        for c in self.configs:
            for model in self.models:
                thr = thresholds[(c.method, model, c.config_hash)]["k"]
                for level in levels:
                    neg = _det(self.store, c, model, "neg_human", level, split)
                    neg_pool = votes(neg, positives=False) if neg is not None else None
                    for label, table in conditions(self.store, c, model, level, split, subjects):
                        if table is None:
                            continue
                        pool = votes(table, positives=True)
                        for k_text, t in thr.items():
                            k, tau = int(k_text), float(t["threshold"])
                            seed = seed_for(self.seed, c.method, level, k)
                            hits = hits_at(pool, k, seed, tau)
                            if hits is None:
                                continue
                            tpr = rate(hits, boot_seed(self.seed, c.method, c.config_hash, model,
                                                       level, label, str(k)))  # fmt: skip
                            fp = (hits_at(neg_pool, k, seed, tau)
                                  if neg_pool is not None else None)  # fmt: skip
                            fpr = rate(fp if fp is not None else np.array([]),
                                       boot_seed(self.seed, c.method, c.config_hash, model, level,
                                                 "neg_human", str(k)))  # fmt: skip
                            n_pos = int(pool["problem_key"].nunique())
                            n_neg = (int(neg_pool["problem_key"].nunique())
                                     if neg_pool is not None else 0)  # fmt: skip
                            tlo, thi = problem_wilson(tpr["value"], n_pos)
                            flo, fhi = (problem_wilson(fpr["value"], n_neg) if n_neg
                                        else (math.nan, math.nan))  # fmt: skip
                            rows.append({
                                "method": c.method, "label": c.label, "config_hash": c.config_hash,
                                "model_id": model, "level": level, "split": split,
                                "condition": label, "k": k, "threshold": tau,
                                "threshold_from": "L1L2 dev",
                                "tpr": tpr["value"], "n_groups": tpr["n"],
                                "tpr_wilson_low": tpr["wilson_low"],
                                "tpr_wilson_high": tpr["wilson_high"],
                                "tpr_boot_low": tpr["boot_low"], "tpr_boot_high": tpr["boot_high"],
                                "fpr": fpr["value"], "fpr_wilson_low": fpr["wilson_low"],
                                "fpr_wilson_high": fpr["wilson_high"],
                                "fpr_boot_low": fpr["boot_low"], "fpr_boot_high": fpr["boot_high"],
                                "n_problems": n_pos,
                                "tpr_wilson_low_problems": tlo, "tpr_wilson_high_problems": thi,
                                "fpr_negatives": f"neg_human {level} {split}",
                                "n_neg_rows": 0 if neg_pool is None else len(neg_pool),
                                "n_neg_problems": n_neg,
                                "fpr_wilson_low_problems": flo, "fpr_wilson_high_problems": fhi,
                            })  # fmt: skip
        return pd.DataFrame(rows)


def evaluate_lines(frame: pd.DataFrame) -> list[str]:
    """Returns the report table: TPR (Wilson, bootstrap) and FPR per k, then the FPR by level.

    Args:
        frame: Rows of ``Aggregated.evaluate``.
    """
    out = ["# rilevazione aggregata (§5.10): TPR@τ_k e FPR dei negativi umani della stessa parte;"
           " τ_k dai negativi di sviluppo L1+L2 (ClassEval/L3: nessuna parte di sviluppo, τ_k di"
           " L1+L2 dev, dichiarato)"]  # fmt: skip
    if frame.empty:
        return [*out, "  no cells"]
    out.append(f"  {'config':<16}{'model':<22}{'level':<6}{'condition':<34}{'k':>3}{'TPR':>8}"
               f"{'Wilson':>18}{'bootstrap':>18}{'FPR':>8}{'groups':>8}")  # fmt: skip
    for r in frame.itertuples():
        out.append(f"  {r.label:<16}{r.model_id:<22}{r.level:<6}{r.condition:<34}{r.k:>3}"
                   f"{r.tpr:>8.3f}{f'[{r.tpr_wilson_low:.3f}, {r.tpr_wilson_high:.3f}]':>18}"
                   f"{f'[{r.tpr_boot_low:.3f}, {r.tpr_boot_high:.3f}]':>18}{r.fpr:>8.4f}"
                   f"{r.n_groups:>8}")  # fmt: skip
    return out + fpr_lines(frame)


def fpr_lines(frame: pd.DataFrame) -> list[str]:
    """Returns the table of the FPR of the aggregated detection **by level**.

    There is a single τ_k from L1+L2 dev and no threshold per level. The table gives the Wilson
    interval with n = groups (too narrow: the groups reuse the problems), with n = distinct
    problems, and the bootstrap by group (v1.3.16, to be reported this way in the thesis).

    Args:
        frame: Rows of ``Aggregated.evaluate``.
    """
    out = ["", "# FPR of the aggregated detection by level (single τ_k from L1+L2 dev; Wilson with "
           "n = groups is too narrow, Wilson with n = distinct problems is conservative)",
           f"  {'config':<16}{'model':<22}{'level':<6}{'k':>3}{'FPR':>8}{'Wilson groups':>18}"
           f"{'Wilson problems':>18}{'bootstrap':>18}{'rows':>7}{'problems':>9}"]  # fmt: skip
    cols = ["label", "model_id", "level", "k"]
    for r in frame.drop_duplicates(cols).itertuples():
        if r.n_neg_problems == 0:
            out.append(f"  {r.label:<16}{r.model_id:<22}{r.level:<6}{r.k:>3}  no negatives")
            continue
        out.append(f"  {r.label:<16}{r.model_id:<22}{r.level:<6}{r.k:>3}{r.fpr:>8.4f}"
                   f"{f'[{r.fpr_wilson_low:.4f}, {r.fpr_wilson_high:.4f}]':>18}"
                   f"{f'[{r.fpr_wilson_low_problems:.4f}, {r.fpr_wilson_high_problems:.4f}]':>18}"
                   f"{f'[{r.fpr_boot_low:.4f}, {r.fpr_boot_high:.4f}]':>18}"
                   f"{r.n_neg_rows:>7}{r.n_neg_problems:>9}")  # fmt: skip
    return out


def registered_configs() -> list[Config]:
    """Returns the configurations of the registry ``configs/freeze/posthoc.yaml``."""
    from bench.hpo.posthoc_freeze import load_registry

    reg = load_registry()
    return [Config(m, h, label) for m, labels in reg.methods.items() for label, h in labels.items()]


def load_thresholds(store: Any, configs: Sequence[Config], models: Sequence[str], split: str
                    ) -> dict[tuple[str, str, str], dict[str, Any]]:  # fmt: skip
    """Returns the aggregated thresholds written by ``calibrate`` (frozen ones on the test split).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        configs: Configurations to aggregate.
        models: Identifiers of the generator models (the ``models`` of the configuration by
            default).
        split: Data split (``dev`` or ``test``).

    Raises:
        SystemExit: If on the test split a method is not frozen, if a file is missing, or if its
            sha256 differs from the freeze record.
    """
    from bench.hpo.freeze import load_freeze
    from bench.hpo.posthoc_freeze import aggregated_path

    out = {}
    for c in configs:
        record = load_freeze(store, c.method) if split == "test" else None
        if split == "test" and (record is None or record.library_commit is None):
            raise SystemExit(f"{c.method} is not frozen: no aggregated metrics on the test split")
        for model in models:
            rel = aggregated_path(c.method, model, c.config_hash)
            path = store.root / rel
            if not path.is_file():
                raise SystemExit(f"missing aggregated thresholds {rel}: run calibrate on dev")
            if record is not None and record.aggregated_sha256.get(rel) != sha256_file(path):
                raise SystemExit(f"{rel} is not the frozen file (sha256 differs from "
                                 f"freeze/{c.method}.json)")  # fmt: skip
            out[(c.method, model, c.config_hash)] = json.loads(path.read_text(encoding="utf-8"))
    return out


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parses the command line; Hydra overrides given after ``--models`` or ``--levels`` are moved.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("command", choices=("verify", "calibrate", "evaluate"))
    p.add_argument("--config", type=Config.parse, action="append", default=None,
                   help="method:hash:label (verify only; default: the registry)")  # fmt: skip
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--levels", nargs="+", default=["L1", "L2"])
    p.add_argument("--out", type=Path, help="evaluate: folder of aggregated_<level>.csv")
    p.add_argument("--report", type=Path, required=True, help="text report (never overwritten)")
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)
    # Hydra overrides (with «=») written after --models or --levels end up in those lists
    for name in ("models", "levels"):
        values = getattr(args, name) or []
        args.overrides += [v for v in values if "=" in v]
        kept = [v for v in values if "=" not in v]
        setattr(args, name, kept or (None if name == "models" else ["L1", "L2"]))
    return args


def write_new(path: Path, text: str) -> None:
    """Writes a new file; a file that already exists is not touched.

    Args:
        path: Destination; its parent folders are created.
        text: Text written as UTF-8 with LF line endings.

    Raises:
        FileExistsError: If the file already exists.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def main(argv: Sequence[str] | None = None, store: Any = None) -> int:
    """Runs the requested phase and writes the report; returns 0, or 1 on an error or failed check.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
        store: Artifact store (the one of ``paths.artifacts`` if ``None``).
    """
    args = parse_args(argv)
    if args.report.exists():
        print(f"[ERROR] {args.report} exists: not overwritten", file=sys.stderr)
        return 1
    if args.config and args.command != "verify":
        print("[ERROR] --config is only for verify: calibrate and evaluate use the registry",
              file=sys.stderr)  # fmt: skip
        return 1
    from bench.config.builder import load_experiment
    from bench.store.artifact_store import ArtifactStore

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    cfg = load_experiment([*paths, "stage=selftest", *args.overrides])
    store = store or ArtifactStore(Path(cfg.paths.artifacts))
    configs = args.config or registered_configs()
    models = args.models or list(cfg.models)
    agg = Aggregated(store, cfg.global_seed, cfg.detection.target_fpr, configs, models)
    status = 0
    if args.command == "verify":
        if args.split != "dev":
            print("[ERROR] verify runs on dev only", file=sys.stderr)
            return 1
        status = 0 if agg.verify() else 1
    elif args.command == "calibrate":
        status = _calibrate(agg, store, configs)
    else:
        if args.out is None:
            print("[ERROR] evaluate needs --out", file=sys.stderr)
            return 1
        frame = agg.evaluate(args.levels, args.split,
                             load_thresholds(store, configs, models, args.split))  # fmt: skip
        for level, part in frame.groupby("level") if not frame.empty else []:
            target = args.out / f"aggregated_{level}{'' if args.split == 'test' else '_dev'}.csv"
            write_new(target, part.to_csv(index=False))
            agg.w(f"[OK] {target}")
        agg.out = evaluate_lines(frame) + agg.out
    write_new(args.report, "\n".join(agg.out) + "\n")
    print(f"[{'OK' if status == 0 else 'FAIL'}] {args.report}")
    return status


def _calibrate(agg: Aggregated, store: Any, configs: Iterable[Config]) -> int:
    """Writes the aggregated thresholds of the ``calibrate`` phase; returns 0, or 1 on an error.

    Nothing is written if a method is already frozen or if a threshold file already exists.

    Args:
        agg: Shared state of the phases.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        configs: Configurations to aggregate.
    """
    from bench.hpo.freeze import load_freeze

    frozen = sorted({c.method for c in configs if load_freeze(store, c.method) is not None})
    if frozen:
        print(f"[ERROR] {frozen} already frozen: the aggregated thresholds are fixed",
              file=sys.stderr)  # fmt: skip
        return 1
    commit = None
    try:
        import subprocess

        git = ["git", "--no-optional-locks", "rev-parse", "HEAD"]
        commit = subprocess.run(git, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    written = agg.calibrate_all(commit)
    existing = [str(p) for p, _ in written if p.exists()]
    if existing:
        print(f"[ERROR] aggregated thresholds already exist (never overwritten): {existing}",
              file=sys.stderr)  # fmt: skip
        return 1
    for path, data in written:
        write_new(path, json.dumps(data, indent=2, sort_keys=True) + "\n")
        agg.w(f"[OK] {path} sha256 {sha256_file(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
