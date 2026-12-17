"""Message length per method and ``message_accuracy_detected`` (ADR-017 §2).

See also §5.2 of ``PIPELINE_metodo.md``, the specification of the MultiMark library. On a synthetic
MCGMark-like table (12 bits) ``message_accuracy``, ``bit_accuracy`` and ``embedding_success_rate``
of the new ``_capacity`` match those of the old function, copied here as ``_capacity_legacy``;
``message_accuracy_detected`` is one more row. With 24 bits (``mcss``, ``multimark``) the length
comes from the adapter.

Attributes:
    Row: Metric row: name, value, interval, interval method, ``n``.
    LEGACY_MESSAGE_BITS: Message length of MCGMark, fixed before ADR-017.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest

from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError
from bench.metrics.stats import ratio_interval, wilson
from bench.metrics.uncertainty import ClusterBootstrap
from bench.pipeline.stages.metrics import MetricsStage
from bench.pipeline.stages.watermark import make_adapter

Row = tuple[str, float, tuple[float, float], str, int]
LEGACY_MESSAGE_BITS = 12


def _capacity_legacy(
    add: Callable[..., None], boot: Callable[[str], ClusterBootstrap], positives: pd.DataFrame
) -> None:
    """Copy of ``MetricsStage._capacity`` before ADR-017 (``MESSAGE_BITS = 12``).

    Args:
        add: Callback that records a metric row.
        boot: Cluster bootstrap of a metric, by name.
        positives: Detections of the marked samples.
    """
    bits = pd.to_numeric(positives["bits_correct"], errors="coerce").fillna(0)
    bits = bits.where(positives["status"] == "OK", 0)
    n = len(positives)
    full = int((bits == LEGACY_MESSAGE_BITS).sum())
    add("message_accuracy", full / n, wilson(full, n), "wilson", n)
    table = positives.assign(bit_frac=bits / LEGACY_MESSAGE_BITS)
    add(
        "bit_accuracy",
        float(table["bit_frac"].mean()),
        ratio_interval(
            table, "bit_frac", boot("bit_accuracy").seed, boot("bit_accuracy").n_resamples
        ),
        "cluster_bootstrap",
        n,
    )
    ok = int((positives["embed_status"] == "OK").sum())
    add("embedding_success_rate", ok / n, wilson(ok, n), "wilson", n)


def _boot(name: str) -> ClusterBootstrap:
    """Returns a small cluster bootstrap whose seed depends on the metric name.

    Args:
        name: Metric that uses the bootstrap.
    """
    return ClusterBootstrap(sum(map(ord, name)), n_resamples=200)


def _positives(n: int, bits: int, seed: int) -> pd.DataFrame:
    """Returns random detections with every status and number of correct bits.

    Args:
        n: How many detections to draw.
        bits: Message length.
        seed: Initial value of the random generator.
    """
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n):
        status = rng.choice(["OK"] * 8 + ["FAILED"])
        embed = rng.choice(["OK"] * 6 + ["PARTIAL", "FAILED"])
        correct = rng.choice([None, bits, bits, rng.randint(0, bits)])
        rows.append(
            {
                "problem_key": f"p{i % 17}",
                "status": status,
                "embed_status": embed,
                "score": rng.uniform(0, 12),
                "bits_correct": correct,
            }
        )
    return pd.DataFrame(rows)


def _run(fn: Callable[..., None], *args: Any) -> dict[str, Row]:
    """Runs a capacity function and returns its rows by metric name.

    Args:
        fn: Capacity function.
        *args: Arguments after the callback and the bootstrap.
    """
    rows: list[Row] = []
    fn(lambda *a: rows.append(a), _boot, *args)
    return {r[0]: r for r in rows}


def _same(a: Row, b: Row) -> bool:
    """Tells whether two rows are equal, with NaN equal to NaN and floats within 1e-12.

    Args:
        a: First row.
        b: Second row.
    """
    def eq(x: float, y: float) -> bool:
        """Tells whether two floats are equal, NaN included.

        Args:
            x: Number from the new row.
            y: Number from the legacy row.
        """
        return (math.isnan(x) and math.isnan(y)) or abs(x - y) <= 1e-12

    return (
        a[0] == b[0]
        and eq(a[1], b[1])
        and eq(a[2][0], b[2][0])
        and eq(a[2][1], b[2][1])
        and a[3:] == b[3:]
    )


@pytest.mark.parametrize("seed", range(5))
def test_mcgmark_capacity_is_unchanged(seed: int) -> None:
    """Checks that the 12-bit capacity rows are those of before, plus ``message_accuracy_detected``.

    Args:
        seed: Initial value of the random generator of the table.
    """
    positives = _positives(300, LEGACY_MESSAGE_BITS, seed)
    old = _run(_capacity_legacy, positives)
    new = _run(MetricsStage._capacity, positives, LEGACY_MESSAGE_BITS, 6.0)
    assert set(new) - {"message_accuracy_detected"} == set(old)
    for name, row in old.items():
        assert _same(new[name], row), name


def test_message_accuracy_detected_counts_only_the_detected() -> None:
    """Checks that ``message_accuracy_detected`` counts only the detected positives."""
    positives = pd.DataFrame(
        {
            "problem_key": ["a", "b", "c", "d", "e"],
            "status": ["OK", "OK", "OK", "OK", "FAILED"],
            "embed_status": ["OK", "OK", "PARTIAL", "FAILED", "OK"],
            "score": [9.0, 8.0, 7.0, 9.0, 9.0],
            "bits_correct": [24, 20, 24, 24, 24],
        }
    )
    rows = _run(MetricsStage._capacity, positives, 24, 7.5)
    # detected: a, b (c below the threshold, d with embedding FAILED, e with detection FAILED)
    name, value, ci, how, n = rows["message_accuracy_detected"]
    assert (value, n, how) == (0.5, 2, "wilson") and ci == wilson(1, 2)
    assert rows["message_accuracy"][1] == pytest.approx(3 / 5) and rows["message_accuracy"][4] == 5
    assert rows["bit_accuracy"][1] == pytest.approx((24 + 20 + 24 + 24 + 0) / 24 / 5)
    # nothing detected: the metric is not defined and is not emitted (I7)
    assert "message_accuracy_detected" not in _run(MetricsStage._capacity, positives, 24, 100.0)


def test_message_bits_come_from_the_adapter(cfg: ExperimentConfig) -> None:
    """Checks that the message length comes from the adapter and is required.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    stage = MetricsStage(cfg)
    assert stage._message_bits("mcgmark") == 12
    assert make_adapter(cfg, "stone").message_bits is None
    stage._adapters["fake"] = type("Fake", (), {"message_bits": None})()
    with pytest.raises(ConfigError, match="message_bits"):
        stage._message_bits("fake")
