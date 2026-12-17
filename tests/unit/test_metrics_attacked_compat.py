"""Capacity under attack and wrong attributions (ADR-017 §3; ``PIPELINE_metodo.md`` §5.3).

``PIPELINE_metodo.md`` is the specification of the MultiMark library.
``wrong_attribution_rate_<name>`` is checked on synthetic tables: only the positives detected with
the secondary score, comparison of ``extra["best_<name>"]`` with the expected message of the sample,
Wilson; no row for the methods without ``best_<name>`` (all the existing ones). That the existing
metrics of an attacked MCGMark cell do not change is checked by ``test_metrics_compat.py`` (chain
with T1.5).

Attributes:
    Row: Metric row: name, value, interval, interval method, ``n``.
    CELL: Dev cell of the fake method.
"""

from __future__ import annotations

import json
from typing import Any, ClassVar

import pandas as pd

from bench.config.schema import ExperimentConfig
from bench.domain.models import ThresholdSet
from bench.metrics.stats import wilson
from bench.pipeline.stage import Cell
from bench.pipeline.stages.metrics import MetricsStage

Row = tuple[str, float, tuple[float, float], str, int]
CELL = Cell(method="fake", model_id="m", level="L1", language="python", split="dev")


class FakeRegistryAdapter:
    """Adapter with secondary registry scores (as ``mcss``/``multimark``).

    Attributes:
        secondary_scores: Column of every secondary score, by name.
    """

    secondary_scores: ClassVar[dict[str, str]] = {
        "nreg16": "score_nreg16",
        "nreg1024": "score_nreg1024",
        "decode": "score_decode",
    }

    def secondary_score(self, name: str, extra: dict[str, Any]) -> float | None:
        """Returns the secondary score read from ``extra``, ``None`` if missing.

        Args:
            name: Secondary score.
            extra: Decoded JSON of the ``extra_json`` column.
        """
        value = extra.get(self.secondary_scores[name])
        return None if value is None else float(value)


def _thresholds(**secondary: float) -> ThresholdSet:
    """Returns a threshold set with these secondary thresholds.

    Args:
        **secondary: Threshold of every secondary score.
    """
    return ThresholdSet.model_construct(
        threshold=1.0, secondary={k: {"threshold": v} for k, v in secondary.items()}
    )


def _tables(extras: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns positives and samples with one OK detection per ``extra`` and an all-zero message.

    Args:
        extras: ``extra`` of every detection.
    """
    ids = [f"s{i}" for i in range(len(extras))]
    positives = pd.DataFrame(
        {
            "sample_id": ids,
            "status": ["OK"] * len(ids),
            "embed_status": ["OK"] * len(ids),
            "score": [5.0] * len(ids),
            "extra_json": [json.dumps(e) for e in extras],
        }
    )
    samples = pd.DataFrame({"sample_id": ids, "expected_message": ["0" * 24] * len(ids)})
    return positives, samples


def _run(stage: MetricsStage, positives: pd.DataFrame, samples: pd.DataFrame, th: Any) -> dict:
    """Runs ``_wrong_attribution`` on the fake cell and returns its rows by metric name.

    Args:
        stage: ``MetricsStage`` with the fake adapter.
        positives: Detections of the marked samples.
        samples: Samples with the expected message.
        th: Threshold set.
    """
    rows: list[Row] = []
    stage._wrong_attribution(CELL, lambda *a: rows.append(a), positives, samples, th)
    return {r[0]: r for r in rows}


def test_wrong_attribution_counts_detected_with_a_wrong_best(cfg: ExperimentConfig) -> None:
    """Checks that the rate counts the detected positives whose best message is wrong.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    stage = MetricsStage(cfg)
    stage._adapters["fake"] = FakeRegistryAdapter()
    right, wrong = "0" * 24, "1" * 24
    extras = [
        {"score_nreg16": 9.0, "best_nreg16": right, "score_nreg1024": 9.0, "best_nreg1024": right},
        {"score_nreg16": 9.0, "best_nreg16": wrong, "score_nreg1024": 9.0, "best_nreg1024": wrong},
        {"score_nreg16": 9.0, "best_nreg16": wrong, "score_nreg1024": 2.0, "best_nreg1024": wrong},
        {"score_nreg16": 1.0, "best_nreg16": wrong, "score_nreg1024": 1.0, "best_nreg1024": wrong},
    ]
    positives, samples = _tables(extras)
    rows = _run(stage, positives, samples, _thresholds(nreg16=5.0, nreg1024=5.0, decode=0.5))
    # nreg16: detected s0, s1, s2 → 2 wrong out of 3; nreg1024: detected s0, s1 → 1 out of 2
    assert rows["wrong_attribution_rate_nreg16"][1:] == (2 / 3, wilson(2, 3), "wilson", 3)
    assert rows["wrong_attribution_rate_nreg1024"][1:] == (1 / 2, wilson(1, 2), "wilson", 2)
    assert "wrong_attribution_rate_decode" not in rows  # no best_decode
    # nothing detected: no row (I7)
    assert _run(stage, positives, samples, _thresholds(nreg16=99, nreg1024=99, decode=9)) == {}


def test_no_rows_for_methods_without_best_messages(cfg: ExperimentConfig) -> None:
    """Checks that the existing methods, without best messages, get no rows.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    stage = MetricsStage(cfg)
    positives, samples = _tables([{"z_nonsyntax": 3.0}, {}])
    rows: list[Row] = []
    for method in ("mcgmark", "stone", "sweet", "acw", "promptmark"):
        cell = Cell(method=method, model_id="m", level="L1", language="python", split="dev")
        stage._wrong_attribution(cell, rows.append, positives, samples, None)  # type: ignore[arg-type]
    assert rows == []
