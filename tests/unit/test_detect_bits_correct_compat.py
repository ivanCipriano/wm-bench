"""``Detector.bits_correct`` (ADR-017 §1; ``PIPELINE_metodo.md`` §5.1).

``PIPELINE_metodo.md`` is the specification of the MultiMark library. The computation of
``bits_correct`` moves from ``detect.py::_bits_correct`` to the adapter. For the existing methods,
which do not override it, the value must stay the same: on 1,000 random ``WorkerResult`` (``extra``
without ``bits_correct``) the new one matches the old function, copied here as
``_bits_correct_legacy``.

Attributes:
    EXISTING: The five methods of the benchmark.
"""

from __future__ import annotations

import random
from typing import Any

import pytest
from bench_contracts import WorkerResult

from bench.config.schema import ExperimentConfig
from bench.methods.base import Detector
from bench.pipeline.stages.watermark import make_adapter

EXISTING = ("sweet", "acw", "stone", "promptmark", "mcgmark")


def _bits_correct_legacy(result: Any) -> int | None:
    """Copy of ``detect.py::_bits_correct`` before ADR-017.

    Args:
        result: Worker output to convert.

    Returns:
        The integer score, or ``None`` without decoded message or score.
    """
    if result.decoded_message is None or result.score is None:
        return None
    return int(result.score)


def _random_results(n: int, seed: int = 20261116) -> list[WorkerResult]:
    """Returns random worker results with every status, score, message and ``extra`` kind.

    Args:
        n: How many results to draw.
        seed: Initial value of the random generator.
    """
    rng = random.Random(seed)
    out = []
    for i in range(n):
        score = rng.choice([None, 0.0, 12.0, rng.uniform(-50, 50), float(rng.randint(0, 12))])
        message = rng.choice([None, "", "0" * 12, "".join(rng.choice("01") for _ in range(12))])
        extra = rng.choice([{}, {"z": 1.5}, {"n_embedded": rng.randint(0, 99)}])
        out.append(
            WorkerResult(
                item_id=f"i{i}",
                sample_index=None,
                status=rng.choice(["OK", "FAILED", "NOT_APPLICABLE"]),
                raw_output=None,
                code=None,
                score=score,
                native_decision=rng.choice([None, True, False]),
                decoded_message=message,
                extra=extra,
            )
        )
    return out


@pytest.mark.parametrize("method", EXISTING)
def test_existing_methods_keep_the_old_bits_correct(cfg: ExperimentConfig, method: str) -> None:
    """Checks that the existing methods give the same ``bits_correct`` as before.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        method: Name of one of the five existing methods.
    """
    adapter = make_adapter(cfg, method)
    assert isinstance(adapter, Detector)
    assert type(adapter).bits_correct is Detector.bits_correct  # none overrides it
    results = _random_results(1000)
    assert sum(r.decoded_message is not None and r.score is not None for r in results) > 300
    for result in results:
        assert adapter.bits_correct(result) == _bits_correct_legacy(result)
