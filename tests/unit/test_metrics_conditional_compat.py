"""``conditional_preservation`` for every ``CodeEmbedder`` (ADR-017 §4).

See also §5.4 of ``PIPELINE_metodo.md``, the specification of the MultiMark library. The condition
moves from ``method == "acw"`` to ``isinstance(adapter, CodeEmbedder)``. Among the existing methods
the only ``CodeEmbedder`` is ACW, so the metric appears in exactly the same cells as before; the ACW
value on the fake chain stays the same (``test_metrics_compat.py``). The new post-hoc methods
(``mcss``, ``multimark``) get it (``test_posthoc_smoke.py``).

Attributes:
    EXISTING: The five methods of the benchmark.
"""

from __future__ import annotations

import pytest

from bench.config.schema import ExperimentConfig
from bench.pipeline.stages.metrics import MetricsStage

EXISTING = ("sweet", "acw", "stone", "promptmark", "mcgmark")


@pytest.mark.parametrize("method", EXISTING)
def test_same_methods_as_before(cfg: ExperimentConfig, method: str) -> None:
    """Checks that among the existing methods only ACW is post-hoc, as before.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        method: Name of one of the five existing methods.
    """
    assert MetricsStage(cfg)._post_hoc(method) == (method == "acw")
