"""Oracle of SPEC §10.3: lines to generate of HumanEval+ and MBPP+ on the real files.

Attributes:
    TARGETS: Mean and standard deviation of the lines to generate required by the protocol
        (SPEC §10.3), per dataset.
    TOLERANCE: Allowed absolute difference from the targets (0.1).
"""

from __future__ import annotations

import statistics

import pytest

from bench.config.schema import ExperimentConfig
from bench.data.loaders.humanevalplus import HumanEvalPlusLoader
from bench.data.loaders.mbppplus import MbppPlusLoader
from bench.domain.enums import Language
from tests.integration.conftest import require

pytestmark = pytest.mark.data

TARGETS = {"humanevalplus": (5.1, 4.4), "mbppplus": (4.0, 3.7)}
TOLERANCE = 0.1


@pytest.mark.parametrize("dataset", sorted(TARGETS))
def test_loc_statistics_match_the_protocol(data_cfg: ExperimentConfig, dataset: str) -> None:
    """Checks the mean and standard deviation of the lines to generate of a dataset.

    Problems without a value count as 0 lines.

    Args:
        data_cfg: Real configuration.
        dataset: ``"humanevalplus"`` or ``"mbppplus"``.
    """
    spec = data_cfg.datasets[dataset]
    require(spec.file("data"), f"{dataset} file")
    loader_cls = HumanEvalPlusLoader if dataset == "humanevalplus" else MbppPlusLoader
    locs = [p.loc_to_generate or 0 for p in loader_cls(spec).load_problems(Language.PYTHON)]
    mean, std = statistics.fmean(locs), statistics.pstdev(locs)
    target_mean, target_std = TARGETS[dataset]
    assert abs(mean - target_mean) <= TOLERANCE, (mean, std)
    assert abs(std - target_std) <= TOLERANCE, (mean, std)
