"""ADR-017 §7: the imperceptibility stages in the HPO sweep.

Without ``hpo.grid`` the cells are those of before (the same as when the stages were not part of the
sweep); with ``hpo.grid`` only the candidates of the grid on the dev cells are added, the default
stays the default cell (``config_hash = None``) and the test cells do not change.

Attributes:
    BASE: Overrides shared by every planning: L1 and L2, dev and test, ``paths=local``.
    STAGES: Imperceptibility stages with the overrides each one needs.
    POSTHOC: Post-hoc methods, whose test split is protected by the freeze (P6, ADR-019).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bench.config.builder import load_experiment
from bench.hpo.grid import resolve, sweep_hashes
from bench.methods.base import MethodAdapter
from bench.pipeline.stage import CellPlanner
from bench.pipeline.stages.imperceptibility import (
    AdversarialLogregStage,
    AdversarialUnixcoderStage,
    ImperceptibilityMetricsStage,
    PerplexityStage,
)
from bench.pipeline.stages.watermark import make_adapter

BASE = ["stage=metrics_imperceptibility", "levels=[L1,L2]", "splits=[dev,test]", "paths=local",
        "hpo.use_selected=false"]  # fmt: skip
STAGES = [
    (PerplexityStage, ["execution.sources=[llm_baseline,llm_watermarked,baseline_twin]"]),
    (AdversarialLogregStage, []),
    (AdversarialUnixcoderStage, []),
    (ImperceptibilityMetricsStage, []),
]


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Sets a temporary ``paths=local`` root, a fake Sourcery token and a fake source commit.

    Args:
        monkeypatch: Pytest fixture used to set the environment and the commit of the methods.
        tmp_path: Temporary directory of the test.
    """
    monkeypatch.setenv("WMB_LOCAL_ROOT", str(tmp_path / "wmb"))
    monkeypatch.setenv("SOURCERY_TOKEN", "fake-token-for-tests")
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: "e" * 40)


POSTHOC = ("mcss", "multimark")


def _cells(stage: type, *overrides: str) -> list:  # type: ignore[type-arg]
    """Returns the cells of the stage; for the post-hoc methods of the registry only the dev ones.

    Their test cells without a freeze are refused (``test_posthoc_test_cells_are_refused``).

    Args:
        stage: Class of the imperceptibility stage whose cells are listed.
        *overrides: Overrides added to ``BASE``.
    """
    split = ["splits=[dev]"] if any(f"methods=[{m}]" in overrides for m in POSTHOC) else []
    return CellPlanner(load_experiment([*BASE, *split, *overrides])).cells_for(stage)


@pytest.mark.parametrize(("stage", "extra"), STAGES)
@pytest.mark.parametrize(
    ("method", "languages"),
    [("multimark", "[python]"), ("stone", "[python,java]"), ("mcgmark", "[python]")],
)
def test_without_grid_nothing_changes(
    stage: type, extra: list[str], method: str, languages: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that without ``hpo.grid``, or without sweep roles, the cells do not change.

    Args:
        stage: Imperceptibility stage planned.
        extra: Overrides needed by that stage.
        method: Watermarking method planned.
        languages: Override value of ``languages`` for that method.
        monkeypatch: Pytest fixture used to remove the sweep roles of the stage.
    """
    common = [f"methods=[{method}]", f"languages={languages}", *extra]
    now = _cells(stage, *common)
    monkeypatch.setattr(stage, "sweep_roles", ())  # as before ADR-017 §7
    before = _cells(stage, *common)
    assert now == before and all(c.config_hash is None for c in now)
    # with hpo.grid but without taking part in the sweep: still the same cells
    assert _cells(stage, *common, f"hpo.grid={method}") == before


@pytest.mark.parametrize(("stage", "extra"), STAGES)
@pytest.mark.parametrize(
    ("method", "languages"),
    [("multimark", "[python]"), ("stone", "[python,java]"), ("mcgmark", "[python]")],
)
def test_grid_adds_only_dev_candidates(
    stage: type, extra: list[str], method: str, languages: str
) -> None:
    """Checks that ``hpo.grid`` adds only the dev candidates, other than the default configuration.

    Args:
        stage: Imperceptibility stage planned.
        extra: Overrides needed by that stage.
        method: Watermarking method planned.
        languages: Override value of ``languages`` for that method.
    """
    common = [f"methods=[{method}]", f"languages={languages}", *extra]
    plain = _cells(stage, *common)
    swept = _cells(stage, *common, f"hpo.grid={method}")
    assert {c for c in swept if c.config_hash is None} <= set(plain)
    assert {c for c in plain if c.split == "test"} <= set(swept)  # test unchanged
    assert {c for c in plain if c.method is None} <= set(swept)  # baseline of the perplexity
    added = [c for c in swept if c not in plain]
    assert added and all(c.split == "dev" and c.config_hash for c in added)
    if stage is PerplexityStage:
        assert all(c.source == "llm_watermarked" for c in added)
    cfg = load_experiment([*BASE, *common])
    default = resolve(cfg, make_adapter(cfg, method), None)[1]
    assert {c.config_hash for c in added} == set(sweep_hashes(cfg, method, ("candidate",))) - {
        default
    }
    if default in sweep_hashes(cfg, method, ("candidate",)):  # the default cell stays
        assert set(plain) <= set(swept)


@pytest.mark.parametrize(("stage", "extra"), STAGES)
def test_posthoc_test_cells_are_refused(stage: type, extra: list[str]) -> None:
    """Checks that the ``multimark`` test cells are not planned without a freeze, or with the grid.

    P6 (ADR-019); before, they were the default cells without hash.

    Args:
        stage: Imperceptibility stage planned.
        extra: Overrides needed by that stage.
    """
    from bench.domain.errors import ConfigError

    common = ["methods=[multimark]", "languages=[python]", *extra]
    for more in ([], ["hpo.grid=multimark"]):
        with pytest.raises(ConfigError, match="P6 freeze check"):
            CellPlanner(load_experiment([*BASE, *common, *more])).cells_for(stage)
