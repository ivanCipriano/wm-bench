"""ADR-017 §5: ``MetricsStage`` in the HPO sweep.

Without ``hpo.grid`` the cells are those of before; with ``hpo.grid`` only the candidates of the
requested grid are added, the default point stays the default cell (``config_hash = None``: same
key, same seeds), and the test cells are not expanded. ADR-017 §6: the same for the attacked dev
cells in the stages ``attack``, ``execute`` (``source=attacked``), ``detect`` and ``metrics``.

Attributes:
    BASE: Overrides shared by every planning: L1 and L2, dev and test, ``paths=local``.
    POSTHOC: Post-hoc methods, whose test split is protected by the freeze (P6, ADR-019).
    ATTACK_STAGES: Stages with attacked cells, with the overrides each one needs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bench.config.builder import load_experiment
from bench.methods.base import MethodAdapter
from bench.pipeline.stage import CellPlanner
from bench.pipeline.stages.attack import AttackStage
from bench.pipeline.stages.detect import DetectStage
from bench.pipeline.stages.execute import ExecuteStage
from bench.pipeline.stages.metrics import MetricsStage

BASE = ["stage=metrics", "levels=[L1,L2]", "splits=[dev,test]", "paths=local"]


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
    """Returns the cells of the stage; with a post-hoc method of the registry only the dev ones.

    Their test cells without a freeze are refused (``test_posthoc_test_cells_are_refused``).

    Args:
        stage: Class of the stage whose cells are listed.
        *overrides: Overrides added to ``BASE``.
    """
    methods = next((o for o in overrides if o.startswith("methods=")), "")
    split = ["splits=[dev]"] if any(m in methods for m in POSTHOC) else []
    cfg = load_experiment([*BASE, "hpo.use_selected=false", *split, *overrides])
    return CellPlanner(cfg).cells_for(stage)


@pytest.mark.parametrize(
    ("method", "languages"),
    [("multimark", "[python]"), ("stone", "[python,java]"), ("mcgmark", "[python]")],
)
def test_metrics_sweep_adds_only_candidates(method: str, languages: str) -> None:
    """Checks that the metrics sweep adds only the dev candidates, other than the default.

    Args:
        method: Watermarking method planned.
        languages: Override value of ``languages`` for that method.
    """
    common = [f"methods=[{method}]", f"languages={languages}"]
    plain = _cells(MetricsStage, *common)
    swept = _cells(MetricsStage, *common, f"hpo.grid={method}")
    assert all(c.config_hash is None for c in plain)
    # cells without hash: only those of before (the default if it is a grid point, the test split)
    assert {c for c in swept if c.config_hash is None} <= set(plain)
    assert {c for c in plain if c.split == "test"} <= set(swept)
    extra = [c for c in swept if c not in plain]
    assert extra and all(c.config_hash and c.split == "dev" and c.attack_id is None for c in extra)
    from bench.hpo.grid import resolve, sweep_hashes
    from bench.pipeline.stages.watermark import make_adapter

    cfg = load_experiment([*BASE, *common])
    default = resolve(cfg, make_adapter(cfg, method), None)[1]
    if default in sweep_hashes(cfg, method, ("candidate",)):  # the default cell stays
        assert set(plain) <= set(swept)
    hashes = {c.config_hash for c in extra}
    assert default not in hashes
    assert hashes == set(sweep_hashes(cfg, method, ("candidate",))) - {default}


def _n_points(method: str = "multimark") -> int:
    """Returns the points of the grid ``configs/hpo/<method>.yaml`` (default included).

    Args:
        method: Name of ``configs/hpo/<method>.yaml``.
    """
    from bench.hpo.grid import load_grid

    return len(load_grid(method).points)


def test_existing_stages_and_plain_runs_are_unchanged() -> None:
    """Checks that without ``hpo.grid`` no stage changes, and ``execute`` in the sweep is as before.

    In the sweep ``execute`` runs the default with the explicit hash, on the marked samples: Pass@1
    of the dev points.
    """
    common = ["methods=[mcss,multimark,stone]", "languages=[python]"]
    for stage in (MetricsStage, ExecuteStage):
        assert all(c.config_hash is None for c in _cells(stage, *common))
    ex = _cells(ExecuteStage, "methods=[multimark]", "languages=[python]", "splits=[dev]",
                "execution.sources=[llm_watermarked]", "hpo.grid=multimark")  # fmt: skip
    n = _n_points()
    assert len(ex) == 4 * n and len({c.config_hash for c in ex}) == n  # 2 models × 2 levels
    assert all(c.source == "llm_watermarked" and c.config_hash for c in ex)


ATTACK_STAGES = [
    (AttackStage, []),
    (ExecuteStage, ["execution.sources=[attacked]"]),
    (DetectStage, []),
    (MetricsStage, []),
]


@pytest.mark.parametrize(("stage", "extra"), ATTACK_STAGES)
@pytest.mark.parametrize(
    ("method", "languages"),
    [("multimark", "[python]"), ("stone", "[python,java]"), ("mcgmark", "[python]")],
)
def test_attacked_sweep_adds_only_dev_candidates(
    stage: type, extra: list[str], method: str, languages: str
) -> None:
    """Checks that with ``hpo.grid`` the attacked dev cells are expanded per candidate (ADR-017 §6).

    The cells without hash are a subset of those without grid (the default, if it is a point, and
    the test split stay the cells of before: same key, same seeds, same paths).

    Args:
        stage: Class of the stage whose cells are listed.
        extra: Overrides needed by that stage.
        method: Watermarking method planned.
        languages: Override value of ``languages`` for that method.
    """
    common = [f"methods=[{method}]", f"languages={languages}", "attacks=[T1.5,T2.4]", *extra]
    plain = _cells(stage, *common)
    swept = _cells(stage, *common, f"hpo.grid={method}")
    assert plain and all(c.config_hash is None and c.attack_id for c in plain)
    assert {c for c in swept if c.config_hash is None} <= set(plain)
    assert {c for c in plain if c.split == "test"} <= set(swept)
    added = [c for c in swept if c not in plain]
    assert added and all(c.config_hash and c.split == "dev" and c.attack_id for c in added)
    from bench.hpo.grid import resolve, sweep_hashes
    from bench.pipeline.stages.watermark import make_adapter

    cfg = load_experiment([*BASE, *common])
    default = resolve(cfg, make_adapter(cfg, method), None)[1]
    if default in sweep_hashes(cfg, method, ("candidate",)):
        assert set(plain) <= set(swept)
    assert {c.config_hash for c in added} == set(sweep_hashes(cfg, method, ("candidate",))) - {
        default
    }
    # every candidate has the same cells (attack, parameters, level, language) as the default
    dev = {(c.model_id, c.level, c.language, c.attack_id, c.attack_params_hash)
           for c in plain if c.split == "dev"}  # fmt: skip
    for h in {c.config_hash for c in added}:
        got = {(c.model_id, c.level, c.language, c.attack_id, c.attack_params_hash)
               for c in added if c.config_hash == h}  # fmt: skip
        assert got <= dev
        if method == "multimark":
            assert got == dev


def test_sweep_without_attacks_is_unchanged_in_every_stage() -> None:
    """Checks that without attacks the sweep of ``attack``, ``execute`` and ``detect`` is as before.

    There is no cell for ``attack``; ``execute`` and ``detect`` run the default with the explicit
    hash.
    """
    common = ["methods=[multimark]", "languages=[python]", "splits=[dev]", "hpo.grid=multimark"]
    assert _cells(AttackStage, *common) == []
    det = _cells(DetectStage, *common)
    n = 4 * _n_points()  # 2 models × 2 levels × grid points
    assert len(det) == n and all(c.config_hash and c.attack_id is None for c in det)
    ex = _cells(ExecuteStage, *common, "execution.sources=[llm_watermarked,attacked]")
    assert len(ex) == n and all(c.source == "llm_watermarked" for c in ex)


@pytest.mark.parametrize("stage", [MetricsStage, ExecuteStage, AttackStage, DetectStage])
def test_posthoc_test_cells_are_refused(stage: type) -> None:
    """Checks that the ``mcss`` and ``multimark`` test cells are not planned without a freeze.

    P6 (ADR-019): they are refused also with the grid (before, they were the default cells without
    hash); ``stone`` stays as it was.

    Args:
        stage: Class of the stage whose cells are listed.
    """
    from bench.domain.errors import ConfigError

    for method in ("mcss", "multimark"):
        common = [f"methods=[{method}]", "languages=[python]", "attacks=[T1.5]",
                  "execution.sources=[llm_watermarked,attacked]"]  # fmt: skip
        for more in ([], [f"hpo.grid={method}"]):
            cfg = load_experiment([*BASE, "hpo.use_selected=false", *common, *more])
            with pytest.raises(ConfigError, match="P6 freeze check"):
                CellPlanner(cfg).cells_for(stage)
    stone = _cells(stage, "methods=[stone]", "languages=[python]", "attacks=[T1.5]",
                   "execution.sources=[llm_watermarked,attacked]")  # fmt: skip
    assert any(c.split == "test" and c.config_hash is None for c in stone)
