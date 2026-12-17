"""Attacked test cells of the P8 methods (ADR-020 §7, §8), planning only.

- with ``hpo.grid=multimark_mX`` attack, execute (``source=attacked``), detect and metrics have the
  same cells, one per campaign configuration (at m = 24 only those of ``hpo.points``), per attack
  point, model and level; no cell is left without hash;
- outputs (store) and resume folders separate per configuration; ``sample_id`` of the attacked
  samples different between configurations;
- ``attack_points`` with several attacks in the same submission filters per attack;
- at m = 24 the configurations with names (cells of phase 1 and of P6) are not planned;
- the other methods do not change; ``multimark`` and ``mcss`` still refuse the grid on the test
  split.

Attributes:
    LANG: Language of the cells.
    L12_POINTS: Attack points of P6 on L1 and L2 (``POSTHOC_POINTS`` and ``P7A_REDUCED`` in
        ``bench.chains``), ADR-020 §8.
    L3_POINTS: Attack points of P6 on L3.
    M24_POINTS: Configurations planned at m = 24: ``B_nonames`` and ``D_nonames``.
"""

from __future__ import annotations

from typing import Any

import pytest

from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError
from bench.domain.ids import sample_id
from bench.hpo.freeze import FINAL_LEVELS
from bench.pipeline.stage import Cell, CellPlanner
from tests.conftest import rebuild
from tests.unit.test_p8_adapters import P8_HASHES
from tests.unit.test_p8_freeze import _campaign, _test_cfg, p8lib  # noqa: F401

LANG = "python"
L12_POINTS = {
    "T1.4": ("23f6be2801c3", "e2770ff72bae"),  # natural r = 1.0; random r = 0.5
    "T1.5": ("705d07d343b2",),  # k = 5
    "T1.6": ("9ad68973c317",),  # convert
    "T2.1": ("f39d410e0723",),  # b = all
    "T2.4": ("214ddb2cb794",),  # p = 0.5
    "T2.5": ("9528392ed687",),  # n = 2, around
    "T4.1": ("fe396d74371a",),  # rename = true
}
L3_POINTS = {k: L12_POINTS[k] for k in ("T1.6", "T2.5")} | {"T1.4": ("23f6be2801c3",)}
M24_POINTS = ["ebeb5a0753cd", "21aaf172f06d"]


def _attack_cfg(
    cfg: ExperimentConfig, method: str, level: str, apoints: dict[str, tuple[str, ...]], **hpo: Any
) -> ExperimentConfig:
    """Returns the test configuration of a method with these attack points and attacked sources.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        method: Watermarking method planned.
        level: ``L12`` for L1 and L2, ``L3`` for L3.
        apoints: Attack points, by attack.
        **hpo: Options of the HPO grid passed to ``_test_cfg``.
    """
    test = _test_cfg(cfg, method, level, **hpo)
    chosen = [h for hs in apoints.values() for h in hs]
    execution = {**test.execution.model_dump(mode="json"), "sources": ["attacked"]}
    return rebuild(test, attacks=sorted(apoints), attack_points=chosen, execution=execution)


def _stages() -> list[type[Any]]:
    """Returns the four stages with attacked cells: attack, execute, detect and metrics."""
    from bench.pipeline.stages.attack import AttackStage
    from bench.pipeline.stages.detect import DetectStage
    from bench.pipeline.stages.execute import ExecuteStage
    from bench.pipeline.stages.metrics import MetricsStage

    return [AttackStage, ExecuteStage, DetectStage, MetricsStage]


def _key(c: Cell) -> tuple[Any, ...]:
    """Returns the key of a cell: model, level, attack, attack point and configuration.

    Args:
        c: Planned cell.
    """
    return (c.model_id, c.level, c.attack_id, c.attack_params_hash, c.config_hash)


@pytest.mark.parametrize(
    ("method", "points", "n_cfg"),
    [("multimark_m4", None, 4), ("multimark_m12", None, 4), ("multimark_m24", M24_POINTS, 2)],
)
@pytest.mark.parametrize(("level", "attack_points"), [("L12", L12_POINTS), ("L3", L3_POINTS)])
def test_attacked_test_cells_of_p8_expand_per_configuration(
    cfg: ExperimentConfig,
    p8lib: None,  # noqa: F811
    method: str,
    points: list[str] | None,
    n_cfg: int,
    level: str,
    attack_points: dict[str, tuple[str, ...]],
) -> None:
    """Checks the same attacked test cells in the four stages, one per configuration and point.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that makes the P8 library available to the planner.
        method: P8 method planned.
        points: Configurations requested with ``hpo.points``; all those of the campaign if ``None``.
        n_cfg: Expected number of configurations.
        level: ``L12`` for L1 and L2, ``L3`` for L3.
        attack_points: Hashes of the chosen parameters, by attack identifier.
    """
    wanted = sorted(points or _campaign(method))
    n_points = sum(len(v) for v in attack_points.values())
    n_levels = 2 if level == "L12" else 1
    expected = n_cfg * 2 * n_levels * n_points  # configurations x models x levels x points
    test = _attack_cfg(cfg, method, level, attack_points, grid=method, points=points)
    keys = None
    for stage_cls in _stages():
        cells = CellPlanner(rebuild(test, stage=stage_cls.name)).cells_for(stage_cls)
        assert len(cells) == expected, stage_cls.name
        assert all(c.split == "test" and c.attack_id and c.attack_params_hash for c in cells)
        assert sorted({c.config_hash for c in cells}) == wanted, stage_cls.name  # never None
        planned = {(a, h) for a, h in ((c.attack_id, c.attack_params_hash) for c in cells)}
        assert planned == {(a, h) for a, hs in attack_points.items() for h in hs}
        got = {_key(c) for c in cells}
        assert len(got) == expected
        if keys is None:
            keys = got
        assert got == keys, stage_cls.name  # same cells in all four stages


def test_attacked_outputs_are_separated_per_configuration(
    cfg: ExperimentConfig,
    p8lib: None,  # noqa: F811
) -> None:
    """Checks that outputs and resume folders contain the ``config_hash``: no overwrite.

    The ``sample_id`` (item_id of the resume) differs between configurations.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that makes the P8 library available to the planner.
    """
    from bench.pipeline.stages.metrics import metrics_ref

    method = "multimark_m4"
    test = _attack_cfg(cfg, method, "L12", L12_POINTS, grid=method)
    for stage_cls in _stages():
        stage_cfg = rebuild(test, stage=stage_cls.name)
        stage = stage_cls.create(stage_cfg)
        cells = CellPlanner(stage_cfg).cells_for(stage_cls)
        paths: list[str] = []
        for c in cells:
            outs = [str(r.path) for r in stage.outputs(c)]
            assert outs and all(f"/{c.config_hash}/" in p for p in outs), (stage_cls.name, outs)
            assert all(f"/{c.attack_id}/{c.attack_params_hash}/" in p for p in outs)
            paths += outs
            if stage_cls.name == "attack":  # input: the marked code of the configuration
                marked = [str(r.path) for r in stage.inputs(c) if r.kind == "watermarked"]
                assert marked == [f"watermarked/{method}/{c.model_id}/{c.config_hash}/"
                                  f"{c.level}_{LANG}_test.parquet"]  # fmt: skip
            if stage_cls.name == "metrics":
                assert stage.outputs(c) == [
                    metrics_ref(method, str(c.model_id), str(c.config_hash), str(c.level), LANG,
                                "test", FINAL_LEVELS, (str(c.attack_id), str(c.attack_params_hash)))
                ]  # fmt: skip
        assert len(paths) == len(set(paths)), stage_cls.name  # no shared output
    # sample_id of the attacked samples: depends on the config_hash (and the method) of the parent
    a, b = _campaign(method)[:2]
    common: dict[str, Any] = dict(source="attacked", problem_key="p", language=LANG,
                                  model_id="m", method=method, key_id="k1", sample_index=0,
                                  parent_id="x", attack_id="T1.4",
                                  attack_params_hash="23f6be2801c3")  # fmt: skip
    assert sample_id(config_hash=a, **common) != sample_id(config_hash=b, **common)


def test_m24_attack_cells_leave_the_names_configurations_alone(
    cfg: ExperimentConfig,
    p8lib: None,  # noqa: F811
) -> None:
    """Checks that at m = 24 phase 4 does not plan ``B_names`` and ``D_names``.

    They have the P6 hashes and are cells of phase 1.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that makes the P8 library available to the planner.
    """
    names = {P8_HASHES["multimark_m24"][k] for k in ("B_names", "D_names")}
    for level, pts in (("L12", L12_POINTS), ("L3", L3_POINTS)):
        test = _attack_cfg(cfg, "multimark_m24", level, pts, grid="multimark_m24",
                           points=M24_POINTS)  # fmt: skip
        for stage_cls in _stages():
            cells = CellPlanner(rebuild(test, stage=stage_cls.name)).cells_for(stage_cls)
            assert cells and not {c.config_hash for c in cells} & names


@pytest.mark.parametrize("method", ["acw", "stone", "mcgmark", "sweet"])
def test_attacked_test_cells_of_other_methods_unchanged(
    cfg: ExperimentConfig,
    p8lib: None,  # noqa: F811
    method: str,
) -> None:
    """Checks that the attacked test cells of the other methods do not change with the grid.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that makes the P8 library available to the planner.
        method: One of the five methods of the benchmark.
    """
    pts = {"T1.4": ("23f6be2801c3",)}
    for stage_cls in _stages():
        plain = CellPlanner(rebuild(_attack_cfg(cfg, method, "L12", pts), stage=stage_cls.name))
        swept = CellPlanner(
            rebuild(_attack_cfg(cfg, method, "L12", pts, grid=method), stage=stage_cls.name)
        )
        a, b = plain.cells_for(stage_cls), swept.cells_for(stage_cls)
        assert a == b, (method, stage_cls.name)
        assert len(a) == 4 and all(c.config_hash is None for c in a)


@pytest.mark.parametrize("method", ["mcss", "multimark"])
def test_attacked_test_cells_of_p6_still_refuse_the_grid(
    cfg: ExperimentConfig,
    p8lib: None,  # noqa: F811
    method: str,
) -> None:
    """Checks that ``mcss`` and ``multimark`` still refuse the grid on the attacked test cells.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that makes the P8 library available to the planner.
        method: Post-hoc method of P6.
    """
    pts = {"T1.4": ("23f6be2801c3",)}
    test = _attack_cfg(cfg, method, "L12", pts, grid=method)
    for stage_cls in _stages():
        with pytest.raises(ConfigError, match="not allowed on the test split"):
            CellPlanner(rebuild(test, stage=stage_cls.name)).cells_for(stage_cls)
