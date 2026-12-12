"""Celle di test con attacco dei metodi di P8 (ADR-020 §7, §8), solo pianificazione.

- con ``hpo.grid=multimark_mX`` attack, execute (``source=attacked``), detect e metrics hanno le
  stesse celle, una per configurazione della campagna (a m = 24 solo quelle di ``hpo.points``), per
  punto d'attacco, modello e livello; nessuna cella resta senza hash;
- uscite (store) e cartelle di ripresa separate per configurazione; ``sample_id`` dei campioni
  attaccati diversi fra configurazioni;
- ``attack_points`` con più attacchi nello stesso invio filtra per attacco;
- a m = 24 le configurazioni con i nomi (celle della fase 1 e di P6) non vengono pianificate;
- gli altri metodi non cambiano; ``multimark`` e ``mcss`` rifiutano ancora la griglia sul test.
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
# Punti di P6 (POSTHOC_POINTS e P7A_REDUCED in bench.chains), ADR-020 §8
L12_POINTS = {
    "T1.4": ("23f6be2801c3", "e2770ff72bae"),  # natural r = 1,0; random r = 0,5
    "T1.5": ("705d07d343b2",),  # k = 5
    "T1.6": ("9ad68973c317",),  # convert
    "T2.1": ("f39d410e0723",),  # b = all
    "T2.4": ("214ddb2cb794",),  # p = 0,5
    "T2.5": ("9528392ed687",),  # n = 2, around
    "T4.1": ("fe396d74371a",),  # rename = true
}
L3_POINTS = {k: L12_POINTS[k] for k in ("T1.6", "T2.5")} | {"T1.4": ("23f6be2801c3",)}
M24_POINTS = ["ebeb5a0753cd", "21aaf172f06d"]  # B_nonames, D_nonames


def _attack_cfg(
    cfg: ExperimentConfig, method: str, level: str, apoints: dict[str, tuple[str, ...]], **hpo: Any
) -> ExperimentConfig:
    test = _test_cfg(cfg, method, level, **hpo)
    chosen = [h for hs in apoints.values() for h in hs]
    execution = {**test.execution.model_dump(mode="json"), "sources": ["attacked"]}
    return rebuild(test, attacks=sorted(apoints), attack_points=chosen, execution=execution)


def _stages() -> list[type[Any]]:
    from bench.pipeline.stages.attack import AttackStage
    from bench.pipeline.stages.detect import DetectStage
    from bench.pipeline.stages.execute import ExecuteStage
    from bench.pipeline.stages.metrics import MetricsStage

    return [AttackStage, ExecuteStage, DetectStage, MetricsStage]


def _key(c: Cell) -> tuple[Any, ...]:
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
    wanted = sorted(points or _campaign(method))
    n_points = sum(len(v) for v in attack_points.values())
    n_levels = 2 if level == "L12" else 1
    expected = n_cfg * 2 * n_levels * n_points  # configurazioni x modelli x livelli x punti
    test = _attack_cfg(cfg, method, level, attack_points, grid=method, points=points)
    keys = None
    for stage_cls in _stages():
        cells = CellPlanner(rebuild(test, stage=stage_cls.name)).cells_for(stage_cls)
        assert len(cells) == expected, stage_cls.name
        assert all(c.split == "test" and c.attack_id and c.attack_params_hash for c in cells)
        assert sorted({c.config_hash for c in cells}) == wanted, stage_cls.name  # mai None
        planned = {(a, h) for a, h in ((c.attack_id, c.attack_params_hash) for c in cells)}
        assert planned == {(a, h) for a, hs in attack_points.items() for h in hs}
        got = {_key(c) for c in cells}
        assert len(got) == expected
        if keys is None:
            keys = got
        assert got == keys, stage_cls.name  # stesse celle in tutte e quattro le fasi


def test_attacked_outputs_are_separated_per_configuration(
    cfg: ExperimentConfig,
    p8lib: None,  # noqa: F811
) -> None:
    """Uscite nello store e cartelle di ripresa con il config_hash: configurazioni diverse non si
    sovrascrivono; sample_id (item_id della ripresa) diversi fra configurazioni."""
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
            if stage_cls.name == "attack":  # ingresso: il codice marcato della configurazione
                marked = [str(r.path) for r in stage.inputs(c) if r.kind == "watermarked"]
                assert marked == [f"watermarked/{method}/{c.model_id}/{c.config_hash}/"
                                  f"{c.level}_{LANG}_test.parquet"]  # fmt: skip
            if stage_cls.name == "metrics":
                assert stage.outputs(c) == [
                    metrics_ref(method, str(c.model_id), str(c.config_hash), str(c.level), LANG,
                                "test", FINAL_LEVELS, (str(c.attack_id), str(c.attack_params_hash)))
                ]  # fmt: skip
        assert len(paths) == len(set(paths)), stage_cls.name  # nessuna uscita condivisa
    # sample_id dei campioni attaccati: dipende dal config_hash (e dal metodo) del genitore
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
    """A m = 24 la fase 4 non pianifica B_names e D_names (hash di P6, celle della fase 1)."""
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
    pts = {"T1.4": ("23f6be2801c3",)}
    test = _attack_cfg(cfg, method, "L12", pts, grid=method)
    for stage_cls in _stages():
        with pytest.raises(ConfigError, match="not allowed on the test split"):
            CellPlanner(rebuild(test, stage=stage_cls.name)).cells_for(stage_cls)
