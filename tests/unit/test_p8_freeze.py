"""Freeze of the P8 methods and checks on the test split (ADR-020), on fake artifacts.

- ``freeze`` for a P8 method: one labelled cell per campaign configuration, commit and patches of
  the copy ``multimark_p8``, sha256 of the files of the method, no aggregated threshold; refusals
  (provisional threshold, library at another commit, copy not rebuilt from the current patches);
- ``metrics`` on the test split (``_check_test``) accepts the frozen P8 configurations and refuses
  the others;
- planning: the P8 test cells with ``hpo.grid`` expand into the configurations of the grid and do
  not go through the P6 check; that of ``multimark`` stays as it was (same frozen files, grid
  refused on the test split).

Attributes:
    MODEL: Generator model of the cells.
    LANG: Language of the cells.
    PATCHES: Folder of the patches of ``multimark_p8``.
    MODELS: The two generator models of the test cells.
"""

from __future__ import annotations

from typing import Any

import pytest

from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError
from bench.domain.models import ThresholdSet
from bench.hpo import posthoc_freeze
from bench.hpo.freeze import FINAL_LEVELS, load_freeze
from bench.hpo.posthoc_freeze import config_files, plan_cells
from bench.methods.adapters.multimark_p8 import P8_CAMPAIGN_LABELS, P8_CONFIGS
from bench.methods.base import MethodAdapter
from bench.pipeline.facade import BenchmarkFacade
from bench.pipeline.stage import Cell, CellPlanner, StageContext
from bench.pipeline.stages.calibrate import threshold_ref
from tests.conftest import REPO_ROOT, rebuild
from tests.unit.test_p8_adapters import P8_HASHES
from tests.unit.test_posthoc_freeze import LIB, write_dev

MODEL, LANG = "qwen25_coder_7b", "python"
PATCHES = REPO_ROOT / "patches" / "multimark_p8"


def _patches_listing() -> str:
    """Returns the sha256 listing of the P8 patches, in the format of the patched copy."""
    import hashlib

    return "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  patches/multimark_p8/{p.name}\n"
        for p in sorted(PATCHES.glob("[0-9][0-9][0-9][0-9]-*.patch"))
    )


@pytest.fixture
def p8lib(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fakes the library commit, the patch listing of ``multimark_p8`` and the Sourcery token.

    Args:
        monkeypatch: Pytest fixture used to replace commit, patch listing and token.
    """
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: LIB)
    monkeypatch.setattr(posthoc_freeze, "patches_sha256", lambda adapter: _patches_listing())
    monkeypatch.setenv("SOURCERY_TOKEN", "fake-token-for-tests")


def _cfg(cfg: ExperimentConfig, method: str = "multimark_m4", **over: Any) -> ExperimentConfig:
    """Returns the configuration of the freeze of a P8 method, with these changes.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        method: One of ``multimark_m4`` … ``multimark_m24``.
        **over: Fields that replace those of the base configuration.
    """
    base: dict[str, Any] = dict(stage="freeze", methods=[method], models=[MODEL], languages=[LANG])
    base.update(over)
    return rebuild(cfg, **base)


def _campaign(method: str) -> list[str]:
    """Returns the hashes of the campaign configurations of a P8 method, in order.

    Args:
        method: One of ``multimark_m4`` … ``multimark_m24``.
    """
    return [P8_HASHES[method][label] for label in P8_CAMPAIGN_LABELS[method]]


def test_patches_folder_has_the_fifteen_patches() -> None:
    """Checks the 15 patches of ``multimark_p8`` and the tree listing with LF endings."""
    names = sorted(p.name for p in (REPO_ROOT / "patches" / "multimark_p8").glob("*.patch"))
    assert len(names) == 15 and names[0].startswith("0001-") and names[-1].startswith("0015-")
    tree = (REPO_ROOT / "patches" / "multimark_p8" / "tree_3ffc8ff.txt").read_bytes()
    assert b"\r" not in tree and len(tree.decode("utf-8").splitlines()) == 86


@pytest.mark.parametrize("method", ["multimark_m4", "multimark_m24"])
def test_p8_freeze_record(cfg: ExperimentConfig, p8lib: None, method: str) -> None:
    """Checks the freeze record of a P8 method: cells, commit, patches, files and no overwrite.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that fakes library commit, patches of ``multimark_p8`` and Sourcery token.
        method: P8 method frozen.
    """
    facade = BenchmarkFacade(_cfg(cfg, method))
    write_dev(facade, method, _campaign(method), aggregated=False)
    assert facade.run_stage("freeze").ran == 1
    record = load_freeze(facade.store, method)
    assert record is not None and record.library_commit == LIB
    assert record.library_patches_sha256 == _patches_listing()
    cells = record.cells_for(MODEL, LANG)
    want = [(label, P8_HASHES[method][label]) for label in P8_CAMPAIGN_LABELS[method]]
    assert [(c.label, c.config_hash) for c in cells] == want
    for c in cells:
        assert c.hparams == P8_CONFIGS[str(c.label)] and c.threshold == 3.5
    assert sorted(record.candidate_hashes) == sorted(_campaign(method))
    assert record.files_sha256["method/" + method + ".yaml"] != "missing"
    assert record.files_sha256["hpo/" + method + ".yaml"] != "missing"
    assert "freeze/posthoc.yaml" not in record.files_sha256 and not record.aggregated_sha256
    assert any(name.startswith("attack/") for name in record.files_sha256)
    with pytest.raises(ConfigError, match="already frozen"):
        BenchmarkFacade(rebuild(_cfg(cfg, method), force=True)).run_stage("freeze")


@pytest.mark.parametrize(
    ("kwargs", "commit", "patches", "message"),
    [
        ({"provisional": True}, LIB, None, "threshold is provisional"),
        ({}, "3c47a1fee86f4f37535e45aa6ca09787d56881be", None, "patched library at 3c47a1f"),
        ({}, LIB, "", "was not built from the current patches"),
    ],
)
def test_p8_freeze_refuses(
    cfg: ExperimentConfig, p8lib: None, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, Any],
    commit: str, patches: str | None, message: str,
) -> None:  # fmt: skip
    """Checks the refusal of a provisional threshold, of another commit and of stale patches.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that fakes library commit, patches of ``multimark_p8`` and Sourcery token.
        monkeypatch: Pytest fixture used to replace commit and patch listing.
        kwargs: Options of the dev thresholds written.
        commit: Commit of the library seen by the freeze.
        patches: Patch listing seen by the freeze; the real one if ``None``.
        message: Expected error.
    """
    facade = BenchmarkFacade(_cfg(cfg))
    write_dev(facade, "multimark_m4", _campaign("multimark_m4"), aggregated=False, **kwargs)
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: commit)
    if patches is not None:
        monkeypatch.setattr(posthoc_freeze, "patches_sha256", lambda adapter: patches)
    with pytest.raises(ConfigError, match=message):
        facade.run_stage("freeze")
    assert load_freeze(facade.store, "multimark_m4") is None


def test_p8_freeze_needs_every_campaign_threshold(cfg: ExperimentConfig, p8lib: None) -> None:
    """Checks that the freeze needs the final threshold of every campaign configuration.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that fakes library commit, patches of ``multimark_p8`` and Sourcery token.
    """
    facade = BenchmarkFacade(_cfg(cfg))
    write_dev(facade, "multimark_m4", _campaign("multimark_m4")[:3], aggregated=False)
    with pytest.raises(ConfigError, match="no final threshold"):
        facade.run_stage("freeze")


def test_metrics_check_test_uses_the_p8_record(cfg: ExperimentConfig, p8lib: None) -> None:
    """Checks that ``_check_test`` accepts the frozen P8 configurations and refuses the others.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that fakes library commit, patches of ``multimark_p8`` and Sourcery token.
    """
    from bench.pipeline.stages.metrics import MetricsStage

    method = "multimark_m24"
    facade = BenchmarkFacade(_cfg(cfg, method))
    write_dev(facade, method, [*_campaign(method), P8_HASHES[method]["B_names"]],
              aggregated=False)  # fmt: skip
    facade.run_stage("freeze")
    hpo = {**cfg.hpo.model_dump(mode="json"), "grid": method}
    stage = MetricsStage(_cfg(cfg, method, stage="metrics", hpo=hpo))
    ctx = StageContext(facade.cfg, facade.store, facade.provenance, "metrics", Cell())

    def check(h: str) -> None:
        """Runs ``_check_test`` on the L1 test cell of this configuration.

        Args:
            h: ``config_hash`` of the configuration.
        """
        ref = threshold_ref(method, MODEL, LANG, h, FINAL_LEVELS)
        cell = Cell(method=method, model_id=MODEL, language=LANG, level="L1", split="test",
                    config_hash=h)  # fmt: skip
        stage._check_test(ctx, cell, ref, facade.store.read_model(ref, ThresholdSet))

    for h in _campaign(method):
        check(h)
    with pytest.raises(ConfigError, match="not among the frozen ones"):
        check(P8_HASHES[method]["B_names"])  # = e52b040770df: at 24 bits P6 is reused


def test_test_cells_of_p8_expand_on_the_grid(cfg: ExperimentConfig, p8lib: None) -> None:
    """Checks that the P8 test cells expand on the grid and are outside the P6 registry.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that fakes library commit, patches of ``multimark_p8`` and Sourcery token.
    """
    from bench.pipeline.stages.detect import DetectStage

    method = "multimark_m8"
    hpo = {**cfg.hpo.model_dump(mode="json"), "grid": method}
    test = rebuild(cfg, stage="detect", methods=[method], models=[MODEL], languages=[LANG],
                   levels=["L1"], splits=["test"], hpo=hpo)  # fmt: skip
    cells = CellPlanner(test).cells_for(DetectStage)
    assert sorted(c.config_hash for c in cells) == sorted(P8_HASHES[method].values())
    assert plan_cells(test, DetectStage, cells) == cells  # outside the P6 registry


MODELS = ["qwen25_coder_7b", "deepseek_coder_6p7b"]


def _test_cfg(cfg: ExperimentConfig, method: str, level: str, **hpo_over: Any) -> ExperimentConfig:
    """Returns the test planning as in the blocks of phase 3 (L1+L2, or L3 on ClassEval).

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        method: Watermarking method planned.
        level: ``L12`` for L1 and L2, ``L3`` for L3.
        **hpo_over: Fields that replace those of the HPO configuration.
    """
    hpo = {**cfg.hpo.model_dump(mode="json"), "use_selected": False, **hpo_over}
    levels = ["L1", "L2"] if level == "L12" else ["L3"]
    extra: dict[str, Any] = {} if level == "L12" else {"posthoc_datasets": ["classeval"]}
    extra["detection"] = {**cfg.detection.model_dump(mode="json"), "threshold_levels": ["L1", "L2"]}
    return rebuild(cfg, stage="metrics", methods=[method], models=MODELS, languages=[LANG],
                   levels=levels, splits=["test"], attacks=[], hpo=hpo, **extra)  # fmt: skip


@pytest.mark.parametrize(
    ("method", "points", "n12", "n3"),
    [("multimark_m4", None, 16, 8), ("multimark_m24", ["ebeb5a0753cd", "21aaf172f06d"], 8, 4)],
)
def test_metrics_test_cells_of_p8_expand_per_configuration(
    cfg: ExperimentConfig, p8lib: None, method: str, points: list[str] | None, n12: int, n3: int
) -> None:
    """Checks that on the test split ``metrics`` has one cell per grid configuration (ADR-020 §7).

    As for watermark, execute and detect; every cell uses the threshold of its configuration.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that fakes library commit, patches of ``multimark_p8`` and Sourcery token.
        method: P8 method planned.
        points: Configurations requested with ``hpo.points``; all those of the campaign if ``None``.
        n12: Expected cells on L1 and L2.
        n3: Expected cells on L3.
    """
    from bench.pipeline.stages.detect import DetectStage
    from bench.pipeline.stages.metrics import MetricsStage, metrics_ref
    from bench.pipeline.stages.watermark import WatermarkStage

    wanted = sorted(points or _campaign(method))
    for level, n in (("L12", n12), ("L3", n3)):
        test = _test_cfg(cfg, method, level, grid=method, points=points)
        cells = CellPlanner(test).cells_for(MetricsStage)
        assert len(cells) == n
        assert all(c.split == "test" and c.attack_id is None for c in cells)
        stage = MetricsStage(test)
        hashes = sorted({stage.config_hash(c) for c in cells})
        assert hashes == wanted
        # same cells (method, model, level, configuration) as watermark and detect
        key = {(c.model_id, c.level, stage.config_hash(c)) for c in cells}
        for other in (WatermarkStage, DetectStage):
            planned = CellPlanner(test).cells_for(other)
            assert {(c.model_id, c.level, c.config_hash) for c in planned} == key
        for c in cells:  # the threshold read and checked is that of the configuration of the cell
            h = stage.config_hash(c)
            assert stage._refs(c)["threshold"] == threshold_ref(
                method, str(c.model_id), LANG, h, FINAL_LEVELS
            )
            assert stage.outputs(c) == [
                metrics_ref(method, str(c.model_id), h, str(c.level), LANG, "test", FINAL_LEVELS)
            ]


# promptmark stays out: its hashes need the promptmark_freq artifact (not here)
@pytest.mark.parametrize("method", ["acw", "stone", "mcgmark", "sweet"])
def test_metrics_test_cells_of_other_methods_unchanged(
    cfg: ExperimentConfig, p8lib: None, method: str
) -> None:
    """Checks that outside P8 the ``metrics`` test cells do not expand in the sweep (ADR-017 §5).

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that fakes library commit, patches of ``multimark_p8`` and Sourcery token.
        method: ACW, STONE, MCGMark or SWEET.
    """
    from bench.pipeline.stages.metrics import MetricsStage

    plain = CellPlanner(_test_cfg(cfg, method, "L12")).cells_for(MetricsStage)
    swept = CellPlanner(_test_cfg(cfg, method, "L12", grid=method)).cells_for(MetricsStage)
    assert swept == plain
    assert len(plain) == 4 and all(c.config_hash is None for c in plain)


@pytest.mark.parametrize("method", ["mcss", "multimark"])
def test_metrics_test_cells_of_p6_still_refuse_the_grid(
    cfg: ExperimentConfig, p8lib: None, method: str
) -> None:
    """Checks that the P6 registry still refuses ``hpo.grid`` on the test split.

    The guard is that of ``plan_cells``.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that fakes library commit, patches of ``multimark_p8`` and Sourcery token.
        method: Post-hoc method of P6.
    """
    from bench.pipeline.stages.metrics import MetricsStage

    with pytest.raises(ConfigError, match="not allowed on the test split"):
        CellPlanner(_test_cfg(cfg, method, "L12", grid=method)).cells_for(MetricsStage)


def test_p6_guard_files_unchanged() -> None:
    """Checks that the files checked by the P6 guard of ``multimark`` do not change."""
    files = config_files("multimark")
    assert not any("multimark_m" in f for f in files)
    assert files[:3] == ["method/multimark.yaml", "hpo/multimark.yaml", "freeze/posthoc.yaml"]
