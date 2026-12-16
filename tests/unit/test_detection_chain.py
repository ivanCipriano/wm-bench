"""Chain of M7 on fake data: execute (watermarked and twin) → detect → calibrate → metrics.

MCGMark with the ``echo`` shim (score = length of the code) and the fake sandbox of
``test_execute``: the tests check the cells, I1, the subjects, the provisional thresholds, the
metrics with confidence intervals (I7) and the refusal of metrics on test with provisional
thresholds.

Attributes:
    METHOD: Watermarking method of the tests.
"""

from __future__ import annotations

import pandas as pd
import pytest

import bench.pipeline.stages.generate_baseline as gb
import bench.pipeline.stages.watermark as wm
from bench.config.schema import ExperimentConfig
from bench.domain.enums import Language
from bench.domain.errors import ConfigError
from bench.domain.models import ThresholdSet
from bench.execution import sandbox as sb
from bench.methods.base import MethodAdapter
from bench.pipeline.facade import BenchmarkFacade
from bench.pipeline.stage import Cell, CellPlanner, StageContext
from bench.pipeline.stages.calibrate import CalibrateStage, threshold_ref
from bench.pipeline.stages.detect import DetectStage, detection_ref
from bench.pipeline.stages.execute import ExecuteStage, execution_ref
from bench.pipeline.stages.metrics import MetricsStage, metrics_ref
from bench.pipeline.stages.prepare_data import integration_ref, native_ref
from tests.conftest import rebuild
from tests.datafix import build_tiny_datasets, tiny_config
from tests.unit.test_execute import FakeSandbox
from tests.unit.test_generate_baseline import FakeBackend
from tests.unit.test_watermark import MODEL, echo_client

METHOD = "mcgmark"


@pytest.fixture
def facade(cfg: ExperimentConfig, monkeypatch: pytest.MonkeyPatch) -> BenchmarkFacade:
    """Runs the chain up to ``execute`` on the ``tiny`` fixture with fake backends.

    The data are prepared, then MCGMark on Python dev goes through the baseline, the
    watermarking, the twin baseline, the EvalPlus ground truth and the execution, with a fake
    generation backend, the ``echo`` worker and a fake sandbox.

    Args:
        cfg: Real configuration.
        monkeypatch: Pytest fixture used to replace the backends.

    Returns:
        The facade of the configuration of the chain.
    """
    build_tiny_datasets(cfg.paths.datasets)
    tcfg = tiny_config(cfg)
    BenchmarkFacade(tcfg).run_stage("prepare_data")
    tcfg = rebuild(tcfg, methods=[METHOD], models=[MODEL], languages=["python"], splits=["dev"])
    sources = ["canonical", "llm_baseline", "llm_watermarked", "baseline_twin"]
    tcfg = rebuild(tcfg, execution={**tcfg.execution.model_dump(), "sources": sources})
    FakeBackend.calls, FakeBackend.fail_after = [], None
    FakeSandbox.jobs, FakeSandbox.files = [], []
    FakeSandbox.fail_after, FakeSandbox.broken = None, False
    monkeypatch.setattr(gb, "BACKEND_FACTORY", FakeBackend)
    monkeypatch.setattr(wm, "WORKER_FACTORY", echo_client)
    monkeypatch.setattr(sb, "make_sandbox", lambda config: FakeSandbox())
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: "b" * 40)
    facade = BenchmarkFacade(tcfg)
    for stage in (
        "generate_baseline",
        "watermark",
        "generate_baseline_twin",
        "evalplus_groundtruth",
        "execute",
    ):
        facade.run_stage(stage)
    return facade


def test_execute_cells_include_the_method_sources(facade: BenchmarkFacade) -> None:
    """Checks that the execution has cells for the watermarked samples and the twin baseline.

    Watermarked and twin samples have one execution each (I1); a method without a twin has no
    ``baseline_twin`` cell.

    Args:
        facade: Facade after ``execute``.
    """
    cells = CellPlanner(facade.cfg).cells_for(ExecuteStage)
    by_source = {c.source: c for c in cells}
    assert set(by_source) == {"canonical", "llm_baseline", "llm_watermarked", "baseline_twin"}
    assert by_source["llm_baseline"].method is None and by_source["canonical"].model_id is None
    stage = ExecuteStage(facade.cfg)
    cfg_hash = stage.config_hash(by_source["llm_watermarked"])
    assert execution_ref(by_source["llm_watermarked"], cfg_hash).path.as_posix() == (
        f"execution/llm_watermarked/{METHOD}/{MODEL}/{cfg_hash}/L1_python_dev.parquet"
    )
    marked = facade.store.read_table(execution_ref(by_source["llm_watermarked"], cfg_hash))
    samples = facade.store.read_table(
        wm.watermarked_ref(METHOD, MODEL, cfg_hash, "L1", "python", "dev")
    )
    assert len(marked) == len(samples)
    twin = facade.store.read_table(execution_ref(by_source["baseline_twin"], cfg_hash))
    assert len(twin) == len(samples)
    no_twin = rebuild(facade.cfg, methods=["sweet"])
    assert {c.source for c in CellPlanner(no_twin).cells_for(ExecuteStage)} == {
        "canonical",
        "llm_baseline",
        "llm_watermarked",
    }


def test_detect_calibrate_metrics(facade: BenchmarkFacade) -> None:
    """Checks the outputs of ``detect``, ``calibrate`` and ``metrics``.

    ``detect`` writes one artifact per subject and one row per code (I1); the key of the
    positives is the fixed key id, since the expected message is derived from the identifiers
    (SPEC §9.5). ``calibrate`` gives a provisional threshold (L1 only), underpowered on the
    fake data. ``metrics`` gives all the expected metrics, each with its interval (I7).

    Args:
        facade: Facade after ``execute``.
    """
    for stage in ("detect", "calibrate", "metrics"):
        report = facade.run_stage(stage)
        assert report.ran == 1, stage
    cfg_hash = DetectStage(facade.cfg).config_hash(METHOD)

    def det(subject: str) -> pd.DataFrame:
        """Reads the detections of a subject on Python L1 dev."""
        ref = detection_ref(METHOD, MODEL, cfg_hash, subject, "L1", "python", "dev")
        return facade.store.read_table(ref)

    positives = det("positives")
    samples = facade.store.read_table(
        wm.watermarked_ref(METHOD, MODEL, cfg_hash, "L1", "python", "dev")
    )
    assert len(positives) == len(samples)
    assert set(positives["sample_id"]) == set(samples["sample_id"])
    native = facade.store.read_table(native_ref(Language.PYTHON))
    integration = facade.store.read_table(integration_ref(Language.PYTHON, "dev"))
    n_human = int((native["split"] == "dev").sum()) + int((integration["split"] == "dev").sum())
    assert len(det("neg_human")) == n_human
    baseline = facade.store.read_table(gb.baseline_ref(MODEL, "L1", "python", "dev"))
    assert len(det("neg_llm")) == len(baseline)
    assert len(det("neg_llm_twin")) == len(baseline)
    assert set(positives["status"]) == {"OK"}
    assert positives["key_id"].eq(wm.KEY_ID).all()

    thresholds = facade.store.read_model(
        threshold_ref(METHOD, MODEL, "python", cfg_hash), ThresholdSet
    )
    assert thresholds.provisional and thresholds.levels == ["L1"]
    assert thresholds.underpowered and thresholds.n_negatives == n_human
    assert thresholds.achieved_fpr_dev <= facade.cfg.detection.target_fpr

    table = facade.store.read_table(metrics_ref(METHOD, MODEL, cfg_hash, "L1", "python", "dev"))
    names = set(table["name"])
    assert names == {
        "tpr_at_fpr",
        "fpr_human",
        "fpr_llm",
        "fpr_llm_baseline",
        "auroc",
        "pass_at_1",
        "pass_at_1_baseline",
        "delta_pass_at_1_pp",
        "delta_pass_at_1_pp_baseline",
        "message_accuracy",
        "bit_accuracy",
        "embedding_success_rate",
    }
    assert table["ci_low"].notna().all() and table["ci_high"].notna().all()
    assert (table["ci_low"] <= table["value"] + 1e-9).all()
    assert (table["value"] <= table["ci_high"] + 1e-9).all()
    values = dict(zip(table["name"], table["value"], strict=True))
    assert values["fpr_human"] == pytest.approx(thresholds.achieved_fpr_dev)
    manifest = facade.store.read_manifest(
        metrics_ref(METHOD, MODEL, cfg_hash, "L1", "python", "dev")
    )
    assert manifest is not None and manifest.extra["provisional_thresholds"] is True


def test_metrics_refuse_the_test_split_with_provisional_thresholds(
    facade: BenchmarkFacade,
) -> None:
    """Checks that ``metrics`` refuses the test split while the thresholds are provisional.

    With the option of the smoke test this check is passed; the run then fails only because the
    inputs of the test split are missing.

    Args:
        facade: Facade after ``execute``.
    """
    facade.run_stage("detect")
    facade.run_stage("calibrate")
    cell = Cell(method=METHOD, model_id=MODEL, level="L1", language="python", split="test")
    ctx = StageContext(facade.cfg, facade.store, facade.provenance, "metrics", cell)
    with pytest.raises(ConfigError, match="provisional"):
        MetricsStage(facade.cfg).run(cell, ctx)
    smoke = rebuild(
        facade.cfg,
        detection={**facade.cfg.detection.model_dump(), "allow_provisional_test": True},
    )
    with pytest.raises(Exception) as info:
        MetricsStage(smoke).run(
            cell, StageContext(smoke, facade.store, facade.provenance, "metrics", cell)
        )
    assert "provisional" not in str(info.value)


def test_calibrate_cells(facade: BenchmarkFacade) -> None:
    """Checks that ``calibrate`` has one cell per method, model and language.

    Args:
        facade: Facade after ``execute``.
    """
    cells = CellPlanner(facade.cfg).cells_for(CalibrateStage)
    assert [c.key() for c in cells] == [
        Cell(method=METHOD, model_id=MODEL, language="python").key()
    ]


def test_conditional_preservation_of_acw() -> None:
    """Checks the conditional preservation of correctness used for ACW.

    It is P(correct after | correct before), computed only on the correct baseline samples,
    with a Wilson interval.
    """
    rows: list[tuple[str, float, tuple[float, float], str, int]] = []
    watermarked = pd.DataFrame({"sample_id": ["m1", "m2", "m3"], "parent_id": ["b1", "b2", "b3"]})
    marked_exec = pd.DataFrame(
        {"sample_id": ["m1", "m2", "m3"], "status": ["PASSED", "FAILED", "PASSED"]}
    )
    baseline_exec = pd.DataFrame(
        {"sample_id": ["b1", "b2", "b3"], "status": ["PASSED", "PASSED", "FAILED"]}
    )
    MetricsStage._conditional_preservation(
        lambda *a: rows.append(a), watermarked, marked_exec, baseline_exec
    )
    name, value, (low, high), how, n = rows[0]
    assert name == "conditional_preservation" and value == 0.5 and n == 2 and how == "wilson"
    assert 0.0 < low < 0.5 < high < 1.0


def test_unsupported_language_gives_not_applicable_metrics(facade: BenchmarkFacade) -> None:
    """Checks MCGMark on JavaScript, which it does not support.

    The positives are ``NOT_APPLICABLE``, there are no metrics, and the manifests of the
    threshold and of the metrics are marked as not applicable.

    Args:
        facade: Facade after ``execute``.
    """
    js = rebuild(facade.cfg, languages=["javascript"])
    for stage in ("generate_baseline", "watermark", "generate_baseline_twin", "detect"):
        BenchmarkFacade(js).run_stage(stage)
    BenchmarkFacade(js).run_stage("calibrate")
    cfg_hash = DetectStage(js).config_hash(METHOD)
    positives = facade.store.read_table(
        detection_ref(METHOD, MODEL, cfg_hash, "positives", "L1", "javascript", "dev")
    )
    assert set(positives["status"]) == {"NOT_APPLICABLE"}
    manifest = facade.store.read_manifest(threshold_ref(METHOD, MODEL, "javascript", cfg_hash))
    assert manifest is not None and manifest.extra["not_applicable"] is True
    cell = Cell(method=METHOD, model_id=MODEL, level="L1", language="javascript", split="dev")
    MetricsStage(js).run(cell, StageContext(js, facade.store, facade.provenance, "metrics", cell))
    ref = metrics_ref(METHOD, MODEL, cfg_hash, "L1", "javascript", "dev")
    assert facade.store.read_table(ref).empty
    manifest = facade.store.read_manifest(ref)
    assert manifest is not None and manifest.extra["not_applicable"] is True


def test_neg_human_uses_integration_only_where_the_part_has_one(cfg: ExperimentConfig) -> None:
    """Checks that the human negatives use the integration set only where the split has one.

    By SPEC §10.2 the human negatives of L1 test Python are only the native ones.

    Args:
        cfg: Real configuration.
    """
    stage = DetectStage(cfg)
    model = cfg.models[0]
    for lang, split, expected in (
        ("python", "test", [native_ref(Language.PYTHON)]),
        ("python", "dev", [native_ref(Language.PYTHON), integration_ref(Language.PYTHON, "dev")]),
        ("java", "test", [native_ref(Language.JAVA), integration_ref(Language.JAVA, "test")]),
    ):
        cell = Cell(method="sweet", model_id=model, level="L1", language=lang, split=split)
        assert stage._sample_refs(cell)["neg_human"] == expected


def test_outlier_configurations_share_the_default_twin(cfg: ExperimentConfig) -> None:
    """Checks that every ``outlier_scale`` configuration uses the twin of the default one (D32).

    The twin does not use the processor, so all the configurations share the twin of the
    default: for the detection of the twin LLM negatives, and as the reference of ΔPass@1 in
    ``tune`` and ``metrics``. The watermarked samples stay per configuration. The twin is
    generated and executed under the frozen configuration ``h`` but with the hash of the
    default; without outliers (official code) the twin hash is that of the configuration.

    Args:
        cfg: Real configuration.
    """
    import dataclasses

    from bench.hpo.grid import load_grid
    from bench.pipeline.stages.execute import ExecuteStage
    from bench.pipeline.stages.tune import TuneStage
    from bench.pipeline.stages.watermark import (
        BaselineTwinStage,
        baseline_twin_ref,
        make_adapter,
        twin_config_hash,
    )

    adapter = make_adapter(cfg, METHOD)
    default_hash = adapter.config_hash({})
    model = cfg.models[0]
    points = load_grid(METHOD).candidates()
    assert sorted(p.hparams["outlier_scale"] for p in points) == [1.0, 1.5, 3.0]
    for point in points:
        h = adapter.config_hash(point.hparams)
        assert h != default_hash
        assert twin_config_hash(cfg, adapter, h) == default_hash
        cell = Cell(
            method=METHOD, model_id=model, level="L1", language="python", split="dev", config_hash=h
        )
        refs = DetectStage(cfg)._sample_refs(cell)
        assert refs["neg_llm_twin"] == [
            baseline_twin_ref(METHOD, model, default_hash, "L1", "python", "dev")
        ]
        assert refs["positives"][0].path.as_posix().count(h) == 1
        twin_exec = execution_ref(
            Cell(
                source="baseline_twin",
                method=METHOD,
                model_id=model,
                level="L1",
                language="python",
                split="dev",
            ),
            default_hash,
        )
        tune_cell = Cell(method=METHOD, model_id=model, language="python")
        assert twin_exec in TuneStage(cfg)._refs(tune_cell, h)["reference"]
        assert MetricsStage(cfg)._refs(cell)["exec_twin"] == twin_exec
        twin_cell = dataclasses.replace(cell, source="baseline_twin")
        assert BaselineTwinStage(cfg).outputs(cell) == refs["neg_llm_twin"]
        assert "outlier_scale" not in BaselineTwinStage(cfg).cell_config(cell)[0]
        assert ExecuteStage(cfg).config_hash(twin_cell) == default_hash
        assert ExecuteStage(cfg).samples_ref(twin_cell) == refs["neg_llm_twin"][0]
    assert twin_config_hash(cfg, adapter, default_hash) == default_hash
