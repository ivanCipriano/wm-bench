"""Negative control of the attacks (D34) on fake data.

Tests the grid points with ``negative_control``, the cells of the three stages, the rewriting
of the baseline with a fake attacker, the references of the detection and the metrics (FPR on
the rewritten baseline, AUROC between rewritten samples).

Attributes:
    METHOD: Watermarking method of the tests.
    MODEL: Identifier of the model.
    LANG: Language.
    CODES: Code of the two baseline samples; the second one is empty.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import pytest

from bench.attacks.base import grid_attacks, negative_control_attacks
from bench.attacks.llm import Completion
from bench.config.resources import ResourceClass, ResourcePolicy
from bench.config.schema import ExperimentConfig
from bench.domain.enums import Source
from bench.domain.ids import sample_id
from bench.domain.models import CodeSample, Problem, ThresholdSet
from bench.pipeline.facade import BenchmarkFacade
from bench.pipeline.stage import Cell, CellPlanner, StageContext
from bench.pipeline.stages.attack import AttackStage, attacked_subject
from bench.pipeline.stages.attack_control import (
    AttackBaselineStage,
    DetectAttackControlStage,
    MetricsAttackControlStage,
    attacked_baseline_ref,
    control_detection_ref,
)
from bench.pipeline.stages.calibrate import threshold_ref
from bench.pipeline.stages.detect import detection_ref
from bench.pipeline.stages.generate_baseline import baseline_ref, problems_ref
from bench.pipeline.stages.watermark import WatermarkStage
from bench.store.refs import ArtifactRef
from tests.conftest import rebuild

METHOD, MODEL, LANG = "acw", "qwen25_coder_7b", "python"
CODES = ["def f(a, b):\n    return a + b\n", ""]


@pytest.fixture
def ccfg(cfg: ExperimentConfig) -> ExperimentConfig:
    """Restricts the real configuration to ACW, Qwen, Python L1 dev and attack T2.2.

    Args:
        cfg: Real configuration.

    Returns:
        The configuration of the ``attack_baseline`` stage.
    """
    return rebuild(
        cfg,
        stage="attack_baseline",
        methods=[METHOD],
        models=[MODEL],
        languages=[LANG],
        levels=["L1"],
        splits=["dev"],
        attacks=["T2.2"],
    )


def _full_rewrite_hash() -> str:
    """Returns the parameter hash of the ``full_rewrite`` variant of T2.2."""
    (h,) = (h for h, a in grid_attacks("T2.2").items() if a.params["variant"] == "full_rewrite")
    return h


def test_only_full_rewrite_has_the_control(ccfg: ExperimentConfig) -> None:
    """Checks that only the ``full_rewrite`` variant of T2.2 has a negative control.

    The attack stage still has cells for both variants. The cells and the resources of the
    three control stages are checked too: the baseline is rewritten on GPU, the detection of
    the control follows the method (CPU for ACW, GPU for STONE), the metrics run on CPU.

    Args:
        ccfg: Configuration restricted to T2.2.
    """
    assert list(negative_control_attacks("T2.2")) == [_full_rewrite_hash()]
    assert negative_control_attacks("T1.4") == {}
    planner = CellPlanner(ccfg)
    assert len(planner.cells_for(AttackStage)) == 2
    (base,) = planner.cells_for(AttackBaselineStage)
    assert base.method is None and base.attack_params_hash == _full_rewrite_hash()
    for stage in (DetectAttackControlStage, MetricsAttackControlStage):
        (cell,) = planner.cells_for(stage)
        assert cell.method == METHOD and cell.attack_params_hash == _full_rewrite_hash()
    policy = ResourcePolicy(ccfg.resources, {}, ccfg.slurm)
    assert policy.resource_for("attack_baseline", attack="T2.2") is ResourceClass.GPU_NVIDIA
    assert policy.resource_for("detect_attack_control", method="acw") is ResourceClass.CPU
    assert policy.resource_for("detect_attack_control", method="stone") is ResourceClass.GPU_NVIDIA
    assert policy.resource_for("metrics_attack_control") is ResourceClass.CPU


class FakeLLM:
    """Fake attacker LLM that rewrites every code with a different variable name.

    Attributes:
        calls: Number of conversations received.
    """

    def __init__(self) -> None:
        """Initializes the counter of conversations."""
        self.calls = 0

    def generate(self, conversations: Sequence[list[dict[str, str]]]) -> list[Completion]:
        """Returns the same rewritten function for every conversation.

        Args:
            conversations: Conversations to complete.

        Returns:
            One completion per conversation.
        """
        self.calls += len(conversations)
        text = "```python\ndef f(a, b):\n    total = a + b\n    return total\n```"
        return [Completion(text, 12, False) for _ in conversations]

    def info(self) -> dict[str, Any]:
        """Returns the description of the fake attacker."""
        return {"model_id": "fake"}


def _write(facade: BenchmarkFacade, ref: ArtifactRef, obj: Any) -> None:
    """Writes a table or a model to the store with a minimal manifest.

    Args:
        facade: Facade whose store is written.
        ref: Reference of the artifact.
        obj: Table (``pd.DataFrame``) or model to write.
    """
    ctx = StageContext(facade.cfg, facade.store, facade.provenance, "test", Cell())
    manifest = ctx.make_manifest(ref, n_rows_in=None, n_rows_out=None, n_rows_expected=None)
    if isinstance(obj, pd.DataFrame):
        facade.store.write_table(ref, obj, manifest)
    else:
        facade.store.write_model(ref, obj, manifest)


def _baseline(facade: BenchmarkFacade) -> list[CodeSample]:
    """Writes one MBPP problem and its baseline samples, one per entry of ``CODES``.

    Args:
        facade: Facade whose store is written.

    Returns:
        The baseline samples.
    """
    problem = Problem(
        problem_key="mbpp/1", dataset="mbppplus", level="L1", language=LANG, split="dev",
        prompt_text="", entry_point="f", canonical_solution=None, test_ref=None,
        contamination_risk=False, loc_to_generate=None,
    )  # fmt: skip
    samples = [
        CodeSample(
            sample_id=sample_id(
                source="llm_baseline",
                problem_key="mbpp/1",
                language=LANG,
                model_id=MODEL,
                sample_index=i,
            ),  # fmt: skip
            problem_key="mbpp/1",
            dataset="mbppplus",
            language=LANG,
            level="L1",
            split="dev",
            source=Source.LLM_BASELINE,
            model_id=MODEL,
            method=None,
            config_hash=None,
            key_id=None,
            sample_index=i,
            seed=i,
            raw_output=code,
            code=code,
            extraction_ok=bool(code),
            embed_status=None,
            expected_message=None,
            parent_id=None,
            attack_id=None,
            attack_params_hash=None,
            attack_status=None,
            contamination_risk=False,
        )  # fmt: skip
        for i, code in enumerate(CODES)
    ]
    _write(facade, problems_ref("L1", LANG), pd.DataFrame([problem.model_dump(mode="json")]))
    rows = pd.DataFrame([s.model_dump(mode="json") for s in samples])
    _write(facade, baseline_ref(MODEL, "L1", LANG, "dev"), rows)
    return samples


def test_attack_baseline_rewrites_each_baseline_sample(ccfg: ExperimentConfig) -> None:
    """Checks that ``attack_baseline`` rewrites every baseline sample with the attacker.

    There is one attacked sample per parent (I1), without a method; the empty code stays
    ``UNCHANGED``. The manifest records the attacker and the hash of the prompts.

    Args:
        ccfg: Configuration restricted to T2.2.
    """
    facade = BenchmarkFacade(ccfg)
    parents = _baseline(facade)
    stage = AttackBaselineStage(ccfg)
    (cell,) = CellPlanner(ccfg).cells_for(AttackBaselineStage)
    attack = stage.attack(cell)
    p = attack.params
    llm = FakeLLM()
    stage._llms[(p["attacker"], p["max_new_tokens"], p["batch_size"])] = llm  # type: ignore[assignment]
    ctx = StageContext(ccfg, facade.store, facade.provenance, stage.name, cell)
    stage.run(cell, ctx)
    (ref,) = stage.outputs(cell)
    assert ref == attacked_baseline_ref("T2.2", _full_rewrite_hash(), MODEL, "L1", LANG, "dev")
    table = facade.store.read_table(ref)
    assert len(table) == len(parents)
    assert list(table["parent_id"]) == [s.sample_id for s in parents]
    assert set(table["source"]) == {"attacked"} and table["method"].isna().all()
    assert list(table["attack_status"]) == ["APPLIED", "UNCHANGED"]
    assert "total" in table.loc[0, "code"]
    assert llm.calls == 1
    extra = facade.store.read_manifest(ref).extra  # type: ignore[union-attr]
    assert extra["attacker"] == {"model_id": "fake"} and "prompts_sha256" in extra


def _detections(scores: list[float]) -> pd.DataFrame:
    """Builds successful detections with the given scores, alternating two problems.

    Args:
        scores: Detection scores.

    Returns:
        The detection table.
    """
    return pd.DataFrame(
        {
            "problem_key": [f"mbpp/{i % 2}" for i in range(len(scores))],
            "status": ["OK"] * len(scores),
            "score": scores,
            "embed_status": [None] * len(scores),
            "extra_json": ["{}"] * len(scores),
        }
    )


def test_control_metrics(ccfg: ExperimentConfig) -> None:
    """Checks the detection references and the metrics of the negative control.

    With a threshold of 1.0, the rewritten watermarked samples give a TPR of 0.5, the rewritten
    baseline an FPR of 0.25 and the original LLM negatives an FPR of 0; the AUROC between the
    rewritten watermarked and the rewritten baseline samples is 0.625.

    Args:
        ccfg: Configuration restricted to T2.2.
    """
    cfg = rebuild(ccfg, stage="metrics_attack_control")
    facade = BenchmarkFacade(cfg)
    h = _full_rewrite_hash()
    cfg_hash = WatermarkStage(cfg).config_hash(METHOD)
    (cell,) = CellPlanner(cfg).cells_for(MetricsAttackControlStage)
    det = DetectAttackControlStage(cfg)
    assert det.cell_subjects(cell) == (f"neg_attacked/T2.2/{h}",)
    assert attacked_baseline_ref("T2.2", h, MODEL, "L1", LANG, "dev") in det.inputs(cell)
    (out,) = det.outputs(cell)
    assert out == control_detection_ref(METHOD, MODEL, cfg_hash, "T2.2", h, "L1", LANG, "dev")
    assert out.path.as_posix() == (
        f"detection/{METHOD}/{MODEL}/{cfg_hash}/neg_attacked/T2.2/{h}/L1_{LANG}_dev.parquet"
    )

    def dref(subject: str) -> ArtifactRef:
        """Returns the reference of the detections of a subject on Python L1 dev."""
        return detection_ref(METHOD, MODEL, cfg_hash, subject, "L1", LANG, "dev")

    _write(facade, dref(attacked_subject("T2.2", h)), _detections([5.0, 5.0, 0.0, 0.0]))
    _write(facade, out, _detections([0.0, 0.0, 5.0, 0.0]))
    _write(facade, dref("neg_llm"), _detections([0.0, 0.0, 0.0, 0.0]))
    thresholds = ThresholdSet(
        method=METHOD, model_id=MODEL, language=LANG, config_hash=cfg_hash, target_fpr=0.01,
        threshold=1.0, achieved_fpr_dev=0.01, n_negatives=100, underpowered=False,
        created_at=datetime.now(UTC), negatives_ref="x", levels=["L1"],
    )  # fmt: skip
    _write(facade, threshold_ref(METHOD, MODEL, LANG, cfg_hash, ["L1"]), thresholds)
    assert facade.run_stage("metrics_attack_control").ran == 1
    stage = MetricsAttackControlStage(cfg)
    (ref,) = stage.outputs(cell)
    assert ref.path.as_posix().startswith(f"metrics/attack_control/T2.2/{h}/{METHOD}/")
    table = facade.store.read_table(ref)
    values = dict(zip(table["name"], table["value"], strict=True))
    assert values["tpr_at_fpr"] == pytest.approx(0.5)
    assert values["fpr_llm_rewritten"] == pytest.approx(0.25)
    assert values["fpr_llm_original"] == pytest.approx(0.0)
    assert values["auroc_rewritten"] == pytest.approx(0.625)
