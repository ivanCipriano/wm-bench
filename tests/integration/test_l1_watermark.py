"""Criteria of Milestone 5 on the real artifacts of STONE (L1 dev, default configuration).

Attributes:
    MODELS: Identifiers of the two models.
    N: Number of samples per problem.
"""

from __future__ import annotations

import pytest

from bench.config.schema import ExperimentConfig
from bench.domain.enums import Language
from bench.generation.hf_generator import generation_seed
from bench.pipeline.stages.generate_baseline import problems_ref
from bench.pipeline.stages.watermark import WatermarkStage, watermarked_ref
from bench.store.artifact_store import ArtifactStore
from tests.integration.conftest import languages_under_test, require

pytestmark = pytest.mark.data

MODELS = ("qwen25_coder_7b", "deepseek_coder_6p7b")
N = 6


@pytest.fixture(scope="module")
def store(data_cfg: ExperimentConfig) -> ArtifactStore:
    """Opens the artifact store, skipping the tests if ``prepare_data`` has not run.

    Args:
        data_cfg: Real configuration.

    Returns:
        The artifact store of the configuration.
    """
    store = ArtifactStore(data_cfg.paths.artifacts)
    require(store.manifest_of(problems_ref("L1", Language.PYTHON)), "prepare_data artifacts")
    return store


@pytest.mark.parametrize(
    ("model", "lang"), [(m, lang) for m in MODELS for lang in languages_under_test()]
)
def test_stone_dev_cell(
    store: ArtifactStore, data_cfg: ExperimentConfig, model: str, lang: Language
) -> None:
    """Checks the watermarked dev samples of STONE for one model and language.

    There must be ``N`` samples per dev problem (I1), with unique ids, the configuration hash of
    STONE and the generation seed of their problem, and the manifest must have all the
    expected rows. For JavaScript, STONE does not apply (audit of STONE §4) and every sample is
    ``NOT_APPLICABLE``. For the other languages the worker must miss no result, more than 99%
    of the embeddings must succeed, the generation must use temperature 0.2, ``top_p`` 0.95
    and ``top_k`` 0, and the manifest must record the source commit of the worker.

    Args:
        store: Artifact store.
        data_cfg: Real configuration.
        model: Identifier of the model.
        lang: Language.
    """
    stage = WatermarkStage(data_cfg)
    cfg_hash = stage.config_hash("stone")
    ref = watermarked_ref("stone", model, cfg_hash, "L1", str(lang), "dev")
    require(store.manifest_of(ref), f"watermarked {ref.path} (run watermark)")
    assert store.verify(ref)
    problems = store.read_table(problems_ref("L1", lang))
    problems = problems[problems["split"] == "dev"]
    df = store.read_table(ref)
    assert len(df) == len(problems) * N
    assert set(df["problem_key"]) == set(problems["problem_key"])
    assert df["sample_id"].is_unique and set(df["config_hash"]) == {cfg_hash}
    for key, group in df.groupby("problem_key"):
        assert sorted(group["sample_index"]) == list(range(N)), key
        assert set(group["seed"]) == {
            generation_seed(data_cfg.global_seed, model, str(key), str(lang))
        }
    manifest = store.read_manifest(ref)
    assert manifest is not None and manifest.n_rows_out == manifest.n_rows_expected
    extra = manifest.extra
    if lang is Language.JAVASCRIPT:
        assert set(df["embed_status"]) == {"NOT_APPLICABLE"}
        return
    assert extra["worker"]["missing_results"] == 0
    assert set(df["embed_status"]) <= {"OK", "FAILED"}
    assert (df["embed_status"] == "OK").mean() > 0.99
    generation = extra["generation_config"]
    assert (
        generation["temperature"] == 0.2
        and generation["top_p"] == 0.95
        and generation["top_k"] == 0
    )
    assert manifest.worker_env is not None and manifest.worker_env["source_commit"]
