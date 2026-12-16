"""Acceptance criteria of Milestone 4 on the real artifacts of the execution.

Requires ``evalplus_groundtruth`` and ``execute`` (canonical solutions and L1 baseline).

Attributes:
    MODELS: Identifiers of the two models.
"""

from __future__ import annotations

import pytest
import yaml

from bench.config.builder import config_dir
from bench.config.schema import ExperimentConfig
from bench.domain.enums import Language
from bench.pipeline.stage import Cell
from bench.pipeline.stages.execute import execution_ref
from bench.pipeline.stages.generate_baseline import baseline_ref, problems_ref
from bench.store.artifact_store import ArtifactStore
from tests.integration.conftest import languages_under_test, require

pytestmark = pytest.mark.data

MODELS = ("qwen25_coder_7b", "deepseek_coder_6p7b")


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


def known_anomalies() -> set[tuple[str, str]]:
    """Reads the documented anomalies of the canonical solutions.

    Returns:
        The ``(language, problem_key)`` pairs listed in ``execution/known_anomalies.yaml`` of
        the configuration directory.
    """
    data = yaml.safe_load(
        (config_dir() / "execution" / "known_anomalies.yaml").read_text(encoding="utf-8")
    )
    return {(a["language"], a["problem_key"]) for a in data.get("anomalies") or []}


@pytest.mark.parametrize("lang", languages_under_test())
def test_canonical_solutions_pass(
    store: ArtifactStore, data_cfg: ExperimentConfig, lang: Language
) -> None:
    """Checks that the canonical solutions pass, except for documented anomalies.

    Each canonical solution is executed several times (ADR-007), so there must be
    ``canonical_repeats`` records per problem.

    Args:
        store: Artifact store.
        data_cfg: Real configuration.
        lang: Language.
    """
    cell = Cell(source="canonical", level="L1", language=str(lang))
    ref = execution_ref(cell)
    require(store.manifest_of(ref), f"execution {ref.path} (run execute)")
    assert store.verify(ref)
    problems = store.read_table(problems_ref("L1", lang))
    df = store.read_table(ref)
    repeats = data_cfg.execution.canonical_repeats
    assert len(df) == len(problems) * repeats
    assert set(df["problem_key"]) == set(problems["problem_key"])
    failing = {(str(lang), k) for k in df.loc[df["status"] != "PASSED", "problem_key"]}
    undocumented = failing - known_anomalies()
    assert (
        not undocumented
    ), f"canonical failures not in known_anomalies.yaml: {sorted(undocumented)}"


@pytest.mark.parametrize(
    ("model", "lang", "split"),
    [(m, lang, s) for m in MODELS for lang in languages_under_test() for s in ("dev", "test")],
)
def test_one_record_per_baseline_sample(
    store: ArtifactStore, model: str, lang: Language, split: str
) -> None:
    """Checks that the execution has exactly one record per baseline sample (I1).

    The records must carry the hash of the sandbox image of the manifest, and the manifest must
    report no sandbox error: those would be executions to repeat, not outcomes of the code.

    Args:
        store: Artifact store.
        model: Identifier of the model.
        lang: Language.
        split: ``"dev"`` or ``"test"``.
    """
    cell = Cell(source="llm_baseline", model_id=model, level="L1", language=str(lang), split=split)
    ref = execution_ref(cell)
    require(store.manifest_of(ref), f"execution {ref.path} (run execute)")
    assert store.verify(ref)
    samples = store.read_table(baseline_ref(model, "L1", lang, split))
    df = store.read_table(ref)
    assert len(df) == len(samples)
    assert set(df["sample_id"]) == set(samples["sample_id"])
    assert df["sample_id"].is_unique
    manifest = store.read_manifest(ref)
    assert manifest is not None and manifest.sandbox_image_hash
    assert set(df["sandbox_image_hash"]) == {manifest.sandbox_image_hash}
    assert manifest.extra["status_counts"]["SANDBOX_ERROR"] == 0
