"""STONE adapter and ``watermark`` stage without GPU.

The real worker is replaced by the ``echo`` test shim (same protocol, no model). The tests
check the hyperparameters, the key, ``NOT_APPLICABLE`` for JavaScript without a worker, I1,
the resume and the manifest of the stage.

Attributes:
    MODEL: Identifier of the model of the tests.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest
from bench_contracts import WorkerItem, WorkerRequest

import bench.pipeline.stages.watermark as wm
from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError
from bench.methods.adapters.stone import StoneAdapter
from bench.methods.base import MethodAdapter
from bench.methods.worker_client import WorkerClient, WorkerRun
from bench.pipeline.facade import BenchmarkFacade
from bench.pipeline.stage import Cell, CellPlanner
from tests.conftest import REPO_ROOT, rebuild
from tests.datafix import HE_DEV, MBPP_DEV, build_tiny_datasets, tiny_config

MODEL = "qwen25_coder_7b"


class EchoClient(WorkerClient):
    """Real worker client that always runs the ``echo`` shim with the interpreter of the tests.

    Attributes:
        calls: Method of each run, in order; reset by the fixtures.
    """

    calls: ClassVar[list[str]] = []

    def run(
        self,
        env_name: str,
        method: str,
        request: WorkerRequest,
        items: Any,
        source: Any = None,
        secrets: Any = (),
    ) -> WorkerRun:  # type: ignore[override]
        """Records the method and runs the ``echo`` shim in the ``test`` environment.

        Args:
            env_name: Environment; ignored.
            method: Method, recorded in ``calls``.
            request: Worker request.
            items: Items of the request.
            source: Source of the method; ignored.
            secrets: Secrets passed to the worker.

        Returns:
            The run of the worker.
        """
        EchoClient.calls.append(method)
        return super().run("test", "echo", request, items, None, secrets)

    def introspect(
        self, env_name: str, method: str, source: Any = None, timeout_s: float = 600
    ) -> dict[str, Any]:  # type: ignore[override]
        """Returns a fake description of the environment of the method."""
        return {"method": method, "python": "test", "packages_sha256": "0" * 64}


def echo_client(cfg: ExperimentConfig, timeout_s: float) -> WorkerClient:
    """Builds an ``EchoClient`` with the current interpreter as the ``test`` environment.

    Args:
        cfg: Configuration; ignored.
        timeout_s: Timeout of the worker in seconds.

    Returns:
        The client.
    """
    return EchoClient(
        envs={"test": Path(sys.executable)},
        shims_root=REPO_ROOT / "shims",
        timeout_s=timeout_s,
        extra_pythonpath=[REPO_ROOT / "packages" / "bench-contracts"],
    )


@pytest.fixture(autouse=True)
def fake_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixes the source commit of the methods for every test.

    Args:
        monkeypatch: Pytest fixture used to replace it.
    """
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: "b" * 40)


def adapter(cfg: ExperimentConfig) -> StoneAdapter:
    """Returns the STONE adapter with the ``echo`` worker.

    Args:
        cfg: Real configuration.

    Returns:
        The adapter.
    """
    return StoneAdapter(cfg.methods_catalog["stone"], cfg, echo_client(cfg, 60))


def test_stone_hparams_and_key(cfg: ExperimentConfig) -> None:
    """Checks the STONE hyperparameters, the key, the languages and the configuration hash.

    Args:
        cfg: Real configuration.
    """
    a = adapter(cfg)
    assert a.default_hparams() == {"gamma": 0.5, "delta": 1.0}
    native = a.to_native_hparams(a.default_hparams())
    assert native == {
        "gamma": 0.5,
        "delta": 1.0,
        "skipping_rule": "all_pl",
        "watermark_on_pl": "False",
        "prefix_length": 0,
        "z_threshold": 10.0,
        "vocab_size": None,
    }
    with pytest.raises(ConfigError, match="unknown"):
        a.to_native_hparams({"gamma": 0.5, "delta": 1.0, "hash_key": 3})
    with pytest.raises(ConfigError, match="gamma"):
        a.to_native_hparams({"gamma": 1.5, "delta": 1.0})
    assert a.key("k1") == a.key("k1") != a.key("k2") and 0 <= a.key("k1") < 2**31
    assert a.supports("python") and a.supports("cpp") and not a.supports("javascript")
    h = a.config_hash(a.default_hparams())
    assert len(h) == 12 and h != a.config_hash({"gamma": 0.5, "delta": 0.5})
    assert a.source().pythonpath.name == "stone_implementation"


@pytest.fixture
def facade(cfg: ExperimentConfig, monkeypatch: pytest.MonkeyPatch) -> BenchmarkFacade:
    """Prepares the ``tiny`` data and returns the facade of STONE with the ``echo`` worker.

    Args:
        cfg: Real configuration.
        monkeypatch: Pytest fixture used to replace the worker factory.

    Returns:
        The facade for Python and JavaScript, dev only.
    """
    build_tiny_datasets(cfg.paths.datasets)
    tcfg = tiny_config(cfg)
    BenchmarkFacade(tcfg).run_stage("prepare_data")
    tcfg = rebuild(
        tcfg, methods=["stone"], models=[MODEL], languages=["python", "javascript"], splits=["dev"]
    )
    monkeypatch.setattr(wm, "WORKER_FACTORY", echo_client)
    EchoClient.calls = []
    return BenchmarkFacade(tcfg)


def test_cells_of_watermark(facade: BenchmarkFacade) -> None:
    """Checks the cells of the ``watermark`` stage.

    Args:
        facade: Facade of STONE with the ``echo`` worker.
    """
    cells = CellPlanner(facade.cfg).cells_for(wm.WatermarkStage)
    assert {(c.method, c.language) for c in cells} == {("stone", "python"), ("stone", "javascript")}


def test_watermark_stage_rows_statuses_and_resume(facade: BenchmarkFacade) -> None:
    """Checks the rows, the statuses, the manifest and the resume of the stage.

    Python has ``n`` samples per problem (I1), all with the seed of the problem: STONE uses the
    seed of the baseline (D9). JavaScript gets ``n`` ``NOT_APPLICABLE`` rows per problem, without
    calling the worker. A second run skips everything.

    Args:
        facade: Facade of STONE with the ``echo`` worker.
    """
    report = facade.run_stage("watermark")
    assert report.ran == 2
    stage = wm.WatermarkStage(facade.cfg)
    n = facade.cfg.decoding["level1"].n
    cfg_hash = stage.config_hash("stone")
    py = facade.store.read_table(
        wm.watermarked_ref("stone", MODEL, cfg_hash, "L1", "python", "dev")
    )
    js = facade.store.read_table(
        wm.watermarked_ref("stone", MODEL, cfg_hash, "L1", "javascript", "dev")
    )
    assert len(py) == (HE_DEV + MBPP_DEV) * n
    assert set(py["embed_status"]) == {"OK"} and set(py["source"]) == {"llm_watermarked"}
    assert set(py["method"]) == {"stone"} and set(py["config_hash"]) == {cfg_hash}
    assert set(py["key_id"]) == {"k1"} and py["sample_id"].is_unique
    for _, group in py.groupby("problem_key"):
        assert sorted(group["sample_index"]) == list(range(n)) and group["seed"].nunique() == 1
    assert len(js) == HE_DEV * n and set(js["embed_status"]) == {"NOT_APPLICABLE"}
    assert not js["extraction_ok"].any() and EchoClient.calls == ["stone"]
    manifest = facade.store.read_manifest(
        wm.watermarked_ref("stone", MODEL, cfg_hash, "L1", "python", "dev")
    )
    assert manifest is not None and manifest.config_hash == cfg_hash
    extra = manifest.extra
    assert extra["native_hparams"]["delta"] == 1.0 and extra["key_id"] == "k1"
    assert extra["seed_scheme"] == "per_problem"
    assert extra["embed_status_counts"] == {"OK": len(py)}
    assert manifest.worker_env is not None and manifest.worker_packages_sha256 == "0" * 64
    assert manifest.n_rows_expected == manifest.n_rows_out
    assert facade.run_stage("watermark").ran == 0


def test_same_seed_as_the_baseline(facade: BenchmarkFacade) -> None:
    """Checks that each sample has the generation seed of the baseline.

    Args:
        facade: Facade of STONE with the ``echo`` worker.
    """
    from bench.generation.hf_generator import generation_seed

    facade.run_stage(
        "watermark",
        cells=[Cell(method="stone", model_id=MODEL, level="L1", language="python", split="dev")],
    )
    stage = wm.WatermarkStage(facade.cfg)
    df = facade.store.read_table(
        wm.watermarked_ref("stone", MODEL, stage.config_hash("stone"), "L1", "python", "dev")
    )
    for row in df.itertuples(index=False):
        assert row.seed == generation_seed(20261001, MODEL, row.problem_key, "python")


def test_worker_items_carry_the_prompt_and_the_neutral_decoding(facade: BenchmarkFacade) -> None:
    """Checks that the request has the decoding of L1 and the items carry the prompt.

    Args:
        facade: Facade of STONE with the ``echo`` worker.
    """
    import json

    cell = Cell(method="stone", model_id=MODEL, level="L1", language="python", split="dev")
    facade.run_stage("watermark", cells=[cell])
    stage = wm.WatermarkStage(facade.cfg)
    run_dir = (
        facade.store.root
        / "_runs"
        / "watermark"
        / "stone"
        / MODEL
        / stage.config_hash("stone")
        / "L1_python_dev"
    )
    request = json.loads((run_dir / "request.json").read_text(encoding="utf-8"))
    assert request["decoding"]["temperature"] == 0.2 and request["decoding"]["top_k"] == 0
    assert request["decoding"]["num_return_sequences"] == facade.cfg.decoding["level1"].n
    assert request["decoding"]["torch_dtype"] == "bfloat16"
    assert request["hparams"]["vocab_size"] is None and request["key_id"] == "k1"
    first = WorkerItem.from_dict(
        json.loads((run_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()[0])
    )
    assert first.prompt_messages is not None and first.prompt_messages[0]["role"] == "system"


def test_shims_are_python39_compatible() -> None:
    """Checks that the shims and the STONE oracle scripts can run on Python 3.9.

    They must parse with the 3.9 grammar (no ``match`` and the like), use
    ``from __future__ import annotations``, not use ``zip(strict=)`` and not import ``bench``.
    """
    stone_env_scripts = [
        REPO_ROOT / "tests" / "oracle" / f"stone_{n}.py" for n in ("original", "rowwise")
    ]
    for path in sorted((REPO_ROOT / "shims").rglob("*.py")) + stone_env_scripts:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, feature_version=(3, 9))
        if path.name != "__init__.py":
            assert "from __future__ import annotations" in source, path
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword):
                assert node.arg != "strict", f"{path}: zip(strict=) needs Python 3.10"
            if isinstance(node, ast.Import | ast.ImportFrom):
                module = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
                assert not (module or "").startswith("bench."), f"{path} imports {module}"


def test_baseline_twin_stage(cfg: ExperimentConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks the twin baseline of MCGMark (D20).

    The rows are ``llm_baseline`` with the method, one per sample (I1), each with its own seed;
    the manifest records that there is no watermark. A method without twin raises
    ``ConfigError``.

    Args:
        cfg: Real configuration.
        monkeypatch: Pytest fixture used to replace the worker factory.
    """
    build_tiny_datasets(cfg.paths.datasets)
    tcfg = tiny_config(cfg)
    BenchmarkFacade(tcfg).run_stage("prepare_data")
    tcfg = rebuild(tcfg, methods=["mcgmark"], models=[MODEL], languages=["python"], splits=["dev"])
    monkeypatch.setattr(wm, "WORKER_FACTORY", echo_client)
    facade = BenchmarkFacade(tcfg)
    report = facade.run_stage("generate_baseline_twin")
    assert report.ran == 1
    stage = wm.BaselineTwinStage(facade.cfg)
    cfg_hash = stage.config_hash("mcgmark")
    ref = wm.baseline_twin_ref("mcgmark", MODEL, cfg_hash, "L1", "python", "dev")
    assert str(ref.path).startswith(f"baseline/{MODEL}/twin/mcgmark/")
    twin = facade.store.read_table(ref)
    n = facade.cfg.decoding["level1"].n
    assert len(twin) == (HE_DEV + MBPP_DEV) * n
    assert set(twin["source"]) == {"llm_baseline"} and set(twin["method"]) == {"mcgmark"}
    assert twin["key_id"].isna().all() and twin["embed_status"].isna().all()
    for _, group in twin.groupby("problem_key"):
        assert group["seed"].nunique() == n
    manifest = facade.store.read_manifest(ref)
    assert manifest is not None and manifest.extra["watermark"] is False
    assert manifest.extra["seed_scheme"] == "per_sample" and manifest.extra["key_id"] is None
    assert manifest.extra["native_hparams"]["watermark"] is False
    assert manifest.extra["embed_status_counts"] == {"OK": len(twin)}
    with pytest.raises(ConfigError, match="twin"):
        stage.run(
            Cell(method="stone", model_id=MODEL, level="L1", language="python", split="dev"), None
        )  # type: ignore[arg-type]


def test_watermark_rows_carry_embed_columns(facade: BenchmarkFacade) -> None:
    """Checks that ``n_sites`` and ``n_generated_tokens`` are always there (``None`` if unmeasured).

    Args:
        facade: Facade of STONE with the ``echo`` worker.
    """
    facade.run_stage("watermark")
    stage = wm.WatermarkStage(facade.cfg)
    ref = wm.watermarked_ref("stone", MODEL, stage.config_hash("stone"), "L1", "python", "dev")
    df = facade.store.read_table(ref)
    assert {"n_sites", "n_generated_tokens"} <= set(df.columns)
    assert df["n_sites"].isna().all()
    manifest = facade.store.read_manifest(ref)
    assert manifest is not None and manifest.extra["embed_success_rate"] == 1.0
    assert manifest.extra["n_sites"] is None


def test_post_hoc_stage_marks_the_baseline(
    cfg: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that ACW (CodeEmbedder) marks each sample of the baseline.

    There is one marked sample per baseline sample (I1), linked by ``parent_id``.

    Args:
        cfg: Real configuration.
        monkeypatch: Pytest fixture used to replace the backend and the worker factory.
    """
    import bench.pipeline.stages.generate_baseline as gb
    from tests.unit.test_generate_baseline import FakeBackend

    build_tiny_datasets(cfg.paths.datasets)
    tcfg = tiny_config(cfg)
    BenchmarkFacade(tcfg).run_stage("prepare_data")
    tcfg = rebuild(tcfg, methods=["acw"], models=[MODEL], languages=["python"], splits=["dev"])
    FakeBackend.calls = []
    FakeBackend.fail_after = None
    monkeypatch.setattr(gb, "BACKEND_FACTORY", FakeBackend)
    monkeypatch.setattr(wm, "WORKER_FACTORY", echo_client)
    facade = BenchmarkFacade(tcfg)
    facade.run_stage("generate_baseline")
    report = facade.run_stage("watermark")
    assert report.ran == 1
    stage = wm.WatermarkStage(facade.cfg)
    assert any(
        r.kind == "baseline"
        for r in stage.inputs(next(iter(CellPlanner(facade.cfg).cells_for(wm.WatermarkStage))))
    )
    ref = wm.watermarked_ref("acw", MODEL, stage.config_hash("acw"), "L1", "python", "dev")
    marked = facade.store.read_table(ref)
    baseline = facade.store.read_table(gb.baseline_ref(MODEL, "L1", "python", "dev"))
    assert len(marked) == len(baseline)
    assert set(marked["parent_id"]) == set(baseline["sample_id"])
    assert set(marked["source"]) == {"llm_watermarked"} and set(marked["method"]) == {"acw"}
    manifest = facade.store.read_manifest(ref)
    assert manifest is not None and manifest.extra["seed_scheme"] == "baseline"
    assert manifest.n_rows_expected == manifest.n_rows_out
