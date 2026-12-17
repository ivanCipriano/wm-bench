"""Tests of the real configuration (``configs/``) and of the ``ExperimentBuilder``."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

import pytest
from pydantic import ValidationError

from bench.config.builder import ExperimentBuilder, compose_config, load_experiment
from bench.config.schema import ExperimentConfig
from bench.doctor import load_cluster_profiles
from bench.domain.enums import BENCHMARK_METHODS, KNOWN_METHODS, P8_METHODS, THESIS_METHODS
from bench.domain.errors import ConfigError
from tests.conftest import REPO_ROOT, rebuild


def test_real_config_is_valid(cfg: ExperimentConfig, local_root: Path) -> None:
    """Checks seed, methods, environments, models, decoding and paths of the real configuration.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        local_root: Temporary root of ``paths=local``.
    """
    assert cfg.global_seed == 20261001
    assert set(cfg.methods) == BENCHMARK_METHODS  # thesis and P8 methods are not in the default
    assert set(cfg.methods_catalog) == KNOWN_METHODS
    assert KNOWN_METHODS == BENCHMARK_METHODS | THESIS_METHODS | P8_METHODS
    assert set(cfg.envs) == {
        "bench-core",
        "sweet",
        "acw",
        "stone",
        "promptmark",
        "mcgmark",
        "posthoc",
    }
    assert len(cfg.models_catalog) == 6  # also the model of the names of multimark (P3)
    assert cfg.decoding["level1"].max_new_tokens == 512
    assert cfg.decoding["level234"].max_new_tokens == 1024
    assert cfg.decoding["level1"].temperature == 0.2
    assert cfg.decoding["level1"].top_p == 0.95
    assert cfg.decoding["level1"].n == 6
    assert cfg.paths.artifacts == local_root / "artifacts"
    assert cfg.cluster.name == "local"


def test_cluster_paths_follow_cluster_info() -> None:
    """Checks the cluster paths of ``docs/cluster_info.md`` and the environment of every method."""
    cfg = load_experiment(["stage=selftest"])
    wmb = PurePosixPath("/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench")
    assert PurePosixPath(cfg.paths.artifacts.as_posix()) == wmb / "artifacts"
    assert PurePosixPath(cfg.paths.tmp.as_posix()) == wmb / "tmp"
    qwen = cfg.models_catalog["qwen25_coder_7b"]
    assert qwen.path.as_posix() == (
        "/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench/hf_cache/hub/"
        "models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242"
    )
    assert qwen.tokenizer_path == qwen.path
    for method in cfg.methods_catalog.values():
        # mcss, multimark and the P8 methods share the posthoc environment (PIPELINE_metodo.md,
        # the specification of the MultiMark library, §0.1; ADR-020)
        posthoc = THESIS_METHODS | P8_METHODS
        assert method.env == ("posthoc" if method.name in posthoc else method.name)
        assert method.worker_timeout_s < 7 * 3600


def test_every_method_points_to_an_existing_submodule(cfg: ExperimentConfig) -> None:
    """Checks that every method has a submodule and the right patched copy of the library.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    gitmodules = (REPO_ROOT / ".gitmodules").read_text(encoding="utf-8")
    for method in cfg.methods_catalog.values():
        assert f"path = {method.submodule}" in gitmodules
        # mcss is a profile of the multimark library: same copy (patches/multimark/README.md);
        # the P8 methods use the separate copy multimark_p8 (ADR-020)
        copy = "multimark" if method.name == "mcss" else method.name
        if method.name in P8_METHODS:
            copy = "multimark_p8"
        assert method.patched_dir == f"build/patched/{copy}"


def test_global_seed_is_locked(local_root: Path) -> None:
    """Checks that the global seed cannot be overridden.

    Args:
        local_root: Temporary root of ``paths=local``.
    """
    with pytest.raises(ConfigError, match="locked"):
        load_experiment(["paths=local", "stage=selftest", "global_seed=1"])


def test_unknown_method_rejected(local_root: Path) -> None:
    """Checks that an unknown method is rejected.

    Args:
        local_root: Temporary root of ``paths=local``.
    """
    with pytest.raises(ConfigError, match="unknown methods"):
        load_experiment(["paths=local", "stage=selftest", "methods=[sweet,foo]"])


def test_unknown_model_rejected(cfg: ExperimentConfig) -> None:
    """Checks that a model missing from the catalog is rejected.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    with pytest.raises(ConfigError, match="models without"):
        rebuild(cfg, models=["gpt5"])


def test_missing_stage_rejected(local_root: Path) -> None:
    """Checks that a configuration without ``stage`` cannot be resolved.

    Args:
        local_root: Temporary root of ``paths=local``.
    """
    with pytest.raises(ConfigError, match="cannot resolve"):
        ExperimentBuilder.from_hydra(compose_config(["paths=local"]))


def test_model_path_must_be_the_snapshot(cfg: ExperimentConfig) -> None:
    """Checks that a model path that is not a Hugging Face snapshot is rejected.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    data = cfg.model_dump(mode="json")
    data["models_catalog"]["qwen25_coder_7b"]["path"] = "/models/qwen"
    with pytest.raises(ConfigError, match="snapshot"):
        ExperimentBuilder.from_dict(data).build()


def test_fluent_builder_and_immutability(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks the chained ``with_*`` methods of the builder and that the result is immutable.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    built = (
        ExperimentBuilder.from_dict(cfg.model_dump(mode="json"))
        .with_stage("selftest")
        .with_methods(["sweet"])
        .with_models(["qwen25_coder_7b"])
        .with_paths(artifacts=tmp_path / "a")
        .build()
    )
    assert built.methods == ["sweet"]
    assert built.paths.artifacts == tmp_path / "a"
    with pytest.raises(ValidationError):
        built.stage = "other"  # type: ignore[misc]


def test_error_message_lists_all_problems(cfg: ExperimentConfig) -> None:
    """Checks that the error message lists every invalid field.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    data = cfg.model_dump(mode="json")
    data["detection"]["target_fpr"] = 2
    data["log_level"] = "LOUD"
    with pytest.raises(ConfigError) as info:
        ExperimentBuilder.from_dict(data).build()
    assert "detection.target_fpr" in str(info.value)
    assert "log_level" in str(info.value)


def test_cluster_profiles_load() -> None:
    """Checks the cluster profiles of ``configs/cluster`` and their partitions."""
    profiles = load_cluster_profiles(REPO_ROOT / "configs" / "cluster")
    assert set(profiles) == {"local", "slurm_gpu", "slurm_gpu_h100", "slurm_cpu"}
    assert profiles["slurm_cpu"].gres is None
    assert profiles["slurm_cpu"].partition == "defq"
    assert profiles["slurm_gpu"].partition == "gpuq"


def test_empty_cluster_profile_dir_is_an_error(tmp_path: Path) -> None:
    """Checks that a folder without cluster profiles is an error.

    Args:
        tmp_path: Temporary directory of the test.
    """
    with pytest.raises(ConfigError, match="no cluster profiles"):
        load_cluster_profiles(tmp_path)


def test_pasted_non_breaking_space_gives_a_clear_error(local_root: Path) -> None:
    """Checks the clear error on overrides joined by a pasted non-breaking space.

    Args:
        local_root: Temporary root of ``paths=local``.
    """
    glued = "levels=[L1] splits=[dev,test]"
    with pytest.raises(ConfigError, match="non-breaking space"):
        load_experiment(["paths=local", "stage=selftest", glued])


def test_execution_config_needs_every_language(cfg: ExperimentConfig) -> None:
    """Checks the sandbox, the timeouts per language and the error on a missing language.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    data = cfg.model_dump(mode="json")
    assert data["execution"]["sandbox"] == "apptainer"
    assert data["execution"]["timeouts_s"] == {
        "python": 10,
        "java": 20,
        "cpp": 20,
        "javascript": 10,
    }
    del data["execution"]["timeouts_s"]["cpp"]
    with pytest.raises(ConfigError, match="timeouts_s is missing languages"):
        ExperimentBuilder.from_dict(data).build()
