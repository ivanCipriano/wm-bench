"""Tests of ``bench submit``: plan of the jobs, SLURM parameters, body of the job (ADR-006).

Attributes:
    PROFILES: Cluster profiles of the repository, by name.
"""

from __future__ import annotations

import pytest

from bench.config.resources import ResourceClass
from bench.config.schema import ExperimentConfig
from bench.doctor import load_cluster_profiles
from bench.domain.errors import ConfigError
from bench.pipeline.submit import (
    executor_parameters,
    job_environment,
    plan_submission,
    run_cell,
    submit,
)
from tests.conftest import REPO_ROOT, rebuild

PROFILES = load_cluster_profiles(REPO_ROOT / "configs" / "cluster")


def test_generate_baseline_goes_to_gpuq(cfg: ExperimentConfig) -> None:
    """Checks that the baseline goes to ``gpuq`` in one group of models x languages x splits.

    Args:
        cfg: Real configuration.
    """
    import bench.pipeline.stages  # noqa: F401

    c = rebuild(cfg, levels=["L1"], splits=["dev", "test"])
    groups = plan_submission(c, "generate_baseline", PROFILES)
    assert len(groups) == 1
    group = groups[0]
    assert group.resource is ResourceClass.GPU_NVIDIA
    assert group.profile.partition == "gpuq"
    assert len(group.cells) == 2 * 4 * 2


def test_wmb_gpu_moves_gpu_jobs_to_aiq(
    cfg: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that ``WMB_GPU=h100`` moves the GPU jobs to ``aiq`` (H100).

    The CPU jobs stay on ``defq``, and detection always stays on ``gpuq``, because the
    thresholds are calibrated on A100. An unknown GPU raises ``ConfigError``.

    Args:
        cfg: Real configuration.
        monkeypatch: Pytest fixture used to set ``WMB_GPU``.
    """
    import bench.pipeline.stages  # noqa: F401

    c = rebuild(cfg, levels=["L1"], splits=["dev"])
    monkeypatch.setenv("WMB_GPU", "h100")
    (gpu,) = plan_submission(c, "generate_baseline", PROFILES)
    assert gpu.profile.partition == "aiq" and gpu.profile.qos == "did_tesi_nlp_330_aiq_qos"
    params = executor_parameters(c, gpu.profile, "generate_baseline")
    assert params["slurm_partition"] == "aiq" and params["slurm_gres"] == "gpu:1"
    (cpu,) = plan_submission(c, "execute", PROFILES)
    assert cpu.profile.partition == "defq"
    sweet = rebuild(c, methods=["sweet"])
    (det,) = plan_submission(sweet, "detect", PROFILES)
    assert det.profile.partition == "gpuq"
    monkeypatch.setenv("WMB_GPU", "a100")
    assert plan_submission(c, "generate_baseline", PROFILES)[0].profile.partition == "gpuq"
    monkeypatch.setenv("WMB_GPU", "v100")
    with pytest.raises(ConfigError, match="WMB_GPU"):
        plan_submission(c, "generate_baseline", PROFILES)


def test_executor_parameters(cfg: ExperimentConfig) -> None:
    """Checks the SLURM parameters of a GPU and of a CPU job.

    There is no job array; the jobs are requeued (the cluster has ``JobRequeue = 0``), and
    ``after`` becomes an ``afterany`` dependency.

    Args:
        cfg: Real configuration.
    """
    params = executor_parameters(cfg, PROFILES["slurm_gpu"], "generate_baseline")
    assert params["slurm_partition"] == "gpuq"
    assert params["slurm_account"] == "did_tesi_nlp_330"
    assert params["slurm_qos"] == "did_tesi_nlp_330_gpuq_qos"
    assert params["slurm_gres"] == "gpu:1"
    assert params["timeout_min"] == 330
    assert "slurm_array_parallelism" not in params
    assert "slurm_dependency" not in params
    assert "export HF_HUB_OFFLINE=1" in params["slurm_setup"]
    assert "export TRANSFORMERS_OFFLINE=1" in params["slurm_setup"]
    assert params["slurm_additional_parameters"] == {"requeue": True}
    cpu = executor_parameters(cfg, PROFILES["slurm_cpu"], "prepare_data", after="123")
    assert cpu["slurm_partition"] == "defq" and "slurm_gres" not in cpu
    assert cpu["slurm_dependency"] == "afterany:123"


def test_job_environment(cfg: ExperimentConfig) -> None:
    """Checks the environment of the jobs: cache, offline mode and hash seed.

    Args:
        cfg: Real configuration.
    """
    env = job_environment(cfg)
    assert env["HF_HUB_CACHE"] == str(cfg.paths.hf_hub_cache)
    assert env["HF_DATASETS_OFFLINE"] == "1" and env["PYTHONHASHSEED"] == "0"


def test_dry_run_submits_nothing(cfg: ExperimentConfig) -> None:
    """Checks that a dry run plans one SLURM job with its cells in sequence and writes nothing.

    Args:
        cfg: Real configuration.
    """
    c = rebuild(cfg, levels=["L1"], splits=["dev"], languages=["python"])
    jobs = submit(c, "generate_baseline", PROFILES, dry_run=True)
    assert len(jobs) == 1
    assert jobs[0].job_id == "dry-run"
    assert jobs[0].cells == [
        "model_id=qwen25_coder_7b__language=python__level=L1__split=dev",
        "model_id=deepseek_coder_6p7b__language=python__level=L1__split=dev",
    ]
    assert not (c.paths.artifacts / "_slurm").exists()


def test_after_waits_for_other_jobs(cfg: ExperimentConfig) -> None:
    """Checks that ``after`` makes the job wait for the given jobs.

    Args:
        cfg: Real configuration.
    """
    c = rebuild(cfg, levels=["L1"], splits=["dev"], languages=["python"])
    (job,) = submit(c, "generate_baseline", PROFILES, dry_run=True, after=["11", "22"])
    assert job.params["slurm_dependency"] == "afterany:11:22"
    (plain,) = submit(c, "generate_baseline", PROFILES, dry_run=True)
    assert "slurm_dependency" not in plain.params


def test_job_body_runs_one_cell(cfg: ExperimentConfig) -> None:
    """Checks that the body of the job runs one cell and returns its summary.

    Args:
        cfg: Real configuration.
    """
    summary = run_cell(cfg.model_dump(mode="json"), "selftest", {})
    assert "RAN      selftest [all]" in summary


def test_sequential_job_runs_cells_in_order(cfg: ExperimentConfig) -> None:
    """Checks that the sequential job runs its cells in order.

    Args:
        cfg: Real configuration.
    """
    from bench.pipeline.submit import SequentialJob

    out = SequentialJob()(cfg.model_dump(mode="json"), "selftest", [{}, {}])
    assert out.count("selftest [all]") == 2
    assert out.splitlines()[0].startswith("RAN") and "SKIPPED  selftest" in out


def test_sequential_job_continues_after_a_failed_cell(
    cfg: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that the cells after a failed one are run, and the failure is reported at the end.

    Args:
        cfg: Real configuration.
        monkeypatch: Pytest fixture used to replace ``run_cell``.
    """
    import bench.pipeline.submit as sub

    done: list[str] = []

    def fake_run_cell(cfg_data: dict, stage: str, cell: dict) -> str:  # type: ignore[type-arg]
        """Fails on the Python cell and records the others."""
        if cell.get("language") == "python":
            raise sub.ConfigError("missing ground truth")
        done.append(cell["language"])
        return f"RAN {cell['language']}"

    monkeypatch.setattr(sub, "run_cell", fake_run_cell)
    cells = [{"language": "python"}, {"language": "java"}, {"language": "cpp"}]
    with pytest.raises(RuntimeError, match="1 of 3 cell") as info:
        sub.SequentialJob()({}, "execute", cells)
    assert done == ["java", "cpp"]
    assert "language=python: ConfigError: missing ground truth" in str(info.value)


def test_lanes_are_disjoint_and_balanced() -> None:
    """Checks that the lanes hold each cell once and have balanced weights."""
    from bench.pipeline.stage import Cell
    from bench.pipeline.submit import split_into_lanes

    cells = [Cell(model_id=m, language=lang) for m in ("a", "b") for lang in ("py", "j", "c", "js")]
    weights = [542 if c.language == "py" else 164 for c in cells]
    lanes = split_into_lanes(cells, weights, 3)
    assert len(lanes) == 3
    flat = [c for lane in lanes for c in lane]
    assert sorted(c.key() for c in flat) == sorted(c.key() for c in cells)
    loads = [sum(weights[cells.index(c)] for c in lane) for lane in lanes]
    assert max(loads) - min(loads) <= 542
    assert split_into_lanes(cells[:2], weights[:2], 3) == [[cells[0]], [cells[1]]]


def test_dry_run_with_three_jobs(cfg: ExperimentConfig) -> None:
    """Checks that three jobs share the cells without repeats or dependencies.

    Args:
        cfg: Real configuration.
    """
    c = rebuild(cfg, levels=["L1"], splits=["dev", "test"])
    jobs = submit(c, "generate_baseline", PROFILES, dry_run=True, n_jobs=3)
    assert len(jobs) == 3
    keys = [k for j in jobs for k in j.cells]
    assert len(keys) == 16 and len(set(keys)) == 16
    assert all("slurm_dependency" not in j.params for j in jobs)


def test_refuses_when_jobs_are_already_queued(
    cfg: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that submission is refused while a job of the stage is queued or running.

    The old job with all the cells also blocks the shares.

    Args:
        cfg: Real configuration.
        monkeypatch: Pytest fixture used to fake the jobs in the queue.
    """
    import bench.pipeline.submit as sub

    rows = [("4242", "i.cipriano1", "RUNNING", "wmb-generate_baseline")]
    monkeypatch.setattr(sub, "queued_jobs", lambda account: rows)
    c = rebuild(cfg, levels=["L1"], splits=["dev"], languages=["python"])
    with pytest.raises(ConfigError, match="already queued or running"):
        sub.submit(c, "generate_baseline", PROFILES)
    with pytest.raises(ConfigError, match="4242"):
        sub.submit(c, "generate_baseline", PROFILES, share=(1, 2))


def test_two_people_split_the_cells(cfg: ExperimentConfig) -> None:
    """Checks that two shares split the cells, with no cell in both, in a deterministic way.

    Args:
        cfg: Real configuration.
    """
    c = rebuild(cfg, levels=["L1"], splits=["dev", "test"])
    first = submit(c, "generate_baseline", PROFILES, dry_run=True, n_jobs=3, share=(1, 2))
    second = submit(c, "generate_baseline", PROFILES, dry_run=True, n_jobs=3, share=(2, 2))
    a = {k for j in first for k in j.cells}
    b = {k for j in second for k in j.cells}
    assert not a & b
    assert len(a | b) == 16
    assert len(first) == 3 and len(second) == 3
    assert {j.params["name"] for j in first} == {"wmb-generate_baseline-s1of2"}
    assert {j.params["name"] for j in second} == {"wmb-generate_baseline-s2of2"}
    again = submit(c, "generate_baseline", PROFILES, dry_run=True, n_jobs=3, share=(1, 2))
    assert [j.cells for j in again] == [j.cells for j in first]


def test_conflicts_between_shares(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks which shares conflict with a queued job.

    A disjoint share does not conflict; the same share, another division and all the cells
    do.

    Args:
        monkeypatch: Pytest fixture used to fake the jobs in the queue.
    """
    import bench.pipeline.submit as sub

    rows = [
        ("1", "s.faraulo", "RUNNING", "wmb-generate_baseline-s2of2"),
        ("2", "x", "PENDING", "wmb-prepare_data"),
        ("3", "x", "PENDING", "other-job"),
    ]
    monkeypatch.setattr(sub, "queued_jobs", lambda account: rows)
    assert sub.conflicting_jobs("generate_baseline", (1, 2), "acc") == []
    assert len(sub.conflicting_jobs("generate_baseline", (2, 2), "acc")) == 1
    assert len(sub.conflicting_jobs("generate_baseline", (1, 3), "acc")) == 1
    assert len(sub.conflicting_jobs("generate_baseline", (1, 1), "acc")) == 1


def test_jobs_start_with_group_writable_umask(cfg: ExperimentConfig) -> None:
    """Checks that the jobs start with a umask that lets the group write.

    Args:
        cfg: Real configuration.
    """
    params = executor_parameters(cfg, PROFILES["slurm_gpu"], "generate_baseline")
    assert params["slurm_setup"][0] == "umask 002"


def test_parse_share() -> None:
    """Checks the parsing of a share, and that invalid shares raise ``ConfigError``."""
    from bench.pipeline.submit import parse_share

    assert parse_share("1/2") == (1, 2)
    for bad in ("0/2", "3/2", "1-2", "a/b"):
        with pytest.raises(ConfigError):
            parse_share(bad)


def test_cpu_jobs_load_apptainer(cfg: ExperimentConfig) -> None:
    """Checks that only the CPU jobs load the apptainer module.

    Args:
        cfg: Real configuration.
    """
    params = executor_parameters(cfg, PROFILES["slurm_cpu"], "execute")
    assert params["slurm_setup"][:2] == ["umask 002", "module load apptainer/apptainer.module"]
    assert "slurm_gres" not in params
    gpu = executor_parameters(cfg, PROFILES["slurm_gpu"], "generate_baseline")
    assert not any(line.startswith("module load") for line in gpu["slurm_setup"])


def test_cell_weight_counts_samples(cfg: ExperimentConfig) -> None:
    """Checks that the weight of a cell is its number of samples, or 1 when unknown.

    Args:
        cfg: Real configuration.
    """
    import pandas as pd

    from bench.pipeline.stage import Cell
    from bench.pipeline.submit import cell_weight

    path = cfg.paths.artifacts / "data" / "problems" / "L1_java.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame({"split": ["dev"] * 3 + ["test"] * 7}).to_parquet(path)
    n = cfg.decoding["level1"].n
    assert cell_weight(cfg, Cell(model_id="m", level="L1", language="java", split="test")) == 7 * n
    assert cell_weight(cfg, Cell(source="canonical", level="L1", language="java")) == 10
    assert cell_weight(cfg, Cell(source="canonical", level="L1", language="cpp")) == 1


def test_jobs_of_different_methods_do_not_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that jobs of different methods do not conflict.

    ``wmb-detect.sweet`` and ``wmb-detect.stone`` work on disjoint cells. No method list means
    all methods, and a job without methods in its name (old format) counts as if it had all of
    them.

    Args:
        monkeypatch: Pytest fixture used to fake the jobs in the queue.
    """
    import bench.pipeline.submit as sub

    assert sub.job_name("detect", (1, 1), ["stone", "sweet"]) == "wmb-detect.stone+sweet"
    assert sub.job_name("detect", (2, 2), ["sweet"]) == "wmb-detect.sweet-s2of2"
    rows = [("1", "x", "RUNNING", "wmb-detect.sweet+stone"), ("2", "x", "PENDING", "wmb-execute")]
    monkeypatch.setattr(sub, "queued_jobs", lambda account: rows)
    assert sub.conflicting_jobs("detect", (1, 1), "acc", ["mcgmark"]) == []
    assert len(sub.conflicting_jobs("detect", (1, 1), "acc", ["stone"])) == 1
    assert len(sub.conflicting_jobs("detect", (1, 1), "acc", None)) == 1
    assert len(sub.conflicting_jobs("execute", (1, 1), "acc", ["mcgmark"])) == 1


def test_job_name_carries_the_methods_only_for_method_stages(cfg: ExperimentConfig) -> None:
    """Checks that the job name carries the methods only for stages that depend on them.

    Args:
        cfg: Real configuration.
    """
    c = rebuild(cfg, methods=["sweet"], levels=["L1"])
    detect = submit(c, "detect", PROFILES, dry_run=True)
    assert {j.params["name"] for j in detect} == {"wmb-detect.sweet"}
    both = submit(rebuild(c, levels=["L1", "L2"]), "detect", PROFILES, dry_run=True)
    assert {j.params["name"] for j in both} == {"wmb-detect.sweet+sweet_L2"}
    baseline = submit(c, "generate_baseline", PROFILES, dry_run=True)
    assert {j.params["name"] for j in baseline} == {"wmb-generate_baseline"}


def test_execute_of_canonical_and_baseline_is_not_named_after_the_methods(
    cfg: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that executing canonical and baseline samples is not named after the methods.

    Canonical and baseline samples have no method: the job must not block, nor be blocked by,
    the execution of a method, such as ``wmb-execute.sweet`` of the HPO of another user. For
    levels other than L1 the level is appended, so L2 does not block the L1 HPO of the same
    method; for the test split (M10) ``_test`` is appended, so it does not block the dev jobs
    of the method.

    Args:
        cfg: Real configuration.
        monkeypatch: Pytest fixture used to fake the jobs in the queue.
    """
    import bench.pipeline.submit as sub
    from bench.pipeline.stage import Cell

    cells = [Cell(source="canonical", level="L1", language="python")]
    assert sub.stage_methods(cfg, "execute", cells) == ["canonical"]
    cells.append(Cell(source="llm_watermarked", method="stone", level="L1", language="cpp"))
    assert sub.stage_methods(cfg, "execute", cells) == ["canonical", "stone"]
    l2 = [Cell(source="llm_watermarked", method="sweet", level="L2", language="cpp")]
    assert sub.stage_methods(cfg, "execute", l2) == ["sweet_L2"]
    assert sub.job_name("detect", (1, 1), ["sweet_L2"]) == "wmb-detect.sweet_L2"
    test = [Cell(method="stone", level="L1", language="cpp", split="test")]
    assert sub.stage_methods(cfg, "detect", test) == ["stone_test"]
    test = [Cell(method="stone", level="L2", language="cpp", split="test")]
    assert sub.stage_methods(cfg, "detect", test) == ["stone_L2_test"]
    assert sub.stage_methods(cfg, "execute", []) == list(cfg.methods)
    rows = [("1", "s.faraulo", "RUNNING", "wmb-execute.sweet")]
    monkeypatch.setattr(sub, "queued_jobs", lambda account: rows)
    assert sub.conflicting_jobs("execute", (1, 1), "acc", ["canonical"]) == []
    assert sub.conflicting_jobs("execute", (1, 1), "acc", ["llm_baseline"]) == []
    assert sub.conflicting_jobs("execute", (1, 1), "acc", ["sweet_L2"]) == []
    assert sub.conflicting_jobs("execute", (1, 1), "acc", ["sweet_test"]) == []
    assert len(sub.conflicting_jobs("execute", (1, 1), "acc", ["sweet"])) == 1


def test_executor_parameters_exclude_nodes(
    cfg: ExperimentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that ``WMB_EXCLUDE_NODES`` adds the nodes to exclude to the SLURM parameters.

    Args:
        cfg: Real configuration.
        monkeypatch: Pytest fixture used to set ``WMB_EXCLUDE_NODES``.
    """
    monkeypatch.delenv("WMB_EXCLUDE_NODES", raising=False)
    params = executor_parameters(cfg, PROFILES["slurm_gpu"], "detect")
    assert "exclude" not in params["slurm_additional_parameters"]
    monkeypatch.setenv("WMB_EXCLUDE_NODES", "gnode13")
    params = executor_parameters(cfg, PROFILES["slurm_gpu"], "detect")
    assert params["slurm_additional_parameters"] == {"requeue": True, "exclude": "gnode13"}


def test_a_share_can_be_split_again(cfg: ExperimentConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that a share can be split into sub-shares, and their conflicts.

    A sub-share conflicts with the same sub-share, with the whole share and with another
    division.

    Args:
        cfg: Real configuration.
        monkeypatch: Pytest fixture used to fake the jobs in the queue.
    """
    import bench.pipeline.submit as sub

    c = rebuild(cfg, levels=["L1"], splits=["dev", "test"])
    whole = submit(c, "generate_baseline", PROFILES, dry_run=True, n_jobs=2, share=(1, 2))
    parts = [
        submit(c, "generate_baseline", PROFILES, dry_run=True, n_jobs=2, share=(1, 2), sub=(i, 2))
        for i in (1, 2)
    ]
    a, b = ({k for j in p for k in j.cells} for p in parts)
    assert not a & b and a | b == {k for j in whole for k in j.cells}
    assert {j.params["name"] for j in parts[1]} == {"wmb-generate_baseline-s1of2p2of2"}

    rows = [("1", "s.faraulo", "RUNNING", "wmb-detect.sweet-s1of2p1of2")]
    monkeypatch.setattr(sub, "queued_jobs", lambda account: rows)
    assert sub.conflicting_jobs("detect", (1, 2), "acc", ["sweet"], (2, 2)) == []
    assert sub.conflicting_jobs("detect", (2, 2), "acc", ["sweet"]) == []
    assert len(sub.conflicting_jobs("detect", (1, 2), "acc", ["sweet"], (1, 2))) == 1
    assert len(sub.conflicting_jobs("detect", (1, 2), "acc", ["sweet"])) == 1
    assert len(sub.conflicting_jobs("detect", (1, 2), "acc", ["sweet"], (1, 3))) == 1


def test_parse_shares() -> None:
    """Checks the parsing of a share with a sub-share, and that invalid ones raise."""
    from bench.pipeline.submit import parse_shares

    assert parse_shares("1/2") == ((1, 2), (1, 1))
    assert parse_shares("1/2:2/2") == ((1, 2), (2, 2))
    for bad in ("1/1:1/2", "1/2:3/2", "1/2:"):
        with pytest.raises(ConfigError):
            parse_shares(bad)
