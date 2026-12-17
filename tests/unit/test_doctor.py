"""Tests of ``bench doctor`` with a temporary file system and a fake command runner.

Attributes:
    PROFILES: Real cluster profiles of ``configs/cluster``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import bench_contracts
import pytest

from bench.config.schema import ExperimentConfig
from bench.doctor import (
    ApptainerCheck,
    AttackToolsCheck,
    CheckResult,
    CommandResult,
    DatasetsCheck,
    Doctor,
    DoctorCheck,
    DoctorContext,
    DoctorReport,
    EnvironmentsCheck,
    GpuCheck,
    ModelsCheck,
    PatchedCopiesCheck,
    PathsCheck,
    SlurmProfilesCheck,
    SourceryTokenCheck,
    Status,
    SubmodulesCheck,
    gpu_envs,
    load_cluster_profiles,
)
from tests.conftest import REPO_ROOT, FakeRunner, rebuild

PROFILES = load_cluster_profiles(REPO_ROOT / "configs" / "cluster")


def _ctx(
    cfg: ExperimentConfig,
    runner: FakeRunner | None = None,
    *,
    repo: Path | None = None,
    gpu: bool = False,
    environ: dict[str, str] | None = None,
    profiles: dict[str, object] | None = None,
) -> DoctorContext:
    """Returns the context of the checks, with a fake runner and the real profiles by default.

    Args:
        cfg: Configuration of the checks.
        runner: Runner of the commands; a new ``FakeRunner`` if ``None``.
        repo: Root of the repository; ``cfg.paths.repo`` if ``None``.
        gpu: Whether the GPU checks are requested.
        environ: Environment variables seen by the checks.
        profiles: Cluster profiles; ``PROFILES`` if ``None``.
    """
    return DoctorContext(
        cfg=cfg,
        repo=repo or cfg.paths.repo,
        profiles=profiles or PROFILES,  # type: ignore[arg-type]
        run=runner or FakeRunner(),
        gpu=gpu,
        environ=environ or {},
    )


def _statuses(results: list[CheckResult]) -> dict[str, Status]:
    """Returns the status of every result, by name.

    Args:
        results: Output of a check, one entry per checked item.
    """
    return {r.name: r.status for r in results}




def _fake_envs(cfg: ExperimentConfig, tmp_path: Path) -> ExperimentConfig:
    """Returns the configuration with an empty ``python`` file for every environment.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    envs = {}
    for name in cfg.envs:
        exe = tmp_path / "envs" / name / "python"
        exe.parent.mkdir(parents=True)
        exe.write_text("", encoding="utf-8")
        envs[name] = {"python": str(exe)}
    return rebuild(cfg, envs=envs)


def _probe(
    version: list[int], contracts_file: Path, contracts_version: str | None = None
) -> CommandResult:
    """Returns the answer of the probe of an environment: Python version and ``bench_contracts``.

    Args:
        version: Version of Python, as a list of numbers.
        contracts_file: File from which ``bench_contracts`` is imported.
        contracts_version: Version of ``bench_contracts``; the installed one if ``None``.
    """
    payload = {
        "python": version,
        "contracts_version": contracts_version or bench_contracts.__version__,
        "contracts_file": str(contracts_file),
    }
    return CommandResult(0, json.dumps(payload) + "\n", "")


def test_environments_missing_interpreters(cfg: ExperimentConfig) -> None:
    """Checks that every environment without interpreter fails.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    cfg = rebuild(cfg, envs={k: {"python": f"/nonexistent/{k}/python"} for k in cfg.envs})
    results = EnvironmentsCheck().run(_ctx(cfg))
    assert len(results) == 7
    assert all(r.status is Status.FAIL and "not found" in r.detail for r in results)


def test_environments_ok_and_wrong(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks the environments with a wrong Python, installation or contracts version.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    cfg = _fake_envs(cfg, tmp_path)
    good_file = REPO_ROOT / "packages" / "bench-contracts" / "bench_contracts" / "__init__.py"
    runner = FakeRunner(
        responses={
            (str(cfg.envs["bench-core"].python), "-c"): _probe([3, 11, 16], good_file),
            (str(cfg.envs["sweet"].python), "-c"): _probe([3, 10, 21], good_file),
            (str(cfg.envs["acw"].python), "-c"): _probe([3, 8, 10], good_file),
            (str(cfg.envs["stone"].python), "-c"): _probe(
                [3, 9, 19], tmp_path / "elsewhere" / "x.py"
            ),
            (str(cfg.envs["promptmark"].python), "-c"): _probe([3, 10, 21], good_file, "0.9"),
            (str(cfg.envs["mcgmark"].python), "-c"): CommandResult(
                1, "", "ModuleNotFoundError: No module named 'bench_contracts'"
            ),
        }
    )
    results = _statuses(EnvironmentsCheck().run(_ctx(cfg, runner)))
    assert results["bench-core"] is Status.OK
    assert results["sweet"] is Status.OK
    assert results["acw"] is Status.FAIL  # Python 3.8
    assert results["stone"] is Status.FAIL  # installation from another path
    assert results["promptmark"] is Status.FAIL  # different contracts version
    assert results["mcgmark"] is Status.FAIL
    # The subprocesses run without PYTHONPATH.
    assert all(call[1] == "-c" for call in runner.calls)


def test_bench_core_must_be_311(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks that ``bench-core`` needs Python 3.11, while the methods accept 3.10.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    cfg = _fake_envs(cfg, tmp_path)
    good_file = REPO_ROOT / "packages" / "bench-contracts" / "bench_contracts" / "__init__.py"
    runner = FakeRunner(fallback=lambda cmd: _probe([3, 10, 21], good_file))
    results = _statuses(EnvironmentsCheck().run(_ctx(cfg, runner)))
    assert results["bench-core"] is Status.FAIL
    assert results["sweet"] is Status.OK




def _git_runner(
    repo: Path, links: dict[str, str], heads: dict[str, str], dirty: set[str] = frozenset()
) -> FakeRunner:  # type: ignore[assignment]
    """Returns a fake runner that answers the Git commands of the submodule checks.

    Args:
        repo: Root of the repository.
        links: Commit recorded by the repository, by submodule path.
        heads: Commit checked out, by submodule path, when it differs from the recorded one.
        dirty: Submodules with local changes.
    """
    responses: dict[tuple[str, ...], CommandResult] = {
        ("git", "rev-parse", "HEAD"): CommandResult(0, "a" * 40 + "\n", ""),
        ("git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=no"): (
            CommandResult(0, "", "")
        ),
        ("git", "config", "-f", ".gitmodules"): CommandResult(
            0, "".join(f"submodule.{p}.path {p}\n" for p in links), ""
        ),
    }
    for path, link in links.items():
        responses[("git", "ls-files", "--stage", "--", path)] = CommandResult(
            0, f"160000 {link} 0\t{path}\n", ""
        )
        sub = str(repo / path)
        responses[("git", "-C", sub, "rev-parse", "HEAD")] = CommandResult(
            0, heads.get(path, link) + "\n", ""
        )
        status = ("git", "--no-optional-locks", "-C", sub, "status", "--porcelain")
        responses[status] = CommandResult(0, " M file\n" if path in dirty else "", "")
    return FakeRunner(responses=responses)


def _make_submodules(repo: Path, n: int) -> dict[str, str]:
    """Creates ``n`` fake submodules under ``third_party`` and returns their recorded commits.

    Args:
        repo: Root of the repository.
        n: How many submodules to create.
    """
    links = {}
    for i in range(n):
        path = f"third_party/sub{i}"
        (repo / path).mkdir(parents=True)
        (repo / path / ".git").write_text("gitdir: x", encoding="utf-8")
        links[path] = hashlib.sha1(path.encode()).hexdigest()
    return links


def test_submodules_ok_and_problems(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks a submodule on another commit and one with local changes.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    repo = tmp_path / "repo"
    links = _make_submodules(repo, 9)
    paths = sorted(links)
    runner = _git_runner(repo, links, heads={paths[0]: "f" * 40}, dirty={paths[1]})
    results = _statuses(SubmodulesCheck().run(_ctx(cfg, runner, repo=repo)))
    assert results["count"] is Status.OK
    assert results["repository"] is Status.OK
    assert results[paths[0]] is Status.FAIL
    assert results[paths[1]] is Status.FAIL
    assert all(results[p] is Status.OK for p in paths[2:])


def test_submodule_count_mismatch(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks that a wrong number of submodules fails.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    repo = tmp_path / "repo"
    links = _make_submodules(repo, 8)  # before third_party/multimark
    results = _statuses(SubmodulesCheck().run(_ctx(cfg, _git_runner(repo, links, {}), repo=repo)))
    assert results["count"] is Status.FAIL


def _make_patched(repo: Path, method: str, submodule: str, commit: str, patch_text: str) -> None:
    """Creates a patch of the method and its patched copy, with commit and patch hashes.

    Args:
        repo: Root of the repository.
        method: Name of the copy and of the patch folder.
        submodule: Submodule of the method (not used).
        commit: Commit from which the copy is made.
        patch_text: Content of the only patch.
    """
    patch = repo / "patches" / method / "0000-x.patch"
    patch.parent.mkdir(parents=True, exist_ok=True)
    patch.write_text(patch_text, encoding="utf-8")
    patched = repo / "build" / "patched"
    (patched / method).mkdir(parents=True, exist_ok=True)
    (patched / f"{method}.source_commit").write_text(commit + "\n", encoding="utf-8")
    digest = hashlib.sha256(patch.read_bytes()).hexdigest()
    (patched / f"{method}.patches.sha256").write_text(
        f"{digest}  patches/{method}/0000-x.patch\n", encoding="utf-8"
    )


def test_patched_copies(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks the patched copies: changed patch, other commit, missing copy and the shared one.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    repo = tmp_path / "repo"
    links = {
        m.submodule: hashlib.sha1(m.name.encode()).hexdigest() for m in cfg.methods_catalog.values()
    }
    for m in cfg.methods_catalog.values():
        if m.name not in ("mcgmark", "mcss"):  # mcss has no copy of its own
            _make_patched(repo, m.name, m.submodule, links[m.submodule], f"patch {m.name}\n")
    # sweet: patch changed after the copy; stone: copy from another commit.
    (repo / "patches" / "sweet" / "0000-x.patch").write_text("changed\n", encoding="utf-8")
    (repo / "build" / "patched" / "stone.source_commit").write_text("0" * 40, encoding="utf-8")
    results = _statuses(
        PatchedCopiesCheck().run(_ctx(cfg, _git_runner(repo, links, {}), repo=repo))
    )
    assert results["acw"] is Status.OK
    assert results["promptmark"] is Status.OK
    assert results["sweet"] is Status.FAIL
    assert results["stone"] is Status.FAIL
    assert results["mcgmark"] is Status.FAIL
    assert results["multimark"] is Status.OK
    assert results["mcss"] is Status.OK  # shared copy build/patched/multimark
    assert not (repo / "build" / "patched" / "mcss").exists()


def test_mcss_follows_the_multimark_copy(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks that ``mcss`` (``patched_dir: build/patched/multimark``) follows that copy.

    Doctor and adapter use the ``multimark`` copy; if it is missing or old, the message points to
    ``apply_patches.sh multimark``.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    from bench.methods.base import MethodAdapter
    from bench.pipeline.stages.watermark import make_adapter

    assert cfg.methods_catalog["mcss"].patched_dir == cfg.methods_catalog["multimark"].patched_dir
    repo = tmp_path / "repo"
    links = {m.submodule: "a" * 40 for m in cfg.methods_catalog.values()}
    results = PatchedCopiesCheck().run(_ctx(cfg, _git_runner(repo, links, {}), repo=repo))
    by_name = {r.name: r for r in results}
    assert by_name["mcss"].status is Status.FAIL
    assert by_name["mcss"].detail.endswith("apply_patches.sh multimark")
    patched = repo / "build" / "patched"
    (patched / "multimark").mkdir(parents=True)
    (patched / "multimark.source_commit").write_text("a" * 40 + "\n", encoding="utf-8")
    (patched / "multimark.patches.sha256").write_text("", encoding="utf-8")
    by_name = {
        r.name: r
        for r in PatchedCopiesCheck().run(_ctx(cfg, _git_runner(repo, links, {}), repo=repo))
    }
    assert by_name["mcss"].status is Status.OK and "shared copy" in by_name["mcss"].detail
    assert by_name["multimark"].status is Status.OK
    (patched / "multimark.source_commit").write_text("b" * 40, encoding="utf-8")
    by_name = {
        r.name: r
        for r in PatchedCopiesCheck().run(_ctx(cfg, _git_runner(repo, links, {}), repo=repo))
    }
    assert by_name["mcss"].status is Status.FAIL and "multimark" in by_name["mcss"].detail
    # the stages: the mcss adapter reads build/patched/multimark.source_commit
    mcss, mm = make_adapter(cfg, "mcss"), make_adapter(cfg, "multimark")
    assert mcss.source() == mm.source()
    assert isinstance(mcss, MethodAdapter)


def test_p8_copy_is_optional_unless_requested(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks that the ``multimark_p8`` copy (ADR-020) is needed only for a requested P8 method.

    A missing or old copy gives WARN on the six P8 methods when none is requested, and the rows and
    exit code of the other methods are those of the catalog without P8 (b0ecb03); it gives FAIL only
    if a P8 method is requested.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    from bench.domain.enums import P8_METHODS

    repo = tmp_path / "repo"
    links = {
        m.submodule: hashlib.sha1(m.submodule.encode()).hexdigest()
        for m in cfg.methods_catalog.values()
    }
    for m in cfg.methods_catalog.values():
        copy = Path(m.patched_dir).name
        if copy != "multimark_p8" and not (repo / "build" / "patched" / copy).exists():
            _make_patched(repo, copy, m.submodule, links[m.submodule], f"patch {copy}\n")
    runner = _git_runner(repo, links, {})
    old = rebuild(cfg, methods_catalog={
        k: v.model_dump(mode="json") for k, v in cfg.methods_catalog.items() if k not in P8_METHODS
    })  # fmt: skip

    def run(c: ExperimentConfig) -> list[CheckResult]:
        """Runs the check of the patched copies with this configuration.

        Args:
            c: Configuration of the run.
        """
        return PatchedCopiesCheck().run(_ctx(c, runner, repo=repo))

    def report(results: list[CheckResult]) -> DoctorReport:
        """Returns the report of these results.

        Args:
            results: Output of the check of the patched copies.
        """
        return DoctorReport(results=results)

    assert P8_METHODS and not P8_METHODS & set(cfg.methods)
    before, after = run(old), run(cfg)
    assert [r for r in after if r.name not in P8_METHODS] == before  # existing methods unchanged
    assert all(r.status is Status.OK for r in before)
    p8 = {r.name: r for r in after if r.name in P8_METHODS}
    assert set(p8) == P8_METHODS
    for r in p8.values():
        assert r.status is Status.WARN, r
        assert "apply_patches.sh multimark_p8" in r.detail and "not requested" in r.detail
    assert report(after).exit_code == report(before).exit_code == 0
    # old copy (patches changed after the copy): still WARN if P8 is not requested
    _make_patched(repo, "multimark_p8", "third_party/multimark", links["third_party/multimark"],
                  "p8\n")  # fmt: skip
    assert all(r.status is Status.OK for r in run(cfg) if r.name in P8_METHODS)
    (repo / "patches" / "multimark_p8" / "0000-x.patch").write_text("changed\n", encoding="utf-8")
    assert all(r.status is Status.WARN for r in run(cfg) if r.name in P8_METHODS)
    # P8 requested: the old copy blocks the requested method
    p8_run = rebuild(cfg, methods=["multimark_m4"], languages=["python"])
    by_name = {r.name: r for r in run(p8_run)}
    assert by_name["multimark_m4"].status is Status.FAIL
    assert by_name["multimark_m8"].status is Status.WARN
    assert report(run(p8_run)).exit_code == 1




@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (CommandResult(0, "apptainer version 1.1.9\n", ""), Status.OK),
        (CommandResult(0, "apptainer version 1.2.5\n", ""), Status.FAIL),
        (CommandResult(127, "", "command not found: apptainer"), Status.FAIL),
    ],
)
def test_apptainer(cfg: ExperimentConfig, result: CommandResult, expected: Status) -> None:
    """Checks the accepted Apptainer version and the missing sandbox image.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        result: Answer of ``apptainer --version``.
        expected: Expected status of the version.
    """
    runner = FakeRunner(responses={("apptainer", "--version"): result})
    results = _statuses(ApptainerCheck().run(_ctx(cfg, runner)))
    assert results["version"] is expected
    assert results["sandbox image"] is Status.FAIL  # image not built


def test_apptainer_image(cfg: ExperimentConfig) -> None:
    """Checks the sandbox image: hash, runner, and execution without network.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    sif, image_dir = cfg.execution.image_sif, cfg.execution.image_dir
    sif.parent.mkdir(parents=True, exist_ok=True)
    sif.write_bytes(b"fake image")
    Path(f"{sif}.sha256").write_text(hashlib.sha256(b"fake image").hexdigest(), encoding="utf-8")
    (image_dir / "opt" / "wmb").mkdir(parents=True)
    (image_dir / "opt" / "wmb" / "wmb_runner.py").write_text("", encoding="utf-8")
    version = CommandResult(0, "apptainer version 1.1.9\n", "")
    output = {"exec": "no-network\n"}

    def fallback(cmd: tuple[str, ...]) -> CommandResult | None:
        """Answers ``apptainer exec`` with the current output and checks that the network is off.

        Args:
            cmd: Command run.
        """
        if cmd[:2] == ("apptainer", "exec"):
            assert cmd[5:8] == ("--net", "--network", "none")
            return CommandResult(0, output["exec"], "")
        return None

    runner = FakeRunner(responses={("apptainer", "--version"): version}, fallback=fallback)
    results = _statuses(ApptainerCheck().run(_ctx(cfg, runner)))
    assert results["sandbox image"] is Status.OK
    assert results["sandbox exec"] is Status.OK
    output["exec"] = "network\n"
    assert _statuses(ApptainerCheck().run(_ctx(cfg, runner)))["sandbox exec"] is Status.FAIL
    sif.write_bytes(b"changed")
    assert _statuses(ApptainerCheck().run(_ctx(cfg, runner)))["sandbox image"] is Status.FAIL


def test_models(cfg: ExperimentConfig) -> None:
    """Checks the models: complete snapshot, snapshot without ``config.json`` and missing one.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    qwen = cfg.models_catalog["qwen25_coder_7b"]
    qwen.path.mkdir(parents=True)
    (qwen.path / "config.json").write_text("{}", encoding="utf-8")
    llama = cfg.models_catalog["llama31_8b_attacker"]
    llama.path.mkdir(parents=True)
    results = _statuses(ModelsCheck().run(_ctx(cfg)))
    assert results["qwen25_coder_7b"] is Status.OK
    assert results["llama31_8b_attacker"] is Status.FAIL  # config.json is missing
    assert results["starcoder2_7b"] is Status.FAIL


def test_datasets(cfg: ExperimentConfig) -> None:
    """Checks the datasets: present, missing, skipped, and ClassEval from the submodule.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    for path in cfg.datasets["humanevalplus"].files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    results = _statuses(DatasetsCheck().run(_ctx(cfg)))
    assert results["humanevalplus"] is Status.OK
    assert results["codesearchnet"] is Status.FAIL
    assert results["tests4py"] is Status.SKIP
    # ClassEval is in the submodule of the repository.
    assert results["classeval"] is (
        Status.OK
        if (cfg.paths.repo / "third_party/ClassEval/data/ClassEval_data.json").is_file()
        else Status.FAIL
    )




def test_sourcery_token_presence_only(cfg: ExperimentConfig) -> None:
    """Checks that the Sourcery token is only looked for and never printed.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    secret = "super-secret-token-value"
    ctx = _ctx(cfg, environ={"SOURCERY_TOKEN": secret})
    results = SourceryTokenCheck().run(ctx)
    assert results[0].status is Status.OK
    report = DoctorReport(results)
    assert secret not in report.render()
    assert secret not in report.to_json()
    assert SourceryTokenCheck().run(_ctx(cfg))[0].status is Status.WARN


def test_slurm_real_profiles_are_coherent(cfg: ExperimentConfig) -> None:
    """Checks that the real SLURM profiles and timeouts pass.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    results = SlurmProfilesCheck().run(_ctx(cfg))
    assert not [r for r in results if r.status is Status.FAIL], results
    names = _statuses(results)
    assert names["slurm_gpu"] is Status.OK
    assert names["slurm_cpu"] is Status.OK
    assert names["policy GPU_NVIDIA"] is Status.OK
    assert all(names[f"timeout {m}"] is Status.OK for m in cfg.methods_catalog)


def test_slurm_detects_bad_profiles_and_timeouts(cfg: ExperimentConfig) -> None:
    """Checks that a CPU profile with GPU and a too long worker timeout fail.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    profiles = dict(PROFILES)
    profiles["slurm_cpu"] = profiles["slurm_cpu"].model_copy(update={"gres": "gpu:1"})
    profiles["slurm_gpu"] = profiles["slurm_gpu"].model_copy(update={"timeout_min": 200})
    methods = cfg.model_dump(mode="json")["methods_catalog"]
    methods["stone"]["worker_timeout_s"] = 13000
    cfg = rebuild(cfg, methods_catalog=methods)
    results = _statuses(SlurmProfilesCheck().run(_ctx(cfg, profiles=profiles)))  # type: ignore[arg-type]
    assert results["slurm_cpu"] is Status.FAIL
    assert results["policy CPU"] is Status.FAIL
    assert results["timeout stone"] is Status.FAIL


def test_paths_writable(cfg: ExperimentConfig) -> None:
    """Checks that the artifact and temporary folders are created and writable.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    results = _statuses(PathsCheck().run(_ctx(cfg)))
    assert results == {"artifacts": Status.OK, "tmp": Status.OK}
    assert cfg.paths.artifacts.is_dir()


def test_gpu_checks_only_on_request(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks that the GPU is checked only on request, and only for the GPU methods.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    runner = FakeRunner()
    assert GpuCheck().run(_ctx(cfg, runner))[0].status is Status.SKIP
    assert runner.calls == []
    cfg = _fake_envs(cfg, tmp_path)
    ok = CommandResult(
        0, json.dumps({"cuda": True, "cuda_version": "12.1", "devices": 1, "torch": "2.4.1"}), ""
    )
    no = CommandResult(
        0, json.dumps({"cuda": False, "cuda_version": None, "devices": 0, "torch": "2.4.1"}), ""
    )
    no_torch = CommandResult(1, "", "ModuleNotFoundError: No module named 'torch'")

    def answer(cmd: tuple[str, ...]) -> CommandResult:
        """Answers the probe: ``acw`` without torch, ``mcgmark`` without CUDA, the others ok.

        Args:
            cmd: Command run.
        """
        if "acw" in cmd[0]:
            return no_torch  # as on the cluster: the acw environment has no torch
        return no if "mcgmark" in cmd[0] else ok

    runner = FakeRunner(fallback=answer)
    results = _statuses(GpuCheck().run(_ctx(cfg, runner, gpu=True)))
    assert results["bench-core"] is Status.OK
    assert results["sweet"] is Status.OK
    assert results["mcgmark"] is Status.FAIL  # GPU method without CUDA
    # ACW is CPU only (resources): there is no attempt to import torch.
    assert results["acw"] is Status.SKIP
    assert not any("acw" in call[0] for call in runner.calls)


def test_gpu_envs_follow_resource_rules(cfg: ExperimentConfig) -> None:
    """Checks the environments that need a GPU.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    assert gpu_envs(cfg) == {"bench-core", "sweet", "stone", "promptmark", "mcgmark"}




def test_report_render_and_exit_code(cfg: ExperimentConfig) -> None:
    """Checks the text, JSON and exit code of a report with a crashed check.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    class Crashing(DoctorCheck):
        """Check that always crashes.

        Attributes:
            category: Category shown in the report.
        """
        category = "broken"

        def run(self, ctx: DoctorContext) -> list[CheckResult]:
            """Raises a ``RuntimeError``.

            Args:
                ctx: Context of the checks (not used).
            """
            raise RuntimeError("bug")

    report = Doctor(_ctx(cfg), checks=[PathsCheck, AttackToolsCheck, Crashing]).run()
    text = report.render()
    assert "[paths]" in text and "[attack tools]" in text and "[broken]" in text
    assert "check crashed" in text
    assert "summary: 2 OK, 0 WARN, 1 FAIL, 1 SKIP -> FAILED" in text
    assert report.exit_code == 1
    data = json.loads(report.to_json())
    assert data["exit_code"] == 1
    assert {r["status"] for r in data["results"]} == {"OK", "FAIL", "SKIP"}


def test_report_ok_exit_code() -> None:
    """Checks that a report with only OK and WARN exits with 0."""
    report = DoctorReport([CheckResult("c", "n", Status.OK), CheckResult("c", "w", Status.WARN)])
    assert report.exit_code == 0
    assert report.render().rstrip().endswith("-> OK")
