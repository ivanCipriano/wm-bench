"""End-to-end tests of the ``bench`` CLI in a subprocess (real Hydra)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT


def _bench(args: list[str], root: Path) -> subprocess.CompletedProcess[str]:
    """Runs ``python -m bench.cli`` from the root of the repository, with a 300 s timeout.

    Args:
        args: Arguments of the CLI.
        root: Value of ``WMB_LOCAL_ROOT``.

    Returns:
        The completed process.
    """
    env = dict(os.environ)
    env["WMB_LOCAL_ROOT"] = str(root)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT / "src"), str(REPO_ROOT / "packages" / "bench-contracts")]
    )
    return subprocess.run(
        [sys.executable, "-m", "bench.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=REPO_ROOT,
        timeout=300,
        check=False,
    )


def test_selftest_stage_writes_skips_and_forces(tmp_path: Path) -> None:
    """Checks that ``selftest`` runs, is skipped the second time and runs again with ``force``.

    Hydra writes its own run directory under the artifacts, not in the working directory.

    Args:
        tmp_path: Temporary directory of the test.
    """
    root = tmp_path / "wmb"
    first = _bench(["stage=selftest", "paths=local"], root)
    assert first.returncode == 0, first.stderr
    assert "RAN      selftest [all]" in first.stdout
    assert (root / "artifacts" / "_selftest" / "selftest.parquet").is_file()
    assert (root / "artifacts" / "_selftest" / "selftest.parquet.manifest.json").is_file()

    second = _bench(["stage=selftest", "paths=local"], root)
    assert second.returncode == 0, second.stderr
    assert "SKIPPED  selftest [all]" in second.stdout

    forced = _bench(["stage=selftest", "paths=local", "force=true"], root)
    assert forced.returncode == 0, forced.stderr
    assert "RAN      selftest [all]" in forced.stdout
    assert (root / "artifacts" / "_hydra").is_dir()


def test_unknown_stage_fails_cleanly(tmp_path: Path) -> None:
    """Checks that an unknown stage gives exit code 1 and a clear message.

    Args:
        tmp_path: Temporary directory of the test.
    """
    result = _bench(["stage=nope", "paths=local"], tmp_path / "wmb")
    assert result.returncode == 1
    assert "unknown stage 'nope'" in result.stderr


def test_invalid_config_fails_cleanly(tmp_path: Path) -> None:
    """Checks that changing a locked value gives exit code 1 and a clear message.

    Args:
        tmp_path: Temporary directory of the test.
    """
    result = _bench(["stage=selftest", "paths=local", "global_seed=7"], tmp_path / "wmb")
    assert result.returncode == 1
    assert "locked" in result.stderr


@pytest.mark.timeout(300)
def test_doctor_report_and_json(tmp_path: Path) -> None:
    """Checks the report of ``bench doctor`` and its JSON file.

    Locally the interpreters, models and datasets of the cluster are missing, so the report
    must say so with exit code 1; every section must be present.

    Args:
        tmp_path: Temporary directory of the test.
    """
    out = tmp_path / "doctor.json"
    result = _bench(["doctor", "--json", str(out), "paths=local"], tmp_path / "wmb")
    assert result.returncode == 1
    assert result.stdout.startswith("bench doctor")
    for section in (
        "[environments]",
        "[submodules]",
        "[patched]",
        "[apptainer]",
        "[models]",
        "[datasets]",
        "[secrets]",
        "[slurm]",
        "[paths]",
        "[gpu]",
        "[attack tools]",
    ):
        assert section in result.stdout
    assert "use 'bench doctor --gpu' on a GPU node" in result.stdout
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["exit_code"] == 1


def test_submit_dry_run(tmp_path: Path) -> None:
    """Checks a dry run of ``bench submit`` for the baseline.

    The job goes to the GPU partition with its QoS, and the 8 cells (2 models x 2 languages x
    2 splits) run in sequence in a single SLURM job, not in an array.

    Args:
        tmp_path: Temporary directory of the test.
    """
    result = _bench(
        [
            "submit",
            "--dry-run",
            "stage=generate_baseline",
            "paths=local",
            "levels=[L1]",
            "splits=[dev,test]",
            "languages=[python,java]",
        ],
        tmp_path / "wmb",
    )
    assert result.returncode == 0, result.stderr
    assert '"slurm_partition": "gpuq"' in result.stdout
    assert '"slurm_qos": "did_tesi_nlp_330_gpuq_qos"' in result.stdout
    assert "1 SLURM job(s) for 8 cell(s) planned (dry run)" in result.stdout
    assert "slurm_array_parallelism" not in result.stdout


def test_submit_requires_stage(tmp_path: Path) -> None:
    """Checks that ``bench submit`` without a stage gives exit code 2 and an error on stderr.

    Args:
        tmp_path: Temporary directory of the test.
    """
    result = _bench(["submit", "--dry-run", "paths=local"], tmp_path / "wmb")
    assert result.returncode == 2
    assert "bench submit" in result.stderr
