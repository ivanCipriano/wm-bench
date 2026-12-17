"""Contract tests on the environments (SPEC §21.2, acceptance criterion of M0).

For each of the 7 interpreters of ``configs/envs/envs.yaml``:
- ``import bench_contracts`` ends with exit code 0;
- the Python version is >= 3.9 (``docs/cluster_info.md`` §1);
- ``derive_seed`` gives the same expected values (stability across versions, SPEC §21.3).

A missing interpreter skips the test, unless ``WMB_REQUIRE_ENVS=1`` (to be set on the cluster), in
which case the test fails. The ``--introspect`` tests of the shims are added in Milestone 5.

Attributes:
    pytestmark: Marks every test of the module as ``contract``.
    EXPECTED_ENVS: Names of the 7 environments.
    _PROBE: Script run by each interpreter: Python version, contracts and seeds.
    ENVS: Interpreter of every environment, from ``configs/envs/envs.yaml``.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.conftest import REPO_ROOT, SEED_VECTORS

pytestmark = pytest.mark.contract

EXPECTED_ENVS = {"bench-core", "sweet", "acw", "stone", "promptmark", "mcgmark", "posthoc"}

_PROBE = r"""
import json, sys
import bench_contracts
from bench_contracts import derive_seed
vectors = json.loads(sys.argv[1])
print(json.dumps({
    "python": list(sys.version_info[:3]),
    "contracts_version": bench_contracts.__version__,
    "contracts_file": bench_contracts.__file__,
    "seeds": [derive_seed(*parts) for parts in vectors],
}))
"""


def _load_envs() -> dict[str, str]:
    """Returns the interpreter of every environment of ``configs/envs/envs.yaml``."""
    with open(REPO_ROOT / "configs" / "envs" / "envs.yaml", encoding="utf-8") as handle:
        data: dict[str, Any] = yaml.safe_load(handle)
    return {name: str(spec["python"]) for name, spec in data["envs"].items()}


ENVS = _load_envs()


def test_envs_yaml_lists_all_seven_envs() -> None:
    """Checks that ``envs.yaml`` lists the 7 environments."""
    assert set(ENVS) == EXPECTED_ENVS


@pytest.mark.parametrize("env_name", sorted(ENVS))
def test_env_imports_contracts(env_name: str) -> None:
    """Checks that the interpreter imports ``bench_contracts``, is >= 3.9 and gives the seeds.

    Args:
        env_name: Environment of ``envs.yaml``.
    """
    python = ENVS[env_name]
    if not Path(python).exists():
        if os.environ.get("WMB_REQUIRE_ENVS") == "1":
            pytest.fail(f"{env_name}: interpreter not found: {python}")
        pytest.skip(f"{env_name}: interpreter not found: {python}")

    vectors = [parts for parts, _ in SEED_VECTORS]
    # Clean environment: no inherited PYTHONPATH, so the real installation is checked.
    env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
    proc = subprocess.run(
        [python, "-c", _PROBE, json.dumps(vectors)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        cwd="/",
        check=False,
    )
    assert proc.returncode == 0, f"{env_name}: exit {proc.returncode}\n{proc.stderr[-2000:]}"
    info = json.loads(proc.stdout.strip().splitlines()[-1])

    assert tuple(info["python"]) >= (3, 9), f"{env_name}: Python {info['python']}"
    assert info["seeds"] == [expected for _, expected in SEED_VECTORS]
