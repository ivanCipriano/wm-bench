"""``scripts/check_stage_done.py``: a stage is done only if every output of every cell exists.

Attributes:
    ARGS: Overrides of the checked stage: watermark of ``mcss`` and ``multimark`` on L1 and L2 dev.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bench.hpo.grid import load_grid
from bench.methods.base import MethodAdapter
from bench.store.artifact_store import ArtifactStore
from tests.unit.test_inventory_scripts import _load

ARGS = ["stage=watermark", "methods=[mcss,multimark]", "levels=[L1,L2]", "splits=[dev]",
        "languages=[python]", "paths=local"]  # fmt: skip


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> object:
    """Returns the script, with a temporary ``paths=local`` root, a fake token and a fake commit.

    Args:
        monkeypatch: Pytest fixture used to set the environment and the commit of the methods.
        tmp_path: Temporary directory of the test.
    """
    monkeypatch.setenv("WMB_LOCAL_ROOT", str(tmp_path / "wmb"))
    monkeypatch.setenv("SOURCERY_TOKEN", "fake-token-for-tests")
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: "d" * 40)
    return _load("check_stage_done")


def test_missing_outputs_mean_not_done(
    script: object, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Checks NOT DONE with missing outputs, the sweep cells, DONE and the exit code 2.

    Args:
        script: Module ``scripts/check_stage_done.py``.
        monkeypatch: Pytest fixture used to make every artifact exist.
        capsys: Pytest fixture that captures stdout and stderr.
    """
    assert script.main(["--show", "2", *ARGS]) == 1  # type: ignore[attr-defined]
    out = capsys.readouterr().out
    assert out.count("[MISSING]") == 2 and "... and 6 more" in out
    assert "watermark: 0/8 cells complete: NOT DONE" in out
    # multimark sweep: base and dev points of configs/hpo, 2 models, 2 levels
    sweep = [a for a in ARGS if not a.startswith("methods=")]
    assert script.main(["methods=[multimark]", "hpo.grid=multimark", *sweep]) == 1  # type: ignore[attr-defined]
    n = 4 * len(load_grid("multimark").points)
    assert f"watermark: 0/{n} cells complete" in capsys.readouterr().out
    monkeypatch.setattr(ArtifactStore, "exists", lambda self, ref: True)
    assert script.main(ARGS) == 0  # type: ignore[attr-defined]
    assert "8/8 cells complete: DONE" in capsys.readouterr().out
    assert script.main(["methods=[mcss]"]) == 2  # type: ignore[attr-defined]
