"""``scripts/report_metrics.py``: ``--config`` filter, fixed theoretical threshold and sweep points.

The fixed theoretical threshold is ``score >= 2`` for ``mcss`` and ``multimark``
(``PIPELINE_metodo.md`` v1.3.0, the specification of the MultiMark library); sweep points have no
metrics.

Attributes:
    rm: Module ``scripts/report_metrics.py``, loaded from its file.
    STEM: Name of the fake tables, without extension.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tests.unit.test_inventory_scripts import _load

rm = _load("report_metrics")
STEM = "L1_python_dev"


def _det(root: Path, meth: str, cfg: str, subject: str, scores: list[float | None],
         status: list[str] | None = None, embed: list[str] | None = None) -> None:  # fmt: skip
    """Writes a fake detection table.

    Args:
        root: Directory that stands for the store.
        meth: Method of the cell.
        cfg: ``config_hash`` of the cell.
        subject: ``positives``, ``neg_human`` or ``neg_llm``.
        scores: Score of every sample.
        status: Detection status of every sample (all OK if missing).
        embed: Embedding status of every sample, if the column is wanted.
    """
    path = root / "detection" / meth / "m" / cfg / subject / f"{STEM}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"score": scores, "status": status or ["OK"] * len(scores)})
    if embed is not None:
        table["embed_status"] = embed
    table.to_parquet(path)


def _metrics(root: Path, meth: str, cfg: str) -> None:
    """Writes a fake metrics table with one ``tpr_at_fpr`` row.

    Args:
        root: Directory that stands for the store.
        meth: Method of the cell.
        cfg: ``config_hash`` of the cell.
    """
    path = root / "metrics_L1L2" / meth / "m" / cfg / f"{STEM}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "name": ["tpr_at_fpr"],
            "value": [0.5],
            "ci_low": [0.4],
            "ci_high": [0.6],
            "n": [4],
            "ci_method": ["cluster_bootstrap"],
        }  # fmt: skip
    ).to_parquet(path)


def _threshold(root: Path, meth: str, cfg: str, value: float) -> None:
    """Writes a fake calibrated threshold.

    Args:
        root: Directory that stands for the store.
        meth: Method of the cell.
        cfg: ``config_hash`` of the cell.
        value: Calibrated threshold.
    """
    path = root / "thresholds" / meth / "m" / "python" / "L1L2" / f"{cfg}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"threshold": value, "achieved_fpr_dev": 0.01, "n_negatives": 10, "levels": ["L1", "L2"]}
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Returns an artifact folder with two ``multimark`` cells, a sweep point and a STONE cell.

    Args:
        tmp_path: Temporary directory of the test.
    """
    for cfg in ("old", "new"):
        _metrics(tmp_path, "multimark", cfg)
        _threshold(tmp_path, "multimark", cfg, 1.26)
    # positives: 2.5 yes, 2.0 yes (>=), 1.9 no, 3.0 with FAILED embedding no, None no
    _det(tmp_path, "multimark", "new", "positives", [2.5, 2.0, 1.9, 3.0, None],
         embed=["OK", "OK", "OK", "FAILED", "OK"])  # fmt: skip
    _det(tmp_path, "multimark", "new", "neg_human", [0.1, 2.2, 1.0, 5.0],
         status=["OK", "OK", "OK", "FAILED"])  # fmt: skip
    _det(tmp_path, "multimark", "new", "neg_llm", [0.0, 0.3])
    # sweep point: detection and threshold, no metrics
    _det(tmp_path, "multimark", "sweep", "positives", [1.5, 2.5])
    _det(tmp_path, "multimark", "sweep", "neg_human", [1.5, 0.0])
    _det(tmp_path, "multimark", "sweep", "neg_llm", [0.1])
    _threshold(tmp_path, "multimark", "sweep", 1.2)
    _metrics(tmp_path, "stone", "s1")
    return tmp_path


def _run(root: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> str:
    """Runs the script on the final cells and returns its output.

    Args:
        root: Directory that stands for the store.
        capsys: Pytest fixture that captures stdout and stderr.
        *extra: Further options.
    """
    rm.main(["--artifacts", str(root), "--final", *extra])
    return capsys.readouterr().out


def test_theoretical_threshold_rows(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Checks the rows of the theoretical threshold: TPR, FPR on humans and on LLM code.

    Args:
        root: Artifact folder with the fake cells.
        capsys: Pytest fixture that captures stdout and stderr.
    """
    out = _run(root, capsys, "--config", "new")
    assert "config old" not in out and "config new" in out
    assert "theoretical threshold score >= 2 (p <= 0.01, fixed; pipeline v1.3.0):" in out
    lines = {x.split()[0]: x for x in out.splitlines() if x.startswith("    ")}
    assert lines["tpr"].split()[1:2] == ["0.4000"] and " 2/5 " in lines["tpr"]
    assert " 1/4 " in lines["fpr_human"]  # 5.0 with FAILED detection does not count
    assert lines["fpr_llm"].split()[1] == "0.0000" and " 0/2 " in lines["fpr_llm"]
    assert "clopper_pearson" in lines["tpr"]
    assert "tpr_at_fpr" in out  # the metrics of the cell remain


def test_sweep_points_and_other_methods(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Checks sweep point rates, no theoretical threshold for STONE, no sweep without ``--config``.

    Args:
        root: Artifact folder with the fake cells.
        capsys: Pytest fixture that captures stdout and stderr.
    """
    out = _run(root, capsys, "--config", "new", "sweep", "s1")
    assert "config sweep; no metrics: sweep point, rates from the detection)" in out
    sweep = out[out.index("config sweep") :]
    assert "calibrated threshold 1.2:" in sweep and "threshold 1.2  achieved FPR" in sweep
    # at 1.2: tpr 2/2, fpr_human 1/2; at 2: tpr 1/2, fpr_human 0/2
    assert sweep.count(" 2/2 ") == 1 and sweep.count(" 1/2 ") == 2 and " 0/2 " in sweep
    end = out.index("##### multimark m python (L1 dev, config sweep")
    stone = out[out.index("##### stone") : end]
    assert "theoretical" not in stone
    # without --config: every cell with metrics, no sweep point
    every = _run(root, capsys)
    assert "config old" in every and "config new" in every and "config sweep" not in every
