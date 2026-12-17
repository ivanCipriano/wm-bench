"""Backward compatibility of the metrics of the existing methods (ADR-017).

See also §5.1–§5.4 of ``PIPELINE_metodo.md``, the specification of the MultiMark library. The
metrics of MCGMark (without attack and under T1.5), STONE and ACW computed by the current code on
the fake chain of ``tests/compat_metrics.py`` must match, row by row and within 1e-9, those recorded
by the code before the common changes (``tests/fixtures/compat/metrics_before_p2.json``). Only
**new** additive metrics are allowed (``NEW_METRICS``; in the attacked cells also the capacity of
the multi-bit methods, §5.3): no existing metric changes value, interval, ``n`` or interval method,
and none disappears.

Attributes:
    TOL: Tolerance on the floats.
    NEW_METRICS: Additive metrics of the common changes (§5.2, §5.3): new rows, no old row touched.
    NEW_ATTACKED: Capacity on the attacked samples (§5.3): new rows only in the attacked cells.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from tests.compat_metrics import GOLDEN, compute

TOL = 1e-9
NEW_METRICS = re.compile(r"^(message_accuracy_detected|wrong_attribution_rate_\w+)$")
NEW_ATTACKED = re.compile(r"^(message_accuracy|bit_accuracy|embedding_success_rate)$")


def _same(a: Any, b: Any) -> bool:
    """Tells whether two fields are equal, with NaN equal to NaN and floats within ``TOL``.

    Args:
        a: Field computed by the current code.
        b: Field stored in the golden file.
    """
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= TOL
    return bool(a == b)


@pytest.fixture(scope="module")
def chain_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Returns the root of the fake chain, shared by the module.

    Args:
        tmp_path_factory: Pytest fixture that makes temporary directories.
    """
    return tmp_path_factory.mktemp("compat") / "wmb"


@pytest.fixture(scope="module")
def current(chain_root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Returns the metrics of the fake chain computed by the current code, by cell.

    Args:
        chain_root: Root of the fake chain.
    """
    return compute(chain_root)


def test_golden_was_recorded_before_the_common_changes() -> None:
    """Checks that the recorded metrics come from a clean tree, with the three methods and T1.5."""
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert golden["src_dirty"] is False
    methods = {cell.split("/")[1] for cell in golden["cells"] if not cell.startswith("metrics/at")}
    assert methods == {"mcgmark", "stone", "acw"}
    assert any(cell.startswith("metrics/attacked/T1.5/") for cell in golden["cells"])


def test_attacked_mcgmark_gets_the_capacity(current: dict[str, dict[str, dict[str, Any]]]) -> None:
    """Checks that the capacity is computed also on the attacked samples of MCGMark (§5.3).

    Args:
        current: Metrics of the fake chain computed by the current code, by cell.
    """
    cells = [c for c in current if c.startswith("metrics/attacked/T1.5/")]
    assert len(cells) == 3
    for cell in cells:
        assert {"message_accuracy", "bit_accuracy", "embedding_success_rate"} <= set(current[cell])


def test_existing_metrics_are_unchanged(current: dict[str, dict[str, dict[str, Any]]]) -> None:
    """Checks that every recorded metric is unchanged and only the allowed metrics are added.

    Args:
        current: Metrics of the fake chain computed by the current code, by cell.
    """
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["cells"]
    assert set(current) == set(golden)  # same cells, same paths (config_hash unchanged)
    for cell, rows in golden.items():
        now = current[cell]
        assert set(rows) <= set(now), f"{cell}: metrics disappeared {set(rows) - set(now)}"
        added = set(now) - set(rows)
        attacked = cell.startswith("metrics/attacked/")
        allowed = [NEW_METRICS, NEW_ATTACKED] if attacked else [NEW_METRICS]
        assert all(any(r.match(n) for r in allowed) for n in added), f"{cell}: unexpected {added}"
        for name, fields in rows.items():
            for key, value in fields.items():
                assert _same(now[name][key], value), (cell, name, key, now[name][key], value)


def test_cluster_script_recomputes_the_cells(
    current: dict[str, dict[str, dict[str, Any]]], chain_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks ``scripts/check_metrics_compat.py`` (the check on the real cells of the cluster).

    On the fake chain it recomputes every cell without writing artifacts and finds every row equal.

    Args:
        current: Metrics of the fake chain computed by the current code, by cell.
        chain_root: Root of the fake chain.
        monkeypatch: Pytest fixture used to set the root and the commit of the methods.
    """
    from bench.methods.base import MethodAdapter
    from tests.unit.test_inventory_scripts import _load

    script = _load("check_metrics_compat")
    monkeypatch.setenv("WMB_LOCAL_ROOT", str(chain_root))
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: "b" * 40)
    before = {p: p.stat().st_mtime_ns for p in chain_root.rglob("*.parquet")}
    report = chain_root.parent / "compat.txt"
    assert script.main(["--report", str(report), "paths=local"]) == 0
    text = report.read_text(encoding="utf-8")
    assert "outcome: PASS" in text and f"cells compared: {len(current)}" in text
    assert text.count("[OK") == len(current) and "[DIFF]" not in text
    assert {p: p.stat().st_mtime_ns for p in chain_root.rglob("*.parquet")} == before
    assert script.main(["--report", str(report), "paths=local"]) == 1  # the log already exists
