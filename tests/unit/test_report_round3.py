"""``scripts/report_round3.py``: points of S, Šidák correction of the curve in K, decoy control.

Also the sum of the cells for the criterion of v1.3.3.

Attributes:
    script: Module ``scripts/report_round3.py``, loaded from its file.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from tests.unit.test_inventory_scripts import _load

script = _load("report_round3")


def test_s_points_in_the_order_of_v133() -> None:
    """Checks the points of S in the order of v1.3.3, all distinct."""
    points = script.s_points("python")
    assert [p.label for p in points] == [
        "T1.4 name_kind=natural ratio=1.0", "T1.4 name_kind=random ratio=0.5", "T1.5 k=5",
        "T2.1 b=all", "T2.4 p=0.5", "T4.1 rename=True",
    ]  # fmt: skip
    assert len({p.params_hash for p in points}) == len(points)


def test_sidak_score() -> None:
    """Checks the Šidák score: exact, ``score - log10 K`` for small p, decreasing in K."""
    assert script.sidak(3.0, 1) == 3.0
    # p = 0.01 and K = 16: 1 - 0.99^16
    assert script.sidak(2.0, 16) == pytest.approx(-math.log10(1 - 0.99**16))
    # small p: score - log10 K
    assert script.sidak(20.0, 2**24) == pytest.approx(20.0 - math.log10(2**24), abs=1e-6)
    assert script.sidak(400.0, 2**20) == pytest.approx(400.0 - math.log10(2**20))
    assert script.sidak(0.0, 16) == pytest.approx(0.0)
    assert math.isnan(script.sidak(math.nan, 16))
    scores = [script.sidak(5.0, k) for k in script.K_VALUES]
    assert scores == sorted(scores, reverse=True)


def test_curve_stats_and_decoy_control() -> None:
    """Checks the detection rates along the curve in K and the decoy control."""
    rows = [  # (n_sites, score, status, best16, expected)
        (10, 3.0, "OK", "a", "a"),  # K=1 and K=16 (3 - 1.2 = 1.8 < 2: not at K=16)
        (10, 9.0, "OK", "b", "b"),  # detected up to K = 2^24 (9 - 7.2 = 1.8: not at 2^24)
        (40, 30.0, "OK", "x", "c"),  # high score but the decoy wins: not in the control
        (40, None, "FAILED", None, "c"),
        (0, 0.1, "OK", None, "d"),
    ]
    table = pd.DataFrame({
        "n_sites": [r[0] for r in rows],
        "score": [r[1] for r in rows],
        "status": [r[2] for r in rows],
        "embed_status": ["OK"] * len(rows),
        "extra_json": [json.dumps({"score_nreg16": r[1], "best_nreg16": r[3],
                                   "score_nreg1024": r[1], "best_nreg1024": r[3]})
                       for r in rows],
        "expected": [r[4] for r in rows],
    })  # fmt: skip
    cap = script.rad._capacity()
    stats = script.curve_stats(table, cap, cap.SITE_BANDS)
    assert stats["all"]["n"] == 5
    assert stats["all"]["K1"] == pytest.approx(3 / 5)
    assert stats["all"]["K16"] == pytest.approx(2 / 5)
    assert stats["all"]["K16777216"] == pytest.approx(1 / 5)
    assert stats["all"]["dec16"] == pytest.approx(1 / 5)  # only the second
    assert stats["all"]["K1024"] == pytest.approx(2 / 5) and "dec1024" in stats["all"]
    assert stats["8-12"]["K1"] == 1.0 and stats["8-12"]["K16"] == 0.5
    assert stats["n_sites=0/none"]["n"] == 1 and stats["n_sites=0/none"]["K1"] == 0.0


def test_cell_mean_weights_every_cell_the_same() -> None:
    """Checks the v1.3.4 rule: plain mean of the cells, not weighted by number of samples."""
    p = script.CellMean()
    p.add(0.5, "M L1")  # for example 400 samples
    p.add(1.0, "M L2")  # for example 50 samples
    assert p.rate == pytest.approx(0.75)
    p.add(math.nan, "Q L2")
    assert math.isnan(p.rate) and p.missing == ["Q L2"]


def test_renames_per_sample(tmp_path: Path) -> None:
    """Checks the mean renames per sample, failed embeddings counted as zero.

    Args:
        tmp_path: Temporary directory of the test.
    """
    rows = [
        {"item_id": "a", "status": "OK", "extra": {"n_renamed": 3}},
        {"item_id": "b", "status": "PARTIAL", "extra": {"n_renamed": 1}},
        {"item_id": "c", "status": "FAILED", "extra": {"n_renamed": 9}},  # baseline code
        {"item_id": "d", "status": "OK", "extra": {}},
    ]
    (tmp_path / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    assert script.renames_per_sample(tmp_path) == (pytest.approx(1.0), 4)
    mean, n = script.renames_per_sample(tmp_path / "missing")
    assert math.isnan(mean) and n == 0


def test_ranking_tie_group_by_renames() -> None:
    """Checks that within 0.01 of the best the fewer renames come first."""
    def row(label: str, mean: float, ok: bool, renames: float) -> tuple[object, ...]:
        """Returns a ranking row with the fields the ranking reads.

        Args:
            label: Short name such as ``X``.
            mean: Mean detection rate on S.
            ok: Whether the constraints are met.
            renames: Mean renames per sample.
        """
        return (label, mean, [], 0.0, {}, ok, renames)

    rows = [
        row("X", 0.700, True, 5.0),
        row("Y", 0.695, True, 2.0),  # tied with X, fewer renames: first
        row("Z", 0.650, True, 0.5),  # outside the tie
        row("W", 0.900, False, 0.0),  # constraints not met
        row("V", 0.692, True, math.nan),  # tied, unknown renames: last of the group
    ]
    got = script.ranking(rows)
    assert [r[0] for r in got] == ["Y", "X", "V", "Z"]
    assert [r[3] for r in got] == [True, True, True, False]
    assert script.ranking([row("A", 0.5, True, 1.0)])[0][3] is False


def test_refuses_test_split_and_existing_report(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Checks the refusal of the test split, of an existing report and of an unknown curve.

    Args:
        tmp_path: Temporary directory of the test.
    """
    assert script.main(["--config", "mcss:abc", "--split", "test"]) == 1
    log = tmp_path / "x.txt"
    log.write_text("x", encoding="utf-8")
    assert script.main(["--config", "mcss:abc", "--report", str(log)]) == 1
    assert script.main(["--config", "mcss:abc", "--curve", "C"]) == 1
