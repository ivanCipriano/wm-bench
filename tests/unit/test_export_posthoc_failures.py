"""``scripts/export_posthoc_failures.py``: failed, inconsistent or uncovered cases of the records.

The records are those of ``scripts/mcss_paper_attacks.py``; every case is exported with the code,
the written sites, the read sites and the differences.

Attributes:
    pytestmark: Skips the module without the MultiMark library.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from tests.unit.test_inventory_scripts import LIBRARY, _load, needs_library
from tests.unit.test_mcss_paper_attacks import _selection, _synthetic

pytestmark = needs_library


@pytest.fixture(scope="module")
def attacks() -> ModuleType:
    """Returns ``scripts/mcss_paper_attacks.py`` loaded from its file."""
    return _load("mcss_paper_attacks")


@pytest.fixture(scope="module")
def export() -> ModuleType:
    """Returns ``scripts/export_posthoc_failures.py`` loaded from its file."""
    return _load("export_posthoc_failures")


def _records(attacks: ModuleType, sel: Path, tmp_path: Path) -> Path:
    """Runs ``mcss_paper_attacks.py`` on a selection and returns the path of its records.

    Args:
        attacks: Module ``scripts/mcss_paper_attacks.py``.
        sel: Selection of the samples.
        tmp_path: Temporary directory of the test.
    """
    records = tmp_path / "records.jsonl"
    argv = ["--selection", str(sel), "--report", str(tmp_path / "report.txt"), "--records",
            str(records), "--library", str(LIBRARY)]  # fmt: skip
    assert attacks.main(argv) == 0
    return records


def _export(export: ModuleType, records: Path, sel: Path, out: Path) -> list[dict[str, Any]]:
    """Runs the export and returns the exported rows.

    Args:
        export: Module ``scripts/export_posthoc_failures.py``.
        records: Records of ``mcss_paper_attacks.py``.
        sel: Selection of the samples.
        out: JSONL file written by the export.
    """
    argv = ["--records", str(records), "--selection", str(sel), "--out", str(out),
            "--library", str(LIBRARY)]  # fmt: skip
    assert export.main(argv) == 0
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]


def test_partial_and_empty_cases_are_exported(
    attacks: ModuleType, export: ModuleType, tmp_path: Path
) -> None:
    """Checks the export of a partial and an empty case, not of a successful one; no overwrite.

    Args:
        attacks: Module ``scripts/mcss_paper_attacks.py``.
        export: Module ``scripts/export_posthoc_failures.py``.
        tmp_path: Temporary directory of the test.
    """
    codes = [_synthetic(1, 34), _synthetic(2, 4), "def f():\n    return 1\n"]
    sel = _selection(tmp_path / "sel.jsonl", codes)
    records = _records(attacks, sel, tmp_path)
    out = tmp_path / "failures.jsonl"
    rows = _export(export, records, sel, out)
    by = {(r["sample_id"], r["method"]): r for r in rows}
    assert ("s0", "mcss") not in by  # successful case: not exported
    assert all(r["reproduced"] is not False for r in rows)
    assert all(r["message_matches_record"] for r in rows)
    for method in ("mcss", "multimark"):
        empty = by[("s2", method)]
        assert empty["reasons"] == ["embed_no_sites"] and empty["marked_code_kind"] == "none"
        short = by[("s1", method)]
        assert "not_covered" in short["reasons"] and short["marked_code_kind"] == "final"
        assert short["original_code"] == codes[1] and short["marked_code"] != codes[1]
        diff = short["differences"]
        voted = {v["position"] for s in short["detection_sites"] for v in s["votes"]}
        assert sorted(set(range(32)) - voted) == diff["uncovered_positions"]
        assert diff["lost_sites"] == [] and diff["value_differs"] == []
        structural = [s for s in short["embedding_sites"] if s["kind"] == "structural"]
        assert structural and all(s["written_value"] in (0, 1) for s in structural)
        assert all(len(s["positions"]) >= 1 for s in short["embedding_sites"])
        assert len(diff["tally"]) == 32
    assert export.main(["--records", str(records), "--selection", str(sel), "--out", str(out),
                        "--library", str(LIBRARY)]) == 1  # fmt: skip


def test_rewrite_mismatch_keeps_the_last_attempt(
    attacks: ModuleType, export: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that a failed rewrite is exported with the code of the last attempt.

    Args:
        attacks: Module ``scripts/mcss_paper_attacks.py``.
        export: Module ``scripts/export_posthoc_failures.py``.
        tmp_path: Temporary directory of the test.
        monkeypatch: Pytest fixture used to break ``write_structural`` of the library.
    """
    attacks.import_library(LIBRARY)
    import multimark.embed as emb
    from multimark.rewrite import RewriteError

    def broken(code: str, index: Any, requests: Any) -> Any:
        """Fails as a rewrite whose result does not match."""
        raise RewriteError("forced by the test")

    monkeypatch.setattr(emb, "write_structural", broken)
    sel = _selection(tmp_path / "sel.jsonl", [_synthetic(3, 30)])
    records = _records(attacks, sel, tmp_path)
    rows = _export(export, records, sel, tmp_path / "failures.jsonl")
    assert {r["method"] for r in rows} == {"mcss", "multimark"}
    for r in rows:
        assert r["reasons"] == ["embed_rewrite_mismatch"] and r["reproduced"] is True
        assert r["embed"]["error"] == "forced by the test"
        assert r["marked_code_kind"] == "last_attempt"  # code after the renamings
        assert r["embedding_sites"] and r["differences"] is not None
