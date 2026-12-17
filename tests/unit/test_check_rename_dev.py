"""``scripts/check_rename_dev.py``: isolated import of ``check_renaming``, counts and the 1% limit.

The tests cover the isolated import from the separate copy, the counts per cell, the 1% threshold
and the log that is never overwritten. They use a fake ``check_renaming``: the library of the
submodule, a4e6972, has no ``rename_check``.

Attributes:
    script: Module ``scripts/check_rename_dev.py``, loaded from its file.
    FAKE_CHECK: Source of a fake ``multimark/rename_check.py`` for the copy of the library.
"""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from tests.unit.test_inventory_scripts import _load

script = _load("check_rename_dev")

FAKE_CHECK = """
from dataclasses import dataclass, field


@dataclass
class RenameCheck:
    ok: bool
    violations: list = field(default_factory=list)
    n_unpaired_original: int = 0
    n_unpaired_marked: int = 0
    error: object = None


def check_renaming(original, marked):
    if "BUG" in marked:
        return RenameCheck(False, ["original f:x -> marked f:x, f:y"])
    return RenameCheck(True, n_unpaired_marked=marked.count("NEW"))
"""


def _fake_copy(root: Path) -> tuple[Path, str]:
    """Creates a fake copy of the library in a Git repository with one commit.

    Args:
        root: Folder where the fake library and its repository are created.

    Returns:
        The folder and the hash of the commit.
    """
    pkg = root / "multimark"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "rename_check.py").write_text(FAKE_CHECK, encoding="utf-8")
    env = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), *env, "commit", "-q", "-m", "x"], check=True)
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    return root, commit


@dataclass
class Result:
    """Result of the fake ``check_renaming``, with the fields of the real one.

    Attributes:
        ok: Whether the renaming is consistent.
        violations: Descriptions of the inconsistent renamings.
        n_unpaired_original: Names of the original without a partner in the marked code.
        n_unpaired_marked: Names of the marked code without a partner in the original.
        error: Error of the check (for example ``SyntaxError``), ``None`` if it ran.
    """
    ok: bool
    violations: list[str] = field(default_factory=list)
    n_unpaired_original: int = 0
    n_unpaired_marked: int = 0
    error: str | None = None


def fake_check(original: str, marked: str) -> Result:
    """Returns a syntax error, seven violations or a clean result, depending on the marked code.

    Args:
        original: Original code (ignored).
        marked: Marked code: ``SYNTAX``, a code with ``BUG`` or ``NEW``, or anything else.
    """
    if marked == "SYNTAX":
        return Result(False, error="SyntaxError")
    if "BUG" in marked:
        return Result(False, [f"v{i}" for i in range(7)], n_unpaired_original=1)
    return Result(True, n_unpaired_marked=1 if "NEW" in marked else 0)


def test_load_checker_is_isolated(tmp_path: Path) -> None:
    """Checks that ``load_checker`` imports the copy without leaving traces in ``sys.modules``.

    It also checks the refusal of a wrong commit and of a folder without the library.

    Args:
        tmp_path: Temporary directory of the test.
    """
    sentinel = SimpleNamespace(__file__="elsewhere")
    sys.modules["multimark"] = sentinel  # type: ignore[assignment]
    try:
        repo, commit = _fake_copy(tmp_path / "copy")
        check, got = script.load_checker(repo, commit[:7])
        assert got == commit
        assert check("a", "a BUG").ok is False and check("a", "NEW").n_unpaired_marked == 1
        assert sys.modules["multimark"] is sentinel  # restored
        assert "multimark.rename_check" not in sys.modules
        assert str(repo.resolve()) not in sys.path
        with pytest.raises(RuntimeError, match="expected"):
            script.load_checker(repo, "0000000")
        with pytest.raises(RuntimeError, match="not found"):
            script.load_checker(tmp_path, "")
    finally:
        del sys.modules["multimark"]


def test_cell_stats() -> None:
    """Checks the counts of a cell: checked, skipped, errors, violations and failures."""
    marked = pd.DataFrame({
        "sample_id": ["m1", "m2", "m3", "m4", "m5", "m6", "m7"],
        "parent_id": ["b1", "b2", "b3", "b4", "bx", "b6", "b7"],
        "problem_key": ["p1", "p2", "p3", "p4", "p5", "p6", "p7"],
        "code": ["ok", "BUG", "BUG", "NEW", "ok", "  ", "SYNTAX"],
    })  # fmt: skip
    baseline = pd.DataFrame({"sample_id": ["b1", "b2", "b3", "b4", "b6", "b7"],
                             "code": ["o", "o", "o", "o", "o", "o"]})  # fmt: skip
    exec_marked = {"m2": "FAILED", "m3": "PASSED"}
    exec_base = {"b2": "PASSED", "b3": "PASSED"}
    s = script.cell_stats(marked, baseline, exec_marked, exec_base, fake_check, n_cases=1)
    assert (s["samples"], s["checked"], s["skipped"], s["errors"]) == (7, 4, 3, 1)
    assert s["violations"] == 2 and s["rate"] == pytest.approx(0.5)
    assert s["unpaired"] == 3 and s["with_unpaired"] == 3
    assert s["fail_vs_base"] == 1  # m2 fails and its parent passes; m3 passes
    assert [c["sample_id"] for c in s["cases"]] == ["m2"] and s["cases"][0]["fails_vs_base"]
    lines = script.cell_lines("B x", "model", "L1", s)
    assert "50.00%" in lines[0] and "fails tests while parent passes: yes" in lines[1]
    assert lines[-1].strip() == "... 2 more violations"  # 7 violations, 5 shown
    empty = script.cell_stats(marked.iloc[:0], baseline, {}, {}, fake_check)
    assert empty["samples"] == 0 and math.isnan(empty["rate"])


def test_summary_threshold() -> None:
    """Checks the summary lines below and above the 1% limit and with a missing cell."""
    ok = script.summary_lines({"mcss x": [("a L1", 0.0), ("a L2", 0.01)]})
    assert "1.00% (a L2)  ok (<= 1%)" in ok[1] and "not redone" in ok[-2]
    above = script.summary_lines({"B y": [("a L1", 0.0101), ("a L2", 0.0)],
                                  "C z": [("a L1", 0.0)]})  # fmt: skip
    assert "ABOVE 1%" in above[1] and "ok (<= 1%)" in above[2]
    assert "at least one cell above 1%" in above[-2]
    missing = script.summary_lines({"D w": [("a L1", 0.0), ("a L2", math.nan)]})
    assert "INCOMPLETE" in missing[1] and "missing a L2" in missing[1]


def test_main_writes_the_log_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks that ``main`` writes the log once and refuses the test split and a wrong commit.

    Args:
        tmp_path: Temporary directory of the test.
        monkeypatch: Pytest fixture used to fake the configuration and the reading of the cells.
    """
    from bench.config import builder

    repo, commit = _fake_copy(tmp_path / "copy")
    cfg = SimpleNamespace(paths=SimpleNamespace(artifacts=tmp_path / "art"), models=["mA", "mB"])
    monkeypatch.setattr(builder, "load_experiment", lambda overrides: cfg)
    marked = pd.DataFrame({"sample_id": ["m1", "m2"], "parent_id": ["b1", "b2"],
                           "problem_key": ["p1", "p2"], "code": ["ok", "BUG"]})  # fmt: skip
    baseline = pd.DataFrame({"sample_id": ["b1", "b2"], "code": ["o", "o"]})

    def read_cell(store: Any, c: Any, model: str, level: str, lang: str, split: str) -> Any:
        """Returns the same tables for every cell; the L2 cell of ``D`` is missing."""
        if c.label == "D" and level == "L2":
            raise FileNotFoundError("no marked samples")
        return marked, baseline, {"m2": "FAILED"}, {"b2": "PASSED"}

    monkeypatch.setattr(script, "read_cell", read_cell)
    out = tmp_path / "log.txt"
    argv = ["--config", "multimark:cb79b2fcb4e6:B", "--config", "multimark:37400fdcd589:D",
            "--multimark", str(repo), "--expect-commit", commit[:7],
            "--report", str(out)]  # fmt: skip
    assert script.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    assert f"at commit {commit}" in text and "submodule third_party/multimark not touched" in text
    assert text.count("B cb79b2fcb4e6") >= 4 and "50.00%" in text
    summary = text[text.index("## summary") :]
    assert "ABOVE 1%" in summary and "INCOMPLETE" in summary and "missing mA L2" in summary
    assert script.main(argv) == 1  # the log already exists
    assert script.main([*argv[:-2], "--split", "test"]) == 1
    bad = [*argv[:4], "--multimark", str(repo), "--expect-commit", "0000000"]
    assert script.main(bad) == 1
