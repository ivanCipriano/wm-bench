"""``scripts/p7b_inspect_breaks.py``: esito di ``check_renaming`` e formato delle esecuzioni."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "wmb_p7b_inspect_breaks", REPO_ROOT / "scripts" / "p7b_inspect_breaks.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mod = _load()


def test_rename_check_flags_free_name() -> None:
    ok = mod.rename_check("x = 1\nprint(x)\n", "y = 1\nprint(y)\n")
    assert ok.startswith("ok True")
    bad = mod.rename_check("f = lambda: input()\n", "f = lambda: inputVal()\n")
    assert bad.startswith("ok False") and "free name changed" in bad


def test_fmt() -> None:
    assert mod.fmt({}) == "-"
    line = mod.fmt({"status": "PASSED", "duration_s": 4.567, "n_tests": 6, "n_passed": 6})
    assert line.startswith("PASSED 4.57s tests 6/6")


def test_channel_counts() -> None:
    sites = [
        ["f", 1, "names", 0, 1, 1],
        ["f", 1, "names", 1, 0, 0],
        ["g", 0, "empty_coll", 0, 1, 1],
    ]
    assert mod.channel_counts(sites) == {"names": 2, "empty_coll": 1}
    assert mod.channel_counts([]) == {}
