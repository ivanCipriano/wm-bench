"""``scripts/p7b_inspect.py`` (ispezione di P7.b): nomi rinominati e loro uso nei test, classi di
test che falliscono, item rotti e riparati, voti concordi e punteggi fra due soglie."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "wmb_p7b_inspect", REPO_ROOT / "scripts" / "p7b_inspect.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ins = _load()

ORIGINAL = """class Account:
    def deposit(self, amount, note=None):
        total = amount
        return total
"""
MARKED = """class Account:
    def deposit(self, value, note=None):
        result = value
        return result
"""
TEST = """class AccountTestDeposit(unittest.TestCase):
    def test_deposit(self):
        a = Account()
        self.assertEqual(a.deposit(amount=3), 3)
"""


def test_renames_and_parameters() -> None:
    assert ins.renames(ORIGINAL, MARKED) == [("amount", "value", 2), ("total", "result", 2)]
    assert ins.renames(ORIGINAL, ORIGINAL) == []
    assert ins.parameters(ORIGINAL) == {"amount", "note"}
    assert ins.parameters("def broken(:\n") == set()


def test_rename_report_flags_keyword_use() -> None:
    report = {r["old"]: r for r in ins.rename_report(ORIGINAL, MARKED, TEST)}
    assert report["amount"]["parameter"] and report["amount"]["test_uses"] == ["keyword"]
    assert not report["total"]["parameter"] and report["total"]["test_uses"] == []
    assert ins.test_uses("deposit", TEST) == ["attribute"]
    assert ins.test_uses("x", "assertEqual(a, 'x')") == ["string"]
    assert ins.test_uses("amount", "if amount == 3: pass") == []  # confronto, non argomento


def test_failing_classes_and_source() -> None:
    stderr = (
        "Traceback ...\nAssertion: 1/2 test classes not passed: "
        "AccountTestDeposit: run 1, failures 0, errors 1\n"
    )
    assert ins.failing_test_classes(stderr) == ["AccountTestDeposit"]
    assert ins.failing_test_classes(None) == []
    assert "assertEqual" in ins.class_source(TEST, "AccountTestDeposit")
    assert ins.class_source(TEST, "Missing") == ""


def test_broken_and_fixed_rows() -> None:
    items = pd.DataFrame(
        {
            "sample_id": ["m1", "m2", "m3", "m4"],
            "parent_id": ["o1", "o2", "o3", "o4"],
            "has_tests": [True, True, True, False],
            "exec_status": ["FAILED", "PASSED", "PASSED", None],
        }
    )
    orig = pd.DataFrame(
        {"sample_id": ["o1", "o2", "o3", "o4"], "status": ["PASSED", "PASSED", "FAILED", "PASSED"]}
    )
    assert ins.broken_rows(items, orig)["sample_id"].tolist() == ["m1"]
    assert ins.fixed_rows(items, orig)["sample_id"].tolist() == ["m3"]


def test_all_agree_and_between() -> None:
    assert ins.all_agree(json.dumps({"agreement": 5, "n_votes": 5})) is True
    assert ins.all_agree(json.dumps({"agreement": 4.0, "n_votes": 5})) is False
    assert ins.all_agree(json.dumps({"agreement": None, "n_votes": 0})) is None
    scores = pd.Series([1.204, 1.2274, 1.30, 1.3359, 1.505, None])
    assert ins.between(scores, 1.22742, 1.3359) == 1  # solo 1.30 (1.2274 è sotto la soglia)
