"""``scripts/p7c_flip_rate.py`` (P7.c(1), passo 0): classificazione delle righe di rilevazione e
conteggi per tabella."""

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
        "wmb_p7c_flip_rate", REPO_ROOT / "scripts" / "p7c_flip_rate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fr = _load()
SITE = ["f", 1, "square", 0, 1, 1]
UNREAD = ["f", 1, "names", 0, None, None]


def test_row_category() -> None:
    assert fr.row_category("OK", json.dumps({"sites": [SITE, UNREAD]})) == ("sites", True)
    assert fr.row_category("OK", json.dumps({"sites": [UNREAD]})) == ("sites", False)
    assert fr.row_category("FAILED", json.dumps({"reason": "no_sites"})) == (
        "FAILED:no_sites",
        False,
    )
    assert fr.row_category("FAILED", json.dumps({"error": "boom\ntrace"})) == ("FAILED:boom", False)
    assert fr.row_category("FAILED", "{}") == ("FAILED:unknown", False)
    assert fr.row_category("NOT_APPLICABLE", None) == ("NOT_APPLICABLE", False)
    assert fr.row_category("OK", json.dumps({"sites": []})) == ("OK_no_sites", False)
    assert fr.row_category("OK", "") == ("no_extra", False)
    assert fr.row_category("OK", "not json") == ("no_extra", False)
    assert fr.row_category("WEIRD", "{}") == ("other_status", False)


def test_count_table_and_unexplained() -> None:
    table = pd.DataFrame(
        {
            "status": ["OK", "OK", "FAILED", "OK", "NOT_APPLICABLE"],
            "extra_json": [
                json.dumps({"sites": [SITE]}),
                json.dumps({"sites": [UNREAD]}),
                json.dumps({"reason": "syntax_error"}),
                json.dumps({"n_sites": 0}),
                None,
            ],
        }
    )
    c = fr.count_table(table)
    assert c == {
        "total": 5,
        "sites": 2,
        "no_votes": 1,
        "reasons": {"FAILED:syntax_error": 1, "OK_no_sites": 1, "NOT_APPLICABLE": 1},
    }
    assert fr.unexplained(c) == 1


def test_chosen_points() -> None:
    assert fr.chosen("L1", "T2.4k", "anything")
    assert fr.chosen("L2", "T1.4", "23f6be2801c3")
    assert not fr.chosen("L2", "T1.4", "ffffffffffff")
    assert fr.chosen("L2", "T2.5", "ffffffffffff")  # nessun punto elencato: tutta la griglia
    assert not fr.chosen("L3", "T1.6", "ffffffffffff")
