"""``scripts/p7b_inspect_p6_delta.py``: function signatures and parameters renamed by position.

The tests also cover the broken/fixed items and ΔPass@1 recomputed as ``MetricsStage`` does.

Attributes:
    REPO_ROOT: Folder two levels above this file, where ``scripts/`` is.
    mod: Module ``scripts/p7b_inspect_p6_delta.py``, loaded from its file.
    ORIGINAL: Code with a function, a nested function, a lambda and a method.
    MARKED: The same code with the nested and lambda parameters and a local variable renamed.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    """Returns ``scripts/p7b_inspect_p6_delta.py`` loaded from its file."""
    spec = importlib.util.spec_from_file_location(
        "wmb_p7b_inspect_p6_delta", REPO_ROOT / "scripts" / "p7b_inspect_p6_delta.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mod = _load()

ORIGINAL = """def top(a, b):
    def inner(x):
        return x
    return inner(a) + (lambda y: y)(b)

class K:
    def m(self, value, key=None):
        total = value
        return total
"""
MARKED = """def top(a, b):
    def inner(xVal):
        return xVal
    return inner(a) + (lambda y_val: y_val)(b)

class K:
    def m(self, value, key=None):
        result = value
        return result
"""


def test_functions_kinds() -> None:
    """Checks the kind, name and parameters of every function, and nothing for broken code."""
    kinds = [(k, n, p) for k, n, p in mod.functions(ORIGINAL)]
    assert kinds == [
        ("function", "top", ["a", "b"]),
        ("nested", "inner", ["x"]),
        ("lambda", "<lambda>", ["y"]),
        ("method", "m", ["value", "key"]),
    ]
    assert mod.functions("def broken(:\n") == []


def test_signature_renames_ignores_locals() -> None:
    """Checks that only renamed parameters are listed, not local variables."""
    found = mod.signature_renames(ORIGINAL, MARKED)
    assert [(x["kind"], x["old"], x["new"]) for x in found] == [
        ("nested", "x", "xVal"),
        ("lambda", "y", "y_val"),
    ]  # total -> result is a local variable, not a parameter
    assert mod.signature_renames(ORIGINAL, ORIGINAL) == []
    assert mod.signature_renames(ORIGINAL, "x = 1\n")[0]["kind"] == "unpaired"


def test_flips_and_delta() -> None:
    """Checks the broken and fixed pairs and the ΔPass@1 averaged per problem."""
    pairs = pd.DataFrame(
        {
            "problem_key": ["p1", "p1", "p2", "p2"],
            "base_status": ["PASSED", "PASSED", "FAILED", "PASSED"],
            "wm_status": ["FAILED", "PASSED", "PASSED", "PASSED"],
        }
    )
    broken, fixed = mod.flips(pairs)
    assert len(broken) == 1 and len(fixed) == 1
    base = pairs.rename(columns={"base_status": "x"}).assign(base_status=pairs["base_status"])
    # p1: 1 - 0.5 = 0.5; p2: 0.5 - 1 = -0.5; mean 0 (one broken offset by one fixed)
    assert mod.delta_pp(pairs, base) == 0.0
