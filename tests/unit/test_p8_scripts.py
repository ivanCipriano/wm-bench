"""P8 scripts (ADR-020) on fake data.

- ``p8_copy_check.py``: comparison of the copy with ``git ls-tree -r`` (identical, different file,
  extra, missing; ``__pycache__`` ignored) and fingerprint;
- ``p8_check_m24.py``: identical tables → IDENTICAL; one byte of the code, one score of
  ``neg_human`` or a missing cell → negative outcome;
- ``p8_plan_snapshot.py compare``: equal snapshots → 0; one cell or hash more/less → 1;
- ``p8_freeze.py``: order of the methods and refusal of names that are not of P8.

Attributes:
    copy_check: Module ``scripts/p8_copy_check.py``, loaded from its file.
    check24: Module ``scripts/p8_check_m24.py``, loaded from its file.
    snap: Module ``scripts/p8_plan_snapshot.py``, loaded from its file.
    freeze: Module ``scripts/p8_freeze.py``, loaded from its file.
    MODEL: Generator model of the fake cells.
    H: ``config_hash`` of the fake cells (B with names, frozen in P6).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from bench.domain.models import ThresholdSet
from bench.hpo.freeze import FINAL_LEVELS
from bench.pipeline.stages.calibrate import threshold_ref
from bench.pipeline.stages.detect import detection_ref
from bench.pipeline.stages.watermark import watermarked_ref
from tests.unit.test_inventory_scripts import _load

copy_check = _load("p8_copy_check")
check24 = _load("p8_check_m24")
snap = _load("p8_plan_snapshot")
freeze = _load("p8_freeze")




def _blob(data: bytes) -> str:
    """Returns the Git blob hash of these bytes.

    Args:
        data: Raw bytes hashed as Git does.
    """
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def test_copy_check_tree(tmp_path: Path) -> None:
    """Checks the comparison with the tree listing: identical, different, extra and missing files.

    Args:
        tmp_path: Temporary directory of the test.
    """
    root = tmp_path / "copy"
    (root / "pkg" / "__pycache__").mkdir(parents=True)
    files = {"pkg/a.py": b"x = 1\n", "README.md": b"r\n"}
    for rel, data in files.items():
        (root / rel).write_bytes(data)
    (root / "pkg" / "__pycache__" / "a.cpython-39.pyc").write_bytes(b"junk")
    listing = tmp_path / "tree.txt"
    listing.write_text("".join(f"100644 blob {_blob(d)}\t{p}\n" for p, d in files.items()),
                       encoding="utf-8")  # fmt: skip
    assert copy_check.compare_tree(root, listing) == []
    assert copy_check.main(["tree", str(root), str(listing)]) == 0
    fp = copy_check.fingerprint(root)
    (root / "pkg" / "a.py").write_bytes(b"x = 2\n")
    (root / "extra.py").write_bytes(b"")
    problems = copy_check.compare_tree(root, listing)
    assert any(p.startswith("different: pkg/a.py") for p in problems)
    assert "extra: extra.py" in problems
    assert copy_check.fingerprint(root) != fp
    (root / "README.md").unlink()
    assert "missing: README.md" in copy_check.compare_tree(root, listing)
    assert copy_check.main(["tree", str(root), str(listing)]) == 1


def test_real_listing_parses() -> None:
    """Checks that the real listing ``tree_3ffc8ff.txt`` has 86 files."""
    from tests.conftest import REPO_ROOT

    tree = copy_check.read_tree(REPO_ROOT / "patches" / "multimark_p8" / "tree_3ffc8ff.txt")
    assert len(tree) == 86 and "multimark/codec.py" in tree




class FakeStore:
    """Store in memory: ``exists``, ``read_table``, ``read_model``.

    Attributes:
        tables: Data frames keyed by artifact path.
        models: Threshold sets keyed by artifact path.
    """

    def __init__(self) -> None:
        """Starts with no tables and no models."""
        self.tables: dict[str, pd.DataFrame] = {}
        self.models: dict[str, Any] = {}

    def exists(self, ref: Any) -> bool:
        """Tells whether a table or a model is stored at the path of the reference.

        Args:
            ref: Reference whose path is the key in ``tables`` or ``models``.
        """
        return str(ref.path) in self.tables or str(ref.path) in self.models

    def read_table(self, ref: Any) -> pd.DataFrame:
        """Returns a copy of the table at the path of the reference.

        Args:
            ref: Reference whose path is the key in ``tables``.
        """
        return self.tables[str(ref.path)].copy()

    def read_model(self, ref: Any, cls: Any) -> Any:
        """Returns the model at the path of the reference.

        Args:
            ref: Reference whose path is the key in ``models``.
            cls: Class of the model (not used).
        """
        return self.models[str(ref.path)]


MODEL, H = "qwen25_coder_7b", "e52b040770df"


def _det(method: str, ids: list[str], parents: list[str | None], scores: list[float]
         ) -> pd.DataFrame:  # fmt: skip
    """Returns a detection table; rows with a parent are marked samples of the method.

    Args:
        method: Method whose name prefixes the marked samples.
        ids: Identifiers of the samples.
        parents: Parent of every sample, ``None`` for the negatives.
        scores: Score of every sample.
    """
    return pd.DataFrame({
        "sample_id": [f"{method}-{i}" if p else i for i, p in zip(ids, parents, strict=True)],
        "parent_id": parents, "method": method, "status": "OK", "score": scores,
        "native_decision": True, "decoded_message": "0" * 24, "bits_correct": 24,
        "embed_status": ["OK" if p else None for p in parents],
        "extra_json": [json.dumps({"agreement": 0.9, "n_sites": 40, "score_nreg16": s - 1})
                       for s in scores],
    })  # fmt: skip


def _store(code_p8: str = "def f():\n    return 1\n", neg_score: float = 0.5) -> FakeStore:
    """Returns a store with the L1 test cells of ``multimark`` and ``multimark_m24``.

    Args:
        code_p8: Code of the first marked sample of ``multimark_m24``.
        neg_score: Score of the first ``neg_human`` sample of ``multimark_m24``.
    """
    st = FakeStore()
    for method in ("multimark", "multimark_m24"):
        code = code_p8 if method == "multimark_m24" else "def f():\n    return 1\n"
        st.tables[str(watermarked_ref(method, MODEL, H, "L1", "python", "test").path)] = (
            pd.DataFrame(
                {
                    "sample_id": [f"{method}-a", f"{method}-b"],
                    "parent_id": ["a", "b"],
                    "code": [code, "x = 1\n"],
                    "embed_status": ["OK", "PARTIAL"],
                    "expected_message": ["0" * 24, "1" * 24],
                }
            )  # fmt: skip
        )
        st.tables[
            str(detection_ref(method, MODEL, H, "positives", "L1", "python", "test").path)
        ] = _det(method, ["a", "b"], ["a", "b"], [6.0, 2.0])
        score = neg_score if method == "multimark_m24" else 0.5
        st.tables[
            str(detection_ref(method, MODEL, H, "neg_human", "L1", "python", "test").path)
        ] = _det(method, ["h1", "h2"], [None, None], [score, 1.0])
    st.models[str(threshold_ref("multimark", MODEL, "python", H, FINAL_LEVELS).path)] = (
        ThresholdSet.model_construct(threshold=3.0)
    )
    return st


def _check(st: FakeStore) -> tuple[list[str], bool]:
    """Runs the m = 24 check on the store; returns the report lines and the outcome.

    Args:
        st: Fake store.
    """
    return check24.run(st, [MODEL], ["L1"], "python", "test", {"B_names": H})


def test_check_m24_identical() -> None:
    """Checks that identical cells give IDENTICAL and the same detections."""
    lines, ok = _check(_store())
    assert ok, "\n".join(lines)
    text = "\n".join(lines)
    assert text.count("IDENTICAL") >= 5 and "detected 1/2 (P6), 1/2 (P8)" in text


@pytest.mark.parametrize(
    ("store", "where"),
    [
        (lambda: _store(code_p8="def f():\n    return 2\n"), "first difference: a field code"),
        (lambda: _store(neg_score=0.5000001), "first difference: h1 field score"),
    ],
)
def test_check_m24_detects_differences(store: Any, where: str) -> None:
    """Checks that one byte of code or one score is reported as the first difference.

    Args:
        store: Function that builds the store with one difference.
        where: Expected first difference.
    """
    lines, ok = _check(store())
    assert not ok and where in "\n".join(lines)
    assert lines[-1].startswith("## result: NOT identical")


def test_check_m24_missing_cell() -> None:
    """Checks that a missing cell gives a negative outcome."""
    st = _store()
    del st.tables[str(detection_ref("multimark_m24", MODEL, H, "neg_human", "L1", "python",
                                    "test").path)]  # fmt: skip
    lines, ok = _check(st)
    assert not ok and any("MISSING" in x for x in lines)




def _photo(stages: dict[str, Any]) -> dict[str, Any]:
    """Returns a plan snapshot with one ``default`` override set.

    Args:
        stages: Planned cells or error, by stage.
    """
    return {"methods": ["acw", "multimark"], "sets": {"default": {"overrides": [],
                                                                  "stages": stages}}}  # fmt: skip


def test_plan_snapshot_compare() -> None:
    """Checks the comparison of two plan snapshots: equal, a different cell, a different error."""
    base = {"detect": ["method=acw__config_hash=aaa", "method=acw__config_hash=bbb"],
            "tune": "ERROR ConfigError: x"}  # fmt: skip
    lines, ok = snap.compare(_photo(base), _photo(dict(base)))
    assert ok and "IDENTICAL" in lines[0]
    changed = {**base, "detect": ["method=acw__config_hash=aaa", "method=acw__config_hash=ccc"]}
    lines, ok = snap.compare(_photo(base), _photo(changed))
    assert not ok and "DIFFERENT in ['detect']" in lines[0]
    lines, ok = snap.compare(_photo(base), _photo({**base, "tune": "ERROR ConfigError: y"}))
    assert not ok


def test_plan_snapshot_methods_exclude_p8() -> None:
    """Checks that the snapshot covers the existing methods without P8 and the override sets."""
    from bench.domain.enums import P8_METHODS

    methods = snap.existing_methods()
    assert "multimark" in methods and "mcss" in methods and not set(methods) & P8_METHODS
    assert set(snap.override_sets()) >= {"default", "posthoc_dev", "posthoc_test"}




def test_p8_freeze_arguments() -> None:
    """Checks the order of the P8 methods and the refusal of a method that is not of P8."""
    assert tuple(f"multimark_m{m}" for m in (4, 8, 12, 16, 20, 24)) == freeze.ORDER
    with pytest.raises(SystemExit):
        freeze.main(["multimark"])  # P6 is frozen with freeze_method.py, not here
