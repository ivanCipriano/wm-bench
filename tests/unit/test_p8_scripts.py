"""Script di P8 (ADR-020) su dati finti.

- ``p8_copy_check.py``: confronto della copia con ``git ls-tree -r`` (identica, file diverso, in
  più, mancante; ``__pycache__`` ignorato) e impronta;
- ``p8_check_m24.py``: tabelle identiche → IDENTICAL; un byte del codice, un punteggio di
  ``neg_human`` o una cella mancante → esito negativo;
- ``p8_plan_snapshot.py compare``: foto uguali → 0; una cella o un hash in più/in meno → 1;
- ``p8_freeze.py``: ordine dei metodi e rifiuto dei nomi che non sono di P8.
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


# ---------------------------------------------------------------- p8_copy_check


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def test_copy_check_tree(tmp_path: Path) -> None:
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
    from tests.conftest import REPO_ROOT

    tree = copy_check.read_tree(REPO_ROOT / "patches" / "multimark_p8" / "tree_3ffc8ff.txt")
    assert len(tree) == 86 and "multimark/codec.py" in tree


# ---------------------------------------------------------------- p8_check_m24


class FakeStore:
    """Store in memoria: ``exists``, ``read_table``, ``read_model``."""

    def __init__(self) -> None:
        self.tables: dict[str, pd.DataFrame] = {}
        self.models: dict[str, Any] = {}

    def exists(self, ref: Any) -> bool:
        return str(ref.path) in self.tables or str(ref.path) in self.models

    def read_table(self, ref: Any) -> pd.DataFrame:
        return self.tables[str(ref.path)].copy()

    def read_model(self, ref: Any, cls: Any) -> Any:
        return self.models[str(ref.path)]


MODEL, H = "qwen25_coder_7b", "e52b040770df"


def _det(method: str, ids: list[str], parents: list[str | None], scores: list[float]
         ) -> pd.DataFrame:  # fmt: skip
    return pd.DataFrame({
        "sample_id": [f"{method}-{i}" if p else i for i, p in zip(ids, parents, strict=True)],
        "parent_id": parents, "method": method, "status": "OK", "score": scores,
        "native_decision": True, "decoded_message": "0" * 24, "bits_correct": 24,
        "embed_status": ["OK" if p else None for p in parents],
        "extra_json": [json.dumps({"agreement": 0.9, "n_sites": 40, "score_nreg16": s - 1})
                       for s in scores],
    })  # fmt: skip


def _store(code_p8: str = "def f():\n    return 1\n", neg_score: float = 0.5) -> FakeStore:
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
    return check24.run(st, [MODEL], ["L1"], "python", "test", {"B_names": H})


def test_check_m24_identical() -> None:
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
    lines, ok = _check(store())
    assert not ok and where in "\n".join(lines)
    assert lines[-1].startswith("## result: NOT identical")


def test_check_m24_missing_cell() -> None:
    st = _store()
    del st.tables[str(detection_ref("multimark_m24", MODEL, H, "neg_human", "L1", "python",
                                    "test").path)]  # fmt: skip
    lines, ok = _check(st)
    assert not ok and any("MISSING" in x for x in lines)


# ---------------------------------------------------------------- p8_plan_snapshot


def _photo(stages: dict[str, Any]) -> dict[str, Any]:
    return {"methods": ["acw", "multimark"], "sets": {"default": {"overrides": [],
                                                                  "stages": stages}}}  # fmt: skip


def test_plan_snapshot_compare() -> None:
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
    from bench.domain.enums import P8_METHODS

    methods = snap.existing_methods()
    assert "multimark" in methods and "mcss" in methods and not set(methods) & P8_METHODS
    assert set(snap.override_sets()) >= {"default", "posthoc_dev", "posthoc_test"}


# ---------------------------------------------------------------- p8_freeze


def test_p8_freeze_arguments() -> None:
    assert tuple(f"multimark_m{m}" for m in (4, 8, 12, 16, 20, 24)) == freeze.ORDER
    with pytest.raises(SystemExit):
        freeze.main(["multimark"])  # P6 si congela con freeze_method.py, non qui
