"""``scripts/check_attacks.py`` and ``scripts/check_m12.py`` for the post-hoc methods (P6).

The tests cover the points chosen per level and the multi-bit methods; for the five other methods
nothing changes. They also cover ``scripts/set_aside_t3_1_posthoc.py`` (T3.1 of the post-hoc
methods, redone after the fix of 26 November 2026).

Attributes:
    MODEL: Generator model of the frozen cells.
    attacks: Module ``scripts/check_attacks.py``, loaded from its file.
    m12: Module ``scripts/check_m12.py``, loaded from its file.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.hpo.freeze import FreezeRecord, FrozenCell
from bench.store.artifact_store import ArtifactStore
from tests.unit.test_inventory_scripts import _load

MODEL = "qwen25_coder_7b"

attacks = _load("check_attacks")
m12 = _load("check_m12")


def test_chosen_points_by_level() -> None:
    """Checks the attack points checked per method and level (all of them for the five methods)."""
    from bench.chains import POSTHOC_POINTS

    t14 = POSTHOC_POINTS["L2"]["T1.4"]
    for method in ("sweet", "acw", "stone", "promptmark", "mcgmark"):  # the five: all the points
        assert attacks.chosen_point(method, "L1", "T1.4", "anything")
    assert attacks.chosen_point("mcss", "L1", "T1.4", "anything")  # L1: complete suite
    assert attacks.chosen_point("multimark", "L2", "T1.4", t14[0])
    assert not attacks.chosen_point("multimark", "L2", "T1.4", "not-a-chosen-point")
    assert attacks.chosen_point("multimark", "L2", "T2.5", "any-point")  # all the points
    assert attacks.chosen_point("mcss", "L3", "T1.4", POSTHOC_POINTS["L3"]["T1.4"][0])
    assert not attacks.chosen_point("mcss", "L3", "T1.4", t14[1])
    assert attacks.chosen_point("mcss", "L3", "T2.4k", "any-point")


def test_m12_multibit_methods() -> None:
    """Checks the multi-bit and post-hoc methods known to the two scripts."""
    assert set(m12.MULTIBIT) == {"mcgmark", "mcss", "multimark"}
    assert m12.POSTHOC == ("mcss", "multimark") == attacks.POSTHOC


def test_set_aside_t3_1_posthoc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks the set-aside of the T3.1 artifacts of the two ``multimark`` configurations.

    The default is a dry run; ``--apply`` renames the files with the suffix, and the script stops if
    a destination exists (nothing is overwritten).

    Args:
        tmp_path: Temporary directory of the test.
        monkeypatch: Pytest fixture used to fake the freeze record, the configuration and
            ``sys.argv``.
    """
    aside = _load("set_aside_t3_1_posthoc")
    record = FreezeRecord(
        method="multimark", frozen_at=datetime(2026, 11, 24, tzinfo=UTC), levels=["L1", "L2"],
        grid_sha256=None, candidate_hashes=[],
        cells=[FrozenCell(model_id=MODEL, language="python", label=label, config_hash=h)
               for label, h in (("prudent", "e52b040770df"), ("high_capacity", "3fed1f1c1e24"))],
    )  # fmt: skip
    monkeypatch.setattr(aside, "load_freeze", lambda store, method: record)
    store = ArtifactStore(tmp_path)
    refs = aside.t3_1_refs(store, "multimark")
    assert len(refs) == 12 and len({r.path for _, r in refs}) == 12
    kinds = [r.path.parts[0] for _, r in refs[:6]]
    assert kinds[0] == "attacked" and kinds[1] == "execution"
    assert sum("k2" in str(r.path) for _, r in refs[:6]) == 1  # detection with k2
    assert all("0b0f5086dab1" in str(r.path) for _, r in refs)
    first = refs[0][1]
    for path in (store.path_of(first), store.manifest_of(first)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")
    fake_cfg = SimpleNamespace(paths=SimpleNamespace(artifacts=tmp_path))
    monkeypatch.setattr(aside, "load_experiment", lambda overrides: fake_cfg)
    monkeypatch.setattr(sys, "argv", ["set_aside", "--methods", "multimark"])
    assert aside.main() == 0 and store.path_of(first).is_file()  # default: it only prints
    monkeypatch.setattr(sys, "argv", ["set_aside", "--methods", "multimark", "--apply"])
    assert aside.main() == 0 and not store.path_of(first).exists()
    moved = store.path_of(first).with_name(store.path_of(first).name + aside.SUFFIX)
    assert moved.read_text(encoding="utf-8") == "x"
    manifest = store.manifest_of(first)
    assert manifest.with_name(manifest.name + aside.SUFFIX).is_file()
    store.path_of(first).write_text("y", encoding="utf-8")  # again: the destination exists
    assert aside.main() == 1 and store.path_of(first).read_text(encoding="utf-8") == "y"
    assert moved.read_text(encoding="utf-8") == "x"


def test_set_aside_t3_1_detect_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks ``--stage detect`` (v2): only the detection outputs are set aside.

    They are the k1 and k2 detections, the metrics of T3.1 and of the re-marking and the work
    folders of the detection (k1 and k2), renamed with ``.v2_stale_detect``; attack and execution
    stay, and the script stops if a destination exists.

    Args:
        tmp_path: Temporary directory of the test.
        monkeypatch: Pytest fixture used to fake the freeze record, the configuration and
            ``sys.argv``.
    """
    aside = _load("set_aside_t3_1_posthoc")
    record = FreezeRecord(
        method="mcss", frozen_at=datetime(2026, 11, 24, tzinfo=UTC), levels=["L1", "L2"],
        grid_sha256=None, candidate_hashes=[],
        cells=[FrozenCell(model_id=MODEL, language="python", label="main", config_hash="h1")],
    )  # fmt: skip
    monkeypatch.setattr(aside, "load_freeze", lambda store, method: record)
    store = ArtifactStore(tmp_path)
    every = aside.t3_1_refs(store, "mcss")
    refs = aside.t3_1_refs(store, "mcss", "detect")
    assert [r.path for _, r in refs] == [r.path for _, r in every[2:]] and len(refs) == 4
    assert [r.path.parts[0] for _, r in refs[:2]] == ["detection", "detection"]
    dirs = [d for _, d in aside.detect_run_dirs(store, "mcss")]
    cell = Path("attacked", "T3.1", "0b0f5086dab1", "L1_python_test")
    assert dirs == [tmp_path / "_runs/detect/mcss" / MODEL / "h1" / cell,
                    tmp_path / "_runs/detect/mcss" / MODEL / "h1" / "k2" / cell]  # fmt: skip
    for _, ref in every:  # all the artifacts of v2 and the two work folders
        for path in (store.path_of(ref), store.manifest_of(ref)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("v2", encoding="utf-8")
    for d in dirs:
        d.mkdir(parents=True)
        (d / "results.jsonl").write_text("old", encoding="utf-8")
    fake_cfg = SimpleNamespace(paths=SimpleNamespace(artifacts=tmp_path))
    monkeypatch.setattr(aside, "load_experiment", lambda overrides: fake_cfg)
    args = ["set_aside", "--methods", "mcss", "--stage", "detect"]
    monkeypatch.setattr(sys, "argv", args)
    assert aside.main() == 0 and all(d.is_dir() for d in dirs)  # default: it only prints
    monkeypatch.setattr(sys, "argv", [*args, "--apply"])
    assert aside.main() == 0
    suffix = ".v2_stale_detect"
    for _, ref in every[:2]:  # attack and execution stay
        assert store.path_of(ref).is_file() and store.manifest_of(ref).is_file()
    for _, ref in refs:
        data = store.path_of(ref)
        assert not data.exists() and data.with_name(data.name + suffix).is_file()
    for d in dirs:
        assert not d.exists()
        assert (d.with_name(d.name + suffix) / "results.jsonl").read_text("utf-8") == "old"
    dirs[1].mkdir(parents=True)  # again: the destination exists, nothing is moved
    assert aside.main() == 1 and dirs[1].is_dir()


def test_level_allowed_for_p7a() -> None:
    """Checks the levels allowed per method and attack (P7.a).

    ``--level L2`` is allowed for ACW, STONE and MCGMark only with T1.6 and T2.5; L1 for all; the
    post-hoc methods as before; SWEET and PromptMark only L1.
    """
    for method in ("sweet", "acw", "stone", "promptmark", "mcgmark", "mcss", "multimark"):
        assert attacks.level_allowed(method, "L1", ["T1.1", "T2.5"])
    for method in ("acw", "stone", "mcgmark"):
        assert attacks.level_allowed(method, "L2", ["T1.6", "T2.5"])
        assert not attacks.level_allowed(method, "L2", ["T1.6", "T1.4"])
        assert not attacks.level_allowed(method, "L3", ["T1.6"])
    for method in ("sweet", "promptmark"):
        assert not attacks.level_allowed(method, "L2", ["T1.6"])
    assert attacks.level_allowed("multimark", "L3", ["T2.4k"])
