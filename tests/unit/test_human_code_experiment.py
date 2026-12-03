"""``scripts/human_code_experiment.py`` (P7.b, codice umano marcato con i post-hoc): controllo sul
test delle soglie, selezione degli item, decisione, statistiche accoppiate, ripetizione dei
``TIMEOUT`` e scritture senza sovrascrittura."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest

from bench.domain.errors import ConfigError
from bench.domain.models import ExecutionRecord, ThresholdSet
from bench.hpo.freeze import FreezeRecord, FrozenCell

REPO_ROOT = Path(__file__).resolve().parents[2]
QWEN = "qwen25_coder_7b"
DEEPSEEK = "deepseek_coder_6p7b"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "wmb_human_code_experiment", REPO_ROOT / "scripts" / "human_code_experiment.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


hce = _load()


# ---------------------------------------------------------------------------- soglie congelate
class _FakeAdapter:
    secondary_scores: ClassVar[dict[str, str]] = {
        "nreg16": "score_nreg16",
        "decode": "score_decode",
    }
    message_bits: ClassVar[int] = 24

    def config_hash(self, hp: dict[str, Any]) -> str:
        return str(hp["hash"])


class _FakeStore:
    """Store con soglie e manifest in memoria (``read_model``, ``read_manifest``)."""

    def __init__(self, thresholds: dict[str, ThresholdSet], shas: dict[str, str]) -> None:
        self.thresholds = thresholds
        self.shas = shas

    def read_model(self, ref: Any, cls: Any) -> ThresholdSet:
        return self.thresholds[str(ref.path)]

    def read_manifest(self, ref: Any) -> Any:
        return SimpleNamespace(data_sha256=self.shas[str(ref.path)])


def _threshold(model: str, cfg_hash: str, value: float, provisional: bool = False) -> ThresholdSet:
    return ThresholdSet(
        method="multimark", model_id=model, language="python", config_hash=cfg_hash,
        target_fpr=0.01, threshold=value, achieved_fpr_dev=0.009, n_negatives=1500,
        underpowered=False, created_at=datetime(2026, 11, 24, tzinfo=UTC), negatives_ref="x",
        provisional=provisional, levels=["L1", "L2"],
        secondary={"nreg16": {"threshold": 3.0, "achieved_fpr_dev": 0.01},
                   "decode": {"threshold": 0.9, "achieved_fpr_dev": 0.01}},
    )  # fmt: skip


def _setup(
    monkeypatch: pytest.MonkeyPatch, *, sha: str = "abc", provisional: bool = False
) -> _FakeStore:
    cells = [
        FrozenCell(model_id=model, language="python", label=label, config_hash=h,
                   threshold=t, threshold_sha256="abc")
        for model, label, h, t in ((QWEN, "prudent", "e52b040770df", 1.2274),
                                   (DEEPSEEK, "prudent", "e52b040770df", 1.3359),
                                   (QWEN, "high_capacity", "3fed1f1c1e24", 1.5423))
    ]  # fmt: skip
    record = FreezeRecord(
        method="multimark", frozen_at=datetime(2026, 11, 24, tzinfo=UTC), levels=["L1", "L2"],
        grid_sha256=None, candidate_hashes=[], cells=cells, library_commit="b2b6c18",
    )  # fmt: skip
    from bench.hpo import grid, posthoc_freeze
    from bench.pipeline.stages import watermark

    monkeypatch.setattr(hce, "METHODS", ("multimark",))
    monkeypatch.setattr(posthoc_freeze, "check_frozen", lambda cfg, method, store: record)
    monkeypatch.setattr(watermark, "make_adapter", lambda cfg, method: _FakeAdapter())
    monkeypatch.setattr(grid, "resolve", lambda cfg, adapter, h: ({"hash": h}, h, None))
    from bench.pipeline.stages.calibrate import threshold_ref

    thresholds, shas = {}, {}
    for c in cells:
        assert c.config_hash and c.threshold is not None
        path = str(
            threshold_ref("multimark", c.model_id, "python", c.config_hash, ("L1", "L2")).path
        )
        thresholds[path] = _threshold(c.model_id, c.config_hash, c.threshold, provisional)
        shas[path] = sha
    return _FakeStore(thresholds, shas)


def test_frozen_views_per_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Una vista per (configurazione, modello), con la soglia di quel modello (L1+L2)."""
    views = hce.frozen_views(None, _setup(monkeypatch), None)
    assert [(v.label, v.model_id, v.threshold) for v in views] == [
        ("prudent", QWEN, 1.2274), ("prudent", DEEPSEEK, 1.3359),
        ("high_capacity", QWEN, 1.5423),
    ]  # fmt: skip
    assert all("L1L2" in v.threshold_path for v in views)
    assert views[0].secondary == {"nreg16": 3.0, "decode": 0.9}
    only = hce.frozen_views(None, _setup(monkeypatch), ["high_capacity"])
    assert [v.cfg_hash for v in only] == ["3fed1f1c1e24"]
    with pytest.raises(ConfigError, match="no frozen configuration"):
        hce.frozen_views(None, _setup(monkeypatch), ["not-a-label"])


def test_frozen_views_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Soglia ricalibrata dopo il congelamento (sha256 diverso) o provvisoria: ci si ferma."""
    with pytest.raises(ConfigError, match="sha256"):
        hce.frozen_views(None, _setup(monkeypatch, sha="recalibrated"), None)
    with pytest.raises(ConfigError, match="provisional"):
        hce.frozen_views(None, _setup(monkeypatch, provisional=True), None)


# ---------------------------------------------------------------------------- item e scritture
def test_limit_items_deterministic_and_spread() -> None:
    table = pd.DataFrame({"dataset": ["humaneval"] * 140 + ["mbpp"] * 788})
    picked = hce.limit_items(table, 20)
    assert len(picked) == 20 and picked.equals(hce.limit_items(table, 20))
    assert set(picked["dataset"]) == {"humaneval", "mbpp"}
    assert hce.limit_items(table, None) is table and hce.limit_items(table, 5000) is table


class _TableStore:
    """Store che restituisce la stessa tabella dei nativi per ogni riferimento."""

    def __init__(self, table: pd.DataFrame) -> None:
        self.table = table

    def read_table(self, ref: Any) -> pd.DataFrame:
        return self.table


def test_l3_only_classeval() -> None:
    """Su L3 entrano solo le canoniche di ClassEval della parte di test (PIPELINE v1.3.18): mai
    CodeSearchNet, né nei nativi né nel confronto con la rilevazione ``neg_human`` di P6."""
    natives = pd.DataFrame(
        {
            "sample_id": ["ce1", "ce2", "csn1", "csn2", "ce_dev"],
            "problem_key": ["classeval/A", "classeval/B", "csn/x", "csn/y", "classeval/C"],
            "dataset": ["classeval", "classeval", "codesearchnet", "codesearchnet", "classeval"],
            "split": ["test", "test", "test", "test", "dev"],
            "sample_index": [None, None, None, None, None],
        }
    )
    cfg = SimpleNamespace(negatives=SimpleNamespace(sources={}))
    items = hce.human_table(cfg, _TableStore(natives), "L3")
    assert items["sample_id"].tolist() == ["ce1", "ce2"]
    assert set(items["dataset"]) == {"classeval"}
    l2 = hce.human_table(cfg, _TableStore(natives), "L2")  # gli altri livelli: tutti i nativi
    assert len(l2) == 4
    p6 = natives[natives["split"] == "test"]
    assert set(hce.level_subset(p6, "L3")["sample_id"]) == set(items["sample_id"])
    lines = hce.human_sources(cfg, _TableStore(natives), "L3")
    assert "kept dataset ['classeval']: 2 rows" in lines[1]


def test_with_tests_excludes_untested_and_d41() -> None:
    items = pd.DataFrame({"problem_key": ["humaneval/0", "mbpp/2", "mbpp/999", "classeval/X"]})
    problems = {"humaneval/0": 1, "mbpp/2": 1, "classeval/X": 1}
    mask = hce.with_tests(items, problems, {"classeval/X": "D41"})
    assert mask.tolist() == [True, True, False, False]


def test_as_index() -> None:
    assert hce.as_index(None) == 0 and hce.as_index(float("nan")) == 0 and hce.as_index(3.0) == 3


def test_write_new_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "L1" / "items.parquet"
    hce.write_new(path, pd.DataFrame({"a": [1]}))
    assert not path.with_name(path.name + ".tmp").exists()
    with pytest.raises(FileExistsError):
        hce.write_new(path, pd.DataFrame({"a": [2]}))
    assert pd.read_parquet(path)["a"].tolist() == [1]


def test_check_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifacts, area = tmp_path / "artifacts", tmp_path / "p7b"
    with pytest.raises(ConfigError, match="inside the artifacts"):
        hce.check_out(artifacts / "p7b", artifacts, dry_run=True)
    monkeypatch.delenv(hce.WRITE_ROOT_ENV, raising=False)
    hce.check_out(area, artifacts, dry_run=True)  # prova a vuoto: nessuna scrittura
    with pytest.raises(ConfigError, match=hce.WRITE_ROOT_ENV):
        hce.check_out(area, artifacts, dry_run=False)
    monkeypatch.setenv(hce.WRITE_ROOT_ENV, str(tmp_path))
    with pytest.raises(ConfigError, match=hce.WRITE_ROOT_ENV):
        hce.check_out(area, artifacts, dry_run=False)
    monkeypatch.setenv(hce.WRITE_ROOT_ENV, str(area))
    hce.check_out(area, artifacts, dry_run=False)


# ------------------------------------------------------------------ decisione e statistiche
def test_hits_matches_metrics_decision() -> None:
    table = pd.DataFrame(
        {
            "score": [3.0, 3.0, 3.0, 1.0, None, 2.0],
            "status": ["OK", "OK", "FAILED", "OK", "OK", "OK"],
            "embed_status": ["OK", "FAILED", "OK", "OK", "OK", "PARTIAL"],
        }
    )
    assert hce.hits(table, 2.0).tolist() == [True, False, False, False, False, True]
    neg = table.drop(columns="embed_status")  # P6 neg_human: nessuno stato d'inserimento
    assert hce.hits(neg, 2.0).tolist() == [True, True, False, False, False, True]


def test_paired_delta_per_problem() -> None:
    rows = pd.DataFrame(
        {
            "problem_key": ["a", "a", "b", "c"],
            "orig_pass": [True, True, True, False],
            "wm_pass": [True, False, True, True],
        }
    )
    delta, low, high = hce.paired_delta(rows, seed=1, n_boot=200)
    assert delta == pytest.approx(np.mean([-0.5, 0.0, 1.0]))
    assert low <= delta <= high
    value, *_, n_prob = hce.pass_rate(rows, "orig_pass", seed=1, n_boot=50)
    assert value == pytest.approx(2 / 3) and n_prob == 3


def test_pass_lines_counts() -> None:
    rows = pd.DataFrame(
        {
            "problem_key": ["humaneval/0", "humaneval/1", "mbpp/2", "mbpp/3"],
            "dataset": ["humaneval", "humaneval", "mbpp", "mbpp"],
            "orig_pass": [True, True, False, True],
            "wm_pass": [True, False, True, True],
        }
    )
    lines = hce.pass_lines(rows, lambda metric: 7, n_boot=50)
    assert len(lines) == 6  # due righe per dataset + ALL
    assert "orig passing     3" in lines[5] and "broken by marking 1" in lines[5]
    assert "fixed by marking 1" in lines[5]
    orig = pd.DataFrame(
        {"problem_key": ["humaneval/0", "mbpp/2"], "dataset": ["humaneval", "mbpp"],
         "status": ["PASSED", "TIMEOUT"]}
    )  # fmt: skip
    text = "\n".join(hce.originals_lines(orig, lambda metric: 7, n_boot=50))
    assert "originals failing 1 {'TIMEOUT': 1}" in text


def test_capacity_lines_as_metrics() -> None:
    table = pd.DataFrame(
        {
            "problem_key": ["a", "b", "c", "d"],
            "bits_correct": [24, 24, 10, 24],
            "status": ["OK", "OK", "OK", "FAILED"],  # rilevazione fallita = 0 bit
            "score": [5.0, 0.5, 5.0, 5.0],
            "embed_status": ["OK", "PARTIAL", "OK", "OK"],
        }
    )
    text = "\n".join(hce.capacity_lines(table, 24, 2.0, seed=3, n_boot=50))
    assert "2/4  wilson" in text  # message_accuracy
    assert "3/4  wilson" in text  # embedding_success_rate
    assert "1/2  wilson" in text  # message_accuracy_detected: rilevati a e c, giusto solo a


# ---------------------------------------------------------------------------- esecuzione
def test_level_executor_retries_timeouts_once() -> None:
    from bench.execution.executors import SampleToRun
    from bench.pipeline.stages.execute import ExecuteStage

    calls: list[list[str]] = []

    class _Exec:
        def run_problem(self, problem: Any, samples: list[Any]) -> list[ExecutionRecord]:
            calls.append([s.sample_id for s in samples])
            first = len(calls) == 1
            return [
                ExecutionRecord(
                    sample_id=s.sample_id,
                    status="TIMEOUT" if first and s.sample_id == "s2" else "PASSED",
                    n_tests=1,
                    n_passed=1,
                    duration_s=0.1,
                    stderr_tail=None,
                    executor="fake",
                    sandbox_image_hash="h",
                )  # fmt: skip
                for s in samples
            ]

    runner = hce.LevelExecutor.__new__(hce.LevelExecutor)
    runner.stage = ExecuteStage(None)
    runner.problems = {"p": SimpleNamespace(dataset="d", problem_key="p")}
    runner.executors = {"d": _Exec()}
    runner.workers = 2
    samples = [SampleToRun("s1", "p", 0, "x"), SampleToRun("s2", "p", 1, "y")]
    records = runner.run(samples)
    assert calls == [["s1", "s2"], ["s2"]]  # la ripetizione: da solo, una volta
    assert str(records["s2"].status) == "PASSED"
    assert str(records["s2"].first_attempt_status) == "TIMEOUT"
    assert str(records["s2"].retry_status) == "PASSED"
    assert records["s1"].retry_status is None
    table = hce.exec_rows(records)
    assert table["sample_id"].tolist() == ["s1", "s2"]


# ---------------------------------------------------------------------- ambiente delle celle
def test_l3_uses_the_cells_image() -> None:
    """Su L3 gli stessi override delle catene (immagine ``sandbox_l3``, ADR-016); L1, L2 nessuno."""
    from bench.chains import _image

    assert hce.level_overrides("L3", "/w") == _image("/w")
    assert any("sandbox_l3" in o for o in hce.level_overrides("L3", "/w"))
    assert hce.level_overrides("L1", "/w") == () == hce.level_overrides("L2", "/w")


def test_check_image_stops_on_other_image(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SimpleNamespace(execution=SimpleNamespace(sandbox="local", image_sif="x.sif"))
    monkeypatch.setattr(hce, "canonical_image_hashes", lambda store, level: {"local"})
    assert hce.check_image(cfg, None, "L3") == "local"
    monkeypatch.setattr(hce, "canonical_image_hashes", lambda store, level: {"abc"})
    with pytest.raises(ConfigError, match="differs from the canonical"):
        hce.check_image(cfg, None, "L3")


def test_canonical_mismatch_lists_environment_failures() -> None:
    """Originale identico alla canonica che passa nello store ma qui no (es. pacchetto mancante):
    nella lista; codice diverso, canonica che non passa sempre o originale che passa: no."""
    items = pd.DataFrame(
        {
            "sample_id": ["s34", "s51", "s58", "s99", "s1"],
            "problem_key": ["ce/34", "ce/51", "ce/58", "ce/99", "ce/1"],
            "code": ["A", "B", "C", "other", "E"],
        }
    )
    orig = pd.DataFrame(
        {
            "sample_id": ["s34", "s51", "s58", "s99", "s1"],
            "status": ["RUNTIME_ERROR", "FAILED", "FAILED", "FAILED", "PASSED"],
            "stderr_tail": ["ModuleNotFoundError: No module named 'docx'", None, None, None, None],
        }
    )
    canonical = pd.DataFrame(
        {
            "problem_key": ["ce/34"] * 3 + ["ce/51"] * 3 + ["ce/58"] * 3 + ["ce/99", "ce/1"],
            "status": ["PASSED"] * 6 + ["PASSED", "FAILED", "PASSED", "PASSED", "PASSED"],
        }
    )
    codes = {"ce/34": "A", "ce/51": "B", "ce/58": "C", "ce/99": "canonical", "ce/1": "E"}
    bad = hce.canonical_mismatch(items, orig, canonical, codes)
    assert bad == [
        ("ce/34", "RUNTIME_ERROR", "ModuleNotFoundError: No module named 'docx'"),
        ("ce/51", "FAILED", ""),
    ]
    assert hce.canonical_mismatch(items, orig.assign(status="PASSED"), canonical, codes) == []


def test_compare_lines_identical_and_different() -> None:
    base = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "embed_status": ["OK", "PARTIAL"],
            "code": ["x", "y"],
            "status": ["OK", "OK"],
            "score": [3.0, 1.0],
        }
    )
    same = hce.compare_lines(base, base.iloc[::-1].copy(), 2.0)
    assert "IDENTICAL" in same[0] and "previous 1/2  now 1/2" in same[1]
    changed = base.assign(score=[3.0, 2.5])
    diff = hce.compare_lines(base, changed, 2.0)
    assert "DIFFERENT" in diff[0] and "'score': 1" in diff[0] and "'detected_main': 1" in diff[0]
    assert "['b']" in diff[2]
    assert "DIFFERENT items" in hce.compare_lines(base, base.iloc[:1], 2.0)[0]
