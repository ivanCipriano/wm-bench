"""``scripts/human_code_experiment.py`` (P7.b, human code marked with the post-hoc methods).

The tests cover the check of the thresholds on the test split, the selection of the items, the
decision, the paired statistics, the retry of the ``TIMEOUT`` and the writes without overwrite.

Attributes:
    REPO_ROOT: Folder two levels above this file, where ``scripts/`` is.
    QWEN: Identifier of the Qwen generator model.
    DEEPSEEK: Identifier of the DeepSeek generator model.
    hce: Module ``scripts/human_code_experiment.py``, loaded from its file.
"""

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
    """Returns ``scripts/human_code_experiment.py`` loaded from its file."""
    spec = importlib.util.spec_from_file_location(
        "wmb_human_code_experiment", REPO_ROOT / "scripts" / "human_code_experiment.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


hce = _load()


class _FakeAdapter:
    """Fake ``multimark`` adapter: secondary scores, 24 message bits and the hash in the parameters.

    Attributes:
        secondary_scores: Column of every secondary score, by name.
        message_bits: Length of the embedded payload, 24.
    """
    secondary_scores: ClassVar[dict[str, str]] = {
        "nreg16": "score_nreg16",
        "decode": "score_decode",
    }
    message_bits: ClassVar[int] = 24

    def config_hash(self, hp: dict[str, Any]) -> str:
        """Returns the ``hash`` field of the parameters.

        Args:
            hp: Parameters resolved from the grid, with the ``hash`` field.
        """
        return str(hp["hash"])


class _FakeStore:
    """Store with thresholds and manifests in memory (``read_model``, ``read_manifest``).

    Attributes:
        thresholds: Threshold set, by path.
        shas: sha256 of the data in the manifest, by path.
    """

    def __init__(self, thresholds: dict[str, ThresholdSet], shas: dict[str, str]) -> None:
        """Keeps thresholds and hashes.

        Args:
            thresholds: Threshold set, by path.
            shas: sha256 of the data in the manifest, by path.
        """
        self.thresholds = thresholds
        self.shas = shas

    def read_model(self, ref: Any, cls: Any) -> ThresholdSet:
        """Returns the threshold set at the path of the reference.

        Args:
            ref: Reference whose path is the key in ``thresholds``.
            cls: Class of the model (not used).
        """
        return self.thresholds[str(ref.path)]

    def read_manifest(self, ref: Any) -> Any:
        """Returns a manifest with the sha256 of the data at the path of the reference.

        Args:
            ref: Reference whose path is the key in ``shas``.
        """
        return SimpleNamespace(data_sha256=self.shas[str(ref.path)])


def _threshold(model: str, cfg_hash: str, value: float, provisional: bool = False) -> ThresholdSet:
    """Returns the L1+L2 threshold set of a ``multimark`` cell, with secondary thresholds.

    Args:
        model: Identifier of the LLM that wrote the code.
        cfg_hash: ``config_hash`` of the configuration.
        value: Main threshold.
        provisional: Whether the threshold is provisional.
    """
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
    """Fakes the freeze of ``multimark`` (three cells) and returns a store with their thresholds.

    Args:
        monkeypatch: Pytest fixture used to replace freeze record, adapter and grid.
        sha: sha256 of the threshold data in the manifests (``abc`` is the frozen one).
        provisional: Whether the stored thresholds are provisional.
    """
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
    """Checks one view per (configuration, model), with the threshold of that model (L1+L2).

    Args:
        monkeypatch: Pytest fixture used to replace freeze record, adapter, grid and store.
    """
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
    """Checks the stop on a threshold recalibrated after the freeze (other sha256) or provisional.

    Args:
        monkeypatch: Pytest fixture used to replace freeze record, adapter, grid and store.
    """
    with pytest.raises(ConfigError, match="sha256"):
        hce.frozen_views(None, _setup(monkeypatch, sha="recalibrated"), None)
    with pytest.raises(ConfigError, match="provisional"):
        hce.frozen_views(None, _setup(monkeypatch, provisional=True), None)


def test_limit_items_deterministic_and_spread() -> None:
    """Checks that the item limit is deterministic and keeps every dataset."""
    table = pd.DataFrame({"dataset": ["humaneval"] * 140 + ["mbpp"] * 788})
    picked = hce.limit_items(table, 20)
    assert len(picked) == 20 and picked.equals(hce.limit_items(table, 20))
    assert set(picked["dataset"]) == {"humaneval", "mbpp"}
    assert hce.limit_items(table, None) is table and hce.limit_items(table, 5000) is table


class _TableStore:
    """Store that returns the same table of natives for every reference.

    Attributes:
        table: Table of the human-written natives.
    """

    def __init__(self, table: pd.DataFrame) -> None:
        """Keeps the table.

        Args:
            table: Table of the human-written natives.
        """
        self.table = table

    def read_table(self, ref: Any) -> pd.DataFrame:
        """Returns the table of natives.

        Args:
            ref: Reference of the artifact (not used).
        """
        return self.table


def test_l3_only_classeval() -> None:
    """Checks that L3 takes only the ClassEval canonical solutions of the test split.

    ``PIPELINE_metodo.md`` v1.3.18 is the specification of the MultiMark library. CodeSearchNet is
    never used, neither in the natives nor in the comparison with the ``neg_human`` detection of P6.
    """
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
    l2 = hce.human_table(cfg, _TableStore(natives), "L2")  # the other levels: all the natives
    assert len(l2) == 4
    p6 = natives[natives["split"] == "test"]
    assert set(hce.level_subset(p6, "L3")["sample_id"]) == set(items["sample_id"])
    lines = hce.human_sources(cfg, _TableStore(natives), "L3")
    assert "kept dataset ['classeval']: 2 rows" in lines[1]


def test_with_tests_excludes_untested_and_d41() -> None:
    """Checks that items without tests and those excluded by D41 are left out.

    D41 is a row of ``docs/deviations.md``.
    """
    items = pd.DataFrame({"problem_key": ["humaneval/0", "mbpp/2", "mbpp/999", "classeval/X"]})
    problems = {"humaneval/0": 1, "mbpp/2": 1, "classeval/X": 1}
    mask = hce.with_tests(items, problems, {"classeval/X": "D41"})
    assert mask.tolist() == [True, True, False, False]


def test_as_index() -> None:
    """Checks that a missing sample index becomes 0."""
    assert hce.as_index(None) == 0 and hce.as_index(float("nan")) == 0 and hce.as_index(3.0) == 3


def test_write_new_never_overwrites(tmp_path: Path) -> None:
    """Checks that ``write_new`` leaves no temporary file and never overwrites.

    Args:
        tmp_path: Temporary directory of the test.
    """
    path = tmp_path / "L1" / "items.parquet"
    hce.write_new(path, pd.DataFrame({"a": [1]}))
    assert not path.with_name(path.name + ".tmp").exists()
    with pytest.raises(FileExistsError):
        hce.write_new(path, pd.DataFrame({"a": [2]}))
    assert pd.read_parquet(path)["a"].tolist() == [1]


def test_check_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks the output folder: never inside the artifacts, and only under the write root to write.

    Args:
        tmp_path: Temporary directory of the test.
        monkeypatch: Pytest fixture used to set the variable of the write root.
    """
    artifacts, area = tmp_path / "artifacts", tmp_path / "p7b"
    with pytest.raises(ConfigError, match="inside the artifacts"):
        hce.check_out(artifacts / "p7b", artifacts, dry_run=True)
    monkeypatch.delenv(hce.WRITE_ROOT_ENV, raising=False)
    hce.check_out(area, artifacts, dry_run=True)  # dry run: no write
    with pytest.raises(ConfigError, match=hce.WRITE_ROOT_ENV):
        hce.check_out(area, artifacts, dry_run=False)
    monkeypatch.setenv(hce.WRITE_ROOT_ENV, str(tmp_path))
    with pytest.raises(ConfigError, match=hce.WRITE_ROOT_ENV):
        hce.check_out(area, artifacts, dry_run=False)
    monkeypatch.setenv(hce.WRITE_ROOT_ENV, str(area))
    hce.check_out(area, artifacts, dry_run=False)


def test_hits_matches_metrics_decision() -> None:
    """Checks that the decision is that of the metrics, also without ``embed_status`` (P6)."""
    table = pd.DataFrame(
        {
            "score": [3.0, 3.0, 3.0, 1.0, None, 2.0],
            "status": ["OK", "OK", "FAILED", "OK", "OK", "OK"],
            "embed_status": ["OK", "FAILED", "OK", "OK", "OK", "PARTIAL"],
        }
    )
    assert hce.hits(table, 2.0).tolist() == [True, False, False, False, False, True]
    neg = table.drop(columns="embed_status")  # P6 neg_human: no embedding status
    assert hce.hits(neg, 2.0).tolist() == [True, True, False, False, False, True]


def test_paired_delta_per_problem() -> None:
    """Checks the paired difference of the pass rate per problem and its interval."""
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
    """Checks the counts of the pass lines and of the failing originals."""
    rows = pd.DataFrame(
        {
            "problem_key": ["humaneval/0", "humaneval/1", "mbpp/2", "mbpp/3"],
            "dataset": ["humaneval", "humaneval", "mbpp", "mbpp"],
            "orig_pass": [True, True, False, True],
            "wm_pass": [True, False, True, True],
        }
    )
    lines = hce.pass_lines(rows, lambda metric: 7, n_boot=50)
    assert len(lines) == 6  # two rows per dataset + ALL
    assert "orig passing     3" in lines[5] and "broken by marking 1" in lines[5]
    assert "fixed by marking 1" in lines[5]
    orig = pd.DataFrame(
        {"problem_key": ["humaneval/0", "mbpp/2"], "dataset": ["humaneval", "mbpp"],
         "status": ["PASSED", "TIMEOUT"]}
    )  # fmt: skip
    text = "\n".join(hce.originals_lines(orig, lambda metric: 7, n_boot=50))
    assert "originals failing 1 {'TIMEOUT': 1}" in text


def test_capacity_lines_as_metrics() -> None:
    """Checks that the capacity lines count as the metrics do."""
    table = pd.DataFrame(
        {
            "problem_key": ["a", "b", "c", "d"],
            "bits_correct": [24, 24, 10, 24],
            "status": ["OK", "OK", "OK", "FAILED"],  # failed detection = 0 bits
            "score": [5.0, 0.5, 5.0, 5.0],
            "embed_status": ["OK", "PARTIAL", "OK", "OK"],
        }
    )
    text = "\n".join(hce.capacity_lines(table, 24, 2.0, seed=3, n_boot=50))
    assert "2/4  wilson" in text  # message_accuracy
    assert "3/4  wilson" in text  # embedding_success_rate
    assert "1/2  wilson" in text  # message_accuracy_detected: a and c detected, only a right


def test_level_executor_retries_timeouts_once() -> None:
    """Checks that a ``TIMEOUT`` is run again once, alone, and that both statuses are kept."""
    from bench.execution.executors import SampleToRun
    from bench.pipeline.stages.execute import ExecuteStage

    calls: list[list[str]] = []

    class _Exec:
        """Executor whose first run gives ``TIMEOUT`` for ``s2``."""
        def run_problem(self, problem: Any, samples: list[Any]) -> list[ExecutionRecord]:
            """Records the samples run and returns their records.

            Args:
                problem: Problem of the samples (not used).
                samples: Code to execute against the tests of the problem.
            """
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
    assert calls == [["s1", "s2"], ["s2"]]  # the retry: alone, once
    assert str(records["s2"].status) == "PASSED"
    assert str(records["s2"].first_attempt_status) == "TIMEOUT"
    assert str(records["s2"].retry_status) == "PASSED"
    assert records["s1"].retry_status is None
    table = hce.exec_rows(records)
    assert table["sample_id"].tolist() == ["s1", "s2"]


def test_l3_uses_the_cells_image() -> None:
    """Checks that only L3 uses the overrides of the chains (``sandbox_l3`` image, ADR-016)."""
    from bench.chains import _image

    assert hce.level_overrides("L3", "/w") == _image("/w")
    assert any("sandbox_l3" in o for o in hce.level_overrides("L3", "/w"))
    assert hce.level_overrides("L1", "/w") == () == hce.level_overrides("L2", "/w")


def test_check_image_stops_on_other_image(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checks the stop on a sandbox image other than the canonical one.

    Args:
        monkeypatch: Pytest fixture used to fake the image hashes of the canonical runs.
    """
    cfg = SimpleNamespace(execution=SimpleNamespace(sandbox="local", image_sif="x.sif"))
    monkeypatch.setattr(hce, "canonical_image_hashes", lambda store, level: {"local"})
    assert hce.check_image(cfg, None, "L3") == "local"
    monkeypatch.setattr(hce, "canonical_image_hashes", lambda store, level: {"abc"})
    with pytest.raises(ConfigError, match="differs from the canonical"):
        hce.check_image(cfg, None, "L3")


def test_canonical_mismatch_lists_environment_failures() -> None:
    """Checks the list of originals that fail here while equal to a passing canonical solution.

    This happens, for example, with a missing package. A different code, a canonical solution that
    does not always pass or a passing original are not listed.
    """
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
    """Checks the comparison with a previous run: identical, different values, different items."""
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
