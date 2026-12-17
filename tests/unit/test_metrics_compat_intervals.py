"""Bootstrap intervals in the backward compatibility check (``scripts/check_metrics_compat.py``).

On the fake chain of the fixtures the bootstrap intervals are degenerate (few problems, equal
values: ``0–0``, ``1–1``): they do not depend on the seed, and a wrong seed would go unnoticed. Here
the intervals are made **seed-dependent** with a shift ``(seed mod 997 + 1) · 1e-6`` on the bounds
(bootstrap per problem, ``ratio_interval``, ``auroc_interval``), both when the chain writes the
parquet files and when the script recomputes them. The computation of the intervals of the benchmark
does not change: the shift exists only in this test.

- With the cell of the manifest (right behaviour) every row matches within 1e-9, bounds included.
- With the cell rebuilt from the path (``config_hash`` of the path instead of ``None``: the first
  attempt on the cluster of 16 November 2026) the point values match and the bounds do not, exactly
  the symptom observed.
- A missing manifest is an error of the cell, not a comparison.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

import bench.pipeline.stages.metrics as metrics_mod
from bench.methods.base import MethodAdapter
from bench.metrics.uncertainty import ClusterBootstrap
from tests.compat_metrics import compute
from tests.unit.test_inventory_scripts import _load


def _shift(seed: int) -> float:
    """Returns the shift of the bounds for this seed.

    Args:
        seed: Integer that drives the resampling.
    """
    return ((seed % 997) + 1) * 1e-6


def _tag(interval: tuple[float, float], seed: int) -> tuple[float, float]:
    """Returns the interval with both bounds shifted by ``_shift(seed)``.

    Args:
        interval: Lower and upper bound.
        seed: Integer that drives the resampling.
    """
    low, high = interval
    return (low + _shift(seed), high + _shift(seed))


class TaggedBootstrap(ClusterBootstrap):
    """``ClusterBootstrap`` with the bounds shifted as a function of the seed."""

    def interval(self, *args: Any, **kwargs: Any) -> tuple[float, float]:
        """Returns the interval of ``ClusterBootstrap``, shifted.

        Args:
            *args: Positional arguments of ``ClusterBootstrap.interval``.
            **kwargs: Keyword arguments of ``ClusterBootstrap.interval``.
        """
        return _tag(super().interval(*args, **kwargs), self.seed)

    def mean_interval(self, *args: Any, **kwargs: Any) -> tuple[float, float]:
        """Returns the mean interval of ``ClusterBootstrap``, shifted.

        Args:
            *args: Positional arguments of ``ClusterBootstrap.mean_interval``.
            **kwargs: Keyword arguments of ``ClusterBootstrap.mean_interval``.
        """
        return _tag(super().mean_interval(*args, **kwargs), self.seed)


def _seed_dependent(mp: pytest.MonkeyPatch) -> None:
    """Makes every bootstrap interval of the metrics stage depend on the seed.

    Args:
        mp: Pytest monkeypatch used to replace the interval functions.
    """
    ratio, auroc = metrics_mod.ratio_interval, metrics_mod.auroc_interval

    def ratio_tagged(table: pd.DataFrame, column: str, seed: int, *a: Any, **k: Any) -> Any:
        """Returns the interval of ``ratio_interval``, shifted.

        Args:
            table: Rows of the cell, one per sample.
            column: Name of the 0/1 or fractional values averaged.
            seed: Integer that drives the resampling.
            *a: Other positional arguments.
            **k: Other keyword arguments.
        """
        return _tag(ratio(table, column, seed, *a, **k), seed)

    def auroc_tagged(pos: Any, neg: Any, seed: int, *a: Any, **k: Any) -> Any:
        """Returns the interval of ``auroc_interval``, shifted.

        Args:
            pos: Scores of the positives.
            neg: Scores of the negatives.
            seed: Integer that drives the resampling.
            *a: Other positional arguments.
            **k: Other keyword arguments.
        """
        return _tag(auroc(pos, neg, seed, *a, **k), seed)

    mp.setattr(metrics_mod, "ClusterBootstrap", TaggedBootstrap)
    mp.setattr(metrics_mod, "ratio_interval", ratio_tagged)
    mp.setattr(metrics_mod, "auroc_interval", auroc_tagged)


@pytest.fixture(scope="module")
def chain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Returns the fake chain written with seed-dependent intervals.

    Args:
        tmp_path_factory: Pytest fixture that makes temporary directories.
    """
    root = tmp_path_factory.mktemp("compat_seeds") / "wmb"
    with pytest.MonkeyPatch.context() as mp:
        _seed_dependent(mp)
        compute(root)
    return root


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch, chain: Path) -> ModuleType:
    """Returns the script, with seed-dependent intervals, the chain as root, fake commit and token.

    Args:
        monkeypatch: Pytest fixture used to set intervals, environment and commit of the methods.
        chain: Root of the fake chain written with seed-dependent intervals.
    """
    _seed_dependent(monkeypatch)
    monkeypatch.setenv("WMB_LOCAL_ROOT", str(chain))
    monkeypatch.setenv("SOURCERY_TOKEN", "fake-token-for-tests")
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: "b" * 40)
    return _load("check_metrics_compat")


def _bootstrap_rows(root: Path) -> int:
    """Returns the number of metric rows with a bootstrap interval.

    Args:
        root: Folder of the fake chain, with ``artifacts/`` inside.
    """
    n = 0
    for path in (root / "artifacts").glob("metrics*/**/*.parquet"):
        t = pd.read_parquet(path)
        n += int(t["ci_method"].astype(str).str.contains("bootstrap").sum())
    return n


def test_manifest_cell_reproduces_the_intervals(script: ModuleType, chain: Path) -> None:
    """Checks that with the cell of the manifest every row, bounds included, matches.

    Args:
        script: Module ``scripts/check_metrics_compat.py`` with seed-dependent intervals.
        chain: Root of the fake chain written with seed-dependent intervals.
    """
    assert _bootstrap_rows(chain) > 0
    report = chain.parent / "compat_manifest.txt"
    assert script.main(["--report", str(report), "paths=local"]) == 0
    text = report.read_text(encoding="utf-8")
    assert "outcome: PASS" in text and "[DIFF]" not in text and "[ERROR]" not in text
    assert "cells from the parquet manifests" in text


def test_default_cells_were_written_without_config_hash(script: ModuleType, chain: Path) -> None:
    """Checks the case that made the first check fail: hash in the path, ``None`` in the cell.

    Args:
        script: Module ``scripts/check_metrics_compat.py`` with seed-dependent intervals.
        chain: Root of the fake chain written with seed-dependent intervals.
    """
    art = chain / "artifacts"
    plain = sorted(p for p in (art / "metrics").rglob("*.parquet") if "attacked" not in p.parts)
    assert plain
    for path in plain:
        info = script.parse_path(path.relative_to(art))
        cell = script.manifest_cell(path, info, 1000)
        assert cell.config_hash is None and info["config_hash"]


def test_cell_from_the_path_moves_only_the_intervals(
    script: ModuleType, chain: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that the cell rebuilt from the path changes only the bounds of the intervals.

    Args:
        script: Module ``scripts/check_metrics_compat.py`` with seed-dependent intervals.
        chain: Root of the fake chain written with seed-dependent intervals.
        monkeypatch: Pytest fixture used to replace ``manifest_cell``.
    """
    from bench.pipeline.stage import Cell

    def from_path(path: Path, info: dict[str, Any], n_bootstrap: int) -> Cell:
        """Returns the cell rebuilt from the fields of the path, with its ``config_hash``.

        Args:
            path: Parquet file of the metrics.
            info: Fields parsed from the path.
            n_bootstrap: Bootstrap resamples (not used).
        """
        return Cell(**{k: info[k] for k in (*script.CELL_FIELDS, "config_hash")})

    monkeypatch.setattr(script, "manifest_cell", from_path)
    report = chain.parent / "compat_path.txt"
    assert script.main(["--report", str(report), "paths=local"]) == 1
    text = report.read_text(encoding="utf-8")
    diffs = [line.strip() for line in text.splitlines() if line.startswith("    ")]
    assert diffs, text
    assert all(".ci_low:" in d or ".ci_high:" in d for d in diffs), diffs
    assert "[DIFF] metrics/mcgmark/" in text and "[DIFF] metrics/acw/" in text


def test_missing_manifest_is_an_error(script: ModuleType, chain: Path, tmp_path: Path) -> None:
    """Checks that a missing manifest is an error of the cell.

    Args:
        script: Module ``scripts/check_metrics_compat.py`` with seed-dependent intervals.
        chain: Root of the fake chain written with seed-dependent intervals.
        tmp_path: Temporary directory of the test.
    """
    copy = tmp_path / "wmb"
    shutil.copytree(chain, copy)
    victim = sorted((copy / "artifacts" / "metrics" / "stone").rglob("*.parquet"))[0]
    victim.with_name(victim.name + ".manifest.json").unlink()
    report = tmp_path / "compat_missing.txt"
    argv = ["--methods", "stone", "--report", str(report), "paths=local"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("WMB_LOCAL_ROOT", str(copy))
        assert script.main(argv) == 1
    text = report.read_text(encoding="utf-8")
    assert "[ERROR]" in text and "no usable manifest" in text


def test_test_cells_skip_only_the_freeze_check(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, cfg: Any
) -> None:
    """Checks that on the test split the recomputation skips ``_check_test``; the stage does not.

    The recomputation runs in memory, with no write.

    Args:
        script: Module ``scripts/check_metrics_compat.py`` with seed-dependent intervals.
        monkeypatch: Pytest fixture used to replace ``_check_test`` and ``run`` of the stage.
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    from bench.domain.errors import ConfigError
    from bench.pipeline.stage import Cell
    from bench.pipeline.stages.metrics import MetricsStage

    def strict(self: Any, *args: Any) -> None:
        """Fails as a configuration that is not the frozen one.

        Args:
            *args: Arguments of ``_check_test`` (not used).
        """
        raise ConfigError("config x is not the frozen one (y)")

    def run(self: Any, cell: Any, ctx: Any) -> None:
        """Runs the freeze check, then writes one row.

        Args:
            cell: Cell being recomputed.
            ctx: Context of the run.
        """
        self._check_test(ctx, cell, None, None)
        self._write(ctx, cell, ["row"])

    monkeypatch.setattr(MetricsStage, "_check_test", strict)
    monkeypatch.setattr(MetricsStage, "run", run)
    cell = Cell(method="mcgmark", model_id="m", level="L1", language="python", split="test")
    assert script.recompute(cfg, cell) == ["row"]
    with pytest.raises(ConfigError, match="frozen"):  # the stage stays as it was
        MetricsStage(cfg)._check_test(None, cell, None, None)


def test_only_errors_from_redoes_the_error_cells(script: ModuleType, chain: Path) -> None:
    """Checks that ``--only-errors-from`` redoes only the error cells of a previous summary.

    A cell of the previous summary that no longer exists stays an error, and a file that is not a
    summary is refused.

    Args:
        script: Module ``scripts/check_metrics_compat.py`` with seed-dependent intervals.
        chain: Root of the fake chain written with seed-dependent intervals.
    """
    art = chain / "artifacts"
    cells = sorted(p.relative_to(art).as_posix() for p in (art / "metrics").rglob("*.parquet"))
    previous = chain.parent / "compat_previous.txt"
    previous.write_text(
        "# P2 common changes: ... (scripts/check_metrics_compat.py, ADR-017)\n"
        f"[OK] {cells[1]}: 10 rows identical\n"
        f"[ERROR] {cells[0]}: ConfigError: config x is not the frozen one (y)\n",
        encoding="utf-8",
    )
    report = chain.parent / "compat_only.txt"
    argv = ["--only-errors-from", str(previous), "--report", str(report), "paths=local"]
    assert script.main(argv) == 0
    text = report.read_text(encoding="utf-8")
    assert "cells compared: 1 " in text and f"[OK] {cells[0]}" in text and cells[1] not in text
    assert "test cells recomputed without the freeze check: 0" in text
    # a cell of the old summary that no longer exists stays an error
    previous.write_text(previous.read_text(encoding="utf-8") + "[ERROR] metrics/x/y.parquet: E\n",
                        encoding="utf-8")  # fmt: skip
    report2 = chain.parent / "compat_only2.txt"
    argv2 = ["--only-errors-from", str(previous), "--report", str(report2), "paths=local"]
    assert script.main(argv2) == 1
    assert "[ERROR] metrics/x/y.parquet: not found" in report2.read_text(encoding="utf-8")
    bogus = chain.parent / "bogus.txt"
    bogus.write_text("hello\n", encoding="utf-8")
    argv3 = ["--only-errors-from", str(bogus), "--report", str(chain.parent / "r3.txt")]
    assert script.main(argv3) == 1
