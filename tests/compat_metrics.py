"""Reference metrics for the backward compatibility of the common changes of P2 (ADR-017).

``PIPELINE_metodo.md`` (the specification of the MultiMark library), §5.1–§5.4: the changes to
``detect.py`` and ``metrics.py`` must not change the metrics of the existing methods. This module
runs the fake chain of the tests (``tests/unit/test_detection_chain.py``: ``echo`` shim, fake
sandbox, ``tiny`` fixture) for:

- MCGMark (multi-bit, twin baseline): ``detect → calibrate → metrics`` without attack;
- MCGMark under T1.5 (three points of the grid): ``attack → execute → detect → metrics``;
- STONE (main score from ``extra``, D16, a row of ``docs/deviations.md``): ``watermark → … →
  metrics``;
- ACW (``CodeEmbedder``, ``conditional_preservation``): ``watermark → … → metrics``.

and collects all the rows of the ``metrics/`` parquet files (name, value, interval, ``n``).

``python -m tests.compat_metrics`` writes ``tests/fixtures/compat/metrics_before_p2.json`` with the
code from **before** the common changes (commit given in the file); the test
``tests/unit/test_metrics_compat.py`` repeats the computation with the current code and compares row
by row with tolerance 1e-9. An existing file is not overwritten.

Attributes:
    GOLDEN: Reference file with the metrics from before the common changes.
    MODEL: Generator model of the chains.
    METRIC_FIELDS: Fields of every metric row that are compared.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "compat" / "metrics_before_p2.json"
MODEL = "qwen25_coder_7b"
METRIC_FIELDS = ("value", "ci_low", "ci_high", "n", "ci_method")


def _rows(store_root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Returns ``relative path → metric name → fields`` for every parquet file of ``metrics*/``.

    Args:
        store_root: Directory with the ``metrics*/`` subfolders.
    """
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for path in sorted(store_root.glob("metrics*/**/*.parquet")):
        table = pd.read_parquet(path)
        rel = path.relative_to(store_root).as_posix()
        out[rel] = {}
        for rec in table.to_dict(orient="records"):
            fields: dict[str, Any] = {}
            for f in METRIC_FIELDS:
                v = rec[f]
                if f in ("value", "ci_low", "ci_high"):
                    v = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
                elif f == "n":
                    v = None if v is None or pd.isna(v) else int(v)
                fields[f] = v
            out[rel][str(rec["name"])] = fields
    return out


def compute(root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Runs the four chains under ``root`` and returns the rows of the metrics.

    Args:
        root: Data folder of the chains (``WMB_LOCAL_ROOT``).
    """
    import bench.pipeline.stages.generate_baseline as gb
    import bench.pipeline.stages.watermark as wm
    from bench.config.builder import load_experiment
    from bench.execution import sandbox as sb
    from bench.methods.base import MethodAdapter
    from bench.pipeline.facade import BenchmarkFacade
    from tests.conftest import rebuild
    from tests.datafix import build_tiny_datasets, tiny_config
    from tests.unit.test_execute import FakeSandbox
    from tests.unit.test_generate_baseline import FakeBackend
    from tests.unit.test_watermark import echo_client

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("WMB_LOCAL_ROOT", str(root))
        mp.setenv("SOURCERY_TOKEN", "fake-token-for-tests")
        cfg = load_experiment(["paths=local", "stage=selftest"])
        build_tiny_datasets(cfg.paths.datasets)
        tcfg = tiny_config(cfg)
        BenchmarkFacade(tcfg).run_stage("prepare_data")
        FakeBackend.calls, FakeBackend.fail_after = [], None
        FakeSandbox.jobs, FakeSandbox.files = [], []
        FakeSandbox.fail_after, FakeSandbox.broken = None, False
        mp.setattr(gb, "BACKEND_FACTORY", FakeBackend)
        mp.setattr(wm, "WORKER_FACTORY", echo_client)
        mp.setattr(sb, "make_sandbox", lambda config: FakeSandbox())
        mp.setattr(MethodAdapter, "source_commit", lambda self: "b" * 40)

        def config(method: str, sources: list[str], attacks: list[str]) -> Any:
            """Returns the ``tiny`` configuration of one method, with sources and attacks.

            Args:
                method: ``mcgmark``, ``stone`` or ``acw``.
                sources: Code kinds that ``execute`` runs.
                attacks: Attack identifiers, empty for clean cells.
            """
            c = rebuild(tcfg, methods=[method], models=[MODEL], languages=["python"],
                        splits=["dev"], attacks=attacks)  # fmt: skip
            return rebuild(c, execution={**c.execution.model_dump(), "sources": sources})

        # MCGMark without attack
        mcg = config("mcgmark", ["canonical", "llm_baseline", "llm_watermarked", "baseline_twin"],
                     [])  # fmt: skip
        facade = BenchmarkFacade(mcg)
        for stage in (
            "generate_baseline",
            "watermark",
            "generate_baseline_twin",
            "evalplus_groundtruth",
            "execute",
            "detect",
            "calibrate",
            "metrics",
        ):
            facade.run_stage(stage)  # fmt: skip
        # MCGMark under T1.5 (same frozen threshold as the cell without attack)
        attacked = BenchmarkFacade(config("mcgmark", ["attacked"], ["T1.5"]))
        for stage in ("attack", "execute", "detect", "metrics"):
            attacked.run_stage(stage)
        # STONE (main score from ``extra``, D16): a single bit, no capacity
        stone = BenchmarkFacade(config("stone", ["llm_watermarked"], []))
        for stage in ("watermark", "execute", "detect", "calibrate", "metrics"):
            stone.run_stage(stage)
        # ACW (CodeEmbedder): the baseline is already there
        acw = BenchmarkFacade(config("acw", ["llm_watermarked"], []))
        for stage in ("watermark", "execute", "detect", "calibrate", "metrics"):
            acw.run_stage(stage)
        return _rows(Path(mcg.paths.artifacts))


def main() -> int:
    """Writes the reference file with the metrics of the current code.

    Returns:
        0 on success; 1 if the file already exists.
    """
    if GOLDEN.exists():
        print(f"{GOLDEN} exists: refusing to overwrite", file=sys.stderr)
        return 1
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", "src"], capture_output=True, text=True, check=True
    ).stdout.strip()
    with tempfile.TemporaryDirectory() as tmp:
        rows = compute(Path(tmp) / "wmb")
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "description": "metrics of existing methods before the P2 common changes (ADR-017)",
        "wm_bench_commit": commit,
        "src_dirty": bool(dirty),
        "cells": rows,
    }
    GOLDEN.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    n = sum(len(v) for v in rows.values())
    print(f"wrote {GOLDEN}: {len(rows)} cells, {n} metric rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
