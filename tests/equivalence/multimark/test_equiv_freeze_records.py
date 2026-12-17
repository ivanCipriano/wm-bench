"""Equivalence tests for the post-hoc (P6) and P8 branches of the ``freeze`` stage.

They fix, on fake artifacts, everything that ``FreezeStage._run_posthoc`` and
``FreezeStage._run_p8`` write or raise: every field of the record ``freeze/<method>.json`` and its
JSON layout, the manifest (kind, stage, inputs and their order, row counts, keys and values of
``extra``), the log line, and the exact text of the refusal. The clock of the stage is fixed, so
``frozen_at`` is known. Written before the refactoring of these two methods; they must keep passing,
unchanged, after it.

Attributes:
    FIXED: Instant returned by the fixed clock.
    LOGGER: Name of the logger of the freeze stage.
    OTHER_COMMIT: Library commit different from that of the registry (3c47a1f).
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from typing import Any

import pytest

from bench.config.builder import config_dir
from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError
from bench.hpo import posthoc_freeze
from bench.hpo.freeze import (
    FINAL_LEVELS,
    FreezeRecord,
    data_sha256,
    file_sha256,
    freeze_ref,
    load_freeze,
)
from bench.hpo.grid import grid_path
from bench.hpo.posthoc_freeze import aggregated_path, config_files_sha256
from bench.methods.adapters.multimark_p8 import P8_CAMPAIGN_LABELS, P8_CONFIGS
from bench.methods.base import MethodAdapter
from bench.pipeline.facade import BenchmarkFacade
from bench.pipeline.stages import freeze as freeze_stage
from bench.pipeline.stages.calibrate import threshold_ref
from bench.pipeline.stages.watermark import make_adapter
from tests.unit.test_p8_freeze import _campaign, _cfg, _patches_listing, p8lib
from tests.unit.test_posthoc_freeze import LANG, LIB, MODEL, B, D, lib, mm, write_dev

__all__ = ["lib", "mm", "p8lib"]  # fixtures used by name below

FIXED = datetime(2026, 12, 16, 12, 0, 0, tzinfo=UTC)
LOGGER = "bench.pipeline.stages.freeze"
OTHER_COMMIT = "3c47a1fee86f4f37535e45aa6ca09787d56881be"


class _Clock(datetime):
    """``datetime`` whose ``now`` always returns ``FIXED``."""

    @classmethod
    def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
        """Returns the fixed instant.

        Args:
            tz: Time zone (not used).
        """
        return FIXED


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixes the clock of the freeze stage.

    Args:
        monkeypatch: Pytest fixture used to replace ``datetime`` in the freeze stage.
    """
    monkeypatch.setattr(freeze_stage, "datetime", _Clock)


def _record_file(facade: BenchmarkFacade, method: str) -> tuple[str, dict[str, Any]]:
    """Returns the text of the record and its parsed JSON.

    Args:
        facade: Benchmark facade whose store holds the record.
        method: Name whose ``freeze/<method>.json`` is read.
    """
    raw = facade.store.path_of(freeze_ref(method)).read_text(encoding="utf-8")
    return raw, json.loads(raw)


def test_posthoc_record_and_manifest(
    mm: ExperimentConfig, clock: None, caplog: pytest.LogCaptureFixture
) -> None:
    """Checks that the P6 branch writes exactly this record and manifest for ``multimark``.

    Args:
        mm: Configuration of the ``freeze`` stage for ``multimark`` only.
        clock: Fixture that fixes the clock of the freeze stage.
        caplog: Pytest fixture that captures the log lines.
    """
    facade = BenchmarkFacade(mm)
    write_dev(facade, "multimark", [B, D])
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert facade.run_stage("freeze").ran == 1
    store = facade.store
    raw, data = _record_file(facade, "multimark")

    assert list(data) == list(FreezeRecord.model_fields)
    record = FreezeRecord.model_validate(data)
    assert raw == record.model_dump_json(indent=2)
    assert record.method == "multimark"
    assert record.frozen_at == FIXED
    assert record.levels == list(FINAL_LEVELS)
    assert record.grid_sha256 == file_sha256(grid_path("multimark"))
    assert record.candidate_hashes == sorted([B, D])
    assert record.library_commit == LIB
    adapter = make_adapter(mm, "multimark")
    assert record.library_patches_sha256 == posthoc_freeze.patches_sha256(adapter)
    want_files = config_files_sha256("multimark")
    assert list(record.files_sha256.items()) == list(want_files.items())
    want_agg = {
        aggregated_path("multimark", MODEL, h): file_sha256(store.root / aggregated_path(
            "multimark", MODEL, h)) for h in (B, D)
    }  # fmt: skip
    assert list(record.aggregated_sha256.items()) == list(want_agg.items())
    thr = [threshold_ref("multimark", MODEL, LANG, h, FINAL_LEVELS) for h in (B, D)]
    assert [(c.model_id, c.language, c.label, c.config_hash, c.threshold) for c in record.cells] \
        == [(MODEL, LANG, "prudent", B, 3.5), (MODEL, LANG, "high_capacity", D, 3.5)]
    assert [c.threshold_sha256 for c in record.cells] == [data_sha256(store, r) for r in thr]

    manifest = store.read_manifest(freeze_ref("multimark"))
    assert manifest is not None
    assert manifest.kind == freeze_ref("multimark").kind and manifest.stage == "freeze"
    assert manifest.config_hash is None and manifest.status == "complete"
    assert (manifest.n_rows_in, manifest.n_rows_out, manifest.n_rows_expected) == (None, 2, 2)
    assert list(manifest.inputs) == [str(r.path) for r in thr]
    assert list(manifest.inputs.values()) == [data_sha256(store, r) or "" for r in thr]
    assert list(manifest.extra) == ["hardware", "levels", "n_cells", "posthoc", "labels"]
    assert manifest.extra["levels"] == list(FINAL_LEVELS)
    assert manifest.extra["n_cells"] == 2 and manifest.extra["posthoc"] is True
    assert list(manifest.extra["labels"].items()) == [("prudent", B), ("high_capacity", D)]
    path = store.path_of(freeze_ref("multimark"))
    assert manifest.data_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [r.getMessage() for r in caplog.records if r.name == LOGGER] == [
        "multimark frozen (post-hoc registry): 2 cells"
    ]


def test_posthoc_refusal_text(mm: ExperimentConfig, clock: None) -> None:
    """Checks that the P6 branch refuses with exactly this text and writes nothing.

    Args:
        mm: Configuration of the ``freeze`` stage for ``multimark`` only.
        clock: Fixture that fixes the clock of the freeze stage.
    """
    facade = BenchmarkFacade(mm)
    write_dev(facade, "multimark", [B, D], provisional=True)
    with pytest.raises(ConfigError) as exc:
        facade.run_stage("freeze")
    assert str(exc.value) == (
        "multimark cannot be frozen:\n"
        f"  - {MODEL} {LANG} prudent {B}: threshold is provisional (levels ['L1'])\n"
        f"  - {MODEL} {LANG} high_capacity {D}: threshold is provisional (levels ['L1'])"
    )
    assert load_freeze(facade.store, "multimark") is None


@pytest.mark.parametrize("method", ["multimark_m4", "multimark_m24"])
def test_p8_record_and_manifest(
    cfg: ExperimentConfig, p8lib: None, clock: None, caplog: pytest.LogCaptureFixture,
    method: str,
) -> None:  # fmt: skip
    """Checks that the P8 branch writes exactly this record and manifest.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that fakes the library commit, the patch listing and the Sourcery token.
        clock: Fixture that fixes the clock of the freeze stage.
        caplog: Pytest fixture that captures the log lines.
        method: ``multimark_m4`` or ``multimark_m24``.
    """
    config = _cfg(cfg, method)
    facade = BenchmarkFacade(config)
    hashes = _campaign(method)
    write_dev(facade, method, hashes, aggregated=False)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        assert facade.run_stage("freeze").ran == 1
    store = facade.store
    raw, data = _record_file(facade, method)

    assert list(data) == list(FreezeRecord.model_fields)
    record = FreezeRecord.model_validate(data)
    assert raw == record.model_dump_json(indent=2)
    adapter = make_adapter(config, method)
    labels = {label: adapter.config_hash(P8_CONFIGS[label]) for label in P8_CAMPAIGN_LABELS[method]}
    assert list(labels.values()) == hashes
    assert record.method == method and record.frozen_at == FIXED
    assert record.levels == list(FINAL_LEVELS)
    assert record.grid_sha256 == file_sha256(grid_path(method))
    assert record.candidate_hashes == sorted(hashes)
    assert record.library_commit == LIB
    assert record.library_patches_sha256 == _patches_listing()
    base = config_dir()
    attacks = sorted(p.relative_to(base).as_posix() for p in (base / "attack").glob("*.yaml"))
    names = [f"method/{method}.yaml", f"hpo/{method}.yaml", *attacks]
    want_files = [(n, file_sha256(base / n) or "missing") for n in names]
    assert list(record.files_sha256.items()) == want_files
    assert record.aggregated_sha256 == {}
    thr = [threshold_ref(method, MODEL, LANG, h, FINAL_LEVELS) for h in hashes]
    assert [(c.label, c.config_hash, c.threshold) for c in record.cells] == [
        (label, h, 3.5) for label, h in labels.items()
    ]
    assert [c.threshold_sha256 for c in record.cells] == [data_sha256(store, r) for r in thr]

    manifest = store.read_manifest(freeze_ref(method))
    assert manifest is not None
    assert manifest.kind == freeze_ref(method).kind and manifest.stage == "freeze"
    assert manifest.config_hash is None and manifest.status == "complete"
    n = len(hashes)
    assert (manifest.n_rows_in, manifest.n_rows_out, manifest.n_rows_expected) == (None, n, n)
    assert list(manifest.inputs) == [str(r.path) for r in thr]
    assert list(manifest.extra) == ["hardware", "levels", "n_cells", "p8", "labels"]
    assert manifest.extra["levels"] == list(FINAL_LEVELS)
    assert manifest.extra["n_cells"] == n and manifest.extra["p8"] is True
    assert list(manifest.extra["labels"].items()) == list(labels.items())
    path = store.path_of(freeze_ref(method))
    assert manifest.data_sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [r.getMessage() for r in caplog.records if r.name == LOGGER] == [
        f"{method} frozen (P8): {n} cells"
    ]


def test_p8_refusal_text(
    cfg: ExperimentConfig, p8lib: None, clock: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checks that the P8 branch refuses with exactly this text and writes nothing.

    The library commit is part of the configuration hash, so with another commit the four campaign
    hashes change and their final thresholds are reported as missing too.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        p8lib: Fixture that fakes the library commit, the patch listing and the Sourcery token.
        clock: Fixture that fixes the clock of the freeze stage.
        monkeypatch: Pytest fixture used to replace the source commit.
    """
    method = "multimark_m4"
    facade = BenchmarkFacade(_cfg(cfg, method))
    write_dev(facade, method, _campaign(method), aggregated=False)
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: OTHER_COMMIT)
    with pytest.raises(ConfigError) as exc:
        facade.run_stage("freeze")
    folder = f"thresholds/{method}/{MODEL}/{LANG}/L1L2"
    missing = [
        ("B_names", "d558ec6981c8"),
        ("B_nonames", "006ed3546170"),
        ("D_names", "917821e42703"),
        ("D_nonames", "9c8257ceeda4"),
    ]
    assert str(exc.value) == (
        f"{method} cannot be frozen (P8):\n"
        f"  - patched library at {OTHER_COMMIT}, the submodule is at {LIB}"
        + "".join(
            f"\n  - {MODEL} {LANG} {label} {h}: no final threshold {folder}/{h}.json"
            for label, h in missing
        )
    )
    assert load_freeze(facade.store, method) is None
