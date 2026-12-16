"""Oracle of ACW (SPEC §21.4; audit ``docs/audit/acw.md``). Cluster, ``defq`` node (CPU only).

Prerequisites (``scripts/oracle_method.sh acw``, with ``SOURCERY_TOKEN`` in the environment):
1. ``make_oracle_inputs.py acw`` → ``inputs.json`` (codes of 5 HumanEval and 5 MBPP+ problems:
   baseline and canonical solutions; keys k1 and k2);
2. ``acw_original.py`` (``acw`` environment) → ``original.json``.

Checks:
- embedding: the shim (in batches) produces the same code as the direct path, with the same
  outcomes;
- detection: same per-rule and joint outcome as the direct path, on the watermarked code, on the
  baseline and on the human code; score = fraction of unchanged rules;
- order and key with all the rules, probe of the Sourcery limits, Sourcery calls per sample.

Attributes:
    METHOD: Method under test.
    FIXTURES: Folder of the oracle files of the method.
"""

from __future__ import annotations

import json
import os
import statistics
from pathlib import Path
from typing import Any

import pytest
from bench.config.builder import load_experiment
from bench.config.schema import ExperimentConfig
from bench.methods.base import DetectInput, Detector, MethodAdapter
from bench.pipeline.stages.watermark import make_adapter

from tests.conftest import REPO_ROOT

pytestmark = [pytest.mark.oracle]

METHOD = "acw"
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "oracle" / METHOD


def _require(path: Path) -> None:
    """Skips the test if a required file is missing, or fails it when data are required.

    The test fails instead of being skipped when ``WMB_REQUIRE_DATA=1``.

    Args:
        path: Required file.
    """
    if path.is_file():
        return
    message = f"{path} not found: run scripts/oracle_method.sh {METHOD}"
    if os.environ.get("WMB_REQUIRE_DATA") == "1":
        pytest.fail(message)
    pytest.skip(message)


@pytest.fixture(scope="module")
def data() -> dict[str, Any]:
    """Loads the inputs and the output of the direct path.

    Returns:
        The two JSON files, under ``inputs`` and ``original``.
    """
    for name in ("inputs", "original"):
        _require(FIXTURES / f"{name}.json")
    return {
        name: json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("inputs", "original")
    }


@pytest.fixture(scope="module")
def cfg() -> ExperimentConfig:
    """Loads the experiment configuration of the cluster for the watermark stage.

    Returns:
        The configuration.
    """
    return load_experiment(["paths=cluster", "stage=watermark"])


@pytest.fixture(scope="module")
def adapter(cfg: ExperimentConfig) -> MethodAdapter:
    """Builds the adapter of the method; skips without the method environment (cluster only).

    Args:
        cfg: Experiment configuration.

    Returns:
        The adapter.
    """
    _require(cfg.envs[METHOD].python)
    return make_adapter(cfg, METHOD)


def test_embedding_matches_the_direct_path(
    data: dict[str, Any], adapter: MethodAdapter, cfg: ExperimentConfig, tmp_path: Path
) -> None:
    """Checks that the shim watermarks the codes as the direct path does.

    A code changed by the direct path must be ``OK`` with the same watermarked code; an unchanged
    one must be ``FAILED``. The rules must be the same. It prints the applicable rules and the
    Sourcery calls per sample.

    Args:
        data: Oracle files.
        adapter: Adapter of the method.
        cfg: Experiment configuration.
        tmp_path: Temporary folder of the test.
    """
    from bench_contracts import WorkerItem

    inputs, original = data["inputs"], data["original"]
    request = adapter.build_request(
        "embed",
        cfg.models_catalog[inputs["model_id"]],
        adapter.default_hparams(),
        "k1",
        {},
        "",
        tmp_path / "embed",
        "cpu",
    )
    assert request.key == inputs["key"] and request.hparams == inputs["native_hparams"]
    items = [
        WorkerItem(
            item_id=e["id"],
            language="python",
            seed=0,
            prompt_messages=None,
            code=e["code"],
            context_prompt=None,
            expected_message=None,
            n=1,
        )
        for e in original["embed"]
    ]
    run = adapter.run_worker(request, items)
    assert run.missing == 0
    by_id = {r.item_id: r for r in run.results}
    print("\nid                          status  applicable rules  sourcery calls/sample")
    for e in original["embed"]:
        result = by_id[e["id"]]
        assert result.extra["rules"] == original["rules"]
        if e["changed"]:
            assert result.status == "OK" and result.code == e["marked"], e["id"]
        else:
            assert result.status == "FAILED", e["id"]
        print(
            f"{e['id']:27s} {result.status:6s}  {result.extra['n_applicable']:16d}  "
            f"{result.extra['sourcery_calls_per_sample']:.2f}"
        )


def test_detection_matches_the_direct_path(
    data: dict[str, Any], adapter: MethodAdapter, cfg: ExperimentConfig, tmp_path: Path
) -> None:
    """Checks that the shim detects as the direct path does.

    Per rule and jointly, on watermarked, baseline and human code; the score must be the
    fraction of unchanged rules. It prints the mean score per kind of code.

    Args:
        data: Oracle files.
        adapter: Adapter of the method.
        cfg: Experiment configuration.
        tmp_path: Temporary folder of the test.
    """
    assert isinstance(adapter, Detector)
    inputs, original = data["inputs"], data["original"]
    detections = original["detections"]
    results = adapter.detect_codes(
        [DetectInput(d["id"], "python", d["code"]) for d in detections],
        adapter.default_hparams(),
        cfg.models_catalog[inputs["model_id"]],
        "k1",
        {},
        tmp_path / "detect",
        "cpu",
    )
    scores: dict[str, list[float]] = {}
    print("\nid                          kind      score  rules changed  joint unchanged")
    for d, result in zip(detections, results, strict=True):
        assert result.item_id == d["id"] and result.status == "OK", (d["id"], result.error)
        assert result.extra["rule_unchanged"] == d["rule_unchanged"], d["id"]
        assert result.native_decision == d["joint_unchanged"], d["id"]
        expected = sum(d["rule_unchanged"].values()) / len(d["rule_unchanged"])
        assert result.score == pytest.approx(expected)
        scores.setdefault(d["kind"], []).append(float(result.score))
        print(
            f"{d['id']:27s} {d['kind']:8s} {result.score:6.3f}  "
            f"{result.extra['n_rules_changed']:13d}  {d['joint_unchanged']}"
        )
    for kind, values in scores.items():
        print(f"mean score {kind}: {statistics.fmean(values):.3f} (n={len(values)})")


def test_order_key_and_sourcery_probe(data: dict[str, Any]) -> None:
    """Prints diagnostics requested by the user: rule order, key and Sourcery limits.

    It checks only that Sourcery returned no error during the probe.

    Args:
        data: Oracle files.
    """
    original = data["original"]
    order = original["order_check"]
    print(f"\nsourcery {original['sourcery_version']}; rules k1 = {original['rules']}")
    print(f"rules k2 = {original['rules_k2']}")
    print(
        f"same set: {order['same_rule_set']}, same order: {order['same_order']}, "
        f"outputs differing between k1 and k2: {order['differing_outputs']}/{order['n']}"
    )
    timings = original["sourcery_timings"]
    print(
        f"sourcery calls in the direct path: {len(timings)}, "
        f"seconds per call: median {statistics.median(timings):.2f}, max {max(timings):.2f}"
    )
    probe = original["probe"]
    seconds = [p["seconds"] for p in probe]
    codes = sorted({p["returncode"] for p in probe})
    print(
        f"probe: {len(probe)} consecutive calls, seconds first/median/last "
        f"{seconds[0]:.2f}/{statistics.median(seconds):.2f}/{seconds[-1]:.2f}, return codes {codes}"
    )
    suspicious = [
        p["output_tail"]
        for p in probe
        if any(w in p["output_tail"].lower() for w in ("limit", "quota", "rate", "exceeded"))
    ]
    print(f"messages mentioning limits: {len(suspicious)}")
    for tail in suspicious[:3]:
        print("  ", tail.replace("\n", " ")[:200])
    assert codes == [0], "sourcery returned errors during the probe"
