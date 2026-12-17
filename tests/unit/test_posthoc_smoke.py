"""Local smoke test of ``mcss`` and ``multimark`` (``PIPELINE_metodo.md``, P2 step 4).

``PIPELINE_metodo.md`` is the specification of the MultiMark library. Chain of the
``tests/fixtures/tiny`` fixtures with ``paths=local``: ``generate_baseline`` (fake backend with
synthetic code of the library), ``watermark`` (the **real** shim ``bench_shims.<m>`` in a worker
process, with the library of the submodule in the ``PYTHONPATH``), ``execute`` (fake sandbox),
``detect`` (positives, human negatives, LLM negatives), ``calibrate``, ``metrics``.

Checked: I1 (one row per sample), embedding statuses (``OK``, ``PARTIAL``, ``FAILED`` with
``no_sites``), expected message in the marked samples, code of the shim also for ``PARTIAL``,
decoding of the ``OK`` positives, ``bits_correct`` from ``extra`` (ADR-017 §1), 24-bit capacity
metrics (§2), secondary scores and conditional preservation (§4).

Attributes:
    MODEL: Generator model of the chain.
    METHODS: The two post-hoc methods.
    SMALL_GRID: Small grid for the smoke tests of the sweep (the default plus two development
        points, like the grid of the capacity round): ``configs/hpo/multimark.yaml`` has the 12
        points of round 4, without the default, and running them all here would make the test slow
        without checking anything more.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
import pytest

import bench.pipeline.stages.generate_baseline as gb
import bench.pipeline.stages.watermark as wm
from bench.config.schema import DecodingConfig, ExperimentConfig, ModelSpec
from bench.execution import sandbox as sb
from bench.methods.adapters.multimark import PosthocMultibitAdapter
from bench.methods.base import MethodAdapter
from bench.methods.worker_client import MethodSource, WorkerClient
from bench.pipeline.facade import BenchmarkFacade
from bench.pipeline.stages.detect import DetectStage, detection_ref
from bench.pipeline.stages.metrics import metrics_ref
from tests.conftest import REPO_ROOT, rebuild
from tests.datafix import build_tiny_datasets, tiny_config
from tests.unit.test_execute import FakeSandbox
from tests.unit.test_inventory_scripts import LIBRARY, needs_library

MODEL = "qwen25_coder_7b"
METHODS = ("mcss", "multimark")


class SyntheticBackend:
    """Fake baseline: synthetic code of the library (many sites, short or empty in turn).

    Attributes:
        calls: Entry points asked for, in order of the calls.
        decoding: Decoding settings received.
    """

    calls: ClassVar[list[str]] = []

    def __init__(self, model: ModelSpec, decoding: DecodingConfig) -> None:
        """Keeps the decoding settings.

        Args:
            model: Generator model (not used).
            decoding: Sampling parameters of the model.
        """
        self.decoding = decoding

    def generate(self, messages: list[dict[str, str]], n: int, seed: int) -> list[str]:
        """Returns ``n`` fenced programs: long, short or without sites, in turn by seed.

        Args:
            messages: Chat messages; the second one names the entry point.
            n: How many programs to return.
            seed: Seed of the first program.
        """
        sys.path.insert(0, str(LIBRARY))
        try:
            from multimark.synthetic import generate
        finally:
            sys.path.remove(str(LIBRARY))
        match = re.search(r"call `([^`]+)`", messages[1]["content"])
        entry = match.group(1) if match else "main"
        SyntheticBackend.calls.append(entry)
        outs = []
        for i in range(n):
            kind = (seed + i) % 3
            if kind == 0:  # long: N ≥ B = 32
                code = generate(seed + i, n_statements=40, n_functions=2)
            elif kind == 1:  # short: 0 < N < B
                code = generate(seed + i, n_statements=4)
            else:  # no site
                code = f"def {entry}():\n    return {i}\n"  # no parameters: mcss counts them
            outs.append(f"```python\n{code}```")
        return outs

    def info(self) -> dict[str, Any]:
        """Returns fake generation information."""
        return {"generation_config": {"top_k": 0}, "device": "fake"}


def posthoc_client(cfg: ExperimentConfig, timeout_s: float) -> WorkerClient:
    """Returns a real client with the test interpreter as ``posthoc`` environment.

    Args:
        cfg: Configuration (not used).
        timeout_s: Time limit of the worker, in seconds.
    """
    return WorkerClient(
        envs={"posthoc": Path(sys.executable)},
        shims_root=REPO_ROOT / "shims",
        timeout_s=timeout_s,
        extra_pythonpath=[REPO_ROOT / "packages" / "bench-contracts"],
    )


@pytest.fixture
def facade(cfg: ExperimentConfig, monkeypatch: pytest.MonkeyPatch) -> BenchmarkFacade:
    """Returns the smoke chain facade on the ``tiny`` fixtures, with fake backend and sandbox.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        monkeypatch: Pytest fixture used to replace backend, worker, sandbox, commit and source.
    """
    build_tiny_datasets(cfg.paths.datasets)
    tcfg = tiny_config(cfg)
    BenchmarkFacade(tcfg).run_stage("prepare_data")
    tcfg = rebuild(tcfg, methods=list(METHODS), models=[MODEL], languages=["python"],
                   splits=["dev"])  # fmt: skip
    sources = ["canonical", "llm_baseline", "llm_watermarked"]
    tcfg = rebuild(tcfg, execution={**tcfg.execution.model_dump(), "sources": sources})
    SyntheticBackend.calls = []
    FakeSandbox.jobs, FakeSandbox.files = [], []
    FakeSandbox.fail_after, FakeSandbox.broken = None, False
    monkeypatch.setattr(gb, "BACKEND_FACTORY", SyntheticBackend)
    monkeypatch.setattr(wm, "WORKER_FACTORY", posthoc_client)
    monkeypatch.setattr(sb, "make_sandbox", lambda config: FakeSandbox())
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: "c" * 40)
    monkeypatch.setattr(
        PosthocMultibitAdapter, "source", lambda self: MethodSource(LIBRARY, LIBRARY)
    )
    return BenchmarkFacade(tcfg)


SMALL_GRID = """method: multimark
include:
  - {}
  - {names.single_letter: extend_except_loop}
  - {names.bits_per_name: 2}
"""


@pytest.fixture
def small_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Replaces the ``multimark`` grid with ``SMALL_GRID``.

    Args:
        tmp_path: Temporary directory of the test.
        monkeypatch: Pytest fixture used to replace ``grid_path``.
    """
    from bench.hpo import grid

    root = tmp_path / "hpo"
    root.mkdir()
    (root / "multimark.yaml").write_text(SMALL_GRID, encoding="utf-8")
    real = grid.grid_path

    def small(method: str, root_dir: Path | None = None) -> Path:
        """Returns the path of the small grid for ``multimark``, the real one otherwise.

        Args:
            method: Method whose grid is asked for.
            root_dir: Folder of the real grids.
        """
        return root / f"{method}.yaml" if method == "multimark" else real(method, root_dir)

    monkeypatch.setattr(grid, "grid_path", small)


def _check_capacity(
    facade: BenchmarkFacade, method: str, positives: pd.DataFrame, marked: pd.DataFrame
) -> None:
    """Checks ``scripts/report_capacity.py`` (§5.6, command line) on the same chain.

    Args:
        facade: Facade of the smoke chain, already run.
        method: ``mcss`` or ``multimark``.
        positives: Detection of the positives of the method.
        marked: Marked samples of the method.
    """
    from tests.unit.test_inventory_scripts import _load

    script = _load("report_capacity")
    out = facade.cfg.paths.artifacts.parent / f"capacity_{method}"
    report = out / "capacity.txt"
    out.mkdir(parents=True, exist_ok=True)
    argv = ["--method", method, "--models", MODEL, "--out-dir", str(out), "--report",
            str(report), "paths=local"]  # fmt: skip
    assert script.main(argv) == 0
    sites = pd.read_csv(out / f"capacity_by_sites_{method}_{MODEL}_L1_python_dev.csv")
    assert list(sites["band"][:6]) == ["1-7", "8-12", "13-19", "20-31", "32-55", "56+"]
    assert int(sites["n"].sum()) == len(positives)  # every positive in a single row
    big = sites[sites["band"].isin(["32-55", "56+"])]
    n_big = int(big["n"].sum())
    assert n_big == int((marked["embed_status"] == "OK").sum())
    # with N ≥ B all messages right (OK positives decoded)
    assert (big[big["n"] > 0]["message_accuracy"] == 1.0).all()
    assert (out / f"capacity_by_loc_{method}_{MODEL}_L1_python_dev.csv").is_file()
    assert "by n_sites:" in report.read_text(encoding="utf-8")
    assert script.main(argv) == 1  # the summary already exists


@needs_library
def test_watermark_execute_detect_calibrate_metrics(facade: BenchmarkFacade) -> None:
    """Checks the whole chain for both methods: statuses, decoding, extras, metrics and capacity.

    Args:
        facade: Facade on the ``tiny`` fixtures with the fake backend, the real shims and the fake
            sandbox.
    """
    for stage in ("generate_baseline", "watermark", "evalplus_groundtruth", "execute", "detect",
                  "calibrate", "metrics"):  # fmt: skip
        report = facade.run_stage(stage)
        assert report.ran >= 1, stage
    baseline = facade.store.read_table(gb.baseline_ref(MODEL, "L1", "python", "dev"))
    for method in METHODS:
        cfg_hash = DetectStage(facade.cfg).config_hash(method)
        marked = facade.store.read_table(
            wm.watermarked_ref(method, MODEL, cfg_hash, "L1", "python", "dev")
        )
        assert len(marked) == len(baseline)  # I1
        statuses = set(marked["embed_status"])
        assert {"OK", "PARTIAL", "FAILED"} <= statuses, (method, statuses)
        assert marked["expected_message"].str.fullmatch(r"[01]{24}").all()
        parents = dict(zip(baseline["sample_id"], baseline["code"], strict=True))
        for row in marked.to_dict(orient="records"):
            parent_code = parents[row["parent_id"]]
            if row["embed_status"] == "FAILED":
                assert row["code"] == parent_code
            if row["embed_status"] == "OK":
                assert row["n_sites"] >= 32
            if row["embed_status"] == "PARTIAL":
                assert 0 < row["n_sites"] < 32

        def det(subject: str, h: str = cfg_hash, m: str = method) -> pd.DataFrame:
            """Returns the detection table of a subject.

            Args:
                subject: ``positives``, ``neg_human`` or ``neg_llm``.
                h: ``config_hash`` of the cell.
                m: Method of the cell.
            """
            return facade.store.read_table(
                detection_ref(m, MODEL, h, subject, "L1", "python", "dev")
            )

        positives = det("positives")
        assert len(positives) == len(marked)
        ok = positives[positives["embed_status"] == "OK"]
        assert (ok["status"] == "OK").all() and (ok["bits_correct"] == 24).all()
        extras = [json.loads(e) for e in ok["extra_json"]]
        assert all(e["decoded_message_open"] is not None for e in extras)
        assert {"score_nreg16", "best_nreg16", "score_decode", "sites"} <= set(extras[0])
        failed = positives[positives["embed_status"] == "FAILED"]
        assert (failed["status"] == "FAILED").all()  # no site also in detection
        assert len(det("neg_human")) > 0 and len(det("neg_llm")) == len(baseline)

        metrics = facade.store.read_table(
            metrics_ref(method, MODEL, cfg_hash, "L1", "python", "dev")
        )
        values = dict(zip(metrics["name"], metrics["value"], strict=True))
        expected = {"tpr_at_fpr", "fpr_human", "fpr_llm", "auroc", "pass_at_1",
                    "delta_pass_at_1_pp", "conditional_preservation", "message_accuracy",
                    "bit_accuracy", "embedding_success_rate", "tpr_at_fpr_nreg16",
                    "tpr_at_fpr_nreg1024", "tpr_at_fpr_decode", "auroc_nreg16"}  # fmt: skip
        assert expected <= set(values), expected - set(values)
        n_ok = int((positives["bits_correct"] == 24).sum())
        assert values["message_accuracy"] == pytest.approx(n_ok / len(positives))
        assert values["embedding_success_rate"] == pytest.approx(
            (marked["embed_status"] == "OK").mean()
        )

        _check_capacity(facade, method, positives, marked)


@needs_library
@pytest.mark.usefixtures("small_grid")
def test_multimark_sweep_adds_only_the_candidate_metrics(facade: BenchmarkFacade) -> None:
    """Checks that the sweep adds only the metrics of the development points (ADR-017 §5).

    With ``hpo.grid=multimark`` the stages watermark, execute, detect, calibrate and metrics run on
    the development points (execute on their marked code: Pass@1 is there); the default cell is not
    recomputed and its outputs stay identical, byte by byte.

    Args:
        facade: Facade on the ``tiny`` fixtures with the fake backend, the real shims and the fake
            sandbox.
    """
    from bench.hpo.grid import load_grid
    from bench.pipeline.stage import Cell
    from bench.pipeline.stages.execute import execution_ref

    for stage in ("generate_baseline", "watermark", "evalplus_groundtruth", "execute", "detect",
                  "calibrate", "metrics"):  # fmt: skip
        facade.run_stage(stage)
    default_hash = DetectStage(facade.cfg).config_hash("multimark")
    ref = metrics_ref("multimark", MODEL, default_hash, "L1", "python", "dev")
    before = facade.store.path_of(ref).read_bytes()
    manifest = facade.store.manifest_of(ref).read_bytes()
    hpo = {**facade.cfg.hpo.model_dump(mode="json"), "grid": "multimark"}
    sweep = BenchmarkFacade(rebuild(facade.cfg, hpo=hpo, methods=["multimark"]))
    for stage in ("watermark", "execute", "detect", "calibrate"):
        assert sweep.run_stage(stage).ran >= 2, stage
    report = sweep.run_stage("metrics")
    n_dev = len(load_grid("multimark").points) - 1
    assert report.ran == n_dev and report.skipped == 1  # development points; default already there
    assert facade.store.path_of(ref).read_bytes() == before
    assert facade.store.manifest_of(ref).read_bytes() == manifest
    from bench.hpo.grid import sweep_hashes

    candidates = [
        h for h in sweep_hashes(sweep.cfg, "multimark", ("candidate",)) if h != default_hash
    ]
    assert len(candidates) == n_dev
    for h in candidates:
        cell = Cell(source="llm_watermarked", method="multimark", model_id=MODEL, level="L1",
                    language="python", split="dev")  # fmt: skip
        assert facade.store.exists(execution_ref(cell, h))
        table = facade.store.read_table(metrics_ref("multimark", MODEL, h, "L1", "python", "dev"))
        assert {"pass_at_1", "delta_pass_at_1_pp", "tpr_at_fpr"} <= set(table["name"])
    _check_imperceptibility_report(facade, default_hash, candidates)
    _check_round4_report(facade, default_hash, candidates)
    _check_p3_report(facade, default_hash, candidates)


def _check_round4_report(facade: BenchmarkFacade, default_hash: str, candidates: list[str]) -> None:
    """Checks ``scripts/report_round4.py`` on the same chain.

    It reads cells, renamings and sites; without the imperceptibility stages (AUROC missing) no
    point respects the rules.

    Args:
        facade: Facade of the smoke chain, already run.
        default_hash: ``config_hash`` of the default of ``multimark``.
        candidates: ``config_hash`` of the development points of the sweep.
    """
    from tests.unit.test_inventory_scripts import _load

    script = _load("report_round4")
    out = facade.cfg.paths.artifacts.parent / "round4.txt"
    mcss_hash = DetectStage(facade.cfg).config_hash("mcss")
    configs = [f"mcss:{mcss_hash}:mcss_new", f"multimark:{default_hash}:multimark",
               *(f"multimark:{h}:dev{i}" for i, h in enumerate(candidates))]  # fmt: skip
    argv = ["--levels", "L1", "--models", MODEL, "--mcss", "mcss_new", "--multimark",
            str(LIBRARY), "--expect-commit", "", "--report", str(out), "paths=local"]  # fmt: skip
    argv += [a for c in configs for a in ("--config", c)]
    assert script.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    for section in ("## constraints per configuration", "## rule 1", "## rule 2",
                    "## names.suffix_by_type", "## mean sites per sample"):  # fmt: skip
        assert section in text
    rule2 = text.split("## rule 2")[1]
    assert rule2.splitlines()[1].strip() == "none" and "incomplete" in rule2
    sites = text.split("## mean sites per sample")[1]
    for i, h in enumerate(candidates):
        row = next(ln for ln in sites.splitlines() if ln.strip().startswith(f"dev{i} {h}"))
        assert "no embedding results" not in row
    renaming = text.split("## inconsistent renaming per cell")[1].split("##")[0]
    assert f"{MODEL} L1 0.00%" in renaming
    assert script.main(argv) == 1  # the report already exists


def _check_p3_report(facade: BenchmarkFacade, default_hash: str, candidates: list[str]) -> None:
    """Checks ``scripts/report_p3.py`` on the same chain (static proposer).

    The sections of round 4, no neural fallback (field absent) and an embedding time for every
    configuration.

    Args:
        facade: Facade of the smoke chain, already run.
        default_hash: ``config_hash`` of the default of ``multimark``.
        candidates: ``config_hash`` of the development points of the sweep.
    """
    from tests.unit.test_inventory_scripts import _load

    script = _load("report_p3")
    out = facade.cfg.paths.artifacts.parent / "p3.txt"
    mcss_hash = DetectStage(facade.cfg).config_hash("mcss")
    configs = [f"mcss:{mcss_hash}:mcss_new", f"multimark:{default_hash}:multimark",
               *(f"multimark:{h}:dev{i}" for i, h in enumerate(candidates))]  # fmt: skip
    argv = ["--levels", "L1", "--models", MODEL, "--mcss", "mcss_new", "--multimark",
            str(LIBRARY), "--expect-commit", "", "--report", str(out), "paths=local"]  # fmt: skip
    argv += [a for c in configs for a in ("--config", c)]
    assert script.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    for section in ("## constraints per configuration", "## rule 1", "## rule 2",
                    "## mean sites per sample", "## neural proposer fallback",
                    "## embedding time per sample"):  # fmt: skip
        assert section in text
    neural = text.split("## neural proposer fallback")[1].split("##")[0]
    assert "dev0" not in neural
    times = text.split("## embedding time per sample")[1]
    for i, h in enumerate(candidates):
        row = next(ln for ln in times.splitlines() if ln.strip().startswith(f"dev{i} {h}"))
        assert "no embedding results" not in row and row.split()[-4:] == ["-"] * 4
    assert script.main(argv) == 1  # the report already exists


def _check_imperceptibility_report(
    facade: BenchmarkFacade, default_hash: str, candidates: list[str]
) -> None:
    """Checks ``scripts/report_imperceptibility_dev.py`` on the sweep samples (ADR-017 §7).

    The code edits are there for every configuration; the imperceptibility stages did not run, so
    AUROC and paired measures are ``-``.

    Args:
        facade: Facade of the smoke chain, already run.
        default_hash: ``config_hash`` of the default of ``multimark``.
        candidates: ``config_hash`` of the development points of the sweep.
    """
    from tests.unit.test_inventory_scripts import _load

    script = _load("report_imperceptibility_dev")
    out = facade.cfg.paths.artifacts.parent / "imperceptibility_dev.txt"
    configs = [f"multimark:{default_hash}:multimark",
               *(f"multimark:{h}:dev{i}" for i, h in enumerate(candidates))]  # fmt: skip
    argv = ["--levels", "L1", "--models", MODEL, "--report", str(out), "paths=local"]
    argv += [a for c in configs for a in ("--config", c)]
    assert script.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    edits = text[text.index("### code edits") : text.index("## constraint")]
    assert "no marked samples" not in edits
    for i, h in enumerate(candidates):
        assert f"dev{i} {h}" in edits
    assert "(SECONDARY)" in text and "constraint of v1.3.3" in text
    assert script.main(argv) == 1  # the report already exists


@needs_library
@pytest.mark.usefixtures("small_grid")
def test_multimark_attacked_sweep_keeps_the_default_cells(facade: BenchmarkFacade) -> None:
    """Checks that the attacked sweep keeps the attacked cells of the default (ADR-017 §6).

    With ``hpo.grid=multimark`` and an attack, the stages attack, execute, detect and metrics run on
    the marked code of the two development points; the attacked cells of the default are not
    recomputed and their outputs stay identical, byte by byte. Then
    ``scripts/report_attacks_dev.py`` on the same chain.

    Args:
        facade: Facade on the ``tiny`` fixtures with the fake backend, the real shims and the fake
            sandbox.
    """
    from bench.attacks.base import grid_attacks
    from bench.hpo.grid import load_grid, sweep_hashes
    from tests.unit.test_inventory_scripts import _load

    for stage in ("generate_baseline", "watermark", "evalplus_groundtruth", "execute", "detect",
                  "calibrate", "metrics"):  # fmt: skip
        facade.run_stage(stage)
    sources = [*facade.cfg.execution.sources, "attacked"]
    execution = {**facade.cfg.execution.model_dump(), "sources": sources}
    attacked = BenchmarkFacade(rebuild(facade.cfg, attacks=["T1.5"], execution=execution))
    for stage in ("attack", "execute", "detect", "metrics"):
        assert attacked.run_stage(stage).ran >= 3, stage
    default_hash = DetectStage(facade.cfg).config_hash("multimark")
    points = sorted(grid_attacks("T1.5", language="python"))
    refs = [
        metrics_ref("multimark", MODEL, default_hash, "L1", "python", "dev", ("L1",), ("T1.5", h))
        for h in points
    ]
    before = [(facade.store.path_of(r).read_bytes(), facade.store.manifest_of(r).read_bytes())
              for r in refs]  # fmt: skip
    hpo = {**facade.cfg.hpo.model_dump(mode="json"), "grid": "multimark"}
    clean = BenchmarkFacade(rebuild(facade.cfg, hpo=hpo, methods=["multimark"]))
    for stage in ("watermark", "execute", "detect", "calibrate", "metrics"):  # second run
        assert clean.run_stage(stage).ran >= 2, stage
    sweep = BenchmarkFacade(rebuild(attacked.cfg, hpo=hpo, methods=["multimark"]))
    n_dev = len(load_grid("multimark").points) - 1
    for stage in ("attack", "execute", "detect"):
        assert sweep.run_stage(stage).ran == 3 * n_dev, stage  # development points × 3 of T1.5
    report = sweep.run_stage("metrics")
    assert report.ran == 3 * n_dev and report.skipped == 3  # the default was already there
    assert [(facade.store.path_of(r).read_bytes(), facade.store.manifest_of(r).read_bytes())
            for r in refs] == before  # fmt: skip
    candidates = [h for h in sweep_hashes(sweep.cfg, "multimark", ("candidate",))
                  if h != default_hash]  # fmt: skip
    assert len(candidates) == n_dev
    for h in candidates:
        for p in points:
            table = facade.store.read_table(
                metrics_ref("multimark", MODEL, h, "L1", "python", "dev", ("L1",), ("T1.5", p))
            )
            assert {"tpr_at_fpr", "bit_accuracy", "pass_at_1"} <= set(table["name"])

    script = _load("report_attacks_dev")
    out = facade.cfg.paths.artifacts.parent / "attacks_dev.txt"
    configs = [f"multimark:{default_hash}:base", *(f"multimark:{h}:dev" for h in candidates)]
    argv = ["--levels", "L1", "--models", MODEL, "--report", str(out), "paths=local"]
    argv += [a for c in configs for a in ("--config", c)]
    assert script.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    assert "### T1.5 k=1" in text and "tpr_2" in text and "wa_nreg16" in text
    first_chosen, other = (
        text.index("### T1.4 name_kind=random ratio=0.5"),
        text.index("## other points of the full grids"),
    )
    assert first_chosen < other < text.index("### T1.4 name_kind=random ratio=0.25")
    assert "### T1.4 TPR by r" in text
    t15 = text[text.index("### T1.5 k=1") : text.index("### T2.1")]
    assert f"base {default_hash}" in t15 and "all" in t15
    assert "no detection" not in t15 and "no metrics" not in t15
    assert script.main(argv) == 1  # the report already exists
    _check_round3_report(facade, default_hash, candidates)


def _check_round3_report(facade: BenchmarkFacade, default_hash: str, candidates: list[str]) -> None:
    """Checks the capacity round report (v1.3.3): criterion on S and curve in K on the smoke chain.

    Of the points of S only T1.5 k=5 is here, the others are missing and the criterion is
    incomplete.

    Args:
        facade: Facade of the smoke chain, already run.
        default_hash: ``config_hash`` of the default of ``multimark``.
        candidates: ``config_hash`` of the development points of the sweep.
    """
    from tests.unit.test_inventory_scripts import _load

    script3 = _load("report_round3")
    out3 = facade.cfg.paths.artifacts.parent / "round3.txt"
    configs3 = [f"multimark:{default_hash}:base",
                *(f"multimark:{h}:dev{i}" for i, h in enumerate(candidates))]  # fmt: skip
    argv3 = ["--levels", "L1", "--models", MODEL, "--curve", "base", "dev0",
             "--report", str(out3), "paths=local"]  # fmt: skip
    argv3 += [a for c in configs3 for a in ("--config", c)]
    assert script3.main(argv3) == 0
    text3 = out3.read_text(encoding="utf-8")
    t15 = text3[text3.index("### T1.5 k=5") : text3.index("### T2.1 b=all")]
    assert f"base {default_hash}" in t15 and "tpr_cal" in t15 and "no detection" not in t15
    assert "no detection of the attacked samples" in text3[: text3.index("### T1.5 k=5")]
    crit = text3[text3.index("## selection criterion") : text3.index("## attribution curve")]
    assert "max ΔPass@1 pp" in crit and "FPR_2 L1" in crit and "incomplete" in crit
    assert "renames/sample" in crit and f"renames {MODEL} L1 " in crit
    assert "(n=0)" not in crit  # results.jsonl of the embedding read for every configuration
    curve = text3[text3.index("### attribution vs K") :]
    attacked = curve[
        curve.index("### attribution vs K (§5.11), T1.4 name_kind=natural ratio=1.0") :
    ]
    assert "no detection" in attacked  # T1.4 is not in the smoke chain
    assert f"base {default_hash}" in curve and f"dev0 {candidates[0]}" in curve
    assert f"dev1 {candidates[1]}" not in curve and "dec16" in curve
    assert script3.main(argv3) == 1  # the report already exists


@needs_library
@pytest.mark.usefixtures("small_grid")
def test_t16_adds_cells_without_touching_the_others(facade: BenchmarkFacade) -> None:
    """Checks that T1.6 adds cells and leaves the T1.5 cells identical (ADR-018).

    On the smoke chain the attacked cells of T1.5 already computed stay identical, byte by byte,
    after attack, execute, detect and metrics of T1.6 (default and sweep of the development points);
    then ``scripts/report_snake_dev.py``.

    Args:
        facade: Facade on the ``tiny`` fixtures with the fake backend, the real shims and the fake
            sandbox.
    """
    from bench.attacks.base import grid_attacks
    from bench.hpo.grid import load_grid, sweep_hashes
    from tests.unit.test_inventory_scripts import _load

    for stage in ("generate_baseline", "watermark", "evalplus_groundtruth", "execute", "detect",
                  "calibrate", "metrics"):  # fmt: skip
        facade.run_stage(stage)
    sources = [*facade.cfg.execution.sources, "attacked"]
    execution = {**facade.cfg.execution.model_dump(), "sources": sources}
    t15 = BenchmarkFacade(rebuild(facade.cfg, attacks=["T1.5"], execution=execution))
    for stage in ("attack", "execute", "detect", "metrics"):
        t15.run_stage(stage)
    default_hash = DetectStage(facade.cfg).config_hash("multimark")
    refs = [
        metrics_ref("multimark", MODEL, default_hash, "L1", "python", "dev", ("L1",), ("T1.5", h))
        for h in sorted(grid_attacks("T1.5", language="python"))
    ]
    before = [(facade.store.path_of(r).read_bytes(), facade.store.manifest_of(r).read_bytes())
              for r in refs]  # fmt: skip
    hpo = {**facade.cfg.hpo.model_dump(mode="json"), "grid": "multimark"}
    clean = BenchmarkFacade(rebuild(facade.cfg, hpo=hpo, methods=["multimark"]))
    for stage in ("watermark", "execute", "detect", "calibrate", "metrics"):
        clean.run_stage(stage)
    t16 = BenchmarkFacade(rebuild(facade.cfg, attacks=["T1.6"], execution=execution))
    sweep = BenchmarkFacade(rebuild(t16.cfg, hpo=hpo, methods=["multimark"]))
    n_dev = len(load_grid("multimark").points) - 1
    for stage in ("attack", "execute", "detect", "metrics"):
        assert t16.run_stage(stage).ran == 2 * len(METHODS), stage  # 2 points × 2 methods
        assert sweep.run_stage(stage).ran == 2 * n_dev, stage
    assert [(facade.store.path_of(r).read_bytes(), facade.store.manifest_of(r).read_bytes())
            for r in refs] == before  # fmt: skip
    for stage in ("attack", "execute", "detect", "metrics"):  # rerun: nothing to redo
        assert t15.run_stage(stage).ran == 0, stage

    candidates = [h for h in sweep_hashes(sweep.cfg, "multimark", ("candidate",))
                  if h != default_hash]  # fmt: skip
    mcss_hash = DetectStage(facade.cfg).config_hash("mcss")
    script = _load("report_snake_dev")
    out = facade.cfg.paths.artifacts.parent / "snake_dev.txt"
    configs = [f"mcss:{mcss_hash}:mcss", f"multimark:{default_hash}:base",
               *(f"multimark:{h}:dev{i}" for i, h in enumerate(candidates))]  # fmt: skip
    argv = ["--levels", "L1", "--models", MODEL, "--report", str(out), "paths=local"]
    argv += [a for c in configs for a in ("--config", c)]
    assert script.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    convert = text[text.index("### T1.6 caps=convert") : text.index("### T1.6 caps=keep")]
    assert f"mcss {mcss_hash}" in convert and f"dev0 {candidates[0]}" in convert
    assert "no detection" not in text and "missing" not in text
    summary = text[text.index("## summary") :]
    assert "T1.6 caps=convert" in summary and "T1.6 caps=keep" in summary
    assert "caps_kept" in summary and "incomplete" not in summary
    assert "Δscore%" in summary and "## expectations of PIPELINE §P3" in summary
    rows = [ln for ln in summary.splitlines() if ln.startswith(f"  mcss {mcss_hash}")]
    assert len(rows) == 4 and all(" - " not in r.split("T1.6", 1)[1][:60] for r in rows[:2])
    assert script.main(argv) == 1  # the report already exists
