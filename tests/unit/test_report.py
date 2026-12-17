"""Report of M14 (``bench.report``): collection, tables, LaTeX, ROC and annotations.

Attributes:
    ANNOTATIONS: Annotations of the report (``configs/report/annotations.yaml``).
    CAPACITY_VALUES: Capacity metrics written for every method of the thesis store.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.config.builder import config_dir
from bench.config.schema import ExperimentConfig
from bench.hpo.freeze import FINAL_LEVELS, FreezeRecord, FrozenCell, freeze_ref
from bench.pipeline.facade import BenchmarkFacade
from bench.pipeline.stage import Cell, StageContext
from bench.pipeline.stages.imperceptibility import imperceptibility_ref
from bench.pipeline.stages.metrics import metrics_ref
from bench.report import (
    _elapsed,
    build_report,
    load_annotations,
    main_table,
    roc_points,
    to_latex,
)


def _write(facade: BenchmarkFacade, ref: object, obj: object) -> None:
    """Writes a table or a model to the store with its manifest.

    Args:
        facade: Benchmark facade whose store receives the artifact.
        ref: Where the artifact is written in the store.
        obj: Data frame or model to write.
    """
    ctx = StageContext(facade.cfg, facade.store, facade.provenance, "test", Cell())
    manifest = ctx.make_manifest(ref, n_rows_in=None, n_rows_out=None, n_rows_expected=None)  # type: ignore[arg-type]
    if isinstance(obj, pd.DataFrame):
        facade.store.write_table(ref, obj, manifest)  # type: ignore[arg-type]
    else:
        facade.store.write_model(ref, obj, manifest)  # type: ignore[arg-type]


def test_roc_points() -> None:
    """Checks the ROC points of two positives and two negatives."""
    fpr, tpr = roc_points(np.array([3.0, 2.0]), np.array([1.0, 2.0]))
    assert fpr[0] == tpr[0] == 0.0 and fpr[-1] == tpr[-1] == 1.0
    assert list(zip(fpr[1:-1], tpr[1:-1], strict=True)) == [(0.0, 0.5), (0.5, 1.0), (1.0, 1.0)]


def test_report_from_artifacts(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks the report built from a frozen STONE: long table, main tables, LaTeX, D37 and D40.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    facade = BenchmarkFacade(cfg)
    cell = FrozenCell(model_id="m", language="python", config_hash="h1")
    record = FreezeRecord(method="stone", frozen_at=datetime.now(UTC), levels=list(FINAL_LEVELS),
                          grid_sha256=None, candidate_hashes=[], cells=[cell])  # fmt: skip
    _write(facade, freeze_ref("stone"), record)
    rows = pd.DataFrame({
        "name": ["tpr_at_fpr", "auroc", "pass_at_1", "tpr_at_fpr|codesearchnet"],
        "value": [0.5, 0.9, 0.7, 0.4], "ci_low": [0.4, 0.8, 0.6, None],
        "ci_high": [0.6, 1.0, 0.8, None], "n": [10, 20, 5, 4],
        "ci_method": ["cluster_bootstrap"] * 4,
    })  # fmt: skip
    _write(facade, metrics_ref("stone", "m", "h1", "L3", "python", "test", FINAL_LEVELS), rows)
    imp = pd.DataFrame({
        "name": ["codebleu", "adversarial_logreg_auroc_oof", "adversarial_unixcoder_auroc_oof"],
        "value": [0.8, 0.6, 0.7], "ci_low": [0.7, 0.55, 0.6], "ci_high": [0.9, 0.65, 0.8],
        "n": [5, 50, 50], "ci_method": ["cluster_bootstrap"] * 3,
    })  # fmt: skip
    _write(facade, imperceptibility_ref("stone", "m", "h1", "L1", "python", "test"), imp)
    out = tmp_path / "report"
    written = build_report(facade.store, cfg, out, config_dir() / "report" / "annotations.yaml")
    long = pd.read_csv(out / "tables" / "metrics_long.csv")
    assert len(long) == 7 and set(long["level"]) == {"L1", "L3"}
    assert set(long.loc[long["level"] == "L1", "source"]) == {"imperceptibility"}
    assert "D37" in long.loc[long["level"] == "L1", "deviations"].iloc[0]
    assert "D37" not in str(long.loc[long["level"] == "L3", "deviations"].iloc[0])
    assert not (out / "tables" / "main_L1.csv").read_text(encoding="utf-8").strip()  # only M12
    imp_table = pd.read_csv(out / "tables" / "imperceptibility_L1.csv")
    assert imp_table.loc[0, "codebleu"] == "0.800 [0.700, 0.900]"
    assert "figures/imperceptibility_adversarial_L1" in written
    by_ds = pd.read_csv(out / "tables" / "main_L3_by_dataset.csv")
    assert list(by_ds["dataset"]) == ["codesearchnet"] and by_ds["contamination_risk"].all()
    assert float(by_ds.loc[0, "tpr_at_fpr"]) == 0.4  # without CI
    assert long.loc[long["metric"] == "tpr_at_fpr|codesearchnet", "contamination_risk"].all()
    assert "D40" in long.loc[long["level"] == "L3", "deviations"].iloc[0]  # annotations of L3
    main = pd.read_csv(out / "tables" / "main_L3.csv")
    assert main.loc[0, "tpr_at_fpr"] == "0.500 [0.400, 0.600]"
    tex = (out / "tables" / "main_L3.tex").read_text(encoding="utf-8")
    assert r"\toprule" in tex and r"tpr\_at\_fpr" in tex
    assert "tables/efficiency" in written and (out / "README.md").is_file()
    assert "I6" in (out / "README.md").read_text(encoding="utf-8")


def test_annotations_and_empty_tables() -> None:
    """Checks the scope of the D27, D19 and D37 annotations and the empty tables."""
    notes = load_annotations(config_dir() / "report" / "annotations.yaml")
    d27 = next(a for a in notes if a.deviation == "D27")
    assert d27.applies("promptmark", "L3", None) and not d27.applies("stone", "L3", None)
    d19 = next(a for a in notes if a.deviation == "D19")
    assert d19.applies("sweet", "L1", None, language="javascript")
    assert not d19.applies("sweet", "L1", None, language="python")
    d37 = next(a for a in notes if a.deviation == "D37")
    assert d37.applies("stone", "L1", None, "imperceptibility")
    assert not d37.applies("stone", "L1", None, "metrics")
    assert main_table(pd.DataFrame(columns=["level", "attack", "metric"]), "L1").empty
    assert to_latex(pd.DataFrame(), "x").startswith("%")


def test_elapsed_counts_each_sample_once(tmp_path: Path) -> None:
    """Checks that after a resume the same sample appears again and the last row counts.

    Args:
        tmp_path: Temporary directory of the test.
    """
    path = tmp_path / "results.jsonl"
    lines = [
        '{"item_id": "a", "sample_index": 0, "elapsed_s": 5.0}',
        '{"item_id": "a", "sample_index": 1, "elapsed_s": 1.0}',
        '{"item_id": "a", "sample_index": 0, "elapsed_s": 2.0}',
        "",
        '{"item_id": "b", "sample_index": null, "elapsed_s": 3.0}',
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    assert _elapsed(path) == (6.0, 3)


def _rows(values: dict[str, float]) -> pd.DataFrame:
    """Returns metric rows with a confidence interval of ±0.1 around each value.

    Args:
        values: Value of every metric, by name.
    """
    names = list(values)
    return pd.DataFrame({
        "name": names, "value": [values[n] for n in names],
        "ci_low": [values[n] - 0.1 for n in names], "ci_high": [values[n] + 0.1 for n in names],
        "n": [10] * len(names), "ci_method": ["cluster_bootstrap"] * len(names),
    })  # fmt: skip


def _store_with_posthoc(cfg: ExperimentConfig, with_posthoc: bool) -> BenchmarkFacade:
    """Returns a store with STONE frozen (one configuration) and, if asked, ``multimark``.

    ``multimark`` has two labelled configurations; metrics without attack (L1, L3), with T1.4 (L1),
    T2.4k (L2) and T2.5 (L2).

    Args:
        cfg: Configuration whose store receives the artifacts.
        with_posthoc: Whether ``multimark`` is frozen too.
    """
    from bench.attacks.base import grid_attacks

    facade = BenchmarkFacade(cfg)
    t14 = next(iter(grid_attacks("T1.4")))
    k_points = list(grid_attacks("T2.4k"))[:2]
    t25 = next(iter(grid_attacks("T2.5")))
    configs: list[tuple[str, list[tuple[str | None, str]]]] = [("stone", [(None, "h1")])]
    if with_posthoc:
        configs.append(
            ("multimark", [("prudent", "e52b040770df"), ("high_capacity", "3fed1f1c1e24")])
        )
    for method, cells in configs:
        frozen = [FrozenCell(model_id="m", language="python", config_hash=h, label=label)
                  for label, h in cells]  # fmt: skip
        record = FreezeRecord(method=method, frozen_at=datetime.now(UTC),
                              levels=list(FINAL_LEVELS), grid_sha256=None, candidate_hashes=[],
                              cells=frozen)  # fmt: skip
        _write(facade, freeze_ref(method), record)
        for i, (_, h) in enumerate(cells):
            base = 0.5 + 0.1 * i
            for level in ("L1", "L3"):
                ref = metrics_ref(method, "m", h, level, "python", "test", FINAL_LEVELS)
                _write(facade, ref, _rows({"tpr_at_fpr": base, "auroc": 0.9, "pass_at_1": 0.7,
                                           "tpr_at_fpr|classeval": base}))  # fmt: skip
            attacked = [("T1.4", t14, "L1"), *[("T2.4k", k, "L2") for k in k_points]]
            if method == "multimark":  # T2.5 runs only for the post-hoc methods (P6)
                attacked.append(("T2.5", t25, "L2"))
            for attack_id, ph, level in attacked:
                ref = metrics_ref(method, "m", h, level, "python", "test", FINAL_LEVELS,
                                  (attack_id, ph))  # fmt: skip
                values = {"tpr_at_fpr": base - 0.2, "auroc": 0.8, "changed_fraction": 0.9,
                          "codebleu_distance": 0.3}  # fmt: skip
                _write(facade, ref, _rows(values))
            imp = imperceptibility_ref(method, "m", h, "L1", "python", "test")
            _write(facade, imp, _rows({"codebleu": 0.8, "adversarial_logreg_auroc_oof": 0.6}))
    return facade


def _tables(out: Path) -> dict[str, str]:
    """Returns the text of every table of a report, by file name.

    Args:
        out: Report directory containing ``tables/``.
    """
    return {p.name: p.read_text(encoding="utf-8") for p in sorted((out / "tables").iterdir())}


def _with_artifacts(cfg: ExperimentConfig, root: Path) -> ExperimentConfig:
    """Returns the configuration with the artifacts in another folder.

    Args:
        cfg: Starting configuration.
        root: New folder of the artifacts.
    """
    return cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"artifacts": root})})


def test_default_report_ignores_the_posthoc_methods(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks that without --with-posthoc the report of the five methods is the same, byte by byte.

    This holds also with ``mcss`` and ``multimark`` frozen in the store (P6).

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    annotations = config_dir() / "report" / "annotations.yaml"
    cfg_a, cfg_b = _with_artifacts(cfg, tmp_path / "a"), _with_artifacts(cfg, tmp_path / "b")
    only_five = _store_with_posthoc(cfg_a, with_posthoc=False)
    with_posthoc = _store_with_posthoc(cfg_b, with_posthoc=True)
    out_a, out_b = tmp_path / "ra", tmp_path / "rb"
    written_a = build_report(only_five.store, cfg_a, out_a, annotations)
    written_b = build_report(with_posthoc.store, cfg_b, out_b, annotations)
    assert written_a == written_b
    assert _tables(out_a) == _tables(out_b)
    readme_a = (out_a / "README.md").read_text(encoding="utf-8")
    assert readme_a == (out_b / "README.md").read_text(encoding="utf-8")
    assert "label" not in pd.read_csv(out_a / "tables" / "metrics_long.csv").columns


def test_posthoc_report_keeps_the_five_methods_identical(
    cfg: ExperimentConfig, tmp_path: Path
) -> None:
    """Checks the report with the post-hoc methods: label column, T2.5 and attacks on L2.

    There is one row per configuration; the rows of the five methods are those of the default
    report, without the label column.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    from bench.report import METHODS, POSTHOC_METHODS

    annotations = config_dir() / "report" / "annotations.yaml"
    facade = _store_with_posthoc(cfg, with_posthoc=True)
    out_d, out_p = tmp_path / "default", tmp_path / "posthoc"
    build_report(facade.store, cfg, out_d, annotations)
    written = build_report(facade.store, cfg, out_p, annotations, (*METHODS, *POSTHOC_METHODS))
    assert {"tables/attacks_L2", "tables/attacks_L3"} <= set(written)
    for name in ("metrics_long", "main_L1", "main_L3", "main_L3_by_dataset",
                 "imperceptibility_L1", "attacks_L1"):  # fmt: skip
        default = pd.read_csv(out_d / "tables" / f"{name}.csv", dtype=str, keep_default_na=False)
        posthoc = pd.read_csv(out_p / "tables" / f"{name}.csv", dtype=str, keep_default_na=False)
        assert "label" in posthoc.columns, name
        five = posthoc[posthoc["method"].isin(METHODS)].drop(columns="label")
        assert set(five.columns) == set(default.columns), name
        five = five[list(default.columns)].reset_index(drop=True)
        assert five.equals(default.reset_index(drop=True)), name
    main = pd.read_csv(out_p / "tables" / "main_L1.csv", keep_default_na=False)
    mm = main[main["method"] == "multimark"]
    assert sorted(mm["label"]) == ["high_capacity", "prudent"]
    assert set(mm.loc[mm["label"] == "prudent", "tpr_at_fpr"]) == {"0.500 [0.400, 0.600]"}
    assert set(mm.loc[mm["label"] == "high_capacity", "tpr_at_fpr"]) == {"0.600 [0.500, 0.700]"}
    l2 = pd.read_csv(out_p / "tables" / "attacks_L2.csv", keep_default_na=False)
    assert {"T2.4k", "T2.5"} <= set(l2["attack"])
    assert (out_p / "figures" / "k_curve_L2.png").is_file()
    assert "Metodi post-hoc (P6)" in (out_p / "README.md").read_text(encoding="utf-8")


ANNOTATIONS = config_dir() / "report" / "annotations.yaml"
CAPACITY_VALUES = {"message_accuracy": 0.2, "bit_accuracy": 0.6, "message_accuracy_detected": 0.9}


def _store_for_thesis(cfg: ExperimentConfig, with_p7a_cells: bool) -> BenchmarkFacade:
    """Returns a store with STONE, MCGMark and PromptMark frozen.

    Metrics without attack (L1) and with T1.4 (L1); with ``with_p7a_cells`` also T1.6 (L1) and T2.5
    (L2) for all three (PromptMark is outside P7.a). The capacity rows are there for all, to check
    that the report shows them only for MCGMark.

    Args:
        cfg: Configuration whose store receives the artifacts.
        with_p7a_cells: Whether the T1.6 and T2.5 cells are written too.
    """
    from bench.attacks.base import grid_attacks

    facade = BenchmarkFacade(cfg)
    t14, t16, t25 = (next(iter(grid_attacks(a))) for a in ("T1.4", "T1.6", "T2.5"))
    for method, h in (("stone", "h1"), ("mcgmark", "h2"), ("promptmark", "h3")):
        frozen = [FrozenCell(model_id="m", language="python", config_hash=h)]
        record = FreezeRecord(method=method, frozen_at=datetime.now(UTC),
                              levels=list(FINAL_LEVELS), grid_sha256=None, candidate_hashes=[],
                              cells=frozen)  # fmt: skip
        _write(facade, freeze_ref(method), record)
        ref = metrics_ref(method, "m", h, "L1", "python", "test", FINAL_LEVELS)
        _write(facade, ref, _rows({"tpr_at_fpr": 0.5, "auroc": 0.9, "pass_at_1": 0.7}))
        attacked = [("T1.4", t14, "L1")]
        if with_p7a_cells:
            attacked += [("T1.6", t16, "L1"), ("T2.5", t25, "L2")]
        for attack_id, ph, level in attacked:
            values = {"tpr_at_fpr": 0.3, "auroc": 0.8, "changed_fraction": 0.9,
                      "codebleu_distance": 0.3, **CAPACITY_VALUES}  # fmt: skip
            ref = metrics_ref(method, "m", h, level, "python", "test", FINAL_LEVELS,
                              (attack_id, ph))  # fmt: skip
            _write(facade, ref, _rows(values))
    return facade


def test_p7a_option(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks the P7.a option: the P7.a cells change nothing without it.

    With the option they enter only metrics_long and attacks_P7a (ACW, STONE, MCGMark; L1 and L2),
    the rest is identical.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    cfg_a, cfg_b = _with_artifacts(cfg, tmp_path / "a"), _with_artifacts(cfg, tmp_path / "b")
    without = _store_for_thesis(cfg_a, with_p7a_cells=False)
    with_cells = _store_for_thesis(cfg_b, with_p7a_cells=True)
    out_a, out_b, out_p = tmp_path / "ra", tmp_path / "rb", tmp_path / "rp"
    written_a = build_report(without.store, cfg_a, out_a, ANNOTATIONS)
    written_b = build_report(with_cells.store, cfg_b, out_b, ANNOTATIONS)
    assert written_a == written_b and _tables(out_a) == _tables(out_b)
    written_p = build_report(with_cells.store, cfg_b, out_p, ANNOTATIONS, p7a=True)
    assert set(written_p) == {*written_b, "tables/attacks_P7a"}  # no extra figure
    same = {k: v for k, v in _tables(out_p).items()
            if not k.startswith(("metrics_long", "attacks_P7a"))}  # fmt: skip
    assert same == {k: v for k, v in _tables(out_b).items() if not k.startswith("metrics_long")}
    long = pd.read_csv(out_p / "tables" / "metrics_long.csv")
    p7 = long[long["attack"].isin(["T1.6", "T2.5"])]
    assert set(p7["method"]) == {"stone", "mcgmark"}  # PromptMark outside P7.a
    table = pd.read_csv(out_p / "tables" / "attacks_P7a.csv")
    assert set(zip(table["attack"], table["level"], strict=True)) == {
        ("T1.6", "L1"),
        ("T2.5", "L2"),
    }
    assert set(table["method"]) == {"stone", "mcgmark"}
    assert "message_accuracy" not in table.columns  # capacity only with capacity
    assert "P7.a (ADR-018" in (out_p / "README.md").read_text(encoding="utf-8")


def test_capacity_columns_only_for_mcgmark(cfg: ExperimentConfig, tmp_path: Path) -> None:
    """Checks that the capacity columns are filled only for MCGMark.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        tmp_path: Temporary directory of the test.
    """
    from bench.report import CAPACITY_METRICS

    facade = _store_for_thesis(cfg, with_p7a_cells=True)
    build_report(facade.store, cfg, tmp_path / "default", ANNOTATIONS)
    default = pd.read_csv(tmp_path / "default" / "tables" / "attacks_L1.csv")
    assert not set(CAPACITY_METRICS) & set(default.columns)
    out = tmp_path / "capacity"
    written = build_report(facade.store, cfg, out, ANNOTATIONS, p7a=True, capacity=True)
    for name in ("attacks_L1", "attacks_P7a"):
        table = pd.read_csv(out / "tables" / f"{name}.csv")
        assert list(table.columns[-3:]) == list(CAPACITY_METRICS), name
        mcg = table[table["method"] == "mcgmark"]
        others = table[table["method"] != "mcgmark"]
        assert not mcg.empty and not others.empty, name
        for metric, value in CAPACITY_VALUES.items():
            assert (mcg[metric] == value).all(), (name, metric)
        assert others[list(CAPACITY_METRICS)].isna().all().all(), name
        base = default.columns if name == "attacks_L1" else table.columns[:-3]
        assert list(table.columns[: len(base)]) == list(base), name
    # no MCGMark detection in the store: empty curve tables, no figure
    assert {"tables/capacity_by_sites_mcgmark", "tables/capacity_by_loc_mcgmark"} <= set(written)
    assert not [w for w in written if w.startswith("figures/capacity_")]
    assert "Capacità di MCGMark" in (out / "README.md").read_text(encoding="utf-8")


def test_capacity_figures(tmp_path: Path) -> None:
    """Checks one PDF figure per (method, band, level) with samples in the bands.

    The curve for ``loc_to_generate`` without data is not written.

    Args:
        tmp_path: Temporary directory of the test.
    """
    from bench.metrics.capacity_bands import LOC_BANDS, MCGMARK_SITE_BANDS, band_rows
    from bench.report import capacity_figures
    from tests.unit.test_capacity_bands import _table

    frame = pd.DataFrame([
        {"method": "mcgmark", "model_id": model, "level": "L1", "language": "python",
         "kind": kind, **row}
        for model in ("qwen", "deepseek")
        for kind, column, bands in (("sites", "n_sites", MCGMARK_SITE_BANDS),
                                    ("loc", "loc_to_generate", LOC_BANDS))
        for row in band_rows(_table(), column, bands, 12, 10.0, seed=1)
    ])  # fmt: skip
    out = tmp_path / "figures"
    assert capacity_figures(frame, out) == ["capacity_by_sites_mcgmark_L1"]
    assert (out / "capacity_by_sites_mcgmark_L1.pdf").is_file()
    assert not (out / "capacity_by_loc_mcgmark_L1.pdf").exists()
    assert capacity_figures(pd.DataFrame(), out) == []


def test_p7a_is_not_combined_with_the_posthoc_methods(cfg: ExperimentConfig) -> None:
    """Checks that P7.a and the post-hoc methods cannot be collected together.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    from bench.report import METHODS, POSTHOC_METHODS, collect

    facade = BenchmarkFacade(cfg)
    with pytest.raises(ValueError, match="p7a"):
        collect(facade.store, (), (*METHODS, *POSTHOC_METHODS), p7a=True)


def test_report_script_never_overwrites_an_out_folder(tmp_path: Path) -> None:
    """Checks that the script refuses an existing --out folder before reading anything.

    The guard is in the script, before reading the configuration or the store; the default without
    --out stays as it was.

    Args:
        tmp_path: Temporary directory of the test.
    """
    from tests.unit.test_inventory_scripts import _load

    script = _load("report")
    existing = tmp_path / "report"
    existing.mkdir()
    with pytest.raises(SystemExit) as exc:
        script.main(["--out", str(existing), "--with-p7a", "--with-capacity"])
    assert exc.value.code == 2
    assert list(existing.iterdir()) == []
    with pytest.raises(SystemExit) as exc:
        script.main(["--out", str(tmp_path / "new"), "--with-p7a", "--with-posthoc"])
    assert exc.value.code == 2
    assert not (tmp_path / "new").exists()


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_error_bars_with_a_single_bar_raise_no_warning(tmp_path: Path) -> None:
    """Checks that a single imperceptibility cell (one bar per classifier) gives no warning.

    With the 2x1 matrix of before, matplotlib gave the NumPy DeprecationWarning on the conversion to
    scalar.

    Args:
        tmp_path: Temporary directory of the test.
    """
    from bench.report import _yerr, imperceptibility_figure

    assert _yerr([0.6, 0.5], [0.5, float("nan")], [0.8, 0.7]) == [
        pytest.approx([0.1, 0.0]),
        pytest.approx([0.2, 0.2]),
    ]
    long = pd.DataFrame({
        "source": ["imperceptibility"] * 2, "method": ["stone"] * 2, "model_id": ["m"] * 2,
        "level": ["L1"] * 2, "language": ["python"] * 2, "attack": [None] * 2,
        "metric": ["adversarial_logreg_auroc_oof", "adversarial_unixcoder_auroc_oof"],
        "value": [0.6, 0.7], "ci_low": [0.5, 0.6], "ci_high": [0.7, 0.8],
    })  # fmt: skip
    assert imperceptibility_figure(long, tmp_path) == ["imperceptibility_adversarial_L1"]
    assert (tmp_path / "imperceptibility_adversarial_L1.pdf").is_file()


def test_r6_marks_only_t1_2_javascript_of_sweet() -> None:
    """Checks that R6 marks only the T1.2 JavaScript metric rows of SWEET.

    R6 (``docs/results_notes.md``): T1.2 on JavaScript is a null attack; the annotation marks only
    those metric rows, without changing values.
    """
    r6 = next(a for a in load_annotations(ANNOTATIONS) if a.deviation == "R6")
    assert r6.applies("sweet", "L1", "T1.2", "metrics", "javascript")
    assert not r6.applies("sweet", "L1", "T1.2", "metrics", "python")
    assert not r6.applies("sweet", "L1", "T1.1", "metrics", "javascript")
    assert not r6.applies("sweet", "L1", None, "metrics", "javascript")
    assert not r6.applies("stone", "L1", "T1.2", "metrics", "javascript")
    assert not r6.applies("sweet", "L1", "T1.2", "imperceptibility", "javascript")
    assert "attacco nullo" in r6.note


def _capture_figures(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Replaces ``save_figure`` and keeps the figures by name (without writing files).

    Args:
        monkeypatch: Pytest fixture used to replace ``save_figure``.
    """
    import bench.report

    figures: dict[str, object] = {}
    monkeypatch.setattr(bench.report, "save_figure",
                        lambda fig, out, name: figures.__setitem__(name, fig))  # fmt: skip
    return figures


def test_line_figures_one_panel_per_method(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Checks k_curve and tpr_vs_intensity: one panel per method, a single legend.

    Colour per model, line style or marker per language, a single legend outside the panels (before:
    20 series in one panel).

    Args:
        monkeypatch: Pytest fixture used to replace ``save_figure``.
        tmp_path: Temporary directory of the test.
    """
    from bench.report import line_figures

    rows = []
    for method in ("acw", "stone", "sweet"):
        for model in ("qwen", "deepseek"):
            for lang in ("python", "java"):
                for k in (1, 2, 3):
                    base = {"source": "metrics", "method": method, "model_id": model,
                            "language": lang, "level": "L2", "attack": "T2.4k",
                            "params": f'{{"k": {k}}}', "metric": "tpr_at_fpr"}  # fmt: skip
                    rows.append({**base, "value": 0.1 * k})
                base = {
                    "source": "metrics",
                    "method": method,
                    "model_id": model,
                    "language": lang,
                    "level": "L1",
                    "attack": "T1.4",
                    "params": "{}",
                }
                rows += [{**base, "metric": "tpr_at_fpr", "value": 0.5},
                         {**base, "metric": "codebleu_distance", "value": 0.2}]  # fmt: skip
    figures = _capture_figures(monkeypatch)
    assert sorted(line_figures(pd.DataFrame(rows), tmp_path)) == [
        "k_curve_L2",
        "tpr_vs_intensity_T1.4",
    ]
    for name, fig in figures.items():
        axes = fig.axes  # type: ignore[attr-defined]
        assert [ax.get_title() for ax in axes] == ["acw", "stone", "sweet"], name
        assert len(fig.legends) == 1 and not any(ax.get_legend() for ax in axes), name  # type: ignore[attr-defined]
        labels = [t.get_text() for t in fig.legends[0].get_texts()]  # type: ignore[attr-defined]
        assert labels == ["deepseek", "qwen", "java", "python"], name
    k_lines = figures["k_curve_L2"].axes[0].get_lines()  # type: ignore[attr-defined]
    assert len(k_lines) == 4  # 2 models x 2 languages in the ACW panel
    assert len({ln.get_color() for ln in k_lines}) == 2
    assert len({ln.get_linestyle() for ln in k_lines}) == 2


def test_capacity_figures_write_n_above_each_point(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Checks that the capacity figures write the number of samples above each point.

    Args:
        monkeypatch: Pytest fixture used to replace ``save_figure``.
        tmp_path: Temporary directory of the test.
    """
    from bench.metrics.capacity_bands import MCGMARK_SITE_BANDS, band_rows
    from bench.report import capacity_figures
    from tests.unit.test_capacity_bands import _table

    frame = pd.DataFrame([
        {"method": "mcgmark", "model_id": model, "level": "L1", "language": "python",
         "kind": "sites", **row}
        for model in ("qwen", "deepseek")
        for row in band_rows(_table(), "n_sites", MCGMARK_SITE_BANDS, 12, 10.0, seed=1)
    ])  # fmt: skip
    figures = _capture_figures(monkeypatch)
    assert capacity_figures(frame, tmp_path) == ["capacity_by_sites_mcgmark_L1"]
    fig = figures["capacity_by_sites_mcgmark_L1"]
    for ax in fig.axes:  # type: ignore[attr-defined]
        texts = sorted(t.get_text() for t in ax.texts)
        assert texts == sorted(["n=2", "n=3", "n=1", "n=1"] * 2)  # 4 bands x 2 models
