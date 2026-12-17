"""Final report (milestone M14, SPEC §22): tables, figures and efficiency from the artifacts only.

One command (``scripts/report.py``) regenerates everything in ``<out>/``:

- ``tables/metrics_long.csv``: all the metrics (method, model, level, language, attack, parameters,
  name, value, interval, n, interval method), with the column ``contamination_risk`` (invariant I6)
  and the deviations that apply (``deviations``);
- ``tables/main_<level>.{csv,tex}``: detectability and functional preservation of the cells without
  an attack (LaTeX with ``booktabs``); in L3 Pass@1 only on ClassEval and, for CodeSearchNet and The
  Stack, the tree-sitter validity (I6: no conclusions on functional correctness);
- ``tables/main_L3_by_dataset.{csv,tex}``: L3 detectability per dataset (ClassEval, CodeSearchNet,
  The Stack), with the contamination risk (I6);
- ``tables/imperceptibility_L1.{csv,tex}`` and ``figures/imperceptibility_adversarial_L1``:
  imperceptibility of M12 (CodeBLEU, ΔNLL, ΔPPL, AUROC of the adversarial classifiers);
- ``tables/attacks_L1.{csv,tex}``: TPR and AUROC per attack and parameters, with the intensity
  (``changed_fraction``, ``codebleu_distance``);
- ``figures/roc_<method>_<model>_<level>_<language>.{pdf,png}``: ROC curves (positives against human
  negatives, main score of the method as in the metrics);
- ``figures/tpr_vs_intensity_<attack>.{pdf,png}`` and ``figures/k_curve_<level>.{pdf,png}``;
- ``tables/efficiency.{csv,tex}``: seconds per sample of generation and detection from the workers,
  per GPU type (manifest), with the note on MCGMark (patch 0003, speed-up 3.11× on the oracle); one
  row per sample (the last one: attempts repeated after a resume are not counted twice);
- ``README.md``: index, I6 exclusions and notes on the deviations
  (``configs/report/annotations.yaml``).

**Post-hoc methods** (``mcss``, ``multimark``; phase P6 of ``PIPELINE_metodo.md``, the specification
of the MultiMark library; ADR-019), only with ``methods`` that includes them (``scripts/report.py
--with-posthoc``): several frozen configurations per (model, language), told apart by the column
``label`` (``prudent``, ``high_capacity``; empty for the five methods) in all the tables and
figures; attacks also T1.6 and T2.5; tables ``attacks_L2`` and ``attacks_L3`` (set S, T1.6, T2.4k,
T2.5 on L2; ClassEval on L3). Without the post-hoc methods (default) the tables, figures and files
written are the previous ones, byte for byte.

**Thesis options for the five methods** (28 November 2026; ``scripts/report.py --with-p7a``,
``--with-capacity``), off by default (the previous report, byte for byte):

- ``p7a`` (P7.a, ADR-018 §5): T1.6 and T2.5 of ACW, STONE and MCGMark on the test split of L1 and L2
  enter ``tables/metrics_long.csv`` and the separate table ``tables/attacks_P7a.{csv,tex}``; the
  other tables and the figures stay without these attacks. It is not combined with the post-hoc
  methods (which already collect T1.6 and T2.5 for all the methods);
- ``capacity``: in the attack tables (``attacks_L1`` and ``attacks_P7a``) the columns
  ``message_accuracy``, ``bit_accuracy`` and ``message_accuracy_detected``, set only for MCGMark;
  capacity–length curve of MCGMark on the test split without an attack (L1, L2, L3):
  ``figures/capacity_by_sites_mcgmark_<level>`` (bands of rounds of 24 positions, 1–23, 24–47,
  48–95, 96+) and ``figures/capacity_by_loc_mcgmark_<level>`` (bands of ``loc_to_generate``, only
  where the value exists), with the tables ``tables/capacity_by_sites_mcgmark`` and
  ``tables/capacity_by_loc_mcgmark``.

Attributes:
    logger: Logger of the module.
    METHODS: The five methods of the benchmark, the default of the report.
    POSTHOC_METHODS: Post-hoc methods (P6), only when ``methods`` includes them.
    POSTHOC_ATTACKS: Attacks run only for the post-hoc methods (P6).
    LEVELS: Data levels of the report.
    ATTACKS: Attacks of the five methods collected in the report.
    MAIN_METRICS: Columns of the main tables.
    IMPERCEPTIBILITY_METRICS: Main metrics of M12 (main reference: the baseline; for MCGMark the
        twin, D20, a row of ``docs/deviations.md``).
    L3_DATASET_METRICS: Metrics of the L3 table per dataset.
    ATTACK_METRICS: Columns of the attack tables.
    P7A_METHODS: Methods of P7.a (ADR-018 §5): T1.6 and T2.5 on the test split of L1 and L2, Python
        only, for the methods of ivan.
    P7A_ATTACKS: Attacks of P7.a (T1.6 and T2.5).
    P7A_LEVELS: Levels whose test split P7.a covers (L1 and L2).
    CAPACITY_METHODS: Methods with capacity under attack in the attack tables and the
        capacity–length curve (MCGMark only, the only multi-bit method among the five).
    CAPACITY_METRICS: Capacity columns of the attack tables.
    CAPACITY_PANELS: Metric and title of each panel of the capacity figures.
    NO_GPU_NOTE: Note of the efficiency table for the stages run before M13, whose manifests have no
        GPU.
    MCGMARK_NOTE: Note of the efficiency table on the timings of MCGMark with patch 0003.
    LANG_STYLE: Line style of each language in the figures.
    LANG_MARKER: Marker of each language in the figures.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from bench.attacks.base import attack_grid, grid_attacks
from bench.hpo.freeze import FINAL_LEVELS, load_freeze
from bench.pipeline.stages.calibrate import primary_view
from bench.pipeline.stages.detect import detection_ref
from bench.pipeline.stages.imperceptibility import imperceptibility_ref
from bench.pipeline.stages.metrics import CONTAMINATED_L3, _scores, metrics_ref
from bench.store.artifact_store import ArtifactStore

logger = logging.getLogger(__name__)

METHODS = ("sweet", "acw", "stone", "promptmark", "mcgmark")
POSTHOC_METHODS = ("mcss", "multimark")
POSTHOC_ATTACKS = ("T1.6", "T2.5")
LEVELS = ("L1", "L2", "L3")
ATTACKS = (
    "T1.1",
    "T1.2",
    "T1.3",
    "T1.4",
    "T1.5",
    "T2.1",
    "T2.2",
    "T2.4",
    "T2.4k",
    "T3.1",
    "T4.1",
    "T4.2",
)
MAIN_METRICS = (
    "tpr_at_fpr",
    "auroc",
    "fpr_human",
    "fpr_llm",
    "pass_at_1",
    "delta_pass_at_1_pp",
    "tree_sitter_valid",
    "delta_tree_sitter_valid_pp",
)
IMPERCEPTIBILITY_METRICS = (
    "codebleu",
    "codebleu_natural",
    "codebleu_minus_natural",
    "delta_nll_mean",
    "delta_ppl_median",
    "adversarial_logreg_auroc_oof",
    "adversarial_unixcoder_auroc_oof",
)
L3_DATASET_METRICS = ("tpr_at_fpr", "auroc", "fpr_human")
ATTACK_METRICS = (
    "tpr_at_fpr",
    "auroc",
    "changed_fraction",
    "codebleu_distance",
    "delta_pass_at_1_pp_vs_marked",
)
P7A_METHODS = ("acw", "stone", "mcgmark")
P7A_ATTACKS = ("T1.6", "T2.5")
P7A_LEVELS = ("L1", "L2")
CAPACITY_METHODS = ("mcgmark",)
CAPACITY_METRICS = ("message_accuracy", "bit_accuracy", "message_accuracy_detected")
CAPACITY_PANELS = (("tpr_at_fpr", "TPR at 1% FPR"), ("message_accuracy", "message accuracy"),
                   ("bit_accuracy", "bit accuracy"))  # fmt: skip
NO_GPU_NOTE = "GPU n/d: i manifest delle fasi girate prima della M13 non la registravano."
MCGMARK_NOTE = (
    "MCGMark: tempi con la patch 0003 (solo prestazioni); speed-up della 0003 sull'oracle 3,11x "
    "(568,8 s -> 182,7 s su 9 generazioni, A100 80 GB; audit di MCGMark, Tempi)."
)


@dataclass(frozen=True)
class Annotation:
    """Deviation to flag in the tables (``configs/report/annotations.yaml``).

    Attributes:
        deviation: Identifier of the deviation (a row of ``docs/deviations.md``, for example
            ``D34``).
        note: Text shown in the table notes and in the README.
        methods: Methods it applies to; all if empty.
        levels: Levels it applies to; all if empty.
        attacks: Attacks it applies to (empty string for no attack); all if empty.
        languages: Languages it applies to; all if empty.
        scope: ``metrics`` or ``imperceptibility``; empty means both.
    """

    deviation: str
    note: str
    methods: tuple[str, ...] = ()
    levels: tuple[str, ...] = ()
    attacks: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    scope: str = ""

    def applies(
        self, method: str, level: str, attack: str | None, scope: str = "metrics",
        language: str | None = None,
    ) -> bool:  # fmt: skip
        """Tells whether the annotation applies to a metric row.

        Args:
            method: Name of the method of the row (for example ``mcgmark``).
            level: Data level of the row (``L1``, ``L2`` or ``L3``).
            attack: Attack of the row, or ``None``.
            scope: Source of the row (``metrics`` or ``imperceptibility``).
            language: Language of the row (for example ``python``), if any.

        Returns:
            ``True`` if every non-empty filter matches.
        """
        return (
            (not self.methods or method in self.methods)
            and (not self.levels or level in self.levels)
            and (not self.attacks or (attack or "") in self.attacks)
            and (not self.scope or self.scope == scope)
            and (not self.languages or language in self.languages)
        )


def load_annotations(path: Path) -> list[Annotation]:
    """Loads the annotations of the deviations from a YAML file."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [
        Annotation(
            deviation=str(a["deviation"]),
            note=str(a["note"]),
            methods=tuple(a.get("methods", ())),
            levels=tuple(a.get("levels", ())),
            attacks=tuple(a.get("attacks", ())),
            languages=tuple(a.get("languages", ())),
            scope=str(a.get("scope", "")),
        )
        for a in data.get("annotations", [])
    ]


def labelled(methods: Sequence[str]) -> bool:
    """Tells whether the report includes the post-hoc methods.

    Then it has the column ``label`` (several configurations per model and language).
    """
    return any(m in POSTHOC_METHODS for m in methods)


def frozen_configs(
    store: ArtifactStore, methods: Sequence[str] = METHODS
) -> list[tuple[str, str, str, str, str]]:
    """Returns (method, model, language, frozen hash, label) of the frozen methods.

    The label is empty for the records without one (the five methods).
    """
    out = []
    for method in methods:
        record = load_freeze(store, method)
        if record is None:
            continue
        out += [
            (method, c.model_id, c.language, str(c.config_hash), c.label or "")
            for c in record.cells
            if c.config_hash and not c.not_applicable
        ]
    return out


def frozen_cells(
    store: ArtifactStore, methods: Sequence[str] = METHODS
) -> list[tuple[str, str, str, str]]:
    """Returns (method, model, language, frozen hash) of the frozen methods."""
    return [(m, model, lang, h) for m, model, lang, h, _ in frozen_configs(store, methods)]


def _keys(frame: pd.DataFrame, *rest: str) -> list[str]:
    """Returns the key columns: ``method``, ``label`` if present, then ``rest``.

    ``label`` exists only in the report with the post-hoc methods.
    """
    return ["method", *(["label"] if "label" in frame.columns else []), *rest]


def collect(
    store: ArtifactStore,
    annotations: Sequence[Annotation] = (),
    methods: Sequence[str] = METHODS,
    p7a: bool = False,
) -> pd.DataFrame:
    """Returns all the test metrics in long format.

    The metrics use the L1+L2 thresholds, without and with an attack, plus those of imperceptibility
    (column ``source``: ``metrics`` or ``imperceptibility``); with the post-hoc methods also the
    column ``label`` and the attacks T1.6 and T2.5. With ``p7a`` (only without the post-hoc methods)
    also T1.6 and T2.5 of :data:`P7A_METHODS` on the levels :data:`P7A_LEVELS`.

    Args:
        store: Artifact store with the metrics.
        annotations: Deviations to attach to the rows.
        methods: Methods to include (the five by default; with ``mcss`` and ``multimark`` the
            post-hoc report).
        p7a: Whether to collect the P7.a attacks.

    Returns:
        The long table of the metrics.
    """
    rows: list[dict[str, Any]] = []
    with_label = labelled(methods)
    if p7a and with_label:
        raise ValueError("p7a: not with the post-hoc methods (they already collect T1.6 and T2.5)")
    names = (*ATTACKS, *POSTHOC_ATTACKS) if with_label else ATTACKS
    attacks = {a: grid_attacks(a) for a in names if _has_grid(a)}
    p7a_grids = {a: grid_attacks(a) for a in P7A_ATTACKS if _has_grid(a)} if p7a else {}
    for method, model, lang, h, label in frozen_configs(store, methods):
        for level in LEVELS:
            refs: list[tuple[str | None, dict[str, Any], Any, str]] = [
                (None, {}, metrics_ref(method, model, h, level, lang, "test", FINAL_LEVELS),
                 "metrics"),
                (None, {}, imperceptibility_ref(method, model, h, level, lang, "test"),
                 "imperceptibility"),
            ]  # fmt: skip
            extra = p7a_grids if method in P7A_METHODS and level in P7A_LEVELS else {}
            for attack_id, grid in {**attacks, **extra}.items():
                for params_hash, attack in grid.items():
                    ref = metrics_ref(
                        method,
                        model,
                        h,
                        level,
                        lang,
                        "test",
                        FINAL_LEVELS,
                        (attack_id, params_hash),
                    )
                    refs.append((attack_id, dict(attack.params), ref, "metrics"))
            for attack_name, params, ref, source in refs:
                if not store.exists(ref):
                    continue
                notes = [
                    a.deviation
                    for a in annotations
                    if a.applies(method, level, attack_name, source, lang)
                ]
                for r in store.read_table(ref).to_dict(orient="records"):
                    name = str(r["name"])
                    dataset = name.split("|", 1)[1] if "|" in name else None
                    rows.append(
                        {
                            "source": source,
                            "method": method,
                            **({"label": label} if with_label else {}),
                            "model_id": model,
                            "level": level,
                            "language": lang,
                            "attack": attack_name,
                            "params": json.dumps(params, sort_keys=True),
                            "metric": name,
                            "value": r["value"],
                            "ci_low": r.get("ci_low"),
                            "ci_high": r.get("ci_high"),
                            "n": r.get("n"),
                            "ci_method": r.get("ci_method"),
                            "contamination_risk": dataset in CONTAMINATED_L3,
                            "deviations": ",".join(notes),
                        }
                    )
    return pd.DataFrame(rows)


def _has_grid(attack_id: str) -> bool:
    """Tells whether an attack has a grid.

    An attack turned off or without a grid does not enter the report.
    """
    try:
        attack_grid(attack_id)
    except Exception:
        return False
    return True


def fmt_value(value: float, low: Any, high: Any) -> str:
    """Formats a value with its interval as ``v [low, high]``, or ``--`` if missing."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    text = f"{value:.3f}"
    if low is not None and high is not None and not (pd.isna(low) or pd.isna(high)):
        text += f" [{low:.3f}, {high:.3f}]"
    return text


def _source(long: pd.DataFrame, source: str) -> pd.Series:
    """Returns the rows of one source (``metrics`` or ``imperceptibility``).

    Without the column, all the rows are ``metrics``.
    """
    if "source" not in long.columns:
        return pd.Series(source == "metrics", index=long.index)
    return long["source"] == source


def main_table(long: pd.DataFrame, level: str) -> pd.DataFrame:
    """Returns one row per (method, model, language) and one column per metric (value and CI)."""
    part = long[(long["level"] == level) & long["attack"].isna() & _source(long, "metrics")]
    return _ci_table(part, MAIN_METRICS)


def _ci_table(
    part: pd.DataFrame, metrics: Sequence[str], extra_index: Sequence[str] = ()
) -> pd.DataFrame:
    """Returns one row per (method, model, language, ...) and one column per metric.

    Every cell has the value and its CI.
    """
    part = part[part["metric"].isin(metrics)]
    if part.empty:
        return pd.DataFrame()
    index = _keys(part, "model_id", "language", *extra_index)
    part = part.assign(
        cell=[
            fmt_value(v, lo, hi)
            for v, lo, hi in zip(part["value"], part["ci_low"], part["ci_high"], strict=True)
        ]
    )
    table = part.pivot_table(index=index, columns="metric", values="cell", aggfunc="first")
    cols = [m for m in metrics if m in table.columns]
    devs = part.groupby(index)["deviations"].first()
    return table[cols].assign(deviations=devs).reset_index()


def l3_dataset_table(long: pd.DataFrame) -> pd.DataFrame:
    """Returns the L3 detectability per dataset (metrics ``<name>|<dataset>``), with the I6 risk."""
    part = long[(long["level"] == "L3") & long["attack"].isna() & _source(long, "metrics")]
    part = part[part["metric"].str.contains("|", regex=False)]
    if part.empty:
        return pd.DataFrame()
    split = part["metric"].str.split("|", n=1, expand=True)
    part = part.assign(metric=split[0], dataset=split[1])
    table = _ci_table(part, L3_DATASET_METRICS, extra_index=("dataset",))
    return table.assign(contamination_risk=table["dataset"].isin(CONTAMINATED_L3))


def imperceptibility_table(long: pd.DataFrame, level: str = "L1") -> pd.DataFrame:
    """Returns the imperceptibility (M12) per (method, model, language), values with CIs."""
    part = long[(long["level"] == level) & _source(long, "imperceptibility")]
    return _ci_table(part, IMPERCEPTIBILITY_METRICS)


def attack_table(long: pd.DataFrame, level: str = "L1", capacity: bool = False) -> pd.DataFrame:
    """Returns the metrics of the cells with an attack of a level.

    With ``capacity`` also the columns :data:`CAPACITY_METRICS`, set only for
    :data:`CAPACITY_METHODS`.
    """
    part = long[(long["level"] == level) & long["attack"].notna() & _source(long, "metrics")]
    return _attack_pivot(part, ["attack", "params", *_keys(part, "model_id", "language")],
                         capacity)  # fmt: skip


def _attack_pivot(part: pd.DataFrame, index: list[str], capacity: bool) -> pd.DataFrame:
    """Returns one row per attack, parameters and cell, and one column per attack metric.

    The capacity columns are always present and at the end, in the order of
    :data:`CAPACITY_METRICS`; for the methods other than MCGMark their rows are not used.
    """
    metrics = (*ATTACK_METRICS, *CAPACITY_METRICS) if capacity else ATTACK_METRICS
    part = part[part["metric"].isin(metrics)]
    if capacity:
        part = part[~part["metric"].isin(CAPACITY_METRICS) | part["method"].isin(CAPACITY_METHODS)]
    if part.empty:
        return pd.DataFrame()
    table = part.pivot_table(index=index, columns="metric", values="value", aggfunc="first")
    if capacity:
        base = [c for c in table.columns if c not in CAPACITY_METRICS]
        table = table.reindex(columns=[*base, *CAPACITY_METRICS])
    return table.reset_index()


def p7a_table(long: pd.DataFrame, capacity: bool = False) -> pd.DataFrame:
    """Returns T1.6 and T2.5 of P7.a (ADR-018 §5) on L1 and L2.

    One row per (attack, parameters, level, method, model, language).
    """
    part = long[long["attack"].isin(P7A_ATTACKS) & long["method"].isin(P7A_METHODS)
                & long["level"].isin(P7A_LEVELS) & _source(long, "metrics")]  # fmt: skip
    return _attack_pivot(part, ["attack", "params", "level", "method", "model_id", "language"],
                         capacity)  # fmt: skip


def to_latex(table: pd.DataFrame, caption: str) -> str:
    """Returns the table as ``booktabs`` LaTeX (with no dependency beyond pandas)."""
    if table.empty:
        return f"% {caption}: no data\n"
    cols = list(table.columns)

    def esc(x: Any) -> str:
        """Returns a cell as text with the LaTeX special characters escaped."""
        text = "--" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)
        return text.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")

    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        rf"\begin{{tabular}}{{{'l' * len(cols)}}}",
        r"\toprule",
        " & ".join(esc(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for row in table.itertuples(index=False):
        values = [f"{v:.3f}" if isinstance(v, float) and not math.isnan(v) else esc(v) for v in row]
        lines.append(" & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{esc(caption)}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def write_table(table: pd.DataFrame, out: Path, name: str, caption: str) -> None:
    """Writes a table as ``<name>.csv`` and ``<name>.tex`` in ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{name}.csv", index=False)
    (out / f"{name}.tex").write_text(to_latex(table, caption), encoding="utf-8")


def roc_points(pos: Any, neg: Any) -> tuple[Any, Any]:
    """Returns the ROC curve (FPR, TPR) for decreasing thresholds.

    The curve includes the ends (0, 0) and (1, 1).
    """
    thresholds = np.unique(np.concatenate([pos, neg]))[::-1]
    fpr = np.array([0.0, *[(neg >= t).mean() for t in thresholds], 1.0])
    tpr = np.array([0.0, *[(pos >= t).mean() for t in thresholds], 1.0])
    return fpr, tpr


def _yerr(value: Any, low: Any, high: Any) -> list[list[float]]:
    """Returns asymmetric error bars (below, above) as lists.

    With a 2xN array and N = 1, matplotlib turns a one-element array into a scalar
    (DeprecationWarning of NumPy 1.25, an error in future versions).
    """
    below = np.nan_to_num(np.asarray(value, dtype=float) - np.asarray(low, dtype=float))
    above = np.nan_to_num(np.asarray(high, dtype=float) - np.asarray(value, dtype=float))
    return [below.tolist(), above.tolist()]


def save_figure(fig: Any, out: Path, name: str) -> None:
    """Saves a figure as ``<name>.pdf`` and ``<name>.png`` in ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=150)


def roc_figures(
    store: ArtifactStore, cfg: Any, out: Path, methods: Sequence[str] = METHODS
) -> list[str]:
    """Draws the ROC curve of every frozen configuration on the test split of each level.

    Post-hoc methods get one curve per configuration.

    Args:
        store: Artifact store with the detections.
        cfg: Configuration of the experiment, for the adapters.
        out: Folder where the figures are written.
        methods: Methods to include (the five by default; with ``mcss`` and ``multimark`` the
            post-hoc report).

    Returns:
        The names of the figures written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from bench.pipeline.stages.watermark import make_adapter

    written = []
    for method, model, lang, h, label in frozen_configs(store, methods):
        adapter = make_adapter(cfg, method)
        tag = f"{method}_{label}" if label else method  # post-hoc: one curve per configuration
        for level in LEVELS:
            pos_ref = detection_ref(method, model, h, "positives", level, lang, "test")
            neg_ref = detection_ref(method, model, h, "neg_human", level, lang, "test")
            if not (store.exists(pos_ref) and store.exists(neg_ref)):
                continue
            pos = primary_view(store.read_table(pos_ref), adapter)
            pos = pos[pos["status"] != "NOT_APPLICABLE"]
            neg = primary_view(store.read_table(neg_ref), adapter)
            if pos.empty or neg.empty:
                continue
            fpr, tpr = roc_points(_scores(pos, with_embed=True), _scores(neg))
            fig, ax = plt.subplots(figsize=(3.2, 3.2))
            ax.plot(fpr, tpr, lw=1.5)
            ax.plot([0, 1], [0, 1], ls=":", lw=0.8, color="grey")
            ax.axvline(0.01, ls="--", lw=0.8, color="grey")
            title = f"{method} {f'{label} ' if label else ''}{model} {level} {lang}"
            ax.set(xlabel="FPR", ylabel="TPR", title=title)
            name = f"roc_{tag}_{model}_{level}_{lang}"
            save_figure(fig, out, name)
            plt.close(fig)
            written.append(name)
    return written


LANG_STYLE = {"python": "-", "java": "--", "cpp": ":", "javascript": "-."}
LANG_MARKER = {"python": "o", "java": "s", "cpp": "^", "javascript": "D"}


def _panel_figure(
    wide: pd.DataFrame, x_of: Any, kind: str, xlabel: str, title: str
) -> tuple[Any, Any]:
    """Draws one panel per method of ``tpr_at_fpr`` against an x value.

    One panel per method (per method and label in the reports with the post-hoc methods), color per
    model, line (``line``) or marker (``scatter``) per language, legend below the panels: with more
    than 10 series in a single panel the colors of matplotlib repeated and the legend covered the
    data. ``x_of(frame)`` gives the x values of the rows of ``frame``.

    Args:
        wide: Rows to draw, with ``tpr_at_fpr``.
        x_of: Function that gives the x values of a frame.
        kind: ``line`` or ``scatter``.
        xlabel: Label of the x axis.
        title: Title written above the panels.

    Returns:
        The figure and its axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panel_keys = _keys(wide)
    panels = sorted({tuple(map(str, r)) for r in wide[panel_keys].itertuples(index=False)})
    models = sorted(map(str, wide["model_id"].unique()))
    langs = sorted(map(str, wide["language"].unique()))
    colors = {m: f"C{i % 10}" for i, m in enumerate(models)}
    fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels) + 0.6, 2.8),
                             sharey=True, squeeze=False)  # fmt: skip
    for ax, panel in zip(axes[0], panels, strict=True):
        sel = np.ones(len(wide), dtype=bool)
        for key, value in zip(panel_keys, panel, strict=True):
            sel &= wide[key].astype(str).to_numpy() == value
        for (model, lang), sub in wide[sel].groupby(["model_id", "language"], sort=True):
            xs = np.asarray(x_of(sub), dtype=float)
            ys = sub["tpr_at_fpr"].to_numpy(dtype=float)
            order = np.argsort(xs, kind="stable")
            color = colors[str(model)]
            if kind == "line":
                ax.plot(xs[order], ys[order], ls=LANG_STYLE.get(str(lang), "-"), marker="o",
                        ms=2.5, lw=1.0, color=color)  # fmt: skip
            else:
                ax.scatter(xs, ys, s=10, marker=LANG_MARKER.get(str(lang), "o"), color=color)
        ax.set(title=" ".join(panel), xlabel=xlabel, ylim=(0.0, 1.0))
    axes[0][0].set_ylabel("TPR at 1% FPR")
    handles = [Line2D([], [], color=colors[m], lw=1.5, label=m) for m in models]
    for lang in langs:
        if kind == "line":
            handles.append(Line2D([], [], color="black", lw=1.0, ls=LANG_STYLE.get(lang, "-"),
                                  label=lang))  # fmt: skip
        else:
            handles.append(Line2D([], [], color="black", ls="", marker=LANG_MARKER.get(lang, "o"),
                                  label=lang))  # fmt: skip
    fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))  # room for the title, labels inside the figure
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=len(handles), fontsize=6, frameon=False)  # fmt: skip
    return fig, axes


def line_figures(long: pd.DataFrame, out: Path) -> list[str]:
    """Draws TPR against intensity (per attack, L1) and the curve in k (T2.4k, L2 and L3).

    One panel per method, color per model, line or marker per language, legend outside the data
    (:func:`_panel_figure`).

    Returns:
        The names of the figures written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    att = long[long["attack"].notna() & _source(long, "metrics")]
    for attack_id, part in att.groupby("attack"):
        wide = part.pivot_table(
            index=[*_keys(part, "model_id", "language"), "level", "params"],
            columns="metric",
            values="value",
            aggfunc="first",
        ).reset_index()
        if attack_id == "T2.4k":
            for level, sub in wide.groupby("level"):
                if "tpr_at_fpr" not in sub:
                    continue
                fig, _ = _panel_figure(
                    sub,
                    lambda f: [json.loads(p)["k"] for p in f["params"]],
                    "line",
                    "k (functions kept)",
                    f"T2.4k {level}",
                )
                name = f"k_curve_{level}"
                save_figure(fig, out, name)
                plt.close(fig)
                written.append(name)
            continue
        if "codebleu_distance" not in wide or "tpr_at_fpr" not in wide:
            continue
        fig, _ = _panel_figure(
            wide, lambda f: f["codebleu_distance"], "scatter", "1 - CodeBLEU", str(attack_id)
        )
        name = f"tpr_vs_intensity_{attack_id}"
        save_figure(fig, out, name)
        plt.close(fig)
        written.append(name)
    return written


def imperceptibility_figure(long: pd.DataFrame, out: Path, level: str = "L1") -> list[str]:
    """Draws the AUROC of the two adversarial classifiers per cell, with its CI.

    The CI is the per-problem bootstrap.

    0.5 means that the marked code cannot be told apart from the reference.

    Returns:
        The names of the figures written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ("adversarial_logreg_auroc_oof", "adversarial_unixcoder_auroc_oof")
    part = long[
        (long["level"] == level) & _source(long, "imperceptibility") & long["metric"].isin(names)
    ]
    if part.empty:
        return []
    axes = _keys(part, "model_id", "language")
    keys = sorted({tuple(r) for r in part[axes].itertuples(index=False)})
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(max(4.0, 0.35 * len(keys) + 1), 3.2))
    for i, name in enumerate(names):
        sub = part[part["metric"] == name].set_index(axes)
        value = np.array([sub["value"].get(k, np.nan) for k in keys], dtype=float)
        low = np.array([sub["ci_low"].get(k, np.nan) for k in keys], dtype=float)
        high = np.array([sub["ci_high"].get(k, np.nan) for k in keys], dtype=float)
        err = _yerr(value, low, high)
        ax.bar(x + (i - 0.5) * 0.4, value, width=0.4, yerr=err, capsize=1.5,
               label=name.split("_")[1])  # fmt: skip
    ax.axhline(0.5, ls=":", lw=0.8, color="grey")
    ax.set_xticks(x, [" ".join(k) for k in keys], rotation=90, fontsize=5)
    ax.set(ylabel="AUROC (out-of-fold)", ylim=(0.4, 1.0), title=f"Adversarial classifiers, {level}")
    ax.legend(fontsize=6)
    name = f"imperceptibility_adversarial_{level}"
    save_figure(fig, out, name)
    plt.close(fig)
    return [name]


def capacity_rows(store: ArtifactStore, cfg: Any, methods: Sequence[str] = METHODS) -> pd.DataFrame:
    """Returns the capacity per band of :data:`CAPACITY_METHODS` on the test split.

    Only the cells without an attack of L1, L2 and L3 count.

    By ``n_sites`` with :data:`MCGMARK_SITE_BANDS` (``kind`` = ``sites``) and by ``loc_to_generate``
    with :data:`LOC_BANDS` (``kind`` = ``loc``), with the functions of
    ``scripts/report_capacity.py`` (:mod:`bench.metrics.capacity_bands`). Frozen threshold of the
    cell (L1+L2), message length from the adapter (``Detector``, ADR-017).

    Args:
        store: Artifact store with detections and marked samples.
        cfg: Configuration of the experiment, for the adapters.
        methods: Methods to include (the five by default; with ``mcss`` and ``multimark`` the
            post-hoc report).

    Returns:
        One row per method, model, level, kind, band and metric.
    """
    from bench.domain.ids import derive_seed
    from bench.domain.models import ThresholdSet
    from bench.metrics.capacity_bands import LOC_BANDS, MCGMARK_SITE_BANDS, band_rows, cell_table
    from bench.pipeline.stages.calibrate import threshold_ref
    from bench.pipeline.stages.watermark import make_adapter

    rows: list[dict[str, Any]] = []
    for method, model, lang, h, _ in frozen_configs(store, methods):
        if method not in CAPACITY_METHODS:
            continue
        t_ref = threshold_ref(method, model, lang, h, FINAL_LEVELS)
        levels = [
            lv
            for lv in LEVELS
            if store.exists(detection_ref(method, model, h, "positives", lv, lang, "test"))
        ]
        if not levels or not store.exists(t_ref):
            continue
        tau = store.read_model(t_ref, ThresholdSet).threshold
        bits = getattr(make_adapter(cfg, method), "message_bits", None)  # Detector (ADR-017)
        if not isinstance(bits, int) or bits <= 0:
            raise ValueError(f"{method}: multi-bit method without message_bits")
        for level in levels:
            info = {"method": method, "model_id": model, "config_hash": h, "level": level,
                    "language": lang, "split": "test"}  # fmt: skip
            table = cell_table(store, info)
            for kind, column, bands in (("sites", "n_sites", MCGMARK_SITE_BANDS),
                                        ("loc", "loc_to_generate", LOC_BANDS)):  # fmt: skip
                seed = derive_seed(cfg.global_seed, "capacity", method, model, h, level, kind)
                for r in band_rows(table, column, bands, bits, tau, seed):
                    rows.append({"method": method, "model_id": model, "level": level,
                                 "language": lang, "kind": kind, **r})  # fmt: skip
    return pd.DataFrame(rows)


def capacity_figures(rows: pd.DataFrame, out: Path) -> list[str]:
    """Draws one figure per (method, ``kind``, level) with the capacity per band.

    The panels are TPR, ``message_accuracy`` and ``bit_accuracy``.

    One line per model, with the interval of :func:`capacity_rows` and the number of samples ``n``
    written above every point (one model above the other, in the color of the line, so they do not
    overlap). The row of the samples outside the bands stays only in the table; without samples in
    the bands (for example ``loc_to_generate`` missing) the figure is not written.

    Returns:
        The names of the figures written.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if rows.empty:
        return []
    written = []
    inside = rows[~rows["band"].str.contains("=", regex=False)]
    for (method, kind, level), part in inside.groupby(["method", "kind", "level"], sort=True):
        if int(part["n"].sum()) == 0:
            continue
        labels = list(dict.fromkeys(part["band"]))
        x = np.arange(len(labels))
        fig, axes = plt.subplots(1, len(CAPACITY_PANELS), figsize=(9, 2.8), sharey=True)
        for ax, (metric, title) in zip(axes, CAPACITY_PANELS, strict=True):
            for i, (model, sub) in enumerate(part.groupby("model_id", sort=True)):
                cur = sub.set_index("band").reindex(labels)
                value = cur[metric].to_numpy(dtype=float)
                low = cur[f"{metric}_low"].to_numpy(dtype=float)
                high = cur[f"{metric}_high"].to_numpy(dtype=float)
                err = _yerr(value, low, high)
                bars = ax.errorbar(x, value, yerr=err, marker="o", ms=3, capsize=2,
                                   label=str(model))  # fmt: skip
                color = bars.lines[0].get_color()
                counts = cur["n"].to_numpy(dtype=float)
                for xi, yi, ni in zip(x, value, counts, strict=True):
                    if np.isnan(yi) or np.isnan(ni):
                        continue
                    lift = 6 + 8 * i  # one model above the other: no overlaps
                    ax.annotate(f"n={int(ni)}", (float(xi), float(yi)), xytext=(0, lift),
                                textcoords="offset points", ha="center", fontsize=5,
                                color=color)  # fmt: skip
            ax.set_xticks(x, labels, fontsize=7)
            ax.set(title=title, ylim=(0.0, 1.15))
            ax.set_xlabel("n_sites" if kind == "sites" else "loc_to_generate")
        axes[0].set_ylabel(f"{method} {level} test")
        handles, names = axes[0].get_legend_handles_labels()
        fig.tight_layout()
        fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                   ncol=len(names), fontsize=6, frameon=False)  # fmt: skip
        name = f"capacity_by_{kind}_{method}_{level}"
        save_figure(fig, out, name)
        plt.close(fig)
        written.append(name)
    return written


def efficiency(store: ArtifactStore, methods: Sequence[str] = METHODS) -> pd.DataFrame:
    """Returns the seconds per sample of the workers on the test split.

    They cover generation and detection of the positives.
    """
    rows = []
    runs = store.root / "_runs"
    with_label = labelled(methods)
    for method, model, lang, h, label in frozen_configs(store, methods):
        for level in LEVELS:
            for phase, path in (
                ("generation", runs / "watermark" / method / model / h / f"{level}_{lang}_test"),
                (
                    "detection",
                    runs / "detect" / method / model / h / "positives" / f"{level}_{lang}_test",
                ),
            ):
                results = path / "results.jsonl"
                if not results.is_file():
                    continue
                seconds, n = _elapsed(results)
                gpu = _gpu(store, method, model, h, level, lang, phase)
                rows.append(
                    {
                        "method": method,
                        **({"label": label} if with_label else {}),
                        "model_id": model,
                        "level": level,
                        "language": lang,
                        "phase": phase,
                        "gpu": gpu or "n/d",
                        "samples": n,
                        "seconds_per_sample": seconds / n if n else math.nan,
                    }
                )
    return pd.DataFrame(rows)


def _elapsed(path: Path) -> tuple[float, int]:
    """Returns total seconds and samples of the results of a worker, once per sample.

    After a resume (requeue, relaunch) the same sample can appear several times: the last row per
    ``(item_id, sample_index)`` counts.
    """
    last: dict[tuple[Any, Any], float] = {}
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row.get("item_id", i), row.get("sample_index"))
        last[key] = float(row.get("elapsed_s") or 0.0)
    return sum(last.values()), len(last)


def _gpu(
    store: ArtifactStore, method: str, model: str, h: str, level: str, lang: str, phase: str
) -> str | None:
    """Returns the GPU (or else the SLURM partition) recorded in a manifest.

    The manifest is that of the generation or of the detection.

    Args:
        store: Artifact store with the manifests.
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        model: Identifier of the generator model.
        h: Frozen ``config_hash``.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        lang: Language of the cell.
        phase: ``generation`` or detection.

    Returns:
        The GPU type, the partition, or ``None``.
    """
    from bench.pipeline.stages.watermark import watermarked_ref

    ref = (
        watermarked_ref(method, model, h, level, lang, "test")
        if phase == "generation"
        else detection_ref(method, model, h, "positives", level, lang, "test")
    )
    manifest = store.read_manifest(ref) if store.exists(ref) else None
    hw = ((manifest.extra or {}).get("hardware") or {}) if manifest else {}
    return hw.get("gpu") or hw.get("slurm_partition")


def build_report(
    store: ArtifactStore,
    cfg: Any,
    out: Path,
    annotations_path: Path,
    methods: Sequence[str] = METHODS,
    p7a: bool = False,
    capacity: bool = False,
) -> list[str]:
    """Regenerates tables, figures and efficiency in ``out``.

    With the post-hoc methods in ``methods`` also the column ``label`` and the attack tables on L2
    and L3. With ``p7a`` and ``capacity`` the additions of the thesis for the five methods (module
    docstring); without them, the previous report byte for byte. P7.a goes only in ``metrics_long``
    and ``attacks_P7a``: the usual tables and figures stay without T1.6 and T2.5. With the post-hoc
    methods (P6) the attacks are also on L2 (set S and others) and on ClassEval.

    Args:
        store: Artifact store with the results.
        cfg: Configuration of the experiment, for the adapters.
        out: Folder where tables, figures and README are written.
        annotations_path: YAML file of the deviation annotations; ignored if missing.
        methods: Methods to include (the five by default; with ``mcss`` and ``multimark`` the
            post-hoc report).
        p7a: Whether to add the P7.a attacks.
        capacity: Whether to add the capacity columns and figures.

    Returns:
        The files written.
    """
    annotations = load_annotations(annotations_path) if annotations_path.is_file() else []
    with_label = labelled(methods)
    full = collect(store, annotations, methods, p7a=p7a)
    # P7.a only in metrics_long and attacks_P7a: the usual tables and figures without T1.6 and T2.5
    long = full[~full["attack"].isin(P7A_ATTACKS)] if p7a and not full.empty else full
    tables, figures = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    written = []
    full.to_csv(tables / "metrics_long.csv", index=False)
    written.append("tables/metrics_long.csv")
    if not long.empty:
        for level in LEVELS:
            write_table(
                main_table(long, level),
                tables,
                f"main_{level}",
                f"Rilevabilita' e preservazione funzionale, {level} test",
            )
            written.append(f"tables/main_{level}")
        write_table(
            l3_dataset_table(long),
            tables,
            "main_L3_by_dataset",
            "Rilevabilita' di L3 test per dataset (contamination_risk: I6)",
        )
        written.append("tables/main_L3_by_dataset")
        write_table(
            imperceptibility_table(long),
            tables,
            "imperceptibility_L1",
            "Impercettibilita' su L1 test (riferimento: baseline; MCGMark: gemella)",
        )
        written.append("tables/imperceptibility_L1")
        write_table(attack_table(long, capacity=capacity), tables, "attacks_L1",
                    "Attacchi su L1 test")  # fmt: skip
        written.append("tables/attacks_L1")
        if p7a:
            write_table(p7a_table(full, capacity), tables, "attacks_P7a",
                        "P7.a: T1.6 e T2.5 su L1 e L2 test (ACW, STONE, MCGMark)")  # fmt: skip
            written.append("tables/attacks_P7a")
        if with_label:  # post-hoc (P6): attacks also on L2 (set S and others) and on ClassEval
            for level in ("L2", "L3"):
                write_table(attack_table(long, level), tables, f"attacks_{level}",
                            f"Attacchi su {level} test")  # fmt: skip
                written.append(f"tables/attacks_{level}")
        written += [f"figures/{n}" for n in line_figures(long, figures)]
        written += [f"figures/{n}" for n in imperceptibility_figure(long, figures)]
    written += [f"figures/{n}" for n in roc_figures(store, cfg, figures, methods)]
    if capacity:
        cap = capacity_rows(store, cfg, methods)
        for kind in ("sites", "loc"):
            part = cap[cap["kind"] == kind].drop(columns="kind") if not cap.empty else cap
            name = f"capacity_by_{kind}_mcgmark"
            write_table(part, tables, name,
                        f"MCGMark, capacita' per fascia di {kind}, test senza attacco")  # fmt: skip
            written.append(f"tables/{name}")
        written += [f"figures/{n}" for n in capacity_figures(cap, figures)]
    eff = efficiency(store, methods)
    write_table(eff, tables, "efficiency", "Secondi per campione (worker); " + MCGMARK_NOTE)
    written.append("tables/efficiency")
    _readme(out, written, full, annotations, with_label, p7a, capacity)
    return written


def _readme(
    out: Path,
    written: Iterable[str],
    long: pd.DataFrame,
    annotations: Sequence[Annotation],
    with_label: bool = False,
    p7a: bool = False,
    capacity: bool = False,
) -> None:
    """Writes the ``README.md`` of the report.

    It has the index of the files, the I6 exclusions and the notes on the deviations.
    """
    lines = [
        "# Report (M14)",
        "",
        "Rigenerato dai soli artefatti con `python scripts/report.py`.",
        "",
        "## File",
        "",
        *[f"- `{w}`" for w in written],
        "",
        "## Esclusioni I6 (contaminazione)",
        "",
        "- L3, CodeSearchNet e The Stack C++: niente conclusioni sulla correttezza funzionale "
        "(nessun Pass@1); si riportano rilevabilità e validità del codice (tree-sitter, "
        "py_compile/node --check; javac e g++ solo informazione).",
        "",
    ]
    if not long.empty:
        flagged = long[long["contamination_risk"]]
        lines.append(f"- righe di metriche con `contamination_risk`: {len(flagged)}")
    lines += ["", "## Deviazioni annotate", ""]
    lines += [f"- **{a.deviation}**: {a.note}" for a in annotations]
    lines += [
        "",
        "## Efficienza",
        "",
        f"- {MCGMARK_NOTE}",
        f"- {NO_GPU_NOTE}",
        "- Una riga per campione: i tentativi ripetuti dopo una ripresa non si contano due volte.",
        "",
    ]
    if with_label:
        lines += [
            "## Metodi post-hoc (P6)",
            "",
            "- `mcss` e `multimark`: una riga per configurazione congelata, colonna `label` "
            "(`main`, `prudent`, `high_capacity`; vuota per i cinque metodi), soglie L1+L2 di "
            "sviluppo congelate (ADR-019).",
            "- L3 = solo ClassEval per i positivi; l'FPR di L3 sui negativi umani Python di L3 "
            "(anche CodeSearchNet), quello di ClassEval in `fpr_human|classeval`.",
            "",
        ]
    if p7a:
        lines += [
            "## P7.a (ADR-018 §5)",
            "",
            "- T1.6 e T2.5 di ACW, STONE e MCGMark sul test di L1 e L2 (solo python): in "
            "`tables/metrics_long.csv` e in `tables/attacks_P7a`; le altre tabelle e le figure "
            "non li comprendono.",
            "",
        ]
    if capacity:
        lines += [
            "## Capacità di MCGMark",
            "",
            "- Tabelle degli attacchi con `message_accuracy`, `bit_accuracy` e "
            "`message_accuracy_detected`, valorizzate solo per MCGMark (ADR-017).",
            "- Curva capacità–lunghezza sul test senza attacco: fasce di `n_sites` a giri di 24 "
            "posizioni (1–23: nessun giro completo) e di `loc_to_generate`; la riga "
            "`<colonna>=0/none` (fuori dalle fasce) è solo nelle tabelle.",
            "",
        ]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
