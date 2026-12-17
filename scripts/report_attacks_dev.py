"""Robustness on dev before P3: the methods compared per attack, per site band.

P2 and P3 are phases of ``PIPELINE_metodo.md``, the specification of the MultiMark library; I1 is
invariant I1 of the benchmark. For every configuration (``--config method:hash[:label]``, for
example the four of the second round of P2: ``mcss``, ``multimark`` base and the two dev points),
model, level and grid point of every attack of ``ATTACKS`` (``configs/attack/*.yaml``), the script
compares the attacked samples with the marked samples without attack of the same cell. The bands of
``n_sites`` are those of ``scripts/report_capacity.py``; for the attacked samples ``n_sites`` of the
parent applies, so the two populations of a band are the same (I1). Per band it prints:

- ``n``;
- ``tpr_cal``: TPR with the threshold calibrated in the second round
  (``thresholds/.../<levels>/<hash>``: **no new calibration**);
- ``tpr_2``: TPR with the fixed theoretical threshold ``score >= 2`` (p ≤ 0.01, as
  ``scripts/report_metrics.py``);
- ``bit_acc``: ``bit_accuracy`` (detection not ``OK`` = 0 bits, as the ``metrics`` stage);
- ``wa_<name>``: ``wrong_attribution_rate_<name>`` for every secondary score with the chosen message
  (``best_<name>``, ADR-017 §3): fraction of the samples detected with the secondary threshold of
  the cell whose chosen message is not the expected one (``-`` if none is detected);
- for each, the difference ``Δ`` from the case without attacks (attacked − marked).

The same decisions as the ``metrics`` stage (``bench.metrics.calibration.detected``), without
intervals: the intervals (bootstrap per problem and Wilson) are those of the ``metrics`` stage,
which the script reports at the end of every attack for all the samples (``metrics_L1L2/`` without
attack and ``.../attacked/<attack>/<params>/``).

Order: first the 17 points chosen for the check (``CHOSEN``: renaming, formatting, local changes,
addition and removal of lines; decisions of the user of 18 November 2026), then the other points of
the grids run whole. For T1.4 also the TPR as ``r`` varies, split between ``random`` and ``natural``
names.

It runs in **bench-core**, reading the artifacts only::

    python scripts/report_attacks_dev.py --config mcss:1d0c64c5124e \\
        --config multimark:59a04735824c:base [--levels L1 L2] [--models M ...] \\
        [--report FILE] [Hydra overrides ...]

``--report`` must not exist (logs are never overwritten).

Attributes:
    REPO_ROOT: Root of the repository, parent of the ``scripts`` folder.
    THEORETICAL_THRESHOLD: Fixed theoretical threshold on the score (p ≤ 0.01).
    ATTACKS: Attacks of the campaign (whole grids of ``configs/attack/*.yaml``).
    CHOSEN: The 17 chosen points, in the order of the report: (attack, parameters the point must
        have).
    RATIOS: Values of ``ratio`` of the T1.4 curve.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import socket
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
THEORETICAL_THRESHOLD = 2.0
ATTACKS = ("T1.4", "T1.1", "T1.2", "T4.1", "T1.5", "T2.1", "T1.3", "T2.4")
CHOSEN: tuple[tuple[str, dict[str, Any]], ...] = (
    ("T1.4", {"ratio": 0.5, "name_kind": "random"}),
    ("T1.4", {"ratio": 0.5, "name_kind": "natural"}),
    ("T1.4", {"ratio": 1.0, "name_kind": "random"}),
    ("T1.4", {"ratio": 1.0, "name_kind": "natural"}),
    ("T1.1", {}),
    ("T1.2", {}),
    ("T4.1", {"rename": False}),
    ("T4.1", {"rename": True}),
    ("T1.5", {"k": 1}),
    ("T1.5", {"k": 3}),
    ("T1.5", {"k": 5}),
    ("T2.1", {"b": 1}),
    ("T2.1", {"b": "all"}),
    ("T1.3", {"mode": "insert"}),
    ("T2.4", {"p": 0.75}),
    ("T2.4", {"p": 0.5}),
    ("T1.3", {"mode": "remove"}),
)
RATIOS = (0.25, 0.5, 0.75, 1.0)


def _capacity() -> Any:
    """Returns ``scripts/report_capacity.py`` as a module (bands and table of the cell)."""
    spec = importlib.util.spec_from_file_location("report_capacity", REPO_ROOT / "scripts" /
                                                  "report_capacity.py")  # fmt: skip
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Config:
    """A configuration to compare.

    Attributes:
        method: Name of the post-hoc method (for example ``mcss`` or ``multimark``).
        config_hash: ``config_hash`` of the method configuration.
        label: Label printed in the report (the method name if not given).
    """

    method: str
    config_hash: str
    label: str

    @classmethod
    def parse(cls, text: str) -> Config:
        """Parses ``method:hash[:label]`` (the type of ``--config``).

        Args:
            text: Command-line value, for example ``multimark:59a04735824c:base``.

        Raises:
            argparse.ArgumentTypeError: If the value does not have two or three non-empty parts.
        """
        parts = text.split(":")
        if not 2 <= len(parts) <= 3 or not all(parts):  # noqa: PLR2004
            raise argparse.ArgumentTypeError(f"--config {text!r}: expected method:hash[:label]")
        return cls(parts[0], parts[1], parts[2] if parts[2:] else parts[0])

    @property
    def name(self) -> str:
        """Label and ``config_hash``, as printed in the report."""
        return f"{self.label} {self.config_hash}"


@dataclass(frozen=True)
class Point:
    """A point of the grid of an attack.

    Attributes:
        attack_id: Attack identifier (for example ``T1.4``).
        params_hash: Hash of the parameters of the point.
        params: Parameters of the point.
        label: Attack and varying parameters, as printed in the report.
        chosen: Position in ``CHOSEN``, ``None`` for the other points.
    """

    attack_id: str
    params_hash: str
    params: dict[str, Any]
    label: str
    chosen: int | None


def varying_keys(points: Sequence[dict[str, Any]]) -> list[str]:
    """Returns the parameters that change across the grid points (the others are fixed).

    Args:
        points: Parameters of every grid point.
    """
    keys = sorted({k for p in points for k in p})
    return [k for k in keys if len({json.dumps(p.get(k), default=str) for p in points}) > 1]


def attack_points(language: str, attacks: Sequence[str] = ATTACKS) -> list[Point]:
    """Returns the grid points: first those of ``CHOSEN`` in their order, then the others.

    Args:
        language: Language of the cells, for the attack grids.
        attacks: Attacks whose grids are read.
    """
    from bench.attacks.base import attack_grid, grid_attacks

    points: list[Point] = []
    for attack_id in attacks:
        grid = attack_grid(attack_id)
        keys = varying_keys(grid.points)
        for h, attack in grid_attacks(attack_id, language=language).items():
            params = dict(attack.params)
            shown = " ".join(f"{k}={params[k]}" for k in keys if k in params) or "default"
            chosen = next(
                (i for i, (a, match) in enumerate(CHOSEN)
                 if a == attack_id and match.items() <= params.items()),
                None,
            )  # fmt: skip
            points.append(Point(attack_id, h, params, f"{attack_id} {shown}", chosen))
    big = len(CHOSEN)
    return sorted(points, key=lambda p: (big if p.chosen is None else p.chosen, p.label))


def _hits(table: pd.DataFrame, threshold: float) -> list[bool]:
    """Returns the decision of the ``metrics`` stage for every row at the threshold.

    Args:
        table: Detection table of a cell (``score``, ``status``, ``embed_status``).
        threshold: Detection threshold on the score (calibrated, or 2).
    """
    from bench.metrics.calibration import detected

    return [
        detected(
            None if pd.isna(s) else float(s), str(st), None if pd.isna(e) else str(e), threshold
        )  # fmt: skip
        for s, st, e in zip(
            pd.to_numeric(table["score"], errors="coerce"),
            table["status"],
            table["embed_status"],
            strict=True,
        )
    ]


def secondary_names(table: pd.DataFrame, adapter: Any) -> list[str]:
    """Returns the secondary scores with the chosen message (``best_<name>``) in some row.

    Args:
        table: Detection table of a cell, with ``extra_json``.
        adapter: Adapter of the method, which lists its secondary scores.
    """
    extras = [json.loads(r) if isinstance(r, str) and r else {} for r in table["extra_json"]]
    return [n for n in adapter.secondary_scores if any(f"best_{n}" in e for e in extras)]


def band_stats(
    table: pd.DataFrame,
    message_bits: int,
    tau: float,
    adapter: Any,
    secondary: dict[str, float],
    bands: Sequence[tuple[int, int | None]],
) -> dict[str, dict[str, float]]:
    """Returns the measures per band of ``n_sites`` (plus ``all``): see the module docstring.

    Args:
        table: Detection table of a cell with the expected message.
        message_bits: Bits of the message of the method.
        tau: Calibrated threshold of the main score.
        adapter: Adapter of the method, which decodes the secondary scores.
        secondary: Calibrated threshold of every secondary score.
        bands: Site bands (``report_capacity.SITE_BANDS``).
    """
    from bench.pipeline.stages.calibrate import with_secondary

    cap = _capacity()
    t = table.reset_index(drop=True)
    band = pd.Series([cap.band_of(v, bands) for v in t["n_sites"]], dtype=object)
    bits = pd.to_numeric(t["bits_correct"], errors="coerce").fillna(0).where(t["status"] == "OK", 0)
    cols = pd.DataFrame(
        {
            "tpr_cal": _hits(t, tau),
            "tpr_2": _hits(t, THEORETICAL_THRESHOLD),
            "bit_acc": bits / message_bits,
        }
    )
    extras = [json.loads(r) if isinstance(r, str) and r else {} for r in t["extra_json"]]
    wrong: dict[str, pd.Series] = {}
    for name, sec_tau in secondary.items():
        hit = _hits(with_secondary(t, adapter, name), sec_tau)
        wrong[name] = pd.Series([
            (e.get(f"best_{name}") != exp) if h else math.nan
            for e, exp, h in zip(extras, t["expected"], hit, strict=True)
        ], dtype=float)  # fmt: skip
    labels = ["all", *(cap.band_label(b) for b in bands), "n_sites=0/none"]
    out: dict[str, dict[str, float]] = {}
    for label in labels:
        if label == "all":
            sel = pd.Series(True, index=t.index)
        elif label == "n_sites=0/none":
            sel = band.isna()
        else:
            sel = band == label
        n = int(sel.sum())
        row: dict[str, float] = {"n": n}
        for col in ("tpr_cal", "tpr_2", "bit_acc"):
            row[col] = float(cols[col][sel].astype(float).mean()) if n else math.nan
        for name, series in wrong.items():
            vals = series[sel].dropna()
            row[f"wa_{name}"] = float(vals.mean()) if len(vals) else math.nan
        out[label] = row
    return out


def _v(x: float) -> str:
    """Formats a value with 3 decimals, ``-`` if it is missing or NaN.

    Args:
        x: Rate or mean to print (TPR, bit accuracy, metric value).
    """
    return "-" if x is None or math.isnan(x) else f"{x:.3f}"


def _d(x: float, ref: float) -> str:
    """Formats the signed difference ``x - ref``, ``-`` if one of the two is missing.

    Args:
        x: Measure on the attacked samples.
        ref: Value without attack.
    """
    return "-" if any(v is None or math.isnan(v) for v in (x, ref)) else f"{x - ref:+.3f}"


@dataclass
class CellData:
    """Measures without attack of a configuration in a cell (model, level).

    Attributes:
        config: Configuration of the cell.
        adapter: Adapter of the method, which decodes the secondary scores.
        bits: Bits of the message of the method.
        tau: Calibrated threshold of the main score.
        secondary: Calibrated threshold of every secondary score.
        clean: :func:`band_stats` of the marked samples without attack.
    """

    config: Config
    adapter: Any
    bits: int
    tau: float
    secondary: dict[str, float]
    clean: dict[str, dict[str, float]]


class Reporter:
    """Reads the artifacts and writes the lines of the report.

    Attributes:
        cfg: Configuration of the experiment.
        configs: Configurations of the report.
        t_levels: Levels of the calibration (for example ``L1 L2``).
        stage: ``MetricsStage``, for the adapters and the message bits.
        store: Store of the artifacts read.
        cap: Module ``report_capacity.py``.
        bands: Site bands (``report_capacity.SITE_BANDS``).
    """

    def __init__(self, cfg: Any, configs: Sequence[Config], t_levels: Sequence[str]) -> None:
        """Opens the artifact store and the ``metrics`` stage.

        Args:
            cfg: Configuration of the experiment (``paths.artifacts``).
            configs: Configurations of the report.
            t_levels: Levels whose samples calibrated the thresholds (for example ``L1 L2``).
        """
        from bench.pipeline.stages.metrics import MetricsStage
        from bench.store.artifact_store import ArtifactStore

        self.cfg = cfg
        self.configs = list(configs)
        self.t_levels = list(t_levels)
        self.stage = MetricsStage(cfg)
        self.store = ArtifactStore(Path(cfg.paths.artifacts))
        self.cap = _capacity()
        self.bands = self.cap.SITE_BANDS

    def info(self, c: Config, model: str, level: str, lang: str, split: str,
             point: Point | None = None) -> dict[str, Any]:  # fmt: skip
        """Returns the description of a cell, with the attack point if given.

        Args:
            c: Configuration of the cell.
            model: Generator model of the cell.
            level: Data level of the cell.
            lang: Language of the cell.
            split: Data split of the cell (``dev``).
            point: Attack point (``None`` without attack).
        """
        base = {"method": c.method, "model_id": model, "config_hash": c.config_hash,
                "level": level, "language": lang, "split": split}  # fmt: skip
        if point is not None:
            base.update(attack_id=point.attack_id, attack_params_hash=point.params_hash)
        return base

    def table(self, info: dict[str, Any]) -> pd.DataFrame:
        """Returns the table of the cell (``report_capacity.cell_table``) with the expected message.

        The expected message of the samples (``expected``: marked or attacked, per ``sample_id``) is
        the same as in ``metrics``.

        Args:
            info: Description of the cell (:meth:`info`).
        """
        from bench.pipeline.stages.attack import attacked_ref
        from bench.pipeline.stages.watermark import watermarked_ref

        table = self.cap.cell_table(self.store, info)
        keys = ("method", "model_id", "config_hash", "level", "language", "split")
        method, model, h, level, lang, split = (info[k] for k in keys)
        if info.get("attack_id"):
            ref = attacked_ref(info["attack_id"], info["attack_params_hash"], method, model, h,
                               level, lang, split)  # fmt: skip
        else:
            ref = watermarked_ref(method, model, h, level, lang, split)
        samples = self.store.read_table(ref)
        expected = dict(zip(samples["sample_id"], samples["expected_message"], strict=True))
        out: pd.DataFrame = table.assign(expected=[expected.get(s) for s in table["sample_id"]])
        return out

    def cell(self, c: Config, model: str, level: str, lang: str, split: str) -> CellData:
        """Returns the measures without attack of a configuration in a cell.

        Args:
            c: Configuration of the cell.
            model: Generator model of the cell.
            level: Data level of the cell.
            lang: Language of the cell.
            split: Data split of the cell (``dev``).
        """
        from bench.domain.models import ThresholdSet
        from bench.pipeline.stages.calibrate import threshold_ref

        thresholds = self.store.read_model(
            threshold_ref(c.method, model, lang, c.config_hash, self.t_levels), ThresholdSet
        )
        adapter = self.stage.adapter(c.method)
        bits = self.stage._message_bits(c.method)
        table = self.table(self.info(c, model, level, lang, split))
        secondary = {
            n: float(thresholds.secondary[n]["threshold"])
            for n in secondary_names(table, adapter)
            if n in thresholds.secondary
        }
        tau = float(thresholds.threshold)
        clean = band_stats(table, bits, tau, adapter, secondary, self.bands)
        return CellData(c, adapter, bits, tau, secondary, clean)

    def attacked(self, d: CellData, point: Point, model: str, level: str, lang: str,
                 split: str) -> dict[str, dict[str, float]] | None:  # fmt: skip
        """Returns :func:`band_stats` of the attacked samples of a point (``None`` if missing).

        Args:
            d: Measures without attack of the cell.
            point: Grid point of the attack (:class:`Point`).
            model: Generator model of the cell.
            level: Data level of the cell.
            lang: Language of the cell.
            split: Data split of the cell (``dev``).
        """
        from bench.pipeline.stages.attack import attacked_subject
        from bench.pipeline.stages.detect import detection_ref

        ref = detection_ref(d.config.method, model, d.config.config_hash,
                            attacked_subject(point.attack_id, point.params_hash), level, lang,
                            split)  # fmt: skip
        if not self.store.exists(ref):
            return None
        info = self.info(d.config, model, level, lang, split, point)
        table = self.table(info)
        return band_stats(table, d.bits, d.tau, d.adapter, d.secondary, self.bands)

    def metric_lines(self, d: CellData, point: Point, model: str, level: str, lang: str,
                     split: str) -> list[str]:  # fmt: skip
        """Returns the values of the ``metrics`` stage, marked then attacked.

        They cover all the samples and carry the interval.

        Args:
            d: Measures without attack of the cell.
            point: Grid point of the attack (:class:`Point`).
            model: Generator model of the cell.
            level: Data level of the cell.
            lang: Language of the cell.
            split: Data split of the cell (``dev``).
        """
        from bench.pipeline.stages.metrics import metrics_ref

        c = d.config

        def read(attack: tuple[str, str] | None) -> dict[str, Any]:
            """Returns the metrics of the cell by name (empty if missing)."""
            ref = metrics_ref(c.method, model, c.config_hash, level, lang, split, self.t_levels,
                              attack)  # fmt: skip
            if not self.store.exists(ref):
                return {}
            t = self.store.read_table(ref)
            return {r["name"]: r for r in t.to_dict(orient="records")}

        clean, att = read(None), read((point.attack_id, point.params_hash))
        if not att:
            return [f"  {c.name}: no metrics of the attacked cell"]
        names = ["tpr_at_fpr", "bit_accuracy", "message_accuracy",
                 *sorted(n for n in att if n.startswith("wrong_attribution_rate_")),
                 "changed_fraction", "pass_at_1"]  # fmt: skip

        def fmt(r: dict[str, Any] | None) -> str:
            """Formats a metric with its interval, ``-`` if missing."""
            if not r:
                return "-"
            return f"{_v(r['value'])} [{_v(r['ci_low'])},{_v(r['ci_high'])}]"

        parts = [f"{n} {fmt(clean.get(n))} -> {fmt(att.get(n))}" for n in names if n in att]
        return [f"  {c.name}:", *(f"    {p}" for p in parts)]


def point_table(rep: Reporter, cells: Sequence[CellData], point: Point,
                where: tuple[str, str, str, str]) -> list[str]:  # fmt: skip
    """Returns the table of a point: configurations × bands, with the differences from no attack.

    Args:
        rep: Reader of the artifacts.
        cells: Measures without attack of every configuration in the cell.
        point: Grid point of the attack (:class:`Point`).
        where: (model, level, language, split) of the cell.
    """
    model, level, lang, split = where
    names = sorted({n for d in cells for n in d.secondary})
    cols = ["tpr_cal", "tpr_2", "bit_acc", *(f"wa_{n}" for n in names)]
    head = f"  {'config':<28}{'band':<16}{'n':>6}" + "".join(f"{c:>16}{'Δ':>8}" for c in cols)
    lines = [f"### {point.label}  [params {point.params_hash}]  {model} {level} {lang} {split}",
             head]  # fmt: skip
    metric: list[str] = []
    for d in cells:
        stats = rep.attacked(d, point, model, level, lang, split)
        if stats is None:
            lines.append(f"  {d.config.name:<28}no detection of the attacked samples")
            continue
        for label, row in stats.items():
            if row["n"] == 0:
                continue
            ref = d.clean[label]
            vals = "".join(
                f"{_v(row.get(c, math.nan)):>16}{_d(row.get(c, math.nan), ref.get(c, math.nan)):>8}"
                for c in cols
            )
            lines.append(f"  {d.config.name:<28}{label:<16}{int(row['n']):>6}{vals}")
        metric += rep.metric_lines(d, point, model, level, lang, split)
    return [*lines, "  metrics stage, all samples (marked -> attacked, CI):", *metric, ""]


def rename_curve(rep: Reporter, cells: Sequence[CellData], points: Sequence[Point],
                 where: tuple[str, str, str, str]) -> list[str]:  # fmt: skip
    """Returns, for T1.4, the TPR (all the samples) as r varies, for random and natural names.

    Args:
        rep: Reader of the artifacts.
        cells: Measures without attack of every configuration in the cell.
        points: Grid points of T1.4.
        where: (model, level, language, split) of the cell.
    """
    model, level, lang, split = where
    lines = [f"### T1.4 TPR by r (all samples)  {model} {level} {lang} {split}"]
    theoretical = f"theoretical threshold score >= {THEORETICAL_THRESHOLD:g}"
    for col, title in (("tpr_cal", "calibrated threshold"), ("tpr_2", theoretical)):
        lines.append(f"  {title}:")
        lines.append(f"  {'config':<28}{'names':<10}{'r=0':>8}"
                     + "".join(f"{f'r={r:g}':>8}" for r in RATIOS))  # fmt: skip
        for d in cells:
            for kind in ("random", "natural"):
                vals = []
                for r in RATIOS:
                    p = next((q for q in points if q.attack_id == "T1.4"
                              and q.params.get("ratio") == r
                              and q.params.get("name_kind") == kind), None)  # fmt: skip
                    stats = rep.attacked(d, p, model, level, lang, split) if p else None
                    vals.append(_v(stats["all"][col]) if stats else "-")
                lines.append(f"  {d.config.name:<28}{kind:<10}{_v(d.clean['all'][col]):>8}"
                             + "".join(f"{v:>8}" for v in vals))  # fmt: skip
    return [*lines, ""]


def main(argv: Sequence[str] | None = None) -> int:
    """Prints or writes the report; returns 0, or 1 on an error.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--config", type=Config.parse, action="append", required=True,
                   help="method:hash[:label], repeatable")  # fmt: skip
    p.add_argument("--models", nargs="+", help="default: models of the configuration")
    p.add_argument("--levels", nargs="+", default=["L1", "L2"])
    p.add_argument("--threshold-levels", nargs="+", help="calibration levels (default: --levels)")
    p.add_argument("--language", default="python")
    p.add_argument("--split", default="dev")
    p.add_argument("--report", type=Path, help="output file (default stdout; must not exist)")
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)
    if args.split == "test":
        print("[ERROR] development check only: --split test is not allowed", file=sys.stderr)
        return 1
    if args.report is not None and args.report.exists():
        print(f"[ERROR] {args.report} already exists (logs are never overwritten)", file=sys.stderr)
        return 1

    from bench.config.builder import load_experiment

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    cfg = load_experiment([*paths, "stage=metrics", *args.overrides])
    t_levels = args.threshold_levels or args.levels
    rep = Reporter(cfg, args.config, t_levels)
    points = attack_points(args.language)
    lines = [
        "# robustness on development (scripts/report_attacks_dev.py), "
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}, {socket.gethostname()}",
        f"# configs: {', '.join(c.name for c in args.config)}",
        f"# thresholds of levels {' '.join(t_levels)} (no recalibration) and theoretical "
        f"score >= {THEORETICAL_THRESHOLD:g}; split {args.split}, language {args.language}",
        "# Δ = attacked - marked without attack, same samples (n_sites of the parent);"
        " wa_<name> = wrong_attribution_rate_<name>",
        f"# points: {len(CHOSEN)} chosen first, then the other "
        f"{sum(q.chosen is None for q in points)} of the full grids",
        "",
    ]
    for model in args.models or list(cfg.models):
        for level in args.levels:
            where = (model, level, args.language, args.split)
            cells = [rep.cell(c, model, level, args.language, args.split) for c in args.config]
            lines.append(f"## {model} {level}: thresholds "
                         + ", ".join(f"{d.config.name} {d.tau:.6g}" for d in cells))  # fmt: skip
            lines.append("")
            for i, point in enumerate(points):
                if i == len(CHOSEN):
                    lines += ["## other points of the full grids", ""]
                lines += point_table(rep, cells, point, where)
            lines += rename_curve(rep, cells, points, where)
    text = "\n".join(lines) + "\n"
    if args.report is None:
        sys.stdout.write(text)
    else:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as fh:
            fh.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
