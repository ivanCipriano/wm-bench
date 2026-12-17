"""Last round on dev before the freeze (P4+P5 reduced, multimark pipeline v1.3.11 and v1.3.14).

The pipeline is ``PIPELINE_metodo.md``, the specification of the MultiMark library, P4 and P5 are
its phases and v1.x.y are its versions. Same structure as round 4 (``scripts/report_round4.py``) on
all the configurations given with ``--config method:hash[:label]``: the points of P4 at library
commit b2b6c18 (``mcss``, B, D and the five ablations of B), those of the earlier rounds and, as a
reference, the ``mcss`` configurations. For every configuration, on L1 and L2 dev and for every
model:

1. **identical embedding** (``--pair method:new:old[:label]``, ``scripts/check_embed_identity.py``):
   ``mcss``, B and D at b2b6c18 against the cells already measured with the same options. With
   ``--same new=old`` (labels) the AUROC of ``adversarial_logreg`` and of ``adversarial_unixcoder``
   of the new configuration is read from the old cell: their imperceptibility is not measured again
   (decision of the user of 23 November 2026). The report marks it (``borrowed``), and it holds only
   if the identity check succeeded;
2. constraints, AUROC of ``adversarial_logreg`` and inconsistent renamings per cell, and **rules 1
   and 2 of v1.3.10** on all the ``multimark`` points given, as a confirmation (``Round4``);
3. **ablations next to B** (``--b`` and ``--ablation``), per condition: without attack, the points
   of S, the two points of T1.6 and the three of T2.5; TPR at the calibrated threshold, simple mean
   of the four cells (v1.3.4) with the difference from B, then per cell; below, mean over S, largest
   ΔPass@1, FPR on human code at the theoretical threshold, AUROC of ``adversarial_logreg`` and
   ``adversarial_unixcoder`` (mean of the cells and largest difference from B), inconsistent
   renamings and mean sites. The ablations of ``--one-bit`` (V0 and V1) run at 1 bit per name
   (``names.bits_per_name = 2`` is allowed only with V2), so a second table also puts them next to
   the base ``--base`` (``3c1bd11758fc``, V2 at 1 bit per name), from which they differ only in the
   names variant (request of the user of 23 November 2026);
4. **T2.5 per point and per method**: per configuration (first ``mcss``, then ``multimark``) and per
   point of T2.5, TPR at the calibrated threshold and at the theoretical threshold ``score >= 2``
   per cell and on average, difference from the marked samples without attack, share of ``APPLIED``
   samples and mean added lines of code (``attack_detail.added_loc``);
5. **reading at 8 and 16 bits** for B and D (``--bits``; PIPELINE §6.3, row "message length", and
   §5.11, v1.3.2), without embedding again: the main score does not depend on the message length but
   on the number K of identifiers among which the sample is attributed, so the reading at ``m`` bits
   is the point K = 2^m of the attribution curve (decision of the user of 23 November 2026). From
   the ``(A, N)`` already saved, p = 10^(−score) and ``score_K = −log10(1 − (1 − p)^K)`` (Šidák,
   ``report_round3.sidak``): TPR with ``score_K >= 2`` (theoretical threshold) for K = 1 (the
   register of a single message), 2^8, 2^16 and 2^24, per site band, on the marked samples without
   attack and under T1.4 natural r = 1.0 (``report_round3.CURVE_POINT``). The whole curve is in
   ``P4_capacity_dev.txt``.

Inconsistent renamings: ``multimark.rename_check`` (``scripts/check_rename_dev.py``) from the copy
``--multimark`` (commit that must start with ``--expect-commit``).

It runs in **bench-core**, read only, dev only::

    python scripts/report_p4.py --config mcss:<hash>:mcss_new ... --config multimark:<hash>:B ...
        --b B --ablation B_V0 ... --bits B D --same B=r4_B ... --pair multimark:<new>:<old>:B ...
        [--base multimark] [--mcss mcss_new] [--multimark DIR] [--expect-commit SHA]
        [--levels L1 L2] [--report FILE] [override ...]

``--report`` must not exist (logs are never overwritten); ``--split test`` is not allowed.

Attributes:
    REPO_ROOT: Root of the repository, parent of the ``scripts`` folder.
    r4: Module ``report_round4.py``, loaded from its file.
    cei: Module ``check_embed_identity.py``, loaded from its file.
    r3: Module ``report_round3.py``, as loaded by ``r4``.
    crd: Module ``check_rename_dev.py``, as loaded by ``r4``.
    rad: Module ``report_attacks_dev.py``, as loaded by ``r4``.
    Config: ``report_attacks_dev.Config``: a configuration given with ``--config``.
    _v: ``report_attacks_dev._v``: formats a rate.
    _pct: ``report_round4._pct``: formats a fraction as a percentage.
    P4_COMMIT: Commit of the MultiMark library of P4 (default of ``--expect-commit``).
    EXTRA_ATTACKS: Attacks added to the conditions of round 4.
    UNIXCODER: Name of the ``adversarial_unixcoder`` AUROC metric.
    BITS_K: (bits, K) pairs of the reading at m bits: the reading at m bits is K = 2^m.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> Any:
    """Returns a script of ``scripts/`` as a module (the same loader as ``report_round4``).

    Args:
        name: File name of the script, without ``.py``.
    """
    import importlib.util

    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


r4 = _load("report_round4")
cei = _load("check_embed_identity")
r3, crd, rad = r4.r3, r4.crd, r4.rad
Config = rad.Config
_v, _pct = rad._v, r4._pct

P4_COMMIT = "b2b6c18"
EXTRA_ATTACKS = ("T1.6", "T2.5")
UNIXCODER = "adversarial_unixcoder_auroc_oof"
BITS_K = ((24, 1), (8, 2**8), (16, 2**16), (24, 2**24))


def imperceptibility_cell(store: Any, c: Any, model: str, level: str, lang: str, split: str,
                          name: str) -> tuple[float, float, float]:  # fmt: skip
    """Returns the out-of-fold AUROC of a classifier with its CI (``metrics_imperceptibility``).

    Args:
        store: Store of the artifacts read.
        c: Configuration of the cell.
        model: Generator model of the cell (``model_id``).
        level: Data level of the cell (``L1`` or ``L2``).
        lang: Language of the cell.
        split: Data split of the cell (``dev``).
        name: Name of the metric (for example ``adversarial_unixcoder_auroc_oof``).

    Returns:
        Value, lower and upper bound; NaN if the table or the metric is missing.
    """
    from bench.pipeline.stages.imperceptibility import imperceptibility_ref

    ref = imperceptibility_ref(c.method, model, c.config_hash, level, lang, split)
    if not store.exists(ref):
        return math.nan, math.nan, math.nan
    t = store.read_table(ref)
    rows = t[t["name"] == name]
    if not len(rows):
        return math.nan, math.nan, math.nan
    row = rows.iloc[0]

    def num(x: Any) -> float:
        """Returns a value as a float, NaN if it is missing."""
        return math.nan if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)

    return num(row["value"]), num(row.get("ci_low")), num(row.get("ci_high"))


def attack_detail_stats(table: Any) -> dict[str, float]:
    """Returns the ``APPLIED`` share and the mean added lines of a table of attacked samples.

    The mean of ``attack_detail.added_loc`` is taken over the ``APPLIED`` samples.

    Args:
        table: Attacked samples (``attack_status``, ``attack_detail``).

    Returns:
        ``n``, ``applied`` and ``added_loc``.
    """
    n = len(table)
    if not n:
        return {"n": 0, "applied": math.nan, "added_loc": math.nan}
    applied = [str(s) == "APPLIED" for s in table["attack_status"]]
    locs = []
    for ok, raw in zip(applied, table["attack_detail"], strict=True):
        if ok and isinstance(raw, str) and raw:
            locs.append(float(json.loads(raw).get("added_loc") or 0))
    return {"n": n, "applied": sum(applied) / n,
            "added_loc": sum(locs) / len(locs) if locs else math.nan}  # fmt: skip


def bits_stats(table: Any, cap: Any, bands: Sequence[Any]) -> dict[str, dict[str, float]]:
    """Returns, per site band, ``n`` and the TPR with ``score_K >= 2`` for the K of ``BITS_K``.

    Args:
        table: Detection table of the cell (``score``, ``status``, ``embed_status``, ``n_sites``).
        cap: Module ``report_capacity.py``, with the band functions.
        bands: Site bands (``report_capacity.SITE_BANDS``).
    """
    import pandas as pd

    t = table.reset_index(drop=True)
    scores = pd.to_numeric(t["score"], errors="coerce").astype(float)
    cols = {
        f"K{k}": [r3._detected(r3.sidak(s, k), st, e, r3.THEORETICAL_THRESHOLD)
                  for s, st, e in zip(scores, t["status"], t["embed_status"], strict=True)]
        for _, k in BITS_K
    }  # fmt: skip
    frame = pd.DataFrame(cols).astype(float)
    band = r3._band_series(t, cap, bands)
    out: dict[str, dict[str, float]] = {}
    for label in r3.band_labels(cap, bands):
        sel = r3._select(band, label)
        n = int(sel.sum())
        out[label] = {"n": n, **{c: float(frame[c][sel].mean()) if n else math.nan
                                 for c in frame.columns}}  # fmt: skip
    return out


def _mean(values: Sequence[float]) -> float:
    """Returns the mean of the values, NaN if there are none or one is NaN.

    Args:
        values: Measures of the cells, one per cell.
    """
    vals = list(values)
    return math.nan if not vals or any(math.isnan(x) for x in vals) else sum(vals) / len(vals)


def _dmax(values: Sequence[float]) -> float:
    """Returns the largest of the values, NaN if there are none or one is NaN.

    Args:
        values: Differences from the reference, one per cell.
    """
    vals = list(values)
    return math.nan if not vals or any(math.isnan(x) for x in vals) else max(vals)


class P4(r4.Round4):
    """Measures of round 4 plus T1.6, T2.5, ``adversarial_unixcoder`` and the reading at 8/16 bits.

    Attributes:
        same: New configuration name -> name of the cell with the same embedding (``--same``).
        extra_points: Points of T1.6 and T2.5.
        extra: Configuration -> condition -> cell -> measures (``all``).
        unix: Configuration -> cell -> AUROC of ``adversarial_unixcoder`` with its CI.
        t25: Configuration -> point of T2.5 -> cell -> ``APPLIED`` share and added lines.
        clean: Configuration -> cell -> measures without attack (``all``).
        lang: Language of the cells.
        split: Data split of the cells.
    """

    def __init__(self, rep: Any, configs: Sequence[Any], check: Any, language: str,
                 same: dict[str, str] | None = None) -> None:  # fmt: skip
        """Prepares the measures of round 4 and the extra conditions.

        Args:
            rep: ``report_attacks_dev.Reporter`` that reads the artifacts.
            configs: Configurations of the report.
            check: ``check_renaming`` of the imported MultiMark copy.
            language: Language of the cells (``--language``, ``python`` by default).
            same: New configuration name -> name of the cell with the same embedding.
        """
        super().__init__(rep, configs, check, language)
        self.same = dict(same or {})  # new name -> name of the cell with the same embedding
        self.extra_points = rad.attack_points(language, EXTRA_ATTACKS)
        self.extra: dict[str, dict[str, dict[str, dict[str, float]]]] = {
            c.name: {} for c in configs
        }  # config -> condition -> cell -> measures ("all")
        self.unix: dict[str, dict[str, tuple[float, float, float]]] = {c.name: {} for c in configs}
        self.t25: dict[str, dict[str, dict[str, dict[str, float]]]] = {c.name: {} for c in configs}
        self.clean: dict[str, dict[str, dict[str, float]]] = {c.name: {} for c in configs}
        self.lang, self.split = language, "dev"

    @property
    def conditions(self) -> list[str]:
        """Returns the conditions of round 3 followed by the points of T1.6 and T2.5."""
        return [*self.r3.conditions, *(p.label for p in self.extra_points)]

    def collect(self, models: Sequence[str], levels: Sequence[str], lang: str, split: str) -> None:
        """Collects the measures of round 4 and those of T1.6, T2.5 and ``adversarial_unixcoder``.

        The configurations of ``--same`` take the imperceptibility of the cell with the same
        embedding.

        Args:
            models: Generator models of the cells (``model_id``).
            levels: Data levels of the cells (L1 and L2 dev).
            lang: Language of the cells.
            split: Data split of the cells (``dev``).
        """
        super().collect(models, levels, lang, split)
        self.lang, self.split = lang, split
        rep = self.rep
        for model in models:
            for level in levels:
                cell = f"{model} {level}"
                for c in self.configs:
                    self.unix[c.name][cell] = imperceptibility_cell(
                        rep.store, c, model, level, lang, split, UNIXCODER
                    )
                    try:
                        d = rep.cell(c, model, level, lang, split)
                    except Exception:  # cell without attack missing: measures absent
                        continue
                    self.clean[c.name][cell] = d.clean["all"]
                    for point in [*self.r3.points, *self.extra_points]:
                        stats = rep.attacked(d, point, model, level, lang, split)
                        by_cell = self.extra[c.name].setdefault(point.label, {})
                        if stats is not None:
                            by_cell[cell] = stats["all"]
                        if point.attack_id == "T2.5":
                            self.t25[c.name].setdefault(point.label, {})[cell] = self._t25_detail(
                                c, point, model, level, lang, split
                            )
        for new, old in self.same.items():
            self.data[new].logreg = dict(self.data[old].logreg)
            self.unix[new] = dict(self.unix[old])

    def _t25_detail(self, c: Any, point: Any, model: str, level: str, lang: str,
                    split: str) -> dict[str, float]:  # fmt: skip
        """Returns ``APPLIED`` share and added lines of a T2.5 point in a cell.

        Args:
            c: Configuration of the cell.
            point: Point of T2.5.
            model: Generator model of the cell (``model_id``).
            level: Data level of the cell (``L1`` or ``L2``).
            lang: Language of the cell.
            split: Data split of the cell (``dev``).
        """
        from bench.pipeline.stages.attack import attacked_ref

        ref = attacked_ref(point.attack_id, point.params_hash, c.method, model, c.config_hash,
                           level, lang, split)  # fmt: skip
        if not self.rep.store.exists(ref):
            return {"n": 0, "applied": math.nan, "added_loc": math.nan}
        return attack_detail_stats(self.rep.store.read_table(ref))

    def cond_cell(self, name: str, cond: str, cell: str, key: str = "tpr_cal") -> float:
        """Returns a measure of a condition in a cell (NaN if it is missing).

        Args:
            name: Configuration name: label and ``config_hash`` (``Config.name``).
            cond: Condition (``report_round3.NO_ATTACK`` or the label of a point).
            cell: Cell, ``"<model> <level>"``.
            key: Measure to read (TPR at the calibrated threshold by default).
        """
        if cond == r3.NO_ATTACK:
            return float(self.clean[name].get(cell, {}).get(key, math.nan))
        stats = self.extra[name].get(cond, {}).get(cell)
        return math.nan if stats is None else float(stats.get(key, math.nan))

    def cond_mean(self, name: str, cond: str) -> float:
        """Returns the simple mean of the cells (v1.3.4; for S it matches ``Round3``).

        Args:
            name: Configuration name: label and ``config_hash`` (``Config.name``).
            cond: Condition (``report_round3.NO_ATTACK`` or the label of a point).
        """
        return _mean([self.cond_cell(name, cond, cell) for cell in self.cells])

    def identity_lines(self, pairs: Sequence[Any], models: Sequence[str],
                       levels: Sequence[str]) -> tuple[list[str], bool]:  # fmt: skip
        """Returns the lines of the embedding identity check and whether all pairs are identical.

        Args:
            pairs: Pairs of ``--pair`` (new and old configuration).
            models: Generator models of the cells.
            levels: Data levels of the cells.
        """
        if not pairs:
            return [], True
        body, ok = cei.run(self.rep.store, pairs, models, levels, self.lang, self.split)
        head = ["## embedding identity of mcss, B and D at b2b6c18 with the measured cells "
                "(scripts/check_embed_identity.py)"]  # fmt: skip
        return [*head, *body, ""], ok

    def borrowed_lines(self, identical: bool) -> list[str]:
        """Returns the line that lists the imperceptibility borrowed with ``--same``.

        Args:
            identical: Whether the embedding identity check succeeded.
        """
        if not self.same:
            return []
        state = ("identity verified" if identical
                 else "IDENTITY NOT VERIFIED: the borrowed values do not hold")  # fmt: skip
        pairs = "; ".join(f"{n} <- {o}" for n, o in self.same.items())
        return [f"## imperceptibility borrowed from the cells with the same embedding ({state}): "
                f"{pairs}", ""]  # fmt: skip

    def ablation_section(self, b: Any, ablations: Sequence[Any], base: Any = None,
                         one_bit: Sequence[Any] = ()) -> list[str]:  # fmt: skip
        """Returns the ablations next to B per condition (section 3 of the module docstring).

        The ablations at 1 bit per name (``one_bit``: V0 and V1) are also put next to ``base`` (1
        bit per name, V2).

        Args:
            b: Configuration B (``--b``).
            ablations: Ablations of B (``--ablation``).
            base: Base configuration (``--base``).
            one_bit: Ablations at 1 bit per name (``--one-bit``).
        """
        if not ablations:
            return []
        out = self._compare(
            b, ablations,
            f"## ablations next to {b.name}, one factor at a time (§6.3): TPR at the calibrated "
            "threshold, simple mean of the 4 cells (Δ from B)",
        )  # fmt: skip
        if base is not None and one_bit:
            labels = ", ".join(c.label for c in one_bit)
            out += self._compare(
                base, one_bit,
                f"## {labels} next to the base {base.name}: they run at 1 bit per name "
                "(names.bits_per_name = 2 is allowed only with V2), so besides B (2 bits per "
                "name, V2) they are compared with the base, which differs from them only in the "
                "names variant (V2, 1 bit per name); TPR at the calibrated threshold, simple mean "
                "of the 4 cells (Δ from the base)",
            )  # fmt: skip
        return out

    def _compare(self, b: Any, others: Sequence[Any], header: str) -> list[str]:
        """Returns the table of ``others`` next to the reference ``b`` (Δ from ``b``).

        Args:
            b: Reference configuration.
            others: Configurations compared with ``b``.
            header: First line of the table.
        """
        cols = [b, *others]
        width = max(18, *(len(c.label) + 2 for c in cols))
        tag = b.label
        out = [header, "  " + f"{'condition':<30}"
               + "".join(f"{c.label:>{width}}" for c in cols)]  # fmt: skip
        for cond in self.conditions:
            ref = self.cond_mean(b.name, cond)
            vals = []
            for c in cols:
                x = self.cond_mean(c.name, cond)
                vals.append(f"{_v(x)}" if c is b else f"{_v(x)} ({rad._d(x, ref)})")
            label = "none" if cond == r3.NO_ATTACK else cond
            out.append("  " + f"{label:<30}" + "".join(f"{v:>{width}}" for v in vals))
        out += ["", "  per cell (TPR at the calibrated threshold):"]
        for cond in self.conditions:
            label = "none" if cond == r3.NO_ATTACK else cond
            for cell in self.cells:
                parts = " ".join(
                    f"{c.label} {_v(self.cond_cell(c.name, cond, cell))}" for c in cols
                )
                out.append(f"    {label} | {cell}: {parts}")
        out += ["", "  " + f"{'measure':<30}" + "".join(f"{c.label:>{width}}" for c in cols)]
        rows: list[tuple[str, list[str]]] = []
        rows.append(("mean_S", [_v(self.data[c.name].mean_s) for c in cols]))
        rows.append(("max ΔPass@1 pp", [_v(self.data[c.name].dp_max) for c in cols]))
        levels = sorted({lv for d in self.data.values() for lv in d.fprs})
        for lv in levels:
            rows.append((f"FPR_2 {lv}", [_v(self.data[c.name].fprs.get(lv, math.nan))
                                         for c in cols]))  # fmt: skip
        for title, getter in (("logreg AUROC", lambda n: self.data[n].logreg),
                              ("unixcoder AUROC", lambda n: self.unix[n])):  # fmt: skip
            means, deltas = [], []
            for c in cols:
                vals = getter(c.name)
                means.append(_v(_mean([vals.get(cell, (math.nan,))[0] for cell in self.cells])))
                ref = getter(b.name)
                d = _dmax([vals.get(cell, (math.nan,))[0] - ref.get(cell, (math.nan,))[0]
                           for cell in self.cells])  # fmt: skip
                deltas.append("-" if c is b else rad._d(d, 0.0))
            rows.append((f"{title} (mean)", means))
            rows.append((f"{title} max Δ from {tag}", deltas))
        rows.append(("inconsistent renaming (max)", [_pct(self.data[c.name].rename_max)
                                                     for c in cols]))  # fmt: skip
        rows.append(("renames/sample", [_v(self.data[c.name].renames) for c in cols]))
        for field in r4.SITE_FIELDS:
            rows.append((f"{field} (mean)", [
                _v(_mean([self.data[c.name].sites.get(cell, {}).get(field, math.nan)
                          for cell in self.cells])) for c in cols]))  # fmt: skip
        for title, vals in rows:
            out.append("  " + f"{title:<30}" + "".join(f"{v:>{width}}" for v in vals))
        borrowed = [c.label for c in cols if c.name in self.same]
        if borrowed:
            out.append(f"  (imperceptibility of {', '.join(borrowed)} read from the cells with the "
                       "same embedding)")  # fmt: skip
        return [*out, ""]

    def t25_section(self, configs: Sequence[Any]) -> list[str]:
        """Returns T2.5 per point and per method (section 4 of the module docstring).

        Args:
            configs: Configurations of the section (``--t25``).
        """
        points = [p for p in self.extra_points if p.attack_id == "T2.5"]
        if not points:
            return []
        ordered = sorted(configs, key=lambda c: (c.method != "mcss", 0))
        out = ["## T2.5 dilution per point and per method: TPR at the calibrated threshold "
               "(tpr_cal) and at score >= 2 (tpr_2), Δ from the marked samples without attack, "
               "share APPLIED and mean added lines of code",
               "  " + f"{'method':<10}{'config':<34}{'point':<30}{'cell':<30}{'tpr_cal':>9}"
               f"{'Δ':>8}{'tpr_2':>9}{'Δ':>8}{'applied':>9}{'add_loc':>9}"]  # fmt: skip
        for p in points:
            for c in ordered:
                cal, two = [], []
                for cell in self.cells:
                    att = self.extra[c.name].get(p.label, {}).get(cell)
                    clean = self.clean[c.name].get(cell, {})
                    det = self.t25[c.name].get(p.label, {}).get(cell, {})
                    if att is None:
                        out.append(f"  {c.method:<10}{c.name:<34}{p.label:<30}{cell:<30}"
                                   "no detection of the attacked samples")  # fmt: skip
                        cal.append(math.nan)
                        two.append(math.nan)
                        continue
                    cal.append(float(att["tpr_cal"]))
                    two.append(float(att["tpr_2"]))
                    out.append(
                        f"  {c.method:<10}{c.name:<34}{p.label:<30}{cell:<30}"
                        f"{_v(att['tpr_cal']):>9}"
                        f"{rad._d(att['tpr_cal'], clean.get('tpr_cal', math.nan)):>8}"
                        f"{_v(att['tpr_2']):>9}"
                        f"{rad._d(att['tpr_2'], clean.get('tpr_2', math.nan)):>8}"
                        f"{_v(det.get('applied', math.nan)):>9}"
                        f"{_v(det.get('added_loc', math.nan)):>9}"
                    )
                clean_cal = _mean([self.clean[c.name].get(x, {}).get("tpr_cal", math.nan)
                                   for x in self.cells])  # fmt: skip
                out.append(f"  {c.method:<10}{c.name:<34}{p.label:<30}{'mean of the cells':<30}"
                           f"{_v(_mean(cal)):>9}{rad._d(_mean(cal), clean_cal):>8}"
                           f"{_v(_mean(two)):>9}")  # fmt: skip
            out.append("")
        return out

    def bits_section(self, configs: Sequence[Any]) -> list[str]:
        """Returns the reading at 8 and 16 bits (section 5 of the module docstring).

        Args:
            configs: Configurations read at 8 and 16 bits (``--bits``).
        """
        if not configs:
            return []
        rep = self.rep
        curve_point = next((q for q in self.r3.points if q.attack_id == r3.CURVE_POINT[0]
                            and r3.CURVE_POINT[1].items() <= q.params.items()), None)  # fmt: skip
        heads = "".join(f"{f'K=1 ({b}b)' if k == 1 else f'2^{b} ({b}b)':>13}" for b, k in BITS_K)
        out = ["## message length 8 and 16 bits read without embedding again (v1.3.2, §5.11): "
               "the reading at m bits is the point K = 2^m of the attribution curve; TPR with "
               f"score_K >= {r3.THEORETICAL_THRESHOLD:g} (Šidák from the saved (A, N))",
               f"  {'config':<34}{'cell':<26}{'condition':<26}{'band':<16}{'n':>6}"
               f"{heads}"]  # fmt: skip
        for c in configs:
            for cell in self.cells:
                model, level = cell.split(" ", 1)
                for point in (None, curve_point):
                    what = "no attack" if point is None else point.label
                    try:
                        table = rep.table(rep.info(c, model, level, self.lang, self.split, point))
                    except Exception as exc:  # detection missing: reported
                        out.append(f"  {c.name:<34}{cell:<26}{what:<26}no detection "
                                   f"({type(exc).__name__})")  # fmt: skip
                        continue
                    for label, row in bits_stats(table, rep.cap, rep.bands).items():
                        if row["n"] == 0:
                            continue
                        vals = "".join(f"{_v(row[f'K{k}']):>13}" for _, k in BITS_K)
                        out.append(f"  {c.name:<34}{cell:<26}{what:<26}{label:<16}"
                                   f"{int(row['n']):>6}{vals}")  # fmt: skip
        return [*out, ""]


def _labels(by_label: dict[str, Any], labels: Sequence[str], flag: str) -> list[Any]:
    """Returns the configurations of the labels, in order.

    Args:
        by_label: Configurations of ``--config``, keyed by their label.
        labels: Labels given with the option, in the order wanted.
        flag: Option that gave the labels, for the error message.

    Raises:
        ValueError: If a label is not among those of ``--config``.
    """
    missing = [x for x in labels if x not in by_label]
    if missing:
        raise ValueError(f"{flag} {missing}: not among the labels {list(by_label)}")
    return [by_label[x] for x in labels]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parses the command line.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--config", type=Config.parse, action="append", required=True,
                   help="method:hash[:label], repeatable")  # fmt: skip
    p.add_argument("--base", default="multimark", help="label of the base for rule 1")
    p.add_argument("--mcss", default="mcss_new_3c47a1f", help="label of mcss for rule 2")
    p.add_argument("--b", default="B", help="label of B (the ablations are next to it)")
    p.add_argument("--ablation", nargs="*", default=[], help="labels of the ablations of B")
    p.add_argument("--one-bit", nargs="*", default=[],
                   help="ablations at 1 bit per name (V0, V1): also next to --base")  # fmt: skip
    p.add_argument("--bits", nargs="*", default=[], help="labels read at 8 and 16 bits")
    p.add_argument("--t25", nargs="*", help="labels for the T2.5 section (default: all new)")
    p.add_argument("--same", nargs="*", default=[],
                   help="NEW=OLD labels: imperceptibility of NEW read from OLD")  # fmt: skip
    p.add_argument("--pair", type=cei.Pair.parse, action="append", default=[],
                   help="method:new:old[:label] for the embedding identity check")  # fmt: skip
    p.add_argument("--multimark", type=Path, default=crd.DEFAULT_MULTIMARK,
                   help="copy of the MultiMark library with multimark/rename_check.py")  # fmt: skip
    p.add_argument("--expect-commit", default=P4_COMMIT,
                   help="required prefix of the commit of the copy ('' = any)")  # fmt: skip
    p.add_argument("--models", nargs="+", help="default: models of the configuration")
    p.add_argument("--levels", nargs="+", default=["L1", "L2"])
    p.add_argument("--threshold-levels", nargs="+", help="calibration levels (default: --levels)")
    p.add_argument("--language", default="python")
    p.add_argument("--split", default="dev")
    p.add_argument("--report", type=Path, help="output file (default stdout; must not exist)")
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    return p.parse_args(argv)


def resolve_labels(args: argparse.Namespace) -> dict[str, Any]:
    """Returns the configurations of the labels of the options.

    The options are ``--base``, ``--mcss``, ``--b``, ``--ablation``, ``--one-bit``, ``--bits``,
    ``--t25`` (default: the pairs, B, the ablations and the points read at 8/16 bits) and
    ``--same``.

    Args:
        args: Parsed command-line arguments.

    Raises:
        ValueError: If a label is unknown or ``--same`` is malformed.
    """
    by_label = {c.label: c for c in args.config}
    base, mcss, b = _labels(by_label, [args.base, args.mcss, args.b], "--base/--mcss/--b")
    wanted_t25 = args.t25
    if wanted_t25 is None:
        default_t25 = [x.label for x in args.pair] + [args.b, *args.ablation, *args.bits]
        wanted_t25 = list(dict.fromkeys(x for x in default_t25 if x in by_label))
    same: dict[str, str] = {}
    for item in args.same:
        new, sep, old = item.partition("=")
        if not sep:
            raise ValueError(f"--same {item!r}: expected NEW=OLD")
        n_cfg, o_cfg = _labels(by_label, [new, old], "--same")
        same[n_cfg.name] = o_cfg.name
    return {"base": base, "mcss": mcss, "b": b,
            "ablations": _labels(by_label, args.ablation, "--ablation"),
            "one_bit": _labels(by_label, args.one_bit, "--one-bit"),
            "bits": _labels(by_label, args.bits, "--bits"),
            "t25": _labels(by_label, wanted_t25, "--t25"), "same": same}  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    """Prints or writes the report; returns 0, or 1 on an error.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    args = parse_args(argv)
    if args.split == "test":
        print("[ERROR] development round only: --split test is not allowed", file=sys.stderr)
        return 1
    if args.report is not None and args.report.exists():
        print(f"[ERROR] {args.report} already exists (logs are never overwritten)", file=sys.stderr)
        return 1
    try:
        sel = resolve_labels(args)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    base, mcss, b, ablations = sel["base"], sel["mcss"], sel["b"], sel["ablations"]
    bits, t25, same = sel["bits"], sel["t25"], sel["same"]
    try:
        check, commit = crd.load_checker(args.multimark, args.expect_commit)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    from bench.config.builder import load_experiment

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    cfg = load_experiment([*paths, "stage=metrics", *args.overrides])
    t_levels = args.threshold_levels or args.levels
    rep = rad.Reporter(cfg, args.config, t_levels)
    report = P4(rep, args.config, check, args.language, same)
    models = args.models or list(cfg.models)
    report.collect(models, args.levels, args.language, args.split)
    identity, identical = report.identity_lines(args.pair, models, args.levels)
    points = report.r3.points
    n_mm = sum(1 for c in args.config if c.method == "multimark")
    lines = [
        "# P4+P5 reduced on development, last round before the freeze (scripts/report_p4.py), "
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}, {socket.gethostname()}",
        f"# configs: {', '.join(c.name for c in args.config)}",
        f"# base {base.name}, mcss {mcss.name}; ranked: the {n_mm} multimark configurations; "
        f"B {b.name}; ablations {', '.join(a.label for a in ablations) or '-'}",
        f"# thresholds of levels {' '.join(t_levels)} and theoretical score >= "
        f"{r3.THEORETICAL_THRESHOLD:g}; split {args.split}, language {args.language}",
        f"# S = {r3.NO_ATTACK}; " + "; ".join(f"{q.label} [{q.params_hash}]" for q in points),
        "# other conditions: "
        + "; ".join(f"{q.label} [{q.params_hash}]" for q in report.extra_points),
        f"# renaming check: multimark.rename_check from {args.multimark} at commit {commit}",
        "",
        *identity,
        *report.borrowed_lines(identical),
        *report.lines(base, mcss),
        *report.ranking_section(base, mcss),
        *report.ablation_section(b, ablations, base, sel["one_bit"]),
        *report.t25_section(t25),
        *report.bits_section(bits),
        *report.extras_section(),
    ]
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
