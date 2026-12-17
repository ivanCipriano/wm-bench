"""Round 4 on dev (multimark pipeline v1.3.9 and v1.3.10): the two working points.

The pipeline is ``PIPELINE_metodo.md``, the specification of the MultiMark library, and v1.x.y are
its versions; MD numbers are the deviations from the MCSS paper listed in ``docs/audit/mcss.md``.
For every configuration (``--config method:hash[:label]``: the 12 points of round 4, ``mcss``
``ae63f16de28f`` and the 7 configurations of the capacity round as a reference), on L1 and L2 dev
and for every model, the script reads the artifacts already produced and prints:

1. **Prudent configuration** (criterion of v1.3.3, aggregation of v1.3.4): mean over S of the TPR at
   the calibrated threshold (``report_round3``: every condition is the simple mean of the four cells
   model × level). Constraints: ``ΔPass@1`` ≤ 3 pp on every cell without attack; FPR on human code
   at the theoretical threshold ``score >= 2`` ≤ 1% on every level; AUROC of ``adversarial_logreg``
   ≤ base (``--base``, ``3c1bd11758fc``) + 0.10 on every cell; inconsistent renamings ≤ 1% per cell
   (v1.3.9, among the constraints of v1.3.3 according to v1.3.10). The ranking without the renaming
   constraint is also printed, if the first place changes.
2. **High-capacity configuration** (official rule of v1.3.10): among the points that respect
   ``ΔPass@1``, FPR and renamings, those with an AUROC of ``adversarial_logreg`` **lower** than that
   of ``mcss`` (``--mcss``) in every cell (point estimate; the intervals are reported); the highest
   mean over S wins. Tie within 0.01 as in v1.3.4: fewer renamings per sample. Only the
   ``multimark`` configurations enter both rankings; ``mcss`` is the reference. A missing measure
   counts as a constraint not respected (``incomplete``).
3. **Fallback of ``names.suffix_by_type``** (MD30): per cell, sum of ``n_names_type_fallback``
   (names chosen from the full list because no candidate filtered by type had the right bits) in the
   ``extra`` of the embedding, samples with at least one fallback, and share of the renamed names
   (``n_renamed``); ``-`` for the configurations without the option (field absent).
4. **Mean sites** per configuration and cell, from the ``extra`` of the embedding
   (``_runs/watermark/.../results.jsonl``): mean ``n_sites`` (bits written), ``n_structural_sites``
   and ``n_name_sites`` on all the samples with the field (failed embeddings included).

Inconsistent renamings: ``multimark.rename_check.check_renaming`` (``scripts/check_rename_dev.py``)
on the marked samples without attack against the baseline sample they derive from, share of the
samples with violations among those checked; the library is imported from ``--multimark`` (commit
that must start with ``--expect-commit``).

It runs in **bench-core**, read only, dev only::

    python scripts/report_round4.py --config mcss:<hash>:mcss_new ... \\
        --config multimark:<hash>:r4_B ... [--base multimark] [--mcss mcss_new] \\
        [--multimark DIR] [--expect-commit SHA] [--levels L1 L2] [--report FILE] [override ...]

``--report`` must not exist (logs are never overwritten); ``--split test`` is not allowed.

Attributes:
    REPO_ROOT: Root of the repository, parent of the ``scripts`` folder.
    LOGREG: Name of the ``adversarial_logreg`` AUROC metric.
    LOGREG_MAX_DELTA: Constraint of v1.3.3 on the AUROC difference from the base.
    RENAME_MAX: v1.3.9: inconsistent renamings ≤ 1% per cell.
    SITE_FIELDS: Site fields of the embedding ``extra`` averaged in section 4.
    r3: Module ``report_round3.py``, loaded from its file.
    crd: Module ``check_rename_dev.py``, loaded from its file.
    rad: Module ``report_attacks_dev.py``, as loaded by ``r3``.
    Config: ``report_attacks_dev.Config``: a configuration given with ``--config``.
    _v: ``report_attacks_dev._v``: formats a rate.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import socket
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGREG = "adversarial_logreg_auroc_oof"
LOGREG_MAX_DELTA = 0.10
RENAME_MAX = 0.01
SITE_FIELDS = ("n_sites", "n_structural_sites", "n_name_sites")


def _load(name: str) -> Any:
    """Returns a script of ``scripts/`` as a module (in ``sys.modules``, for the dataclasses).

    Args:
        name: File name of the script, without ``.py``.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


r3 = _load("report_round3")
crd = _load("check_rename_dev")
rad = r3.rad
Config = rad.Config
_v = rad._v


def _pct(x: float) -> str:
    """Formats a fraction as a percentage with 2 decimals, ``-`` if it is NaN.

    Args:
        x: Fraction to print.
    """
    return "-" if math.isnan(x) else f"{100 * x:.2f}%"


def embed_extras(run_dir: Path) -> list[dict[str, Any]]:
    """Returns (status, extra) of the embedding per sample from ``results.jsonl`` (empty if none).

    Args:
        run_dir: Work folder of the watermark worker of the cell.
    """
    path = run_dir / "results.jsonl"
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                rows.append({"status": row.get("status"), **(row.get("extra") or {})})
    return rows


def fallback_stats(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Returns the fallback of ``suffix_by_type`` of a cell.

    The keys are ``n`` samples, ``with_field`` (samples with the field), ``total`` fallbacks,
    ``samples`` with at least one fallback, ``renamed`` names and ``share`` = total / renamed (NaN
    if the field never appears: option off).

    Args:
        rows: Per-sample embedding rows of the cell (:func:`embed_extras`).
    """
    with_field = [r for r in rows if "n_names_type_fallback" in r]
    total = sum(int(r.get("n_names_type_fallback") or 0) for r in with_field)
    renamed = sum(int(r.get("n_renamed") or 0) for r in with_field)
    return {
        "n": float(len(rows)),
        "with_field": float(len(with_field)),
        "total": float(total) if with_field else math.nan,
        "samples": float(sum(1 for r in with_field if (r.get("n_names_type_fallback") or 0) > 0))
        if with_field else math.nan,
        "renamed": float(renamed) if with_field else math.nan,
        "share": total / renamed if with_field and renamed else math.nan,
    }  # fmt: skip


def site_stats(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Returns the means of ``SITE_FIELDS`` on the samples with the field; ``n`` = samples.

    Args:
        rows: Per-sample embedding rows of the cell (:func:`embed_extras`).
    """
    out: dict[str, float] = {"n": float(len(rows))}
    for name in SITE_FIELDS:
        vals = [float(r[name]) for r in rows if r.get(name) is not None]
        out[name] = sum(vals) / len(vals) if vals else math.nan
    return out


def logreg_cell(store: Any, c: Any, model: str, level: str, lang: str, split: str
                ) -> tuple[float, float, float]:  # fmt: skip
    """Returns the out-of-fold ``adversarial_logreg`` AUROC with CI (``metrics_imperceptibility``).

    Args:
        store: Store of the artifacts read.
        c: Configuration of the cell.
        model: Generator model of the cell.
        level: Data level of the cell.
        lang: Language of the cell.
        split: Data split of the cell (``dev``).
    """
    from bench.pipeline.stages.imperceptibility import imperceptibility_ref

    ref = imperceptibility_ref(c.method, model, c.config_hash, level, lang, split)
    if not store.exists(ref):
        return math.nan, math.nan, math.nan
    t = store.read_table(ref)
    rows = t[t["name"] == LOGREG]
    if not len(rows):
        return math.nan, math.nan, math.nan
    row = rows.iloc[0]

    def num(x: Any) -> float:
        """Returns a float, or NaN for a missing value."""
        return math.nan if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)

    return num(row["value"]), num(row.get("ci_low")), num(row.get("ci_high"))


@dataclass
class ConfigData:
    """Measures of a configuration over the cells (model, level).

    Attributes:
        config: Configuration (``report_attacks_dev.Config``).
        mean_s: Mean TPR over the conditions S.
        dp_max: Largest ``ΔPass@1`` over the cells without attack, in percentage points.
        fprs: FPR on human code at ``score >= 2`` per level.
        renames: Renamings per sample, the tie-break of the rankings.
        logreg: ``adversarial_logreg`` AUROC with CI per cell.
        rename_rate: Share of samples with inconsistent renamings per cell.
        fallback: :func:`fallback_stats` per cell.
        sites: :func:`site_stats` per cell.
    """

    config: Any
    mean_s: float = math.nan
    dp_max: float = math.nan
    fprs: dict[str, float] = field(default_factory=dict)
    renames: float = math.nan
    logreg: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    rename_rate: dict[str, float] = field(default_factory=dict)
    fallback: dict[str, dict[str, float]] = field(default_factory=dict)
    sites: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def ok_dp(self) -> bool:
        """Whether ``ΔPass@1`` respects the limit on every cell."""
        return not math.isnan(self.dp_max) and self.dp_max <= r3.DELTA_PASS_MAX_PP

    @property
    def ok_fpr(self) -> bool:
        """Whether the FPR on human code respects the limit on every level."""
        vals = list(self.fprs.values())
        return bool(vals) and all(not math.isnan(f) and f <= r3.FPR_MAX for f in vals)

    @property
    def rename_max(self) -> float:
        """Largest share of inconsistent renamings over the cells (NaN if one is missing)."""
        vals = list(self.rename_rate.values())
        return math.nan if not vals or any(math.isnan(x) for x in vals) else max(vals)

    @property
    def ok_rename(self) -> bool:
        """Whether the inconsistent renamings respect ``RENAME_MAX`` on every cell."""
        return not math.isnan(self.rename_max) and self.rename_max <= RENAME_MAX


def logreg_vs(d: ConfigData, ref: ConfigData, cells: Sequence[str]) -> dict[str, float]:
    """Returns the logreg AUROC difference from ``ref`` per cell (NaN if one of the two is missing).

    Args:
        d: Measures of the configuration.
        ref: Measures of the reference configuration.
        cells: Cells ``<model> <level>`` of the report.
    """
    out = {}
    for cell in cells:
        a, b = d.logreg.get(cell, (math.nan,))[0], ref.logreg.get(cell, (math.nan,))[0]
        out[cell] = math.nan if math.isnan(a) or math.isnan(b) else a - b
    return out


def ok_prudent_logreg(d: ConfigData, base: ConfigData, cells: Sequence[str]) -> bool:
    """Tells whether the logreg AUROC is at most the base + ``LOGREG_MAX_DELTA`` on every cell.

    Args:
        d: Measures of the configuration.
        base: Measures of the base configuration (``--base``).
        cells: Cells ``<model> <level>`` of the report.
    """
    deltas = list(logreg_vs(d, base, cells).values())
    return bool(deltas) and all(not math.isnan(x) and x <= LOGREG_MAX_DELTA for x in deltas)


def ok_below_mcss(d: ConfigData, mcss: ConfigData, cells: Sequence[str]) -> bool:
    """Tells whether the logreg AUROC is lower than that of ``mcss`` on every cell.

    Args:
        d: Measures of the configuration.
        mcss: Measures of the ``mcss`` configuration (``--mcss``).
        cells: Cells ``<model> <level>`` of the report.
    """
    deltas = list(logreg_vs(d, mcss, cells).values())
    return bool(deltas) and all(not math.isnan(x) and x < 0 for x in deltas)


def rank(data: Sequence[ConfigData], valid: Callable[[ConfigData], bool]
         ) -> list[tuple[Any, float, float, bool]]:  # fmt: skip
    """Returns the ``report_round3.ranking`` of the configurations that respect ``valid``.

    Args:
        data: Measures of the candidate configurations.
        valid: Rule a configuration must respect.
    """
    rows: list[tuple[Any, ...]] = [
        (d.config, d.mean_s, [], d.dp_max, d.fprs, valid(d), d.renames) for d in data
    ]
    return list(r3.ranking(rows))


def ranking_lines(title: str, ranked: Sequence[tuple[Any, float, float, bool]]) -> list[str]:
    """Returns the lines of a ranking.

    Args:
        title: Heading line.
        ranked: (configuration, mean over S, renamings, tie) in rank order.
    """
    out = [title]
    for i, (c, mean, ren, tied) in enumerate(ranked, 1):
        note = "  [tie group: fewer renames wins]" if tied else ""
        out.append(f"    {i}. {c.name}  mean_S {_v(mean)}  renames/sample {_v(ren)}{note}")
    if not ranked:
        out.append("    none")
    return out


class Round4:
    """Collects the measures (``report_round3.Round3`` for S, ΔPass@1, FPR and renamings).

    Attributes:
        rep: ``report_attacks_dev.Reporter`` that reads the artifacts.
        configs: Configurations of the report.
        check: ``check_renaming`` of the imported MultiMark copy.
        r3: ``report_round3.Round3`` that accumulates S, ΔPass@1 and FPR.
        data: :class:`ConfigData` per configuration name.
        cells: Cells ``<model> <level>`` collected so far.
    """

    def __init__(self, rep: Any, configs: Sequence[Any], check: Callable[[str, str], Any],
                 language: str) -> None:  # fmt: skip
        """Initializes the report with empty measures.

        Args:
            rep: ``report_attacks_dev.Reporter`` that reads the artifacts.
            configs: Configurations of the report.
            check: ``check_renaming`` of the imported MultiMark copy.
            language: Language of the cells, for the conditions S.
        """
        self.rep = rep
        self.configs = list(configs)
        self.check = check
        self.r3 = r3.Round3(rep, configs, r3.s_points(language))
        self.data = {c.name: ConfigData(c) for c in configs}
        self.cells: list[str] = []

    def collect(self, models: Sequence[str], levels: Sequence[str], lang: str, split: str) -> None:
        """Collects the measures of every configuration on every model and level.

        Args:
            models: Generator models of the cells (``model_id``).
            levels: Data levels of the cells (L1 and L2 dev).
            lang: Language of the cells.
            split: Data split of the cells (``dev``).
        """
        for model in models:
            for level in levels:
                cell = f"{model} {level}"
                self.cells.append(cell)
                self.r3.cell_block(model, level, lang, split)  # accumulates S, ΔPass@1, FPR
                for c in self.configs:
                    d = self.data[c.name]
                    d.logreg[cell] = logreg_cell(self.rep.store, c, model, level, lang, split)
                    try:
                        cell_data = crd.read_cell(self.rep.store, c, model, level, lang, split)
                        d.rename_rate[cell] = crd.cell_stats(*cell_data, self.check, 0)["rate"]
                    except Exception:  # marked samples missing: measure absent
                        d.rename_rate[cell] = math.nan
                    rows = embed_extras(self.r3.run_dir(c, model, level, lang, split))
                    d.fallback[cell] = fallback_stats(rows)
                    d.sites[cell] = site_stats(rows)
        for c in self.configs:
            d = self.data[c.name]
            rates = [self.r3.pooled[c.name][cond].rate for cond in self.r3.conditions]
            d.mean_s = math.nan if any(math.isnan(r) for r in rates) else sum(rates) / len(rates)
            dps = list(self.r3.delta_pass[c.name].values())
            d.dp_max = math.nan if not dps or any(math.isnan(x) for x in dps) else max(dps)
            for level, vals in sorted(self.r3.fpr[c.name].items()):
                k, n = sum(v[1] for v in vals), sum(v[2] for v in vals)
                d.fprs[level] = k / n if n else math.nan
            d.renames = self.r3.renames[c.name].rate

    def lines(self, base: Any, mcss: Any) -> list[str]:
        """Returns constraints per configuration, logreg AUROC and inconsistent renamings per cell.

        Args:
            base: Base configuration (``--base``).
            mcss: ``mcss`` configuration (``--mcss``).
        """
        b, m = self.data[base.name], self.data[mcss.name]
        levels = sorted({lv for d in self.data.values() for lv in d.fprs})
        out = ["## constraints per configuration",
               "# max ΔPass@1 (pp) over the cells; FPR_2 = FPR on human code at score >= "
               f"{r3.THEORETICAL_THRESHOLD:g} per level; logreg Δbase = max over the cells of the "
               f"AUROC difference from {base.name} (limit +{LOGREG_MAX_DELTA:g}); <mcss = logreg "
               f"AUROC below {mcss.name} in every cell; rename = max share of samples with "
               f"inconsistent renaming over the cells (limit {RENAME_MAX:.0%})",
               "  " + f"{'config':<34}{'mean_S':>8}{'ΔPass':>8}"
               + "".join(f"{'FPR_2 ' + lv:>12}" for lv in levels)
               + f"{'Δbase':>8}{'<mcss':>7}{'rename':>9}{'ren/smp':>9}"]  # fmt: skip
        for d in self.data.values():
            deltas = list(logreg_vs(d, b, self.cells).values())
            worst = math.nan if not deltas or any(math.isnan(x) for x in deltas) else max(deltas)
            below = "yes" if ok_below_mcss(d, m, self.cells) else "no"
            out.append(
                f"  {d.config.name:<34}{_v(d.mean_s):>8}{_v(d.dp_max):>8}"
                + "".join(f"{_v(d.fprs.get(lv, math.nan)):>12}" for lv in levels)
                + f"{_v(worst):>8}{('-' if d is m else below):>7}{_pct(d.rename_max):>9}"
                f"{_v(d.renames):>9}"
            )
        out += ["", "## adversarial_logreg AUROC per cell: value [CI] (Δbase, Δmcss)"]
        for d in self.data.values():
            dbase, dmcss = logreg_vs(d, b, self.cells), logreg_vs(d, m, self.cells)
            parts = []
            for cell in self.cells:
                val, lo, hi = d.logreg.get(cell, (math.nan, math.nan, math.nan))
                diffs = f"({rad._d(dbase[cell], 0.0)}, {rad._d(dmcss[cell], 0.0)})"
                parts.append(f"{cell} {_v(val)} [{_v(lo)},{_v(hi)}] {diffs}")
            out.append(f"  {d.config.name}: " + "; ".join(parts))
        out += ["", "## inconsistent renaming per cell (share of the checked samples)"]
        for d in self.data.values():
            rates = [f"{cell} {_pct(d.rename_rate.get(cell, math.nan))}" for cell in self.cells]
            out.append(f"  {d.config.name}: " + "; ".join(rates))
        return [*out, ""]

    def ranking_section(self, base: Any, mcss: Any) -> list[str]:
        """Returns the rankings of the two rules (sections 1 and 2 of the module docstring).

        Args:
            base: Base configuration (``--base``).
            mcss: ``mcss`` configuration (``--mcss``).
        """
        b, m = self.data[base.name], self.data[mcss.name]
        cand = [self.data[c.name] for c in self.configs if c.method == "multimark"]
        out: list[str] = []

        def prudent(d: ConfigData) -> bool:
            """Rule 1: all the constraints of the prudent configuration."""
            return d.ok_dp and d.ok_fpr and d.ok_rename and ok_prudent_logreg(d, b, self.cells)

        def prudent_no_rename(d: ConfigData) -> bool:
            """Rule 1 without the renaming constraint."""
            return d.ok_dp and d.ok_fpr and ok_prudent_logreg(d, b, self.cells)

        def high(d: ConfigData) -> bool:
            """Rule 2: the constraints of the high-capacity configuration."""
            return d.ok_dp and d.ok_fpr and d.ok_rename and ok_below_mcss(d, m, self.cells)

        r1, r1_nr, r2 = rank(cand, prudent), rank(cand, prudent_no_rename), rank(cand, high)
        out += ranking_lines(
            "## rule 1, prudent configuration (v1.3.3 criterion, v1.3.10): ΔPass@1, FPR_2, "
            f"logreg <= {base.name} + {LOGREG_MAX_DELTA:g} on every cell, renaming <= "
            f"{RENAME_MAX:.0%} per cell; within {r3.TIE} of the best mean_S, fewer renames first",
            r1,
        )
        if [x[0] for x in r1_nr[:1]] != [x[0] for x in r1[:1]]:
            out += ranking_lines("  rule 1 without the renaming constraint (first place differs):",
                                 r1_nr)  # fmt: skip
        out += [""]
        out += ranking_lines(
            "## rule 2, high-capacity configuration (v1.3.10): ΔPass@1, FPR_2, renaming <= "
            f"{RENAME_MAX:.0%} per cell, logreg AUROC < {mcss.name} on every cell (point "
            f"estimate); within {r3.TIE} of the best mean_S, fewer renames first",
            r2,
        )
        winners = {x[0].name for x in (r1[:1] + r2[:1])}
        if r1 and r2:
            out.append("  -> " + ("one working point (the same configuration wins both rules)"
                                  if len(winners) == 1 else "two working points"))  # fmt: skip
        incomplete = [d.config.name for d in cand if math.isnan(d.mean_s)
                      or any(math.isnan(x[0]) for x in d.logreg.values())
                      or math.isnan(d.rename_max)]  # fmt: skip
        if incomplete:
            out.append(f"  incomplete (missing measures count as constraints not met): "
                       f"{', '.join(incomplete)}")  # fmt: skip
        return [*out, ""]

    def extras_section(self) -> list[str]:
        """Returns the ``suffix_by_type`` fallback and the mean sites (sections 3 and 4)."""
        out = ["## names.suffix_by_type fallback to the full list (n_names_type_fallback)",
               "  " + f"{'config':<34}{'cell':<30}{'samples':>8}{'fallback':>10}"
               f"{'smp>=1':>8}{'renamed':>9}{'share':>9}"]  # fmt: skip
        for d in self.data.values():
            for cell in self.cells:
                f = d.fallback.get(cell, {})
                if not f or not f.get("with_field"):
                    continue
                widths = (("n", 8), ("total", 10), ("samples", 8), ("renamed", 9))
                counts = "".join(f"{int(f[k]):>{w}}" for k, w in widths)
                out.append(f"  {d.config.name:<34}{cell:<30}{counts}{_pct(f['share']):>9}")
        out.append("  (configurations without the option: field absent, not listed)")
        out += ["", "## mean sites per sample (embedding extras, failed embeddings included)",
                "  " + f"{'config':<34}{'cell':<30}{'samples':>8}"
                + "".join(f"{x:>20}" for x in SITE_FIELDS)]  # fmt: skip
        for d in self.data.values():
            for cell in self.cells:
                s = d.sites.get(cell, {})
                if not s or not s.get("n"):
                    out.append(f"  {d.config.name:<34}{cell:<30}{'no embedding results':>8}")
                    continue
                out.append(f"  {d.config.name:<34}{cell:<30}{int(s['n']):>8}"
                           + "".join(f"{_v(s[x]):>20}" for x in SITE_FIELDS))  # fmt: skip
        return [*out, ""]


def main(argv: Sequence[str] | None = None) -> int:
    """Prints or writes the report; returns 0, or 1 on an error.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--config", type=Config.parse, action="append", required=True,
                   help="method:hash[:label], repeatable")  # fmt: skip
    p.add_argument("--base", default="multimark", help="label of the base for rule 1")
    p.add_argument("--mcss", default="mcss_new_3c47a1f", help="label of mcss for rule 2")
    p.add_argument("--multimark", type=Path, default=crd.DEFAULT_MULTIMARK,
                   help="copy of the MultiMark library with multimark/rename_check.py")  # fmt: skip
    p.add_argument("--expect-commit", default="0664817",
                   help="required prefix of the commit of the copy ('' = any)")  # fmt: skip
    p.add_argument("--models", nargs="+", help="default: models of the configuration")
    p.add_argument("--levels", nargs="+", default=["L1", "L2"])
    p.add_argument("--threshold-levels", nargs="+", help="calibration levels (default: --levels)")
    p.add_argument("--language", default="python")
    p.add_argument("--split", default="dev")
    p.add_argument("--report", type=Path, help="output file (default stdout; must not exist)")
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)
    if args.split == "test":
        print("[ERROR] development round only: --split test is not allowed", file=sys.stderr)
        return 1
    if args.report is not None and args.report.exists():
        print(f"[ERROR] {args.report} already exists (logs are never overwritten)", file=sys.stderr)
        return 1
    by_label = {c.label: c for c in args.config}
    for flag, label in (("--base", args.base), ("--mcss", args.mcss)):
        if label not in by_label:
            print(f"[ERROR] {flag} {label}: not among the labels {list(by_label)}", file=sys.stderr)
            return 1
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
    r4 = Round4(rep, args.config, check, args.language)
    r4.collect(args.models or list(cfg.models), args.levels, args.language, args.split)
    points = r4.r3.points
    lines = [
        "# round 4 on development, the two working points of v1.3.10 (scripts/report_round4.py), "
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}, {socket.gethostname()}",
        f"# configs: {', '.join(c.name for c in args.config)}",
        f"# base {by_label[args.base].name}, mcss {by_label[args.mcss].name}; only multimark "
        "configurations are ranked",
        f"# thresholds of levels {' '.join(t_levels)} and theoretical score >= "
        f"{r3.THEORETICAL_THRESHOLD:g}; split {args.split}, language {args.language}",
        f"# S = {r3.NO_ATTACK}; " + "; ".join(f"{q.label} [{q.params_hash}]" for q in points),
        f"# renaming check: multimark.rename_check from {args.multimark} at commit {commit}",
        "",
        *r4.lines(by_label[args.base], by_label[args.mcss]),
        *r4.ranking_section(by_label[args.base], by_label[args.mcss]),
        *r4.extras_section(),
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
