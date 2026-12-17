"""Imperceptibility on dev of mcss and multimark (multimark pipeline v1.3.5).

The pipeline is ``PIPELINE_metodo.md``, the specification of the MultiMark library, and v1.x.y are
its versions; D numbers are rows of ``docs/deviations.md``. The script reads the outputs of the
imperceptibility stages (ADR-015; sweep on dev, ADR-017 §7) for the configurations ``--config
method:hash[:label]`` on L1 and L2 dev and for every model, and prints:

1. **Classifiers and paired measures** (``metrics_imperceptibility``):
   - ``adversarial_logreg``: out-of-fold AUROC with CI (measure of the **constraint** of v1.3.3:
     AUROC not worse by more than 0.10 than ``multimark`` base, ``--base``) and difference from the
     base;
   - ``adversarial_unixcoder``: same measure in a separate column, **secondary** (it does not enter
     the constraint);
   - for both, the AUROC on the marked samples with changed code only (``chg``), from the same
     out-of-fold predictions, without retraining (a ``FAILED`` embedding leaves the baseline code
     and moves the AUROC towards 0.5); without an interval;
   - CodeBLEU (against every baseline of the same problem), CodeBLEU − natural variability, exact
     CodeBLEU (against the sample it derives from), ΔNLL (difference of the means per problem, and
     exact).
2. **Changes to the code** (every marked sample against the baseline sample it derives from,
   ``parent_id``), on all the samples and on the samples with changed code only:
   - fraction of the distinct identifiers of the original (tree-sitter ``identifier`` nodes) that no
     longer appear in the marked sample (samples without identifiers excluded from this mean);
   - mean absolute number of changed identifiers per sample, next to the names renamed per sample by
     the tie-break (``n_renamed`` of the embedding, ``report_round3``);
   - mean Levenshtein distance on the characters, and normalized on the length of the original.
   Failed embeddings have the baseline code: they count 0. Samples with empty code excluded (D37).
3. **Constraint of v1.3.3** per configuration: maximum over (model, level) of the AUROC difference
   of ``adversarial_logreg`` from the base, ``ok`` if ≤ 0.10; for decision R also the difference of
   the ``--r-point`` point on L2 (limit 0.05).

It runs in **bench-core**, read only, dev only::

    python scripts/report_imperceptibility_dev.py --config mcss:<hash>:mcss \\
        --config multimark:<hash>:multimark ... [--levels L1 L2] [--report FILE] [override ...]

``--report`` must not exist (logs are never overwritten); ``--split test`` is not allowed.

Attributes:
    REPO_ROOT: Root of the repository, parent of the ``scripts`` folder.
    LOGREG_MAX_DELTA: Constraint of v1.3.3 on the AUROC difference of ``adversarial_logreg``.
    R_MAX_DELTA: Limit of decision R (§7 of the pipeline).
    VARIANTS: Adversarial classifiers and their role (constraint or secondary).
    PAIRED: Paired measures printed per configuration.
    EDIT_COLS: Measures of the changes to the code.
    r3: Module ``report_round3.py``, loaded from its file.
    Config: ``report_attacks_dev.Config``: a configuration given with ``--config``.
    _v: ``report_attacks_dev._v``: formats a rate.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import socket
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
LOGREG_MAX_DELTA = 0.10
R_MAX_DELTA = 0.05
VARIANTS = (("logreg", "constraint"), ("unixcoder", "secondary"))
PAIRED = ("codebleu", "codebleu_minus_natural", "codebleu_exact", "delta_nll_mean",
          "delta_nll_exact")  # fmt: skip
EDIT_COLS = ("ident_frac", "ident_abs", "lev", "lev_norm")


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
Config = r3.rad.Config
_v = r3.rad._v


def levenshtein(a: str, b: str) -> int:
    """Returns the Levenshtein distance on the characters.

    Bit-parallel algorithm of Myers/Hyyrö with Python integers (whole rows in one integer): O(len(a)
    · len(b) / 64) in practice.

    Args:
        a: Original code.
        b: Marked code.
    """
    if a == b:
        return 0
    start = 0  # common prefix and suffix do not change the distance
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1 - end] == b[-1 - end]:
        end += 1
    a, b = a[start : len(a) - end], b[start : len(b) - end]
    if len(a) < len(b):
        a, b = b, a
    m = len(b)
    if m == 0:
        return len(a)
    peq: dict[str, int] = {}
    for i, ch in enumerate(b):
        peq[ch] = peq.get(ch, 0) | (1 << i)
    mask = (1 << m) - 1
    high = 1 << (m - 1)
    pv, mv, score = mask, 0, m
    for ch in a:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & mask)
        mh = pv & xh
        if ph & high:
            score += 1
        elif mh & high:
            score -= 1
        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask
        pv = mh | (~(xv | ph) & mask)
        mv = ph & xv
    return score


def identifiers(code: str, language: str, parsers: Any = None) -> set[str]:
    """Returns the distinct names of the tree-sitter ``identifier`` nodes.

    Args:
        code: Original or marked code of a sample.
        language: Language of the code (``python``), which picks the tree-sitter grammar.
        parsers: Parser cache (a new one if ``None``).
    """
    from bench.domain.enums import Language
    from bench.lang.parsers import default_parsers

    parsers = parsers or default_parsers()
    stack = [parsers.parse(code, Language(language)).root_node]
    names: set[str] = set()
    while stack:
        node = stack.pop()
        if node.type == "identifier" and node.text is not None:
            names.add(node.text.decode("utf-8", errors="replace"))
        stack.extend(node.children)
    return names


def edit_table(marked: pd.DataFrame, baseline: pd.DataFrame, language: str) -> pd.DataFrame:
    """Returns ``changed`` and the edit measures of every non-empty marked sample.

    The original must not be empty either. The measures are those of ``EDIT_COLS`` (``ident_frac``
    NaN if the original has no identifiers).

    Args:
        marked: Marked samples of a cell.
        baseline: Baseline samples of the same cell.
        language: Language of the cell, which picks the tree-sitter grammar.
    """
    from bench.metrics.imperceptibility import is_empty

    original: dict[str, Any] = {
        str(k): v for k, v in zip(baseline["sample_id"], baseline["code"], strict=True)
    }
    rows = []
    for sid, parent, raw in zip(marked["sample_id"], marked["parent_id"], marked["code"],
                                strict=True):  # fmt: skip
        found = original.get(str(parent))
        if is_empty(raw) or is_empty(found):
            continue
        code, orig = str(raw), str(found)
        before = identifiers(orig, language)
        lost = len(before - identifiers(code, language)) if code != orig else 0
        dist = levenshtein(orig, code)
        rows.append({
            "sample_id": str(sid),
            "changed": code != orig,
            "ident_frac": lost / len(before) if before else math.nan,
            "ident_abs": float(lost),
            "lev": float(dist),
            "lev_norm": dist / max(1, len(orig)),
        })  # fmt: skip
    return pd.DataFrame(rows, columns=["sample_id", "changed", *EDIT_COLS])


def edit_summary(table: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Returns the means of ``EDIT_COLS`` on all the samples (``all``) and on the changed ones only.

    Args:
        table: Rows of :func:`edit_table`.
    """
    out: dict[str, dict[str, float]] = {}
    for label, part in (("all", table), ("changed", table[table["changed"].astype(bool)])):
        row: dict[str, float] = {"n": float(len(part))}
        for col in EDIT_COLS:
            vals = part[col].dropna()
            row[col] = float(vals.mean()) if len(vals) else math.nan
        out[label] = row
    return out


def changed_auroc(oof: pd.DataFrame, changed: set[str]) -> float:
    """Returns the out-of-fold AUROC with only the positives with changed code (all the negatives).

    Args:
        oof: Out-of-fold predictions of a classifier.
        changed: ``sample_id`` of the marked samples with changed code.
    """
    from bench.metrics.stats import auroc

    pos = oof[(oof["label"] == 1) & oof["sample_id"].astype(str).isin(changed)]["score"]
    neg = oof[oof["label"] == 0]["score"]
    if not len(pos) or not len(neg):
        return math.nan
    return float(auroc(pos.to_numpy(), neg.to_numpy()))


class Reader:
    """Artifacts of a cell (configuration, model, level).

    Attributes:
        cfg: Configuration of the experiment.
        store: Store of the artifacts read.
    """

    def __init__(self, cfg: Any) -> None:
        """Opens the artifact store of the configuration.

        Args:
            cfg: Configuration of the experiment (``paths.artifacts``).
        """
        from bench.store.artifact_store import ArtifactStore

        self.cfg = cfg
        self.store = ArtifactStore(Path(cfg.paths.artifacts))

    def cell(self, c: Any, model: str, level: str, lang: str, split: str) -> dict[str, Any]:
        """Returns the measures of a cell; keys are missing if the artifact is not there.

        Args:
            c: Configuration of the cell.
            model: Generator model of the cell.
            level: Data level of the cell.
            lang: Language of the cell.
            split: Data split of the cell (``dev``).
        """
        from bench.pipeline.stages.generate_baseline import baseline_ref
        from bench.pipeline.stages.imperceptibility import adversarial_ref, imperceptibility_ref
        from bench.pipeline.stages.watermark import watermarked_ref

        out: dict[str, Any] = {}
        h = c.config_hash
        ref = imperceptibility_ref(c.method, model, h, level, lang, split)
        if self.store.exists(ref):
            t = self.store.read_table(ref)
            out["metrics"] = {r["name"]: r for r in t.to_dict(orient="records")}
        marked_ref = watermarked_ref(c.method, model, h, level, lang, split)
        if self.store.exists(marked_ref):
            marked = self.store.read_table(marked_ref)
            base = self.store.read_table(baseline_ref(model, level, lang, split))
            edits = edit_table(marked, base, lang)
            out["edits"] = edit_summary(edits)
            changed = set(edits.loc[edits["changed"].astype(bool), "sample_id"])
            for variant, _ in VARIANTS:
                oref = adversarial_ref(variant, c.method, model, h, "baseline", level, lang, split)
                if self.store.exists(oref):
                    out[f"chg_{variant}"] = changed_auroc(self.store.read_table(oref), changed)
        root = Path(self.cfg.paths.artifacts) / "_runs" / "watermark"
        mean, _ = r3.renames_per_sample(root / c.method / model / h / f"{level}_{lang}_{split}")
        out["renames"] = mean
        return out


def _metric(d: dict[str, Any], name: str) -> float:
    """Returns the value of a metric of a cell (NaN if missing).

    Args:
        d: Measures of a cell.
        name: Metric name in ``metrics_imperceptibility`` (for example ``codebleu``).
    """
    row = d.get("metrics", {}).get(name)
    return math.nan if row is None or row["value"] is None else float(row["value"])


def _ci(d: dict[str, Any], name: str) -> str:
    """Returns a metric with its interval, ``-`` if missing.

    Args:
        d: Measures of a cell.
        name: Metric name in ``metrics_imperceptibility`` (for example ``codebleu``).
    """
    row = d.get("metrics", {}).get(name)
    if row is None:
        return "-"
    return f"{_v(row['value'])} [{_v(row['ci_low'])},{_v(row['ci_high'])}]"


def cell_lines(configs: Sequence[Any], data: dict[str, dict[str, Any]], base: str, model: str,
               level: str) -> list[str]:  # fmt: skip
    """Returns the tables of a cell (model, level).

    Args:
        configs: Configurations of the report (``--config``).
        data: Measures of every configuration in the cell.
        base: Name of the base configuration (``--base``).
        model: Generator model of the cell.
        level: Data level of the cell.
    """
    base_auc = {v: _metric(data.get(base, {}), f"adversarial_{v}_auroc_oof") for v, _ in VARIANTS}
    out = [f"## {model} {level}", "### classifiers (AUROC out-of-fold; chg = changed code only)",
           f"  {'config':<34}{'logreg [CI] (constraint)':>28}{'Δbase':>8}{'chg':>8}"
           f"   |{'unixcoder [CI] (SECONDARY)':>30}{'Δbase':>8}{'chg':>8}"]  # fmt: skip
    for c in configs:
        d = data.get(c.name, {})
        parts = []
        for variant, _ in VARIANTS:
            name = f"adversarial_{variant}_auroc_oof"
            auc = _metric(d, name)
            parts.append(
                f"{_ci(d, name):>{28 if variant == 'logreg' else 30}}"
                f"{r3.rad._d(auc, base_auc[variant]):>8}{_v(d.get(f'chg_{variant}', math.nan)):>8}"
            )
        out.append(f"  {c.name:<34}{parts[0]}   |{parts[1]}")
    out += ["### paired measures (metrics_imperceptibility)",
            f"  {'config':<34}" + "".join(f"{n:>24}" for n in PAIRED)]  # fmt: skip
    for c in configs:
        d = data.get(c.name, {})
        out.append(f"  {c.name:<34}" + "".join(f"{_v(_metric(d, n)):>24}" for n in PAIRED))
    out += ["### code edits vs the parent baseline sample (all samples | changed code only)",
            f"  {'config':<34}{'n':>6}" + "".join(f"{x:>10}" for x in EDIT_COLS)
            + f"{'renames':>9}   |{'n':>6}" + "".join(f"{x:>10}" for x in EDIT_COLS)]  # fmt: skip
    for c in configs:
        e = data.get(c.name, {}).get("edits")
        if e is None:
            out.append(f"  {c.name:<34}no marked samples")
            continue
        ren = data[c.name].get("renames", math.nan)
        a, ch = e["all"], e["changed"]
        out.append(f"  {c.name:<34}{int(a['n']):>6}" + "".join(f"{_v(a[x]):>10}" for x in EDIT_COLS)
                   + f"{_v(ren):>9}   |{int(ch['n']):>6}"
                   + "".join(f"{_v(ch[x]):>10}" for x in EDIT_COLS))  # fmt: skip
    return [*out, ""]


def constraint_lines(configs: Sequence[Any], cells: dict[tuple[str, str], dict[str, Any]],
                     base: str, r_point: str | None) -> list[str]:  # fmt: skip
    """Returns the constraint of v1.3.3 on ``adversarial_logreg`` and decision R (section 3).

    Args:
        configs: Configurations of the report (``--config``).
        cells: Measures of every configuration per (model, level).
        base: Name of the base configuration (``--base``).
        r_point: Configuration of decision R (``--r-point``), if any.
    """
    name = "adversarial_logreg_auroc_oof"
    out = ["## constraint of v1.3.3: adversarial_logreg AUROC <= base + "
           f"{LOGREG_MAX_DELTA:g} on every cell (unixcoder is secondary, not in the constraint)",
           f"  {'config':<34}{'max Δ':>8}{'cells':>8}  per cell"]  # fmt: skip
    for c in configs:
        deltas = {}
        for (model, level), data in cells.items():
            deltas[f"{model} {level}"] = _metric(data.get(c.name, {}), name) - _metric(
                data.get(base, {}), name
            )
        vals = list(deltas.values())
        worst = math.nan if not vals or any(math.isnan(x) for x in vals) else max(vals)
        ok = "-" if math.isnan(worst) else ("ok" if worst <= LOGREG_MAX_DELTA else "FAIL")
        per = " ".join(f"{k} {r3.rad._d(v, 0.0)}" for k, v in deltas.items())
        out.append(f"  {c.name:<34}{_v(worst):>8}{ok:>8}  {per}")
    if r_point is not None:
        point = next((c for c in configs if c.label == r_point), None)
        if point is not None:
            l2 = {k: v for k, v in cells.items() if k[1] == "L2"}
            diffs = {
                m: r3.rad._d(_metric(d.get(point.name, {}), name), _metric(d.get(base, {}), name))
                for (m, _), d in l2.items()
            }
            per = " ".join(f"{m} {x}" for m, x in diffs.items())
            out.append(
                f"  decision R ({point.name} vs base, L2 dev, limit +{R_MAX_DELTA:g}): {per}"
            )
    return [*out, ""]


def main(argv: Sequence[str] | None = None) -> int:
    """Prints or writes the report; returns 0, or 1 on an error.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--config", type=Config.parse, action="append", required=True,
                   help="method:hash[:label], repeatable")  # fmt: skip
    p.add_argument("--base", default="multimark", help="label of the reference configuration")
    p.add_argument("--r-point", default="single_letter", help="label for decision R (L2)")
    p.add_argument("--models", nargs="+", help="default: models of the configuration")
    p.add_argument("--levels", nargs="+", default=["L1", "L2"])
    p.add_argument("--language", default="python")
    p.add_argument("--split", default="dev")
    p.add_argument("--report", type=Path, help="output file (default stdout; must not exist)")
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)
    if args.split == "test":
        print("[ERROR] development measure only: --split test is not allowed", file=sys.stderr)
        return 1
    if args.report is not None and args.report.exists():
        print(f"[ERROR] {args.report} already exists (logs are never overwritten)", file=sys.stderr)
        return 1
    base = next((c for c in args.config if c.label == args.base), None)
    if base is None:
        print(f"[ERROR] --base {args.base}: not among the labels", file=sys.stderr)
        return 1

    from bench.config.builder import load_experiment

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    cfg = load_experiment([*paths, "stage=metrics_imperceptibility", *args.overrides])
    reader = Reader(cfg)
    lines = [
        "# imperceptibility on development (scripts/report_imperceptibility_dev.py), "
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}, {socket.gethostname()}",
        f"# configs: {', '.join(c.name for c in args.config)}; base {base.name}",
        f"# split {args.split}, language {args.language}; classifiers trained out-of-fold within "
        "each dev cell (5 folds grouped by problem), nothing trained or read on test",
        "",
    ]
    cells: dict[tuple[str, str], dict[str, Any]] = {}
    for model in args.models or list(cfg.models):
        for level in args.levels:
            data = {c.name: reader.cell(c, model, level, args.language, args.split)
                    for c in args.config}  # fmt: skip
            cells[(model, level)] = data
            lines += cell_lines(args.config, data, base.name, model, level)
    lines += constraint_lines(args.config, cells, base.name, args.r_point)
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
