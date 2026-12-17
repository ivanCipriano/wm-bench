"""Diagnosis of ``adversarial_logreg`` on dev: why the classifier recognizes the marked samples.

For every configuration (``--config method:hash[:label]``, for example ``mcss``, B, C and D of the
capacity round) and dev cell (model × level), reading the artifacts only and computing on CPU,
without writing anything to the store:

a. **Features towards "marked".** Same data as the ``adversarial_logreg`` stage (non-empty marked
samples against the non-empty baseline of the same model) and same features
(``bench.metrics.adversarial``: style and initials of the names, histogram of the tree-sitter nodes,
TF-IDF token n-grams 1–3 with at most 20,000 entries; explicit features scaled with
``MaxAbsScaler``). ``C`` is chosen with the same inner CV as the stage (3 folds grouped by problem,
grid ``LOGREG_CS``, mean AUROC) but **on the whole cell**, with the fold seed of the stage; then one
model on the whole cell. It prints the ``--top`` features (default 30) with the highest coefficient
(towards "marked"), with the kind (``name``: style and initials of the names; ``node``: node types;
``ngram``: n-grams) and the mean value in the marked samples and in the baseline (fraction for
``name``/``node``, TF-IDF for ``ngram``). It also reports the ``C`` chosen by the stage for every
fold (manifest). Then, per configuration, the features that are among the top ones in at least 3 of
the 4 cells. b. **Samples recognized with the most confidence.** The ``--samples`` marked samples
(default 5) with the highest out-of-fold score in the predictions of the stage (the same as the
AUROC of the report), with the unified diff against the baseline sample they derive from
(``parent_id``). c. **Suffixes of the new names** (``multimark`` configurations and
``--suffix-configs``, default B, C, D): new names = identifiers of the marked sample missing from
the parent (tree-sitter ``identifier`` nodes, builtins and keywords excluded), on the samples with
changed code. Fraction that ends with ``_<s>`` for ``s`` in ``EXTRA_SUFFIXES`` of the library, with
a digit, with either; for comparison with the base suffixes (``SUFFIXES`` and ``TYPE_SUFFIXES``) and
with the prefixes (``PREFIXES``); finally the most frequent last segments.

It runs in **bench-core** (sklearn, as the stage), CPU::

    python scripts/diag_imperceptibility_dev.py --config mcss:<hash>:mcss \\
        --config multimark:<hash>:B ... [--levels L1 L2] [--report FILE] [Hydra overrides ...]

``--report`` must not exist (logs are never overwritten); ``--split test`` is not allowed.

Attributes:
    REPO_ROOT: Root of the wm-bench repository.
    DEFAULT_TOP: Default number of features printed per cell.
    DEFAULT_SAMPLES: Default number of marked samples printed per cell.
    MAX_DIFF_LINES: Lines of a diff printed.
    COMMON_IN: Cells (out of 4) in whose top features a feature must be to be listed as common.
    EXTRA_SUFFIXES: Extra suffixes of ``multimark.names`` (library a4e6972; a test compares them
        with the library).
    SUFFIXES: Base suffixes of ``multimark.names``.
    TYPE_SUFFIXES: Type suffixes of ``multimark.names``.
    PREFIXES: Prefixes of ``multimark.names``.
    rid: ``scripts/report_imperceptibility_dev.py`` loaded as a module.
    Config: Configuration ``method:hash[:label]`` of ``--config``, from
        ``report_imperceptibility_dev``.
"""

from __future__ import annotations

import argparse
import builtins
import difflib
import importlib.util
import keyword
import math
import re
import socket
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOP = 30
DEFAULT_SAMPLES = 5
MAX_DIFF_LINES = 80
COMMON_IN = 3
EXTRA_SUFFIXES = (
    "data", "num", "obj", "out", "buf", "acc", "elem", "key", "ref", "part", "size", "info",
    "entry", "seq", "base", "step", "last", "orig", "var", "cur", "next", "prev", "total", "new",
)  # fmt: skip
SUFFIXES = ("value", "val", "item", "list", "count", "idx", "tmp", "res")
TYPE_SUFFIXES = ("count", "val", "str", "list", "map", "flag")
PREFIXES = ("cur_", "new_", "the_")
_DIGIT_END = re.compile(r"\d$")
_NOT_NEW = frozenset(dir(builtins)) | frozenset(keyword.kwlist) | frozenset(keyword.softkwlist)


def _load(name: str) -> Any:
    """Loads a script of ``scripts/`` as a module.

    The module is registered in ``sys.modules``, as its dataclasses need.

    Args:
        name: Name of the script without ``.py``.
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


rid = _load("report_imperceptibility_dev")
Config = rid.Config


class Featurizer:
    """Features of ``bench.metrics.adversarial.logreg_oof`` (``fit_predict``).

    They are fitted on the training samples.

    The features are the TF-IDF of the n-grams and the scaled explicit features.

    Attributes:
        tfidf: TF-IDF of the token n-grams 1–3.
        dicts: Vectorizer of the explicit features.
        scaler: ``MaxAbsScaler`` of the explicit features.
    """

    def __init__(self) -> None:
        """Creates the unfitted vectorizers and scaler with the settings of the stage."""
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import MaxAbsScaler

        from bench.metrics.adversarial import MAX_FEATURES, code_tokens

        self.tfidf = TfidfVectorizer(
            tokenizer=code_tokens, lowercase=False, token_pattern=None, ngram_range=(1, 3),
            max_features=MAX_FEATURES,
        )  # fmt: skip
        self.dicts = DictVectorizer()
        self.scaler = MaxAbsScaler()

    def fit_transform(self, codes: Sequence[str], style: Sequence[dict[str, float]]) -> Any:
        """Fits the features on the codes and returns the feature matrix.

        Args:
            codes: Codes of the samples, marked and baseline.
            style: Explicit features of every code (``style_features``).
        """
        from scipy.sparse import hstack

        explicit = self.scaler.fit_transform(self.dicts.fit_transform(style))
        return hstack([self.tfidf.fit_transform(codes), explicit]).tocsr()

    def transform(self, codes: Sequence[str], style: Sequence[dict[str, float]]) -> Any:
        """Returns the feature matrix of the codes with the fitted features.

        Args:
            codes: Codes of the samples, marked and baseline.
            style: Explicit features of every code (``style_features``).
        """
        from scipy.sparse import hstack

        explicit = self.scaler.transform(self.dicts.transform(style))
        return hstack([self.tfidf.transform(codes), explicit]).tocsr()

    def names(self) -> list[str]:
        """Returns the names of the columns: n-grams, then explicit features."""
        return [*self.tfidf.get_feature_names_out(), *self.dicts.get_feature_names_out()]

    def n_ngrams(self) -> int:
        """Returns the number of n-gram columns."""
        return len(self.tfidf.get_feature_names_out())


def fit(codes: Sequence[str], style: Sequence[dict[str, float]], labels: Any,
        c: float) -> tuple[Any, Featurizer]:  # fmt: skip
    """Fits a logistic regression as the stage does (``liblinear``, ``max_iter=5000``).

    Args:
        codes: Codes of the samples, marked and baseline.
        style: Explicit features of every code (``style_features``).
        labels: 1 for the marked samples, 0 for the baseline.
        c: Inverse of the regularization strength.

    Returns:
        The model and the fitted features.
    """
    from scipy.sparse import csr_matrix
    from sklearn.linear_model import LogisticRegression

    feats = Featurizer()
    x = feats.fit_transform(codes, style)
    model = LogisticRegression(C=c, max_iter=5000, solver="liblinear")
    model.fit(csr_matrix(x), labels)
    return model, feats


def choose_c(codes: Sequence[str], style: Sequence[dict[str, float]], labels: Any, groups: Any,
             seed: int) -> tuple[float, float]:  # fmt: skip
    """Chooses ``C`` with the inner CV of the stage and returns it with the inner AUROC.

    The CV is ``StratifiedGroupKFold(3, shuffle)`` with the seed ``seed``, by mean AUROC; on a tie
    the smallest ``C``.

    Args:
        codes: Codes of the samples, marked and baseline.
        style: Explicit features of every code (``style_features``).
        labels: 1 for the marked samples, 0 for the baseline.
        groups: Problem key of every sample, for the folds.
        seed: Fold seed of the stage.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold

    from bench.metrics.adversarial import INNER_SPLITS, LOGREG_CS

    labels = np.asarray(labels)
    inner = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=seed)
    best_c, best_auc = LOGREG_CS[0], -1.0
    for c in LOGREG_CS:
        aucs = []
        for itr, ite in inner.split(np.zeros(len(labels)), labels, groups):
            model, feats = fit([codes[i] for i in itr], [style[i] for i in itr], labels[itr], c)
            x = feats.transform([codes[i] for i in ite], [style[i] for i in ite])
            aucs.append(roc_auc_score(labels[ite], model.predict_proba(x)[:, 1]))
        if float(np.mean(aucs)) > best_auc:
            best_c, best_auc = c, float(np.mean(aucs))
    return best_c, best_auc


def kind_of(name: str, n_ngrams: int, index: int) -> str:
    """Returns the kind of a feature: ``ngram``, ``node`` or ``name`` (style and initials).

    Args:
        name: Feature name of the column (an n-gram, ``node_*`` or a name feature).
        n_ngrams: Number of n-gram columns, which come first.
        index: Position of the column in the feature matrix.
    """
    if index < n_ngrams:
        return "ngram"
    return "node" if name.startswith("node_") else "name"


def top_features(model: Any, feats: Featurizer, x: Any, labels: Any,
                 top: int) -> list[dict[str, Any]]:  # fmt: skip
    """Returns the ``top`` features with the highest coefficient towards "marked".

    With the mean value in the marked samples and in the baseline (unscaled values for the explicit
    features).

    Args:
        model: Fitted logistic regression.
        feats: Fitted features.
        x: Feature matrix of the cell.
        labels: 1 for the marked samples, 0 for the baseline.
        top: Number of features returned.
    """
    labels = np.asarray(labels)
    coef = np.asarray(model.coef_[0])
    names = feats.names()
    n_ng = feats.n_ngrams()
    order = np.argsort(-coef)[:top]
    pos, neg = x[labels == 1], x[labels == 0]
    scale = np.ones(len(names))
    scale[n_ng:] = feats.scaler.scale_  # the explicit features are scaled: back to the true values
    out = []
    for i in order:
        if coef[i] <= 0:
            break
        out.append({
            "feature": names[i], "kind": kind_of(names[i], n_ng, int(i)), "weight": float(coef[i]),
            "marked": float(pos[:, i].mean()) * scale[i],
            "baseline": float(neg[:, i].mean()) * scale[i],
        })  # fmt: skip
    return out


def diff_lines(before: str, after: str, limit: int = MAX_DIFF_LINES) -> list[str]:
    """Returns the unified diff baseline → marked (1 line of context), at most ``limit`` lines.

    Args:
        before: Code of the baseline sample.
        after: Code of the marked sample.
        limit: Diff lines kept.
    """
    lines = list(difflib.unified_diff(before.splitlines(), after.splitlines(), "baseline",
                                      "marked", n=1, lineterm=""))  # fmt: skip
    if not lines:
        return ["(identical code)"]
    if len(lines) > limit:
        return [*lines[:limit], f"... ({len(lines) - limit} more diff lines)"]
    return lines


def new_names(marked: str, parent: str, language: str) -> set[str]:
    """Returns the identifiers of the marked code missing from the parent (no builtins or keywords).

    Args:
        marked: Code of the marked sample.
        parent: Code of its baseline sample.
        language: Language of the codes, for the tree-sitter parser (``python``).
    """
    out: set[str] = rid.identifiers(marked, language) - rid.identifiers(parent, language)
    return out - _NOT_NEW


def suffix_kind(name: str) -> dict[str, bool]:
    """Tells how a new name ends (or starts): extra suffix, digit, base suffix, prefix.

    Args:
        name: Identifier of the marked code missing from the parent.
    """
    extra = any(name.endswith(f"_{s}") for s in EXTRA_SUFFIXES)
    digit = bool(_DIGIT_END.search(name))
    return {
        "extra": extra,
        "digit": digit,
        "extra_or_digit": extra or digit,
        "base": any(name.endswith(f"_{s}") for s in (*SUFFIXES, *TYPE_SUFFIXES)),
        "prefix": name.startswith(PREFIXES),
    }


def suffix_stats(pairs: Sequence[tuple[str, str]], language: str) -> dict[str, Any]:
    """Returns the fractions of :func:`suffix_kind` on the new names and the top last segments.

    The new names are counted once per sample and name, on the (marked, parent) pairs with changed
    code.

    Args:
        pairs: Marked code and parent code of every sample.
        language: Language of the codes, for the tree-sitter parser (``python``).
    """
    counts: Counter[str] = Counter()
    last: Counter[str] = Counter()
    n = 0
    for marked, parent in pairs:
        if marked == parent:
            continue
        for name in new_names(marked, parent, language):
            n += 1
            counts.update(k for k, v in suffix_kind(name).items() if v)
            last[name.rsplit("_", 1)[-1] if "_" in name else "(one word)"] += 1
    out: dict[str, Any] = {"n": n, "last": last.most_common(10)}
    for key in ("extra", "digit", "extra_or_digit", "base", "prefix"):
        out[key] = counts[key] / n if n else math.nan
    return out


class Diagnosis:
    """Reads the artifacts of a cell and builds the three blocks of the diagnosis.

    Attributes:
        cfg: Configuration of the experiment.
        store: Store of the artifacts read.
        top: Features printed per cell.
        n_samples: Marked samples printed per cell.
        tops: Top features of every cell, by configuration name.
    """
    def __init__(self, cfg: Any, top: int, n_samples: int) -> None:
        """Opens the store of the artifacts.

        Args:
            cfg: Configuration of the experiment (``stage=adversarial_logreg``).
            top: Features printed per cell.
            n_samples: Marked samples printed per cell.
        """
        from bench.store.artifact_store import ArtifactStore

        self.cfg = cfg
        self.store = ArtifactStore(Path(cfg.paths.artifacts))
        self.top = top
        self.n_samples = n_samples
        self.tops: dict[str, list[set[tuple[str, str]]]] = {}

    def data(self, c: Any, model: str, level: str, lang: str, split: str) -> dict[str, Any]:
        """Returns the data of a cell: samples as in the stage, out-of-fold predictions, fold log.

        The samples are the non-empty marked and baseline ones.

        Args:
            c: Configuration ``method:hash[:label]`` of the cell.
            model: Identifier of the generator model.
            level: Data level of the cell (``L1``, ``L2`` or ``L3``).
            lang: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
            split: Split of the cell (``dev``).
        """
        from bench.metrics import imperceptibility as imp
        from bench.pipeline.stages.generate_baseline import baseline_ref
        from bench.pipeline.stages.imperceptibility import adversarial_ref
        from bench.pipeline.stages.watermark import watermarked_ref

        marked_all = self.store.read_table(
            watermarked_ref(c.method, model, c.config_hash, level, lang, split)
        )
        base_all = self.store.read_table(baseline_ref(model, level, lang, split))
        marked, negatives = imp.non_empty(marked_all), imp.non_empty(base_all)
        data = pd.concat([marked.assign(label=1), negatives.assign(label=0)], ignore_index=True)
        data = data[["sample_id", "problem_key", "code", "label"]]
        oref = adversarial_ref("logreg", c.method, model, c.config_hash, "baseline", level, lang,
                               split)  # fmt: skip
        manifest = self.store.read_manifest(oref)
        return {
            "data": data,
            "marked": marked_all,
            "baseline": base_all,
            "oof": self.store.read_table(oref),
            "fold_log": (manifest.extra.get("fold_log", []) if manifest else []),
        }

    def features_block(self, c: Any, d: dict[str, Any], model: str, lang: str) -> list[str]:
        """Returns block (a): ``C`` on the whole cell and the top features towards "marked".

        Args:
            c: Configuration ``method:hash[:label]`` of the cell.
            d: Data of the cell (:meth:`data`).
            model: Identifier of the generator model.
            lang: Language of the cell.
        """
        from bench.domain.enums import Language
        from bench.domain.ids import derive_seed
        from bench.lang.parsers import default_parsers
        from bench.metrics.adversarial import style_features

        data = d["data"]
        codes = [str(x) for x in data["code"]]
        labels = data["label"].to_numpy()
        groups = data["problem_key"].astype(str).to_numpy()
        parsers = default_parsers()
        style = [style_features(x, Language(lang), parsers) for x in codes]
        seed = derive_seed(self.cfg.global_seed, "adversarial-folds", c.method, model, lang,
                           "baseline")  # fmt: skip
        best_c, inner_auc = choose_c(codes, style, labels, groups, seed)
        fitted, feats = fit(codes, style, labels, best_c)
        x = feats.transform(codes, style)
        rows = top_features(fitted, feats, x, labels, self.top)
        stage_cs = ", ".join(f"{r.get('C')}" for r in d["fold_log"]) or "n/d"
        out = [f"  (a) C on the whole cell {best_c:g} (inner AUROC {inner_auc:.3f}); "
               f"C of the stage per fold: {stage_cs}; n = {int(labels.sum())} marked + "
               f"{int((labels == 0).sum())} baseline",
               f"      {'#':>3} {'kind':<6}{'weight':>9}{'marked':>10}{'baseline':>10}"
               "  feature"]  # fmt: skip
        for i, r in enumerate(rows, 1):
            out.append(f"      {i:>3} {r['kind']:<6}{r['weight']:>9.3f}{r['marked']:>10.4f}"
                       f"{r['baseline']:>10.4f}  {r['feature']!r}")  # fmt: skip
        self.tops.setdefault(c.name, []).append({(r["kind"], r["feature"]) for r in rows})
        return out

    def samples_block(self, d: dict[str, Any]) -> list[str]:
        """Returns block (b): the marked samples with the highest out-of-fold score and their diff.

        Args:
            d: Data of the cell (:meth:`data`).
        """
        marked, base, oof = d["marked"], d["baseline"], d["oof"]
        parents = dict(zip(marked["sample_id"].astype(str), marked["parent_id"].astype(str),
                           strict=True))  # fmt: skip
        codes = dict(zip(marked["sample_id"].astype(str), marked["code"], strict=True))
        originals = dict(zip(base["sample_id"].astype(str), base["code"], strict=True))
        pos = oof[oof["label"] == 1].sort_values("score", ascending=False).head(self.n_samples)
        out = [f"  (b) {len(pos)} marked samples with the highest out-of-fold score "
               "(adversarial_logreg of the stage)"]  # fmt: skip
        for sid, pkey, score in zip(pos["sample_id"].astype(str), pos["problem_key"],
                                    pos["score"], strict=True):  # fmt: skip
            parent = parents.get(sid, "")
            out.append(f"    --- {pkey} sample {sid[:12]} score {float(score):.4f} "
                       f"(parent {parent[:12]})")  # fmt: skip
            before, after = originals.get(parent), codes.get(sid)
            if before is None or after is None:
                out.append("    (parent or marked code not found)")
                continue
            out += [f"    {line}" for line in diff_lines(str(before), str(after))]
        return out

    def suffix_block(self, d: dict[str, Any], lang: str) -> list[str]:
        """Returns block (c): the suffixes of the new names.

        Args:
            d: Data of the cell (:meth:`data`).
            lang: Language of the cell.
        """
        marked, base = d["marked"], d["baseline"]
        originals = dict(zip(base["sample_id"].astype(str), base["code"], strict=True))
        pairs = [
            (str(code), str(originals[str(p)]))
            for code, p in zip(marked["code"], marked["parent_id"], strict=True)
            if isinstance(code, str) and isinstance(originals.get(str(p)), str)
        ]
        s = suffix_stats(pairs, lang)
        last = ", ".join(f"{k} {v}" for k, v in s["last"])
        return [
            f"  (c) new names {s['n']} (changed samples): EXTRA_SUFFIXES {rid._v(s['extra'])}, "
            f"digit {rid._v(s['digit'])}, either {rid._v(s['extra_or_digit'])}; base suffixes "
            f"{rid._v(s['base'])}, prefixes {rid._v(s['prefix'])}",
            f"      most frequent last segments: {last or '-'}",
        ]

    def common_lines(self) -> list[str]:
        """Returns, per configuration, the features in the top of at least ``COMMON_IN`` cells."""
        out = [f"## features in the top {self.top} of at least {COMMON_IN} cells"]
        for name, sets in self.tops.items():
            counts: Counter[tuple[str, str]] = Counter(f for s in sets for f in s)
            common = sorted((f for f, n in counts.items() if n >= COMMON_IN),
                            key=lambda f: (-counts[f], f))  # fmt: skip
            out.append(f"  {name}: " + (", ".join(f"{k}:{f!r} ({counts[(k, f)]})"
                                                   for k, f in common) or "none"))  # fmt: skip
        return [*out, ""]


def _commit() -> str:
    """Returns the commit of wm-bench (``unknown`` outside a Git repository)."""
    import subprocess

    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True, timeout=30)  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() or "unknown"


def main(argv: Sequence[str] | None = None) -> int:
    """Writes the diagnosis of every cell; returns 0, or 1 on an input error.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--config", type=Config.parse, action="append", required=True,
                   help="method:hash[:label], repeatable")  # fmt: skip
    p.add_argument("--suffix-configs", nargs="+", default=["B", "C", "D"],
                   help="labels for the suffix analysis (c)")  # fmt: skip
    p.add_argument("--top", type=int, default=DEFAULT_TOP)
    p.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    p.add_argument("--models", nargs="+", help="default: models of the configuration")
    p.add_argument("--levels", nargs="+", default=["L1", "L2"])
    p.add_argument("--language", default="python")
    p.add_argument("--split", default="dev")
    p.add_argument("--report", type=Path, help="output file (default stdout; must not exist)")
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)
    if args.split == "test":
        print("[ERROR] development diagnosis only: --split test is not allowed", file=sys.stderr)
        return 1
    if args.report is not None and args.report.exists():
        print(f"[ERROR] {args.report} already exists (logs are never overwritten)", file=sys.stderr)
        return 1

    from bench.config.builder import load_experiment

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    cfg = load_experiment([*paths, "stage=adversarial_logreg", *args.overrides])
    diag = Diagnosis(cfg, args.top, args.samples)
    lines = [
        "# adversarial_logreg diagnosis on development (scripts/diag_imperceptibility_dev.py), "
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}, {socket.gethostname()}",
        f"# wm-bench {_commit()}; configs: {', '.join(c.name for c in args.config)}; split "
        f"{args.split}, language {args.language}; read-only, nothing written to the store",
        "# (a) model on the whole cell, C from the inner CV of the stage run on the whole cell; "
        "weight = coefficient towards 'marked' (explicit features scaled by MaxAbsScaler); "
        "marked/baseline = mean value (fraction for name/node, TF-IDF for ngram)",
        "# (b) out-of-fold scores of the stage; diff baseline -> marked (parent_id)",
        "# (c) new names = identifiers of the marked code missing from the parent, no builtins",
        "",
    ]
    for model in args.models or list(cfg.models):
        for level in args.levels:
            for c in args.config:
                lines.append(f"## {c.name}  {model} {level} {args.language} {args.split}")
                try:
                    d = diag.data(c, model, level, args.language, args.split)
                except Exception as exc:  # missing artifact: it is reported
                    lines += [f"  missing artifacts ({type(exc).__name__}: {exc})", ""]
                    continue
                lines += diag.features_block(c, d, model, args.language)
                lines += diag.samples_block(d)
                if c.method == "multimark" and c.label in args.suffix_configs:
                    lines += diag.suffix_block(d, args.language)
                lines.append("")
    lines += diag.common_lines()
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
