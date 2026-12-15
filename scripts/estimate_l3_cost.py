"""Estimate of the cost of Level 3 before the launch (M13; request of the user of 29 October 2026).

Usage (with bench-core, on the login node, no job; after ``bash scripts/submit_l3.sh data``):
    python scripts/estimate_l3_cost.py | tee docs/milestone_logs/M13_l3_cost.txt
    (new file: do not overwrite a log already committed; if it exists, use another name)

Counts: L3 problems and negatives from the ``prepare_data`` artifacts (per language and dataset).
Unit costs measured on the L2 runs (same decoding with 1,024 tokens, code longer than that of
CodeSearchNet and The Stack: upper values), per model and language:

- **baseline** (GPU): ``seconds_per_problem`` of the manifests of the L2 baseline. ClassEval has
  2,048 tokens (D40): its cost per problem goes from 1× to 2× that of L2 Python;
- **execution** (CPU): duration of the execution jobs of the L2 baseline per sample (from the
  manifest, ``finished_at - started_at``, including the startup of the sandbox); the L3 canonical
  solutions run 3 times;
- **SWEET** (GPU; not frozen yet): generation = sum of ``elapsed_s`` of the workers of the
  watermark stage on L2 dev divided by the problems (median over the configurations of the sweep);
  detection = ``elapsed_s`` per sample of the ``detect`` workers on the L2 dev human negatives
  (median over the configurations), applied to positives (6 per problem), baseline (6 per problem)
  and L3 human negatives. ClassEval as above (1×-2×). The L3 functions look more like those of L1
  than like the CodeNet programs: the detection on the L1 dev negatives gives the lower bound.

Attributes:
    MODELS: Models of the benchmark.
    LANGUAGES: Languages of L3.
    N: Samples per problem.
    CANONICAL_REPEATS: Runs of each canonical solution.
    LONG: Dataset with 2,048 tokens (D40).
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from bench.config.builder import load_experiment
from bench.domain.enums import Language
from bench.pipeline.stage import Cell
from bench.pipeline.stages.execute import execution_ref
from bench.pipeline.stages.generate_baseline import baseline_ref
from bench.pipeline.stages.prepare_data import native_ref, problems_ref
from bench.store.artifact_store import ArtifactStore

MODELS = ("qwen25_coder_7b", "deepseek_coder_6p7b")
LANGUAGES = ("python", "java", "javascript", "cpp")
N = 6
CANONICAL_REPEATS = 3
LONG = "classeval"


def h(seconds: float) -> str:
    """Formats seconds as hours with one decimal.

    Args:
        seconds: Seconds.

    Returns:
        The text, such as ``1.5 h``.
    """
    return f"{seconds / 3600:.1f} h"


def span(low: float, high: float) -> str:
    """Formats a range of seconds as hours, or a single value if the ends differ by under 1 s.

    Args:
        low: Lower end, in seconds.
        high: Upper end, in seconds.

    Returns:
        The text.
    """
    return h(low) if abs(high - low) < 1 else f"{h(low)} – {h(high)}"


def manifest_seconds(store: ArtifactStore, ref: Any) -> float | None:
    """Returns the duration of an artifact from its manifest.

    Args:
        store: Artifact store.
        ref: Reference of the artifact.

    Returns:
        ``finished_at - started_at`` in seconds, or ``None`` if the artifact is missing or not
        finished.
    """
    manifest = store.read_manifest(ref) if store.exists(ref) else None
    if manifest is None or manifest.finished_at is None:
        return None
    return (manifest.finished_at - manifest.started_at).total_seconds()


def baseline_per_problem(store: ArtifactStore, model: str, lang: str) -> float | None:
    """Returns the seconds per problem of the L2 baseline (mean weighted between dev and test).

    Args:
        store: Artifact store.
        model: Model identifier.
        lang: Language.

    Returns:
        The seconds, or ``None`` without times.
    """
    total, n = 0.0, 0
    for split in ("dev", "test"):
        ref = baseline_ref(model, "L2", lang, split)
        manifest = store.read_manifest(ref) if store.exists(ref) else None
        stats = ((manifest.extra or {}).get("seconds_per_problem") or {}) if manifest else {}
        if stats.get("mean") is None or manifest is None or not manifest.n_rows_out:
            continue
        problems = manifest.n_rows_out // N
        total += float(stats["mean"]) * problems
        n += problems
    return total / n if n else None


def execution_per_sample(store: ArtifactStore, model: str, lang: str) -> float | None:
    """Returns the job seconds per sample of the execution of the L2 baseline (dev and test).

    Args:
        store: Artifact store.
        model: Model identifier.
        lang: Language.

    Returns:
        The seconds, or ``None`` without times.
    """
    total, n = 0.0, 0
    for split in ("dev", "test"):
        cell = Cell(source="llm_baseline", model_id=model, level="L2", language=lang, split=split)
        ref = execution_ref(cell)
        seconds = manifest_seconds(store, ref)
        manifest = store.read_manifest(ref) if store.exists(ref) else None
        if seconds is None or manifest is None or not manifest.n_rows_out:
            continue
        total += seconds
        n += manifest.n_rows_out
    return total / n if n else None


def worker_rate(paths: list[Path], per: str) -> float | None:
    """Returns the median over the configurations of the seconds per problem or per sample.

    Args:
        paths: ``results.jsonl`` of each configuration.
        per: ``"item"`` for seconds per problem, anything else for seconds per sample.

    Returns:
        The median, or ``None`` without rates.
    """
    rates = worker_rates(paths, per)
    return statistics.median(rates) if rates else None


def worker_rates(paths: list[Path], per: str) -> list[float]:
    """Returns the seconds per problem or per sample of each configuration.

    The problem is the item id before ``#``.

    Args:
        paths: ``results.jsonl`` of each configuration.
        per: ``"item"`` for seconds per problem, anything else for seconds per sample.

    Returns:
        One rate per configuration with at least one row.
    """
    rates = []
    for path in paths:
        seconds, items, lines = 0.0, set(), 0
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                seconds += float(row.get("elapsed_s") or 0.0)
                items.add(str(row.get("item_id")).split("#")[0])
                lines += 1
        count = len(items) if per == "item" else lines
        if count:
            rates.append(seconds / count)
    return rates


def main() -> int:
    """Prints the L3 counts and the cost of baseline, execution and SWEET.

    The canonical solutions are counted once per language, because they do not depend on the
    model.

    Returns:
        0 on success, 1 if L3 is not prepared.
    """
    cfg = load_experiment(["paths=cluster", "stage=generate_baseline", "levels=[L3]"])
    store = ArtifactStore(cfg.paths.artifacts)
    runs = store.root / "_runs"
    w = sys.stdout.write
    counts: dict[str, Counter[str]] = {}
    negatives: dict[str, int] = {}
    for lang in LANGUAGES:
        ref, nat = problems_ref(Language(lang), "L3"), native_ref(Language(lang), "L3")
        if not store.exists(ref) or not store.exists(nat):
            w(f"L3 {lang} not prepared: run bash scripts/submit_l3.sh data\n")
            return 1
        counts[lang] = Counter(str(d) for d in store.read_table(ref)["dataset"])
        negatives[lang] = len(store.read_table(nat))
    w("##### L3 test: problemi e negativi umani\n")
    for lang in LANGUAGES:
        w(f"  {lang:<10} problemi {dict(counts[lang])}, negativi {negatives[lang]}\n")

    totals: defaultdict[str, float] = defaultdict(float)
    w("\n##### baseline L3 (GPU) ed esecuzione (CPU), per modello\n")
    for model in MODELS:
        for lang in LANGUAGES:
            per = baseline_per_problem(store, model, lang)
            exe = execution_per_sample(store, model, lang)
            n_long = counts[lang].get(LONG, 0)
            n_std = sum(counts[lang].values()) - n_long
            if per is None:
                w(f"  {model} {lang}: baseline L2 senza tempi\n")
                continue
            low = per * (n_std + n_long)
            high = per * (n_std + 2 * n_long)
            samples = N * (n_std + n_long)
            exe_s = (exe or 0.0) * samples
            canon_s = (
                (exe or 0.0) * CANONICAL_REPEATS * (n_std + n_long) if model == MODELS[0] else 0.0
            )
            totals["base_low"] += low
            totals["base_high"] += high
            totals["exec"] += exe_s
            totals["canon"] += canon_s
            w(f"  {model} {lang}: {per:.1f} s/problema L2 -> baseline {span(low, high)}; "
              f"esecuzione {exe or 0:.2f} s/campione -> {h(exe_s)}\n")  # fmt: skip
    w(f"  TOTALE baseline {span(totals['base_low'], totals['base_high'])} GPU; esecuzione "
      f"{h(totals['exec'])} CPU; canoniche (3 ripetizioni) {h(totals['canon'])} CPU\n")  # fmt: skip
    sweet_cost(runs, counts, negatives)
    return 0


def sweet_cost(runs: Path, counts: dict[str, Counter[str]], negatives: dict[str, int]) -> None:
    """Prints the cost of SWEET generation and detection on L3 from the L2 dev worker times.

    The detection times on the L1 dev negatives give the lower bound.

    Args:
        runs: ``_runs`` folder of the artifacts.
        counts: Problems per dataset, per language.
        negatives: Human negatives per language.
    """
    w = sys.stdout.write
    w("\n##### SWEET su L3 (GPU; non congelato: costi della configurazione media dello sweep)\n")
    sweet: defaultdict[str, float] = defaultdict(float)
    for model in MODELS:
        for lang in LANGUAGES:
            gen = worker_rate(
                sorted(
                    (runs / "watermark" / "sweet" / model).glob(f"*/L2_{lang}_dev/results.jsonl")
                ),
                "item",
            )
            det = worker_rate(
                sorted((runs / "detect" / "sweet" / model).glob(
                    f"*/neg_human/L2_{lang}_dev/results.jsonl")),
                "sample",
            )  # fmt: skip
            det_l1 = worker_rate(
                sorted((runs / "detect" / "sweet" / model).glob(
                    f"*/neg_human/L1_{lang}_dev/results.jsonl")),
                "sample",
            )  # fmt: skip
            n_long = counts[lang].get(LONG, 0)
            n_all = sum(counts[lang].values())
            if gen is None or det is None:
                w(f"  {model} {lang}: tempi di L2 dev assenti (gen {gen}, detect {det})\n")
                continue
            low, high = gen * n_all, gen * (n_all + n_long)
            subjects = {"positives": N * n_all, "neg_llm": N * n_all, "neg_human": negatives[lang]}
            det_s = det * sum(subjects.values())
            det_low = (det_l1 if det_l1 is not None else det) * sum(subjects.values())
            sweet["gen_low"] += low
            sweet["gen_high"] += high
            sweet["det"] += det_s
            sweet["det_low"] += det_low
            parts = ", ".join(f"{k} {v}" for k, v in subjects.items())
            w(f"  {model} {lang}: generazione {gen:.1f} s/problema -> {span(low, high)}; "
              f"rilevazione {det:.3f} s/campione x {sum(subjects.values())} ({parts}) "
              f"-> {h(det_s)}; con i tempi di L1 dev {det_l1 or 0:.3f} s/campione -> "
              f"{h(det_low)}\n")  # fmt: skip
    w(f"  TOTALE SWEET L3: generazione {span(sweet['gen_low'], sweet['gen_high'])} GPU; "
      f"rilevazione {h(sweet['det_low'])} (tempi di L1) – {h(sweet['det'])} (tempi di L2) "
      f"GPU\n")  # fmt: skip
    sweet_diagnosis(runs)


def sweet_diagnosis(runs: Path) -> None:
    """Prints the spread of the SWEET times over the configurations of the sweep.

    It helps to understand the difference between the models. It also prints the lines of the
    detection worker logs that name the device.

    Args:
        runs: ``_runs`` folder of the artifacts.
    """
    w = sys.stdout.write
    w("\n##### SWEET: s per problema o campione fra le configurazioni (min / mediana / max, n)\n")
    phases = (
        ("generazione L2 dev", "watermark/sweet/{m}/*/L2_{lang}_dev/results.jsonl", "item"),
        (
            "rilevazione L1 dev",
            "detect/sweet/{m}/*/neg_human/L1_{lang}_dev/results.jsonl",
            "sample",
        ),
        (
            "rilevazione L2 dev",
            "detect/sweet/{m}/*/neg_human/L2_{lang}_dev/results.jsonl",
            "sample",
        ),
    )
    for model in MODELS:
        for phase, pattern, per in phases:
            for lang in LANGUAGES:
                rates = sorted(
                    worker_rates(sorted(runs.glob(pattern.format(m=model, lang=lang))), per)
                )
                if rates:
                    w(f"  {model} {lang} {phase}: {rates[0]:.3f} / {statistics.median(rates):.3f}"
                      f" / {rates[-1]:.3f} ({len(rates)})\n")  # fmt: skip
        for log in sorted(
            (runs / "detect" / "sweet" / model).glob("*/neg_human/L2_java_dev/worker.log")
        )[:1]:
            lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
            found = [x for x in lines if any(k in x.lower() for k in ("cuda", "device", "gpu"))]
            w(f"  {model} worker.log: {found[:3]}\n")


if __name__ == "__main__":
    raise SystemExit(main())
