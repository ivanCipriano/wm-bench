"""State and report of milestone M12 (imperceptibility and capacity, ADR-015) for a frozen method.

Usage (with bench-core, login node, no job):
    python scripts/check_m12.py METHOD              # complete artifacts per step
    python scripts/check_m12.py METHOD --report     # plus the metrics per cell

Steps: ``perplexity`` (marked samples, references), ``logreg`` and ``unixcoder`` (one output per
reference), ``metrics``. The report prints per cell the metrics with CI, the empty samples per side
with the flag of the cells where the two fractions differ by more than 2 points (decision of the
user of 28 October 2026), the outcome of the fold check and, for MCGMark, the capacity metrics of
the ``metrics`` stage (SPEC §13.5). For ACW also the format-free steps (``logreg_fmtfree``,
``unixcoder_fmtfree``, ``acw_format``; ADR-015 §7) and their metrics next to the official ones.

Post-hoc methods (``mcss``, ``multimark``; phase P6 of ``PIPELINE_metodo.md``, the specification of
the MultiMark library; ADR-019): one cell per frozen configuration, with the label
(``prudent``/``high_capacity``) in the cell name, only the baseline as reference (no twin) and the
capacity metrics as for MCGMark. For the five methods the output does not change.

Attributes:
    LEVEL: Data level of the cells.
    SPLIT: Split of the cells (``test``).
    CAPACITY: Capacity metrics printed for the multi-bit methods.
    POSTHOC: Post-hoc methods, with one cell per frozen configuration.
    MULTIBIT: Methods with a message, whose capacity metrics are printed.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from bench.config.builder import load_experiment
from bench.hpo.freeze import FINAL_LEVELS, load_freeze
from bench.pipeline.stage import Cell
from bench.pipeline.stages.acw_format import acw_format_ref
from bench.pipeline.stages.imperceptibility import (
    FORMAT_FREE,
    FORMAT_FREE_METHODS,
    ImperceptibilityMetricsStage,
    adversarial_ref,
    imperceptibility_ref,
    references,
)
from bench.pipeline.stages.metrics import metrics_ref
from bench.store.artifact_store import ArtifactStore

LEVEL, SPLIT = "L1", "test"
CAPACITY = ("message_accuracy", "bit_accuracy", "embedding_success_rate")
POSTHOC = ("mcss", "multimark")
MULTIBIT = ("mcgmark", *POSTHOC)


def fmt(row: dict[Any, Any]) -> str:
    """Formats a metric row as name, value, CI, ``n`` and CI method.

    Args:
        row: Row of a metrics table.
    """
    lo, hi = row.get("ci_low"), row.get("ci_high")
    ci = "" if lo is None or hi is None else f" [{lo:.4f}; {hi:.4f}]"
    return f"  {row['name']:<40} {row['value']:.4f}{ci} n={row['n']} ({row['ci_method']})"


def main() -> int:
    """Prints the state of the M12 steps and, with ``--report``, the metrics per cell.

    Returns:
        0, or 1 if the method is not frozen.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("method", choices=["sweet", "acw", "stone", "promptmark", "mcgmark",
                                           *POSTHOC])  # fmt: skip
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    method = args.method
    cfg = load_experiment(
        ["paths=cluster", "stage=metrics_imperceptibility", f"methods=[{method}]"]
    )
    store = ArtifactStore(cfg.paths.artifacts)
    record = load_freeze(store, method)
    if record is None:
        sys.stdout.write(f"##### {method}: NOT FROZEN\n")
        return 1
    stage = ImperceptibilityMetricsStage(cfg)
    steps: dict[str, list[tuple[str, Any]]] = {
        "perplexity": [],
        "logreg": [],
        "unixcoder": [],
        "metrics": [],
    }
    format_free = method in FORMAT_FREE_METHODS
    if format_free:
        steps.update({"logreg_fmtfree": [], "unixcoder_fmtfree": [], "acw_format": []})
    cells = []
    for frozen in record.cells:
        if frozen.not_applicable or frozen.config_hash is None:
            continue
        cell = Cell(
            method=method,
            model_id=frozen.model_id,
            level=LEVEL,
            language=frozen.language,
            split=SPLIT,
            config_hash=frozen.config_hash,
        )
        name = f"{frozen.model_id} {frozen.language}"
        if frozen.label:  # post-hoc: several configurations per (model, language)
            name += f" {frozen.label}"
        cells.append((name, cell))
        add_steps(steps, stage, method, name, cell)
    sys.stdout.write(f"##### {method} M12 on {LEVEL} {SPLIT}\n")
    for step, refs in steps.items():
        missing = [n for n, r in refs if not store.exists(r)]
        state = "COMPLETE" if not missing else "INCOMPLETE"
        sys.stdout.write(f"{step:<18} {len(refs) - len(missing):>4}/{len(refs):<4} {state}\n")
        for n in missing:
            sys.stdout.write(f"    missing: {n}\n")
    if args.report:
        flagged: list[str] = []
        for (name, cell), (_, ref) in zip(cells, steps["metrics"], strict=True):
            sys.stdout.write(f"\n##### {method} {name} (config {cell.config_hash})\n")
            if not store.exists(ref):
                sys.stdout.write("  metrics: MISSING\n")
                continue
            flagged += write_cell(store, method, name, cell, ref)
            if format_free:
                write_format(store, method, cell)
        sys.stdout.write(f"\nempty-fraction gaps > 2 points: {flagged or 'none'}\n")
    return 0


def add_steps(
    steps: dict[str, list[tuple[str, Any]]],
    stage: ImperceptibilityMetricsStage,
    method: str,
    name: str,
    cell: Cell,
) -> None:
    """Adds the expected artifacts of a cell, per step.

    Args:
        steps: Artifact references by step name, filled in place.
        stage: Imperceptibility metrics stage, which gives the perplexity references.
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        name: Name of the cell in the output (model, language and label).
        cell: Test cell of the frozen configuration.
    """
    model, h, lang = str(cell.model_id), str(cell.config_hash), str(cell.language)
    format_free = method in FORMAT_FREE_METHODS
    steps["perplexity"].append((f"{name} marked", stage.ppl(cell, None)))
    for r in references(method):
        steps["perplexity"].append((f"{name} {r}", stage.ppl(cell, r)))
        for variant in ("logreg", "unixcoder"):
            ref = adversarial_ref(variant, method, model, h, r, LEVEL, lang, SPLIT)
            steps[variant].append((f"{name} {r}", ref))
            if format_free:
                ref = adversarial_ref(
                    variant + FORMAT_FREE, method, model, h, r, LEVEL, lang, SPLIT
                )
                steps[variant + FORMAT_FREE].append((f"{name} {r}", ref))
    if format_free:
        steps["acw_format"].append((name, acw_format_ref(method, model, h, LEVEL, lang, SPLIT)))
    steps["metrics"].append((name, imperceptibility_ref(method, model, h, LEVEL, lang, SPLIT)))


def write_cell(store: ArtifactStore, method: str, name: str, cell: Cell, ref: Any) -> list[str]:
    """Prints metrics, empty samples per side (with the flags), folds and capacity of a cell.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        name: Name of the cell in the output (model, language and label).
        cell: Test cell of the frozen configuration.
        ref: Reference of the imperceptibility metrics of the cell.

    Returns:
        The flagged empty-fraction gaps, as ``<name> <key>``.
    """
    flagged = []
    for row in store.read_table(ref).to_dict(orient="records"):
        sys.stdout.write(fmt(row) + "\n")
    manifest = store.read_manifest(ref)
    gaps = (manifest.extra or {}).get("empty_gaps", {}) if manifest else {}
    for key, gap in gaps.items():
        mark = "  <-- FLAG: > 2 punti" if gap.get("flag") else ""
        sys.stdout.write(f"  {key}: {gap.get('gap', 0):.4f}{mark}\n")
        if gap.get("flag"):
            flagged.append(f"{name} {key}")
    model, lang, h = str(cell.model_id), str(cell.language), str(cell.config_hash)
    for variant in ("logreg", "unixcoder"):
        for r in references(method):
            adv = adversarial_ref(variant, method, model, h, r, LEVEL, lang, SPLIT)
            m = store.read_manifest(adv) if store.exists(adv) else None
            if m is not None:
                extra = m.extra or {}
                sys.stdout.write(
                    f"  {variant} vs {r}: folds disjoint by problem "
                    f"{extra.get('folds_disjoint_by_problem')}, fold AUROC "
                    f"{[round(a, 3) for a in extra.get('fold_auroc', [])]}\n"
                )
    if method in MULTIBIT:
        cap = metrics_ref(method, model, h, LEVEL, lang, SPLIT, list(FINAL_LEVELS))
        if store.exists(cap):
            for row in store.read_table(cap).to_dict(orient="records"):
                if row["name"] in CAPACITY:
                    sys.stdout.write(fmt(row) + "\n")
    return flagged


def write_format(store: ArtifactStore, method: str, cell: Cell) -> None:
    """Prints, for ACW, official detection and detection without rules 44 and 45 side by side.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        cell: Test cell of the frozen configuration.
    """
    ref = acw_format_ref(
        method, str(cell.model_id), str(cell.config_hash), LEVEL, str(cell.language), SPLIT
    )
    sys.stdout.write("  --- format-free (rules 44, 45; ADR-015 §7)\n")
    if not store.exists(ref):
        sys.stdout.write("  acw_format: MISSING\n")
        return
    for row in store.read_table(ref).to_dict(orient="records"):
        sys.stdout.write(fmt(row) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
