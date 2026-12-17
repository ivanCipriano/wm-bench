"""State and results of the attacks on the test split of a frozen method (M10, ADR-012; P6).

M10 is a milestone of the benchmark.

Usage (with bench-core, login node, no job):
    python scripts/check_attacks.py METHOD ATTACK[,ATTACK] [--missing] [--report] python
    scripts/check_attacks.py mcss|multimark ATTACK[,ATTACK] --level L1|L2|L3 [--report]

P6 and P7.a are phases of ``PIPELINE_metodo.md``, the specification of the MultiMark library; D
numbers are rows of ``docs/deviations.md``. For every step of ``submit_attacks_l1.sh`` (attack,
execute, detect, metrics) it counts the complete artifacts of the cells (model, language, attack
configuration) with the frozen configuration of the method. The first ``INCOMPLETE`` step is the
next one to submit.

With ``--control`` it adds the steps of the negative control (D34: attack on the baseline,
detection, metrics) for the points with ``negative_control`` and, with ``--report``, for every cell
the FPR on the rewritten baseline next to TPR and AUROC and the outcome of the user's rule.

For T3.1 (re-marking with k2, ADR-014 §3) it adds the steps of the second key (threshold of k2,
freeze, human test negatives with k2, attacked with k2, metrics of the re-marking) and, with
``--report``, the four categories k1/k2, TPR, AUROC and test FPR with k2, the two thresholds and the
status fractions, all with confidence interval.

With ``--report`` it prints, per cell, the intensity of the attack (from the manifest of the attack
stage: statuses, changed fraction, 1 − CodeBLEU, means of the counts) and the metrics (TPR, AUROC,
Pass@1, ΔPass@1 against the baseline and against the unattacked marked samples), with the fraction
of ``UNCHANGED`` samples next to the TPR; for the LLM attacks also attacker, decoding and SHA-256 of
the prompts. For T2.3 also the translation states (``translation_state``: interface kept, function
wrapped in a class, renamed, missing, syntax, extra statements), on all samples and on those that
fail the tests.

**Post-hoc methods** (``mcss``, ``multimark``; P6, ADR-019): one cell per frozen configuration
(label ``prudent``/``high_capacity`` in the cell name) and ``--level``: on L2 only the points chosen
for the test (:data:`bench.chains.POSTHOC_POINTS`: the set S, plus T1.6, T2.4k and T2.5 with all
their points), on L3 ClassEval (the same points as the chains). For the five methods ``--level``
stays L1 and the output does not change.

**P7.a** (ADR-018 §5): for ACW, STONE and MCGMark also ``--level L2``, only with T1.6 and T2.5 (all
their points; there are no java and cpp cells because the two attacks are Python only).

Attributes:
    LEVEL: Default data level.
    SPLIT: Split of the attacks (``test``).
    POSTHOC: Post-hoc methods, with one cell per frozen configuration.
    LLM_REWRITES: LLM rewrites, whose Pass@1 failures are split by renamed entry function.
    TRANSLATIONS: Translations (T2.3), classified by interface (decision log "TR" of wm, 1 December
        2026) instead of ``entry_status``, which uses ``defines()`` at any depth (``class Main`` =
        ``kept``).
    REPORT_METRICS: Metrics printed per cell with ``--report``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import replace
from typing import Any

import pandas as pd

from bench.attacks.base import grid_attacks, negative_control_attacks
from bench.attacks.interface import pass_failures
from bench.chains import P7A_ATTACKS, P7A_LEVELS, P7A_METHODS
from bench.config.builder import load_experiment
from bench.domain.models import Problem
from bench.hpo.freeze import FINAL_LEVELS, freeze_ref, load_freeze
from bench.pipeline.stage import Cell
from bench.pipeline.stages.attack import attacked_ref, attacked_subject
from bench.pipeline.stages.attack_control import (
    attacked_baseline_ref,
    control_detection_ref,
    control_metrics_ref,
)
from bench.pipeline.stages.calibrate import primary_view, threshold_ref
from bench.pipeline.stages.detect import detection_ref
from bench.pipeline.stages.execute import execution_ref
from bench.pipeline.stages.generate_baseline import problems_ref
from bench.pipeline.stages.metrics import _detected, metrics_ref
from bench.pipeline.stages.remark import ALT_KEY_ID, REMARK_ATTACK, remark_metrics_ref
from bench.pipeline.stages.watermark import make_adapter
from bench.store.artifact_store import ArtifactStore

LEVEL, SPLIT = "L1", "test"
POSTHOC = ("mcss", "multimark")
LLM_REWRITES = frozenset({"T2.2", "T3.1"})  # LLM rewrites: entry function renamed?
TRANSLATIONS = frozenset({"T2.3"})
REPORT_METRICS = (
    "tpr_at_fpr", "auroc", "pass_at_1", "delta_pass_at_1_pp", "delta_pass_at_1_pp_vs_marked",
    "changed_fraction", "tool_error_fraction", "codebleu_distance",
)  # fmt: skip


def _metrics(store: ArtifactStore, ref: Any) -> dict[str, float]:
    """Returns the value of every metric of an artifact (empty if it is missing).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        ref: Reference of the metrics table.
    """
    if not store.exists(ref):
        return {}
    table = store.read_table(ref)
    return dict(zip(table["name"], table["value"], strict=True))


def main() -> int:  # noqa: PLR0912, PLR0915
    """Prints the state of the steps and, with ``--report``, the results of the cells.

    Returns:
        0, or 1 if the method is not frozen.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("method", choices=["sweet", "acw", "stone", "promptmark", "mcgmark",
                                           *POSTHOC])  # fmt: skip
    parser.add_argument("attacks")
    parser.add_argument("--missing", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--control", action="store_true", help="controllo negativo (D34)")
    parser.add_argument("--level", choices=["L1", "L2", "L3"], default=LEVEL,
                        help="post-hoc only (L2: chosen points, L3 = ClassEval)")  # fmt: skip
    args = parser.parse_args()
    method = args.method
    level = args.level
    if not level_allowed(method, level, args.attacks.split(",")):
        parser.error(
            "--level L2/L3 is only for the post-hoc methods (mcss, multimark) and, on L2, for "
            f"{', '.join(P7A_METHODS)} with {', '.join(P7A_ATTACKS)} (P7.a)"
        )
    cfg = load_experiment(["paths=cluster", "stage=attack"])
    store = ArtifactStore(cfg.paths.artifacts)
    record = load_freeze(store, method)
    if record is None:
        sys.stdout.write(f"##### {method}: NOT FROZEN\n")
        return 1
    steps: dict[str, list[tuple[str, Any]]] = {s: [] for s in _step_names(args)}
    report: list[tuple[str, Any, Any, Any, Any]] = []
    control: list[tuple[str, Any, Any]] = []
    remark: list[tuple[str, Any]] = []
    for attack_id in args.attacks.split(","):
        for attack in grid_attacks(attack_id).values():
            for cell in record.cells:
                if cell.not_applicable or cell.config_hash is None:
                    continue
                if not attack.supports(cell.language):  # for example T4 in Java and C++: no cell
                    continue
                model, lang, h = cell.model_id, cell.language, cell.config_hash
                # hash of the cell with the current version of the catalog of its language
                params_hash = attack.params_hash(lang)
                if not chosen_point(method, level, attack_id, params_hash):
                    continue
                name = f"{attack_id} {json.dumps(attack.params, sort_keys=True)} {model} {lang}"
                if cell.label:  # post-hoc: several configurations per (model, language)
                    name += f" {cell.label}"
                base = Cell(
                    method=method, model_id=model, level=level, language=lang, split=SPLIT,
                    attack_id=attack_id, attack_params_hash=params_hash,
                )  # fmt: skip
                attacked = attacked_ref(
                    attack_id, params_hash, method, model, h, level, lang, SPLIT
                )
                steps["attack"].append((name, attacked))
                exe = execution_ref(replace(base, source="attacked"), h)
                steps["execute"].append((name, exe))
                subject = attacked_subject(attack_id, params_hash)
                det = detection_ref(method, model, h, subject, level, lang, SPLIT)
                steps["detect"].append((name, det))
                ref = metrics_ref(
                    method, model, h, level, lang, SPLIT, FINAL_LEVELS, (attack_id, params_hash)
                )
                steps["metrics"].append((name, ref))
                report.append((name, attacked, ref, exe, det))
                if args.control and params_hash in negative_control_attacks(
                    attack_id, language=lang
                ):
                    key = (attack_id, params_hash)
                    control.append(
                        _add_control(steps, method, model, lang, h, key, name, ref, level)
                    )
                if attack_id == REMARK_ATTACK:
                    remark.append(
                        _add_remark(steps, method, model, lang, h, params_hash, name, level)
                    )

    sys.stdout.write(f"##### {method} attacks {args.attacks} on {level} {SPLIT}\n")
    _write_steps(store, steps, args.missing)
    if args.report:
        _write_report(store, report, make_adapter(cfg, method), level)
        if args.control:
            _write_control(store, control, cfg.detection.target_fpr)
        if remark:
            _write_remark(store, remark)
    return 0


def level_allowed(method: str, level: str, attacks: list[str]) -> bool:
    """Tells whether the level is allowed for the method and the attacks.

    L1 for all methods; L2 and L3 for the post-hoc ones; L2 for the methods of P7.a with the P7.a
    attacks only (T1.6, T2.5).

    Args:
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        attacks: IDs of the attacks requested.
    """
    if level == LEVEL or method in POSTHOC:
        return True
    p7a = level in P7A_LEVELS and method in P7A_METHODS
    return p7a and all(a in P7A_ATTACKS for a in attacks)


def chosen_point(method: str, level: str, attack_id: str, params_hash: str) -> bool:
    """Tells whether a point of the attack is checked.

    For the post-hoc methods outside L1 only the points chosen for the test
    (``bench.chains.POSTHOC_POINTS``; an attack without listed points keeps all of them, like the
    ``attack_points`` option of the chains); for the other methods and on L1 all of them.

    Args:
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        attack_id: ID of the attack in the catalog (for example ``T2.1``).
        params_hash: ``attack_params_hash`` of the point.
    """
    if method not in POSTHOC or level == LEVEL:
        return True
    from bench.chains import POSTHOC_POINTS

    points = POSTHOC_POINTS.get(level, {}).get(attack_id)
    return points is None or params_hash in points


def _add_control(
    steps: dict[str, list[tuple[str, Any]]],
    method: str,
    model: str,
    lang: str,
    h: str,
    key: tuple[str, str],
    name: str,
    ref: Any,
    level: str = LEVEL,
) -> tuple[str, Any, Any]:
    """Adds the steps of the negative control (D34) of a cell.

    The rewritten baseline is per model and language, common to all the methods.

    Args:
        steps: Artifact references by step name, filled in place.
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        model: Identifier of the generator model.
        lang: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
        h: ``config_hash`` of the frozen configuration of the cell.
        key: ID of the attack and ``attack_params_hash`` of the point.
        name: Name of the cell in the output (attack, parameters, model, language, label).
        ref: Reference of the metrics of the attacked cell.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).

    Returns:
        The name of the cell, the reference of its metrics and that of the control metrics.
    """
    base_ref = (f"{model} {lang}", attacked_baseline_ref(*key, model, level, lang, SPLIT))
    if base_ref not in steps["control_attack"]:
        steps["control_attack"].append(base_ref)
    det = control_detection_ref(method, model, h, *key, level, lang, SPLIT)
    steps["control_detect"].append((name, det))
    cref = control_metrics_ref(method, model, h, level, lang, SPLIT, list(FINAL_LEVELS), key)
    steps["control_metrics"].append((name, cref))
    return name, ref, cref


def _step_names(args: argparse.Namespace) -> tuple[str, ...]:
    """Returns the steps to check: those of every attack, of the negative control and of T3.1.

    Args:
        args: Command-line arguments.
    """
    names: tuple[str, ...] = ("attack", "execute", "detect", "metrics")
    if args.control:
        names += ("control_attack", "control_detect", "control_metrics")
    if REMARK_ATTACK in args.attacks.split(","):
        names += ("k2_threshold", "k2_freeze", "k2_neg_test", "k2_detect", "k2_metrics")
    return names


def _write_steps(
    store: ArtifactStore, steps: dict[str, list[tuple[str, Any]]], show_missing: bool
) -> None:
    """Prints the complete artifacts per step (the first ``INCOMPLETE`` is the next to submit).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        steps:Artifact references by step name.
        show_missing: Whether to print the missing cells.
    """
    for step, refs in steps.items():
        missing = [n for n, r in refs if not store.exists(r)]
        state = "COMPLETE" if not missing else "INCOMPLETE"
        sys.stdout.write(f"{step:<16} {len(refs) - len(missing):>4}/{len(refs):<4} {state}\n")
        if show_missing:
            sys.stdout.write("".join(f"    missing: {m}\n" for m in missing))


def _add_remark(
    steps: dict[str, list[tuple[str, Any]]],
    method: str,
    model: str,
    lang: str,
    h: str,
    params_hash: str,
    name: str,
    level: str = LEVEL,
) -> tuple[str, Any]:
    """Adds the steps of the second key of a T3.1 cell.

    Args:
        steps: Artifact references by step name, filled in place.
        method: Name of the method in the registry (for example ``mcgmark`` or ``multimark``).
        model: Identifier of the generator model.
        lang: Language of the cell (``python``, ``java``, ``cpp`` or ``javascript``).
        h: ``config_hash`` of the frozen configuration of the cell.
        params_hash: ``attack_params_hash`` of the T3.1 point.
        name: Name of the cell in the output (attack, parameters, model, language, label).
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).

    Returns:
        The name of the cell and the reference of the metrics of the re-marking.
    """
    steps["k2_threshold"].append(
        (name, threshold_ref(method, model, lang, h, FINAL_LEVELS, ALT_KEY_ID))
    )
    if not steps["k2_freeze"]:
        steps["k2_freeze"].append((method, freeze_ref(method, ALT_KEY_ID)))
    steps["k2_neg_test"].append(
        (name, detection_ref(method, model, h, "neg_human", level, lang, SPLIT, ALT_KEY_ID))
    )
    subject = attacked_subject(REMARK_ATTACK, params_hash)
    steps["k2_detect"].append(
        (name, detection_ref(method, model, h, subject, level, lang, SPLIT, ALT_KEY_ID))
    )
    ref = remark_metrics_ref(
        method, model, h, level, lang, SPLIT, list(FINAL_LEVELS), (REMARK_ATTACK, params_hash)
    )
    steps["k2_metrics"].append((name, ref))
    return name, ref


def _write_remark(store: ArtifactStore, remark: list[tuple[str, Any]]) -> None:
    """Prints, for T3.1, all the metrics of the re-marking with CI and the two thresholds.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        remark: Name of every cell with the reference of its re-marking metrics.
    """
    for name, ref in remark:
        sys.stdout.write(f"\n##### T3.1 k1/k2 {name}\n")
        if not store.exists(ref):
            sys.stdout.write("  (metrics_remark missing)\n")
            continue
        table = store.read_table(ref)
        for row in table.to_dict(orient="records"):
            low, high = row["ci_low"], row["ci_high"]
            ci = f"[{low:.4f}; {high:.4f}]" if pd.notna(low) and pd.notna(high) else ""
            sys.stdout.write(f"  {row['name']!s:<34} {row['value']:.4f} {ci} n={row['n']}\n")
        values = dict(zip(table["name"], table["value"], strict=True))
        t1, t2 = values.get("threshold_k1"), values.get("threshold_k2")
        if t1 is not None and t2 is not None:
            ratio = t2 / t1 if t1 else float("nan")
            sys.stdout.write(f"  THRESHOLDS k1 {t1:.4f}  k2 {t2:.4f}  k2/k1 {ratio:.3f}\n")


def _write_report(
    store: ArtifactStore,
    report: list[tuple[str, Any, Any, Any, Any]],
    adapter: Any,
    level: str = LEVEL,
) -> None:
    """Prints intensity and metrics per cell (``--report``).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        report: Per cell: name and references of attacked samples, metrics, execution and detection.
        adapter: Adapter of the method, for the primary view of the scores.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
    """
    for name, attacked, ref, exe, det in report:
        sys.stdout.write(f"\n##### {name}\n")
        manifest = store.read_manifest(attacked) if store.exists(attacked) else None
        extra = manifest.extra if manifest else {}
        if extra:
            sys.stdout.write(
                f"  status {extra.get('status_counts')}"
                f"  changed {extra.get('changed_fraction')}"
                f"  1-CodeBLEU {extra.get('codebleu_distance_mean')}"
                f" (changed only {extra.get('codebleu_distance_mean_changed')})\n"
                f"  detail means {json.dumps(extra.get('detail_means_changed'))}\n"
                f"  tools {json.dumps(extra.get('tool_versions'))}\n"
            )
            if "attacker" in extra:  # LLM attacks (T2.2, T2.3)
                attacker = extra["attacker"]
                sys.stdout.write(
                    f"  attacker {attacker.get('hf_repo')} @ {attacker.get('snapshot')}"
                    f"  decoding {json.dumps(attacker.get('decoding'), sort_keys=True)}\n"
                    f"  prompts_sha256 {json.dumps(extra.get('prompts_sha256'))}\n"
                )
            if extra.get("attack_id") == "T2.1":
                _write_refactor(store, attacked, level)
            if extra.get("attack_id") == "T2.4":
                _write_truncate(store, attacked)
        values = _metrics(store, ref)
        unchanged = _unchanged_fraction(extra)
        if values:
            parts = [f"{k} {values[k]:.4f}" for k in REPORT_METRICS if k in values]
            if unchanged is not None:  # next to the TPR (request of the user, T2.2)
                parts.insert(1, f"unchanged_fraction {unchanged:.4f}")
            sys.stdout.write("  " + "  ".join(parts) + "\n")
        if store.exists(attacked):
            _write_outcomes(store, attacked, ref, exe, det, adapter)
            if extra.get("attack_id") in LLM_REWRITES and store.exists(exe):
                _write_entry(store, attacked, exe, level)
            if extra.get("attack_id") in TRANSLATIONS:
                _write_translation(store, attacked, exe)


def _write_entry(store: ArtifactStore, attacked: Any, exe: Any, level: str = LEVEL) -> None:
    """Prints the Pass@1 failures split by entry function renamed or missing, and the others.

    Decision of the user of 28 October 2026 (T3.1; ``bench.attacks.interface``).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        attacked: Reference of the attacked samples of the cell.
        exe: Reference of the execution of the attacked samples.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
    """
    samples = store.read_table(attacked)
    lang = str(samples["language"].iloc[0])
    problems = {
        str(r["problem_key"]): Problem.model_validate(r)
        for r in store.read_table(problems_ref(level, lang)).to_dict(orient="records")
    }
    runs = store.read_table(exe)
    status = {str(k): str(v) for k, v in zip(runs["sample_id"], runs["status"], strict=True)}
    got = pass_failures(samples.to_dict(orient="records"), status, problems)
    applied = int((samples["attack_status"] == "APPLIED").sum())
    lost = got["renamed"] + got["missing"]
    sys.stdout.write(
        f"  pass@1 failures {got['failed']}/{got['n']}: entry point renamed {got['renamed']}, "
        f"missing {got['missing']}, other {got['other']}; entry lost in "
        f"{lost}/{applied} APPLIED ({lost / max(1, applied):.4f})\n"
    )


def _write_translation(store: ArtifactStore, attacked: Any, exe: Any) -> None:
    """Prints, for T2.3, the translation state per sample.

    The state is ``translation_state`` in the ``detail``, computed by the attack with
    ``bench.attacks.translation_status``, on all the samples and on those that fail the tests only;
    also invalid intermediate and correction turns. Cells produced before the contract (without
    ``translation_state``): ``n/a`` (use ``show_attack_diffs.py``, which recomputes it from the
    code).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        attacked: Reference of the attacked samples of the cell.
        exe: Reference of the execution of the attacked samples.
    """
    samples = store.read_table(attacked)
    details = [json.loads(d) if isinstance(d, str) and d else {} for d in samples["attack_detail"]]
    if not any("translation_state" in d for d in details):
        sys.stdout.write("  translation states n/a (cell produced before the contract)\n")
        return
    status: dict[str, str] = {}
    if store.exists(exe):
        runs = store.read_table(exe)
        status = {str(k): str(v) for k, v in zip(runs["sample_id"], runs["status"], strict=True)}
    states: Counter[str] = Counter()
    failing: Counter[str] = Counter()
    pivot_bad = repaired = accepted = 0
    for sid, d in zip(samples["sample_id"], details, strict=True):
        state = str(d.get("translation_state", "n/a"))
        states[state] += 1
        if status and status.get(str(sid)) != "PASSED":
            failing[state] += 1
        pivot_bad += bool(d.get("pivot_syntax_error"))
        for leg in ("forward_", "backward_"):
            repaired += bool(d.get(f"{leg}repair_used"))
            accepted += bool(d.get(f"{leg}repair_accepted"))
    sys.stdout.write(f"  translation states {dict(states.most_common())}\n")
    if status:
        sys.stdout.write(f"  translation states of failing samples {dict(failing.most_common())}\n")
    sys.stdout.write(
        f"  pivot syntax errors {pivot_bad}/{len(details)}  repair turns {repaired}"
        f" (accepted {accepted})\n"
    )


def _write_outcomes(
    store: ArtifactStore, attacked: Any, ref: Any, exe: Any, det: Any, adapter: Any
) -> None:
    """Prints the outcomes of the attack per cell (decisions of the user of 26 October 2026, T2.4).

    - fractions of ``UNCHANGED``, ``NOT_APPLICABLE`` and ``TOOL_ERROR`` on all samples;
    - outcome of the execution of the changed samples: does not compile (``COMPILE_ERROR``,
      ``SYNTAX_ERROR``) or compiles but fails (failed tests, error, timeout);
    - ``FAILED`` detections (the detector fails on the attacked code);
    - secondary TPR on the changed samples only (``APPLIED``), with the frozen threshold of the
      cell: ``UNCHANGED``, ``NOT_APPLICABLE`` and ``TOOL_ERROR`` excluded (the main TPR includes
      them, invariant I1).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        attacked: Reference of the attacked samples of the cell.
        ref: Reference of the metrics of the attacked cell (its folder gives the threshold).
        exe: Reference of the execution of the attacked samples.
        det: Reference of the detection of the attacked samples.
        adapter: Adapter of the method, for the primary view of the scores.
    """
    samples = store.read_table(attacked)
    n = len(samples)
    status = samples.set_index("sample_id")["attack_status"]
    shares = {
        s: float((status == s).sum()) / n for s in ("UNCHANGED", "NOT_APPLICABLE", "TOOL_ERROR")
    }
    sys.stdout.write("  fractions " + "  ".join(f"{k} {v:.4f}" for k, v in shares.items()) + "\n")
    applied = set(status.index[status == "APPLIED"])
    if store.exists(exe):
        runs = store.read_table(exe)
        runs = runs[runs["sample_id"].isin(applied)]
        counts = Counter(str(s) for s in runs["status"])
        compile_errors = counts["COMPILE_ERROR"] + counts["SYNTAX_ERROR"]
        failing = sum(v for k, v in counts.items() if k not in ("PASSED", "COMPILE_ERROR",
                                                               "SYNTAX_ERROR"))  # fmt: skip
        sys.stdout.write(
            f"  exec (APPLIED {len(runs)}): passed {counts['PASSED']}  not compiling "
            f"{compile_errors}  compiling but failing {failing}  {dict(counts)}\n"
        )
    if store.exists(det):
        scores = store.read_table(det)
        detect = Counter(str(s) for s in scores["status"])
        failed = detect["FAILED"] / len(scores) if len(scores) else 0.0
        sys.stdout.write(f"  detection status {dict(detect)}  FAILED fraction {failed:.4f}\n")
        manifest = store.read_manifest(ref) if store.exists(ref) else None
        tau = (manifest.extra or {}).get("threshold") if manifest else None
        if tau is not None:
            view = primary_view(scores[scores["sample_id"].isin(applied)], adapter)
            view = view[view["status"] != "NOT_APPLICABLE"]
            hits = _detected(view, float(tau))
            tpr = float(hits.mean()) if len(hits) else float("nan")
            sys.stdout.write(f"  tpr_at_fpr_changed_only {tpr:.4f} (n={len(hits)})\n")


def _write_truncate(store: ArtifactStore, attacked: Any) -> None:
    """Prints, for T2.4, the distribution of n and of the statements removed.

    n is the number of statements of the target body: it shows how much the attack really cut. Also
    the reasons of the ``NOT_APPLICABLE`` samples.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        attacked: Reference of the attacked samples of the cell.
    """
    table = store.read_table(attacked)
    details = [json.loads(d) if isinstance(d, str) and d else {} for d in table["attack_detail"]]
    ns = sorted(int(d["n"]) for d in details if "n" in d)
    reasons = Counter(str(d["reason"]) for d in details if "reason" in d)
    targets = Counter(str(d["target"]) for d in details if "target" in d)
    if ns:
        q = [ns[min(len(ns) - 1, int(f * len(ns)))] for f in (0.0, 0.25, 0.5, 0.75)] + [ns[-1]]
        removed = [int(d.get("removed", 0)) for d in details if "n" in d]
        sys.stdout.write(
            f"  T2.4 n min/p25/median/p75/max {q}  n=1 {sum(x == 1 for x in ns) / len(ns):.4f}"
            f"  removed mean {sum(removed) / len(removed):.3f}  targets {dict(targets)}\n"
        )
    if reasons:
        sys.stdout.write(f"  T2.4 NOT_APPLICABLE reasons {dict(reasons)}\n")


def _write_refactor(store: ArtifactStore, attacked: Any, level: str = LEVEL) -> None:
    """Prints, for T2.1, the rule types actually applied (decisions of the user of 26 October 2026).

    The mean is over all the samples the attack applies to, ``UNCHANGED`` included. For ACW also the
    share of the applied types equivalent to an embedding rule of the frozen configuration (an
    attack partly targeted, to be declared in the thesis).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        attacked: Reference of the attacked samples of the cell.
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
    """
    table = store.read_table(attacked)
    table = table[table["attack_status"] != "NOT_APPLICABLE"]
    details = [json.loads(d) if isinstance(d, str) and d else {} for d in table["attack_detail"]]
    if not details:
        return
    n_types = [int(d.get("n_types", 0)) for d in details]
    applicable = [int(d.get("n_types_applicable", 0)) for d in details]
    rejected = Counter(t for d in details for t in d.get("rejected", []))
    applied = Counter(t for d in details for t in d.get("applied", []))
    sys.stdout.write(
        f"  T2.1 n_types mean {sum(n_types) / len(n_types):.3f}"
        f"  n_types_applicable mean {sum(applicable) / len(applicable):.3f}"
        f"  rejected {dict(rejected)}\n  T2.1 applied types {dict(sorted(applied.items()))}\n"
    )
    first = table.iloc[0]
    if first["method"] != "acw":
        return
    det = detection_ref(
        "acw", str(first["model_id"]), str(first["config_hash"]), "positives", level,
        str(first["language"]), SPLIT,
    )  # fmt: skip
    if not store.exists(det):
        sys.stdout.write("  ACW overlap: no detection of the positives\n")
        return
    extra: dict[str, Any] = next(
        (json.loads(e) for e in store.read_table(det)["extra_json"] if "rule_unchanged" in e), {}
    )
    selected = {int(r) for r in extra.get("rule_unchanged", {})}
    overlap = total = 0
    shares = []
    for d in details:
        hits = sum(1 for rules in d.get("acw_equivalent", {}).values() if selected & set(rules))
        if d.get("n_types"):
            shares.append(hits / int(d["n_types"]))
            overlap += hits
            total += int(d["n_types"])
    sys.stdout.write(
        f"  ACW overlap (regole di inserimento congelate: {sorted(selected)}): tipi applicati "
        f"equivalenti {overlap}/{total} ({overlap / total if total else 0:.1%}), media per "
        f"campione {sum(shares) / len(shares) if shares else 0:.1%}; attacco in parte mirato\n"
    )


def _write_control(
    store: ArtifactStore, control: list[tuple[str, Any, Any]], target_fpr: float
) -> None:
    """Prints the negative control (D34): false positives on the rewritten baseline and AUROC.

    The AUROC is between rewritten marked and rewritten baseline samples. Rule of the user (26
    October 2026): if the FPR on the rewritten baseline stays close to the nominal FPR, the TPR
    after the attack is true robustness; if it gets close to the TPR, it is an artifact of the
    attacker's style. "Close" = closer to one than to the other; the rule does not apply if the TPR
    after the attack does not exceed the nominal FPR (lower bound of the CI).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        control: Per cell: name and references of the attacked metrics and of the control metrics.
        target_fpr: Nominal FPR of the thresholds.
    """
    sys.stdout.write(f"\n##### controllo negativo (D34), FPR nominale {target_fpr}\n")
    for name, ref, cref in control:
        attacked, values = _metric_rows(store, ref), _metric_rows(store, cref)
        sys.stdout.write(f"\n##### {name}\n")
        if not values:
            sys.stdout.write("  (metriche del controllo mancanti)\n")
            continue
        parts = [
            _fmt(k, values[k]) for k in
            ("tpr_at_fpr", "fpr_llm_rewritten", "fpr_llm_original", "auroc_rewritten")
            if k in values
        ]  # fmt: skip
        if "auroc" in attacked:
            parts.insert(3, _fmt("auroc_vs_human", attacked["auroc"]))
        sys.stdout.write("  " + "  ".join(parts) + "\n")
        tpr, fpr = values["tpr_at_fpr"], values["fpr_llm_rewritten"]
        if tpr[1] is None or tpr[1] <= target_fpr:
            verdict = "non applicabile: il TPR dopo l'attacco non supera l'FPR nominale"
        elif abs(fpr[0] - target_fpr) <= abs(fpr[0] - tpr[0]):
            verdict = "robustezza vera (FPR sulla baseline riscritta vicino al nominale)"
        else:
            verdict = "artefatto dello stile dell'attaccante (FPR vicino al TPR)"
        sys.stdout.write(f"  REGOLA: {verdict}\n")


def _metric_rows(store: ArtifactStore, ref: Any) -> dict[str, tuple[float, Any, Any]]:
    """Returns value and CI of every metric of an artifact (empty if it is missing).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        ref: Reference of the metrics table.
    """
    if not store.exists(ref):
        return {}
    t = store.read_table(ref)

    def ci(x: Any) -> float | None:
        """Returns a CI bound as a float, or ``None`` if it is missing."""
        return None if x is None or pd.isna(x) else float(x)

    return {
        n: (float(v), ci(lo), ci(hi))
        for n, v, lo, hi in zip(t["name"], t["value"], t["ci_low"], t["ci_high"], strict=True)
    }


def _fmt(name: str, value: tuple[float, Any, Any]) -> str:
    """Formats a metric as ``name value [low, high]``, without the CI if it is missing.

    Args:
        name: Name of the metric in the metrics table.
        value: Value and CI bounds.
    """
    v, lo, hi = value
    ci = f" [{lo:.4f}, {hi:.4f}]" if lo is not None and hi is not None else ""
    return f"{name} {v:.4f}{ci}"


def _unchanged_fraction(extra: dict[str, Any]) -> float | None:
    """Returns the ``UNCHANGED`` samples over those the attack applies to.

    The ``NOT_APPLICABLE`` samples are excluded; the ``UNCHANGED`` ones stay in the metrics
    (invariant I1).

    Args:
        extra: ``extra`` of the manifest of the attack, with ``status_counts``.
    """
    counts = extra.get("status_counts") or {}
    applicable = sum(n for s, n in counts.items() if s != "NOT_APPLICABLE")
    return counts.get("UNCHANGED", 0) / applicable if applicable else None


if __name__ == "__main__":
    raise SystemExit(main())
