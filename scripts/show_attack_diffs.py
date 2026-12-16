"""Shows the diffs between marked and attacked code of a frozen method on L1 test, classified.

Usage (with bench-core, on the login node, no job):
    python scripts/show_attack_diffs.py METHOD ATTACK --params variant=conservative \\
        --language cpp [--n 5] [--regressions]

For each model it counts the ``APPLIED`` samples by kind of change (decided on 26 October 2026,
before the behaviour of STONE in C++ under T2.2(a) was added to deviation D33 of
``docs/deviations.md``):

- ``preamble_only``: only surrounding lines change (``#include``, ``using``, ``import``,
  ``package``), empty lines or comments;
- ``preamble_signature``: as above plus the header of the function of the problem;
- ``cosmetic_body``: in the body only spaces or the ``std::`` qualifier change (the removed and
  added lines are the same after normalization);
- ``body``: other changes to the body.

Then it prints ``--n`` complete diffs, chosen in the order of ``derive_seed(global_seed,
"attack-diffs", sample_id)`` among all the ``APPLIED`` samples (not picked by hand).

With ``--regressions`` it counts and shows only the ``APPLIED`` samples whose execution outcome
changes with respect to the marked code (for example ``PASSED`` → ``COMPILE_ERROR``), with the
detail of the attack (kinds applied) and the tail of stderr: this is for T2.1, which must
preserve the semantics.

**T2.3** (translation): a line-by-line comparison is useless (every line changes, everything
would be ``body``). The categories are the states of ``bench.attacks.translation_status``,
**recomputed from the code** marked and attacked (they also hold for the cells produced before
the translation contract): ``interface_ok``, ``entry_wrapped`` (function closed in a class),
``entry_renamed``, ``entry_missing``, ``syntax_error``, ``stray_toplevel`` and the others.

Attributes:
    LEVEL: Level of the samples (L1).
    SPLIT: Split of the samples (test).
    PREAMBLE: Prefixes of the surrounding lines.
    COMMENT: Prefixes of the comment lines.
    CATEGORIES: Kinds of change, in the order they are printed (attacks other than T2.3).
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from collections import Counter
from dataclasses import replace
from typing import Any

from bench.attacks.base import grid_attacks
from bench.attacks.translation_status import STATES, translation_status
from bench.config.builder import load_experiment
from bench.domain.enums import Language
from bench.domain.ids import derive_seed
from bench.hpo.freeze import load_freeze
from bench.pipeline.stage import Cell
from bench.pipeline.stages.attack import attacked_ref
from bench.pipeline.stages.execute import execution_ref
from bench.pipeline.stages.generate_baseline import problems_ref
from bench.pipeline.stages.watermark import watermarked_ref
from bench.store.artifact_store import ArtifactStore

LEVEL, SPLIT = "L1", "test"
PREAMBLE = ("#include", "using ", "import ", "package ", "#pragma")
COMMENT = ("//", "/*", "*", "#")
CATEGORIES = ("preamble_only", "preamble_signature", "cosmetic_body", "body")


def _kind(line: str, entry: str) -> str:
    """Returns the kind of a changed line: preamble, comment (also empty), signature or body.

    Args:
        line: Changed line, without the diff marker.
        entry: Name of the entry function of the problem.

    Returns:
        ``"preamble"``, ``"comment"``, ``"signature"`` or ``"body"``.
    """
    text = line.strip()
    if text.startswith(PREAMBLE):
        return "preamble"
    if not text or text.startswith(COMMENT):
        return "comment"
    if re.search(rf"\b{re.escape(entry)}\s*\(", text) and text.rstrip().endswith(("{", ")")):
        return "signature"
    return "body"


def _norm(line: str) -> str:
    """Returns a body line without whitespace and without ``std::``."""
    return re.sub(r"\s+", "", line.replace("std::", ""))


def classify(original: str, attacked: str, entry: str) -> str:
    """Returns the category of the change of a sample (see the module docstring).

    Args:
        original: Marked code.
        attacked: Attacked code.
        entry: Name of the entry function of the problem.

    Returns:
        One of ``CATEGORIES``.
    """
    removed: list[str] = []
    added: list[str] = []
    kinds: set[str] = set()
    for line in difflib.ndiff(original.splitlines(), attacked.splitlines()):
        if line[:2] not in ("- ", "+ "):
            continue
        kind = _kind(line[2:], entry)
        kinds.add(kind)
        if kind == "body":
            (removed if line[0] == "-" else added).append(_norm(line[2:]))
    if "body" not in kinds:
        return "preamble_signature" if "signature" in kinds else "preamble_only"
    if Counter(removed) == Counter(added):
        return "cosmetic_body"
    return "body"


def classify_translation(original: str, row: dict[str, Any], entry: str, language: str) -> str:
    """Returns the translation state of a T2.3 sample, recomputed from the code.

    The attacked code is the one after rule D4 (extraction of the code from the answer, SPEC
    §10.6): the prepended prompt, if any, stays and the state sees it.

    Args:
        original: Marked code.
        row: Row of the attacked table (``code`` and ``attack_detail``).
        entry: Name of the entry function of the problem, or an empty string.
        language: Language of the cell.

    Returns:
        One of the states of ``bench.attacks.translation_status``.
    """
    raw = row.get("attack_detail")
    detail = json.loads(raw) if isinstance(raw, str) and raw else (raw or {})
    pivot = detail.get("pivot")
    status = translation_status(
        original, Language(language), str(row["code"]), Language(language),
        truncated=bool(detail.get("forward_truncated") or detail.get("truncated")),
        intermediate=detail.get("intermediate"),
        pivot=Language(pivot) if pivot else None,
        entry_point=entry or None,
    )  # fmt: skip
    return status.state


def main() -> int:  # noqa: PLR0915 - linear script: one report block per model of the cell
    """Prints the counts by category of each model of the cell and ``--n`` diffs.

    The attacked artifacts are found with the ``params_hash`` of the current catalog version.

    Returns:
        0 on success, 1 if the method is not frozen or the parameter filter does not select
        exactly one grid point.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("method")
    parser.add_argument("attack")
    parser.add_argument("--params", default="", help="filtro sui parametri: chiave=valore[,...]")
    parser.add_argument("--language", required=True)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument(
        "--regressions", action="store_true", help="solo i campioni con esito d'esecuzione cambiato"
    )
    args = parser.parse_args()
    wanted = dict(kv.split("=", 1) for kv in args.params.split(",") if kv)
    cfg = load_experiment(["paths=cluster", "stage=attack"])
    store = ArtifactStore(cfg.paths.artifacts)
    record = load_freeze(store, args.method)
    if record is None:
        sys.stdout.write(f"##### {args.method}: NOT FROZEN\n")
        return 1
    attacks = {
        h: a
        for h, a in grid_attacks(args.attack).items()
        if all(str(a.params.get(k)) == v for k, v in wanted.items())
    }
    if len(attacks) != 1:
        sys.stdout.write(f"##### the filter {wanted} selects {len(attacks)} grid points\n")
        return 1
    (attack,) = attacks.values()
    problems = store.read_table(problems_ref(LEVEL, args.language))
    entries = dict(zip(problems["problem_key"], problems["entry_point"], strict=True))
    sys.stdout.write(
        f"##### {args.method} {args.attack} {attack.params} {args.language} {LEVEL} {SPLIT}\n"
    )
    applied: list[dict[str, Any]] = []
    for cell in record.cells:
        if cell.language != args.language or cell.not_applicable or cell.config_hash is None:
            continue
        params_hash = attack.params_hash(cell.language)
        ref = attacked_ref(
            args.attack, params_hash, args.method, cell.model_id, cell.config_hash, LEVEL,
            args.language, SPLIT,
        )  # fmt: skip
        table = store.read_table(ref)
        records = table[table["attack_status"] == "APPLIED"].to_dict(orient="records")
        rows = [{str(k): v for k, v in r.items()} for r in records]
        parents = store.read_table(
            watermarked_ref(
                args.method, cell.model_id, cell.config_hash, LEVEL, args.language, SPLIT
            )
        )
        marked = dict(zip(parents["sample_id"], parents["code"], strict=True))
        if args.regressions:
            rows = _regressions(store, args.method, args.attack, params_hash, cell, rows)
        counts: Counter[str] = Counter()
        for row in rows:
            original = marked[row["parent_id"]]
            entry = str(entries.get(row["problem_key"]) or "")
            category = (
                classify_translation(original, row, entry, args.language)
                if args.attack == "T2.3"
                else classify(original, row["code"], entry)
            )
            counts[category] += 1
            applied.append(
                {**{str(k): v for k, v in row.items()}, "original": original, "category": category}
            )
        n = len(table)
        sys.stdout.write(
            f"\n=== {cell.model_id}: {n} campioni, "
            f"{'APPLIED con esito cambiato' if args.regressions else 'APPLIED'} {len(rows)}\n"
        )
        for category in STATES if args.attack == "T2.3" else CATEGORIES:
            k = counts[category]
            share = k / len(rows) if rows else 0.0
            sys.stdout.write(f"  {category:<20} {k:>5}  ({share:.1%} degli APPLIED)\n")
    applied.sort(key=lambda r: derive_seed(cfg.global_seed, "attack-diffs", r["sample_id"]))
    for shown in applied[: args.n]:
        sys.stdout.write(
            f"\n----- {shown['model_id']} {shown['problem_key']} #{shown['sample_index']} "
            f"({shown['category']})\n"
        )
        if args.regressions:
            _write_regression(shown)
        diff = difflib.unified_diff(
            shown["original"].splitlines(), shown["code"].splitlines(), "marcato", "attaccato",
            lineterm="",
        )  # fmt: skip
        sys.stdout.write("\n".join(diff) + "\n")
    return 0


def _write_regression(shown: dict[str, Any]) -> None:
    """Prints the change of execution outcome, the attack detail and the tail of stderr."""
    sys.stdout.write(
        f"exec {shown['exec_marked']} -> {shown['exec_attacked']}\n"
        f"attack_detail {shown['attack_detail']}\n"
        f"stderr_tail {shown['stderr_tail']}\n"
    )


def _regressions(
    store: ArtifactStore,
    method: str,
    attack_id: str,
    params_hash: str,
    cell: Any,
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Returns the ``APPLIED`` samples whose execution outcome differs from the marked parent.

    Args:
        store: Artifact store.
        method: Watermarking method.
        attack_id: Attack.
        params_hash: Hash of the attack parameters.
        cell: Frozen cell (model, language, ``config_hash``).
        rows: ``APPLIED`` rows of the attacked table.

    Returns:
        The rows that changed, with ``exec_marked``, ``exec_attacked``, the parsed
        ``attack_detail`` and ``stderr_tail``.
    """
    base = Cell(
        method=method, model_id=cell.model_id, level=LEVEL, language=cell.language, split=SPLIT,
        attack_id=attack_id, attack_params_hash=params_hash,
    )  # fmt: skip
    attacked = store.read_table(execution_ref(replace(base, source="attacked"), cell.config_hash))
    marked = store.read_table(
        execution_ref(replace(base, source="llm_watermarked"), cell.config_hash)
    )
    before = dict(zip(marked["sample_id"], marked["status"], strict=True))
    after = attacked.set_index("sample_id")
    out = []
    for row in rows:
        old, new = str(before.get(row["parent_id"])), str(after.at[row["sample_id"], "status"])
        if old != new:
            detail = row.get("attack_detail")
            out.append(
                {
                    **row,
                    "exec_marked": old,
                    "exec_attacked": new,
                    "attack_detail": json.loads(detail) if isinstance(detail, str) else detail,
                    "stderr_tail": after.at[row["sample_id"], "stderr_tail"],
                }
            )
    return out


if __name__ == "__main__":
    raise SystemExit(main())
