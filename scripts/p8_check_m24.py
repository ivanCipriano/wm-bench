"""24-bit check of P8 (ADR-020, phase 1): ``multimark_m24`` with names = ``multimark`` (P6).

P6 and P8 are phases of ``PIPELINE_metodo.md``, the specification of the MultiMark library. At 24
bits, B and D with names have the native hyperparameters of P6 and the same submodule commit, so the
same ``config_hash`` (``e52b040770df``, ``3fed1f1c1e24``) under another method name; the only
difference is the library, the copy ``build/patched/multimark_p8`` (3ffc8ff) instead of the P6 one.
The check tells whether the new library, with ``parity_bits`` omitted (4t = 8), redoes P6 exactly.

For every configuration, model and level (default: L1 test, Python) it reads the cells of the two
methods and compares:

- marked samples (``watermarked/<method>/<model>/<hash>/…``), paired by ``parent_id`` (``sample_id``
  contains the method): code byte by byte, ``embed_status``, ``expected_message``;
- detection of the positives, paired by ``parent_id``, and of ``neg_human``, paired by
  ``sample_id``: ``status``, ``score``, ``native_decision``, ``decoded_message``, ``bits_correct``,
  ``embed_status`` and the whole ``extra`` (``n_sites``, ``agreement``, ``score_nreg*``, sites, …);
- decisions with the P6 threshold (``calibration/multimark/…`` L1+L2), with the rule of the metrics
  (:func:`bench.metrics.calibration.detected`).

It prints one line per cell with the counts and ``IDENTICAL`` only if everything matches (samples
present in one cell only included), plus the first differing field. It exits with 1 if something
differs or is missing: in that case P8 stops (plan, phase 1).

It runs in **bench-core**, reading the artifacts only::

    python scripts/p8_check_m24.py [--levels L1] [--split test] [--report FILE] [override ...]

``--report`` must not exist (logs are never overwritten).

Attributes:
    P6: Method of P6 (``multimark``).
    P8: P8 method at 24 bits (``multimark_m24``).
    SAMPLE_FIELDS: Fields compared on the marked samples.
    DETECT_FIELDS: Fields compared on the detections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import socket
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

P6, P8 = "multimark", "multimark_m24"
SAMPLE_FIELDS = ("code", "embed_status", "expected_message")
DETECT_FIELDS = ("status", "score", "native_decision", "decoded_message", "bits_correct",
                 "embed_status", "extra")  # fmt: skip


def _norm(value: Any) -> Any:
    """Returns a comparable value: pandas NaN/NA → ``None``, numpy scalars → Python values.

    Args:
        value: Value of a table cell.
    """
    if value is None:
        return None
    try:
        if isinstance(value, float) and math.isnan(value):
            return None
    except TypeError:
        pass
    if type(value).__name__ in ("NAType", "NaTType"):
        return None
    if hasattr(value, "item"):  # numpy scalars
        return value.item()
    return value


def _rows(table: Any, key: str) -> dict[str, dict[str, Any]]:
    """Returns the normalized rows of a table by ``key``, with ``extra_json`` decoded as ``extra``.

    Args:
        table: Table of marked samples or detections.
        key: Column used as the key (``parent_id`` or ``sample_id``).
    """
    out: dict[str, dict[str, Any]] = {}
    for r in table.to_dict(orient="records"):
        row = {k: _norm(v) for k, v in r.items()}
        if "extra_json" in row:
            row["extra"] = json.loads(row.pop("extra_json") or "{}")
        out[str(row[key])] = row
    return out


def _digest(values: Sequence[str]) -> str:
    """Returns the sha256 of the values, each followed by a NUL byte.

    Args:
        values: Codes in key order.
    """
    h = hashlib.sha256()
    for v in values:
        h.update(v.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def compare(p6: Any, p8: Any, key: str, fields: Sequence[str]) -> dict[str, Any]:
    """Compares two tables paired by ``key``: counts, equal fields, first difference.

    Args:
        p6: Table of the P6 cell.
        p8: Table of the P8 cell.
        key: Column that pairs the rows.
        fields: Fields compared between the two cells.
    """
    a, b = _rows(p6, key), _rows(p8, key)
    common = sorted(set(a) & set(b))
    out: dict[str, Any] = {
        "n_p6": len(a),
        "n_p8": len(b),
        "common": len(common),
        "only_p6": len(set(a) - set(b)),
        "only_p8": len(set(b) - set(a)),
    }
    first: tuple[str, str] | None = None
    for f in fields:
        same = 0
        for k in common:
            if a[k].get(f) == b[k].get(f):
                same += 1
            elif first is None:
                first = (k, f)
        out[f"same_{f}"] = same
    out["first_diff"] = first
    if "code" in fields:
        out["sha_p6"] = _digest([str(a[k]["code"]) for k in sorted(a)])
        out["sha_p8"] = _digest([str(b[k]["code"]) for k in sorted(b)])
    out["identical"] = (
        out["only_p6"] == out["only_p8"] == 0
        and len(common) > 0
        and all(out[f"same_{f}"] == len(common) for f in fields)
        and out.get("sha_p6") == out.get("sha_p8")
    )
    return out


def decisions(table: Any, threshold: float) -> list[bool]:
    """Returns the decisions with the rule of the metrics, in ``parent_id``/``sample_id`` order.

    Args:
        table: Detection table of positives or ``neg_human``.
        threshold: P6 threshold of the configuration and model.
    """
    from bench.metrics.calibration import detected

    rows = _rows(table, "sample_id")
    out = []
    for k in sorted(rows, key=lambda s: str(rows[s].get("parent_id") or s)):
        r = rows[k]
        score = r.get("score")
        out.append(detected(None if score is None else float(score), str(r["status"]),
                            r.get("embed_status"), threshold))  # fmt: skip
    return out


def _line(name: str, c: dict[str, Any], fields: Sequence[str]) -> list[str]:
    """Returns the printed lines of a comparison.

    Args:
        name: Name of the compared table (``watermarked``, ``positives``, ``neg_human``).
        c: Result of :func:`compare`.
        fields: Fields compared between the two cells.
    """
    verdict = "IDENTICAL" if c["identical"] else "DIFFERENT"
    same = ", ".join(f"{f} {c[f'same_{f}']}" for f in fields)
    lines = [
        f"    {name}: {verdict}; rows {c['n_p6']} (P6) / {c['n_p8']} (P8), paired "
        f"{c['common']}, only P6 {c['only_p6']}, only P8 {c['only_p8']}; same: {same}"
    ]
    if "sha_p6" in c:
        lines.append(f"      sha256 of the code: P6 {c['sha_p6']}")
        lines.append(f"                          P8 {c['sha_p8']}")
    if c["first_diff"] is not None:
        lines.append(f"      first difference: {c['first_diff'][0]} field {c['first_diff'][1]}")
    return lines


def cell(store: Any, label: str, h: str, model: str, level: str, lang: str, split: str
         ) -> tuple[list[str], bool]:  # fmt: skip
    """Returns lines and outcome of a cell (configuration, model, level).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        label: Label of the configuration (``B`` or ``D``).
        h: ``config_hash`` shared by the two methods.
        model: Generator model of the cell (``model_id``).
        level: Data level of the cell (``L1``, ``L2`` or ``L3``).
        lang: Language of the cell.
        split: Data split of the cell (``dev`` or ``test``).
    """
    from bench.domain.models import ThresholdSet
    from bench.hpo.freeze import FINAL_LEVELS
    from bench.pipeline.stages.calibrate import threshold_ref
    from bench.pipeline.stages.detect import detection_ref
    from bench.pipeline.stages.watermark import watermarked_ref

    refs = {
        "watermarked": [watermarked_ref(m, model, h, level, lang, split) for m in (P6, P8)],
        "positives": [
            detection_ref(m, model, h, "positives", level, lang, split) for m in (P6, P8)
        ],
        "neg_human": [
            detection_ref(m, model, h, "neg_human", level, lang, split) for m in (P6, P8)
        ],
    }
    thr = threshold_ref(P6, model, lang, h, FINAL_LEVELS)
    lines = [f"  {label} {h} {model} {level} {split}"]
    missing = [str(r.path) for pair in refs.values() for r in pair if not store.exists(r)]
    if not store.exists(thr):
        missing.append(str(thr.path))
    if missing:
        return [*lines, *(f"    MISSING {m}" for m in missing)], False
    ok = True
    keys = {"watermarked": ("parent_id", SAMPLE_FIELDS), "positives": ("parent_id", DETECT_FIELDS),
            "neg_human": ("sample_id", DETECT_FIELDS)}  # fmt: skip
    tables: dict[str, list[Any]] = {}
    for name, (key, fields) in keys.items():
        tables[name] = [store.read_table(r) for r in refs[name]]
        c = compare(*tables[name], key=key, fields=fields)
        lines += _line(name, c, fields)
        ok = ok and bool(c["identical"])
    tau = store.read_model(thr, ThresholdSet).threshold
    for name in ("positives", "neg_human"):
        d6, d8 = (decisions(t, tau) for t in tables[name])
        same = d6 == d8
        lines.append(f"    decisions {name} with the P6 threshold {tau:.6f}: detected "
                     f"{sum(d6)}/{len(d6)} (P6), {sum(d8)}/{len(d8)} (P8) -> "
                     f"{'IDENTICAL' if same else 'DIFFERENT'}")  # fmt: skip
        ok = ok and same
    return lines, ok


def run(store: Any, models: Sequence[str], levels: Sequence[str], lang: str, split: str,
        hashes: dict[str, str]) -> tuple[list[str], bool]:  # fmt: skip
    """Returns the lines of all the cells and whether they are all identical.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        models: Generator models to check (``model_id``).
        levels: Data levels to check (default ``L1``).
        lang: Language of the cells.
        split: Data split of the cells (default ``test``).
        hashes: ``config_hash`` of every label.
    """
    lines: list[str] = []
    ok = True
    for label, h in hashes.items():
        for model in models:
            for level in levels:
                body, same = cell(store, label, h, model, level, lang, split)
                lines += body
                ok = ok and same
    lines.append("")
    lines.append(
        "## result: "
        + (
            "multimark_m24 IDENTICAL to multimark (P6): P8 can go on"
            if ok
            else "NOT identical or missing: stop P8 (phase 1)"
        )
    )
    return lines, ok


def main(argv: Sequence[str] | None = None) -> int:
    """Prints or writes the check; returns 0 if everything is identical, else 1.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--models", nargs="+", help="default: models of the configuration")
    p.add_argument("--levels", nargs="+", default=["L1"])
    p.add_argument("--language", default="python")
    p.add_argument("--split", default="test")
    p.add_argument("--report", type=Path, help="output file (default stdout; must not exist)")
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)
    if args.report is not None and args.report.exists():
        print(f"[ERROR] {args.report} already exists (logs are never overwritten)", file=sys.stderr)
        return 1
    from bench.config.builder import load_experiment
    from bench.methods.adapters.multimark_p8 import P8_CHECK_LABELS, P8_CONFIGS
    from bench.pipeline.stages.watermark import make_adapter
    from bench.store.artifact_store import ArtifactStore

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    cfg = load_experiment([*paths, "stage=detect", *args.overrides])
    store = ArtifactStore(Path(cfg.paths.artifacts))
    a6, a8 = make_adapter(cfg, P6), make_adapter(cfg, P8)
    hashes: dict[str, str] = {}
    for label in P8_CHECK_LABELS:
        h6, h8 = a6.config_hash(P8_CONFIGS[label]), a8.config_hash(P8_CONFIGS[label])
        if h6 != h8:
            print(f"[ERROR] {label}: config_hash {h6} (P6) != {h8} (P8)", file=sys.stderr)
            return 1
        hashes[label] = h6
    models = args.models or list(cfg.models)
    body, ok = run(store, models, args.levels, args.language, args.split, hashes)
    lines = [
        "# P8 check at 24 bits (scripts/p8_check_m24.py), "
        f"{datetime.now().astimezone().isoformat(timespec='seconds')}, {socket.gethostname()}",
        f"# {P8} vs {P6}; configurations {hashes}; models {' '.join(models)}; levels "
        f"{' '.join(args.levels)}; split {args.split}; language {args.language}",
        f"# library: {a8.source().root} vs {a6.source().root}",
        "",
        *body,
    ]
    text = "\n".join(lines) + "\n"
    if args.report is None:
        sys.stdout.write(text)
    else:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as fh:
            fh.write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
