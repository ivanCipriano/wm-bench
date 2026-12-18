"""Capacity per band of sites and of problem length (``PIPELINE_metodo.md`` §5.6).

``PIPELINE_metodo.md`` is the specification of the MultiMark library (``third_party/multimark``);
§ numbers without a document refer to it.

Functions shared by ``scripts/report_capacity.py`` (checks on dev, from the command line) and by
the report (``bench.report``, option ``capacity``: capacity-length curve of MCGMark on test).
Before 28 November 2026 they were in the script; the behaviour is the same.

For one cell (without attack, or with an attack already detected) :func:`cell_table` joins, per
sample, the detection, ``n_sites`` of the watermarked sample (for attacked samples the one of the
parent; for MCGMark the watermarked positions), the outcome of the execution and
``loc_to_generate`` of the problem. :func:`band_rows` groups the samples by band of one column
and computes per band ``n``, ``tpr_at_fpr`` (threshold of the cell), ``message_accuracy`` (all
bits right; a detection that is not ``OK`` counts 0 bits, as in the ``metrics`` stage),
``bit_accuracy`` and ``pass_at_1``: proportions with the Wilson interval, ``bit_accuracy`` with
the per-problem bootstrap of the ``metrics`` stage. Samples with value 0, missing or outside the
bands go to a separate row (``<column>=0/none``).

Attributes:
    Band: A closed band ``(low, high)``; ``high`` is ``None`` for an open band.
    SITE_BANDS: Site bands of the post-hoc methods (checks on dev): the bounds of the table of
        §3.10.3 and the lower bound 32 of the D32 band of the MCSS paper (files with 32-39 bits).
    MCGMARK_SITE_BANDS: MCGMark bands, in rounds of 24 positions (12 of information and 12 of
        correction). Below 24 positions there is no complete round and the message cannot be read
        (decision of the user of 28 November 2026).
    LOC_BANDS: Bands of ``loc_to_generate`` of the inventory.
    N_RESAMPLES: Bootstrap resamples of the ``bit_accuracy`` interval.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pandas as pd

from bench.metrics.calibration import detected
from bench.metrics.stats import ratio_interval, wilson

Band = tuple[int, int | None]

SITE_BANDS: tuple[Band, ...] = ((1, 7), (8, 12), (13, 19), (20, 31), (32, 55), (56, None))
MCGMARK_SITE_BANDS: tuple[Band, ...] = ((1, 23), (24, 47), (48, 95), (96, None))
LOC_BANDS: tuple[Band, ...] = ((1, 5), (6, 10), (11, 20), (21, 40), (41, None))
N_RESAMPLES = 1000


def band_label(band: Band) -> str:
    """Returns the label of a band: ``"low-high"``, or ``"low+"`` for an open band."""
    low, high = band
    return f"{low}+" if high is None else f"{low}-{high}"


def band_of(value: Any, bands: Sequence[Band]) -> str | None:
    """Returns the label of the band that contains a value.

    Args:
        value: Value to place; ``None`` and NaN have no band.
        bands: Bands to search, in order.

    Returns:
        The label of the first band that contains ``int(value)``, or ``None`` for a missing value
        or a value outside all the bands (such as 0).
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    v = int(value)
    for low, high in bands:
        if v >= low and (high is None or v <= high):
            return band_label((low, high))
    return None


def band_rows(
    table: pd.DataFrame,
    column: str,
    bands: Sequence[Band],
    message_bits: int,
    tau: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Computes the rows of the capacity table per band of a column (see the module docstring).

    Args:
        table: Samples of the cell, as returned by :func:`cell_table`.
        column: Column whose bands group the samples (for example ``n_sites``).
        bands: Bands of ``column`` that give the rows, in order.
        message_bits: Length of the message of the method; ``message_accuracy`` needs all of
            them right and ``bit_accuracy`` divides ``bits_correct`` by it.
        tau: Detection threshold of the cell.
        seed: Seed of the bootstrap of ``bit_accuracy``.

    Returns:
        One row per band, in the order of ``bands``, then the row of the samples outside the
        bands; each row has ``band``, ``n`` and the four measures with their intervals.
    """
    t = table.copy()
    t["band"] = [band_of(v, bands) for v in t[column]]
    t["hit"] = [
        detected(None if pd.isna(s) else float(s), str(st), None if pd.isna(e) else str(e), tau)
        for s, st, e in zip(t["score"], t["status"], t["embed_status"], strict=True)
    ]
    bits = pd.to_numeric(t["bits_correct"], errors="coerce").fillna(0).where(t["status"] == "OK", 0)
    t["full"] = bits == message_bits
    t["bit_frac"] = bits / message_bits
    t["passed"] = t["exec_status"] == "PASSED"
    rows: list[dict[str, Any]] = []
    labels: list[str | None] = [band_label(b) for b in bands] + [None]
    for label in labels:
        sel = t[t["band"].isna()] if label is None else t[t["band"] == label]
        n = len(sel)
        row: dict[str, Any] = {"band": label or f"{column}=0/none", "n": n}
        for name, col in (("tpr_at_fpr", "hit"), ("message_accuracy", "full"),
                          ("pass_at_1", "passed")):  # fmt: skip
            k = int(sel[col].sum())
            low, high = wilson(k, n)
            row.update({name: k / n if n else math.nan, f"{name}_low": low, f"{name}_high": high})
        row["bit_accuracy"] = float(sel["bit_frac"].mean()) if n else math.nan
        low, high = ratio_interval(sel, "bit_frac", seed, N_RESAMPLES) if n else (math.nan,) * 2
        row.update(bit_accuracy_low=low, bit_accuracy_high=high)
        rows.append(row)
    return rows


def cell_table(store: Any, info: dict[str, Any]) -> pd.DataFrame:
    """Returns the detections of a cell with ``n_sites``, execution outcome and ``loc_to_generate``.

    Detections with status ``NOT_APPLICABLE`` are dropped.

    Args:
        store: Artifact store to read from.
        info: Cell description with ``method``, ``model_id``, ``config_hash``, ``level``,
            ``language``, ``split`` and, for a cell with an attack, ``attack_id`` and
            ``attack_params_hash``.

    Returns:
        The detection table with the columns ``n_sites``, ``exec_status`` and
        ``loc_to_generate`` added.
    """
    from bench.pipeline.stage import Cell
    from bench.pipeline.stages.attack import attacked_ref, attacked_subject
    from bench.pipeline.stages.detect import detection_ref
    from bench.pipeline.stages.execute import execution_ref
    from bench.pipeline.stages.generate_baseline import problems_ref
    from bench.pipeline.stages.watermark import watermarked_ref

    method, model, h = info["method"], info["model_id"], info["config_hash"]
    level, lang, split = info["level"], info["language"], info["split"]
    attack, params = info.get("attack_id"), str(info.get("attack_params_hash"))
    subject = attacked_subject(str(attack), params) if attack else "positives"
    det = store.read_table(detection_ref(method, model, h, subject, level, lang, split))
    det = det[det["status"] != "NOT_APPLICABLE"]
    marked = store.read_table(watermarked_ref(method, model, h, level, lang, split))
    sites = dict(zip(marked["sample_id"], marked["n_sites"], strict=True))
    if attack:
        children = store.read_table(
            attacked_ref(str(attack), params, method, model, h, level, lang, split)
        )
        parent = dict(zip(children["sample_id"], children["parent_id"], strict=True))
        det = det.assign(n_sites=[sites.get(parent.get(s)) for s in det["sample_id"]])
    else:
        det = det.assign(n_sites=[sites.get(s) for s in det["sample_id"]])
    source = "attacked" if attack else "llm_watermarked"
    cell = Cell(source=source, method=method, model_id=model, level=level, language=lang,
                split=split, attack_id=attack, attack_params_hash=params)  # fmt: skip
    exe = store.read_table(execution_ref(cell, h))
    status = dict(zip(exe["sample_id"], exe["status"], strict=True))
    problems = store.read_table(problems_ref(level, lang))
    loc = dict(zip(problems["problem_key"], problems["loc_to_generate"], strict=True))
    out: pd.DataFrame = det.assign(
        exec_status=[status.get(s) for s in det["sample_id"]],
        loc_to_generate=[loc.get(p) for p in det["problem_key"]],
    )
    return out
