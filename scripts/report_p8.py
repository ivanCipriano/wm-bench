"""P8, fase 5: report sulla lunghezza del messaggio dei post-hoc (ADR-020 §9, ``P8_report.txt``).

Uso (bench-core, nodo di calcolo; sola lettura dello store, nessuna esecuzione di codice):
    WMB_WRITE_ROOT=<out> python scripts/report_p8.py --out <out>

``--out`` non deve esistere (lo script si ferma senza toccarlo); si crea e vi si scrivono solo
tabelle, figure e README. Lo store si legge e basta. Il log è lo stdout.

**Celle.** Le 22 configurazioni della campagna (``P8_CAMPAIGN_LABELS``: B e D con e senza nomi per
m = 4 … 20, senza nomi per m = 24) e, a m = 24 con i nomi, le celle di P6 (``multimark``,
e52b040770df e 3fed1f1c1e24: identità verificata in fase 1); due modelli, python, test, L1, L2 e
L3 (ClassEval); senza attacco e sotto gli otto punti di P6 su L1 e L2 e i tre su L3. Soglie L1+L2
congelate (P8: ``freeze/multimark_m*.json``; P6: ``freeze/multimark.json``). Se una cella manca
il report si ferma (exit 1).

**Misure** (una riga per modello e una per la media dei due modelli):

- TPR all'1% di FPR, ``message_accuracy`` e ``bit_accuracy`` ricalcolate dalle rilevazioni con la
  soglia congelata e confrontate con le metriche della pipeline (devono coincidere, altrimenti il
  report si ferma). IC: bootstrap per problema (1.000 ricampionamenti, percentile 95%); per TPR e
  ``bit_accuracy`` del singolo modello quelli della pipeline (stesso metodo); per
  ``message_accuracy`` (la pipeline usa Wilson) e per le medie ricalcolati qui, con gli stessi
  ricampionamenti dei problemi per i due modelli.
- ΔTPR = TPR del marcato pulito − TPR dell'attaccato sugli stessi campioni (ogni attaccato con il
  suo genitore, ``parent_id``), positivo = perdita, come ΔPass@1; bootstrap appaiato per problema.
  Nel log della fase 4 la colonna ``dTPR`` aveva il segno opposto (attaccata − pulita).
- Quote OK/PARTIAL/FAILED dell'inserimento (positivi puliti, Wilson), FPR sul codice umano di test
  (Clopper-Pearson, dalla pipeline; uguale con e senza attacco: i negativi non si attaccano),
  Pass@1 e ΔPass@1 (bootstrap per problema, dalla pipeline; ΔPass@1 = riferimento − marcato o
  attaccato, in punti percentuali). Nella riga della media solo il valore per queste misure.
- ``nreg_k`` (TPR con il registro di k esche) solo se 2^m ≥ 16·k, altrimenti «n/d» (ADR-020 §9).

**Siti sufficienti** (domanda del relatore). Sul codice di partenza dei positivi (baseline, i
genitori dei marcati), con ``multimark`` della copia ``build/patched/multimark_p8``
(``AstIndex``, ``build_layout``: i siti non dipendono da m, B serve solo agli indici): per
programma e per funzione (``AstIndex.functions``, ``MODULE`` escluso) il numero di siti strutturali
N e, con i nomi, le posizioni di bit N + nomi; frazione con N ≥ B = m + p. Controllo incrociato: i
siti strutturali dei record ``sites`` delle rilevazioni senza nomi coincidono con il conteggio
della libreria sui genitori (solo informazione).

**Verifiche nel log:** (a) motivi dei negativi falliti senza nomi (``no_sites`` o altro), su
sviluppo e test, e dei positivi FAILED di L1; (b) problemi di L3 che cambiano Pass@1 (fasi 3 e 4),
confrontati con ClassEval_35 (limite di 5 s di P6) e con i casi noti di P7.b; (c) celle con FPR sul
codice umano di test sopra l'1%, con Clopper-Pearson; (d) m = 24 con i nomi = P6 (hash nei record
di P6, rilevazioni di fase 1 di ``multimark_m24`` identiche a quelle di P6 su L1).
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
LIBRARY = REPO_ROOT / "build" / "patched" / "multimark_p8"
LANGUAGE, SPLIT, DEV = "python", "test", "dev"
FINAL = ("L1", "L2")
LEVELS = ("L1", "L2", "L3")
MS = (4, 8, 12, 16, 20, 24)
B_OF = {4: 6, 8: 12, 12: 18, 16: 24, 20: 28, 24: 32}  # B = m + p (ADR-020 §1)
LABELS = ("B_names", "B_nonames", "D_names", "D_nonames")
P6_HASHES = {"B_names": "e52b040770df", "D_names": "3fed1f1c1e24"}
MODELS_SHORT = {"deepseek_coder_6p7b": "deepseek", "qwen25_coder_7b": "qwen"}
MEAN = "mean"
POINTS: dict[str, list[tuple[str, str, str]]] = {  # (attacco, params_hash, etichetta), ADR-020 §8
    "L12": [
        ("T1.4", "23f6be2801c3", "T1.4 natural r=1.0"),
        ("T1.4", "e2770ff72bae", "T1.4 random r=0.5"),
        ("T1.5", "705d07d343b2", "T1.5 k=5"),
        ("T1.6", "9ad68973c317", "T1.6 convert"),
        ("T2.1", "f39d410e0723", "T2.1 b=all"),
        ("T2.4", "214ddb2cb794", "T2.4 p=0.5"),
        ("T2.5", "9528392ed687", "T2.5 n=2 around"),
        ("T4.1", "fe396d74371a", "T4.1 rename=true"),
    ],
    "L3": [
        ("T1.4", "23f6be2801c3", "T1.4 natural r=1.0"),
        ("T1.6", "9ad68973c317", "T1.6 convert"),
        ("T2.5", "9528392ed687", "T2.5 n=2 around"),
    ],
}
CLEAN = "clean"
COLORS = {"MCSS": "#257de0", "B": "#f47230", "D": "#00b894"}
STATUS_COLORS = {"OK": "#2f3e4e", "PARTIAL": "#8a97a6", "FAILED": "#d5dbe1"}
FPR_LIMIT = 0.01
DETAIL_LINES = 12  # righe di dettaglio per problema nella verifica b (il resto nel CSV)
CHANGES_CSV = "checks/pass1_L3_changes.csv"
TOL = 1e-9  # ricalcolato contro pipeline
SITE_CHANNEL = 2  # posizione del canale in un record di ``sites``
P6_M = 24
KNOWN_L3 = {
    "classeval/ClassEval_35": "P6: 5 s limit per test class (deviations.md, P7b_inspect_breaks)",
    "classeval/ClassEval_2": "P7.b: broken by marking human code (P7b_inspect.txt)",
    "classeval/ClassEval_22": "P7.b: broken by marking human code (P7b_inspect.txt)",
    "classeval/ClassEval_96": "P7.b: broken by marking human code (P7b_inspect.txt)",
}
NOTES_EN = (
    "m = 24 with names: the results are those of P6 (multimark e52b040770df and 3fed1f1c1e24); "
    "identity of marked code, statuses, detections and decisions verified in phase 1 "
    "(P8_phase1_check_m24.txt).",
    "Under T1.4, T1.5, T2.1 and T2.5 the randomness of the attack depends on method and "
    "configuration (sample_rng with the sample_id of the marked parent): different lengths "
    "receive different draws on the same program.",
    "bit_accuracy counts 0 correct bits for failed detections (and failed embeddings).",
    "The library was modified after the P6 freeze only for P8 (parity_bits, maxdist; copy "
    "build/patched/multimark_p8 = b2b6c18 + 15 patches); P6 keeps build/patched/multimark.",
    "Chance level: message_accuracy 2^-m, bit_accuracy 0.5.",
)
NOTES_IT = (
    "A m = 24 con i nomi i risultati sono quelli di P6 (`multimark` e52b040770df e "
    "3fed1f1c1e24): identità di codice marcato, stati, rilevazioni e decisioni verificata in "
    "fase 1 (`P8_phase1_check_m24.txt`).",
    "Sotto T1.4, T1.5, T2.1 e T2.5 la casualità dell'attacco dipende da metodo e configurazione "
    "(`sample_rng` con il `sample_id` del marcato): lunghezze diverse ricevono estrazioni "
    "diverse sullo stesso programma.",
    "`bit_accuracy` conta 0 bit corretti per le rilevazioni fallite (e gli inserimenti falliti).",
    "La libreria è stata modificata dopo il congelamento di P6 solo per P8 (`parity_bits`, "
    "`maxdist`; copia `build/patched/multimark_p8` = b2b6c18 + 15 patch); P6 resta su "
    "`build/patched/multimark`.",
    "Livello del caso: `message_accuracy` 2^−m, `bit_accuracy` 0,5.",
)
CHANCE_TEX = r"Livello del caso: message\_accuracy $=2^{-m}$, bit\_accuracy $=0{,}5$."


def out(line: str = "") -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


# ============================================================================ funzioni pure
def nreg_available(m: int, k: int) -> bool:
    """``nreg_k`` ha senso solo se 2^m ≥ 16·k (ADR-020 §9)."""
    return 2**m >= 16 * k


def family(label: str) -> str:
    return label.split("_", 1)[0]


def with_names(label: str) -> bool:
    return label.endswith("_names")


def safe_name(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text).strip("_")


def hits(table: pd.DataFrame, tau: float) -> np.ndarray:
    """Decisioni con la soglia (``bench.metrics.calibration.detected``, come ``metrics``)."""
    from bench.metrics.calibration import detected

    score = pd.to_numeric(table["score"], errors="coerce")
    embed = table["embed_status"] if "embed_status" in table.columns else [None] * len(table)
    return np.array(
        [
            detected(None if pd.isna(s) else float(s), str(st), None if pd.isna(e) else str(e), tau)
            for s, st, e in zip(score, table["status"], embed, strict=True)
        ],
        dtype=float,
    )


def capacity(table: pd.DataFrame, m: int) -> tuple[np.ndarray, np.ndarray]:
    """(messaggio intero giusto, frazione di bit giusti) per riga, come ``MetricsStage._capacity``:
    rilevazione non OK = 0 bit."""
    bits = pd.to_numeric(table["bits_correct"], errors="coerce").fillna(0)
    bits = bits.where(table["status"] == "OK", 0).to_numpy(dtype=float)
    return (bits == m).astype(float), bits / m


@dataclass
class Arrays:
    """Somme per problema di alcune misure 0/1 o frazionarie, con i conteggi (stesse righe)."""

    keys: list[str]
    counts: np.ndarray
    sums: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def of(cls, problem_keys: Sequence[str], columns: dict[str, np.ndarray]) -> Arrays:
        frame = pd.DataFrame({"k": list(problem_keys), "_n": 1.0, **columns})
        g = frame.groupby("k", sort=True)
        summed = g.sum()
        return cls(
            keys=[str(k) for k in summed.index],
            counts=summed["_n"].to_numpy(dtype=float),
            sums={c: summed[c].to_numpy(dtype=float) for c in columns},
        )

    def value(self, metric: str) -> float:
        n = self.counts.sum()
        return float(self.sums[metric].sum() / n) if n else math.nan


def mean_ci(
    parts: Sequence[Arrays], metric: str, seed: int, n_boot: int, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Media fra le parti (modelli) del rapporto somma/conteggio, con IC bootstrap per problema:
    gli stessi problemi ricampionati per tutte le parti (unione dei problemi; una parte senza un
    problema vi contribuisce zero righe)."""
    parts = [p for p in parts if p.counts.sum() > 0]
    if not parts:
        return (math.nan, math.nan, math.nan)
    keys = sorted(set().union(*[p.keys for p in parts]))
    pos = {k: i for i, k in enumerate(keys)}
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(keys), (n_boot, len(keys)))
    values = np.zeros(n_boot)
    for p in parts:
        idx = np.array([pos[k] for k in p.keys], dtype=int)
        s = np.zeros(len(keys))
        c = np.zeros(len(keys))
        s[idx] = p.sums[metric]
        c[idx] = p.counts
        with np.errstate(invalid="ignore", divide="ignore"):
            values += s[picks].sum(axis=1) / c[picks].sum(axis=1)
    values /= len(parts)
    value = float(np.mean([p.value(metric) for p in parts]))
    lo, hi = np.nanpercentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return value, float(lo), float(hi)


def clean_arrays(pos: pd.DataFrame, tau: float, m: int) -> Arrays:
    """Positivi puliti applicabili: ``hit``, ``full`` (messaggio giusto), ``bitfrac``."""
    full, bitfrac = capacity(pos, m)
    return Arrays.of(
        pos["problem_key"].astype(str).tolist(),
        {"hit": hits(pos, tau), "full": full, "bitfrac": bitfrac},
    )


def attacked_arrays(pos: pd.DataFrame, att: pd.DataFrame, tau: float, m: int) -> tuple[Arrays, int]:
    """Attaccati applicabili con il genitore pulito (``parent_id`` = ``sample_id`` del positivo):
    ``hit``, ``full``, ``bitfrac`` dell'attaccato, ``hit_clean`` del genitore e ``delta`` =
    ``hit_clean`` − ``hit``. Restituisce anche il numero di attaccati senza genitore."""
    clean_hit = dict(zip(pos["sample_id"].astype(str), hits(pos, tau), strict=True))
    parents = att["parent_id"].astype(str)
    found = parents.isin(clean_hit.keys()).to_numpy()
    paired = att[found]
    h = hits(paired, tau)
    hc = np.array([clean_hit[p] for p in parents[found]], dtype=float)
    full, bitfrac = capacity(paired, m)
    arrays = Arrays.of(
        paired["problem_key"].astype(str).tolist(),
        {"hit": h, "full": full, "bitfrac": bitfrac, "hit_clean": hc, "delta": hc - h},
    )
    return arrays, int((~found).sum())


def embed_counts(pos: pd.DataFrame) -> dict[str, int]:
    c = Counter(str(s) for s in pos["embed_status"])
    return {k: int(c.get(k, 0)) for k in ("OK", "PARTIAL", "FAILED")}


def failure_reason(status: Any, extra_json: Any) -> str | None:
    """``None`` se la rilevazione non è FAILED, altrimenti il motivo (``reason`` o ``error`` di
    ``extra``; ``unknown`` se manca)."""
    if str(status) != "FAILED":
        return None
    try:
        extra = json.loads(extra_json) if isinstance(extra_json, str) and extra_json else {}
    except json.JSONDecodeError:
        extra = {}
    reason = (extra or {}).get("reason") or (extra or {}).get("error") or "unknown"
    return str(reason).splitlines()[0][:60]


def structural_records(extra_json: Any) -> int | None:
    """Siti strutturali nei record ``sites`` di una rilevazione (canali diversi da ``names`` e
    ``names_b1``); ``None`` se ``extra`` non ha la lista."""
    try:
        extra = json.loads(extra_json) if isinstance(extra_json, str) and extra_json else {}
    except json.JSONDecodeError:
        return None
    sites = (extra or {}).get("sites")
    if not isinstance(sites, list):
        return None
    return sum(
        1
        for s in sites
        if isinstance(s, list)
        and len(s) > SITE_CHANNEL
        and not str(s[SITE_CHANNEL]).startswith("names")
    )


def fmt(value: Any, lo: Any = None, hi: Any = None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "--"
    if isinstance(value, str):
        return value
    text = f"{value:.{digits}f}"
    if lo is not None and hi is not None and not (pd.isna(lo) or pd.isna(hi)):
        text += f" [{lo:.{digits}f}, {hi:.{digits}f}]"
    return text


def latex(table: pd.DataFrame, caption: str) -> str:
    """Tabella ``booktabs`` larga quanto il testo (celle già formattate)."""
    if table.empty:
        return f"% {caption}: no data\n"

    def esc(x: Any) -> str:
        text = "--" if x is None or (isinstance(x, float) and math.isnan(x)) else str(x)
        for a, b in (("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
            text = text.replace(a, b)
        return text

    cols = list(table.columns)
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{'l' * len(cols)}}}",
        r"\toprule",
        " & ".join(esc(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(esc(v) for v in row) + r" \\" for row in table.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{caption}}}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def above_limit(rows: pd.DataFrame, limit: float = FPR_LIMIT) -> pd.DataFrame:
    """Righe per modello con FPR sul codice umano sopra ``limit``."""
    part = rows[(rows["model"] != MEAN) & (rows["table"] == CLEAN)]
    part = part[pd.to_numeric(part["fpr_human"], errors="coerce") > limit]
    return part.sort_values("fpr_human", ascending=False)


def pass_changes(ref: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Problemi con Pass@1 diverso (frazione di campioni ``PASSED`` per problema): colonne
    ``problem_key``, ``p_ref``, ``p_test``, ``delta_pp`` (riferimento − prova)."""
    pr = (ref["status"] == "PASSED").groupby(ref["problem_key"]).mean()
    pt = (test["status"] == "PASSED").groupby(test["problem_key"]).mean()
    common = pr.index.intersection(pt.index)
    frame = pd.DataFrame({"p_ref": pr[common], "p_test": pt[common]})
    frame["delta_pp"] = (frame["p_ref"] - frame["p_test"]) * 100.0
    frame = frame[frame["delta_pp"].abs() > TOL]
    return frame.reset_index(names="problem_key")


# ============================================================================ righe del report
@dataclass
class CellData:
    """Dati di una cella (configurazione, livello, modello, attacco o pulito) per le righe."""

    arrays: Arrays
    metrics: dict[str, tuple[float, Any, Any, Any]]
    clean_metrics: dict[str, tuple[float, Any, Any, Any]]
    embed: dict[str, int]
    detect_failed: tuple[int, int] = (0, 0)
    unpaired: int = 0


def model_row(base: dict[str, Any], d: CellData, m: int, seed: int, n_boot: int) -> dict[str, Any]:
    """Riga di un modello: valori ricalcolati, IC della pipeline dove il metodo è lo stesso."""
    from bench.metrics.stats import wilson

    attacked = "hit_clean" in d.arrays.sums
    row = dict(base)
    tpr = d.metrics.get("tpr_at_fpr", (math.nan, None, None, None))
    bit = d.metrics.get("bit_accuracy", (math.nan, None, None, None))
    row.update(
        tpr=d.arrays.value("hit"), tpr_lo=tpr[1], tpr_hi=tpr[2], n=int(d.arrays.counts.sum())
    )
    row.update(bit_acc=d.arrays.value("bitfrac"), bit_acc_lo=bit[1], bit_acc_hi=bit[2])
    row["msg_acc"], row["msg_acc_lo"], row["msg_acc_hi"] = mean_ci([d.arrays], "full", seed, n_boot)
    row["check_tpr"] = abs(row["tpr"] - tpr[0]) if not math.isnan(tpr[0]) else math.nan
    row["check_bit"] = abs(row["bit_acc"] - bit[0]) if not math.isnan(bit[0]) else math.nan
    msg = d.metrics.get("message_accuracy", (math.nan, None, None, None))
    row["check_msg"] = abs(row["msg_acc"] - msg[0]) if not math.isnan(msg[0]) else math.nan
    if attacked:
        row["tpr_clean_paired"] = d.arrays.value("hit_clean")
        row["delta_tpr"], row["delta_tpr_lo"], row["delta_tpr_hi"] = mean_ci(
            [d.arrays], "delta", seed + 1, n_boot
        )
        k, n = d.detect_failed
        row["detect_failed"] = k / n if n else math.nan
        row["detect_failed_lo"], row["detect_failed_hi"] = wilson(k, n)
        row["unpaired"] = d.unpaired
    n_emb = sum(d.embed.values())
    for status in ("OK", "PARTIAL", "FAILED"):
        k = d.embed[status]
        lo, hi = wilson(k, n_emb)
        row.update(
            {
                f"{status.lower()}": k / n_emb if n_emb else math.nan,
                f"{status.lower()}_lo": lo,
                f"{status.lower()}_hi": hi,
            }
        )
    fpr = d.clean_metrics.get("fpr_human", (math.nan, None, None, None))
    row.update(fpr_human=fpr[0], fpr_human_lo=fpr[1], fpr_human_hi=fpr[2], n_neg_human=fpr[3])
    for name, col in (
        ("pass_at_1", "pass1"),
        ("delta_pass_at_1_pp", "dpass1_pp"),
        ("delta_pass_at_1_pp_vs_marked", "dpass1_pp_vs_marked"),
    ):
        v = d.metrics.get(name)
        if v is not None:
            row.update({col: v[0], f"{col}_lo": v[1], f"{col}_hi": v[2]})
    for k in (16, 1024):
        col = f"tpr_nreg{k}"
        v = d.metrics.get(f"tpr_at_fpr_nreg{k}")
        if not nreg_available(m, k):
            row[col] = "n/d"
        elif v is not None:
            row.update({col: v[0], f"{col}_lo": v[1], f"{col}_hi": v[2]})
    return row


MEAN_ONLY = (
    "ok",
    "partial",
    "failed",
    "fpr_human",
    "pass1",
    "dpass1_pp",
    "dpass1_pp_vs_marked",
    "detect_failed",
    "tpr_clean_paired",
)


def mean_row(
    base: dict[str, Any],
    rows: Sequence[dict[str, Any]],
    datas: Sequence[CellData],
    m: int,
    seed: int,
    n_boot: int,
) -> dict[str, Any]:
    """Media dei modelli: IC bootstrap con gli stessi problemi per TPR, ΔTPR, message e bit
    accuracy; solo il valore per le altre misure."""
    row = dict(base, model=MEAN, n=int(sum(r["n"] for r in rows)))
    arrays = [d.arrays for d in datas]
    row["tpr"], row["tpr_lo"], row["tpr_hi"] = mean_ci(arrays, "hit", seed, n_boot)
    row["msg_acc"], row["msg_acc_lo"], row["msg_acc_hi"] = mean_ci(arrays, "full", seed, n_boot)
    row["bit_acc"], row["bit_acc_lo"], row["bit_acc_hi"] = mean_ci(arrays, "bitfrac", seed, n_boot)
    if all("delta" in a.sums for a in arrays):
        row["delta_tpr"], row["delta_tpr_lo"], row["delta_tpr_hi"] = mean_ci(
            arrays, "delta", seed + 1, n_boot
        )
    for col in MEAN_ONLY:
        vals = [r.get(col) for r in rows]
        if all(isinstance(v, int | float) and not math.isnan(v) for v in vals) and vals:
            row[col] = float(np.mean(vals))
    for k in (16, 1024):
        col = f"tpr_nreg{k}"
        vals = [r.get(col) for r in rows]
        if not nreg_available(m, k):
            row[col] = "n/d"
        elif all(isinstance(v, float) for v in vals):
            row[col] = float(np.mean(vals))
    return row


# ============================================================================ tabelle e figure
TABLE_COLS = (
    ("m", "m", None),
    ("config", "config", None),
    ("TPR", "tpr", "ci"),
    (r"$\Delta$TPR", "delta_tpr", "ci"),
    ("msg acc", "msg_acc", "ci"),
    ("bit acc", "bit_acc", "ci"),
    ("OK", "ok", "ci"),
    ("PARTIAL", "partial", "ci"),
    ("FAILED", "failed", "ci"),
    ("FPR umano", "fpr_human", "ci"),
    ("Pass@1", "pass1", "ci"),
    (r"$\Delta$Pass@1 (pp)", "dpass1_pp", "ci"),
)
CONFIG_ORDER = {label: i for i, label in enumerate(LABELS)}


def display_table(rows: pd.DataFrame, models: bool) -> pd.DataFrame:
    """Celle formattate (valore e IC) per il LaTeX: una riga per (m, configurazione[, modello])."""
    cols = list(TABLE_COLS)
    if models:
        cols.insert(2, ("modello", "model", None))
    out_rows = []
    for _, r in rows.iterrows():
        cells = []
        for _title, col, kind in cols:
            v = r.get(col)
            if kind is None:
                cells.append(str(v))
            elif isinstance(v, str):
                cells.append(v)
            else:
                digits = 2 if col.startswith("dpass1") else 3
                cells.append(fmt(v, r.get(f"{col}_lo"), r.get(f"{col}_hi"), digits))
        out_rows.append(cells)
    return pd.DataFrame(out_rows, columns=[c[0] for c in cols])


def ordered(rows: pd.DataFrame) -> pd.DataFrame:
    model_order = {"deepseek": 0, "qwen": 1, MEAN: 2}
    return (
        rows.assign(_c=rows["config"].map(CONFIG_ORDER), _o=rows["model"].map(model_order))
        .sort_values(["level", "m", "_c", "_o"])
        .drop(columns=["_c", "_o"])
    )


def write_tables(rows: pd.DataFrame, out_dir: Path) -> list[str]:
    """CSV (tutte le colonne) e LaTeX (media dei modelli; per modello) per tabella e livello."""
    out_dir.mkdir(parents=True, exist_ok=False)
    written = []
    rows = ordered(rows)
    rows.to_csv(out_dir / "p8_rows_long.csv", index=False)
    written.append("tables/p8_rows_long.csv")
    for table, part in rows.groupby("table", sort=False):
        name = "clean" if table == CLEAN else f"attack_{safe_name(str(table))}"
        part.to_csv(out_dir / f"{name}.csv", index=False)
        written.append(f"tables/{name}.csv")
        what = "senza attacco" if table == CLEAN else f"sotto {table}"
        for level, lp in part.groupby("level", sort=True):
            for models in (False, True):
                sel = lp[lp["model"] != MEAN] if models else lp[lp["model"] == MEAN]
                kind = "models" if models else "mean"
                caption = (
                    f"P8, test {what}, {level}: "
                    + ("valori per modello" if models else "media dei due modelli")
                    + r" (IC 95\%: bootstrap per problema per TPR, $\Delta$TPR appaiato, message e"
                    r" bit accuracy; Wilson per le quote; Clopper-Pearson per l'FPR; nella media"
                    r" solo il valore per quote, FPR e Pass@1). $\Delta$ = riferimento $-$"
                    r" attaccato, positivo = perdita. A $m=24$ con i nomi: celle di P6. "
                    + CHANCE_TEX
                )
                tex = latex(display_table(sel, models), caption)
                fname = f"{name}_{level}_{kind}.tex"
                (out_dir / fname).write_text(tex, encoding="utf-8")
                written.append(f"tables/{fname}")
    return written


CAPTIONS = {
    "a": (
        "TPR all'1% di FPR (sopra) e message_accuracy (sotto) in funzione di m, test senza "
        "attacco, media dei due modelli con IC 95% (bootstrap per problema); B arancione, D "
        "verde, con i nomi linea continua, senza nomi tratteggiata; a m = 24 con i nomi i valori "
        "di P6; stella blu = MCSS di P6, dove disponibile."
    ),
    "b": (
        "sotto attacco in funzione di m, un pannello per punto d'attacco, media dei due modelli "
        "con IC 95% (bootstrap per problema); stessi colori e tratti della figura (a)."
    ),
    "c": (
        "Frazione di programmi (sopra) e di funzioni (sotto) in cui i siti bastano a riempire le "
        "B = m + p posizioni (N ≥ B), in funzione di m, per livello, sul codice di partenza dei "
        "positivi di test; tratteggio = solo siti strutturali (configurazioni senza nomi), linea "
        "continua = siti strutturali più posizioni dei nomi (configurazioni con i nomi); media "
        "dei due modelli con IC 95% (bootstrap per problema)."
    ),
    "d": (
        "Esito dell'inserimento (OK, PARTIAL, FAILED) dei positivi di test in funzione di m, per "
        "configurazione e livello, media dei due modelli; a m = 24 con i nomi i valori di P6."
    ),
}


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _style(label: str) -> dict[str, Any]:
    names = with_names(label)
    return {
        "color": COLORS[family(label)],
        "linestyle": "-" if names else "--",
        "marker": "o" if names else "s",
        "markersize": 4,
        "linewidth": 1.5,
        "label": f"{family(label)} {'con nomi' if names else 'senza nomi'}",
    }


def _chance(ax: Any, metric: str) -> None:
    if metric == "msg_acc":
        xs = np.array(MS, dtype=float)
        ax.plot(xs, 2.0**-xs, color="grey", linestyle=":", linewidth=1, label="caso $2^{-m}$")
    elif metric == "bit_acc":
        ax.axhline(0.5, color="grey", linestyle=":", linewidth=1, label="caso 0,5")


def _yerr(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> list[list[float]]:
    """Barre d'errore (sotto, sopra) non negative e senza NaN, come liste (matplotlib)."""
    below = np.clip(np.nan_to_num(y - lo), 0, None)
    above = np.clip(np.nan_to_num(hi - y), 0, None)
    return [below.tolist(), above.tolist()]


# spostamento orizzontale per configurazione, perché le barre d'errore non si coprano
DODGE = {"B_names": -0.6, "B_nonames": -0.2, "D_names": 0.2, "D_nonames": 0.6}


def _series(ax: Any, part: pd.DataFrame, metric: str) -> None:
    for label in LABELS:
        s = part[part["config"] == label].sort_values("m")
        if s.empty:
            continue
        y = s[metric].astype(float).to_numpy()
        err = None
        if f"{metric}_lo" in s.columns:
            lo = s[f"{metric}_lo"].astype(float).to_numpy()
            hi = s[f"{metric}_hi"].astype(float).to_numpy()
            err = _yerr(y, lo, hi)
        x = s["m"].to_numpy(dtype=float) + DODGE[label]
        ax.errorbar(x, y, yerr=err, capsize=2, **_style(label))


def _save(fig: Any, out_dir: Path, name: str, caption: str, captions: list[str]) -> None:
    fig.text(
        0.01,
        0.003,
        "caso: message_accuracy = 2^-m, bit_accuracy = 0,5",
        fontsize=7,
        color="dimgrey",
    )
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    _plt().close(fig)
    captions.append(
        f"- `{name}`: {caption} Livello del caso: message_accuracy = 2^−m, bit_accuracy = 0,5."
    )


METRIC_TITLE = {
    "tpr": "TPR all'1% di FPR",
    "msg_acc": "message_accuracy",
    "bit_acc": "bit_accuracy",
}


def fig_clean(rows: pd.DataFrame, out_dir: Path, captions: list[str], mcss: pd.DataFrame) -> None:
    """(a) TPR e message_accuracy in funzione di m senza attacco, un pannello per livello."""
    plt = _plt()
    part = rows[(rows["table"] == CLEAN) & (rows["model"] == MEAN)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True)
    for j, level in enumerate(LEVELS):
        for i, metric in enumerate(("tpr", "msg_acc")):
            ax = axes[i][j]
            _series(ax, part[part["level"] == level], metric)
            _chance(ax, metric)
            ref = mcss[(mcss["level"] == level)] if not mcss.empty else mcss
            if not ref.empty and metric in ref.columns:
                ax.plot(
                    ref["m"],
                    ref[metric],
                    marker="*",
                    markersize=9,
                    linestyle="none",
                    color=COLORS["MCSS"],
                    label="MCSS (P6)",
                )
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks(MS)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(level)
            if j == 0:
                ax.set_ylabel(METRIC_TITLE[metric])
            if i == 1:
                ax.set_xlabel("m (bit di messaggio)")
    handles, labels = axes[1][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    _save(
        fig,
        out_dir,
        "fig_a_clean_tpr_msgacc",
        CAPTIONS["a"],
        captions,
    )


def fig_attacks(rows: pd.DataFrame, out_dir: Path, captions: list[str]) -> None:
    """(b) piccoli multipli: un pannello per attacco, TPR o message_accuracy in funzione di m."""
    plt = _plt()
    for level in LEVELS:
        points = POINTS["L3" if level == "L3" else "L12"]
        for metric in ("tpr", "msg_acc"):
            n = len(points)
            ncol = min(n, 4)
            nrow = math.ceil(n / ncol)
            fig, axes = plt.subplots(
                nrow,
                ncol,
                figsize=(3.0 * ncol, 2.6 * nrow + 0.6),
                sharex=True,
                sharey=True,
                squeeze=False,
            )
            for k, (_a, _p, plabel) in enumerate(points):
                ax = axes[k // ncol][k % ncol]
                part = rows[
                    (rows["table"] == plabel) & (rows["model"] == MEAN) & (rows["level"] == level)
                ]
                _series(ax, part, metric)
                _chance(ax, metric)
                ax.set_title(plabel, fontsize=9)
                ax.set_ylim(-0.02, 1.02)
                ax.set_xticks(MS)
                ax.grid(alpha=0.3)
            for k in range(n, nrow * ncol):
                axes[k // ncol][k % ncol].axis("off")
            for ax in axes[-1]:
                ax.set_xlabel("m")
            for row_axes in axes:
                row_axes[0].set_ylabel(METRIC_TITLE[metric])
            handles, labels = axes[0][0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8, frameon=False)
            fig.tight_layout(rect=(0, 0.02, 1, 0.92))
            _save(
                fig,
                out_dir,
                f"fig_b_attacks_{level}_{metric}",
                f"{METRIC_TITLE[metric]}, {level}: {CAPTIONS['b']}",
                captions,
            )


def fig_sites(sites: pd.DataFrame, out_dir: Path, captions: list[str]) -> None:
    """(c) frazione di programmi e di funzioni con N ≥ B in funzione di m, per livello."""
    plt = _plt()
    part = sites[sites["model"] == MEAN]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, sharey=True)
    for j, level in enumerate(LEVELS):
        for i, unit in enumerate(("prog", "func")):
            ax = axes[i][j]
            for fam in ("B", "D"):
                s = part[(part["level"] == level) & (part["family"] == fam)].sort_values("m")
                for kind, label in (("struct", f"{fam}_nonames"), ("names", f"{fam}_names")):
                    col = f"frac_{unit}_{kind}"
                    style = _style(label)
                    style["label"] = (
                        f"{fam}: solo siti strutturali"
                        if kind == "struct"
                        else f"{fam}: strutturali + nomi"
                    )
                    y = s[col].astype(float).to_numpy()
                    err = _yerr(
                        y,
                        s[f"{col}_lo"].astype(float).to_numpy(),
                        s[f"{col}_hi"].astype(float).to_numpy(),
                    )
                    ax.errorbar(s["m"].to_numpy(), y, yerr=err, capsize=2, **style)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xticks(MS)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(level)
            if j == 0:
                ax.set_ylabel(
                    "frazione di " + ("programmi" if unit == "prog" else "funzioni") + " con N ≥ B"
                )
            if i == 1:
                ax.set_xlabel("m (B = m + p)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    _save(
        fig,
        out_dir,
        "fig_c_sufficient_sites",
        CAPTIONS["c"],
        captions,
    )


def fig_status(rows: pd.DataFrame, out_dir: Path, captions: list[str]) -> None:
    """(d) barre impilate OK/PARTIAL/FAILED in funzione di m, per configurazione e livello."""
    plt = _plt()
    part = rows[(rows["table"] == CLEAN) & (rows["model"] == MEAN)]
    fig, axes = plt.subplots(3, 4, figsize=(12, 7.5), sharex=True, sharey=True)
    for i, level in enumerate(LEVELS):
        for j, label in enumerate(LABELS):
            ax = axes[i][j]
            s = part[(part["level"] == level) & (part["config"] == label)].sort_values("m")
            x = np.arange(len(MS))
            bottom = np.zeros(len(MS))
            for status in ("OK", "PARTIAL", "FAILED"):
                y = np.array(
                    [
                        s.loc[s["m"] == m, status.lower()].astype(float).sum()
                        if (s["m"] == m).any()
                        else 0.0
                        for m in MS
                    ]
                )
                ax.bar(
                    x,
                    y,
                    bottom=bottom,
                    width=0.75,
                    color=STATUS_COLORS[status],
                    edgecolor="white",
                    linewidth=0.8,
                    hatch="//" if status == "FAILED" else None,
                    label=status,
                )
                bottom += y
            ax.set_xticks(x, [str(m) for m in MS])
            ax.set_ylim(0, 1.0)
            if i == 0:
                ax.set_title(_style(label)["label"])
            if j == 0:
                ax.set_ylabel(f"{level}\nquota")
            if i == len(LEVELS) - 1:
                ax.set_xlabel("m")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    _save(
        fig,
        out_dir,
        "fig_d_embed_status",
        CAPTIONS["d"],
        captions,
    )


# ============================================================================ lettura dello store
class Report:
    """Lettura dello store e costruzione delle righe (sola lettura)."""

    def __init__(self, cfg: Any, store: Any, n_boot: int) -> None:
        self.cfg, self.store, self.n_boot = cfg, store, n_boot
        self.models = list(cfg.models)
        self._adapters: dict[str, Any] = {}
        self._tables: dict[str, pd.DataFrame] = {}
        self.missing: list[str] = []
        self.problems: list[str] = []

    # --------------------------------------------------------------------- utilità
    def adapter(self, method: str) -> Any:
        from bench.pipeline.stages.watermark import make_adapter

        if method not in self._adapters:
            self._adapters[method] = make_adapter(self.cfg, method)
        return self._adapters[method]

    def cells(self) -> list[tuple[int, str, str, str, str]]:
        """(m, etichetta, metodo, hash, fonte) delle 22 configurazioni più le 2 di P6."""
        from bench.methods.adapters.multimark_p8 import (
            P8_CAMPAIGN_LABELS,
            P8_CHECK_LABELS,
            P8_CONFIGS,
        )

        found = []
        for m in MS:
            method = f"multimark_m{m}"
            for label in P8_CAMPAIGN_LABELS[method]:
                found.append(
                    (m, label, method, self.adapter(method).config_hash(P8_CONFIGS[label]), "P8")
                )
        for label in P8_CHECK_LABELS:
            h = self.adapter("multimark").config_hash(P8_CONFIGS[label])
            found.append((24, label, "multimark", h, "P6"))
        return found

    def read(self, ref: Any, cache: bool = False) -> pd.DataFrame | None:
        if ref.path in self._tables:
            return self._tables[ref.path]
        if not self.store.exists(ref):
            self.missing.append(ref.path)
            return None
        table = self.store.read_table(ref)
        if cache:
            self._tables[ref.path] = table
        return table

    def metrics(
        self, method: str, model: str, h: str, level: str, attack: tuple[str, str] | None = None
    ) -> dict[str, tuple[float, Any, Any, Any]] | None:
        from bench.pipeline.stages.metrics import metrics_ref

        t = self.read(metrics_ref(method, model, h, level, LANGUAGE, SPLIT, FINAL, attack))
        if t is None:
            return None
        return {
            str(r["name"]): (float(r["value"]), r.get("ci_low"), r.get("ci_high"), r.get("n"))
            for r in t.to_dict(orient="records")
        }

    def tau(self, method: str, model: str, h: str) -> float:
        from bench.domain.models import ThresholdSet
        from bench.pipeline.stages.calibrate import threshold_ref

        ref = threshold_ref(method, model, LANGUAGE, h, FINAL)
        return float(self.store.read_model(ref, ThresholdSet).threshold)

    def detection(
        self,
        method: str,
        model: str,
        h: str,
        subject: str,
        level: str,
        split: str = SPLIT,
        cache: bool = False,
    ) -> pd.DataFrame | None:
        from bench.pipeline.stages.calibrate import primary_view
        from bench.pipeline.stages.detect import detection_ref

        t = self.read(detection_ref(method, model, h, subject, level, LANGUAGE, split), cache)
        if t is None:
            return None
        return primary_view(t, self.adapter(method))

    def seed(self, *parts: Any) -> int:
        from bench.metrics.uncertainty import bootstrap_seed

        return bootstrap_seed(int(self.cfg.global_seed), "p8_report", "|".join(map(str, parts)))

    # --------------------------------------------------------------------- congelamento
    def check_frozen(self, cells: Sequence[tuple[int, str, str, str, str]]) -> None:
        from bench.hpo.freeze import load_freeze

        for m, label, method, h, source in cells:
            record = load_freeze(self.store, method)
            for model in self.models:
                if record is None or record.cell(model, LANGUAGE, h) is None:
                    self.problems.append(f"{method} {label} {h} {model}: not in the freeze record")
            if source == "P6" and P6_HASHES[label] != h:
                self.problems.append(f"P6 {label}: hash {h}, expected m{m} {P6_HASHES[label]}")

    # --------------------------------------------------------------------- righe
    def build_rows(self, cells: Sequence[tuple[int, str, str, str, str]]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for m, label, method, h, source in cells:
            bits = int(self.adapter(method).message_bits)
            for level in LEVELS:
                points = POINTS["L3" if level == "L3" else "L12"]
                for table, attack in [(CLEAN, None), *[(p[2], (p[0], p[1])) for p in points]]:
                    base = {
                        "table": table,
                        "attack": attack[0] if attack else "",
                        "params_hash": attack[1] if attack else "",
                        "m": m,
                        "B": B_OF[m],
                        "config": label,
                        "level": level,
                        "source": source,
                        "method": method,
                        "config_hash": h,
                    }
                    per_model, datas = [], []
                    for model in self.models:
                        d = self.cell_data(method, model, h, level, bits, attack)
                        if d is None:
                            continue
                        seed = self.seed(method, model, h, level, table)
                        r = model_row(
                            dict(base, model=MODELS_SHORT.get(model, model)),
                            d,
                            bits,
                            seed,
                            self.n_boot,
                        )
                        per_model.append(r)
                        datas.append(d)
                    rows += per_model
                    if len(per_model) == len(self.models):
                        seed = self.seed(method, MEAN, h, level, table)
                        rows.append(mean_row(base, per_model, datas, bits, seed, self.n_boot))
            self._tables.clear()  # positivi puliti di questa configurazione: non servono più
            out(f"   m{m:<2} {label:<10} {source}: rows {len(rows)}")
        return pd.DataFrame(rows)

    def cell_data(
        self, method: str, model: str, h: str, level: str, bits: int, attack: tuple[str, str] | None
    ) -> CellData | None:
        from bench.pipeline.stages.attack import attacked_subject

        clean_metrics = self.metrics(method, model, h, level)
        pos = self.detection(method, model, h, "positives", level, cache=True)
        if clean_metrics is None or pos is None:
            return None
        pos = pos[pos["status"] != "NOT_APPLICABLE"]
        tau = self.tau(method, model, h)
        embed = embed_counts(pos)
        if attack is None:
            return CellData(clean_arrays(pos, tau, bits), clean_metrics, clean_metrics, embed)
        att_metrics = self.metrics(method, model, h, level, attack)
        att = self.detection(method, model, h, attacked_subject(*attack), level)
        if att_metrics is None or att is None:
            return None
        att = att[att["status"] != "NOT_APPLICABLE"]
        arrays, unpaired = attacked_arrays(pos, att, tau, bits)
        failed = int((att["status"] == "FAILED").sum())
        return CellData(arrays, att_metrics, clean_metrics, embed, (failed, len(att)), unpaired)

    def mcss_reference(self) -> pd.DataFrame:
        """TPR e message_accuracy di MCSS di P6 senza attacco (media dei modelli), se c'è."""
        from bench.hpo.freeze import load_freeze
        from bench.pipeline.stages.metrics import MetricsStage

        try:
            stage = MetricsStage(self.cfg)
            if not stage._multibit("mcss"):
                return pd.DataFrame()
            bits = stage._message_bits("mcss")
            record = load_freeze(self.store, "mcss")
        except Exception as exc:  # riferimento facoltativo: si segnala e si va avanti
            out(f"   MCSS reference skipped: {exc}")
            return pd.DataFrame()
        if record is None:
            return pd.DataFrame()
        rows = []
        for level in LEVELS:
            vals: dict[str, list[float]] = defaultdict(list)
            for model in self.models:
                cells = record.cells_for(model, LANGUAGE)
                if len(cells) != 1 or cells[0].config_hash is None:
                    return pd.DataFrame()
                from bench.pipeline.stages.metrics import metrics_ref

                ref = metrics_ref(
                    "mcss", model, cells[0].config_hash, level, LANGUAGE, SPLIT, FINAL
                )
                if not self.store.exists(ref):
                    continue
                t = {
                    r["name"]: r["value"]
                    for r in self.store.read_table(ref).to_dict(orient="records")
                }
                vals["tpr"].append(float(t.get("tpr_at_fpr", math.nan)))
                vals["msg_acc"].append(float(t.get("message_accuracy", math.nan)))
            if len(vals["tpr"]) == len(self.models):
                rows.append(
                    {
                        "level": level,
                        "m": bits,
                        "tpr": float(np.mean(vals["tpr"])),
                        "msg_acc": float(np.mean(vals["msg_acc"])),
                    }
                )
        return pd.DataFrame(rows)


# ============================================================================ siti sufficienti
def import_library(root: Path = LIBRARY) -> Any:
    """``multimark`` della copia di P8 (si ferma se viene da un'altra cartella)."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import multimark

    where = Path(multimark.__file__).resolve()
    if root.resolve() not in where.parents:
        raise RuntimeError(f"multimark imported from {where}, expected under {root}")
    return multimark


def library_config(adapter: Any, overrides: dict[str, Any]) -> Any:
    """``Config`` della libreria come la costruisce lo shim (``shim_base.setup``)."""
    from multimark.config import Config

    native = dict(adapter.to_native_hparams(overrides))
    seed = int(native.pop("registry_seed"))
    native = {k: v for k, v in native.items() if not k.startswith("names_neural_")}
    return Config(registry_seed=seed, **native)


def layout_counts(code: str, configs: dict[str, Any], key: int) -> dict[str, Any] | None:
    """Per configurazione: (siti strutturali, posizioni di bit, [(strutturali, bit) per
    funzione]); ``None`` se il codice non si analizza."""
    from multimark._astindex import AstIndex
    from multimark.layout import build_layout

    try:
        index = AstIndex.from_code(code)
    except (SyntaxError, ValueError, RecursionError):
        return None
    result = {}
    for label, lib_cfg in configs.items():
        layout = build_layout(index, lib_cfg, key)
        per_struct: Counter[int] = Counter()
        per_bits: Counter[int] = Counter()
        for slot in layout.slots:
            unit = slot.site.unit if slot.site is not None else slot.name.unit
            if not slot.is_name:
                per_struct[unit.index] += 1
            per_bits[unit.index] += len(slot.indices)
        funcs = [(per_struct[u.index], per_bits[u.index]) for u in index.functions]
        result[label] = (len(layout.structural), layout.n_bits, funcs)
    return result


def site_arrays(programs: pd.DataFrame, label: str, b: int, kind: str) -> tuple[Arrays, Arrays]:
    """Arrays per programma e per funzione con ``N ≥ B`` (``kind`` = ``struct`` o ``bits``);
    i programmi non analizzabili contano come N = 0 e senza funzioni."""
    col = 0 if kind == "struct" else 1
    prog_keys, prog_ok, func_keys, func_ok = [], [], [], []
    for key, counts in zip(programs["problem_key"], programs["counts"], strict=True):
        prog_keys.append(str(key))
        if counts is None:
            prog_ok.append(0.0)
            continue
        c = counts[label]
        prog_ok.append(float(c[col] >= b))
        for f in c[2]:
            func_keys.append(str(key))
            func_ok.append(float(f[col] >= b))
    return (
        Arrays.of(prog_keys, {"ok": np.array(prog_ok)}),
        Arrays.of(func_keys, {"ok": np.array(func_ok)}),
    )


def parent_programs(
    rep: Report, cells: Sequence[tuple[int, str, str, str, str]]
) -> dict[tuple[str, str], pd.DataFrame]:
    """Codice di partenza dei positivi di test (genitori dei positivi di ``multimark_m24``
    B_nonames) con i conteggi della libreria per le quattro configurazioni, per livello e
    modello."""
    from bench.methods.adapters.multimark_p8 import P8_CONFIGS
    from bench.pipeline.stages.generate_baseline import baseline_ref

    mm = import_library()
    out(f"   multimark {getattr(mm, '__version__', '-')} from {Path(mm.__file__).resolve().parent}")
    a24 = rep.adapter("multimark_m24")
    configs = {label: library_config(a24, P8_CONFIGS[label]) for label in LABELS}
    key = int(a24.key("k1"))
    for m in MS:
        lib_cfg = library_config(rep.adapter(f"multimark_m{m}"), P8_CONFIGS["B_nonames"])
        if lib_cfg.codeword_length != B_OF[m]:
            rep.problems.append(
                f"codeword_length of multimark_m{m} is {lib_cfg.codeword_length}, not {B_OF[m]}"
            )
    h_ref = {label: h for _m, label, method, h, _s in cells if method == "multimark_m24"}
    programs_by: dict[tuple[str, str], pd.DataFrame] = {}
    for level in LEVELS:
        for model in rep.models:
            pos = rep.detection(
                "multimark_m24", model, h_ref["B_nonames"], "positives", level, cache=True
            )
            base = rep.read(baseline_ref(model, level, LANGUAGE, SPLIT))
            if pos is None or base is None:
                continue
            code_of = dict(zip(base["sample_id"].astype(str), base["code"], strict=True))
            parents = pos[["parent_id", "problem_key"]].astype(str).drop_duplicates()
            counts = [
                layout_counts(str(code_of.get(p, "")), configs, key) for p in parents["parent_id"]
            ]
            programs_by[(level, model)] = parents.assign(counts=counts)
            n_bad = sum(c is None for c in counts)
            n_func = sum(len(c["B_nonames"][2]) for c in counts if c is not None)
            out(
                f"   {level} {MODELS_SHORT.get(model, model)}: {len(parents)} programs "
                f"({n_bad} not parsed, counted as N = 0), {n_func} functions"
            )
    return programs_by


def site_rows(
    rep: Report, programs_by: dict[tuple[str, str], pd.DataFrame], level: str, m: int, fam: str
) -> list[dict[str, Any]]:
    """Righe per modello e media di (livello, m, famiglia): frazioni con N ≥ B e IC."""
    b = B_OF[m]
    rows = []
    per: dict[str, list[Arrays]] = defaultdict(list)
    for model in rep.models:
        programs = programs_by.get((level, model))
        if programs is None:
            continue
        short = MODELS_SHORT.get(model, model)
        row: dict[str, Any] = {"level": level, "m": m, "B": b, "family": fam, "model": short,
                               "n_programs": len(programs)}  # fmt: skip
        for kind, label in (("struct", f"{fam}_nonames"), ("names", f"{fam}_names")):
            prog, func = site_arrays(programs, label, b, "struct" if kind == "struct" else "bits")
            for unit, arr in (("prog", prog), ("func", func)):
                per[f"{unit}_{kind}"].append(arr)
                seed = rep.seed("sites", level, m, fam, short, unit, kind)
                v, lo, hi = mean_ci([arr], "ok", seed, rep.n_boot)
                row.update({f"frac_{unit}_{kind}": v, f"frac_{unit}_{kind}_lo": lo,
                            f"frac_{unit}_{kind}_hi": hi})  # fmt: skip
            row["n_functions"] = int(func.counts.sum())
        rows.append(row)
    if len(rows) == len(rep.models):
        row = {"level": level, "m": m, "B": b, "family": fam, "model": MEAN}
        for name, arrs in per.items():
            v, lo, hi = mean_ci(
                arrs, "ok", rep.seed("sites", level, m, fam, MEAN, name), rep.n_boot
            )
            row.update({f"frac_{name}": v, f"frac_{name}_lo": lo, f"frac_{name}_hi": hi})
        rows.append(row)
    return rows


def sites_analysis(rep: Report, cells: Sequence[tuple[int, str, str, str, str]]) -> pd.DataFrame:
    """Frazioni di programmi e funzioni con N ≥ B per m, livello, famiglia e modello."""
    programs_by = parent_programs(rep, cells)
    rows = [
        r
        for level in LEVELS
        for m in MS
        for fam in ("B", "D")
        for r in site_rows(rep, programs_by, level, m, fam)
    ]
    cross_check_sites(rep, cells, programs_by)
    return pd.DataFrame(rows)


def cross_check_sites(
    rep: Report,
    cells: Sequence[tuple[int, str, str, str, str]],
    programs_by: dict[tuple[str, str], pd.DataFrame],
) -> None:
    """Siti strutturali dei record ``sites`` (positivi puliti senza nomi) contro la libreria."""
    out(
        "   cross-check: structural sites in the detection records (clean positives without names) "
        "vs the library on the parent code"
    )
    for m, label, method, h, _s in cells:
        if with_names(label):
            continue
        for level in LEVELS:
            same = diff = no_list = 0
            for model in rep.models:
                programs = programs_by.get((level, model))
                pos = rep.detection(method, model, h, "positives", level, cache=False)
                if programs is None or pos is None:
                    continue
                lib = {
                    p: (c[label][0] if c is not None else 0)
                    for p, c in zip(programs["parent_id"], programs["counts"], strict=True)
                }
                for parent, extra in zip(
                    pos["parent_id"].astype(str), pos["extra_json"], strict=True
                ):
                    n = structural_records(extra)
                    if n is None:
                        no_list += 1
                    elif n == lib.get(parent, -1):
                        same += 1
                    else:
                        diff += 1
            out(
                f"     m{m:<2} {label:<10} {level}: equal {same}, different {diff}, "
                f"without sites list {no_list}"
            )


# ============================================================================ verifiche
Failures = tuple[int, int, int, Counter[str]]  # (totale, falliti, no_sites, altri motivi)


def describe_failures(v: Failures) -> str:
    tot, failed, ns, other = v
    pct = 100 * failed / tot if tot else math.nan
    rest = f", other {sum(other.values())}" + (f" {dict(other.most_common(3))}" if other else "")
    return f"{failed}/{tot} = {pct:.1f}% (no_sites {ns}{rest})"


def count_failures(tables: Iterable[pd.DataFrame]) -> Failures:
    tot = failed = no_sites = 0
    other: Counter[str] = Counter()
    for t in tables:
        for status, extra in zip(t["status"], t["extra_json"], strict=True):
            tot += 1
            reason = failure_reason(status, extra)
            if reason is None:
                continue
            failed += 1
            if reason == "no_sites":
                no_sites += 1
            else:
                other[reason] += 1
    return tot, failed, no_sites, other


DEV_TEST_PARTS = (
    ("dev", "neg_human", "L1"),
    ("dev", "neg_human", "L2"),
    ("dev", "neg_integration", "L2"),
    ("test", "neg_human", "L1"),
    ("test", "neg_human", "L2"),
    ("test", "neg_human", "L3"),
)


def check_a(rep: Report, cells: Sequence[tuple[int, str, str, str, str]]) -> None:
    """(a) negativi falliti (sviluppo e test) e positivi FAILED di L1: ``no_sites`` o altro."""
    out("## check a: failed detections (no_sites or other), P8 configurations, both models summed")
    by_part: dict[tuple[str, str, str, str], dict[int, Failures]] = defaultdict(dict)
    for m, label, method, h, source in cells:
        if source == "P6":
            continue
        for split, subject, level in DEV_TEST_PARTS:
            tables = [
                rep.detection(method, model, h, subject, level, split=split) for model in rep.models
            ]
            by_part[(label, split, subject, level)][m] = count_failures(
                t for t in tables if t is not None
            )
    out("   label       split subject          level  m: failed/total (no_sites, other)")
    for (label, split, subject, level), per_m in sorted(
        by_part.items(), key=lambda x: (CONFIG_ORDER[x[0][0]], x[0][1:])
    ):
        first = next(iter(per_m.values()))
        head = f"   {label:<11} {split:<5} {subject:<16} {level}"
        if all(v[:3] == first[:3] for v in per_m.values()):
            out(f"{head}   all m ({','.join(map(str, sorted(per_m)))}): {describe_failures(first)}")
        else:
            for m, v in sorted(per_m.items()):
                out(f"{head}   m{m}: {describe_failures(v)}")
    out("   positives on L1 test with embed FAILED: detection reason on the unchanged code")
    for m, label, method, h, source in cells:
        if source == "P6":
            continue
        tables = []
        tot = 0
        for model in rep.models:
            pos = rep.detection(method, model, h, "positives", "L1", cache=True)
            if pos is None:
                continue
            pos = pos[pos["status"] != "NOT_APPLICABLE"]
            tot += len(pos)
            tables.append(pos[pos["embed_status"] == "FAILED"])
        n, failed, ns, other = count_failures(tables)
        pct = 100 * n / tot if tot else math.nan
        out(
            f"   m{m:<2} {label:<10} embed FAILED {n}/{tot} = {pct:.1f}%: detection no_sites {ns}, "
            f"detection OK (sites present) {n - failed}, other {dict(other)}"
        )


def exec_table(
    rep: Report, cell_kwargs: dict[str, Any], h: str | None, excluded: set[str]
) -> pd.DataFrame | None:
    """Esecuzioni di L3 come in ``metrics``: solo ClassEval, senza le classi di D41."""
    from bench.pipeline.stage import Cell
    from bench.pipeline.stages.execute import execution_ref
    from bench.pipeline.stages.metrics import TESTED_L3

    t = rep.read(execution_ref(Cell(**cell_kwargs), h))
    if t is None:
        return None
    t = t[t["dataset"].isin(TESTED_L3) & ~t["problem_key"].isin(excluded)]
    return t.reset_index(drop=True)


def id_map(table: pd.DataFrame | None) -> dict[str, str]:
    """``sample_id`` → ``parent_id``."""
    if table is None:
        return {}
    return dict(zip(table["sample_id"].astype(str), table["parent_id"].astype(str), strict=True))


def broken_samples(
    sub: pd.DataFrame, to_base: dict[str, str], base: pd.DataFrame
) -> tuple[list[str], int]:
    """Campioni di un problema rotti (baseline ``PASSED``, prova no: stato, durate, ultima riga
    di stderr) e numero di riparati (baseline non ``PASSED``, prova sì)."""
    status_of = dict(zip(base["sample_id"].astype(str), base["status"], strict=True))
    dur_of = dict(zip(base["sample_id"].astype(str), base["duration_s"], strict=True))
    broken, fixed = [], 0
    for sid, status, dur, err in zip(
        sub["sample_id"].astype(str),
        sub["status"],
        sub["duration_s"],
        sub["stderr_tail"],
        strict=True,
    ):
        b = to_base.get(sid, "")
        bs = status_of.get(b)
        if bs == "PASSED" and status != "PASSED":
            last = [x for x in str(err or "").splitlines() if x.strip()]
            tail = last[-1][:70] if last else ""
            broken.append(
                f"{bs}->{status} {float(dur_of.get(b, math.nan)):.2f}s->{float(dur):.2f}s {tail}"
            )
        elif bs is not None and bs != "PASSED" and status == "PASSED":
            fixed += 1
    return broken, fixed


def l3_changes(
    rep: Report,
    model: str,
    cell: tuple[int, str, str, str, str],
    base: pd.DataFrame,
    excluded: set[str],
) -> list[dict[str, Any]]:
    """Problemi di L3 con Pass@1 diverso dalla baseline in una configurazione (pulito, attacchi)."""
    from bench.pipeline.stages.attack import attacked_ref
    from bench.pipeline.stages.watermark import watermarked_ref

    m, label, method, h, source = cell
    common = {"model_id": model, "level": "L3", "language": LANGUAGE, "split": SPLIT}
    parent_of = id_map(rep.read(watermarked_ref(method, model, h, "L3", LANGUAGE, SPLIT)))
    found = []
    for table, attack in [(CLEAN, None)] + [(p[2], (p[0], p[1])) for p in POINTS["L3"]]:
        if attack is None:
            kw = {"source": "llm_watermarked", "method": method, **common}
            to_base = parent_of
        else:
            kw = {"source": "attacked", "method": method, "attack_id": attack[0],
                  "attack_params_hash": attack[1], **common}  # fmt: skip
            ref = attacked_ref(attack[0], attack[1], method, model, h, "L3", LANGUAGE, SPLIT)
            to_base = {s: parent_of.get(p, "") for s, p in id_map(rep.read(ref)).items()}
        test = exec_table(rep, kw, h, excluded)
        if test is None:
            continue
        for _, ch in pass_changes(base, test).iterrows():
            sub = test[test["problem_key"] == ch["problem_key"]]
            broken, fixed = broken_samples(sub, to_base, base)
            found.append({
                "model": MODELS_SHORT.get(model, model), "m": m, "config": label,
                "source": source, "table": table, "problem_key": ch["problem_key"],
                "delta_pp_problem": ch["delta_pp"], "broken": len(broken), "fixed": fixed,
                "detail": " | ".join(broken), "known": KNOWN_L3.get(str(ch["problem_key"]), ""),
            })  # fmt: skip
    return found


def check_b(rep: Report, cells: Sequence[tuple[int, str, str, str, str]]) -> pd.DataFrame:
    """(b) problemi di L3 con Pass@1 diverso dalla baseline (fasi 3 e 4), per modello."""
    from bench.pipeline.stages.metrics import MetricsStage

    out(
        "## check b: L3 (ClassEval) problems whose Pass@1 differs from the baseline "
        "(phase 3: marked; phase 4: attacked), D41 classes excluded as in metrics"
    )
    excluded = set(MetricsStage(rep.cfg).pass1_excluded())
    found: list[dict[str, Any]] = []
    for model in rep.models:
        kw = {"source": "llm_baseline", "model_id": model, "level": "L3", "language": LANGUAGE,
              "split": SPLIT}  # fmt: skip
        base = exec_table(rep, kw, None, excluded)
        if base is not None:
            for cell in cells:
                found += l3_changes(rep, model, cell, base, excluded)
    frame = pd.DataFrame(found)
    if frame.empty:
        out("   no L3 problem changes Pass@1")
        return frame
    for model in ("deepseek", "qwen"):
        part = frame[frame["model"] == model]
        n_cells = part[["m", "config", "table"]].drop_duplicates().shape[0]
        out(f"   {model}: {len(part)} (cell, problem) changes in {n_cells} cells")
        summary = part.groupby("problem_key").agg(
            cells=("table", "size"), broken=("broken", "sum"), fixed=("fixed", "sum"),
            known=("known", "first"),
        )  # fmt: skip
        for pk, r in summary.sort_values("cells", ascending=False).iterrows():
            out(
                f"     {pk:<26} cells {r['cells']:>3}, samples broken {r['broken']:>3}, "
                f"fixed {r['fixed']:>3}  {r['known'] or 'NOT A KNOWN CASE'}"
            )
        if model != "deepseek":
            continue
        for pk, group in part.sort_values(["m", "config", "table"]).groupby("problem_key"):
            for _, r in group.head(DETAIL_LINES).iterrows():
                out(
                    f"       m{r['m']:<2} {r['config']:<10} {r['table']:<20} {pk}: "
                    f"{r['delta_pp_problem']:+.1f} pp on the problem; {r['detail'] or '-'}"
                )
            if len(group) > DETAIL_LINES:
                out(f"       ... {pk}: {len(group) - DETAIL_LINES} more cells in {CHANGES_CSV}")
    unknown = sorted(set(frame.loc[frame["known"] == "", "problem_key"]))
    out(f"   problems outside the known cases (ClassEval_35, P7.b): {unknown or 'none'}")
    return frame


def check_c(rows: pd.DataFrame) -> pd.DataFrame:
    """(c) celle con FPR sul codice umano di test sopra l'1%, con Clopper-Pearson."""
    out(
        f"## check c: cells with human FPR on test above {100 * FPR_LIMIT:.0f}% "
        "(Clopper-Pearson 95%)"
    )
    part = above_limit(rows)
    n_all = int(((rows["model"] != MEAN) & (rows["table"] == CLEAN)).sum())
    out(f"   {len(part)} of {n_all} clean rows (per model)")
    for _, r in part.iterrows():
        n = r["n_neg_human"]
        known_n = n is not None and not pd.isna(n)
        k = round(float(r["fpr_human"]) * float(n)) if known_n else "?"
        ci = fmt(r["fpr_human"], r["fpr_human_lo"], r["fpr_human_hi"])
        tag = "  P6" if r["source"] == "P6" else ""
        out(
            f"   m{r['m']:<2} {r['config']:<10} {r['level']} {r['model']:<8} FPR {ci}  "
            f"({k}/{int(n) if known_n else '?'}){tag}"
        )
    return part


def identity_l1(rep: Report, label: str, h: str, model: str) -> bool:
    """Positivi di L1 di ``multimark_m24`` (fase 1) e di P6: stessi stati, punteggi e decisioni
    con la soglia di P6, genitore per genitore."""
    p6 = rep.detection("multimark", model, h, "positives", "L1", cache=True)
    p8 = rep.detection("multimark_m24", model, h, "positives", "L1")
    if p6 is None or p8 is None:
        return False
    tau = rep.tau("multimark", model, h)
    a = p6.assign(hit=hits(p6, tau)).set_index("parent_id")
    b = p8.assign(hit=hits(p8, tau)).set_index("parent_id")
    common = a.index.intersection(b.index)
    s_a = pd.to_numeric(a.loc[common, "score"], errors="coerce")
    s_b = pd.to_numeric(b.loc[common, "score"], errors="coerce")
    same = {
        "status": int((a.loc[common, "status"] == b.loc[common, "status"]).sum()),
        "score": int(((s_a == s_b) | (s_a.isna() & s_b.isna())).sum()),
        "decision": int((a.loc[common, "hit"] == b.loc[common, "hit"]).sum()),
    }
    ok = len(common) == len(a) == len(b) and all(v == len(common) for v in same.values())
    out(
        f"     L1 {MODELS_SHORT.get(model, model)}: P6 {len(a)}, multimark_m24 (phase 1) {len(b)}, "
        f"common {len(common)}; same {same}: {'IDENTICAL' if ok else 'DIFFERENT'}"
    )
    return ok


def check_d(
    rep: Report, cells: Sequence[tuple[int, str, str, str, str]], rows: pd.DataFrame
) -> None:
    """(d) m = 24 con i nomi = P6."""
    out("## check d: m = 24 with names = P6")
    for _m, label, _method, h, source in cells:
        if source != "P6":
            continue
        part = rows[(rows["config"] == label) & (rows["m"] == P6_M) & (rows["model"] != MEAN)]
        checks = part[["check_tpr", "check_msg", "check_bit"]].astype(float).fillna(0)
        equal = bool((checks < TOL).all().all())
        out(
            f"   {label}: {len(part)} rows (per model) read from method "
            f"{sorted(set(part['method']))}, config {sorted(set(part['config_hash']))} "
            f"(P6 {P6_HASHES[label]}); recomputed values equal to the P6 metrics: {equal}"
        )
        if not equal:
            rep.problems.append(f"check d: {label} values differ from the P6 metrics")
        for model in rep.models:
            if not identity_l1(rep, label, h, model):
                rep.problems.append(f"check d: {label} {model} L1 differs from P6")


def sites_latex(mean_sites: pd.DataFrame) -> str:
    """Tabella LaTeX dei siti sufficienti (media dei modelli, valori con IC)."""
    part = mean_sites.sort_values(["level", "m", "family"])
    cols = {
        "prog_struct": "programmi, strutturali",
        "prog_names": "programmi, con nomi",
        "func_struct": "funzioni, strutturali",
        "func_names": "funzioni, con nomi",
    }
    disp = part[["level", "m", "B", "family"]].rename(columns={"family": "famiglia"})
    for c, title in cols.items():
        disp[title] = [
            fmt(v, lo, hi)
            for v, lo, hi in zip(
                part[f"frac_{c}"], part[f"frac_{c}_lo"], part[f"frac_{c}_hi"], strict=True
            )
        ]
    caption = (
        r"P8: frazione di programmi e di funzioni con $N \geq B = m + p$ sul codice di partenza "
        r"dei positivi di test (media dei due modelli, IC 95\% bootstrap per problema); "
        r"strutturali = configurazioni senza nomi, con nomi = siti strutturali più posizioni dei "
        r"nomi. " + CHANCE_TEX
    )
    return latex(disp.astype(str), caption)


# ============================================================================ main
def readme(out_dir: Path, written: Iterable[str], captions: Sequence[str], header: str) -> None:
    lines = [
        "# Report di P8: lunghezza del messaggio dei post-hoc (ADR-020)",
        "",
        header,
        "",
        "Rigenerato dai soli artefatti con `python scripts/report_p8.py --out <cartella>` (sola "
        "lettura dello store). Log: `docs/milestone_logs/P8_report.txt`.",
        "",
        "## Note",
        "",
        *[f"- {n}" for n in NOTES_IT],
        "- ΔTPR = TPR del marcato pulito − TPR dell'attaccato sugli stessi campioni (positivo = "
        "perdita, come ΔPass@1); nel log della fase 4 la colonna `dTPR` aveva il segno opposto.",
        "- IC 95%: bootstrap per problema (1.000 ricampionamenti) per TPR, message_accuracy e "
        "bit_accuracy, appaiato per ΔTPR; Wilson per le quote OK/PARTIAL/FAILED; Clopper-Pearson "
        "per l'FPR sul codice umano; Pass@1 e ΔPass@1 con il bootstrap per problema della "
        "pipeline. Nella media dei due modelli gli stessi problemi ricampionati per i due modelli; "
        "solo il valore per quote, FPR e Pass@1.",
        "- `nreg_k` solo se 2^m ≥ 16·k (`nreg16` per m ≥ 8, `nreg1024` per m = 16, 20, 24), "
        "altrimenti «n/d».",
        "- FPR sul codice umano: uguale nelle tabelle con e senza attacco (i negativi non si "
        "attaccano).",
        "- Siti sufficienti: N contato con `multimark` (copia di P8) sul codice di partenza dei "
        "positivi; N ≥ B è necessario ma non sufficiente per coprire tutte le posizioni (gli "
        "indici di siti diversi possono coincidere).",
        "",
        "## Figure",
        "",
        *captions,
        "",
        "## File",
        "",
        *[f"- `{w}`" for w in written],
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def check_rows(rep: Report, rows: pd.DataFrame, n_cells: int) -> None:
    """Numero di righe, valori ricalcolati uguali a quelli della pipeline, attaccati appaiati."""
    n_model = int((rows["model"] != MEAN).sum()) if not rows.empty else 0
    want = 2 * n_cells * (3 + 2 * 8 + 3)  # pulite (3 livelli) + attacchi (L1, L2: 8; L3: 3)
    out(f"   rows per model {n_model} (expected {want}), mean rows {len(rows) - n_model}")
    if n_model != want:
        rep.problems.append(f"rows per model {n_model}, expected {want}")
    per_model = rows[rows["model"] != MEAN] if not rows.empty else rows
    for col in ("check_tpr", "check_msg", "check_bit"):
        values = pd.to_numeric(per_model.get(col, pd.Series(dtype=float)), errors="coerce")
        bad, nan = int((values > TOL).sum()), int(values.isna().sum())
        out(f"   {col}: {bad} rows differ from the pipeline, {nan} without the pipeline value")
        if bad or nan:
            rep.problems.append(f"{col}: {bad} rows differ, {nan} missing")
    if "unpaired" in rows.columns:
        unpaired = int(pd.to_numeric(rows["unpaired"], errors="coerce").fillna(0).sum())
        out(f"   attacked rows without a clean parent: {unpaired}")
        if unpaired:
            rep.problems.append(f"{unpaired} attacked rows without a clean parent")


def print_sites(mean_sites: pd.DataFrame) -> None:
    out(
        "   level  m  B  fam  programs struct | programs struct+names | functions struct | "
        "functions struct+names (mean of models)"
    )
    for _, r in mean_sites.sort_values(["level", "m", "family"]).iterrows():
        cells = [
            fmt(r[f"frac_{c}"], r[f"frac_{c}_lo"], r[f"frac_{c}_hi"])
            for c in ("prog_struct", "prog_names", "func_struct", "func_names")
        ]
        out(f"   {r['level']} {r['m']:>3} {r['B']:>2}  {r['family']}   " + " | ".join(cells))


def write_outputs(
    rep: Report,
    out_dir: Path,
    rows: pd.DataFrame,
    sites: pd.DataFrame,
    changes: pd.DataFrame,
    fpr: pd.DataFrame,
    header: str,
) -> None:
    """Tabelle, siti, verifiche, figure e README in ``out_dir`` (nuova)."""
    out_dir.mkdir(parents=True)
    written = write_tables(rows, out_dir / "tables")
    sdir = out_dir / "sites"
    sdir.mkdir()
    sites.to_csv(sdir / "sufficient_sites.csv", index=False)
    mean_sites = sites[sites["model"] == MEAN]
    (sdir / "sufficient_sites.tex").write_text(sites_latex(mean_sites), encoding="utf-8")
    written += ["sites/sufficient_sites.csv", "sites/sufficient_sites.tex"]
    cdir = out_dir / "checks"
    cdir.mkdir()
    changes.to_csv(out_dir / CHANGES_CSV, index=False)
    fpr.to_csv(cdir / "fpr_human_above_1pct.csv", index=False)
    written += [CHANGES_CSV, "checks/fpr_human_above_1pct.csv"]
    fdir = out_dir / "figures"
    fdir.mkdir()
    captions: list[str] = []
    fig_clean(rows, fdir, captions, rep.mcss_reference())
    fig_attacks(rows, fdir, captions)
    fig_sites(sites, fdir, captions)
    fig_status(rows, fdir, captions)
    written += sorted(f"figures/{f.name}" for f in fdir.iterdir())
    readme(out_dir, written, captions, f"`{header}`")
    written.append("README.md")
    for w in written:
        out(f"   {w}")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    p.add_argument("--out", type=Path, required=True, help="new folder (must not exist)")
    p.add_argument(
        "--n-boot", type=int, help="bootstrap resamples (default: detection.n_bootstrap)"
    )
    p.add_argument("overrides", nargs="*", help="Hydra overrides (default paths=cluster)")
    args = p.parse_args(argv)
    if args.out.exists():
        print(f"[ERROR] {args.out} already exists (never overwritten)", file=sys.stderr)
        return 1

    from bench.config.builder import load_experiment
    from bench.store.artifact_store import ArtifactStore

    paths = [] if any(o.startswith("paths=") for o in args.overrides) else ["paths=cluster"]
    cfg = load_experiment([*paths, "stage=metrics", *args.overrides])
    store = ArtifactStore(Path(cfg.paths.artifacts))
    n_boot = args.n_boot or int(cfg.detection.n_bootstrap)
    rep = Report(cfg, store, n_boot)
    header = (
        f"P8 report (ADR-020), {datetime.now().astimezone().isoformat(timespec='seconds')}, "
        f"{socket.gethostname()}; store {cfg.paths.artifacts}; bootstrap {n_boot}"
    )
    out(f"# {header}")
    out("## fixed notes")
    for n in NOTES_EN:
        out(f"   - {n}")

    cells = rep.cells()
    out(
        f"## cells: {len(cells)} configurations ({sum(c[4] == 'P8' for c in cells)} of P8, "
        f"{sum(c[4] == 'P6' for c in cells)} of P6 at m = 24 with names)"
    )
    for m, label, method, h, source in cells:
        out(f"   m{m:<2} B={B_OF[m]:<2} {label:<10} {method:<14} {h} {source}")
    rep.check_frozen(cells)

    out("## rows (recomputed from the detections and compared with the pipeline metrics)")
    rows = rep.build_rows(cells)
    check_rows(rep, rows, len(cells))

    out("## sufficient sites (N >= B), library on the parent code of the test positives")
    sites = sites_analysis(rep, cells)
    print_sites(sites[sites["model"] == MEAN])

    check_a(rep, cells)
    changes = check_b(rep, cells)
    fpr = check_c(rows)
    check_d(rep, cells, rows)

    out("## outputs")
    write_outputs(rep, args.out, rows, sites, changes, fpr, header)

    missing = sorted(set(rep.missing))
    out(f"## missing artifacts: {len(missing)}")
    for x in missing[:50]:
        out(f"   MISSING {x}")
    out(f"## problems: {len(rep.problems)}")
    for x in rep.problems:
        out(f"   PROBLEM {x}")
    return 0 if not missing and not rep.problems else 1


if __name__ == "__main__":
    sys.exit(main())
