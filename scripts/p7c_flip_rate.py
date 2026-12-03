"""P7.c(1): flip rate per canale dei post-hoc (PIPELINE di multimark v1.3.18 §5.8, tabella T5.7).

Uso (bench-core, qualunque nodo; sola lettura dello store, nessuna esecuzione):
    python scripts/p7c_flip_rate.py --check-sites                    # passo 0
    WMB_WRITE_ROOT=$WMB/p7c_flip_rate \
        python scripts/p7c_flip_rate.py --out $WMB/p7c_flip_rate     # flip rate
    python scripts/p7c_flip_rate.py --inspect                        # ispezione 3b-3d
    WMB_WRITE_ROOT=$WMB/p7c_t2_1_by_type_v2 \
        python scripts/p7c_flip_rate.py --by-type $WMB/p7c_t2_1_by_type_v2   # T2.1 per tipo

**T2.1 per tipo** (``--by-type``; P7.c(2), opzione 0; log ``P7c_t2_1_by_type.txt`` della prima
versione, ``P7c_t2_1_by_type_v2.txt`` di questa). Nelle celle T2.1 b = 1 di P6 su L1 test ogni
campione ``APPLIED`` ha ricevuto un solo tipo di regola, estratto fra quelli applicabili e
registrato in ``attack_detail["applied"]``: i campioni si raggruppano per tipo, senza celle nuove.

- Controlli (se uno non passa ci si ferma): celle presenti per le tre configurazioni e i due
  modelli; un solo tipo per ogni ``APPLIED``; somma per tipo = ``APPLIED``; TPR dell'intera cella
  uguale a quella di P6; vista congelata trovata; ogni ``APPLIED`` ha la rilevazione pulita del
  genitore; i voti ricalcolati con la libreria danno l'``agreement`` registrato nella rilevazione.
- Per tipo, configurazione e modello, più la media dei due modelli (``n`` della media = minimo dei
  due modelli): TPR del marcato pulito e dell'attaccato **sugli stessi campioni** con la soglia
  congelata e ΔTPR = pulita − attaccata, con bootstrap appaiato per problema (stessi
  ricampionamenti per le tre misure e per i modelli); flip per canale, ``flip_aligned``, spariti e
  comparsi; meno di :data:`FEW_SAMPLES` campioni = «pochi campioni». Per i tipi di
  :data:`SPLIT_MODELS` la tabella riporta anche i due modelli separati.
- Siti nuovi (presenti solo nella rilevazione attaccata): frazione dei loro voti che concorda con
  il bit atteso della parola di codice, ricalcolata con ``multimark`` (``build_layout``,
  ``read_votes``, ``encode``: gli stessi passi di ``detect``, sola lettura), con bootstrap per
  problema; per confronto la stessa frazione sui siti comuni. Intervallo che contiene 0,5 = i siti
  nuovi votano a caso.
- Limite (nel log): i sottoinsiemi cambiano da tipo a tipo, quindi le TPR attaccate per tipo non
  si confrontano fra loro; ΔTPR sugli stessi campioni e il flip per canale sì.

**Ispezione** (``--inspect``, log ``P7c_flip_rate_inspect.txt``; sola lettura, niente si scrive).
Per tre casi (T1.4 natural r = 1,0 su ``names`` su L1, L2 e L3; T1.5 k = 5 su ``names`` su L1;
T2.1 b = all su ``compare_dir`` su L1), in ogni cella, i voti comuni e i flip divisi fra gruppi
(funzione, canale) **allineati** (stesso numero di siti nelle due rilevazioni) e **spostati**
(numero diverso, quindi ranghi spostati), e fra modulo e funzioni; per Qwen pochi campioni con i
siti delle due rilevazioni e la diff fra marcato e attaccato.

**Passo 0, controllo dei siti** (``--check-sites``, log ``P7c_sites_check.txt``). Per ogni tabella
di rilevazione delle celle di test di P6 dei post-hoc (``mcss`` main, ``multimark`` prudent e
high_capacity dal record di congelamento; due modelli; python; L1, L2 e L3 = ClassEval): i
positivi puliti e ogni punto d'attacco calcolato in P6 (:data:`bench.chains.POSTHOC_ATTACKS` con
i punti di :data:`bench.chains.POSTHOC_POINTS`; su L1 T3.1 con la chiave k1 e con k2: il percorso
canonico è la v3, perché v1 e v2 sono state spostate con un suffisso da
``set_aside_t3_1_posthoc.py``). Per tabella: righe totali, righe con ``extra["sites"]`` non vuoto
(e quante di queste senza alcun voto non nullo), righe senza siti con il motivo (``FAILED`` con il
motivo del rilevatore, ``NOT_APPLICABLE``, altro). In fondo il riassunto.

**Flip rate** (``--out``, log ``P7c_flip_rate.txt``). Stesse celle, senza T3.1 con k2 (chiave
diversa da quella della rilevazione pulita).
- **Accoppiamento:** ogni attaccato con il marcato da cui deriva (``parent_id`` dell'attaccato =
  ``sample_id`` del positivo), nella stessa cella. Entrano solo gli attaccati ``APPLIED`` con siti
  in entrambe le rilevazioni; ``UNCHANGED``, ``TOOL_ERROR``, rilevazione pulita senza siti e
  rilevazione attaccata senza siti si contano a parte.
- **Identità del sito:** ``(fid_name, n_params, channel, rank)``, i primi quattro campi di ogni
  record di ``sites`` (``multimark.detect._site_records``); ``names`` e ``names_b1`` restano
  canali distinti. Le chiavi ripetute nello stesso campione si escludono dai due lati e si contano
  (``dup``).
- **Categorie per canale:** comuni con voto in entrambe (``flip`` = voti diversi / comuni con
  voto); comuni con un voto nullo (``erased`` / comuni); spariti (``gone`` / siti della pulita);
  comparsi (``new`` / siti dell'attaccata). Rapporti di somme sui siti. ``flip_aligned``: il
  flip dei soli gruppi (funzione, canale) con lo stesso numero di siti nelle due rilevazioni,
  dove i ranghi non si spostano (aggiunto dopo ``P7c_flip_rate_inspect.txt``; seconda tabella).
- **Intervalli:** bootstrap per problema (1.000 ricampionamenti, percentile 95 %), seme
  ``bootstrap_seed(global_seed, "flip_rate|<misura>", <cella>)``; nella media dei due modelli
  (T5.7) gli stessi ricampionamenti dei problemi per i due modelli.
- **Limiti (dichiarati nel log):** il rango è posizionale, quindi un attacco che aggiunge o toglie
  un sito dello stesso canale prima di un altro sposta i ranghi e lo spostamento conta come flip o
  come sparito e comparso; T4.1 ``rename=true`` rinomina le funzioni e cambia i fid, quindi i suoi
  siti risultano quasi tutti spariti e comparsi.
- **Controllo:** la pulita accoppiata con sé stessa dà 0 flip, 0 spariti, 0 comparsi.

Uscite in ``--out`` (cartella nuova o vuota; nessun file si sovrascrive): ``flip_rate_long.csv``
(tutte le celle, i due modelli e la loro media), ``T5_7_flip_rate.md`` e ``.tex`` (canale ×
attacco, media semplice dei due modelli, per configurazione e livello; ``flip`` e
``flip_aligned``), ``T5_7_heatmap_L1.png`` e
``.pdf`` (L1, un pannello per configurazione).
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LANGUAGE, SPLIT = "python", "test"
METHODS = ("mcss", "multimark")
LEVELS = ("L1", "L2", "L3")
REMARK_LEVEL = "L1"  # T3.1 dei post-hoc solo su L1 (P6)
UNEXPLAINED = ("OK_no_sites", "no_extra", "other_status")
VOTE = 5  # posizione del voto in un record di ``sites``


def out(line: str = "") -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


# ---------------------------------------------------------------------------- classificazione
def row_category(status: Any, extra_json: Any) -> tuple[str, bool]:
    """Categoria di una riga di rilevazione e se ha almeno un voto non nullo.

    Categorie: ``sites`` (lista ``sites`` non vuota); ``FAILED:<motivo>`` (motivo da ``reason``
    o ``error`` di ``extra``, ``unknown`` se manca); ``NOT_APPLICABLE``; senza motivo:
    ``OK_no_sites`` (stato ``OK`` ma nessun sito), ``no_extra`` (``extra_json`` vuoto o non
    leggibile con stato ``OK``), ``other_status`` (stato sconosciuto)."""
    try:
        extra = json.loads(extra_json) if isinstance(extra_json, str) and extra_json else None
    except json.JSONDecodeError:
        extra = None
    sites = (extra or {}).get("sites") if isinstance(extra, dict) else None
    if isinstance(sites, list) and sites:
        voted = any(isinstance(s, list) and len(s) > VOTE and s[VOTE] is not None for s in sites)
        return "sites", voted
    status = str(status)
    if status == "FAILED":
        reason = (extra or {}).get("reason") or (extra or {}).get("error") or "unknown"
        return f"FAILED:{str(reason).splitlines()[0][:60]}", False
    if status == "NOT_APPLICABLE":
        return "NOT_APPLICABLE", False
    if status == "OK":
        return ("OK_no_sites" if isinstance(extra, dict) else "no_extra"), False
    return "other_status", False


def count_table(table: Any) -> dict[str, Any]:
    """Conteggi di una tabella di rilevazione (colonne ``status`` ed ``extra_json``)."""
    cats: Counter[str] = Counter()
    no_votes = 0
    for status, extra in zip(table["status"], table["extra_json"], strict=True):
        cat, voted = row_category(status, extra)
        cats[cat] += 1
        no_votes += cat == "sites" and not voted
    return {"total": len(table), "sites": cats.pop("sites", 0), "no_votes": no_votes,
            "reasons": dict(cats)}  # fmt: skip


def unexplained(counts: dict[str, Any]) -> int:
    """Righe senza siti e senza motivo."""
    return sum(n for k, n in counts["reasons"].items() if k in UNEXPLAINED)


# ---------------------------------------------------------------------------- tabelle
@dataclass(frozen=True)
class Table:
    """Una tabella di rilevazione da controllare."""

    method: str
    label: str
    cfg_hash: str
    model_id: str
    level: str
    subject: str  # positives oppure attacked/<attacco>/<hash>
    point: str  # descrizione leggibile del punto d'attacco ("clean" per i positivi)
    key_id: str = "k1"
    attack_id: str = ""
    params_hash: str = ""
    params: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def name(self) -> str:
        key = "" if self.key_id == "k1" else f" [{self.key_id}]"
        return f"{self.method}/{self.label} {self.model_id} {self.level} {self.point}{key}"


def chosen(level: str, attack_id: str, params_hash: str) -> bool:
    """Punto calcolato in P6: su L1 tutti; su L2 e L3 quelli di ``POSTHOC_POINTS`` (un attacco
    senza punti elencati li tiene tutti, come le catene)."""
    from bench.chains import POSTHOC_POINTS

    if level == "L1":
        return True
    points = POSTHOC_POINTS.get(level, {}).get(attack_id)
    return points is None or params_hash in points


def tables(store: Any) -> list[Table]:
    """Tabelle di rilevazione delle celle di test di P6 dei post-hoc."""
    from bench.attacks.base import grid_attacks
    from bench.chains import POSTHOC_ATTACKS
    from bench.hpo.freeze import load_freeze
    from bench.pipeline.stages.attack import attacked_subject
    from bench.pipeline.stages.remark import ALT_KEY_ID, REMARK_ATTACK

    found: list[Table] = []
    for method in METHODS:
        record = load_freeze(store, method)
        if record is None:
            raise SystemExit(f"{method}: not frozen")
        for cell in record.cells:
            if cell.not_applicable or cell.config_hash is None or cell.language != LANGUAGE:
                continue
            base = (method, str(cell.label or "main"), cell.config_hash, cell.model_id)
            for level in LEVELS:
                found.append(Table(*base, level, "positives", "clean"))
                attacks = list(POSTHOC_ATTACKS[level])
                if level == REMARK_LEVEL:
                    attacks.append(REMARK_ATTACK)
                for attack_id in attacks:
                    for attack in grid_attacks(attack_id).values():
                        if not attack.supports(LANGUAGE):
                            continue
                        h = attack.params_hash(LANGUAGE)
                        if not chosen(level, attack_id, h):
                            continue
                        point = f"{attack_id} {json.dumps(attack.params, sort_keys=True)}"
                        subject = attacked_subject(attack_id, h)
                        found.append(
                            Table(*base, level, subject, point, "k1", attack_id, h, attack.params)
                        )
                        if attack_id == REMARK_ATTACK:
                            found.append(Table(*base, level, subject, point, ALT_KEY_ID))
    return found


def check_sites(store: Any) -> int:
    from bench.pipeline.stages.detect import detection_ref

    out("# 0. Sites available in the P6 test detections of the post-hoc methods (read only)")
    out("  columns: rows | with sites (of which without any vote) | without sites, by reason")
    missing: list[str] = []
    gaps: list[str] = []
    totals: Counter[str] = Counter()
    current = None
    for t in tables(store):
        head = (t.method, t.label, t.model_id, t.level)
        if head != current:
            current = head
            out(f"\n## {t.method}/{t.label} ({t.cfg_hash}) {t.model_id} {t.level}")
        ref = detection_ref(t.method, t.model_id, t.cfg_hash, t.subject, t.level, LANGUAGE,
                            SPLIT, t.key_id)  # fmt: skip
        if not store.exists(ref):
            missing.append(t.name())
            out(f"  {t.point:<58} MISSING TABLE {ref.path}")
            continue
        c = count_table(store.read_table(ref))
        totals["tables"] += 1
        totals["rows"] += c["total"]
        totals["sites"] += c["sites"]
        n_gap = unexplained(c)
        if n_gap:
            gaps.append(f"{t.name()}: {n_gap} rows {c['reasons']}")
        key = "" if t.key_id == "k1" else f" [{t.key_id}]"
        out(f"  {t.point + key:<58} {c['total']:>5} | {c['sites']:>5} ({c['no_votes']})"
            f" | {c['reasons'] or '-'}")  # fmt: skip
    out("\n# Summary")
    out(f"  tables read {totals['tables']}, rows {totals['rows']}, rows with sites"
        f" {totals['sites']}")  # fmt: skip
    out(f"  missing tables: {len(missing)}")
    for m in missing:
        out(f"    {m}")
    out(f"  tables with rows without sites and without reason: {len(gaps)}")
    for g in gaps:
        out(f"    {g}")
    return 0


# ---------------------------------------------------------------------------- flip rate
COUNTS = ("common", "voted", "flips", "erased", "clean_sites", "gone", "attacked_sites", "new",
          "dup", "voted_aligned", "flips_aligned")  # fmt: skip
RATIOS = {  # misura: (numeratore, denominatore)
    "flip": ("flips", "voted"),
    "erased": ("erased", "common"),
    "gone": ("gone", "clean_sites"),
    "new": ("new", "attacked_sites"),
    # solo i gruppi (funzione, canale) con lo stesso numero di siti nelle due rilevazioni, dove i
    # ranghi non si spostano (ispezione P7c_flip_rate_inspect.txt)
    "flip_aligned": ("flips_aligned", "voted_aligned"),
}
TABLE_VALUES = {"flip": "flip rate", "flip_aligned": "flip rate, aligned groups only"}
ALL_CHANNELS = "ALL"
PANEL_TITLES = {"main": "mcss (main)", "prudent": "multimark prudent",
                "high_capacity": "multimark high_capacity"}  # fmt: skip
DARK_CELL = 0.55  # sopra questo valore il testo nella cella è bianco
DROP_PARAMS = ("ruff_rules", "attacker", "batch_size", "max_new_tokens", "system_sha256")
# Punti della tabella T5.7 (piano approvato): (livello, attacco, parametri da contenere)
T5_7_POINTS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("L1", "T1.1", {}),
    ("L1", "T1.2", {}),
    ("L1", "T1.3", {"mode": "remove"}),
    ("L1", "T1.4", {"name_kind": "natural", "ratio": 1.0}),
    ("L1", "T1.4", {"name_kind": "random", "ratio": 0.5}),
    ("L1", "T1.5", {"k": 5}),
    ("L1", "T1.6", {"caps": "convert"}),
    ("L1", "T1.6", {"caps": "keep"}),
    ("L1", "T2.1", {"b": "all"}),
    (
        "L1",
        "T2.2",
        {"prompt_sha256": "84964623c2d2aefb9ca3de0d571417fdbe6e78b4a5a7027a3ba2ff34c3b39fe7"},
    ),
    (
        "L1",
        "T2.2",
        {"prompt_sha256": "d1aecc0e1f02d9dd816550044ab03d824a126c2cb2659be1570d3816ed1a9a5e"},
    ),
    ("L1", "T2.4", {"p": 0.5}),
    ("L1", "T2.5", {"n": 2, "position": "around"}),
    ("L1", "T3.1", {}),
    ("L1", "T4.1", {"rename": True}),
    ("L2", "T1.4", {"name_kind": "natural", "ratio": 1.0}),
    ("L2", "T1.4", {"name_kind": "random", "ratio": 0.5}),
    ("L2", "T1.5", {"k": 5}),
    ("L2", "T1.6", {"caps": "convert"}),
    ("L2", "T2.1", {"b": "all"}),
    ("L2", "T2.4", {"p": 0.5}),
    ("L2", "T2.5", {"n": 2, "position": "around"}),
    ("L2", "T4.1", {"rename": True}),
    ("L3", "T1.4", {"name_kind": "natural", "ratio": 1.0}),
    ("L3", "T1.6", {"caps": "convert"}),
    ("L3", "T2.5", {"n": 2, "position": "around"}),
)
T2_2_VARIANTS = {"84964623": "conservative", "d1aecc0e": "full_rewrite"}
LIMITS = (
    "rank is positional: an attack that adds or removes a site of the same channel before another"
    " shifts the ranks, and the shift counts as a flip or as gone + new",
    "flip_aligned keeps only the (function, channel) groups with the same number of sites in the"
    " two detections, where ranks do not move (a removal plus an addition still looks aligned)",
    "T4.1 rename=true is rename_locals: the fids do not change; the names sites of renamed locals"
    " disappear (corrected after P7c_flip_rate.txt, docs/deviations.md P7.c)",
)


def short_point(attack_id: str, params: dict[str, Any]) -> str:
    """Etichetta breve di un punto d'attacco (senza le regole di ruff e i campi fissi di T2.2)."""
    kept: dict[str, Any] = {k: v for k, v in params.items() if k not in DROP_PARAMS}
    if attack_id == "T3.1":  # il prompt di T3.1 non è una variante di T2.2: solo l'attacco
        return attack_id
    sha = kept.pop("prompt_sha256", None)
    if sha is not None:
        kept["variant"] = T2_2_VARIANTS.get(str(sha)[:8], str(sha)[:8])
    kept.pop("key_id", None)
    body = " ".join(f"{k}={v}" for k, v in sorted(kept.items()))
    return f"{attack_id} {body}".strip()


def in_t5_7(level: str, attack_id: str, params: dict[str, Any]) -> bool:
    return any(
        lv == level and a == attack_id and match.items() <= params.items()
        for lv, a, match in T5_7_POINTS
    )


def site_map(sites: Any) -> tuple[dict[tuple[Any, ...], Any], set[tuple[Any, ...]]]:
    """Voto per chiave ``(fid_name, n_params, channel, rank)`` e chiavi ripetute."""
    votes: dict[tuple[Any, ...], Any] = {}
    dups: set[tuple[Any, ...]] = set()
    for s in sites or []:
        key = (str(s[0]), int(s[1]), str(s[2]), int(s[3]))
        if key in votes:
            dups.add(key)
        votes[key] = s[VOTE] if len(s) > VOTE else None
    return votes, dups


def compare_sites(clean: Any, attacked: Any) -> dict[str, np.ndarray]:
    """Conteggi :data:`COUNTS` per canale fra le due rilevazioni di un campione."""
    a, da = site_map(clean)
    b, db = site_map(attacked)
    dups = da | db
    out: dict[str, np.ndarray] = {}

    def row(channel: str) -> np.ndarray:
        return out.setdefault(channel, np.zeros(len(COUNTS), dtype=np.int64))

    idx = {name: i for i, name in enumerate(COUNTS)}
    sizes_a = Counter(k[:3] for k in a if k not in dups)
    sizes_b = Counter(k[:3] for k in b if k not in dups)
    for key in dups:
        row(key[2])[idx["dup"]] += 1
    for key, vote in a.items():
        if key in dups:
            continue
        r = row(key[2])
        r[idx["clean_sites"]] += 1
        if key not in b:
            r[idx["gone"]] += 1
            continue
        r[idx["common"]] += 1
        other = b[key]
        if vote is None or other is None:
            r[idx["erased"]] += 1
        else:
            r[idx["voted"]] += 1
            r[idx["flips"]] += int(vote != other)
            if sizes_a[key[:3]] == sizes_b[key[:3]]:
                r[idx["voted_aligned"]] += 1
                r[idx["flips_aligned"]] += int(vote != other)
    for key in b:
        if key in dups:
            continue
        r = row(key[2])
        r[idx["attacked_sites"]] += 1
        r[idx["new"]] += int(key not in a)
    return out


def parse_sites(extra_json: Any) -> list[Any] | None:
    """Lista ``sites`` di una riga (``None`` se manca o è vuota)."""
    if not isinstance(extra_json, str) or not extra_json:
        return None
    try:
        sites = json.loads(extra_json).get("sites")
    except (json.JSONDecodeError, AttributeError):
        return None
    return sites if isinstance(sites, list) and sites else None


def pair_counts(
    clean: pd.DataFrame, attacked: pd.DataFrame, status: dict[str, str] | None
) -> tuple[dict[tuple[str, str], np.ndarray], Counter[str]]:
    """Conteggi per (problema, canale) e stati delle coppie di una cella.

    ``clean``: ``sample_id``, ``problem_key``, ``sites``; ``attacked``: ``sample_id``,
    ``parent_id``, ``sites``; ``status``: ``attack_status`` per ``sample_id`` dell'attaccato
    (``None`` = tutti ``APPLIED``, per il controllo della pulita con sé stessa)."""
    base = clean.set_index("sample_id")
    per: dict[tuple[str, str], np.ndarray] = {}
    states: Counter[str] = Counter()
    for sid, parent, sites in zip(
        attacked["sample_id"], attacked["parent_id"], attacked["sites"], strict=True
    ):
        st = "APPLIED" if status is None else str(status.get(sid, "missing"))
        if st != "APPLIED":
            states[st] += 1
            continue
        if parent not in base.index:
            states["parent_missing"] += 1
            continue
        ref = base.loc[parent]
        if ref["sites"] is None:
            states["clean_no_sites"] += 1
            continue
        if sites is None:
            states["attacked_no_sites"] += 1
            continue
        states["used"] += 1
        for channel, row in compare_sites(ref["sites"], sites).items():
            key = (str(ref["problem_key"]), channel)
            per[key] = per.get(key, 0) + row
    return per, states


def ratio_ci(
    num: np.ndarray, den: np.ndarray, seed: int, n_boot: int, alpha: float = 0.05
) -> tuple[float, float, float]:
    """Media sui modelli (righe) di ``sum(num) / sum(den)`` con bootstrap per problema (colonne):
    gli stessi ricampionamenti dei problemi per tutte le righe."""
    num = np.atleast_2d(np.asarray(num, dtype=float))
    den = np.atleast_2d(np.asarray(den, dtype=float))

    def mean_ratio(n: np.ndarray, d: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(d > 0, n / np.where(d > 0, d, 1), np.nan)
        valid = ~np.isnan(r)
        total = np.where(valid, r, 0).sum(axis=0)
        count = valid.sum(axis=0)
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    value = float(mean_ratio(num.sum(axis=1, keepdims=True), den.sum(axis=1, keepdims=True))[0])
    if np.isnan(value) or num.shape[1] == 0:
        return value, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, num.shape[1], (n_boot, num.shape[1]))
    boot = mean_ratio(num[:, picks].sum(axis=2), den[:, picks].sum(axis=2))
    boot = boot[~np.isnan(boot)]
    if boot.size == 0:
        return value, float("nan"), float("nan")
    low, high = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return value, float(low), float(high)


def with_all(per: dict[tuple[str, str], np.ndarray]) -> dict[tuple[str, str], np.ndarray]:
    """Aggiunge il canale :data:`ALL_CHANNELS` (somma dei canali) per problema."""
    total = dict(per)
    for (problem, _), row in per.items():
        key = (problem, ALL_CHANNELS)
        total[key] = total.get(key, 0) + row
    return total


def matrices(
    pers: list[dict[tuple[str, str], np.ndarray]], channel: str, problems: list[str]
) -> np.ndarray:
    """Matrice modelli × problemi × :data:`COUNTS` di un canale."""
    zero = np.zeros(len(COUNTS), dtype=np.int64)
    return np.array([[per.get((p, channel), zero) for p in problems] for per in pers])


def load_detection(store: Any, t: Table) -> pd.DataFrame:
    from bench.pipeline.stages.detect import detection_ref

    ref = detection_ref(t.method, t.model_id, t.cfg_hash, t.subject, t.level, LANGUAGE, SPLIT,
                        t.key_id)  # fmt: skip
    table = store.read_table(ref)
    keep = ("sample_id", "parent_id", "problem_key", "score", "status", "embed_status")
    cols = [c for c in keep if c in table.columns]
    df = table[cols].copy()
    df["sites"] = [parse_sites(x) for x in table["extra_json"]]
    df["agreement"] = [extra_field(x, "agreement") for x in table["extra_json"]]
    return df


def extra_field(extra_json: Any, name: str) -> Any:
    """Un campo di ``extra_json`` (``None`` se manca o non si legge)."""
    if not isinstance(extra_json, str) or not extra_json:
        return None
    try:
        return json.loads(extra_json).get(name)
    except (json.JSONDecodeError, AttributeError):
        return None


def attack_status(store: Any, t: Table) -> dict[str, str]:
    from bench.pipeline.stages.attack import attacked_ref

    ref = attacked_ref(t.attack_id, t.params_hash, t.method, t.model_id, t.cfg_hash, t.level,
                       LANGUAGE, SPLIT)  # fmt: skip
    table = store.read_table(ref)
    return dict(zip(table["sample_id"], table["attack_status"].astype(str), strict=True))


def fmt_ci(v: float, lo: float, hi: float) -> str:
    if np.isnan(v):
        return "-"
    return f"{v:.3f} [{lo:.3f}; {hi:.3f}]" if not np.isnan(lo) else f"{v:.3f}"


def flip_rate(store: Any, cfg: Any, out_dir: Path) -> int:
    from bench.metrics.uncertainty import bootstrap_seed

    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty: nothing is overwritten")
    root = os.environ.get("WMB_WRITE_ROOT")
    if not root or not out_dir.resolve().is_relative_to(Path(root).resolve()):
        raise SystemExit("WMB_WRITE_ROOT must be set and contain --out")
    n_boot = int(cfg.detection.n_bootstrap)
    seed0 = int(cfg.global_seed)
    out("# P7.c(1) flip rate per channel (PIPELINE v1.3.18 §5.8, T5.7; read only)")
    out(f"  bootstrap per problem, {n_boot} resamples, 95% percentile; global_seed {seed0}")
    for lim in LIMITS:
        out(f"  LIMIT: {lim}")
    out("  per channel: flip = changed votes / common voted sites; erased = common with a null"
        " vote / common; gone = / clean sites; new = / attacked sites; dup = repeated keys"
        " excluded")  # fmt: skip
    groups: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    clean_cache: dict[tuple[str, str, str, str], pd.DataFrame] = {}
    for t in tables(store):
        if t.subject == "positives" or t.key_id != "k1":
            continue
        cell = (t.method, t.label, t.cfg_hash, t.level)
        ck = (*cell[:3], t.model_id, t.level)
        if ck not in clean_cache:
            clean_t = Table(
                t.method, t.label, t.cfg_hash, t.model_id, t.level, "positives", "clean"
            )
            clean_cache.clear()
            clean_cache[ck] = load_detection(store, clean_t)
            clean = clean_cache[ck]
            per, st = pair_counts(clean, clean.assign(parent_id=clean["sample_id"]), None)
            bad = sum(
                int(r[COUNTS.index(k)]) for r in per.values() for k in ("flips", "gone", "new")
            )
            out(f"\n## {t.method}/{t.label} ({t.cfg_hash}) {t.model_id} {t.level}")
            out(f"  self-check clean vs clean: pairs {st['used']}  flips+gone+new {bad}"
                f" -> {'OK' if bad == 0 else 'FAIL'}")  # fmt: skip
        clean = clean_cache[ck]
        att = load_detection(store, t)
        per, st = pair_counts(clean, att, attack_status(store, t))
        label = short_point(t.attack_id, t.params)
        out(f"  {label}: {dict(sorted(st.items()))}")
        per = with_all(per)
        g = groups.setdefault(
            (*cell, t.params_hash, label),
            {"attack_id": t.attack_id, "params": t.params, "models": {}, "states": {}},
        )
        g["models"][t.model_id] = per
        g["states"][t.model_id] = st
        channels = sorted({c for _, c in per}, key=lambda c: (c == ALL_CHANNELS, c))
        problems = sorted({p for p, _ in per})
        for channel in channels:
            m = matrices([per], channel, problems)[0]
            sums = m.sum(axis=0)
            parts = []
            for name, (a, b) in RATIOS.items():
                key = f"{t.method}/{t.label}|{t.level}|{t.params_hash}|{channel}|{t.model_id}"
                v = ratio_ci(m[:, COUNTS.index(a)], m[:, COUNTS.index(b)],
                             bootstrap_seed(seed0, f"flip_rate|{name}", key), n_boot)  # fmt: skip
                parts.append(f"{name} {fmt_ci(*v)}")
            out(f"    {channel:<16} " + "  ".join(parts)
                + f"  (voted {sums[COUNTS.index('voted')]},"
                f" clean {sums[COUNTS.index('clean_sites')]},"
                f" dup {sums[COUNTS.index('dup')]})")  # fmt: skip
    rows = mean_rows(groups, seed0, n_boot, bootstrap_seed)
    write_outputs(rows, out_dir)
    return 0


def mean_rows(
    groups: dict[tuple[str, str, str, str, str], dict[str, Any]],
    seed0: int,
    n_boot: int,
    seed_fn: Any,
) -> pd.DataFrame:
    """Righe lunghe: per cella, punto e canale i due modelli e la loro media semplice (stessi
    ricampionamenti dei problemi)."""
    rows: list[dict[str, Any]] = []
    for (method, label, cfg_hash, level, params_hash, point), g in groups.items():
        models = sorted(g["models"])
        pers = [g["models"][m] for m in models]
        problems = sorted({p for per in pers for p, _ in per})
        channels = sorted({c for per in pers for _, c in per})
        for channel in channels:
            mat = matrices(pers, channel, problems)
            key = f"{method}/{label}|{level}|{params_hash}|{channel}|mean"
            for which, idx in [
                *[(m, [i]) for i, m in enumerate(models)],
                ("mean", list(range(len(models)))),
            ]:
                row: dict[str, Any] = {
                    "method": method, "config": label, "config_hash": cfg_hash, "level": level,
                    "attack_id": g["attack_id"], "params_hash": params_hash, "point": point,
                    "t5_7": in_t5_7(level, g["attack_id"], g["params"]), "channel": channel,
                    "model": which,
                }  # fmt: skip
                sums = mat[idx].sum(axis=(0, 1))
                row.update({c: int(sums[i]) for i, c in enumerate(COUNTS)})
                for name, (a, b) in RATIOS.items():
                    sub = mat[idx]
                    seed = seed_fn(seed0, f"flip_rate|{name}", key)
                    v, lo, hi = ratio_ci(
                        sub[:, :, COUNTS.index(a)], sub[:, :, COUNTS.index(b)], seed, n_boot
                    )
                    row.update({name: v, f"{name}_lo": lo, f"{name}_hi": hi})
                rows.append(row)
    return pd.DataFrame(rows)


def t5_7_tables(rows: pd.DataFrame, value: str = "flip") -> dict[tuple[str, str], pd.DataFrame]:
    """Canale × attacco (``value``, media dei due modelli) per (configurazione, livello)."""
    sel = rows[(rows["model"] == "mean") & rows["t5_7"]]
    order = {p: i for i, p in enumerate(dict.fromkeys(sel["point"]))}
    tabs: dict[tuple[str, str], pd.DataFrame] = {}
    for (cfg, level), g in sel.groupby(["config", "level"], sort=False):
        pivot = g.pivot_table(index="channel", columns="point", values=value, aggfunc="first")
        pivot = pivot[sorted(pivot.columns, key=lambda p: order[p])]
        idx = sorted(pivot.index, key=lambda c: (c == ALL_CHANNELS, c))
        tabs[(str(cfg), str(level))] = pivot.loc[idx]
    return tabs


def md_table(tab: pd.DataFrame) -> str:
    """Tabella Markdown (senza ``tabulate``, che non è nell'ambiente bench-core)."""
    head = ["channel", *map(str, tab.columns)]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for channel, row in tab.iterrows():
        cells = ["-" if pd.isna(v) else f"{v:.3f}" for v in row]
        lines.append("| " + " | ".join([str(channel), *cells]) + " |")
    return "\n".join(lines)


def write_outputs(rows: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = ("flip_rate_long.csv", "T5_7_flip_rate.md", "T5_7_flip_rate.tex",
             "T5_7_heatmap_L1.png", "T5_7_heatmap_L1.pdf")  # fmt: skip
    targets = [out_dir / n for n in names]
    if any(p.exists() for p in targets):
        raise SystemExit("an output file exists: nothing is overwritten")
    rows.to_csv(targets[0], index=False)
    md: list[str] = []
    tex: list[str] = []
    for value, caption in TABLE_VALUES.items():
        tabs_v = t5_7_tables(rows, value)
        out(f"\n# T5.7 ({value}): {caption}, channel x attack (mean of the two models)")
        md += [f"# {caption}", ""]
        for (cfg, level), tab in tabs_v.items():
            title = f"{cfg} {level} ({value})"
            md += [f"## {title}", "", md_table(tab), ""]
            tex += [f"% {title}", tab.to_latex(float_format="%.3f", na_rep="--"), ""]
            out(f"\n## {title}")
            out(tab.to_string(float_format=lambda v: f"{v:.3f}", na_rep="-"))
    tabs = t5_7_tables(rows)
    targets[1].write_text("\n".join(md), encoding="utf-8")
    targets[2].write_text("\n".join(tex), encoding="utf-8")
    heatmap({k[0]: v for k, v in tabs.items() if k[1] == "L1"}, targets[3], targets[4])
    out("\n# Outputs")
    for p in targets:
        out(f"  {p}")


def heatmap(tabs: dict[str, pd.DataFrame], png: Path, pdf: Path) -> None:
    """Heatmap di L1, un pannello per configurazione; rampa blu sequenziale, valori nelle celle,
    celle senza dato in grigio."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ramp = ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    cmap = LinearSegmentedColormap.from_list("seq_blue", ramp)
    cmap = cmap.with_extremes(bad="#e6e6e6")
    names = list(tabs)
    columns = list(dict.fromkeys(c for t in tabs.values() for c in t.columns))
    tabs = {n: t.reindex(columns=columns) for n, t in tabs.items()}
    width = len(columns) * 0.62 + 2.5
    heights = [len(tabs[n].index) for n in names]
    fig, axes = plt.subplots(len(names), 1, figsize=(width, 0.42 * sum(heights) + 1.6 * len(names)),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)  # fmt: skip
    image = None
    for k, (ax, name) in enumerate(zip(axes[:, 0], names, strict=True)):
        tab = tabs[name]
        data = tab.to_numpy(dtype=float)
        image = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(tab.columns)), tab.columns, rotation=40, ha="right", fontsize=8)
        ax.tick_params(length=0, labelbottom=k == len(names) - 1)
        ax.set_yticks(range(len(tab.index)), tab.index, fontsize=8)
        ax.set_title(PANEL_TITLES.get(name, name), fontsize=10, loc="left")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(tab.columns)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(tab.index)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        for (i, j), v in np.ndenumerate(data):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > DARK_CELL else "#1a1a1a")  # fmt: skip
    if image is not None:
        fig.colorbar(image, ax=axes[:, 0].tolist(), shrink=0.6, label="flip rate (L1)")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------- ispezione
# Casi dell'ispezione (3b, 3c, 3d del commento al log): (nome, livelli, attacco, parametri,
# canali). Per 3b anche L1 e L3 come confronto.
INSPECT_CASES: tuple[tuple[str, tuple[str, ...], str, dict[str, Any], tuple[str, ...]], ...] = (
    ("3b", ("L1", "L2", "L3"), "T1.4", {"name_kind": "natural", "ratio": 1.0},
     ("names", "names_b1")),
    ("3c", ("L1",), "T1.5", {"k": 5}, ("names", "names_b1")),
    ("3d", ("L1",), "T2.1", {"b": "all"}, ("compare_dir",)),
)  # fmt: skip
SPLIT_COUNTS = ("voted_aligned", "flips_aligned", "voted_shifted", "flips_shifted",
                "voted_module", "flips_module", "voted_function", "flips_function",
                "groups_aligned", "groups_shifted")  # fmt: skip
SAMPLES_PER_CONFIG = 3
SAMPLE_DIFF_LINES = 40


def site_groups(sites: Any, channels: Sequence[str]) -> dict[tuple[str, int, str], dict[int, Any]]:
    """Siti dei canali scelti per (fid_name, n_params, canale): rango → (letto, voto)."""
    groups: dict[tuple[str, int, str], dict[int, Any]] = {}
    for s in sites or []:
        if str(s[2]) in channels:
            read = s[4] if len(s) > VOTE else None
            vote = s[VOTE] if len(s) > VOTE else None
            groups.setdefault((str(s[0]), int(s[1]), str(s[2])), {})[int(s[3])] = (read, vote)
    return groups


def split_flips(clean: Any, attacked: Any, channels: Sequence[str]) -> Counter[str]:
    """Voti comuni e flip divisi fra gruppi (funzione, canale) **allineati** (stesso numero di
    siti nelle due rilevazioni: lo stesso rango è con buona probabilità lo stesso costrutto) e
    **spostati** (numero diverso: un sito aggiunto o tolto sposta i ranghi successivi), e fra
    unità di modulo (fid ``("", 0)``) e funzioni."""
    a = site_groups(clean, channels)
    b = site_groups(attacked, channels)
    c: Counter[str] = Counter()
    for key in a.keys() | b.keys():
        ga, gb = a.get(key, {}), b.get(key, {})
        tag = "aligned" if len(ga) == len(gb) else "shifted"
        unit = "module" if key[:2] == ("", 0) else "function"
        c[f"groups_{tag}"] += 1
        for rank, (_, vote) in ga.items():
            other = gb.get(rank, (None, None))[1]
            if vote is None or other is None:
                continue
            flip = int(vote != other)
            for t in (tag, unit):
                c[f"voted_{t}"] += 1
                c[f"flips_{t}"] += flip
    return c


def show_groups(clean: Any, attacked: Any, channels: Sequence[str]) -> list[str]:
    """Righe dei gruppi con flip o con numero di siti cambiato: (rango, letto, voto) per lato."""
    a = site_groups(clean, channels)
    b = site_groups(attacked, channels)
    lines = []
    for key in sorted(a.keys() | b.keys()):
        ga, gb = a.get(key, {}), b.get(key, {})
        flips = [r for r, (_, v) in ga.items() if r in gb and v is not None
                 and gb[r][1] is not None and v != gb[r][1]]  # fmt: skip
        if not flips and len(ga) == len(gb):
            continue
        tag = "aligned" if len(ga) == len(gb) else f"shifted {len(ga)}->{len(gb)}"
        fid = "<module>" if key[:2] == ("", 0) else f"{key[0]}/{key[1]}"
        lines.append(f"      {fid} {key[2]} [{tag}] flipped ranks {sorted(flips)}")
        lines.append(f"        clean    {[(r, *ga[r]) for r in sorted(ga)]}")
        lines.append(f"        attacked {[(r, *gb[r]) for r in sorted(gb)]}")
    return lines


def ratio(c: Counter[str], tag: str) -> str:
    v = c[f"voted_{tag}"]
    return f"{c[f'flips_{tag}'] / v:.3f} ({c[f'flips_{tag}']}/{v})" if v else "- (0/0)"


def inspect(store: Any) -> int:
    """Ispezione dei punti 3b-3d: spostamento dei ranghi contro voti cambiati sullo stesso
    costrutto, su tutta la cella e su pochi campioni con il codice."""
    from bench.pipeline.stages.attack import attacked_ref
    from bench.pipeline.stages.watermark import watermarked_ref

    out("# P7.c(1) inspection of 3b-3d: rank shift vs votes changed on the same construct")
    out("  aligned = same number of sites of the channel in the function on both sides (same rank"
        " is very likely the same construct; a removal plus an addition would still look aligned);"
        " shifted = different number (ranks after the change move)."
        " module = fid ('', 0).")  # fmt: skip
    all_tables = tables(store)
    for name, levels, attack_id, match, channels in INSPECT_CASES:
        out(f"\n# {name}: {attack_id} {match} on {list(channels)}, levels {list(levels)}")
        for t in all_tables:
            if (t.level not in levels or t.attack_id != attack_id or t.key_id != "k1"
                    or not match.items() <= t.params.items()):  # fmt: skip
                continue
            clean_t = Table(
                t.method, t.label, t.cfg_hash, t.model_id, t.level, "positives", "clean"
            )
            clean = load_detection(store, clean_t).set_index("sample_id")
            att = load_detection(store, t)
            status = attack_status(store, t)
            total: Counter[str] = Counter()
            flagged: list[tuple[str, str, Counter[str]]] = []
            for sid, parent, sites in zip(att["sample_id"], att["parent_id"], att["sites"],
                                          strict=True):  # fmt: skip
                if status.get(sid) != "APPLIED" or parent not in clean.index or sites is None:
                    continue
                ref = clean.at[parent, "sites"]
                if ref is None:
                    continue
                c = split_flips(ref, sites, channels)
                total.update(c)
                if c["flips_aligned"] + c["flips_shifted"]:
                    flagged.append((str(sid), str(parent), c))
            fl = total["flips_aligned"] + total["flips_shifted"]
            share = f"{total['flips_shifted'] / fl:.2f}" if fl else "-"
            out(f"\n## {t.method}/{t.label} {t.model_id} {t.level}")
            out(f"  all: flip aligned {ratio(total, 'aligned')}  shifted {ratio(total, 'shifted')}"
                f"  | module {ratio(total, 'module')}  function {ratio(total, 'function')}"
                f"  | groups aligned {total['groups_aligned']} shifted {total['groups_shifted']}"
                f"  | share of flips in shifted groups {share}")  # fmt: skip
            if t.model_id != "qwen25_coder_7b" or not flagged:
                continue
            picks = sample_picks(flagged)
            codes_m = store.read_table(watermarked_ref(t.method, t.model_id, t.cfg_hash, t.level,
                                                       LANGUAGE, SPLIT))  # fmt: skip
            codes_a = store.read_table(attacked_ref(t.attack_id, t.params_hash, t.method,
                                                    t.model_id, t.cfg_hash, t.level, LANGUAGE,
                                                    SPLIT))  # fmt: skip
            code_m = dict(zip(codes_m["sample_id"], codes_m["code"], strict=True))
            att_sites = dict(zip(att["sample_id"], att["sites"], strict=True))
            code_a = dict(zip(codes_a["sample_id"], codes_a["code"], strict=True))
            for sid, parent, c in picks:
                out(f"    sample {sid[:12]} (marked {parent[:12]}): aligned"
                    f" {c['flips_aligned']}/{c['voted_aligned']} shifted"
                    f" {c['flips_shifted']}/{c['voted_shifted']}")  # fmt: skip
                for line in show_groups(clean.at[parent, "sites"], att_sites[sid], channels):
                    out(line)
                diff = list(difflib.unified_diff(str(code_m.get(parent, "")).splitlines(),
                                                 str(code_a.get(sid, "")).splitlines(), "marked",
                                                 "attacked", lineterm="", n=0))  # fmt: skip
                for line in diff[:SAMPLE_DIFF_LINES]:
                    out(f"      | {line}")
                if len(diff) > SAMPLE_DIFF_LINES:
                    out(f"      | ... ({len(diff) - SAMPLE_DIFF_LINES} more diff lines)")
    return 0


def sample_picks(
    flagged: list[tuple[str, str, Counter[str]]],
) -> list[tuple[str, str, Counter[str]]]:
    """Campioni deterministici (ordine di ``sample_id``): fino a due con flip in gruppi spostati e
    uno con flip in gruppi allineati, poi altri fino a :data:`SAMPLES_PER_CONFIG`."""
    flagged = sorted(flagged, key=lambda x: x[0])
    shifted = [f for f in flagged if f[2]["flips_shifted"]][:2]
    aligned = [f for f in flagged if f[2]["flips_aligned"] and f not in shifted][:1]
    picks = shifted + aligned
    picks += [f for f in flagged if f not in picks][: SAMPLES_PER_CONFIG - len(picks)]
    return picks


# ---------------------------------------------------------------------------- T2.1 per tipo
BY_TYPE_ATTACK, BY_TYPE_LEVEL, BY_TYPE_B = "T2.1", "L1", 1
FEW_SAMPLES = 30
FEW_MARK = "*"
SAME_TPR = 1e-9  # TPR dell'intera cella uguale a quella di P6
SPLIT_MODELS = ("ruff:inline-immediately-returned-variable",)  # i due modelli anche in tabella
TPR_MEASURES = ("tpr_clean", "tpr_attacked", "delta_tpr")
CHANCE = 0.5
BY_TYPE_LIMIT = (
    "the sample subsets change from type to type (a type is drawn among those applicable to the"
    " sample), so the attacked TPRs of different types are not directly comparable; delta_tpr ="
    " clean - attacked on the same samples (same frozen threshold, paired bootstrap per problem)"
    " is, and so is the flip per channel"
)
MEAN_N_NOTE = "n of the 'mean' rows = minimum of the two models"
BY_TYPE_FILES = (
    "t2_1_by_type_long.csv", "t2_1_by_type_tpr.csv", "t2_1_by_type_new_sites.csv",
    "T2_1_by_type_flip_aligned.md", "T2_1_by_type_flip_aligned.tex", "T2_1_by_type_tpr.md",
    "T2_1_by_type_tpr.tex",
)  # fmt: skip
LIBRARY = Path(__file__).resolve().parent.parent / "third_party" / "multimark"
AGREE_COUNTS = ("new_votes", "new_agree", "common_votes", "common_agree")


def applied_type(detail_json: Any) -> str | None:
    """Tipo applicato (``attack_detail["applied"]``) se è uno solo, altrimenti ``None``."""
    try:
        applied = json.loads(detail_json).get("applied") if isinstance(detail_json, str) else None
    except (json.JSONDecodeError, AttributeError):
        return None
    return str(applied[0]) if isinstance(applied, list) and len(applied) == 1 else None


def hits(table: pd.DataFrame, threshold: float) -> np.ndarray:
    """Decisioni della fase ``metrics`` (``bench.metrics.calibration.detected``)."""
    from bench.metrics.calibration import detected

    return np.array([
        detected(None if pd.isna(sc) else float(sc), str(st),
                 None if pd.isna(e) else str(e), threshold)
        for sc, st, e in zip(pd.to_numeric(table["score"], errors="coerce"), table["status"],
                             table.get("embed_status", pd.Series([None] * len(table))),
                             strict=True)
    ], dtype=bool)  # fmt: skip


def per_problem(problems: Sequence[str], values: np.ndarray, order: list[str]) -> np.ndarray:
    """Matrice 2 × problemi: somma dei valori e numero di campioni per problema."""
    pos = {p: i for i, p in enumerate(order)}
    out_m = np.zeros((2, len(order)))
    for p, v in zip(problems, values, strict=True):
        out_m[0, pos[p]] += float(v)
        out_m[1, pos[p]] += 1
    return out_m


# ------------------------------------------------------------ voti contro il bit atteso
def library_config(adapter: Any, hp: dict[str, Any]) -> tuple[Any, int]:
    """``Config`` della libreria e chiave k1 come le costruisce lo shim (``shim_base.setup``)."""
    try:
        from multimark.config import Config
    except ImportError:
        sys.path.insert(0, str(LIBRARY))
        from multimark.config import Config
    native = dict(adapter.to_native_hparams(hp))
    seed = int(native.pop("registry_seed"))
    native = {k: v for k, v in native.items() if not k.startswith("names_neural_")}
    return Config(registry_seed=seed, **native), int(adapter.key("k1"))


def vote_agreement(
    code: str, expected: str, key: int, lib_cfg: Any
) -> tuple[dict[tuple, int], float] | None:
    """Voti del codice contro il bit atteso della parola di codice, con gli stessi passi di
    ``multimark.detect.detect`` (sola lettura, il codice non si esegue).

    Returns:
        ``None`` se il codice non si analizza; altrimenti (per ogni chiave come i record di
        ``sites``, con ``names_b1`` per il secondo bit di un nome, 1 se il voto concorda e 0
        altrimenti, senza le chiavi ripetute; accordo pesato su tutti i voti, da confrontare con
        ``extra["agreement"]`` della rilevazione).
    """
    from multimark._astindex import AstIndex
    from multimark.codec import encode
    from multimark.detect import _load_weights
    from multimark.embed import message_to_bits
    from multimark.layout import build_layout, read_votes

    try:
        index = AstIndex.from_code(code)
    except (SyntaxError, ValueError):
        return None
    layout = build_layout(index, lib_cfg, key)
    votes = read_votes(layout, key, lib_cfg, _load_weights(lib_cfg))
    cw = encode(message_to_bits(expected, lib_cfg.message_bits), lib_cfg.t, lib_cfg.code_matrix)
    total = float(sum(v.weight for v in votes if cw[v.index] == v.value))
    by_slot: dict[int, list[Any]] = {}
    for v in votes:
        by_slot.setdefault(id(v.slot), []).append(v)
    out_d: dict[tuple, int] = {}
    dups: set[tuple] = set()
    for slot in layout.slots:
        unit = slot.site.unit if slot.site is not None else slot.name.unit
        rank = slot.site.rank if slot.site is not None else slot.name.rank
        for j, v in enumerate(by_slot.get(id(slot), [])):
            channel = slot.channel if j == 0 else f"{slot.channel}_b1"
            k = (str(unit.name), int(unit.n_params), channel, int(rank))
            if k in out_d:
                dups.add(k)
            out_d[k] = int(cw[v.index] == v.value)
    return {k: v for k, v in out_d.items() if k not in dups}, total


def agreement_split(clean_sites: Any, agree: dict[tuple, int]) -> np.ndarray:
    """Conteggi :data:`AGREE_COUNTS`: voti dei siti nuovi (assenti nella pulita) e dei siti
    comuni, e quanti concordano con il bit atteso. Le chiavi ripetute si escludono."""
    keys, dups = site_map(clean_sites)
    out_a = np.zeros(len(AGREE_COUNTS), dtype=np.int64)
    for key, ok in agree.items():
        if key in dups:
            continue
        i = 0 if key not in keys else 2
        out_a[i] += 1
        out_a[i + 1] += ok
    return out_a


# ------------------------------------------------------------ analisi
def by_type(store: Any, cfg: Any, out_dir: Path) -> int:  # noqa: PLR0915
    from bench.domain.models import ThresholdSet
    from bench.hpo.freeze import FINAL_LEVELS
    from bench.metrics.uncertainty import bootstrap_seed
    from bench.pipeline.stages.attack import attacked_ref
    from bench.pipeline.stages.calibrate import threshold_ref
    from bench.pipeline.stages.metrics import metrics_ref
    from bench.pipeline.stages.watermark import make_adapter

    check_out_dir(out_dir)
    n_boot, seed0 = int(cfg.detection.n_bootstrap), int(cfg.global_seed)
    out("# P7.c(2) option 0 (v2): T2.1 by applied type from the P6 cells T2.1 b=1 (L1 test,"
        " read only)")  # fmt: skip
    out(f"  bootstrap per problem, {n_boot} resamples, 95% percentile; few samples: n < "
        f"{FEW_SAMPLES} (marked {FEW_MARK}); {MEAN_N_NOTE}")  # fmt: skip
    out(f"  LIMIT: {BY_TYPE_LIMIT}")
    for lim in LIMITS[:2]:
        out(f"  LIMIT: {lim}")
    hce = load_hce()
    views = {(v.method, v.label, v.model_id): v for v in hce.frozen_views(cfg, store, None)}
    all_tables = tables(store)
    cells = [t for t in all_tables if t.attack_id == BY_TYPE_ATTACK and t.key_id == "k1"
             and t.level == BY_TYPE_LEVEL and t.params.get("b") == BY_TYPE_B]  # fmt: skip
    out("\n# Checks")
    expected = {(t.method, t.label, t.model_id) for t in all_tables
                if t.subject == "positives" and t.level == BY_TYPE_LEVEL}  # fmt: skip
    found = {(t.method, t.label, t.model_id) for t in cells}
    ok = expected == found
    out(f"  cells T2.1 b=1 on L1 test: {len(found)} of {len(expected)} expected"
        f"{'' if ok else ' MISSING ' + str(sorted(expected - found))}")  # fmt: skip
    groups: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    tpr_parts: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    agree_parts: dict[tuple[str, str, str], dict[str, dict[str, np.ndarray]]] = {}
    for t in cells:
        name = f"{t.method}/{t.label} {t.model_id}"
        aref = attacked_ref(t.attack_id, t.params_hash, t.method, t.model_id, t.cfg_hash,
                            t.level, LANGUAGE, SPLIT)  # fmt: skip
        if not store.exists(aref):
            out(f"  {name}: attacked table MISSING")
            ok = False
            continue
        attacked = store.read_table(aref)
        applied_rows = attacked[attacked["attack_status"].astype(str) == "APPLIED"]
        types = {str(r.sample_id): applied_type(r.attack_detail)
                 for r in applied_rows.itertuples()}  # fmt: skip
        bad = sum(v is None for v in types.values())
        counts = Counter(v for v in types.values() if v is not None)
        total = sum(counts.values())
        att = load_detection(store, t)
        tref = threshold_ref(t.method, t.model_id, LANGUAGE, t.cfg_hash, FINAL_LEVELS)
        thr = float(store.read_model(tref, ThresholdSet).threshold)
        mine = float(hits(att, thr).mean())
        mref = metrics_ref(t.method, t.model_id, t.cfg_hash, t.level, LANGUAGE, SPLIT,
                           FINAL_LEVELS, (t.attack_id, t.params_hash))  # fmt: skip
        p6 = None
        if store.exists(mref):
            m = store.read_table(mref)
            p6 = dict(zip(m["name"], m["value"], strict=True)).get("tpr_at_fpr")
        same = p6 is not None and abs(mine - float(p6)) < SAME_TPR
        view = views.get((t.method, t.label, t.model_id))
        hash_ok = view is not None and view.cfg_hash == t.cfg_hash
        ok = ok and bad == 0 and total == len(applied_rows) and same and hash_ok
        out(f"  {name}: rows {len(attacked)}  APPLIED {len(applied_rows)}  with one type {total}"
            f"  without one type {bad}  sum by type == APPLIED {total == len(applied_rows)}"
            f"  | threshold {thr:.5f}  TPR whole cell {mine:.4f}  P6 tpr_at_fpr {p6}"
            f" -> {'OK' if same else 'DIFFERENT'}"
            f"  | frozen view {'OK' if hash_ok else 'MISSING'}")  # fmt: skip
        if not hash_ok:
            continue
        clean = load_detection(store, Table(t.method, t.label, t.cfg_hash, t.model_id, t.level,
                                            "positives", "clean"))  # fmt: skip
        status = dict(zip(attacked["sample_id"], attacked["attack_status"].astype(str),
                          strict=True))  # fmt: skip
        att_hits = dict(zip(att["sample_id"], hits(att, thr), strict=True))
        clean_hits = dict(zip(clean["sample_id"], hits(clean, thr), strict=True))
        clean_sites = dict(zip(clean["sample_id"], clean["sites"], strict=True))
        parent = dict(zip(att["sample_id"], att["parent_id"], strict=True))
        problem = dict(zip(att["sample_id"], att["problem_key"], strict=True))
        agreement = dict(zip(att["sample_id"], att["agreement"], strict=True))
        code = dict(zip(attacked["sample_id"], attacked["code"], strict=True))
        message = dict(zip(attacked["sample_id"], attacked["expected_message"], strict=True))
        lib_cfg, key = library_config(make_adapter(cfg, t.method), view.hp)
        mismatch = parsed = 0
        no_parent = sum(parent.get(i) not in clean_hits for i in types)
        for type_name in sorted(counts):
            ids = [sid for sid, v in types.items() if v == type_name]
            sub = att[att["sample_id"].isin(ids)]
            per, _ = pair_counts(clean, sub, status)
            gkey = (t.method, t.label, t.cfg_hash, t.level, type_name, type_name)
            g = groups.setdefault(gkey, {"attack_id": t.attack_id, "params": {}, "models": {},
                                         "states": {}})  # fmt: skip
            g["models"][t.model_id] = with_all(per)
            tpr_parts.setdefault((t.method, t.label, type_name), {})[t.model_id] = np.array(
                [(problem[i], att_hits[i], clean_hits.get(parent[i], False)) for i in ids],
                dtype=object,
            )
            agree_rows: dict[str, np.ndarray] = {}
            for i in ids:
                ref_sites = clean_sites.get(parent[i])
                if ref_sites is None or not str(message.get(i) or ""):
                    continue
                res = vote_agreement(str(code[i]), str(message[i]), key, lib_cfg)
                if res is None:
                    continue
                agree, total_agree = res
                parsed += 1
                stored = agreement.get(i)
                if stored is not None and not pd.isna(stored):
                    mismatch += abs(total_agree - float(stored)) > SAME_TPR
                row = agreement_split(ref_sites, agree)
                agree_rows[str(problem[i])] = agree_rows.get(str(problem[i]), 0) + row
            agree_parts.setdefault((t.method, t.label, type_name), {})[t.model_id] = agree_rows
        ok = ok and mismatch == 0 and no_parent == 0
        out(f"    APPLIED samples without the clean detection of the parent: {no_parent}"
            f" -> {'OK' if no_parent == 0 else 'MISSING'}")  # fmt: skip
        out(f"    votes recomputed with the library on {parsed} attacked samples: agreement equal"
            f" to the stored detection in {parsed - mismatch}, different in {mismatch}"
            f" -> {'OK' if mismatch == 0 else 'DIFFERENT'}")  # fmt: skip
    if not ok:
        out("\n# STOP: a check failed (see above); nothing computed")
        return 1
    out("  all checks OK")
    tpr = tpr_table(tpr_parts, seed0, n_boot, bootstrap_seed)
    new_sites = agreement_table(agree_parts, seed0, n_boot, bootstrap_seed)
    rows = mean_rows(groups, seed0, n_boot, bootstrap_seed).rename(columns={"point": "type"})
    n_by = {(r.config, r.type, r.model): r.n for r in tpr.itertuples() if r.model != "mean"}
    keys = zip(rows["config"], rows["type"], rows["model"], strict=True)
    rows["n"] = [n_by.get((c, ty, m)) if m != "mean" else None for c, ty, m in keys]
    write_by_type(rows, tpr, new_sites, out_dir)
    return 0


def load_hce() -> Any:
    """``scripts/human_code_experiment.py`` (viste congelate di P7.b, con il controllo sul test)."""
    import importlib.util

    path = Path(__file__).resolve().parent / "human_code_experiment.py"
    spec = importlib.util.spec_from_file_location("wmb_human_code_experiment", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def tpr_table(
    parts: dict[tuple[str, str, str], dict[str, np.ndarray]], seed0: int, n_boot: int,
    seed_fn: Any,
) -> pd.DataFrame:  # fmt: skip
    """Per (configurazione, tipo): TPR pulita e attaccata sugli stessi campioni e ΔTPR = pulita −
    attaccata, per i due modelli e la media; stessi ricampionamenti dei problemi per le tre misure
    e per i modelli (bootstrap appaiato). Righe ``(problema, colpo attaccato, colpo pulito)``."""
    rows = []
    for (method, label, type_name), by_model in sorted(parts.items()):
        models = sorted(by_model)
        order = sorted({str(p) for m in models for p in by_model[m][:, 0]})
        mats = {
            measure: [per_problem([str(p) for p in by_model[m][:, 0]],
                                  values(by_model[m], measure), order) for m in models]
            for measure in TPR_MEASURES
        }  # fmt: skip
        key = f"{method}/{label}|T2.1b1|{type_name}"
        seed = seed_fn(seed0, "t2_1_by_type|tpr", key)
        for which, idx in [*[(m, [i]) for i, m in enumerate(models)],
                           ("mean", list(range(len(models))))]:  # fmt: skip
            den = np.array([mats["tpr_attacked"][i][1] for i in idx])
            n = int(den.sum()) if which != "mean" else min(int(d.sum()) for d in den)
            row: dict[str, Any] = {"method": method, "config": label, "type": type_name,
                                   "model": which, "n": n, "few": n < FEW_SAMPLES}  # fmt: skip
            for measure in TPR_MEASURES:
                num = np.array([mats[measure][i][0] for i in idx])
                v, lo, hi = ratio_ci(num, den, seed, n_boot)
                row.update({measure: v, f"{measure}_lo": lo, f"{measure}_hi": hi})
            rows.append(row)
    return pd.DataFrame(rows)


def values(arr: np.ndarray, measure: str) -> np.ndarray:
    """Valore per campione di una misura: colpo attaccato, colpo pulito o loro differenza."""
    attacked = arr[:, 1].astype(float)
    clean = arr[:, 2].astype(float)
    return {"tpr_attacked": attacked, "tpr_clean": clean, "delta_tpr": clean - attacked}[measure]


def agreement_table(
    parts: dict[tuple[str, str, str], dict[str, dict[str, np.ndarray]]], seed0: int,
    n_boot: int, seed_fn: Any,
) -> pd.DataFrame:  # fmt: skip
    """Frazione dei voti dei siti nuovi (e, per confronto, dei comuni) che concorda con il bit
    atteso, per modello e media, con bootstrap per problema; ``chance`` = l'intervallo dei nuovi
    contiene 0,5."""
    rows = []
    for (method, label, type_name), by_model in sorted(parts.items()):
        models = sorted(by_model)
        order = sorted({p for m in models for p in by_model[m]})
        zero = np.zeros(len(AGREE_COUNTS), dtype=np.int64)
        mat = np.array([[by_model[m].get(p, zero) for p in order] for m in models])
        if mat.size == 0:
            continue
        seed = seed_fn(seed0, "t2_1_by_type|new_sites", f"{method}/{label}|{type_name}")
        for which, idx in [*[(m, [i]) for i, m in enumerate(models)],
                           ("mean", list(range(len(models))))]:  # fmt: skip
            sub = mat[idx]
            nv, na, cv, ca = (sub[:, :, i] for i in range(len(AGREE_COUNTS)))
            v, lo, hi = ratio_ci(na, nv, seed, n_boot)
            c, _, _ = ratio_ci(ca, cv, seed, n_boot)
            rows.append({"method": method, "config": label, "type": type_name, "model": which,
                         "new_votes": int(nv.sum()), "new_agree": v, "new_agree_lo": lo,
                         "new_agree_hi": hi, "common_votes": int(cv.sum()), "common_agree": c,
                         "chance": None if np.isnan(lo) else bool(lo <= CHANCE <= hi)})  # fmt: skip
    return pd.DataFrame(rows)


def check_out_dir(out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty: nothing is overwritten")
    root = os.environ.get("WMB_WRITE_ROOT")
    if not root or not out_dir.resolve().is_relative_to(Path(root).resolve()):
        raise SystemExit("WMB_WRITE_ROOT must be set and contain the output folder")


def by_type_tables(
    rows: pd.DataFrame, tpr: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Tipo × canale (``flip_aligned``, media dei modelli) per configurazione; tipo ×
    (configurazione, misura) con TPR pulita, attaccata e ΔTPR (media dei modelli; per i tipi di
    :data:`SPLIT_MODELS` anche una riga per modello; ``*`` = pochi campioni con almeno un
    modello)."""
    flip: dict[str, pd.DataFrame] = {}
    few = tpr[tpr["model"] != "mean"].groupby(["config", "type"])["few"].any()
    for cfg, g in rows[rows["model"] == "mean"].groupby("config", sort=False):
        pivot = g.pivot_table(index="type", columns="channel", values="flip_aligned",
                              aggfunc="first")  # fmt: skip
        pivot = pivot[sorted(pivot.columns, key=lambda c: (c == ALL_CHANNELS, c))]
        pivot.index = [f"{ty} {FEW_MARK}" if few.get((cfg, ty), False) else ty
                       for ty in pivot.index]  # fmt: skip
        flip[str(cfg)] = pivot
    sel = tpr[(tpr["model"] == "mean") | tpr["type"].isin(SPLIT_MODELS)].copy()
    sel["row"] = [ty if m == "mean" else f"{ty} [{m}]"
                  for ty, m in zip(sel["type"], sel["model"], strict=True)]  # fmt: skip
    cells: dict[tuple[str, str], dict[str, str]] = {}
    for r in sel.itertuples():
        mark = (
            FEW_MARK if (r.few if r.model != "mean" else few.get((r.config, r.type), False)) else ""
        )
        for measure in TPR_MEASURES:
            v = getattr(r, measure)
            cells.setdefault((r.config, measure), {})[r.row] = (
                "-" if np.isnan(v) else f"{v:.3f}{mark}"
            )
    order = list(dict.fromkeys(sorted(sel["row"])))
    table = pd.DataFrame({k: pd.Series(v) for k, v in sorted(cells.items(), key=lambda kv: (
        kv[0][0], TPR_MEASURES.index(kv[0][1])))}).reindex(order)  # fmt: skip
    table.columns = pd.MultiIndex.from_tuples(table.columns, names=["config", "measure"])
    return flip, table.fillna("-")


def write_by_type(
    rows: pd.DataFrame, tpr: pd.DataFrame, new_sites: pd.DataFrame, out_dir: Path
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [out_dir / n for n in BY_TYPE_FILES]
    if any(p.exists() for p in targets):
        raise SystemExit("an output file exists: nothing is overwritten")
    out("\n# Per type, configuration and model: n, TPR clean / attacked on the same samples,"
        f" delta_tpr = clean - attacked [paired CI], ALL flip ({MEAN_N_NOTE})")  # fmt: skip
    for r in tpr.itertuples():
        flag = f" {FEW_MARK} few samples" if r.few else ""
        sel = rows[(rows["config"] == r.config) & (rows["type"] == r.type)
                   & (rows["model"] == r.model) & (rows["channel"] == ALL_CHANNELS)]  # fmt: skip
        f = sel.iloc[0] if len(sel) else None
        flips = ("-" if f is None else
                 "flip_aligned "
                 f"{fmt_ci(f['flip_aligned'], f['flip_aligned_lo'], f['flip_aligned_hi'])}"
                 f"  gone {f['gone']:.3f}  new {f['new']:.3f}")  # fmt: skip
        out(f"  {r.method}/{r.config} {r.type:<44} {r.model:<20} n {r.n:>5}  clean"
            f" {fmt_ci(r.tpr_clean, r.tpr_clean_lo, r.tpr_clean_hi)}  attacked"
            f" {fmt_ci(r.tpr_attacked, r.tpr_attacked_lo, r.tpr_attacked_hi)}  delta"
            f" {fmt_ci(r.delta_tpr, r.delta_tpr_lo, r.delta_tpr_hi)}"
            f"  | ALL {flips}{flag}")  # fmt: skip
    out("\n# New sites (present only in the attacked detection): fraction of their votes that"
        " agrees with the expected bit of the message; common sites for comparison."
        " chance = the CI of the new sites contains 0.5")  # fmt: skip
    for r in new_sites.itertuples():
        if r.new_votes == 0:
            continue
        verdict = {True: "chance (votes at random)", False: "NOT chance", None: "-"}[r.chance]
        out(f"  {r.method}/{r.config} {r.type:<44} {r.model:<20} new votes {r.new_votes:>6}"
            f"  agree {fmt_ci(r.new_agree, r.new_agree_lo, r.new_agree_hi)}  | common votes"
            f" {r.common_votes:>6} agree {r.common_agree:.3f}  -> {verdict}")  # fmt: skip
    out("\n# Per channel (mean of the two models): flip, flip_aligned, gone, new")
    for r in rows[rows["model"] == "mean"].itertuples():
        out(f"  {r.method}/{r.config} {r.type:<44} {r.channel:<14} flip"
            f" {fmt_ci(r.flip, r.flip_lo, r.flip_hi)}  flip_aligned"
            f" {fmt_ci(r.flip_aligned, r.flip_aligned_lo, r.flip_aligned_hi)}"
            f"  gone {fmt_ci(r.gone, r.gone_lo, r.gone_hi)}"
            f"  new {fmt_ci(r.new, r.new_lo, r.new_hi)}"
            f"  (voted {r.voted}, aligned {r.voted_aligned})")  # fmt: skip
    rows.to_csv(targets[0], index=False)
    tpr.to_csv(targets[1], index=False)
    new_sites.to_csv(targets[2], index=False)
    flip, table = by_type_tables(rows, tpr)
    md, tex = [], []
    out("\n# Table: type x channel, flip_aligned (mean of the two models)")
    for cfg, tab in flip.items():
        md += [f"## {cfg}", "", md_table(tab), ""]
        tex += [f"% {cfg}", tab.to_latex(float_format="%.3f", na_rep="--"), ""]
        out(f"\n## {cfg}")
        out(tab.to_string(float_format=lambda v: f"{v:.3f}", na_rep="-"))
    targets[3].write_text("\n".join(md), encoding="utf-8")
    targets[4].write_text("\n".join(tex), encoding="utf-8")
    out("\n# Table: type x configuration, TPR clean / attacked on the same samples and"
        " delta_tpr (mean of the two models; [model] rows for"
        f" {', '.join(SPLIT_MODELS)})")  # fmt: skip
    out(table.to_string())
    head = ["type", *[f"{c} {m}" for c, m in table.columns]]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join([str(i), *map(str, r)]) + " |" for i, r in table.iterrows()]
    targets[5].write_text("\n".join(lines), encoding="utf-8")
    targets[6].write_text(table.to_latex(), encoding="utf-8")
    out("\n# Outputs")
    for p in targets:
        out(f"  {p}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-sites", action="store_true", help="step 0: sites availability")
    group.add_argument("--out", help="new or empty folder for tables and heatmap (flip rate)")
    group.add_argument("--inspect", action="store_true", help="rank shift vs real flips (3b-3d)")
    group.add_argument("--by-type", help="new or empty folder: T2.1 b=1 cells by applied type")
    args = parser.parse_args(argv)
    from bench.config.builder import load_experiment
    from bench.store.artifact_store import ArtifactStore

    cfg = load_experiment(["paths=cluster", "stage=detect"])
    store = ArtifactStore(cfg.paths.artifacts)
    if args.check_sites:
        return check_sites(store)
    if args.inspect:
        return inspect(store)
    if args.by_type:
        return by_type(store, cfg, Path(args.by_type))
    return flip_rate(store, cfg, Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
