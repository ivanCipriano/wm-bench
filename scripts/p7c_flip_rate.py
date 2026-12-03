"""P7.c(1): flip rate per canale dei post-hoc (PIPELINE di multimark v1.3.18 §5.8, tabella T5.7).

Per ora solo il passo 0, il controllo di disponibilità dei siti (log ``P7c_sites_check.txt``);
il calcolo del flip rate si aggiunge dopo aver visto il controllo.

Uso (bench-core, qualunque nodo; sola lettura, nessuna scrittura, nessuna esecuzione):
    python scripts/p7c_flip_rate.py --check-sites

**Controllo dei siti.** Per ogni tabella di rilevazione delle celle di test di P6 dei post-hoc
(``mcss`` main, ``multimark`` prudent e high_capacity dal record di congelamento; due modelli;
python; L1, L2 e L3 = ClassEval): i positivi puliti e ogni punto d'attacco calcolato in P6
(:data:`bench.chains.POSTHOC_ATTACKS` con i punti di :data:`bench.chains.POSTHOC_POINTS`, più
T3.1 su L1 con la chiave k1 e con k2: il percorso canonico è la v3, perché v1 e v2 sono
state spostate con un suffisso da ``set_aside_t3_1_posthoc.py``). Per tabella: righe totali,
righe con ``extra["sites"]`` non vuoto (e quante di queste senza alcun voto non nullo), righe
senza siti con il motivo
(``FAILED`` con il motivo del rilevatore, ``NOT_APPLICABLE``, altro). In fondo il riassunto: le
tabelle mancanti e le celle con righe senza siti e senza motivo.

Il flip rate userà come identità del sito ``(fid_name, n_params, channel, rank)`` (i primi
quattro campi di ogni record di ``sites``, ``multimark.detect._site_records``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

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
                        found.append(Table(*base, level, subject, point))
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check-sites", action="store_true", help="step 0: sites availability")
    args = parser.parse_args(argv)
    if not args.check_sites:
        parser.error("only --check-sites is available for now (step 0)")
    from bench.config.builder import load_experiment
    from bench.store.artifact_store import ArtifactStore

    cfg = load_experiment(["paths=cluster", "stage=detect"])
    store = ArtifactStore(cfg.paths.artifacts)
    return check_sites(store)


if __name__ == "__main__":
    raise SystemExit(main())
