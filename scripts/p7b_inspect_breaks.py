"""P7.b, ispezione in sola lettura di rotture puntuali (log ``P7b_inspect_breaks.txt`` e
``P7b_inspect_mbpp.txt``).

Uso (bench-core, qualunque nodo; nessuna esecuzione, nessuna scrittura):
    python scripts/p7b_inspect_breaks.py --v1 $WMB/p7b_human_code                # punti 1 e 2
    python scripts/p7b_inspect_breaks.py --v1 $WMB/p7b_human_code --section l1   # punto 3

1. **L2, codenet/p03157** (originale ``43852adb...``, rotto in tutte le viste di P7.b con
   ``NameError``): codice originale e marcato per intero, siti e motivo dell'inserimento, esito di
   ``multimark.rename_check.check_renaming`` (funzione pura della libreria, solo lettura).
2. **L3, ClassEval_35** (le 5 rotture del codice generato di P6, tutte DeepSeek): per ogni vista
   stato, durata, test e tentativi delle esecuzioni di P6 di tutti i campioni del problema
   (baseline e marcati), per vedere se le rotture stanno vicino al limite di 5 s per classe di
   test di ``classeval_check``; codice intero dei marcati rotti e dei loro originali, con
   ``check_renaming``.
3. **L1, item rotti dalla marcatura** (``--section l1``; atteso un item di MBPP nelle viste
   DeepSeek di multimark): per ogni vista gli item con test il cui originale passa e il marcato no;
   per ognuno inserimento, siti per canale (rilevazione), ``check_renaming``, diff, stato del
   marcato (P7.b registra solo lo stato dei marcati, non stderr e durata), esecuzione
   dell'originale (stato, durata, tentativi, stderr) e, per confronto, lo stato dello stesso
   originale marcato nelle altre viste.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
LIBRARY = SCRIPTS.parent / "third_party" / "multimark"
L2_PARENT = "43852adb6c51"
L3_PROBLEM = "classeval/ClassEval_35"
EXEC_COLUMNS = (
    "sample_id", "status", "duration_s", "n_tests", "n_passed", "first_attempt_status",
    "retry_status",
)  # fmt: skip


def _load(name: str, file: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


delta = _load("wmb_p7b_inspect_p6_delta", "p7b_inspect_p6_delta.py")
hce = delta.hce
out = hce.out


def rename_check(original: str, marked: str) -> str:
    """Esito di ``check_renaming`` della libreria (copia in ``third_party``, sola lettura)."""
    try:
        from multimark.rename_check import check_renaming
    except ImportError:
        sys.path.insert(0, str(LIBRARY))
        from multimark.rename_check import check_renaming
    r = check_renaming(original, marked)
    return (
        f"ok {r.ok}  violations {r.violations}  pairs {r.n_pairs}  unpaired original"
        f" {r.n_unpaired_original} marked {r.n_unpaired_marked}  error {r.error}"
    )


def show_code(label: str, code: str) -> None:
    out(f"     --- {label}:")
    for i, line in enumerate(str(code).splitlines(), start=1):
        out(f"     {i:>3} | {line}")


def section_l2(store: Any, views: list[Any], v1: Path) -> None:
    out(f"# 1. L2 codenet/p03157: original {L2_PARENT} and its marked versions (P7.b v1)")
    cfg = hce.load_level("L2")
    natives = hce.human_table(cfg, store, "L2")
    parent = natives[natives["sample_id"].str.startswith(L2_PARENT)].iloc[0]
    show_code(f"original {parent['sample_id']}", parent["code"])
    for v in views:
        items = pd.read_parquet(v.folder(v1, "L2") / hce.VIEW_FILE)
        row = items[items["parent_id"] == parent["sample_id"]].iloc[0]
        extra = json.loads(row["extra_json"] or "{}")
        out(f"\n  {v.name()}: marked {row['sample_id']}  embed {row['embed_status']}"
            f" reason {row['embed_reason']}  n_sites {row['n_sites']}"
            f"  exec {row['exec_status']}")  # fmt: skip
        out(f"     detection sites: {extra.get('sites')}")
        out(f"     check_renaming: {rename_check(str(parent['code']), str(row['code']))}")
        for line in ins_diff(str(parent["code"]), str(row["code"])):
            out(f"     | {line}")


def ins_diff(a: str, b: str) -> list[str]:
    return delta.ins.unified_diff(a, b, limit=200)


def section_l3(store: Any, views: list[Any]) -> None:
    out(f"\n# 2. L3 {L3_PROBLEM}: P6 executions (limit 5 s per test class) and broken samples")
    from bench.pipeline.stage import Cell
    from bench.pipeline.stages.execute import execution_ref

    shown: set[str] = set()
    for v in views:
        pairs, base = delta.p6_tables(store, v, "L3")
        pairs = pairs[pairs["problem_key"] == L3_PROBLEM]
        cell = dict(model_id=v.model_id, level="L3", language="python", split="test")
        ex_wm = store.read_table(
            execution_ref(Cell(source="llm_watermarked", method=v.method, **cell), v.cfg_hash)
        )
        ex_base = store.read_table(execution_ref(Cell(source="llm_baseline", **cell)))
        cols = [c for c in EXEC_COLUMNS if c in ex_wm.columns]
        wm_ex = ex_wm[ex_wm["sample_id"].isin(pairs["sample_id"])][cols].set_index("sample_id")
        base_ex = ex_base[ex_base["sample_id"].isin(pairs["parent_id"])][cols]
        base_ex = base_ex.set_index("sample_id")
        out(f"\n  {v.name()}: {len(pairs)} samples")
        for r in pairs.itertuples():
            b = base_ex.loc[r.parent_id].to_dict() if r.parent_id in base_ex.index else {}
            m = wm_ex.loc[r.sample_id].to_dict() if r.sample_id in wm_ex.index else {}
            out(f"     parent {r.parent_id[:12]} baseline {fmt(b)}")
            out(f"       marked {r.sample_id[:12]} {fmt(m)}")
        broken, _ = delta.flips(pairs)
        for r in broken.itertuples():
            out(f"\n     broken {r.sample_id}: check_renaming "
                f"{rename_check(str(r.base_code), str(r.code))}")  # fmt: skip
            if r.parent_id not in shown:
                shown.add(r.parent_id)
                show_code(f"baseline {r.parent_id}", r.base_code)
            show_code(f"marked {r.sample_id} ({v.name()})", r.code)


def fmt(e: dict[str, Any]) -> str:
    if not e:
        return "-"
    d = e.get("duration_s")
    dur = f"{float(d):.2f}s" if d is not None and pd.notna(d) else "?"
    return (f"{e.get('status')} {dur} tests {e.get('n_passed')}/{e.get('n_tests')}"
            f" first {e.get('first_attempt_status')} retry {e.get('retry_status')}")  # fmt: skip


def channel_counts(sites: list[Any]) -> dict[str, int]:
    """Siti della rilevazione per canale (terzo campo di ogni sito)."""
    counts: dict[str, int] = {}
    for site in sites:
        counts[str(site[2])] = counts.get(str(site[2]), 0) + 1
    return counts


def section_l1(store: Any, views: list[Any], v1: Path) -> None:
    """Item di L1 rotti dalla marcatura (punto 3 della docstring)."""
    out("# 3. L1: items broken by marking (P7.b v1; marked stderr and duration are not stored)")
    cfg = hce.load_level("L1")
    natives = hce.human_table(cfg, store, "L1").set_index("sample_id")
    orig = pd.read_parquet(v1 / "L1" / hce.ORIGINALS_FILE)
    o = orig.set_index("sample_id")
    tables = {v.name(): pd.read_parquet(v.folder(v1, "L1") / hce.VIEW_FILE) for v in views}
    parents: dict[str, list[str]] = {}
    for v in views:
        broken = delta.ins.broken_rows(tables[v.name()], orig)
        out(f"  {v.name()}: broken {len(broken)} {sorted(broken['problem_key'])}")
        for r in broken.itertuples():
            parents.setdefault(r.parent_id, []).append(v.name())
    for parent, names in sorted(parents.items()):
        n = natives.loc[parent]
        out(f"\n  original {parent}  {n['problem_key']}  dataset {n.get('dataset')}"
            f"  broken in {names}")  # fmt: skip
        e = o.loc[parent].to_dict()
        out(f"     original execution: {fmt(e)}")
        out(f"     original stderr: {delta.ins.tail(e.get('stderr_tail'), 8) or '-'}")
        show_code(f"original {parent}", n["code"])
        for v in views:
            t = tables[v.name()]
            row = t[t["parent_id"] == parent].iloc[0]
            mark = "BROKEN" if v.name() in names else "ok"
            out(f"\n     [{mark}] {v.name()}: marked {row['sample_id']}"
                f"  embed {row['embed_status']} reason {row['embed_reason']}"
                f"  n_sites {row['n_sites']}  changed {row['changed']}"
                f"  detection {row['status']} score {row['score']}")  # fmt: skip
            out(f"       marked exec {row['exec_status']}  inherited {row['exec_inherited']}")
            if v.name() not in names:
                continue
            sites = json.loads(row["extra_json"] or "{}").get("sites") or []
            out(f"       sites by channel (detection): {channel_counts(sites)}")
            out(f"       detection sites: {sites}")
            out(f"       check_renaming: {rename_check(str(n['code']), str(row['code']))}")
            for line in ins_diff(str(n["code"]), str(row["code"])):
                out(f"       | {line}")
            show_code(f"marked {row['sample_id']} ({v.name()})", row["code"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--v1", required=True, help="first P7.b run area (L1, L2)")
    parser.add_argument(
        "--section", choices=("breaks", "l1"), default="breaks",
        help="breaks: codenet/p03157 and ClassEval_35 (default); l1: L1 items broken by marking",
    )  # fmt: skip
    args = parser.parse_args(argv)
    cfg, store = hce.load(argparse.Namespace(artifacts=None))
    out(f"# P7.b inspection ({args.section})  HEAD {hce.git_head()}  (read only)")
    views = hce.frozen_views(cfg, store, None)
    if args.section == "l1":
        section_l1(store, views, Path(args.v1))
        return 0
    section_l2(store, views, Path(args.v1))
    section_l3(store, views)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
