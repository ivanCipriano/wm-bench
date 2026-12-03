"""P7.b, ispezione in sola lettura di due rotture (log ``P7b_inspect_breaks.txt``).

Uso (bench-core, qualunque nodo; nessuna esecuzione, nessuna scrittura):
    python scripts/p7b_inspect_breaks.py --v1 $WMB/p7b_human_code

1. **L2, codenet/p03157** (originale ``43852adb...``, rotto in tutte le viste di P7.b con
   ``NameError``): codice originale e marcato per intero, siti e motivo dell'inserimento, esito di
   ``multimark.rename_check.check_renaming`` (funzione pura della libreria, solo lettura).
2. **L3, ClassEval_35** (le 5 rotture del codice generato di P6, tutte DeepSeek): per ogni vista
   stato, durata, test e tentativi delle esecuzioni di P6 di tutti i campioni del problema
   (baseline e marcati), per vedere se le rotture stanno vicino al limite di 5 s per classe di
   test di ``classeval_check``; codice intero dei marcati rotti e dei loro originali, con
   ``check_renaming``.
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--v1", required=True, help="first P7.b run area (L2)")
    args = parser.parse_args(argv)
    cfg, store = hce.load(argparse.Namespace(artifacts=None))
    out(f"# P7.b inspection of two breaks  HEAD {hce.git_head()}  (read only)")
    views = hce.frozen_views(cfg, store, None)
    section_l2(store, views, Path(args.v1))
    section_l3(store, views)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
