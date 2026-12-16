"""Celle pianificate per i metodi esistenti, prima e dopo P8 (ADR-020, fase 0).

``configs/config.yaml`` è condiviso: P8 aggiunge sei voci al catalogo e non deve cambiare né il
numero né gli hash delle celle dei metodi che c'erano già (i cinque di default, quelli di Simone,
``mcss`` e ``multimark`` di P6). Lo script fotografa le celle che :class:`CellPlanner` pianifica
(guardia dei post-hoc compresa), fase per fase, per alcuni insiemi di override:

- ``default``: la configurazione così com'è (metodi, modelli, linguaggi, livelli, split di
  default);
- ``posthoc_dev`` e ``posthoc_test``: ``mcss`` e ``multimark`` solo Python, su sviluppo e sul test
  (L1, L2, L3), cioè con il controllo del registro di P6;
- ``method=<m>``: ogni metodo del catalogo che non è di P8, da solo, su sviluppo e test.

Per ogni insieme e fase registrata scrive le chiavi delle celle (``Cell.key()``, con
``config_hash``) oppure l'errore di pianificazione, come testo: anche gli errori devono restare
uguali. Lo stesso file gira con il codice di prima (``git show`` dal commit nuovo, prima del merge)
e con quello di dopo; ``compare`` confronta le due foto.

Uso (bench-core, nodo di login, sola lettura; alcuni minuti)::

    python p8_plan_snapshot.py snapshot OUT.json [--paths cluster]
    python p8_plan_snapshot.py compare BEFORE.json AFTER.json

``snapshot`` non sovrascrive ``OUT.json``. ``compare`` esce con 1 se una fase di un insieme ha celle
o hash diversi; le chiavi in più ammesse sono solo quelle dei metodi di P8 (in nessun insieme qui).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

POSTHOC = "[mcss,multimark]"


def existing_methods() -> list[str]:
    """Metodi del catalogo che non sono di P8 (con il codice di prima ``P8_METHODS`` non c'è)."""
    from bench.domain import enums

    p8 = getattr(enums, "P8_METHODS", frozenset())
    return sorted(set(enums.KNOWN_METHODS) - set(p8))


def override_sets() -> dict[str, list[str]]:
    sets: dict[str, list[str]] = {
        "default": [],
        "posthoc_dev": [f"methods={POSTHOC}", "languages=[python]", "splits=[dev]"],
        "posthoc_test": [
            f"methods={POSTHOC}",
            "languages=[python]",
            "splits=[test]",
            "levels=[L1,L2,L3]",
        ],  # fmt: skip
    }
    for m in existing_methods():
        sets[f"method={m}"] = [f"methods=[{m}]", "splits=[dev,test]"]
    return sets


def plan(paths: str, overrides: list[str], stage: str) -> list[str] | str:
    """Chiavi ordinate delle celle di una fase, o l'errore (tipo e prima riga)."""
    from bench.config.builder import load_experiment
    from bench.pipeline.stage import CellPlanner
    from bench.registry import STAGES

    try:
        cfg = load_experiment([f"paths={paths}", f"stage={stage}", *overrides])
        cells = CellPlanner(cfg).cells_for(STAGES.get(stage))
    except Exception as exc:  # anche gli errori fanno parte della foto
        first = (str(exc).splitlines() or [""])[0]
        return f"ERROR {type(exc).__name__}: {first}"
    return sorted(c.key() for c in cells)


def digest(keys: list[str]) -> str:
    return hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()


def snapshot(out: Path, paths: str) -> int:
    if out.exists():
        print(f"[ERROR] {out} already exists (never overwritten)", file=sys.stderr)
        return 1
    import bench
    import bench.pipeline.stages  # popola STAGES
    from bench.config.builder import repo_root
    from bench.registry import STAGES

    sets = override_sets()
    data: dict[str, Any] = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "bench_file": str(Path(bench.__file__).resolve()),
        "repo_root": str(repo_root()),
        "methods": existing_methods(),
        "sets": {},
    }
    for name, overrides in sets.items():
        data["sets"][name] = {
            "overrides": overrides,
            "stages": {s: plan(paths, overrides, s) for s in STAGES.names()},
        }
        stages = data["sets"][name]["stages"]
        n = sum(len(v) for v in stages.values() if isinstance(v, list))
        errors = sum(isinstance(v, str) for v in stages.values())
        print(f"{name:<28} cells {n:>7}  stages with errors {errors:>2}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, sort_keys=True)
    print(f"[OK] {out} (bench {data['bench_file']}, repo {data['repo_root']})")
    return 0


def compare(before: dict[str, Any], after: dict[str, Any]) -> tuple[list[str], bool]:
    """Righe del confronto e se le due foto coincidono su tutti gli insiemi e le fasi di prima."""
    lines: list[str] = []
    ok = before["methods"] == after["methods"]
    if not ok:
        lines.append(f"methods differ: {before['methods']} -> {after['methods']}")
    for name, b in before["sets"].items():
        a = after["sets"].get(name)
        if a is None:
            lines.append(f"{name}: MISSING after")
            ok = False
            continue
        n_cells, bad = 0, []
        for stage, keys in b["stages"].items():
            other = a["stages"].get(stage, "MISSING after")
            if keys != other:
                bad.append(stage)
            elif isinstance(keys, list):
                n_cells += len(keys)
        if b["overrides"] != a["overrides"]:
            bad.append("overrides")
        all_keys = sorted(k for v in b["stages"].values() if isinstance(v, list) for k in v)
        verdict = "IDENTICAL" if not bad else f"DIFFERENT in {bad}"
        lines.append(f"{name:<28} cells {n_cells:>7}  sha256 {digest(all_keys)[:16]}  {verdict}")
        for stage in bad[:5]:
            x, y = b["stages"].get(stage), a["stages"].get(stage)
            if isinstance(x, list) and isinstance(y, list):
                lines.append(
                    f"    {stage}: {len(x)} -> {len(y)} cells; only before "
                    f"{sorted(set(x) - set(y))[:3]}, only after {sorted(set(y) - set(x))[:3]}"
                )
            else:
                lines.append(f"    {stage}: {str(x)[:120]} -> {str(y)[:120]}")
        ok = ok and not bad
    extra = sorted(set(after["sets"]) - set(before["sets"]))
    if extra:
        lines.append(f"sets only after (not compared): {extra}")
    lines.append("## result: " + ("planned cells of the existing methods IDENTICAL"
                                  if ok else "planned cells DIFFER: stop"))  # fmt: skip
    return lines, ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("out", type=Path)
    s.add_argument("--paths", default="cluster")
    c = sub.add_parser("compare")
    c.add_argument("before", type=Path)
    c.add_argument("after", type=Path)
    args = p.parse_args(argv)
    if args.cmd == "snapshot":
        return snapshot(args.out, args.paths)
    before = json.loads(args.before.read_text(encoding="utf-8"))
    after = json.loads(args.after.read_text(encoding="utf-8"))
    lines, ok = compare(before, after)
    sys.stdout.write("\n".join(lines) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
