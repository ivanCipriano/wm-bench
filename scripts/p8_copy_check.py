"""Controlli sulle copie della libreria MultiMark per P8 (ADR-020). Solo libreria standard.

Due comandi:

- ``tree <copia> <elenco>``: la copia (es. ``build/patched/multimark_p8``) deve contenere
  esattamente i file di ``<elenco>`` (``git ls-tree -r 3ffc8ff``, in
  ``patches/multimark_p8/tree_3ffc8ff.txt``) con lo stesso blob git: per ogni file si calcola
  lo SHA-1 di ``b"blob <dimensione>\\0" + contenuto``, come ``git hash-object``. File mancanti, in
  più o diversi fermano il controllo (uscita 1). ``__pycache__`` e ``*.pyc`` non contano;
- ``fingerprint <copia>``: impronta della copia (sha256 dell'elenco ordinato ``percorso
  sha256``, senza ``__pycache__`` e ``*.pyc``), per controllare che ``build/patched/multimark``
  (la copia di P6) resti identica prima e dopo ogni fase di P8.

Uso::

    python scripts/p8_copy_check.py tree build/patched/multimark_p8 \\
        patches/multimark_p8/tree_3ffc8ff.txt
    python scripts/p8_copy_check.py fingerprint build/patched/multimark
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

LS_TREE_FIELDS = 3  # `<modo> blob <sha>` prima del tab


def _ignored(rel: Path) -> bool:
    return "__pycache__" in rel.parts or rel.suffix == ".pyc"


def files_of(root: Path) -> list[Path]:
    """File della copia (percorsi relativi, ordinati), senza ``__pycache__`` e ``*.pyc``."""
    out = [p.relative_to(root) for p in root.rglob("*") if p.is_file()]
    return sorted((p for p in out if not _ignored(p)), key=lambda p: p.as_posix())


def git_blob_sha1(path: Path) -> str:
    """SHA-1 del blob git del file (come ``git hash-object``, senza filtri)."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def read_tree(listing: Path) -> dict[str, str]:
    """``percorso -> blob`` da un elenco di ``git ls-tree -r`` (``<modo> blob <sha>\\t<percorso>``).

    Raises:
        ValueError: riga malformata o oggetto che non è un blob.
    """
    out: dict[str, str] = {}
    for n, line in enumerate(listing.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        meta, sep, path = line.partition("\t")
        parts = meta.split()
        if not sep or len(parts) != LS_TREE_FIELDS or parts[1] != "blob":
            raise ValueError(f"{listing}:{n}: not a `git ls-tree -r` blob line: {line!r}")
        out[path] = parts[2]
    return out


def compare_tree(root: Path, listing: Path) -> list[str]:
    """Differenze fra la copia e l'elenco (vuota se sono identiche)."""
    expected = read_tree(listing)
    present = {p.as_posix() for p in files_of(root)}
    problems = [f"missing: {p}" for p in sorted(set(expected) - present)]
    problems += [f"extra: {p}" for p in sorted(present - set(expected))]
    for path in sorted(set(expected) & present):
        got = git_blob_sha1(root / path)
        if got != expected[path]:
            problems.append(f"different: {path} (blob {got}, expected {expected[path]})")
    return problems


def fingerprint(root: Path) -> str:
    """sha256 dell'elenco ordinato ``percorso sha256`` dei file della copia."""
    lines = [
        f"{rel.as_posix()} {hashlib.sha256((root / rel).read_bytes()).hexdigest()}\n"
        for rel in files_of(root)
    ]
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    tree = sub.add_parser("tree", help="copy identical to a `git ls-tree -r` listing")
    tree.add_argument("copy", type=Path)
    tree.add_argument("listing", type=Path)
    fp = sub.add_parser("fingerprint", help="sha256 fingerprint of a copy")
    fp.add_argument("copy", type=Path)
    ns = parser.parse_args(argv)
    if not ns.copy.is_dir():
        print(f"[ERROR] {ns.copy} is not a directory", file=sys.stderr)
        return 2
    if ns.cmd == "fingerprint":
        print(f"{fingerprint(ns.copy)}  {ns.copy}")
        return 0
    problems = compare_tree(ns.copy, ns.listing)
    n = len(read_tree(ns.listing))
    if problems:
        print(f"[FAIL] {ns.copy} differs from {ns.listing} ({len(problems)} problems):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"[OK] {ns.copy} identical to {ns.listing} ({n} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
