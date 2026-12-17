"""Checks on the copies of the MultiMark library for P8 (ADR-020). Standard library only.

P8 and P6 are phases of ``PIPELINE_metodo.md``, the specification of the MultiMark library. Two
commands:

- ``tree <copy> <listing>``: the copy (for example ``build/patched/multimark_p8``) must hold exactly
  the files of ``<listing>`` (``git ls-tree -r 3ffc8ff``, in
  ``patches/multimark_p8/tree_3ffc8ff.txt``) with the same git blob: for every file the SHA-1 of
  ``b"blob <size>\\0" + content`` is computed, as ``git hash-object`` does. Missing, extra or
  different files stop the check (exit 1). ``__pycache__`` and ``*.pyc`` do not count;
- ``fingerprint <copy>``: fingerprint of the copy (sha256 of the sorted list ``path sha256``,
  without ``__pycache__`` and ``*.pyc``), to check that ``build/patched/multimark`` (the copy of P6)
  stays identical before and after every phase of P8.

Usage::

    python scripts/p8_copy_check.py tree build/patched/multimark_p8 \\
        patches/multimark_p8/tree_3ffc8ff.txt
    python scripts/p8_copy_check.py fingerprint build/patched/multimark

Attributes:
    LS_TREE_FIELDS: Fields of a ``git ls-tree -r`` line before the tab (``<mode> blob <sha>``).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

LS_TREE_FIELDS = 3


def _ignored(rel: Path) -> bool:
    """Tells whether a file does not count (``__pycache__`` and ``*.pyc``).

    Args:
        rel: Path of the file relative to the copy.
    """
    return "__pycache__" in rel.parts or rel.suffix == ".pyc"


def files_of(root: Path) -> list[Path]:
    """Returns the files of the copy as sorted relative paths, except ``__pycache__`` and ``*.pyc``.

    Args:
        root: Folder of the copy of the library.
    """
    out = [p.relative_to(root) for p in root.rglob("*") if p.is_file()]
    return sorted((p for p in out if not _ignored(p)), key=lambda p: p.as_posix())


def git_blob_sha1(path: Path) -> str:
    """Returns the SHA-1 of the git blob of the file (as ``git hash-object``, without filters).

    Args:
        path: File whose bytes are hashed.
    """
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def read_tree(listing: Path) -> dict[str, str]:
    """Returns ``path -> blob`` from a ``git ls-tree -r`` listing.

    Every line is ``<mode> blob <sha>\\t<path>``.

    Args:
        listing: Text file with the output of ``git ls-tree -r``.

    Raises:
        ValueError: If a line is malformed or names an object that is not a blob.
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
    """Returns the differences between the copy and the listing (empty if they are identical).

    Args:
        root: Folder of the copy of the library.
        listing: Text file with the output of ``git ls-tree -r``.
    """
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
    """Returns the sha256 of the sorted list ``path sha256`` of the files of the copy.

    Args:
        root: Folder of the copy of the library.
    """
    lines = [
        f"{rel.as_posix()} {hashlib.sha256((root / rel).read_bytes()).hexdigest()}\n"
        for rel in files_of(root)
    ]
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Runs ``tree`` or ``fingerprint``; returns 0, 1 if the copy differs, 2 if it is not a folder.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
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
