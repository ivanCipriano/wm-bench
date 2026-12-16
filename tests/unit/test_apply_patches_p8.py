"""``scripts/apply_patches.sh`` e la copia di P8 (ADR-020): i metodi ``multimark_m*`` usano tutti
``build/patched/multimark_p8``, rifatta da ``third_party/multimark`` più ``patches/multimark_p8``;
la copia di P6 (``build/patched/multimark``) non si tocca, e senza argomenti lo script fa le stesse
copie di prima.

Come in ``test_apply_patches_mcss``: repository temporaneo con un finto ``third_party/multimark``.
"""

from __future__ import annotations

from pathlib import Path

from tests.unit.test_apply_patches_mcss import _run, pytestmark, repo  # noqa: F401

PATCH = """\
diff --git a/multimark/__init__.py b/multimark/__init__.py
--- a/multimark/__init__.py
+++ b/multimark/__init__.py
@@ -1 +1 @@
-__version__ = 'x'
+__version__ = 'p8'
"""
P8 = [f"multimark_m{m}" for m in (4, 8, 12, 16, 20, 24)]


def _p6_copy(root: Path) -> Path:
    """Copia di P6 già presente, con un file sentinella."""
    p6 = root / "build" / "patched" / "multimark"
    (p6 / "multimark").mkdir(parents=True)
    (p6 / "multimark" / "__init__.py").write_text("__version__ = 'p6'\n", encoding="utf-8")
    (root / "build" / "patched" / "multimark.source_commit").write_text("p6\n", encoding="utf-8")
    return p6


def test_p8_methods_build_the_p8_copy_once(repo: Path) -> None:  # noqa: F811
    (repo / "patches" / "multimark_p8").mkdir(parents=True)
    (repo / "patches" / "multimark_p8" / "0001-p8.patch").write_bytes(PATCH.encode())
    (repo / "patches" / "multimark_p8" / "tree_3ffc8ff.txt").write_text("x\n", encoding="utf-8")
    p6 = _p6_copy(repo)
    proc = _run(repo, *P8)
    assert proc.returncode == 0, proc.stderr
    patched = repo / "build" / "patched"
    init = patched / "multimark_p8" / "multimark" / "__init__.py"
    assert init.read_text(encoding="utf-8") == "__version__ = 'p8'\n"
    assert proc.stdout.count("[OK] multimark_p8") == 1 and "applied 0001-p8.patch" in proc.stdout
    assert all(f"{m} uses the copy of multimark_p8" in proc.stderr for m in P8)
    sha = (patched / "multimark_p8.patches.sha256").read_text(encoding="utf-8")
    assert "patches/multimark_p8/0001-p8.patch" in sha and "tree_3ffc8ff" not in sha
    assert (patched / "multimark_p8.source_commit").read_text(encoding="utf-8").strip()
    for m in P8:
        assert not (patched / m).exists()
    # P6 intatta
    assert (p6 / "multimark" / "__init__.py").read_text(encoding="utf-8") == "__version__ = 'p6'\n"
    assert (patched / "multimark.source_commit").read_text(encoding="utf-8") == "p6\n"


def test_default_run_does_not_build_the_p8_copy() -> None:
    from tests.conftest import REPO_ROOT

    text = (REPO_ROOT / "scripts" / "apply_patches.sh").read_text(encoding="utf-8")
    line = next(x for x in text.splitlines() if x.startswith("ALL_METHODS="))
    assert "multimark_p8" not in line and "multimark_m" not in line
