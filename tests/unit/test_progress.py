"""Tests of ``scripts/progress.py``: samples expected and done in a run of the workers.

Attributes:
    progress: Module of ``scripts/progress.py``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from tests.conftest import REPO_ROOT


def _load():  # type: ignore[no-untyped-def]
    """Loads ``scripts/progress.py`` as the module ``wmb_progress``.

    Returns:
        The loaded module.
    """
    spec = importlib.util.spec_from_file_location(
        "wmb_progress", REPO_ROOT / "scripts" / "progress.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


progress = _load()


def _jsonl(path: Path, rows: list[dict[str, object]], tail: str = "") -> None:
    """Writes rows as JSON lines, followed by an optional tail.

    Args:
        path: File to write.
        rows: Rows.
        tail: Text written after the last line, such as a half-written row.
    """
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n" + tail, encoding="utf-8")


def test_expected_counts_samples_of_prompt_items(tmp_path: Path) -> None:
    """Checks the expected samples: ``n`` for an item with a prompt, 1 for an item with code.

    Args:
        tmp_path: Temporary directory of the test.
    """
    items = tmp_path / "items.jsonl"
    _jsonl(items, [{"item_id": "p1", "prompt_messages": [{"role": "user"}], "n": 6},
                   {"item_id": "s1", "prompt_messages": None, "code": "x", "n": 1},
                   {"item_id": "s2", "prompt_messages": None, "code": "y", "n": 6}])  # fmt: skip
    assert progress.expected(items) == 8


def test_done_counts_each_sample_once(tmp_path: Path) -> None:
    """Checks that each sample is counted once, and a half-written last line is ignored.

    The mean time is that of the samples counted; a missing file gives no sample.

    Args:
        tmp_path: Temporary directory of the test.
    """
    results = tmp_path / "results.jsonl"
    rows = [{"item_id": "a", "sample_index": 0, "elapsed_s": 1.0},
            {"item_id": "a", "sample_index": 1, "elapsed_s": 3.0},
            {"item_id": "a", "sample_index": 0, "elapsed_s": 2.0}]  # fmt: skip
    _jsonl(results, rows, tail='{"item_id": "b", "sampl')
    assert progress.done(results) == (2, 2.5)
    assert progress.done(tmp_path / "missing.jsonl") == (0, None)
