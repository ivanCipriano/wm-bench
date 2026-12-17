"""``scripts/report_capacity.py``: the tables are not overwritten.

Second round of P2: same file name as the first round, different configuration.

Attributes:
    cap: Module ``scripts/report_capacity.py``, loaded from its file.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit.test_inventory_scripts import _load

cap = _load("report_capacity")


def test_tables_are_written_once(tmp_path: Path) -> None:
    """Checks that a table is rewritten only with the same content, and refused otherwise.

    Args:
        tmp_path: Temporary directory of the test.
    """
    path = tmp_path / "capacity" / "capacity_by_sites_x.csv"
    rows = [{"band": "1-7", "n": 3}]
    cap.write_table(path, rows)
    first = path.read_bytes()
    cap.write_table(path, rows)  # same content: no error, same file
    assert path.read_bytes() == first
    with pytest.raises(cap.CapacityError, match="another --out-dir"):
        cap.write_table(path, [{"band": "1-7", "n": 4}])
    assert path.read_bytes() == first
