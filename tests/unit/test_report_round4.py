"""``scripts/report_round4.py``: the two rules of v1.3.10, the fallback and the mean sites.

The rules are prudent and high capacity; the fallback is that of ``names.suffix_by_type``; fake
measures (no store).

Attributes:
    script: Module ``scripts/report_round4.py``, loaded from its file.
    Config: Configuration class of ``report_round4``.
    CELLS: Cells of the fake report, ``<model> <level>``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tests.unit.test_inventory_scripts import _load

script = _load("report_round4")
Config = script.Config
CELLS = ["qwen L1", "qwen L2", "deepseek L1", "deepseek L2"]


def test_embed_extras_fallback_and_sites(tmp_path: Path) -> None:
    """Checks the embedding extras, the fallback statistics and the mean sites.

    Args:
        tmp_path: Temporary directory of the test.
    """
    rows = [
        {"status": "OK", "extra": {"n_sites": 30, "n_structural_sites": 20, "n_name_sites": 10,
                                   "n_renamed": 4, "n_names_type_fallback": 1}},
        {"status": "PARTIAL", "extra": {"n_sites": 10, "n_structural_sites": 8, "n_name_sites": 2,
                                        "n_renamed": 2, "n_names_type_fallback": 0}},
        {"status": "FAILED", "extra": {"n_sites": 0, "n_structural_sites": 0, "n_name_sites": 0,
                                       "n_renamed": 0, "n_names_type_fallback": 0}},
    ]  # fmt: skip
    (tmp_path / "results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    extras = script.embed_extras(tmp_path)
    assert [e["status"] for e in extras] == ["OK", "PARTIAL", "FAILED"]
    f = script.fallback_stats(extras)
    assert (f["n"], f["total"], f["samples"], f["renamed"]) == (3, 1, 1, 6)
    assert f["share"] == pytest.approx(1 / 6)
    s = script.site_stats(extras)
    assert s["n_sites"] == pytest.approx(40 / 3) and s["n_name_sites"] == 4
    # option off: field absent, no count
    off = script.fallback_stats([{"status": "OK", "n_renamed": 3}])
    assert off["with_field"] == 0 and math.isnan(off["total"]) and math.isnan(off["share"])
    assert script.embed_extras(tmp_path / "missing") == []


class FakeStore:
    """Store in memory with ``exists`` and ``read_table``.

    Attributes:
        data: Tables keyed by artifact path.
    """
    def __init__(self, data: dict[str, pd.DataFrame]) -> None:
        """Keeps the tables.

        Args:
            data: Tables keyed by artifact path.
        """
        self.data = data

    def exists(self, ref: Any) -> bool:
        """Tells whether a table is stored at the path of the reference.

        Args:
            ref: Reference whose path is the key in ``data``.
        """
        return str(ref.path) in self.data

    def read_table(self, ref: Any) -> pd.DataFrame:
        """Returns the table at the path of the reference.

        Args:
            ref: Reference whose path is the key in ``data``.
        """
        return self.data[str(ref.path)]


def test_logreg_cell() -> None:
    """Checks the logreg AUROC of a cell and NaN for a missing cell."""
    from bench.pipeline.stages.imperceptibility import imperceptibility_ref

    c = Config("multimark", "abc123abc123", "r4_B")
    ref = imperceptibility_ref("multimark", "qwen", "abc123abc123", "L1", "python", "dev")
    table = pd.DataFrame({"name": ["codebleu", script.LOGREG], "value": [0.5, 0.62],
                          "ci_low": [None, 0.58], "ci_high": [None, 0.66]})  # fmt: skip
    store = FakeStore({str(ref.path): table})
    assert script.logreg_cell(store, c, "qwen", "L1", "python", "dev") == (0.62, 0.58, 0.66)
    assert all(math.isnan(x) for x in script.logreg_cell(store, c, "qwen", "L2", "python", "dev"))


def _data(label: str, method: str, mean: float, logreg: float, rename: float = 0.0,
          dp: float = 1.0, fpr: float = 0.005, renames: float = 2.0) -> Any:  # fmt: skip
    """Returns fake data of one configuration, the same in every cell.

    Args:
        label: Short name such as ``r4_B``.
        method: ``mcss`` or ``multimark``.
        mean: Mean detection rate on S.
        logreg: Logreg AUROC of every cell.
        rename: Rate of inconsistent renaming of every cell.
        dp: Largest ΔPass@1, in points.
        fpr: FPR of every level.
        renames: Mean renames per sample.
    """
    d = script.ConfigData(Config(method, f"{abs(hash(label)) % 10**12:012d}", label))
    d.mean_s, d.dp_max, d.renames = mean, dp, renames
    d.fprs = {"L1": fpr, "L2": fpr}
    d.logreg = {cell: (logreg, logreg - 0.02, logreg + 0.02) for cell in CELLS}
    d.rename_rate = dict.fromkeys(CELLS, rename)
    d.fallback = {cell: script.fallback_stats([]) for cell in CELLS}
    d.sites = {cell: script.site_stats([]) for cell in CELLS}
    return d


def _round4(items: list[Any]) -> Any:
    """Returns a round 4 report built without reading the store, with these points.

    Args:
        items: Fake data of every configuration.
    """
    r4 = object.__new__(script.Round4)
    r4.configs = [d.config for d in items]
    r4.data = {d.config.name: d for d in items}
    r4.cells = list(CELLS)
    return r4


def _ranked(lines: list[str], title: str) -> list[str]:
    """Returns the configurations listed under a section title, in order.

    Args:
        lines: Report text split into rows.
        title: Start of the section title.
    """
    start = next(i for i, ln in enumerate(lines) if ln.startswith(title))
    out = []
    for ln in lines[start + 1 :]:
        if not ln.startswith("    "):
            break
        out.append(ln.split()[1])
    return out


def test_rules_of_v1_3_10() -> None:
    """Checks the two rules of v1.3.10 and the table of the constraints."""
    items = [
        _data("mcss_new", "mcss", 0.95, 0.80),
        _data("multimark", "multimark", 0.60, 0.55),  # base: logreg 0.55, limit 0.65
        _data("r4_B", "multimark", 0.70, 0.60),  # prudent
        _data("r4_C", "multimark", 0.705, 0.64, renames=1.0),  # tie with r4_D: fewer renames
        _data("r4_D", "multimark", 0.71, 0.78, renames=3.0),  # below mcss, above base + 0.10
        _data("r4_D_sfx", "multimark", 0.90, 0.79, rename=0.02),  # inconsistent renames > 1%
        _data("r4_C_sfx", "multimark", 0.88, 0.70, dp=3.5),  # ΔPass@1 beyond 3 pp
        _data("r4_B_sfx", "multimark", 0.85, 0.81),  # above mcss in every cell
    ]
    items[-1].logreg["qwen L1"] = (0.79, 0.77, 0.81)  # below mcss in one cell only: not enough
    r4 = _round4(items)
    base, mcss = items[1].config, items[0].config
    lines = r4.ranking_section(base, mcss)
    rule1 = _ranked(lines, "## rule 1")
    rule2 = _ranked(lines, "## rule 2")
    # rule 1: r4_C (0.705) and r4_B (0.70) within 0.01 of the best: fewer renames wins
    assert rule1[:2] == ["r4_C", "r4_B"] and "r4_D" not in rule1 and "mcss_new" not in rule1
    # rule 2: r4_D_sfx out for the renames, r4_C_sfx for ΔPass@1, r4_B_sfx for mcss
    assert rule2[0] == "r4_C" and "r4_D" in rule2
    assert not {"r4_D_sfx", "r4_C_sfx", "r4_B_sfx", "mcss_new"} & set(rule2)
    # without the renaming constraint rule 1 keeps the first place: no extra line
    assert not any("without the renaming constraint" in ln for ln in lines)
    assert any("one working point" in ln for ln in lines)
    table = r4.lines(base, mcss)
    assert any(ln.startswith("## constraints per configuration") for ln in table)
    row = next(ln for ln in table if ln.strip().startswith("r4_D "))
    assert "yes" in row.split() and "0.230" in row  # below mcss; Δbase 0.78 − 0.55
    assert "qwen L1 0.600 [0.580,0.620] (+0.050, -0.200)" in "\n".join(table)


def test_missing_measures_count_as_not_met() -> None:
    """Checks that a missing measure counts as a constraint not met."""
    items = [_data("mcss_new", "mcss", 0.95, 0.80), _data("multimark", "multimark", 0.6, 0.55),
             _data("r4_B", "multimark", 0.7, 0.6)]  # fmt: skip
    items[2].logreg["deepseek L2"] = (math.nan, math.nan, math.nan)
    lines = _round4(items).ranking_section(items[1].config, items[0].config)
    assert _ranked(lines, "## rule 1") == ["multimark"]  # the base meets its own constraint
    assert _ranked(lines, "## rule 2") == ["multimark"]
    assert any(ln.strip().startswith("incomplete") and "r4_B" in ln for ln in lines)


def test_extras_section_lists_only_configurations_with_the_option() -> None:
    """Checks that the fallback section lists only the configurations with the option."""
    items = [_data("multimark", "multimark", 0.6, 0.55), _data("r4_B_sfx", "multimark", 0.7, 0.6)]
    with_option = [{"status": "OK", "n_sites": 12, "n_structural_sites": 8, "n_name_sites": 4,
                    "n_renamed": 5, "n_names_type_fallback": 2}]  # fmt: skip
    items[1].fallback = {cell: script.fallback_stats(with_option) for cell in CELLS}
    items[1].sites = {cell: script.site_stats(with_option) for cell in CELLS}
    text = "\n".join(_round4(items).extras_section())
    fallback = text.split("## mean sites")[0]
    assert "r4_B_sfx" in fallback and "multimark " not in fallback.split("\n", 2)[2]
    assert "40.00%" in fallback  # 2 fallbacks out of 5 renamed names
    sites = text.split("## mean sites")[1]
    assert "12.000" in sites and "no embedding results" in sites  # the base without results


def test_main_checks(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Checks the refusals: test split, existing report, unknown ``--base``, missing library.

    Args:
        tmp_path: Temporary directory of the test.
        capsys: Pytest fixture that captures stdout and stderr.
    """
    base = ["--config", "mcss:aaaaaaaaaaaa:mcss_new_3c47a1f", "--config",
            "multimark:bbbbbbbbbbbb:multimark"]  # fmt: skip
    assert script.main([*base, "--split", "test"]) == 1
    existing = tmp_path / "log.txt"
    existing.write_text("x", encoding="utf-8")
    assert script.main([*base, "--report", str(existing)]) == 1
    assert script.main([*base, "--base", "nope"]) == 1
    assert "--base nope" in capsys.readouterr().err
    assert script.main([*base, "--multimark", str(tmp_path)]) == 1  # no rename_check.py
    assert "rename_check.py not found" in capsys.readouterr().err
