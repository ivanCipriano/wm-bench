"""``scripts/p7c_flip_rate.py`` (P7.c(1), step 0): classes of the detection rows, counts per table.

Attributes:
    REPO_ROOT: Folder two levels above this file, where ``scripts/`` is.
    fr: Module ``scripts/p7c_flip_rate.py``, loaded from its file.
    SITE: Site with a vote: function, line, channel, rank, vote, read value.
    UNREAD: Site of the ``names`` channel without a vote.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    """Returns ``scripts/p7c_flip_rate.py`` loaded from its file."""
    spec = importlib.util.spec_from_file_location(
        "wmb_p7c_flip_rate", REPO_ROOT / "scripts" / "p7c_flip_rate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fr = _load()
SITE = ["f", 1, "square", 0, 1, 1]
UNREAD = ["f", 1, "names", 0, None, None]


def test_row_category() -> None:
    """Checks the category of a detection row for every status and ``extra``."""
    assert fr.row_category("OK", json.dumps({"sites": [SITE, UNREAD]})) == ("sites", True)
    assert fr.row_category("OK", json.dumps({"sites": [UNREAD]})) == ("sites", False)
    assert fr.row_category("FAILED", json.dumps({"reason": "no_sites"})) == (
        "FAILED:no_sites",
        False,
    )
    assert fr.row_category("FAILED", json.dumps({"error": "boom\ntrace"})) == ("FAILED:boom", False)
    assert fr.row_category("FAILED", "{}") == ("FAILED:unknown", False)
    assert fr.row_category("NOT_APPLICABLE", None) == ("NOT_APPLICABLE", False)
    assert fr.row_category("OK", json.dumps({"sites": []})) == ("OK_no_sites", False)
    assert fr.row_category("OK", "") == ("no_extra", False)
    assert fr.row_category("OK", "not json") == ("no_extra", False)
    assert fr.row_category("WEIRD", "{}") == ("other_status", False)


def test_count_table_and_unexplained() -> None:
    """Checks the counts of a detection table and the rows left unexplained."""
    table = pd.DataFrame(
        {
            "status": ["OK", "OK", "FAILED", "OK", "NOT_APPLICABLE"],
            "extra_json": [
                json.dumps({"sites": [SITE]}),
                json.dumps({"sites": [UNREAD]}),
                json.dumps({"reason": "syntax_error"}),
                json.dumps({"n_sites": 0}),
                None,
            ],
        }
    )
    c = fr.count_table(table)
    assert c == {
        "total": 5,
        "sites": 2,
        "no_votes": 1,
        "reasons": {"FAILED:syntax_error": 1, "OK_no_sites": 1, "NOT_APPLICABLE": 1},
    }
    assert fr.unexplained(c) == 1


def test_chosen_points() -> None:
    """Checks the attack points chosen per level and attack."""
    assert fr.chosen("L1", "T2.4k", "anything")
    assert fr.chosen("L2", "T1.4", "23f6be2801c3")
    assert not fr.chosen("L2", "T1.4", "ffffffffffff")
    assert fr.chosen("L2", "T2.5", "ffffffffffff")  # no point listed: the whole grid
    assert not fr.chosen("L3", "T1.6", "ffffffffffff")


def _s(fid: str, channel: str, rank: int, vote: int | None) -> list[object]:
    """Returns a site of function ``fid`` with the same vote and read value.

    Args:
        fid: Function of the site.
        channel: Name of the carrier, such as ``names`` or ``square``.
        rank: Rank of the site in its channel.
        vote: Vote of the site, ``None`` if unread.
    """
    return [fid, 1, channel, rank, vote, vote]


def _counts(row: np.ndarray) -> dict[str, int]:
    """Returns a row of counts as a dictionary keyed by ``fr.COUNTS``.

    Args:
        row: Counts in the order of ``fr.COUNTS``.
    """
    return dict(zip(fr.COUNTS, (int(x) for x in row), strict=True))


def test_compare_sites_categories() -> None:
    """Checks the counts per channel: common, flipped, erased, gone and new sites."""
    clean = [_s("f", "square", 0, 1), _s("f", "square", 1, 0), _s("f", "names", 0, 1),
             _s("f", "names", 1, 1), _s("g", "operand_order", 0, 1)]  # fmt: skip
    attacked = [_s("f", "square", 0, 0), _s("f", "square", 1, 0), _s("f", "names", 0, None),
                _s("h", "operand_order", 0, 1)]  # fmt: skip
    got = {c: _counts(r) for c, r in fr.compare_sites(clean, attacked).items()}
    assert got["square"] == {"common": 2, "voted": 2, "flips": 1, "erased": 0, "clean_sites": 2,
                             "gone": 0, "attacked_sites": 2, "new": 0, "dup": 0,
                             "voted_aligned": 2, "flips_aligned": 1}  # fmt: skip
    assert got["names"]["erased"] == 1 and got["names"]["gone"] == 1
    assert got["names"]["voted"] == 0
    assert got["operand_order"]["gone"] == 1 and got["operand_order"]["new"] == 1


def test_compare_sites_self_and_duplicates() -> None:
    """Checks that a code compared with itself has no flips and counts duplicate sites apart."""
    clean = [_s("f", "square", 0, 1), _s("f", "square", 0, 0), _s("f", "names", 0, 1)]
    same = {c: _counts(r) for c, r in fr.compare_sites(clean, clean).items()}
    assert same["square"]["dup"] == 1 and same["square"]["clean_sites"] == 0
    assert all(v["flips"] == v["gone"] == v["new"] == 0 for v in same.values())
    assert same["names"]["voted"] == 1


def test_pair_counts_states() -> None:
    """Checks the state of every (clean, attacked) pair and the flips per problem and channel."""
    clean = pd.DataFrame({"sample_id": ["m1", "m2"], "problem_key": ["p1", "p2"],
                          "sites": [[_s("f", "square", 0, 1)], None]})  # fmt: skip
    attacked = pd.DataFrame({"sample_id": ["a1", "a2", "a3", "a4"],
                             "parent_id": ["m1", "m2", "m1", "m1"],
                             "sites": [[_s("f", "square", 0, 0)], [_s("f", "square", 0, 0)],
                                       None, [_s("f", "square", 0, 1)]]})  # fmt: skip
    status = {"a1": "APPLIED", "a2": "APPLIED", "a3": "APPLIED", "a4": "UNCHANGED"}
    per, states = fr.pair_counts(clean, attacked, status)
    assert dict(states) == {"used": 1, "clean_no_sites": 1, "attacked_no_sites": 1,
                            "UNCHANGED": 1}  # fmt: skip
    assert _counts(per[("p1", "square")])["flips"] == 1


def test_ratio_ci() -> None:
    """Checks the ratio and its bootstrap interval, averaged over models; NaN without votes."""
    num = np.array([[1, 0, 1, 0]])
    den = np.array([[1, 1, 1, 1]])
    v, lo, hi = fr.ratio_ci(num, den, seed=1, n_boot=200)
    assert v == 0.5 and 0 <= lo <= v <= hi <= 1
    two = fr.ratio_ci(np.array([[1, 1], [0, 0]]), np.array([[1, 1], [1, 1]]), 1, 50)
    assert two[0] == 0.5 and two[1] == two[2] == 0.5  # mean of the two models, always 1 and 0
    nan = fr.ratio_ci(np.array([[0, 0]]), np.array([[0, 0]]), 1, 10)
    assert np.isnan(nan[0])


def test_short_point_and_t5_7() -> None:
    """Checks the short label of an attack point and the points of tables 5-7."""
    sha = "84964623c2d2aefb9ca3de0d571417fdbe6e78b4a5a7027a3ba2ff34c3b39fe7"
    assert fr.short_point("T2.2", {"attacker": "x", "prompt_sha256": sha}) == (
        "T2.2 variant=conservative"
    )
    assert fr.short_point("T2.1", {"b": "all", "ruff_rules": [1]}) == "T2.1 b=all"
    assert fr.short_point("T1.1", {}) == "T1.1"
    assert fr.in_t5_7("L1", "T1.4", {"name_kind": "natural", "ratio": 1.0})
    assert not fr.in_t5_7("L1", "T1.4", {"name_kind": "natural", "ratio": 0.5})
    assert not fr.in_t5_7("L3", "T2.4k", {"k": 1})


def test_tables_and_heatmap(tmp_path: Path) -> None:
    """Checks the tables 5-7, their Markdown form and the heatmap files.

    Args:
        tmp_path: Temporary directory of the test.
    """
    rows = pd.DataFrame({
        "model": ["mean"] * 4, "t5_7": [True] * 4, "config": ["prudent"] * 4,
        "level": ["L1"] * 4, "point": ["T1.1", "T1.1", "T1.6 caps=keep", "T1.6 caps=keep"],
        "channel": ["square", "ALL", "square", "ALL"], "flip": [0.0, 0.1, 0.2, np.nan],
    })  # fmt: skip
    tabs = fr.t5_7_tables(rows)
    tab = tabs[("prudent", "L1")]
    assert list(tab.index) == ["square", "ALL"] and list(tab.columns) == ["T1.1", "T1.6 caps=keep"]
    assert "| square | 0.000 | 0.200 |" in fr.md_table(tab)
    fr.heatmap({"prudent": tab}, tmp_path / "h.png", tmp_path / "h.pdf")
    assert (tmp_path / "h.png").stat().st_size > 0 and (tmp_path / "h.pdf").stat().st_size > 0


def test_split_flips_aligned_shifted_module() -> None:
    """Checks the flips split into aligned, shifted and module-level groups."""
    clean = [_s("f", "names", 0, 1), _s("f", "names", 1, 0), ["", 0, "names", 0, 1, 1],
             _s("g", "names", 0, 1), _s("g", "names", 1, 0)]  # fmt: skip
    # f: same number of sites, one vote changed (aligned); module unchanged;
    # g: a site added at the top shifts the ranks (shifted), both votes change
    attacked = [_s("f", "names", 0, 0), _s("f", "names", 1, 0), ["", 0, "names", 0, 1, 1],
                _s("g", "names", 0, 0), _s("g", "names", 1, 1), _s("g", "names", 2, 0)]  # fmt: skip
    c = fr.split_flips(clean, attacked, ("names",))
    assert (c["voted_aligned"], c["flips_aligned"]) == (3, 1)
    assert (c["voted_shifted"], c["flips_shifted"]) == (2, 2)
    assert (c["voted_module"], c["flips_module"]) == (1, 0)
    assert (c["voted_function"], c["flips_function"]) == (4, 3)
    assert (c["groups_aligned"], c["groups_shifted"]) == (2, 1)
    lines = fr.show_groups(clean, attacked, ("names",))
    assert any("f/1 names [aligned] flipped ranks [0]" in x for x in lines)
    assert any("g/1 names [shifted 2->3]" in x for x in lines)
    assert not any("<module>" in x for x in lines)
    assert fr.split_flips(clean, attacked, ("square",)) == fr.Counter()


def test_sample_picks_and_t3_1_label() -> None:
    """Checks the samples picked for the report and the label of T3.1."""
    def c(a: int, s: int) -> fr.Counter:
        """Returns a counter with these aligned and shifted flips.

        Args:
            a: Aligned flips.
            s: Shifted flips.
        """
        return fr.Counter({"flips_aligned": a, "flips_shifted": s})

    flagged = [("s4", "p", c(1, 0)), ("s1", "p", c(0, 1)), ("s3", "p", c(0, 2)),
               ("s2", "p", c(1, 0))]  # fmt: skip
    assert [x[0] for x in fr.sample_picks(flagged)] == ["s1", "s3", "s2"]
    sha = "84964623c2d2aefb9ca3de0d571417fdbe6e78b4a5a7027a3ba2ff34c3b39fe7"
    assert fr.short_point("T3.1", {"key_id": "k2", "prompt_sha256": sha}) == "T3.1"


def test_compare_sites_aligned_only() -> None:
    """Checks that the aligned counts include only functions with the same number of sites."""
    clean = [_s("f", "names", 0, 1), _s("f", "names", 1, 0), _s("g", "square", 0, 1)]
    # f: an added site shifts the ranks (not aligned); g: same number, vote changed
    attacked = [_s("f", "names", 0, 0), _s("f", "names", 1, 1), _s("f", "names", 2, 0),
                _s("g", "square", 0, 0)]  # fmt: skip
    got = {c: _counts(r) for c, r in fr.compare_sites(clean, attacked).items()}
    assert (got["names"]["flips"], got["names"]["voted"]) == (2, 2)
    assert (got["names"]["flips_aligned"], got["names"]["voted_aligned"]) == (0, 0)
    assert (got["square"]["flips_aligned"], got["square"]["voted_aligned"]) == (1, 1)


def test_applied_type() -> None:
    """Checks the type of the only transformation applied, ``None`` otherwise."""
    assert fr.applied_type(json.dumps({"applied": ["comparison_flip"]})) == "comparison_flip"
    assert fr.applied_type(json.dumps({"applied": []})) is None
    assert fr.applied_type(json.dumps({"applied": ["a", "b"]})) is None
    assert fr.applied_type("not json") is None
    assert fr.applied_type(None) is None


def test_hits_follow_metrics_decision() -> None:
    """Checks that the hits follow the decision of the metrics."""
    table = pd.DataFrame({"score": [2.0, 1.0, None, 3.0], "status": ["OK", "OK", "OK", "FAILED"],
                          "embed_status": ["OK", "OK", "OK", "OK"]})  # fmt: skip
    assert fr.hits(table, 1.5).tolist() == [True, False, False, False]


def test_tpr_table_paired_delta_and_few_samples() -> None:
    """Checks the TPR table: paired delta per model and mean, and the flag for few samples."""
    parts = {
        ("multimark", "prudent", "comparison_flip"): {
            "deep": np.array([("p1", True, True), ("p2", False, True)] * 20, dtype=object),
            "qwen": np.array([("p1", True, True), ("p2", True, True)] * 20, dtype=object),
        },
        ("multimark", "prudent", "ruff:use-any"): {
            "qwen": np.array([("p1", False, True)] * 5, dtype=object),
        },
    }
    tpr = fr.tpr_table(parts, 1, 50, lambda a, b, c: 3)
    row = {(r.type, r.model): r for r in tpr.itertuples()}
    deep, mean = row[("comparison_flip", "deep")], row[("comparison_flip", "mean")]
    assert deep.tpr_attacked == 0.5 and deep.tpr_clean == 1 and deep.delta_tpr == 0.5
    assert row[("comparison_flip", "qwen")].delta_tpr == 0
    assert mean.tpr_attacked == 0.75 and mean.delta_tpr == 0.25 and mean.n == 40
    assert mean.delta_tpr_lo <= mean.delta_tpr <= mean.delta_tpr_hi
    assert row[("ruff:use-any", "qwen")].few and not deep.few
    assert row[("ruff:use-any", "qwen")].delta_tpr == 1


def test_agreement_split_and_table() -> None:
    """Checks the agreement of new and common sites, and its table per model and mean."""
    clean = [["f", 1, "compare_dir", 0, 1, 1], ["f", 1, "names", 0, None, None]]
    agree = {("f", 1, "compare_dir", 0): 1, ("f", 1, "names", 0): 0, ("f", 1, "loop", 0): 1,
             ("f", 1, "loop", 1): 0, ("f", 1, "loop", 2): 1}  # fmt: skip
    counts = fr.agreement_split(clean, agree)
    assert counts.tolist() == [3, 2, 2, 1]  # new 3 (2 agreeing), common 2 (1 agreeing)
    parts = {("multimark", "prudent", "for_to_while"): {
        "deep": {"p1": counts, "p2": np.array([1, 0, 0, 0])},
        "qwen": {"p1": np.array([4, 2, 1, 1])},
    }}  # fmt: skip
    tab = fr.agreement_table(parts, 1, 50, lambda a, b, c: 3)
    row = {r.model: r for r in tab.itertuples()}
    assert row["deep"].new_votes == 4 and row["deep"].new_agree == 0.5
    assert row["mean"].new_votes == 8 and row["mean"].new_agree == 0.5
    assert row["deep"].common_agree == 0.5 and row["mean"].chance is True


def test_vote_agreement_matches_library_detect() -> None:
    """Checks that the vote agreement matches the library ``detect``; ``None`` for broken code."""
    lib = REPO_ROOT / "third_party" / "multimark"
    if str(lib) not in sys.path:
        sys.path.insert(0, str(lib))
    from multimark.config import Config
    from multimark.detect import detect
    from multimark.embed import default_proposer, embed

    cfg = Config(registry_seed=1, message_bits=24)
    message = "1" * 12 + "0" * 12
    code = (
        "def f(a, b):\n    total = 0\n    for i in range(len(a)):\n        if a[i] > b:\n"
        "            total += a[i]\n    return total\n"
    )
    marked = embed(code, message, 7, cfg, default_proposer(cfg)).code
    for text in (marked, code):
        res = detect(text, message, 7, cfg, registry_sizes=(1,))
        agree, total = fr.vote_agreement(text, message, 7, cfg)
        assert total == res.extra["agreement"] == sum(agree.values())
        keys = {(str(s[0]), int(s[1]), str(s[2]), int(s[3])) for s in res.extra["sites"]
                if s[5] is not None}  # fmt: skip
        assert set(agree) == keys
    assert fr.vote_agreement("def broken(:\n", message, 7, cfg) is None


def _tpr_frame() -> pd.DataFrame:
    """Returns a TPR table with three types of transformation and fixed values."""
    rows = []
    for ty, model, n, few in [("comparison_flip", "qwen", 40, False),
                              ("comparison_flip", "deep", 40, False),
                              ("comparison_flip", "mean", 40, False),
                              ("ruff:use-any", "qwen", 5, True), ("ruff:use-any", "mean", 5, True),
                              ("ruff:inline-immediately-returned-variable", "qwen", 300, False),
                              ("ruff:inline-immediately-returned-variable", "deep", 37, False),
                              ("ruff:inline-immediately-returned-variable", "mean", 37,
                               False)]:  # fmt: skip
        row = {"method": "multimark", "config": "prudent", "type": ty, "model": model, "n": n,
               "few": few}  # fmt: skip
        for m, v in zip(fr.TPR_MEASURES, (0.9, 0.5, 0.4), strict=True):
            row.update({m: v, f"{m}_lo": v - 0.1, f"{m}_hi": v + 0.1})
        rows.append(row)
    return pd.DataFrame(rows)


def test_by_type_tables_and_outputs(tmp_path: Path) -> None:
    """Checks the tables per transformation type and the files written.

    Args:
        tmp_path: Temporary directory of the test.
    """
    tpr = _tpr_frame()
    base = {"method": "multimark", "config": "prudent", "model": "mean"}
    rows = pd.DataFrame([
        {**base, "type": "comparison_flip", "channel": "compare_dir", "flip_aligned": 0.9},
        {**base, "type": "comparison_flip", "channel": "ALL", "flip_aligned": 0.2},
        {**base, "type": "ruff:use-any", "channel": "ALL", "flip_aligned": 0.0},
    ])  # fmt: skip
    flip, table = fr.by_type_tables(rows, tpr)
    tab = flip["prudent"]
    assert list(tab.columns) == ["compare_dir", "ALL"]
    assert list(tab.index) == ["comparison_flip", "ruff:use-any *"]
    assert list(table.columns.get_level_values(1)) == list(fr.TPR_MEASURES)
    assert table.loc["comparison_flip", ("prudent", "delta_tpr")] == "0.400"
    assert table.loc["ruff:use-any", ("prudent", "tpr_clean")] == "0.900*"
    inline = "ruff:inline-immediately-returned-variable"
    assert {inline, f"{inline} [qwen]", f"{inline} [deep]"} <= set(table.index)
    assert "comparison_flip [qwen]" not in table.index
    for col in ("flip", "gone", "new"):
        rows[col] = 0.0
        rows[f"{col}_lo"] = rows[f"{col}_hi"] = 0.0
    rows["flip_aligned_lo"] = rows["flip_aligned_hi"] = 0.0
    rows["voted"] = rows["voted_aligned"] = 1
    new_sites = pd.DataFrame([{"method": "multimark", "config": "prudent",
                               "type": "for_to_while", "model": "mean", "new_votes": 8,
                               "new_agree": 0.5, "new_agree_lo": 0.4, "new_agree_hi": 0.6,
                               "common_votes": 4, "common_agree": 0.9,
                               "chance": True}])  # fmt: skip
    fr.write_by_type(rows, tpr, new_sites, tmp_path / "out")
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(fr.BY_TYPE_FILES)
