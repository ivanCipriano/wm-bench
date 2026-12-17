"""CodeNet selection of the check of ``mcss`` (``PIPELINE_metodo.md`` §4.4 item 2).

The selection follows the decision of 13 November; ``PIPELINE_metodo.md`` is the specification of
the MultiMark library. The tests cover the pool (``export_inventory_inputs.pool_rows`` and
``extra_rows`` of the enlarged pool), the passing of ``role`` in ``inventory_sites.py``, the
selection of the 32-39 bit band without widening (``select_mcss_selftest.py``) and the detail of the
band (``mcss_band_detail.py``).

Attributes:
    export: Module ``scripts/export_inventory_inputs.py``, loaded from its file.
    inv: Module ``scripts/inventory_sites.py``, loaded from its file.
    sel: Module ``scripts/select_mcss_selftest.py``, loaded from its file.
    detail: Module ``scripts/mcss_band_detail.py``, loaded from its file.
    SEED: Global seed of the pool.
    SELECTION: CodeNet selection of M9 with two problems, one test and one dev.
    SPLITS: Split of the two problems of ``SELECTION``.
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from bench_contracts import derive_seed

from tests.unit.test_inventory_scripts import LIBRARY, _load, needs_library

export = _load("export_inventory_inputs")
inv = _load("inventory_sites")
sel = _load("select_mcss_selftest")
detail = _load("mcss_band_detail")

SEED = 20261001
SELECTION = {
    "problems": [
        {
            "problem_key": "codenet/p00001",
            "submissions": {
                "python": {
                    "canonical": {"submission_id": "s1", "ext": "py"},
                    "negatives": [{"submission_id": "s2", "ext": "py"}],
                }
            },
        },
        {
            "problem_key": "codenet/p00002",
            "submissions": {
                "python": {
                    "canonical": {"submission_id": "s5", "ext": "py"},
                    "negatives": [{"submission_id": "s6", "ext": "py"}],
                }
            },
        },
    ]
}
SPLITS: dict[str, str | None] = {"codenet/p00001": "test", "codenet/p00002": "dev"}




def test_submission_roles_follow_the_problem_split() -> None:
    """Checks that the role of every submission follows the split of its problem."""
    roles = export.submission_roles(SELECTION, SPLITS)
    assert roles == {
        ("p00001", "s1"): "canonical_test",
        ("p00001", "s2"): "negative_test",
        ("p00002", "s5"): "canonical_dev",
        ("p00002", "s6"): "negative_dev",
    }


def _write(root: Path, pid: str, sub: str, code: str) -> Path:
    """Writes a CodeNet Python submission under ``root`` and returns its path.

    Args:
        root: Folder of the CodeNet data.
        pid: CodeNet problem, such as ``p00001``.
        sub: CodeNet submission, such as ``s1``; also the file name.
        code: Source text, written as UTF-8 bytes.
    """
    path = root / pid / "Python" / f"{sub}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(code.encode("utf-8"))
    return path


def test_pool_excludes_test_negatives_and_canonicals(tmp_path: Path) -> None:
    """Checks that the pool leaves out the test canonicals and negatives, also by code.

    Args:
        tmp_path: Temporary directory of the test.
    """
    files = [
        _write(tmp_path, "p00001", "s1", "print(1)\r\n"),  # test canonical: excluded by role
        _write(tmp_path, "p00001", "s2", "print(2)\n"),  # test negative: excluded by role
        _write(tmp_path, "p00001", "s3", "print(3)\n"),  # same code as a negative: excluded
        _write(tmp_path, "p00009", "s4", "print(1)\n"),  # same code as the canonical: excluded
        _write(tmp_path, "p00002", "s5", "print(5)\r\n"),  # dev canonical: kept
        _write(tmp_path, "p00002", "s6", "print(6)\n"),  # dev negative: kept
        _write(tmp_path, "p00009", "s9", "x = 1\ny = 2\n"),  # problem not chosen: kept
    ]
    roles = export.submission_roles(SELECTION, SPLITS)
    rows, stats = export.pool_rows(files, roles, SPLITS, {"print(2)\n", "print(3)\n"})
    assert [r["sample_id"] for r in rows] == [
        "codenet/p00002/python/s5",
        "codenet/p00002/python/s6",
        "codenet/p00009/python/s9",
    ]
    assert [r["role"] for r in rows] == ["canonical_dev", "negative_dev", "unselected"]
    assert [r["split"] for r in rows] == ["dev", "dev", None]
    assert rows[0]["code"] == "print(5)\n"  # line endings normalized as in the loader
    assert rows[2]["loc"] == 2 and rows[2]["source"] == "codenet_pool"
    assert stats == {
        "excluded_code": 2,
        "excluded_role": 2,
        "files": 7,
        "kept": 3,
        "role=canonical_dev": 1,
        "role=negative_dev": 1,
        "role=unselected": 1,
    }
    # The optional ``role`` field goes in the JSONL only for the rows that have it.
    lines = export.jsonl_bytes(rows).decode("utf-8").splitlines()
    assert list(json.loads(lines[0])) == [*export.ROW_FIELDS, "role"]


def test_pool_group_is_not_in_the_default_export() -> None:
    """Checks that the pool groups are not exported by default."""
    names = {g.name for g in export.groups_for(["m"])}
    assert "L2_codenet_pool" not in names and "L2_codenet_pool_extra" not in names


def test_extra_pool_requires_the_extra_folder(tmp_path: Path) -> None:
    """Checks that the enlarged pool needs ``--extra-data``.

    Args:
        tmp_path: Temporary directory of the test.
    """
    with pytest.raises(export.ExportError, match="requires --extra-data"):
        export.export(None, None, tmp_path, ["m"], ["L2_codenet_pool_extra"])


def test_extra_rows_keep_new_dev_and_unused_code(tmp_path: Path) -> None:
    """Checks that the enlarged pool keeps only new dev and unused code, one per fingerprint.

    Args:
        tmp_path: Temporary directory of the test.
    """
    from bench.data.negatives import code_fingerprint

    splits: dict[str, str | None] = {"codenet/p00002": "dev", "codenet/p00001": "test"}
    files = [
        _write(tmp_path, "p00002", "s20", "a = 1\n"),
        _write(tmp_path, "p00002", "s21", "a  =  1\r\n"),  # same fingerprint as s20
        _write(tmp_path, "p00002", "s22", "print(6)\n"),  # fingerprint of an M9 file
        _write(tmp_path, "p00002", "s23", "print(2)\n"),  # code of a test negative
        _write(tmp_path, "p00002", "s24", "b = 2\nc = 3\n"),
        _write(tmp_path, "p00001", "s25", "z = 0\n"),  # test problem
        _write(tmp_path, "p00077", "s26", "y = 0\n"),  # candidate outside L2: extra_unused
        _write(tmp_path, "p00077", "s27", "b = 2\nc = 3\n"),  # fingerprint of p00002/s24
    ]
    known = {code_fingerprint("print(6)\n")}
    rows, stats = export.extra_rows(files, splits, known, {"print(2)\n"}, SEED)
    first = min(  # between s20 and s21 the first in the order of pick_submissions stays
        ("s20", "s21"), key=lambda sid: derive_seed(SEED, "codenet-sub", "p00002", "python", sid)
    )
    assert [r["sample_id"] for r in rows] == sorted(
        [
            f"codenet/p00002/python/{first}",
            "codenet/p00002/python/s24",
            "codenet/p00077/python/s26",
        ]
    )
    assert [(r["role"], r["split"]) for r in rows] == [
        ("extra_dev", "dev"),
        ("extra_dev", "dev"),
        ("extra_unused", None),
    ]
    assert stats == {
        "extra_files": 8,
        "extra_test_split": 1,
        "extra_excluded_code": 1,
        "extra_duplicate_fingerprint": 3,
        "extra_kept": 3,
        "role=extra_dev": 2,
        "role=extra_unused": 1,
    }
    assert code_fingerprint("b = 2\nc = 3\n") in known  # fingerprints updated


@needs_library
def test_inventory_passes_the_role_through(tmp_path: Path) -> None:
    """Checks that ``inventory_sites.py`` keeps the ``role`` column and its strata.

    Args:
        tmp_path: Temporary directory of the test.
    """
    rows, _ = export.pool_rows(
        [
            _write(tmp_path / "d", "p00002", "s6", "def f(items):\n    out = []\n    return out\n"),
            _write(tmp_path / "d", "p00009", "s9", "total = 0\ntotal = total + 1\n"),
        ],
        export.submission_roles(SELECTION, SPLITS),
        SPLITS,
        set(),
    )
    pool = tmp_path / "L2_codenet_pool.jsonl"
    pool.write_bytes(export.jsonl_bytes(rows))
    summary = tmp_path / "s.txt"
    argv = ["--input", str(pool), "--out-dir", str(tmp_path / "t"), "--library", str(LIBRARY)]
    argv += ["--channels", "extended"]
    assert inv.main([*argv, "--summary", str(summary)]) == 0
    table = tmp_path / "t" / "L2_codenet_pool.canonical-kind_guards-on_params-off.csv"
    with table.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header, got = reader.fieldnames, list(reader)
    assert header is not None and header[: len(inv.INPUT_FIELDS) + 1] == [
        *inv.INPUT_FIELDS,
        "role",
    ]
    assert [r["role"] for r in got] == ["negative_dev", "unselected"]
    text = summary.read_text(encoding="utf-8")
    assert "Inventory L2_codenet_pool [role=unselected]" in text




def test_test_clusters_lists_non_test_problems_sharing_a_cluster() -> None:
    """Checks the list of non-test problems in the same cluster as a test problem."""
    clusters = {"p00001": 0, "p00007": 0, "p00002": 1, "p00008": 1, "p00009": 2}
    splits: dict[str, str | None] = {
        "codenet/p00001": "test",
        "codenet/p00002": "dev",
        "codenet/p00003": "test",  # without cluster
    }
    got = export.test_clusters(clusters, splits)
    assert got == {"test_problems": ["p00001", "p00003"], "same_cluster_as_test": ["p00007"]}




def _row(sid: str, bits: int, *, vars_: int = 10, structural: int = 12, ok: bool = True) -> dict:  # type: ignore[type-arg]
    """Returns a row of an inventory table.

    Args:
        sid: Value of ``sample_id``.
        bits: Value of ``n_bits_v1``.
        vars_: Number of variables; half of them are at module level.
        structural: Number of structural sites.
        ok: Whether the sample was parsed.
    """
    return {
        "sample_id": sid,
        "parse_ok": "True" if ok else "False",
        "n_bits_v1": str(bits),
        "n_vars": str(vars_),
        "n_vars_module": str(vars_ // 2),
        "n_sites_structural": str(structural),
        "n_sites_total": str(vars_ + structural),
    }


def _pool(n: int, *, problems: int | None = None) -> dict[str, Any]:
    """Returns ``n`` submissions spread over ``problems`` problems (default: one each).

    Args:
        n: How many submissions the pool holds.
        problems: How many distinct problems; ``n`` if ``None``.
    """
    problems = problems or n
    return {
        f"codenet/p{i % problems:05}/python/s{i:03}": {
            "problem_key": f"codenet/p{i % problems:05}",
            "role": "unselected",
            "split": None,
        }
        for i in range(n)
    }


def test_constants_follow_pipeline_v12() -> None:
    """Checks band, limits and target of ``PIPELINE_metodo.md`` v1.2."""
    assert sel.BAND == (32, 39) and sel.MAX_FILES == 250 and sel.MIN_FILES == 100
    assert (sel.PAPER_BITS, sel.BITS_TOLERANCE) == (34.6, 0.10)


def test_eligible_drops_test_split_test_clusters_and_parse_errors() -> None:
    """Checks that test split, test clusters and parse errors are not eligible."""
    pool = {
        "codenet/p00001/python/a": {"problem_key": "codenet/p00001", "split": "test"},
        "codenet/p00002/python/b": {"problem_key": "codenet/p00002", "split": None},
        "codenet/p00003/python/c": {"problem_key": "codenet/p00003", "split": "dev"},
        "codenet/p00004/python/d": {"problem_key": "codenet/p00004", "split": None},
    }
    mcss = {s: _row(s, 35) for s in pool}
    mcss["codenet/p00004/python/d"] = _row("codenet/p00004/python/d", 35, ok=False)
    ids, excluded = sel.eligible(pool, mcss, {"p00002"})
    assert ids == ["codenet/p00003/python/c"]
    assert excluded == {"split_test": 1, "test_cluster": 1, "parse_error": 1}


def test_band_is_32_39_without_widening() -> None:
    """Checks that the band is 32-39 bits and is never widened."""
    mcss = {f"s{i:03}": _row(f"s{i:03}", 30 + i % 15) for i in range(150)}
    band = sel.in_band(mcss, sorted(mcss))
    assert len(band) == 80  # 32..39: 8 values out of 15, also below the minimum of 100
    assert all(32 <= int(mcss[s]["n_bits_v1"]) <= 39 for s in band)
    assert not hasattr(sel, "candidates")


def test_select_one_per_problem_when_enough_problems() -> None:
    """Checks one submission per problem, the first in the order of the seed, up to 250."""
    pool = _pool(300, problems=150)  # two submissions per problem
    chosen, one = sel.select(pool, sorted(pool), SEED)
    assert one and len(chosen) == 150
    assert len({pool[s]["problem_key"] for s in chosen}) == 150
    # the submission kept is the first of the problem in the order of the seed
    for sid in chosen:
        key = pool[sid]["problem_key"]
        mates = [s for s in pool if pool[s]["problem_key"] == key]
        assert sid == min(mates, key=lambda s: (derive_seed(SEED, "mcss-selftest", s), s))
    big = _pool(400)
    capped, _ = sel.select(big, sorted(big), SEED)
    assert len(capped) == 250


def test_select_round_robin_when_few_problems() -> None:
    """Checks that with few problems the submissions are taken round robin."""
    pool = _pool(120, problems=40)  # 40 problems < 100: three each, all taken
    chosen, one = sel.select(pool, sorted(pool), SEED)
    assert not one and chosen == sorted(pool)
    chosen, _ = sel.select(pool, sorted(pool), SEED, limit=50)
    per_problem = Counter(pool[s]["problem_key"] for s in chosen)
    assert len(per_problem) == 40 and max(per_problem.values()) == 2  # one each first
    assert sel.select(pool, list(reversed(sorted(pool))), SEED, limit=50)[0] == chosen


def _write_pool(tmp_path: Path, pool: dict[str, Any], same_cluster: list[str]) -> Path:
    """Writes the pool JSONL with its manifest and its test clusters; returns its path.

    Args:
        tmp_path: Temporary directory of the test.
        pool: Pool records, by sample identifier.
        same_cluster: Problems in the same cluster as a test problem.
    """
    path = tmp_path / "L2_codenet_pool.jsonl"
    recs = [{"sample_id": s, **r, "loc": 30, "code": f"# {s}\n"} for s, r in pool.items()]
    path.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    (tmp_path / "L2_codenet_pool.jsonl.manifest.json").write_text(
        json.dumps({"pool": {"global_seed": SEED}}), encoding="utf-8"
    )
    (tmp_path / "L2_codenet_pool.test_clusters.json").write_text(
        json.dumps({"test_problems": [], "same_cluster_as_test": same_cluster}), encoding="utf-8"
    )
    return path


def _csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Writes the rows as CSV, with the header of the first row.

    Args:
        path: Destination CSV file.
        rows: Dictionaries with the same keys, one per line.
    """
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _argv(tmp_path: Path, pool: Path) -> list[str]:
    """Returns the options of ``select_mcss_selftest.py`` with files under ``tmp_path``.

    Args:
        tmp_path: Temporary directory of the test.
        pool: JSONL file of the CodeNet pool.
    """
    return [
        "--pool", str(pool),
        "--mcss-table", str(tmp_path / "mcss.csv"), "--base-table", str(tmp_path / "base.csv"),
        "--out", str(tmp_path / "sel.jsonl"), "--report", str(tmp_path / "rep.txt"),
    ]  # fmt: skip


def test_main_writes_selection_and_report_and_refuses_changes(tmp_path: Path) -> None:
    """Checks selection and report written, unchanged when equal and refused when different.

    Args:
        tmp_path: Temporary directory of the test.
    """
    pool = _pool(130)
    sids = sorted(pool)
    pool[sids[0]]["split"] = "test"  # excluded: test problem
    pool[sids[1]]["role"] = "negative_dev"
    path = _write_pool(tmp_path, pool, same_cluster=["p00002"])  # sids[2] excluded: cluster
    mcss_rows = [_row(s, 33 + i % 3, vars_=12, structural=10) for i, s in enumerate(sids)]
    _csv(tmp_path / "mcss.csv", mcss_rows)
    base_rows = [_row(s, 0, vars_=3, structural=9 + 20 * (i < 10)) for i, s in enumerate(sids)]
    _csv(tmp_path / "base.csv", base_rows)
    argv = _argv(tmp_path, path)
    assert sel.main(argv) == 0
    out = tmp_path / "sel.jsonl"
    chosen = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(chosen) == 128 and sids[0] not in {c["sample_id"] for c in chosen}
    assert chosen[0]["mcss_n_vars_module"] == 6
    text = (tmp_path / "rep.txt").read_text(encoding="utf-8")
    assert "excluded split == test: 1\n" in text
    assert "excluded same identical_problem_clusters cluster as a test problem: 1\n" in text
    assert "band used: 32 <= n_bits_v1 <= 39 (no widening)\n" in text
    assert "one submission per problem: yes\n" in text
    assert "selected: 128\n" in text and "WARNING" not in text
    assert "mean variables:             12.00 vs 11.9 (+0.8%)" in text
    assert "mean n_bits_v1 (criterion): " in text and ": PASS (±10%)" in text
    assert "files with n_sites_total >= 13: 8" in text  # sids[1], sids[3..9]
    assert "selected by role: negative_dev=1, unselected=127" in text

    assert sel.main(argv) == 0  # same content: no rewrite
    _csv(tmp_path / "mcss.csv", [_row(s, 36) for s in sids])
    assert sel.main(argv) == 1  # different selection: the existing file is not touched
    assert len(out.read_text(encoding="utf-8").splitlines()) == 128


def test_main_does_not_widen_and_warns_below_the_minimum(tmp_path: Path) -> None:
    """Checks that the band is not widened and a warning appears below 100 files.

    Args:
        tmp_path: Temporary directory of the test.
    """
    pool = _pool(30)
    sids = sorted(pool)
    pool[sids[3]]["role"] = "extra_dev"
    path = _write_pool(tmp_path, pool, same_cluster=[])
    _csv(tmp_path / "mcss.csv", [_row(s, 30 + i) for i, s in enumerate(sids)])
    _csv(tmp_path / "base.csv", [_row(s, 0) for s in sids])
    assert sel.main(_argv(tmp_path, path)) == 0
    text = (tmp_path / "rep.txt").read_text(encoding="utf-8")
    assert "eligible files with n_bits_v1 >= 32: 28\n" in text
    assert "eligible files in 32-39: 8\n" in text
    assert "band used: 32 <= n_bits_v1 <= 39 (no widening)\n" in text
    assert "selected: 8\n" in text and "WARNING: fewer than 100 files in 32-39" in text
    assert "one submission per problem: no\n" in text
    assert "candidates by role: extra_dev=1, unselected=7" in text
    assert "selected by role: extra_dev=1, unselected=7" in text


def test_main_rejects_tables_of_another_pool(tmp_path: Path) -> None:
    """Checks the refusal of tables that do not cover the pool.

    Args:
        tmp_path: Temporary directory of the test.
    """
    pool = _pool(3)
    sids = sorted(pool)
    path = _write_pool(tmp_path, pool, same_cluster=[])
    _csv(tmp_path / "mcss.csv", [_row(s, 33) for s in sids[:2]])
    _csv(tmp_path / "base.csv", [_row(s, 0) for s in sids])
    assert sel.main(_argv(tmp_path, path)) == 1
    assert not (tmp_path / "sel.jsonl").exists()


def test_missing_seed_or_clusters_is_an_error(tmp_path: Path) -> None:
    """Checks the error on a pool without seed or without test clusters.

    Args:
        tmp_path: Temporary directory of the test.
    """
    pool = tmp_path / "p.jsonl"
    pool.write_text("", encoding="utf-8")
    with pytest.raises(sel.SelectionError, match="global_seed"):
        sel.pool_seed(pool)
    with pytest.raises(sel.SelectionError, match="same_cluster_as_test"):
        sel.read_test_clusters(sel.default_test_clusters(pool))




def test_band_detail_reports_band_and_eligible(tmp_path: Path) -> None:
    """Checks the detail of the band against the eligible files, and no overwrite.

    Args:
        tmp_path: Temporary directory of the test.
    """
    pool = _pool(6)
    sids = sorted(pool)
    pool[sids[0]]["split"] = "test"  # excluded
    path = _write_pool(tmp_path, pool, same_cluster=["p00001"])  # sids[1] excluded
    rows = []
    for i, s in enumerate(sids):
        bits = [35, 35, 34, 36, 10, 50][i]
        row = _row(s, bits, vars_=[0, 0, 12, 10, 2, 20][i], structural=[0, 0, 10, 16, 6, 10][i])
        row.update(n_sites_aug_assign=str(i), n_sites_ternary="0")
        rows.append(row)
    _csv(tmp_path / "mcss.csv", rows)
    report = tmp_path / "detail.txt"
    argv = ["--pool", str(path), "--mcss-table", str(tmp_path / "mcss.csv")]
    assert detail.main([*argv, "--report", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    assert "same cluster as a test problem: 1" in text and "excluded split == test: 1" in text
    lines = {re.split(r"\s{2,}", x.strip())[0]: x.split() for x in text.splitlines()}
    assert lines["files"][-2:] == ["2", "4"]  # band: sids[2], sids[3]; eligible: 2..5
    assert lines["mean n_bits_v1"][-3:] == ["35.00", "32.50", "34.6"]
    assert lines["mean n_vars"][-3:] == ["11.00", "11.00", "11.9"]
    assert lines["mean n_sites_structural"][-3:] == ["13.00", "10.50", "10.9"]
    assert lines["structural / variables"][-3:] == ["1.18", "0.95", "0.92"]
    assert lines["aug_assign"][-2:] == ["2.50", "3.50"]
    assert "channels with no sites in either set: ternary" in text
    assert ": PASS (±10%)" in text and text.startswith("# mcss band detail")
    assert detail.main([*argv, "--report", str(report)]) == 1  # the log already exists


def test_reading_options_go_only_in_the_headers(tmp_path: Path) -> None:
    """Checks that the reading options of ``PIPELINE_metodo.md`` v1.3.0 appear only in the headers.

    The ``mcss`` tables are read with ``positional`` and ``V1`` (MD20, MD23).

    Args:
        tmp_path: Temporary directory of the test.
    """
    assert sel.profile_suffix() == ""
    rules = ["--single-letter", "extend_except_loop", "--linking", "positional"]
    rules += ["--name-variant", "V1"]
    suffix = ", single_letter=extend_except_loop, linking=positional, name_variant=V1"
    pool = _pool(130)
    sids = sorted(pool)
    path = _write_pool(tmp_path, pool, same_cluster=[])
    _csv(tmp_path / "mcss.csv", [_row(s, 33 + i % 3, vars_=12, structural=10)
                                 for i, s in enumerate(sids)])  # fmt: skip
    _csv(tmp_path / "base.csv", [_row(s, 0, vars_=3, structural=9) for s in sids])
    assert sel.main(_argv(tmp_path, path)) == 0
    plain = (tmp_path / "rep.txt").read_text(encoding="utf-8")
    argv = _argv(tmp_path, path)
    argv[argv.index("--report") + 1] = str(tmp_path / "rep2.txt")
    assert sel.main([*argv, *rules]) == 0  # same selection: the JSONL stays the same
    text = (tmp_path / "rep2.txt").read_text(encoding="utf-8")
    assert text.replace(suffix, "") == plain and suffix in text
    argv = ["--pool", str(path), "--mcss-table", str(tmp_path / "mcss.csv")]
    assert detail.main([*argv, "--report", str(tmp_path / "d.txt"), *rules]) == 0
    assert "channels mcss8)" + suffix in (tmp_path / "d.txt").read_text(encoding="utf-8")
