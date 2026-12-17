"""``scripts/report_p8.py`` (P8, phase 5) on synthetic data.

Decisions and capacity as ``metrics``, bootstrap by problem (equal to ``ratio_interval`` with one
part, same problems for the mean of the models), paired ΔTPR, shares, ``nreg_k``, failure reasons,
record sites, Pass@1 changes, FPR above 1%, tables, figures, cells of the campaign and site counts
with the ``multimark_p8`` copy (if present).

Attributes:
    LIBRARY_COMMIT: Library commit of the registry (b2b6c18).
    P8_COPY: Folder of the patched ``multimark_p8`` copy.
    rp: Module ``scripts/report_p8.py``, loaded from its file.
    needs_p8_copy: Marker that skips a test when the P8 copy is not built.
    PROGRAM: Python program with structural sites and names, at module level, in functions and in a
        method.
    CHILD: Script run in a separate process with the P8 copy: site counts and codeword lengths.
"""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bench.config.schema import ExperimentConfig
from bench.methods.base import MethodAdapter
from bench.metrics.stats import ratio_interval, wilson
from bench.pipeline.stages.watermark import make_adapter
from tests.conftest import REPO_ROOT

LIBRARY_COMMIT = "b2b6c18ea5303ab134f84f11d8b1de1c2bb5ec5a"
P8_COPY = REPO_ROOT / "build" / "patched" / "multimark_p8"


def _load() -> ModuleType:
    """Loads ``scripts/report_p8.py`` as module ``wmb_report_p8``."""
    spec = importlib.util.spec_from_file_location(
        "wmb_report_p8", REPO_ROOT / "scripts" / "report_p8.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rp = _load()


def positives(n_problems: int = 6, per: int = 3, seed: int = 0, m: int = 8) -> pd.DataFrame:
    """Returns synthetic positives: scores, statuses, embedding and correct bits.

    Args:
        n_problems: How many problems.
        per: Samples per problem.
        seed: Seed of the random generator.
        m: Message length, upper bound of the correct bits.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_problems):
        for i in range(per):
            status = "OK" if rng.random() > 0.15 else "FAILED"
            rows.append({
                "sample_id": f"s{p}_{i}", "problem_key": f"ds/{p}", "parent_id": f"b{p}_{i}",
                "score": float(rng.random() * 10) if status == "OK" else None, "status": status,
                "embed_status": str(rng.choice(["OK", "PARTIAL", "FAILED"])),
                "bits_correct": int(rng.integers(0, m + 1)) if status == "OK" else None,
                "extra_json": "{}",
            })  # fmt: skip
    return pd.DataFrame(rows)


def test_nreg_available() -> None:
    """Checks that ``nreg_k`` exists only when ``m`` has enough bits."""
    assert not rp.nreg_available(4, 16)
    assert rp.nreg_available(8, 16)
    assert not rp.nreg_available(12, 1024)
    assert all(rp.nreg_available(m, 1024) for m in (16, 20, 24))


def test_hits_and_capacity_follow_metrics() -> None:
    """Checks that decisions and capacity follow the rules of ``metrics``."""
    t = pd.DataFrame({
        "score": [5.0, 5.0, 1.0, None, 9.0],
        "status": ["OK", "OK", "OK", "FAILED", "OK"],
        "embed_status": ["OK", "FAILED", "PARTIAL", "OK", "PARTIAL"],
        "bits_correct": [8, 8, 3, 8, None],
    })  # fmt: skip
    assert rp.hits(t, 2.0).tolist() == [1.0, 0.0, 0.0, 0.0, 1.0]  # embed FAILED never detected
    full, frac = rp.capacity(t, 8)
    assert full.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]  # FAILED detection = 0 bits
    assert frac.tolist() == [1.0, 1.0, 3 / 8, 0.0, 0.0]


def test_mean_ci_one_part_equals_ratio_interval() -> None:
    """Checks that the bootstrap with one part equals ``ratio_interval``."""
    pos = positives(n_problems=9, per=4)
    arrays = rp.clean_arrays(pos, 3.0, 8)
    table = pos.assign(hit=rp.hits(pos, 3.0))
    v, lo, hi = rp.mean_ci([arrays], "hit", 123, 500)
    assert v == pytest.approx(table["hit"].mean())
    assert (lo, hi) == pytest.approx(ratio_interval(table, "hit", 123, 500))


def test_mean_ci_two_parts_shares_problems() -> None:
    """Checks the bootstrap of the mean of two parts: shared resamplings, determinism, empty."""
    a = rp.clean_arrays(positives(seed=1), 3.0, 8)
    b = rp.clean_arrays(positives(seed=2), 3.0, 8)
    v, lo, hi = rp.mean_ci([a, b], "hit", 7, 400)
    assert v == pytest.approx((a.value("hit") + b.value("hit")) / 2)
    assert lo <= v <= hi
    same = rp.mean_ci([a, a], "hit", 7, 400)
    assert same == pytest.approx(rp.mean_ci([a], "hit", 7, 400))  # same resamplings
    assert rp.mean_ci([a, b], "hit", 7, 400) == (v, lo, hi)  # deterministic with the seed
    empty = rp.Arrays.of([], {"hit": np.array([])})
    assert all(math.isnan(x) for x in rp.mean_ci([empty], "hit", 1, 10))


def test_attacked_arrays_pairs_with_parent() -> None:
    """Checks that attacked samples are paired with their parent, and the unpaired ones counted."""
    pos = pd.DataFrame({
        "sample_id": ["a", "b", "c"], "problem_key": ["p1", "p1", "p2"],
        "score": [9.0, 9.0, 1.0], "status": ["OK"] * 3, "embed_status": ["OK"] * 3,
        "bits_correct": [8, 8, 8],
    })  # fmt: skip
    att = pd.DataFrame({
        "sample_id": ["x", "y", "z", "w"], "parent_id": ["a", "b", "c", "missing"],
        "problem_key": ["p1", "p1", "p2", "p2"], "score": [9.0, 1.0, 9.0, 9.0],
        "status": ["OK"] * 4, "embed_status": ["OK"] * 4, "bits_correct": [8, 2, 8, 8],
    })  # fmt: skip
    arrays, unpaired = rp.attacked_arrays(pos, att, 5.0, 8)
    assert unpaired == 1
    assert arrays.value("hit") == pytest.approx(2 / 3)
    assert arrays.value("hit_clean") == pytest.approx(2 / 3)
    assert arrays.value("delta") == pytest.approx(0.0)  # a→x kept, b→y lost, c→z gained
    assert arrays.sums["delta"].tolist() == [1.0, -1.0]  # p1: +1 (loss), p2: −1
    assert arrays.value("full") == pytest.approx(2 / 3)


def test_failure_reason_and_structural_records() -> None:
    """Checks the failure reasons and the count of structural records."""
    assert rp.failure_reason("OK", "{}") is None
    assert rp.failure_reason("FAILED", json.dumps({"reason": "no_sites"})) == "no_sites"
    assert rp.failure_reason("FAILED", json.dumps({"error": "boom\ntrace"})) == "boom"
    assert rp.failure_reason("FAILED", "not json") == "unknown"
    sites = [["f", 1, "compare_dir", 0, 1, 1], ["f", 1, "names", 0, 1, 1],
             ["f", 1, "names_b1", 0, 0, 0], ["g", 0, "aug_assign", 0, None, None]]  # fmt: skip
    assert rp.structural_records(json.dumps({"sites": sites})) == 2
    assert rp.structural_records(json.dumps({"sites": []})) == 0
    assert rp.structural_records("{}") is None


def test_pass_changes() -> None:
    """Checks the problems whose Pass@1 changes, with the change in points."""
    ref = pd.DataFrame({"problem_key": ["a", "a", "b", "b"],
                        "status": ["PASSED", "PASSED", "PASSED", "FAILED"]})  # fmt: skip
    test = pd.DataFrame({"problem_key": ["a", "a", "b", "b"],
                         "status": ["PASSED", "ERROR", "PASSED", "FAILED"]})  # fmt: skip
    ch = rp.pass_changes(ref, test)
    assert ch["problem_key"].tolist() == ["a"]
    assert ch["delta_pp"].tolist() == [50.0]


def test_embed_counts_and_fmt() -> None:
    """Checks the embedding counts and the number formatting."""
    assert rp.embed_counts(pd.DataFrame({"embed_status": ["OK", "OK", "FAILED"]})) == {
        "OK": 2, "PARTIAL": 0, "FAILED": 1,
    }  # fmt: skip
    assert rp.fmt(0.5, 0.4, 0.6) == "0.500 [0.400, 0.600]"
    assert rp.fmt(math.nan) == "--"
    assert rp.fmt("n/d") == "n/d"
    assert rp.fmt(0.5, None, None) == "0.500"


def cell_data(attacked: bool, m: int = 8, seed: int = 0) -> Any:
    """Returns the data of a synthetic cell, clean or attacked (attacked equal to the parent).

    Args:
        attacked: Whether the cell is attacked.
        m: Message length.
        seed: Passed to ``positives``.
    """
    pos = positives(seed=seed, m=m)
    metrics = {
        "tpr_at_fpr": (float(rp.hits(pos, 3.0).mean()), 0.1, 0.9, len(pos)),
        "bit_accuracy": (float(rp.capacity(pos, m)[1].mean()), 0.2, 0.8, len(pos)),
        "message_accuracy": (float(rp.capacity(pos, m)[0].mean()), 0.0, 1.0, len(pos)),
        "fpr_human": (0.02, 0.01, 0.04, 500),
        "pass_at_1": (0.7, 0.6, 0.8, 50),
        "delta_pass_at_1_pp": (0.0, -0.1, 0.1, 50),
        "tpr_at_fpr_nreg16": (0.3, 0.2, 0.4, len(pos)),
        "tpr_at_fpr_nreg1024": (0.2, 0.1, 0.3, len(pos)),
    }
    if attacked:
        att = pos.assign(sample_id=pos["sample_id"] + "_att", parent_id=pos["sample_id"])
        arrays, unpaired = rp.attacked_arrays(pos, att, 3.0, m)
        return rp.CellData(arrays, metrics, metrics, rp.embed_counts(pos), (3, len(att)), unpaired)
    return rp.CellData(rp.clean_arrays(pos, 3.0, m), metrics, metrics, rp.embed_counts(pos))


def test_model_row_values_and_checks() -> None:
    """Checks the row of one model: checks against ``metrics``, intervals, shares, ``nreg_k``."""
    d = cell_data(attacked=False)
    row = rp.model_row({"table": rp.CLEAN, "model": "qwen"}, d, 8, 11, 200)
    assert row["check_tpr"] == pytest.approx(0) and row["check_bit"] == pytest.approx(0)
    assert row["check_msg"] == pytest.approx(0)
    assert (row["tpr_lo"], row["tpr_hi"]) == (0.1, 0.9)  # CI of the pipeline
    k, n = d.embed["OK"], sum(d.embed.values())
    assert row["ok"] == pytest.approx(k / n)
    assert (row["ok_lo"], row["ok_hi"]) == pytest.approx(wilson(k, n))
    assert row["tpr_nreg16"] == 0.3 and row["tpr_nreg1024"] == "n/d"  # m = 8
    assert "delta_tpr" not in row
    att = rp.model_row({"table": "T", "model": "qwen"}, cell_data(attacked=True), 8, 11, 200)
    assert att["delta_tpr"] == pytest.approx(0.0)  # attacked = parent
    assert att["unpaired"] == 0
    assert att["detect_failed"] == pytest.approx(3 / att["n"])
    low = rp.model_row({"table": rp.CLEAN, "model": "q"}, cell_data(False, m=4), 4, 1, 50)
    assert low["tpr_nreg16"] == "n/d" and low["tpr_nreg1024"] == "n/d"


def test_mean_row() -> None:
    """Checks the row of the mean of the models."""
    datas = [cell_data(True, seed=1), cell_data(True, seed=2)]
    rows = [rp.model_row({"table": "T", "model": f"m{i}"}, d, 16, 5, 200)
            for i, d in enumerate(datas)]  # fmt: skip
    mean = rp.mean_row({"table": "T"}, rows, datas, 16, 5, 200)
    assert mean["model"] == rp.MEAN
    assert mean["tpr"] == pytest.approx((rows[0]["tpr"] + rows[1]["tpr"]) / 2)
    assert mean["tpr_lo"] <= mean["tpr"] <= mean["tpr_hi"]
    assert mean["ok"] == pytest.approx((rows[0]["ok"] + rows[1]["ok"]) / 2)
    assert "ok_lo" not in mean  # only the value for the shares
    assert mean["tpr_nreg1024"] == pytest.approx(0.2)
    assert mean["n"] == rows[0]["n"] + rows[1]["n"]


def test_above_limit() -> None:
    """Checks that only the clean model rows with FPR above 1% are listed."""
    rows = pd.DataFrame({
        "table": [rp.CLEAN, rp.CLEAN, rp.CLEAN, "T1.4 x"],
        "model": ["qwen", "deepseek", rp.MEAN, "qwen"],
        "fpr_human": [0.012, 0.01, 0.05, 0.05],
    })  # fmt: skip
    assert rp.above_limit(rows)["fpr_human"].tolist() == [0.012]


def synthetic_rows() -> pd.DataFrame:
    """Returns complete rows (mean and models) for every table, configuration, m and level."""
    rows = []
    rng = np.random.default_rng(3)
    tables = [(rp.CLEAN, None)] + [(p[2], p) for p in rp.POINTS["L12"]]
    for level in rp.LEVELS:
        for table, point in tables:
            if level == "L3" and point is not None and point not in rp.POINTS["L3"]:
                continue
            for m in rp.MS:
                for label in rp.LABELS:
                    for model in ("deepseek", "qwen", rp.MEAN):
                        v = float(rng.random())
                        r = {"table": table, "m": m, "config": label, "level": level,
                             "model": model, "source": "P8", "tpr": v, "tpr_lo": v - 0.05,
                             "tpr_hi": v + 0.05, "msg_acc": v / 2, "msg_acc_lo": v / 3,
                             "msg_acc_hi": v, "bit_acc": 0.6, "ok": 0.5, "partial": 0.3,
                             "failed": 0.2, "fpr_human": 0.008, "pass1": 0.7,
                             "dpass1_pp": 0.0, "tpr_nreg1024": "n/d"}  # fmt: skip
                        if table != rp.CLEAN:
                            r.update(delta_tpr=0.1, delta_tpr_lo=0.05, delta_tpr_hi=0.15)
                        rows.append(r)
    return pd.DataFrame(rows)


def test_write_tables(tmp_path: Path) -> None:
    """Checks the CSV and LaTeX tables, and that the folder is not reused.

    Args:
        tmp_path: Temporary directory of the test.
    """
    written = rp.write_tables(synthetic_rows(), tmp_path / "tables")
    assert "tables/clean.csv" in written and "tables/attack_T2_1_b_all.csv" in written
    assert (
        "tables/clean_L3_mean.tex" in written
        and "tables/attack_T4_1_rename_true_L2_models.tex" in written
    )
    assert not (tmp_path / "tables" / "attack_T4_1_rename_true_L3_mean.tex").exists()  # not on L3
    tex = (tmp_path / "tables" / "attack_T1_4_natural_r_1_0_L1_mean.tex").read_text("utf-8")
    assert r"$\Delta$TPR" in tex and "2^{-m}" in tex and r"\resizebox" in tex
    assert "0.100 [0.050, 0.150]" in tex  # ΔTPR with CI
    with pytest.raises(FileExistsError):  # the folder is not reused
        rp.write_tables(synthetic_rows(), tmp_path / "tables")


def synthetic_sites() -> pd.DataFrame:
    """Returns synthetic site fractions for every level, m and family."""
    rows = []
    for level in rp.LEVELS:
        for m in rp.MS:
            for fam in ("B", "D"):
                r: dict[str, Any] = {"level": level, "m": m, "B": rp.B_OF[m], "family": fam,
                                     "model": rp.MEAN}  # fmt: skip
                for c in ("prog_struct", "prog_names", "func_struct", "func_names"):
                    v = 1.0 - m / 30
                    r.update({f"frac_{c}": v, f"frac_{c}_lo": v - 0.02, f"frac_{c}_hi": v + 0.02})
                rows.append(r)
    return pd.DataFrame(rows)


def test_figures_and_sites_latex(tmp_path: Path) -> None:
    """Checks that every figure is written in PDF and PNG with its caption, and the sites table.

    Args:
        tmp_path: Temporary directory of the test.
    """
    rows, captions = synthetic_rows(), []
    mcss = pd.DataFrame({"level": ["L1"], "m": [24], "tpr": [0.5], "msg_acc": [0.1]})
    rp.fig_clean(rows, tmp_path, captions, mcss)
    rp.fig_attacks(rows, tmp_path, captions)
    rp.fig_sites(synthetic_sites(), tmp_path, captions)
    rp.fig_status(rows, tmp_path, captions)
    names = {"fig_a_clean_tpr_msgacc", "fig_c_sufficient_sites", "fig_d_embed_status"} | {
        f"fig_b_attacks_{level}_{metric}" for level in rp.LEVELS for metric in ("tpr", "msg_acc")
    }
    for name in names:
        for ext in ("pdf", "png"):
            assert (tmp_path / f"{name}.{ext}").stat().st_size > 0, (name, ext)
    assert len(captions) == len(names)
    assert all("2^−m" in c and "0,5" in c for c in captions)  # chance level in every caption
    tex = rp.sites_latex(synthetic_sites())
    assert r"N \geq B" in tex and "2^{-m}" in tex


def test_readme(tmp_path: Path) -> None:
    """Checks the README of the report.

    Args:
        tmp_path: Temporary directory of the test.
    """
    rp.readme(tmp_path, ["tables/clean.csv"], ["- `fig`: x"], "`header`")
    text = (tmp_path / "README.md").read_text("utf-8")
    for needle in ("P6", "T1.4, T1.5, T2.1 e T2.5", "0 bit corretti", "parity_bits", "2^−m"):
        assert needle in text


def test_main_refuses_existing_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Checks that ``main`` refuses an existing output folder.

    Args:
        tmp_path: Temporary directory of the test.
        capsys: Pytest fixture that captures stdout and stderr.
    """
    assert rp.main(["--out", str(tmp_path)]) == 1
    assert "already exists" in capsys.readouterr().err


@pytest.fixture
def commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fakes the library commit of the registry.

    Args:
        monkeypatch: Pytest fixture used to replace the source commit.
    """
    monkeypatch.setattr(MethodAdapter, "source_commit", lambda self: LIBRARY_COMMIT)


def test_campaign_cells(cfg: ExperimentConfig, commit: None) -> None:
    """Checks the 24 cells of the campaign (22 of P8, 2 of P6) and ``B = m + p``.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        commit: Fixture that fakes the library commit.
    """
    cells = rp.Report(cfg, store=None, n_boot=10).cells()
    assert len(cells) == 24
    p8 = [c for c in cells if c[4] == "P8"]
    p6 = [c for c in cells if c[4] == "P6"]
    assert len(p8) == 22 and len({c[3] for c in p8}) == 22
    assert {(c[1], c[2], c[3]) for c in p6} == {
        ("B_names", "multimark", "e52b040770df"), ("D_names", "multimark", "3fed1f1c1e24"),
    }  # fmt: skip
    assert {c[1] for c in p8 if c[0] == 24} == {"B_nonames", "D_nonames"}
    for m in rp.MS:  # B = m + p as in the library (ADR-020 §1)
        a = make_adapter(cfg, f"multimark_m{m}")
        assert m + (a.PARITY_BITS or 8) == rp.B_OF[m]


needs_p8_copy = pytest.mark.skipif(
    not (P8_COPY / "multimark" / "codec.py").is_file(),
    reason="build/patched/multimark_p8 not built (scripts/apply_patches.sh multimark_p8)",
)
PROGRAM = """
TOTAL = 3 if 1 > 0 else 4


def f(a, b):
    total = 0
    for i in range(a):
        if i > b:
            total += i
        elif i == b:
            total -= 1
    return total if total >= 0 else -total


class C:
    def g(self, n):
        values = [x * 2 for x in range(n) if x != 3]
        return values


def h():
    return 1
"""
CHILD = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("rp", sys.argv[1])
rp = importlib.util.module_from_spec(spec); sys.modules["rp"] = rp; spec.loader.exec_module(rp)
rp.import_library()
natives = json.loads(sys.argv[2])
class A:
    def __init__(self, native): self.native = native
    def to_native_hparams(self, hp): return dict(self.native)
configs = {k: rp.library_config(A(v), {}) for k, v in natives.items()}
res = {"counts": rp.layout_counts(sys.argv[3], configs, 12345),
       "bad": rp.layout_counts("def broken(:", configs, 12345),
       "cw": {k: c.codeword_length for k, c in configs.items()}}
print(json.dumps(res))
"""


@needs_p8_copy
def test_layout_counts_with_the_p8_copy(cfg: ExperimentConfig) -> None:
    """Checks the site counts with the P8 copy, in a separate process.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
    """
    from bench.methods.adapters.multimark_p8 import P8_CONFIGS

    natives = {}
    for m in (4, 24):
        a = make_adapter(cfg, f"multimark_m{m}")
        for label in rp.LABELS:
            natives[f"m{m}_{label}"] = a.to_native_hparams(P8_CONFIGS[label])
    done = subprocess.run(
        [sys.executable, "-c", CHILD, str(REPO_ROOT / "scripts" / "report_p8.py"),
         json.dumps(natives), PROGRAM],
        capture_output=True, text=True, check=False, cwd=REPO_ROOT,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    res = json.loads(done.stdout)
    assert res["bad"] is None
    assert res["cw"]["m4_B_nonames"] == 6 and res["cw"]["m24_D_names"] == 32
    c = res["counts"]
    for m in (4, 24):
        for fam in ("B", "D"):
            struct, bits, funcs = c[f"m{m}_{fam}_nonames"]
            assert struct == bits > 0  # without names only structural sites
            assert len(funcs) == 3  # f, C.g, h (MODULE excluded)
            assert all(s == b for s, b in funcs)
            assert sum(s for s, _ in funcs) <= struct  # module sites are not in functions
            n_struct, n_bits, funcs_names = c[f"m{m}_{fam}_names"]
            assert n_struct == struct  # structural sites do not depend on names
            assert n_bits > struct  # names add positions
            assert all(b >= s for s, b in funcs_names)
        assert c[f"m{m}_B_nonames"] == c["m24_B_nonames"]  # sites do not depend on m


def _unit(*parts: str) -> float:
    """Returns a deterministic number in [0, 1] from the parts.

    Args:
        *parts: Strings hashed together.
    """
    import hashlib

    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


class FakeStore:
    """Store in memory: tables generated deterministically from the path (read only).

    Attributes:
        N_PROBLEMS: Problems per cell.
        PER: Samples per problem.
    """

    N_PROBLEMS, PER = 4, 2

    def exists(self, ref: Any) -> bool:
        """Returns ``True``: every table exists.

        Args:
            ref: Location in the store (not used).
        """
        return True

    @staticmethod
    def _level(file: str) -> tuple[str, str]:
        """Returns level and split from the file name of a table.

        Args:
            file: File name such as ``L1_python_test.parquet``.
        """
        level, _lang, split = file.removesuffix(".parquet").split("_")
        return level, split

    def _parents(self, model: str, level: str) -> list[tuple[str, str]]:
        """Returns the baseline samples of a model and level, with their problems.

        Args:
            model: Model identifier, such as ``qwen``.
            level: ``L1``, ``L2`` or ``L3``.
        """
        out = []
        for p in range(self.N_PROBLEMS):
            key = f"classeval/ClassEval_{35 if p == 0 else p}" if level == "L3" else f"ds/{p}"
            out += [(f"{model}|{level}|b{p}_{j}", key) for j in range(self.PER)]
        return out

    def detection(self, method: str, model: str, h: str, subject: str, level: str) -> pd.DataFrame:
        """Returns a deterministic detection table of a subject.

        Args:
            method: P8 method or ``multimark``.
            model: Model identifier, such as ``qwen``.
            h: ``config_hash`` of the cell.
            subject: ``positives``, a negative subject or ``attacked/<attack>/<hash>``.
            level: ``L1``, ``L2`` or ``L3``.
        """
        m = 24 if method == "multimark" else int(method.rsplit("m", 1)[1])
        rows = []
        for i, (parent, key) in enumerate(self._parents(model, level)):
            marked = f"{method}|{h}|{parent}"
            u = _unit(model, h, level, parent, subject)
            failed = i % 7 == 3
            if subject.startswith("attacked/"):
                sid, pid = f"att|{subject}|{marked}", marked
            elif subject == "positives":
                sid, pid = marked, parent
            else:
                sid, pid = f"neg|{subject}|{parent}", None
            extra = (
                {"reason": "no_sites"} if failed else {"sites": [["f", 0, "compare_dir", 0, 1, 1]]}
            )
            rows.append({
                "sample_id": sid, "parent_id": pid, "problem_key": key, "dataset": "classeval",
                "score": None if failed else 10 * u, "status": "FAILED" if failed else "OK",
                "embed_status": ("OK", "PARTIAL", "FAILED")[i % 3],
                "bits_correct": None if failed else int(10 * u) % (m + 1),
                "extra_json": json.dumps(extra),
            })  # fmt: skip
        return pd.DataFrame(rows)

    def read_table(self, ref: Any) -> pd.DataFrame:
        """Returns the table at the path of the reference, generated from the path.

        The kinds are detection, metrics, execution, marked and attacked.

        Args:
            ref: Reference whose path chooses the table.

        Raises:
            AssertionError: The path is of another kind.
        """
        parts = str(ref.path).split("/")
        kind, file = parts[0], parts[-1]
        level, _split = self._level(file)
        if kind == "detection":
            method, model, h = parts[1:4]
            return self.detection(method, model, h, "/".join(parts[4:-1]), level)
        if kind.startswith("metrics"):
            attack = parts[1:4] if parts[1] == "attacked" else None
            method, model, h = parts[-4:-1]
            subject = "/".join(attack) if attack else "positives"
            det = self.detection(method, model, h, subject, level)
            m = 24 if method == "multimark" else int(method.rsplit("m", 1)[1])
            full, frac = rp.capacity(det, m)
            values = {"tpr_at_fpr": rp.hits(det, 3.0).mean(), "message_accuracy": full.mean(),
                      "bit_accuracy": frac.mean(), "fpr_human": 0.012, "pass_at_1": 0.7,
                      "delta_pass_at_1_pp": 0.0, "tpr_at_fpr_nreg16": 0.3,
                      "tpr_at_fpr_nreg1024": 0.2}  # fmt: skip
            return pd.DataFrame([{"name": k, "value": float(v), "ci_low": 0.0, "ci_high": 1.0,
                                  "n": 500} for k, v in values.items()])  # fmt: skip
        if kind == "execution":
            source = parts[1]
            if source == "llm_baseline":
                model = parts[2]
                ids = [p for p, _ in self._parents(model, level)]
            elif source == "llm_watermarked":
                method, model, h = parts[2:5]
                ids = [f"{method}|{h}|{p}" for p, _ in self._parents(model, level)]
            else:
                a, ph, method, model, h = parts[2:7]
                ids = [
                    f"att|attacked/{a}/{ph}|{method}|{h}|{p}"
                    for p, _ in self._parents(model, level)
                ]
            keys = [k for _, k in self._parents(model, level)]
            broken = source != "llm_baseline" and model.startswith("deepseek")
            status = ["ERROR" if broken and i == 0 else "PASSED" for i in range(len(ids))]
            return pd.DataFrame({"sample_id": ids, "problem_key": keys, "dataset": "classeval",
                                 "status": status, "duration_s": 5.1,
                                 "stderr_tail": "Timeout"})  # fmt: skip
        if kind == "watermarked":
            method, model, h = parts[1:4]
            par = self._parents(model, level)
            return pd.DataFrame({"sample_id": [f"{method}|{h}|{p}" for p, _ in par],
                                 "parent_id": [p for p, _ in par]})  # fmt: skip
        if kind == "attacked":
            a, ph, method, model, h = parts[1:6]
            par = self._parents(model, level)
            return pd.DataFrame({
                "sample_id": [f"att|attacked/{a}/{ph}|{method}|{h}|{p}" for p, _ in par],
                "parent_id": [f"{method}|{h}|{p}" for p, _ in par],
            })  # fmt: skip
        raise AssertionError(f"unexpected path {ref.path}")


def test_end_to_end_with_a_fake_store(
    cfg: ExperimentConfig, commit: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    """Checks the whole report on a fake store: rows, checks, Pass@1 changes, FPR and outputs.

    Args:
        cfg: Real configuration (``paths=local`` under the temporary directory of the test).
        commit: Fixture that fakes the library commit.
        tmp_path: Temporary directory of the test.
        monkeypatch: Pytest fixture used to replace the Pass@1 exclusions.
        capsys: Pytest fixture that captures stdout and stderr.
    """
    from bench.pipeline.stages.metrics import MetricsStage

    class FakeReport(rp.Report):  # type: ignore[misc, name-defined]
        """Report with fixed threshold, no freeze check and no ``mcss`` reference."""
        def tau(self, method: str, model: str, h: str) -> float:
            """Returns the fixed threshold 3.0.

            Args:
                method: Method of the cell (not used).
                model: Generator model (not used).
                h: ``config_hash`` of the cell (not used).
            """
            return 3.0

        def check_frozen(self, cells: Any) -> None:
            """Accepts every cell.

            Args:
                cells: Cells of the campaign (not used).
            """
            return None

        def mcss_reference(self) -> pd.DataFrame:
            """Returns an empty ``mcss`` reference."""
            return pd.DataFrame()

    monkeypatch.setattr(
        MetricsStage, "pass1_excluded", lambda self: {"classeval/ClassEval_9": "D41"}
    )
    rep = FakeReport(cfg, FakeStore(), 20)
    cells = rep.cells()
    rows = rep.build_rows(cells)
    rp.check_rows(rep, rows, len(cells))
    rp.check_a(rep, cells)
    changes = rp.check_b(rep, cells)
    fpr = rp.check_c(rows)
    rp.check_d(rep, cells, rows)
    rp.write_outputs(rep, tmp_path / "out", rows, synthetic_sites(), changes, fpr, "header")
    log = capsys.readouterr().out
    assert rep.problems == [] and rep.missing == []
    assert len(rows[rows["model"] != rp.MEAN]) == 2 * 24 * 22
    assert (rows.loc[rows["table"] != rp.CLEAN, "delta_tpr"].notna()).all()
    assert set(changes["problem_key"]) == {"classeval/ClassEval_35"}
    assert set(changes["model"]) == {"deepseek"}
    assert "outside the known cases (ClassEval_35, P7.b): none" in log
    assert "IDENTICAL" in log and "DIFFERENT" not in log
    assert "all m (4,8,12,16,20)" in log  # same reasons for every m
    assert len(fpr) == 2 * 24 * 3  # FPR 1.2% in every clean cell
    assert (tmp_path / "out" / "README.md").is_file()
    assert (tmp_path / "out" / "figures" / "fig_d_embed_status.pdf").is_file()
