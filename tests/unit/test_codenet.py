"""CodeNet for Level 2 (Milestone 9): selection criteria, text of the problems, I/O.

Attributes:
    SEED: Global seed of the selection.
    FIELDS: Columns of the CodeNet metadata of a problem.
    VERSIONS: Language name, original language version and file extension of an accepted
        submission, by language.
    ATCODER: AtCoder description with Japanese and English parts, math, a list, a table and a
        sample input.
    TEMPLATE_TAGS: Fence tag of each CodeNet prompt template and a code in that language.
"""

from __future__ import annotations

import csv
import re
import subprocess
import sys
from pathlib import Path

import pytest

from bench.config.schema import ExperimentConfig
from bench.data.codenet import (
    N_PER_LANGUAGE,
    Candidate,
    CodeNetFiles,
    Submission,
    compatible,
    dedup_codes,
    describe,
    final_selection,
    find_candidates,
    one_per_cluster,
    parse_groups,
    pick_submissions,
    problem_clusters,
    rank_problem,
)
from bench.domain.enums import Language
from bench.execution import io_check

SEED = 20261001
FIELDS = [
    "submission_id",
    "problem_id",
    "user_id",
    "date",
    "language",
    "original_language",
    "filename_ext",
    "status",
    "cpu_time",
    "memory",
    "code_size",
    "accuracy",
]
VERSIONS = {
    Language.PYTHON: ("Python", "Python (3.8.2)", "py"),
    Language.JAVA: ("Java", "Java (OpenJDK 11.0.6)", "java"),
    Language.CPP: ("C++", "C++ (GCC 9.2.1)", "cpp"),
    Language.JAVASCRIPT: ("JavaScript", "JavaScript (Node.js 12.16.1)", "js"),
}


@pytest.mark.parametrize(
    ("lang", "version", "ok"),
    [
        (Language.PYTHON, "Python (3.4.3)", True),
        (Language.PYTHON, "Python3", True),
        (Language.PYTHON, "PyPy3 (2.4.0)", True),
        (Language.PYTHON, "Python (2.7.6)", False),
        (Language.PYTHON, "PyPy2 (5.6.0)", False),
        (Language.PYTHON, "Python", False),
        (Language.CPP, "C++14 (GCC 5.4.1)", True),
        (Language.CPP, "C++14 (Clang 3.8.0)", True),
        (Language.CPP, "C++ (MSVC)", False),
        (Language.JAVA, "Java8 (OpenJDK 1.8.0)", True),
        (Language.JAVASCRIPT, "JavaScript (node.js v5.12)", True),
        (Language.JAVASCRIPT, "JavaScript", True),
        (Language.JAVASCRIPT, "JavaScript (SpiderMonkey 38)", False),
    ],
)
def test_compatible_versions(lang: Language, version: str, ok: bool) -> None:
    """Checks which language versions of CodeNet are compatible with the benchmark.

    Args:
        lang: Language.
        version: Original language version of a submission.
        ok: Whether it is compatible.
    """
    assert compatible(lang, version) is ok


def test_groups_by_line_or_by_block() -> None:
    """Checks that groups are read one per line or one per block, ignoring single members."""
    by_line = "p00001,p00002\np00003\np00004 p00005\n"
    assert parse_groups(by_line, re.compile(r"p\d{5}")) == [
        frozenset({"p00001", "p00002"}),
        frozenset({"p00004", "p00005"}),
    ]
    by_block = "a/s000000001.py\na/s000000002.py\n\na/s000000003.py\n\nb/s000000004.py\n"
    assert parse_groups(by_block, re.compile(r"s\d{9}")) == [
        frozenset({"s000000001", "s000000002"})
    ]


def test_one_per_cluster_keeps_the_first_in_order() -> None:
    """Checks that only the first problem of each cluster is kept, in order."""
    clusters = {"p1": 0, "p2": 0, "p3": 1}
    assert one_per_cluster(["p2", "p4", "p1", "p3"], clusters) == ["p2", "p4", "p3"]


ATCODER = """<span class="lang">
<span class="lang-ja"><p>日本語の問題文 <var>N</var></p></span>
<span class="lang-en">
<div class="part"><section><h3>Problem Statement</h3>
<p>Given are <var>N</var> integers <var>A_1, \\ldots, A_N</var>.</p>
<ul><li><var>1 \\leq N \\leq 10^5</var></li><li>All values are integers.</li></ul>
<table><tr><th>x</th><th>y</th></tr><tr><td>1</td><td>2</td></tr></table>
</section></div>
<h3>Sample Input 1</h3><pre>3
1  2 3
</pre>
</span></span>"""


def test_atcoder_keeps_only_english_and_renders_math_tables_and_pre() -> None:
    """Checks that an AtCoder description keeps only English and renders math, lists, tables.

    The spaces inside ``<pre>`` stay as they are.
    """
    d = describe(ATCODER)
    assert not d.has_japanese
    assert d.has_math and d.has_table and d.n_images == 0
    assert "Given are $N$ integers $A_1, \\ldots, A_N$." in d.text
    assert "- $1 \\leq N \\leq 10^5$" in d.text
    assert "x | y\n1 | 2" in d.text
    assert "```\n3\n1  2 3\n```" in d.text


def test_japanese_only_and_images_are_detected() -> None:
    """Checks that Japanese-only text and images are detected, and entities are decoded."""
    assert describe("<p>整数を出力せよ</p>").has_japanese
    d = describe('<h1>Title</h1><p>See <img src="a.png"> and &lt;tag&gt;</p>')
    assert d.n_images == 1 and "[image]" in d.text and "<tag>" in d.text


def _row(sid: str, user: str, lang: Language, **kw: str) -> dict[str, str]:
    """Builds a metadata row of an accepted submission.

    Args:
        sid: Submission id.
        user: User id.
        lang: Language, which gives the name, version and extension.
        **kw: Columns to add or replace.

    Returns:
        The row.
    """
    name, version, ext = VERSIONS[lang]
    row = {
        "submission_id": sid,
        "user_id": user,
        "language": name,
        "original_language": version,
        "filename_ext": ext,
        "status": "Accepted",
    }
    row.update(kw)
    return row


def test_pick_submissions_filters_and_is_deterministic() -> None:
    """Checks that the submissions are filtered and picked deterministically.

    Rejected, incompatible, other-language and unverified submissions are dropped; each user
    appears once, and at most one of two near-duplicates is kept.
    """
    rows = [_row(f"s{i:09d}", f"u{i}", Language.PYTHON) for i in range(12)]
    rows.append(_row("s000000100", "u0", Language.PYTHON))
    rows.append(_row("s000000101", "u101", Language.PYTHON, status="Wrong Answer"))
    rows.append(_row("s000000102", "u102", Language.PYTHON, original_language="Python (2.7.6)"))
    rows.append(_row("s000000103", "u103", Language.JAVA))
    rows.append(_row("s000000104", "u104", Language.PYTHON))
    dup = {"s000000001": 7, "s000000002": 7}
    args = (SEED, "p00001", Language.PYTHON, rows, {"s000000104"}, dup)
    picked = pick_submissions(*args, limit=20)
    ids = [s.submission_id for s in picked]
    assert ids == [s.submission_id for s in pick_submissions(*args, limit=20)]
    assert {"s000000101", "s000000102", "s000000103", "s000000104"}.isdisjoint(ids)
    assert len({s.user_id for s in picked}) == len(picked)
    assert len({"s000000001", "s000000002"} & set(ids)) == 1
    assert len(pick_submissions(*args, limit=3)) == 3


def test_dedup_codes_skips_missing_and_identical_code() -> None:
    """Checks that missing code and code identical up to spaces are skipped."""
    subs = [
        Submission(f"s{i:09d}", f"u{i}", Language.JAVASCRIPT, "JavaScript", "js") for i in range(9)
    ]
    codes: dict[str, str | None] = {s.submission_id: f"print({i})" for i, s in enumerate(subs)}
    codes["s000000001"] = None
    codes["s000000002"] = "print( 0 )".replace(" ", "")
    chosen, dropped = dedup_codes(subs, codes)
    assert len(chosen) == N_PER_LANGUAGE
    assert dropped == ["missing", "duplicate"]
    assert [s.submission_id for s in chosen][:2] == ["s000000000", "s000000003"]


def _tree(tmp_path: Path) -> CodeNetFiles:
    """Builds a fake CodeNet tree with nine AtCoder problems.

    Each problem fails one criterion or passes: no I/O data, Japanese only, an image, too few
    JavaScript submissions, no solutions, unverified. ``p00001`` and ``p00002`` are in the same
    cluster.

    Args:
        tmp_path: Directory where the tree is created.

    Returns:
        The paths of the fake tree.
    """
    root = tmp_path / "Project_CodeNet"
    meta, desc, io = root / "metadata", root / "problem_descriptions", root / "derived" / "io"
    dup = root / "derived" / "duplicates"
    for d in (meta, desc, dup / "Python", dup / "Java", dup / "C++"):
        d.mkdir(parents=True)
    problems = {
        "p00001": "ok",
        "p00002": "ok",
        "p00003": "no_io",
        "p00004": "japanese",
        "p00005": "image",
        "p00006": "few_js",
        "p00007": "ok",
        "p00008": "no_solutions",
        "p00009": "unverified",
    }
    with (meta / "problem_list.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "name", "dataset"])
        for pid in problems:
            writer.writerow([pid, pid, "AtCoder"])
    for pid, kind in problems.items():
        text = {"japanese": "<p>入力</p>", "image": '<p>Look <img src="x.png"></p>'}.get(
            kind, f"<p>Problem {pid}: read <var>N</var>.</p>"
        )
        (desc / f"{pid}.html").write_text(text, encoding="utf-8")
        if kind != "no_io":
            (io / pid).mkdir(parents=True)
            (io / pid / "input.txt").write_text("1\n", encoding="utf-8")
            (io / pid / "output.txt").write_text("2\n", encoding="utf-8")
        with (meta / f"{pid}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            for lang in Language:
                n = 3 if (kind == "few_js" and lang is Language.JAVASCRIPT) else 8
                for i in range(n):
                    sid = f"s{int(pid[1:]):04d}{list(Language).index(lang)}{i:04d}"
                    writer.writerow(_row(sid, f"u{i}", lang, problem_id=pid))
    (root / "derived" / "no_solutions.txt").write_text("p00008\n", encoding="utf-8")
    (root / "derived" / "unverified.txt").write_text("p00009\n", encoding="utf-8")
    (dup / "identical_problem_clusters").write_text("p00001,p00002\n", encoding="utf-8")
    return CodeNetFiles(
        problem_list=meta / "problem_list.csv",
        metadata=meta,
        descriptions=desc,
        io_data=io,
        no_solutions=root / "derived" / "no_solutions.txt",
        unverified=root / "derived" / "unverified.txt",
        clusters=dup / "identical_problem_clusters",
        duplicates=dup,
    )


def test_funnel_counts_each_criterion_in_order(tmp_path: Path) -> None:
    """Checks the funnel of the selection criteria and the final selection by cluster.

    The funnel counts the problems left after each criterion. In the final selection, of two
    problems in the same cluster the first by rank is kept; if it does not pass the
    validation, the other member of the cluster is kept instead.

    Args:
        tmp_path: Temporary directory of the test.
    """
    files = _tree(tmp_path)
    excluded = {"codenet/p00007": "oracle_mcgmark"}
    candidates, funnel, stats = find_candidates(files, SEED, excluded)
    assert [n for _, n in funnel.steps] == [9, 7, 6, 5, 4, 3, 2]
    assert stats["unverified_file"] == {
        "lines": 1,
        "problem_ids": 1,
        "submission_ids": 0,
        "other_lines": 0,
    }
    assert sorted(c.pid for c in candidates) == ["p00001", "p00002"]
    assert stats["problems_short_per_language"]["javascript"] == 1
    assert [c.rank for c in candidates] == sorted(c.rank for c in candidates)
    assert all(len(s) >= N_PER_LANGUAGE for c in candidates for s in c.submissions.values())
    restored = Candidate.from_dict(candidates[0].as_dict())
    assert restored == candidates[0]

    clusters = problem_clusters(files)
    selected, steps = final_selection(candidates, {"p00001", "p00002"}, clusters, n=250)
    assert len(selected) == 1
    first = min(("p00001", "p00002"), key=lambda p: rank_problem(SEED, p))
    assert selected[0].pid == first
    assert [n for _, n in steps] == [2, 1, 1]
    other = ({"p00001", "p00002"} - {first}).pop()
    selected, _ = final_selection(candidates, {other}, clusters, n=250)
    assert [c.pid for c in selected] == [other]


def _check(tmp_path: Path, program: str, expected: str, stdin: str = "1 2\n") -> tuple[int, str]:
    """Runs ``io_check.py`` on a Python program with the given input and expected output.

    Args:
        tmp_path: Directory where the files are written.
        program: Python program.
        expected: Expected output.
        stdin: Input of the program.

    Returns:
        The exit code and the standard error of the check.
    """
    (tmp_path / "in.txt").write_text(stdin, encoding="utf-8")
    (tmp_path / "out.txt").write_text(expected, encoding="utf-8")
    (tmp_path / "main.py").write_text(program, encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            io_check.__file__,
            str(tmp_path / "in.txt"),
            str(tmp_path / "out.txt"),
            "--",
            sys.executable,
            str(tmp_path / "main.py"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stderr


def test_io_check_ignores_trailing_spaces_only(tmp_path: Path) -> None:
    """Checks that the output comparison ignores only trailing spaces and blank lines.

    An extra line is not a trailing space.

    Args:
        tmp_path: Temporary directory of the test.
    """
    sum_prog = "a, b = map(int, input().split())\nprint(a + b, ' ')\nprint()\n"
    assert _check(tmp_path, sum_prog, "3\n")[0] == 0
    code, err = _check(tmp_path, "print(4)\n", "3\n")
    assert code == 1 and "Assertion: output mismatch" in err
    code, err = _check(tmp_path, "print( 3)\nprint(1)\n", "3\n")
    assert code == 1


def test_io_check_reports_runtime_errors(tmp_path: Path) -> None:
    """Checks that a runtime error is reported as such, not as an assertion.

    Args:
        tmp_path: Temporary directory of the test.
    """
    code, err = _check(tmp_path, "raise ValueError('boom')\n", "3\n")
    assert code != 0 and "ValueError" in err and "Assertion" not in err


def test_normalize_output_is_shared() -> None:
    """Checks that the selection and ``io_check.py`` share the same output normalization."""
    from bench.data import codenet

    assert codenet.normalize_output is io_check.normalize_output
    assert io_check.normalize_output("1 \r\n2\t\n\n") == "1\n2"


def test_codenet_executor_job_uses_the_runner_in_the_image(
    cfg: ExperimentConfig, tmp_path: Path
) -> None:
    """Checks that the CodeNet executor job runs the program through ``io_check.py``.

    The input, the expected output and ``io_check.py`` itself are passed as extra files.

    Args:
        cfg: Real configuration.
        tmp_path: Temporary directory with the I/O data of one problem.
    """
    from bench.domain.enums import Level
    from bench.domain.models import Problem
    from bench.execution.executors import EXECUTORS, CodeNetExecutor, SampleToRun, executor_name
    from bench.execution.sandbox import LocalSandbox

    (tmp_path / "p00001").mkdir()
    (tmp_path / "p00001" / "input.txt").write_bytes(b"1\n")
    (tmp_path / "p00001" / "output.txt").write_bytes(b"2\n")
    assert EXECUTORS.get(executor_name("codenet")) is CodeNetExecutor
    ex = CodeNetExecutor(cfg, LocalSandbox(), Language.JAVA, tmp_path / "w", io_root=tmp_path)
    problem = Problem(
        problem_key="codenet/p00001",
        dataset="codenet",
        level=Level.L2,
        language=Language.JAVA,
        split=None,
        prompt_text="",
        entry_point=None,
        canonical_solution=None,
        test_ref="p00001",
        contamination_risk=False,
        loc_to_generate=None,
    )
    job, files = ex.job(problem, [SampleToRun("a", problem.problem_key, 0, "class Main {}")])
    assert job["rule"] == "syntax_java" and job["compile_cmd"] == ["javac", "Main.java"]
    assert job["run_cmd"][:5] == [
        "python3",
        "../io_check.py",
        "../input.txt",
        "../expected.txt",
        "--",
    ]
    assert job["run_cmd"][5:] == ["java", "-cp", ".", "Main"]
    assert files["input.txt"] == b"1\n" and files["expected.txt"] == b"2\n"
    assert files["io_check.py"] == Path(io_check.__file__).read_bytes()


def test_prompt_builder_accepts_codenet_without_entry_point(cfg: ExperimentConfig) -> None:
    """Checks the CodeNet prompts, which have no entry point.

    The prompt ends with the problem text and mentions standard input and output; in Java it
    asks for ``public class Main``.

    Args:
        cfg: Real configuration.
    """
    from bench.config.builder import repo_root
    from bench.domain.enums import Level
    from bench.domain.models import Problem
    from bench.generation.prompt_builder import PromptBuilder

    builder = PromptBuilder(repo_root() / "configs" / "prompt" / "user", "sys", "x")
    for lang in Language:
        problem = Problem(
            problem_key="codenet/p00001",
            dataset="codenet",
            level=Level.L2,
            language=lang,
            split=None,
            prompt_text="Read N and print N.",
            entry_point=None,
            canonical_solution=None,
            test_ref="p00001",
            contamination_risk=False,
            loc_to_generate=None,
        )
        text = builder.render_user(problem)
        assert text.endswith("Read N and print N.\n")
        assert "standard input" in text and "standard output" in text
    java = Problem(
        problem_key="codenet/p00001",
        dataset="codenet",
        level=Level.L2,
        language=Language.JAVA,
        split=None,
        prompt_text="x",
        entry_point=None,
        canonical_solution=None,
        test_ref="p00001",
        contamination_risk=False,
        loc_to_generate=None,
    )
    assert "public class Main" in builder.render_user(java)


def test_codenet_templates_share_the_same_structure() -> None:
    """Checks that the four CodeNet templates have the same structure.

    They have the same number of lines, the same sentence about stdin and stdout, and end with
    the prompt after a blank line.
    """
    from bench.config.builder import repo_root

    drafts = repo_root() / "configs" / "prompt" / "user"
    texts = {lang: (drafts / f"codenet_{lang}.j2").read_text(encoding="utf-8") for lang in Language}
    lines = {lang: t.split("\n") for lang, t in texts.items()}
    assert len({len(v) for v in lines.values()}) == 1
    assert len({v[1] for v in lines.values()}) == 1
    assert all(v[-2] == "{{ prompt }}" and v[-3] == "" for v in lines.values())


def test_input_format_in_pre_keeps_spaces_and_newlines() -> None:
    """Checks that the input format inside ``<pre>`` keeps spaces and newlines.

    Adjacent variables are merged in math, and the byte order mark is removed.
    """
    html = (
        '<span class="lang-en"><p>Read <var>N</var>.</p>'
        "<pre><var>N</var>\n<var>A_1</var> <var>A_2</var> <var>...</var> <var>A_N</var>\n</pre>"
        "<p>\ufeffPrint <var>x</var><var>y</var>.</p></span>"
    )
    text = describe(html).text
    assert "```\nN\nA_1 A_2 ... A_N\n```" in text
    assert "Read $N$." in text and "Print $xy$." in text and "\ufeff" not in text


TEMPLATE_TAGS = {
    Language.PYTHON: ("python", "print(1)\n"),
    Language.JAVA: ("java", "public class Main {\n  public static void main(String[] a) {}\n}\n"),
    Language.CPP: ("cpp", "int main() {\n  return 0;\n}\n"),
    Language.JAVASCRIPT: ("javascript", "console.log(1);\n"),
}


@pytest.mark.parametrize("lang", list(Language))
def test_extractor_accepts_the_tag_of_each_codenet_template(lang: Language) -> None:
    """Checks that the extractor takes the block with the tag asked by the template.

    No prompt is prepended to the code.

    Args:
        lang: Language of the template.
    """
    from bench.config.builder import repo_root
    from bench.domain.enums import Level
    from bench.domain.models import Problem
    from bench.generation.code_extractor import FencedCodeExtractor

    tag, code = TEMPLATE_TAGS[lang]
    template = (repo_root() / "configs" / "prompt" / "user" / f"codenet_{lang}.j2").read_text(
        encoding="utf-8"
    )
    assert f"```{tag} code block" in template
    problem = Problem(problem_key="codenet/p00001", dataset="codenet", level=Level.L2,
                      language=lang, split=None, prompt_text="Read N.", entry_point=None,
                      canonical_solution=None, test_ref="p00001", contamination_risk=False,
                      loc_to_generate=None)  # fmt: skip
    other = "javascript" if lang is not Language.JAVASCRIPT else "python"
    raw = f"Here:\n```{other}\nnot this\n```\n```{tag}\n{code}```\n"
    extracted, ok = FencedCodeExtractor().extract(raw, problem)
    assert ok and extracted == code


def test_codenet_templates_are_in_the_prompt_hashes(cfg: ExperimentConfig) -> None:
    """Checks that the CodeNet templates and the system prompt are in the prompt hashes.

    Args:
        cfg: Real configuration.
    """
    from bench.generation.prompt_builder import PromptBuilder

    hashes = PromptBuilder.from_config(cfg.prompt).prompt_hashes()
    assert {f"codenet_{lang}.j2" for lang in Language} <= set(hashes)
    assert "system.txt" in hashes


def test_score_line_is_removed() -> None:
    """Checks that the score line of AtCoder is removed, but not other text with "Score"."""
    d = describe('<span class="lang-en"><p>Score : <var>300</var> points</p><p>Do it.</p></span>')
    assert d.text == "Do it.\n"
    assert describe("<p>The Score : 3 points rule.</p><p>x</p>").text.startswith("The Score")
