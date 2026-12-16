"""Project CodeNet for Level 2: metadata, eligibility of the problems and problem texts (M9).

Rules (cluster_info §8.6, SPEC §10.4; decisions of the user of 7 and 13 October 2026):

- a problem is eligible if it has the I/O case, is not in ``no_solutions.txt``, in
  ``unverified_accepted_solutions.txt`` (it lists problems) or among the excluded ones of the
  oracle, has an English description without images and, in **each** of the 4 languages, at
  least 6 ``Accepted`` submissions of distinct users, in a version compatible with the sandbox
  (Python 3, C++ compilable as C++17, Java, JavaScript on Node.js);
- the submissions of a language are sorted by
  ``derive_seed(global_seed, "codenet-sub", pid, language, submission_id)``: the first is the
  canonical solution, the next 5 are the human negatives; a submission of a user already taken,
  or a near-duplicate (``derived/duplicates``) of one already taken, is skipped;
- the problems are sorted by ``derive_seed(global_seed, "codenet-select", pid)``; of the same
  cluster of ``identical_problem_clusters`` at most one stays (the first eligible in the order).

The count of the problems left after each criterion goes into the manifest of the selection.
``normalize_output`` is re-exported from ``bench.execution.io_check``: the same rule as in the
sandbox.

Attributes:
    PID: Pattern of a CodeNet problem id.
    SID: Pattern of a CodeNet submission id.
    LANG_NAMES: Value of the ``language`` column of the metadata and name of the folder in
        ``data/<pid>/``, by language.
    DUPLICATE_DIRS: Folder of ``derived/duplicates`` by language (JavaScript has none: code
        fingerprint only).
    DEFAULT_EXT: Default file extension by language.
    N_NEGATIVES: Human negatives per problem and language.
    N_PER_LANGUAGE: Submissions needed per language: canonical + negatives.
    N_EXTRACT: Submissions extracted per language (reserve for the code deduplication).
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from bench.domain.enums import Language
from bench.domain.errors import DataError
from bench.domain.ids import derive_seed
from bench.execution.io_check import normalize_output  # noqa: F401 - stessa regola della sandbox

PID = re.compile(r"p\d{5}")
SID = re.compile(r"s\d{9}")
LANG_NAMES: dict[Language, str] = {
    Language.PYTHON: "Python",
    Language.JAVA: "Java",
    Language.CPP: "C++",
    Language.JAVASCRIPT: "JavaScript",
}
DUPLICATE_DIRS: dict[Language, str] = {
    Language.PYTHON: "Python",
    Language.JAVA: "Java",
    Language.CPP: "C++",
}
DEFAULT_EXT: dict[Language, str] = {
    Language.PYTHON: "py",
    Language.JAVA: "java",
    Language.CPP: "cpp",
    Language.JAVASCRIPT: "js",
}
N_NEGATIVES = 5
N_PER_LANGUAGE = 1 + N_NEGATIVES
N_EXTRACT = 10
_SCORE = re.compile(r"^Score\s*:\s*\$?\d+\$?\s*points?[ \t]*\n+", re.MULTILINE)
_JAPANESE = re.compile(r"[぀-ヿ㐀-䶿一-鿿]")


def compatible(lang: Language, original_language: str) -> bool:
    """Tells whether the version of a submission runs in the sandbox.

    The sandbox has Python 3.11, g++ C++17, JDK 17 and Node.

    - Python: only Python 3 or PyPy3 (no Python 2, no "Python" without a version);
    - C++: GCC or Clang (no MSVC, no C++20);
    - Java: all the versions (the class ``Main`` is checked by the validation);
    - JavaScript: only Node.js (also "JavaScript" without an engine, which on AIZU is Node).

    Args:
        lang: Language.
        original_language: ``original_language`` of the metadata.

    Returns:
        ``True`` if the version is compatible.
    """
    text = original_language.strip().lower()
    if lang is Language.PYTHON:
        return re.search(r"(python|pypy)\s*\(?\s*3", text) is not None
    if lang is Language.CPP:
        return not re.search(r"msvc|visual|c\+\+\s*20|c\+\+2a", text)
    if lang is Language.JAVA:
        return True
    if lang is Language.JAVASCRIPT:
        return "node" in text or text == "javascript"
    return False


def parse_groups(text: str, pattern: re.Pattern[str]) -> list[frozenset[str]]:
    """Parses groups of identifiers (clusters of problems or of near-duplicate submissions).

    If the file separates the groups with empty lines, a group is a block; otherwise it is a
    line. Only the groups with at least two identifiers are kept.

    Args:
        text: Content of the file.
        pattern: Pattern of an identifier.

    Returns:
        The groups.
    """
    text = text.replace("\r\n", "\n").strip()
    chunks = re.split(r"\n[ \t]*\n", text) if re.search(r"\n[ \t]*\n", text) else text.split("\n")
    groups = [frozenset(pattern.findall(chunk)) for chunk in chunks]
    return [g for g in groups if len(g) > 1]


def group_index(groups: Iterable[frozenset[str]]) -> dict[str, int]:
    """Maps each identifier to the index of its group.

    Args:
        groups: Groups.

    Returns:
        Identifier → index.
    """
    return {item: i for i, group in enumerate(groups) for item in group}


@dataclass
class Description:
    """Text of a problem converted from HTML, with the features used by the criteria.

    Attributes:
        text: Text.
        n_images: Number of images.
        has_japanese: Whether the text contains Japanese characters.
        has_math: Whether the text contains math (``$...$``, ``\\(`` or ``\\[``).
        has_table: Whether the HTML contains a table.
    """

    text: str
    n_images: int
    has_japanese: bool
    has_math: bool
    has_table: bool


_BLOCK = frozenset(
    {
        "p",
        "div",
        "section",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "ul",
        "ol",
        "table",
        "center",
        "blockquote",
        "dl",
        "dt",
        "dd",
        "hr",
    }
)
_SKIP = frozenset({"script", "style", "head", "title"})


class _TextParser(HTMLParser):
    """Conversion HTML → text (see ``describe``).

    Attributes:
        parts: Text pieces emitted so far.
        skip: Depth inside skipped tags (``script``, ``style``, ...).
        pre: Depth inside ``<pre>``.
        n_images: Number of images.
        n_tables: Number of tables.
        cell: Index of the current cell in a table row.
    """

    def __init__(self) -> None:
        """Initializes the parser, with character references converted."""
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0
        self.pre = 0
        self.n_images = 0
        self.n_tables = 0
        self.cell = 0

    def _emit(self, text: str) -> None:
        """Appends a piece of text."""
        self.parts.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Handles an opening tag; inside ``<pre>`` the formats stay plain text (no ``$``).

        Args:
            tag: Tag name.
            attrs: Attributes.
        """
        if tag in _SKIP:
            self.skip += 1
        elif tag == "pre":
            self.pre += 1
            self._emit("\n\x00PRE\n")
        elif tag == "br":
            self._emit("\n")
        elif tag == "li":
            self._emit("\n- ")
        elif tag == "tr":
            self.cell = 0
            self._emit("\n")
        elif tag in ("td", "th"):
            if self.cell:
                self._emit(" | ")
            self.cell += 1
        elif tag == "var" and not self.pre:
            self._emit("$")
        elif tag == "img":
            self.n_images += 1
            self._emit("[image]")
        elif tag in _BLOCK:
            self.n_tables += tag == "table"
            self._emit("\n\n")

    def handle_endtag(self, tag: str) -> None:
        """Handles a closing tag.

        Args:
            tag: Tag name.
        """
        if tag in _SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag == "pre":
            self.pre = max(0, self.pre - 1)
            self._emit("\n\x00/PRE\n")
        elif tag == "var" and not self.pre:
            self._emit("$")
        elif tag in _BLOCK:
            self._emit("\n\n")

    def handle_data(self, data: str) -> None:
        """Handles text: unchanged inside ``<pre>``, whitespace collapsed elsewhere.

        Args:
            data: Text.
        """
        if self.skip:
            return
        if self.pre:
            self._emit(data)
        else:
            self._emit(re.sub(r"\s+", " ", data))


def _english_part(html: str) -> str:
    """Keeps only the content of ``<span class="lang-en">`` of bilingual AtCoder texts.

    The end of the span is found by counting the nested spans.

    Args:
        html: HTML of the problem.

    Returns:
        The English part, or the whole HTML if there is none.
    """
    start = re.search(r"<span\s+class=[\"']lang-en[\"']\s*>", html, re.IGNORECASE)
    if start is None:
        return html
    depth, pos = 1, start.end()
    for tag in re.finditer(r"<(/?)span\b[^>]*>", html[pos:], re.IGNORECASE):
        depth += -1 if tag.group(1) else 1
        if depth == 0:
            return html[pos : pos + tag.start()]
    return html[pos:]


def _layout(raw: str) -> str:
    """Normalizes spaces and empty lines outside the ``<pre>`` blocks, which stay identical.

    The ``<pre>`` blocks become fenced blocks; empty or adjacent ``<var>`` (``$$``) are removed.

    Args:
        raw: Text emitted by the parser.

    Returns:
        The text, ending with a newline.
    """
    out: list[str] = []
    for i, chunk in enumerate(re.split(r"\n\x00/?PRE\n", raw)):
        if i % 2:
            out.append("```\n" + chunk.strip("\n") + "\n```")
            continue
        lines = [line.strip() for line in chunk.split("\n")]
        out.append(re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip("\n"))
    text = "\n\n".join(part for part in out if part.strip())
    return re.sub(r"\$\$", "", text).strip() + "\n"


def describe(html: str) -> Description:
    """Converts the HTML of a problem to text.

    - Bilingual AtCoder texts: only the English part (``span.lang-en``).
    - Blocks (paragraphs, titles, lists) on their own lines; ``<li>`` → ``- ``.
    - ``<pre>`` (input/output examples) in a fenced block, with the content unchanged.
    - ``<var>`` → ``$...$`` outside the ``<pre>``; inside the ``<pre>`` (input and output
      formats) only the content, with spaces and newlines unchanged; existing TeX stays as is.
    - Tables: one line per ``<tr>``, cells separated by `` | ``.
    - Images: ``[image]`` (and count, an exclusion criterion).
    - The BOM (U+FEFF) is removed; the other characters stay unchanged.
    - The line ``Score : $N$ points`` of the AtCoder pages is removed: it is a metadatum of the
      contest (score), not part of the task (decision of the user of 13 October 2026).

    Args:
        html: HTML of the problem.

    Returns:
        The text and its features.
    """
    parser = _TextParser()
    parser.feed(_english_part(html))
    parser.close()
    text = _layout(unescape("".join(parser.parts)).replace("﻿", ""))
    text = _SCORE.sub("", text, count=1)
    return Description(
        text=text,
        n_images=parser.n_images,
        has_japanese=_JAPANESE.search(text) is not None,
        has_math=bool(re.search(r"\$[^$\n]+\$|\\\(|\\\[", text)),
        has_table=parser.n_tables > 0,
    )


@dataclass(frozen=True)
class Submission:
    """Submission of CodeNet.

    Attributes:
        submission_id: Submission id.
        user_id: User id.
        language: Language.
        original_language: ``original_language`` of the metadata.
        ext: File extension.
    """

    submission_id: str
    user_id: str
    language: Language
    original_language: str
    ext: str

    def relpath(self, pid: str) -> str:
        """Returns the path relative to ``Project_CodeNet/data``."""
        return f"{pid}/{LANG_NAMES[self.language]}/{self.submission_id}.{self.ext}"

    def as_dict(self) -> dict[str, str]:
        """Returns the submission as a dictionary, without the language."""
        return {
            "submission_id": self.submission_id,
            "user_id": self.user_id,
            "original_language": self.original_language,
            "ext": self.ext,
        }


def rank_problem(seed: int, pid: str) -> int:
    """Returns the rank of a problem in the selection (lower comes first).

    Args:
        seed: Global seed.
        pid: Problem id.

    Returns:
        The rank.
    """
    return int(derive_seed(seed, "codenet-select", pid))


def pick_submissions(
    seed: int,
    pid: str,
    lang: Language,
    rows: Sequence[Mapping[str, str]],
    unverified: set[str],
    duplicates: Mapping[str, int],
    limit: int = N_EXTRACT,
) -> list[Submission]:
    """Picks the accepted, verified and compatible submissions, in the order of ``derive_seed``.

    A submission of a user already taken, or in the same near-duplicate group as one already
    taken, is skipped.

    Args:
        seed: Global seed.
        pid: Problem id.
        lang: Language.
        rows: Metadata rows of the problem.
        unverified: Unverified submission ids.
        duplicates: Submission → near-duplicate group.
        limit: Maximum number of submissions.

    Returns:
        At most ``limit`` submissions.
    """
    name = LANG_NAMES[lang]
    pool = [
        r
        for r in rows
        if r.get("language") == name
        and r.get("status") == "Accepted"
        and r["submission_id"] not in unverified
        and compatible(lang, r.get("original_language", ""))
    ]
    pool.sort(
        key=lambda r: (
            derive_seed(seed, "codenet-sub", pid, str(lang), r["submission_id"]),
            r["submission_id"],
        )
    )
    chosen: list[Submission] = []
    users: set[str] = set()
    groups: set[int] = set()
    for r in pool:
        group = duplicates.get(r["submission_id"])
        if r["user_id"] in users or (group is not None and group in groups):
            continue
        users.add(r["user_id"])
        if group is not None:
            groups.add(group)
        chosen.append(
            Submission(
                submission_id=r["submission_id"],
                user_id=r["user_id"],
                language=lang,
                original_language=r.get("original_language", ""),
                ext=r.get("filename_ext") or DEFAULT_EXT[lang],
            )
        )
        if len(chosen) == limit:
            break
    return chosen


@dataclass
class Candidate:
    """Problem that passes the criteria on the metadata and on the text.

    Attributes:
        pid: Problem id.
        rank: Rank in the selection.
        source: AtCoder or AIZU (``problem_list.csv``).
        submissions: Picked submissions by language.
        has_math: Whether the text contains math.
        has_table: Whether the text contains a table.
    """

    pid: str
    rank: int
    source: str
    submissions: dict[Language, list[Submission]]
    has_math: bool
    has_table: bool

    def as_dict(self) -> dict[str, Any]:
        """Returns the candidate as a JSON dictionary."""
        return {
            "pid": self.pid,
            "rank": self.rank,
            "source": self.source,
            "has_math": self.has_math,
            "has_table": self.has_table,
            "submissions": {
                str(lang): [s.as_dict() for s in subs] for lang, subs in self.submissions.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Candidate:
        """Builds a candidate from the dictionary of ``as_dict``.

        Args:
            data: Dictionary.

        Returns:
            The candidate.
        """
        return cls(
            pid=str(data["pid"]),
            rank=int(data["rank"]),
            source=str(data.get("source", "")),
            has_math=bool(data.get("has_math")),
            has_table=bool(data.get("has_table")),
            submissions={
                Language(lang): [Submission(language=Language(lang), **s) for s in subs]
                for lang, subs in data["submissions"].items()
            },
        )


@dataclass
class Funnel:
    """Problems left after each criterion, in the order of application.

    Attributes:
        steps: Criterion and number of problems left.
    """

    steps: list[tuple[str, int]] = field(default_factory=list)

    def add(self, name: str, n: int) -> None:
        """Records the problems left after a criterion.

        Args:
            name: Criterion.
            n: Problems left.
        """
        self.steps.append((name, n))

    def as_list(self) -> list[dict[str, Any]]:
        """Returns the steps as a list of ``criterion``/``remaining`` dictionaries."""
        return [{"criterion": name, "remaining": n} for name, n in self.steps]


def read_csv(path: Path) -> list[dict[str, str]]:
    """Reads the rows of a metadata CSV file.

    Args:
        path: File.

    Returns:
        The rows.

    Raises:
        DataError: If the file is missing.
    """
    if not path.is_file():
        raise DataError(f"file not found: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@dataclass
class CodeNetFiles:
    """Paths of CodeNet (``configs/dataset/codenet.yaml``).

    Attributes:
        problem_list: ``problem_list.csv``.
        metadata: Folder of the metadata.
        descriptions: Folder of the problem descriptions.
        io_data: Folder of the I/O cases.
        no_solutions: ``no_solutions.txt``.
        unverified: ``unverified_accepted_solutions.txt``.
        clusters: ``identical_problem_clusters``.
        duplicates: Folder ``derived/duplicates``.
    """

    problem_list: Path
    metadata: Path
    descriptions: Path
    io_data: Path
    no_solutions: Path
    unverified: Path
    clusters: Path
    duplicates: Path

    @classmethod
    def from_spec(cls, spec: Any) -> CodeNetFiles:
        """Builds the paths from the configuration of the dataset.

        Args:
            spec: Configuration of the dataset ``codenet``.

        Returns:
            The paths.
        """
        return cls(
            problem_list=spec.dirs["metadata"] / "problem_list.csv",
            metadata=spec.dirs["metadata"],
            descriptions=spec.dirs["problem_descriptions"],
            io_data=spec.dirs["io_data"],
            no_solutions=spec.file("no_solutions"),
            unverified=spec.file("unverified_accepted"),
            clusters=spec.file("identical_clusters"),
            duplicates=spec.dirs["duplicates"],
        )


def duplicate_index(root: Path) -> dict[str, int]:
    """Maps each submission to its near-duplicate group (all languages of ``derived/duplicates``).

    Args:
        root: Folder ``derived/duplicates``.

    Returns:
        Submission → group.

    Raises:
        DataError: If the folder of a language is missing.
    """
    groups: list[frozenset[str]] = []
    for name in sorted(set(DUPLICATE_DIRS.values())):
        folder = root / name
        if not folder.is_dir():
            raise DataError(f"duplicates folder not found: {folder}")
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            groups += parse_groups(path.read_text(encoding="utf-8", errors="replace"), SID)
    return group_index(groups)


def find_candidates(
    files: CodeNetFiles, seed: int, excluded: Mapping[str, str]
) -> tuple[list[Candidate], Funnel, dict[str, Any]]:
    """Applies the criteria on the metadata and on the text, in the order of the ``Funnel``.

    ``unverified_accepted_solutions.txt`` lists problems (one ``pXXXXX`` line each): the
    problems are excluded and, if the file also listed submissions, none of them is ever used.
    A missing metadata file makes ``read_csv`` raise ``DataError``.

    Args:
        files: Paths of CodeNet.
        seed: Global seed.
        excluded: Excluded problems (``problem_key`` → use).

    Returns:
        The candidates in order of rank, the counts and diagnostic statistics.
    """
    funnel = Funnel()
    problems = read_csv(files.problem_list)
    source = {r["id"]: r.get("dataset", "") for r in problems}
    pids = sorted((p for p in source if PID.fullmatch(p)), key=lambda p: (rank_problem(seed, p), p))
    funnel.add("total (problem_list.csv)", len(pids))

    no_solutions = set(PID.findall(files.no_solutions.read_text(encoding="utf-8")))
    pids = [
        p
        for p in pids
        if p not in no_solutions
        and (files.io_data / p / "input.txt").is_file()
        and (files.io_data / p / "output.txt").is_file()
    ]
    funnel.add("input/output case present, not in no_solutions.txt", len(pids))

    excluded_pids = {k.split("/", 1)[1] for k in excluded}
    pids = [p for p in pids if p not in excluded_pids]
    funnel.add("not excluded (codenet_excluded.yaml, MCGMark oracle)", len(pids))

    unverified_text = files.unverified.read_text(encoding="utf-8", errors="replace")
    unverified_pids = set(PID.findall(unverified_text))
    unverified = set(SID.findall(unverified_text))
    lines = [line.strip() for line in unverified_text.splitlines() if line.strip()]
    pids = [p for p in pids if p not in unverified_pids]
    funnel.add("not in unverified_accepted_solutions.txt", len(pids))

    texts: dict[str, Description] = {}
    for p in pids:
        path = files.descriptions / f"{p}.html"
        if path.is_file():
            texts[p] = describe(path.read_text(encoding="utf-8", errors="replace"))
    pids = [p for p in pids if p in texts and not texts[p].has_japanese and texts[p].text.strip()]
    funnel.add("description present and in English", len(pids))

    pids = [p for p in pids if texts[p].n_images == 0]
    funnel.add("no images in the description", len(pids))

    duplicates = duplicate_index(files.duplicates)
    candidates: list[Candidate] = []
    short: dict[str, int] = {str(lang): 0 for lang in LANG_NAMES}
    for p in pids:
        rows = read_csv(files.metadata / f"{p}.csv")
        subs = {
            lang: pick_submissions(seed, p, lang, rows, unverified, duplicates)
            for lang in LANG_NAMES
        }
        missing = [lang for lang, s in subs.items() if len(s) < N_PER_LANGUAGE]
        for lang in missing:
            short[str(lang)] += 1
        if missing:
            continue
        candidates.append(
            Candidate(
                pid=p,
                rank=rank_problem(seed, p),
                source=source.get(p, ""),
                submissions=subs,
                has_math=texts[p].has_math,
                has_table=texts[p].has_table,
            )
        )
    funnel.add(
        f"compatible versions: >= {N_PER_LANGUAGE} accepted, verified, distinct users, "
        "not near-duplicates, in each of the 4 languages",
        len(candidates),
    )
    stats = {
        "unverified_file": {
            "lines": len(lines),
            "problem_ids": len(unverified_pids),
            "submission_ids": len(unverified),
            "other_lines": sum(1 for x in lines if not PID.fullmatch(x) and not SID.search(x)),
        },
        "duplicate_submissions_indexed": len(duplicates),
        "problems_short_per_language": short,
        "japanese_descriptions": sum(1 for d in texts.values() if d.has_japanese),
    }
    return candidates, funnel, stats


def problem_clusters(files: CodeNetFiles) -> dict[str, int]:
    """Maps each problem to its cluster of ``identical_problem_clusters``.

    Args:
        files: Paths of CodeNet.

    Returns:
        Problem → cluster.
    """
    text = files.clusters.read_text(encoding="utf-8", errors="replace")
    return group_index(parse_groups(text, PID))


def one_per_cluster(ranked: Sequence[str], clusters: Mapping[str, int]) -> list[str]:
    """Keeps at most one problem per cluster: the first in the given order.

    Args:
        ranked: Problems in order.
        clusters: Problem → cluster.

    Returns:
        The kept problems, in order.
    """
    seen: set[int] = set()
    kept = []
    for pid in ranked:
        cluster = clusters.get(pid)
        if cluster is not None:
            if cluster in seen:
                continue
            seen.add(cluster)
        kept.append(pid)
    return kept


def dedup_codes(
    subs: Sequence[Submission], codes: Mapping[str, str | None]
) -> tuple[list[Submission], list[str]]:
    """Keeps the first ``N_PER_LANGUAGE`` submissions with code present and a new fingerprint.

    The fingerprint (``code_fingerprint``) removes the exact duplicates up to whitespace in all
    the languages; for JavaScript, which has no ``derived/duplicates``, it is the only
    deduplication.

    Args:
        subs: Submissions in order.
        codes: Submission id → code, or ``None`` if missing.

    Returns:
        The chosen submissions and the reasons of the drops (``missing``, ``duplicate``).
    """
    from bench.data.negatives import code_fingerprint

    chosen: list[Submission] = []
    dropped: list[str] = []
    seen: set[str] = set()
    for sub in subs:
        code = codes.get(sub.submission_id)
        if code is None:
            dropped.append("missing")
            continue
        fp = code_fingerprint(code)
        if fp in seen:
            dropped.append("duplicate")
            continue
        seen.add(fp)
        chosen.append(sub)
        if len(chosen) == N_PER_LANGUAGE:
            break
    return chosen, dropped


def final_selection(
    candidates: Sequence[Candidate],
    valid: set[str],
    clusters: Mapping[str, int],
    n: int,
) -> tuple[list[Candidate], list[tuple[str, int]]]:
    """Selects the first ``n`` eligible problems by rank, at most one per cluster.

    Args:
        candidates: Candidates.
        valid: Problem ids that passed the sandbox validation.
        clusters: Problem → cluster.
        n: Number of problems to select.

    Returns:
        The chosen problems (sorted by rank) and the counts of the steps (validation, cluster,
        choice). If the eligible problems are fewer than ``n``, all of them are chosen.
    """
    ranked = sorted(candidates, key=lambda c: (c.rank, c.pid))
    passed = [c for c in ranked if c.pid in valid]
    kept_pids = set(one_per_cluster([c.pid for c in passed], clusters))
    kept = [c for c in passed if c.pid in kept_pids]
    steps = [
        ("sandbox validation: canonical and 5 negatives pass in all 4 languages", len(passed)),
        ("at most one problem per identical_problem_clusters cluster", len(kept)),
        (
            f"selected: first {n} by derive_seed(global_seed, 'codenet-select', pid)",
            min(n, len(kept)),
        ),
    ]
    return kept[:n], steps
