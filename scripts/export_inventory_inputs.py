"""Export of the inputs of the inventory of the sites (``PIPELINE_metodo.md`` of multimark, P0).

``PIPELINE_metodo.md`` is the specification of the MultiMark library and P0 one of its phases. The
script runs in **bench-core**. The inventory (``scripts/inventory_sites.py``) runs instead in the
``posthoc`` environment, which has neither pandas nor pyarrow and cannot compose the canonical
solutions as the executors do (decision of the user of 13 November 2026): this script reads the
tables of the benchmark and writes one JSONL per group, with the code **exactly** as the benchmark
uses it:

- canonical solutions: ``executor.canonical(problem)`` of the executor of the dataset (for EvalPlus
  the ``canonical_program`` of the ground truth, for CodeNet and ClassEval the human solution), as
  the ``execute`` stage does with ``source=canonical``;
- baseline: ``code`` of the samples of ``baseline/<model>/<L>_python_dev.parquet``.

Groups (file ``<group>.jsonl`` in ``--out-dir``):

| group | content |
|---|---|
| ``L1_dev_canonical`` | canonical solutions of L1 Python dev (HumanEval+ and MBPP+) |
| ``L1_dev_baseline_<model>`` | baseline of L1 Python dev, per model |
| ``L2_dev_canonical`` | canonical solutions of L2 Python dev (CodeNet) |
| ``L2_dev_baseline_<model>`` | baseline of L2 Python dev, per model |
| ``L3_classeval_canonical`` | canonical solutions of ClassEval (L3; all classes, any split) |
| ``L2_codenet_pool`` | only with ``--groups``: human CodeNet Python submissions extracted in M9, |
| | except test negatives and canonical solutions (``mcss`` self-test selection, PIPELINE §4.4) |
| ``L2_codenet_pool_extra`` | only with ``--groups`` and ``--extra-data``: pool plus the extra |
| | submissions of ``codenet_extra.py``, roles ``extra_dev`` and ``extra_unused`` |

The pool (decision of the user of 13 November 2026) takes all the Python files extracted under
``datasets.codenet.dirs.data`` (candidate problems of milestone M9, about 10 submissions each) and
excludes the negatives and canonical solutions of the test problems: by role in the selection
(``codenet_selected.yaml`` with the split of the problem) and by code equal to that of an excluded
file or of a test negative of ``data/negatives/*.parquet``. Every row also has ``role``
(``canonical_dev``, ``negative_dev``, ``unselected``); the manifest of the group reports the counts
of the exclusions. The test canonical solutions are excluded by the second decision of the user of
13 November 2026.

The enlarged pool (decisions K and later of the user of 15 November 2026) adds the Python files of
``--extra-data`` (separate folder of the extraction, ``<pid>/Python/<submission_id>.<ext>``): role
``extra_dev`` for the problems with ``split == "dev"``, ``extra_unused`` for the M9 candidates
outside L2 (split null); the files of the test problems are dropped. A file is also dropped if its
code equals an excluded file or a test negative (as above) or if its fingerprint
(``code_fingerprint``: up to whitespace) is already that of a Python file extracted in M9 (all of
them, also the excluded ones) or of an extra file that precedes it in the order of
``pick_submissions``. The counts go into the manifest (``extra_stats``).

Next to every pool, ``<pool>.test_clusters.json`` (``TEST_CLUSTERS_SUFFIX``): the test problems and
the **non**-test problems that are in the same ``identical_problem_clusters`` cluster as a test
problem (same text). ``scripts/select_mcss_selftest.py`` uses it to exclude them from the selection;
the pool stays unchanged.

Every row: ``sample_id``, ``code``, ``dataset``, ``problem_key``, ``language``, ``source``
(``canonical``/``baseline``), ``model_id`` and ``sample_index`` (``null`` for the canonical
solutions), ``split``, ``loc`` (lines of code of ``bench.lang.line_counter.count_code_lines``). For
the canonical solutions ``sample_id`` is that of repetition 0 of the ``execute`` stage (join with
``execution/canonical/...``); for the baseline it is the ``sample_id`` of the sample.

Determinism: rows sorted by (dataset, problem_key, sample_index), keys in a fixed order, UTF-8, line
ending ``\n``. A file that already exists with the same SHA-256 is not written again (``[SKIP]``);
with a different content the script stops without touching it (existing results are not overwritten:
move it to ``superseded/`` and run again). The same holds for the manifest of every group,
``<group>.jsonl.manifest.json`` (table read with the SHA-256 of its manifest in the store, rows and
SHA-256 of the JSONL; no dates).

Usage (compute or login node, bench-core; see scripts/inventory_sites.sh)::

    python scripts/export_inventory_inputs.py [--out-dir DIR] [--models qwen25_coder_7b ...] \\
        [--groups L1_dev_canonical ...] [Hydra overrides ...]

Attributes:
    LANGUAGE: Language of the exported code.
    ROW_FIELDS: Fields of every row, in the order of the JSONL.
    OPTIONAL_FIELDS: Fields written only if the row has them (``role``, CodeNet pool only).
    MANIFEST_SUFFIX: Suffix of the manifest of a group (``<group>.jsonl.manifest.json``).
    TEST_CLUSTERS_SUFFIX: Suffix of the clusters file of a pool
        (``L2_codenet_pool.test_clusters.json``).
    POOL_GROUP: Group of the CodeNet pool.
    POOL_EXTRA_GROUP: Group of the enlarged CodeNet pool.
    POOL_EXCLUDED_ROLES: Selection roles excluded from the pool.
    EXTRA_ROLES: Role of an extra file by the split of its problem.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from bench.config.builder import load_experiment
from bench.data.codenet import LANG_NAMES, CodeNetFiles, problem_clusters
from bench.data.loaders.base import normalize_newlines
from bench.domain.enums import Language, Source
from bench.domain.ids import derive_seed, sample_id
from bench.domain.models import Problem
from bench.execution.executors import Executor
from bench.execution.sandbox import LocalSandbox
from bench.lang.line_counter import count_code_lines
from bench.pipeline.stage import Cell
from bench.pipeline.stages.execute import ExecuteStage
from bench.pipeline.stages.generate_baseline import baseline_ref, problems_ref
from bench.store.artifact_store import ArtifactStore
from bench.store.refs import ArtifactRef

LANGUAGE = "python"
ROW_FIELDS = (
    "sample_id",
    "code",
    "dataset",
    "problem_key",
    "language",
    "source",
    "model_id",
    "sample_index",
    "split",
    "loc",
)
OPTIONAL_FIELDS = ("role",)
MANIFEST_SUFFIX = ".manifest.json"
TEST_CLUSTERS_SUFFIX = ".test_clusters.json"


class ExportError(RuntimeError):
    """Output file already present with a different content (not overwritten), or bad input."""


@dataclass(frozen=True)
class Group:
    """Group of the inventory: one JSONL file.

    Attributes:
        name: Name of the group and of its file.
        level: Data level of the problems.
        source: ``canonical``, ``baseline`` or ``codenet_pool``.
        split: Split of the problems (``None``: all splits, as for ClassEval).
        dataset: Dataset of the problems (``None``: all the datasets of the level).
        model_id: Generator model of the baseline groups.
    """

    name: str
    level: str
    source: str
    split: str | None
    dataset: str | None = None
    model_id: str | None = None


POOL_GROUP = Group("L2_codenet_pool", "L2", "codenet_pool", None, dataset="codenet")
POOL_EXTRA_GROUP = Group("L2_codenet_pool_extra", "L2", "codenet_pool", None, dataset="codenet")
POOL_EXCLUDED_ROLES = frozenset({"negative_test", "canonical_test"})
EXTRA_ROLES: dict[str | None, str] = {"dev": "extra_dev", None: "extra_unused"}  # per split


def groups_for(models: Iterable[str]) -> list[Group]:
    """Returns the default groups, in a fixed order (the CodeNet pool needs ``--groups``).

    Args:
        models: Generator models of the baseline groups.
    """
    models = list(models)
    out = [Group("L1_dev_canonical", "L1", "canonical", "dev")]
    out += [Group(f"L1_dev_baseline_{m}", "L1", "baseline", "dev", model_id=m) for m in models]
    out.append(Group("L2_dev_canonical", "L2", "canonical", "dev"))
    out += [Group(f"L2_dev_baseline_{m}", "L2", "baseline", "dev", model_id=m) for m in models]
    out.append(Group("L3_classeval_canonical", "L3", "canonical", None, dataset="classeval"))
    return out


def _sort_key(row: dict[str, Any]) -> tuple[str, str, int, str]:
    """Returns the sort key of a row: dataset, problem key, sample index, ``sample_id``.

    ``sample_id`` is only the last criterion: it decides among the submissions of the same problem
    of the CodeNet pool and does not change the order of the other groups (unique problem key and
    index).

    Args:
        row: Row with the fields of ``ROW_FIELDS``.
    """
    index = row["sample_index"]
    return (
        str(row["dataset"]),
        str(row["problem_key"]),
        -1 if index is None else int(index),
        str(row["sample_id"]),
    )


def canonical_rows(
    problems: list[Problem], canonical_of: Callable[[Problem], str]
) -> list[dict[str, Any]]:
    """Returns the rows of the canonical solutions.

    Args:
        problems: Problems of the group, sorted by key.
        canonical_of: ``executor.canonical`` of the dataset of the problem.
    """
    rows = []
    for p in problems:
        code = canonical_of(p)
        rows.append(
            {
                "sample_id": sample_id(
                    source=Source.HUMAN,
                    problem_key=p.problem_key,
                    language=str(p.language),
                    sample_index=0,
                ),
                "code": code,
                "dataset": p.dataset,
                "problem_key": p.problem_key,
                "language": str(p.language),
                "source": "canonical",
                "model_id": None,
                "sample_index": None,
                "split": None if p.split is None else str(p.split),
                "loc": count_code_lines(code, Language(str(p.language))),
            }
        )
    return sorted(rows, key=_sort_key)


def baseline_rows(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Returns the rows of the baseline (``CodeSample`` records).

    Args:
        records: Records of the baseline table.
    """
    rows = []
    for r in records:
        code = str(r["code"] or "")
        index = r["sample_index"]
        rows.append(
            {
                "sample_id": str(r["sample_id"]),
                "code": code,
                "dataset": str(r["dataset"]),
                "problem_key": str(r["problem_key"]),
                "language": str(r["language"]),
                "source": "baseline",
                "model_id": str(r["model_id"]),
                "sample_index": None if index is None else int(index),
                "split": None if r["split"] is None else str(r["split"]),
                "loc": count_code_lines(code, Language(str(r["language"]))),
            }
        )
    return sorted(rows, key=_sort_key)


def submission_roles(
    selection: dict[str, Any], splits: dict[str, str | None]
) -> dict[tuple[str, str], str]:
    """Returns the role of the Python submissions of the L2 selection (``codenet_selected.yaml``).

    The role is ``canonical_<split>`` or ``negative_<split>`` by ``(pid, submission_id)``; the
    extracted submissions that do not appear here are ``unselected`` (candidate problems not chosen
    or spare submissions for the deduplication).

    Args:
        selection: Content of ``codenet_selected.yaml``.
        splits: Split of every L2 problem by ``problem_key`` (``None`` for unselected ones).
    """
    roles: dict[tuple[str, str], str] = {}
    for entry in selection.get("problems", []):
        key = str(entry["problem_key"])
        pid = key.split("/", 1)[1]
        split = splits.get(key) or "none"
        subs = entry["submissions"]["python"]
        roles[(pid, str(subs["canonical"]["submission_id"]))] = f"canonical_{split}"
        for sub in subs["negatives"]:
            roles[(pid, str(sub["submission_id"]))] = f"negative_{split}"
    return roles


def pool_rows(
    files: Iterable[Path],
    roles: dict[tuple[str, str], str],
    splits: dict[str, str | None],
    test_negative_codes: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Returns the rows of the CodeNet Python pool: extracted human submissions, but not test ones.

    A file is excluded if in the selection it is a negative or the canonical solution of a test
    problem (``POOL_EXCLUDED_ROLES``) **or** if its code equals that of a file excluded by role or
    of a test negative of any table (same reading as the loader, normalized line endings): so the
    exact duplicates stay out too. The code is read as ``CodeNetLoader._code``.

    Args:
        files: Files ``<data>/<pid>/Python/<submission_id>.<ext>``.
        roles: Role of every selected submission by ``(pid, submission_id)``.
        splits: Split of every L2 problem by ``problem_key`` (``None`` for unselected ones).
        test_negative_codes: Codes of the test negatives of the negatives tables.

    Returns:
        Sorted rows and counts (``files``, ``excluded_role``, ``excluded_code``, ``kept`` and
        ``role=<role>`` for the rows kept).
    """
    rows: list[dict[str, Any]] = []
    stats: dict[str, int] = {"files": 0, "excluded_role": 0, "excluded_code": 0}
    entries = []
    for path in files:
        pid, sub_id = path.parent.parent.name, path.stem
        role = roles.get((pid, sub_id), "unselected")
        code = read_code(path)
        entries.append((pid, sub_id, role, code))
    excluded_codes = set(test_negative_codes)
    excluded_codes.update(code for _, _, role, code in entries if role in POOL_EXCLUDED_ROLES)
    for pid, sub_id, role, code in entries:
        stats["files"] += 1
        if role in POOL_EXCLUDED_ROLES:
            stats["excluded_role"] += 1
            continue
        if code in excluded_codes:
            stats["excluded_code"] += 1
            continue
        rows.append(_pool_row(pid, sub_id, code, splits.get(f"codenet/{pid}"), role))
        stats[f"role={role}"] = stats.get(f"role={role}", 0) + 1
    stats["kept"] = len(rows)
    return sorted(rows, key=_sort_key), dict(sorted(stats.items()))


def _pool_row(pid: str, sub_id: str, code: str, split: str | None, role: str) -> dict[str, Any]:
    """Returns the row of one submission of the CodeNet pool.

    Args:
        pid: CodeNet problem ID.
        sub_id: CodeNet submission ID (the file name without extension).
        code: Code read from the file, with normalized line endings.
        split: Split of the problem (``None`` outside L2).
        role: Role of the submission in the pool.
    """
    key = f"codenet/{pid}"
    return {
        "sample_id": f"{key}/python/{sub_id}",
        "code": code,
        "dataset": "codenet",
        "problem_key": key,
        "language": LANGUAGE,
        "source": POOL_GROUP.source,
        "model_id": None,
        "sample_index": None,
        "split": split,
        "loc": count_code_lines(code, Language.PYTHON),
        "role": role,
    }


def read_code(path: Path) -> str:
    """Returns the code of a CodeNet file as ``CodeNetLoader._code`` does (normalized line endings).

    Args:
        path: CodeNet submission file.
    """
    return normalize_newlines(path.read_text(encoding="utf-8", errors="replace"))


def extra_rows(
    files: Iterable[Path],
    splits: dict[str, str | None],
    known_fingerprints: set[str],
    excluded_codes: set[str],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Returns the ``extra_dev``/``extra_unused`` rows of the enlarged pool (see the module).

    The files are visited per problem in the order of ``pick_submissions`` (``derive_seed(seed,
    "codenet-sub", pid, "python", submission_id)``), so between two files with the same fingerprint
    the first of that order stays.

    Args:
        files: Files ``<extra>/<pid>/Python/<submission_id>.<ext>``.
        splits: Split of every L2 problem by ``problem_key`` (``None`` for unselected ones).
        known_fingerprints: Fingerprints of the Python files already extracted (updated here).
        excluded_codes: Codes of the excluded files and of the test negatives.
        seed: ``global_seed`` of the configuration.

    Returns:
        Sorted rows and counts (``extra_files``, ``extra_test_split``, ``extra_excluded_code``,
        ``extra_duplicate_fingerprint``, ``extra_kept`` and ``role=<role>``).
    """
    from bench.data.negatives import code_fingerprint

    def order(path: Path) -> tuple[str, int, str]:
        """Returns the order key of a file: problem, ``pick_submissions`` seed, submission."""
        pid, sub_id = path.parent.parent.name, path.stem
        return pid, derive_seed(seed, "codenet-sub", pid, str(Language.PYTHON), sub_id), sub_id

    stats = {
        "extra_files": 0,
        "extra_test_split": 0,
        "extra_excluded_code": 0,
        "extra_duplicate_fingerprint": 0,
    }
    rows = []
    for path in sorted(files, key=order):
        pid, sub_id = path.parent.parent.name, path.stem
        stats["extra_files"] += 1
        split = splits.get(f"codenet/{pid}")
        if split not in EXTRA_ROLES:
            stats["extra_test_split"] += 1
            continue
        code = read_code(path)
        if code in excluded_codes:
            stats["extra_excluded_code"] += 1
            continue
        fp = code_fingerprint(code)
        if fp in known_fingerprints:
            stats["extra_duplicate_fingerprint"] += 1
            continue
        known_fingerprints.add(fp)
        role = EXTRA_ROLES[split]
        rows.append(_pool_row(pid, sub_id, code, split, role))
        stats[f"role={role}"] = stats.get(f"role={role}", 0) + 1
    stats["extra_kept"] = len(rows)
    return sorted(rows, key=_sort_key), stats


def test_clusters(clusters: dict[str, int], splits: dict[str, str | None]) -> dict[str, Any]:
    """Returns the test problems and the non-test problems in the same cluster as a test problem.

    Args:
        clusters: Cluster of every problem by ``pid`` (``problem_clusters``).
        splits: Split of every L2 problem by ``problem_key`` (``None`` for unselected ones).
    """
    test = sorted(k.split("/", 1)[1] for k, v in splits.items() if v == "test")
    test_ids = {clusters[pid] for pid in test if pid in clusters}
    same = sorted(
        pid
        for pid, cluster in clusters.items()
        if cluster in test_ids and splits.get(f"codenet/{pid}") != "test"
    )
    return {"test_problems": test, "same_cluster_as_test": same}


def _python_files(root: Path) -> list[Path]:
    """Returns the Python files ``<pid>/Python/*`` under a folder, sorted.

    Args:
        root: Folder with one subfolder per CodeNet problem.
    """
    return sorted(f for f in root.glob(f"*/{LANG_NAMES[Language.PYTHON]}/*") if f.is_file())


def _pool(
    cfg: Any, store: ArtifactStore, extra_data: Path | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any], ArtifactRef, dict[str, Any]]:
    """Returns the CodeNet pool from disk, with roles, splits and test negatives from the artifacts.

    With ``extra_data`` it is the enlarged pool: also the rows of ``extra_rows``.

    Args:
        cfg: Configuration of the experiment.
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        extra_data: Folder of the extra extraction (``None``: the plain pool).

    Returns:
        Rows, pool section of the manifest, reference of the L2 problems and content of the clusters
        file.
    """
    spec = cfg.datasets["codenet"]
    selection = yaml.safe_load(spec.file("selected").read_text(encoding="utf-8")) or {}
    ref = problems_ref("L2", LANGUAGE)
    problems = store.read_table(ref)
    splits = {
        str(k): (None if v is None else str(v))
        for k, v in zip(problems["problem_key"], problems["split"], strict=True)
    }
    test_codes: set[str] = set()
    tables: dict[str, str | None] = {}
    for path in sorted((store.root / "data" / "negatives").glob("*.parquet")):
        nref = ArtifactRef.of("negatives", f"data/negatives/{path.name}")
        if not store.exists(nref):
            continue
        table = store.read_table(nref)
        test = table[(table["split"] == "test") & (table["language"] == LANGUAGE)]
        test_codes.update(str(c) for c in test["code"])
        tables[nref.path.as_posix()] = _input_sha(store, nref)
    files = _python_files(Path(spec.dirs["data"]))
    roles = submission_roles(selection, splits)
    rows, stats = pool_rows(files, roles, splits, test_codes)
    extra_stats: dict[str, Any] | None = None
    if extra_data is not None:
        more, extra_stats = _extra(files, roles, splits, test_codes, extra_data, cfg)
        rows = sorted(rows + more, key=_sort_key)
    extra = {
        "stats": stats,
        "negative_tables": tables,
        "test_negative_codes": len(test_codes),
        "global_seed": int(cfg.global_seed),  # for the order of the mcss self-test selection
    }
    if extra_stats is not None:
        extra["extra_stats"] = extra_stats
    codenet_files = CodeNetFiles.from_spec(spec)
    side = {
        "clusters_file": str(codenet_files.clusters),
        "clusters_sha256": hashlib.sha256(codenet_files.clusters.read_bytes()).hexdigest(),
        **test_clusters(problem_clusters(codenet_files), splits),
    }
    return rows, extra, ref, side


def _extra(
    files: list[Path],
    roles: dict[tuple[str, str], str],
    splits: dict[str, str | None],
    test_codes: set[str],
    extra_data: Path,
    cfg: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Returns the extra rows of ``extra_data``, checked against the M9 Python files (``files``).

    Args:
        files: Python files extracted in M9.
        roles: Role of every selected submission by ``(pid, submission_id)``.
        splits: Split of every L2 problem by ``problem_key`` (``None`` for unselected ones).
        test_codes: Codes of the test negatives.
        extra_data: Folder of the extra extraction.
        cfg: Configuration of the experiment (``global_seed``).

    Raises:
        ExportError: If the folder is missing or holds files already in the M9 data.
    """
    from bench.data.negatives import code_fingerprint

    if not extra_data.is_dir():
        raise ExportError(f"extra data folder not found: {extra_data}")
    codes = [read_code(f) for f in files]
    excluded = set(test_codes)
    excluded.update(
        c
        for f, c in zip(files, codes, strict=True)
        if roles.get((f.parent.parent.name, f.stem)) in POOL_EXCLUDED_ROLES
    )
    present = {(f.parent.parent.name, f.stem) for f in files}
    extra_files = _python_files(extra_data)
    clash = [f for f in extra_files if (f.parent.parent.name, f.stem) in present]
    if clash:
        raise ExportError(f"{len(clash)} extra files are already in the M9 data, e.g. {clash[0]}")
    known = {code_fingerprint(c) for c in codes}
    rows, stats = extra_rows(extra_files, splits, known, excluded, int(cfg.global_seed))
    return rows, {**stats, "extra_data": str(extra_data)}


def jsonl_bytes(rows: Iterable[dict[str, Any]]) -> bytes:
    """Returns the deterministic JSONL content.

    The keys are in the order of ``ROW_FIELDS``, then the optional fields of ``OPTIONAL_FIELDS`` if
    the row has them, like ``role`` of the CodeNet pool.

    Args:
        rows: Rows of a group, already sorted.
    """
    lines = [
        json.dumps(
            {k: row[k] for k in (*ROW_FIELDS, *(f for f in OPTIONAL_FIELDS if f in row))},
            ensure_ascii=False,
        )
        for row in rows
    ]
    return "".join(line + "\n" for line in lines).encode("utf-8")


def write_if_new(path: Path, data: bytes) -> str:
    """Writes ``data`` atomically, unless the file already exists.

    Args:
        path: JSONL, manifest or clusters file of a group.
        data: Bytes to write.

    Returns:
        ``"written"`` or ``"unchanged"`` (same SHA-256: nothing written).

    Raises:
        ExportError: If the file exists with a different content.
    """
    digest = hashlib.sha256(data).hexdigest()
    if path.exists():
        current = hashlib.sha256(path.read_bytes()).hexdigest()
        if current == digest:
            return "unchanged"
        raise ExportError(
            f"{path} exists with different content (sha256 {current[:12]} != {digest[:12]}): "
            "move it to superseded/ and rerun"
        )
    ArtifactStore._check_write_static(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")  # one name per process
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return "written"


class _Ctx:
    """Minimal context for ``ExecuteStage._executors`` (only the store is needed).

    Attributes:
        store: Store of the artifacts read.
    """

    def __init__(self, store: ArtifactStore) -> None:
        """Initializes the context with the store.

        Args:
            store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        """
        self.store = store


def _problems(store: ArtifactStore, group: Group) -> list[Problem]:
    """Returns the problems of a group, filtered by split and dataset and sorted by key.

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        group: Canonical group whose level, split and dataset filter the problems.
    """
    table = store.read_table(problems_ref(group.level, LANGUAGE))
    if group.split is not None:
        table = table[table["split"] == group.split]
    if group.dataset is not None:
        table = table[table["dataset"] == group.dataset]
    problems = [Problem.model_validate(r) for r in table.to_dict(orient="records")]
    return sorted(problems, key=lambda p: p.problem_key)


def _canonical_code(executors: dict[str, Executor], problem: Problem) -> str:
    """Returns the canonical solution as the executor of its dataset composes it (``execute``).

    Args:
        executors: Executor of every dataset.
        problem: Problem of the canonical solution.
    """
    return executors[problem.dataset].canonical(problem)


def _input_sha(store: ArtifactStore, ref: ArtifactRef) -> str | None:
    """Returns the data SHA-256 in the manifest of an artifact (``None`` without manifest).

    Args:
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        ref: Reference of the artifact read.
    """
    manifest = store.read_manifest(ref)
    return manifest.data_sha256 if manifest else None


def export(
    cfg: Any,
    store: ArtifactStore,
    out_dir: Path,
    models: list[str],
    only: Iterable[str] | None = None,
    extra_data: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Exports the groups (all, or those of ``only``) and returns the manifests per group.

    Args:
        cfg: Configuration of the experiment (``stage=execute``).
        store: Store of the artifacts read (``paths.artifacts`` of the cluster).
        out_dir: Folder where the JSONL files and their manifests are written.
        models: Generator models of the baseline groups.
        only: Names of the groups to export (all the default groups if ``None``).
        extra_data: Folder of the extra extraction, for the enlarged pool.

    Raises:
        ExportError: If a group is unknown or an output file already exists with a different
            content.
    """
    groups = groups_for(models)
    if only is not None:
        wanted = set(only)
        known = [*groups, POOL_GROUP, POOL_EXTRA_GROUP]
        unknown = sorted(wanted - {g.name for g in known})
        if unknown:
            raise ExportError(f"unknown groups {unknown}; known: {[g.name for g in known]}")
        groups = [g for g in known if g.name in wanted]
    if any(g is POOL_EXTRA_GROUP for g in groups) and extra_data is None:
        raise ExportError(f"group {POOL_EXTRA_GROUP.name} requires --extra-data")
    stage = ExecuteStage(cfg)
    sandbox = LocalSandbox()  # the canonical solutions run nothing: no container
    manifests: dict[str, dict[str, Any]] = {}
    for group in groups:
        pool_extra: dict[str, Any] | None = None
        side: dict[str, Any] | None = None
        if group is POOL_GROUP:
            rows, pool_extra, ref, side = _pool(cfg, store)
        elif group is POOL_EXTRA_GROUP:
            rows, pool_extra, ref, side = _pool(cfg, store, extra_data)
        elif group.source == "canonical":
            ref = problems_ref(group.level, LANGUAGE)
            problems = _problems(store, group)
            cell = Cell(source="canonical", level=group.level, language=LANGUAGE)
            executors: dict[str, Executor] = stage._executors(
                _Ctx(store),  # type: ignore[arg-type]
                cell,
                problems,
                sandbox,
            )
            rows = canonical_rows(problems, functools.partial(_canonical_code, executors))
        else:
            assert group.model_id is not None and group.split is not None
            ref = baseline_ref(group.model_id, group.level, LANGUAGE, group.split)
            records = store.read_table(ref).to_dict(orient="records")
            rows = baseline_rows({str(k): v for k, v in r.items()} for r in records)
        data = jsonl_bytes(rows)
        path = out_dir / f"{group.name}.jsonl"
        manifest = {
            "group": group.name,
            "input": {"path": ref.path.as_posix(), "sha256": _input_sha(store, ref)},
            "rows": len(rows),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        if pool_extra is not None:
            manifest["pool"] = pool_extra
        manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
        outcome = write_if_new(path, data)
        write_if_new(path.with_name(path.name + MANIFEST_SUFFIX), manifest_bytes)
        if side is not None:
            side_bytes = (json.dumps(side, indent=2, sort_keys=True) + "\n").encode("utf-8")
            write_if_new(path.with_name(group.name + TEST_CLUSTERS_SUFFIX), side_bytes)
        tag = "SKIP" if outcome == "unchanged" else "OK"
        print(f"[{tag}] {group.name}: {len(rows)} rows -> {path}", flush=True)
        manifests[group.name] = manifest
    return manifests


def default_out_dir(cfg: Any) -> Path:
    """Returns the default folder: ``<artifacts>/_runs/diagnostics/inventory/inputs``.

    Args:
        cfg: Configuration of the experiment.
    """
    return Path(cfg.paths.artifacts) / "_runs" / "diagnostics" / "inventory" / "inputs"


def main(argv: list[str] | None = None) -> int:
    """Exports the groups; returns 0, or 1 on an ``ExportError``.

    Args:
        argv: Command-line arguments (``sys.argv`` if ``None``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--out-dir", type=Path, help="default: <artifacts>/_runs/diagnostics/...")
    parser.add_argument("--models", nargs="+", help="default: models of configs/config.yaml")
    parser.add_argument("--groups", nargs="+", help="only these groups (default: all)")
    parser.add_argument(
        "--extra-data",
        type=Path,
        help=f"folder <pid>/Python/<file> of the extra extraction (group {POOL_EXTRA_GROUP.name})",
    )
    parser.add_argument("overrides", nargs="*", help="Hydra overrides (e.g. paths=local)")
    args = parser.parse_args(argv)
    # ``stage`` is required in the configuration: ``execute`` is used, whose executors the
    # script reuses. The command-line overrides come after and win (for example paths=local).
    cfg = load_experiment(["paths=cluster", "stage=execute", *args.overrides])
    store = ArtifactStore(Path(cfg.paths.artifacts))
    out_dir = args.out_dir or default_out_dir(cfg)
    try:
        export(cfg, store, out_dir, list(args.models or cfg.models), args.groups, args.extra_data)
    except ExportError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
