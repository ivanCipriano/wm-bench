"""Selection of the 250 CodeNet problems of Level 2 (Milestone 9; cluster_info §8.6).

Items 1 and 11 of the project TODO list.

Usage (with bench-core), in three steps:
    python scripts/codenet_select.py candidates   # login node: criteria on metadata and text
    # selective extraction: tar -xzf Project_CodeNet.tar.gz -T extract_list.txt (job on defq)
    python scripts/codenet_select.py validate     # CPU job: canonical and 5 negatives in sandbox
    python scripts/codenet_select.py finalize     # login node: writes codenet_selected.yaml

Criteria and order (decisions of the user of 13 October 2026; ``bench.data.codenet``):
0. all the problems of ``problem_list.csv``;
1. an I/O case is present and the problem is not in ``no_solutions.txt``;
2. not excluded (MCGMark oracle, ``codenet_excluded.yaml``);
3. description in English (no Japanese character after the conversion);
4. no image in the description;
5. compatible versions: at least 6 verified accepted submissions, of distinct users and not near
   duplicates, in each of the 4 languages;
6. validation in the sandbox: after the deduplication by code fingerprint, the canonical solution
   and the 5 negatives pass the only I/O case in all 4 languages (24 executions);
7. at most one problem per cluster of ``identical_problem_clusters``;
8. the first 250 by ``derive_seed(global_seed, "codenet-select", pid)``.

The counts after each criterion go into ``codenet_selected.yaml`` (and into the manifest of the
``prepare_data`` stage of L2). With fewer than 250 eligible problems ``finalize`` stops with exit
code 1 and writes nothing: the user decides which criterion to relax.

Attributes:
    N_PROBLEMS: Number of problems to select.
    HEADER: Comment written at the top of ``codenet_selected.yaml``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

from bench.config.builder import load_experiment, repo_root
from bench.data.codenet import (
    N_PER_LANGUAGE,
    Candidate,
    CodeNetFiles,
    Submission,
    dedup_codes,
    final_selection,
    find_candidates,
    problem_clusters,
)
from bench.data.codenet_exclusions import check_not_excluded, load_excluded
from bench.domain.enums import ExecStatus, Language, Level
from bench.domain.models import Problem

N_PROBLEMS = 250
HEADER = """\
# Problemi CodeNet del Livello 2 (Milestone 9; cluster_info §8.6, TODO 1 e 11). Generato da
# scripts/codenet_select.py finalize e versionato: non va modificato a mano.
# Per ogni problema e linguaggio: la soluzione canonica e i 5 negativi umani (accettate
# di utenti distinti). "funnel": problemi rimasti dopo ogni criterio, nell'ordine di applicazione.
"""


def _setup() -> tuple[Any, CodeNetFiles, Path]:
    """Loads the configuration and creates the work folder of CodeNet.

    Returns:
        The configuration, the CodeNet files and the work folder.
    """
    cfg = load_experiment(["paths=cluster", "stage=prepare_data"])
    spec = cfg.datasets["codenet"]
    work = spec.dirs["work"]
    work.mkdir(parents=True, exist_ok=True)
    return cfg, CodeNetFiles.from_spec(spec), work


def _load_candidates(work: Path) -> tuple[list[Candidate], dict[str, Any]]:
    """Reads ``candidates.json`` from the work folder.

    Args:
        work: Work folder.

    Returns:
        The candidates and the whole content of the file.
    """
    data = json.loads((work / "candidates.json").read_text(encoding="utf-8"))
    return [Candidate.from_dict(c) for c in data["candidates"]], data


def cmd_candidates() -> int:
    """Applies the criteria on metadata and text; writes the candidates and the files to extract.

    Returns:
        Always 0.
    """
    cfg, files, work = _setup()
    excluded = load_excluded(cfg.datasets["codenet"].file("excluded"))
    candidates, funnel, stats = find_candidates(files, cfg.global_seed, excluded)
    payload = {
        "funnel": funnel.as_list(),
        "stats": stats,
        "candidates": [c.as_dict() for c in candidates],
    }
    (work / "candidates.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    paths = sorted(
        f"Project_CodeNet/data/{s.relpath(c.pid)}"
        for c in candidates
        for subs in c.submissions.values()
        for s in subs
    )
    (work / "extract_list.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    for step in funnel.as_list():
        sys.stdout.write(f"{step['remaining']:>6}  {step['criterion']}\n")
    sys.stdout.write(f"stats: {json.dumps(stats)}\n")
    sys.stdout.write(
        f"wrote {work / 'candidates.json'} and {work / 'extract_list.txt'} "
        f"({len(paths)} files)\n"
    )
    return 0


def _codes(root: Path, pid: str, subs: list[Submission]) -> dict[str, str | None]:
    """Reads the code of the submissions of a problem.

    Args:
        root: Folder of the extracted CodeNet data.
        pid: Problem identifier.
        subs: Submissions.

    Returns:
        The code of each submission, or ``None`` if its file is missing.
    """
    out: dict[str, str | None] = {}
    for sub in subs:
        path = root / sub.relpath(pid)
        out[sub.submission_id] = (
            path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None
        )
    return out


def _validate_one(
    executors: dict[Language, Any], data_root: Path, cand: Candidate, lang: Language
) -> dict[str, Any]:
    """Validates a candidate in one language in the sandbox.

    After the deduplication by code, at least 6 submissions must remain, and all must pass the
    I/O case.

    Args:
        executors: CodeNet executor of each language.
        data_root: Folder of the extracted CodeNet data.
        cand: Candidate problem.
        lang: Language.

    Returns:
        The validation record: chosen and dropped submissions, statuses, ``ok`` and, on failure,
        the reason.
    """
    from bench.execution.executors import SampleToRun

    subs = cand.submissions[lang]
    codes = _codes(data_root, cand.pid, subs)
    chosen, dropped = dedup_codes(subs, codes)
    record: dict[str, Any] = {
        "pid": cand.pid,
        "language": str(lang),
        "chosen": [s.submission_id for s in chosen],
        "dropped": dropped,
        "statuses": [],
    }
    if len(chosen) < N_PER_LANGUAGE:
        record["ok"] = False
        record["reason"] = "fewer than 6 distinct submissions after code deduplication"
        return record
    problem = Problem(
        problem_key=f"codenet/{cand.pid}",
        dataset="codenet",
        level=Level.L2,
        language=lang,
        split=None,
        prompt_text="",
        entry_point=None,
        canonical_solution=None,
        test_ref=cand.pid,
        contamination_risk=False,
        loc_to_generate=None,
    )
    samples = [
        SampleToRun(s.submission_id, problem.problem_key, i, str(codes[s.submission_id]))
        for i, s in enumerate(chosen)
    ]
    results = executors[lang].run_problem(problem, samples)
    record["statuses"] = [str(r.status) for r in results]
    record["stderr"] = [r.stderr_tail for r in results if r.status is not ExecStatus.PASSED][:2]
    record["ok"] = all(r.status is ExecStatus.PASSED for r in results)
    if not record["ok"]:
        record["reason"] = "not all submissions pass the input/output case"
    return record


def cmd_validate() -> int:
    """Validates the candidates in the sandbox, in parallel, appending to ``validation.jsonl``.

    The pairs already in the file are skipped, so the step can be resumed.

    Returns:
        Always 0.
    """
    from bench.execution import sandbox as sandbox_mod
    from bench.execution.executors import CodeNetExecutor
    from bench.pipeline.stages.execute import job_cpus

    cfg, _, work = _setup()
    candidates, _ = _load_candidates(work)
    out = work / "validation.jsonl"
    done: set[tuple[str, str]] = set()
    if out.is_file():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add((rec["pid"], rec["language"]))
    sandbox = sandbox_mod.make_sandbox(cfg.execution)
    root = sandbox.workdir_root(cfg.paths.tmp / "execute")
    root.mkdir(parents=True, exist_ok=True)
    executors = {lang: CodeNetExecutor(cfg, sandbox, lang, root) for lang in Language}
    data_root = cfg.datasets["codenet"].dirs["data"]
    tasks = [(c, lang) for c in candidates for lang in Language if (c.pid, str(lang)) not in done]
    workers = job_cpus(cfg)
    sys.stdout.write(
        f"{len(tasks)} (problem, language) to validate, {len(done)} already done, "
        f"{workers} workers\n"
    )
    with out.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(_validate_one, executors, data_root, c, lang) for c, lang in tasks]
        for i, future in enumerate(as_completed(futures), start=1):
            handle.write(json.dumps(future.result()) + "\n")
            handle.flush()
            if i % 200 == 0:
                sys.stdout.write(f"  {i}/{len(tasks)}\n")
                sys.stdout.flush()
    sys.stdout.write(f"wrote {out}\n")
    return 0


def _read_validation(work: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Reads the validation records, by problem and language.

    Args:
        work: Work folder.

    Returns:
        The last record of each (problem, language) pair.

    Raises:
        SystemExit: If ``validation.jsonl`` is missing.
    """
    records: dict[tuple[str, str], dict[str, Any]] = {}
    path = work / "validation.jsonl"
    if not path.is_file():
        raise SystemExit(f"{path} not found: run 'validate' first")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            records[(rec["pid"], rec["language"])] = rec
    return records


def _failure_summary(candidates: list[Candidate], records: dict[tuple[str, str], Any]) -> str:
    """Summarizes the failures of the validation.

    Args:
        candidates: Candidate problems.
        records: Validation records by problem and language.

    Returns:
        One line per failure reason and per non-passing status, with its count.
    """
    reasons: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    for c in candidates:
        for lang in Language:
            rec = records.get((c.pid, str(lang)))
            if rec is None:
                reasons[f"{lang}: not validated"] += 1
            elif not rec["ok"]:
                reasons[f"{lang}: {rec.get('reason')}"] += 1
                statuses.update(f"{lang}:{s}" for s in rec["statuses"] if s != "PASSED")
    lines = [f"  {n:>5}  {r}" for r, n in sorted(reasons.items())]
    lines += [f"  {n:>5}  non-passing status {s}" for s, n in sorted(statuses.items())]
    return "\n".join(lines)


def cmd_finalize() -> int:
    """Selects the final problems and writes ``codenet_selected.yaml``.

    Returns:
        0 if the file is written, 1 if there are fewer than ``N_PROBLEMS`` eligible problems.
    """
    cfg, files, work = _setup()
    candidates, data = _load_candidates(work)
    records = _read_validation(work)
    valid = {
        c.pid
        for c in candidates
        if all(records.get((c.pid, str(lang)), {}).get("ok") for lang in Language)
    }
    selected, steps = final_selection(candidates, valid, problem_clusters(files), N_PROBLEMS)
    funnel = data["funnel"] + [{"criterion": name, "remaining": n} for name, n in steps]
    for step in funnel:
        sys.stdout.write(f"{step['remaining']:>6}  {step['criterion']}\n")
    sys.stdout.write("failures in the sandbox validation (problem-language pairs):\n")
    sys.stdout.write(_failure_summary(candidates, records) + "\n")
    if len(selected) < N_PROBLEMS:
        sys.stdout.write(
            f"STOP: only {len(selected)} eligible problems (< {N_PROBLEMS}); nothing written. "
            "Choose which criterion to relax.\n"
        )
        return 1
    excluded = load_excluded(cfg.datasets["codenet"].file("excluded"))
    check_not_excluded([f"codenet/{c.pid}" for c in selected], excluded)
    problems = []
    for c in selected:
        entry: dict[str, Any] = {
            "problem_key": f"codenet/{c.pid}",
            "rank": c.rank,
            "source": c.source,
            "submissions": {},
        }
        for lang in Language:
            by_id = {s.submission_id: s for s in c.submissions[lang]}
            chosen = [by_id[sid] for sid in records[(c.pid, str(lang))]["chosen"]]
            entry["submissions"][str(lang)] = {
                "canonical": chosen[0].as_dict(),
                "negatives": [s.as_dict() for s in chosen[1:]],
            }
        problems.append(entry)
    body = {
        "seed_labels": {"problems": "codenet-select", "submissions": "codenet-sub"},
        "funnel": funnel,
        "problems": problems,
    }
    out = cfg.datasets["codenet"].file("selected")
    text = yaml.safe_dump(body, sort_keys=False, allow_unicode=True, width=100)
    out.write_text(HEADER + text, encoding="utf-8")
    sys.stdout.write(f"wrote {out.relative_to(repo_root())}: {len(problems)} problems\n")
    return 0


def main() -> int:
    """Runs the chosen step.

    Returns:
        The exit code of the step.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["candidates", "validate", "finalize"])
    args = parser.parse_args()
    return {"candidates": cmd_candidates, "validate": cmd_validate, "finalize": cmd_finalize}[
        args.step
    ]()


if __name__ == "__main__":
    sys.exit(main())
