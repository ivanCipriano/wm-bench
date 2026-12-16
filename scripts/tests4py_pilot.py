"""Pilot of Tests4Py (Level 4) with the measure of the feasibility criteria (cluster_info §8.7).

Usage (login node, the network is needed; see scripts/tests4py_pilot.sh, which prepares the env):
    python scripts/tests4py_pilot.py run      # resumable: redoes only the missing steps
    python scripts/tests4py_pilot.py report   # table and verdict of the three criteria

Decisions of the user (29 and 30 October 2026): 5 projects, **the smallest ones**, chosen by the
script and reported in the log; the work stops at the documented pilot. Procedure, with ``t4p``
(Tests4Py):

1. for each project of ``t4p info``, bug 1 is checked out (``t4p checkout -p P -i 1 -w DIR``) and
   its space (bytes) and Python lines of the source are measured; the 5 smallest by Python lines
   are chosen (ties broken by space);
2. for the 5: ``t4p build -w DIR`` (environment with the Python version of the project, through
   pyenv) and ``t4p test -w DIR -a`` (the whole suite) with a limit of 9 h, the limit of ``defq``;
3. for each step the duration, the outcome and the total space (``$HOME`` of Tests4Py, caches
   included) are recorded.

Criteria (set before the pilot, cluster_info §8.7): L4 is **not feasible** if preparing the 5
environments takes more than one working day (here: more than 8 h of total checkout and build
time), if the space goes over the quota (``--quota-gb``, from ``lfs quota`` or from the
administrator), or if the suite of a project does not fit the limits of the SLURM jobs (over 9 h,
or stopped at the limit).
State in ``$WMB/tests4py/pilot.json``; command logs in ``$WMB/tests4py/logs/``.

Attributes:
    N_PROJECTS: Projects of the pilot.
    WORKDAY_S: One working day, in seconds.
    SLURM_LIMIT_S: Time limit of ``defq`` (cluster_info §4), in seconds.
    INFO_TIMEOUT_S: Timeout of ``t4p info``, in seconds.
    CHECKOUT_TIMEOUT_S: Timeout of a checkout, in seconds.
    BUILD_TIMEOUT_S: Timeout of a build, in seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

N_PROJECTS = 5
WORKDAY_S = 8 * 3600
SLURM_LIMIT_S = 9 * 3600
INFO_TIMEOUT_S, CHECKOUT_TIMEOUT_S, BUILD_TIMEOUT_S = 600, 3600, 3 * 3600


def root() -> Path:
    """Returns the Tests4Py folder under ``$WMB``."""
    return (
        Path(os.environ.get("WMB", "/mnt/beegfs/did_tesi_nlp_330/icipriano/wm_bench")) / "tests4py"
    )


def run_cmd(name: str, cmd: list[str], timeout: int) -> dict[str, Any]:
    """Runs a command, saves its output in ``logs/<name>.log`` and measures the duration.

    Args:
        name: Name of the log.
        cmd: Command and arguments.
        timeout: Timeout, in seconds.

    Returns:
        The command, the return code (``None`` on timeout), the seconds and the tail of the output.
    """
    logs = root() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        code, text = out.returncode, out.stdout + out.stderr
    except subprocess.TimeoutExpired as exc:
        partial = [
            x.decode(errors="replace") if isinstance(x, bytes) else (x or "")
            for x in (exc.stdout, exc.stderr)
        ]
        code, text = None, f"TIMEOUT after {timeout} s\n{partial[0]}{partial[1]}"
    elapsed = time.perf_counter() - start
    (logs / f"{name}.log").write_text(f"$ {' '.join(cmd)}\n{text}", encoding="utf-8")
    return {"cmd": cmd, "returncode": code, "seconds": round(elapsed, 1), "tail": text[-1500:]}


def du(path: Path) -> int:
    """Returns the size in bytes of the files under a folder, without symbolic links.

    Args:
        path: Folder.

    Returns:
        The bytes.
    """
    total = 0
    for dirpath, _, files in os.walk(path):
        for f in files:
            p = Path(dirpath, f)
            if not p.is_symlink():
                total += p.stat().st_size
    return total


def py_lines(path: Path) -> int:
    """Counts the non-empty Python lines under a folder, outside ``tests4py`` folders.

    Args:
        path: Folder.

    Returns:
        The lines.
    """
    lines = 0
    for p in path.rglob("*.py"):
        if "tests4py" not in p.parts:
            lines += sum(1 for line in p.read_text(errors="replace").splitlines() if line.strip())
    return lines


def projects() -> list[str]:
    """Returns the Tests4Py projects found by ``t4p info``.

    Returns:
        The known projects found in the output, or the list of the repository if the output of
        ``t4p info`` cannot be read.
    """
    info = run_cmd("info", ["t4p", "info"], INFO_TIMEOUT_S)
    names = sorted(
        set(
            re.findall(
                r"^\s*([a-z_]+)\b", info["tail"] if info["returncode"] == 0 else "", flags=re.M
            )
        )
    )
    known = [
        "ansible",
        "black",
        "calculator",
        "cookiecutter",
        "expression",
        "fastapi",
        "httpie",
        "keras",
        "luigi",
        "markup",
        "matplotlib",
        "middle",
        "pandas",
        "pysnooper",
        "sanic",
        "scrapy",
        "spacy",
        "thefuck",
        "tornado",
        "tqdm",
        "youtubedl",
    ]
    found = [n for n in names if n in known]
    return found or known


def load() -> dict[str, Any]:
    """Reads the state of the pilot, or an empty state."""
    path = root() / "pilot.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"projects": {}}


def save(state: dict[str, Any]) -> None:
    """Writes the state of the pilot.

    Args:
        state: State of the pilot.
    """
    path = root() / "pilot.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=1), encoding="utf-8")


def run() -> None:
    """Runs the missing steps: checkout and measure of each project, then build and tests."""
    state = load()
    work = root() / "work"
    for name in projects():
        entry = state["projects"].setdefault(name, {})
        if "checkout" in entry:
            continue
        entry["checkout"] = run_cmd(
            f"checkout_{name}",
            ["t4p", "checkout", "-p", name, "-i", "1", "-w", str(work)],
            CHECKOUT_TIMEOUT_S,
        )
        target = next((p for p in work.glob(f"{name}_1*") if p.is_dir()), None)
        if target is not None:
            entry["dir"], entry["bytes"], entry["py_lines"] = (
                str(target),
                du(target),
                py_lines(target),
            )
        save(state)
    measured = [
        (v["py_lines"], v["bytes"], k)
        for k, v in state["projects"].items()
        if v.get("checkout", {}).get("returncode") == 0 and "py_lines" in v
    ]
    state["selected"] = [k for _, _, k in sorted(measured)[:N_PROJECTS]]
    save(state)
    for name in state["selected"]:
        entry = state["projects"][name]
        if "build" not in entry:
            entry["build"] = run_cmd(
                f"build_{name}", ["t4p", "build", "-w", entry["dir"]], BUILD_TIMEOUT_S
            )
            save(state)
        if "test" not in entry and entry["build"]["returncode"] == 0:
            entry["test"] = run_cmd(
                f"test_{name}", ["t4p", "test", "-w", entry["dir"], "-a"], SLURM_LIMIT_S
            )
            save(state)
    state["home_bytes"] = du(Path(os.environ.get("HOME", "~")).expanduser())
    save(state)


def report(quota_gb: float | None) -> None:
    """Prints the table of the projects and the verdict of the three criteria.

    Args:
        quota_gb: Space quota in GB, or ``None`` if not known.
    """
    state = load()
    w = sys.stdout.write
    w("##### Tests4Py pilot (L4), criteria of cluster_info §8.7\n")
    w(f"{'project':<14} {'py lines':>9} {'MB':>8} {'checkout s':>10} {'build':>14} {'tests':>14}\n")
    for name, v in sorted(state["projects"].items(), key=lambda kv: kv[1].get("py_lines", 1e12)):
        mark = "*" if name in state.get("selected", []) else " "
        b, t = v.get("build", {}), v.get("test", {})
        w(
            f"{mark}{name:<13} {v.get('py_lines', '-'):>9} {v.get('bytes', 0) / 1e6:>8.1f} "
            f"{v.get('checkout', {}).get('seconds', '-'):>10} "
            f"{_res(b):>14} {_res(t):>14}\n"
        )
    selected = [state["projects"][n] for n in state.get("selected", [])]
    prep = sum(
        v.get("checkout", {}).get("seconds", 0) + v.get("build", {}).get("seconds", 0)
        for v in selected
    )
    space = state.get("home_bytes", 0) + sum(v.get("bytes", 0) for v in state["projects"].values())
    slow = [
        n
        for n in state.get("selected", [])
        if state["projects"][n].get("test", {}).get("returncode") is None
        or state["projects"][n].get("test", {}).get("seconds", 0) > SLURM_LIMIT_S
    ]
    failed_build = [
        n
        for n in state.get("selected", [])
        if state["projects"][n].get("build", {}).get("returncode") != 0
    ]
    c1 = prep > WORKDAY_S or bool(failed_build)
    c2 = quota_gb is not None and space / 1e9 > quota_gb
    c3 = bool(slow)
    w(f"\nselected (5 smallest by Python lines): {state.get('selected')}\n")
    w(
        f"1) preparation of the 5 environments: {prep / 3600:.1f} h (limit 8 h)"
        f"{'; builds failed: ' + str(failed_build) if failed_build else ''} -> "
        f"{'NOT FEASIBLE' if c1 else 'ok'}\n"
    )
    w(
        f"2) space: {space / 1e9:.1f} GB (quota {quota_gb} GB) -> "
        f"{'NOT FEASIBLE' if c2 else 'ok' if quota_gb is not None else 'quota not given'}\n"
    )
    w(f"3) test suites within 9 h: {'NOT FEASIBLE, ' + str(slow) if c3 else 'ok'}\n")
    w(f"\nverdict: L4 {'NOT FEASIBLE' if (c1 or c2 or c3) else 'feasible'}\n")


def _res(r: dict[str, Any]) -> str:
    """Formats the outcome of a step, such as ``rc 0 120s`` or ``TIMEOUT 32400s``.

    Args:
        r: Result of ``run_cmd``, or empty.

    Returns:
        The text, or ``-`` if the step did not run.
    """
    if not r:
        return "-"
    code = "TIMEOUT" if r.get("returncode") is None else f"rc {r['returncode']}"
    return f"{code} {r.get('seconds', 0):.0f}s"


def main() -> int:
    """Runs the requested mode.

    Returns:
        Always 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["run", "report"])
    parser.add_argument("--quota-gb", type=float, default=None)
    args = parser.parse_args()
    if args.mode == "run":
        run()
    else:
        report(args.quota_gb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
