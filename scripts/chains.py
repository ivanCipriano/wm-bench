"""Main script of the work chains (milestones M13, M14, SWEET; ``bench.chains``).

Usage (with bench-core, login node; everyone submits only their own steps):
    python scripts/chains.py status                      # state of all the chains (no submission)
    python scripts/chains.py run --owner ivan [--dry-run] [--with-acw]
    python scripts/chains.py loop --owner ivan [--with-acw]   # in tmux: one round every 30 minutes
    python scripts/chains.py reset --owner ivan --only acw/L3/ --reason "..."   # after 3 failures

``run`` does one round: it updates the state of the jobs, cancels the impossible waits
(``DependencyNeverSatisfied``) and submits the ready steps up to the free slots (10 minus the jobs
in the queue), with ``afterok`` on the steps still running. It can be resumed: a finished step (all
outputs present) is not submitted again, an interrupted one is submitted again and the stages resume
from the complete cells. ``loop`` repeats ``run`` every ``--every`` seconds, writes one line per
changed step in ``$WMB/logs/chains/loop_<owner>.log`` and stops by itself when the steps of the
owner are all finished (or stuck: ``HELD`` without ``--with-acw``, ``FAILED`` after 3 attempts,
``DEP_FAILED`` if they depend on a ``FAILED`` step: to be looked at). Every round writes a ``tick
start`` line at the start and the counts at the end: a round without the second line was
interrupted. The SLURM commands have a time limit (``bench.chains.QUERY_TIMEOUT_S``): if it expires,
the round ends with an ``ERROR`` line and the loop tries again at the next round; if ``bench
submit`` does not answer (``SUBMIT_TIMEOUT_S``) the loop stops, because a job may have started
without being registered (look at ``squeue`` before submitting again). With ACW steps chosen,
``run`` and ``loop`` warn if the Sourcery token file is older than 12 days
(``bench.chains.sourcery_token_warning``).

With ``--smoke`` it works in the separate folder ``$WMB/smoke/`` (artifacts, states, one job per
step) prepared by ``scripts/smoke_seed.py``: the store of the jobs has ``WMB_WRITE_ROOT`` and stops
with an error if it tries to write outside. In the smoke test the SWEET steps before the freeze do
not run: the fake freeze is in the folder of the smoke test. ``reset`` clears the attempts of the
chosen steps (``--only``, required) after the cause of the failures has been removed (for example a
renewed Sourcery token): the history stays in the state, with the reason. Broken nodes: ``export
WMB_EXCLUDE_NODES=gnode13,gnode14`` before the command.

Attributes:
    SMOKE_SKIP: Prefixes of the steps that do not run in the smoke test: those before the SWEET
        freeze (the fake freeze is already in the folder of the smoke test), and the adversarial
        classifiers (and metrics) of milestone M12, whose 5 folds by problem are impossible with the
        2 test problems per language of the smoke test (the code is the one already run on real data
        for the other four methods in M12; the perplexity does run).
    TERMINAL: Step states after which ``loop`` has nothing left to wait for.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from bench.chains import (
    OWNERS,
    Chains,
    RealSlurm,
    Report,
    Step,
    SubmitTimeout,
    all_steps,
    artifact_done,
    sourcery_token_warning,
)
from bench.config.builder import load_experiment
from bench.store.artifact_store import WRITE_ROOT_ENV

SMOKE_SKIP = (
    "sweet/d31/",
    "sweet/freeze",
    "sweet/M12/logreg",
    "sweet/M12/unixcoder",
    "sweet/M12/metrics",
)
TERMINAL = {"DONE", "HELD", "FAILED", "DEP_FAILED"}


def token_warning(steps: list[Step], args: argparse.Namespace) -> str | None:
    """Returns the warning on the age of the Sourcery token if an ACW step is chosen.

    Args:
        steps: All the steps of the chains.
        args: Command-line arguments (``owner`` and ``only`` choose the steps).

    Returns:
        The warning, or ``None`` without ACW steps or with a recent token.
    """
    owners = OWNERS if args.owner == "all" else (args.owner,)
    chosen = [s for s in steps if s.owner in owners
              and (not args.only or s.key.startswith(tuple(args.only)))]  # fmt: skip
    if not any(s.key.startswith("acw/") for s in chosen):
        return None
    return sourcery_token_warning()


def setup(smoke: bool) -> tuple[list[Step], list[str], Path, list[str]]:
    """Returns steps, base overrides, state folder and the extra overrides of the submissions.

    Args:
        smoke: Whether to work in ``$WMB/smoke/`` with one job per step.
    """
    wmb = str(load_experiment(["paths=cluster", "stage=selftest"]).paths.wmb)
    base = ["paths=cluster"]
    extra: list[str] = []
    state_dir = Path(wmb) / "logs" / "chains"
    steps = all_steps(wmb)
    if smoke:
        root = Path(wmb) / "smoke"
        extra = [f"paths.artifacts={root}/artifacts", f"paths.tmp={root}/tmp"]
        base += extra
        state_dir = root / "chains"
        os.environ[WRITE_ROOT_ENV] = str(root)
        steps = [dataclasses.replace(s, jobs=1) for s in steps]
    return steps, base, state_dir, extra


def make(args: argparse.Namespace) -> Chains:
    """Builds the chains with the real SLURM and the completion check on the artifacts.

    Args:
        args: Command-line arguments (``smoke`` and ``with_acw`` are used).
    """
    steps, base, state_dir, extra = setup(args.smoke)
    real_done = artifact_done(base)

    def skip(step: Step) -> bool:
        """Tells whether a step is skipped in the smoke test."""
        # also the ``once`` steps (tune with force): the fake freeze is already there
        return bool(args.smoke and step.key.startswith(SMOKE_SKIP))

    return Chains(steps, real_done, RealSlurm(), state_dir, extra, with_acw=args.with_acw,
                  skip=skip)  # fmt: skip


def print_reports(reports: list[Report], verbose: bool = True) -> None:
    """Prints one line per chain with the counts by state, and the steps not done.

    Args:
        reports: State and detail of every step, as ``Chains`` returns them.
        verbose: Whether to print the steps not done under every chain.
    """
    by_chain: dict[str, list[Report]] = defaultdict(list)
    for r in reports:
        by_chain[r.key.rsplit("/", 1)[0]].append(r)
    for chain, items in by_chain.items():
        counts = Counter(r.status for r in items)
        summary = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        sys.stdout.write(f"{chain:<34} {items[0].owner:<7} {summary}\n")
        if verbose:
            for r in items:
                if r.status != "DONE":
                    name = r.key.rsplit("/", 1)[1]
                    sys.stdout.write(f"    {name:<20} {r.status:<9} {r.detail}\n")


@contextlib.contextmanager
def lock(state_dir: Path, owner: str):  # type: ignore[no-untyped-def]
    """Allows one round at a time per owner (a lock older than 3 hours has expired).

    Args:
        state_dir: Folder of the states, where the lock file is created.
        owner: Person whose steps the round submits (``ivan``, ``simone`` or ``all``).

    Raises:
        SystemExit: If another round of the owner is in progress.
    """
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / f"lock_{owner}"
    if path.exists() and time.time() - path.stat().st_mtime > 3 * 3600:
        path.unlink()
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"another run for {owner} is in progress ({path})") from None
    try:
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)


def failed_logs(chains: Chains, reports: list[Report], lines: int = 15) -> None:
    """Prints the last lines of the logs (submitit) of the jobs of the failed steps.

    Args:
        chains: Chains whose state is read.
        reports: State and detail of every step, as ``Chains`` returns them.
        lines: Lines printed per log.
    """
    states = {}
    states.update(chains._all_state())
    base = load_experiment([*setup(chains.state_dir.parent.name == "smoke")[1],
                            "stage=selftest"]).paths.artifacts  # fmt: skip
    for r in reports:
        if r.status != "FAILED":
            continue
        st = states.get(r.key)
        jobs = [j for h in (st.history if st else []) for j in h.get("submitted", [])][-2:]
        stage = chains.by_key[r.key].stage
        for job in jobs:
            for log in sorted((Path(base) / "_slurm" / stage / job).glob("*_log.err")):
                tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:]
                sys.stdout.write(f"\n----- {r.key} job {job}: {log}\n")
                sys.stdout.write("\n".join(tail) + "\n")


def run_once(args: argparse.Namespace) -> list[Report]:
    """Runs one round for the chosen owners, each with its lock, and returns the reports.

    Args:
        args: Command-line arguments.
    """
    chains = make(args)
    owners = OWNERS if args.owner == "all" else (args.owner,)
    reports: list[Report] = []
    for owner in owners:  # "all": one account for all the chains (smoke test)
        with lock(chains.state_dir, owner):
            reports += chains.run(owner, dry_run=args.dry_run, only=args.only)
    return reports


def loop(args: argparse.Namespace) -> int:
    """Repeats ``run`` every ``--every`` seconds until the steps of the owner are terminal.

    Args:
        args: Command-line arguments.

    Returns:
        0 if all steps are done or held, 1 with failed or blocked steps, 3 after a submission
        timeout.
    """
    _, _, state_dir, _ = setup(args.smoke)
    log = state_dir / f"loop_{args.owner}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    previous: dict[str, str] = {}
    steps = setup(args.smoke)[0]
    while True:
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        warning = token_warning(steps, args)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp} tick start\n")
            if warning:
                handle.write(f"{stamp} {warning}\n")
        if warning:
            sys.stdout.write(f"{stamp} {warning}\n")
        try:
            reports = run_once(args)
        except SubmitTimeout as exc:  # a job maybe submitted and not registered: stop
            message = f"{stamp} ERROR {exc}; loop stopped\n"
            with log.open("a", encoding="utf-8") as handle:
                handle.write(message)
            sys.stdout.write(message)
            return 3
        except (RuntimeError, OSError, SystemExit) as exc:  # a failed round does not stop the loop
            with log.open("a", encoding="utf-8") as handle:
                handle.write(f"{stamp} ERROR {exc}\n")
            time.sleep(args.every)
            continue
        changed = [r for r in reports if previous.get(r.key) != r.status]
        previous = {r.key: r.status for r in reports}
        counts = Counter(r.status for r in reports)
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp} {dict(sorted(counts.items()))}\n")
            for r in changed:
                handle.write(f"{stamp}   {r.key} {r.status} {r.detail}\n")
        sys.stdout.write(f"{stamp} {dict(sorted(counts.items()))} (log: {log})\n")
        if all(r.status in TERMINAL for r in reports):
            failed = [r.key for r in reports if r.status == "FAILED"]
            blocked = [r.key for r in reports if r.status == "DEP_FAILED"]
            held = [r.key for r in reports if r.status == "HELD"]
            message = (f"{stamp} all chains of {args.owner} ended; failed {failed}; "
                       f"blocked by a failed step {blocked}; held {held}\n")  # fmt: skip
            with log.open("a", encoding="utf-8") as handle:
                handle.write(message)
            sys.stdout.write(message)
            return 1 if failed or blocked else 0
        time.sleep(args.every)


def main() -> int:
    """Runs the chosen command and returns the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["status", "run", "loop", "reset"])
    parser.add_argument("--owner", choices=[*OWNERS, "all"])
    parser.add_argument("--logs", action="store_true", help="status: log tails of failed steps")
    parser.add_argument(
        "--only",
        action="append",
        default=[],
        help="run/loop: only steps whose name starts with this prefix (repeatable)",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--with-acw", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--every", type=int, default=1800)
    parser.add_argument("--brief", action="store_true", help="status: one line per chain")
    parser.add_argument("--reason", default="", help="reset: why the attempts are reset")
    args = parser.parse_args()
    if args.command == "status":
        chains = make(args)
        reports = chains.status()
        print_reports(reports, verbose=not args.brief)
        if args.logs:
            failed_logs(chains, reports)
        return 0
    if args.owner is None:
        parser.error(f"{args.command} needs --owner")
    if args.command == "reset":
        if not args.only or not args.reason or args.owner == "all":
            parser.error("reset needs --owner <name>, at least one --only prefix and --reason")
        chains = make(args)
        with lock(chains.state_dir, args.owner):
            reset = chains.reset(args.owner, args.only, args.reason)
        sys.stdout.write("reset: " + (", ".join(reset) or "no step matched") + "\n")
        return 0
    if args.command == "run":
        warning = token_warning(setup(args.smoke)[0], args)
        if warning:
            sys.stdout.write(warning + "\n")
        print_reports(run_once(args))
        return 0
    return loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
