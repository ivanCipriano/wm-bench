"""Shim of ACW (SPEC §9.2; audit ``docs/audit/acw.md``). Compatible with Python 3.9.

It runs in the ``acw`` environment (CPU only) with ``PYTHONPATH`` = ``shims/`` +
``build/patched/acw/source`` (patch 0000). It uses ``refactor.WatermarkInjector`` as it is: seed =
key of the framework, ``num_transforms`` from the hyperparameters, ``random_rules=True`` as in the
CLI. Rules 1-35 are Sourcery rules (one ``sourcery review --fix`` call per folder), rules 36-45 are
the code's own rules (libcst, autopep8, tabs).

Sourcery works on folders and every call costs seconds: the shim processes the items **in batches**
(``batch_size``), one file per item in a work folder. The applications of a batch (one per selected
rule, plus the joint one) each work on their own copy of the folder and are independent: they run
**in parallel** on ``RULE_WORKERS`` threads (every Sourcery call is a separate process, with a
configuration file with a unique name). The result is the same as the sequential run; the canary
stays sequential, after the batch.

- **embed** (one item per baseline sample): joint application of the selected rules
  (``apply_specific_rules`` in the order of the injector); ``OK`` if the code changes, ``FAILED`` if
  it stays the same. ``extra`` has the rules that change the original code when applied alone
  (eligible sites, ``n_applicable``) and the Sourcery calls.
- **detect**: for every selected rule, **single** re-application to a copy and comparison by hash
  (identification per transformation of the paper, §III-B); score = fraction of the rules that leave
  the code unchanged. Native decision = joint re-application of the code (``run_single_folder``),
  diagnostic only (D2, a row of ``docs/deviations.md``). ``extra`` has the outcome of every rule.

At start: Sourcery login with ``SOURCERY_TOKEN`` (a secret of the worker, never written to a file by
the shim) and a check on a canary file: the code ignores the Sourcery errors, so without login or
network rules 1-35 would silently not apply. The canary is repeated **after every batch**: if the
token expires during the work the batch is not written and the worker stops (``FatalShimError``,
exit code 2); with a new token a new submission resumes from the items written.

**Time limit** (D42): on some very long codes Sourcery takes more than half an hour per call and a
batch would never finish. Every batch runs in a child process (its own process group, its own work
folder) with ``BATCH_TIMEOUT_S``; if it expires, the group (Sourcery included) is killed and the
batch is redone **sample by sample** with ``ITEM_TIMEOUT_S``. A sample that exceeds the limit even
alone is ``FAILED`` with error ``sourcery timeout`` (``extra.sourcery_timeout``).

Attributes:
    BATCH_SIZE: Items per batch.
    THREADS: Threads of the code's own rules (``batch`` of the code, default 5).
    RULE_WORKERS: Parallel applications inside a batch (CPU job with 16 cores,
        ``configs/cluster/slurm_cpu.yaml``). A constant because the worker receives a cleaned
        environment (``worker_client.PASSTHROUGH``).
    BATCH_TIMEOUT_S: Time limit of a batch in seconds (D42); a normal batch of 50 samples takes 1-2
        minutes.
    ITEM_TIMEOUT_S: Time limit of a single sample in seconds, after a batch timeout (D42).
    STALE_S: Age in seconds after which a work folder left by a killed worker is removed (the worker
        limit is 5 hours).
    TIMEOUT_ERROR: Error of a sample that exceeds ``ITEM_TIMEOUT_S``.
    SOURCERY_RULES: Numbers of the Sourcery rules (1-35).
    CANARIES: Canary files of the start check, by rule: typical cases of three Sourcery rules (11,
        an ``inline-...-variable`` rule, which changed code in the oracle too; 4
        ``list-comprehension``; 7 ``sum-comprehension``); one change is enough.
        ``remove-unnecessary-else`` (1) is not used: in the oracle it never found anything to do,
        not even on the direct path.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import io
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Callable, Dict, List, Sequence, Tuple

from bench_contracts import WorkerItem, WorkerRequest, WorkerResult
from bench_contracts.enums import DetectStatus, EmbedStatus

from bench_shims._common.base import FatalShimError, ShimBase
from bench_shims._common.runner import main

BATCH_SIZE = 50
THREADS = 5
RULE_WORKERS = 8
BATCH_TIMEOUT_S = 20 * 60
ITEM_TIMEOUT_S = 10 * 60
STALE_S = 6 * 3600
TIMEOUT_ERROR = "sourcery timeout"
SOURCERY_RULES = range(1, 36)
CANARIES = {
    11: "def canary(value):\n    result = value + 1\n    return result\n",
    4: (
        "def canary(items):\n    result = []\n    for item in items:\n"
        "        result.append(item * 2)\n    return result\n"
    ),
    7: (
        "def canary(items):\n    total = 0\n    for item in items:\n"
        "        total += item\n    return total\n"
    ),
}


def run_with_timeout(func: Callable[[], Any], timeout_s: float) -> Tuple[bool, Any]:
    """Runs ``func`` in a child process (fork) with its own process group.

    Args:
        func: Function to run in the child; its result must be picklable.
        timeout_s: Time limit in seconds.

    Returns:
        ``(True, result)``, or ``(False, None)`` if the time expires: then the whole group (also the
        Sourcery processes started by the shell) receives ``SIGKILL``.

    Raises:
        RuntimeError: If ``func`` raises in the child (with the traceback), or the child dies
            without an answer.
    """
    ctx = multiprocessing.get_context("fork")
    parent, child = ctx.Pipe(duplex=False)

    def target() -> None:
        """Runs ``func`` in the child and sends the outcome to the parent."""
        os.setpgrp()
        try:
            child.send((True, func()))
        except BaseException:  # the parent raises again with the traceback
            child.send((False, traceback.format_exc()))
        finally:
            child.close()
            os._exit(0)

    proc = ctx.Process(target=target)
    proc.start()
    child.close()
    try:
        if parent.poll(timeout_s):
            ok, value = parent.recv()
            proc.join()
            if not ok:
                raise RuntimeError(f"batch failed in child process:\n{value}")
            return True, value
        return False, None
    except EOFError:  # child died without an answer
        proc.join()
        raise RuntimeError(f"child process died (exit {proc.exitcode})") from None
    finally:
        if proc.is_alive():
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.join()
        parent.close()


def file_hash(path: str) -> str:
    """Returns the SHA-256 of the file, as ``ExperimentEvaluator.calculate_hash`` does."""
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class AcwShim(ShimBase):
    """Embedding and detection with the ACW implementation, in batches.

    Attributes:
        method: Name of the method in the registry.
        batch_size: Items per batch (``BATCH_SIZE``).
    """

    method = "acw"
    batch_size = BATCH_SIZE

    def setup(self, request: WorkerRequest) -> None:
        """Prepares work folder, injector with the rules of the key and Sourcery login.

        Raises:
            RuntimeError: If the Sourcery login fails.
            FatalShimError: If the selected rules use Sourcery and no canary file changes.
        """
        self.request = request
        hp = dict(request.hparams)
        run_dir = os.path.dirname(os.path.abspath(request.output_path))
        self.workdir = os.path.join(run_dir, "acw_work")
        os.makedirs(self.workdir, exist_ok=True)
        self._clean_stale()
        os.chdir(self.workdir)  # the code writes the .sourcery_temp_*.yaml files here
        # The code calls ``sourcery`` and ``autopep8`` from the shell: the executables are in the
        # interpreter folder of the ``acw`` environment, which the cleaned PATH does not contain.
        bin_dir = os.path.dirname(sys.executable)
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        with contextlib.redirect_stdout(io.StringIO()):
            import refactor

        self.refactor = refactor
        self.injector = refactor.WatermarkInjector(
            num_transforms=int(hp["num_transforms"]),
            seed=int(request.key),
            random_rules=bool(hp["random_rules"]),
            batch=THREADS,
        )
        self.rules: List[int] = list(self.injector.selected_rules)
        self.uses_sourcery = any(r in SOURCERY_RULES for r in self.rules)
        self._login()
        if self.uses_sourcery:
            self._canary()

    def _clean_stale(self) -> None:
        """Removes the work folders left by killed workers (older than ``STALE_S``)."""
        now = time.time()
        for name in os.listdir(self.workdir):
            path = os.path.join(self.workdir, name)
            if os.path.isdir(path) and now - os.path.getmtime(path) > STALE_S:
                shutil.rmtree(path, ignore_errors=True)

    def _guarded(
        self,
        items: List[WorkerItem],
        core: Callable[[List[WorkerItem]], Tuple[List[WorkerResult], int]],
        timeout_result: Callable[[WorkerItem, Dict[str, Any]], WorkerResult],
    ) -> Tuple[List[WorkerResult], int]:
        """Runs a batch with the time limit; if it expires, sample by sample (D42).

        Args:
            items: Worker items of the batch, each with the code to process.
            core: Function that processes items and returns results and Sourcery calls.
            timeout_result: Function that builds the result of a sample over the time limit.

        Returns:
            The results in item order and the Sourcery calls made.
        """
        ok, value = self._in_child(lambda: core(items), BATCH_TIMEOUT_S)
        if ok:
            return value
        outputs: List[WorkerResult] = []
        calls = 0
        for item in items:
            ok, value = self._in_child(lambda item=item: core([item]), ITEM_TIMEOUT_S)
            if ok:
                out, c = value
                calls += c
                for r in out:
                    r.extra["batch_timeout_fallback"] = True
                outputs += out
            else:
                extra = {
                    "n_rules": len(self.rules),
                    "rules": self.rules,
                    "sourcery_timeout": True,
                    "batch_timeout_fallback": True,
                    "timeout_s": ITEM_TIMEOUT_S,
                }
                outputs.append(timeout_result(item, extra))
        return outputs, calls

    def _in_child(self, func: Callable[[], Any], timeout_s: float) -> Tuple[bool, Any]:
        """Calls ``run_with_timeout`` with its own work folder, removed at the end."""
        base = tempfile.mkdtemp(prefix="attempt_", dir=self.workdir)
        workdir = self.workdir

        def run() -> Any:
            """Points the work folder to the folder of the attempt and runs ``func``."""
            self.workdir = base  # only in the child: the batch copies end up here
            return func()

        try:
            return run_with_timeout(run, timeout_s)
        finally:
            self.workdir = workdir
            shutil.rmtree(base, ignore_errors=True)

    @staticmethod
    def _add_calls(results: List[WorkerResult], calls: int, extra_calls: int) -> None:
        """Writes the Sourcery calls of the batch, canary included, in the ``extra``."""
        total = calls + extra_calls
        for r in results:
            if "sourcery_calls_batch" in r.extra:
                r.extra["sourcery_calls_batch"] = total
                r.extra["sourcery_calls_per_sample"] = total / len(results)

    def _login(self) -> None:
        """Logs in to Sourcery with ``SOURCERY_TOKEN``, if the variable is set.

        Raises:
            RuntimeError: If ``sourcery login`` fails.
        """
        token = os.environ.get("SOURCERY_TOKEN")
        if not token:
            return  # login already done in the user's environment: the canary checks it
        proc = subprocess.run(
            ["sourcery", "login", "--token", token], capture_output=True, text=True, check=False
        )
        if proc.returncode != 0:
            raise RuntimeError(f"sourcery login failed (exit {proc.returncode})")

    def _canary(self) -> None:
        """Checks that Sourcery changes at least one canary file and records which ones.

        Raises:
            FatalShimError: If no canary file changes (login, expired token or network).
        """
        folder = tempfile.mkdtemp(prefix="canary_", dir=self.workdir)
        try:
            for rule, code in CANARIES.items():
                with open(os.path.join(folder, f"canary_{rule}.py"), "w", encoding="utf-8") as h:
                    h.write(code)
            self._apply(folder, list(CANARIES))  # a single Sourcery call
            modified = []
            for rule, code in CANARIES.items():
                with open(os.path.join(folder, f"canary_{rule}.py"), encoding="utf-8") as h:
                    if h.read() != code:
                        modified.append(rule)
            if not modified:
                raise FatalShimError(
                    "Sourcery did not modify any canary file: check login, token (expired?) "
                    "and network"
                )
            self.canary_rules = modified
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def _check_sourcery(self) -> int:
        """Repeats the canary after a batch and returns the Sourcery calls made."""
        if not self.uses_sourcery:
            return 0
        self._canary()
        return 1

    def _apply(self, folder: str, rules: Sequence[int]) -> int:
        """Applies the rules with ``apply_specific_rules`` and returns the Sourcery calls."""
        with contextlib.redirect_stdout(io.StringIO()):  # libcst prints the diffs
            return self._apply_raw(folder, rules)

    def _apply_raw(self, folder: str, rules: Sequence[int]) -> int:
        """Does what ``_apply`` does without redirecting stdout.

        ``redirect_stdout`` changes ``sys.stdout`` for the whole process and does not nest across
        threads, so the caller does it once.
        """
        self.injector.apply_specific_rules(folder, list(rules))
        return 1 if any(r in SOURCERY_RULES for r in rules) else 0

    def _batch_dir(self, items: Sequence[WorkerItem]) -> Any:
        """Writes one file per item in a new batch folder and returns folder and file names."""
        folder = tempfile.mkdtemp(prefix="batch_", dir=self.workdir)
        names = [f"{i:05d}.py" for i in range(len(items))]
        for name, item in zip(names, items):
            with open(os.path.join(folder, name), "w", encoding="utf-8", newline="") as handle:
                handle.write(item.code or "")
        return folder, names

    def _copy(self, folder: str, tag: str) -> str:
        """Copies a folder to a new folder of the work folder, named after ``tag``."""
        target = tempfile.mkdtemp(prefix=f"{tag}_", dir=self.workdir)
        shutil.rmtree(target)
        shutil.copytree(folder, target)
        return target

    def _changed(self, a: str, b: str, names: Sequence[str]) -> List[bool]:
        """Returns, for every file name, whether the two folders hold different files."""
        return [file_hash(os.path.join(a, n)) != file_hash(os.path.join(b, n)) for n in names]

    def _per_rule(self, folder: str, names: Sequence[str], joint_tag: str) -> Any:
        """Re-applies every rule alone and all the rules jointly, in parallel.

        For every rule: which files change when it is re-applied alone; then the joint application
        on a copy ``joint_tag``, kept for the caller.

        Returns:
            The changed files by rule, the joint copy and the Sourcery calls.
        """
        copies = {rule: self._copy(folder, f"rule{rule}") for rule in self.rules}
        joint = self._copy(folder, joint_tag)
        jobs = [(copy, [rule]) for rule, copy in copies.items()] + [(joint, list(self.rules))]
        try:
            # libcst prints the diffs
            with (
                contextlib.redirect_stdout(io.StringIO()),
                concurrent.futures.ThreadPoolExecutor(max_workers=RULE_WORKERS) as pool,
            ):
                calls = sum(pool.map(lambda job: self._apply_raw(*job), jobs))
            changed = {rule: self._changed(folder, copy, names) for rule, copy in copies.items()}
        except BaseException:
            shutil.rmtree(joint, ignore_errors=True)
            raise
        finally:
            for copy in copies.values():
                shutil.rmtree(copy, ignore_errors=True)
        return changed, joint, calls

    def embed_batch(self, items: List[WorkerItem]) -> List[List[WorkerResult]]:
        """Marks a batch with the time limit, then repeats the canary."""
        def on_timeout(item: WorkerItem, extra: Dict[str, Any]) -> WorkerResult:
            """Returns the ``FAILED`` embedding of a sample over the time limit."""
            return self.result(item, EmbedStatus.FAILED, error=TIMEOUT_ERROR, extra=extra)

        results, calls = self._guarded(items, self._embed_core, on_timeout)
        self._add_calls(results, calls, self._check_sourcery())  # before the batch is written
        return [[r] for r in results]

    def _embed_core(self, items: List[WorkerItem]) -> Tuple[List[WorkerResult], int]:
        """Marks the items of a batch with the joint application of the rules.

        ``FAILED`` for empty code or code that no rule changes.

        Returns:
            The results in item order and the Sourcery calls made.
        """
        folder, names = self._batch_dir(items)
        try:
            changed, work, calls = self._per_rule(folder, names, "embed")
            modified = self._changed(folder, work, names)
            outputs: List[WorkerResult] = []
            for i, (item, name) in enumerate(zip(items, names)):
                applicable = [r for r in self.rules if changed[r][i]]
                extra = {
                    "n_rules": len(self.rules),
                    "rules": self.rules,
                    "applicable_rules": applicable,
                    "n_applicable": len(applicable),
                    "batch_size": len(items),
                    "sourcery_calls_batch": calls,
                    "sourcery_calls_per_sample": calls / len(items),
                }
                if not (item.code or "").strip():
                    result = self.result(item, EmbedStatus.FAILED, error="empty code", extra=extra)
                elif not modified[i]:
                    result = self.result(
                        item, EmbedStatus.FAILED, error="no transformation applied", extra=extra
                    )
                else:
                    with open(os.path.join(work, name), encoding="utf-8", newline="") as handle:
                        code = handle.read()
                    result = self.result(item, EmbedStatus.OK, code=code, extra=extra)
                outputs.append(result)
            shutil.rmtree(work, ignore_errors=True)
            return outputs, calls
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def detect_batch(self, items: List[WorkerItem]) -> List[WorkerResult]:
        """Detects a batch with the time limit, then repeats the canary."""
        def on_timeout(item: WorkerItem, extra: Dict[str, Any]) -> WorkerResult:
            """Returns the ``FAILED`` detection of a sample over the time limit."""
            return self.result(item, DetectStatus.FAILED, error=TIMEOUT_ERROR, extra=extra)

        results, calls = self._guarded(items, self._detect_core, on_timeout)
        self._add_calls(results, calls, self._check_sourcery())  # before the batch is written
        return results

    def _detect_core(self, items: List[WorkerItem]) -> Tuple[List[WorkerResult], int]:
        """Detects the items of a batch.

        The score is the fraction of the rules that leave the code unchanged.

        Returns:
            The results in item order and the Sourcery calls made.
        """
        folder, names = self._batch_dir(items)
        try:
            changed, joint, calls = self._per_rule(folder, names, "joint")
            joint_changed = self._changed(folder, joint, names)
            shutil.rmtree(joint, ignore_errors=True)
            results: List[WorkerResult] = []
            for i, item in enumerate(items):
                unchanged = {str(r): not changed[r][i] for r in self.rules}
                n_unchanged = sum(unchanged.values())
                extra = {
                    "rule_unchanged": unchanged,
                    "n_rules": len(self.rules),
                    "n_rules_changed": len(self.rules) - n_unchanged,
                    "joint_unchanged": not joint_changed[i],
                    "batch_size": len(items),
                    "sourcery_calls_batch": calls,
                    "sourcery_calls_per_sample": calls / len(items),
                }
                if not (item.code or "").strip():
                    results.append(
                        self.result(item, DetectStatus.FAILED, error="empty code", extra=extra)
                    )
                    continue
                results.append(
                    self.result(
                        item,
                        DetectStatus.OK,
                        score=n_unchanged / len(self.rules),
                        native_decision=not joint_changed[i],
                        extra=extra,
                    )
                )
            return results, calls
        finally:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main(AcwShim))
