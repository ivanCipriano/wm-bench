"""Client of the workers of the methods (SPEC §7.3, §8.3; ADR-008).

It launches ``<python of the environment> -m bench_shims.<method> --request
<run_dir>/request.json`` with ``PYTHONPATH`` = ``shims/`` + the patched copy of the method, a
clean environment and the logs in ``log_path``. When the time runs out (or if the process dies)
it relaunches it **once**: the resume of the runner avoids redoing the work already written.
Then it checks I1: the missing results become ``FAILED`` with ``error="missing_result"``.

Attributes:
    logger: Logger of the module.
    EXIT_SETUP: Exit code of a worker that failed its setup (not relaunched).
    EXIT_VERSION: Exit code of a worker with a wrong contract version (not relaunched).
    LOG_TAIL_LINES: Lines of the log shown in the errors.
    MISSING_RESULT: ``error`` of the results filled in for the missing ones.
    PASSTHROUGH: Variables of the caller's environment that pass to the worker (the others do
        not: no ``PYTHONPATH`` or variables of bench-core). ``SYSTEMROOT``, ``TEMP`` and
        ``TMP`` serve Windows (local tests only). ``SOURCERY_TOKEN`` only for ACW (SPEC §8.1),
        never on disk.
    FIXED_ENV: Variables always set for the worker: offline Hugging Face, fixed hash seed, and
        ``PYTHONIOENCODING=utf-8`` so that the logs are readable whatever the locale of the
        node.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench_contracts import WorkerItem, WorkerRequest, WorkerResult, iter_jsonl, write_jsonl
from bench_contracts.enums import DetectStatus, EmbedStatus

from bench.domain.errors import WorkerError

logger = logging.getLogger(__name__)

EXIT_SETUP = 2
EXIT_VERSION = 3
LOG_TAIL_LINES = 50
MISSING_RESULT = "missing_result"

PASSTHROUGH = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "LD_LIBRARY_PATH",
    "CUDA_VISIBLE_DEVICES",
    "SYSTEMROOT",
    "TEMP",
    "TMP",
)
FIXED_ENV = {
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONHASHSEED": "0",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONUNBUFFERED": "1",
    "PYTHONIOENCODING": "utf-8",
}


@dataclass(frozen=True)
class MethodSource:
    """Code of the method: folder to put in the ``PYTHONPATH`` and root of the patched copy.

    Attributes:
        pythonpath: Folder to put in the ``PYTHONPATH``.
        root: ``build/patched/<method>``; next to it are ``<method>.source_commit`` and
            ``<method>.patches.sha256``, read by the introspection of the worker.
    """

    pythonpath: Path
    root: Path


@dataclass
class WorkerRun:
    """Outcome of an invocation: results (one per expected result) and diagnostics.

    Attributes:
        results: Results, one per expected result.
        missing: Number of missing results filled as ``FAILED``.
        attempts: Number of launches (1 or 2).
        log_path: Log of the worker.
        extra: Further diagnostics.
    """

    results: list[WorkerResult]
    missing: int = 0
    attempts: int = 0
    log_path: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def expected_results(request: WorkerRequest, item: WorkerItem) -> int:
    """Returns the number of expected results of an item (SPEC §8.3).

    Args:
        request: Worker request.
        item: Item.

    Returns:
        ``n`` for an embed from a prompt, otherwise one.
    """
    if request.op == "embed" and item.prompt_messages is not None:
        return int(item.n)
    return 1


class WorkerClient:
    """Invocation of the workers (SPEC §8.3).

    Attributes:
        envs: Name of the environment → Python interpreter.
        shims_root: Folder ``shims/`` (it contains ``bench_shims``).
        timeout_s: Time limit of an attempt.
        extra_env: Variables to add to the environment of the worker.
        on_missing: Callback for the missing results.
        extra_pythonpath: Extra folders in the ``PYTHONPATH``.
    """

    def __init__(
        self,
        envs: Mapping[str, Path],
        shims_root: Path,
        timeout_s: float,
        env: Mapping[str, str] | None = None,
        on_missing: Callable[[str, int], None] | None = None,
        extra_pythonpath: Sequence[Path] = (),
    ) -> None:
        """Initializes the client.

        Args:
            envs: Name of the environment → Python interpreter.
            shims_root: Folder ``shims/`` (it contains ``bench_shims``).
            timeout_s: Time limit of an attempt.
            env: Variables to add (e.g. ``HF_HOME``); default: ``os.environ`` filtered.
            on_missing: Callback for the missing results (e.g. ``InvariantObserver``), called
                with the method and the number of missing results.
            extra_pythonpath: Extra folders in the ``PYTHONPATH`` (tests only:
                ``bench_contracts`` not installed).
        """
        self.envs = {k: Path(v) for k, v in envs.items()}
        self.shims_root = shims_root
        self.timeout_s = timeout_s
        self.extra_env = dict(env or {})
        self.on_missing = on_missing
        self.extra_pythonpath = [Path(p) for p in extra_pythonpath]

    def environment(
        self, source: MethodSource | None, secrets: Sequence[str] = ()
    ) -> dict[str, str]:
        """Builds the clean environment of the worker, with ``PYTHONPATH`` = shims + patched copy.

        Args:
            source: Code of the method, or ``None``.
            secrets: Names of secret variables, taken only from the user's environment
                (SPEC §8.1).

        Returns:
            The environment.
        """
        env = {k: os.environ[k] for k in PASSTHROUGH if k in os.environ}
        for key in ("HF_HOME", "HF_HUB_CACHE"):
            if key in os.environ:
                env[key] = os.environ[key]
        env.update(FIXED_ENV)
        env.update(self.extra_env)
        paths = [str(self.shims_root)]
        if source is not None:
            paths.append(str(source.pythonpath))
            env["WMB_METHOD_SOURCE"] = str(source.root)
        paths.extend(str(p) for p in self.extra_pythonpath)
        env["PYTHONPATH"] = os.pathsep.join(paths)
        for name in secrets:
            if name in os.environ:
                env[name] = os.environ[name]
        return env

    def _python(self, env_name: str) -> Path:
        """Returns the Python interpreter of an environment.

        Args:
            env_name: Name of the environment.

        Returns:
            The interpreter.

        Raises:
            WorkerError: If the environment is unknown.
        """
        if env_name not in self.envs:
            raise WorkerError(f"unknown environment '{env_name}'")
        return self.envs[env_name]

    def introspect(
        self, env_name: str, method: str, source: MethodSource | None = None, timeout_s: float = 600
    ) -> dict[str, Any]:
        """Returns the versions of the environment of the worker (``--introspect``).

        They go in the manifest.

        Args:
            env_name: Name of the environment.
            method: Name of the method.
            source: Code of the method, or ``None``.
            timeout_s: Time limit, in seconds.

        Returns:
            The JSON of the last line of the output.

        Raises:
            WorkerError: If the introspection fails.
        """
        proc = subprocess.run(
            [str(self._python(env_name)), "-m", f"bench_shims.{method}", "--introspect"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=self.environment(source),
            check=False,
        )
        if proc.returncode != 0:
            raise WorkerError(f"{method} --introspect failed: {proc.stderr.strip()[-2000:]}")
        return dict(json.loads(proc.stdout.strip().splitlines()[-1]))

    def run(
        self,
        env_name: str,
        method: str,
        request: WorkerRequest,
        items: Sequence[WorkerItem],
        source: MethodSource | None = None,
        secrets: Sequence[str] = (),
    ) -> WorkerRun:
        """Runs the worker on all the items and returns the checked results (I1).

        Args:
            env_name: Name of the environment.
            method: Name of the method.
            request: Worker request; the items and ``request.json`` are written next to
                ``items_path``.
            items: Items.
            source: Code of the method, or ``None``.
            secrets: Names of secret variables to pass.

        Returns:
            The results, the number of missing ones, the attempts and the log.

        Raises:
            WorkerError: If the worker fails its setup or version check, or fails twice.
        """
        items_path = Path(request.items_path)
        items_path.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(items_path, [it.to_dict() for it in items])
        request_path = items_path.parent / "request.json"
        request_path.write_text(
            json.dumps(request.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
        )
        cmd = [
            str(self._python(env_name)),
            "-m",
            f"bench_shims.{method}",
            "--request",
            str(request_path),
        ]
        env = self.environment(source, secrets)
        log_path = Path(request.log_path)
        attempts = 0
        for attempt in (1, 2):
            attempts = attempt
            code = self._launch(cmd, env, log_path, items_path.parent)
            if code == 0:
                break
            if code in (EXIT_SETUP, EXIT_VERSION):
                raise WorkerError(
                    f"{method} worker failed with exit code {code}:\n{self._tail(log_path)}"
                )
            if attempt == 1:
                logger.warning(
                    "%s worker attempt 1 ended with %s: relaunching once (resume)", method, code
                )
            else:
                raise WorkerError(
                    f"{method} worker failed twice (last exit {code}):\n{self._tail(log_path)}"
                )
        run = self.collect(request, items)
        run.attempts, run.log_path = attempts, log_path
        if run.missing and self.on_missing is not None:
            self.on_missing(method, run.missing)
        return run

    def _launch(self, cmd: list[str], env: dict[str, str], log_path: Path, cwd: Path) -> int | str:
        """Runs one attempt of the worker, appending its output to the log.

        On POSIX the worker runs in a new session, so that the whole group can be killed.

        Args:
            cmd: Command.
            env: Environment.
            log_path: Log file.
            cwd: Work folder.

        Returns:
            The exit code, or ``"timeout"``.
        """
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            log.flush()
            kwargs: dict[str, Any] = {}
            if os.name == "posix":
                kwargs["start_new_session"] = True
            proc = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                cwd=cwd,
                **kwargs,
            )
            try:
                return proc.wait(timeout=self.timeout_s)
            except subprocess.TimeoutExpired:
                self._kill(proc)
                log.write(f"\n===== timeout after {self.timeout_s:.0f}s: worker killed\n")
                return "timeout"

    @staticmethod
    def _kill(proc: subprocess.Popen[Any]) -> None:
        """Kills a worker: its process group on POSIX, the process on Windows (local tests only).

        Args:
            proc: Worker process.
        """
        if sys.platform != "win32":
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
        proc.wait()

    @staticmethod
    def _tail(log_path: Path) -> str:
        """Returns the last ``LOG_TAIL_LINES`` lines of a log, or ``"(no log)"``.

        Args:
            log_path: Log file.

        Returns:
            The tail.
        """
        if not log_path.is_file():
            return "(no log)"
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-LOG_TAIL_LINES:])

    def collect(self, request: WorkerRequest, items: Sequence[WorkerItem]) -> WorkerRun:
        """Reads the results in the order of the items, with the missing ones ``FAILED`` (I1).

        With repeated rows, the last one wins.

        Args:
            request: Worker request.
            items: Items.

        Returns:
            The results, in the order of the items and of ``sample_index``, and the number of
            missing ones.
        """
        by_item: dict[str, dict[Any, WorkerResult]] = {}
        output = Path(request.output_path)
        if output.is_file():
            for row in iter_jsonl(output):
                result = WorkerResult.from_dict(row)
                by_item.setdefault(result.item_id, {})[result.sample_index] = result
        status = DetectStatus.FAILED if request.op == "detect" else EmbedStatus.FAILED
        results: list[WorkerResult] = []
        missing = 0
        for item in items:
            expected = expected_results(request, item)
            got = by_item.get(item.item_id, {})
            per_prompt = request.op == "embed" and item.prompt_messages is not None
            keys: list[Any] = list(range(expected)) if per_prompt else [None]
            for key in keys:
                if key in got:
                    results.append(got[key])
                else:
                    missing += 1
                    results.append(
                        WorkerResult(
                            item_id=item.item_id,
                            sample_index=key,
                            status=status,
                            raw_output=None,
                            code=None,
                            score=None,
                            native_decision=None,
                            decoded_message=None,
                            error=MISSING_RESULT,
                        )
                    )
        if missing:
            logger.warning("%d missing worker result(s) filled as FAILED (I1)", missing)
        return WorkerRun(results=results, missing=missing)
