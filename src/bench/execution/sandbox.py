"""Sandboxes to run generated code (SPEC §11.2, ADR-001).

- ``ApptainerSandbox``: ``apptainer exec`` on the image in **directory** format derived from
  the ``.sif`` (the cluster lacks ``squashfuse``: an ``exec`` on the ``.sif`` would convert it
  each time into a temporary sandbox, cluster_info §5), without network, without home, with a
  clean environment and only the work folder mounted for writing.
- ``LocalSandbox``: subprocess without container, **only for the tests** on the PC.

Both run the runner of the project (``containers/runner/wmb_runner.py``) on a ``job.json``
written in the work folder.

**Local disk of the node** (diagnosis of 4 October 2026, ADR-001): with the image or the work
folder on beegfs, ``apptainer exec`` hangs intermittently (even ``true``) and the start of
Python inside the container takes tens of seconds. For this reason, on the compute nodes, the
image is extracted from the ``.sif`` (after checking its hash) to the local disk of the node
(``$TMPDIR`` or ``/tmp``) once per node, and the work folders are there.

Attributes:
    logger: Logger of the module.
    RUNNER_IN_IMAGE: Path of the runner inside the image.
    WORK_MOUNT: Mount point of the work folder inside the container.
    KILL_AFTER_S: Seconds between the TERM and the KILL of ``timeout``.
    READY_MARKER: Marker file of a completely extracted image.
    EXTRACT_TIMEOUT_S: Time limit of the extraction of the image, in seconds.
"""

from __future__ import annotations

import getpass
import hashlib
import logging
import os
import shutil
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from bench.config.builder import repo_root
from bench.config.schema import ExecutionConfig
from bench.domain.errors import SandboxError

logger = logging.getLogger(__name__)

RUNNER_IN_IMAGE = "/opt/wmb/wmb_runner.py"
WORK_MOUNT = "/work"
KILL_AFTER_S = 5
READY_MARKER = ".wmb_ready"
EXTRACT_TIMEOUT_S = 1800


def node_local_root() -> Path:
    """Returns the local disk of the node: ``$WMB_NODE_TMP``, then ``$TMPDIR``, then ``/tmp``."""
    return Path(os.environ.get("WMB_NODE_TMP") or os.environ.get("TMPDIR") or "/tmp")


@dataclass(frozen=True)
class SandboxResult:
    """Outcome of an invocation of the sandbox (not of the code: that is in ``result.json``).

    Attributes:
        returncode: Exit code (124 or 137 for a timeout).
        stdout: Standard output.
        stderr: Standard error.
        duration_s: Duration, in seconds.
        timed_out: Whether the invocation ran out of time.
    """

    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool


class Sandbox(ABC):
    """Isolated execution of the runner."""

    @property
    @abstractmethod
    def image_hash(self) -> str:
        """SHA-256 of the image (``.sif``), recorded in each ``ExecutionRecord``."""

    @abstractmethod
    def runner_command(self, workdir: Path) -> list[str]:
        """Returns the command that runs the runner on the ``job.json`` of ``workdir``.

        Args:
            workdir: Work folder on the host.

        Returns:
            The command.
        """

    @abstractmethod
    def work_path(self, workdir: Path, name: str) -> str:
        """Returns the path of a file of ``workdir`` as the runner sees it.

        Args:
            workdir: Work folder on the host.
            name: Name of the file.

        Returns:
            The path.
        """

    def workdir_root(self, default: Path) -> Path:
        """Returns the folder of the work folders.

        Args:
            default: Folder to use if the sandbox has no preference.

        Returns:
            ``default``.
        """
        return default

    @abstractmethod
    def run(
        self, cmd: list[str], workdir: Path, timeout_s: float, mem_mb: int | None = None
    ) -> SandboxResult:
        """Runs ``cmd`` with ``workdir`` as the work folder.

        Args:
            cmd: Command (paths as the sandbox sees them).
            workdir: Folder of the host mounted for writing.
            timeout_s: Time limit of the whole invocation.
            mem_mb: Maximum virtual memory of the invocation (``None`` means no limit).

        Returns:
            The outcome of the invocation.
        """


def _run(
    cmd: list[str], cwd: Path | None, timeout_s: float, env: dict[str, str] | None
) -> SandboxResult:
    """Runs a command as a subprocess, with a safety timeout beyond ``timeout_s``.

    The stdin is never the one of the job (``srun`` forwards it). Exit code 124 is the one of
    ``timeout`` when the time runs out; 137 is a kill.

    Args:
        cmd: Command.
        cwd: Work folder, or ``None``.
        timeout_s: Time limit of the command.
        env: Environment, or ``None`` to inherit it.

    Returns:
        The outcome; a Python timeout gives code 124 and ``timed_out=True``.

    Raises:
        SandboxError: If the executable is not found.
    """
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            text=True,
            errors="replace",
            timeout=timeout_s + KILL_AFTER_S + 5,
            env=env,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SandboxError(f"cannot run {cmd[0]}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return SandboxResult(124, out, err, time.perf_counter() - start, True)
    timed_out = proc.returncode in (124, 137)
    return SandboxResult(
        proc.returncode, proc.stdout, proc.stderr, time.perf_counter() - start, timed_out
    )


def _sha256(path: Path) -> str:
    """Returns the hexadecimal SHA-256 of a file, read in blocks of 1 MiB.

    Args:
        path: File to hash.

    Returns:
        The hash.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ApptainerSandbox(Sandbox):
    """``apptainer exec`` on the image in directory format.

    Attributes:
        config: Execution configuration.
        apptainer: Executable.
    """

    def __init__(self, config: ExecutionConfig, apptainer: str = "apptainer") -> None:
        """Initializes the sandbox.

        Args:
            config: Execution configuration.
            apptainer: Executable (``apptainer`` in the PATH after ``module load``).
        """
        self.config = config
        self.apptainer = apptainer
        self._hash: str | None = None
        self._image: Path | None = None

    def check(self) -> None:
        """Checks Apptainer and the image; on the local disk it extracts the image if needed.

        Raises:
            SandboxError: If Apptainer is not in the PATH or the image is missing or incomplete,
                with what to do.
        """
        if shutil.which(self.apptainer) is None:
            raise SandboxError(
                f"{self.apptainer} not in PATH: run 'module load {self.config.apptainer_module}' "
                "(cluster_info §5)"
            )
        _ = self.image_hash
        image = self.local_image() if self.config.node_local else self.config.image_dir
        if not (image / "opt" / "wmb" / "wmb_runner.py").is_file():
            raise SandboxError(
                f"sandbox image directory {image} missing or incomplete: "
                "run scripts/build_sandbox.sh on the login node"
            )
        self._image = image

    @property
    def image_dir(self) -> Path:
        """Directory of the image used by ``exec`` (after ``check``)."""
        return self._image or self.config.image_dir

    @property
    def image_hash(self) -> str:
        """SHA-256 of the image, read from ``<image_sif>.sha256``.

        Raises:
            SandboxError: If the ``.sha256`` file is missing.
        """
        if self._hash is None:
            sha_file = Path(f"{self.config.image_sif}.sha256")
            if not sha_file.is_file():
                raise SandboxError(f"{sha_file} not found: run scripts/build_sandbox.sh")
            self._hash = sha_file.read_text(encoding="utf-8").split()[0]
        return self._hash

    def local_image(self) -> Path:
        """Returns the image extracted from the ``.sif`` to the local disk of the node.

        The extraction happens once per node and user. Several jobs on the same node coordinate
        with a lock (not on Windows, used only for tests); the extraction happens in a temporary
        folder renamed only when done, with a marker that contains the hash.

        Returns:
            The folder of the extracted image.

        Raises:
            SandboxError: If the ``.sif`` is missing, if its hash does not match, or if the
                extraction fails.
        """
        root = node_local_root()
        root.mkdir(parents=True, exist_ok=True)
        target = root / f"wmb_sandbox_{getpass.getuser()}_{self.image_hash[:16]}"
        marker = target / READY_MARKER
        if marker.is_file():
            return target
        with open(root / f"{target.name}.lock", "w") as lock:
            if sys.platform != "win32":
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX)
            if marker.is_file():
                return target
            sif = self.config.image_sif
            if not sif.is_file():
                raise SandboxError(f"{sif} not found: run scripts/build_sandbox.sh")
            if _sha256(sif) != self.image_hash:
                raise SandboxError(f"{sif} does not match {sif}.sha256: rebuild the image")
            partial = root / f"{target.name}.partial-{os.getpid()}"
            shutil.rmtree(partial, ignore_errors=True)
            shutil.rmtree(target, ignore_errors=True)
            logger.info("extracting the sandbox image to %s (once per node)", target)
            start = time.perf_counter()
            proc = subprocess.run(
                [self.apptainer, "build", "--sandbox", str(partial), str(sif)],
                capture_output=True,
                stdin=subprocess.DEVNULL,
                text=True,
                errors="replace",
                timeout=EXTRACT_TIMEOUT_S,
                check=False,
            )
            if proc.returncode != 0:
                shutil.rmtree(partial, ignore_errors=True)
                raise SandboxError(f"cannot extract {sif}: {(proc.stderr or proc.stdout)[-2000:]}")
            partial.rename(target)
            marker.write_text(self.image_hash + "\n", encoding="utf-8")
            logger.info("sandbox image extracted in %.0fs", time.perf_counter() - start)
        return target

    def workdir_root(self, default: Path) -> Path:
        """Returns ``default``, or a folder on the local disk of the node if ``node_local``."""
        if not self.config.node_local:
            return default
        return node_local_root() / f"wmb_work_{getpass.getuser()}"

    def runner_command(self, workdir: Path) -> list[str]:
        """Returns the command that runs the runner of the image on ``/work/job.json``."""
        return ["python3", RUNNER_IN_IMAGE, f"{WORK_MOUNT}/job.json"]

    def work_path(self, workdir: Path, name: str) -> str:
        """Returns the path of a file under ``/work``."""
        return f"{WORK_MOUNT}/{name}"

    def command(
        self, cmd: list[str], workdir: Path, timeout_s: float, mem_mb: int | None = None
    ) -> list[str]:
        """Builds the complete command line of ``apptainer exec`` (SPEC §11.2).

        With ``--containall`` Apptainer mounts neither the bind paths of ``apptainer.conf`` nor
        the file systems of the host (checked with ``--debug`` on the cluster): the container
        sees only the image and ``/work``.

        Args:
            cmd: Command inside the container.
            workdir: Work folder on the host.
            timeout_s: Time limit, applied with ``timeout``.
            mem_mb: Maximum virtual memory, applied with ``prlimit`` (``None`` means no limit).

        Returns:
            The command line.
        """
        full = [
            self.apptainer,
            "exec",
            "--containall",
            "--cleanenv",
            "--no-home",
            "--pwd",
            WORK_MOUNT,
            "--bind",
            f"{workdir}:{WORK_MOUNT}:rw",
        ]
        if self.config.network_none:
            full += ["--net", "--network", "none"]
        full += [str(self.image_dir), "timeout", f"--kill-after={KILL_AFTER_S}"]
        full.append(f"{timeout_s:g}")
        if mem_mb is not None:
            full += ["prlimit", f"--as={mem_mb * 1024 * 1024}", "--"]
        return full + cmd

    def run(
        self, cmd: list[str], workdir: Path, timeout_s: float, mem_mb: int | None = None
    ) -> SandboxResult:
        """Runs ``cmd`` in the container; see ``Sandbox.run``."""
        return _run(self.command(cmd, workdir, timeout_s, mem_mb), None, timeout_s, None)


class LocalSandbox(Sandbox):
    """Subprocess without isolation: **only for the tests** (no container on the PC).

    Attributes:
        runner: Path of the runner.
    """

    def __init__(self, runner: Path | None = None) -> None:
        """Initializes the sandbox.

        Args:
            runner: Path of the runner (default: ``containers/runner/wmb_runner.py``).
        """
        self.runner = runner or repo_root() / "containers" / "runner" / "wmb_runner.py"

    @property
    def image_hash(self) -> str:
        """Always ``"local"``."""
        return "local"

    def runner_command(self, workdir: Path) -> list[str]:
        """Returns the command that runs the runner with the current Python."""
        return [sys.executable, str(self.runner), str(workdir / "job.json")]

    def work_path(self, workdir: Path, name: str) -> str:
        """Returns the host path of a file of ``workdir``."""
        return str(workdir / name)

    def run(
        self, cmd: list[str], workdir: Path, timeout_s: float, mem_mb: int | None = None
    ) -> SandboxResult:
        """Runs ``cmd`` in ``workdir`` without ``PYTHONPATH``/``PYTHONHOME``; no memory limit."""
        env = {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
        return _run(cmd, workdir, timeout_s, env)


def make_sandbox(config: ExecutionConfig) -> Sandbox:
    """Builds the sandbox named by the configuration (``apptainer`` on the cluster).

    Args:
        config: Execution configuration.

    Returns:
        A ``LocalSandbox``, or an ``ApptainerSandbox`` already checked.
    """
    if config.sandbox == "local":
        return LocalSandbox()
    sandbox = ApptainerSandbox(config)
    sandbox.check()
    return sandbox
