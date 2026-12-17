"""Manifests of the artifacts and collection of the provenance (SPEC §7.11).

Next to every data file there is ``<file>.manifest.json``. A file without a manifest with
``status=complete`` is treated as missing (SPEC §15.2).

Attributes:
    logger: Logger of the module.
    MANIFEST_VERSION: Version of the manifest format.
    ManifestStatus: Possible values of ``Manifest.status``.
    _STATUS_MIN_FIELDS: Minimum number of fields of a line of ``git submodule status``
        (``"<sha> <path> [(describe)]"``).
    NON_CODE_PREFIXES: Versioned folders that are not code: changing them does not make the
        repository dirty (the milestone logs are written with ``tee`` while the jobs run).
    _PORCELAIN_PREFIX: Length of the ``"XY "`` prefix before the path in
        ``git status --porcelain``.
    GIT_READ_ONLY: Prefix of every git command of the provenance, which are all read-only.
        Otherwise ``git status`` (and the ``git status`` that ``git submodule status`` runs in
        the submodules) rewrites the index to refresh the stat information, taking
        ``.git/index.lock``. If the process is killed while it holds the lock (the 60 s timeout
        of ``ProvenanceCollector``, ``scancel``, the SLURM time limit) the lock stays and the next
        ``git commit`` fails. With ``--no-optional-locks`` (git >= 2.15, the same as
        ``GIT_OPTIONAL_LOCKS=0`` and inherited by child git processes) the index is never
        written.
    PARSER_PACKAGES: Packages on which the counts of lines and nodes depend (ADR-005); their
        versions are recorded explicitly.
"""

from __future__ import annotations

import importlib.metadata
import logging
import os
import platform
import socket
import subprocess
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from bench.store.hashing import sha256_bytes

logger = logging.getLogger(__name__)

MANIFEST_VERSION = "1"
ManifestStatus = Literal["running", "complete", "failed"]
_STATUS_MIN_FIELDS = 2
NON_CODE_PREFIXES = ("docs/milestone_logs/",)
_PORCELAIN_PREFIX = 3
GIT_READ_ONLY = ("git", "--no-optional-locks")


def dirty_paths(porcelain: str) -> list[str]:
    """Lists the modified files of a ``git status --porcelain`` output.

    Args:
        porcelain: Output of ``git status --porcelain``.

    Returns:
        The paths, sorted, without those under ``NON_CODE_PREFIXES``; for a rename, the new path.
    """
    paths = []
    for line in porcelain.splitlines():
        if len(line) <= _PORCELAIN_PREFIX:
            continue
        path = line[3:].split(" -> ")[-1].strip().strip('"')
        if not path.startswith(NON_CODE_PREFIXES):
            paths.append(path)
    return sorted(paths)


class Provenance(BaseModel):
    """Provenance of a run: code, environment and node.

    Attributes:
        repo_commit: Commit of the repository, or ``None`` if git failed.
        repo_dirty: Whether code files are modified, or ``None`` if git failed.
        repo_dirty_paths: Modified code files.
        submodules: Path → commit of each submodule, prefixed by ``+`` (different commit) or ``-``
            (not initialized) when it is not aligned.
        patches: Patched copy → patch file → sha256 (``build/patched/*.patches.sha256``).
        patched_source_commits: Patched copy → commit of the submodule it was built from.
        core_python: Python version of the core environment.
        core_packages: Installed packages of the core environment (``name==version``).
        core_packages_sha256: sha256 of ``core_packages``, one per line.
        parser_versions: Versions of tree-sitter and of its grammars.
        slurm_job_id: SLURM job id, or ``None`` outside SLURM.
        node: SLURM node name, or the host name.
        gpu: Value of ``CUDA_VISIBLE_DEVICES``, or ``None``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    repo_commit: str | None
    repo_dirty: bool | None
    repo_dirty_paths: list[str] = Field(default_factory=list)
    submodules: dict[str, str] = Field(default_factory=dict)
    patches: dict[str, dict[str, str]] = Field(default_factory=dict)
    patched_source_commits: dict[str, str] = Field(default_factory=dict)
    core_python: str
    core_packages: list[str] = Field(default_factory=list)
    core_packages_sha256: str
    parser_versions: dict[str, str] = Field(default_factory=dict)
    slurm_job_id: str | None
    node: str
    gpu: str | None


class Manifest(BaseModel):
    """Manifest of an artifact.

    Attributes:
        manifest_version: Version of the manifest format.
        kind: Kind of the artifact (``ArtifactRef.kind``, for example ``baseline``).
        stage: Stage that wrote the artifact.
        cell: Coordinates of the cell that wrote the artifact (``Cell.as_dict``).
        config: Full configuration of the run (``ExperimentConfig`` as JSON).
        config_sha256: sha256 of the canonical JSON of ``config``.
        config_hash: Configuration hash of the method, if any.
        global_seed: Global seed of the run.
        provenance: Code, environment and node of the run (:class:`Provenance`).
        worker_env: Environment of the method worker, if any.
        worker_packages_sha256: sha256 of the packages of the worker environment, if any.
        sandbox_image_hash: Hash of the sandbox image that ran the tests, if any.
        inputs: Input artifacts used.
        extra: Diagnostics of the stage (for example the sampling).
        started_at: Start time.
        finished_at: End time, ``None`` while running.
        n_rows_in: Number of input rows, if known.
        n_rows_out: Number of output rows, if known.
        n_rows_expected: Expected number of output rows, if known.
        data_sha256: sha256 of the data file, set by the store when the file is complete.
        data_size: Size of the data file in bytes.
        status: ``"running"``, ``"complete"`` or ``"failed"``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    manifest_version: str = MANIFEST_VERSION
    kind: str
    stage: str
    cell: dict[str, str | None]
    config: dict[str, Any]
    config_sha256: str
    config_hash: str | None = None
    global_seed: int
    provenance: Provenance
    worker_env: dict[str, Any] | None = None
    worker_packages_sha256: str | None = None
    sandbox_image_hash: str | None = None
    inputs: dict[str, str] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(
        default_factory=dict
    )
    started_at: datetime
    finished_at: datetime | None = None
    n_rows_in: int | None = None
    n_rows_out: int | None = None
    n_rows_expected: int | None = None
    data_sha256: str | None = None
    data_size: int | None = None
    status: ManifestStatus = "running"


PARSER_PACKAGES = (
    "tree-sitter",
    "tree-sitter-python",
    "tree-sitter-java",
    "tree-sitter-cpp",
    "tree-sitter-javascript",
)


def parser_versions() -> dict[str, str]:
    """Returns the installed versions of tree-sitter and of the four grammars.

    Returns:
        Package name → version, ``"missing"`` for a package that is not installed.
    """
    versions: dict[str, str] = {}
    for name in PARSER_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "missing"
    return versions


class ProvenanceCollector:
    """Collects the provenance once per process.

    Attributes:
        repo_root: Root of the git repository of the project.
    """

    def __init__(self, repo_root: Path) -> None:
        """Initializes the collector.

        Args:
            repo_root: Root of the git repository of the project.
        """
        self.repo_root = repo_root

    def _git(self, *args: str, cwd: Path | None = None) -> str | None:
        """Runs a read-only git command with a timeout of 60 s.

        Args:
            *args: Arguments of the git command.
            cwd: Folder where it runs; the repository root by default.

        Returns:
            The standard output, or ``None`` if git could not run, timed out or failed.
        """
        try:
            proc = subprocess.run(
                [*GIT_READ_ONLY, *args],
                cwd=cwd or self.repo_root,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("git %s failed: %s", " ".join(args), exc)
            return None
        if proc.returncode != 0:
            return None
        return proc.stdout

    def _submodules(self) -> dict[str, str]:
        """Returns the commit of each submodule from ``git submodule status``.

        The first character of each line is the state: a space when aligned, ``+`` for a
        different commit, ``-`` when not initialized; the last two are kept as a prefix.

        Returns:
            Path → commit, possibly prefixed by ``+`` or ``-``.
        """
        out = self._git("submodule", "status")
        result: dict[str, str] = {}
        for line in (out or "").splitlines():
            parts = line[1:].split()
            if len(parts) >= _STATUS_MIN_FIELDS:
                result[parts[1]] = parts[0] if line[0] == " " else f"{line[0]}{parts[0]}"
        return result

    def _patches(self) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
        """Reads the patch hashes and the source commits of the copies in ``build/patched``.

        Returns:
            Copy → patch file → sha256, and copy → commit of the submodule; both empty when
            ``build/patched`` does not exist.
        """
        patched = self.repo_root / "build" / "patched"
        hashes: dict[str, dict[str, str]] = {}
        commits: dict[str, str] = {}
        if not patched.is_dir():
            return hashes, commits
        for sha_file in sorted(patched.glob("*.patches.sha256")):
            method = sha_file.name.removesuffix(".patches.sha256")
            entries: dict[str, str] = {}
            for line in sha_file.read_text(encoding="utf-8").splitlines():
                digest, _, name = line.partition(" ")
                if digest:
                    entries[name.strip().lstrip("*")] = digest
            hashes[method] = entries
        for commit_file in sorted(patched.glob("*.source_commit")):
            method = commit_file.name.removesuffix(".source_commit")
            commits[method] = commit_file.read_text(encoding="utf-8").strip()
        return hashes, commits

    @staticmethod
    def _packages() -> list[str]:
        """Lists the installed packages as ``name==version``, sorted case-insensitively."""
        names = {
            f"{dist.metadata['Name']}=={dist.version}"
            for dist in importlib.metadata.distributions()
            if dist.metadata["Name"]
        }
        return sorted(names, key=str.lower)

    @cached_property
    def provenance(self) -> Provenance:
        """Provenance of the current process, computed on the first request."""
        head = self._git("rev-parse", "HEAD")
        status = self._git("status", "--porcelain", "--untracked-files=no")
        patches, patched_commits = self._patches()
        packages = self._packages()
        return Provenance(
            repo_commit=head.strip() if head else None,
            repo_dirty=None if status is None else bool(dirty_paths(status)),
            repo_dirty_paths=[] if status is None else dirty_paths(status),
            submodules=self._submodules(),
            patches=patches,
            patched_source_commits=patched_commits,
            core_python=platform.python_version(),
            core_packages=packages,
            core_packages_sha256=sha256_bytes("\n".join(packages).encode("utf-8")),
            parser_versions=parser_versions(),
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            node=os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
            gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        )
