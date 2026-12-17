"""Diagnostics of the installation: ``bench doctor`` (SPEC §16.4, cluster_info).

Every check is a strategy (``DoctorCheck``) that returns one or more ``CheckResult``. The checks
that need a GPU run only with ``gpu=True``, because the doctor is normally launched from the login
node.

Attributes:
    EXPECTED_SUBMODULES: Expected submodules: the 8 of ADR-002 plus ``third_party/multimark``
        (library of mcss and multimark, §0.4 of ``PIPELINE_metodo.md``, its specification). The
        expected values come from cluster_info §3, §5, §9 and ADR-002.
    EXPECTED_APPTAINER: Expected Apptainer version.
    BENCH_CORE_PYTHON: Python version of the bench-core environment.
    MIN_WORKER_PYTHON: Minimum Python version of the method environments.
    ENV_PROBE_TIMEOUT_S: Time limit of the probe of one environment, in seconds.
    GPU_PROBE_TIMEOUT_S: Time limit of the CUDA probe of one environment, in seconds.
    _GITLINK_MODE: Mode of a gitlink in ``git ls-files --stage``.
    _LS_FILES_MIN_FIELDS: Fields of a valid ``git ls-files --stage`` line.
    _MAX_SHOWN: Missing paths shown per dataset.
    _ENV_PROBE: Code that prints Python version and ``bench_contracts`` of an environment as JSON.
    _GPU_PROBE: Code that prints the CUDA state of torch in an environment as JSON.
    Runner: Function that runs an external command (replaceable in the tests).
    TIMEOUT_EXIT: Exit code of :func:`run_command` when the time expires.
    DEFAULT_CHECKS: Checks run by default, in report order.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import ClassVar

import bench_contracts
from omegaconf import OmegaConf

from bench.config.builder import config_dir
from bench.config.resources import ResourceClass, ResourcePolicy, validate_profile
from bench.config.schema import ClusterProfile, ExperimentConfig
from bench.domain.enums import P8_METHODS
from bench.domain.errors import ConfigError

EXPECTED_SUBMODULES = 9
EXPECTED_APPTAINER = "1.1.9"
BENCH_CORE_PYTHON = (3, 11)
MIN_WORKER_PYTHON = (3, 9)
ENV_PROBE_TIMEOUT_S = 60.0
GPU_PROBE_TIMEOUT_S = 300.0
_GITLINK_MODE = "160000"
_LS_FILES_MIN_FIELDS = 2
_MAX_SHOWN = 3

_ENV_PROBE = (
    "import json, sys, bench_contracts as b; "
    "print(json.dumps({'python': list(sys.version_info[:3]), "
    "'contracts_version': b.__version__, 'contracts_file': b.__file__}))"
)
_GPU_PROBE = (
    "import json, torch; "
    "print(json.dumps({'cuda': torch.cuda.is_available(), 'cuda_version': torch.version.cuda, "
    "'devices': torch.cuda.device_count(), 'torch': torch.__version__}))"
)


class Status(StrEnum):
    """Outcome of a check."""

    OK = "OK"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single check.

    Attributes:
        category: Category of the check, the group in the report.
        name: Name of the checked item (environment, model, profile...).
        status: Outcome (OK, WARN, FAIL or SKIP).
        detail: Explanation shown next to the outcome.
    """

    category: str
    name: str
    status: Status
    detail: str = ""


@dataclass(frozen=True)
class CommandResult:
    """Outcome of an external command.

    Attributes:
        returncode: Exit code (127 if the command was not found, 124 on timeout).
        stdout: Standard output.
        stderr: Standard error.
    """

    returncode: int
    stdout: str
    stderr: str


Runner = Callable[[Sequence[str], float, Mapping[str, str] | None, Path | None], CommandResult]


def run_command(
    cmd: Sequence[str],
    timeout: float,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> CommandResult:
    """Runs a command without ever raising: 127 if not found, 124 on timeout.

    Args:
        cmd: Command and arguments.
        timeout: Time limit in seconds.
        env: Environment of the command; that of the process if ``None``.
        cwd: Folder where the command runs, if any.

    Returns:
        The outcome of the command.
    """
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=dict(env) if env is not None else None,
            cwd=cwd,
            check=False,
        )
    except FileNotFoundError:
        return CommandResult(127, "", f"command not found: {cmd[0]}")
    except subprocess.TimeoutExpired:
        return CommandResult(124, "", f"timeout after {timeout:.0f}s")
    return CommandResult(proc.returncode, proc.stdout, proc.stderr)


@dataclass
class DoctorContext:
    """Dependencies of the checks (injectable in the tests).

    Attributes:
        cfg: Configuration of the experiment (environments, models, datasets, paths).
        repo: Root of the repository.
        profiles: Cluster profiles by name.
        run: Function that runs the external commands.
        gpu: Whether the GPU checks run.
        environ: Environment variables of the process.
    """

    cfg: ExperimentConfig
    repo: Path
    profiles: dict[str, ClusterProfile]
    run: Runner = run_command
    gpu: bool = False
    environ: Mapping[str, str] = field(default_factory=lambda: dict(os.environ))

    def clean_env(self) -> dict[str, str]:
        """Returns the environment for the subprocesses, without ``PYTHONPATH``/``PYTHONHOME``."""
        return {k: v for k, v in self.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}


def load_cluster_profiles(cluster_dir: Path) -> dict[str, ClusterProfile]:
    """Loads all the profiles ``configs/cluster/*.yaml``.

    Args:
        cluster_dir: Folder with the cluster profiles (``configs/cluster``).

    Returns:
        The profiles by name.

    Raises:
        ConfigError: If the folder holds no profile or a profile is not valid.
    """
    paths = sorted(cluster_dir.glob("*.yaml"))
    if not paths:
        raise ConfigError(f"no cluster profiles in {cluster_dir}")
    profiles: dict[str, ClusterProfile] = {}
    for path in paths:
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        try:
            profile = ClusterProfile.model_validate(data)
        except ValueError as exc:
            raise ConfigError(f"invalid cluster profile {path.name}: {exc}") from exc
        profiles[profile.name] = profile
    return profiles


def build_doctor_context(
    cfg: ExperimentConfig, gpu: bool = False, run: Runner = run_command
) -> DoctorContext:
    """Builds the context of the doctor from the configuration.

    The profiles are those of the running code: they are the ones that ``bench submit`` will use.

    Args:
        cfg: Configuration of the experiment.
        gpu: Whether the GPU checks run.
        run: Function that runs the external commands.

    Returns:
        The context.
    """
    repo = cfg.paths.repo
    return DoctorContext(
        cfg=cfg,
        repo=repo,
        profiles=load_cluster_profiles(config_dir() / "cluster"),
        run=run,
        gpu=gpu,
    )


class DoctorCheck(ABC):
    """Check strategy.

    Attributes:
        category: Category of the results of the check.
    """

    category: ClassVar[str]

    @abstractmethod
    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Runs the check and returns its results."""

    def result(self, name: str, status: Status, detail: str = "") -> CheckResult:
        """Creates a result of the category of the check."""
        return CheckResult(self.category, name, status, detail)


def _short(path: Path, base: Path) -> str:
    """Returns the path relative to ``base`` (with ``<base>/`` in front) if it lies inside it."""
    try:
        return f"<{base.name}>/{path.relative_to(base).as_posix()}"
    except ValueError:
        return str(path)


def _parse_json_line(text: str) -> dict[str, object] | None:
    """Returns the last line of the text that is a JSON object, or ``None``."""
    for line in reversed(text.strip().splitlines()):
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None




class EnvironmentsCheck(DoctorCheck):
    """Interpreters of the 7 environments and import of ``bench_contracts`` (cluster_info §3)."""

    category = "environments"

    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Checks interpreter, Python version and ``bench_contracts`` of every environment."""
        results: list[CheckResult] = []
        expected_pkg = (ctx.repo / "packages" / "bench-contracts").resolve()
        for name, spec in sorted(ctx.cfg.envs.items()):
            if not spec.python.exists():
                results.append(
                    self.result(name, Status.FAIL, f"interpreter not found: {spec.python}")
                )
                continue
            proc = ctx.run(
                [str(spec.python), "-c", _ENV_PROBE],
                ENV_PROBE_TIMEOUT_S,
                ctx.clean_env(),
                Path("/"),
            )
            info = _parse_json_line(proc.stdout) if proc.returncode == 0 else None
            if info is None:
                tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
                results.append(
                    self.result(name, Status.FAIL, f"import bench_contracts failed: {tail[0]}")
                )
                continue
            version = tuple(int(x) for x in info["python"])  # type: ignore[attr-defined]
            problems: list[str] = []
            if name == "bench-core" and version[:2] != BENCH_CORE_PYTHON:
                problems.append(f"Python {version} != 3.11")
            if version[:2] < MIN_WORKER_PYTHON:
                problems.append(f"Python {version} < 3.9")
            if info["contracts_version"] != bench_contracts.__version__:
                problems.append(
                    f"bench_contracts {info['contracts_version']} != {bench_contracts.__version__}"
                )
            contracts_file = Path(str(info["contracts_file"])).resolve()
            if not contracts_file.is_relative_to(expected_pkg):
                problems.append(
                    f"bench_contracts imported from {contracts_file}, not from this repo"
                )
            pyver = ".".join(str(x) for x in version)
            if problems:
                results.append(self.result(name, Status.FAIL, "; ".join(problems)))
            else:
                results.append(
                    self.result(
                        name,
                        Status.OK,
                        f"Python {pyver}, bench_contracts {info['contracts_version']}",
                    )
                )
        return results


def _gitlinks(ctx: DoctorContext) -> dict[str, str]:
    """Returns the submodules declared in ``.gitmodules`` → commit of the gitlink in the index."""
    out = ctx.run(
        ["git", "config", "-f", ".gitmodules", "--get-regexp", r"submodule\..*\.path"],
        60,
        None,
        ctx.repo,
    )
    paths = [line.split(maxsplit=1)[1] for line in out.stdout.splitlines() if " " in line]
    links: dict[str, str] = {}
    for path in paths:
        ls = ctx.run(["git", "ls-files", "--stage", "--", path], 60, None, ctx.repo)
        fields = ls.stdout.split()
        is_gitlink = len(fields) >= _LS_FILES_MIN_FIELDS and fields[0] == _GITLINK_MODE
        links[path] = fields[1] if is_gitlink else ""
    return links


class SubmodulesCheck(DoctorCheck):
    """Commit and cleanliness of the submodules (``EXPECTED_SUBMODULES``); repository state."""

    category = "submodules"

    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Checks the commit of the repository and the state of every submodule.

        The check is read-only: ``git status`` is run with ``--no-optional-locks``, otherwise it
        rewrites the index (see ``store/manifest.py``).
        """
        results: list[CheckResult] = []
        head = ctx.run(["git", "rev-parse", "HEAD"], 60, None, ctx.repo)
        dirty = ctx.run(
            ["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=no"],
            60,
            None,
            ctx.repo,
        )
        if head.returncode != 0:
            results.append(self.result("repository", Status.FAIL, "not a git repository"))
        else:
            from bench.store.manifest import dirty_paths

            changed = dirty_paths(dirty.stdout)
            state = f"dirty: {', '.join(changed[:5])}" if changed else "clean"
            results.append(
                self.result(
                    "repository",
                    Status.WARN if changed else Status.OK,
                    f"{head.stdout.strip()[:12]} ({state})",
                )
            )
        links = _gitlinks(ctx)
        count_status = Status.OK if len(links) == EXPECTED_SUBMODULES else Status.FAIL
        results.append(
            self.result(
                "count", count_status, f"{len(links)} declared, expected {EXPECTED_SUBMODULES}"
            )
        )
        for path, link in sorted(links.items()):
            sub = ctx.repo / path
            if not link:
                results.append(self.result(path, Status.FAIL, "no gitlink in the index"))
                continue
            if not (sub / ".git").exists():
                results.append(
                    self.result(
                        path, Status.FAIL, "not initialised: run scripts/setup_submodules.sh"
                    )
                )
                continue
            actual = ctx.run(
                ["git", "-C", str(sub), "rev-parse", "HEAD"], 60, None, ctx.repo
            ).stdout.strip()
            local = ctx.run(
                ["git", "--no-optional-locks", "-C", str(sub), "status", "--porcelain"],
                60,
                None,
                ctx.repo,
            ).stdout.strip()
            if actual != link:
                results.append(
                    self.result(path, Status.FAIL, f"checked out {actual[:12]}, pinned {link[:12]}")
                )
            elif local:
                results.append(
                    self.result(
                        path, Status.FAIL, "local changes (third_party/ must stay untouched)"
                    )
                )
            else:
                results.append(self.result(path, Status.OK, link[:12]))
        return results


class PatchedCopiesCheck(DoctorCheck):
    """Patched copies in ``build/patched/`` up to date with submodules and patches.

    The copy of a method is the ``patched_dir`` of its configuration: the files next to it
    (``<copy>.source_commit``, ``<copy>.patches.sha256``) and the patches (``patches/<copy>/``) have
    the name of the copy, not of the method. So ``mcss``, which uses ``build/patched/multimark``, is
    checked on the copy of ``multimark`` (``bash scripts/apply_patches.sh multimark``).

    Methods of phase P8 of ``PIPELINE_metodo.md`` (``multimark_m4`` … ``multimark_m24``, copy
    ``build/patched/multimark_p8``, ADR-020): the copy serves only P8, so if it is missing or old
    the check blocks (FAIL) only when a P8 method is among the requested ones (``methods``);
    otherwise it gives WARN and the outcome of the doctor for the other methods stays as before P8.
    """

    category = "patched"

    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Checks the copy of every method, with the P8 copy optional when not requested."""
        requested = set(ctx.cfg.methods)
        return [self._p8_optional(r, requested) for r in self._copies(ctx)]

    @staticmethod
    def _p8_optional(result: CheckResult, requested: set[str]) -> CheckResult:
        """Turns FAIL into WARN for the P8 methods not requested.

        The ``multimark_p8`` copy is optional for the other methods.
        """
        if (
            result.status is Status.FAIL
            and result.name in P8_METHODS
            and result.name not in requested
        ):
            return replace(
                result, status=Status.WARN, detail=f"{result.detail} (P8 only, not requested)"
            )
        return result

    def _copies(self, ctx: DoctorContext) -> list[CheckResult]:
        """Checks that the copy of every method exists and is up to date.

        The copy must come from the submodule gitlink and have the current patches.
        """
        results: list[CheckResult] = []
        links = _gitlinks(ctx)
        for name, method in sorted(ctx.cfg.methods_catalog.items()):
            copy_dir = ctx.repo / method.patched_dir
            copy = copy_dir.name
            commit_file = copy_dir.with_name(f"{copy}.source_commit")
            sha_file = copy_dir.with_name(f"{copy}.patches.sha256")
            shared = f" (shared copy {method.patched_dir})" if copy != name else ""
            if not copy_dir.is_dir() or not commit_file.is_file() or not sha_file.is_file():
                results.append(
                    self.result(
                        name, Status.FAIL, f"missing{shared}: run scripts/apply_patches.sh {copy}"
                    )
                )
                continue
            problems: list[str] = []
            if commit_file.read_text(encoding="utf-8").strip() != links.get(method.submodule, ""):
                problems.append("source commit differs from the submodule gitlink")
            recorded = {
                line.split(maxsplit=1)[1].lstrip("*").strip(): line.split(maxsplit=1)[0]
                for line in sha_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            current = {
                f"patches/{copy}/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((ctx.repo / "patches" / copy).glob("[0-9][0-9][0-9][0-9]-*.patch"))
            }
            if recorded != current:
                problems.append("patches changed since the copy was built")
            if problems:
                results.append(
                    self.result(
                        name,
                        Status.FAIL,
                        "; ".join(problems) + f"{shared}: rerun scripts/apply_patches.sh {copy}",
                    )
                )
            else:
                results.append(
                    self.result(name, Status.OK, f"{len(current)} patch(es) applied{shared}")
                )
        return results


TIMEOUT_EXIT = 124


class ApptainerCheck(DoctorCheck):
    """Version of Apptainer (cluster_info §5)."""

    category = "apptainer"

    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Checks the Apptainer version and the sandbox image."""
        proc = ctx.run(["apptainer", "--version"], 60, None, None)
        if proc.returncode != 0:
            version_result = self.result(
                "version", Status.FAIL, proc.stderr.strip() or "apptainer not available"
            )
        else:
            match = re.search(r"(\d+\.\d+\.\d+)", proc.stdout)
            found = match.group(1) if match else proc.stdout.strip()
            status = Status.OK if found == EXPECTED_APPTAINER else Status.FAIL
            version_result = self.result(
                "version", status, f"{found} (expected {EXPECTED_APPTAINER})"
            )
        return [version_result, *self._image(ctx, proc.returncode == 0)]

    def _image(self, ctx: DoctorContext, apptainer_ok: bool) -> list[CheckResult]:
        """Checks the sandbox image: ``.sif`` with hash, derived folder, run without network.

        Args:
            ctx: Context of the checks.
            apptainer_ok: Whether Apptainer answered; without it the execution is not tried.

        Returns:
            The results of the image.
        """
        execution = ctx.cfg.execution
        sif, image_dir = execution.image_sif, execution.image_dir
        sha_file = Path(f"{sif}.sha256")
        if not sif.is_file() or not sha_file.is_file():
            return [
                self.result(
                    "sandbox image", Status.FAIL, f"{sif} not built: run scripts/build_sandbox.sh"
                )
            ]
        recorded = sha_file.read_text(encoding="utf-8").split()[0]
        digest = hashlib.sha256()
        with open(sif, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        same = digest.hexdigest() == recorded
        results = [
            self.result(
                "sandbox image",
                Status.OK if same else Status.FAIL,
                f"sha256 {recorded[:12]}"
                if same
                else "sandbox.sif does not match sandbox.sif.sha256",
            )
        ]
        runner = image_dir / "opt" / "wmb" / "wmb_runner.py"
        if not runner.is_file():
            results.append(
                self.result("sandbox dir", Status.FAIL, f"{image_dir} missing: rebuild the image")
            )
            return results
        if not apptainer_ok:
            results.append(self.result("sandbox exec", Status.SKIP, "apptainer not available"))
            return results
        # The network must be absent (--network none, ADR-001).
        probe = (
            "import socket\n"
            "try:\n"
            "    socket.create_connection(('pypi.org', 443), 5); print('network')\n"
            "except OSError:\n"
            "    print('no-network')\n"
        )
        cmd = ["apptainer", "exec", "--containall", "--cleanenv", "--no-home"]
        if execution.network_none:
            cmd += ["--net", "--network", "none"]
        proc = ctx.run([*cmd, str(image_dir), "python3", "-c", probe], 120, None, None)
        output = proc.stdout.strip()
        if proc.returncode == TIMEOUT_EXIT:
            # On beegfs exec can hang; the jobs use the copy on the node's local disk (ADR-001).
            status, detail = Status.WARN, "timed out on beegfs (jobs use a node-local copy)"
        elif proc.returncode != 0:
            status, detail = Status.FAIL, (proc.stderr.strip() or output)[-300:]
        elif output == "no-network":
            status, detail = Status.OK, "runs, network disabled"
        else:
            status, detail = Status.FAIL, f"unexpected output: {output[-200:]}"
        results.append(self.result("sandbox exec", status, detail))
        return results


class ModelsCheck(DoctorCheck):
    """Snapshots of the models in the shared HF cache (cluster_info §7)."""

    category = "models"

    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Checks snapshot, ``config.json`` and tokenizer of every model of the catalog."""
        results: list[CheckResult] = []
        for model_id, spec in sorted(ctx.cfg.models_catalog.items()):
            if not spec.path.is_dir():
                results.append(
                    self.result(
                        model_id,
                        Status.FAIL,
                        f"snapshot not found: {_short(spec.path, ctx.cfg.paths.hf_hub_cache)}",
                    )
                )
            elif not (spec.path / "config.json").is_file():
                results.append(
                    self.result(model_id, Status.FAIL, "config.json missing in snapshot")
                )
            elif not spec.tokenizer_path.is_dir():
                results.append(
                    self.result(
                        model_id, Status.FAIL, f"tokenizer path not found: {spec.tokenizer_path}"
                    )
                )
            else:
                results.append(
                    self.result(model_id, Status.OK, f"{spec.hf_repo}@{spec.snapshot[:12]}")
                )
        return results


class DatasetsCheck(DoctorCheck):
    """Files and folders of the local datasets (cluster_info §8)."""

    category = "datasets"

    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Checks that the declared files and folders of every dataset exist."""
        results: list[CheckResult] = []
        for name, spec in sorted(ctx.cfg.datasets.items()):
            root = ctx.cfg.paths.datasets
            missing = [_short(p, root) for p in spec.files.values() if not p.is_file()]
            missing += [_short(p, root) for p in spec.dirs.values() if not p.is_dir()]
            total = len(spec.files) + len(spec.dirs)
            if not total:
                results.append(self.result(name, Status.SKIP, "no files declared"))
            elif missing:
                extra = len(missing) - _MAX_SHOWN
                shown = ", ".join(missing[:_MAX_SHOWN]) + (f" (+{extra} more)" if extra > 0 else "")
                results.append(
                    self.result(name, Status.FAIL, f"{len(missing)}/{total} missing: {shown}")
                )
            else:
                results.append(self.result(name, Status.OK, f"{total} path(s) present"))
        results.append(self.result("tests4py", Status.SKIP, "deferred to Milestone 13"))
        return results


class SourceryTokenCheck(DoctorCheck):
    """Presence (never the value) of ``SOURCERY_TOKEN``, needed by ACW."""

    category = "secrets"

    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Gives OK if ``SOURCERY_TOKEN`` is set, WARN otherwise."""
        present = bool(ctx.environ.get("SOURCERY_TOKEN"))
        if present:
            return [self.result("SOURCERY_TOKEN", Status.OK, "set")]
        return [self.result("SOURCERY_TOKEN", Status.WARN, "not set (required by the ACW worker)")]


class SlurmProfilesCheck(DoctorCheck):
    """Consistency of the SLURM profiles with partitions, account, QoS and limits.

    See cluster_info §4.
    """

    category = "slurm"

    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Checks the profiles, the profile of every resource class and the worker timeouts."""
        policy = ResourcePolicy(ctx.cfg.resources, ctx.profiles, ctx.cfg.slurm)
        results = self._profiles(ctx)
        chosen, policy_results = self._policy(policy)
        return results + policy_results + self._timeouts(ctx, policy, chosen)

    def _profiles(self, ctx: DoctorContext) -> list[CheckResult]:
        """Validates every SLURM profile against the SLURM configuration."""
        results: list[CheckResult] = []
        for name, profile in sorted(ctx.profiles.items()):
            if profile.kind != "slurm":
                continue
            issues = validate_profile(profile, ctx.cfg.slurm)
            errors = [i.message for i in issues if i.severity == "error"]
            warnings = [i.message for i in issues if i.severity == "warning"]
            summary = (
                f"{profile.partition}, qos {profile.qos}, gres {profile.gres or '-'}, "
                f"{profile.timeout_min} min" + (" [provisional]" if profile.provisional else "")
            )
            if errors:
                results.append(self.result(name, Status.FAIL, "; ".join(errors)))
            elif warnings:
                results.append(self.result(name, Status.WARN, f"{summary}; " + "; ".join(warnings)))
            else:
                results.append(self.result(name, Status.OK, summary))
        return results

    def _policy(
        self, policy: ResourcePolicy
    ) -> tuple[dict[ResourceClass, ClusterProfile], list[CheckResult]]:
        """Returns the profile chosen for every resource class, with one result each."""
        chosen: dict[ResourceClass, ClusterProfile] = {}
        results: list[CheckResult] = []
        for resource in ResourceClass:
            try:
                chosen[resource] = policy.profile_for(resource)
                results.append(
                    self.result(f"policy {resource}", Status.OK, f"-> {chosen[resource].name}")
                )
            except (ConfigError, KeyError) as exc:
                results.append(self.result(f"policy {resource}", Status.FAIL, str(exc)))
        return chosen, results

    def _timeouts(
        self,
        ctx: DoctorContext,
        policy: ResourcePolicy,
        chosen: dict[ResourceClass, ClusterProfile],
    ) -> list[CheckResult]:
        """Checks that the worker timeout of every method is shorter than the time limit of its job.

        Args:
            ctx: Context of the checks.
            policy: Resource policy that maps the stages to resource classes.
            chosen: Profile chosen for every resource class.

        Returns:
            One result per method.
        """
        results: list[CheckResult] = []
        for name, method in sorted(ctx.cfg.methods_catalog.items()):
            limits: list[str] = []
            for stage in ("watermark", "detect"):
                try:
                    resource = policy.resource_for(stage, method=name)
                except ConfigError as exc:
                    limits.append(str(exc))
                    continue
                target = chosen.get(resource)
                if target is None or target.timeout_min is None:
                    continue
                if method.worker_timeout_s >= target.timeout_min * 60:
                    limits.append(
                        f"{stage}: worker_timeout_s {method.worker_timeout_s} >= "
                        f"{target.name} timeout {target.timeout_min * 60}s"
                    )
            if limits:
                results.append(self.result(f"timeout {name}", Status.FAIL, "; ".join(limits)))
            else:
                detail = f"worker_timeout_s {method.worker_timeout_s}"
                results.append(self.result(f"timeout {name}", Status.OK, detail))
        return results


class PathsCheck(DoctorCheck):
    """Writable roots for artifacts and temporary files."""

    category = "paths"

    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Creates the roots if needed and writes a temporary file in each one."""
        results: list[CheckResult] = []
        for label, path in (("artifacts", ctx.cfg.paths.artifacts), ("tmp", ctx.cfg.paths.tmp)):
            try:
                path.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=path, prefix=".doctor-", delete=True):
                    pass
                results.append(self.result(label, Status.OK, f"{path} (writable)"))
            except OSError as exc:
                results.append(self.result(label, Status.FAIL, f"{path}: {exc}"))
        return results


def gpu_envs(cfg: ExperimentConfig) -> set[str]:
    """Returns the environments that need CUDA.

    They are bench-core and the methods with at least one stage on GPU.

    The stages per method come from ``resources.gpu_methods_by_stage``: a CPU-only method (for
    example ACW) may have no torch in its environment.
    """
    envs = {"bench-core"}
    for by_method in cfg.resources.gpu_methods_by_stage.values():
        for method, uses_gpu in by_method.items():
            if uses_gpu and method in cfg.methods_catalog:
                envs.add(cfg.methods_catalog[method].env)
    return envs


class GpuCheck(DoctorCheck):
    """CUDA in the environments that need it (only with ``--gpu``, on an NVIDIA node)."""

    category = "gpu"

    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Probes torch and CUDA in every environment that needs them."""
        if not ctx.gpu:
            return [self.result("cuda", Status.SKIP, "use 'bench doctor --gpu' on a GPU node")]
        results: list[CheckResult] = []
        required = gpu_envs(ctx.cfg)
        for name, spec in sorted(ctx.cfg.envs.items()):
            if name not in required:
                results.append(
                    self.result(name, Status.SKIP, "CPU-only method (resources): CUDA not required")
                )
                continue
            if not spec.python.exists():
                results.append(self.result(name, Status.FAIL, "interpreter not found"))
                continue
            proc = ctx.run(
                [str(spec.python), "-c", _GPU_PROBE],
                GPU_PROBE_TIMEOUT_S,
                ctx.clean_env(),
                Path("/"),
            )
            info = _parse_json_line(proc.stdout) if proc.returncode == 0 else None
            if info is None:
                tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
                results.append(self.result(name, Status.FAIL, f"torch probe failed: {tail[0]}"))
            elif not info.get("cuda"):
                results.append(
                    self.result(
                        name, Status.FAIL, f"CUDA not available (torch {info.get('torch')})"
                    )
                )
            else:
                results.append(
                    self.result(
                        name,
                        Status.OK,
                        f"torch {info.get('torch')}, CUDA {info.get('cuda_version')}, "
                        f"{info.get('devices')} device(s)",
                    )
                )
        return results


class AttackToolsCheck(DoctorCheck):
    """Versions of the attack tools (installed in milestone M10)."""

    category = "attack tools"

    def run(self, ctx: DoctorContext) -> list[CheckResult]:
        """Returns a SKIP result: the tools are checked by the attack stages."""
        return [self.result("tools", Status.SKIP, "installed in Milestone 10")]


DEFAULT_CHECKS: tuple[type[DoctorCheck], ...] = (
    EnvironmentsCheck,
    SubmodulesCheck,
    PatchedCopiesCheck,
    ApptainerCheck,
    ModelsCheck,
    DatasetsCheck,
    SourceryTokenCheck,
    SlurmProfilesCheck,
    PathsCheck,
    GpuCheck,
    AttackToolsCheck,
)




@dataclass
class DoctorReport:
    """Results of the doctor.

    Attributes:
        results: Results of all the checks, in order.
    """

    results: list[CheckResult]

    def count(self, status: Status) -> int:
        """Returns the number of results with the given status."""
        return sum(r.status is status for r in self.results)

    @property
    def exit_code(self) -> int:
        """Returns 1 if at least one check is FAIL, otherwise 0."""
        return 1 if self.count(Status.FAIL) else 0

    def render(self) -> str:
        """Returns the text report grouped by category."""
        width = max((len(r.name) for r in self.results), default=10)
        lines = ["bench doctor", "=" * 12]
        category = None
        for r in self.results:
            if r.category != category:
                category = r.category
                lines.append("")
                lines.append(f"[{category}]")
            lines.append(f"  {r.status.value:<4}  {r.name:<{width}}  {r.detail}")
        lines.append("")
        lines.append(
            "summary: "
            + ", ".join(f"{self.count(s)} {s.value}" for s in Status)
            + (" -> FAILED" if self.exit_code else " -> OK")
        )
        return "\n".join(lines) + "\n"

    def to_json(self) -> str:
        """Returns the report in JSON."""
        return json.dumps(
            {"exit_code": self.exit_code, "results": [asdict(r) for r in self.results]},
            indent=2,
            ensure_ascii=False,
        )


class Doctor:
    """Runs the checks and collects the report.

    Attributes:
        ctx: Context of the checks.
        checks: Classes of the checks to run.
    """

    def __init__(
        self, ctx: DoctorContext, checks: Sequence[type[DoctorCheck]] = DEFAULT_CHECKS
    ) -> None:
        """Initializes the doctor.

        Args:
            ctx: Context of the checks.
            checks: Classes of the checks to run (default: all).
        """
        self.ctx = ctx
        self.checks = list(checks)

    def run(self) -> DoctorReport:
        """Runs all the checks; a check that raises becomes a FAIL.

        A broken check does not stop the report.
        """
        results: list[CheckResult] = []
        for check_cls in self.checks:
            check = check_cls()
            try:
                results.extend(check.run(self.ctx))
            except Exception as exc:
                results.append(
                    CheckResult(check.category, "<check>", Status.FAIL, f"check crashed: {exc!r}")
                )
        return DoctorReport(results)
