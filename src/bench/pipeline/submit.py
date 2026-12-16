"""``bench submit``: the cells of a stage in ONE SLURM job, run in sequence (ADR-006).

The university cluster is shared and limits the jobs per user (``AssocMaxSubmitJobLimit``):
this is why a job array is not used, but a job that runs the cells one after the other. The
job is ``Checkpointable``: at the timeout submitit requeues it and the stage restarts (complete
cells skipped, current cell resumed from the partial file).

The profile (partition, account, QoS, gres, CPU, memory, timeout) comes from the
``ResourcePolicy`` and is already validated. If the cells require different profiles (e.g. CPU
and GPU) one job per profile is submitted, chained with ``--dependency=afterany``.

With ``--jobs N`` the cells are split into N sequential jobs with **disjoint** cells, balanced
on the number of problems: N jobs run in parallel without ever touching the same cell. With
``--share K/M`` several people share the cells (disjoint and deterministic shares). A new
submission is refused if the same share already has queued jobs in the project account.

SPEC §16.3 foresees ``hydra-submitit-launcher``: submitit is used directly (the same library)
because the profile depends on the cell.

Attributes:
    logger: Logger of the module.
    MAX_REQUEUES: Maximum requeues of the job (the 16 cells of L1 do not fit in a single
        5.5 h job).
    EXCLUDE_ENV: Environment variable with the SLURM nodes to exclude (``--exclude``), optional.
    GPU_ENV: Environment variable with the GPU of the GPU jobs of a launch (optional): ``a100``
        = gpuq (default), ``h100`` = aiq (cluster_info §4).
    GPU_PROFILES: Cluster profile of each ``WMB_GPU`` value.
    DETECT_STAGES: Detection stages, always run on the threshold calibration GPU (A100, gpuq)
        whatever ``WMB_GPU`` is: in bf16 the scores can vary slightly between A100 and H100
        (decision of the user of 30 October 2026; the rule was asked for SWEET and holds for
        all the methods with detection on GPU, all calibrated on gpuq).
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bench.config.resources import ResourceClass, ResourcePolicy
from bench.config.schema import ClusterProfile, ExperimentConfig, ResourceRules
from bench.domain.errors import ConfigError
from bench.pipeline.stage import Cell, CellPlanner
from bench.registry import STAGES
from bench.store.artifact_store import WRITE_ROOT_ENV

logger = logging.getLogger(__name__)

MAX_REQUEUES = 30
_SQUEUE_FIELDS = 4
EXCLUDE_ENV = "WMB_EXCLUDE_NODES"
GPU_ENV = "WMB_GPU"
GPU_PROFILES = {"a100": "slurm_gpu", "h100": "slurm_gpu_h100"}
DETECT_STAGES = frozenset({"detect", "detect_k2", "detect_attack_control"})


def job_environment(cfg: ExperimentConfig) -> dict[str, str]:
    """Returns the environment variables of the jobs (SPEC §8.1, cluster_info §2, §6).

    In a smoke test the write root is passed on too, so that the store of the jobs refuses to
    write outside the smoke test folder.

    Args:
        cfg: Validated configuration.

    Returns:
        Variable → value.
    """
    hub = cfg.paths.hf_hub_cache
    return {
        "HF_HOME": str(hub.parent),
        "HF_HUB_CACHE": str(hub),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONHASHSEED": "0",
        **({WRITE_ROOT_ENV: os.environ[WRITE_ROOT_ENV]} if os.environ.get(WRITE_ROOT_ENV) else {}),
    }


@dataclass
class JobGroup:
    """Cells that share the same SLURM profile (one sequential job).

    Attributes:
        resource: Resource class.
        profile: Cluster profile.
        cells: Cells.
    """

    resource: ResourceClass
    profile: ClusterProfile
    cells: list[Cell] = field(default_factory=list)


def gpu_rules(cfg: ExperimentConfig) -> ResourceRules:
    """Returns the resource rules with the GPU profile chosen by ``WMB_GPU`` (``a100`` or ``h100``).

    A cell goes entirely on one GPU type: with the same seed A100 and H100 do not give identical
    samples (bf16 computations), and the times are not comparable between the two types.

    Args:
        cfg: Validated configuration.

    Returns:
        The rules; those of the configuration if ``WMB_GPU`` is not set.

    Raises:
        ConfigError: If the value of ``WMB_GPU`` is not one of the expected ones.
    """
    choice = os.environ.get(GPU_ENV, "").strip().lower()
    if not choice:
        return cfg.resources
    if choice not in GPU_PROFILES:
        raise ConfigError(f"{GPU_ENV}={choice!r}: expected one of {sorted(GPU_PROFILES)}")
    profiles = {**cfg.resources.profiles, "GPU_NVIDIA": GPU_PROFILES[choice]}
    return cfg.resources.model_copy(update={"profiles": profiles})


def plan_submission(
    cfg: ExperimentConfig, stage: str, profiles: dict[str, ClusterProfile]
) -> list[JobGroup]:
    """Groups the cells of the stage by profile, in the order of the ``CellPlanner``.

    An unknown stage or an invalid profile makes the registry or the ``ResourcePolicy`` raise
    ``ConfigError``.

    Args:
        cfg: Validated configuration.
        stage: Stage name.
        profiles: Cluster profiles by name.

    Returns:
        The job groups.
    """
    stage_cls = STAGES.get(stage)
    rules = cfg.resources if stage in DETECT_STAGES else gpu_rules(cfg)
    policy = ResourcePolicy(rules, profiles, cfg.slurm)
    groups: dict[ResourceClass, JobGroup] = {}
    for cell in CellPlanner(cfg).cells_for(stage_cls):
        resource = policy.resource_for(stage, method=cell.method, attack=cell.attack_id)
        if resource not in groups:
            groups[resource] = JobGroup(resource, policy.profile_for(resource))
        groups[resource].cells.append(cell)
    return list(groups.values())


def executor_parameters(
    cfg: ExperimentConfig,
    profile: ClusterProfile,
    stage: str,
    after: str | None = None,
    name: str | None = None,
    after_mode: str = "afterany",
) -> dict[str, Any]:
    """Returns the parameters of ``submitit.AutoExecutor.update_parameters`` for a profile.

    ``slurm_wckey`` is ``None`` because submitit would otherwise add ``--wckey=submitit``.
    ``--requeue`` is needed: on the cluster ``JobRequeue = 0``, so without it ``scontrol
    requeue`` (used by submitit at the timeout) is refused and the job ends in TIMEOUT without
    restarting. The setup starts with ``umask 002`` (files stay writable by the group: two users
    share the artifacts), then the commands of the profile (e.g. ``module load apptainer`` for
    the CPU jobs) and the job environment. The nodes in ``WMB_EXCLUDE_NODES`` (e.g. a broken GPU
    node: "No CUDA GPUs are available"; a SLURM list such as ``gnode13`` or ``gnode[12-13]``)
    are excluded.

    Args:
        cfg: Validated configuration.
        profile: SLURM profile.
        stage: Stage name (for the job name).
        after: Jobs to wait for before starting (``--dependency=<after_mode>``).
        name: Job name (default ``wmb-<stage>``).
        after_mode: ``afterany`` (default) or ``afterok`` (only if those jobs end well).

    Returns:
        The parameters.

    Raises:
        ConfigError: If the profile is not a SLURM profile with a timeout.
    """
    if profile.kind != "slurm" or profile.timeout_min is None:
        raise ConfigError(f"profile '{profile.name}' is not a SLURM profile")
    params: dict[str, Any] = {
        "name": name or job_name(stage),
        "timeout_min": profile.timeout_min,
        "cpus_per_task": profile.cpus_per_task,
        "mem_gb": profile.mem_gb,
        "slurm_partition": profile.partition,
        "slurm_account": profile.account,
        "slurm_qos": profile.qos,
        "slurm_wckey": None,
        "slurm_additional_parameters": {"requeue": True},
        "slurm_setup": [
            "umask 002",
            *profile.setup,
            *(f"export {k}={v}" for k, v in sorted(job_environment(cfg).items())),
        ],
    }
    if profile.gres:
        params["slurm_gres"] = profile.gres
    if after:
        params["slurm_dependency"] = f"{after_mode}:{after}"
    exclude = os.environ.get(EXCLUDE_ENV, "").strip()
    if exclude:
        params["slurm_additional_parameters"]["exclude"] = exclude
    return params


def run_cell(cfg_data: dict[str, Any], stage: str, cell_data: dict[str, Any]) -> str:
    """Runs the stage on one cell (with resumption).

    Args:
        cfg_data: Configuration as a dictionary.
        stage: Stage name.
        cell_data: Cell as a dictionary.

    Returns:
        The summary of the run.
    """
    from bench.config.builder import ExperimentBuilder
    from bench.pipeline.facade import BenchmarkFacade

    cfg = ExperimentBuilder.from_dict(cfg_data).build()
    report = BenchmarkFacade(cfg).run_stage(stage, cells=[Cell(**cell_data)])
    return report.summary()


class SequentialJob:
    """Body of the SLURM job: the cells one after the other (``Checkpointable`` for submitit).

    A failing cell does not stop the following ones: the error is logged and, at the end of
    the job, an exception with the list of the failed cells is raised (the job is FAILED).
    """

    def __call__(self, cfg_data: dict[str, Any], stage: str, cells: list[dict[str, Any]]) -> str:
        """Runs the cells in sequence.

        Args:
            cfg_data: Configuration as a dictionary.
            stage: Stage name.
            cells: Cells as dictionaries.

        Returns:
            The summaries of the cells.

        Raises:
            RuntimeError: If at least one cell failed.
        """
        summaries: list[str] = []
        failures: list[str] = []
        for cell in cells:
            try:
                summaries.append(run_cell(cfg_data, stage, cell))
            except Exception as exc:
                key = Cell(**cell).key()
                logger.exception("cell %s failed; continuing with the next cells", key)
                failures.append(f"{key}: {type(exc).__name__}: {exc}")
        if failures:
            raise RuntimeError(
                f"{len(failures)} of {len(cells)} cell(s) failed:\n" + "\n".join(failures)
            )
        return "\n".join(summaries)

    def checkpoint(self, cfg_data: dict[str, Any], stage: str, cells: list[dict[str, Any]]) -> Any:
        """Returns the same call, requeued at the timeout signal."""
        from submitit.helpers import DelayedSubmission

        return DelayedSubmission(self, cfg_data, stage, cells)


@dataclass(frozen=True)
class SubmittedJob:
    """SLURM job submitted (or planned in dry-run) with its cells.

    Attributes:
        job_id: SLURM job id, or ``dry-run``.
        profile: Profile name.
        cells: Cell keys.
        params: Executor parameters.
    """

    job_id: str
    profile: str
    cells: list[str]
    params: dict[str, Any]


def cell_weight(cfg: ExperimentConfig, cell: Cell) -> int:
    """Returns the weight of a cell for the balancing: the samples to process.

    Problems of the split (all, if the cell has no split) times the samples per problem: one
    for the canonical solutions, N (decoding of the level) otherwise. A factor common to all
    the cells does not change the division.

    Args:
        cfg: Validated configuration.
        cell: Cell.

    Returns:
        The weight; 1 if not known.
    """
    if not (cell.level and cell.language):
        return 1
    path = Path(cfg.paths.artifacts) / "data" / "problems" / f"{cell.level}_{cell.language}.parquet"
    if not path.is_file():
        return 1
    import pyarrow.parquet as pq

    splits = pq.read_table(path, columns=["split"]).column("split").to_pylist()
    n_problems = sum(1 for s in splits if cell.split is None or s == cell.split)
    per_problem = 1 if cell.source == "canonical" else _samples_per_problem(cfg, cell.level)
    return max(1, n_problems * per_problem)


def _samples_per_problem(cfg: ExperimentConfig, level: str) -> int:
    """Returns the samples per problem (``n`` of the decoding of the level, 1 if missing)."""
    key = "level1" if level == "L1" else "level234"
    decoding = cfg.decoding.get(key)
    return decoding.n if decoding is not None else 1


def split_into_lanes(
    cells: list[Cell], weights: list[int], n_lanes: int, keep_empty: bool = False
) -> list[list[Cell]]:
    """Splits the cells into ``n_lanes`` disjoint groups of similar weight (LPT).

    The heaviest cells go first into the lightest group; inside each group the original order
    is kept. The result is deterministic. Empty groups are dropped, unless ``keep_empty`` (it
    serves to index the shares stably).

    Args:
        cells: Cells.
        weights: Weight of each cell.
        n_lanes: Number of groups.
        keep_empty: Whether to keep empty groups.

    Returns:
        The groups.

    Raises:
        ConfigError: If ``n_lanes`` < 1.
    """
    if n_lanes < 1:
        raise ConfigError("the number of jobs must be at least 1")
    lanes: list[list[int]] = [[] for _ in range(n_lanes)]
    loads = [0] * n_lanes
    for index in sorted(range(len(cells)), key=lambda i: (-weights[i], i)):
        lane = min(range(n_lanes), key=lambda k: (loads[k], k))
        lanes[lane].append(index)
        loads[lane] += weights[index]
    return [[cells[i] for i in sorted(lane)] for lane in lanes if lane or keep_empty]


def parse_share(text: str) -> tuple[int, int]:
    """Parses a share ``"K/M"`` (the K-th of M parts) into ``(K, M)``.

    Args:
        text: Share.

    Returns:
        ``(K, M)``.

    Raises:
        ConfigError: If the format is not valid.
    """
    head, sep, tail = text.partition("/")
    if not sep or not head.isdigit() or not tail.isdigit() or not 1 <= int(head) <= int(tail):
        raise ConfigError(f"invalid share {text!r}: expected K/M with 1 <= K <= M (e.g. 1/2)")
    return int(head), int(tail)


def parse_shares(text: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """Parses a share ``"K/M"`` or a split share ``"K/M:k/m"`` into ``((K, M), (k, m))``.

    ``"1/2:2/2"`` is the second half of the share ``1/2``: it serves to divide between two
    people the work left in a share already assigned, without touching the other one.

    Args:
        text: Share.

    Returns:
        The share and the part (``(1, 1)`` if not split).

    Raises:
        ConfigError: If the format is not valid or the share ``1/1`` is split.
    """
    head, sep, tail = text.partition(":")
    share = parse_share(head)
    sub = parse_share(tail) if sep else (1, 1)
    if sub[1] > 1 and share[1] == 1:
        raise ConfigError(f"invalid share {text!r}: split K/M with M > 1, or use K/M alone")
    return share, sub


def job_name(
    stage: str,
    share: tuple[int, int] = (1, 1),
    methods: Sequence[str] | None = None,
    sub: tuple[int, int] = (1, 1),
) -> str:
    """Returns the name of the SLURM jobs of a stage.

    The form is ``wmb-<stage>[.<methods>][-s<k>of<m>[p<k>of<m>]]``. The methods (separated by
    ``+``) appear only for the stages with the ``method`` axis: jobs of different methods work
    on disjoint cells and can run together (``conflicting_jobs``). The part ``p<k>of<m>`` marks
    a part of the share (``--share K/M:k/m``).

    Args:
        stage: Stage name.
        share: Share ``(K, M)``.
        methods: Method labels, if any.
        sub: Part of the share ``(k, m)``.

    Returns:
        The job name.
    """
    k, m = share
    tag = f".{'+'.join(sorted(methods))}" if methods else ""
    if m == 1:
        return f"wmb-{stage}{tag}"
    part = f"p{sub[0]}of{sub[1]}" if sub[1] > 1 else ""
    return f"wmb-{stage}{tag}-s{k}of{m}{part}"


def stage_methods(
    cfg: ExperimentConfig, stage: str, cells: Sequence[Cell] | None = None
) -> list[str] | None:
    """Returns the labels of the job name if the stage has the ``method`` axis.

    With the planned cells the label is the method of each cell or, for the cells without a
    method (e.g. ``canonical`` and ``llm_baseline`` of ``execute``), its source: so running the
    canonical solutions or the baseline does not conflict with the jobs of a method, with which
    it shares no cells. For levels other than L1 the label ends with the level (``sweet_L2``):
    the L2 jobs do not conflict with those of the L1 HPO of the same method, and the names of
    the L1 jobs stay those of M7 and M8. The cells of the test split add ``_test``
    (``stone_test``, M10): they do not block the development jobs. The cells with an attack add
    the attack without dot (``stone_test_T14``). Without cells the methods of the configuration
    are used.

    Args:
        cfg: Validated configuration.
        stage: Stage name.
        cells: Planned cells, if any.

    Returns:
        The sorted labels, or ``None`` if the stage has no ``method`` axis.
    """
    import bench.pipeline.stages  # noqa: F401  (popola STAGES)

    if "method" not in STAGES.get(stage).cell_axes:
        return None
    tags = set()
    for c in cells or ():
        tag = c.method or c.source
        if tag is not None:
            suffix = [c.level] if c.level and c.level != "L1" else []
            suffix += ["test"] if c.split == "test" else []
            suffix += [c.attack_id.replace(".", "")] if c.attack_id else []
            tags.add("_".join([str(tag), *map(str, suffix)]))
    return sorted(tags) if tags else list(cfg.methods)


def queued_jobs(account: str) -> list[tuple[str, str, str, str]]:
    """Returns the queued or running jobs of **all** the users of the account.

    Args:
        account: SLURM account.

    Returns:
        ``(id, user, state, name)`` tuples; an empty list without ``squeue`` (e.g. locally).
    """
    import subprocess

    try:
        out = subprocess.run(
            ["squeue", "-h", "-A", account, "-o", "%i|%u|%T|%j"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = []
    for line in out.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) == _SQUEUE_FIELDS:
            rows.append((parts[0], parts[1], parts[2], parts[3]))
    return rows


def conflicting_jobs(
    stage: str,
    share: tuple[int, int],
    account: str,
    methods: Sequence[str] | None = None,
    sub: tuple[int, int] = (1, 1),
) -> list[str]:
    """Returns the jobs of the same stage that could work on the same cells.

    In conflict: the job without share (all the cells), the same share, and any share of a
    different division (e.g. ``1/3`` against ``1/2``). Different shares of the same division
    (``1/2`` and ``2/2``) are disjoint and can run together. So are jobs with disjoint methods
    (``wmb-detect.sweet`` and ``wmb-detect.stone``); a job without methods in the name counts as
    if it had them all. Inside the same share, different parts of the same division
    (``1/2:1/2`` and ``1/2:2/2``) are disjoint; the whole share conflicts with each of its parts.

    Args:
        stage: Stage name.
        share: Share ``(K, M)``.
        account: SLURM account.
        methods: Method labels, if any.
        sub: Part of the share ``(k, m)``.

    Returns:
        ``"<id> <name> (<user>, <state>)"`` for each conflicting job.
    """
    k, m = share
    base = f"wmb-{stage}"
    pattern = re.compile(
        rf"^{re.escape(base)}(?:\.([A-Za-z0-9_+]+))?(?:-s(\d+)of(\d+)(?:p(\d+)of(\d+))?)?$"
    )
    mine = set(methods or ())
    conflicts = []
    for job_id, user, state, name in queued_jobs(account):
        match = pattern.match(name)
        if match is None:
            continue
        theirs = set(match.group(1).split("+")) if match.group(1) else set()
        if mine and theirs and not mine & theirs:
            continue
        other = (int(match.group(2)), int(match.group(3))) if match.group(2) else (1, 1)
        other_sub = (int(match.group(4)), int(match.group(5))) if match.group(4) else (1, 1)
        if other != share and other[1] == m and m != 1:
            continue
        if other == share and other_sub != sub and other_sub[1] == sub[1] and sub[1] != 1:
            continue
        conflicts.append(f"{job_id} {name} ({user}, {state})")
    return conflicts


def submit(
    cfg: ExperimentConfig,
    stage: str,
    profiles: dict[str, ClusterProfile],
    dry_run: bool = False,
    n_jobs: int = 1,
    allow_concurrent: bool = False,
    share: tuple[int, int] = (1, 1),
    sub: tuple[int, int] = (1, 1),
    after: Sequence[str] = (),
    after_ok: bool = False,
) -> list[SubmittedJob]:
    """Submits ``n_jobs`` sequential jobs per profile, with disjoint cells.

    With ``after`` (SLURM job ids) the jobs start only when those have ended
    (``--dependency=afterany``, also if failed: the next stage stops by itself if an input is
    missing). ``after_ok`` applies to the external jobs (chains, ``scripts/chains.py``); between
    the groups of the stage the dependency stays ``afterany``.

    Each cell belongs to a single job, so two jobs never work on the same cell. With
    ``share=(K, M)`` the cells are first split into M balanced and deterministic shares (the
    same for anyone who launches the same command) and only share K is submitted: two people
    can thus share the work with ``--share 1/2`` and ``--share 2/2``. With ``sub=(k, m)`` the
    share is split in turn into m parts (same criterion) and only part k is submitted. With
    several profiles, the jobs of a profile start after those of the previous one
    (``--dependency=afterany``).

    Args:
        cfg: Validated configuration.
        stage: Stage name.
        profiles: Cluster profiles by name.
        dry_run: Whether to plan without submitting.
        n_jobs: Jobs per profile.
        allow_concurrent: Whether to submit even with conflicting jobs queued.
        share: Share ``(K, M)``.
        sub: Part of the share ``(k, m)``.
        after: SLURM job ids to wait for.
        after_ok: Whether to wait for ``after`` with ``afterok``.

    Returns:
        The submitted jobs (``job_id="dry-run"`` in dry-run), with cells and parameters.

    Raises:
        ConfigError: If jobs of the stage are already queued (unless ``allow_concurrent``): a
            second submission would rerun the same cells in parallel.
    """
    import bench.pipeline.stages  # noqa: F401  (popola STAGES)

    k, m = share
    groups = list(plan_submission(cfg, stage, profiles))
    methods = stage_methods(cfg, stage, [c for g in groups for c in g.cells])
    name = job_name(stage, share, methods, sub)
    if not dry_run and not allow_concurrent:
        running = conflicting_jobs(stage, share, cfg.slurm.account, methods, sub)
        if running:
            raise ConfigError(
                f"jobs that may run the same cells are already queued or running: "
                f"{'; '.join(running)}. Cancel them with scancel first (completed problems "
                "are kept and resumed)"
            )
    jobs: list[SubmittedJob] = []
    cfg_data = cfg.model_dump(mode="json")
    previous: list[str] = list(after)
    for group in groups:
        all_weights = [cell_weight(cfg, c) for c in group.cells]
        mine = split_into_lanes(group.cells, all_weights, m, keep_empty=True)[k - 1]
        if sub[1] > 1:
            sub_weights = [all_weights[group.cells.index(c)] for c in mine]
            mine = split_into_lanes(mine, sub_weights, sub[1], keep_empty=True)[sub[0] - 1]
        weights = [all_weights[group.cells.index(c)] for c in mine]
        wait_for = ":".join(previous) or None
        mode = "afterok" if after_ok and previous == list(after) else "afterany"
        current: list[str] = []
        for lane in split_into_lanes(mine, weights, n_jobs):
            params = executor_parameters(
                cfg, group.profile, stage, after=wait_for, name=name, after_mode=mode
            )
            cells = [c.key() for c in lane]
            if dry_run:
                jobs.append(SubmittedJob("dry-run", group.profile.name, cells, params))
                continue
            import submitit

            folder = Path(cfg.paths.artifacts) / "_slurm" / stage / "%j"
            executor = submitit.AutoExecutor(
                folder=str(folder), cluster="slurm", slurm_max_num_timeout=MAX_REQUEUES
            )
            executor.update_parameters(**params)
            slurm_job = executor.submit(
                SequentialJob(), cfg_data, stage, [c.as_dict() for c in lane]
            )
            current.append(str(slurm_job.job_id))
            jobs.append(SubmittedJob(current[-1], group.profile.name, cells, params))
        previous = current
    logger.info(
        "stage %s: %d SLURM job(s), %d cell(s)", stage, len(jobs), sum(len(j.cells) for j in jobs)
    )
    return jobs
