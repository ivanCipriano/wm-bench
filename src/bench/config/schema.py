"""Pydantic schema of the configuration (immutable).

It mirrors the files of ``configs/``; the cross validation (methods, environments, models,
global seed) happens in ``ExperimentConfig``.

Attributes:
    _SUM_TOLERANCE: Tolerance on the sum of ``NegativesConfig.thestack_partition``, which must be
        1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bench.domain.enums import (
    KNOWN_METHODS,
    LOCKED_GLOBAL_SEED,
    Language,
    Level,
    MethodFamily,
    Split,
)


class _Frozen(BaseModel):
    """Base of the configuration models: immutable, with no extra fields allowed."""

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())


class PathsConfig(_Frozen):
    """Roots of the paths (``configs/paths/*.yaml``).

    Attributes:
        repo: Root of the repository.
        wmb: Data folder of the benchmark.
        artifacts: Root of the artifact store.
        tmp: Folder of temporary files.
        datasets: Folder of the local datasets.
        hf_hub_cache: Cache of the Hugging Face hub.
    """

    repo: Path
    wmb: Path
    artifacts: Path
    tmp: Path
    datasets: Path
    hf_hub_cache: Path


class EnvSpec(_Frozen):
    """Python environment (``configs/envs/envs.yaml``).

    Attributes:
        python: Python interpreter of the environment.
    """

    python: Path


class ModelSpec(_Frozen):
    """Local model, identified by its snapshot in the Hugging Face cache (cluster_info §7).

    Attributes:
        model_id: Identifier of the model in the benchmark.
        hf_repo: Hugging Face repository.
        snapshot: Commit of the snapshot (40 hexadecimal characters).
        path: Folder of the snapshot; its name must be ``snapshot``.
        tokenizer_path: Folder from which the tokenizer is loaded.
        dtype: Data type used to load the model.
        chat_template: Chat template, or ``None``.
        role: Role of the model in the benchmark (for example ``"generator"``).
    """

    model_id: str
    hf_repo: str
    snapshot: str = Field(pattern=r"^[0-9a-f]{40}$")
    path: Path
    tokenizer_path: Path
    dtype: str
    chat_template: str | None
    role: str

    @model_validator(mode="after")
    def _path_is_snapshot(self) -> ModelSpec:
        """Checks that ``path`` ends with the snapshot hash.

        Returns:
            The model itself.

        Raises:
            ValueError: If the last part of ``path`` is not ``snapshot``.
        """
        if self.path.name != self.snapshot:
            raise ValueError(
                f"{self.model_id}: path must end with the snapshot hash {self.snapshot}"
            )
        return self


class DecodingConfig(_Frozen):
    """Fixed decoding parameters (SPEC §2.1).

    Attributes:
        temperature: Softmax temperature applied to the logits before sampling.
        top_p: Nucleus sampling threshold.
        max_new_tokens: Maximum number of generated tokens.
        n: Number of samples per prompt.
    """

    temperature: float
    top_p: float
    max_new_tokens: int = Field(gt=0)
    n: int = Field(gt=0)


class DatasetSpec(_Frozen):
    """Local dataset (cluster_info §8): files and folders by role, expected rows by role.

    Attributes:
        name: Name of the dataset as used in the problem keys and in the catalog.
        version: Version of the dataset, if known.
        files: Role (for example ``"test"`` or ``"java/validation"``) → data file.
        dirs: Role → data folder, for datasets stored as folders.
        expected_rows: Role → expected number of rows.
    """

    name: str
    version: str | None = None
    files: dict[str, Path] = Field(default_factory=dict)
    dirs: dict[str, Path] = Field(default_factory=dict)
    expected_rows: dict[str, int] = Field(default_factory=dict)

    def file(self, role: str) -> Path:
        """Returns the file of a role.

        Args:
            role: Role of the file (for example ``"java"``, ``"test"``, ``"java/validation"``).

        Returns:
            The path of the file.

        Raises:
            KeyError: If the role is not configured.
        """
        if role not in self.files:
            raise KeyError(f"dataset {self.name}: no file for role '{role}' ({sorted(self.files)})")
        return self.files[role]


class SplitFamily(_Frozen):
    """Family of problems with prompts: how many go to development out of the total (SPEC §10.4).

    Attributes:
        dev: Number of problems in the development split.
        total: Total number of problems.
    """

    dev: int = Field(ge=0)
    total: int = Field(gt=0)

    @model_validator(mode="after")
    def _dev_le_total(self) -> SplitFamily:
        """Checks that ``dev`` does not exceed ``total``.

        Returns:
            The family itself.

        Raises:
            ValueError: If ``dev`` is greater than ``total``.
        """
        if self.dev > self.total:
            raise ValueError(f"dev {self.dev} > total {self.total}")
        return self


class SplitConfig(_Frozen):
    """Split by problem (``configs/split/default.yaml``).

    Attributes:
        families: Family name → split of its problems.
        mbpp_extra_assignment: Where the extra MBPP problems go: in proportion, all to
            development or all to test.
        mbpp_extra_reference: Family used as reference for the extra MBPP problems.
    """

    families: dict[str, SplitFamily]
    mbpp_extra_assignment: Literal["proportional", "dev", "test"]
    mbpp_extra_reference: str = "mbpp"


_SUM_TOLERANCE = 1e-9


class NegativesConfig(_Frozen):
    """Human negatives and their integration (``configs/negatives/default.yaml``).

    Attributes:
        min_dev_negatives: Minimum number of negatives on development.
        l1_test_total: Total number of negatives of the L1 test split.
        n_bins: Number of bins of the stratified sampling of the negatives by lines of code.
        sources: Language → split → source of the negatives.
        thestack_partition: Share of The Stack for each use (``l1_test``, ``dev``, ...); the
            shares are positive and sum to 1.
        l3_prompts: Level 3 (SPEC §10.2): prompts per language from CodeSearchNet and The Stack.
        l3_thestack_negatives: Level 3: test negatives of The Stack C++, the 500 prompts
            included.
    """

    min_dev_negatives: int = Field(gt=0)
    l1_test_total: int = Field(gt=0)
    n_bins: int = Field(default=10, gt=0)
    sources: dict[Language, dict[Literal["dev", "test"], str]]
    thestack_partition: dict[str, float]
    l3_prompts: int = Field(default=500, gt=0)
    l3_thestack_negatives: int = Field(default=10000, gt=0)

    @model_validator(mode="after")
    def _partition(self) -> NegativesConfig:
        """Checks the shares of ``thestack_partition``.

        Returns:
            The configuration itself.

        Raises:
            ValueError: If a share is not positive, the shares do not sum to 1, or ``l1_test`` or
                ``dev`` is missing.
        """
        total = sum(self.thestack_partition.values())
        if abs(total - 1.0) > _SUM_TOLERANCE or any(
            v <= 0 for v in self.thestack_partition.values()
        ):
            raise ValueError(f"thestack_partition must be positive and sum to 1, got {total}")
        missing = {"l1_test", "dev"} - set(self.thestack_partition)
        if missing:
            raise ValueError(f"thestack_partition misses {sorted(missing)}")
        return self


class MethodConfig(_Frozen):
    """Static configuration of a method (``configs/method/*.yaml``).

    Attributes:
        name: Name of the method; it must match the key in ``methods_catalog``.
        env: Python environment of the worker of the method (key of ``envs``).
        family: Family of the method (logits, prompt or post-hoc).
        submodule: Submodule of the original code.
        patched_dir: Patched copy of the code.
        worker_timeout_s: Timeout of the worker, in seconds.
        patched_subdir: Subfolder of the patched copy to put in ``PYTHONPATH`` (from the audit,
            SPEC §9.0).
        supported_languages: Supported languages; the others are ``NOT_APPLICABLE``.
        default_hparams: Default configuration (protocol names), used until the HPO.
    """

    name: str
    env: str
    family: MethodFamily
    submodule: str
    patched_dir: str
    worker_timeout_s: int = Field(gt=0)
    patched_subdir: str = ""
    supported_languages: list[Language] | None = None
    default_hparams: dict[str, Any] = Field(default_factory=dict)


class PartitionSpec(_Frozen):
    """SLURM partition (cluster_info §4).

    Attributes:
        gpu: Kind of GPU of the partition.
        qos: Quality of service, if any.
        max_time_min: Time limit, in minutes.
        usable: Whether the benchmark can use it.
        note: Free note for the reader of the configuration (not used by the code).
    """

    gpu: Literal["nvidia", "amd", "none"]
    qos: str | None
    max_time_min: int = Field(gt=0)
    usable: bool
    note: str = ""


class SlurmConfig(_Frozen):
    """Account, partitions and time margin (``configs/slurm/partitions.yaml``).

    Attributes:
        account: SLURM account charged for the jobs.
        partitions: Partition name → its limits and usability.
        timeout_target_fraction: Largest fraction of the time limit of the partition that the time
            limit of a profile may take.
    """

    account: str
    partitions: dict[str, PartitionSpec]
    timeout_target_fraction: float = Field(gt=0, le=1)


class ClusterProfile(_Frozen):
    """Execution profile (``configs/cluster/*.yaml``).

    Attributes:
        name: Name of the profile (file name in ``configs/cluster/``, for example ``slurm_gpu``).
        kind: Local or SLURM execution.
        partition: SLURM partition of the jobs, if any.
        account: SLURM account of the jobs, if different from the default one.
        qos: Quality of service, if any.
        gres: Generic resources requested (GPU), if any.
        cpus_per_task: CPUs requested for each job (``--cpus-per-task``).
        mem_gb: Memory requested for each job, in GB.
        timeout_min: Time limit, in minutes, if any.
        provisional: Whether the profile is provisional.
        setup: Commands run at the start of every SLURM job of the profile (for example
            ``module load``).
    """

    name: str
    kind: Literal["local", "slurm"]
    partition: str | None = None
    account: str | None = None
    qos: str | None = None
    gres: str | None = None
    cpus_per_task: int = Field(gt=0)
    mem_gb: int = Field(gt=0)
    timeout_min: int | None = Field(default=None, gt=0)
    provisional: bool = False
    setup: list[str] = Field(default_factory=list)

    @property
    def requests_gpu(self) -> bool:
        """``True`` if the profile requests a GPU through ``gres``."""
        return self.gres is not None and "gpu" in self.gres


class ResourceRules(_Frozen):
    """Rules of the ``ResourcePolicy`` (``configs/resources/default.yaml``).

    Attributes:
        gpu_stages: Stages that run on GPU.
        gpu_methods_by_stage: Stage → method → whether it runs on GPU.
        gpu_attack_groups: Attacks or attack groups that run on GPU.
        profiles: Class of resources → execution profile.
    """

    gpu_stages: list[str]
    gpu_methods_by_stage: dict[str, dict[str, bool]]
    gpu_attack_groups: list[str]
    profiles: dict[Literal["CPU", "GPU_NVIDIA"], str]


class PromptConfig(_Frozen):
    """Prompts of the generation (``configs/prompt/default.yaml``, ADR-006).

    Attributes:
        system_prompt_file: Text file with the system prompt of the generation.
        system_prompt_sha256: Expected sha256 of the system prompt.
        template_dir: Folder of the prompt templates.
    """

    system_prompt_file: Path
    system_prompt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    template_dir: Path


class EvalPlusConfig(_Frozen):
    """Parameters of EvalPlus (default values of EvalPlus 0.3.1).

    Attributes:
        min_time_limit: Minimum time limit of a test, in seconds.
        gt_time_limit_factor: Factor applied to the time of the ground truth.
    """

    min_time_limit: float = Field(gt=0)
    gt_time_limit_factor: float = Field(gt=0)


class ExecutionConfig(_Frozen):
    """Test execution in the sandbox (``configs/execution/default.yaml``, SPEC §11, ADR-001).

    Attributes:
        sandbox: ``apptainer`` on the cluster, ``local`` (plain subprocesses) for tests on a PC.
        image_dir: Sandbox image in folder format, extracted from ``image_sif``.
        image_sif: Sandbox image in ``.sif`` format.
        network_none: Whether the network is disabled.
        node_local: Whether the image and the work folders are on the local disk of the node.
        apptainer_module: Module that provides Apptainer.
        sources: Sources of the samples to execute.
        timeouts_s: Language → time limit of the execution of a sample, in seconds.
        compile_timeout_s: Time limit of the compilation of a sample, in seconds.
        mem_mb: Language → virtual memory limit per sample, in MB; ``None`` means no limit per
            process (the JVM and V8 reserve address space far beyond the real use).
        groundtruth_timeout_s: Time limit of the ground truth, in seconds.
        max_workers: Maximum parallel workers, if set.
        canonical_repeats: Repetitions of the canonical solutions.
        stderr_tail_chars: Characters of standard error kept.
        evalplus: Time limits passed to EvalPlus for the Python tests.
    """

    sandbox: Literal["apptainer", "local"]
    image_dir: Path
    image_sif: Path
    network_none: bool = True
    node_local: bool = True
    apptainer_module: str
    sources: list[
        Literal["canonical", "llm_baseline", "llm_watermarked", "baseline_twin", "attacked"]
    ]
    timeouts_s: dict[str, float]
    compile_timeout_s: float = Field(gt=0)
    mem_mb: dict[str, int | None]
    groundtruth_timeout_s: float = Field(gt=0)
    max_workers: int | None = Field(default=None, gt=0)
    canonical_repeats: int = Field(default=1, gt=0)
    stderr_tail_chars: int = Field(gt=0)
    evalplus: EvalPlusConfig

    @model_validator(mode="after")
    def _languages(self) -> ExecutionConfig:
        """Checks that ``timeouts_s`` and ``mem_mb`` cover every language.

        Returns:
            The configuration itself.

        Raises:
            ValueError: If a language is missing from one of the two tables.
        """
        expected = {str(x) for x in Language}
        for name, table in (("timeouts_s", self.timeouts_s), ("mem_mb", self.mem_mb)):
            missing = sorted(expected - set(table))
            if missing:
                raise ValueError(f"execution.{name} is missing languages {missing}")
        return self


class DetectionConfig(_Frozen):
    """Calibration of the thresholds (SPEC §13.2).

    Attributes:
        target_fpr: Target false positive rate.
        min_negatives: Number of negatives below which a calibration is underpowered.
        n_bootstrap: Bootstrap resamples (SPEC §13.6).
        allow_provisional_test: Whether metrics on test with provisional thresholds are allowed;
            forbidden except for the smoke test (decision of the user of 9 October 2026).
        threshold_levels: Levels of the thresholds used by ``metrics`` (by default the levels of
            the configuration). On the L1 test split the final thresholds ``[L1, L2]`` are used
            (ADR-013).
    """

    target_fpr: float = Field(gt=0, lt=1)
    min_negatives: int = Field(gt=0)
    n_bootstrap: int = Field(default=1000, gt=0)
    allow_provisional_test: bool = False
    threshold_levels: list[Level] | None = None


class HpoConfig(_Frozen):
    """Selection of the hyperparameters (SPEC §14).

    Attributes:
        use_selected: Whether the selected configuration is used.
        max_pass1_drop_pp: Maximum drop of Pass@1 allowed, in percentage points.
        grid: Sweep (Milestone 8): method whose grid ``configs/hpo/<method>.yaml`` is expanded
            into the cells (``Cell.config_hash``).
        part: Part of the sweep (trajectories of PromptMark, ADR-009).
        points: Subset of the points of the sweep (``config_hash`` of the grid): only these
            cells; a hash that is not in the grid stops the planning. ``None`` means all the
            points. Used in the round on dev of phase P4 of ``PIPELINE_metodo.md`` (the
            specification of the MultiMark library): imperceptibility only for the ablations,
            decision of the user of 23 November 2026.
        allow_frozen_override: Whether a frozen method may be recalibrated or chosen again
            (ADR-013); only as a deviation recorded in ``docs/deviations.md``.
    """

    use_selected: bool
    max_pass1_drop_pp: float = Field(ge=0)
    grid: str | None = None
    part: Literal["all", "trajectories", "candidates"] = "all"
    points: list[str] | None = None
    allow_frozen_override: bool = False


class ExperimentConfig(_Frozen):
    """Complete and validated configuration of a run.

    Attributes:
        global_seed: Global seed; it must be ``LOCKED_GLOBAL_SEED``.
        stage: Name of the pipeline stage to run.
        methods: Names of the methods whose cells are planned.
        models: Identifiers of the generator models whose cells are planned.
        languages: Languages whose cells are planned.
        levels: Data levels (L1, L2, L3) whose cells are planned.
        splits: Splits (``dev``, ``test``) whose cells are planned.
        attacks: IDs of the attacks whose cells are planned (for example ``T1.4``).
        attack_points: Subset of the points of the attacks (``attack_params_hash``; phase P6 of
            ``PIPELINE_metodo.md``, decision of the user of 24 November 2026). An attack of
            ``attacks`` with at least one point in this list keeps only those points, one without
            points in the list keeps them all; a hash that is not a point of an attack of
            ``attacks`` stops the planning. ``None`` means all the points (the earlier
            behaviour).
        posthoc_datasets: Post-hoc methods: only the baseline samples of these datasets (P6: L3 =
            ClassEval only, decision of the user of 24 November 2026). ``None`` means all (the
            earlier behaviour).
        force: Whether existing artifacts are recomputed.
        log_level: Logging level, stored in upper case.
        paths: Root folders of repository, data, artifacts and caches.
        envs: Name → Python environment.
        cluster: Execution profile.
        slurm: SLURM account and partitions.
        resources: Rules that choose the execution profile of each stage and method.
        decoding: Name → decoding parameters.
        models_catalog: Model id → model.
        datasets: Dataset name → files, folders and expected rows.
        methods_catalog: Name → method configuration.
        detection: Calibration of the thresholds.
        hpo: Selection of the hyperparameters.
        split: Rules of the dev/test split of the problems.
        negatives: Sources and sizes of the human negatives.
        prompt: System prompt and templates of the generation.
        execution: Sandbox, time and memory limits of the test execution.
    """

    global_seed: int
    stage: str
    methods: list[str]
    models: list[str]
    languages: list[Language]
    levels: list[Level]
    splits: list[Split]
    attacks: list[str]
    attack_points: list[str] | None = None
    posthoc_datasets: list[str] | None = None
    force: bool
    log_level: str = "INFO"
    paths: PathsConfig
    envs: dict[str, EnvSpec]
    cluster: ClusterProfile
    slurm: SlurmConfig
    resources: ResourceRules
    decoding: dict[str, DecodingConfig]
    models_catalog: dict[str, ModelSpec]
    datasets: dict[str, DatasetSpec]
    methods_catalog: dict[str, MethodConfig]
    detection: DetectionConfig
    hpo: HpoConfig
    split: SplitConfig
    negatives: NegativesConfig
    prompt: PromptConfig
    execution: ExecutionConfig

    @field_validator("global_seed")
    @classmethod
    def _locked_seed(cls, value: int) -> int:
        """Checks that the global seed is the locked one (cluster_info §10).

        Args:
            value: Global seed of the configuration.

        Returns:
            The seed.

        Raises:
            ValueError: If it differs from ``LOCKED_GLOBAL_SEED``.
        """
        if value != LOCKED_GLOBAL_SEED:
            raise ValueError(
                f"global_seed is locked to {LOCKED_GLOBAL_SEED} (cluster_info §10), got {value}"
            )
        return value

    @field_validator("log_level")
    @classmethod
    def _level(cls, value: str) -> str:
        """Checks the logging level.

        Args:
            value: Logging level of the configuration.

        Returns:
            The level in upper case.

        Raises:
            ValueError: If it is not one of ``DEBUG``, ``INFO``, ``WARNING``, ``ERROR``.
        """
        if value.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ValueError(f"invalid log_level {value!r}")
        return value.upper()

    @model_validator(mode="after")
    def _cross_checks(self) -> ExperimentConfig:
        """Checks that methods, environments and models agree with their catalogs.

        Returns:
            The configuration itself.

        Raises:
            ValueError: If a method is unknown or has no configuration, a catalog key differs
                from the name inside, a method uses an unknown environment, ``bench-core`` is
                missing from ``envs``, or a model has no configuration.
        """
        unknown = sorted(set(self.methods) - KNOWN_METHODS)
        if unknown:
            raise ValueError(f"unknown methods {unknown}; known: {sorted(KNOWN_METHODS)}")
        missing = sorted(set(self.methods) - set(self.methods_catalog))
        if missing:
            raise ValueError(f"methods without configs/method/*.yaml: {missing}")
        for name, method in self.methods_catalog.items():
            if method.name != name:
                raise ValueError(f"method config key '{name}' != name '{method.name}'")
            if method.env not in self.envs:
                raise ValueError(f"method '{name}': env '{method.env}' not in envs")
        if "bench-core" not in self.envs:
            raise ValueError("envs must contain 'bench-core'")
        missing_models = sorted(set(self.models) - set(self.models_catalog))
        if missing_models:
            raise ValueError(f"models without configs/model/*.yaml: {missing_models}")
        for key, model in self.models_catalog.items():
            if model.model_id != key:
                raise ValueError(f"model config key '{key}' != model_id '{model.model_id}'")
        return self
