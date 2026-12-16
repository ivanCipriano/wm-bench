"""Choice of resources and consistency of the SLURM profiles (SPEC §16.3, cluster_info §4).

``ResourcePolicy`` decides whether a ``(stage, method, attack)`` runs on CPU or on an NVIDIA
GPU, and which execution profile it uses; ``validate_profile`` rejects inconsistent profiles
(GPU on AMD partitions, wrong account or QoS, time limit over the limit of the partition).

Attributes:
    SAME_RESOURCES_AS: Stages that follow the resource rules of another stage. The stages of
        the negative control of the attacks (D34) and of the second key of T3.1 (ADR-014 §3) use
        the rules of the corresponding stage.
    METHOD_GENERATOR_ATTACKS: Attacks that use the generator of the method (T3.1); they get the
        resources of the ``watermark`` stage of that method (ACW on CPU, the others on GPU).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from bench.config.schema import ClusterProfile, ResourceRules, SlurmConfig
from bench.domain.errors import ConfigError


class ResourceClass(StrEnum):
    """Class of resources needed by a job: CPU only, or an NVIDIA GPU."""

    CPU = "CPU"
    GPU_NVIDIA = "GPU_NVIDIA"


@dataclass(frozen=True)
class ProfileIssue:
    """Problem found in an execution profile.

    Attributes:
        severity: ``"error"`` blocks the use of the profile, ``"warning"`` is only reported.
        message: Description of the problem, starting with the name of the profile.
    """

    severity: Literal["error", "warning"]
    message: str


SAME_RESOURCES_AS = {
    "attack_baseline": "attack",
    "detect_attack_control": "detect",
    "metrics_attack_control": "metrics",
    "detect_k2": "detect",
    "calibrate_k2": "calibrate",
    "freeze_k2": "freeze",
    "metrics_remark": "metrics",
}
METHOD_GENERATOR_ATTACKS = frozenset({"T3.1"})


class ResourcePolicy:
    """Resource policy: class of resources and execution profile of each job.

    Attributes:
        rules: Resource rules (``configs/resources/default.yaml``).
        profiles: Available execution profiles, by name (``configs/cluster/*.yaml``).
        slurm: Account and partitions (``configs/slurm/partitions.yaml``).
    """

    def __init__(
        self, rules: ResourceRules, profiles: dict[str, ClusterProfile], slurm: SlurmConfig
    ) -> None:
        """Initializes the policy.

        Args:
            rules: Resource rules from the configuration.
            profiles: Available execution profiles, by name.
            slurm: Account and partitions of the cluster.
        """
        self.rules = rules
        self.profiles = profiles
        self.slurm = slurm

    def resource_for(
        self, stage: str, method: str | None = None, attack: str | None = None
    ) -> ResourceClass:
        """Returns the class of resources of a stage, possibly for a method or an attack.

        The rules are applied in this order:

        1. stages listed in ``SAME_RESOURCES_AS`` are replaced by their reference stage;
        2. an ``attack`` with an attack of ``METHOD_GENERATOR_ATTACKS`` and a method is treated
           as the ``watermark`` stage of that method;
        3. stages in ``gpu_stages`` run on GPU;
        4. stages in ``gpu_methods_by_stage`` run on GPU or CPU according to the method;
        5. an ``attack`` runs on GPU if its entry of ``gpu_attack_groups`` is the attack itself
           (for example ``T2.2``) or its group, the part before the first dot (for example
           ``T3``);
        6. every other case runs on CPU.

        Args:
            stage: Name of the stage.
            method: Watermarking method, if the stage has one.
            attack: Attack identifier, if the stage has one.

        Returns:
            ``ResourceClass.GPU_NVIDIA`` or ``ResourceClass.CPU``.

        Raises:
            ConfigError: If the rules of the stage depend on the method and ``method`` is
                ``None`` or has no rule.
        """
        stage = SAME_RESOURCES_AS.get(stage, stage)
        if stage == "attack" and attack in METHOD_GENERATOR_ATTACKS and method is not None:
            stage = "watermark"
        if stage in self.rules.gpu_stages:
            return ResourceClass.GPU_NVIDIA
        by_method = self.rules.gpu_methods_by_stage.get(stage)
        if by_method is not None:
            if method is None:
                raise ConfigError(f"stage '{stage}' needs a method to choose resources")
            if method not in by_method:
                raise ConfigError(f"no resource rule for stage '{stage}' and method '{method}'")
            return ResourceClass.GPU_NVIDIA if by_method[method] else ResourceClass.CPU
        if stage == "attack" and attack is not None:
            group = attack.split(".", 1)[0]
            if attack in self.rules.gpu_attack_groups or group in self.rules.gpu_attack_groups:
                return ResourceClass.GPU_NVIDIA
        return ResourceClass.CPU

    def profile_for(self, resource: ResourceClass) -> ClusterProfile:
        """Returns the execution profile of a class of resources, after checking it.

        Args:
            resource: Class of resources.

        Returns:
            The profile named by the rules for ``resource``.

        Raises:
            ConfigError: If the profile does not exist, has blocking errors (see
                ``validate_profile``), or is used for GPU jobs without requesting a GPU.
        """
        name = self.rules.profiles[resource.value]
        if name not in self.profiles:
            raise ConfigError(f"profile '{name}' for {resource} not found")
        profile = self.profiles[name]
        errors = [i.message for i in validate_profile(profile, self.slurm) if i.severity == "error"]
        if resource is ResourceClass.GPU_NVIDIA and not profile.requests_gpu:
            errors.append(f"profile '{name}' is used for GPU jobs but requests no GPU")
        if errors:
            raise ConfigError(f"profile '{name}' rejected: " + "; ".join(errors))
        return profile


def validate_profile(profile: ClusterProfile, slurm: SlurmConfig) -> list[ProfileIssue]:
    """Checks an execution profile against the partitions and the account of the project.

    Local profiles are always valid. For SLURM profiles the errors are: wrong account, unknown
    partition (the check stops there), unusable partition, wrong QoS, GPU requested on a
    partition without NVIDIA GPUs, missing time limit, time limit not below the limit of the
    partition. The warnings are: ``gres`` without a GPU request, no GPU requested on an NVIDIA
    partition, time limit above ``timeout_target_fraction`` of the limit of the partition.

    Args:
        profile: Execution profile to check.
        slurm: Account and partitions of the cluster.

    Returns:
        The problems found, empty if there is none.
    """
    if profile.kind == "local":
        return []
    issues: list[ProfileIssue] = []

    def error(msg: str) -> None:
        """Records a blocking problem of the profile."""
        issues.append(ProfileIssue("error", f"{profile.name}: {msg}"))

    def warning(msg: str) -> None:
        """Records a non-blocking problem of the profile."""
        issues.append(ProfileIssue("warning", f"{profile.name}: {msg}"))

    if profile.account != slurm.account:
        error(f"account '{profile.account}' != '{slurm.account}'")
    if profile.partition is None or profile.partition not in slurm.partitions:
        error(f"unknown partition '{profile.partition}'")
        return issues
    part = slurm.partitions[profile.partition]
    if not part.usable:
        error(f"partition '{profile.partition}' is not usable ({part.note or 'no QoS'})")
    if part.qos is None or profile.qos != part.qos:
        error(f"qos '{profile.qos}' != '{part.qos}' for partition '{profile.partition}'")
    if profile.requests_gpu and part.gpu != "nvidia":
        error(f"GPU requested on partition '{profile.partition}' ({part.gpu}): torch is CUDA-only")
    if not profile.requests_gpu and profile.gres is not None:
        warning(f"non-GPU gres '{profile.gres}'")
    if part.gpu == "nvidia" and not profile.requests_gpu:
        warning(f"partition '{profile.partition}' has NVIDIA GPUs but the profile requests none")
    if profile.timeout_min is None:
        error("timeout_min is required for SLURM profiles")
    elif profile.timeout_min >= part.max_time_min:
        error(f"timeout_min {profile.timeout_min} >= partition limit {part.max_time_min}")
    elif profile.timeout_min > slurm.timeout_target_fraction * part.max_time_min:
        warning(
            f"timeout_min {profile.timeout_min} above {slurm.timeout_target_fraction:.0%} "
            f"of the limit {part.max_time_min}"
        )
    return issues
