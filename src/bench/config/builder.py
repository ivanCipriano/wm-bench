"""Validated, immutable construction of ``ExperimentConfig`` (Builder, SPEC §6).

Two equivalent entry points:

- from Hydra: ``ExperimentBuilder.from_hydra(cfg)`` (CLI) or ``compose_config(overrides)``;
- from code: ``ExperimentBuilder.from_dict(d).with_stage("...").with_methods([...]).build()``.

Importing the module registers the OmegaConf resolver ``wmb_repo`` (once), which
``configs/paths/local.yaml`` uses for the root of the repository.

Attributes:
    REPO_ENV_VAR: Environment variable that, when set, gives the root of the repository.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf
from pydantic import ValidationError

from bench.config.schema import ExperimentConfig
from bench.domain.errors import ConfigError

REPO_ENV_VAR = "WMB_REPO"


def repo_root() -> Path:
    """Returns the root of the repository.

    The root is ``$WMB_REPO`` when it is set, otherwise it is derived from the location of the
    package.

    Returns:
        The root of the repository.

    Raises:
        ConfigError: If the root does not contain ``configs/config.yaml``.
    """
    env = os.environ.get(REPO_ENV_VAR)
    root = Path(env) if env else Path(__file__).resolve().parents[3]
    if not (root / "configs" / "config.yaml").is_file():
        raise ConfigError(f"configs/config.yaml not found under {root}; set ${REPO_ENV_VAR}")
    return root


if not OmegaConf.has_resolver("wmb_repo"):
    OmegaConf.register_new_resolver("wmb_repo", lambda: str(repo_root()))


def config_dir() -> Path:
    """Returns the ``configs/`` folder of the repository."""
    return repo_root() / "configs"


def compose_config(overrides: Sequence[str] = (), config_name: str = "config") -> DictConfig:
    """Composes the Hydra configuration outside ``@hydra.main`` (doctor, tests, notebooks).

    Args:
        overrides: Hydra overrides.
        config_name: Name of the primary configuration in ``configs/``.

    Returns:
        The composed configuration, with interpolations not yet resolved.

    Raises:
        ConfigError: If an override is not valid. When some overrides contain whitespace, the
            message suggests that two arguments were pasted with a non-breaking space.
    """
    from hydra.errors import HydraException

    GlobalHydra.instance().clear()
    try:
        with initialize_config_dir(config_dir=str(config_dir()), version_base="1.3"):
            return compose(config_name=config_name, overrides=list(overrides))
    except HydraException as exc:
        spaced = [o for o in overrides if any(ch.isspace() for ch in o)]
        hint = ""
        if spaced:
            hint = (
                f"; these overrides contain spaces: {spaced!r}. Usually two arguments were "
                "pasted with a non-breaking space between them: retype the spaces by hand"
            )
        raise ConfigError(f"invalid Hydra override(s) {list(overrides)!r}: {exc}{hint}") from exc


def _format_validation_error(exc: ValidationError) -> str:
    """Formats a Pydantic validation error with one line per invalid field.

    Args:
        exc: Validation error.

    Returns:
        The message, starting with ``invalid configuration:``.
    """
    lines = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"]) or "<root>"
        lines.append(f"  {loc}: {err['msg']}")
    return "invalid configuration:\n" + "\n".join(lines)


class ExperimentBuilder:
    """Builder of ``ExperimentConfig``.

    The ``with_*`` methods change a private copy of the data and return the builder itself, so
    calls can be chained; ``build`` validates the result.
    """

    def __init__(self, data: dict[str, Any]) -> None:
        """Initializes the builder with a deep copy of the data.

        Args:
            data: Configuration as a dictionary (already resolved, without interpolations).
        """
        self._data = copy.deepcopy(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentBuilder:
        """Returns a builder for a dictionary.

        Args:
            data: Configuration as a dictionary (already resolved).

        Returns:
            The builder.
        """
        return cls(data)

    @classmethod
    def from_hydra(cls, cfg: DictConfig) -> ExperimentBuilder:
        """Returns a builder for a Hydra ``DictConfig``, resolving its interpolations.

        Any exception of OmegaConf is turned into ``ConfigError``, because OmegaConf raises
        different types depending on the problem.

        Args:
            cfg: Hydra configuration.

        Returns:
            The builder.

        Raises:
            ConfigError: If a mandatory value (``???``) is missing or an interpolation fails.
        """
        try:
            container = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        except Exception as exc:
            raise ConfigError(f"cannot resolve configuration: {exc}") from exc
        return cls(cast(dict[str, Any], container))

    def with_overrides(self, **values: Any) -> ExperimentBuilder:
        """Sets top-level fields.

        Args:
            **values: Fields and their values (deep-copied).

        Returns:
            The builder itself.
        """
        self._data.update(copy.deepcopy(values))
        return self

    def with_stage(self, stage: str) -> ExperimentBuilder:
        """Sets the stage.

        Args:
            stage: Name of the stage.

        Returns:
            The builder itself.
        """
        return self.with_overrides(stage=stage)

    def with_methods(self, methods: Iterable[str]) -> ExperimentBuilder:
        """Sets the methods.

        Args:
            methods: Names of the methods.

        Returns:
            The builder itself.
        """
        return self.with_overrides(methods=list(methods))

    def with_models(self, models: Iterable[str]) -> ExperimentBuilder:
        """Sets the models.

        Args:
            models: Identifiers of the models.

        Returns:
            The builder itself.
        """
        return self.with_overrides(models=list(models))

    def with_paths(self, **paths: str | Path) -> ExperimentBuilder:
        """Replaces some roots of the paths (for example ``artifacts`` in the tests).

        Args:
            **paths: Path keys and their new values; the other keys are kept.

        Returns:
            The builder itself.
        """
        current = dict(self._data.get("paths", {}))
        current.update({k: str(v) for k, v in paths.items()})
        self._data["paths"] = current
        return self

    def build(self) -> ExperimentConfig:
        """Validates the data and returns the immutable configuration.

        Returns:
            The validated configuration.

        Raises:
            ConfigError: If the configuration is not valid (the message lists every error).
        """
        try:
            return ExperimentConfig.model_validate(self._data)
        except ValidationError as exc:
            raise ConfigError(_format_validation_error(exc)) from exc


def load_experiment(overrides: Sequence[str] = ()) -> ExperimentConfig:
    """Composes and validates the configuration with the given Hydra overrides.

    Args:
        overrides: Hydra overrides.

    Returns:
        The validated configuration.

    Raises:
        ConfigError: If an override is not valid, a value is missing or the configuration is
            not valid.
    """
    return ExperimentBuilder.from_hydra(compose_config(overrides)).build()
