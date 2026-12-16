"""Shared fixtures and helpers of the test suite.

Attributes:
    REPO_ROOT: Root of the repository.
    SEED_VECTORS: Expected values of ``derive_seed``, fixed once and for all (SPEC §21.3), as
        pairs of parts and expected seed. They must be the same in every Python version (3.9,
        3.10, 3.11) and in every environment.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from bench.config.schema import ExperimentConfig
    from bench.doctor import CommandResult

REPO_ROOT = Path(__file__).resolve().parent.parent

SEED_VECTORS: list[tuple[list[Any], int]] = [
    ([20261001, "split", "humaneval/0"], 614248956),
    ([20261001, "gen", "qwen25_coder_7b", "mbpp/17", "python"], 351847650),
    ([20261001, "wm-key", "sweet", "k1"], 1371034547),
    ([20261001, "mcgmark-msg", "humaneval/42", "java", "deepseek_coder_6p7b", 3], 84821436),
    ([], 1616749724),
    (["àèì", None, 1.5], 1553620446),
]


@pytest.fixture
def repo_root() -> Path:
    """Returns the root of the repository.

    Returns:
        ``REPO_ROOT``.
    """
    return REPO_ROOT


@pytest.fixture
def local_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Returns a temporary root for ``paths=local`` and points ``WMB_LOCAL_ROOT`` to it.

    The root holds the artifacts, the temporary files, the datasets and the HF cache. The
    directory itself is not created.

    Args:
        tmp_path: Temporary directory of the test, from pytest.
        monkeypatch: Pytest fixture used to set the environment variable.

    Returns:
        The path ``tmp_path / "wmb"``.
    """
    root = tmp_path / "wmb"
    monkeypatch.setenv("WMB_LOCAL_ROOT", str(root))
    return root


@pytest.fixture
def cfg(local_root: Path) -> ExperimentConfig:
    """Loads the real configuration of ``configs/`` with ``paths=local`` under a temporary root.

    The overrides are ``paths=local`` and ``stage=selftest``.

    Args:
        local_root: Temporary root from the ``local_root`` fixture.

    Returns:
        The experiment configuration.
    """
    from bench.config.builder import load_experiment

    return load_experiment(["paths=local", "stage=selftest"])


def rebuild(cfg: ExperimentConfig, **overrides: Any) -> ExperimentConfig:
    """Rebuilds a configuration with some top-level fields replaced.

    The configuration is dumped to JSON-compatible data, updated with ``overrides`` and built
    again with ``ExperimentBuilder``, so the new values are validated.

    Args:
        cfg: Configuration to start from.
        **overrides: Top-level fields to replace, with their new values.

    Returns:
        The rebuilt configuration.
    """
    from bench.config.builder import ExperimentBuilder

    data = cfg.model_dump(mode="json")
    data.update(overrides)
    return ExperimentBuilder.from_dict(data).build()


@dataclass
class FakeRunner:
    """Fake command runner for the doctor, which answers by prefix of the command.

    Attributes:
        responses: Canned results, keyed by prefix of the command.
        calls: Commands received so far, in order.
        fallback: Optional function called when no prefix matches; it may return ``None``.
    """

    responses: dict[tuple[str, ...], CommandResult] = field(default_factory=dict)
    calls: list[tuple[str, ...]] = field(default_factory=list)
    fallback: Callable[[tuple[str, ...]], CommandResult | None] | None = None

    def __call__(
        self,
        cmd: Sequence[str],
        timeout: float,
        env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
    ) -> CommandResult:
        """Records a command and returns the fake result for it.

        The longest prefix of ``responses`` that matches the command wins. If none matches,
        ``fallback`` is tried; if it is missing or returns ``None``, the result has return code
        127.

        Args:
            cmd: Command and its arguments.
            timeout: Timeout of the command; ignored.
            env: Environment of the command; ignored.
            cwd: Working directory of the command; ignored.

        Returns:
            The matching canned result, the result of ``fallback``, or a result with return
            code 127 and an error message on stderr.
        """
        from bench.doctor import CommandResult

        key = tuple(cmd)
        self.calls.append(key)
        for prefix in sorted(self.responses, key=len, reverse=True):
            if key[: len(prefix)] == prefix:
                return self.responses[prefix]
        if self.fallback is not None:
            result = self.fallback(key)
            if result is not None:
                return result
        return CommandResult(127, "", f"no fake response for {key}")
