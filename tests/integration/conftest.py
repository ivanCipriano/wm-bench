"""Fixtures of the integration tests on the real data (marker ``data``).

Configuration: ``paths=$WMB_TEST_PATHS`` (default ``cluster``). If the data are missing the test
is skipped, unless ``WMB_REQUIRE_DATA=1`` (to be set on the cluster): then it fails.
``WMB_TEST_LANGUAGES`` (for example ``python,java``) limits the languages that are checked; on
the cluster it must not be set, so that all four are checked.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from bench.config.builder import load_experiment
from bench.config.schema import ExperimentConfig
from bench.domain.enums import Language


def require(path: Path, what: str) -> None:
    """Skips the test (or fails it with ``WMB_REQUIRE_DATA=1``) if ``path`` does not exist.

    Args:
        path: Path that the test needs.
        what: Description of the path, used in the message.
    """
    if path.exists():
        return
    message = f"{what} not found: {path}"
    if os.environ.get("WMB_REQUIRE_DATA") == "1":
        pytest.fail(message)
    pytest.skip(message)


@pytest.fixture(scope="session")
def data_cfg() -> ExperimentConfig:
    """Loads the real configuration, shared by the whole session.

    The overrides are ``paths=$WMB_TEST_PATHS`` (default ``cluster``), ``stage=prepare_data``
    and ``levels=[L1]``.

    Returns:
        The experiment configuration.
    """
    paths = os.environ.get("WMB_TEST_PATHS", "cluster")
    return load_experiment([f"paths={paths}", "stage=prepare_data", "levels=[L1]"])


def languages_under_test() -> tuple[Language, ...]:
    """Returns the languages to check, from ``WMB_TEST_LANGUAGES``.

    Returns:
        The comma-separated languages of ``WMB_TEST_LANGUAGES``, or all four languages when the
        variable is unset or empty.
    """
    raw = os.environ.get("WMB_TEST_LANGUAGES")
    if not raw:
        return tuple(Language)
    return tuple(Language(x.strip()) for x in raw.split(",") if x.strip())
