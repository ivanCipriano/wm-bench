"""CodeNet problems excluded from the selection of M9 (``configs/dataset/codenet_excluded.yaml``).

The three problems of the oracle of MCGMark on long code (decision of the user of 7 October
2026) serve only to check the integration: the selection of the 250 problems must exclude them
(``check_not_excluded``), so they enter no metric and no HPO.

Attributes:
    USES: Allowed uses of an excluded problem.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import yaml

from bench.domain.errors import ConfigError, DataError

USES = frozenset({"oracle_mcgmark"})


def load_excluded(path: Path, prefix: str = "codenet/p") -> dict[str, str]:
    """Loads the excluded problems from the versioned file.

    Args:
        path: YAML file with the list ``excluded``.
        prefix: Expected start of the keys (``classeval/ClassEval_`` for the excluded classes of
            ClassEval, same file format).

    Returns:
        ``problem_key`` → use.

    Raises:
        ConfigError: If the file is malformed, a key is invalid or repeated, a use is unknown,
            or a reason is missing.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = data.get("excluded")
    if not isinstance(entries, list):
        raise ConfigError(f"{path}: 'excluded' must be a list")
    result: dict[str, str] = {}
    for entry in entries:
        key, use = entry.get("problem_key"), entry.get("use")
        if not isinstance(key, str) or not key.startswith(prefix):
            raise ConfigError(f"{path}: invalid problem_key {key!r}")
        if use not in USES:
            raise ConfigError(f"{path}: unknown use {use!r} for {key}")
        if not entry.get("reason"):
            raise ConfigError(f"{path}: missing reason for {key}")
        if key in result:
            raise ConfigError(f"{path}: duplicate {key}")
        result[key] = use
    return result


def check_not_excluded(
    problem_keys: Iterable[str], excluded: dict[str, str], what: str = "CodeNet"
) -> None:
    """Checks that no selected problem is excluded.

    To be called in the selection of M9 and in the ClassEval loader (M13).

    Args:
        problem_keys: Selected keys.
        excluded: Excluded keys, from ``load_excluded``.
        what: Name of the dataset, for the message.

    Raises:
        DataError: If a selected problem is excluded.
    """
    clash = sorted(set(problem_keys) & set(excluded))
    if clash:
        raise DataError(f"excluded {what} problems selected: {clash}")
