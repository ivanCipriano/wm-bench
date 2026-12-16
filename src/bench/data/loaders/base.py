"""Interface of the loaders and common reading utilities (SPEC §7.4).

The loaders read the local files of §8 of cluster_info, check schema and counts and return
``Problem`` and ``CodeSample`` with ``split=None``: the split is assigned by ``ProblemSplitter``
(I4).
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd

from bench.config.schema import DatasetSpec
from bench.domain.enums import Language, Level, Source
from bench.domain.errors import DataError
from bench.domain.ids import sample_id
from bench.domain.models import CodeSample, Problem
from bench.lang.parsers import ParserService, default_parsers


def normalize_newlines(code: str) -> str:
    """Converts the line endings to Unix: some datasets (e.g. MBPP) contain ``\\r\\n`` (ADR-004).

    Args:
        code: Code.

    Returns:
        The code with ``\\n`` line endings.
    """
    return code.replace("\r\n", "\n").replace("\r", "\n")


def read_jsonl(path: Path, required: Sequence[str]) -> list[dict[str, Any]]:
    """Reads a JSONL file and checks that each row has the required fields.

    Empty lines are skipped.

    Args:
        path: File to read.
        required: Required fields.

    Returns:
        The rows.

    Raises:
        DataError: If the file is missing or a row lacks a required field.
    """
    if not path.is_file():
        raise DataError(f"file not found: {path}")
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in required if k not in row]
            if missing:
                raise DataError(f"{path}:{number}: missing fields {missing}; found {sorted(row)}")
            rows.append(row)
    return rows


def read_parquet(path: Path, required: Sequence[str]) -> pd.DataFrame:
    """Reads only the required columns of a Parquet file, checking that they exist.

    Args:
        path: File to read.
        required: Required columns.

    Returns:
        The table with the required columns.

    Raises:
        DataError: If the file is missing or a required column is not there.
    """
    if not path.is_file():
        raise DataError(f"file not found: {path}")
    import pyarrow.parquet as pq

    columns = pq.ParquetFile(path).schema_arrow.names
    missing = [c for c in required if c not in columns]
    if missing:
        raise DataError(f"{path}: missing columns {missing}; found {columns}")
    return pd.read_parquet(path, columns=list(required))


def check_rows(spec: DatasetSpec, role: str, actual: int) -> None:
    """Compares the rows read with those expected by the configuration (if declared).

    Args:
        spec: Configuration of the dataset.
        role: Role of the file in ``expected_rows``.
        actual: Number of rows read.

    Raises:
        DataError: If the number of rows is different.
    """
    expected = spec.expected_rows.get(role)
    if expected is not None and actual != expected:
        raise DataError(f"{spec.name}/{role}: {actual} rows, expected {expected}")


def parse_task_number(task_id: str, prefix: str) -> int:
    """Returns the number of a ``task_id`` of the form ``"<prefix>/<n>"``.

    Args:
        task_id: Task identifier.
        prefix: Expected prefix.

    Returns:
        The number.

    Raises:
        DataError: If the prefix or the number are not the expected ones.
    """
    head, _, tail = str(task_id).partition("/")
    if head != prefix or not tail.isdigit():
        raise DataError(f"unexpected task_id {task_id!r} (expected '{prefix}/<n>')")
    return int(tail)


def human_sample(
    *,
    problem_key: str,
    dataset: str,
    language: Language,
    level: Level,
    code: str,
    contamination_risk: bool,
    sample_index: int | None = None,
) -> CodeSample:
    """Builds a human negative with the ``split`` still to assign.

    Args:
        problem_key: Key of the problem.
        dataset: Dataset.
        language: Language.
        level: Level.
        code: Code; its line endings are normalized.
        contamination_risk: Contamination flag of the dataset.
        sample_index: Distinguishes several negatives of the same problem (CodeNet: 5 per
            language); without an index the ``sample_id`` is the usual one (L1).

    Returns:
        The sample.
    """
    return CodeSample(
        sample_id=sample_id(
            source=Source.HUMAN,
            problem_key=problem_key,
            language=language,
            sample_index=sample_index,
        ),
        problem_key=problem_key,
        dataset=dataset,
        language=language,
        level=level,
        split=None,
        source=Source.HUMAN,
        model_id=None,
        method=None,
        config_hash=None,
        key_id=None,
        sample_index=sample_index,
        seed=None,
        raw_output=None,
        code=normalize_newlines(code),
        extraction_ok=True,
        embed_status=None,
        expected_message=None,
        parent_id=None,
        attack_id=None,
        attack_params_hash=None,
        attack_status=None,
        contamination_risk=contamination_risk,
    )


def unique_keys(items: Iterable[Problem | CodeSample], what: str) -> None:
    """Checks that the ``problem_key`` values are unique.

    Args:
        items: Problems or samples.
        what: Description of the collection, for the message.

    Raises:
        DataError: If a key appears more than once.
    """
    seen: set[str] = set()
    for item in items:
        if item.problem_key in seen:
            raise DataError(f"duplicate problem_key {item.problem_key} in {what}")
        seen.add(item.problem_key)


class DatasetLoader(ABC):
    """Loader of a dataset (Strategy).

    Attributes:
        name: Name of the dataset.
        levels: Levels of the dataset.
        languages: Supported languages.
        contamination_risk: Contamination flag of the dataset.
        spec: Configuration of the dataset (files by role, expected rows).
        parsers: Parser service for counting the lines.
    """

    name: ClassVar[str]
    levels: ClassVar[frozenset[Level]]
    languages: ClassVar[frozenset[Language]]
    contamination_risk: ClassVar[bool]

    def __init__(self, spec: DatasetSpec, parsers: ParserService | None = None) -> None:
        """Initializes the loader.

        Args:
            spec: Configuration of the dataset (files by role, expected rows).
            parsers: Parser service for counting the lines; ``None`` uses the default one.
        """
        self.spec = spec
        self.parsers = parsers or default_parsers()

    def _check_language(self, language: Language) -> Language:
        """Checks that a language is supported by the dataset.

        Args:
            language: Language.

        Returns:
            The language as a ``Language``.

        Raises:
            DataError: If the language is not supported.
        """
        lang = Language(language)
        if lang not in self.languages:
            raise DataError(
                f"{self.name}: language {lang} not supported ({sorted(self.languages)})"
            )
        return lang

    @abstractmethod
    def load_problems(self, language: Language) -> list[Problem]:
        """Loads the problems of the dataset in a language (``split=None``).

        Args:
            language: Language.

        Returns:
            The problems.
        """

    @abstractmethod
    def load_human_negatives(self, language: Language) -> list[CodeSample]:
        """Loads the native human negatives of the dataset in a language (``split=None``).

        Args:
            language: Language.

        Returns:
            The human negatives.
        """
