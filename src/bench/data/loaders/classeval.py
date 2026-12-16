"""ClassEval: the Python classes of Level 3 (cluster_info §8.7, SPEC §10.1; ADR-016).

It reads ``third_party/ClassEval/data/ClassEval_data.json`` (100 classes) and removes the 6
classes of ``configs/dataset/classeval_excluded.yaml`` (oracle of MCGMark, D21; item 30 of the
project TODO list): L3 has 94 classes, all of them test. For each class:

- the prompt is the **official skeleton** (``skeleton``: imports, description of the class,
  constructor, signatures and docstrings of the methods), as in the holistic generation of
  ClassEval (decision of the user of 29 October 2026);
- ``entry_point`` is the name of the class, ``test_ref`` the ``task_id`` (tests in ``test``);
- the canonical solution is ``solution_code``; ``loc_to_generate`` are the code lines of the
  canonical solution minus those of the skeleton (SPEC §10.3: only the part to generate);
- the human negative is the canonical class (SPEC §10.1).

Attributes:
    FIELDS: Required fields of each class of the file.
    KEY_PREFIX: Prefix of the ``problem_key`` of the classes.
"""

from __future__ import annotations

import ast
import json
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar

import yaml

from bench.data.codenet_exclusions import check_not_excluded, load_excluded
from bench.data.loaders.base import (
    DatasetLoader,
    check_rows,
    human_sample,
    normalize_newlines,
    unique_keys,
)
from bench.domain.enums import Language, Level
from bench.domain.errors import ConfigError, DataError
from bench.domain.models import CodeSample, Problem
from bench.lang.line_counter import count_code_lines
from bench.registry import LOADERS

FIELDS = ("task_id", "skeleton", "test", "solution_code", "import_statement", "class_name",
          "test_classes")  # fmt: skip
KEY_PREFIX = "classeval/ClassEval_"


def classeval_key(task_id: str) -> str:
    """Returns the ``problem_key`` of a class (``ClassEval_7`` → ``classeval/ClassEval_7``).

    Args:
        task_id: ``task_id`` of the class.

    Returns:
        The key.
    """
    return f"classeval/{task_id}"


def load_pass1_excluded(path: Path) -> dict[str, str]:
    """Loads the classes excluded from Pass@1 and ΔPass@1 (D41).

    Args:
        path: YAML file with the list ``excluded``.

    Returns:
        ``problem_key`` → reason.

    Raises:
        ConfigError: If the file is malformed, if a key is not of ClassEval or is repeated, or if
            a reason is missing.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = data.get("excluded")
    if not isinstance(entries, list):
        raise ConfigError(f"{path}: 'excluded' must be a list")
    result: dict[str, str] = {}
    for entry in entries:
        key, reason = entry.get("problem_key"), entry.get("reason")
        if not isinstance(key, str) or not key.startswith(KEY_PREFIX) or key in result:
            raise ConfigError(f"{path}: invalid or duplicate problem_key {key!r}")
        if not reason:
            raise ConfigError(f"{path}: missing reason for {key}")
        result[key] = str(reason)
    return result


def test_methods(test_code: str) -> dict[str, int]:
    """Counts the ``test*`` methods of each class of a test code.

    It serves to find the classes with only helpers.

    Args:
        test_code: Test code.

    Returns:
        Class name → number of ``test*`` methods.
    """
    tree = ast.parse(test_code)
    return {
        node.name: sum(
            isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef) and f.name.startswith("test")
            for f in node.body
        )
        for node in tree.body
        if isinstance(node, ast.ClassDef)
    }


@LOADERS.register("classeval")
class ClassEvalLoader(DatasetLoader):
    """Classes of ClassEval minus the excluded ones."""

    name: ClassVar[str] = "classeval"
    levels: ClassVar[frozenset[Level]] = frozenset({Level.L3})
    languages: ClassVar[frozenset[Language]] = frozenset({Language.PYTHON})
    contamination_risk: ClassVar[bool] = False

    @cached_property
    def all_rows(self) -> list[dict[str, Any]]:
        """All the classes of the file, checked (fields and number of rows).

        Raises:
            DataError: If the file is missing or a class lacks a field.
        """
        path = self.spec.file("data")
        if not path.is_file():
            raise DataError(f"file not found: {path} (initialise the ClassEval submodule)")
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            missing = [k for k in FIELDS if k not in row]
            if missing:
                raise DataError(f"{path}: {row.get('task_id')}: missing fields {missing}")
        check_rows(self.spec, "data", len(rows))
        return list(rows)

    @cached_property
    def excluded(self) -> dict[str, str]:
        """Excluded classes (``problem_key`` → use)."""
        return load_excluded(self.spec.file("excluded"), prefix=KEY_PREFIX)

    @cached_property
    def rows(self) -> list[dict[str, Any]]:
        """Classes of Level 3: all minus the excluded ones, checked with ``check_not_excluded``.

        Raises:
            DataError: If the exclusion file names unknown classes.
        """
        keys = {classeval_key(r["task_id"]) for r in self.all_rows}
        unknown = sorted(set(self.excluded) - keys)
        if unknown:
            raise DataError(f"classeval_excluded.yaml: unknown classes {unknown}")
        kept = [r for r in self.all_rows if classeval_key(r["task_id"]) not in self.excluded]
        check_not_excluded((classeval_key(r["task_id"]) for r in kept), self.excluded, "ClassEval")
        check_rows(self.spec, "classes", len(kept))
        return kept

    def tests(self) -> dict[str, dict[str, Any]]:
        """Returns the tests, the test classes and the imports by ``task_id``.

        They serve the executor ``classeval``.

        Two corrections of the dataset, the same for all the methods (ADR-016): the names of the
        test classes are stripped (ClassEval_97 has ``" Words2NumbersTestMain"``, which
        ``getattr`` does not find) and the listed classes that contain no test are removed
        (ClassEval_69: ``TestPDFHandler`` has only ``setUpClass`` and ``tearDownClass``, and with
        0 tests the harness counts it as an error, so the class could never be solved).

        Returns:
            ``task_id`` → ``test``, ``test_classes``, ``import_statement``.
        """
        out: dict[str, dict[str, Any]] = {}
        for r in self.all_rows:
            test = normalize_newlines(str(r["test"]))
            counts = test_methods(test)
            names = [str(c).strip() for c in r["test_classes"]]
            out[str(r["task_id"])] = {
                "test": test,
                "test_classes": [c for c in names if counts.get(c, 1) > 0],
                "import_statement": [str(s) for s in r["import_statement"]],
            }
        return out

    def load_problems(self, language: Language) -> list[Problem]:
        """Loads one problem per class, with the skeleton as prompt; see the module."""
        lang = self._check_language(language)
        problems = []
        for row in self.rows:
            skeleton = normalize_newlines(str(row["skeleton"]))
            solution = normalize_newlines(str(row["solution_code"]))
            to_generate = count_code_lines(solution, lang, parsers=self.parsers) - count_code_lines(
                skeleton, lang, parsers=self.parsers
            )
            problems.append(
                Problem(
                    problem_key=classeval_key(row["task_id"]),
                    dataset=self.name,
                    level=Level.L3,
                    language=lang,
                    split=None,
                    prompt_text=skeleton,
                    entry_point=str(row["class_name"]),
                    canonical_solution=solution,
                    test_ref=str(row["task_id"]),
                    contamination_risk=self.contamination_risk,
                    loc_to_generate=max(0, to_generate),
                )
            )
        unique_keys(problems, "classeval")
        return problems

    def load_human_negatives(self, language: Language) -> list[CodeSample]:
        """Loads one human negative per class: the canonical class."""
        lang = self._check_language(language)
        return [
            human_sample(
                problem_key=classeval_key(row["task_id"]),
                dataset=self.name,
                language=lang,
                level=Level.L3,
                code=str(row["solution_code"]),
                contamination_risk=self.contamination_risk,
            )
            for row in self.rows
        ]
