"""Project CodeNet: the 250 problems of Level 2 in the 4 languages (cluster_info §8.6, ADR-011).

The problems and the submissions come from ``configs/dataset/codenet_selected.yaml``, generated
by ``scripts/codenet_select.py`` (criteria in D28). For each problem and language:

- the prompt is the description converted from HTML to text (``bench.data.codenet.describe``);
- the canonical solution is the first chosen submission; ``loc_to_generate`` are its code lines
  (SPEC §10.3, the whole program: on CodeNet the whole program is generated);
- the human negatives are the other 5 submissions (distinct users), with ``sample_index`` 0-4.

``problem_key`` = ``codenet/<pid>``: the same problem has the same split in the 4 languages (I4).

Attributes:
    N_SELECTED: Default of ``expected_rows.problems`` (SPEC §10.2).
"""

from __future__ import annotations

from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar

import yaml

from bench.data.codenet import LANG_NAMES, describe
from bench.data.loaders.base import DatasetLoader, human_sample, normalize_newlines, unique_keys
from bench.domain.enums import Language, Level
from bench.domain.errors import DataError
from bench.domain.models import CodeSample, Problem
from bench.lang.line_counter import count_code_lines
from bench.registry import LOADERS

N_SELECTED = 250


@LOADERS.register("codenet")
class CodeNetLoader(DatasetLoader):
    """Reads the versioned selection, the descriptions and the extracted submissions."""

    name: ClassVar[str] = "codenet"
    levels: ClassVar[frozenset[Level]] = frozenset({Level.L2})
    languages: ClassVar[frozenset[Language]] = frozenset(Language)
    contamination_risk: ClassVar[bool] = False

    @cached_property
    def selection(self) -> dict[str, Any]:
        """Content of ``codenet_selected.yaml``.

        Raises:
            DataError: If the file is missing or does not contain ``expected_rows.problems``
                (250) distinct problems.
        """
        path = self.spec.file("selected")
        if not path.is_file():
            raise DataError(f"{path} not found: run scripts/codenet_select.py (Milestone 9)")
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        keys = [p["problem_key"] for p in data.get("problems", [])]
        expected = self.spec.expected_rows.get("problems", N_SELECTED)
        if len(keys) != expected or len(set(keys)) != expected:
            raise DataError(f"{path}: expected {expected} distinct problems, found {len(keys)}")
        return dict(data)

    def funnel(self) -> list[dict[str, Any]]:
        """Returns the problems left after each criterion of the selection (for the manifest)."""
        return list(self.selection.get("funnel", []))

    @staticmethod
    def pid(problem_key: str) -> str:
        """Returns the CodeNet problem id of a key (``codenet/p00001`` → ``p00001``).

        Args:
            problem_key: Key of the problem.

        Returns:
            The problem id.
        """
        return problem_key.split("/", 1)[1]

    def _code(self, pid: str, lang: Language, sub: dict[str, Any]) -> str:
        """Reads an extracted submission, with Unix line endings.

        Args:
            pid: Problem id.
            lang: Language.
            sub: Submission (``submission_id`` and ``ext``).

        Returns:
            The code.

        Raises:
            DataError: If the submission has not been extracted.
        """
        path = Path(self.spec.dirs["data"]) / pid / LANG_NAMES[lang]
        path = path / f"{sub['submission_id']}.{sub['ext']}"
        if not path.is_file():
            raise DataError(f"CodeNet submission not extracted: {path}")
        return normalize_newlines(path.read_text(encoding="utf-8", errors="replace"))

    def _description(self, pid: str) -> str:
        """Reads the HTML description of a problem and converts it to text.

        Args:
            pid: Problem id.

        Returns:
            The text.

        Raises:
            DataError: If the description is not found.
        """
        path = Path(self.spec.dirs["problem_descriptions"]) / f"{pid}.html"
        if not path.is_file():
            raise DataError(f"CodeNet description not found: {path}")
        return describe(path.read_text(encoding="utf-8", errors="replace")).text

    def load_problems(self, language: Language) -> list[Problem]:
        """Loads the selected problems, with the description as prompt; see the module."""
        lang = self._check_language(language)
        problems = []
        for entry in self.selection["problems"]:
            key = str(entry["problem_key"])
            pid = self.pid(key)
            canonical = self._code(pid, lang, entry["submissions"][str(lang)]["canonical"])
            problems.append(
                Problem(
                    problem_key=key,
                    dataset=self.name,
                    level=Level.L2,
                    language=lang,
                    split=None,
                    prompt_text=self._description(pid),
                    entry_point=None,
                    canonical_solution=canonical,
                    test_ref=pid,
                    contamination_risk=self.contamination_risk,
                    loc_to_generate=count_code_lines(canonical, lang, parsers=self.parsers),
                )
            )
        unique_keys(problems, f"codenet/{lang}")
        return problems

    def load_human_negatives(self, language: Language) -> list[CodeSample]:
        """Loads the 5 negative submissions of each problem, with ``sample_index`` 0-4."""
        lang = self._check_language(language)
        samples = []
        for entry in self.selection["problems"]:
            key = str(entry["problem_key"])
            pid = self.pid(key)
            for index, sub in enumerate(entry["submissions"][str(lang)]["negatives"]):
                samples.append(
                    human_sample(
                        problem_key=key,
                        dataset=self.name,
                        language=lang,
                        level=Level.L2,
                        code=self._code(pid, lang, sub),
                        contamination_risk=self.contamination_risk,
                        sample_index=index,
                    )
                )
        return samples
