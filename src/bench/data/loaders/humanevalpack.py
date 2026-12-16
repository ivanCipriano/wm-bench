"""HumanEvalPack: 164 problems for Java, C++ and JavaScript of L1 (cluster_info §8.2).

The identifiers ``Java/N``, ``CPP/N``, ``JavaScript/N`` become ``humaneval/N``: the same problem
has the same split in all the languages (I4). The Python version serves only to cross-check the
IDs with HumanEval+.

Attributes:
    DIRS: Folder of the file by language (JavaScript → ``js``).
    PREFIXES: Prefix of the ``task_id`` by language.
    COLUMNS: Columns read from the Parquet files.
"""

from __future__ import annotations

from typing import ClassVar

import pandas as pd

from bench.data.loaders.base import (
    DatasetLoader,
    check_rows,
    human_sample,
    parse_task_number,
    read_parquet,
)
from bench.domain.enums import Language, Level
from bench.domain.ids import problem_key
from bench.domain.models import CodeSample, Problem
from bench.lang.line_counter import count_code_lines, prompt_line_count
from bench.registry import LOADERS

DIRS: dict[Language, str] = {
    Language.PYTHON: "python",
    Language.JAVA: "java",
    Language.CPP: "cpp",
    Language.JAVASCRIPT: "js",
}
PREFIXES: dict[Language, str] = {
    Language.PYTHON: "Python",
    Language.JAVA: "Java",
    Language.CPP: "CPP",
    Language.JAVASCRIPT: "JavaScript",
}
COLUMNS = ("task_id", "prompt", "canonical_solution", "entry_point")


@LOADERS.register("humanevalpack")
class HumanEvalPackLoader(DatasetLoader):
    """Reads ``humanevalpack/<dir>/test-00000-of-00001.parquet``."""

    name: ClassVar[str] = "humanevalpack"
    levels: ClassVar[frozenset[Level]] = frozenset({Level.L1})
    languages: ClassVar[frozenset[Language]] = frozenset(
        {Language.JAVA, Language.CPP, Language.JAVASCRIPT}
    )
    contamination_risk: ClassVar[bool] = False

    def _frame(self, lang: Language) -> pd.DataFrame:
        """Reads the file of a language, checking columns and rows.

        Args:
            lang: Language.

        Returns:
            The table.
        """
        role = DIRS[lang]
        frame = read_parquet(self.spec.file(role), COLUMNS)
        check_rows(self.spec, role, len(frame))
        return frame

    def _key(self, lang: Language, task_id: str) -> str:
        """Returns the cross-language key ``humaneval/N`` of a ``task_id``.

        Args:
            lang: Language.
            task_id: Task identifier.

        Returns:
            The key.
        """
        return problem_key("humaneval", parse_task_number(task_id, PREFIXES[lang]))

    def python_keys(self) -> set[str]:
        """Returns the keys of the Python version, for the cross-check with HumanEval+."""
        frame = self._frame(Language.PYTHON)
        return {self._key(Language.PYTHON, t) for t in frame["task_id"]}

    def load_problems(self, language: Language) -> list[Problem]:
        """Loads the 164 problems; ``loc_to_generate`` counts only the solution after the prompt."""
        lang = self._check_language(language)
        problems = []
        for row in self._frame(lang).itertuples(index=False):
            prompt, solution = str(row.prompt), str(row.canonical_solution)
            problems.append(
                Problem(
                    problem_key=self._key(lang, str(row.task_id)),
                    dataset=self.name,
                    level=Level.L1,
                    language=lang,
                    split=None,
                    prompt_text=prompt,
                    entry_point=str(row.entry_point),
                    canonical_solution=solution,
                    test_ref=str(row.task_id),
                    contamination_risk=self.contamination_risk,
                    loc_to_generate=count_code_lines(
                        prompt + solution,
                        lang,
                        start_line=prompt_line_count(prompt),
                        parsers=self.parsers,
                    ),
                )
            )
        return problems

    def load_human_negatives(self, language: Language) -> list[CodeSample]:
        """Loads one human negative per problem: prompt + canonical solution."""
        lang = self._check_language(language)
        return [
            human_sample(
                problem_key=self._key(lang, str(row.task_id)),
                dataset=self.name,
                language=lang,
                level=Level.L1,
                code=str(row.prompt) + str(row.canonical_solution),
                contamination_risk=self.contamination_risk,
            )
            for row in self._frame(lang).itertuples(index=False)
        ]
