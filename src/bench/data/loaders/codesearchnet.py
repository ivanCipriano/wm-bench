"""CodeSearchNet in Level 3: functions of the test split (cluster_info §8.4; ADR-016 §2).

By language (Python, Java, JavaScript), from the **test** split:

- **candidate prompts**: the functions with documentation (non-empty
  ``func_documentation_string``) from which the prompt signature + docstring is built
  (``bench.data.l3_prompts``); the reasons for dropping are counted. The choice of the 500
  prompts, stratified by lines of the body, and the exclusion of the functions already used in
  L1 (D39) are done by ``prepare_data``;
- **negatives**: all the functions that parse (like the integration of the L1 negatives,
  ``CodeSearchNetSource``), with ``contamination_risk=True`` (I6).

``problem_key`` = key of the candidate (``csn/<lang>/<xxh3 of func_code_url>``), the same as in
the L1 integration: so the exclusion D39 is a comparison of keys.

Attributes:
    SPLIT: Split of CodeSearchNet that is read.
    COLUMNS: Columns read from the Parquet files.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from typing import Any, ClassVar

import xxhash

from bench.data.l3_prompts import PromptedFunction, brace_prompt, dedent_python, python_prompt
from bench.data.loaders.base import (
    DatasetLoader,
    check_rows,
    human_sample,
    normalize_newlines,
    read_parquet,
)
from bench.data.sources import Candidate, CodeSearchNetSource
from bench.domain.enums import Language, Level
from bench.domain.models import CodeSample, Problem
from bench.registry import LOADERS

SPLIT = "test"
COLUMNS = ("repository_name", "func_name", "whole_func_string", "func_documentation_string",
           "func_code_url")  # fmt: skip


def csn_key(lang: Language, url: str) -> str:
    """Returns the key of a function (the same as in ``CodeSearchNetSource``).

    Args:
        lang: Language.
        url: ``func_code_url`` of the function.

    Returns:
        The key.
    """
    return f"csn/{Language(lang)}/{xxhash.xxh3_64_hexdigest(url.encode('utf-8'))}"


def problem_of(key: str, lang: Language, fn: PromptedFunction) -> Problem:
    """Builds an L3 problem from a function with a prompt (``split`` to assign).

    Args:
        key: Key of the problem.
        lang: Language.
        fn: Function with its prompt.

    Returns:
        The problem.
    """
    return Problem(
        problem_key=key,
        dataset="codesearchnet",
        level=Level.L3,
        language=lang,
        split=None,
        prompt_text=fn.prompt,
        entry_point=fn.entry_point,
        canonical_solution=fn.code,
        test_ref=None,
        contamination_risk=True,
        loc_to_generate=fn.loc_to_generate,
    )


@LOADERS.register("codesearchnet")
class CodeSearchNetLoader(DatasetLoader):
    """Prompts and negatives of L3 from the test split of CodeSearchNet."""

    name: ClassVar[str] = "codesearchnet"
    levels: ClassVar[frozenset[Level]] = frozenset({Level.L3})
    languages: ClassVar[frozenset[Language]] = frozenset(
        {Language.PYTHON, Language.JAVA, Language.JAVASCRIPT}
    )
    contamination_risk: ClassVar[bool] = True

    def prompt_pool(self, language: Language) -> tuple[list[Problem], dict[str, Any]]:
        """Returns all the functions from which a prompt is built, and the counts of the drops.

        Args:
            language: Language.

        Returns:
            The candidate problems and the funnel (rows, drops by reason, documentation kinds,
            candidates, dedented Python functions).
        """
        lang = self._check_language(language)
        role = f"{lang}/{SPLIT}"
        frame = read_parquet(self.spec.file(role), COLUMNS)
        check_rows(self.spec, role, len(frame))
        drops: Counter[str] = Counter()
        kinds: Counter[str] = Counter()
        out: list[Problem] = []
        dedented = 0
        for row in frame.itertuples(index=False):
            doc = str(row.func_documentation_string or "")
            if not doc.strip():
                drops["no_documentation"] += 1
                continue
            raw = normalize_newlines(str(row.whole_func_string))
            code = dedent_python(raw, lang)
            dedented += code != raw
            if lang is Language.PYTHON:
                fn = python_prompt(code, self.parsers)
            else:
                fn = brace_prompt(code, lang, normalize_newlines(doc), self.parsers)
            if isinstance(fn, str):
                drops[fn] += 1
                continue
            kinds[fn.doc_kind] += 1
            out.append(problem_of(csn_key(lang, str(row.func_code_url)), lang, fn))
        funnel = {
            "rows": len(frame),
            "dropped": dict(sorted(drops.items())),
            "doc_kind": dict(sorted(kinds.items())),
            "candidates": len(out),
            "python_dedented": dedented,
        }
        return out, funnel

    def negative_pool(self, language: Language) -> tuple[list[Candidate], dict[str, Any]]:
        """Returns all the functions of the test split that parse (negatives of L3).

        Args:
            language: Language.

        Returns:
            The candidates, with Python code dedented, and the statistics.
        """
        lang = self._check_language(language)
        cands, stats = CodeSearchNetSource(self.spec, self.parsers).candidates(lang, SPLIT)
        out = [dataclasses.replace(c, code=dedent_python(c.code, lang)) for c in cands]
        changed = sum(a.code != b.code for a, b in zip(cands, out, strict=True))
        return out, stats.as_dict() | {"python_dedented": changed}

    def load_problems(self, language: Language) -> list[Problem]:
        """Loads all the candidate prompts (see ``prompt_pool``)."""
        return self.prompt_pool(language)[0]

    def load_human_negatives(self, language: Language) -> list[CodeSample]:
        """Loads all the candidate negatives (see ``negative_pool``)."""
        lang = self._check_language(language)
        return [human_negative(c, lang, self.name) for c in self.negative_pool(lang)[0]]


def human_negative(cand: Candidate, lang: Language, dataset: str) -> CodeSample:
    """Builds a human negative of L3 (``problem_key`` = key of the candidate).

    Args:
        cand: Candidate function.
        lang: Language.
        dataset: Dataset.

    Returns:
        The sample.
    """
    return human_sample(
        problem_key=cand.key,
        dataset=dataset,
        language=lang,
        level=Level.L3,
        code=cand.code,
        contamination_risk=True,
    )
