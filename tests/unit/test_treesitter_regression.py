"""Regression of tree-sitter and codebleu in the bench-core environment (ADR-005).

``pip check`` does not detect the incompatibility between ``tree-sitter==0.22.3`` and grammars
with ABI 15 or with a ``language()`` that returns a capsule: this test does. It must also be
run on the cluster after every change of the environment.

Attributes:
    SNIPPETS: Two valid snippets per language: a reference and a prediction.
"""

from __future__ import annotations

import importlib.metadata
import re

import pytest
from codebleu import calc_codebleu

from bench.domain.enums import Language
from bench.lang.parsers import default_parsers, ts_language
from bench.store.manifest import PARSER_PACKAGES, parser_versions
from tests.conftest import REPO_ROOT

SNIPPETS: dict[Language, tuple[str, str]] = {
    Language.PYTHON: (
        "def add(a, b):\n    return a + b\n",
        "def plus(x, y):\n    return x + y\n",
    ),
    Language.JAVA: (
        "class A {\n  int add(int a, int b) { return a + b; }\n}\n",
        "class B {\n  int plus(int x, int y) { return x + y; }\n}\n",
    ),
    Language.CPP: (
        "#include <cstdio>\nint add(int a, int b) { return a + b; }\n",
        "#include <cstdio>\nint plus(int x, int y) { return x + y; }\n",
    ),
    Language.JAVASCRIPT: (
        "function add(a, b) { return a + b; }\n",
        "const plus = (x, y) => { return x + y; };\n",
    ),
}


def _pinned_versions() -> dict[str, str]:
    """Returns the tree-sitter versions pinned in ``environment-bench-core.yml``.

    Returns:
        The version of each tree-sitter package.
    """
    text = (REPO_ROOT / "environment-bench-core.yml").read_text(encoding="utf-8")
    return dict(re.findall(r"-\s*(tree-sitter[a-z-]*)==([0-9.]+)", text))


def test_installed_parsers_match_the_pinned_versions() -> None:
    """Checks that the installed parsers and codebleu have the pinned versions."""
    pinned = _pinned_versions()
    assert set(pinned) == set(PARSER_PACKAGES)
    assert parser_versions() == pinned
    assert importlib.metadata.version("codebleu") == "0.7.0"


@pytest.mark.parametrize("lang", list(SNIPPETS))
def test_grammar_loads_with_supported_abi(lang: Language) -> None:
    """Checks that the grammar loads with an ABI of at most 14.

    Args:
        lang: Language of the grammar.
    """
    assert ts_language(lang).version <= 14


@pytest.mark.parametrize("lang", list(SNIPPETS))
def test_valid_snippets_parse_without_errors(lang: Language) -> None:
    """Checks that the valid snippets parse without errors.

    Args:
        lang: Language of the snippets.
    """
    for code in SNIPPETS[lang]:
        assert not default_parsers().has_error(code, lang)


@pytest.mark.parametrize("lang", list(SNIPPETS))
def test_codebleu_runs(lang: Language) -> None:
    """Checks that codebleu runs and gives a positive syntax match.

    ``syntax_match`` and ``dataflow_match`` use tree-sitter: with incompatible grammars they
    fail.

    Args:
        lang: Language of the snippets.
    """
    reference, prediction = SNIPPETS[lang]
    result = calc_codebleu([reference], [prediction], lang=str(lang))
    assert 0.0 < result["codebleu"] <= 1.0
    assert result["syntax_match_score"] > 0.0
