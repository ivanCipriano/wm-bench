"""Equivalence of ``bench.attacks.translation_status``: per-sample state of a translated sample.

Every case must give exactly the result recorded at commit ``852a359`` in
``data/status.json`` (see ``t23_eq_cases``).
"""

import pytest
from t23_eq_cases import cases, load, run

GROUP = "status"
CASES = cases(GROUP)
EXPECTED = load(GROUP)


def test_the_cases_are_the_recorded_ones() -> None:
    assert list(CASES) == list(EXPECTED)


@pytest.mark.parametrize("name", list(CASES))
def test_case_matches_the_recorded_result(name: str) -> None:
    assert run(CASES[name]) == EXPECTED[name]
