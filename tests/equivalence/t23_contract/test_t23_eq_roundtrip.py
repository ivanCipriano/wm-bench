"""Equivalence of ``bench.attacks.t2.roundtrip``: attack T2.3 with a scripted LLM
(v1 path, contract b1, frozen b3).

Every case must give exactly the result recorded at commit ``852a359`` in
``data/roundtrip.json`` (see ``t23_eq_cases``).
"""

import pytest
from t23_eq_cases import cases, load, run

GROUP = "roundtrip"
CASES = cases(GROUP)
EXPECTED = load(GROUP)


def test_the_cases_are_the_recorded_ones() -> None:
    assert list(CASES) == list(EXPECTED)


@pytest.mark.parametrize("name", list(CASES))
def test_case_matches_the_recorded_result(name: str) -> None:
    assert run(CASES[name]) == EXPECTED[name]
