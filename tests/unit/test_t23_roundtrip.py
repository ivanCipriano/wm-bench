"""Tests of ``roundtrip.py`` with a fake LLM (no GPU).

They need the environment of the benchmark (``bench.attacks``, ``bench.config``). In the
development environment ``wm-dev``, which has no yaml, pydantic or hydra, the module is skipped;
it also skips an old ``roundtrip.py`` without ``CONTRACTS``. The tests run on the ``wm-bench``
branch, where ``bench_t23/`` was copied.

Attributes:
    PY: Python language.
    JAVA: Java language.
    PY_SRC: Python sample to attack.
    JAVA_MID: Java translation of ``PY_SRC``, inside a container class.
    PY_WRAPPED: Way back with the function closed in a class.
    PY_OK: Way back with the function at the top level.
    B1: Parameters of contract b1 (no synthetic example).
    V1: Parameters of the v1 path.
    LLM_PARAMS: Parameters of the attacker LLM.
"""

import random
from dataclasses import dataclass

import pytest

try:
    from bench.attacks.base import AttackContext
    from bench.attacks.t2 import roundtrip
    from bench.domain.enums import AttackStatus, Language
    from bench.domain.errors import ConfigError
    from bench.lang.parsers import default_parsers
except ImportError as e:
    pytest.skip(f"benchmark environment needed: {e}", allow_module_level=True)

if not hasattr(roundtrip, "CONTRACTS"):
    pytest.skip("roundtrip.py of the branch needed", allow_module_level=True)

PY, JAVA = Language.PYTHON, Language.JAVA
PY_SRC = "def count_pairs(items, limit):\n    return 0\n"
JAVA_MID = (
    "class Main {\n    static int count_pairs(int[] items, int limit) {\n"
    "        return 0;\n    }\n}\n"
)
PY_WRAPPED = (
    "class Main:\n    @staticmethod\n    def count_pairs(items, limit):\n        return 1\n"
)
PY_OK = "def count_pairs(items, limit):\n    return 1\n"
B1 = {
    "contract": "b1",
    "prompts_sha256": "84b6e012b9eb7931aefd563f5e171e98f45fa17abdefbf336f50c63c40325870",
}
V1 = {
    "system_sha256": "ae75394a279ef124e4eb9366dd8fea843a8cdc88b00d236cdb2c335277c7f961",
    "prompt_sha256": "d34ec15ebeb389f92cb2dd701b98a6878269952144aab5d4f92a3eee70659a50",
}
LLM_PARAMS = {"attacker": "llama31_8b_attacker", "max_new_tokens": 2048, "batch_size": 8}


@dataclass
class Fake:
    """Answer of the fake LLM.

    Attributes:
        text: Text of the answer.
        new_tokens: New tokens.
        truncated: Whether the answer reached ``max_new_tokens``.
    """

    text: str
    new_tokens: int = 10
    truncated: bool = False


class FakeLLM:
    """Fake LLM that answers each batch with the next list of texts.

    Attributes:
        batches: Answers of the batches not used yet.
        calls: Conversations of each batch received, in order.
    """

    def __init__(self, *batches):
        """Initializes the fake LLM.

        Args:
            *batches: Lists of answer texts, one list per batch.
        """
        self.batches = list(batches)
        self.calls = []

    def generate(self, convs):
        """Records the batch and answers it with the next list of texts.

        Args:
            convs: Conversations of the batch.

        Returns:
            One ``Fake`` answer per text.
        """
        self.calls.append(list(convs))
        return [Fake(t) for t in self.batches.pop(0)]


def fence(code, tag):
    """Returns ``code`` in a fenced block with the language ``tag``."""
    return f"```{tag}\n{code}```"


def ctx(llm):
    """Returns an attack context without a problem, with the fake LLM."""
    return AttackContext(rng=random.Random(0), problem=None, parsers=default_parsers(), llm=llm)


def test_contract_backward_carries_the_original_interface():
    """Checks that the way back carries the descriptor of the original (function at top level)."""
    llm = FakeLLM([fence(JAVA_MID, "java")], [fence(PY_OK, "python")])
    attack = roundtrip.RoundTripAttack({**LLM_PARAMS, **B1})
    [res] = attack.apply_many([PY_SRC], PY, [ctx(llm)])
    back_request = llm.calls[1][0][-1]["content"]
    assert (
        "at the top level, not inside a class" in back_request and "`count_pairs`" in back_request
    )
    assert res.status is AttackStatus.APPLIED and res.code == PY_OK
    assert res.detail["translation_state"] == "interface_ok"
    assert res.detail["intermediate"] == JAVA_MID and res.detail["pivot_syntax_error"] is False


def test_contract_records_defects_without_changing_the_outcome():
    """Checks that the defects are recorded in the detail and the outcome stays ``APPLIED``."""
    llm = FakeLLM([fence(JAVA_MID, "java")], [fence(PY_WRAPPED, "python")])
    attack = roundtrip.RoundTripAttack({**LLM_PARAMS, **B1})
    [res] = attack.apply_many([PY_SRC], PY, [ctx(llm)])
    assert res.status is AttackStatus.APPLIED and res.code == PY_WRAPPED
    assert res.detail["translation_state"] == "entry_wrapped"
    assert res.detail["backward_defects"] == ["entry_wrapped", "extra_class"]


def test_repair_turn_fixes_the_backward_leg():
    """Checks that an accepted repair turn replaces the defective way back."""
    llm = FakeLLM(
        [fence(JAVA_MID, "java")], [fence(PY_WRAPPED, "python")], [fence(PY_OK, "python")]
    )
    attack = roundtrip.RoundTripAttack({**LLM_PARAMS, **B1, "repair": True})
    [res] = attack.apply_many([PY_SRC], PY, [ctx(llm)])
    assert res.code == PY_OK and res.detail["backward_repair_accepted"] is True
    assert res.detail["translation_state"] == "interface_ok"


def test_forward_extraction_failure_keeps_the_original():
    """Checks that a failed forward extraction gives ``TOOL_ERROR`` with the original code."""
    llm = FakeLLM(["no code here"], [])
    attack = roundtrip.RoundTripAttack({**LLM_PARAMS, **B1})
    [res] = attack.apply_many([PY_SRC], PY, [ctx(llm)])
    assert res.status is AttackStatus.TOOL_ERROR and res.code == PY_SRC
    assert res.detail["step"] == "forward"
    assert res.detail["translation_state"] == "extract_fail_forward"


def test_v1_path_unchanged_plus_status():
    """Checks the v1 path: outcome unchanged, the translation state added to the detail.

    The forward call has only the system prompt and the request, without descriptor.
    """
    llm = FakeLLM([fence(JAVA_MID, "java")], [fence(PY_WRAPPED, "python")])
    attack = roundtrip.RoundTripAttack({**LLM_PARAMS, **V1})
    [res] = attack.apply_many([PY_SRC], PY, [ctx(llm)])
    assert res.code == PY_WRAPPED and res.detail["translation_state"] == "entry_wrapped"
    assert len(llm.calls[0][0]) == 2


def test_bad_parameters():
    """Checks that ``repair`` without a contract and an unknown contract are refused."""
    with pytest.raises(ConfigError):
        roundtrip.RoundTripAttack({**LLM_PARAMS, **V1, "repair": True})
    with pytest.raises(ConfigError):
        roundtrip.RoundTripAttack({**LLM_PARAMS, "contract": "b9", "prompts_sha256": "0"})


def test_contract_backward_keeps_signatures_of_a_java_original():
    """Checks that only the way back asks to keep the signatures and imports of a Java original."""
    java = (
        "import java.util.*;\n\nclass Solution {\n"
        "    public int countOdd(List<Integer> xs) {\n        return 0;\n    }\n}\n"
    )
    py = "class Solution:\n    def countOdd(self, xs):\n        return 0\n"
    llm = FakeLLM([fence(py, "python")], [fence(java, "java")])
    attack = roundtrip.RoundTripAttack({**LLM_PARAMS, **B1})
    [res] = attack.apply_many([java], JAVA, [ctx(llm)])
    forward_request = llm.calls[0][0][-1]["content"]
    back_request = llm.calls[1][0][-1]["content"]
    assert "Keep exactly these signatures" not in forward_request
    assert "`public int countOdd(List<Integer> xs)`" in back_request
    assert "`import java.util.*;`" in back_request
    assert res.detail["translation_state"] == "interface_ok"
