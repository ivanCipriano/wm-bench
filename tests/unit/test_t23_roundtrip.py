"""``roundtrip.py`` con un LLM finto (nessuna GPU).

Serve l'ambiente del benchmark (``bench.attacks``, ``bench.config``): in ``wm-dev`` si salta e
gira sul ramo di ``wm-bench``, dove ``bench_t23/`` viene copiato.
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
except ImportError as e:  # wm-dev: niente yaml, pydantic, hydra
    pytest.skip(f"benchmark environment needed: {e}", allow_module_level=True)

if not hasattr(roundtrip, "CONTRACTS"):  # roundtrip.py vecchio (giunzione, non il ramo)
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
    "prompts_sha256": "a093ad5d2bbe17200e39bdb95564cbead0986ed73664bcdc40ca260435e0e1ec",
}
V1 = {
    "system_sha256": "ae75394a279ef124e4eb9366dd8fea843a8cdc88b00d236cdb2c335277c7f961",
    "prompt_sha256": "d34ec15ebeb389f92cb2dd701b98a6878269952144aab5d4f92a3eee70659a50",
}
LLM_PARAMS = {"attacker": "llama31_8b_attacker", "max_new_tokens": 2048, "batch_size": 8}


@dataclass
class Fake:
    text: str
    new_tokens: int = 10
    truncated: bool = False


class FakeLLM:
    def __init__(self, *batches):
        self.batches = list(batches)
        self.calls = []

    def generate(self, convs):
        self.calls.append(list(convs))
        return [Fake(t) for t in self.batches.pop(0)]


def fence(code, tag):
    return f"```{tag}\n{code}```"


def ctx(llm):
    return AttackContext(rng=random.Random(0), problem=None, parsers=default_parsers(), llm=llm)


def test_contract_backward_carries_the_original_interface():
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
    llm = FakeLLM([fence(JAVA_MID, "java")], [fence(PY_WRAPPED, "python")])
    attack = roundtrip.RoundTripAttack({**LLM_PARAMS, **B1})
    [res] = attack.apply_many([PY_SRC], PY, [ctx(llm)])
    assert res.status is AttackStatus.APPLIED and res.code == PY_WRAPPED
    assert res.detail["translation_state"] == "entry_wrapped"
    assert res.detail["backward_defects"] == ["entry_wrapped", "extra_class"]


def test_repair_turn_fixes_the_backward_leg():
    llm = FakeLLM(
        [fence(JAVA_MID, "java")], [fence(PY_WRAPPED, "python")], [fence(PY_OK, "python")]
    )
    attack = roundtrip.RoundTripAttack({**LLM_PARAMS, **B1, "repair": True})
    [res] = attack.apply_many([PY_SRC], PY, [ctx(llm)])
    assert res.code == PY_OK and res.detail["backward_repair_accepted"] is True
    assert res.detail["translation_state"] == "interface_ok"


def test_forward_extraction_failure_keeps_the_original():
    llm = FakeLLM(["no code here"], [])
    attack = roundtrip.RoundTripAttack({**LLM_PARAMS, **B1})
    [res] = attack.apply_many([PY_SRC], PY, [ctx(llm)])
    assert res.status is AttackStatus.TOOL_ERROR and res.code == PY_SRC
    assert res.detail["step"] == "forward"
    assert res.detail["translation_state"] == "extract_fail_forward"


def test_v1_path_unchanged_plus_status():
    llm = FakeLLM([fence(JAVA_MID, "java")], [fence(PY_WRAPPED, "python")])
    attack = roundtrip.RoundTripAttack({**LLM_PARAMS, **V1})
    [res] = attack.apply_many([PY_SRC], PY, [ctx(llm)])
    assert res.code == PY_WRAPPED and res.detail["translation_state"] == "entry_wrapped"
    assert len(llm.calls[0][0]) == 2  # system + richiesta, senza descrittore


def test_bad_parameters():
    with pytest.raises(ConfigError):
        roundtrip.RoundTripAttack({**LLM_PARAMS, **V1, "repair": True})
    with pytest.raises(ConfigError):
        roundtrip.RoundTripAttack({**LLM_PARAMS, "contract": "b9", "prompts_sha256": "0"})


def test_contract_backward_keeps_signatures_of_a_java_original():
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
