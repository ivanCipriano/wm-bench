"""Tests of the translation contract (``bench.attacks.t2.translate``): texts, request, repair turn.

The LLM is fake (answers written here) and the extractor is a minimal version of step 1 of rule
D4 (extraction of the code block, SPEC §10.6): the logic is tested without a GPU.
``roundtrip.py`` is tested on the ``wm-bench`` branch (it needs the environment of the
benchmark).

Attributes:
    PY: Python language.
    JAVA: Java language.
    CPP: C++ language.
    JS: JavaScript language.
    FOLDER: Folder of the contract texts: ``bench_t23/configs/...`` in the development
        environment ``wm-dev``, ``<repo>/configs/...`` on the ``wm-bench`` branch.
    B1_SHA: SHA-256 of the texts of arm B1.
    B2_SHA: SHA-256 of the texts of arm B2 (with the synthetic examples).
    DIRECTIONS: Directions that have a synthetic example.
    PY_SRC: Python sample to translate.
    EXPECTED: Expected descriptor of ``PY_SRC``.
    JAVA_OK: Java translation inside a container class.
    PY_WRAPPED: Python answer with the function closed in a class.
    PY_OK: Python answer with the function at the top level.
    PY_CAMEL: Python answer with the function renamed in camelCase.
    JAVA_ORIG_KEEP: Java original with an import and a typed signature.
    JAVA_BACK_TYPES: Java way back with the return type and the modifier changed and the import
        lost.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import pytest

from bench.attacks.t2.contract import Interface, check, describe, keep_of
from bench.attacks.t2.translate import (
    BASE_FILES,
    ONESHOT_FILE,
    REPAIRABLE,
    Job,
    bundle_sha256,
    conversation,
    load_bundle,
    render_interface,
    repair_message,
    translate_many,
    user_message,
)
from bench.domain.enums import Language

PY, JAVA, CPP, JS = Language.PYTHON, Language.JAVA, Language.CPP, Language.JAVASCRIPT
_REL = Path("configs", "prompt", "attacks", "translate_b")
FOLDER = next(p / _REL for p in Path(__file__).resolve().parents if (p / _REL).is_dir())
B1_SHA = bundle_sha256(FOLDER, BASE_FILES)
B2_SHA = bundle_sha256(FOLDER, (*BASE_FILES, ONESHOT_FILE))
DIRECTIONS = [(PY, JAVA), (JAVA, PY), (CPP, JAVA), (JAVA, CPP), (JS, PY), (PY, JS)]

PY_SRC = "def count_pairs(items, limit):\n    return sum(1 for a in items if a < limit)\n"
EXPECTED = Interface(functions=("count_pairs",))
JAVA_OK = (
    "class Main {\n    static int count_pairs(int[] items, int limit) {\n"
    "        return 0;\n    }\n}\n"
)
PY_WRAPPED = (
    "class Main:\n    @staticmethod\n    def count_pairs(items, limit):\n        return 0\n"
)
PY_OK = "def count_pairs(items, limit):\n    return 0\n"
PY_CAMEL = "def countPairs(items, limit):\n    return 0\n"


def fence(code, tag):
    """Returns an answer with ``code`` in a fenced block with the language ``tag``."""
    return f"Here it is:\n```{tag}\n{code}```\n"


def select(text, lang):
    """Returns the first code block tagged with the language (step 1 of rule D4, reduced)."""
    m = re.search(r"```" + re.escape(str(lang)) + r"\n(.*?)```", text, re.S)
    return m.group(1) if m else None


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
    """Fake LLM that answers each call with the next batch of answers and records the calls.

    Attributes:
        batches: Answers of the calls not made yet.
        calls: Conversations of each call, in order.
    """

    def __init__(self, *batches):
        """Initializes the fake LLM.

        Args:
            *batches: Lists of answers (texts or ``Fake``), one list per call.
        """
        self.batches = list(batches)
        self.calls = []

    def generate(self, convs):
        """Records the call and returns the next batch of answers.

        Args:
            convs: Conversations of the call.

        Returns:
            The answers, texts turned into ``Fake``.
        """
        self.calls.append(list(convs))
        return [Fake(t) if isinstance(t, str) else t for t in self.batches.pop(0)]


@pytest.fixture(scope="module")
def b1():
    """Returns the texts of arm B1."""
    return load_bundle(FOLDER, B1_SHA, oneshot=False)


@pytest.fixture(scope="module")
def b2():
    """Returns the texts of arm B2."""
    return load_bundle(FOLDER, B2_SHA, oneshot=True)


def test_bundle_is_locked_by_sha256():
    """Checks that the texts load only with the SHA-256 of the files used."""
    assert B1_SHA != B2_SHA
    with pytest.raises(ValueError, match="sha256"):
        load_bundle(FOLDER, B1_SHA, oneshot=True)
    with pytest.raises(ValueError, match="sha256"):
        load_bundle(FOLDER, "0" * 64, oneshot=False)


def test_parts_cover_every_language_and_defect(b1):
    """Checks that ``parts.txt`` has notes for every language and a sentence for every defect.

    Args:
        b1: Texts of arm B1.
    """
    for lang in ("python", "java", "cpp", "javascript"):
        assert f"source_{lang}" in b1.parts and f"target_{lang}" in b1.parts
    for defect in REPAIRABLE:
        assert f"repair_{defect}" in b1.parts, defect


def test_oneshot_examples_are_valid_and_follow_their_interface(b2):
    """Checks that every synthetic example passes the static checks of its descriptor.

    Args:
        b2: Texts of arm B2.
    """
    assert sorted(b2.examples) == sorted(DIRECTIONS)
    for (src, tgt), ex in b2.examples.items():
        assert check(ex.source, src, ex.interface).ok, (src, tgt)
        assert check(ex.answer, tgt, ex.interface).ok, (src, tgt)


def test_interface_backward_to_python_asks_for_top_level_functions(b1):
    """Checks that a Python target asks for top-level functions and no top-level statements.

    Args:
        b1: Texts of arm B1.
    """
    text = render_interface(EXPECTED, PY, b1.parts)
    assert "at the top level, not inside a class" in text and "`count_pairs`" in text
    assert "runs nothing at the top level" in text


def test_interface_to_java_asks_for_static_methods(b1):
    """Checks that a Java target asks for static methods of a single class.

    Args:
        b1: Texts of arm B1.
    """
    text = render_interface(EXPECTED, JAVA, b1.parts)
    assert "static methods of a single class" in text


def test_interface_of_a_class_and_of_a_program(b1):
    """Checks the requirements of a class with methods and of a complete Java program.

    Args:
        b1: Texts of arm B1.
    """
    iface = Interface(classes=(("Solution", ("hasCloseElements",)),))
    text = render_interface(iface, PY, b1.parts)
    assert "class `Solution`" in text and "`hasCloseElements`" in text
    prog = render_interface(Interface(program=True), JAVA, b1.parts)
    assert "runs statements at the top level" in prog and "class named `Main`" in prog


def test_user_message_inserts_code_last(b1):
    """Checks that placeholders inside the code are not replaced.

    Args:
        b1: Texts of arm B1.
    """
    code = 'print("{{ language }} {{ interface }}")\n'
    text = user_message(b1, code, PY, JS, Interface(program=True))
    assert 'print("{{ language }} {{ interface }}")' in text
    assert "```python\n" in text and "```javascript block" in text


def test_forward_request_is_the_one_way_request(b1):
    """Checks that the forward request of T2.3 is the one-way request, so M6 reuses it.

    Args:
        b1: Texts of arm B1.
    """
    js = "const f = (x) => x + 1;\n"
    forward = conversation(b1, js, JS, PY, describe(js, JS))
    one_way = conversation(b1, js, JS, PY, describe(js, JS))
    assert forward == one_way and len(forward) == 2


def test_b2_adds_one_example_exchange(b2):
    """Checks that arm B2 adds one user/assistant exchange with the example.

    Args:
        b2: Texts of arm B2.
    """
    msgs = conversation(b2, PY_SRC, PY, JAVA, EXPECTED)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[2]["content"].startswith("```java\n")


def test_repair_message_names_the_defects(b1):
    """Checks that the repair message names the wrapped and the renamed functions.

    Args:
        b1: Texts of arm B1.
    """
    result = check(PY_WRAPPED, PY, EXPECTED)
    text = repair_message(b1, result.defects, result, PY)
    assert "not inside a class or another function: `count_pairs`" in text
    assert "`Main`" in text and "```python block" in text
    camel = check(PY_CAMEL, PY, EXPECTED)
    assert "`countPairs` must be `count_pairs`" in repair_message(b1, camel.defects, camel, PY)


def test_without_repair_one_call_and_defects_recorded(b1):
    """Checks that without repair there is one call and the defects are recorded.

    Args:
        b1: Texts of arm B1.
    """
    llm = FakeLLM([fence(PY_WRAPPED, "python")])
    [leg] = translate_many(llm.generate, select, b1, [Job(JAVA_OK, JAVA, PY, EXPECTED)])
    assert len(llm.calls) == 1
    assert leg.defects == ("entry_wrapped", "extra_class") and not leg.repair_used


def test_repair_is_accepted_only_when_strictly_better(b1):
    """Checks that only the answers with defects get a repair turn, kept only if strictly better.

    Args:
        b1: Texts of arm B1.
    """
    llm = FakeLLM(
        [fence(PY_WRAPPED, "python"), fence(PY_OK, "python"), fence(PY_CAMEL, "python")],
        [fence(PY_OK, "python"), fence(PY_WRAPPED, "python")],
    )
    jobs = [Job(JAVA_OK, JAVA, PY, EXPECTED)] * 3
    legs = translate_many(llm.generate, select, b1, jobs, repair=True)
    assert len(llm.calls) == 2 and len(llm.calls[1]) == 2
    fixed, untouched, worse = legs
    assert fixed.repair_accepted and fixed.code == PY_OK and fixed.defects == ()
    assert fixed.first_defects == ("entry_wrapped", "extra_class")
    assert not untouched.repair_used
    assert worse.repair_used and not worse.repair_accepted and worse.code == PY_CAMEL
    roles = [m["role"] for m in llm.calls[1][0]]
    assert roles == ["system", "user", "assistant", "user"]


def test_extraction_failure_is_repaired(b1):
    """Checks that an answer without a code block gets a repair turn that names the problem.

    Args:
        b1: Texts of arm B1.
    """
    llm = FakeLLM(["I cannot do that."], [fence(PY_OK, "python")])
    [leg] = translate_many(
        llm.generate, select, b1, [Job(JAVA_OK, JAVA, PY, EXPECTED)], repair=True
    )
    assert "does not contain a Python code block" in llm.calls[1][0][-1]["content"]
    assert leg.code == PY_OK and leg.first_defects == ("extract_fail",)


def test_repair_never_introduces_a_fatal_defect(b1):
    """Checks that a repair with a new fatal defect is refused.

    First answer: wrapped, extra_class and stray_toplevel (3 defects, none fatal). Repair: only
    syntax_error (1 defect, but fatal and new), so the first answer is kept.

    Args:
        b1: Texts of arm B1.
    """
    first = PY_WRAPPED + "\nprint(Main.count_pairs([1], 2))\n"
    broken = "def count_pairs(items, limit)\n    return 1\n"
    llm = FakeLLM([fence(first, "python")], [fence(broken, "python")])
    [leg] = translate_many(
        llm.generate, select, b1, [Job(JAVA_OK, JAVA, PY, EXPECTED)], repair=True
    )
    assert leg.first_defects == ("entry_wrapped", "extra_class", "stray_toplevel")
    assert leg.repair_used and not leg.repair_accepted and leg.code == first


def test_repair_may_keep_a_fatal_defect_already_there(b1):
    """Checks that a repair may keep a fatal defect that the first answer already had.

    First answer: truncated and without a block (truncated, extract_fail). Repair: truncated but
    valid (only truncated, already there), so the repair is kept.

    Args:
        b1: Texts of arm B1.
    """
    llm = FakeLLM(
        [Fake("```python\ndef count_pairs(", truncated=True)],
        [Fake(fence(PY_OK, "python"), truncated=True)],
    )
    [leg] = translate_many(
        llm.generate, select, b1, [Job(JAVA_OK, JAVA, PY, EXPECTED)], repair=True
    )
    assert leg.first_defects == ("truncated", "extract_fail")
    assert leg.repair_accepted and leg.defects == ("truncated",)


JAVA_ORIG_KEEP = (
    "import java.util.*;\n\nclass Solution {\n"
    "    public int countOdd(List<Integer> xs) {\n        return 0;\n    }\n}\n"
)
JAVA_BACK_TYPES = (
    "class Solution {\n    boolean countOdd(List<Integer> xs) {\n        return true;\n    }\n}\n"
)


def test_keep_lines_only_on_the_backward_request(b1):
    """Checks that only the way back asks to keep the signatures and imports of the original.

    Args:
        b1: Texts of arm B1.
    """
    keep = keep_of(JAVA_ORIG_KEEP, JAVA)
    iface = describe(JAVA_ORIG_KEEP, JAVA)
    back = render_interface(iface, JAVA, b1.parts, keep)
    assert "Keep exactly these signatures" in back
    assert "  `public int countOdd(List<Integer> xs)`" in back
    assert "  `import java.util.*;`" in back
    assert "Keep exactly" not in render_interface(iface, PY, b1.parts)


def test_repair_names_changed_signatures_and_missing_imports(b1):
    """Checks that the repair message names the changed signatures and the missing imports.

    Args:
        b1: Texts of arm B1.
    """
    job = Job(
        "def countOdd(xs):\n    return 0\n", PY, JAVA, describe(JAVA_ORIG_KEEP, JAVA),
        keep_of(JAVA_ORIG_KEEP, JAVA),
    )  # fmt: skip
    fixed = JAVA_ORIG_KEEP.replace("return 0", "return 1")
    llm = FakeLLM([fence(JAVA_BACK_TYPES, "java")], [fence(fixed, "java")])
    [leg] = translate_many(llm.generate, select, b1, [job], repair=True)
    assert leg.first_defects == ("signature_changed", "import_missing")
    text = llm.calls[1][0][-1]["content"]
    assert "were changed and must be written exactly" in text
    assert "`public int countOdd(List<Integer> xs)`" in text and "`import java.util.*;`" in text
    assert leg.repair_accepted and leg.defects == () and leg.code == fixed
