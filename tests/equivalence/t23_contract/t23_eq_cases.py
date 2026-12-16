"""Cases of the T2.3 equivalence tests: inputs, the calls under test and an exact encoding.

The tests in this folder pin the behaviour of the translation contract as it was at commit
``852a359`` (branch ``refactor-t23``, before any refactoring) of:

- :mod:`bench.attacks.t2.contract` (interface descriptor, static checks, kept imports and
  signatures);
- :mod:`bench.attacks.translation_status` (per-sample translation state);
- :mod:`bench.attacks.t2.roundtrip` (attack T2.3 with a fake LLM, both the v1 path and the
  translation contract).

Each case is run and its result is encoded by :func:`encode`, which keeps types, field order and
dictionary order (a tuple and a list, or two dictionaries with the same items in another order,
give different encodings). The expected encodings live in ``data/<group>.json`` and were produced
by running :func:`compute_group` at that commit. The conversations sent to the fake LLM are
stored as a SHA-256 digest of their JSON text, so the files stay small while any change in a
prompt still shows up.

No case has two new top-level functions with the same name up to style
(``has_close_elements`` and ``hasCloseElements``): with two such candidates the name reported as
renamed depends on the iteration order of a set of strings, which changes with
``PYTHONHASHSEED``.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import random
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

# The package bench.attacks.t2 must be imported before bench.attacks.translation_status:
# importing translation_status first ends in a circular import (t2 -> roundtrip -> status).
from bench.attacks.t2 import contract, roundtrip  # isort: skip
from bench.attacks import translation_status as ts
from bench.attacks.base import AttackContext
from bench.attacks.llm import Completion
from bench.config.builder import config_dir
from bench.domain.enums import Language
from bench.domain.errors import ConfigError
from bench.domain.models import Problem
from bench.lang.parsers import default_parsers

DATA = Path(__file__).resolve().parent / "data"
GROUPS = ("contract", "status", "roundtrip")

# --------------------------------------------------------------------------------- encoding


def encode(obj: Any) -> Any:
    """JSON-ready encoding that keeps types and order.

    Raises:
        TypeError: for a type that the cases do not expect.
    """
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, enum.Enum):
        return {"enum": type(obj).__name__, "value": encode(obj.value)}
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            "dataclass": type(obj).__name__,
            "fields": [[f.name, encode(getattr(obj, f.name))] for f in dataclasses.fields(obj)],
        }
    if isinstance(obj, tuple):
        return {"tuple": [encode(x) for x in obj]}
    if isinstance(obj, list):
        return {"list": [encode(x) for x in obj]}
    if isinstance(obj, (set, frozenset)):
        items = sorted((encode(x) for x in obj), key=lambda x: json.dumps(x, sort_keys=True))
        return {type(obj).__name__: items}
    if isinstance(obj, dict):
        return {"dict": [[encode(k), encode(v)] for k, v in obj.items()]}
    raise TypeError(f"unexpected type in an equivalence case: {type(obj).__name__}")


def run(call: Callable[[], Any]) -> Any:
    """Encoded result of ``call``, or the type and message of the exception it raises."""
    try:
        return {"returns": encode(call())}
    except Exception as e:  # noqa: BLE001 - the exception itself is the pinned behaviour
        return {"raises": type(e).__name__, "message": str(e)}


def digest(obj: Any) -> str:
    """SHA-256 of the JSON text of ``obj`` (keys in insertion order)."""
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dump(results: dict[str, Any]) -> str:
    """Text of a ``data/<group>.json`` file."""
    return json.dumps(results, ensure_ascii=False, indent=1) + "\n"


def load(group: str) -> dict[str, Any]:
    """Expected results of a group."""
    return json.loads((DATA / f"{group}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------- snippets

SNIPPETS: dict[str, tuple[str, str]] = {
    "py_basic": ("python", "def has_close_elements(numbers, threshold):\n    return False\n"),
    "py_rich": (
        "python",
        '"""Module docstring."""\n'
        "import math\n"
        "from typing import List\n"
        "\n"
        "add = lambda a, b: a + b\n"
        "LIMIT = 10\n"
        "\n"
        "\n"
        "@cache\n"
        "def outer(x):\n"
        "    def inner(y):\n"
        "        return y\n"
        "    return inner(x)\n"
        "\n"
        "\n"
        "class Solution:\n"
        "    @staticmethod\n"
        "    def solve(n):\n"
        "        return n\n"
        "\n"
        "    def helper(self):\n"
        "        pass\n"
        "\n"
        "\n"
        "N = int('3')\n"
        "print(outer(N))\n",
    ),
    "py_wrapped": (
        "python",
        "class Main:\n"
        "    @staticmethod\n"
        "    def has_close_elements(numbers, threshold):\n"
        "        return False\n",
    ),
    "py_wrapped_renamed": (
        "python",
        "class Main:\n"
        "    @staticmethod\n"
        "    def hasCloseElements(numbers, threshold):\n"
        "        return False\n",
    ),
    "py_renamed_program": (
        "python",
        "def hasCloseElements(numbers, threshold):\n"
        "    return False\n"
        "\n"
        "\n"
        "print(hasCloseElements([1.0], 0.5))\n",
    ),
    "py_solution_class": (
        "python",
        "class Solution:\n"
        "    def hasCloseElements(self, numbers, threshold):\n"
        "        return False\n",
    ),
    "py_syntax": ("python", "def f(:\n    pass\n"),
    "py_ast_only": ("python", "return 1\n"),
    "py_empty": ("python", "   \n"),
    "js_basic": (
        "javascript",
        "function hasCloseElements(numbers, threshold) {\n  return false;\n}\n",
    ),
    "js_rich": (
        "javascript",
        "'use strict';\n"
        "const fs = require('fs');\n"
        "const f = (x) => Math.abs(x);\n"
        "const g = function (y) { return y; };\n"
        "class Foo {\n"
        "  bar() { return 1; }\n"
        "  static baz() { return 2; }\n"
        "}\n"
        "function* gen() { yield 1; }\n"
        "module.exports = { f };\n"
        "const n = parseInt('3');\n"
        "console.log(f(n));\n",
    ),
    "js_module": (
        "javascript",
        "import { readFileSync } from 'fs';\n"
        "export function h() { return 0; }\n"
        "export const k = () => 1;\n",
    ),
    "js_wrapped": (
        "javascript",
        "class Main {\n"
        "  static has_close_elements(numbers, threshold) {\n"
        "    return false;\n"
        "  }\n"
        "}\n",
    ),
    "js_syntax": ("javascript", "function f( {\n"),
    "java_solution": (
        "java",
        "import java.util.*;\n"
        "import java.lang.*;\n"
        "\n"
        "class Solution {\n"
        "    public boolean hasCloseElements(List<Double> numbers, double threshold) {\n"
        "        return false;\n"
        "    }\n"
        "}\n",
    ),
    "java_solution_changed": (
        "java",
        "class Solution {\n"
        "    public static boolean hasCloseElements(\n"
        "            ArrayList<Double> numbers, double threshold) {\n"
        "        return false;\n"
        "    }\n"
        "}\n",
    ),
    "java_main": (
        "java",
        "public class Main {\n"
        "    static int add(int a, int b) { return a + b; }\n"
        "    public static void main(String[] args) {\n"
        "        System.out.println(add(1, 2));\n"
        "    }\n"
        "}\n",
    ),
    "java_rich": (
        "java",
        "interface Shape { double area(); }\n"
        "enum Color { RED, GREEN }\n"
        "record Pair(int a, int b) {}\n"
        "class Box {\n"
        "    Box() {}\n"
        "    int size() { return 0; }\n"
        "    int size(int k) { return k; }\n"
        "}\n",
    ),
    "java_syntax": ("java", "class A {\n  void f() {\n    void g() {}\n  }\n}\n"),
    "cpp_basic": (
        "cpp",
        "#include <vector>\n"
        "#include<string>\n"
        "using namespace std;\n"
        "\n"
        "bool has_close_elements(vector<float> numbers, float threshold) {\n"
        "    return false;\n"
        "}\n",
    ),
    "cpp_rich": (
        "cpp",
        "#include <iostream>\n"
        "using std::cout;\n"
        "namespace ns {\n"
        "int helper(int x) { return x; }\n"
        "}\n"
        "template <typename T>\n"
        "T twice(T x) { return x + x; }\n"
        "struct Point {\n"
        "    int x;\n"
        "    int norm() const { return x; }\n"
        "    int other();\n"
        "};\n"
        "int Point::other() { return 1; }\n"
        "class Acc {\n"
        "public:\n"
        "    void add(int v) { s += v; }\n"
        "private:\n"
        "    int s = 0;\n"
        "};\n"
        "int main() {\n"
        "    cout << ns::helper(1) << std::endl;\n"
        "    return 0;\n"
        "}\n",
    ),
    "cpp_syntax": ("cpp", "int f( {\n"),
}

# (expected interface from, checked code, truncated)
PAIRS: tuple[tuple[str, str, bool], ...] = (
    ("py_basic", "py_basic", False),
    ("py_basic", "py_wrapped", False),
    ("py_basic", "py_wrapped_renamed", False),
    ("py_basic", "py_renamed_program", False),
    ("py_basic", "py_syntax", True),
    ("py_basic", "py_ast_only", False),
    ("py_basic", "py_empty", False),
    ("py_basic", "py_basic", True),
    ("py_rich", "py_rich", False),
    ("py_rich", "py_basic", False),
    ("py_basic", "js_basic", False),
    ("py_basic", "js_wrapped", False),
    ("py_basic", "java_solution", False),
    ("py_basic", "java_main", False),
    ("py_basic", "cpp_basic", False),
    ("js_basic", "py_basic", False),
    ("js_basic", "js_basic", False),
    ("js_rich", "js_rich", False),
    ("js_rich", "js_basic", False),
    ("js_module", "js_module", False),
    ("java_solution", "py_solution_class", False),
    ("java_solution", "java_solution", False),
    ("java_solution", "java_solution_changed", False),
    ("java_solution", "java_main", False),
    ("java_main", "java_main", False),
    ("java_rich", "java_rich", False),
    ("java_rich", "java_solution", False),
    ("java_solution", "java_syntax", False),
    ("cpp_basic", "cpp_basic", False),
    ("cpp_basic", "cpp_rich", False),
    ("cpp_rich", "cpp_rich", False),
    ("cpp_basic", "java_solution", False),
    ("cpp_basic", "cpp_syntax", False),
)


def _check_call(
    exp_code: str, exp_lang: str, got_code: str, got_lang: str, truncated: bool
) -> Callable[[], Any]:
    parsers = default_parsers()

    def call() -> Any:
        expected = contract.describe(exp_code, exp_lang, parsers)
        return contract.check(got_code, got_lang, expected, truncated=truncated, parsers=parsers)

    return call


def _contract_cases() -> dict[str, Callable[[], Any]]:
    parsers = default_parsers()
    cases: dict[str, Callable[[], Any]] = {}
    for name, (lang, code) in SNIPPETS.items():
        cases[f"describe/{name}"] = lambda c=code, lg=lang: contract.describe(c, lg, parsers)
        cases[f"all_function_names/{name}"] = lambda c=code, lg=lang: contract.all_function_names(
            c, lg, parsers
        )
        cases[f"syntax_ok/{name}"] = lambda c=code, lg=lang: contract.syntax_ok(c, lg, parsers)
        cases[f"keep_of/{name}"] = lambda c=code, lg=lang: contract.keep_of(c, lg, parsers)
    for exp, got, truncated in PAIRS:
        exp_lang, exp_code = SNIPPETS[exp]
        got_lang, got_code = SNIPPETS[got]
        key = f"{exp}->{got}{'/truncated' if truncated else ''}"
        cases[f"check/{key}"] = _check_call(exp_code, exp_lang, got_code, got_lang, truncated)
        if exp_lang == got_lang:
            cases[f"check_kept/{key}"] = lambda e=exp_code, g=got_code, gl=got_lang: (
                contract.check_kept(g, gl, contract.keep_of(e, gl, parsers), parsers)
            )
    def java_keep() -> contract.Keep:
        return contract.keep_of(SNIPPETS["java_solution"][1], "java", parsers)

    cases.update(
        {
            "default_parsers/describe": lambda: contract.describe(SNIPPETS["py_rich"][1], "python"),
            "default_parsers/check": lambda: contract.check(
                SNIPPETS["py_wrapped"][1],
                "python",
                contract.Interface(functions=("has_close_elements",)),
            ),
            "invalid_language/describe": lambda: contract.describe("x = 1\n", "klingon", parsers),
            "invalid_language/all_function_names": lambda: contract.all_function_names(
                "x = 1\n", "klingon", parsers
            ),
            "invalid_language/keep_of": lambda: contract.keep_of("x = 1\n", "klingon", parsers),
            "invalid_language/syntax_ok": lambda: contract.syntax_ok("x = 1\n", "klingon", parsers),
            "invalid_language/syntax_ok_blank": lambda: contract.syntax_ok(
                "  ", "klingon", parsers
            ),
            "invalid_language/check": lambda: contract.check(
                "x = 1\n", "klingon", contract.Interface(), parsers=parsers
            ),
            "invalid_language/check_kept_empty_keep": lambda: contract.check_kept(
                "x = 1\n", "klingon", contract.Keep(), parsers
            ),
            "invalid_language/check_kept_none_keep": lambda: contract.check_kept(
                "x = 1\n", "klingon", None, parsers
            ),
            "invalid_language/check_kept_blank_code": lambda: contract.check_kept(
                "  \n", "klingon", java_keep(), parsers
            ),
            "invalid_language/check_kept_with_keep": lambda: contract.check_kept(
                "x = 1\n", "klingon", java_keep(), parsers
            ),
            "check_kept/blank_code": lambda: contract.check_kept("", "java", java_keep(), parsers),
            "keep/bool_empty": lambda: bool(contract.Keep()),
            "keep/bool_imports_only": lambda: bool(contract.Keep(imports=("import x;",))),
            "interface/accessors": lambda: (
                contract.describe(SNIPPETS["java_rich"][1], "java", parsers).class_names,
                contract.describe(SNIPPETS["java_rich"][1], "java", parsers).methods(),
            ),
            # one unknown name only: several unknown names share the same sort key and keep the
            # iteration order of a set of strings, which depends on PYTHONHASHSEED
            "merge_defects/mixed": lambda: contract.merge_defects(
                ("extra_class", "truncated"), ["unknown_name", "syntax_error", "truncated"], ()
            ),
            "merge_defects/none": lambda: contract.merge_defects(),
            "constants/defects": lambda: contract.DEFECTS,
        }
    )
    return cases


# --------------------------------------------------------------------------------- status


def _status_cases() -> dict[str, Callable[[], Any]]:
    parsers = default_parsers()
    s = {name: code for name, (_, code) in SNIPPETS.items()}
    java_mid = (
        "class Main {\n    static boolean has_close_elements(double[] n, double t) {\n"
        "        return false;\n    }\n}\n"
    )
    return {
        "constants/form_defects": lambda: ts.FORM_DEFECTS,
        "constants/states": lambda: ts.STATES,
        "ok_with_entry": lambda: ts.translation_status(
            s["py_basic"], "python", s["py_basic"], "python",
            intermediate=java_mid, pivot="java", entry_point="has_close_elements", parsers=parsers,
        ),
        "wrapped_with_entry": lambda: ts.translation_status(
            s["py_basic"], "python", s["py_wrapped"], "python",
            entry_point="has_close_elements", parsers=parsers,
        ),
        "renamed_with_entry": lambda: ts.translation_status(
            s["py_basic"], "python", s["py_renamed_program"], "python",
            entry_point="has_close_elements", parsers=parsers,
        ),
        "wrapped_renamed_with_entry": lambda: ts.translation_status(
            s["py_basic"], "python", s["py_wrapped_renamed"], "python",
            entry_point="has_close_elements", parsers=parsers,
        ),
        "missing_with_entry": lambda: ts.translation_status(
            s["py_basic"], "python", s["py_rich"], "python",
            entry_point="has_close_elements", parsers=parsers,
        ),
        "syntax_with_entry": lambda: ts.translation_status(
            s["py_basic"], "python", s["py_syntax"], "python",
            truncated=True, entry_point="has_close_elements", parsers=parsers,
        ),
        "empty_entry_point": lambda: ts.translation_status(
            s["py_basic"], "python", s["py_basic"], "python", entry_point="", parsers=parsers
        ),
        "forward_failed": lambda: ts.translation_status(
            s["py_basic"], "python", None, "python",
            intermediate="class Broken {", pivot="java", forward_failed=True, parsers=parsers,
        ),
        "backward_failed": lambda: ts.translation_status(
            s["py_basic"], "python", None, "python",
            intermediate=java_mid, pivot="java", parsers=parsers,
        ),
        "pivot_without_language": lambda: ts.translation_status(
            s["py_basic"], "python", s["py_basic"], "python", intermediate=java_mid, parsers=parsers
        ),
        "one_way_py_to_js": lambda: ts.translation_status(
            s["py_basic"], "python", s["js_basic"], "javascript",
            entry_point="hasCloseElements", parsers=parsers,
        ),
        "java_kept_defects": lambda: ts.translation_status(
            s["java_solution"], "java", s["java_solution_changed"], "java",
            entry_point="hasCloseElements", parsers=parsers,
        ),
        "java_syntax_no_kept": lambda: ts.translation_status(
            s["java_solution"], "java", s["java_syntax"], "java", parsers=parsers
        ),
        "cpp_program": lambda: ts.translation_status(
            s["cpp_basic"], "cpp", s["cpp_rich"], "cpp",
            entry_point="has_close_elements", parsers=parsers,
        ),
        "default_parsers": lambda: ts.translation_status(
            s["js_rich"], "javascript", s["js_basic"], "javascript", entry_point="f"
        ),
    }


# ------------------------------------------------------------------------------ roundtrip

LLM_PARAMS = {"attacker": "llama31_8b_attacker", "max_new_tokens": 2048, "batch_size": 8}
V1 = {
    **LLM_PARAMS,
    "system_sha256": "ae75394a279ef124e4eb9366dd8fea843a8cdc88b00d236cdb2c335277c7f961",
    "prompt_sha256": "d34ec15ebeb389f92cb2dd701b98a6878269952144aab5d4f92a3eee70659a50",
}
B1 = {
    **LLM_PARAMS,
    "contract": "b1",
    "prompts_sha256": "84b6e012b9eb7931aefd563f5e171e98f45fa17abdefbf336f50c63c40325870",
}
B3 = {
    **LLM_PARAMS,
    "contract": "b2",
    "prompts_sha256": "05edf6798ba713bae7952b9bdc22e9a595a5d420057a101e1e031ace9a22280f",
    "repair": True,
}
_MARK = re.compile(r"\b((?:ID|MID)\d+)\b")


def fence(code: str, tag: str) -> str:
    return f"```{tag}\n{code}```"


class ScriptedLLM:
    """Fake attacker LLM that answers from a script and records every batch it receives.

    The answer depends on the marker (``ID<n>`` in an original, ``MID<n>`` in an intermediate)
    found in the last user message that carries one, and on whether the conversation is a repair
    turn (an assistant message after that request). A script value is a text or a pair
    ``(text, truncated)``; a missing repair answer repeats the first answer.
    """

    def __init__(self, script: dict[tuple[str, str], Any]) -> None:
        self.script = script
        self.calls: list[list[list[dict[str, str]]]] = []

    def _answer(self, conv: list[dict[str, str]]) -> Completion:
        marker, repair = None, False
        for i in range(len(conv) - 1, -1, -1):
            msg = conv[i]
            found = _MARK.search(msg["content"]) if msg["role"] == "user" else None
            if found:
                marker = found.group(1)
                repair = any(m["role"] == "assistant" for m in conv[i + 1 :])
                break
        if marker is None:
            raise AssertionError("no marker in the conversation")
        value = self.script.get((marker, "repair" if repair else "first"))
        if value is None:
            value = self.script[(marker, "first")]
        text, truncated = value if isinstance(value, tuple) else (value, False)
        return Completion(text, 7, truncated)

    def generate(self, convs: Any) -> list[Completion]:
        batch = [list(c) for c in convs]
        self.calls.append(batch)
        return [self._answer(c) for c in batch]


def _problem(language: str, entry_point: str) -> Problem:
    return Problem(
        problem_key="humaneval/0",
        dataset="humanevalplus" if language == "python" else "humanevalpack",
        level="L1",
        language=language,
        split="test",
        prompt_text="",
        entry_point=entry_point,
        canonical_solution=None,
        test_ref=None,
        contamination_risk=False,
        loc_to_generate=None,
    )


PY_SRC = "# ID{n}\ndef count_pairs(items, limit):\n    return 0\n"
JAVA_MID = (
    "// MID{n}\nclass Main {{\n    static int count_pairs(int[] items, int limit) {{\n"
    "        return 0;\n    }}\n}}\n"
)
PY_OK = "def count_pairs(items, limit):\n    return 1\n"
PY_WRAPPED = (
    "class Main:\n    @staticmethod\n    def count_pairs(items, limit):\n        return 1\n"
)
JAVA_SRC = (
    "// ID{n}\nimport java.util.*;\n\nclass Solution {{\n"
    "    public int countOdd(List<Integer> xs) {{\n        return 0;\n    }}\n}}\n"
)
PY_MID_CLASS = "# MID{n}\nclass Solution:\n    def countOdd(self, xs):\n        return 0\n"
JAVA_BACK_NO_IMPORT = (
    "class Solution {\n    public int countOdd(ArrayList<Integer> xs) {\n"
    "        return 1;\n    }\n}\n"
)
JAVA_BACK_OK = (
    "import java.util.*;\n\nclass Solution {\n"
    "    public int countOdd(List<Integer> xs) {\n        return 1;\n    }\n}\n"
)
JS_SRC = "// ID{n}\nfunction countPairs(items, limit) {{\n  return 0;\n}}\n"
PY_MID_JS = "# MID{n}\ndef countPairs(items, limit):\n    return 0\n"
JS_BACK = "function countPairs(items, limit) {\n  return 1;\n}\n"
CPP_SRC = (
    "// ID{n}\n#include <vector>\nusing namespace std;\n"
    "int count_pairs(vector<int> items, int limit) {{\n    return 0;\n}}\n"
)
JAVA_MID_CPP = (
    "// MID{n}\nclass Main {{\n    static int count_pairs(int[] items, int limit) {{\n"
    "        return 0;\n    }}\n}}\n"
)
CPP_BACK = (
    "#include <vector>\nusing namespace std;\n"
    "int count_pairs(vector<int> items, int limit) {\n    return 1;\n}\n"
)


def _py_script(n: int, back: Any, back_repair: Any = None, forward: Any = None) -> dict:
    out = {
        (f"ID{n}", "first"): (
            forward if forward is not None else fence(JAVA_MID.format(n=n), "java")
        ),
        (f"MID{n}", "first"): back,
    }
    if back_repair is not None:
        out[(f"MID{n}", "repair")] = back_repair
    return out


def _scenarios() -> dict[str, tuple[dict, str, list[str], dict, list[str | None]]]:
    """name -> (params, language, codes, script, entry points of the problems or None)."""
    ok = fence(PY_OK, "python")
    wrapped = fence(PY_WRAPPED, "python")
    broken = fence("def count_pairs(items, limit:\n    return 1\n", "python")
    py = {
        "success": ([PY_SRC.format(n=1)], _py_script(1, ok), [None]),
        "success_with_problem": (
            [PY_SRC.format(n=2)], _py_script(2, ok), ["count_pairs"],
        ),
        "backward_wrapped_then_repaired": (
            [PY_SRC.format(n=3)], _py_script(3, wrapped, back_repair=ok), ["count_pairs"],
        ),
        "repair_rejected_syntax": (
            [PY_SRC.format(n=4)], _py_script(4, wrapped, back_repair=broken), [None],
        ),
        "forward_extraction_failed": (
            [PY_SRC.format(n=5)],
            {("ID5", "first"): "no code here", ("ID5", "repair"): "still nothing"},
            ["count_pairs"],
        ),
        # bare text that parses as Python is taken as code by the extractor
        "backward_bare_text_accepted": (
            [PY_SRC.format(n=6)], _py_script(6, "sorry", back_repair="sorry again"), [None],
        ),
        # only a block in another language: the extractor finds no code (step "backward")
        "backward_extraction_failed": (
            [PY_SRC.format(n=12)],
            _py_script(12, fence("int x = 1;\n", "java"), back_repair=fence("int y;\n", "java")),
            [None],
        ),
        "backward_extraction_failed_with_problem": (
            [PY_SRC.format(n=13)],
            _py_script(13, fence("int x = 1;\n", "java"), back_repair=fence("int y;\n", "java")),
            ["count_pairs"],
        ),
        "forward_truncated": (
            [PY_SRC.format(n=7)],
            _py_script(7, ok, forward=(fence(JAVA_MID.format(n=7), "java"), True)),
            [None],
        ),
        "batch_with_empty_and_failure": (
            [PY_SRC.format(n=8), "   \n", PY_SRC.format(n=9), PY_SRC.format(n=10)],
            {
                **_py_script(8, ok),
                ("ID9", "first"): "nothing",
                **_py_script(10, wrapped),
            },
            ["count_pairs", None, "count_pairs", None],
        ),
        "unchanged_translation": (
            [PY_SRC.format(n=11)],
            _py_script(11, fence(PY_SRC.format(n=11), "python")),
            [None],
        ),
    }
    out: dict[str, tuple[dict, str, list[str], dict, list[str | None]]] = {}
    for arm, params in (("v1", V1), ("b1", B1), ("b3", B3)):
        for name, (codes, script, entries) in py.items():
            out[f"{arm}/python/{name}"] = (params, "python", codes, script, entries)
        out[f"{arm}/java/keep"] = (
            params,
            "java",
            [JAVA_SRC.format(n=20)],
            {
                ("ID20", "first"): fence(PY_MID_CLASS.format(n=20), "python"),
                ("MID20", "first"): fence(JAVA_BACK_NO_IMPORT, "java"),
                ("MID20", "repair"): fence(JAVA_BACK_OK, "java"),
            },
            ["countOdd"],
        )
        out[f"{arm}/javascript/success"] = (
            params,
            "javascript",
            [JS_SRC.format(n=21)],
            {
                ("ID21", "first"): fence(PY_MID_JS.format(n=21), "python"),
                ("MID21", "first"): fence(JS_BACK, "javascript"),
            },
            ["countPairs"],
        )
        out[f"{arm}/cpp/success"] = (
            params,
            "cpp",
            [CPP_SRC.format(n=22)],
            {
                ("ID22", "first"): fence(JAVA_MID_CPP.format(n=22), "java"),
                ("MID22", "first"): fence(CPP_BACK, "cpp"),
            },
            ["count_pairs"],
        )
        out[f"{arm}/python/all_empty"] = (params, "python", ["", "  \n"], {}, [None, None])
    return out


def _apply(params: dict, language: str, codes: list[str], script: dict, entries: list) -> Any:
    llm = ScriptedLLM(script)
    attack = roundtrip.RoundTripAttack(dict(params))
    parsers = default_parsers()
    ctxs = [
        AttackContext(
            rng=random.Random(0),
            problem=_problem(language, e) if e is not None else None,
            parsers=parsers,
            llm=llm,  # type: ignore[arg-type]
        )
        for e in entries
    ]
    outcomes = attack.apply_many(codes, Language(language), ctxs)
    return {
        "outcomes": encode(outcomes),
        "manifest_extra": encode(attack.manifest_extra()),
        "llm_batches": [len(batch) for batch in llm.calls],
        "llm_calls_sha256": digest(llm.calls),
    }


def _wrong_sha() -> Any:
    """Error of a wrong ``prompts_sha256``, with the root of the configs replaced by a marker."""
    try:
        bundle = roundtrip.RoundTripAttack({**B3, "prompts_sha256": "0" * 64}).bundle()
    except ConfigError as e:
        return ("ConfigError", str(e).replace(str(config_dir()), "<configs>"))
    return bundle


def _roundtrip_cases() -> dict[str, Callable[[], Any]]:
    cases: dict[str, Callable[[], Any]] = {
        name: (lambda args=args: _apply(*args)) for name, args in _scenarios().items()
    }
    no_llm_ctx = AttackContext(
        rng=random.Random(0), problem=None, parsers=default_parsers(), llm=None
    )
    cases.update(
        {
            "no_llm/b3": lambda: roundtrip.RoundTripAttack(dict(B3)).apply_many(
                [PY_SRC.format(n=30)], "python", [no_llm_ctx]
            ),
            "no_llm/v1": lambda: roundtrip.RoundTripAttack(dict(V1)).apply_many(
                [PY_SRC.format(n=31)], "python", [no_llm_ctx]
            ),
            "apply/single": lambda: (
                roundtrip.RoundTripAttack(dict(B3)).apply(
                    PY_SRC.format(n=32),
                    Language.PYTHON,
                    AttackContext(
                        rng=random.Random(0),
                        problem=None,
                        parsers=default_parsers(),
                        llm=ScriptedLLM(  # type: ignore[arg-type]
                            _py_script(32, fence(PY_OK, "python"))
                        ),
                    ),
                )
            ),
            "params/v1_with_repair": lambda: roundtrip.RoundTripAttack({**V1, "repair": True}),
            "params/unknown_contract": lambda: roundtrip.RoundTripAttack(
                {**LLM_PARAMS, "contract": "b9", "prompts_sha256": "0"}
            ),
            "params/wrong_sha": _wrong_sha,
            "params/v1_bundle": lambda: roundtrip.RoundTripAttack(dict(V1)).bundle(),
            "constants": lambda: (roundtrip.PIVOT, roundtrip.CONTRACTS, roundtrip.PROMPT_FOLDER),
        }
    )
    return cases


def cases(group: str) -> dict[str, Callable[[], Any]]:
    """Cases of a group, by name."""
    return {
        "contract": _contract_cases,
        "status": _status_cases,
        "roundtrip": _roundtrip_cases,
    }[group]()


def compute_group(group: str) -> dict[str, Any]:
    """Encoded results of every case of a group."""
    return {name: run(call) for name, call in cases(group).items()}
