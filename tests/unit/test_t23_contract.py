"""Descrittore, controlli statici e stato delle traduzioni (P0 del decision log «TR»).

Casi sintetici scritti a mano, equivalenti ai difetti visti negli 8 casi del test (nessun codice
preso dai dataset del benchmark): classe contenitore rimasta, nomi in camelCase, ``print`` di
esempio, Java non valido per un helper annidato; più i casi che non devono essere segnalati
(classi vere, programmi completi, contenitore Java).
"""

from bench.attacks.t2.contract import Interface, check, check_kept, describe, keep_of, syntax_ok
from bench.attacks.translation_status import translation_status
from bench.domain.enums import Language

PY, JAVA, CPP, JS = Language.PYTHON, Language.JAVA, Language.CPP, Language.JAVASCRIPT

PY_FUNC = '''from typing import List


def count_pairs(items: List[int], limit: int) -> int:
    """Count pairs below limit.
    >>> count_pairs([1, 2], 4)
    1
    """
    def below(a, b):
        return a + b < limit
    total = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if below(items[i], items[j]):
                total += 1
    return total
'''

PY_WRAPPED = """class Main:
    @staticmethod
    def count_pairs(items, limit):
        total = 0
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if items[i] + items[j] < limit:
                    total += 1
        return total
"""

PY_CAMEL = """def countPairs(items, limit):
    return sum(1 for i in range(len(items)) for j in range(i + 1, len(items))
               if items[i] + items[j] < limit)
"""

PY_STRAY = PY_FUNC + "\nprint(count_pairs([1, 2, 3], 4))\n"

JAVA_CONTAINER = """import java.util.*;

public class Main {
    private static boolean below(int a, int b, int limit) {
        return a + b < limit;
    }

    public static int count_pairs(List<Integer> items, int limit) {
        int total = 0;
        for (int i = 0; i < items.size(); i++) {
            for (int j = i + 1; j < items.size(); j++) {
                if (below(items.get(i), items.get(j), limit)) total++;
            }
        }
        return total;
    }
}
"""

JAVA_NESTED_INVALID = """public class Main {
    public static int count_pairs(int[] items, int limit) {
        public static boolean below(int a, int b) {
            return a + b < limit;
        }
        return 0;
    }
}
"""

JAVA_WITH_MAIN = JAVA_CONTAINER.replace(
    "        return total;\n    }\n}",
    "        return total;\n    }\n\n    public static void main(String[] args) {\n"
    "        System.out.println(count_pairs(Arrays.asList(1, 2), 4));\n    }\n}",
)

JAVA_SOLUTION = """import java.util.*;

class Solution {
    public int countPairs(List<Integer> items, int limit) {
        return 0;
    }
}
"""

PY_CLASS = """class Ledger:
    def __init__(self):
        self.rows = []

    def add(self, value):
        self.rows.append(value)
"""

PY_PROGRAM = """n = int(input())
values = list(map(int, input().split()))
print(sum(values) % n)
"""

PY_CONSTANT = "MOD = 10 ** 9 + 7\n\n\ndef f(x):\n    return x % MOD\n"

JS_ARROW = """const countPairs = (items, limit) => {
  let total = 0;
  for (let i = 0; i < items.length; i++) {
    for (let j = i + 1; j < items.length; j++) {
      if (items[i] + items[j] < limit) total++;
    }
  }
  return total;
};
"""

JS_PROGRAM = """const lines = require('fs').readFileSync(0, 'utf8').trim().split('\\n');
const n = Number(lines[0]);
console.log(n * 2);
"""

JS_CLASS_WRAPPED = """class Main {
  static countPairs(items, limit) {
    return 0;
  }
}
"""

CPP_FUNC = """#include <vector>
using namespace std;

int count_pairs(vector<int> items, int limit) {
    int total = 0;
    return total;
}
"""

CPP_PROGRAM = CPP_FUNC + "\nint main() {\n    return 0;\n}\n"


# ------------------------------------------------------------------------------ descrittore


def test_describe_python_function_ignores_nested_helper():
    iface = describe(PY_FUNC, PY)
    assert iface == Interface(functions=("count_pairs",), classes=(), program=False)


def test_describe_python_real_class_and_program():
    assert describe(PY_CLASS, PY).classes == (("Ledger", ("__init__", "add")),)
    assert describe(PY_PROGRAM, PY).program is True
    assert describe(PY_CONSTANT, PY).program is False  # costante senza chiamate
    assert describe(PY_STRAY, PY).program is True


def test_describe_java_container_and_main():
    iface = describe(JAVA_CONTAINER, JAVA)
    assert iface.functions == ()
    assert iface.classes == (("Main", ("below", "count_pairs")),)
    assert iface.program is False
    assert describe(JAVA_WITH_MAIN, JAVA).program is True


def test_describe_javascript_arrow_and_program():
    assert describe(JS_ARROW, JS) == Interface(functions=("countPairs",))
    assert describe(JS_PROGRAM, JS).program is True


def test_describe_cpp_main_is_program_not_function():
    assert describe(CPP_FUNC, CPP) == Interface(functions=("count_pairs",))
    iface = describe(CPP_PROGRAM, CPP)
    assert iface.functions == ("count_pairs",) and iface.program is True


# ------------------------------------------------------------------------- controlli statici


def test_python_class_wrapper_is_wrapped():
    result = check(PY_WRAPPED, PY, describe(PY_FUNC, PY))
    assert result.defects == ("entry_wrapped", "extra_class")


def test_camel_case_rename_is_detected_with_new_name():
    result = check(PY_CAMEL, PY, describe(PY_FUNC, PY))
    assert result.defects == ("entry_renamed",)
    assert result.renamed == {"count_pairs": "countPairs"}


def test_example_print_is_stray_toplevel():
    assert check(PY_STRAY, PY, describe(PY_FUNC, PY)).defects == ("stray_toplevel",)


def test_java_nested_method_is_syntax_error():
    assert not syntax_ok(JAVA_NESTED_INVALID, JAVA)
    assert check(JAVA_NESTED_INVALID, JAVA, describe(PY_FUNC, PY)).defects == ("syntax_error",)


def test_java_container_class_is_allowed_for_functions():
    assert check(JAVA_CONTAINER, JAVA, describe(PY_FUNC, PY)).ok


def test_java_main_added_to_functions_is_stray():
    assert check(JAVA_WITH_MAIN, JAVA, describe(PY_FUNC, PY)).defects == ("stray_toplevel",)


def test_real_class_kept_is_ok_and_lost_is_class_missing():
    expected = describe(PY_CLASS, PY)
    assert check(PY_CLASS, PY, expected).ok
    assert check("def add(value):\n    return value\n", PY, expected).defects == ("class_missing",)


def test_java_solution_through_python_keeps_class_and_methods():
    expected = describe(JAVA_SOLUTION, JAVA)
    good = "class Solution:\n    def countPairs(self, items, limit):\n        return 0\n"
    snake = "class Solution:\n    def count_pairs(self, items, limit):\n        return 0\n"
    assert check(good, PY, expected).ok
    result = check(snake, PY, expected)
    assert result.defects == ("entry_renamed",)
    assert result.renamed == {"Solution.countPairs": "Solution.count_pairs"}


def test_program_stays_program():
    assert check(PY_PROGRAM, PY, describe(JS_PROGRAM, JS)).ok


def test_js_static_method_wrapper_is_wrapped():
    result = check(JS_CLASS_WRAPPED, JS, describe(JS_ARROW, JS))
    assert result.defects == ("entry_wrapped", "extra_class")


def test_truncated_is_reported_even_when_code_parses():
    assert check(PY_FUNC, PY, describe(PY_FUNC, PY), truncated=True).defects == ("truncated",)


def test_python_needs_ast_parse_too():
    assert not syntax_ok("", PY)
    assert syntax_ok(PY_FUNC, PY)


# ------------------------------------------------------------------------- stato del campione


def test_status_roundtrip_ok_with_pivot_flag():
    status = translation_status(
        PY_FUNC, PY, PY_FUNC, PY, intermediate=JAVA_NESTED_INVALID, pivot=JAVA,
        entry_point="count_pairs",
    )  # fmt: skip
    assert status.state == "interface_ok"
    assert status.pivot_syntax_error is True
    assert status.entry == "kept"


def test_status_wrapped_entry():
    status = translation_status(PY_FUNC, PY, PY_WRAPPED, PY, entry_point="count_pairs")
    assert status.state == "entry_wrapped"
    assert status.entry == "wrapped"


def test_status_extraction_failures():
    assert translation_status(PY_FUNC, PY, None, PY, forward_failed=True).state == (
        "extract_fail_forward"
    )
    assert translation_status(PY_FUNC, PY, None, PY).state == "extract_fail_backward"


def test_status_one_way_python_to_javascript_keeps_names():
    js = "function count_pairs(items, limit) {\n  return 0;\n}\n"
    status = translation_status(PY_FUNC, PY, js, JS, entry_point="count_pairs")
    assert status.state == "interface_ok" and status.entry == "kept"
    camel = translation_status(PY_FUNC, PY, JS_ARROW, JS)
    assert camel.state == "entry_renamed" and camel.renamed == {"count_pairs": "countPairs"}


# ------------------------------------------- funzioni assegnate (revisione di Simone, P0)
# Le chiamate dentro il corpo di una funzione assegnata non si eseguono al caricamento: la
# definizione non è un'istruzione di primo livello e non dà ``stray_toplevel``.

JS_ASSIGNED = {
    "const_arrow": "const hasCloseElements = (numbers, threshold) => {\n"
    "  for (let i = 0; i < numbers.length; i++) {\n"
    "    if (Math.abs(numbers[i] - threshold) < 1) return true;\n"
    "  }\n"
    "  return false;\n"
    "};\n",
    "const_function": "const f = function(a, b) {\n  return Math.max(a, b);\n};\n",
    "let_arrow_expr": "let g = (xs) => xs.map(y => y * 2);\n",
    "var_named_function": "var h = function inner(n) { return n <= 1 ? 1 : n * inner(n - 1); };\n",
}


def test_javascript_assigned_functions_are_functions_not_program():
    expected = {
        "const_arrow": ("hasCloseElements",),
        "const_function": ("f",),
        "let_arrow_expr": ("g",),
        "var_named_function": ("h",),
    }
    for key, code in JS_ASSIGNED.items():
        iface = describe(code, JS)
        assert iface == Interface(functions=expected[key]), key
        assert check(code, JS, Interface(functions=expected[key])).ok, key


def test_javascript_call_at_load_is_still_program():
    assert describe("const n = parseInt('3');\nconst f = (x) => x + n;\n", JS).program is True
    assert describe("const f = (x) => x + 1;\nconsole.log(f(2));\n", JS).program is True
    assert check(
        "const fs = require('fs');\nconst f = (x) => fs.existsSync(x);\n",
        JS,
        Interface(functions=("f",)),
    ).ok


def test_python_lambda_assignment_is_a_function():
    code = "f = lambda xs: sorted(xs)\n\n\ndef g(ys):\n    return f(ys)\n"
    assert describe(code, PY) == Interface(functions=("f", "g"))
    assert describe("n = int('3')\n", PY).program is True


def test_wrapped_and_renamed_together():
    code = "class Main:\n    @staticmethod\n    def countPairs(items, limit):\n        return 0\n"
    result = check(code, PY, Interface(functions=("count_pairs",)))
    assert result.defects == ("entry_wrapped", "entry_renamed", "extra_class")
    assert result.wrapped == ("count_pairs",) and result.renamed == {"count_pairs": "countPairs"}


# ------------------------------------------ ritorno: import e firme dell'originale (opzione A)
# Casi sintetici che riproducono i difetti visti nella prova breve di P1 (Java -> Python -> Java):
# tipi cambiati nella firma (int -> BigInteger, int -> boolean) e `import java.util.*;` perso.

JAVA_ORIG = """import java.util.*;
import java.lang.*;

class Solution {
    public boolean isOdd(int n) {
        return n % 2 != 0;
    }

    public int countOdd(List<Integer> xs) {
        int c = 0;
        for (int x : xs) {
            if (isOdd(x)) {
                c++;
            }
        }
        return c;
    }
}
"""

JAVA_BACK_OK = """import java.util.*;
import java.lang.*;

class Solution {
    boolean isOdd(int n) {
        return n % 2 != 0;
    }

    static int countOdd(List<Integer> xs) {
        return (int) xs.stream().filter(x -> x % 2 != 0).count();
    }
}
"""

JAVA_BACK_BAD = """import java.math.BigInteger;

class Solution {
    boolean isOdd(BigInteger n) {
        return n.testBit(0);
    }

    boolean countOdd(List<Integer> xs) {
        return true;
    }
}
"""

CPP_ORIG = """#include<stdio.h>
#include<vector>
using namespace std;
long long total(vector<int> xs){
    long long s = 0;
    for (int x : xs) s += x;
    return s;
}
"""


def test_keep_of_java_imports_and_signatures():
    keep = keep_of(JAVA_ORIG, JAVA)
    assert keep.imports == ("import java.util.*;", "import java.lang.*;")
    assert keep.signatures == (
        "public boolean isOdd(int n)",
        "public int countOdd(List<Integer> xs)",
    )


def test_check_kept_ignores_modifiers_and_spaces():
    assert check_kept(JAVA_BACK_OK, JAVA, keep_of(JAVA_ORIG, JAVA)).defects == ()


def test_check_kept_finds_changed_types_and_lost_imports():
    got = check_kept(JAVA_BACK_BAD, JAVA, keep_of(JAVA_ORIG, JAVA))
    assert got.defects == ("signature_changed", "import_missing")
    assert got.signatures == (
        "public boolean isOdd(int n)",
        "public int countOdd(List<Integer> xs)",
    )
    assert got.imports == ("import java.util.*;", "import java.lang.*;")


def test_keep_of_cpp_and_python():
    keep = keep_of(CPP_ORIG, CPP)
    assert keep.imports == ("#include<stdio.h>", "#include<vector>", "using namespace std;")
    assert keep.signatures == ("long long total(vector<int> xs)",)
    back = CPP_ORIG.replace("long long total(vector<int> xs)", "int total(vector<long> xs)")
    assert check_kept(back, CPP, keep).defects == ("signature_changed",)
    py = keep_of("from typing import List\n\n\ndef f(xs: List[int]) -> int:\n    return 0\n", PY)
    assert py.imports == ("from typing import List",) and py.signatures == ()  # Python: no firme


def test_status_reports_kept_defects_only_in_the_same_language():
    status = translation_status(JAVA_ORIG, JAVA, JAVA_BACK_BAD, JAVA)
    assert "signature_changed" in status.defects and "import_missing" in status.defects
    assert translation_status(JAVA_ORIG, JAVA, JAVA_BACK_OK, JAVA).state == "interface_ok"
