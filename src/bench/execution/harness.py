"""Execution logic of HumanEvalPack taken from ``bigcode-evaluation-harness`` (ADR-001).

The harness (``bigcode_eval/tasks/humanevalpack.py``, ``process_results``) prepares each
generation by language and then calls the metric ``Muennighoff/code_eval_octopack``, which
composes ``generation + "\\n" + test`` and compiles and runs it. The metric is downloaded from
Hugging Face and the module of the harness imports ``evaluate``: neither can be used offline in
the sandbox. This module replicates the same sequence:

- the constants (``IMPORT_HELPER``) are read from the source of the submodule with ``ast``,
  without importing or copying them;
- the preparation by language reproduces the lines of ``process_results``, checked by the tests
  on the source of the submodule (``tests/unit/test_harness.py``);
- commands and outcome rules reproduce ``execute.py`` of ``code_eval_octopack``
  (``g++ -std=c++11 test.cpp -lcrypto -lssl``; ``javac Main.java`` and ``java -cp . Main``;
  ``node test.js``).

Attributes:
    HARNESS_DIR: Folder of the harness submodule, relative to the repository.
    HUMANEVALPACK_TASK: Source of the HumanEvalPack task of the harness.
    COMPILE_CMD: Compile command by language (``None``: no compilation), from
        ``code_eval_octopack/execute.py`` (``unsafe_execute_cpp``, ``_java``, ``_js``).
    RUN_CMD: Run command by language, from the same source.
    JAVA_EMPTY_MAIN: String removed from the Java generations in ``process_results``.
"""

from __future__ import annotations

import ast
import warnings
from functools import lru_cache
from pathlib import Path

from bench.config.builder import repo_root
from bench.domain.enums import Language
from bench.domain.errors import ConfigError

HARNESS_DIR = Path("third_party") / "bigcode-evaluation-harness"
HUMANEVALPACK_TASK = HARNESS_DIR / "bigcode_eval" / "tasks" / "humanevalpack.py"

COMPILE_CMD: dict[Language, list[str] | None] = {
    Language.CPP: ["g++", "-std=c++11", "test.cpp", "-lcrypto", "-lssl"],
    Language.JAVA: ["javac", "Main.java"],
    Language.JAVASCRIPT: None,
}
RUN_CMD: dict[Language, list[str]] = {
    Language.CPP: ["./a.out"],
    Language.JAVA: ["java", "-cp", ".", "Main"],
    Language.JAVASCRIPT: ["node", "test.js"],
}
JAVA_EMPTY_MAIN = "public class Main {\n    }"


def harness_source(root: Path | None = None) -> str:
    """Reads the source of ``humanevalpack.py`` of the submodule.

    Args:
        root: Root of the repository; ``None`` uses ``repo_root()``.

    Returns:
        The source.

    Raises:
        ConfigError: If the submodule is not initialised.
    """
    path = (root or repo_root()) / HUMANEVALPACK_TASK
    if not path.is_file():
        raise ConfigError(f"{path} not found: initialise the bigcode-evaluation-harness submodule")
    return path.read_text(encoding="utf-8")


@lru_cache(maxsize=1)
def import_helper() -> dict[str, list[str]]:
    """Returns ``IMPORT_HELPER`` of the harness, read from the source without importing it.

    The warnings of the parse are silenced: the source of the harness contains invalid escape
    sequences (harmless).

    Returns:
        The import lines by language.

    Raises:
        ConfigError: If ``IMPORT_HELPER`` is not in the source.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        tree = ast.parse(harness_source())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "IMPORT_HELPER" for t in node.targets
        ):
            value = ast.literal_eval(node.value)
            return {str(k): [str(x) for x in v] for k, v in value.items()}
    raise ConfigError("IMPORT_HELPER not found in the harness source")


def prepare_generation(code: str, language: Language) -> str:
    """Prepares a generation as ``process_results`` of the harness does.

    Args:
        code: Generated code.
        language: Language of the code.

    Returns:
        The prepared code.

    Raises:
        ConfigError: If the language is not C++, Java or JavaScript.
    """
    if language is Language.CPP:
        cpp_imports = "\n".join(import_helper()["cpp"])
        return (cpp_imports + "\n" + code.split("int main")[0]).strip()
    if language is Language.JAVA:
        return code.replace(JAVA_EMPTY_MAIN, "").strip()
    if language is Language.JAVASCRIPT:
        return code
    raise ConfigError(f"humanevalpack execution is not defined for {language}")


def check_program(code: str, test: str, language: Language) -> str:
    """Builds the executed program: prepared generation + ``"\\n"`` + test (``code_eval_octopack``).

    Args:
        code: Generated code.
        test: Test of the problem.
        language: Language of the code.

    Returns:
        The program.
    """
    return prepare_generation(code, language) + "\n" + test
