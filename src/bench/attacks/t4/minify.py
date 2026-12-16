"""T4.1 minification and T4.2 bundling (SPEC §12; ADR-014 §4).

Decisions of the user of 28 October 2026:

- T4.1, Python: ``python-minifier`` 2.11.3 in process with the default transformations of the
  pinned version; ``rename`` = ``rename_locals`` (parameters are not renamed: the library copies
  them into a local variable), ``rename_globals`` always false, so the name of the entry
  function does not change; docstrings kept (``remove_literal_statements`` false, default).
- T4.1, JavaScript: ``terser`` 5.36.0, ``compress`` with the default options; with ``rename``
  also ``mangle`` with ``toplevel`` false (the global names, entry function included, stay).
- T4.2, JavaScript: ``esbuild`` 0.24.0 ``--bundle --format=cjs --platform=node
  --tree-shaking=false``: in a project the function is reachable from its callers and would not
  be removed; without tree-shaking and with output for Node this condition is reproduced on the
  isolated sample.

No random choice: the outcome depends only on the code. A tool error gives ``TOOL_ERROR`` with
the original code.

Attributes:
    PYTHON_MINIFIER: Name of the in-process Python minifier.
"""

from __future__ import annotations

import json
import re
import subprocess
from typing import ClassVar

from bench.attacks.t1.tooling import ToolAttack
from bench.attacks.tools import ToolRunner
from bench.domain.enums import Language
from bench.registry import ATTACKS

PYTHON_MINIFIER = "python-minifier"
_JS_IMPORT = re.compile(
    r"""(?:\brequire\s*\(\s*|\bimport\s*\(\s*|\bfrom\s+|\bimport\s+)(['"])([^'"\n]+)\1"""
)


def node_builtins(runner: ToolRunner) -> frozenset[str]:
    """Returns the builtin modules of the Node of the tool environment.

    They come from ``require('module').builtinModules``.

    Args:
        runner: Tool runner, for the environment.

    Returns:
        The module names.
    """
    proc = subprocess.run(
        ["node", "-e", "console.log(JSON.stringify(require('module').builtinModules))"],
        capture_output=True, text=True, env=runner.env(), check=True, timeout=60,
    )  # fmt: skip
    return frozenset(json.loads(proc.stdout))


def npm_packages(code: str, builtins: frozenset[str]) -> list[str]:
    """Returns the npm packages imported by the code, in order of appearance.

    The imports found are ``require("x")``, ``import ... from "x"``, ``import "x"`` and
    ``import("x")``. Relative, ``node:`` and builtin modules are skipped; for the scoped
    ``@a/b/c`` the package is ``@a/b``, for ``a/b`` it is ``a``.

    Args:
        code: JavaScript code.
        builtins: Builtin modules of Node.

    Returns:
        The packages, without repetitions.
    """
    out: list[str] = []
    for _, spec in _JS_IMPORT.findall(code):
        if spec.startswith((".", "/", "node:")):
            continue
        parts = spec.split("/")
        package = "/".join(parts[:2]) if spec.startswith("@") else parts[0]
        if package not in builtins and package not in out:
            out.append(package)
    return out


@ATTACKS.register("T4.1")
class MinifyAttack(ToolAttack):
    """T4.1: minification with or without renaming (parameter ``rename``); Python and JavaScript."""

    attack_id: ClassVar[str] = "T4.1"
    group: ClassVar[str] = "T4"
    supported_languages: ClassVar[frozenset[Language]] = frozenset(
        {Language.PYTHON, Language.JAVASCRIPT}
    )
    in_process_tool: ClassVar[str] = PYTHON_MINIFIER

    @property
    def rename(self) -> bool:
        """Whether local names are renamed (parameter ``rename``, default false)."""
        return bool(self.params.get("rename", False))

    def tool(self, language: Language) -> str:
        """Returns ``python-minifier`` (Python), ``terser`` or ``terser-mangle`` (JavaScript)."""
        if Language(language) is Language.PYTHON:
            return PYTHON_MINIFIER
        return "terser-mangle" if self.rename else "terser"

    def apply_python(self, code: str) -> str | None:
        """Minifies Python code in process, never renaming the globals."""
        import python_minifier

        return str(python_minifier.minify(code, rename_locals=self.rename, rename_globals=False))


@ATTACKS.register("T4.2")
class BundleAttack(ToolAttack):
    """T4.2: bundling with esbuild; JavaScript only."""

    attack_id: ClassVar[str] = "T4.2"
    group: ClassVar[str] = "T4"
    supported_languages: ClassVar[frozenset[Language]] = frozenset({Language.JAVASCRIPT})
    tools: ClassVar[dict[Language, str]] = {Language.JAVASCRIPT: "esbuild"}
