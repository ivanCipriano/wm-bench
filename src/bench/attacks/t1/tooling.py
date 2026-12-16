"""T1.1 formatting and T1.2 lint with automatic fixes (SPEC §12; ADR-012).

- T1.1: ``black`` in process (Python), google-java-format (Java), clang-format with Google style
  (C++), prettier (JavaScript);
- T1.2: ``ruff check --fix`` with the default rules (Python), OpenRewrite
  ``CommonStaticAnalysis`` (Java), ``clang-tidy --fix`` (C++), ``eslint --fix`` with the
  recommended rules (JavaScript).

The external tools work in batches (``ToolRunner``); a tool error on a file gives
``TOOL_ERROR`` with the original code.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from bench.attacks.base import Attack, AttackContext, AttackOutcome, outcome, tool_error
from bench.attacks.tools import ToolRunner
from bench.domain.enums import AttackStatus, Language
from bench.domain.errors import ConfigError
from bench.registry import ATTACKS


class ToolAttack(Attack):
    """Attack that applies one tool per language (``tools``); Python can use a function.

    Attributes:
        tools: Tool by language.
        in_process_tool: Tool that runs in process with ``apply_python`` instead of with the
            ``ToolRunner``.
    """

    group: ClassVar[str] = "T1"
    needs_tools: ClassVar[bool] = True
    tools: ClassVar[dict[Language, str]]
    in_process_tool: ClassVar[str] = "black"

    def tool(self, language: Language) -> str:
        """Returns the tool of a language."""
        return self.tools[Language(language)]

    def apply_python(self, code: str) -> str | None:
        """Applies the in-process version for Python.

        Args:
            code: Python code.

        Returns:
            The new code, or ``None`` to keep the code unchanged.
        """
        return None

    def extra_args(self, tool: str, runner: ToolRunner, ctx: AttackContext) -> tuple[str, ...]:
        """Returns the extra arguments of the tool for a sample (default: none).

        Args:
            tool: Name of the tool.
            runner: Tool runner.
            ctx: Context of the attack.

        Returns:
            The arguments.
        """
        return ()

    def apply(self, code: str, language: Language, ctx: AttackContext) -> AttackOutcome:
        """Applies the attack to one sample; see ``apply_many``."""
        return self.apply_many([code], language, [ctx])[0]

    def apply_many(
        self, codes: Sequence[str], language: Language, ctxs: Sequence[AttackContext]
    ) -> list[AttackOutcome]:
        """Applies the tool to the samples, in batch.

        Unsupported languages give ``NOT_APPLICABLE``, empty code ``UNCHANGED``.

        Args:
            codes: Codes of the samples.
            language: Language.
            ctxs: Contexts of the samples; the first one gives the ``ToolRunner``.

        Returns:
            One outcome per sample, in order.

        Raises:
            ConfigError: If an external tool is needed and the context has no ``ToolRunner``.
        """
        lang = Language(language)
        out: list[AttackOutcome | None] = [None] * len(codes)
        todo: list[int] = []
        for i, code in enumerate(codes):
            if not self.supports(lang):
                out[i] = AttackOutcome(code, AttackStatus.NOT_APPLICABLE, {})
            elif not code.strip():
                out[i] = AttackOutcome(code, AttackStatus.UNCHANGED, {"empty": True})
            else:
                todo.append(i)
        if not todo:
            return [o for o in out if o is not None]
        tool = self.tool(lang)
        if tool == self.in_process_tool:
            for i in todo:
                out[i] = self._python(codes[i])
        else:
            runner = ctxs[0].tools if ctxs else None
            if runner is None:
                raise ConfigError(f"{self.attack_id}: no ToolRunner in the attack context")
            self._run_tool(runner, tool, codes, ctxs, todo, out)
        return [o for o in out if o is not None]

    def _run_tool(
        self,
        runner: ToolRunner,
        tool: str,
        codes: Sequence[str],
        ctxs: Sequence[AttackContext],
        todo: list[int],
        out: list[AttackOutcome | None],
    ) -> None:
        """Runs one batch invocation for each set of extra arguments (usually just one).

        Args:
            runner: Tool runner.
            tool: Name of the tool.
            codes: Codes of all the samples.
            ctxs: Contexts of all the samples.
            todo: Indices of the samples to process.
            out: Outcomes, filled in place at the ``todo`` indices.
        """
        groups: dict[tuple[str, ...], list[int]] = {}
        for i in todo:
            groups.setdefault(self.extra_args(tool, runner, ctxs[i]), []).append(i)
        for args, indices in groups.items():
            results = runner.run(tool, [codes[i] for i in indices], extra_args=args)
            for i, res in zip(indices, results, strict=True):
                detail: dict[str, Any] = {"tool": tool}
                if args:
                    detail["context"] = "prelude"
                if res.code is None:
                    out[i] = tool_error(codes[i], res.error or "tool error", detail)
                else:
                    out[i] = outcome(codes[i], res.code, detail)

    def _python(self, code: str) -> AttackOutcome:
        """Applies the in-process tool; any exception gives ``TOOL_ERROR``.

        Black raises different errors for invalid code, so all exceptions are caught.

        Args:
            code: Python code.

        Returns:
            The outcome.
        """
        detail = {"tool": self.in_process_tool}
        try:
            new = self.apply_python(code)
        except Exception as exc:
            return tool_error(code, f"{type(exc).__name__}: {exc}", detail)
        return outcome(code, code if new is None else new, detail)


@ATTACKS.register("T1.1")
class FormatAttack(ToolAttack):
    """T1.1: formatting with the reference formatter of the language."""

    attack_id: ClassVar[str] = "T1.1"
    tools: ClassVar[dict[Language, str]] = {
        Language.PYTHON: "black",
        Language.JAVA: "google-java-format",
        Language.CPP: "clang-format",
        Language.JAVASCRIPT: "prettier",
    }

    def apply_python(self, code: str) -> str | None:
        """Formats Python code with black, default mode."""
        import black

        return black.format_str(code, mode=black.Mode())


@ATTACKS.register("T1.2")
class LintAttack(ToolAttack):
    """T1.2: linter with automatic fixes (only the safe fixes of the tools).

    Attributes:
        version: 2: clang-tidy sees the includes that the HumanEvalPack harness puts before the
            code.
    """

    attack_id: ClassVar[str] = "T1.2"
    version: ClassVar[int] = 2
    tools: ClassVar[dict[Language, str]] = {
        Language.PYTHON: "ruff",
        Language.JAVA: "openrewrite",
        Language.CPP: "clang-tidy",
        Language.JAVASCRIPT: "eslint",
    }

    def extra_args(self, tool: str, runner: ToolRunner, ctx: AttackContext) -> tuple[str, ...]:
        """Returns, for C++ of HumanEvalPack, ``-include`` of the harness context (``cpp_prelude``).

        The generated code often has no includes nor ``using namespace std``, which the harness
        puts in front before compiling (``prepare_generation``): without them, clang-tidy does
        not analyse it (``no template named 'vector'``) and applies no fix. The file stays the
        code of the sample: the context enters only as a compiler option.

        Args:
            tool: Name of the tool.
            runner: Tool runner.
            ctx: Context of the attack.

        Returns:
            The arguments; none for the other tools and datasets.
        """
        problem = ctx.problem
        if tool != "clang-tidy" or problem is None or problem.dataset != "humanevalpack":
            return ()
        return ("-include", str(runner.prelude(cpp_prelude())))


def cpp_prelude() -> str:
    """Returns the C++ context of the harness (``IMPORT_HELPER["cpp"]``) for clang-tidy.

    Two differences from the harness, which do not change the meaning of the code:
    ``using namespace std;`` goes after the includes (clang rejects a ``namespace std`` not yet
    declared) and ``boost/any.hpp`` stays out (boost is only in the sandbox, not in the tool
    environment: the samples that use it stay ``TOOL_ERROR``).

    Returns:
        The includes and the ``using`` lines.
    """
    from bench.execution.harness import import_helper

    lines = [line.strip() for line in import_helper()["cpp"]]
    includes = [line for line in lines if line.startswith("#include") and "boost/" not in line]
    usings = [line for line in lines if line.startswith("using ")]
    return "\n".join([*includes, *usings]) + "\n"
