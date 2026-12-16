"""Batch execution of the external tools of the T1 attacks (SPEC §7.7, §12, §20.2; ADR-012).

One start of the JVM or of Maven per sample would cost hours: the ``ToolRunner`` writes the
samples of a batch to a temporary folder, launches the tool **once** on the batch and reads the
files back. If the tool fails on the batch, the batch is split in half until the failure is
isolated on single files (``TOOL_ERROR`` for those samples, with the original code). Each
invocation has a timeout.

The tools are looked up in the environment of ``bench-core`` (the folder of the interpreter goes
first in the ``PATH``) and in ``tools/`` of the repository (``node_modules``, jar, ``m2``).

Attributes:
    logger: Logger of the module.
    GJF_VERSION: Version of google-java-format.
    GJF_JVM_FLAGS: Exports that google-java-format needs on JDK >= 16 (README of the project).
    MAX_ERROR_LINES: Maximum clang/clang-tidy error diagnostics in an error message (they are on
        stdout; stderr has only the summary).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

logger = logging.getLogger(__name__)

GJF_VERSION = "1.24.0"
GJF_JVM_FLAGS = tuple(
    f"--add-exports=jdk.compiler/com.sun.tools.javac.{pkg}=ALL-UNNAMED"
    for pkg in ("api", "code", "file", "parser", "tree", "util")
)
_JAVA_PACKAGE = re.compile(r"^\s*package\s+[\w.]+\s*;[ \t]*\n?", re.MULTILINE)
_JAVA_PUBLIC_TYPE = re.compile(
    r"\bpublic\s+(?:(?:final|abstract|static|sealed|non-sealed|strictfp)\s+)*"
    r"(?:class|interface|enum|record|@interface)\s+([A-Za-z_]\w*)"
)
_OUR_PACKAGE = re.compile(r"\Apackage p\d+;\n")
_DIAGNOSTIC_ERROR = re.compile(r"^\S+:\d+:\d+: (?:fatal )?error: .*$", re.MULTILINE)
MAX_ERROR_LINES = 5


def _error_text(proc: subprocess.CompletedProcess[str]) -> str:
    """Builds the message of a failed invocation.

    End of stderr (or stdout) plus the first ``error:`` diagnostics of stdout, which would
    otherwise be lost (clang-tidy).

    Args:
        proc: Completed process.

    Returns:
        The message, with the exit code.
    """
    tail = (proc.stderr or proc.stdout or "")[-1500:]
    errors = _DIAGNOSTIC_ERROR.findall(proc.stdout or "")[:MAX_ERROR_LINES] if proc.stderr else []
    head = "\n".join(errors)
    return f"exit {proc.returncode}: {head + chr(10) if head else ''}{tail}"


@dataclass(frozen=True)
class ToolResult:
    """Outcome of the tool on a file: new code or an error.

    Attributes:
        code: New code, or ``None`` on error.
        error: Error message, if any.
    """

    code: str | None
    error: str | None = None


@dataclass(frozen=True)
class _Layout:
    """How to write and read back the files of a batch.

    Attributes:
        write: Writes the code of index ``i`` under the root and returns its path.
        read: Reads a file back, given the original code.
    """

    write: Callable[[Path, int, str], Path]
    read: Callable[[Path, str], str]


def _flat(suffix: str) -> _Layout:
    """Returns the layout of one file per sample in the root, ``f00000<suffix>``, ....

    Args:
        suffix: File extension.

    Returns:
        The layout.
    """

    def write(root: Path, i: int, code: str) -> Path:
        """Writes the code of index ``i`` without newline translation."""
        path = root / f"f{i:05d}{suffix}"
        path.write_text(code, encoding="utf-8", newline="")
        return path

    return _Layout(write, lambda path, _orig: path.read_text(encoding="utf-8"))


def _java_type_name(code: str) -> str:
    """Returns the name of the public type of Java code, or ``Solution``.

    Args:
        code: Java code.

    Returns:
        The file name (without extension).
    """
    match = _JAVA_PUBLIC_TYPE.search(code)
    return match.group(1) if match else "Solution"


def _maven_layout() -> _Layout:
    """Returns the layout of a Maven project: one package per file (``p00001``).

    So classes with the same name coexist. The added ``package`` declaration is removed when
    reading (also if the tool reformatted it) and the original one, if any, is put back.

    Returns:
        The layout.
    """

    def write(root: Path, i: int, code: str) -> Path:
        """Writes the code of index ``i`` in its package, replacing its ``package`` line."""
        pkg = f"p{i:05d}"
        folder = root / "src" / "main" / "java" / pkg
        folder.mkdir(parents=True, exist_ok=True)
        body = _JAVA_PACKAGE.sub("", code, count=1)
        path = folder / f"{_java_type_name(code)}.java"
        path.write_text(f"package {pkg};\n{body}", encoding="utf-8", newline="")
        return path

    def read(path: Path, original: str) -> str:
        """Reads a file back, with the original ``package`` declaration."""
        text = path.read_text(encoding="utf-8")
        text = _OUR_PACKAGE.sub("", text, count=1)
        if text.startswith("package p"):
            text = _JAVA_PACKAGE.sub("", text, count=1)
        old = _JAVA_PACKAGE.search(original)
        if old is not None:
            text = old.group(0) + text
        return text

    return _Layout(write, read)


class ToolRunner:
    """Runner of the tools of the attacks.

    Attributes:
        tools_root: Folder ``tools/`` of the repository.
        tmp_root: Folder for the temporary files of the batches.
        chunk_size: Files per invocation.
        timeout_s: Base timeout of an invocation.
        per_file_s: Extra timeout per file.
    """

    def __init__(
        self,
        tools_root: Path,
        tmp_root: Path,
        chunk_size: int = 200,
        timeout_s: float = 120.0,
        per_file_s: float = 2.0,
    ) -> None:
        """Initializes the runner.

        Args:
            tools_root: Folder ``tools/`` of the repository.
            tmp_root: Folder for the temporary files of the batches.
            chunk_size: Files per invocation (Maven uses more: its start is costly).
            timeout_s: Base timeout of an invocation (plus ``per_file_s`` per file).
            per_file_s: Extra timeout per file.
        """
        self.tools_root = Path(tools_root)
        self.tmp_root = Path(tmp_root)
        self.chunk_size = chunk_size
        self.timeout_s = timeout_s
        self.per_file_s = per_file_s
        self._versions: dict[str, str] = {}
        self._includes: list[str] | None = None

    def env(self) -> dict[str, str]:
        """Returns the subprocess environment: the ``bench-core`` folder first in ``PATH``."""
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
        return env

    def which(self, name: str) -> str | None:
        """Returns the path of an executable, or ``None`` if it is missing."""
        return shutil.which(name, path=self.env()["PATH"])

    def prelude(self, text: str, suffix: str = ".h") -> Path:
        """Returns a context file to include before the source (e.g. ``clang -include``).

        Same content, same file, written once in ``tmp_root``; the write is atomic, because
        parallel jobs write the same content.

        Args:
            text: Content.
            suffix: File extension.

        Returns:
            The path of the file.
        """
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        path = self.tmp_root / f"prelude_{digest}{suffix}"
        if not path.is_file():
            self.tmp_root.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)
        return path

    @property
    def js_bin(self) -> Path:
        """Folder of the JavaScript tool executables (``node_modules/.bin``)."""
        return self.tools_root / "js" / "node_modules" / ".bin"

    @property
    def gjf_jar(self) -> Path:
        """Jar of google-java-format."""
        return self.tools_root / "java" / f"google-java-format-{GJF_VERSION}-all-deps.jar"

    @property
    def m2(self) -> Path:
        """Local Maven repository."""
        return self.tools_root / "java" / "m2"

    def available(self, tool: str) -> bool:
        """Tells whether a tool is installed (for the tests, which are otherwise skipped).

        Args:
            tool: Name of the tool.

        Returns:
            ``True`` if it is installed.
        """
        checks: dict[str, Callable[[], bool]] = {
            "ruff": lambda: True,
            "google-java-format": lambda: self.which("java") is not None and self.gjf_jar.is_file(),
            "openrewrite": lambda: self.which("mvn") is not None and self.m2.is_dir(),
            "clang-format": lambda: self.which("clang-format") is not None,
            "clang-tidy": lambda: self.which("clang-tidy") is not None,
            "prettier": lambda: (self.js_bin / "prettier").exists(),
            "eslint": lambda: (self.js_bin / "eslint").exists(),
            "terser": self._t4_available,
            "terser-mangle": self._t4_available,
            "esbuild": self._t4_available,
            "esbuild-bundled": self._t4_available,
        }
        return checks[tool]()

    def _t4_available(self) -> bool:
        """Tells whether Node, terser and esbuild are installed."""
        modules = self.tools_root / "js" / "node_modules"
        return (
            self.which("node") is not None
            and (modules / "terser").is_dir()
            and (modules / "esbuild").is_dir()
        )

    def version(self, tool: str) -> str:
        """Returns the actual version of a tool (cached), for the manifest.

        Args:
            tool: Name of the tool.

        Returns:
            The first line of its version output, ``?``, or ``unavailable (...)``.
        """
        if tool not in self._versions:
            cmd = {
                "ruff": [sys.executable, "-m", "ruff", "--version"],
                "google-java-format": [
                    "java", *GJF_JVM_FLAGS, "-jar", str(self.gjf_jar), "--version",
                ],
                "openrewrite": ["mvn", "-v"],
                "clang-format": ["clang-format", "--version"],
                "clang-tidy": ["clang-tidy", "--version"],
                "prettier": [str(self.js_bin / "prettier"), "--version"],
                "eslint": [str(self.js_bin / "eslint"), "--version"],
                "terser": [str(self.js_bin / "terser"), "--version"],
                "terser-mangle": [str(self.js_bin / "terser"), "--version"],
                "esbuild": [str(self.js_bin / "esbuild"), "--version"],
                "esbuild-bundled": [str(self.js_bin / "esbuild"), "--version"],
            }[tool]  # fmt: skip
            try:
                proc = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=60, env=self.env(), check=False
                )
                text = (proc.stdout or proc.stderr).strip().splitlines()
                self._versions[tool] = text[0] if text else "?"
            except (OSError, subprocess.TimeoutExpired) as exc:
                self._versions[tool] = f"unavailable ({type(exc).__name__})"
            if tool == "openrewrite":
                self._versions[tool] += (
                    "; rewrite-maven-plugin 5.45.0; rewrite-static-analysis 1.20.0"
                )
        return self._versions[tool]

    def run(
        self, tool: str, codes: Sequence[str], extra_args: Sequence[str] = ()
    ) -> list[ToolResult]:
        """Applies a tool to a list of sources, in batches.

        Args:
            tool: Name of the tool.
            codes: Sources.
            extra_args: Arguments appended to the command (e.g. ``-Dwmb.recipe=...`` for a
                single OpenRewrite recipe in the diagnosis).

        Returns:
            One result per source, in order.

        Raises:
            ValueError: If the tool is unknown.
        """
        spec = self._spec(tool)
        if extra_args:
            base = spec.command
            spec = replace(spec, command=lambda root, files: [*base(root, files), *extra_args])
        out: list[ToolResult] = []
        size = spec.chunk or self.chunk_size
        for start in range(0, len(codes), size):
            out.extend(self._run_chunk(spec, list(codes[start : start + size])))
        return out

    def ruff_fixable(
        self, codes: Sequence[str], select: Sequence[str], extra_args: Sequence[str] = ()
    ) -> list[dict[str, int] | None]:
        """Counts the violations with an available fix, by rule, for each source (T2.1).

        ``ruff check --output-format json --exit-zero`` with only the rules ``select`` (plus
        ``extra_args``, e.g. ``--unsafe-fixes --preview``). The ``display-only`` fixes do not
        count: ``--fix`` does not apply them.

        Args:
            codes: Python sources.
            select: Rules.
            extra_args: Extra ruff arguments.

        Returns:
            Rule → count for each source; ``None`` for the files of a batch on which ruff fails.
        """
        out: list[dict[str, int] | None] = []
        for start in range(0, len(codes), self.chunk_size):
            chunk = list(codes[start : start + self.chunk_size])
            out.extend(self._ruff_fixable_chunk(chunk, select, extra_args))
        return out

    def _ruff_fixable_chunk(
        self, codes: list[str], select: Sequence[str], extra_args: Sequence[str]
    ) -> list[dict[str, int] | None]:
        """Counts the fixable violations of one batch; see ``ruff_fixable``."""
        import json

        self.tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ruff_json_", dir=self.tmp_root) as tmp:
            root = Path(tmp)
            files = [_flat(".py").write(root, i, code) for i, code in enumerate(codes)]
            cmd = [
                sys.executable, "-m", "ruff", "check", "--isolated", "--no-cache", "--exit-zero",
                "--output-format", "json", "--select", ",".join(select), *extra_args,
                *(f.name for f in files),
            ]  # fmt: skip
            try:
                proc = subprocess.run(
                    cmd, cwd=root, capture_output=True, text=True, env=self.env(), check=False,
                    timeout=self.timeout_s + self.per_file_s * len(codes),
                )  # fmt: skip
                diagnostics = json.loads(proc.stdout) if proc.returncode == 0 else None
            except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
                logger.warning("ruff json failed on %d files: %s", len(codes), exc)
                diagnostics = None
        if diagnostics is None:
            return [None] * len(codes)
        counts: list[dict[str, int]] = [{} for _ in codes]
        index = {f.name: i for i, f in enumerate(files)}
        for diag in diagnostics:
            fix = diag.get("fix") or {}
            if not fix or fix.get("applicability") == "display-only":
                continue
            i = index.get(Path(str(diag.get("filename", ""))).name)
            if i is not None and diag.get("code"):
                counts[i][diag["code"]] = counts[i].get(diag["code"], 0) + 1
        return list(counts)

    def _spec(self, tool: str) -> _ToolSpec:
        """Returns the specification of a tool (``esbuild-bundled`` is the T4.2 diagnosis).

        Args:
            tool: Name of the tool.

        Returns:
            The specification.

        Raises:
            ValueError: If the tool is unknown.
        """
        builders: dict[str, Callable[[], _ToolSpec]] = {
            "ruff": self._ruff,
            "google-java-format": self._gjf,
            "openrewrite": self._openrewrite,
            "clang-format": self._clang_format,
            "clang-tidy": self._clang_tidy,
            "prettier": self._prettier,
            "eslint": self._eslint,
            "terser": lambda: self._t4("terser"),
            "terser-mangle": lambda: self._t4("terser-mangle"),
            "esbuild": lambda: self._t4("esbuild"),
            "esbuild-bundled": lambda: self._t4("esbuild-bundled"),
        }
        if tool not in builders:
            raise ValueError(f"unknown tool {tool!r}")
        return builders[tool]()

    def _ruff(self) -> _ToolSpec:
        """Returns ``ruff check --fix``; exit code 1 (unfixable violations left) is accepted."""
        return _ToolSpec(
            "ruff",
            _flat(".py"),
            lambda root, files: [
                sys.executable, "-m", "ruff", "check", "--fix", "--isolated", "--no-cache",
                "--quiet", *(f.name for f in files),
            ],
            ok_codes=(0, 1),
        )  # fmt: skip

    def _gjf(self) -> _ToolSpec:
        """Returns google-java-format with ``--replace``."""
        return _ToolSpec(
            "google-java-format",
            _flat(".java"),
            lambda root, files: [
                "java", *GJF_JVM_FLAGS, "-jar", str(self.gjf_jar), "--replace",
                *(f.name for f in files),
            ],
        )  # fmt: skip

    def _openrewrite(self) -> _ToolSpec:
        """Returns OpenRewrite ``rewrite:run`` offline in a Maven project (batches of 1000)."""
        pom = self.tools_root / "java" / "rewrite" / "pom.xml"
        return _ToolSpec(
            "openrewrite",
            _maven_layout(),
            lambda root, files: [
                "mvn", "-B", "-q", "-o", f"-Dmaven.repo.local={self.m2}", "rewrite:run",
            ],
            prepare=lambda root: shutil.copy(pom, root),
            chunk=1000,
            timeout_s=900.0,
        )  # fmt: skip

    def _clang_format(self) -> _ToolSpec:
        """Returns clang-format in place with the style of ``tools/cpp/.clang-format``."""
        style = self.tools_root / "cpp" / ".clang-format"
        return _ToolSpec(
            "clang-format",
            _flat(".cpp"),
            lambda root, files: [
                "clang-format", "-i", f"--style=file:{style}", *(f.name for f in files),
            ],
        )  # fmt: skip

    def compiler_includes(self) -> list[str]:
        """Returns the include options of the internal headers of the compiler (``stddef.h``…).

        The clang-tidy of conda has no clang resource folder: without it, each file that
        includes the standard library gives ``'stddef.h' file not found``. The folder of the C++
        compiler of ``bench-core`` is used (``c++ -print-file-name=include``, the gcc of conda).

        Returns:
            ``["-isystem", <folder>]``, or an empty list if not found (cached).
        """
        if self._includes is None:
            self._includes = []
            try:
                proc = subprocess.run(
                    ["c++", "-print-file-name=include"],
                    capture_output=True, text=True, timeout=60, env=self.env(), check=False,
                )  # fmt: skip
                path = proc.stdout.strip()
                if proc.returncode == 0 and path and Path(path).is_dir():
                    self._includes = ["-isystem", path]
            except (OSError, subprocess.TimeoutExpired):
                pass
        return self._includes

    def _clang_tidy(self) -> _ToolSpec:
        """Returns ``clang-tidy --fix`` with C++17 and the compiler includes."""
        config = self.tools_root / "cpp" / ".clang-tidy"
        includes = self.compiler_includes()
        return _ToolSpec(
            "clang-tidy",
            _flat(".cpp"),
            lambda root, files: [
                "clang-tidy", "--quiet", "--fix", f"--config-file={config}",
                *(f.name for f in files), "--", "-std=c++17", *includes,
            ],
            per_file_s=10.0,
        )  # fmt: skip

    def _prettier(self) -> _ToolSpec:
        """Returns prettier with ``--write`` and the configuration of ``tools/js``."""
        config = self.tools_root / "js" / ".prettierrc.json"
        return _ToolSpec(
            "prettier",
            _flat(".js"),
            lambda root, files: [
                str(self.js_bin / "prettier"), "--write", "--log-level", "warn",
                "--no-editorconfig", "--config", str(config), *(f.name for f in files),
            ],
        )  # fmt: skip

    def _eslint(self) -> _ToolSpec:
        """Returns ``eslint --fix``; exit code 1 (unfixable problems left) is accepted."""
        config = self.tools_root / "js" / "eslint.config.mjs"
        return _ToolSpec(
            "eslint",
            _flat(".js"),
            lambda root, files: [
                str(self.js_bin / "eslint"), "--fix", "--no-warn-ignored", "-c", str(config),
                *(f.name for f in files),
            ],
            ok_codes=(0, 1),
        )  # fmt: skip

    def _t4(self, mode: str) -> _ToolSpec:
        """Returns the T4 tool (minification and bundling).

        ``tools/js/t4_batch.mjs`` applies terser or esbuild with the API of the pinned version
        to all the files of the batch, in a single Node process.

        Args:
            mode: ``terser``, ``terser-mangle``, ``esbuild`` or ``esbuild-bundled``.

        Returns:
            The specification.
        """
        script = self.tools_root / "js" / "t4_batch.mjs"
        return _ToolSpec(
            mode,
            _flat(".js"),
            lambda root, files: ["node", str(script), mode, *(f.name for f in files)],
        )

    def _run_chunk(self, spec: _ToolSpec, codes: list[str]) -> list[ToolResult]:
        """Runs one invocation on a batch; if it fails, the batch is split in half.

        Args:
            spec: Specification of the tool.
            codes: Sources of the batch.

        Returns:
            One result per source; an error only for the single files on which the tool fails.
        """
        if not codes:
            return []
        error = None
        results: list[ToolResult] | None = None
        self.tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"{spec.name}_", dir=self.tmp_root) as tmp:
            root = Path(tmp)
            if spec.prepare is not None:
                spec.prepare(root)
            files = [spec.layout.write(root, i, code) for i, code in enumerate(codes)]
            timeout = (spec.timeout_s or self.timeout_s) + (
                spec.per_file_s or self.per_file_s
            ) * len(codes)
            try:
                proc = subprocess.run(
                    spec.command(root, files),
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    env=self.env(),
                    check=False,
                )
                if proc.returncode in spec.ok_codes:
                    results = [
                        ToolResult(spec.layout.read(f, c))
                        for f, c in zip(files, codes, strict=True)
                    ]
                else:
                    error = _error_text(proc)
            except subprocess.TimeoutExpired:
                error = f"timeout after {timeout:.0f}s"
            except OSError as exc:
                error = f"{type(exc).__name__}: {exc}"
        if results is not None:
            return results
        if len(codes) == 1:
            return [ToolResult(None, error)]
        logger.info(
            "%s failed on a batch of %d files (%s): splitting", spec.name, len(codes), error
        )
        half = len(codes) // 2
        return self._run_chunk(spec, codes[:half]) + self._run_chunk(spec, codes[half:])


@dataclass(frozen=True)
class _ToolSpec:
    """Specification of a tool.

    Attributes:
        name: Name of the tool.
        layout: How the files are written and read back.
        command: Command, given the root and the files.
        ok_codes: Exit codes that mean success.
        prepare: Preparation of the root (e.g. copy of the ``pom.xml``).
        chunk: Files per invocation, if different from the runner's.
        timeout_s: Base timeout, if different from the runner's.
        per_file_s: Timeout per file, if different from the runner's.
    """

    name: str
    layout: _Layout
    command: Callable[[Path, list[Path]], list[str]]
    ok_codes: tuple[int, ...] = (0,)
    prepare: Callable[[Path], object] | None = None
    chunk: int | None = None
    timeout_s: float | None = None
    per_file_s: float | None = None
