"""Stdin/stdout check of a CodeNet program (executor ``codenet``, SPEC §11.3).

It runs **inside** the sandbox as an accessory file of the job, with the Python of the image, so
it uses only the standard library and imports nothing of the framework. Usage::

    python3 ../io_check.py INPUT EXPECTED -- COMMAND...

It runs ``COMMAND`` with ``INPUT`` on stdin and compares the stdout with ``EXPECTED``, normalizing
the trailing spaces of each line and of the file (``bench.data.codenet.normalize_output``, same
rule). Exit codes, read by the generic rule of ``classify`` of the runner:

- 0 if the output matches (PASSED);
- 1 with ``Assertion: output mismatch`` on stderr if the program ends well but the output is
  different (FAILED);
- the code of the program (or 1), with its stderr, if the program fails (RUNTIME_ERROR).

The time limit and the memory limits are applied by the runner to the whole process group.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def normalize_output(text: str) -> str:
    """Normalizes an output: Unix line endings, trailing spaces of lines and file removed.

    Args:
        text: Output.

    Returns:
        The normalized output.
    """
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines).rstrip()


def main(argv: list[str]) -> int:
    """Runs the command and compares its output with the expected one.

    Args:
        argv: Command line: ``io_check.py INPUT EXPECTED -- COMMAND...``.

    Returns:
        0 if the output matches, 1 if it differs, the code of the program (or 1) if it fails,
        2 for a wrong command line.
    """
    if len(argv) < 5 or argv[3] != "--":  # noqa: PLR2004 - forma fissa della riga di comando
        sys.stderr.write("usage: io_check.py INPUT EXPECTED -- COMMAND...\n")
        return 2
    stdin = Path(argv[1]).read_bytes()
    expected = Path(argv[2]).read_text(encoding="utf-8", errors="replace")
    proc = subprocess.run(argv[4:], input=stdin, capture_output=True, check=False)
    err = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        sys.stderr.write(err or f"exit code {proc.returncode}\n")
        return proc.returncode if 0 < proc.returncode < 256 else 1  # noqa: PLR2004
    out = proc.stdout.decode("utf-8", errors="replace")
    if normalize_output(out) == normalize_output(expected):
        return 0
    got, want = normalize_output(out), normalize_output(expected)
    sys.stderr.write(
        f"Assertion: output mismatch\n--- expected ({len(want)} chars)\n{want[:500]}\n"
        f"--- got ({len(got)} chars)\n{got[:500]}\n"
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
