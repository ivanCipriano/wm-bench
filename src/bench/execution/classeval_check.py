"""Tests of a ClassEval class (executor ``classeval``, SPEC §11.3; ADR-016).

It runs **inside** the sandbox as an accessory file of the job, with the Python of the image, so
it uses only the standard library and imports nothing of the framework. Usage::

    python3 ../classeval_check.py MODULE TEST_CLASS[,TEST_CLASS...] [TIMEOUT_S]

It reproduces ``AutoTest.test`` of ``classeval_evaluation/test_pipeline.py``: it imports the
module (generation + tests), runs each test class with ``unittest`` and a limit of ``TIMEOUT_S``
seconds (default 5, ``func_set_timeout(5)`` of the original). The class is solved (``success`` of
ClassEval) if each test class runs at least one test and none has errors or failures. Exit
codes, read by the generic rule of ``classify`` of the runner:

- 0 if all the test classes pass (PASSED);
- 1 with ``Assertion: ...`` on stderr if at least one test fails, errors, is not run or exceeds
  the limit (FAILED);
- 1 without ``Assertion`` if the module cannot be imported (RUNTIME_ERROR).

On stdout, one JSON line with the counts by test class.

Attributes:
    DEFAULT_TIMEOUT_S: Default limit of a test class, in seconds.
"""

from __future__ import annotations

import importlib
import io
import json
import signal
import sys
import traceback
import unittest
from typing import Any

DEFAULT_TIMEOUT_S = 5


class _Timeout(Exception):
    """Raised by the alarm when a test class exceeds its time limit."""

    pass


def _alarm(signum: int, frame: Any) -> None:
    """Handles ``SIGALRM``.

    Args:
        signum: Signal number.
        frame: Current stack frame.

    Raises:
        _Timeout: Always.
    """
    raise _Timeout


def _arm(seconds: int) -> None:
    """Starts (``seconds`` > 0) or stops (0) the time limit.

    On Windows (local tests only) it does nothing.

    Args:
        seconds: Limit in seconds, or 0 to stop it.
    """
    if sys.platform != "win32":
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(seconds)


def run_class(module: Any, name: str, timeout_s: int) -> dict[str, Any]:
    """Runs a test class and returns its counts.

    Args:
        module: Imported module.
        name: Name of the test class.
        timeout_s: Time limit of the class, in seconds.

    Returns:
        ``testsRun``, ``failures``, ``errors`` and ``error``; ``testsRun`` is 0 if the class is
        missing, errors or times out.
    """
    item: dict[str, Any] = {"testsRun": 0, "failures": 0, "errors": 0, "error": None}
    _arm(timeout_s)
    try:
        suite = unittest.TestLoader().loadTestsFromTestCase(getattr(module, name))
        result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
        item.update(
            testsRun=result.testsRun, failures=len(result.failures), errors=len(result.errors)
        )
    except _Timeout:
        item["error"] = f"timeout after {timeout_s} s"
    except BaseException as exc:
        item["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        _arm(0)
    return item


def solved(item: dict[str, Any]) -> bool:
    """Tells whether a test class passed, as ``success`` of ``get_test_answer``.

    Args:
        item: Counts of the class, from ``run_class``.

    Returns:
        ``True`` if tests were run and none had errors or failures.
    """
    return bool(item["testsRun"] > 0 and item["errors"] + item["failures"] == 0)


def main(argv: list[str]) -> int:
    """Imports the module and runs the test classes.

    Args:
        argv: Command line: ``classeval_check.py MODULE TEST_CLASSES [TIMEOUT_S]``.

    Returns:
        0 if all the classes pass, 1 if one fails or the module cannot be imported, 2 for a
        wrong command line.
    """
    if len(argv) not in (3, 4):
        sys.stderr.write("usage: classeval_check.py MODULE TEST_CLASSES [TIMEOUT_S]\n")
        return 2
    timeout_s = int(argv[3]) if len(argv) == 4 else DEFAULT_TIMEOUT_S  # noqa: PLR2004
    sys.path.insert(0, ".")
    try:
        module = importlib.import_module(argv[1])
    except BaseException:
        sys.stderr.write(traceback.format_exc())
        return 1
    results = {name: run_class(module, name, timeout_s) for name in argv[2].split(",")}
    sys.stdout.write(json.dumps(results, sort_keys=True) + "\n")
    failed = [name for name, item in results.items() if not solved(item)]
    if failed:
        details = "; ".join(
            f"{n}: run {results[n]['testsRun']}, failures {results[n]['failures']}, "
            f"errors {results[n]['errors']}"
            + (f", {results[n]['error']}" if results[n]["error"] else "")
            for n in failed
        )
        sys.stderr.write(f"Assertion: {len(failed)}/{len(results)} test classes not passed: ")
        sys.stderr.write(details + "\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
