"""Life cycle of the worker (SPEC §8.2). Compatible with Python 3.9.

1. it reads and validates the request (different ``schema_version``: exit code 3);
2. ``setup`` once (fatal error: exit code 2);
3. **resume**: it keeps in ``output_path`` only the complete items and skips them;
4. for each item the operation is inside ``try/except``: an exception produces ``FAILED``
   results with ``error`` and does not stop the loop, except ``FatalShimError``: the current
   batch is not written and the worker exits with exit code 2;
5. every result is a JSONL line written with ``flush`` and ``fsync``;
6. exit code 0 if the loop completes (even with failed items).

``--introspect`` prints the versions of the environment on stdout (SPEC §8.3).

Attributes:
    EXIT_OK: Exit code of a completed run.
    EXIT_SETUP: Exit code of a failed setup or of a ``FatalShimError``.
    EXIT_VERSION: Exit code of an invalid request (wrong version, unreadable or malformed).
    logger: Logger of the shims (``bench_shims``).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Dict, List, Optional, Type

from bench_contracts import (
    ContractError,
    WorkerItem,
    WorkerRequest,
    WorkerResult,
    append_jsonl,
    iter_jsonl,
    write_jsonl,
)

from bench_shims._common.base import FatalShimError, ShimBase
from bench_shims._common.introspect import introspect

EXIT_OK = 0
EXIT_SETUP = 2
EXIT_VERSION = 3

logger = logging.getLogger("bench_shims")


def expected_results(request: WorkerRequest, item: WorkerItem) -> int:
    """Returns the number of results expected for an item.

    Args:
        request: Request of the worker.
        item: Item.

    Returns:
        ``item.n`` for embed from a prompt, otherwise 1.
    """
    if request.op == "embed" and item.prompt_messages is not None:
        return int(item.n)
    return 1


def _complete_items(
    request: WorkerRequest, items: Sequence[WorkerItem]
) -> Dict[str, List[Dict[str, Any]]]:
    """Returns the rows already written for the complete items, to resume.

    An item written only in part (worker killed between two lines) is done again from the
    start: when there are such items, or rows of items that are not in the request, the output
    file is rewritten (through a ``.tmp`` file) with only the complete items.

    Args:
        request: Request of the worker.
        items: Items of the request.

    Returns:
        The rows of each complete item, by ``item_id``; empty if the output file does not exist.
    """
    path = request.output_path
    if not os.path.exists(path):
        return {}
    rows: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in iter_jsonl(path):
        rows[str(row["item_id"])].append(row)
    wanted = {it.item_id: expected_results(request, it) for it in items}
    complete = {k: v for k, v in rows.items() if k in wanted and len(v) >= wanted[k]}
    if len(complete) != len(rows):
        dropped = sorted(set(rows) - set(complete))
        logger.warning("resume: dropping %d incomplete item(s): %s", len(dropped), dropped[:5])
        tmp = path + ".tmp"
        write_jsonl(tmp, [r for k in complete for r in complete[k]])
        os.replace(tmp, path)
    return complete


def run(shim: ShimBase, request: WorkerRequest) -> int:
    """Processes all the items of the request with a shim already set up.

    The items are processed one by one, or in batches of ``shim.batch_size``; every result is
    appended to the output file. A result without ``elapsed_s`` gets the elapsed time of its
    batch divided by the number of results.

    Args:
        shim: Shim, already set up.
        request: Request of the worker.

    Returns:
        ``EXIT_OK``.

    Raises:
        ContractError: If the operation is neither ``embed`` nor ``detect``.
        FatalShimError: If the shim raises it; the current batch is not written.
    """
    items = [WorkerItem.from_dict(row) for row in iter_jsonl(request.items_path)]
    done = _complete_items(request, items)
    todo = [it for it in items if it.item_id not in done]
    logger.info("%s %s: %d items, %d already done", shim.method, request.op, len(items), len(done))
    if request.op not in ("embed", "detect"):
        raise ContractError(f"unknown op {request.op!r}")
    size = max(1, int(getattr(shim, "batch_size", 1)))
    done_count = 0
    for begin in range(0, len(todo), size):
        batch = todo[begin : begin + size]
        start = time.perf_counter()
        outputs = (
            _run_batch(shim, request, batch) if size > 1 else [_run_one(shim, request, batch[0])]
        )
        elapsed = time.perf_counter() - start
        for results in outputs:
            for result in results:
                if not result.elapsed_s:
                    result.elapsed_s = elapsed / max(1, len(batch) * len(results))
                append_jsonl(request.output_path, result.to_dict())
        before, done_count = done_count, done_count + len(batch)
        if done_count // 10 > before // 10 or done_count == len(todo):
            logger.info("%d/%d items done", done_count, len(todo))
    return EXIT_OK


def _run_one(shim: ShimBase, request: WorkerRequest, item: WorkerItem) -> List[WorkerResult]:
    """Processes one item; an exception gives ``FAILED`` results and the worker goes on.

    A wrong number of results counts as an exception (SPEC §8.2).

    Args:
        shim: Shim.
        request: Request of the worker.
        item: Item.

    Returns:
        The results of the item.

    Raises:
        FatalShimError: If the shim raises it.
    """
    expected = expected_results(request, item)
    try:
        results = list(shim.embed(item)) if request.op == "embed" else [shim.detect(item)]
        if len(results) != expected:
            raise RuntimeError(f"{len(results)} results, expected {expected}")
    except FatalShimError:
        raise
    except Exception:
        error = traceback.format_exc()
        logger.error("item %s failed: %s", item.item_id, error.strip().splitlines()[-1])
        results = ShimBase.failed(item, request.op, expected, error)
    return results


def _run_batch(
    shim: ShimBase, request: WorkerRequest, batch: List[WorkerItem]
) -> List[List[WorkerResult]]:
    """Processes a batch; an exception gives ``FAILED`` results for every item of the batch.

    A wrong number of results counts as an exception.

    Args:
        shim: Shim.
        request: Request of the worker.
        batch: Items of the batch.

    Returns:
        One list of results per item, in the same order.

    Raises:
        FatalShimError: If the shim raises it.
    """
    try:
        if request.op == "embed":
            outputs = [list(r) for r in shim.embed_batch(batch)]
        else:
            outputs = [[r] for r in shim.detect_batch(batch)]
        if len(outputs) != len(batch):
            raise RuntimeError(f"{len(outputs)} item results, expected {len(batch)}")
        for item, results in zip(batch, outputs):
            if len(results) != expected_results(request, item):
                raise RuntimeError(f"item {item.item_id}: {len(results)} results")
    except FatalShimError:
        raise
    except Exception:
        error = traceback.format_exc()
        logger.error("batch of %d failed: %s", len(batch), error.strip().splitlines()[-1])
        outputs = [
            ShimBase.failed(item, request.op, expected_results(request, item), error)
            for item in batch
        ]
    return outputs


def main(shim_cls: Type[ShimBase], argv: Optional[Sequence[str]] = None) -> int:
    """Entry point of ``python -m bench_shims.<method>``.

    With ``--introspect`` it prints the versions of the environment and returns. Otherwise it
    reads the request, sets up the shim and runs it. After a ``FatalShimError`` the items
    already written stay: a new submission resumes from there.

    Args:
        shim_cls: Class of the shim.
        argv: Command-line arguments (default: ``sys.argv[1:]``).

    Returns:
        ``EXIT_OK``, ``EXIT_SETUP`` (setup failed or fatal error) or ``EXIT_VERSION`` (invalid
        request).
    """
    parser = argparse.ArgumentParser(prog=f"bench_shims.{shim_cls.method}")
    parser.add_argument("--request", help="path of request.json")
    parser.add_argument("--introspect", action="store_true", help="print environment versions")
    ns = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    if ns.introspect:
        sys.stdout.write(json.dumps(introspect(shim_cls.method), sort_keys=True) + "\n")
        return EXIT_OK
    if not ns.request:
        parser.error("--request is required")
    try:
        with open(ns.request, encoding="utf-8") as handle:
            request = WorkerRequest.from_dict(json.load(handle))
        request.check_version()
    except (ContractError, ValueError, OSError) as exc:
        logger.error("invalid request: %s", exc)
        return EXIT_VERSION
    shim = shim_cls()
    try:
        shim.setup(request)
    except Exception:
        logger.error("setup failed:\n%s", traceback.format_exc())
        return EXIT_SETUP
    try:
        return run(shim, request)
    except FatalShimError:
        logger.error("fatal error, worker stopped:\n%s", traceback.format_exc())
        return EXIT_SETUP


__all__ = [
    "EXIT_OK",
    "FatalShimError",
    "EXIT_SETUP",
    "EXIT_VERSION",
    "WorkerResult",
    "expected_results",
    "main",
    "run",
]
