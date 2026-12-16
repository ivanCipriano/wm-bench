"""Test shim without a model (tests of the protocol, and doctor). Compatible with Python 3.9.

Behaviour driven by ``request.hparams``:
- ``sleep_s``: wait per item (for the tests of timeouts and of killed workers);
- ``fail_items``: ``item_id`` values for which the operation raises an exception;
- ``drop_items``: ``item_id`` values for which the shim returns one result less (I1);
- ``setup_error``: if true, ``setup`` fails (exit code 2);
- ``marker_dir``: folder where a file is written for each processed item (to count the runs and
  check that resuming does not redo work).
"""

from __future__ import annotations

import os
import time
from typing import List

from bench_contracts import WorkerItem, WorkerRequest, WorkerResult
from bench_contracts.enums import DetectStatus, EmbedStatus

from bench_shims._common.base import ShimBase
from bench_shims._common.runner import main


class EchoShim(ShimBase):
    """Returns the prompt or the code it receives; the score is the length of the code.

    Attributes:
        method: Name of the method (``echo``).
        hp: Hyperparameters of the request, which drive the behaviour.
    """

    method = "echo"

    def setup(self, request: WorkerRequest) -> None:
        """Reads the hyperparameters of the request.

        Args:
            request: Request of the worker.

        Raises:
            RuntimeError: If ``setup_error`` is true.
        """
        self.hp = dict(request.hparams)
        if self.hp.get("setup_error"):
            raise RuntimeError("simulated setup failure")

    def _tick(self, item: WorkerItem) -> None:
        """Does the simulated work of an item: marker file, wait and requested failure.

        Args:
            item: Item being processed.

        Raises:
            ValueError: If the item is in ``fail_items``.
        """
        marker_dir = self.hp.get("marker_dir")
        if marker_dir:
            safe = item.item_id.replace("/", "_")
            path = os.path.join(marker_dir, f"{safe}.{time.time_ns()}")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("done")
        time.sleep(float(self.hp.get("sleep_s", 0)))
        if item.item_id in self.hp.get("fail_items", []):
            raise ValueError(f"simulated failure on {item.item_id}")

    def embed(self, item: WorkerItem) -> List[WorkerResult]:
        """Returns the last prompt message, or the code, as raw output in a code block.

        Args:
            item: Item to process.

        Returns:
            ``n`` results for an item with a prompt, one otherwise; one less for an item in
            ``drop_items``.

        Raises:
            ValueError: If the item is in ``fail_items``.
        """
        self._tick(item)
        text = (item.prompt_messages or [{"content": item.code or ""}])[-1]["content"]
        n = item.n if item.prompt_messages is not None else 1
        if item.item_id in self.hp.get("drop_items", []):
            n -= 1
        return [
            self.result(
                item,
                EmbedStatus.OK,
                sample_index=i if item.prompt_messages else None,
                raw_output=f"```\n{text}\n```",
                extra={"seed": item.seed},
            )
            for i in range(n)
        ]

    def detect(self, item: WorkerItem) -> WorkerResult:
        """Scores a code with its length.

        Args:
            item: Item to process.

        Returns:
            The result, with the number of characters of the code as score.

        Raises:
            ValueError: If the item is in ``fail_items``.
        """
        self._tick(item)
        return self.result(item, DetectStatus.OK, score=float(len(item.code or "")))


if __name__ == "__main__":
    raise SystemExit(main(EchoShim))
