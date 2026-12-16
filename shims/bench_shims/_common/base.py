"""Base class of the shims (SPEC §8.4). Compatible with Python 3.9."""

from __future__ import annotations

from typing import Any, Dict, List

from bench_contracts import WorkerItem, WorkerRequest, WorkerResult
from bench_contracts.enums import DetectStatus, EmbedStatus


class FatalShimError(RuntimeError):
    """Error that makes the following items useless (for example an expired tool licence).

    The runner does not write the current batch, stops and exits with exit code 2: the items
    already written stay, and a new submission resumes from there.
    """


class ShimBase:
    """Shim of a method: it loads the resources once, then processes one item at a time.

    The subclasses override ``setup`` and the operations they support. ``embed`` returns ``n``
    results for an item with a prompt (generation-time methods) or one for an item with code
    (post-hoc methods); ``detect`` returns one result.

    Attributes:
        method: Name of the method.
        batch_size: Items processed together by the runner (for example ACW: Sourcery works on
            folders and each call costs seconds). With 1 the runner calls ``embed``/``detect``
            item by item.
    """

    method = ""
    batch_size = 1

    def setup(self, request: WorkerRequest) -> None:
        """Loads the model, the tokenizer and the resources; an error here is fatal (exit code 2).

        Args:
            request: Request of the worker.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError

    def embed(self, item: WorkerItem) -> List[WorkerResult]:
        """Embeds the watermark.

        Args:
            item: Item to process.

        Returns:
            The results of the item.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{self.method}: embed not supported")

    def detect(self, item: WorkerItem) -> WorkerResult:
        """Computes the detection score.

        Args:
            item: Item to process.

        Returns:
            The result of the item.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError(f"{self.method}: detect not supported")

    def embed_batch(self, items: List[WorkerItem]) -> List[List[WorkerResult]]:
        """Embeds the watermark for a batch, calling ``embed`` on each item.

        Args:
            items: Items of the batch.

        Returns:
            One list of results per item, in the same order.
        """
        return [self.embed(item) for item in items]

    def detect_batch(self, items: List[WorkerItem]) -> List[WorkerResult]:
        """Detects a batch, calling ``detect`` on each item.

        Args:
            items: Items of the batch.

        Returns:
            One result per item, in the same order.
        """
        return [self.detect(item) for item in items]

    @staticmethod
    def result(
        item: WorkerItem,
        status: str,
        sample_index: Any = None,
        raw_output: Any = None,
        code: Any = None,
        score: Any = None,
        native_decision: Any = None,
        decoded_message: Any = None,
        extra: Any = None,
        error: Any = None,
        elapsed_s: float = 0.0,
    ) -> WorkerResult:
        """Builds a ``WorkerResult`` for an item; the fields not given are ``None``.

        Args:
            item: Item of the result.
            status: Status of the result.
            sample_index: Index of the sample.
            raw_output: Raw text of the model.
            code: Watermarked code.
            score: Detection score.
            native_decision: Decision with the method's own threshold.
            decoded_message: Decoded message.
            extra: Method-specific diagnostics (copied; ``None`` gives an empty dictionary).
            error: Error message.
            elapsed_s: Elapsed time, in seconds.

        Returns:
            The result.
        """
        return WorkerResult(
            item_id=item.item_id,
            sample_index=sample_index,
            status=status,
            raw_output=raw_output,
            code=code,
            score=score,
            native_decision=native_decision,
            decoded_message=decoded_message,
            extra=dict(extra or {}),
            error=error,
            elapsed_s=elapsed_s,
        )

    @classmethod
    def failed(cls, item: WorkerItem, op: str, expected: int, error: str) -> List[WorkerResult]:
        """Builds ``FAILED`` results for a whole item (exception in the shim).

        Args:
            item: Item that failed.
            op: Operation, ``"embed"`` or ``"detect"``.
            expected: Number of results expected for the item.
            error: Error message.

        Returns:
            ``expected`` failed results; for embed from a prompt they have sample indices
            ``0..expected-1``, otherwise no index.
        """
        status = DetectStatus.FAILED if op == "detect" else EmbedStatus.FAILED
        per_prompt = op == "embed" and item.prompt_messages is not None
        indices: List[Any] = list(range(expected)) if per_prompt else [None] * expected
        return [cls.result(item, status, sample_index=i, error=error) for i in indices]

    @staticmethod
    def json_safe(data: Dict[str, Any]) -> Dict[str, Any]:
        """Copies a dictionary converting the values that are not JSON into strings (for ``extra``).

        Nested dictionaries are converted recursively; inside lists and tuples only the
        elements are converted.

        Args:
            data: Dictionary to copy.

        Returns:
            The JSON-safe copy.
        """
        out: Dict[str, Any] = {}
        for key, value in data.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                out[key] = value
            elif isinstance(value, (list, tuple)):
                out[key] = [
                    v if isinstance(v, (str, int, float, bool)) or v is None else str(v)
                    for v in value
                ]
            elif isinstance(value, dict):
                out[key] = ShimBase.json_safe(value)
            else:
                out[key] = str(value)
        return out
