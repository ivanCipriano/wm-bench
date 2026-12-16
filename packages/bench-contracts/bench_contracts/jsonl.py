"""Streaming JSONL reading and writing (file exchange with the workers, SPEC §8).

Writing one line does ``flush`` and ``os.fsync``: an interrupted worker leaves a file of
complete lines, from which it resumes (``read_done_ids``). A truncated last line, if any, is
ignored when reading.

Attributes:
    PathLike: Type of a file path (string or ``os.PathLike``).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Mapping
from typing import IO, Any, Union

PathLike = Union[str, "os.PathLike[str]"]


def _dump(record: Mapping[str, Any]) -> str:
    """Serializes a record as one JSON line (sorted keys, no NaN, non-ASCII kept).

    Args:
        record: Record to serialize.

    Returns:
        The JSON text, without the newline.
    """
    return json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _sync(handle: IO[str]) -> None:
    """Flushes a file and forces its content to disk.

    Args:
        handle: Open file.
    """
    handle.flush()
    os.fsync(handle.fileno())


def append_jsonl(path: PathLike, record: Mapping[str, Any]) -> None:
    """Appends a line to a file and makes it persistent on disk before returning.

    Args:
        path: File to append to.
        record: Record to write.
    """
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(_dump(record) + "\n")
        _sync(handle)


def write_jsonl(path: PathLike, records: Iterable[Mapping[str, Any]]) -> int:
    """Writes all the lines of a file, replacing its content.

    Args:
        path: File to write.
        records: Records to write.

    Returns:
        The number of lines written.
    """
    count = 0
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(_dump(record) + "\n")
            count += 1
        _sync(handle)
    return count


def iter_jsonl(path: PathLike) -> Iterator[dict[str, Any]]:
    """Iterates over the lines of a file as dictionaries.

    Empty lines are skipped. A last line without a final ``\\n`` that cannot be decoded (an
    interrupted write) is ignored; any other malformed line raises an error.

    Args:
        path: File to read.

    Yields:
        One dictionary per non-empty line.

    Raises:
        ValueError: If a line that is not the truncated last one is not valid JSON, or if a
            line is not a JSON object.
    """
    with open(path, encoding="utf-8", newline="") as handle:
        lines = handle.readlines()
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            if index == len(lines) - 1 and not line.endswith("\n"):
                return
            raise ValueError("%s: invalid JSON at line %d" % (path, index + 1)) from None
        if not isinstance(obj, dict):
            raise ValueError("%s: line %d is not a JSON object" % (path, index + 1))
        yield obj


def read_done_ids(path: PathLike, key: str = "item_id") -> set[str]:
    """Returns the identifiers already present in an output file, to resume.

    Args:
        path: Output file.
        key: Field that holds the identifier.

    Returns:
        The identifiers of the records that have ``key``; the empty set if the file does not
        exist.

    Raises:
        ValueError: If the file has a malformed line (see :func:`iter_jsonl`).
    """
    if not os.path.exists(path):
        return set()
    return {str(record[key]) for record in iter_jsonl(path) if key in record}
